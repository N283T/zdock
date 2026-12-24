//! 3D coordinate generation by distance geometry, followed by a UFF
//! clean-up: the job of RDKit's `EmbedMolecule` and `UFFOptimizeMolecule`.
//!
//! The steps follow RDKit's embedder (`Code/DistGeom`,
//! `Code/GraphMol/DistGeomHelpers`), without the torsion-angle preferences
//! of ETKDG:
//!
//! 1. Hydrogens become atoms (`hydrogens.addHs`).
//! 2. A matrix of lower and upper bounds on every interatomic distance:
//!    bonds and angles from UFF rest lengths and the hybridization, 1-4
//!    distances from the range the torsion can take (fixed for double bonds
//!    with stereo, planar ring systems and secondary amides and esters,
//!    limited in small rings), sums of van der Waals radii as lower bounds
//!    for the rest. Triangle smoothing makes the bounds consistent.
//! 3. Per attempt: random distances within the bounds, the metric matrix,
//!    its four largest eigenvectors as 4D coordinates, minimization of the
//!    violations of the bounds and of the signed volumes of the
//!    stereocentres, and a second minimization that squeezes out the fourth
//!    dimension.
//! 4. A third minimization in 3D, with the bounds as harmonic restraints
//!    (bonds and angles held firmly), three-coordinate sp2 atoms flattened,
//!    saturated six-membered rings pulled to the nearer chair and chains
//!    stretched out (`Tier.chair`).
//! 5. UFF optimization (optional).
//! 6. After steps 4 and 5 the geometry is checked for gross faults (a bond
//!    far from its length, a collapsed or stretched-out angle), and the
//!    stereo is read back from the coordinates with the functions the
//!    Molfile reader uses and compared with the input. A conformer that
//!    fails either is thrown away and the next attempt starts.
//!
//! Bounds that contradict each other, or that a quarter of the attempts
//! could not satisfy, are loosened step by step (`Tier`). Fragments are
//! embedded one by one and placed side by side along x. Random numbers come
//! from a generator defined here, seeded by `Options.seed`, and the
//! transcendental functions from `forcefield/detmath.zig`: the same seed
//! gives the same coordinates, whatever the platform's C library does.
//!
//! The minimizer keeps a dense inverse Hessian, 128 bytes times the square
//! of the number of atoms of the largest fragment: 2,000 atoms need half a
//! gigabyte.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const hydrogens = @import("hydrogens.zig");
const stereo = @import("stereo.zig");
const topological = @import("topological.zig");
const coord_stereo = @import("coord_stereo.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const rings = @import("rings.zig");
const uff = @import("forcefield/uff.zig");
const mmff = @import("forcefield/mmff.zig");
const bfgs = @import("forcefield/bfgs.zig");
const alignment = @import("align.zig");
const embed_torsions = @import("embed_torsions.zig");
const constraints_mod = @import("forcefield/constraints.zig");
/// ETKDG's experimental torsion preferences (`Options.torsions`).
pub const torsion_preferences = embed_torsions;
/// Platform-independent sin, cos, exp and log: see `detmath.zig`.
const dm = @import("forcefield/detmath.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;

pub const Options = struct {
    /// Seed of the random number generator.
    seed: u64 = 42,
    /// Attempts per fragment before giving up; 0 means ten per atom of the
    /// fragment, at least 30 and at most 200.
    max_attempts: u32 = 0,
    /// Optimize the geometry with UFF.
    optimize: bool = true,
    /// Iterations of the UFF optimization.
    max_iterations: u32 = 1000,
    /// Force field of the optimization (and of the energies that rank
    /// conformers). A molecule MMFF has no type for keeps its geometry from
    /// distance geometry, as one without UFF types does.
    force_field: ForceFieldKind = .uff,
    /// Conformers to generate, each from random numbers of its own; the one
    /// with the lowest UFF energy is returned. Only with `optimize`.
    conformers: u32 = 1,
    /// Receives what happened; filled on failure too.
    diagnostic: ?*Diagnostic = null,
    /// What the 3D stage restrains torsions with; see `Torsions`.
    torsions: Torsions = .zchem,
    /// The compiled patterns of `torsions` (for `.etkdg_v3` and
    /// `.sr_etkdg_v3`, made with that table set). When null they are
    /// compiled for each call; pass them when embedding many molecules.
    torsion_model: ?*const embed_torsions.Model = null,

    // Constraints. With any of the following the molecule is embedded as
    // one piece (fragments are not embedded separately), and atom indices
    // are those of the result: the input's atoms, then its hydrogens.

    /// Bounds to embed with instead of the ones built from the molecule:
    /// `boundsMatrix` of the same molecule (with `add_hydrogens`), changed
    /// by the caller. It is smoothed again and never loosened. Pairs set
    /// with `BoundsMatrix.restrain` are also held during the force-field
    /// optimization, extra points (`addCentroid`) as the centroids of their
    /// atoms.
    bounds: ?*const BoundsMatrix = null,
    /// Fixed positions (RDKit's `coordMap`): the distances among these
    /// atoms are fixed in the bounds, the conformer is superposed onto the
    /// positions and optimized with the atoms tethered to them
    /// (`AllChem.ConstrainedEmbed` with `useTethers`). The RMSD of the atoms
    /// from their positions is reported in `Diagnostic.coord_rmsd` and
    /// `Conformer.coord_rmsd`.
    coord_map: []const CoordConstraint = &.{},
    /// Distance ranges between atom pairs (macrocyclization, NOE-like
    /// restraints), in the bounds and in the optimization.
    distance_constraints: []const DistanceConstraint = &.{},
    /// Dihedral angles to keep; in the bounds (when the four atoms are
    /// bonded in a row), in the 3D stage and in the optimization.
    torsion_constraints: []const TorsionConstraint = &.{},

    fn constrained(self: *const Options) bool {
        return self.bounds != null or self.coord_map.len > 0 or
            self.distance_constraints.len > 0 or self.torsion_constraints.len > 0;
    }
};

/// An atom held at a position (`Options.coord_map`).
pub const CoordConstraint = struct { atom: AtomIdx, pos: Coord };

/// A distance range in Angstrom (`Options.distance_constraints`).
pub const DistanceConstraint = struct { i: AtomIdx, j: AtomIdx, min: f64, max: f64 };

/// The dihedral angle `atoms[0..4]` within `tolerance` of `angle`, both in
/// degrees (`Options.torsion_constraints`).
pub const TorsionConstraint = struct { atoms: [4]AtomIdx, angle: f64, tolerance: f64 = 10.0 };

pub const ForceFieldKind = enum { uff, mmff94, mmff94s };

/// The torsion terms of the 3D stage.
pub const Torsions = enum {
    /// zchem's own: saturated six-membered rings pulled to chairs and
    /// single bonds between sp3 atoms staggered, through bounds and torsion
    /// restraints (`Tier.chair`), flat sp2 centres as zero volumes.
    zchem,
    /// RDKit's ETKDGv3: the experimental torsion preferences (version 2 and
    /// the macrocycle patterns) and the basic-knowledge terms (forced trans
    /// amides and esters, improper torsions at sp2 centres, flat four- to
    /// six-membered sp2 rings, straight triple bonds) in RDKit's 3D force
    /// field, after RDKit's `minimizeWithExpTorsions`.
    etkdg_v3,
    /// srETKDGv3: as `etkdg_v3` with the small-ring patterns instead of the
    /// macrocycle ones.
    sr_etkdg_v3,

    pub fn tables(self: Torsions) ?embed_torsions.Tables {
        return switch (self) {
            .zchem => null,
            .etkdg_v3 => .etkdg_v3,
            .sr_etkdg_v3 => .sr_etkdg_v3,
        };
    }
};

pub const Diagnostic = struct {
    /// Attempts made, summed over the fragments.
    attempts: u32 = 0,
    /// Why attempts were thrown away.
    failed_bounds: u32 = 0,
    failed_minimization: u32 = 0,
    failed_tetrahedral: u32 = 0,
    failed_chirality: u32 = 0,
    /// A minimization ended in a broken geometry (a bond far from its
    /// length, a collapsed or stretched-out angle), in distance geometry or
    /// in UFF.
    failed_geometry: u32 = 0,
    failed_stereo_check: u32 = 0,
    /// With ETKDG torsions: the 3D stage left an sp2 centre or a triple
    /// bond too far from flat or straight (RDKit's planarity check).
    failed_planarity: u32 = 0,
    /// Whether the coordinates went through the UFF (or MMFF) optimization.
    /// False with `optimize` off, when the molecule has an atom without a
    /// type or a zero-order bond, and when the optimization changed the
    /// stereo or broke the geometry every time it was tried.
    optimized: bool = false,
    /// Whether that optimization converged within `max_iterations`.
    converged: bool = false,
    /// Energy of the result in kcal/mol (UFF or MMFF, by `force_field`),
    /// when optimized.
    energy: f64 = 0,
    /// A conformer missed the constraints (a `coord_map` matched only by a
    /// mirror image, a dihedral on the wrong side) and was thrown away.
    failed_constraints: u32 = 0,
    /// The constraints name atoms the molecule does not have, a range is
    /// empty, or `bounds` is of another molecule.
    invalid_constraints: bool = false,
    /// With `coord_map`: RMSD of those atoms from their positions after
    /// superposition, in the result.
    coord_rmsd: f64 = 0,
    /// The attempts stopped early: `give_up_chirality` attempts in a row
    /// failed the chirality check.
    gave_up: bool = false,
};

/// Attempts in a row that fail the chirality check of distance geometry
/// (the marked configurations cannot be had together, as in a cis-fused
/// ring system marked trans) after which a fragment is given up. On the
/// 49,540 molecules of the CCD no molecule that embeds has more than 8
/// such failures in all, so this ends only hopeless runs, which otherwise
/// take every attempt.
const give_up_chirality = 40;

pub const Error = Allocator.Error || error{
    /// No conformer with the stereo of the input was found within
    /// `max_attempts`, or the distance bounds contradict each other.
    EmbedFailed,
};

// Constants of RDKit's bounds matrix builder and embedder.
const dist12_delta = 0.01;
const angle_delta = 0.035;
const gen_dist_tol = 0.06;
const vdw_scale_15 = 0.7;
const h_bond_length = 1.8;
const max_upper = 1000.0;
const eigenvalue_tol = 0.001;
const max_minimized_e_per_atom = 0.05;
const min_tetrahedral_chiral_vol = 0.50;
const tetrahedral_center_in_volume_tol = 0.30;
const pi = std.math.pi;

const Hyb = struct {
    const sp: i8 = 1;
    const sp2: i8 = 2;
    const sp3: i8 = 3;
    const sp3d: i8 = 4;
    const sp3d2: i8 = 5;
};

/// xoshiro256**, seeded through SplitMix64. Defined here so that a seed
/// means the same sequence whatever the standard library does.
const Rng = struct {
    s: [4]u64,

    fn init(seed: u64) Rng {
        var x = seed;
        var s: [4]u64 = undefined;
        for (&s) |*v| {
            x +%= 0x9e3779b97f4a7c15;
            var z = x;
            z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
            v.* = z ^ (z >> 31);
        }
        return .{ .s = s };
    }

    fn next(self: *Rng) u64 {
        const result = std.math.rotl(u64, self.s[1] *% 5, 7) *% 9;
        const t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = std.math.rotl(u64, self.s[3], 45);
        return result;
    }

    /// Uniform in [0, 1).
    fn uniform(self: *Rng) f64 {
        return @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
    }
};

/// Lower and upper distance bounds of the atoms of one fragment: the upper
/// bound of (i, j) is stored at [min][max], the lower at [max][min].
const Bounds = struct {
    n: usize,
    v: []f64,
    /// How each pair is related: 0 further apart, 1 bonded, 2 across an
    /// angle, 3 across a torsion.
    kind: []u8,

    fn upper(self: *const Bounds, i: usize, j: usize) *f64 {
        return &self.v[@min(i, j) * self.n + @max(i, j)];
    }

    fn lower(self: *const Bounds, i: usize, j: usize) *f64 {
        return &self.v[@max(i, j) * self.n + @min(i, j)];
    }

    /// RDKit's `_checkAndSetBounds`: a pair reached twice keeps the wider
    /// of the two ranges.
    fn widen(self: *const Bounds, i: usize, j: usize, lb: f64, ub: f64) void {
        const lo = self.lower(i, j);
        const up = self.upper(i, j);
        if (lo.* <= dist12_delta) {
            lo.* = lb;
        } else if (lb < lo.* and lb > dist12_delta) {
            lo.* = lb;
        }
        if (up.* >= max_upper) {
            up.* = ub;
        } else if (ub > up.* and ub < max_upper) {
            up.* = ub;
        }
    }
};

/// `Bounds.kind` of a pair restrained by the caller: held as firmly as a
/// bond in the 3D stage, and during the optimization.
const kind_restrained: u8 = 4;

/// How two points of a `BoundsMatrix` are related.
pub const PairKind = enum(u8) {
    /// Further apart than a torsion, in different fragments, or an extra
    /// point.
    other = 0,
    bond = 1,
    angle = 2,
    torsion = 3,
    /// Set with `BoundsMatrix.restrain` or by a constraint.
    restrained = kind_restrained,
    _,
};

pub const BoundsOptions = struct {
    /// Triangle smoothing (RDKit's `doTriangleSmoothing`). Without it the
    /// bounds are those of the topology alone, and the tier is `tier`
    /// whatever follows.
    smooth: bool = true,
    /// How far torsions are restricted. When smoothing finds the bounds
    /// contradictory, the next looser tier is tried, as the embedder does.
    tier: Tier = .chair,
    /// Hydrogens as atoms first, as the embedder sees the molecule: the
    /// form `Options.bounds` needs. Without it, the atoms as given.
    add_hydrogens: bool = true,
};

/// Lower and upper bounds on the distance between every two points: the
/// atoms of a molecule, then extra points (`addCentroid`). RDKit's bounds
/// matrix layout: `values[i * n + j]` with i < j is the upper bound, with
/// i > j the lower bound; the diagonal is 0.
pub const BoundsMatrix = struct {
    allocator: Allocator,
    /// Points.
    n: usize,
    /// Atoms of the molecule the bounds are of: the first `num_atoms`
    /// points.
    num_atoms: usize,
    values: []f64,
    kinds: []u8,
    /// The tier the bounds were built at.
    tier: Tier,
    /// The atoms of each extra point, point `num_atoms + k` being entry k.
    centroids: [][]AtomIdx,

    pub fn deinit(self: *BoundsMatrix) void {
        for (self.centroids) |c| self.allocator.free(c);
        self.allocator.free(self.centroids);
        self.allocator.free(self.values);
        self.allocator.free(self.kinds);
        self.* = undefined;
    }

    pub fn clone(self: *const BoundsMatrix, allocator: Allocator) Allocator.Error!BoundsMatrix {
        const centroids = try allocator.alloc([]AtomIdx, self.centroids.len);
        var done: usize = 0;
        errdefer {
            for (centroids[0..done]) |c| allocator.free(c);
            allocator.free(centroids);
        }
        for (self.centroids, centroids) |c, *d| {
            d.* = try allocator.dupe(AtomIdx, c);
            done += 1;
        }
        const values = try allocator.dupe(f64, self.values);
        errdefer allocator.free(values);
        return .{
            .allocator = allocator,
            .n = self.n,
            .num_atoms = self.num_atoms,
            .values = values,
            .kinds = try allocator.dupe(u8, self.kinds),
            .tier = self.tier,
            .centroids = centroids,
        };
    }

    pub fn upper(self: *const BoundsMatrix, i: usize, j: usize) f64 {
        return self.values[@min(i, j) * self.n + @max(i, j)];
    }

    pub fn lower(self: *const BoundsMatrix, i: usize, j: usize) f64 {
        return self.values[@max(i, j) * self.n + @min(i, j)];
    }

    pub fn setUpper(self: *BoundsMatrix, i: usize, j: usize, value: f64) void {
        self.values[@min(i, j) * self.n + @max(i, j)] = value;
    }

    pub fn setLower(self: *BoundsMatrix, i: usize, j: usize, value: f64) void {
        self.values[@max(i, j) * self.n + @min(i, j)] = value;
    }

    pub fn pairKind(self: *const BoundsMatrix, i: usize, j: usize) PairKind {
        return @fromBackingInt(@intCast(self.kinds[i * self.n + j]));
    }

    /// Sets both bounds of a pair and marks it `restrained`: the embedder
    /// holds it firmly in the 3D stage and, for atoms and centroids, during
    /// the optimization.
    pub fn restrain(self: *BoundsMatrix, i: usize, j: usize, lo: f64, hi: f64) void {
        self.setLower(i, j, lo);
        self.setUpper(i, j, hi);
        self.kinds[i * self.n + j] = kind_restrained;
        self.kinds[j * self.n + i] = kind_restrained;
    }

    /// RDKit's `triangleSmoothBounds` with tolerance `tol` (a lower bound
    /// above its upper bound by less than this fraction raises the upper
    /// bound). False when the bounds contradict each other.
    pub fn smooth(self: *BoundsMatrix, tol: f64) bool {
        var b: Bounds = .{ .n = self.n, .v = self.values, .kind = self.kinds };
        return triangleSmooth(&b, tol);
    }

    /// RDKit's `EmbedLib.ReplaceGroup`: a point at the centre of `atoms`
    /// (a regular polygon, listed in ring order, such as the atoms of an
    /// aromatic ring), appended to the matrix. Its distance to each of the
    /// atoms lies within the range of the distances between neighbouring
    /// atoms, widened by `slop` (a fraction) and scaled to the radius of
    /// the polygon; it is unbounded to every other point. Returns its
    /// index.
    pub fn addCentroid(self: *BoundsMatrix, atoms: []const AtomIdx, slop: f64) Allocator.Error!usize {
        std.debug.assert(atoms.len > 1);
        var max_val: f64 = -1000.0;
        var min_val: f64 = 1e8;
        for (atoms, 0..) |a, i| {
            const b = atoms[(i + 1) % atoms.len];
            min_val = @min(min_val, self.lower(a, b));
            max_val = @max(max_val, self.upper(a, b));
        }
        const scale = 1.0 / (2.0 * dm.sin(pi / @as(f64, @floatFromInt(atoms.len))));
        min_val *= (1.0 - slop) * scale;
        max_val *= (1.0 + slop) * scale;

        const old = self.n;
        const n = old + 1;
        const values = try self.allocator.alloc(f64, n * n);
        errdefer self.allocator.free(values);
        const kinds = try self.allocator.alloc(u8, n * n);
        errdefer self.allocator.free(kinds);
        const members = try self.allocator.dupe(AtomIdx, atoms);
        errdefer self.allocator.free(members);
        const centroids = try self.allocator.alloc([]AtomIdx, self.centroids.len + 1);
        @memcpy(centroids[0..self.centroids.len], self.centroids);
        centroids[self.centroids.len] = members;
        for (0..n) |i| {
            for (0..n) |j| {
                if (i < old and j < old) {
                    values[i * n + j] = self.values[i * old + j];
                    kinds[i * n + j] = self.kinds[i * old + j];
                } else {
                    values[i * n + j] = if (i < j) max_upper else 0.0;
                    kinds[i * n + j] = 0;
                }
            }
        }
        // Held as firmly as bonds in the 3D stage: the point has to stay at
        // the centre for the distances given to it to mean anything.
        for (atoms) |a| {
            values[a * n + old] = max_val;
            values[old * n + a] = min_val;
            kinds[a * n + old] = kind_restrained;
            kinds[old * n + a] = kind_restrained;
        }
        self.allocator.free(self.values);
        self.allocator.free(self.kinds);
        self.allocator.free(self.centroids);
        self.values = values;
        self.kinds = kinds;
        self.centroids = centroids;
        self.n = n;
        return old;
    }
};

/// The distance bounds of a molecule (RDKit's
/// `rdDistGeom.GetMoleculeBoundsMatrix`), as the embedder builds them,
/// over the whole molecule (fragments included; between fragments only the
/// van der Waals lower bounds). See `docs/rdkit-differences.md` for how
/// they differ from RDKit's. Fails with `error.EmbedFailed` when the bounds
/// contradict each other at every tier.
pub fn boundsMatrix(allocator: Allocator, mol: *const Mol, options: BoundsOptions) Error!BoundsMatrix {
    var work = if (options.add_hydrogens) try withHydrogens(allocator, mol) else try mol.clone(allocator);
    defer work.deinit();
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const n: usize = work.numAtoms();
    const topo = try buildTopology(arena, &work);
    const atoms = try arena.alloc(AtomIdx, n);
    const local = try arena.alloc(u32, n);
    for (atoms, local, 0..) |*a, *l, i| {
        a.* = @intCast(i);
        l.* = @intCast(i);
    }
    const frag: Fragment = .{ .atoms = atoms, .local = local };
    const values = try allocator.alloc(f64, n * n);
    errdefer allocator.free(values);
    const kinds = try allocator.alloc(u8, n * n);
    errdefer allocator.free(kinds);
    var bounds: Bounds = .{ .n = n, .v = values, .kind = kinds };
    var tier = options.tier;
    while (!try buildBounds(arena, &topo, &frag, &bounds, tier, options.smooth)) {
        if (tier == .relaxed) return error.EmbedFailed;
        tier = @fromBackingInt(@intCast(@backingInt(tier) + 1));
    }
    return .{
        .allocator = allocator,
        .n = n,
        .num_atoms = n,
        .values = values,
        .kinds = kinds,
        .tier = tier,
        .centroids = try allocator.alloc([]AtomIdx, 0),
    };
}

/// The constraints of `Options` in the indices of the embedded molecule.
const Extra = struct {
    custom: ?*const BoundsMatrix,
    coord_map: []const CoordConstraint,
    distances: []const DistanceConstraint,
    torsions: []const TorsionConstraint,
    /// The positions of `coord_map`, one entry per atom (empty without
    /// one).
    fixed: []const ?Coord = &.{},

    /// Smoothing tolerance: RDKit smooths with 0.05 when a `coordMap`
    /// fixes distances, which rarely agree with the topology to the
    /// last digit.
    fn tolerance(self: *const Extra) f64 {
        return if (self.coord_map.len > 0) 0.05 else 0.0;
    }

    /// Writes the constraints into `bounds` (one piece: fragment indices
    /// are molecule indices).
    fn apply(self: *const Extra, topo: *const Topology, bounds: *Bounds) void {
        const mark = struct {
            fn f(b: *Bounds, i: usize, j: usize, lo: f64, hi: f64) void {
                b.lower(i, j).* = lo;
                b.upper(i, j).* = hi;
                b.kind[i * b.n + j] = kind_restrained;
                b.kind[j * b.n + i] = kind_restrained;
            }
        }.f;
        for (self.coord_map, 0..) |p, x| {
            for (self.coord_map[x + 1 ..]) |q| {
                const d = @sqrt(dot3(sub3(p.pos, q.pos), sub3(p.pos, q.pos)));
                mark(bounds, p.atom, q.atom, d, d);
            }
        }
        for (self.distances) |c| mark(bounds, c.i, c.j, @max(c.min, 0.0), @min(c.max, max_upper));
        for (self.torsions) |t| {
            const a = t.atoms;
            const mol = topo.mol;
            const b1 = mol.bondBetween(a[0], a[1]) orelse continue;
            const b2 = mol.bondBetween(a[1], a[2]) orelse continue;
            const b3 = mol.bondBetween(a[2], a[3]) orelse continue;
            if (a[0] == a[3]) continue;
            const target = angleDifference(t.angle * pi / 180.0, 0.0);
            const tol = @min(@abs(t.tolerance) * pi / 180.0, pi);
            const lo_t = target - tol;
            const hi_t = target + tol;
            const lo_abs = if (lo_t <= 0.0 and hi_t >= 0.0) 0.0 else @min(@abs(lo_t), @abs(hi_t));
            const hi_abs = if (hi_t >= pi or lo_t <= -pi) pi else @max(@abs(lo_t), @abs(hi_t));
            const d1 = topo.bond_length[b1];
            const d2 = topo.bond_length[b2];
            const d3 = topo.bond_length[b3];
            const ang12 = topo.angle(a[1], topo.position(a[1], b1), topo.position(a[1], b2)).*;
            const ang23 = topo.angle(a[2], topo.position(a[2], b2), topo.position(a[2], b3)).*;
            const lb = @max(compute14(d1, d2, d3, ang12, ang23, lo_abs) - gen_dist_tol, 2.0 * dist12_delta);
            const ub = compute14(d1, d2, d3, ang12, ang23, hi_abs) + gen_dist_tol;
            mark(bounds, a[0], a[3], lb, ub);
        }
    }

    /// The torsion restraints of the 3D stage.
    fn torsionSets(self: *const Extra, arena: Allocator) Allocator.Error![]TorsionSet {
        const sets = try arena.alloc(TorsionSet, self.torsions.len);
        for (self.torsions, sets) |t, *s| s.* = .{
            .idx = t.atoms,
            .target = angleDifference(t.angle * pi / 180.0, 0.0),
            .tolerance = @abs(t.tolerance) * pi / 180.0,
        };
        return sets;
    }

    /// Whether the 3D coordinates `pos` (three per point) keep the
    /// constraints roughly: the fixed atoms superpose onto their positions
    /// (not a mirror image of them) and the dihedrals are on the right
    /// side. The optimization does the rest.
    fn roughlyMet(self: *const Extra, arena: Allocator, pos: []const f64) Allocator.Error!bool {
        if (self.coord_map.len >= 3) {
            const ref = try arena.alloc(Coord, self.coord_map.len);
            const probe = try arena.alloc(Coord, self.coord_map.len);
            for (self.coord_map, ref, probe) |c, *r, *p| {
                r.* = c.pos;
                p.* = pos[3 * c.atom ..][0..3].*;
            }
            if (alignment.alignedRms(ref, probe) > coord_map_rough_rms) return false;
        }
        for (self.torsions) |t| {
            const tau = torsionWithGradient(DistanceField.torsionPoints(pos, .{ .idx = t.atoms, .target = 0, .tolerance = 0 })).tau;
            const off = @abs(angleDifference(tau, t.angle * pi / 180.0)) - @abs(t.tolerance) * pi / 180.0;
            if (off > 30.0 * pi / 180.0) return false;
        }
        return true;
    }

    /// Checks the indices and ranges against a molecule of `n` atoms.
    fn valid(self: *const Extra, n: usize) bool {
        if (self.custom) |b| {
            if (b.num_atoms != n) return false;
        }
        for (self.coord_map, 0..) |c, x| {
            if (c.atom >= n) return false;
            for (self.coord_map[0..x]) |o| if (o.atom == c.atom) return false;
            for (c.pos) |v| if (!std.math.isFinite(v)) return false;
        }
        for (self.distances) |c| {
            if (c.i >= n or c.j >= n or c.i == c.j or !(c.min <= c.max)) return false;
        }
        for (self.torsions) |t| {
            for (t.atoms, 0..) |a, x| {
                if (a >= n) return false;
                for (t.atoms[0..x]) |o| if (o == a) return false;
            }
            if (!std.math.isFinite(t.angle) or !std.math.isFinite(t.tolerance)) return false;
        }
        return true;
    }
};

/// A distance-geometry conformer whose fixed atoms superpose onto their
/// positions with a larger RMSD than this (Angstrom) is thrown away: it is
/// as a rule their mirror image, which the distances alone allow.
const coord_map_rough_rms = 0.3;

/// A signed-volume constraint on four points: `(p1 - p4) . ((p2 - p4) x
/// (p3 - p4))` has to lie between `lower` and `upper`.
const VolumeSet = struct {
    center: u32,
    idx: [4]u32,
    lower: f64,
    upper: f64,
    /// The centre sits in more than one ring of fewer than five atoms.
    fused_small_rings: bool = false,
};

/// A restraint on the signed torsion of four points: within `tolerance` of
/// `target` (radians).
const TorsionSet = struct {
    idx: [4]u32,
    target: f64,
    tolerance: f64,
};

/// The signed torsion of four points and its derivatives with respect to
/// them (Blondel and Karplus, J. Comput. Chem. 1996, 17, 1132).
fn torsionWithGradient(p: [4][3]f64) struct { tau: f64, grad: [4][3]f64 } {
    const b1 = sub3(p[1], p[0]);
    const b2 = sub3(p[2], p[1]);
    const b3 = sub3(p[3], p[2]);
    const n1 = cross3(b1, b2);
    const n2 = cross3(b2, b3);
    const len2 = @sqrt(dot3(b2, b2));
    const n1_sq = @max(dot3(n1, n1), 1e-12);
    const n2_sq = @max(dot3(n2, n2), 1e-12);
    const tau = std.math.atan2(len2 * dot3(b1, n2), dot3(n1, n2));
    const b2_sq = @max(len2 * len2, 1e-12);
    const x = dot3(b1, b2) / b2_sq;
    const y = dot3(b3, b2) / b2_sq;
    var g: [4][3]f64 = undefined;
    for (0..3) |k| {
        g[0][k] = -len2 / n1_sq * n1[k];
        g[3][k] = len2 / n2_sq * n2[k];
    }
    for (0..3) |k| {
        g[1][k] = -(1.0 + x) * g[0][k] + y * g[3][k];
        g[2][k] = -(1.0 + y) * g[3][k] + x * g[0][k];
    }
    return .{ .tau = tau, .grad = g };
}

/// `a - b` as an angle in (-pi, pi].
fn angleDifference(a: f64, b: f64) f64 {
    var d = a - b;
    while (d > pi) d -= 2.0 * pi;
    while (d <= -pi) d += 2.0 * pi;
    return d;
}

/// What the molecule looks like to the embedder, in whole-molecule indices.
const Topology = struct {
    mol: *Mol,
    info: *const rings.RingInfo,
    hyb: []i8,
    conjugated: []bool,
    /// Rest length of every bond.
    bond_length: []f64,
    /// Angle between two bonds of an atom: `angles[angle_offset[a] + x *
    /// degree + y]` for the bonds at positions x and y of its bond list.
    angle_offset: []u32,
    angles: []f64,
    /// Ring indices, smallest ring first.
    ring_order: []u32,
    /// Smallest ring through each bond, as an index into `info`, or none.
    bond_ring: []u32,
    /// Rings that can be chairs: six-membered, no atom in a three- or
    /// four-membered ring, and not bridged (no three atoms shared with
    /// another ring).
    chair_ring: []bool,
    /// Three-coordinate sp2 atoms whose ring angles leave no room for a
    /// flat centre (the nitrogen shared by two fused four-membered rings:
    /// 90 + 90 degrees would put its third bond on a line). They are
    /// embedded pyramidal. Atoms in three-membered rings or bonded to a
    /// metal (pi complexes drawn with bonds) are left as they were.
    bent_sp2: []bool,

    const none = std.math.maxInt(u32);

    fn angle(self: *const Topology, atom: AtomIdx, x: usize, y: usize) *f64 {
        const deg = self.mol.degree(atom);
        return &self.angles[self.angle_offset[atom] + x * deg + y];
    }

    fn position(self: *const Topology, atom: AtomIdx, bond: BondIdx) usize {
        return std.mem.indexOfScalar(BondIdx, self.mol.bondsOf(atom), bond).?;
    }
};

fn compute13(d1: f64, d2: f64, ang: f64) f64 {
    return @sqrt(d1 * d1 + d2 * d2 - 2.0 * d1 * d2 * dm.cos(ang));
}

/// 1-4 distance at torsion `tau` (0 is cis).
fn compute14(d1: f64, d2: f64, d3: f64, ang12: f64, ang23: f64, tau: f64) f64 {
    const dx = d2 - d3 * dm.cos(ang23) - d1 * dm.cos(ang12);
    const dy = d3 * dm.sin(ang23) * dm.cos(tau) - d1 * dm.sin(ang12);
    const dz = d3 * dm.sin(ang23) * dm.sin(tau);
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

/// An sp2 atom whose last angle would open beyond this is not flat
/// (`Topology.bent_sp2`); that angle is then `bent_sp2_angle`.
const bent_sp2_from = 170.0 * pi / 180.0;
const bent_sp2_angle = 125.0 * pi / 180.0;

fn ringAngle(hyb: i8, size: usize) f64 {
    const n: f64 = @floatFromInt(size);
    if ((hyb == Hyb.sp2 and size <= 8) or size == 3 or size == 4) return pi * (1.0 - 2.0 / n);
    return switch (hyb) {
        Hyb.sp3 => if (size == 5) 104.0 * pi / 180.0 else 109.5 * pi / 180.0,
        Hyb.sp3d => 105.0 * pi / 180.0,
        Hyb.sp3d2 => 90.0 * pi / 180.0,
        else => 120.0 * pi / 180.0,
    };
}

fn buildTopology(arena: Allocator, mol: *Mol) Allocator.Error!Topology {
    const n = mol.numAtoms();
    const nb = mol.numBonds();
    const info = try mol.ringInfo();
    const conjugated = try arena.alloc(bool, nb);
    stereo.findConjugatedBonds(mol, conjugated);
    const hyb = try arena.alloc(i8, n);
    const params = try arena.alloc(?*const uff.Params, n);
    for (0..n) |i| {
        const idx: AtomIdx = @intCast(i);
        hyb[i] = topological.hybridization(mol, conjugated, idx);
        params[i] = uff.paramsOf(uff.atomLabel(mol, conjugated, idx).slice());
    }

    const bond_length = try arena.alloc(f64, nb);
    for (mol.bonds.items, 0..) |b, i| {
        const order: f64 = switch (b.order) {
            .zero, .single, .dative => 1.0,
            .double => 2.0,
            .triple => 3.0,
            .quadruple => 4.0,
            .aromatic => 1.5,
        };
        if (params[b.begin] != null and params[b.end] != null) {
            bond_length[i] = uff.bondRestLength(order, params[b.begin].?, params[b.end].?);
        } else {
            // No UFF type: covalent radii, shortened for multiple bonds.
            const sum: f64 = @as(f64, element.get(mol.atoms.items[b.begin].atomic_num).rcov) +
                @as(f64, element.get(mol.atoms.items[b.end].atomic_num).rcov);
            bond_length[i] = @max(sum - 0.1332 * dm.log(order) * sum, 0.5);
        }
    }

    const ring_order = try arena.alloc(u32, info.atom_rings.len);
    for (ring_order, 0..) |*r, i| r.* = @intCast(i);
    const Less = struct {
        fn lessThan(ctx: *const rings.RingInfo, a: u32, b: u32) bool {
            const la = ctx.atom_rings[a].len;
            const lb = ctx.atom_rings[b].len;
            return if (la != lb) la < lb else a < b;
        }
    };
    std.mem.sort(u32, ring_order, info, Less.lessThan);
    const bond_ring = try arena.alloc(u32, nb);
    @memset(bond_ring, Topology.none);
    for (ring_order) |r| {
        for (info.bond_rings[r]) |b| {
            if (bond_ring[b] == Topology.none) bond_ring[b] = r;
        }
    }

    const chair_ring = try arena.alloc(bool, info.atom_rings.len);
    for (info.atom_rings, chair_ring, 0..) |ring, *chair, r| {
        chair.* = ring.len == 6;
        if (!chair.*) continue;
        for (ring) |a| {
            if (info.atom_min_ring[a] < 5) chair.* = false;
        }
        for (info.atom_rings, 0..) |other, o| {
            if (o == r or !chair.*) continue;
            var shared: u32 = 0;
            for (other) |a| shared += @intFromBool(std.mem.indexOfScalar(AtomIdx, ring, a) != null);
            if (shared >= 3) chair.* = false;
        }
    }

    const angle_offset = try arena.alloc(u32, n);
    var total: u32 = 0;
    for (0..n) |i| {
        angle_offset[i] = total;
        const deg = mol.degree(@intCast(i));
        total += deg * deg;
    }
    const angles = try arena.alloc(f64, total);
    @memset(angles, -1.0);

    var topo: Topology = .{
        .mol = mol,
        .info = info,
        .hyb = hyb,
        .conjugated = conjugated,
        .bond_length = bond_length,
        .angle_offset = angle_offset,
        .angles = angles,
        .ring_order = ring_order,
        .bond_ring = bond_ring,
        .chair_ring = chair_ring,
        .bent_sp2 = try arena.alloc(bool, n),
    };
    @memset(topo.bent_sp2, false);

    // Angles inside rings, smallest ring first.
    const visited = try arena.alloc(u32, n);
    @memset(visited, 0);
    const taken = try arena.alloc(f64, n);
    @memset(taken, 0);
    for (ring_order) |r| {
        const ring = info.atom_rings[r];
        const ring_bonds = info.bond_rings[r];
        const size = ring.len;
        for (0..size) |i| {
            const a = ring[i];
            // `bond_rings[r][i]` joins atoms i and i + 1.
            const b_prev = ring_bonds[(i + size - 1) % size];
            const b_next = ring_bonds[i];
            const x = topo.position(a, b_prev);
            const y = topo.position(a, b_next);
            if (topo.angle(a, x, y).* >= 0.0) continue;
            const ang = ringAngle(hyb[a], size);
            topo.angle(a, x, y).* = ang;
            topo.angle(a, y, x).* = ang;
            visited[a] += 1;
            taken[a] += ang;
        }
    }
    // The other angles.
    for (0..n) |i| {
        const a: AtomIdx = @intCast(i);
        const deg = mol.degree(a);
        if (deg < 2) continue;
        const n13 = deg * (deg - 1) / 2;
        if (visited[i] == n13) continue;
        const in_ring = visited[i] > 0;
        const first_visited = visited[i];
        const first_taken = taken[i];
        for (0..deg) |x| {
            for (0..x) |y| {
                if (topo.angle(a, x, y).* >= 0.0) continue;
                var ang: f64 = undefined;
                if (in_ring) {
                    ang = switch (hyb[i]) {
                        Hyb.sp2 => blk: {
                            const flat = (2.0 * pi - first_taken) / @as(f64, @floatFromInt(n13 - first_visited));
                            // Fused rings too small for a flat centre: a
                            // pyramid, as in a Dewar pyridinone.
                            if (deg == 3 and flat > bent_sp2_from and !atomInRingOfSize(info, a, 3) and !metalNeighbor(mol, a)) {
                                topo.bent_sp2[i] = true;
                                break :blk bent_sp2_angle;
                            }
                            break :blk flat;
                        },
                        Hyb.sp3 => blk: {
                            if (atomInRingOfSize(info, a, 3)) break :blk 116.0 * pi / 180.0;
                            if (atomInRingOfSize(info, a, 4)) break :blk 112.0 * pi / 180.0;
                            break :blk 109.5 * pi / 180.0;
                        },
                        else => if (deg == 5) 105.0 * pi / 180.0 else if (deg == 6) 135.0 * pi / 180.0 else 120.0 * pi / 180.0,
                    };
                } else {
                    ang = switch (hyb[i]) {
                        Hyb.sp => pi,
                        Hyb.sp2 => 2.0 * pi / 3.0,
                        Hyb.sp3 => 109.5 * pi / 180.0,
                        Hyb.sp3d => 105.0 * pi / 180.0,
                        Hyb.sp3d2 => 135.0 * pi / 180.0,
                        else => if (deg == 4) 109.5 * pi / 180.0 else 120.0 * pi / 180.0,
                    };
                }
                // A sane value whatever the ring angles added up to.
                ang = std.math.clamp(ang, 60.0 * pi / 180.0, pi);
                topo.angle(a, x, y).* = ang;
                topo.angle(a, y, x).* = ang;
            }
        }
    }
    return topo;
}

fn metalNeighbor(mol: *const Mol, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (element.isMetal(mol.atoms.items[mol.neighbor(atom, bi)].atomic_num)) return true;
    }
    return false;
}

fn atomInRingOfSize(info: *const rings.RingInfo, atom: AtomIdx, size: usize) bool {
    if (info.atom_ring_count[atom] == 0) return false;
    for (info.atom_rings) |ring| {
        if (ring.len != size) continue;
        if (std.mem.indexOfScalar(AtomIdx, ring, atom) != null) return true;
    }
    return false;
}

fn isLargerSp2(topo: *const Topology, atom: AtomIdx) bool {
    return topo.mol.atoms.items[atom].atomic_num > 13 and topo.hyb[atom] == Hyb.sp2 and topo.info.atom_ring_count[atom] > 0;
}

fn totalHs(mol: *const Mol, atom: AtomIdx) u32 {
    var count: u32 = mol.atoms.items[atom].totalHs();
    for (mol.bondsOf(atom)) |bi| {
        if (mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == 1) count += 1;
    }
    return count;
}

fn hasCarbonNeighbor(mol: *const Mol, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == 6) return true;
    }
    return false;
}

fn isCarbonyl(mol: *const Mol, atom: AtomIdx) bool {
    if (mol.atoms.items[atom].atomic_num != 6 or mol.degree(atom) < 3) return false;
    for (mol.bondsOf(atom)) |bi| {
        const z = mol.atoms.items[mol.neighbor(atom, bi)].atomic_num;
        if ((z == 8 or z == 7) and mol.bonds.items[bi].order == .double) return true;
    }
    return false;
}

/// `a1 - a2(N-H or O) - a3(C) = a4(O or N)`: the torsion of a secondary
/// amide or an ester.
fn amideEster14(mol: *const Mol, b1: BondIdx, b3: BondIdx, a2: AtomIdx, a3: AtomIdx, a4: AtomIdx) bool {
    const z2 = mol.atoms.items[a2].atomic_num;
    const z3 = mol.atoms.items[a3].atomic_num;
    const z4 = mol.atoms.items[a4].atomic_num;
    return z3 == 6 and mol.bonds.items[b3].order == .double and (z4 == 8 or z4 == 7) and
        mol.bonds.items[b1].order == .single and
        (z2 == 8 or (z2 == 7 and totalHs(mol, a2) == 1)) and
        (hasCarbonNeighbor(mol, a3) or z2 == 8);
}

/// The same with the other substituent of the carbonyl carbon as `a4`.
fn amideEster15(mol: *const Mol, b1: BondIdx, b3: BondIdx, a2: AtomIdx, a3: AtomIdx) bool {
    const z2 = mol.atoms.items[a2].atomic_num;
    if (!(z2 == 8 or (z2 == 7 and totalHs(mol, a2) == 1))) return false;
    if (mol.bonds.items[b1].order != .single) return false;
    if (mol.atoms.items[a3].atomic_num != 6 or mol.bonds.items[b3].order != .single or !isCarbonyl(mol, a3)) return false;
    return hasCarbonNeighbor(mol, a3) or z2 == 8;
}

fn isAmideH(mol: *const Mol, h: AtomIdx, n: AtomIdx) bool {
    return mol.atoms.items[h].atomic_num == 1 and mol.atoms.items[n].atomic_num == 7 and
        mol.degree(n) == 3 and totalHs(mol, n) == 1;
}

const Torsion = union(enum) {
    cis,
    trans,
    /// Anything from cis to trans.
    flexible,
    /// From cis up to this angle.
    limited: f64,
    /// Between these two angles.
    between: [2]f64,
    /// This angle exactly.
    fixed: f64,
};

/// How much the torsions are restricted. Bounds that turn out to contradict
/// each other, or that no attempt satisfies, are built again one step
/// looser.
pub const Tier = enum {
    /// As `standard`, and saturated six-membered rings are chairs and
    /// single bonds between sp3 atoms outside rings staggered.
    chair,
    /// Planar ring systems, small rings, secondary amides and esters.
    standard,
    /// Only double bonds with a stereo mark.
    relaxed,
};

/// Whether `a1` and `a4` are on the same side of the stereo double bond
/// `b2`, or null when the bond has no mark.
fn stereoOf(mol: *const Mol, b2: BondIdx, a1: AtomIdx, a4: AtomIdx) ?bool {
    const b = mol.bonds.items[b2];
    if (b.stereo == .none) return null;
    var cis = b.stereo == .cis;
    // `stereo_atoms[0]` is attached to `begin`.
    const begin_ref = b.stereo_atoms[0];
    const end_ref = b.stereo_atoms[1];
    const at_begin = if (mol.bondBetween(a1, b.begin) != null and a1 != b.end) a1 else a4;
    const at_end = if (at_begin == a1) a4 else a1;
    if (at_begin != begin_ref) cis = !cis;
    if (at_end != end_ref) cis = !cis;
    return cis;
}

/// The torsion `a1 - a2 - a3 - a4` outside the case where all four atoms
/// follow each other in one ring.
fn chainTorsion(topo: *const Topology, b1: BondIdx, b2: BondIdx, b3: BondIdx, a1: AtomIdx, a2: AtomIdx, a3: AtomIdx, a4: AtomIdx, tier: Tier) Torsion {
    const mol = topo.mol;
    const bond2 = mol.bonds.items[b2];
    if (stereoOf(mol, b2, a1, a4)) |cis| return if (cis) .cis else .trans;
    if (tier == .relaxed) return .flexible;

    // A bond between two sp2 atoms in a ring of up to eight atoms: the ring
    // is flat there, so what is attached lies in its plane.
    const ring = topo.bond_ring[b2];
    if (ring != Topology.none and topo.hyb[a2] == Hyb.sp2 and topo.hyb[a3] == Hyb.sp2 and
        topo.info.atom_rings[ring].len <= 8 and mol.degree(a2) <= 3 and mol.degree(a3) <= 3)
    {
        const atoms = topo.info.atom_rings[ring];
        const in1 = std.mem.indexOfScalar(AtomIdx, atoms, a1) != null;
        const in4 = std.mem.indexOfScalar(AtomIdx, atoms, a4) != null;
        return if (in1 == in4) .cis else .trans;
    }
    if (bond2.order == .single and ring == Topology.none) {
        const m = mol.atoms.items;
        if (m[a2].atomic_num == 16 and m[a3].atomic_num == 16 and mol.degree(a2) == 2 and mol.degree(a3) == 2) {
            return .{ .fixed = pi / 2.0 };
        }
        // Secondary amides and esters: trans amide, Z ester.
        if (amideEster14(mol, b1, b3, a2, a3, a4) or amideEster14(mol, b3, b1, a3, a2, a1)) {
            return if (isAmideH(mol, a1, a2) or isAmideH(mol, a4, a3)) .trans else .cis;
        }
        if (amideEster15(mol, b1, b3, a2, a3) or amideEster15(mol, b3, b1, a3, a2)) {
            return if (isAmideH(mol, a1, a2) or isAmideH(mol, a4, a3)) .cis else .trans;
        }
    }
    // Substituents on a single bond between sp3 atoms are staggered, never
    // eclipsed: outside rings, and on the bonds of a chair.
    if (tier == .chair and (bond2.order == .single or bond2.order == .dative) and
        topo.hyb[a2] == Hyb.sp3 and topo.hyb[a3] == Hyb.sp3 and
        (ring == Topology.none or (topo.chair_ring[ring] and !topo.info.bond_in_ring[b1] and !topo.info.bond_in_ring[b3])))
    {
        return .{ .between = .{ 50.0 * pi / 180.0, pi } };
    }
    return .flexible;
}

/// The torsion of four atoms that follow each other in a ring of `size`.
fn ringTorsion(topo: *const Topology, ring: u32, b2: BondIdx, a1: AtomIdx, a2: AtomIdx, a3: AtomIdx, a4: AtomIdx, tier: Tier) Torsion {
    const size = topo.info.atom_rings[ring].len;
    if (stereoOf(topo.mol, b2, a1, a4)) |cis| return if (cis) .cis else .trans;
    if (tier == .relaxed) return .flexible;
    if (size <= 8 and topo.hyb[a2] == Hyb.sp2 and topo.hyb[a3] == Hyb.sp2) return .cis;
    // A chair (or, next to sp2 atoms, a half-chair) has its torsions about
    // bonds between sp3 atoms near 55 degrees; boats and twist-boats, which
    // random distances produce far more often, have smaller ones.
    if (tier == .chair and topo.chair_ring[ring] and topo.hyb[a2] == Hyb.sp3 and topo.hyb[a3] == Hyb.sp3) {
        return .{ .between = .{ 42.0 * pi / 180.0, 66.0 * pi / 180.0 } };
    }
    return switch (size) {
        0...4 => .{ .limited = 30.0 * pi / 180.0 },
        5 => .{ .limited = 45.0 * pi / 180.0 },
        6 => .{ .limited = 65.0 * pi / 180.0 },
        7 => .{ .limited = 90.0 * pi / 180.0 },
        8 => .{ .limited = 105.0 * pi / 180.0 },
        else => .flexible,
    };
}

/// The atoms of one fragment and how to find them.
const Fragment = struct {
    /// Whole-molecule index of each atom of the fragment.
    atoms: []AtomIdx,
    /// Fragment index of each atom of the molecule (`Topology.none` for
    /// atoms of other fragments).
    local: []u32,
};

/// An atom whose angles the hybridization does not give: five or more
/// neighbours, or three or four with a hybridization other than sp, sp2 or
/// sp3 (metal centres, hypervalent main-group atoms). Distances across it
/// get wide bounds.
fn isCoordinationCentre(topo: *const Topology, atom: AtomIdx) bool {
    const deg = topo.mol.degree(atom);
    const hyb = topo.hyb[atom];
    return deg >= 5 or (hyb != Hyb.sp and hyb != Hyb.sp2 and hyb != Hyb.sp3 and deg > 2);
}

fn set14(topo: *const Topology, frag: *const Fragment, bounds: *const Bounds, b1: BondIdx, b2: BondIdx, b3: BondIdx, a1: AtomIdx, a2: AtomIdx, a3: AtomIdx, a4: AtomIdx, torsion: Torsion) void {
    const l1 = frag.local[a1];
    const l4 = frag.local[a4];
    const d1 = topo.bond_length[b1];
    const d2 = topo.bond_length[b2];
    const d3 = topo.bond_length[b3];
    const ang12 = topo.angle(a2, topo.position(a2, b1), topo.position(a2, b2)).*;
    const ang23 = topo.angle(a3, topo.position(a3, b2), topo.position(a3, b3)).*;
    const loose2 = isCoordinationCentre(topo, a2);
    const loose3 = isCoordinationCentre(topo, a3);
    if (loose2 or loose3) {
        // The angle at a coordination centre is anything from 80 degrees
        // to straight, and so is the range of this distance.
        const wide = [2]f64{ 80.0 * pi / 180.0, pi };
        const angles2: []const f64 = if (loose2) &wide else &.{ang12};
        const angles3: []const f64 = if (loose3) &wide else &.{ang23};
        var lo = std.math.inf(f64);
        var hi: f64 = 0.0;
        for (angles2) |x| {
            for (angles3) |y| {
                lo = @min(lo, compute14(d1, d2, d3, x, y, 0.0));
                hi = @max(hi, compute14(d1, d2, d3, x, y, pi));
            }
        }
        bounds.widen(l1, l4, @max(lo - gen_dist_tol, 2.0 * dist12_delta), hi + gen_dist_tol);
        return;
    }
    const cis = compute14(d1, d2, d3, ang12, ang23, 0.0);
    const trans = compute14(d1, d2, d3, ang12, ang23, pi);
    var lb: f64 = undefined;
    var ub: f64 = undefined;
    switch (torsion) {
        .cis => {
            lb = cis - gen_dist_tol;
            ub = cis + gen_dist_tol;
        },
        .trans => {
            lb = trans - gen_dist_tol;
            ub = trans + gen_dist_tol;
        },
        .flexible => {
            lb = cis - gen_dist_tol;
            ub = trans + gen_dist_tol;
        },
        .limited => |tau| {
            lb = cis - gen_dist_tol;
            ub = compute14(d1, d2, d3, ang12, ang23, tau) + gen_dist_tol;
        },
        .between => |range| {
            lb = compute14(d1, d2, d3, ang12, ang23, range[0]);
            ub = compute14(d1, d2, d3, ang12, ang23, range[1]) + gen_dist_tol;
        },
        .fixed => |tau| {
            const d = compute14(d1, d2, d3, ang12, ang23, tau);
            lb = d - gen_dist_tol;
            ub = d + gen_dist_tol;
        },
    }
    if (lb < 2.0 * dist12_delta) lb = 2.0 * dist12_delta;
    if (ub <= lb) ub = lb + gen_dist_tol;
    bounds.widen(l1, l4, lb, ub);
}

/// Fills and smooths the bounds matrix of a fragment; `tier` says how far
/// torsions are restricted. With `.relaxed`, only
/// marked double bonds restrict a torsion. Returns false when the bounds
/// contradict each other.
fn buildBounds(arena: Allocator, topo: *const Topology, frag: *const Fragment, bounds: *Bounds, tier: Tier, smooth: bool) Allocator.Error!bool {
    const mol = topo.mol;
    const n = frag.atoms.len;
    for (0..n) |i| {
        for (0..n) |j| bounds.v[i * n + j] = if (i < j) max_upper else 0.0;
    }
    const kind = bounds.kind;
    @memset(kind, 0);

    // 1-2.
    for (mol.bonds.items, 0..) |b, bi| {
        const i = frag.local[b.begin];
        if (i == Topology.none) continue;
        const j = frag.local[b.end];
        var squish: f64 = 0.0;
        // Room for the large atoms of conjugated five-membered rings.
        if (topo.conjugated[bi] and (mol.atoms.items[b.begin].atomic_num > 10 or mol.atoms.items[b.end].atomic_num > 10) and
            bondInRingOfSize(topo.info, @intCast(bi), 5)) squish = 0.2;
        bounds.upper(i, j).* = topo.bond_length[bi] + squish + dist12_delta;
        bounds.lower(i, j).* = topo.bond_length[bi] - squish - dist12_delta;
        kind[i * n + j] = 1;
        kind[j * n + i] = 1;
    }

    // 1-3.
    for (frag.atoms) |a| {
        const nbrs = mol.bondsOf(a);
        const deg = nbrs.len;
        const loose = isCoordinationCentre(topo, a);
        for (0..deg) |x| {
            for (0..x) |y| {
                const p = mol.neighbor(a, nbrs[x]);
                const q = mol.neighbor(a, nbrs[y]);
                const i = frag.local[p];
                const j = frag.local[q];
                if (kind[i * n + j] == 1) continue;
                const up1 = bounds.upper(frag.local[a], i).*;
                const up2 = bounds.upper(frag.local[a], j).*;
                const lo1 = bounds.lower(frag.local[a], i).*;
                const lo2 = bounds.lower(frag.local[a], j).*;
                var dl: f64 = undefined;
                var du: f64 = undefined;
                if (loose) {
                    // Coordination spheres: anything from a right angle to
                    // opposite positions.
                    dl = compute13(lo1, lo2, 80.0 * pi / 180.0);
                    du = up1 + up2;
                } else {
                    var tol: f64 = angle_delta;
                    if (isLargerSp2(topo, p)) tol *= 2.0;
                    if (isLargerSp2(topo, a)) tol *= 2.0;
                    if (isLargerSp2(topo, q)) tol *= 2.0;
                    const ang = topo.angle(a, x, y).*;
                    var ang_l = ang - tol;
                    var ang_u = ang + tol;
                    if (ang + tol >= pi) {
                        ang_l = pi - tol;
                        ang_u = pi;
                    } else if (ang - tol <= 0.0) {
                        ang_l = 0.0;
                        ang_u = tol;
                    }
                    dl = compute13(lo1, lo2, ang_l);
                    du = compute13(up1, up2, ang_u);
                }
                if (du <= dl) du = dl + dist12_delta;
                bounds.widen(i, j, dl, du);
                kind[i * n + j] = 2;
                kind[j * n + i] = 2;
            }
        }
    }

    // 1-4 inside rings: paths of four atoms that follow each other in a
    // ring, smallest ring first.
    const nb: u64 = mol.numBonds();
    var done: std.AutoHashMapUnmanaged(u64, void) = .empty;
    for (topo.ring_order) |r| {
        const ring = topo.info.atom_rings[r];
        const ring_bonds = topo.info.bond_rings[r];
        const size = ring.len;
        if (size < 4 or frag.local[ring[0]] == Topology.none) continue;
        for (0..size) |i| {
            const a1 = ring[i];
            const a2 = ring[(i + 1) % size];
            const a3 = ring[(i + 2) % size];
            const a4 = ring[(i + 3) % size];
            const b1 = ring_bonds[i];
            const b2 = ring_bonds[(i + 1) % size];
            const b3 = ring_bonds[(i + 2) % size];
            const key = pathKey(b1, b2, b3, nb);
            if (done.contains(key)) continue;
            try done.put(arena, key, {});
            const li = frag.local[a1];
            const lj = frag.local[a4];
            if (a1 == a4 or kind[li * n + lj] == 1 or kind[li * n + lj] == 2) continue;
            set14(topo, frag, bounds, b1, b2, b3, a1, a2, a3, a4, ringTorsion(topo, r, b2, a1, a2, a3, a4, tier));
            kind[li * n + lj] = 3;
            kind[lj * n + li] = 3;
        }
    }
    // The other 1-4 paths.
    for (mol.bonds.items, 0..) |bond2, bi2| {
        const b2: BondIdx = @intCast(bi2);
        const a2 = bond2.begin;
        const a3 = bond2.end;
        if (frag.local[a2] == Topology.none) continue;
        for (mol.bondsOf(a2)) |b1| {
            if (b1 == b2) continue;
            const a1 = mol.neighbor(a2, b1);
            for (mol.bondsOf(a3)) |b3| {
                if (b3 == b2) continue;
                const a4 = mol.neighbor(a3, b3);
                if (a4 == a1) continue;
                if (done.contains(pathKey(b1, b2, b3, nb))) continue;
                const li = frag.local[a1];
                const lj = frag.local[a4];
                if (kind[li * n + lj] == 1 or kind[li * n + lj] == 2) continue;
                set14(topo, frag, bounds, b1, b2, b3, a1, a2, a3, a4, chainTorsion(topo, b1, b2, b3, a1, a2, a3, a4, tier));
                kind[li * n + lj] = 3;
                kind[lj * n + li] = 3;
            }
        }
    }

    // Lower bounds from van der Waals radii for everything further apart.
    const depth = try arena.alloc(u8, n);
    var queue: std.ArrayList(u32) = .empty;
    const donor_h = try arena.alloc(bool, n);
    const acceptor = try arena.alloc(bool, n);
    for (frag.atoms, 0..) |a, i| {
        const z = mol.atoms.items[a].atomic_num;
        acceptor[i] = z == 7 or z == 8;
        donor_h[i] = false;
        if (z == 1) {
            for (mol.bondsOf(a)) |bi| {
                const zn = mol.atoms.items[mol.neighbor(a, bi)].atomic_num;
                if (zn == 7 or zn == 8) donor_h[i] = true;
            }
        }
    }
    for (0..n) |i| {
        // Topological distances up to five bonds.
        @memset(depth, 255);
        depth[i] = 0;
        queue.clearRetainingCapacity();
        try queue.append(arena, @intCast(i));
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const cur = queue.items[head];
            if (depth[cur] == 5) continue;
            for (mol.bondsOf(frag.atoms[cur])) |bi| {
                const o = frag.local[mol.neighbor(frag.atoms[cur], bi)];
                if (depth[o] != 255) continue;
                depth[o] = depth[cur] + 1;
                try queue.append(arena, o);
            }
        }
        const vw1: f64 = element.get(mol.atoms.items[frag.atoms[i]].atomic_num).rvdw;
        for (0..i) |j| {
            if (bounds.lower(i, j).* >= dist12_delta) continue;
            const vw2: f64 = element.get(mol.atoms.items[frag.atoms[j]].atomic_num).rvdw;
            const lo = bounds.lower(i, j);
            if ((donor_h[i] and acceptor[j]) or (acceptor[i] and donor_h[j])) {
                lo.* = h_bond_length;
            } else if (depth[j] == 4) {
                lo.* = vdw_scale_15 * (vw1 + vw2);
            } else if (depth[j] == 5) {
                lo.* = (vdw_scale_15 + 0.5 * (1.0 - vdw_scale_15)) * (vw1 + vw2);
            } else {
                lo.* = vw1 + vw2;
            }
        }
    }
    if (!smooth) return true;
    return triangleSmooth(bounds, 0.0);
}

fn pathKey(b1: BondIdx, b2: BondIdx, b3: BondIdx, nb: u64) u64 {
    const lo: u64 = @min(b1, b3);
    const hi: u64 = @max(b1, b3);
    return (lo * nb + b2) * nb + hi;
}

fn bondInRingOfSize(info: *const rings.RingInfo, bond: BondIdx, size: usize) bool {
    if (!info.bond_in_ring[bond]) return false;
    for (info.bond_rings) |ring| {
        if (ring.len != size) continue;
        if (std.mem.indexOfScalar(BondIdx, ring, bond) != null) return true;
    }
    return false;
}

/// RDKit's `triangleSmoothBounds`: tightens upper bounds with the triangle
/// inequality and lower bounds with its inverse. False when a lower bound
/// ends up above its upper bound.
fn triangleSmooth(bounds: *Bounds, tol: f64) bool {
    const n = bounds.n;
    if (n < 2) return true;
    for (0..n) |k| {
        for (0..n - 1) |i| {
            if (i == k) continue;
            const u_ik = bounds.upper(i, k).*;
            const l_ik = bounds.lower(i, k).*;
            for (i + 1..n) |j| {
                if (j == k) continue;
                const u_kj = bounds.upper(j, k).*;
                const sum = u_ik + u_kj;
                // i < j: the upper bound is at [i][j], the lower at [j][i].
                const up = &bounds.v[i * n + j];
                const lo = &bounds.v[j * n + i];
                if (up.* > sum) up.* = sum;
                const diff1 = l_ik - u_kj;
                const diff2 = bounds.lower(j, k).* - u_ik;
                if (lo.* < diff1) {
                    lo.* = diff1;
                } else if (lo.* < diff2) {
                    lo.* = diff2;
                }
                if (tol > 0.0 and (lo.* - up.*) / lo.* > 0.0 and (lo.* - up.*) / lo.* < tol) {
                    up.* = lo.*;
                } else if (lo.* - up.* > 0.0) {
                    return false;
                }
            }
        }
    }
    return true;
}

/// The error function of distance geometry in `dim` dimensions (3 or 4):
/// violations of the distance bounds, of the signed volumes, and the size
/// of the fourth coordinate.
const DistanceField = struct {
    dim: usize,
    bounds: *const Bounds,
    /// `relative`: the error function of RDKit's distance geometry, each
    /// violation relative to its bound. `harmonic`: violations in angstroms,
    /// squared, with bonds and angles held much more firmly than the rest;
    /// what RDKit's 3D stage does with distance constraints.
    mode: enum { relative, harmonic } = .relative,
    volumes: []const VolumeSet,
    volume_weight: f64,
    fourth_dim_weight: f64,
    /// Torsion restraints; three dimensions only.
    torsions: []const TorsionSet = &.{},
    torsion_weight: f64 = 0.0,
    /// Hand the minimizer the gradient scaled down, as RDKit does.
    scale_gradient: bool = true,
    /// Extra points that stand for the centroids of atoms
    /// (`BoundsMatrix.addCentroid`): point `first_centroid + k` is pulled to
    /// the centroid of `centroids[k]`. Its distances to those atoms alone
    /// leave it free to move off the centre (out of the plane of a ring by
    /// a third of an Angstrom), and a distance given to the point is meant
    /// for the centre.
    centroids: []const []const AtomIdx = &.{},
    first_centroid: usize = 0,
    centroid_weight: f64 = 0.0,

    /// The centroid of the atoms of extra point `k`, in `dim` dimensions.
    fn centroidOffset(self: *const DistanceField, pos: []const f64, k: usize) [4]f64 {
        const d = self.dim;
        const p = self.first_centroid + k;
        var off: [4]f64 = .{ 0, 0, 0, 0 };
        const w = 1.0 / @as(f64, @floatFromInt(self.centroids[k].len));
        for (self.centroids[k]) |a| {
            for (0..d) |x| off[x] -= w * pos[a * d + x];
        }
        for (0..d) |x| off[x] += pos[p * d + x];
        return off;
    }

    fn torsionPoints(pos: []const f64, set: TorsionSet) [4][3]f64 {
        var p: [4][3]f64 = undefined;
        for (0..4) |x| p[x] = pos[set.idx[x] * 3 ..][0..3].*;
        return p;
    }

    /// A torsion restraint is quadratic up to this far (radians) outside its
    /// range and linear beyond, so that its force stays bounded: a torsion
    /// far from its target must not be able to buy its way out by
    /// straightening one of its angles, where it is undefined.
    const torsion_linear_from = 0.5;

    /// How far a torsion is outside its allowed range, signed.
    fn torsionExcess(tau: f64, set: TorsionSet) f64 {
        const d = angleDifference(tau, set.target);
        if (d > set.tolerance) return d - set.tolerance;
        if (d < -set.tolerance) return d + set.tolerance;
        return 0.0;
    }

    fn volume(self: *const DistanceField, pos: []const f64, set: VolumeSet) struct { v: f64, v1: [3]f64, v2: [3]f64, v3: [3]f64 } {
        const d = self.dim;
        var v1: [3]f64 = undefined;
        var v2: [3]f64 = undefined;
        var v3: [3]f64 = undefined;
        for (0..3) |x| {
            v1[x] = pos[set.idx[0] * d + x] - pos[set.idx[3] * d + x];
            v2[x] = pos[set.idx[1] * d + x] - pos[set.idx[3] * d + x];
            v3[x] = pos[set.idx[2] * d + x] - pos[set.idx[3] * d + x];
        }
        const c = cross3(v2, v3);
        return .{ .v = dot3(v1, c), .v1 = v1, .v2 = v2, .v3 = v3 };
    }

    pub fn energy(self: *const DistanceField, pos: []const f64) f64 {
        return switch (self.dim) {
            inline 3, 4 => |d| self.energyIn(d, pos),
            else => unreachable,
        };
    }

    /// `energy` with the dimension known at compile time.
    fn energyIn(self: *const DistanceField, comptime d: usize, pos: []const f64) f64 {
        std.debug.assert(d == self.dim);
        const n = self.bounds.n;
        var e: f64 = 0;
        for (1..n) |i| {
            for (0..i) |j| {
                var d2: f64 = 0;
                for (0..d) |x| {
                    const diff = pos[i * d + x] - pos[j * d + x];
                    d2 += diff * diff;
                }
                const ub = self.bounds.v[j * n + i];
                const lb = self.bounds.v[i * n + j];
                const ub2 = ub * ub;
                const lb2 = lb * lb;
                if (self.mode == .harmonic) {
                    if (d2 > ub2 or d2 < lb2) {
                        const dist = @sqrt(d2);
                        const off = if (d2 > ub2) dist - ub else lb - dist;
                        e += harmonicWeight(self.bounds.kind[i * n + j]) * off * off;
                    }
                    continue;
                }
                var val: f64 = 0;
                if (d2 > ub2) {
                    val = d2 / ub2 - 1.0;
                } else if (d2 < lb2) {
                    val = 2.0 * lb2 / (lb2 + d2) - 1.0;
                }
                if (val > 0.0) e += val * val;
            }
        }
        for (self.volumes) |set| {
            const vol = self.volume(pos, set).v;
            if (vol < set.lower) {
                e += self.volume_weight * (vol - set.lower) * (vol - set.lower);
            } else if (vol > set.upper) {
                e += self.volume_weight * (vol - set.upper) * (vol - set.upper);
            }
        }
        for (0..self.centroids.len) |k| {
            const off = self.centroidOffset(pos, k);
            for (0..d) |x| e += self.centroid_weight * off[x] * off[x];
        }
        if (d == 4) {
            for (0..n) |i| e += self.fourth_dim_weight * pos[i * 4 + 3] * pos[i * 4 + 3];
        } else {
            for (self.torsions) |set| {
                const excess = @abs(torsionExcess(torsionWithGradient(torsionPoints(pos, set)).tau, set));
                e += self.torsion_weight * (if (excess <= torsion_linear_from) excess * excess else torsion_linear_from * (2.0 * excess - torsion_linear_from));
            }
        }
        return e;
    }

    pub fn gradient(self: *const DistanceField, pos: []const f64, grad: []f64) f64 {
        return switch (self.dim) {
            inline 3, 4 => |d| self.gradientIn(d, pos, grad),
            else => unreachable,
        };
    }

    /// `gradient` with the dimension known at compile time.
    fn gradientIn(self: *const DistanceField, comptime d: usize, pos: []const f64, grad: []f64) f64 {
        std.debug.assert(d == self.dim);
        const n = self.bounds.n;
        @memset(grad, 0);
        for (1..n) |i| {
            for (0..i) |j| {
                var d2: f64 = 0;
                for (0..d) |x| {
                    const diff = pos[i * d + x] - pos[j * d + x];
                    d2 += diff * diff;
                }
                const ub = self.bounds.v[j * n + i];
                const lb = self.bounds.v[i * n + j];
                const ub2 = ub * ub;
                const lb2 = lb * lb;
                // dE/d(d^2)
                var pre: f64 = undefined;
                if (self.mode == .harmonic) {
                    if (!(d2 > ub2 or d2 < lb2)) continue;
                    const dist = @max(@sqrt(d2), 1e-8);
                    const off = if (d2 > ub2) dist - ub else dist - lb;
                    pre = harmonicWeight(self.bounds.kind[i * n + j]) * off / dist;
                } else if (d2 > ub2) {
                    pre = 2.0 * (d2 / ub2 - 1.0) / ub2;
                } else if (d2 < lb2) {
                    const s = lb2 + d2;
                    pre = -4.0 * lb2 * (2.0 * lb2 / s - 1.0) / (s * s);
                } else continue;
                for (0..d) |x| {
                    const g = 2.0 * pre * (pos[i * d + x] - pos[j * d + x]);
                    grad[i * d + x] += g;
                    grad[j * d + x] -= g;
                }
            }
        }
        for (self.volumes) |set| {
            const r = self.volume(pos, set);
            var pre: f64 = undefined;
            if (r.v < set.lower) {
                pre = 2.0 * self.volume_weight * (r.v - set.lower);
            } else if (r.v > set.upper) {
                pre = 2.0 * self.volume_weight * (r.v - set.upper);
            } else continue;
            const g1 = cross3(r.v2, r.v3);
            const g2 = cross3(r.v3, r.v1);
            const g3 = cross3(r.v1, r.v2);
            for (0..3) |x| {
                grad[set.idx[0] * d + x] += pre * g1[x];
                grad[set.idx[1] * d + x] += pre * g2[x];
                grad[set.idx[2] * d + x] += pre * g3[x];
                grad[set.idx[3] * d + x] -= pre * (g1[x] + g2[x] + g3[x]);
            }
        }
        for (self.centroids, 0..) |atoms, k| {
            const off = self.centroidOffset(pos, k);
            const p = self.first_centroid + k;
            const w = 1.0 / @as(f64, @floatFromInt(atoms.len));
            for (0..d) |x| {
                const g = 2.0 * self.centroid_weight * off[x];
                grad[p * d + x] += g;
                for (atoms) |a| grad[a * d + x] -= w * g;
            }
        }
        if (d == 4) {
            for (0..n) |i| grad[i * 4 + 3] += 2.0 * self.fourth_dim_weight * pos[i * 4 + 3];
        } else {
            for (self.torsions) |set| {
                const t = torsionWithGradient(torsionPoints(pos, set));
                const excess = torsionExcess(t.tau, set);
                if (excess == 0.0) continue;
                const pre = 2.0 * self.torsion_weight * std.math.clamp(excess, -torsion_linear_from, torsion_linear_from);
                for (0..4) |a| {
                    for (0..3) |x| grad[set.idx[a] * 3 + x] += pre * t.grad[a][x];
                }
            }
        }
        if (!self.scale_gradient) return 1.0;
        return bfgs.scaleGradient(grad);
    }
};

/// Weight of the pull of an extra point to the centroid of its atoms in the
/// 4D stage (per square Angstrom; the distance terms there are relative).
const centroid_weight_4d = 10.0;

/// Force constants of the 3D stage: 100 for bonds and angles, as RDKit
/// holds its known distances, less for torsions and the rest.
fn harmonicWeight(kind: u8) f64 {
    return switch (kind) {
        1, 2, kind_restrained => 100.0,
        3 => 30.0,
        else => 10.0,
    };
}

/// RDKit's force constants of the sequential ETKDG (`ETKDGForceConsts::SEQ`)
/// and of `construct3DForceField`.
const etk_known_dist_tol = 0.01;
const etk_known_dist_k = 100.0;
const etk_bounds_k = 10.0;
const etk_angle_k = 1.0;
const etk_improper_scale = 10.0;
/// The improper-only check field (`construct3DImproperForceField`).
const etk_check_scale = 10.0;
const etk_planarity_tolerance = 0.7;

/// RDKit's 3D force field of ETKDG (`construct3DForceField`): torsion terms,
/// UFF inversions at sp2 centres, bonds and angles held at their current
/// lengths (angles at improper centres within their bounds, linear ones
/// straight), every other pair within its bounds. With `check`, only the
/// inversions and the linear angles, at RDKit's check constants
/// (`construct3DImproperForceField`).
const EtkField = struct {
    torsions: []const embed_torsions.Term,
    inversions: []const uff.InversionTerm,
    distances: []const Restraint,
    linear: []const [3]u32,
    angle_k: f64,

    const Restraint = struct { i: u32, j: u32, lo: f64, hi: f64, k: f64 };

    fn init(arena: Allocator, bounds: *const Bounds, etk: *const Etk, pos: []const f64, check: bool) Allocator.Error!EtkField {
        const n = bounds.n;
        const scale: f64 = if (check) etk_check_scale else etk_improper_scale;
        var inversions: std.ArrayList(uff.InversionTerm) = .empty;
        const centre = try arena.alloc(bool, n);
        @memset(centre, false);
        for (etk.impropers) |imp| {
            const c = uff.inversionCoefficients(imp.atomic_num, imp.bound_to_sp2_o);
            const a = imp.atoms;
            // RDKit's three permutations: (0, 2, 3), (0, 3, 2), (2, 3, 0).
            const perms = [3][3]u32{ .{ a[0], a[2], a[3] }, .{ a[0], a[3], a[2] }, .{ a[2], a[3], a[0] } };
            for (perms) |p| {
                try inversions.append(arena, .{ .i = p[0], .j = a[1], .k = p[1], .l = p[2], .force = c.force * scale, .c0 = c.c0, .c1 = c.c1, .c2 = c.c2 });
            }
            centre[a[1]] = true;
        }
        var linear: std.ArrayList([3]u32) = .empty;
        for (etk.angles) |ang| {
            if (ang.linear) try linear.append(arena, ang.idx);
        }
        if (check) return .{ .torsions = &.{}, .inversions = inversions.items, .distances = &.{}, .linear = linear.items, .angle_k = etk_check_scale };

        // Pairs restrained so far; the rest get their bounds.
        const paired = try arena.alloc(bool, n * n);
        @memset(paired, false);
        const mark = struct {
            fn f(p: []bool, nn: usize, i: u32, j: u32) void {
                p[@min(i, j) * nn + @max(i, j)] = true;
            }
        }.f;
        var torsions: std.ArrayList(embed_torsions.Term) = .empty;
        const done_bond = try arena.alloc(bool, n * n);
        @memset(done_bond, false);
        for (etk.torsions) |t| {
            const key = @min(t.atoms[1], t.atoms[2]) * n + @max(t.atoms[1], t.atoms[2]);
            if (done_bond[key]) continue;
            done_bond[key] = true;
            mark(paired, n, t.atoms[0], t.atoms[3]);
            try torsions.append(arena, t);
        }
        var distances: std.ArrayList(Restraint) = .empty;
        for (etk.bonds) |b| {
            mark(paired, n, b[0], b[1]);
            const d = dist3(pos, b[0], b[1]);
            try distances.append(arena, .{ .i = b[0], .j = b[1], .lo = d - etk_known_dist_tol, .hi = d + etk_known_dist_tol, .k = etk_known_dist_k });
        }
        for (etk.angles) |ang| {
            const i = ang.idx[0];
            const k = ang.idx[2];
            mark(paired, n, i, k);
            if (ang.linear) continue;
            if (centre[ang.idx[1]]) {
                try distances.append(arena, .{ .i = i, .j = k, .lo = bounds.lower(i, k).*, .hi = bounds.upper(i, k).*, .k = etk_known_dist_k });
            } else {
                const d = dist3(pos, i, k);
                try distances.append(arena, .{ .i = i, .j = k, .lo = d - etk_known_dist_tol, .hi = d + etk_known_dist_tol, .k = etk_known_dist_k });
            }
        }
        for (1..n) |i| {
            for (0..i) |j| {
                if (paired[j * n + i]) continue;
                try distances.append(arena, .{ .i = @intCast(i), .j = @intCast(j), .lo = bounds.lower(i, j).*, .hi = bounds.upper(i, j).*, .k = etk_bounds_k });
            }
        }
        return .{ .torsions = torsions.items, .inversions = inversions.items, .distances = distances.items, .linear = linear.items, .angle_k = etk_angle_k };
    }

    fn dist3(pos: []const f64, i: u32, j: u32) f64 {
        const d = sub3(pos[i * 3 ..][0..3].*, pos[j * 3 ..][0..3].*);
        return @sqrt(dot3(d, d));
    }

    fn torsionEnergy(t: embed_torsions.Term, tau: f64) f64 {
        var e: f64 = 0;
        for (0..6) |m| {
            if (t.v[m] == 0) continue;
            const s: f64 = @floatFromInt(t.signs[m]);
            e += t.v[m] * (1.0 + s * dm.cos(@as(f64, @floatFromInt(m + 1)) * tau));
        }
        return e;
    }

    fn torsionSlope(t: embed_torsions.Term, tau: f64) f64 {
        var g: f64 = 0;
        for (0..6) |m| {
            if (t.v[m] == 0) continue;
            const s: f64 = @floatFromInt(t.signs[m]);
            const mf: f64 = @floatFromInt(m + 1);
            g -= t.v[m] * s * mf * dm.sin(mf * tau);
        }
        return g;
    }

    /// The angle at `idx[1]` in degrees, RDKit's way (lengths at least
    /// 1e-5 squared).
    fn angleDeg(pos: []const f64, idx: [3]u32) struct { deg: f64, r0: [3]f64, r1: [3]f64, l0: f64, l1: f64 } {
        const p = pos[idx[1] * 3 ..][0..3].*;
        const r0 = sub3(pos[idx[0] * 3 ..][0..3].*, p);
        const r1 = sub3(pos[idx[2] * 3 ..][0..3].*, p);
        const l0 = @max(1.0e-5, dot3(r0, r0));
        const l1 = @max(1.0e-5, dot3(r1, r1));
        const cos = std.math.clamp(dot3(r0, r1) / @sqrt(l0 * l1), -1.0, 1.0);
        return .{ .deg = std.math.acos(cos) * 180.0 / pi, .r0 = r0, .r1 = r1, .l0 = l0, .l1 = l1 };
    }

    pub fn energy(self: *const EtkField, pos: []const f64) f64 {
        var e: f64 = 0;
        for (self.torsions) |t| {
            e += torsionEnergy(t, torsionWithGradient(DistanceField.torsionPoints(pos, .{ .idx = t.atoms, .target = 0, .tolerance = 0 })).tau);
        }
        for (self.inversions) |x| e += uff.inversionEnergy(x, pos);
        for (self.distances) |r| {
            const d = dist3(pos, r.i, r.j);
            const off = if (d < r.lo) r.lo - d else if (d > r.hi) d - r.hi else continue;
            e += 0.5 * r.k * off * off;
        }
        for (self.linear) |idx| {
            const a = angleDeg(pos, idx);
            if (a.deg < 179.0) e += self.angle_k * (a.deg - 179.0) * (a.deg - 179.0);
        }
        return e;
    }

    pub fn gradient(self: *const EtkField, pos: []const f64, grad: []f64) f64 {
        @memset(grad, 0);
        for (self.torsions) |t| {
            const r = torsionWithGradient(DistanceField.torsionPoints(pos, .{ .idx = t.atoms, .target = 0, .tolerance = 0 }));
            const slope = torsionSlope(t, r.tau);
            for (0..4) |a| {
                for (0..3) |x| grad[t.atoms[a] * 3 + x] += slope * r.grad[a][x];
            }
        }
        for (self.inversions) |x| uff.inversionGradient(x, pos, grad);
        for (self.distances) |r| {
            const d = dist3(pos, r.i, r.j);
            const off = if (d < r.lo) d - r.lo else if (d > r.hi) d - r.hi else continue;
            const pre = r.k * off / @max(1.0e-8, d);
            for (0..3) |x| {
                const g = pre * (pos[r.i * 3 + x] - pos[r.j * 3 + x]);
                grad[r.i * 3 + x] += g;
                grad[r.j * 3 + x] -= g;
            }
        }
        for (self.linear) |idx| {
            const a = angleDeg(pos, idx);
            if (!(a.deg < 179.0)) continue;
            // RDKit's `AngleConstraintContribs::getGrad`.
            const de = 2.0 * (180.0 / pi) * self.angle_k * (a.deg - 179.0);
            const rp = cross3(a.r1, a.r0);
            const pre = de / @max(1.0e-5, @sqrt(dot3(rp, rp)));
            const t0 = -pre / a.l0;
            const t1 = pre / a.l1;
            const d0 = cross3(a.r0, rp);
            const d2 = cross3(a.r1, rp);
            for (0..3) |x| {
                grad[idx[0] * 3 + x] += d0[x] * t0;
                grad[idx[2] * 3 + x] += d2[x] * t1;
                grad[idx[1] * 3 + x] -= d0[x] * t0 + d2[x] * t1;
            }
        }
        return bfgs.scaleGradient(grad);
    }
};

/// RDKit's `minimizeWithExpTorsions`: one round of 300 steps in the ETKDG
/// field from the coordinates in `out` (three per atom), then the check
/// that sp2 centres are flat and triple bonds straight. False when that
/// check fails.
fn etkMinimize(arena: Allocator, bounds: *const Bounds, etk: *const Etk, out: []f64) Allocator.Error!bool {
    const field = try EtkField.init(arena, bounds, etk, out, false);
    if (field.energy(out) > 1e-5) {
        _ = try bfgs.minimize(arena, &field, out, .{ .max_iterations = 300, .gradient_tolerance = 1e-3 });
    }
    const check = try EtkField.init(arena, bounds, etk, out, true);
    return check.energy(out) <= @as(f64, @floatFromInt(etk.impropers.len + check.linear.len)) * etk_planarity_tolerance;
}

fn cross3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn dot3(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn sub3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn unit3(a: [3]f64) [3]f64 {
    const len = @sqrt(dot3(a, a));
    if (len == 0.0) return a;
    return .{ a[0] / len, a[1] / len, a[2] / len };
}

/// Minimizes until the minimizer reports convergence, in rounds of
/// `iterations` steps as RDKit does, with a cap on the rounds.
fn minimizeFully(arena: Allocator, field: *const DistanceField, pos: []f64, iterations: u32) Allocator.Error!void {
    if (field.energy(pos) <= 1e-5) return;
    var round: u32 = 0;
    while (round < 8) : (round += 1) {
        const result = try bfgs.minimize(arena, field, pos, .{ .max_iterations = iterations, .gradient_tolerance = 1e-3 });
        if (result.status != .max_iterations) return;
    }
}

/// Random distances within the bounds, turned into coordinates in four
/// dimensions through the metric matrix. False when that matrix cannot be
/// formed.
fn initialCoords(arena: Allocator, bounds: *const Bounds, rng: *Rng, pos: []f64) Allocator.Error!bool {
    const n = bounds.n;
    const dim = 4;
    const sq = try arena.alloc(f64, n * n);
    var sum_sq: f64 = 0;
    for (0..n) |i| sq[i * n + i] = 0;
    for (1..n) |i| {
        for (0..i) |j| {
            const ub = bounds.v[j * n + i];
            const lb = bounds.v[i * n + j];
            const d = lb + rng.uniform() * (ub - lb);
            sq[i * n + j] = d * d;
            sq[j * n + i] = d * d;
            sum_sq += d * d;
        }
    }
    const nf: f64 = @floatFromInt(n);
    sum_sq /= nf * nf;
    const d0 = try arena.alloc(f64, n);
    for (0..n) |i| {
        var acc: f64 = 0;
        for (0..n) |j| acc += sq[i * n + j];
        d0[i] = acc / nf - sum_sq;
        if (d0[i] < eigenvalue_tol and n > 3) return false;
    }
    const t = try arena.alloc(f64, n * n);
    for (0..n) |i| {
        for (0..n) |j| t[i * n + j] = 0.5 * (d0[i] + d0[j] - sq[i * n + j]);
    }

    // The largest eigenvalues by power iteration with deflation.
    const v = try arena.alloc(f64, n);
    const w = try arena.alloc(f64, n);
    const n_eigs = @min(dim, n);
    for (0..dim) |k| {
        var value: f64 = 0.0;
        if (k < n_eigs) {
            for (v) |*x| x.* = rng.uniform() + 0.1;
            var prev: f64 = 0;
            var it: u32 = 0;
            while (it < 1000) : (it += 1) {
                var norm: f64 = 0;
                for (0..n) |i| {
                    var acc: f64 = 0;
                    const row = t[i * n ..][0..n];
                    for (row, v) |a, b| acc += a * b;
                    w[i] = acc;
                    norm += acc * acc;
                }
                norm = @sqrt(norm);
                if (norm == 0.0) break;
                // Rayleigh quotient of the current vector.
                var rq: f64 = 0;
                for (v, w) |a, b| rq += a * b;
                for (v, w) |*a, b| a.* = b / norm;
                value = rq;
                if (it > 0 and @abs(rq - prev) < 1e-6 * @max(1.0, @abs(rq))) break;
                prev = rq;
            }
            var vv: f64 = 0;
            for (v) |a| vv += a * a;
            vv = @sqrt(vv);
            if (vv > 0) for (v) |*a| {
                a.* /= vv;
            };
            for (0..n) |i| {
                for (0..n) |j| t[i * n + j] -= value * v[i] * v[j];
            }
        }
        if (value > eigenvalue_tol) {
            const extent = @sqrt(value);
            for (0..n) |i| pos[i * dim + k] = extent * v[i];
        } else {
            // No extent left in this dimension: small random offsets.
            for (0..n) |i| pos[i * dim + k] = 1.0 - 2.0 * rng.uniform();
        }
    }
    return true;
}

fn point(pos: []const f64, dim: usize, i: u32) [3]f64 {
    return pos[i * dim ..][0..3].*;
}

/// `_volumeTest`: the four directions from the centre are spread out.
fn volumeTest(set: VolumeSet, pos: []const f64, dim: usize) bool {
    const p0 = point(pos, dim, set.center);
    var v: [4][3]f64 = undefined;
    for (0..4) |x| v[x] = unit3(sub3(p0, point(pos, dim, set.idx[x])));
    const scale: f64 = if (set.fused_small_rings) 0.25 else 1.0;
    const limit = scale * min_tetrahedral_chiral_vol;
    const triples = [4][3]u8{ .{ 0, 1, 2 }, .{ 0, 1, 3 }, .{ 0, 2, 3 }, .{ 1, 2, 3 } };
    for (triples) |tr| {
        const vol = dot3(cross3(v[tr[0]], v[tr[1]]), v[tr[2]]);
        if (@abs(vol) < limit) return false;
    }
    return true;
}

fn sameSide(v1: [3]f64, v2: [3]f64, v3: [3]f64, v4: [3]f64, p0: [3]f64, tol: f64) bool {
    const normal = cross3(sub3(v2, v1), sub3(v3, v1));
    const d1 = dot3(normal, sub3(v4, v1));
    const d2 = dot3(normal, sub3(p0, v1));
    if (@abs(d1) < tol or @abs(d2) < tol) return false;
    return (d1 < 0.0) == (d2 < 0.0);
}

/// `_centerInVolume`: the centre lies inside the tetrahedron of its four
/// neighbours.
fn centerInVolume(set: VolumeSet, pos: []const f64, dim: usize, tol: f64) bool {
    if (set.center == set.idx[3]) return true;
    const p0 = point(pos, dim, set.center);
    const p1 = point(pos, dim, set.idx[0]);
    const p2 = point(pos, dim, set.idx[1]);
    const p3 = point(pos, dim, set.idx[2]);
    const p4 = point(pos, dim, set.idx[3]);
    return sameSide(p1, p2, p3, p4, p0, tol) and sameSide(p2, p3, p4, p1, p0, tol) and
        sameSide(p3, p4, p1, p2, p0, tol) and sameSide(p4, p1, p2, p3, p0, tol);
}

fn chiralVolumesOk(field: *const DistanceField, chiral: []const VolumeSet, pos: []const f64) bool {
    for (chiral) |set| {
        const vol = field.volume(pos, set).v;
        const lb = set.lower;
        const ub = set.upper;
        if ((lb > 0 and vol < lb and (vol / lb < 0.8 or vol < 0)) or
            (ub < 0 and vol > ub and (vol / ub < 0.8 or vol > 0))) return false;
    }
    return true;
}

const Stage = enum { ok, minimization, tetrahedral, chirality, planarity, constraints };

/// Signed-volume constraints of a fragment, in fragment indices.
const Constraints = struct {
    /// Stereocentres.
    chiral: []VolumeSet,
    /// Four-coordinate carbon and nitrogen shared by rings: checked for
    /// being tetrahedral, not constrained.
    tetrahedral: []VolumeSet,
    /// Three-coordinate sp2 atoms: zero volume.
    planar: []VolumeSet,
    /// Saturated six-membered rings that can be chairs, atoms in ring order.
    chairs: [][6]u32,
    /// One torsion for every single bond between sp3 atoms outside rings:
    /// it will be staggered, and anti when it is one between heavy atoms.
    staggered: []Staggered,
    /// With ETKDG torsions, the terms of RDKit's 3D force field.
    etk: ?Etk = null,

    const Staggered = struct { idx: [4]u32, anti: bool };
};

/// The terms of ETKDG's 3D stage (RDKit's `construct3DForceField`) in
/// fragment indices.
const Etk = struct {
    torsions: []embed_torsions.Term,
    impropers: []embed_torsions.Improper,
    bonds: [][2]u32,
    angles: []Angle,

    const Angle = struct {
        idx: [3]u32,
        /// At an atom of a triple bond, or the middle of an allene: held
        /// straight.
        linear: bool,
    };
};

/// The ETKDG terms of the atoms of `frag`, in its indices.
fn buildEtk(arena: Allocator, topo: *const Topology, frag: *const Fragment, terms: *const embed_torsions.Terms) Allocator.Error!Etk {
    const mol = topo.mol;
    const local = frag.local;
    var torsions: std.ArrayList(embed_torsions.Term) = .empty;
    for (terms.torsions) |t| {
        if (local[t.atoms[0]] == Topology.none) continue;
        var lt = t;
        for (&lt.atoms) |*a| a.* = local[a.*];
        try torsions.append(arena, lt);
    }
    var impropers: std.ArrayList(embed_torsions.Improper) = .empty;
    for (terms.impropers) |t| {
        if (local[t.atoms[1]] == Topology.none) continue;
        var lt = t;
        for (&lt.atoms) |*a| a.* = local[a.*];
        try impropers.append(arena, lt);
    }
    var bonds: std.ArrayList([2]u32) = .empty;
    for (mol.bonds.items) |b| {
        if (local[b.begin] == Topology.none) continue;
        try bonds.append(arena, .{ local[b.begin], local[b.end] });
    }
    // Every pair of bonds at an atom, in RDKit's order: bond pairs (i < j)
    // sharing an atom.
    var angles: std.ArrayList(Etk.Angle) = .empty;
    for (mol.bonds.items, 0..) |bi, i| {
        if (local[bi.begin] == Topology.none) continue;
        for (mol.bonds.items[i + 1 ..]) |bj| {
            const shared: AtomIdx = if (bi.begin == bj.begin or bi.begin == bj.end) bi.begin else if (bi.end == bj.begin or bi.end == bj.end) bi.end else continue;
            const a1 = bi.other(shared);
            const a3 = bj.other(shared);
            const linear = bi.order == .triple or bj.order == .triple or
                (bi.order == .double and bj.order == .double and mol.degree(shared) == 2);
            try angles.append(arena, .{ .idx = .{ local[a1], local[shared], local[a3] }, .linear = linear });
        }
    }
    return .{ .torsions = torsions.items, .impropers = impropers.items, .bonds = bonds.items, .angles = angles.items };
}

/// RDKit's forced 1-4 configurations (`path14Configs` with `isForced`) for
/// bonds outside rings: secondary amides and esters, as `chainTorsion`
/// fixes them in the bounds.
fn forcedPaths(arena: Allocator, topo: *const Topology) Allocator.Error![]embed_torsions.ForcedPath {
    const mol = topo.mol;
    var list: std.ArrayList(embed_torsions.ForcedPath) = .empty;
    for (mol.bonds.items, 0..) |bond2, bi2| {
        const b2: BondIdx = @intCast(bi2);
        if (bond2.order != .single or topo.info.bond_in_ring[b2]) continue;
        const a2 = bond2.begin;
        const a3 = bond2.end;
        for (mol.bondsOf(a2)) |b1| {
            if (b1 == b2) continue;
            const a1 = mol.neighbor(a2, b1);
            for (mol.bondsOf(a3)) |b3| {
                if (b3 == b2) continue;
                const a4 = mol.neighbor(a3, b3);
                if (a4 == a1) continue;
                const amide_h = isAmideH(mol, a1, a2) or isAmideH(mol, a4, a3);
                if (amideEster14(mol, b1, b3, a2, a3, a4) or amideEster14(mol, b3, b1, a3, a2, a1)) {
                    try list.append(arena, .{ .atoms = .{ a1, a2, a3, a4 }, .cis = !amide_h });
                } else if (amideEster15(mol, b1, b3, a2, a3) or amideEster15(mol, b3, b1, a3, a2)) {
                    try list.append(arena, .{ .atoms = .{ a1, a2, a3, a4 }, .cis = amide_h });
                }
            }
        }
    }
    return list.items;
}

fn buildConstraints(arena: Allocator, topo: *const Topology, frag: *const Fragment, terms: ?*const embed_torsions.Terms) Allocator.Error!Constraints {
    const mol = topo.mol;
    var chiral: std.ArrayList(VolumeSet) = .empty;
    var tetrahedral: std.ArrayList(VolumeSet) = .empty;
    var planar: std.ArrayList(VolumeSet) = .empty;
    for (frag.atoms) |a| {
        const atom = mol.atoms.items[a];
        if (atom.atomic_num == 1) continue;
        const nbrs = mol.bondsOf(a);
        const center = frag.local[a];
        if (nbrs.len == 3 and atom.chiral_tag == .none and topo.hyb[a] == Hyb.sp2 and !topo.bent_sp2[a]) {
            try planar.append(arena, .{
                .center = center,
                .idx = .{ frag.local[mol.neighbor(a, nbrs[0])], frag.local[mol.neighbor(a, nbrs[1])], frag.local[mol.neighbor(a, nbrs[2])], center },
                .lower = 0.0,
                .upper = 0.0,
            });
            continue;
        }
        if (nbrs.len == 2 and atom.chiral_tag != .none) {
            // An allene: its four references span a stretched tetrahedron
            // with the same handedness as a tetrahedral centre.
            const axis = allene.find(mol, a) orelse continue;
            var idx: [4]u32 = undefined;
            for (axis.refs, 0..) |r, x| {
                if (r == allene.implicit) break;
                idx[x] = frag.local[r];
            } else {
                const ccw = atom.chiral_tag == .ccw;
                // The centre need not lie inside that tetrahedron (in a
                // ring the two terminals bend the same way); naming the
                // last reference as the centre skips that test.
                try chiral.append(arena, .{
                    .center = idx[3],
                    .idx = idx,
                    .lower = if (ccw) 5.0 else -100.0,
                    .upper = if (ccw) 100.0 else -5.0,
                });
            }
            continue;
        }
        const is_chiral = atom.chiral_tag != .none and (nbrs.len == 3 or nbrs.len == 4);
        if (!is_chiral and !((atom.atomic_num == 6 or atom.atomic_num == 7) and nbrs.len == 4)) continue;
        var idx: [4]u32 = undefined;
        for (nbrs, 0..) |bi, x| idx[x] = frag.local[mol.neighbor(a, bi)];
        var vol_lower: f64 = 5.0;
        const vol_upper: f64 = 100.0;
        if (nbrs.len == 3) {
            // The lone pair comes last; the centre stands in for it.
            vol_lower = 2.0;
            idx[3] = center;
        }
        var small_rings: u32 = 0;
        if (topo.info.atom_ring_count[a] > 0) {
            for (topo.info.atom_rings) |ring| {
                if (ring.len < 5 and std.mem.indexOfScalar(AtomIdx, ring, a) != null) small_rings += 1;
            }
        }
        var set: VolumeSet = .{ .center = center, .idx = idx, .lower = 0, .upper = 0, .fused_small_rings = small_rings > 1 };
        switch (atom.chiral_tag) {
            // Counter-clockwise seen from the first neighbour: positive.
            .ccw => {
                set.lower = vol_lower;
                set.upper = vol_upper;
                try chiral.append(arena, set);
            },
            .cw => {
                set.lower = -vol_upper;
                set.upper = -vol_lower;
                try chiral.append(arena, set);
            },
            .none => {
                if (topo.info.atom_ring_count[a] < 2 or atomInRingOfSize(topo.info, a, 3)) continue;
                try tetrahedral.append(arena, set);
            },
        }
    }
    for (mol.bonds.items, 0..) |b, bi| {
        // A bond outside rings is turned into its configuration after
        // distance geometry instead (`turnAtropisomers`): a volume pulls
        // the two ends through the plane, where the conformer ends up
        // nearly flat.
        if (b.atrop == .none or frag.local[b.begin] == Topology.none or !topo.info.bond_in_ring[bi]) continue;
        if (atropVolume(mol, @intCast(bi))) |set| {
            var local = set;
            for (&local.idx) |*x| x.* = frag.local[x.*];
            local.center = local.idx[3];
            try chiral.append(arena, local);
        }
    }
    var chairs: std.ArrayList([6]u32) = .empty;
    for (topo.info.atom_rings, topo.chair_ring) |ring, eligible| {
        if (!eligible or frag.local[ring[0]] == Topology.none) continue;
        var saturated = true;
        var idx: [6]u32 = undefined;
        for (ring, 0..) |a, x| {
            saturated = saturated and topo.hyb[a] == Hyb.sp3;
            idx[x] = frag.local[a];
        }
        if (saturated) try chairs.append(arena, idx);
    }
    var staggered: std.ArrayList(Constraints.Staggered) = .empty;
    for (mol.bonds.items, 0..) |b, bi| {
        if (frag.local[b.begin] == Topology.none) continue;
        if (b.order != .single or topo.info.bond_in_ring[bi]) continue;
        if (topo.hyb[b.begin] != Hyb.sp3 or topo.hyb[b.end] != Hyb.sp3) continue;
        const first = referenceNeighbor(mol, b.begin, b.end) orelse continue;
        const last = referenceNeighbor(mol, b.end, b.begin) orelse continue;
        try staggered.append(arena, .{
            .idx = .{ frag.local[first], frag.local[b.begin], frag.local[b.end], frag.local[last] },
            .anti = mol.atoms.items[first].atomic_num != 1 and mol.atoms.items[last].atomic_num != 1,
        });
    }
    return .{
        .chiral = chiral.items,
        .tetrahedral = tetrahedral.items,
        .planar = planar.items,
        .chairs = chairs.items,
        .staggered = staggered.items,
        .etk = if (terms) |t| try buildEtk(arena, topo, frag, t) else null,
    };
}

/// The signed-volume constraint that gives a marked atropisomer bond its
/// configuration, in molecule indices, after RDKit's chiral set for such a
/// bond (`Embedder.cpp`, "now do atropisomers"): the two substituents of
/// each end, or, on an end with only one, that one and the end atom
/// itself. With the references first on each end, a positive volume is
/// `cw`. RDKit's bounds (1 to 100); null when neither end has two
/// substituents, which RDKit leaves alone too. Its `center` is the fourth
/// point, which skips `centerInVolume`: an axis has no atom that must lie
/// inside the tetrahedron. Only for bonds in rings (see `buildConstraints`).
fn atropVolume(mol: *const Mol, bi: BondIdx) ?VolumeSet {
    const b = mol.bonds.items[bi];
    const e = atrop.ends(mol, bi) orelse return null;
    const s0 = e.second(0);
    const s1 = e.second(1);
    const idx: [4]u32 = if (s0 != null and s1 != null)
        .{ e.ref(0), s0.?, e.ref(1), s1.? }
    else if (s0 != null)
        .{ e.ref(0), s0.?, e.ref(1), b.end }
    else if (s1 != null)
        .{ e.ref(0), e.ref(1), s1.?, b.begin }
    else
        return null;
    const cw = b.atrop == .cw;
    return .{
        .center = idx[3],
        .idx = idx,
        .lower = if (cw) 1.0 else -100.0,
        .upper = if (cw) 100.0 else -1.0,
    };
}

/// The neighbour of `atom` a torsion about the bond to `other` is measured
/// from: the first heavy one, or the first hydrogen when there is none.
fn referenceNeighbor(mol: *const Mol, atom: AtomIdx, other: AtomIdx) ?AtomIdx {
    var hydrogen: ?AtomIdx = null;
    for (mol.bondsOf(atom)) |bi| {
        const nbr = mol.neighbor(atom, bi);
        if (nbr == other) continue;
        if (mol.atoms.items[nbr].atomic_num != 1) return nbr;
        if (hydrogen == null) hydrogen = nbr;
    }
    return hydrogen;
}

/// One attempt at coordinates for a fragment: 3D positions in `out` (x, y,
/// z per atom) when the result is `.ok`.
fn attempt(arena: Allocator, bounds: *const Bounds, cons: *const Constraints, tier: Tier, rng: *Rng, out: []f64, extra: ?*const Extra) Allocator.Error!Stage {
    const n = bounds.n;
    const pos4 = try arena.alloc(f64, 4 * n);
    if (!try initialCoords(arena, bounds, rng, pos4)) {
        // No metric matrix for these distances: start from random
        // positions in a box instead.
        const box = 2.0 * std.math.cbrt(@as(f64, @floatFromInt(n))) + 2.0;
        for (pos4) |*x| x.* = box * (rng.uniform() - 0.5);
    }

    // Distances and chirality, with the fourth dimension nearly free.
    var field: DistanceField = .{ .dim = 4, .bounds = bounds, .volumes = cons.chiral, .volume_weight = 1.0, .fourth_dim_weight = 0.1 };
    const custom: ?*const BoundsMatrix = if (extra) |x| x.custom else null;
    if (custom) |c| {
        field.centroids = c.centroids;
        field.first_centroid = c.num_atoms;
        field.centroid_weight = centroid_weight_4d;
    }
    try minimizeFully(arena, &field, pos4, 400);
    if (field.energy(pos4) / @as(f64, @floatFromInt(n)) >= max_minimized_e_per_atom) return .minimization;
    for (cons.tetrahedral) |set| {
        if (!volumeTest(set, pos4, 4) or !centerInVolume(set, pos4, 4, tetrahedral_center_in_volume_tol)) return .tetrahedral;
    }
    if (!chiralVolumesOk(&field, cons.chiral, pos4)) return .chirality;

    // Squeeze out the fourth dimension.
    field.volume_weight = 0.2;
    field.fourth_dim_weight = 1.0;
    try minimizeFully(arena, &field, pos4, 200);

    // In 3D: distances, chirality, and flat sp2 centres.
    for (0..n) |i| out[3 * i ..][0..3].* = pos4[4 * i ..][0..3].*;
    if (cons.etk) |*etk| {
        // ETKDG: RDKit's 3D force field instead, without chirality terms.
        if (!try etkMinimize(arena, bounds, etk, out)) return .planarity;
        const check: DistanceField = .{ .dim = 3, .bounds = bounds, .volumes = cons.chiral, .volume_weight = 1.0, .fourth_dim_weight = 0.0 };
        if (!chiralVolumesOk(&check, cons.chiral, out)) return .chirality;
        for (cons.chiral) |set| {
            if (!centerInVolume(set, out, 3, 0.1)) return .chirality;
        }
        if (extra) |x| if (!try x.roughlyMet(arena, out)) return .constraints;
        return .ok;
    }
    const all = try arena.alloc(VolumeSet, cons.chiral.len + cons.planar.len);
    @memcpy(all[0..cons.chiral.len], cons.chiral);
    @memcpy(all[cons.chiral.len..], cons.planar);
    var field3: DistanceField = .{ .dim = 3, .bounds = bounds, .mode = .harmonic, .volumes = all, .volume_weight = 1.0, .fourth_dim_weight = 0.0 };
    if (custom) |c| {
        field3.centroids = c.centroids;
        field3.first_centroid = c.num_atoms;
        field3.centroid_weight = harmonicWeight(kind_restrained);
    }
    if (tier == .chair and cons.chairs.len + cons.staggered.len > 0) {
        var sets: std.ArrayList(TorsionSet) = .empty;
        // Each ring is pulled to the chair it is nearer to: torsions of 55
        // degrees with alternating signs, starting with either sign.
        const chair_torsion = 55.0 * pi / 180.0;
        for (cons.chairs) |ring| {
            var miss = [2]f64{ 0, 0 };
            for (0..6) |x| {
                const idx = [4]u32{ ring[x], ring[(x + 1) % 6], ring[(x + 2) % 6], ring[(x + 3) % 6] };
                const tau = torsionWithGradient(DistanceField.torsionPoints(out, .{ .idx = idx, .target = 0, .tolerance = 0 })).tau;
                const sign: f64 = if (x % 2 == 0) 1.0 else -1.0;
                miss[0] += @abs(angleDifference(tau, sign * chair_torsion));
                miss[1] += @abs(angleDifference(tau, -sign * chair_torsion));
            }
            const first: f64 = if (miss[0] <= miss[1]) 1.0 else -1.0;
            for (0..6) |x| {
                const sign: f64 = if (x % 2 == 0) first else -first;
                try sets.append(arena, .{
                    .idx = .{ ring[x], ring[(x + 1) % 6], ring[(x + 2) % 6], ring[(x + 3) % 6] },
                    .target = sign * chair_torsion,
                    .tolerance = 8.0 * pi / 180.0,
                });
            }
        }
        // Chains are stretched out: heavy atoms anti to each other. A
        // torsion measured from a hydrogen goes to the staggered
        // arrangement it is nearest to, and so does every torsion when the
        // caller constrains the conformer: distances that bring the ends of
        // a chain together need gauche torsions, which distance geometry
        // has already found.
        for (cons.staggered) |set| {
            var target: f64 = pi;
            if (!set.anti or extra != null) {
                const tau = torsionWithGradient(DistanceField.torsionPoints(out, .{ .idx = set.idx, .target = 0, .tolerance = 0 })).tau;
                for ([_]f64{ pi / 3.0, -pi / 3.0 }) |candidate| {
                    if (@abs(angleDifference(tau, candidate)) < @abs(angleDifference(tau, target))) target = candidate;
                }
            }
            try sets.append(arena, .{ .idx = set.idx, .target = target, .tolerance = 10.0 * pi / 180.0 });
        }
        if (extra) |x| try sets.appendSlice(arena, try x.torsionSets(arena));
        field3.torsions = sets.items;
        field3.torsion_weight = 20.0;
    } else if (extra != null and extra.?.torsions.len > 0) {
        field3.torsions = try extra.?.torsionSets(arena);
        field3.torsion_weight = 20.0;
    }
    try minimizeFully(arena, &field3, out, 300);

    if (!chiralVolumesOk(&field3, cons.chiral, out)) return .chirality;
    for (cons.chiral) |set| {
        if (!centerInVolume(set, out, 3, 0.1)) return .chirality;
    }
    if (extra) |x| if (!try x.roughlyMet(arena, out)) return .constraints;
    return .ok;
}

/// Whether a geometry is free of the gross faults a minimization can end
/// in: a bond far from its length, an atom with two neighbours on top of
/// each other, or an sp2 or sp3 atom with two neighbours opposite each
/// other.
///
/// A bond or angle whose atoms all have positions the caller fixed
/// (`fixed`, from `Options.coord_map`; empty without one) and that fails
/// the same way at those positions is the caller's geometry and is not
/// held against the conformer.
fn geometrySane(topo: *const Topology, atoms: []const AtomIdx, coords: []const Coord, fixed: []const ?Coord) bool {
    const mol = topo.mol;
    for (atoms) |a| {
        const nbrs = mol.bondsOf(a);
        for (nbrs) |bi| {
            const o = mol.neighbor(a, bi);
            if (bondBad(topo, bi, coords[a], coords[o]) and
                !(fixed.len > 0 and fixed[a] != null and fixed[o] != null and bondBad(topo, bi, fixed[a].?, fixed[o].?)))
            {
                return false;
            }
        }
        // A metal with four neighbours may be flat whatever its
        // hybridization is called (the magnesium of a chlorin).
        const metal = element.isMetal(mol.atoms.items[a].atomic_num);
        const any_angle = (topo.hyb[a] != Hyb.sp2 and topo.hyb[a] != Hyb.sp3) or nbrs.len > 4 or metal;
        // Any other centre: no two neighbours in nearly the same direction
        // (within 25 degrees). An sp3 atom outside small rings does not
        // open an angle beyond 135 degrees; a chain caught on something
        // does. An sp2 atom gets 155, and an atom in a three- or
        // four-membered ring 170: the spiro atom between two such rings,
        // or the nitrogen of a bicyclic beta-lactam, which the bounds take
        // for flat. Below 40 degrees is wrong for all of them.
        const small_ring = topo.info.atom_min_ring[a] != 0 and topo.info.atom_min_ring[a] < 5;
        const narrowest: f64 = if (any_angle) 0.906 else 0.766;
        const widest: f64 = if (any_angle) -2.0 else if (small_ring) -0.985 else if (topo.hyb[a] == Hyb.sp3) -0.707 else -0.906;
        for (nbrs, 0..) |b1, x| {
            const n1 = mol.neighbor(a, b1);
            for (nbrs[x + 1 ..]) |b2| {
                const n2 = mol.neighbor(a, b2);
                if (!angleBad(coords[a], coords[n1], coords[n2], narrowest, widest)) continue;
                if (fixed.len > 0 and fixed[a] != null and fixed[n1] != null and fixed[n2] != null and
                    angleBad(fixed[a].?, fixed[n1].?, fixed[n2].?, narrowest, widest)) continue;
                return false;
            }
        }
    }
    return true;
}

fn bondBad(topo: *const Topology, bi: BondIdx, p: Coord, q: Coord) bool {
    const d = sub3(p, q);
    const ratio = @sqrt(dot3(d, d)) / topo.bond_length[bi];
    return !(ratio > 0.75 and ratio < 1.3);
}

/// Whether the cosine of the angle n1 - a - n2 lies outside
/// [widest, narrowest].
fn angleBad(a: Coord, n1: Coord, n2: Coord, narrowest: f64, widest: f64) bool {
    const cos = dot3(unit3(sub3(n1, a)), unit3(sub3(n2, a)));
    return cos > narrowest or cos < widest;
}

/// The smallest sine of the twist of a marked atropisomer bond
/// (`atrop.twist`) a conformer may show: 15 degrees.
const min_atrop_twist = 0.26;

/// Whether the coordinates show the stereo the molecule carries: every
/// chirality tag and every double-bond mark of `atoms` is read back from
/// the geometry the way a Molfile reader would read it, and no double bond
/// has been pulled out straight. Atoms outside `atoms` need no position.
fn stereoMatches(arena: Allocator, mol: *const Mol, atoms: []const AtomIdx, coords: []const Coord) Allocator.Error!bool {
    for (atoms) |a| {
        if (!std.math.isFinite(coords[a][0]) or !std.math.isFinite(coords[a][1]) or !std.math.isFinite(coords[a][2])) return false;
    }
    var any = false;
    for (atoms) |a| {
        any = any or mol.atoms.items[a].chiral_tag != .none;
        for (mol.bondsOf(a)) |bi| {
            const b = mol.bonds.items[bi];
            any = any or b.order == .double;
            // Atropisomers: the dihedral of the references, as a reader of
            // the 3D structure takes it.
            // A bond close to flat is rejected too: which atropisomer it
            // shows depends on the substituents a reader looks at.
            if (b.atrop != .none and b.begin == a) {
                const s = atrop.twist(mol, bi, coords, .{ 0, 0 }) orelse return false;
                if (@abs(s) < min_atrop_twist) return false;
                if ((s > 0) != (b.atrop == .cw)) return false;
            }
        }
    }
    if (!any) return true;

    // A double bond end stretched out (`a0 - a1 = a2` on one line) has lost
    // its geometry.
    for (atoms) |a1| {
        const nbrs = mol.bondsOf(a1);
        if (nbrs.len < 2 or nbrs.len > 3) continue;
        for (nbrs) |db| {
            if (mol.bonds.items[db].order != .double) continue;
            const a2 = mol.neighbor(a1, db);
            for (nbrs) |ob| {
                if (ob == db or mol.bonds.items[ob].order == .double) continue;
                const a0 = mol.neighbor(a1, ob);
                const v1 = unit3(sub3(coords[a1], coords[a0]));
                const v2 = unit3(sub3(coords[a1], coords[a2]));
                if (dot3(v1, v2) + 1.0 < 1e-3) return false;
            }
        }
    }

    var copy = try mol.clone(arena);
    // Atoms that are not looked at get positions of their own, far away.
    const all = try arena.alloc(Coord, mol.numAtoms());
    for (all, 0..) |*c, i| c.* = .{ 1.0e4 + 3.0 * @as(f64, @floatFromInt(i)), 0, 0 };
    for (atoms) |a| all[a] = coords[a];
    try copy.setCoords(all, true);
    for (copy.atoms.items) |*a| {
        a.chiral_tag = .none;
        a.nontet = .none;
    }
    coord_stereo.assignChiralTagsFrom3D(&copy, null);
    coord_stereo.assignBondStereoFromCoords(&copy, null);
    for (atoms) |a| {
        const want = mol.atoms.items[a].chiral_tag;
        const got = copy.atoms.items[a].chiral_tag;
        if (want != .none and got != want) {
            if (got != .none) return false;
            // A three-coordinate centre the reader leaves alone on purpose
            // (nitrogen with a lone pair, which a geometry alone does not
            // make a stereocentre): the handedness is checked directly. A
            // four-coordinate one it does not read is flat, and a failure.
            if (mol.degree(a) != 3 or !handednessMatches(mol, a, coords, want)) return false;
        }
        for (mol.bondsOf(a)) |bi| {
            const wb = mol.bonds.items[bi];
            if (wb.stereo == .none) continue;
            const gb = copy.bonds.items[bi];
            if (gb.stereo == .none) return false;
            var same = gb.stereo == wb.stereo;
            if (gb.stereo_atoms[0] != wb.stereo_atoms[0]) same = !same;
            if (gb.stereo_atoms[1] != wb.stereo_atoms[1]) same = !same;
            if (!same) return false;
        }
    }
    return true;
}

/// Gives every marked atropisomer bond of the fragment its configuration:
/// distance geometry has no term for it, so where the embedded structure
/// shows the other one, the side of the bond with fewer atoms is turned by
/// 180 degrees about the bond. A bond in a ring cannot be turned that way:
/// distance geometry gets a volume for it instead (`atropVolume`), and
/// `stereoMatches` rejects a conformer that still shows the other one.
fn turnAtropisomers(arena: Allocator, mol: *const Mol, atoms: []const AtomIdx, coords: []Coord) Allocator.Error!void {
    for (atoms) |a| {
        for (mol.bondsOf(a)) |bi| {
            const b = mol.bonds.items[bi];
            if (b.atrop == .none or b.begin != a) continue;
            const got = atrop.fromPositions(mol, bi, coords, .{ 0, 0 }) orelse continue;
            if (got == b.atrop) continue;
            // The atoms reached from `end` without crossing the bond.
            const side = try arena.alloc(bool, mol.numAtoms());
            @memset(side, false);
            var queue: std.ArrayList(AtomIdx) = .empty;
            try queue.append(arena, b.end);
            side[b.end] = true;
            var ring = false;
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                for (mol.bondsOf(cur)) |nb| {
                    if (nb == bi) continue;
                    const nbr = mol.neighbor(cur, nb);
                    if (nbr == b.begin) ring = true;
                    if (side[nbr]) continue;
                    side[nbr] = true;
                    try queue.append(arena, nbr);
                }
            }
            if (ring) continue;
            const n_side = queue.items.len;
            const pivot = if (2 * n_side <= atoms.len) b.end else b.begin;
            const other = b.other(pivot);
            const origin = coords[pivot];
            const axis = unit3(sub3(coords[other], origin));
            for (atoms) |x| {
                if (side[x] != (pivot == b.end) or x == pivot) continue;
                // A half turn: v -> 2 (v . u) u - v.
                const v = sub3(coords[x], origin);
                const d = dot3(v, axis);
                coords[x] = .{
                    origin[0] + 2 * d * axis[0] - v[0],
                    origin[1] + 2 * d * axis[1] - v[1],
                    origin[2] + 2 * d * axis[2] - v[2],
                };
            }
        }
    }
}

/// Whether the three neighbours of `atom` are arranged as its chirality tag
/// says: counter-clockwise seen from the first is a positive volume, with
/// the atom itself standing in for the lone pair in fourth place.
fn handednessMatches(mol: *const Mol, atom: AtomIdx, coords: []const Coord, tag: mol_mod.ChiralTag) bool {
    const nbrs = mol.bondsOf(atom);
    if (nbrs.len != 3) return false;
    var p: [4]Coord = undefined;
    for (nbrs, 0..) |bi, x| p[x] = coords[mol.neighbor(atom, bi)];
    p[3] = coords[atom];
    const vol = dot3(sub3(p[0], p[3]), cross3(sub3(p[1], p[3]), sub3(p[2], p[3])));
    return if (tag == .ccw) vol > 1.0 else vol < -1.0;
}

fn findFragments(arena: Allocator, mol: *const Mol) Allocator.Error![][]AtomIdx {
    const n = mol.numAtoms();
    const seen = try arena.alloc(bool, n);
    @memset(seen, false);
    var list: std.ArrayList([]AtomIdx) = .empty;
    var stack: std.ArrayList(AtomIdx) = .empty;
    for (0..n) |start| {
        if (seen[start]) continue;
        var members: std.ArrayList(AtomIdx) = .empty;
        seen[start] = true;
        try stack.append(arena, @intCast(start));
        while (stack.pop()) |a| {
            try members.append(arena, a);
            for (mol.bondsOf(a)) |bi| {
                const o = mol.neighbor(a, bi);
                if (seen[o]) continue;
                seen[o] = true;
                try stack.append(arena, o);
            }
        }
        // Atom order, whatever order the search found them in.
        std.mem.sort(AtomIdx, members.items, {}, std.sort.asc(AtomIdx));
        try list.append(arena, members.items);
    }
    return list.items;
}

/// Builds the bounds at `start` or, when they contradict each other there,
/// at the first looser tier where they do not. Null when none works.
///
/// With `extra`, the constraints are written into the bounds before they
/// are smoothed; bounds given by the caller (`Extra.custom`) are taken as
/// they are, at their own tier, and never loosened.
fn loosestNeeded(scratch: Allocator, topo: *const Topology, frag: *const Fragment, bounds: *Bounds, start: Tier, extra: ?*const Extra) Allocator.Error!?Tier {
    var tier = start;
    while (true) {
        if (extra) |x| {
            if (x.custom) |custom| {
                @memcpy(bounds.v, custom.values);
                @memcpy(bounds.kind, custom.kinds);
                x.apply(topo, bounds);
                return if (triangleSmooth(bounds, x.tolerance())) custom.tier else null;
            }
            _ = try buildBounds(scratch, topo, frag, bounds, tier, false);
            x.apply(topo, bounds);
            if (triangleSmooth(bounds, x.tolerance())) return tier;
        } else if (try buildBounds(scratch, topo, frag, bounds, tier, true)) return tier;
        if (tier == .relaxed) return null;
        tier = @fromBackingInt(@intCast(@backingInt(tier) + 1));
    }
}

/// Coordinates for one fragment, written to `coords` at its atoms. False
/// when no attempt gave a conformer with the right stereo.
fn embedFragment(
    arena: Allocator,
    scratch_state: *std.heap.ArenaAllocator,
    topo: *const Topology,
    frag: *const Fragment,
    seed: u64,
    max_attempts: u32,
    coords: []Coord,
    diag: *Diagnostic,
    etk_terms: ?*const embed_torsions.Terms,
    extra: ?*const Extra,
) Allocator.Error!bool {
    const scratch = scratch_state.allocator();
    const atoms = frag.atoms;
    const m = atoms.len;
    // Points: the atoms, then the extra points of bounds from the caller.
    const np = if (extra) |x| (if (x.custom) |c| c.n else m) else m;
    if (np == 1) {
        coords[atoms[0]] = if (extra != null and extra.?.coord_map.len > 0) extra.?.coord_map[0].pos else .{ 0, 0, 0 };
        return true;
    }
    var bounds: Bounds = .{ .n = np, .v = try arena.alloc(f64, np * np), .kind = try arena.alloc(u8, np * np) };
    // ETKDG's torsion terms take the place of the chairs and staggered
    // chains.
    var tier = try loosestNeeded(scratch, topo, frag, &bounds, if (etk_terms != null) .standard else .chair, extra) orelse {
        diag.failed_bounds += 1;
        return false;
    };
    const cons = try buildConstraints(arena, topo, frag, etk_terms);
    var rng = Rng.init(seed);
    const limit: u32 = if (max_attempts != 0) max_attempts else @min(200, @max(30, 10 * @as(u32, @intCast(m))));
    const pos = try arena.alloc(f64, 3 * np);
    const loosen = extra == null or extra.?.custom == null;
    var tries: u32 = 0;
    var chirality_streak: u32 = 0;
    while (tries < limit) : (tries += 1) {
        if (chirality_streak >= give_up_chirality) {
            diag.gave_up = true;
            return false;
        }
        _ = scratch_state.reset(.retain_capacity);
        diag.attempts += 1;
        // Bounds that keep failing are loosened: after a quarter of the
        // attempts the chairs go, after half of them everything but the
        // marked double bonds.
        const wanted: Tier = if (tries >= limit / 2 and tries > 0) .relaxed else if (tries >= limit / 4 and tries > 0) .standard else tier;
        if (loosen and @backingInt(wanted) > @backingInt(tier)) {
            tier = try loosestNeeded(scratch, topo, frag, &bounds, wanted, extra) orelse {
                diag.failed_bounds += 1;
                return false;
            };
        }
        const stage = try attempt(scratch, &bounds, &cons, tier, &rng, pos, extra);
        chirality_streak = if (stage == .chirality) chirality_streak + 1 else 0;
        switch (stage) {
            .ok => {},
            .minimization => {
                diag.failed_minimization += 1;
                continue;
            },
            .tetrahedral => {
                diag.failed_tetrahedral += 1;
                continue;
            },
            .chirality => {
                diag.failed_chirality += 1;
                continue;
            },
            .planarity => {
                diag.failed_planarity += 1;
                continue;
            },
            .constraints => {
                diag.failed_constraints += 1;
                continue;
            },
        }
        for (atoms, 0..) |a, i| coords[a] = pos[3 * i ..][0..3].*;
        try turnAtropisomers(scratch, topo.mol, atoms, coords);
        if (!geometrySane(topo, atoms, coords, if (extra) |x| x.fixed else &.{})) {
            diag.failed_geometry += 1;
            continue;
        }
        if (try stereoMatches(scratch, topo.mol, atoms, coords)) return true;
        diag.failed_stereo_check += 1;
    }
    return false;
}

/// Moves the fragments next to each other along x, each centred on the
/// axis: embedded one by one, they all sit at the origin.
fn placeFragments(fragments: []const []AtomIdx, coords: []Coord) void {
    var next_x: f64 = 0.0;
    for (fragments, 0..) |atoms, fi| {
        var centroid: Coord = .{ 0, 0, 0 };
        var min_x: f64 = std.math.inf(f64);
        var max_x: f64 = -std.math.inf(f64);
        const count: f64 = @floatFromInt(atoms.len);
        for (atoms) |a| {
            for (0..3) |x| centroid[x] += coords[a][x] / count;
            min_x = @min(min_x, coords[a][0]);
            max_x = @max(max_x, coords[a][0]);
        }
        const shift_x = if (fi == 0) -centroid[0] else next_x - min_x;
        for (atoms) |a| {
            coords[a] = .{ coords[a][0] + shift_x, coords[a][1] - centroid[1], coords[a][2] - centroid[2] };
        }
        next_x = max_x + shift_x + 4.0;
    }
}

/// State shared by the rounds of one embedding: the molecule with its
/// hydrogens, its topology and fragments, and the buffers a round fills.
/// Initialized in place (`topo` points at `out`).
const Run = struct {
    out: Mol,
    arena_state: std.heap.ArenaAllocator,
    scratch_state: std.heap.ArenaAllocator,
    topo: Topology,
    fragments: [][]AtomIdx,
    all_atoms: []AtomIdx,
    local: []u32,
    /// Distance-geometry coordinates of the last round, fragments placed.
    coords: []Coord,
    /// UFF coordinates of the last round, when it returned `.optimized`.
    optimized: []Coord,
    options: Options,
    diag: *Diagnostic,
    /// The ETKDG terms of the whole molecule, with `options.torsions` other
    /// than `.zchem`.
    etk: ?embed_torsions.Terms = null,
    /// The constraints of `options`, if any.
    extra: ?Extra = null,
    /// With `coord_map`: RMSD of those atoms from their positions in the
    /// conformer of the last round (`coords`, or `optimized` when the round
    /// returned `.optimized`).
    coord_rmsd: f64 = 0,

    /// What a round gave.
    const Outcome = union(enum) {
        /// Distance geometry found no conformer for some fragment.
        failed,
        /// `coords` holds the conformer; no optimization was asked for or
        /// the molecule has no complete UFF description.
        unoptimized,
        /// `coords` holds a conformer that the UFF step spoiled (stereo or
        /// geometry); `optimized` is not to be used.
        spoiled,
        /// `optimized` holds the UFF conformer.
        optimized: struct { energy: f64, converged: bool },
    };

    /// Takes ownership of `out` (the molecule with hydrogens as atoms): on
    /// failure it is freed.
    fn init(self: *Run, allocator: Allocator, out: Mol, options: Options, diag: *Diagnostic) Allocator.Error!void {
        self.out = out;
        self.options = options;
        self.diag = diag;
        self.arena_state = std.heap.ArenaAllocator.init(allocator);
        self.scratch_state = std.heap.ArenaAllocator.init(allocator);
        errdefer self.deinit();
        const arena = self.arena_state.allocator();
        const n = self.out.numAtoms();
        self.topo = try buildTopology(arena, &self.out);
        self.all_atoms = try arena.alloc(AtomIdx, n);
        for (self.all_atoms, 0..) |*a, i| a.* = @intCast(i);
        self.extra = null;
        self.coord_rmsd = 0;
        if (options.constrained()) {
            // Constraints may join atoms of different fragments: one piece.
            self.extra = .{
                .custom = options.bounds,
                .coord_map = options.coord_map,
                .distances = options.distance_constraints,
                .torsions = options.torsion_constraints,
            };
            if (options.coord_map.len > 0) {
                const fixed = try arena.alloc(?Coord, n);
                @memset(fixed, null);
                for (options.coord_map) |c| fixed[c.atom] = c.pos;
                self.extra.?.fixed = fixed;
            }
            self.fragments = try arena.alloc([]AtomIdx, @intFromBool(n > 0));
            if (n > 0) self.fragments[0] = self.all_atoms;
        } else {
            self.fragments = try findFragments(arena, &self.out);
        }
        self.local = try arena.alloc(u32, n);
        self.coords = try arena.alloc(Coord, n);
        self.optimized = try arena.alloc(Coord, n);
        self.etk = null;
        if (options.torsions.tables()) |tables| {
            var own: embed_torsions.Model = undefined;
            const model = options.torsion_model orelse blk: {
                own = try embed_torsions.Model.init(arena, tables);
                break :blk &own;
            };
            const forced = try forcedPaths(arena, &self.topo);
            self.etk = try embed_torsions.collect(arena, model, &self.out, self.topo.hyb, forced);
        }
    }

    /// Frees the buffers and the molecule unless it was taken with
    /// `takeMol`.
    fn deinit(self: *Run) void {
        self.scratch_state.deinit();
        self.arena_state.deinit();
        self.out.deinit();
    }

    fn takeMol(self: *Run) Mol {
        const m = self.out;
        self.out = Mol.init(m.allocator);
        return m;
    }

    /// One conformer from the random numbers of round `r`: a function of
    /// the seed and `r` only.
    fn round(self: *Run, r: u32) Allocator.Error!Outcome {
        const arena = self.arena_state.allocator();
        for (self.fragments, 0..) |atoms, fi| {
            @memset(self.local, Topology.none);
            for (atoms, 0..) |a, i| self.local[a] = @intCast(i);
            const frag: Fragment = .{ .atoms = atoms, .local = self.local };
            const seed = self.options.seed +% 0x9e3779b97f4a7c15 *% @as(u64, fi) +% 0x2545f4914f6cdd1d *% @as(u64, r);
            const etk: ?*const embed_torsions.Terms = if (self.etk) |*t| t else null;
            const extra: ?*const Extra = if (self.extra) |*x| x else null;
            if (!try embedFragment(arena, &self.scratch_state, &self.topo, &frag, seed, self.options.max_attempts, self.coords, self.diag, etk, extra)) return .failed;
        }
        if (self.extra != null and self.extra.?.coord_map.len > 0) {
            self.coord_rmsd = alignToCoordMap(self.extra.?.coord_map, self.coords);
        } else {
            placeFragments(self.fragments, self.coords);
        }
        if (!self.options.optimize) return .unoptimized;

        _ = self.scratch_state.reset(.retain_capacity);
        const scratch = self.scratch_state.allocator();
        if (self.options.force_field != .uff) {
            const variant: mmff.Variant = if (self.options.force_field == .mmff94) .mmff94 else .mmff94s;
            var field = mmff.ForceField.initAt(scratch, &self.out, self.coords, .{ .variant = variant }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // No MMFF description of this molecule.
                error.NoCoordinates, error.MissingAtomTypes, error.CannotKekulize => return .unoptimized,
            };
            return self.relax(scratch, &field);
        }
        var field = uff.ForceField.initAt(scratch, &self.out, self.coords, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // No force field for this molecule: the geometry from distance
            // geometry is the result.
            error.NoCoordinates, error.UnsupportedBond => return .unoptimized,
        };
        // An atom without a UFF type takes part in no term: its bonds would
        // be free to stretch. Such molecules keep their geometry too.
        if (!field.fullyTyped()) return .unoptimized;
        return self.relax(scratch, &field);
    }

    /// Minimizes `coords` with `field` (a UFF or MMFF field) into
    /// `optimized` and checks the result.
    fn relax(self: *Run, scratch: Allocator, field: anytype) Allocator.Error!Outcome {
        const flat = try uff.flatten(scratch, self.coords);
        const twists = try stereoTwists(scratch, &self.out, flat);
        var groups: []const GroupRestraint = &.{};
        if (self.extra) |*x| groups = try addRestraints(scratch, x, &field.constraints);
        const result = if (groups.len > 0)
            try minimizeRestrained(scratch, field, twists, groups, flat, self.options.max_iterations)
        else if (twists.len == 0)
            try field.minimize(scratch, flat, .{ .max_iterations = self.options.max_iterations })
        else
            try minimizeTwisted(scratch, field, twists, flat, self.options.max_iterations);
        // The energy is that of the force field alone.
        if (self.extra != null) field.constraints.clear();
        for (self.optimized, 0..) |*c, i| c.* = flat[3 * i ..][0..3].*;
        if (!geometrySane(&self.topo, self.all_atoms, self.optimized, if (self.extra) |*x| x.fixed else &.{})) {
            self.diag.failed_geometry += 1;
            return .spoiled;
        }
        if (!try stereoMatches(scratch, &self.out, self.all_atoms, self.optimized)) {
            self.diag.failed_stereo_check += 1;
            return .spoiled;
        }
        const energy = field.energy(flat);
        // An energy this far up is a geometry the minimizer could not get
        // out of (ligands of a metal centre pushed into each other).
        if (!(energy < 1000.0 * @as(f64, @floatFromInt(self.out.numAtoms())))) {
            self.diag.failed_geometry += 1;
            return .spoiled;
        }
        if (self.extra != null and self.extra.?.coord_map.len > 0) {
            self.coord_rmsd = alignToCoordMap(self.extra.?.coord_map, self.optimized);
        }
        return .{ .optimized = .{ .energy = energy, .converged = result.converged() } };
    }
};

/// Superposes `coords` (every atom) onto the positions of `coord_map` by
/// its atoms and returns their RMSD afterwards.
fn alignToCoordMap(coord_map: []const CoordConstraint, coords: []Coord) f64 {
    // The first 4096 pairs fix the motion; that is plenty.
    var ref_buf: [4096]Coord = undefined;
    var probe_buf: [4096]Coord = undefined;
    const k = @min(coord_map.len, ref_buf.len);
    for (coord_map[0..k], 0..) |c, i| {
        ref_buf[i] = c.pos;
        probe_buf[i] = coords[c.atom];
    }
    const s = alignment.alignPoints(ref_buf[0..k], probe_buf[0..k], .{});
    s.transform.applyAll(coords);
    var ssr: f64 = 0;
    for (coord_map) |c| {
        const d = sub3(coords[c.atom], c.pos);
        ssr += dot3(d, d);
    }
    return @sqrt(ssr / @as(f64, @floatFromInt(coord_map.len)));
}

/// A distance range between the centroids of two groups of atoms (a group
/// of one is an atom), held during the optimization: the restrained pairs
/// of `Options.bounds` with an extra point.
const GroupRestraint = struct { a: []const AtomIdx, b: []const AtomIdx, lo: f64, hi: f64 };

/// Force constant of the restraints of the optimization (that of RDKit's
/// `ConstrainedEmbed` tethers).
const restraint_k = 100.0;
/// Distance ranges of the optimization: flat-bottomed, steep enough that a
/// strained range is missed by hundredths of an Angstrom.
const distance_restraint_k = 1000.0;
/// Torsion restraints of the optimization, per degree squared.
const torsion_restraint_k = 10.0;

/// The constraints of `x` as terms of the optimization: tethers to the
/// positions of `coord_map`, distance and torsion ranges, restrained atom
/// pairs of bounds from the caller. Restrained pairs with an extra point
/// are returned as group restraints.
fn addRestraints(arena: Allocator, x: *const Extra, set: *constraints_mod.Set) Allocator.Error![]const GroupRestraint {
    for (x.coord_map) |c| {
        try set.items.append(arena, .{ .position = .{ .i = c.atom, .origin = c.pos, .max_displacement = 0.0, .k = restraint_k } });
    }
    for (x.distances) |c| {
        try set.items.append(arena, .{ .distance = .{ .i = c.i, .j = c.j, .min = c.min, .max = c.max, .k = distance_restraint_k } });
    }
    for (x.torsions) |t| {
        try set.items.append(arena, .{ .torsion = .{
            .i = t.atoms[0],
            .j = t.atoms[1],
            .k_atom = t.atoms[2],
            .l = t.atoms[3],
            .min_deg = constraints_mod.normalizeAngleDeg(t.angle - @abs(t.tolerance)),
            .max_deg = constraints_mod.normalizeAngleDeg(t.angle + @abs(t.tolerance)),
            .k = torsion_restraint_k,
        } });
    }
    var groups: std.ArrayList(GroupRestraint) = .empty;
    const custom = x.custom orelse return groups.items;
    const n = custom.n;
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (custom.kinds[i * n + j] != kind_restrained) continue;
            const lo = custom.lower(i, j);
            const hi = custom.upper(i, j);
            if (j < custom.num_atoms) {
                try set.items.append(arena, .{ .distance = .{ .i = @intCast(i), .j = @intCast(j), .min = lo, .max = hi, .k = distance_restraint_k } });
                continue;
            }
            // A centroid and its own atoms: there only for distance
            // geometry.
            if (i < custom.num_atoms and std.mem.indexOfScalar(AtomIdx, custom.centroids[j - custom.num_atoms], @intCast(i)) != null) continue;
            try groups.append(arena, .{ .a = try pointAtoms(arena, custom, i), .b = try pointAtoms(arena, custom, j), .lo = lo, .hi = hi });
        }
    }
    return groups.items;
}

/// The atoms whose centroid point `i` of `bounds` is.
fn pointAtoms(arena: Allocator, bounds: *const BoundsMatrix, i: usize) Allocator.Error![]const AtomIdx {
    if (i < bounds.num_atoms) {
        const one = try arena.alloc(AtomIdx, 1);
        one[0] = @intCast(i);
        return one;
    }
    return bounds.centroids[i - bounds.num_atoms];
}

fn centroidOf(pos: []const f64, atoms: []const AtomIdx) [3]f64 {
    var c: [3]f64 = .{ 0, 0, 0 };
    for (atoms) |a| {
        for (0..3) |x| c[x] += pos[3 * a + x];
    }
    const k: f64 = @floatFromInt(atoms.len);
    return .{ c[0] / k, c[1] / k, c[2] / k };
}

/// `field.minimize` with the allene `twists` and the group restraints
/// added to the energy.
fn minimizeRestrained(arena: Allocator, field: anytype, twists: []const TorsionSet, groups: []const GroupRestraint, pos: []f64, max_iterations: u32) Allocator.Error!bfgs.Result {
    const twist_weight = 100.0;
    const Context = struct {
        field: @TypeOf(field),
        twists: []const TorsionSet,
        groups: []const GroupRestraint,
        pub fn energy(ctx: @This(), p: []const f64) f64 {
            var e = ctx.field.energy(p);
            for (ctx.twists) |set| {
                const excess = DistanceField.torsionExcess(torsionWithGradient(DistanceField.torsionPoints(p, set)).tau, set);
                e += twist_weight * excess * excess;
            }
            for (ctx.groups) |g| {
                const d = sub3(centroidOf(p, g.a), centroidOf(p, g.b));
                const dist = @sqrt(dot3(d, d));
                const off = if (dist < g.lo) g.lo - dist else if (dist > g.hi) dist - g.hi else continue;
                e += 0.5 * distance_restraint_k * off * off;
            }
            return e;
        }
        pub fn gradient(ctx: @This(), p: []const f64, g: []f64) f64 {
            ctx.field.gradient(p, g);
            for (ctx.twists) |set| {
                const t = torsionWithGradient(DistanceField.torsionPoints(p, set));
                const excess = DistanceField.torsionExcess(t.tau, set);
                if (excess == 0.0) continue;
                for (0..4) |a| {
                    for (0..3) |x| g[set.idx[a] * 3 + x] += 2.0 * twist_weight * excess * t.grad[a][x];
                }
            }
            for (ctx.groups) |r| {
                const d = sub3(centroidOf(p, r.a), centroidOf(p, r.b));
                const dist = @max(@sqrt(dot3(d, d)), 1e-8);
                const off = if (dist < r.lo) dist - r.lo else if (dist > r.hi) dist - r.hi else continue;
                const pre = distance_restraint_k * off / dist;
                const wa = pre / @as(f64, @floatFromInt(r.a.len));
                const wb = pre / @as(f64, @floatFromInt(r.b.len));
                for (r.a) |a| {
                    for (0..3) |x| g[3 * a + x] += wa * d[x];
                }
                for (r.b) |b| {
                    for (0..3) |x| g[3 * b + x] -= wb * d[x];
                }
            }
            return bfgs.scaleGradient(g);
        }
    };
    return bfgs.minimize(arena, Context{ .field = field, .twists = twists, .groups = groups }, pos, .{ .max_iterations = max_iterations });
}

/// Torsion restraints that keep marked allenes and atropisomers in their
/// configuration while a force field minimizes, on the side the
/// distance-geometry coordinates `pos` have them (which already show the
/// configuration).
///
/// Allenes: neither UFF nor MMFF has a term for the perpendicular ends of
/// a cumulene, and the van der Waals terms alone flatten it. Each holds a
/// substituent of one terminal at 90 degrees to one of the other.
///
/// Atropisomers: the torsion of the two references is kept well off the
/// plane (anywhere between 30 and 150 degrees on its side). It costs
/// nothing where the force field keeps the bond twisted, and stops the
/// conjugation term of UFF from flattening a hindered biaryl, which it
/// does now and then, ortho substituents or not; on a flat bond the
/// configuration is lost (`stereoMatches`).
fn stereoTwists(arena: Allocator, mol: *const Mol, pos: []const f64) Allocator.Error![]TorsionSet {
    var list: std.ArrayList(TorsionSet) = .empty;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.chiral_tag == .none or mol.degree(@intCast(i)) != 2) continue;
        const axis = allene.find(mol, @intCast(i)) orelse continue;
        var set: TorsionSet = .{ .idx = .{ axis.refs[0], axis.ends[0], axis.ends[1], axis.refs[2] }, .target = 0, .tolerance = 10.0 * pi / 180.0 };
        const tau = torsionWithGradient(DistanceField.torsionPoints(pos, set)).tau;
        set.target = if (tau >= 0) pi / 2.0 else -pi / 2.0;
        try list.append(arena, set);
    }
    for (mol.bonds.items, 0..) |b, bi| {
        if (b.atrop == .none) continue;
        const e = atrop.ends(mol, @intCast(bi)) orelse continue;
        var set: TorsionSet = .{ .idx = .{ e.ref(0), b.begin, b.end, e.ref(1) }, .target = 0, .tolerance = 60.0 * pi / 180.0 };
        const tau = torsionWithGradient(DistanceField.torsionPoints(pos, set)).tau;
        set.target = if (tau >= 0) pi / 2.0 else -pi / 2.0;
        try list.append(arena, set);
    }
    return list.items;
}

/// `field.minimize` with the restraints `twists` added to the energy.
fn minimizeTwisted(arena: Allocator, field: anytype, twists: []const TorsionSet, pos: []f64, max_iterations: u32) Allocator.Error!bfgs.Result {
    const weight = 100.0;
    const Context = struct {
        field: @TypeOf(field),
        twists: []const TorsionSet,
        pub fn energy(ctx: @This(), p: []const f64) f64 {
            var e = ctx.field.energy(p);
            for (ctx.twists) |set| {
                const excess = DistanceField.torsionExcess(torsionWithGradient(DistanceField.torsionPoints(p, set)).tau, set);
                e += weight * excess * excess;
            }
            return e;
        }
        pub fn gradient(ctx: @This(), p: []const f64, g: []f64) f64 {
            ctx.field.gradient(p, g);
            for (ctx.twists) |set| {
                const t = torsionWithGradient(DistanceField.torsionPoints(p, set));
                const excess = DistanceField.torsionExcess(t.tau, set);
                if (excess == 0.0) continue;
                for (0..4) |a| {
                    for (0..3) |x| g[set.idx[a] * 3 + x] += 2.0 * weight * excess * t.grad[a][x];
                }
            }
            return bfgs.scaleGradient(g);
        }
    };
    return bfgs.minimize(arena, Context{ .field = field, .twists = twists }, pos, .{ .max_iterations = max_iterations });
}

/// The input with its hydrogens as atoms and no coordinates: the molecule
/// every conformer belongs to.
fn withHydrogens(allocator: Allocator, mol: *const Mol) Allocator.Error!Mol {
    var out = try mol.clone(allocator);
    errdefer out.deinit();
    try hydrogens.addHs(&out);
    out.clearCoords();
    return out;
}

/// A conformer whose stereo the UFF step spoils is thrown away and the
/// whole molecule embedded again, at most this many times (for
/// `embedMultiple`, this many on top of the conformers asked for).
const max_spoiled: u32 = 5;

/// Generates a 3D conformer of a sanitized molecule. The result is a new
/// molecule owned by `allocator`: the input with its hydrogens as atoms
/// (after the atoms of the input, which keep their indices) and 3D
/// coordinates.
pub fn embed(allocator: Allocator, mol: *const Mol, options: Options) Error!Mol {
    var diag: Diagnostic = .{};
    defer if (options.diagnostic) |d| {
        d.* = diag;
    };
    var out = try withHydrogens(allocator, mol);
    const n = out.numAtoms();
    if (!constraintsValid(&options, n)) {
        out.deinit();
        diag.invalid_constraints = true;
        return error.EmbedFailed;
    }
    if (n == 0) return out;
    var run: Run = undefined;
    try run.init(allocator, out, options, &diag);
    defer run.deinit();
    const arena = run.arena_state.allocator();

    // The first geometry that passed the checks, kept in case the UFF step
    // never preserves the stereo.
    const fallback = try arena.alloc(Coord, n);
    var have_fallback = false;
    var fallback_rmsd: f64 = 0;

    // With `conformers` above one, embedding goes on after a success and
    // the best one is kept.
    const wanted: u32 = @max(1, options.conformers);
    const best = try arena.alloc(Coord, n);
    var kept: u32 = 0;
    var spoiled: u32 = 0;
    var r: u32 = 0;
    while (kept < wanted and spoiled < max_spoiled) : (r += 1) {
        const outcome = try run.round(r);
        if (outcome == .failed) break;
        if (!have_fallback) {
            @memcpy(fallback, run.coords);
            have_fallback = true;
            fallback_rmsd = run.coord_rmsd;
        }
        switch (outcome) {
            .failed => unreachable,
            .unoptimized => break,
            .spoiled => spoiled += 1,
            .optimized => |o| {
                if (kept == 0 or o.energy < diag.energy) {
                    @memcpy(best, run.optimized);
                    diag.optimized = true;
                    diag.converged = o.converged;
                    diag.energy = o.energy;
                    diag.coord_rmsd = run.coord_rmsd;
                }
                kept += 1;
            },
        }
    }
    if (kept == 0 and !have_fallback) return error.EmbedFailed;
    if (kept == 0) diag.coord_rmsd = fallback_rmsd;
    try run.out.setCoords(if (kept > 0) best else fallback, true);
    return run.takeMol();
}

pub const MultipleOptions = struct {
    /// Conformers to generate before pruning. Conformer k comes from the
    /// random numbers of round k (see `Conformer.round`), so the first
    /// conformers do not change when more are asked for.
    num_conformers: u32 = 10,
    /// Drop a conformer whose heavy-atom RMSD to a conformer already kept
    /// is below this (Angstrom), after superposition and over the
    /// symmetries of the molecule (RDKit's `pruneRmsThresh` with
    /// `useSymmetryForPruning`). Conformers are considered in order of
    /// increasing energy, so the one of lowest energy represents each
    /// group. 0 or less keeps everything.
    prune_rms_thresh: f64 = 0,
    /// Symmetries considered by the pruning, at most (RDKit uses 1000).
    max_matches: usize = 1000,
};

pub const Conformer = struct {
    /// One position per atom of `ConformerSet.mol`.
    coords: []Coord,
    /// UFF energy in kcal/mol; null when the conformer was not optimized
    /// (no optimization asked for, no complete UFF description, or the
    /// optimization spoiled the stereo every time).
    energy: ?f64,
    /// Whether the optimization converged within `max_iterations`.
    converged: bool,
    /// The round whose random numbers gave the conformer: the same seed
    /// and round give the same conformer.
    round: u32,
    /// With `Options.coord_map`: RMSD of those atoms from their positions.
    coord_rmsd: f64 = 0,
};

/// Whether the constraints of `options` fit a molecule of `n` atoms (with
/// hydrogens).
fn constraintsValid(options: *const Options, n: usize) bool {
    if (!options.constrained()) return true;
    const x: Extra = .{
        .custom = options.bounds,
        .coord_map = options.coord_map,
        .distances = options.distance_constraints,
        .torsions = options.torsion_constraints,
    };
    return x.valid(n);
}

/// Conformers of one molecule.
pub const ConformerSet = struct {
    allocator: Allocator,
    /// The input with its hydrogens as atoms (after the atoms of the input,
    /// which keep their indices), without coordinates.
    mol: Mol,
    /// Lowest energy first; unoptimized conformers keep the order of their
    /// rounds.
    conformers: []Conformer,

    pub fn deinit(self: *ConformerSet) void {
        for (self.conformers) |c| self.allocator.free(c.coords);
        self.allocator.free(self.conformers);
        self.mol.deinit();
        self.* = undefined;
    }

    /// Copies conformer `i` into `mol.coords`.
    pub fn select(self: *ConformerSet, i: usize) Allocator.Error!void {
        try self.mol.setCoords(self.conformers[i].coords, true);
    }
};

fn conformerLess(_: void, a: Conformer, b: Conformer) bool {
    if (a.energy) |ea| {
        if (b.energy) |eb| {
            if (ea != eb) return ea < eb;
        } else return true;
    } else if (b.energy != null) return false;
    return a.round < b.round;
}

/// Generates up to `multi.num_conformers` conformers of a sanitized
/// molecule, each embedded and optimized as `embed` does one, then pruned
/// by RMSD. `options.conformers` is not used. Fails only when not one
/// conformer is found.
pub fn embedMultiple(allocator: Allocator, mol: *const Mol, options: Options, multi: MultipleOptions) Error!ConformerSet {
    var diag: Diagnostic = .{};
    defer if (options.diagnostic) |d| {
        d.* = diag;
    };
    var list: std.ArrayList(Conformer) = .empty;
    defer {
        for (list.items) |c| allocator.free(c.coords);
        list.deinit(allocator);
    }
    var out = try withHydrogens(allocator, mol);
    if (!constraintsValid(&options, out.numAtoms())) {
        out.deinit();
        diag.invalid_constraints = true;
        return error.EmbedFailed;
    }
    var run: Run = undefined;
    try run.init(allocator, out, options, &diag);
    defer run.deinit();
    const n = run.out.numAtoms();
    if (n == 0) {
        try list.append(allocator, .{ .coords = &.{}, .energy = null, .converged = false, .round = 0 });
    } else {
        const wanted: u32 = @max(1, multi.num_conformers);
        var fallback: ?[]Coord = null;
        defer if (fallback) |f| allocator.free(f);
        var fallback_round: u32 = 0;
        var fallback_rmsd: f64 = 0;
        var spoiled: u32 = 0;
        var r: u32 = 0;
        while (list.items.len < wanted and spoiled < max_spoiled +| wanted) : (r += 1) {
            switch (try run.round(r)) {
                .failed => break,
                .unoptimized => {
                    try list.ensureUnusedCapacity(allocator, 1);
                    list.appendAssumeCapacity(.{ .coords = try allocator.dupe(Coord, run.coords), .energy = null, .converged = false, .round = r, .coord_rmsd = run.coord_rmsd });
                },
                .spoiled => {
                    spoiled += 1;
                    if (fallback == null) {
                        fallback = try allocator.dupe(Coord, run.coords);
                        fallback_round = r;
                        fallback_rmsd = run.coord_rmsd;
                    }
                },
                .optimized => |o| {
                    try list.ensureUnusedCapacity(allocator, 1);
                    list.appendAssumeCapacity(.{ .coords = try allocator.dupe(Coord, run.optimized), .energy = o.energy, .converged = o.converged, .round = r, .coord_rmsd = run.coord_rmsd });
                },
            }
        }
        if (list.items.len == 0) {
            const f = fallback orelse return error.EmbedFailed;
            try list.ensureUnusedCapacity(allocator, 1);
            fallback = null;
            list.appendAssumeCapacity(.{ .coords = f, .energy = null, .converged = false, .round = fallback_round, .coord_rmsd = fallback_rmsd });
        }
    }
    std.mem.sort(Conformer, list.items, {}, conformerLess);

    if (multi.prune_rms_thresh > 0 and list.items.len > 1) {
        var matches = try alignment.findMatches(allocator, &run.out, &run.out, .{ .heavy_atoms_only = true, .max_matches = multi.max_matches });
        defer matches.deinit();
        var kept: usize = 0;
        for (0..list.items.len) |i| {
            const c = list.items[i];
            var far = true;
            for (list.items[0..kept]) |k| {
                // A molecule always matches itself; with no match (nothing
                // but hydrogens) nothing is pruned.
                const best = alignment.bestAlignment(k.coords, c.coords, &matches, null) orelse continue;
                if (best.rmsd < multi.prune_rms_thresh) {
                    far = false;
                    break;
                }
            }
            if (far) {
                list.items[kept] = c;
                kept += 1;
            } else {
                allocator.free(c.coords);
            }
        }
        list.shrinkRetainingCapacity(kept);
    }

    if (list.items[0].energy) |e| {
        diag.optimized = true;
        diag.energy = e;
        diag.converged = list.items[0].converged;
    }
    diag.coord_rmsd = list.items[0].coord_rmsd;
    const conformers = try list.toOwnedSlice(allocator);
    return .{ .allocator = allocator, .mol = run.takeMol(), .conformers = conformers };
}

/// An atom of a core and the atom of the molecule it stands for.
pub const CorePair = struct { core: AtomIdx, mol: AtomIdx };

/// How the atoms of a core are found in the molecule (`coordMapFromCore`).
pub const CoreMatch = union(enum) {
    /// The first match of the core's heavy atoms, as a substructure
    /// (stereo ignored), in the molecule: `AllChem.ConstrainedEmbed`.
    /// Unlike RDKit, a match that would put a stereocentre of the molecule
    /// into the other configuration (the core fixes the centre and three
    /// of its neighbours) is passed over for the next one that does not.
    substructure,
    /// Given by the caller, from an MCS or a SMARTS match for example.
    pairs: []const CorePair,
};

pub const CoreError = Error || error{
    /// The core has no coordinates.
    NoCoordinates,
    /// The core does not occur in the molecule, or a pair names an atom
    /// either does not have.
    NoCoreMatch,
};

/// The positions of the atoms of `core` (a molecule with coordinates, such
/// as a scaffold cut from a reference conformer) on the atoms of `mol`
/// they match: an `Options.coord_map`. Owned by the caller.
pub fn coordMapFromCore(allocator: Allocator, mol: *const Mol, core: *const Mol, match: CoreMatch) CoreError![]CoordConstraint {
    const coords = core.coords orelse return error.NoCoordinates;
    switch (match) {
        .substructure => {
            var found = try alignment.findMatches(allocator, core, mol, .{ .max_matches = max_core_matches, .symmetrize_terminal_groups = false, .heavy_atoms_only = true });
            defer found.deinit();
            if (found.len() == 0 or found.probe_atoms.len == 0) return error.NoCoreMatch;
            const placed = try allocator.alloc(?Coord, mol.numAtoms());
            defer allocator.free(placed);
            // The first match whose positions keep the stereocentres; the
            // first match when none does.
            var chosen: usize = 0;
            for (0..found.len()) |k| {
                @memset(placed, null);
                for (found.probe_atoms, found.get(k)) |c, m| placed[m] = coords[c];
                if (stereoFitsPlaced(mol, placed)) {
                    chosen = k;
                    break;
                }
            }
            const map = try allocator.alloc(CoordConstraint, found.probe_atoms.len);
            for (found.probe_atoms, found.get(chosen), map) |c, m, *out| out.* = .{ .atom = m, .pos = coords[c] };
            return map;
        },
        .pairs => |pairs| {
            if (pairs.len == 0) return error.NoCoreMatch;
            for (pairs) |p| {
                if (p.core >= core.numAtoms() or p.mol >= mol.numAtoms()) return error.NoCoreMatch;
            }
            const map = try allocator.alloc(CoordConstraint, pairs.len);
            for (pairs, map) |p, *out| out.* = .{ .atom = p.mol, .pos = coords[p.core] };
            return map;
        },
    }
}

/// Matches of a core looked at for one that keeps the stereocentres.
const max_core_matches = 256;

/// Whether the atoms given a position in `placed` leave every tetrahedral
/// centre of `mol` that they fix (the centre and three of its neighbours
/// placed) in the configuration its tag says. Chirality tags are relative
/// to the bond list, followed by an implicit hydrogen.
fn stereoFitsPlaced(mol: *const Mol, placed: []const ?Coord) bool {
    for (mol.atoms.items, 0..) |a, i| {
        if (a.chiral_tag == .none) continue;
        const centre = placed[i] orelse continue;
        const nbrs = mol.bondsOf(@intCast(i));
        // Four references: the neighbours, then an implicit hydrogen.
        if (nbrs.len + @min(a.totalHs(), 1) != 4 or nbrs.len < 3) continue;
        var p: [3]Coord = undefined;
        var got: usize = 0;
        var missing: usize = 3;
        for (nbrs, 0..) |bi, x| {
            if (placed[mol.neighbor(@intCast(i), bi)]) |q| {
                if (got < 3) {
                    p[got] = q;
                    got += 1;
                    continue;
                }
            }
            if (missing == 3) missing = x else got = 0;
        }
        if (got < 3) continue;
        const vol = dot3(sub3(p[0], centre), cross3(sub3(p[1], centre), sub3(p[2], centre)));
        if (@abs(vol) < 0.1) continue;
        // The three placed references in order, then the missing one: an
        // odd permutation of the tag's order when (3 - missing) is odd.
        var ccw = vol > 0;
        if ((3 - missing) % 2 == 1) ccw = !ccw;
        if (ccw != (a.chiral_tag == .ccw)) return false;
    }
    return true;
}

/// RDKit's `AllChem.ConstrainedEmbed`: a conformer of `mol` whose atoms
/// matching `core` sit at the core's coordinates (`Options.coord_map` from
/// `coordMapFromCore`), superposed onto them; `Diagnostic.coord_rmsd`
/// says how closely. Other constraints in `options` are kept.
pub fn constrained(allocator: Allocator, mol: *const Mol, core: *const Mol, match: CoreMatch, options: Options) CoreError!Mol {
    const map = try coordMapFromCore(allocator, mol, core, match);
    defer allocator.free(map);
    var o = options;
    o.coord_map = map;
    return embed(allocator, mol, o);
}

const testing = std.testing;
const root = @import("root.zig");

/// Embeds a SMILES and checks that the conformer reads back as the same
/// molecule through the Molfile writer and reader.
fn expectRoundTrip(smiles: []const u8, options: Options) !void {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, smiles, .{});
    defer m.deinit();
    const want = try root.writeSmiles(allocator, &m, .{});
    defer allocator.free(want);

    var conformer = try embed(allocator, &m, options);
    defer conformer.deinit();
    try testing.expect(conformer.coords_3d);
    var expected_atoms: u32 = m.numAtoms();
    for (m.atoms.items) |a| expected_atoms += a.totalHs();
    try testing.expectEqual(expected_atoms, conformer.numAtoms());
    for (conformer.coords.?) |c| {
        for (c) |x| try testing.expect(std.math.isFinite(x));
    }

    const block = try root.writeMolfile(allocator, &conformer, .{});
    defer allocator.free(block);
    var back = try root.parseMolfile(allocator, block, .{});
    defer back.deinit();
    // A conformer has a configuration at every centre; what the input left
    // open is not compared. Heavy atoms and their bonds keep their order.
    try testing.expectEqual(m.numAtoms(), back.numAtoms());
    for (m.atoms.items, back.atoms.items) |a, *b| {
        if (a.chiral_tag == .none) b.chiral_tag = .none;
        if (a.nontet.shape == .none) b.nontet = .none;
    }
    for (m.bonds.items, back.bonds.items) |a, *b| {
        if (a.stereo == .none) b.stereo = .none;
    }
    const got = try root.writeSmiles(allocator, &back, .{});
    defer allocator.free(got);
    try testing.expectEqualStrings(want, got);
}

test "conformers keep the stereo of the input" {
    const cases = [_][]const u8{
        "CCO",
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "F/C=C/Cl",
        "F/C=C\\Cl",
        "C[C@H](O)[C@@H](N)C(=O)O",
        "C[S@](=O)c1ccccc1",
        "C[C@H]1CC[C@@H](O)CC1",
        "C/C=C/[C@H](C)O",
        "c1ccc2ccccc2c1",
        "CC(=O)Nc1ccccc1",
        "C1CC2CCC1C2",
        "CC#N",
        "O",
        "[Na+].[Cl-]",
        "CCO.C[C@H](N)C(=O)O",
    };
    for (cases) |smiles| {
        expectRoundTrip(smiles, .{}) catch |err| {
            std.debug.print("embedding failed for {s}\n", .{smiles});
            return err;
        };
    }
}

test "the geometry is reasonable" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    var diag: Diagnostic = .{};
    var conformer = try embed(allocator, &m, .{ .diagnostic = &diag });
    defer conformer.deinit();
    try testing.expect(diag.optimized);
    const coords = conformer.coords.?;
    // Bond lengths near the UFF rest lengths, no atoms on top of each other.
    for (conformer.bonds.items) |b| {
        const d = @sqrt(dot3(sub3(coords[b.begin], coords[b.end]), sub3(coords[b.begin], coords[b.end])));
        try testing.expect(d > 0.9 and d < 1.6);
    }
    for (0..coords.len) |i| {
        for (0..i) |j| {
            const v = sub3(coords[i], coords[j]);
            try testing.expect(@sqrt(dot3(v, v)) > 0.9);
        }
    }
    // The benzene ring is flat.
    const ring = [_]u32{ 5, 6, 7, 8, 9, 10 };
    const normal = unit3(cross3(sub3(coords[ring[1]], coords[ring[0]]), sub3(coords[ring[2]], coords[ring[0]])));
    for (ring[3..]) |a| try testing.expect(@abs(dot3(normal, sub3(coords[a], coords[ring[0]]))) < 0.1);
}

test "ETKDG torsions keep the stereo, flatten sp2 centres and make amides trans" {
    const allocator = testing.allocator;
    var model = try embed_torsions.Model.init(allocator, .etkdg_v3);
    defer model.deinit();
    const cases = [_][]const u8{
        "C[C@H](N)C(=O)O",
        "F/C=C\\Cl",
        "C[C@H](O)[C@@H](N)C(=O)O",
        "C[C@H]1CC[C@@H](O)CC1",
        "c1ccc2ccccc2c1",
        "CC#CC(=O)Nc1ccccc1",
        "C1CC2CCC1C2",
        "CCO.C[C@H](N)C(=O)O",
    };
    for (cases) |smiles| {
        expectRoundTrip(smiles, .{ .torsions = .etkdg_v3, .torsion_model = &model }) catch |err| {
            std.debug.print("embedding failed for {s}\n", .{smiles});
            return err;
        };
        // The patterns are compiled on the fly without a model.
        try expectRoundTrip(smiles, .{ .torsions = .sr_etkdg_v3, .optimize = false });
    }
    // N-methylacetamide straight from distance geometry: trans (the methyls
    // anti), the carbonyl carbon flat.
    for ([_]u64{ 1, 2, 3 }) |seed| {
        var m = try root.parseSmiles(allocator, "CC(=O)NC", .{});
        defer m.deinit();
        var conformer = try embed(allocator, &m, .{ .seed = seed, .optimize = false, .torsions = .etkdg_v3, .torsion_model = &model });
        defer conformer.deinit();
        const c = conformer.coords.?;
        try testing.expect(@abs(torsionOf(c, 0, 1, 3, 4)) > 160.0);
        try testing.expect(@abs(torsionOf(c, 2, 1, 3, 4)) < 20.0);
        const v = dot3(sub3(c[0], c[1]), unit3(cross3(sub3(c[2], c[1]), sub3(c[3], c[1]))));
        try testing.expect(@abs(v) < 0.1);
    }
}

fn torsionOf(coords: []const Coord, a: u32, b: u32, c: u32, d: u32) f64 {
    return torsionWithGradient(.{ coords[a], coords[b], coords[c], coords[d] }).tau * 180.0 / pi;
}

test "saturated six-membered rings are chairs and chains are stretched out" {
    const allocator = testing.allocator;
    for ([_]u64{ 1, 2, 3, 4, 5 }) |seed| {
        var ring = try root.parseSmiles(allocator, "CC1CCCCC1", .{});
        defer ring.deinit();
        var conformer = try embed(allocator, &ring, .{ .seed = seed });
        defer conformer.deinit();
        const c = conformer.coords.?;
        var previous: f64 = 0;
        for (0..6) |i| {
            const x: u32 = @intCast(i);
            const tau = torsionOf(c, 1 + x, 1 + (x + 1) % 6, 1 + (x + 2) % 6, 1 + (x + 3) % 6);
            try testing.expect(@abs(tau) > 45.0 and @abs(tau) < 70.0);
            // Alternating signs: a chair, not a twist-boat.
            if (i > 0) try testing.expect((tau > 0) != (previous > 0));
            previous = tau;
        }

        var chain = try root.parseSmiles(allocator, "CCCCOCC", .{});
        defer chain.deinit();
        var stretched = try embed(allocator, &chain, .{ .seed = seed });
        defer stretched.deinit();
        for (0..4) |i| {
            const x: u32 = @intCast(i);
            try testing.expect(@abs(torsionOf(stretched.coords.?, x, x + 1, x + 2, x + 3)) > 150.0);
        }
    }
}

test "the best of several conformers is no worse than the first" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "C[C@@H]1[C@@H](CC[C@@H](O1)O)OC(=O)C", .{});
    defer m.deinit();
    var one: Diagnostic = .{};
    var a = try embed(allocator, &m, .{ .diagnostic = &one });
    defer a.deinit();
    var several: Diagnostic = .{};
    var b = try embed(allocator, &m, .{ .conformers = 4, .diagnostic = &several });
    defer b.deinit();
    try testing.expect(one.optimized and several.optimized);
    try testing.expect(several.energy <= one.energy + 1e-9);
    try testing.expectApproxEqAbs(several.energy, try uff.energy(allocator, &b, .{}), 1e-6);
}

test "several conformers: energies sorted, rounds reproducible, pruning by RMSD" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "OCC[C@H](C)CCCCN", .{});
    defer m.deinit();
    var set = try embedMultiple(allocator, &m, .{}, .{ .num_conformers = 6 });
    defer set.deinit();
    try testing.expectEqual(@as(usize, 6), set.conformers.len);
    for (set.conformers[1..], 0..) |c, i| try testing.expect(c.energy.? >= set.conformers[i].energy.?);
    // A conformer is its round's, whatever else is generated: the first
    // round is what `embed` returns for the same seed.
    var single = try embed(allocator, &m, .{});
    defer single.deinit();
    for (set.conformers) |c| {
        if (c.round != 0) continue;
        try testing.expectEqualSlices(Coord, single.coords.?, c.coords);
    }
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const all = try arena_state.allocator().alloc(AtomIdx, set.mol.numAtoms());
    for (all, 0..) |*a, i| a.* = @intCast(i);
    for (set.conformers) |c| {
        try set.mol.setCoords(c.coords, true);
        try testing.expectApproxEqAbs(c.energy.?, try uff.energy(allocator, &set.mol, .{}), 1e-6);
        try testing.expect(try stereoMatches(arena_state.allocator(), &set.mol, all, c.coords));
    }

    var pruned = try embedMultiple(allocator, &m, .{}, .{ .num_conformers = 6, .prune_rms_thresh = 0.5 });
    defer pruned.deinit();
    try testing.expect(pruned.conformers.len >= 1 and pruned.conformers.len <= 6);
    try testing.expectEqual(set.conformers[0].round, pruned.conformers[0].round);
    var matches = try alignment.findMatches(allocator, &pruned.mol, &pruned.mol, .{ .heavy_atoms_only = true });
    defer matches.deinit();
    for (pruned.conformers, 0..) |a, i| {
        for (pruned.conformers[0..i]) |b| {
            try testing.expect(alignment.bestAlignment(b.coords, a.coords, &matches, null).?.rmsd >= 0.5);
        }
    }
    // A threshold nothing passes leaves one conformer.
    var one = try embedMultiple(allocator, &m, .{}, .{ .num_conformers = 4, .prune_rms_thresh = 100 });
    defer one.deinit();
    try testing.expectEqual(@as(usize, 1), one.conformers.len);
}

test "several conformers without optimization keep their rounds' order" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "CCOC(=O)C", .{});
    defer m.deinit();
    var set = try embedMultiple(allocator, &m, .{ .optimize = false }, .{ .num_conformers = 3 });
    defer set.deinit();
    try testing.expectEqual(@as(usize, 3), set.conformers.len);
    for (set.conformers, 0..) |c, i| {
        try testing.expectEqual(@as(?f64, null), c.energy);
        try testing.expectEqual(@as(u32, @intCast(i)), c.round);
    }
    try set.select(2);
    try testing.expect(set.mol.coords_3d);
}

test "MMFF as the force field of the optimization" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "C[C@@H]1[C@@H](CC[C@@H](O1)O)OC(=O)C", .{});
    defer m.deinit();
    inline for (.{ ForceFieldKind.mmff94, ForceFieldKind.mmff94s }) |kind| {
        var diag: Diagnostic = .{};
        var conformer = try embed(allocator, &m, .{ .force_field = kind, .conformers = 2, .diagnostic = &diag });
        defer conformer.deinit();
        try testing.expect(diag.optimized and diag.converged);
        const variant: mmff.Variant = if (kind == .mmff94) .mmff94 else .mmff94s;
        try testing.expectApproxEqAbs(diag.energy, try mmff.energy(allocator, &conformer, .{ .variant = variant }), 1e-6);
    }
    // No MMFF types: the distance geometry result.
    var b = try root.parseSmiles(allocator, "CB(C)C", .{});
    defer b.deinit();
    var diag: Diagnostic = .{};
    var conformer = try embed(allocator, &b, .{ .force_field = .mmff94, .diagnostic = &diag });
    defer conformer.deinit();
    try testing.expect(!diag.optimized);
}

test "a molecule without UFF types keeps the distance geometry result" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "C[Zn]C", .{});
    defer m.deinit();
    var diag: Diagnostic = .{};
    var conformer = try embed(allocator, &m, .{ .diagnostic = &diag });
    defer conformer.deinit();
    try testing.expect(!diag.optimized);
    const c = conformer.coords.?;
    const d = @sqrt(dot3(sub3(c[0], c[1]), sub3(c[0], c[1])));
    try testing.expect(d > 1.5 and d < 2.5);
}

test "a nitrogen centre the 3D reader leaves alone is still enforced" {
    const allocator = testing.allocator;
    // The bridgehead nitrogen of an azabicycloheptane keeps its mark in
    // SMILES; no reader takes it from coordinates.
    for ([_][]const u8{ "C[C@H]1C[N@]2CC[C@@H]1C2", "C[C@H]1C[N@@]2CC[C@H]1C2" }) |smiles| {
        var m = try root.parseSmiles(allocator, smiles, .{});
        defer m.deinit();
        var nitrogen: ?AtomIdx = null;
        for (m.atoms.items, 0..) |a, i| {
            if (a.atomic_num == 7 and a.chiral_tag != .none) nitrogen = @intCast(i);
        }
        try testing.expect(nitrogen != null);
        var conformer = try embed(allocator, &m, .{});
        defer conformer.deinit();
        const tag = conformer.atoms.items[nitrogen.?].chiral_tag;
        try testing.expect(handednessMatches(&conformer, nitrogen.?, conformer.coords.?, tag));
        try testing.expect(!handednessMatches(&conformer, nitrogen.?, conformer.coords.?, tag.flipped()));
    }
}

test "atropisomers keep their configuration, well off the plane" {
    const allocator = testing.allocator;
    // A biaryl turned after distance geometry, and one whose axis is in a
    // twelve-membered ring (a volume in distance geometry), each way round
    // and with and without the optimization.
    const inputs = [_][]const u8{
        "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|",
        "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wD:7.7|",
        "C1CCCOc2ccccc2-c2ccccc2OCC1 |wU:10.9|",
        "C1CCCOc2ccccc2-c2ccccc2OCC1 |wD:10.9|",
    };
    for (inputs) |smiles| {
        var m = try root.parseSmiles(allocator, smiles, .{});
        defer m.deinit();
        try testing.expect(atrop.hasAny(&m));
        for ([_]bool{ true, false }) |optimize| {
            for (1..4) |seed| {
                var conformer = try embed(allocator, &m, .{ .seed = seed, .optimize = optimize });
                defer conformer.deinit();
                for (conformer.bonds.items, 0..) |b, bi| {
                    if (b.atrop == .none) continue;
                    const s = atrop.twist(&conformer, @intCast(bi), conformer.coords.?, .{ 0, 0 }).?;
                    try testing.expect(@abs(s) >= min_atrop_twist);
                    try testing.expectEqual(b.atrop == .cw, s > 0);
                }
            }
        }
    }
}

test "coordination centres are embedded" {
    try expectRoundTrip("[OH2][Mn]([OH2])([OH2])([OH2])([OH2])[OH2]", .{});
    try expectRoundTrip("F[P](F)(F)(F)F", .{});
}

test "broken geometries are recognized" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "CCC", .{});
    defer m.deinit();
    var conformer = try embed(allocator, &m, .{});
    defer conformer.deinit();
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const topo = try buildTopology(arena_state.allocator(), &conformer);
    const atoms = try arena_state.allocator().alloc(AtomIdx, conformer.numAtoms());
    for (atoms, 0..) |*a, i| a.* = @intCast(i);
    const coords = conformer.coords.?;
    try testing.expect(geometrySane(&topo, atoms, coords, &.{}));

    // The chain pulled out straight.
    const saved = coords[2];
    const along = sub3(coords[1], coords[0]);
    coords[2] = .{ coords[1][0] + along[0], coords[1][1] + along[1], coords[1][2] + along[2] };
    try testing.expect(!geometrySane(&topo, atoms, coords, &.{}));
    // A bond stretched by half.
    coords[2] = .{
        coords[1][0] + 1.5 * (saved[0] - coords[1][0]),
        coords[1][1] + 1.5 * (saved[1] - coords[1][1]),
        coords[1][2] + 1.5 * (saved[2] - coords[1][2]),
    };
    try testing.expect(!geometrySane(&topo, atoms, coords, &.{}));
    coords[2] = saved;
    try testing.expect(geometrySane(&topo, atoms, coords, &.{}));
}

test "the same seed gives the same coordinates" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "C[C@H](N)C(=O)N[C@@H](CO)C(=O)O", .{});
    defer m.deinit();
    var a = try embed(allocator, &m, .{ .seed = 7 });
    defer a.deinit();
    var b = try embed(allocator, &m, .{ .seed = 7 });
    defer b.deinit();
    var c = try embed(allocator, &m, .{ .seed = 8 });
    defer c.deinit();
    try testing.expectEqualSlices(Coord, a.coords.?, b.coords.?);
    var differs = false;
    for (a.coords.?, c.coords.?) |x, y| differs = differs or x[0] != y[0];
    try testing.expect(differs);
}

test "without optimization the distance geometry result is returned" {
    try expectRoundTrip("C[C@H](N)C(=O)O", .{ .optimize = false });
    try expectRoundTrip("F/C=C\\Cl", .{ .optimize = false });
}

test "an impossible geometry is reported, not returned" {
    const allocator = testing.allocator;
    // Cyclobutene with its ring double bond marked trans.
    var m = try root.parseSmiles(allocator, "C1CC=C1", .{});
    defer m.deinit();
    const bond = &m.bonds.items[m.bondBetween(2, 3).?];
    bond.stereo = .trans;
    bond.stereo_atoms = .{ 1, 0 };
    var diag: Diagnostic = .{};
    try testing.expectError(error.EmbedFailed, embed(allocator, &m, .{ .max_attempts = 4, .diagnostic = &diag }));
    try testing.expect(diag.attempts > 0 or diag.failed_bounds > 0);
}

test "the random numbers do not depend on the platform" {
    var rng = Rng.init(42);
    try testing.expectEqual(@as(u64, 1546998764402558742), rng.next());
    try testing.expectEqual(@as(u64, 6990951692964543102), rng.next());
}

test "the distance geometry gradients agree with finite differences" {
    // Five points with every kind of term active.
    var v = [_]f64{
        0,   1.6, 2.6, 3.0, 9.0,
        1.4, 0,   1.6, 2.6, 3.9,
        2.3, 1.4, 0,   1.6, 2.6,
        2.5, 2.3, 1.4, 0,   1.6,
        3.5, 3.0, 2.3, 1.4, 0,
    };
    var kind = [_]u8{ 0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 0, 3, 2, 1, 0 };
    const bounds: Bounds = .{ .n = 5, .v = &v, .kind = &kind };
    const volumes = [_]VolumeSet{.{ .center = 1, .idx = .{ 0, 2, 3, 4 }, .lower = 5.0, .upper = 100.0 }};
    const torsions = [_]TorsionSet{.{ .idx = .{ 0, 1, 2, 3 }, .target = 1.0, .tolerance = 0.1 }};
    var rng = Rng.init(3);
    for ([_]usize{ 3, 4 }) |dim| {
        var pos: [20]f64 = undefined;
        for (pos[0 .. 5 * dim]) |*x| x.* = 3.0 * rng.uniform();
        for ([_]bool{ false, true }) |harmonic| {
            const field: DistanceField = .{
                .dim = dim,
                .bounds = &bounds,
                .mode = if (harmonic) .harmonic else .relative,
                .volumes = &volumes,
                .volume_weight = 0.7,
                .fourth_dim_weight = 0.3,
                .torsions = &torsions,
                .torsion_weight = 2.0,
                .scale_gradient = false,
            };
            var grad: [20]f64 = undefined;
            _ = field.gradient(pos[0 .. 5 * dim], grad[0 .. 5 * dim]);
            const h = 1e-6;
            for (0..5 * dim) |i| {
                const saved = pos[i];
                pos[i] = saved + h;
                const up = field.energy(pos[0 .. 5 * dim]);
                pos[i] = saved - h;
                const down = field.energy(pos[0 .. 5 * dim]);
                pos[i] = saved;
                const numeric = (up - down) / (2.0 * h);
                try testing.expectApproxEqAbs(numeric, grad[i], 1e-5 * @max(1.0, @abs(numeric)));
            }
        }
    }
}

test "triangle smoothing tightens and detects contradictions" {
    var v = [_]f64{
        0,   1.5, 1000,
        1.4, 0,   1.5,
        0,   1.4, 0,
    };
    var kind: [9]u8 = @splat(0);
    var bounds: Bounds = .{ .n = 3, .v = &v, .kind = &kind };
    try testing.expect(triangleSmooth(&bounds, 0.0));
    try testing.expectApproxEqAbs(@as(f64, 3.0), bounds.upper(0, 2).*, 1e-12);

    var w = [_]f64{
        0,   1.5, 1.0,
        1.4, 0,   1.5,
        5.0, 1.4, 0,
    };
    var bad: Bounds = .{ .n = 3, .v = &w, .kind = &kind };
    try testing.expect(!triangleSmooth(&bad, 0.0));
}

// `formal/ZchemFormal/Graph/TriangleTheorems.lean` proves that one pass over
// non-negative consistent bounds is a fixpoint in exact arithmetic
// (`smooth_idempotent`): the lower bounds need no second pass although they
// are computed from upper bounds that later pivots still lower.
test "a second smoothing pass changes nothing when the sums are exact" {
    var prng = std.Random.DefaultPrng.init(20261209);
    const random = prng.random();
    var kind: [36]u8 = @splat(0);
    var accepted: usize = 0;
    for (0..4000) |round| {
        const n: usize = 3 + round % 4;
        var v: [36]f64 = @splat(0);
        // Small integers: every sum and difference is exact in f64.
        for (0..n) |i| {
            for (i + 1..n) |j| {
                const up = random.intRangeAtMost(u32, 1, 12);
                v[i * n + j] = @floatFromInt(up);
                v[j * n + i] = @floatFromInt(random.intRangeAtMost(u32, 0, up));
            }
        }
        var bounds: Bounds = .{ .n = n, .v = v[0 .. n * n], .kind = kind[0 .. n * n] };
        if (!triangleSmooth(&bounds, 0.0)) continue;
        accepted += 1;
        // Closed: triangle inequality above, its inverse below.
        for (0..n) |i| {
            for (0..n) |j| {
                if (i == j) continue;
                try testing.expect(bounds.lower(i, j).* <= bounds.upper(i, j).*);
                for (0..n) |k| {
                    if (k == i or k == j) continue;
                    try testing.expect(bounds.upper(i, j).* <= bounds.upper(i, k).* + bounds.upper(k, j).*);
                    try testing.expect(bounds.lower(i, j).* >= bounds.lower(i, k).* - bounds.upper(k, j).*);
                }
            }
        }
        const once = v;
        try testing.expect(triangleSmooth(&bounds, 0.0));
        try testing.expectEqualSlices(f64, once[0 .. n * n], v[0 .. n * n]);
    }
    try testing.expect(accepted > 1000);
}

test "in f64 a second smoothing pass can move a bound by one ulp" {
    // A chain 0-1-2-3. The first pass reaches the pair (0, 3) through
    // pivot 2 as (1.523 + 1.741) + 1.671; the second also sees
    // 1.523 + (1.741 + 1.671) through pivot 1, which rounds one ulp lower.
    // RDKit's `DoTriangleSmoothing` gives the same bits in both passes.
    var v = [_]f64{
        0,     1.523, 1000,  1000,
        1.513, 0,     1.741, 1000,
        0,     1.731, 0,     1.671,
        0,     0,     1.661, 0,
    };
    var kind: [16]u8 = @splat(0);
    var bounds: Bounds = .{ .n = 4, .v = &v, .kind = &kind };
    try testing.expect(triangleSmooth(&bounds, 0.0));
    const once = v;
    try testing.expectEqual(@as(f64, 0x1.3bd70a3d70a3ep+2), bounds.upper(0, 3).*);
    try testing.expectEqual(@as(f64, 0x1.a1cac083126eap+1), bounds.upper(0, 2).*);
    try testing.expectEqual(@as(f64, 0x1.b4bc6a7ef9db2p+1), bounds.upper(1, 3).*);
    try testing.expectEqual(@as(f64, 0x1.a9fbe76c8b440p-3), bounds.lower(0, 2).*);
    try testing.expectEqual(@as(f64, 0x1.eb851eb851ec0p-5), bounds.lower(1, 3).*);
    try testing.expect(triangleSmooth(&bounds, 0.0));
    try testing.expectEqual(@as(f64, 0x1.3bd70a3d70a3dp+2), bounds.upper(0, 3).*);
    for (once, v, 0..) |a, b, at| {
        if (at != 3) try testing.expectEqual(a, b);
    }
}

test "smoothing does not check a matrix of two points" {
    // Every check of a pair happens at a pivot that is a third point
    // (`consistent_of_smooth_some` and `smooth_two` in the Lean files), so
    // with two points a lower bound above the upper bound goes unnoticed.
    // RDKit's `DoTriangleSmoothing` returns true here as well.
    var v = [_]f64{ 0, 1, 5, 0 };
    var kind: [4]u8 = @splat(0);
    var two: Bounds = .{ .n = 2, .v = &v, .kind = &kind };
    try testing.expect(triangleSmooth(&two, 0.0));
    var w = [_]f64{
        0, 1, 9,
        5, 0, 9,
        0, 0, 0,
    };
    var kind3: [9]u8 = @splat(0);
    var three: Bounds = .{ .n = 3, .v = &w, .kind = &kind3 };
    try testing.expect(!triangleSmooth(&three, 0.0));
}

fn distanceOf(coords: []const Coord, i: u32, j: u32) f64 {
    const d = sub3(coords[i], coords[j]);
    return @sqrt(dot3(d, d));
}

test "the public bounds matrix is the embedder's" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "CC(=O)Nc1ccccc1", .{});
    defer m.deinit();
    var bm = try boundsMatrix(allocator, &m, .{});
    defer bm.deinit();
    try testing.expectEqual(@as(usize, 19), bm.n);
    try testing.expectEqual(PairKind.bond, bm.pairKind(0, 1));
    try testing.expectEqual(PairKind.angle, bm.pairKind(0, 2));
    try testing.expectEqual(PairKind.torsion, bm.pairKind(0, 4));
    for (0..bm.n) |i| {
        for (i + 1..bm.n) |j| {
            try testing.expect(bm.lower(i, j) <= bm.upper(i, j));
            for (0..bm.n) |k| {
                if (k == i or k == j) continue;
                try testing.expect(bm.upper(i, j) <= bm.upper(i, k) + bm.upper(k, j) + 1e-9);
            }
        }
    }
    // Without smoothing the far pairs keep the open upper bound.
    var raw = try boundsMatrix(allocator, &m, .{ .smooth = false });
    defer raw.deinit();
    try testing.expectEqual(max_upper, raw.upper(0, 8));
    try testing.expect(bm.upper(0, 8) < max_upper);
    var heavy = try boundsMatrix(allocator, &m, .{ .add_hydrogens = false });
    defer heavy.deinit();
    try testing.expectEqual(@as(usize, 10), heavy.n);

    // Embedding with the matrix unchanged is embedding without it.
    var a = try embed(allocator, &m, .{});
    defer a.deinit();
    var b = try embed(allocator, &m, .{ .bounds = &bm });
    defer b.deinit();
    for (a.coords.?, b.coords.?) |p, q| {
        for (0..3) |x| try testing.expectApproxEqAbs(p[x], q[x], 1e-3);
    }
    // A matrix of another molecule is refused.
    var diag: Diagnostic = .{};
    try testing.expectError(error.EmbedFailed, embed(allocator, &m, .{ .bounds = &heavy, .diagnostic = &diag }));
    try testing.expect(diag.invalid_constraints);
}

test "distance and torsion constraints are kept" {
    const allocator = testing.allocator;
    // The ends of a chain brought together, as a macrocyclization would.
    var m = try root.parseSmiles(allocator, "OCCCCCCCCCO", .{});
    defer m.deinit();
    const dc = [_]DistanceConstraint{.{ .i = 0, .j = 10, .min = 3.0, .max = 3.5 }};
    for ([_]bool{ true, false }) |optimize| {
        var c = try embed(allocator, &m, .{ .distance_constraints = &dc, .optimize = optimize });
        defer c.deinit();
        const d = distanceOf(c.coords.?, 0, 10);
        try testing.expect(d > 2.9 and d < 3.6);
    }
    // Butane held gauche, on either side.
    var butane = try root.parseSmiles(allocator, "CCCC", .{});
    defer butane.deinit();
    for ([_]f64{ 60.0, -60.0 }) |angle| {
        const tc = [_]TorsionConstraint{.{ .atoms = .{ 0, 1, 2, 3 }, .angle = angle, .tolerance = 5.0 }};
        var c = try embed(allocator, &butane, .{ .torsion_constraints = &tc });
        defer c.deinit();
        try testing.expect(@abs(torsionOf(c.coords.?, 0, 1, 2, 3) - angle) < 8.0);
    }
    // Atoms the molecule does not have.
    const bad = [_]DistanceConstraint{.{ .i = 0, .j = 99, .min = 3.0, .max = 3.5 }};
    try testing.expectError(error.EmbedFailed, embed(allocator, &m, .{ .distance_constraints = &bad }));
}

test "a core keeps the coordinates of its reference" {
    const allocator = testing.allocator;
    var ref_mol = try root.parseSmiles(allocator, "O=C(N[C@@H]1CCCC[C@H]1C)c1ccccc1", .{});
    defer ref_mol.deinit();
    var ref = try embed(allocator, &ref_mol, .{ .seed = 3 });
    defer ref.deinit();
    // The heavy atoms of the reference as the core of a larger molecule.
    var mol = try root.parseSmiles(allocator, "O=C(N[C@@H]1CCCC[C@H]1C)c1ccc(OCCN)cc1", .{});
    defer mol.deinit();
    var core = try ref.clone(allocator);
    defer core.deinit();
    try hydrogens.removeHs(&core);
    const map = try coordMapFromCore(allocator, &mol, &core, .substructure);
    defer allocator.free(map);
    try testing.expectEqual(@as(usize, 16), map.len);
    for ([_]u64{ 1, 2, 3 }) |seed| {
        var diag: Diagnostic = .{};
        var c = try constrained(allocator, &mol, &core, .substructure, .{ .seed = seed, .diagnostic = &diag });
        defer c.deinit();
        try testing.expect(diag.optimized);
        try testing.expect(diag.coord_rmsd < 0.1);
        // The atoms are where the core has them.
        for (map) |p| {
            const d = sub3(c.coords.?[p.atom], p.pos);
            try testing.expect(@sqrt(dot3(d, d)) < 0.25);
        }
    }
    var other = try root.parseSmiles(allocator, "CCO", .{});
    defer other.deinit();
    try testing.expectError(error.NoCoreMatch, constrained(allocator, &other, &core, .substructure, .{}));
}

test "an sp2 nitrogen shared by two four-membered rings" {
    // Flat, its third bond would lie on a line with the second.
    try expectRoundTrip("C1C2C=CN2C1=O", .{});
    try expectRoundTrip("C1[C@@H]([C@H](O[C@H]1N2[C@@H]3C=CN3C2=O)COP(=O)(O)O)O", .{});
}

test "marks that cannot be had together are given up early" {
    const allocator = testing.allocator;
    // A bicyclo[3.1.0] ring fusion marked trans.
    var m = try root.parseSmiles(allocator, "NC1[C@@H]2[C@@H]1CNC2", .{});
    defer m.deinit();
    var diag: Diagnostic = .{};
    try testing.expectError(error.EmbedFailed, embed(allocator, &m, .{ .diagnostic = &diag }));
    try testing.expect(diag.gave_up);
    try testing.expectEqual(@as(u32, give_up_chirality), diag.attempts);
    // Marked cis, it embeds.
    var cis = try root.parseSmiles(allocator, "NC1[C@H]2[C@@H]1CNC2", .{});
    defer cis.deinit();
    var c = try embed(allocator, &cis, .{});
    defer c.deinit();
}

test "a core match that keeps the stereocentres is chosen" {
    const allocator = testing.allocator;
    // The cyclopropane of the core maps onto the molecule's two ways; one
    // of them puts the CH2N carbon into the other configuration.
    var mol = try root.parseSmiles(allocator, "C[C@H]1C[C@@H]1CN", .{});
    defer mol.deinit();
    var ref = try embed(allocator, &mol, .{ .seed = 5 });
    defer ref.deinit();
    const pos = ref.coords.?;
    // Core NCC1CC1: N, CH2, ring CH, then the ring's other two carbons,
    // given the molecule's positions in both orders.
    for ([_][2]usize{ .{ 1, 2 }, .{ 2, 1 } }) |order| {
        var core = try root.parseSmiles(allocator, "NCC1CC1", .{});
        defer core.deinit();
        try core.setCoords(&.{ pos[5], pos[4], pos[3], pos[order[0]], pos[order[1]] }, true);
        var diag: Diagnostic = .{};
        var c = try constrained(allocator, &mol, &core, .substructure, .{ .diagnostic = &diag, .max_attempts = 30 });
        defer c.deinit();
        try testing.expect(diag.coord_rmsd < 0.1);
    }
}

test "a core with a strained geometry of its own" {
    const allocator = testing.allocator;
    // The core's middle carbon is straight, which the geometry check would
    // refuse in any conformer; the core is the caller's to give.
    var mol = try root.parseSmiles(allocator, "CCCCO", .{});
    defer mol.deinit();
    var core = try root.parseSmiles(allocator, "CCCC", .{});
    defer core.deinit();
    try core.setCoords(&.{ .{ -1.52, 0, 0 }, .{ 0, 0, 0 }, .{ 1.52, 0, 0 }, .{ 2.03, 1.43, 0 } }, true);
    var diag: Diagnostic = .{};
    var c = try constrained(allocator, &mol, &core, .substructure, .{ .diagnostic = &diag, .max_attempts = 30 });
    defer c.deinit();
    // The optimization opens the angle a little against the tethers.
    try testing.expect(diag.coord_rmsd < 0.5);
}

test "extra points of a bounds matrix" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "c1ccccc1CCCO", .{});
    defer m.deinit();
    var bm = try boundsMatrix(allocator, &m, .{});
    defer bm.deinit();
    const ring = [_]AtomIdx{ 0, 1, 2, 3, 4, 5 };
    const c = try bm.addCentroid(&ring, 0.01);
    try testing.expectEqual(bm.num_atoms, c);
    try testing.expect(bm.lower(c, 0) > 1.3 and bm.upper(c, 0) < 1.5);
    // The ring centre close to the hydroxyl oxygen.
    bm.restrain(c, 9, 3.0, 3.4);
    try testing.expect(bm.smooth(0.0));
    var copy = try bm.clone(allocator);
    defer copy.deinit();
    var conf = try embed(allocator, &m, .{ .bounds = &copy });
    defer conf.deinit();
    var centre: Coord = .{ 0, 0, 0 };
    for (ring) |a| {
        for (0..3) |x| centre[x] += conf.coords.?[a][x] / 6.0;
    }
    const d = sub3(centre, conf.coords.?[9]);
    const dist = @sqrt(dot3(d, d));
    try testing.expect(dist > 2.9 and dist < 3.5);
}

test "ETKDGv3 embeds aliphatic nitrile and alkyne without zero planarity budget" {
    const allocator = testing.allocator;
    inline for (.{ "CC#N", "C#CCN" }) |smi| {
        var m = try root.parseSmiles(allocator, smi, .{});
        defer m.deinit();
        var conf = try embed(allocator, &m, .{ .torsions = .etkdg_v3, .seed = 42, .max_attempts = 20 });
        defer conf.deinit();
        try testing.expect(conf.coords != null);
    }
}
