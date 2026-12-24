//! Torsion fingerprints and the torsion fingerprint deviation (TFD) of
//! Schulz-Gasch, Schaerfe, Guba and Rarey (J. Chem. Inf. Model. 2012, 52,
//! 1499), a port of RDKit's `rdkit/Chem/TorsionFingerprints.py` (Sereina
//! Riniker), function by function:
//!
//! - `torsionLists` (`CalculateTorsionLists`): one torsion per rotatable
//!   bond outside rings, measured from reference neighbours picked by Morgan
//!   invariants (all of the symmetric ones when they are equivalent), and
//!   one torsion per ring (the mean absolute torsion around it);
//! - `torsionAngles` (`CalculateTorsionAngles`): the angles in one
//!   conformer, in degrees from 0 to 360;
//! - `torsionWeights` (`CalculateTorsionWeights`): weights that fall off
//!   with the topological distance from the most central bond;
//! - `tfd` (`CalculateTFD`), and the wrappers `tfdBetweenConformers`,
//!   `tfdBetweenMolecules` and `tfdMatrix`.
//!
//! The molecule is used as given: hydrogen atoms in the graph take part in
//! the Morgan invariants and the distances, as they do in RDKit for a
//! molecule with explicit hydrogens. Rings are zchem's (`rings.zig`), which
//! equal RDKit's symmetrized SSSR except for some cages.
//!
//! Ties between atoms whose distances are spread alike (the most central
//! atom) are broken as RDKit's script breaks them: the standard deviation is
//! computed the way numpy computes it (pairwise summation), so that equal
//! sets of distances in different orders round alike in both.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const alignment = @import("align.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;

/// How the deviation of a torsion is normalized.
pub const MaxDev = enum {
    /// Every torsion outside rings by 180 degrees (RDKit's default).
    equal,
    /// Each torsion by the largest deviation its symmetry allows (180, 90,
    /// 60 or 30 degrees), as in the paper.
    spec,
};

pub const Options = struct {
    max_dev: MaxDev = .equal,
    /// Radius of the Morgan invariants that decide which neighbours are
    /// equivalent; 0 uses the connectivity invariants themselves.
    symm_radius: u32 = 2,
    /// Single bonds next to a triple bond (or an allene centre) get no
    /// torsion. Off, the torsion is measured across the linear stretch,
    /// from the first atoms beyond it.
    ignore_colinear_bonds: bool = true,
    /// Weigh the torsions by their distance from the central bond.
    use_weights: bool = true,
};

pub const Error = Allocator.Error || error{
    /// No atom with two heavy neighbours bonded to another such atom: there
    /// is no central bond.
    NoCentralBond,
    /// The two atoms given as the central bond are not bonded.
    NotBonded,
    /// The molecules are not the same molecule (canonical SMILES differ).
    DifferentMolecules,
    /// A molecule has no coordinates.
    NoCoordinates,
};

/// One entry of a torsion fingerprint.
pub const Torsion = struct {
    /// For a bond outside rings, the quartets of atoms whose torsions
    /// stand for it (more than one when reference neighbours are
    /// equivalent); for a ring, one quartet per ring bond.
    quartets: []const [4]AtomIdx,
    /// Normalization of the deviation, in degrees.
    max_dev: f64,
    ring: bool,
};

/// The torsions of a molecule: those of bonds outside rings first, then one
/// per ring.
pub const TorsionLists = struct {
    arena: std.heap.ArenaAllocator,
    torsions: []Torsion,
    num_non_ring: usize,
    /// Torsion t has its angles at `angles[offsets[t]..offsets[t + 1]]` of
    /// the slice `torsionAngles` fills: one per quartet outside rings, one
    /// per ring.
    offsets: []u32,

    pub fn deinit(self: *TorsionLists) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn nonRing(self: *const TorsionLists) []const Torsion {
        return self.torsions[0..self.num_non_ring];
    }

    pub fn ringTorsions(self: *const TorsionLists) []const Torsion {
        return self.torsions[self.num_non_ring..];
    }

    /// Length of the slice `torsionAngles` fills.
    pub fn numAngles(self: *const TorsionLists) usize {
        return self.offsets[self.offsets.len - 1];
    }
};

fn isHydrogen(mol: *const Mol, a: AtomIdx) bool {
    return mol.atoms.items[a].atomic_num == 1;
}

/// `_getHeavyAtomNeighbors`: heavy neighbours of `atom` in bond order,
/// leaving out `except`.
fn heavyNeighbors(arena: Allocator, mol: *const Mol, atom: AtomIdx, except: ?AtomIdx) Allocator.Error![]AtomIdx {
    var list: std.ArrayList(AtomIdx) = .empty;
    for (mol.bondsOf(atom)) |bi| {
        const o = mol.neighbor(atom, bi);
        if (isHydrogen(mol, o)) continue;
        if (except) |e| if (o == e) continue;
        try list.append(arena, o);
    }
    return list.items;
}

fn countHeavyNeighbors(mol: *const Mol, atom: AtomIdx) usize {
    var n: usize = 0;
    for (mol.bondsOf(atom)) |bi| n += @intFromBool(!isHydrogen(mol, mol.neighbor(atom, bi)));
    return n;
}

/// The middle atoms and the heavy neighbours on either side of a bond (or a
/// pair of atoms standing for one) that gets a torsion.
const TorsionBond = struct {
    a1: AtomIdx,
    a2: AtomIdx,
    nb1: []AtomIdx,
    nb2: []AtomIdx,
};

/// `_getBondsForTorsions`.
fn bondsForTorsions(arena: Allocator, mol: *Mol, ignore_colinear_bonds: bool) Allocator.Error![]TorsionBond {
    const n = mol.numAtoms();
    // Atoms of triple bonds (`*#*`) and allene centres (`[$([C](=*)=*)]`)
    // cannot be the middle of a torsion.
    const flags = try arena.alloc(bool, n);
    for (flags, 0..) |*f, i| {
        const a: AtomIdx = @intCast(i);
        var doubles: u32 = 0;
        var triple = false;
        for (mol.bondsOf(a)) |bi| {
            switch (mol.bonds.items[bi].order) {
                .double => doubles += 1,
                .triple => triple = true,
                else => {},
            }
        }
        const atom = mol.atoms.items[a];
        f.* = triple or (atom.atomic_num == 6 and !atom.is_aromatic and doubles >= 2);
    }
    const info = try mol.ringInfo();
    const done = try arena.alloc(bool, mol.numBonds());
    @memset(done, false);
    var list: std.ArrayList(TorsionBond) = .empty;
    for (mol.bonds.items, 0..) |bond, bi| {
        if (info.bond_in_ring[bi]) continue;
        var a1 = bond.begin;
        var a2 = bond.end;
        var nb1 = try heavyNeighbors(arena, mol, a1, a2);
        var nb2 = try heavyNeighbors(arena, mol, a2, a1);
        if (done[bi] or nb1.len == 0 or nb2.len == 0) continue;
        done[bi] = true;
        if (!flags[a1] and !flags[a2]) {
            try list.append(arena, .{ .a1 = a1, .a2 = a2, .nb1 = nb1, .nb2 = nb2 });
            continue;
        }
        if (ignore_colinear_bonds) continue;
        // Walk out along the linear stretch to the first atoms with a
        // torsion of their own.
        while (nb1.len == 1 and flags[a1]) {
            const old = a1;
            a1 = nb1[0];
            nb1 = try heavyNeighbors(arena, mol, a1, old);
            done[mol.bondBetween(old, a1).?] = true;
        }
        while (nb2.len == 1 and flags[a2]) {
            const old = a2;
            a2 = nb2[0];
            nb2 = try heavyNeighbors(arena, mol, a2, old);
            done[mol.bondBetween(old, a2).?] = true;
        }
        if (nb1.len > 0 and nb2.len > 0) try list.append(arena, .{ .a1 = a1, .a2 = a2, .nb1 = nb1, .nb2 = nb2 });
    }
    return list.items;
}

/// `_getAtomInvariantsWithRadius`: the identifier of every atom's Morgan
/// environment of `radius` (RDKit's Morgan generator with redundant
/// environments kept, unhashed); `radius` 0 gives the connectivity
/// invariants. Atoms without neighbours get 0 above radius 0.
pub fn atomInvariants(allocator: Allocator, mol: *Mol, radius: u32) Allocator.Error![]u32 {
    var current = try fingerprint.connectivityInvariants(allocator, mol);
    errdefer allocator.free(current);
    if (radius == 0) return current;
    var next = try allocator.alloc(u32, current.len);
    defer allocator.free(next);
    const Key = struct {
        bond: u32,
        inv: u32,
        fn less(_: void, a: @This(), b: @This()) bool {
            if (a.bond != b.bond) return a.bond < b.bond;
            return a.inv < b.inv;
        }
    };
    var keys: std.ArrayList(Key) = .empty;
    defer keys.deinit(allocator);
    for (0..radius) |layer| {
        @memset(next, 0);
        for (0..current.len) |i| {
            const atom: AtomIdx = @intCast(i);
            const bonds = mol.bondsOf(atom);
            if (bonds.len == 0) continue;
            keys.clearRetainingCapacity();
            for (bonds) |bi| {
                try keys.append(allocator, .{ .bond = fingerprint.bondInvariant(mol.bonds.items[bi].order), .inv = current[mol.neighbor(atom, bi)] });
            }
            std.mem.sort(Key, keys.items, {}, Key.less);
            var code = fingerprint.hashCombine(@intCast(layer), current[i]);
            for (keys.items) |k| code = fingerprint.hashCombine(code, fingerprint.hashCombine(fingerprint.hashCombine(0, k.bond), k.inv));
            next[i] = code;
        }
        std.mem.swap([]u32, &current, &next);
    }
    return current;
}

/// `_getIndexforTorsion`: the reference neighbours of one end of a bond.
fn referenceAtoms(arena: Allocator, neighbors: []const AtomIdx, inv: []const u32) Allocator.Error![]const AtomIdx {
    if (neighbors.len == 1) return neighbors;
    var all_same = true;
    var all_different = true;
    for (neighbors, 0..) |a, x| {
        for (neighbors[x + 1 ..]) |b| {
            if (inv[a] != inv[b]) all_same = false else all_different = false;
        }
    }
    if (all_same) return neighbors;
    if (!all_different and neighbors.len == 3) {
        // Two alike and one different: the different one.
        const v = [3]u32{ inv[neighbors[0]], inv[neighbors[1]], inv[neighbors[2]] };
        const odd: usize = if (v[0] == v[1]) 2 else if (v[0] == v[2]) 1 else 0;
        return try arena.dupe(AtomIdx, neighbors[odd .. odd + 1]);
    }
    // All different, or a weird case: the neighbour with the smallest
    // invariant (the first in bond order among equals, as Python's stable
    // sort leaves them).
    var best = neighbors[0];
    for (neighbors[1..]) |a| {
        if (inv[a] < inv[best]) best = a;
    }
    const out = try arena.alloc(AtomIdx, 1);
    out[0] = best;
    return out;
}

/// `CalculateTorsionLists`.
pub fn torsionLists(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!TorsionLists {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    errdefer arena_state.deinit();
    const arena = arena_state.allocator();
    const bonds = try bondsForTorsions(arena, mol, options.ignore_colinear_bonds);
    const inv = try atomInvariants(arena, mol, options.symm_radius);

    var torsions: std.ArrayList(Torsion) = .empty;
    for (bonds) |tb| {
        const d1 = try referenceAtoms(arena, tb.nb1, inv);
        const d2 = try referenceAtoms(arena, tb.nb2, inv);
        var quartets: std.ArrayList([4]AtomIdx) = .empty;
        for (d1) |x| {
            for (d2) |y| try quartets.append(arena, .{ x, tb.a1, tb.a2, y });
        }
        const spec: f64 = if (d1.len == 1 and d2.len == 1)
            180.0
        else if (d1.len == 1)
            (if (tb.nb2.len == 2) 90.0 else 60.0)
        else if (d2.len == 1)
            (if (tb.nb1.len == 2) 90.0 else 60.0)
        else if (tb.nb1.len == 2 and tb.nb2.len == 2)
            90.0
        else if (tb.nb1.len == 3 and tb.nb2.len == 3)
            60.0
        else
            30.0;
        try torsions.append(arena, .{
            .quartets = quartets.items,
            .max_dev = if (options.max_dev == .equal) 180.0 else spec,
            .ring = false,
        });
    }
    const num_non_ring = torsions.items.len;
    const info = try mol.ringInfo();
    for (info.atom_rings) |ring| {
        const num = ring.len;
        const nf: f64 = @floatFromInt(num);
        const max_dev: f64 = if (num >= 14) 180.0 else 180.0 * libm.exp(-0.025 * (nf - 14.0) * (nf - 14.0));
        const quartets = try arena.alloc([4]AtomIdx, num);
        for (quartets, 0..) |*q, i| q.* = .{ ring[i], ring[(i + 1) % num], ring[(i + 2) % num], ring[(i + 3) % num] };
        try torsions.append(arena, .{ .quartets = quartets, .max_dev = max_dev, .ring = true });
    }
    const offsets = try arena.alloc(u32, torsions.items.len + 1);
    offsets[0] = 0;
    for (torsions.items, 0..) |t, i| {
        offsets[i + 1] = offsets[i] + if (t.ring) 1 else @as(u32, @intCast(t.quartets.len));
    }
    return .{ .arena = arena_state, .torsions = torsions.items, .num_non_ring = num_non_ring, .offsets = offsets };
}

fn sub(a: Coord, b: Coord) [3]f64 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn cross(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn dot(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// RDKit's `computeSignedDihedralAngle`, in radians from -pi to pi.
pub fn signedDihedral(p1: Coord, p2: Coord, p3: Coord, p4: Coord) f64 {
    const beg_end = sub(p3, p2);
    const crs1 = cross(sub(p1, p2), beg_end);
    const crs2 = cross(sub(p4, p3), beg_end);
    const lsq = dot(crs1, crs1) * dot(crs2, crs2);
    const cos = dot(crs1, crs2) / @sqrt(lsq);
    var ang: f64 = if (cos <= -1.0) std.math.pi else if (cos >= 1.0) 0.0 else std.math.acos(cos);
    if (dot(cross(crs1, crs2), beg_end) < 0.0) ang = -ang;
    return ang;
}

/// `CalculateTorsionAngles`: fills `out` (`lists.numAngles()` values) with
/// the torsions of the conformer `coords`, in degrees: from 0 to 360 for
/// bonds outside rings, the mean absolute torsion for rings.
pub fn torsionAngles(lists: *const TorsionLists, coords: []const Coord, out: []f64) void {
    std.debug.assert(out.len == lists.numAngles());
    for (lists.torsions, 0..) |t, i| {
        const at = lists.offsets[i];
        if (!t.ring) {
            for (t.quartets, 0..) |q, k| {
                var a = signedDihedral(coords[q[0]], coords[q[1]], coords[q[2]], coords[q[3]]) / std.math.pi * 180.0;
                if (a < 0) a += 360.0;
                out[at + k] = a;
            }
        } else {
            var sum: f64 = 0;
            for (t.quartets) |q| sum += @abs(signedDihedral(coords[q[0]], coords[q[1]], coords[q[2]], coords[q[3]]) / std.math.pi * 180.0);
            out[at] = sum / @as(f64, @floatFromInt(t.quartets.len));
        }
    }
}

/// `CalculateTFD`: the deviation between two sets of angles from
/// `torsionAngles`, each torsion normalized by its `max_dev`, weighted by
/// `weights` (one per torsion) or not.
pub fn tfd(lists: *const TorsionLists, angles1: []const f64, angles2: []const f64, weights: ?[]const f64) f64 {
    var sum: f64 = 0;
    var sum_weights: f64 = 0;
    for (lists.torsions, 0..) |t, i| {
        const lo = lists.offsets[i];
        const hi = lists.offsets[i + 1];
        var min_diff: f64 = 180.0;
        for (angles1[lo..hi]) |t1| {
            for (angles2[lo..hi]) |t2| {
                var diff = @abs(t1 - t2);
                if (360.0 - diff < diff) diff = 360.0 - diff;
                if (diff < min_diff) min_diff = diff;
            }
        }
        const dev = min_diff / t.max_dev;
        if (weights) |w| {
            sum += dev * w[i];
            sum_weights += w[i];
        } else {
            sum += dev;
            sum_weights += 1;
        }
    }
    return if (sum_weights != 0) sum / sum_weights else sum;
}

/// Topological distances; 1e8 between atoms of different fragments, as
/// RDKit's `GetDistanceMatrix`.
fn distanceMatrix(arena: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n: usize = mol.numAtoms();
    const d = try arena.alloc(f64, n * n);
    @memset(d, 1e8);
    const queue = try arena.alloc(AtomIdx, n);
    const depth = try arena.alloc(u32, n);
    for (0..n) |s| {
        @memset(depth, std.math.maxInt(u32));
        depth[s] = 0;
        queue[0] = @intCast(s);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const a = queue[head];
            d[s * n + a] = @floatFromInt(depth[a]);
            for (mol.bondsOf(a)) |bi| {
                const o = mol.neighbor(a, bi);
                if (depth[o] != std.math.maxInt(u32)) continue;
                depth[o] = depth[a] + 1;
                queue[tail] = o;
                tail += 1;
            }
        }
    }
    return d;
}

/// numpy's pairwise summation of doubles (`pairwise_sum_DOUBLE`).
fn pairwiseSum(a: []const f64) f64 {
    const n = a.len;
    if (n < 8) {
        var res: f64 = 0;
        for (a) |x| res += x;
        return res;
    }
    if (n <= 128) {
        var r: [8]f64 = a[0..8].*;
        var i: usize = 8;
        while (i < n - n % 8) : (i += 8) {
            for (0..8) |j| r[j] += a[i + j];
        }
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) : (i += 1) res += a[i];
        return res;
    }
    var n2 = n / 2;
    n2 -= n2 % 8;
    return pairwiseSum(a[0..n2]) + pairwiseSum(a[n2..]);
}

/// `numpy.std` of a vector (population standard deviation).
fn numpyStd(scratch: []f64, values: []const f64) f64 {
    const nf: f64 = @floatFromInt(values.len);
    const mean = (0.0 + pairwiseSum(values)) / nf;
    for (values, scratch[0..values.len]) |v, *s| s.* = (v - mean) * (v - mean);
    return @sqrt((0.0 + pairwiseSum(scratch[0..values.len])) / nf);
}

/// `_findCentralBond`: the atom whose distances to the others vary least
/// (among atoms with two heavy neighbours), and the next such atom bonded
/// to it.
fn centralBond(arena: Allocator, mol: *const Mol, dist: []const f64) Error![2]AtomIdx {
    const n = mol.numAtoms();
    const Entry = struct {
        std: f64,
        atom: AtomIdx,
        fn less(_: void, a: @This(), b: @This()) bool {
            if (a.std != b.std) return a.std < b.std;
            return a.atom < b.atom;
        }
    };
    var entries: std.ArrayList(Entry) = .empty;
    const row = try arena.alloc(f64, n);
    const scratch = try arena.alloc(f64, n);
    for (0..n) |i| {
        if (countHeavyNeighbors(mol, @intCast(i)) < 2) continue;
        var k: usize = 0;
        for (0..n) |j| {
            if (j == i) continue;
            row[k] = dist[i * n + j];
            k += 1;
        }
        try entries.append(arena, .{ .std = numpyStd(scratch, row[0..k]), .atom = @intCast(i) });
    }
    std.mem.sort(Entry, entries.items, {}, Entry.less);
    if (entries.items.len == 0) return error.NoCentralBond;
    const aid1 = entries.items[0].atom;
    for (entries.items[1..]) |e| {
        if (mol.bondBetween(aid1, e.atom) != null) return .{ aid1, e.atom };
    }
    return error.NoCentralBond;
}

pub const WeightOptions = struct {
    /// The bond that gets the highest weight; by default the bond between
    /// the two most central atoms.
    central: ?[2]AtomIdx = null,
    ignore_colinear_bonds: bool = true,
};

/// `CalculateTorsionWeights`: one weight per torsion of `torsionLists`
/// (bonds outside rings, then rings), `exp(-beta d^2)` for a bond `d`
/// bonds from the central bond, where `beta` puts a weight of 0.1 at half
/// the largest such distance; a ring gets the weight of its mean bond
/// distance times half its size. The caller owns the result.
pub fn torsionWeights(allocator: Allocator, mol: *Mol, options: WeightOptions) Error![]f64 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const n = mol.numAtoms();
    const dist = try distanceMatrix(arena, mol);
    var aid1: AtomIdx = undefined;
    var aid2: AtomIdx = undefined;
    if (options.central) |c| {
        if (mol.bondBetween(c[0], c[1]) == null) return error.NotBonded;
        aid1 = c[0];
        aid2 = c[1];
    } else {
        const c = try centralBond(arena, mol, dist);
        aid1 = c[0];
        aid2 = c[1];
    }

    // `_calculateBeta`.
    var dmax: f64 = 0;
    for (mol.bonds.items) |b| {
        if (countHeavyNeighbors(mol, b.begin) > 1 and countHeavyNeighbors(mol, b.end) > 1) {
            const d = @max(dist[aid1 * n + b.begin], dist[aid1 * n + b.end]);
            if (d > dmax) dmax = d;
        }
    }
    if (dmax == 0) return error.NoCentralBond;
    const dmax2 = dmax / 2.0;
    const beta = -libm.log(0.1) / (dmax2 * dmax2);

    const bonds = try bondsForTorsions(arena, mol, options.ignore_colinear_bonds);
    const info = try mol.ringInfo();
    const weights = try allocator.alloc(f64, bonds.len + info.bond_rings.len);
    errdefer allocator.free(weights);
    const nearest = struct {
        fn f(dm: []const f64, nn: usize, c1: AtomIdx, c2: AtomIdx, b1: AtomIdx, b2: AtomIdx) f64 {
            return @min(@min(dm[c1 * nn + b1], dm[c1 * nn + b2]), @min(dm[c2 * nn + b1], dm[c2 * nn + b2])) + 1.0;
        }
    }.f;
    for (bonds, 0..) |tb, i| {
        const d: f64 = if ((tb.a1 == aid1 and tb.a2 == aid2) or (tb.a1 == aid2 and tb.a2 == aid1)) 0 else nearest(dist, n, aid1, aid2, tb.a1, tb.a2);
        weights[i] = libm.exp(-beta * (d * d));
    }
    for (info.bond_rings, 0..) |ring, r| {
        var sum: f64 = 0;
        for (ring) |bi| {
            const b = mol.bonds.items[bi];
            sum += nearest(dist, n, aid1, aid2, b.begin, b.end);
        }
        const num: f64 = @floatFromInt(ring.len);
        const w = sum / num;
        weights[bonds.len + r] = libm.exp(-beta * (w * w)) * (num / 2.0);
    }
    return weights;
}

/// Torsion lists, weights and angles of the conformers of one molecule.
const Prepared = struct {
    lists: TorsionLists,
    weights: ?[]f64,

    fn init(allocator: Allocator, mol: *Mol, options: Options) Error!Prepared {
        var lists = try torsionLists(allocator, mol, options);
        errdefer lists.deinit();
        const weights = if (options.use_weights) try torsionWeights(allocator, mol, .{ .ignore_colinear_bonds = options.ignore_colinear_bonds }) else null;
        return .{ .lists = lists, .weights = weights };
    }

    fn deinit(self: *Prepared, allocator: Allocator) void {
        if (self.weights) |w| allocator.free(w);
        self.lists.deinit();
    }

    fn angles(self: *const Prepared, allocator: Allocator, coords: []const Coord) Allocator.Error![]f64 {
        const out = try allocator.alloc(f64, self.lists.numAngles());
        torsionAngles(&self.lists, coords, out);
        return out;
    }
};

/// `GetTFDBetweenConformers`: the TFD of every conformer of `confs1`
/// against every one of `confs2` (row by row), conformers being coordinate
/// sets of `mol`. The caller owns the result.
pub fn tfdBetweenConformers(allocator: Allocator, mol: *Mol, confs1: []const []const Coord, confs2: []const []const Coord, options: Options) Error![]f64 {
    var prep = try Prepared.init(allocator, mol, options);
    defer prep.deinit(allocator);
    const out = try allocator.alloc(f64, confs1.len * confs2.len);
    errdefer allocator.free(out);
    const a2 = try allocator.alloc([]f64, confs2.len);
    defer allocator.free(a2);
    var made: usize = 0;
    defer for (a2[0..made]) |a| allocator.free(a);
    for (confs2, 0..) |c, j| {
        a2[j] = try prep.angles(allocator, c);
        made += 1;
    }
    for (confs1, 0..) |c, i| {
        const a1 = try prep.angles(allocator, c);
        defer allocator.free(a1);
        for (0..confs2.len) |j| out[i * confs2.len + j] = tfd(&prep.lists, a1, a2[j], prep.weights);
    }
    return out;
}

/// `GetTFDMatrix`: the lower triangle (row by row, `i > j`) of the TFD
/// between the conformers of `mol`. The caller owns the result.
pub fn tfdMatrix(allocator: Allocator, mol: *Mol, confs: []const []const Coord, options: Options) Error![]f64 {
    var prep = try Prepared.init(allocator, mol, options);
    defer prep.deinit(allocator);
    const angles = try allocator.alloc([]f64, confs.len);
    defer allocator.free(angles);
    var made: usize = 0;
    defer for (angles[0..made]) |a| allocator.free(a);
    for (confs, 0..) |c, i| {
        angles[i] = try prep.angles(allocator, c);
        made += 1;
    }
    const m = confs.len;
    const out = try allocator.alloc(f64, if (m == 0) 0 else m * (m - 1) / 2);
    var k: usize = 0;
    for (0..m) |i| {
        for (0..i) |j| {
            out[k] = tfd(&prep.lists, angles[i], angles[j], prep.weights);
            k += 1;
        }
    }
    return out;
}

/// Coordinates of `other` in the atom order of `mol` (RDKit's
/// `_getSameAtomOrder`): atom i of `mol` takes the position of the atom
/// the first substructure match of `mol` in `other` maps it to. The caller
/// owns the result.
pub fn coordsInAtomOrder(allocator: Allocator, mol: *const Mol, other: *const Mol) Error![]Coord {
    const oc = other.coords orelse return error.NoCoordinates;
    if (mol.numAtoms() != other.numAtoms()) return error.DifferentMolecules;
    var matches = try alignment.findMatches(allocator, mol, other, .{ .max_matches = 1, .symmetrize_terminal_groups = false });
    defer matches.deinit();
    if (matches.len() == 0) return error.DifferentMolecules;
    const out = try allocator.alloc(Coord, mol.numAtoms());
    for (matches.probe_atoms, matches.get(0)) |p, r| out[p] = oc[r];
    return out;
}

/// Whether two molecules have the same canonical SMILES, with stereo
/// (`isomeric`) or without: conformers read from 3D coordinates have a
/// configuration at every centre, which the input may leave open.
pub fn sameMolecule(allocator: Allocator, mol1: *Mol, mol2: *Mol, isomeric: bool) Allocator.Error!bool {
    const s1 = try smiles_writer.write(allocator, mol1, .{ .isomeric = isomeric });
    defer allocator.free(s1);
    const s2 = try smiles_writer.write(allocator, mol2, .{ .isomeric = isomeric });
    defer allocator.free(s2);
    return std.mem.eql(u8, s1, s2);
}

/// `GetTFDBetweenMolecules`: the TFD between the coordinates of two
/// instances of one molecule, torsions and weights taken from `mol1`.
pub fn tfdBetweenMolecules(allocator: Allocator, mol1: *Mol, mol2: *Mol, options: Options) Error!f64 {
    const c1 = mol1.coords orelse return error.NoCoordinates;
    if (mol2.coords == null) return error.NoCoordinates;
    if (!try sameMolecule(allocator, mol1, mol2, true)) return error.DifferentMolecules;
    const c2 = try coordsInAtomOrder(allocator, mol1, mol2);
    defer allocator.free(c2);
    var prep = try Prepared.init(allocator, mol1, options);
    defer prep.deinit(allocator);
    const a1 = try prep.angles(allocator, c1);
    defer allocator.free(a1);
    const a2 = try prep.angles(allocator, c2);
    defer allocator.free(a2);
    return tfd(&prep.lists, a1, a2, prep.weights);
}

/// What `tfdBetweenMolecules` computes on the way, as four tab-separated
/// fields: the torsions (quartets of 0-based atom indices joined by commas,
/// a colon and the normalization; an `r` in front of a ring), the weights
/// (empty without `use_weights`), and the angles of either molecule. For
/// tests against RDKit.
pub fn writeDetails(writer: *std.Io.Writer, allocator: Allocator, mol1: *Mol, mol2: *Mol, options: Options) (Error || std.Io.Writer.Error)!void {
    const c1 = mol1.coords orelse return error.NoCoordinates;
    if (mol2.coords == null) return error.NoCoordinates;
    const c2 = try coordsInAtomOrder(allocator, mol1, mol2);
    defer allocator.free(c2);
    var prep = try Prepared.init(allocator, mol1, options);
    defer prep.deinit(allocator);
    for (prep.lists.torsions, 0..) |t, i| {
        if (i > 0) try writer.writeByte(' ');
        if (t.ring) try writer.writeByte('r');
        for (t.quartets, 0..) |q, k| {
            if (k > 0) try writer.writeByte(',');
            try writer.print("{d}-{d}-{d}-{d}", .{ q[0], q[1], q[2], q[3] });
        }
        try writer.print(":{d:.6}", .{t.max_dev});
    }
    try writer.writeByte('\t');
    if (prep.weights) |w| for (w, 0..) |x, i| {
        if (i > 0) try writer.writeByte(' ');
        try writer.print("{d:.8}", .{x});
    };
    for ([_][]const Coord{ c1, c2 }) |c| {
        try writer.writeByte('\t');
        const a = try prep.angles(allocator, c);
        defer allocator.free(a);
        for (a, 0..) |x, i| {
            if (i > 0) try writer.writeByte(' ');
            try writer.print("{d:.6}", .{x});
        }
    }
}

const testing = std.testing;
const root = @import("root.zig");

test "numpy's pairwise summation" {
    var values: [200]f64 = undefined;
    for (&values, 0..) |*v, i| v.* = @floatFromInt(i % 7 + 1);
    var plain: f64 = 0;
    for (values) |v| plain += v;
    // Integers add up exactly in either order.
    try testing.expectEqual(plain, pairwiseSum(&values));
    var scratch: [200]f64 = undefined;
    try testing.expectApproxEqAbs(@as(f64, 2.0), numpyStd(&scratch, &[_]f64{ 1, 3, 5, 1, 3, 5, 1, 3, 5, 1, 3, 5 }) * @sqrt(1.5), 1e-12);
}

test "torsion lists of butane and of a symmetric neighbour set" {
    var m = try root.parseSmiles(testing.allocator, "CCCC", .{});
    defer m.deinit();
    var lists = try torsionLists(testing.allocator, &m, .{});
    defer lists.deinit();
    try testing.expectEqual(@as(usize, 1), lists.torsions.len);
    try testing.expectEqualSlices([4]AtomIdx, &.{.{ 0, 1, 2, 3 }}, lists.torsions[0].quartets);

    // Isopropyl: both methyls stand for the torsion; 90 degrees with
    // `spec` (two neighbours, one end symmetric).
    var p = try root.parseSmiles(testing.allocator, "CC(C)CO", .{});
    defer p.deinit();
    var plists = try torsionLists(testing.allocator, &p, .{ .max_dev = .spec });
    defer plists.deinit();
    try testing.expectEqual(@as(usize, 1), plists.torsions.len);
    try testing.expectEqual(@as(usize, 2), plists.torsions[0].quartets.len);
    try testing.expectEqual(@as(f64, 90.0), plists.torsions[0].max_dev);

    // Next to a triple bond: no torsion, or one across it.
    var y = try root.parseSmiles(testing.allocator, "CCC#CCC", .{});
    defer y.deinit();
    var ylists = try torsionLists(testing.allocator, &y, .{});
    defer ylists.deinit();
    try testing.expectEqual(@as(usize, 0), ylists.torsions.len);
    var ylists2 = try torsionLists(testing.allocator, &y, .{ .ignore_colinear_bonds = false });
    defer ylists2.deinit();
    try testing.expectEqual(@as(usize, 1), ylists2.torsions.len);
    try testing.expectEqualSlices([4]AtomIdx, &.{.{ 0, 1, 4, 5 }}, ylists2.torsions[0].quartets);
}

test "TFD of a conformer against itself is zero, against a rotamer positive" {
    var m = try root.parseSmiles(testing.allocator, "CCCCC1CCCCC1", .{});
    defer m.deinit();
    const n = m.numAtoms();
    var coords: [10]Coord = undefined;
    // A zigzag chain with the ring roughly drawn; only torsions matter.
    for (&coords, 0..) |*c, i| {
        const x: f64 = @floatFromInt(i);
        c.* = .{ 1.25 * x, if (i % 2 == 0) 0.0 else 0.8, 0.1 * x * x };
    }
    try testing.expectEqual(@as(u32, 10), n);
    var moved = coords;
    moved[0] = .{ moved[0][0], moved[0][1], moved[0][2] + 1.5 };
    const confs = [_][]const Coord{ &coords, &moved };
    const mat = try tfdMatrix(testing.allocator, &m, &confs, .{});
    defer testing.allocator.free(mat);
    try testing.expectEqual(@as(usize, 1), mat.len);
    try testing.expect(mat[0] > 0);
    const same = try tfdBetweenConformers(testing.allocator, &m, confs[0..1], confs[0..1], .{});
    defer testing.allocator.free(same);
    try testing.expectEqual(@as(f64, 0), same[0]);
}

test "signed dihedral" {
    const a = signedDihedral(.{ 1, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 1 }, .{ 0, 1, 1 });
    try testing.expectApproxEqAbs(std.math.pi / 2.0, @abs(a), 1e-12);
    const t = signedDihedral(.{ 1, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 1 }, .{ -1, 0, 1 });
    try testing.expectApproxEqAbs(std.math.pi, @abs(t), 1e-12);
}
