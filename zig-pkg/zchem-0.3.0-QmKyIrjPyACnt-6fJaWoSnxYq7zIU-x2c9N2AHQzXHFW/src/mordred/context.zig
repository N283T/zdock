//! Per-molecule state shared by the mordred descriptor families.
//!
//! mordred computes every descriptor on one of four RDKit molecules: with or
//! without explicit hydrogen atoms (`Chem.AddHs`), Kekulized or not
//! (`Chem.Kekulize`, which keeps the aromatic flags). `Context.view` gives
//! the same four, built on first use from the sanitized zchem molecule:
//! the plain view is that molecule itself, the others are one copy each.
//! Each view carries a compact graph (`Graph`) and caches the matrices the
//! families share (topological distances, the eigen-decompositions of the
//! matrix descriptors).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("../mol.zig");
const hydrogens = @import("../hydrogens.zig");
const kekulize_mod = @import("../kekulize.zig");
const valence = @import("../valence.zig");
const substructure = @import("../substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
pub const Coord = mol_mod.Coord;

/// Why a descriptor has no value; mordred's `Missing` and `Error` results
/// and the NaN floats some descriptors return.
pub const Reason = enum {
    /// The descriptor needs a connected molecule (`MultipleFragments`).
    multiple_fragments,
    /// An atomic property is not defined for some element of the molecule.
    missing_property,
    /// A division by zero (`rethrow_zerodiv`).
    division_by_zero,
    /// The value is not a number (mordred returns NaN or raises).
    not_a_number,
    /// The descriptor is not defined for this molecule (no rings, no atoms
    /// of a kind, too few atoms, ...).
    undefined,
    /// A 3D descriptor on a molecule without 3D coordinates
    /// (`Missing3DCoordinate`).
    missing_3d_coordinate,

    pub fn description(self: Reason) []const u8 {
        return switch (self) {
            .multiple_fragments => "multiple fragments",
            .missing_property => "atomic property not defined",
            .division_by_zero => "division by zero",
            .not_a_number => "not a number",
            .undefined => "not defined for this molecule",
            .missing_3d_coordinate => "missing 3D coordinate",
        };
    }
};

pub const Value = union(enum) {
    value: f64,
    missing: Reason,

    pub fn of(v: f64) Value {
        return .{ .value = v };
    }

    pub fn int(v: anytype) Value {
        return .{ .value = @floatFromInt(v) };
    }

    pub fn boolean(v: bool) Value {
        return .{ .value = if (v) 1 else 0 };
    }

    /// A float that mordred passes through as computed: NaN becomes
    /// missing, infinities stay.
    pub fn float(v: f64) Value {
        return if (std.math.isNan(v)) .{ .missing = .not_a_number } else .{ .value = v };
    }

    pub fn get(self: Value) ?f64 {
        return switch (self) {
            .value => |v| v,
            .missing => null,
        };
    }
};

pub const Error = Allocator.Error;

pub const Shared = @import("shared.zig").Shared;

/// `prefix ++ k ++ suffix` for k in `first..last` inclusive, at compile time.
pub fn numbered(comptime prefix: []const u8, comptime first: usize, comptime last: usize, comptime suffix: []const u8) []const []const u8 {
    @setEvalBranchQuota(1_000_000);
    comptime var out: []const []const u8 = &.{};
    inline for (first..last + 1) |k| out = out ++ [1][]const u8{prefix ++ std.fmt.comptimePrint("{d}", .{k}) ++ suffix};
    return out;
}

/// One of mordred's descriptor modules: its descriptor names in mordred's
/// order and the function that fills one value per name.
pub const Family = struct {
    name: []const u8,
    names: []const []const u8,
    compute: *const fn (ctx: *Context, out: []Value) Error!void,
};

/// Compact graph of one view. Atoms are those of the view's molecule, in
/// its order; with explicit hydrogens the added hydrogen atoms follow the
/// atoms of the input, as with RDKit's `AddHs`.
pub const Graph = struct {
    n: u32,
    /// Atomic number, formal charge and aromatic flag of each atom. The
    /// aromatic flags are those of the sanitized molecule, also in a
    /// Kekulized view.
    z: []u8,
    charge: []i8,
    aromatic: []bool,
    /// Hydrogens counted on the atom rather than present as atoms.
    hs: []u8,
    bonds: []Edge,
    /// Neighbour lists in CSR form: atoms `nbr[start[i]..start[i+1]]`
    /// reached over bonds `nbr_bond[...]`, in bond-list order.
    start: []u32,
    nbr: []u32,
    nbr_bond: []u32,

    pub const Edge = struct {
        a: u32,
        b: u32,
        order: mol_mod.BondOrder,
        aromatic: bool,

        /// RDKit `GetBondTypeAsDouble`.
        pub fn asDouble(self: Edge) f64 {
            return switch (self.order) {
                .zero => 0,
                .single, .dative => 1,
                .double => 2,
                .triple => 3,
                .quadruple => 4,
                .aromatic => 1.5,
            };
        }

        pub fn other(self: Edge, i: u32) u32 {
            return if (i == self.a) self.b else self.a;
        }
    };

    pub fn neighbors(self: *const Graph, i: u32) []const u32 {
        return self.nbr[self.start[i]..self.start[i + 1]];
    }

    pub fn neighborBonds(self: *const Graph, i: u32) []const u32 {
        return self.nbr_bond[self.start[i]..self.start[i + 1]];
    }

    pub fn degree(self: *const Graph, i: u32) u32 {
        return self.start[i + 1] - self.start[i];
    }

    fn build(allocator: Allocator, mol: *const Mol, aromatic_atoms: []const bool, aromatic_bonds: []const bool) Error!Graph {
        const n = mol.numAtoms();
        const nb = mol.numBonds();
        var g: Graph = .{
            .n = n,
            .z = try allocator.alloc(u8, n),
            .charge = try allocator.alloc(i8, n),
            .aromatic = try allocator.alloc(bool, n),
            .hs = try allocator.alloc(u8, n),
            .bonds = try allocator.alloc(Edge, nb),
            .start = try allocator.alloc(u32, n + 1),
            .nbr = try allocator.alloc(u32, 2 * nb),
            .nbr_bond = try allocator.alloc(u32, 2 * nb),
        };
        for (mol.atoms.items, 0..) |a, i| {
            g.z[i] = a.atomic_num;
            g.charge[i] = a.formal_charge;
            g.aromatic[i] = if (i < aromatic_atoms.len) aromatic_atoms[i] else false;
            g.hs[i] = a.totalHs();
        }
        for (mol.bonds.items, 0..) |b, i| {
            g.bonds[i] = .{
                .a = b.begin,
                .b = b.end,
                .order = b.order,
                .aromatic = if (i < aromatic_bonds.len) aromatic_bonds[i] else false,
            };
        }
        var k: u32 = 0;
        for (0..n) |i| {
            g.start[i] = k;
            for (mol.bondsOf(@intCast(i))) |bi| {
                g.nbr[k] = mol.neighbor(@intCast(i), bi);
                g.nbr_bond[k] = bi;
                k += 1;
            }
        }
        g.start[n] = k;
        return g;
    }
};

/// What `Chem.GetDistanceMatrix` puts between atoms of different fragments.
pub const unreachable_distance: f64 = 1e8;

/// One of mordred's four molecules.
pub const View = struct {
    mol: *Mol,
    graph: Graph,
    /// Topological distance matrix (`Chem.GetDistanceMatrix`), row-major,
    /// with RDKit's 1e8 between fragments; built on first use.
    dist: ?[]f64 = null,

    pub fn distances(self: *View, allocator: Allocator) Error![]const f64 {
        if (self.dist) |d| return d;
        const n = self.graph.n;
        const d = try allocator.alloc(f64, @as(usize, n) * n);
        @memset(d, unreachable_distance);
        const queue = try allocator.alloc(u32, n);
        defer allocator.free(queue);
        const level = try allocator.alloc(u32, n);
        defer allocator.free(level);
        for (0..n) |s| {
            const row = d[s * n ..][0..n];
            @memset(level, std.math.maxInt(u32));
            level[s] = 0;
            queue[0] = @intCast(s);
            var head: usize = 0;
            var tail: usize = 1;
            while (head < tail) : (head += 1) {
                const u = queue[head];
                row[u] = @floatFromInt(level[u]);
                for (self.graph.neighbors(u)) |v| {
                    if (level[v] != std.math.maxInt(u32)) continue;
                    level[v] = level[u] + 1;
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
        self.dist = d;
        return d;
    }
};

/// The 3D geometry mordred's `require_3D` descriptors see: the conformer of
/// the input molecule carried over to the molecule with explicit hydrogens
/// (`Chem.AddHs` without `addCoords`: the atoms of the input in their
/// order, then a hydrogen atom at the origin for every hydrogen the input
/// only counted) and to the one without (`Chem.RemoveHs`).
pub const Geometry = struct {
    /// Index 1: with explicit hydrogens, index 0: without.
    mols: [2]*Mol,
    coords: [2][]const Coord,
    /// Euclidean distance matrices (`DistanceMatrix3D`), built on first use.
    dist: [2]?[]f64 = .{ null, null },

    /// `input` is the molecule as given (hydrogen atoms kept, 3D
    /// coordinates), `heavy` the same without its removable hydrogens and
    /// `heavy_coords` their positions.
    pub fn init(allocator: Allocator, input: *const Mol, heavy: *Mol, heavy_coords: []const Coord) Error!Geometry {
        const full = try allocator.create(Mol);
        full.* = try input.clone(allocator);
        const old = input.coords.?;
        var coords: []const Coord = old;
        var counted: usize = 0;
        for (full.atoms.items) |a| counted += a.totalHs();
        if (counted > 0) {
            try hydrogens.addHs(full);
            const c = try allocator.alloc(Coord, full.numAtoms());
            @memcpy(c[0..old.len], old);
            @memset(c[old.len..], .{ 0, 0, 0 });
            coords = c;
        }
        full.clearCoords();
        return .{ .mols = .{ heavy, full }, .coords = .{ heavy_coords, coords } };
    }

    pub fn mol(self: *const Geometry, explicit_h: bool) *Mol {
        return self.mols[@intFromBool(explicit_h)];
    }

    pub fn positions(self: *const Geometry, explicit_h: bool) []const Coord {
        return self.coords[@intFromBool(explicit_h)];
    }

    /// `np.sqrt(np.sum((coord[:, None] - coord) ** 2, axis=2))`, row-major.
    pub fn distances(self: *Geometry, allocator: Allocator, explicit_h: bool) Error![]const f64 {
        const k = @intFromBool(explicit_h);
        if (self.dist[k]) |d| return d;
        const c = self.coords[k];
        const n = c.len;
        const d = try allocator.alloc(f64, n * n);
        for (0..n) |i| {
            for (0..n) |j| d[i * n + j] = distance(c[i], c[j]);
        }
        self.dist[k] = d;
        return d;
    }
};

/// Euclidean distance summed the way numpy reduces a row of three:
/// `(dx^2 + dy^2) + dz^2`.
pub fn distance(a: Coord, b: Coord) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

/// Shared state for one molecule. Everything is allocated from `allocator`,
/// meant to be an arena released after the molecule.
pub const Context = struct {
    allocator: Allocator,
    /// The allocator under the arena, when the caller has one. A caller
    /// can stop work by refusing memory (the PostgreSQL extension does, on
    /// an interrupt); an arena hands out memory it already has, so long
    /// loops that reuse their lists ask this one (`checkIn`).
    backing: ?Allocator = null,
    shared: *const Shared,
    /// The sanitized molecule, hydrogens as counts (mordred's view without
    /// explicit hydrogens).
    mol: *Mol,
    /// Number of connected fragments (`Chem.GetMolFrags`).
    n_frags: u32,
    views: [2][2]?*View = .{ .{ null, null }, .{ null, null } },
    target: ?substructure.Target = null,
    /// Free slot for families to cache results others reuse, keyed by name.
    cache: std.StringHashMapUnmanaged(*anyopaque) = .empty,
    /// The 3D geometry, null when the input has no 3D coordinates (the 3D
    /// descriptors are then missing).
    geometry: ?*Geometry = null,

    pub fn init(allocator: Allocator, shared: *const Shared, mol: *Mol) Error!Context {
        return .{
            .allocator = allocator,
            .shared = shared,
            .mol = mol,
            .n_frags = try countFragments(allocator, mol),
        };
    }

    /// Asks the caller's allocator for memory and gives it back: fails
    /// when the caller refuses memory to stop the work.
    pub fn checkIn(self: *const Context) Error!void {
        const a = self.backing orelse self.allocator;
        a.free(try a.alloc(u8, 1));
    }

    /// The molecule mordred uses for a descriptor with these
    /// `explicit_hydrogens` and `kekulize` class attributes.
    pub fn view(self: *Context, explicit_h: bool, kekulized: bool) Error!*View {
        const eh = @intFromBool(explicit_h);
        const ke = @intFromBool(kekulized);
        if (self.views[eh][ke]) |v| return v;
        const allocator = self.allocator;
        const base = self.mol;
        var m: *Mol = base;
        if (explicit_h or kekulized) {
            m = try allocator.create(Mol);
            m.* = try base.clone(allocator);
            if (kekulized) {
                const info = try m.ringInfo();
                // The molecule was Kekulized once during sanitization, so
                // this succeeds; should it not, the aromatic bonds stay.
                kekulize_mod.kekulize(allocator, m, info) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                };
                valence.update(m, false, null) catch {};
            }
            if (explicit_h) try hydrogens.addHs(m);
        }
        const arom_atoms = try allocator.alloc(bool, base.numAtoms());
        for (arom_atoms, 0..) |*f, i| f.* = base.atoms.items[i].is_aromatic;
        const arom_bonds = try allocator.alloc(bool, base.numBonds());
        for (arom_bonds, 0..) |*f, i| {
            const b = base.bonds.items[i];
            f.* = b.is_aromatic or b.order == .aromatic;
        }
        const v = try allocator.create(View);
        v.* = .{ .mol = m, .graph = try Graph.build(allocator, m, arom_atoms, arom_bonds) };
        self.views[eh][ke] = v;
        return v;
    }

    /// Substructure target over the plain molecule, built once.
    pub fn matcher(self: *Context) Error!*substructure.Target {
        if (self.target == null) self.target = try substructure.Target.init(self.allocator, self.mol);
        return &self.target.?;
    }

    pub fn countMatches(self: *Context, query: *const @import("../query.zig").Query) Error!usize {
        const t = try self.matcher();
        return t.countMatches(query, .{});
    }
};

fn countFragments(allocator: Allocator, mol: *const Mol) Error!u32 {
    const n = mol.numAtoms();
    if (n == 0) return 0;
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    const stack = try allocator.alloc(AtomIdx, n);
    defer allocator.free(stack);
    var count: u32 = 0;
    for (0..n) |s| {
        if (seen[s]) continue;
        count += 1;
        seen[s] = true;
        stack[0] = @intCast(s);
        var top: usize = 1;
        while (top > 0) {
            top -= 1;
            const u = stack[top];
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (seen[v]) continue;
                seen[v] = true;
                stack[top] = v;
                top += 1;
            }
        }
    }
    return count;
}
