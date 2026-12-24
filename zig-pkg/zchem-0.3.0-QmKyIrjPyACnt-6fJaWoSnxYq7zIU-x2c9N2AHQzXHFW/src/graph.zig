//! Graph utilities over a molecule, after RDKit's `GetAdjacencyMatrix`,
//! `GetDistanceMatrix`, `Get3DDistanceMatrix`, `GetShortestPath`,
//! `FindAllPathsOfLengthN`, `FindAllSubgraphsOfLengthN`,
//! `FindUniqueSubgraphsOfLengthN`, `FindAtomEnvironmentOfRadiusN`,
//! `PathToSubmol`, `GetMolFrags`, `RingInfo`, `CanonicalRankAtoms`,
//! `RenumberAtoms` and `GetLaplacianMat`.
//!
//! Nothing here is new code for what already exists elsewhere: distances come
//! from `descriptors3d_vectors`, the path walk from `topological.PathFinder`,
//! subgraphs from `fingerprint_rdkit.forEachSubgraph`, components from
//! `standardize.Components`, ranks from `canon`, automorphisms from
//! `align.findMatches` and sub-molecules from `rgroup.extract`. What is
//! added is the weighted distance matrix, shortest paths, atom environments,
//! unique subgraphs, orbits, renumbering and the ring accessors.
//!
//! Matrices are row-major `n` x `n` slices owned by the caller. Atoms of
//! different fragments are `unreachable_distance` apart, as in RDKit.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings_mod = @import("rings.zig");
const canon = @import("canon.zig");
const align_mod = @import("align.zig");
const topological = @import("topological.zig");
const rgroup = @import("rgroup.zig");
const standardize = @import("standardize.zig");
const fingerprint_rdkit = @import("fingerprint_rdkit.zig");
const descriptors3d_vectors = @import("descriptors3d_vectors.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
const RingInfo = rings_mod.RingInfo;

/// What `Chem.GetDistanceMatrix` puts between atoms of different fragments.
pub const unreachable_distance: f64 = 1e8;

/// The weight of a bond in the bond-order matrices (`Bond.GetBondTypeAsDouble`;
/// dative and zero-order bonds count as 1).
pub fn bondWeight(order: mol_mod.BondOrder) f64 {
    return switch (order) {
        .single, .dative, .zero => 1.0,
        .double => 2.0,
        .triple => 3.0,
        .quadruple => 4.0,
        .aromatic => 1.5,
    };
}

// ---------------------------------------------------------------------------
// Matrices.

/// `GetAdjacencyMatrix(mol, useBO)`: 1 (or, with `use_bond_order`, the bond
/// order) for bonded atoms, 0 otherwise.
pub fn adjacencyMatrix(allocator: Allocator, mol: *const Mol, use_bond_order: bool) Allocator.Error![]f64 {
    const n = mol.numAtoms();
    const out = try allocator.alloc(f64, @as(usize, n) * n);
    @memset(out, 0);
    for (mol.bonds.items) |b| {
        const w: f64 = if (use_bond_order) bondWeight(b.order) else 1.0;
        out[@as(usize, b.begin) * n + b.end] = w;
        out[@as(usize, b.end) * n + b.begin] = w;
    }
    return out;
}

/// Neighbours of every atom in compressed rows: those of atom `a` are
/// `neighbors[start[a]..start[a + 1]]`, in the order of the atom's bonds.
pub const AdjacencyList = struct {
    allocator: Allocator,
    start: []u32,
    neighbors: []AtomIdx,

    pub fn of(self: *const AdjacencyList, atom: AtomIdx) []const AtomIdx {
        return self.neighbors[self.start[atom]..self.start[atom + 1]];
    }

    pub fn deinit(self: *AdjacencyList) void {
        self.allocator.free(self.start);
        self.allocator.free(self.neighbors);
        self.* = undefined;
    }
};

pub fn adjacencyList(allocator: Allocator, mol: *const Mol) Allocator.Error!AdjacencyList {
    const n = mol.numAtoms();
    const start = try allocator.alloc(u32, n + 1);
    errdefer allocator.free(start);
    var total: u32 = 0;
    for (0..n) |i| {
        start[i] = total;
        total += mol.degree(@intCast(i));
    }
    start[n] = total;
    const neighbors = try allocator.alloc(AtomIdx, total);
    for (0..n) |i| {
        const a: AtomIdx = @intCast(i);
        for (mol.bondsOf(a), start[i]..) |bi, k| neighbors[k] = mol.neighbor(a, bi);
    }
    return .{ .allocator = allocator, .start = start, .neighbors = neighbors };
}

pub const DistanceOptions = struct {
    /// `GetDistanceMatrix(mol, useBO=True)`: a bond is `1 / bond order` long
    /// (1.5 for aromatic bonds), and a distance is the shortest sum.
    use_bond_order: bool = false,
};

/// `GetDistanceMatrix`: topological distances (bond counts), or with
/// `use_bond_order` the shortest sums of `1 / bond order`.
pub fn distanceMatrix(allocator: Allocator, mol: *const Mol, options: DistanceOptions) Allocator.Error![]f64 {
    if (!options.use_bond_order) return descriptors3d_vectors.topologicalDistances(allocator, mol);
    const n = mol.numAtoms();
    const dist = try allocator.alloc(f64, @as(usize, n) * n);
    errdefer allocator.free(dist);
    @memset(dist, unreachable_distance);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    const queued = try allocator.alloc(bool, n);
    defer allocator.free(queued);
    for (0..n) |s| {
        const row = dist[s * n ..][0..n];
        row[s] = 0;
        @memset(queued, false);
        queue.clearRetainingCapacity();
        try queue.append(allocator, @intCast(s));
        var head: usize = 0;
        // Queue-based relaxation: bond lengths are positive, so it ends.
        while (head < queue.items.len) : (head += 1) {
            const a = queue.items[head];
            queued[a] = false;
            for (mol.bondsOf(a)) |bi| {
                const o = mol.neighbor(a, bi);
                const d = row[a] + 1.0 / bondWeight(mol.bonds.items[bi].order);
                if (d < row[o] - 1e-12) {
                    row[o] = d;
                    if (!queued[o]) {
                        queued[o] = true;
                        try queue.append(allocator, o);
                    }
                }
            }
        }
    }
    return dist;
}

pub const Error = Allocator.Error || error{NoCoordinates};

/// `Get3DDistanceMatrix`: distances between the atom coordinates.
pub fn distanceMatrix3D(allocator: Allocator, mol: *const Mol) Error![]f64 {
    const coords = mol.coords orelse return error.NoCoordinates;
    return descriptors3d_vectors.distances3d(allocator, coords);
}

/// The Laplacian `D - A` (`GetLaplacianMat`); with `use_bond_order` the
/// adjacency holds bond orders and the diagonal their row sums.
pub fn laplacianMatrix(allocator: Allocator, mol: *const Mol, use_bond_order: bool) Allocator.Error![]f64 {
    const n = mol.numAtoms();
    const out = try adjacencyMatrix(allocator, mol, use_bond_order);
    for (0..n) |i| {
        var sum: f64 = 0;
        for (0..n) |j| {
            sum += out[i * n + j];
            out[i * n + j] = -out[i * n + j];
        }
        out[i * n + i] = sum;
    }
    return out;
}

/// `Chem.GetFormalCharge`: the sum of the atoms' formal charges.
pub fn formalCharge(mol: *const Mol) i32 {
    var sum: i32 = 0;
    for (mol.atoms.items) |a| sum += a.formal_charge;
    return sum;
}

// ---------------------------------------------------------------------------
// Paths and subgraphs.

/// A list of index tuples (atoms or bonds): tuple `k` is
/// `items[offsets[k]..offsets[k + 1]]`.
pub const PathList = struct {
    allocator: Allocator,
    items: []u32 = &.{},
    offsets: []u32 = &.{},

    pub fn len(self: *const PathList) usize {
        return if (self.offsets.len == 0) 0 else self.offsets.len - 1;
    }

    pub fn get(self: *const PathList, k: usize) []const u32 {
        return self.items[self.offsets[k]..self.offsets[k + 1]];
    }

    pub fn deinit(self: *PathList) void {
        self.allocator.free(self.items);
        self.allocator.free(self.offsets);
        self.* = undefined;
    }
};

const PathBuilder = struct {
    allocator: Allocator,
    items: std.ArrayList(u32) = .empty,
    offsets: std.ArrayList(u32) = .empty,
    failed: bool = false,

    fn init(allocator: Allocator) Allocator.Error!PathBuilder {
        var b: PathBuilder = .{ .allocator = allocator };
        try b.offsets.append(allocator, 0);
        return b;
    }

    fn deinit(self: *PathBuilder) void {
        self.items.deinit(self.allocator);
        self.offsets.deinit(self.allocator);
    }

    fn add(self: *PathBuilder, tuple: []const u32) void {
        self.items.appendSlice(self.allocator, tuple) catch {
            self.failed = true;
            return;
        };
        self.offsets.append(self.allocator, @intCast(self.items.items.len)) catch {
            self.failed = true;
        };
    }

    fn finish(self: *PathBuilder) Allocator.Error!PathList {
        if (self.failed) return error.OutOfMemory;
        const items = try self.items.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(items);
        const offsets = try self.offsets.toOwnedSlice(self.allocator);
        return .{ .allocator = self.allocator, .items = items, .offsets = offsets };
    }
};

pub const PathOptions = struct {
    /// Paths of bonds (the default) or of atoms. A path of atoms may end on
    /// an atom it already visited, where it closes a ring.
    use_bonds: bool = true,
    /// Walk over bonds to hydrogen atoms too.
    use_hs: bool = false,
    /// Only paths that start at this atom.
    root: ?AtomIdx = null,
};

/// The longest path `findAllPaths` accepts, in bonds.
pub const max_path_length = topological.max_path_bonds;

/// `FindAllPathsOfLengthN(mol, length, useBonds, useHs, rootedAtAtom)`: every
/// path of `length` bonds, one per set of bonds. A path is a walk over
/// distinct atoms whose last atom may close a ring on any earlier atom but
/// the one before it. `length` is 1 to `max_path_length`; others give an empty
/// list.
pub fn findAllPaths(allocator: Allocator, mol: *const Mol, length: usize, options: PathOptions) Allocator.Error!PathList {
    var builder = try PathBuilder.init(allocator);
    defer builder.deinit();
    if (length >= 1 and length <= max_path_length) {
        var finder: topological.PathFinder = .{ .allocator = allocator, .mol = mol, .atoms = length + 1, .use_hs = options.use_hs };
        defer finder.deinit();
        const Context = struct {
            builder: *PathBuilder,
            mol: *const Mol,
            use_bonds: bool,
            fn visit(self: *@This(), path: []const AtomIdx) void {
                if (!self.use_bonds) return self.builder.add(path);
                var bonds: [max_path_length]u32 = undefined;
                for (0..path.len - 1) |i| bonds[i] = self.mol.bondBetween(path[i], path[i + 1]).?;
                self.builder.add(bonds[0 .. path.len - 1]);
            }
        };
        var context: Context = .{ .builder = &builder, .mol = mol, .use_bonds = options.use_bonds };
        if (options.root) |r| {
            if (r < mol.numAtoms()) {
                finder.path[0] = r;
                try finder.extend(1, &context, Context.visit);
            }
        } else {
            for (0..mol.numAtoms()) |i| {
                finder.path[0] = @intCast(i);
                try finder.extend(1, &context, Context.visit);
            }
        }
    }
    return builder.finish();
}

pub const SubgraphOptions = struct {
    use_hs: bool = false,
};

/// `FindAllSubgraphsOfLengthN(mol, length, useHs)`: every connected set of
/// `length` bonds, branched ones included, as bond indices.
pub fn findAllSubgraphs(allocator: Allocator, mol: *const Mol, length: usize, options: SubgraphOptions) Allocator.Error!PathList {
    var builder = try PathBuilder.init(allocator);
    defer builder.deinit();
    if (length >= 1 and length <= fingerprint_rdkit.max_path_limit) {
        const Visitor = struct {
            builder: *PathBuilder,
            pub fn subgraph(self: *@This(), bonds: []const BondIdx) Allocator.Error!void {
                self.builder.add(bonds);
            }
        };
        var visitor: Visitor = .{ .builder = &builder };
        try fingerprint_rdkit.forEachSubgraph(allocator, mol, .{
            .min_path = @intCast(length),
            .max_path = @intCast(length),
            .use_hs = options.use_hs,
        }, &visitor);
    }
    return builder.finish();
}

/// The invariant `calcPathDiscriminators` gives a path or subgraph in
/// RDKit: Morgan-like rounds over its atoms and bonds, so that two that are
/// the same up to symmetry agree. The hash itself is zchem's.
fn discriminator(mol: *const Mol, bonds: []const BondIdx, use_bond_order: bool) u64 {
    var atoms: [2 * fingerprint_rdkit.max_path_limit]AtomIdx = undefined;
    var degree: [2 * fingerprint_rdkit.max_path_limit]u32 = undefined;
    var invar: [2 * fingerprint_rdkit.max_path_limit]u64 = undefined;
    var next: [2 * fingerprint_rdkit.max_path_limit]u64 = undefined;
    var n: usize = 0;
    const slot = struct {
        fn find(list: []const AtomIdx, count: usize, a: AtomIdx) ?usize {
            return std.mem.indexOfScalar(AtomIdx, list[0..count], a);
        }
    };
    for (bonds) |bi| {
        const b = mol.bonds.items[bi];
        for ([2]AtomIdx{ b.begin, b.end }) |a| {
            if (slot.find(&atoms, n, a)) |s| {
                degree[s] += 1;
            } else {
                atoms[n] = a;
                degree[n] = 1;
                n += 1;
            }
        }
    }
    for (0..n) |i| {
        const a = mol.atoms.items[atoms[i]];
        var h = std.hash.Wyhash.init(1);
        h.update(std.mem.asBytes(&[_]u32{ a.atomic_num, degree[i], @bitCast(@as(i32, a.formal_charge)), a.isotope, @intFromBool(a.is_aromatic) }));
        invar[i] = h.final();
    }
    var neighbors: [2 * fingerprint_rdkit.max_path_limit][16]u64 = undefined;
    var count: [2 * fingerprint_rdkit.max_path_limit]usize = undefined;
    const rounds = bonds.len / 2 + 1;
    for (0..rounds) |_| {
        @memset(count[0..n], 0);
        for (bonds) |bi| {
            const b = mol.bonds.items[bi];
            const s1 = slot.find(&atoms, n, b.begin).?;
            const s2 = slot.find(&atoms, n, b.end).?;
            var v1 = invar[s1];
            var v2 = invar[s2];
            if (use_bond_order) {
                const t: u64 = @backingInt(b.order);
                v1 = std.hash.Wyhash.hash(t, std.mem.asBytes(&v1));
                v2 = std.hash.Wyhash.hash(t, std.mem.asBytes(&v2));
            }
            if (count[s1] < 16) {
                neighbors[s1][count[s1]] = v2;
                count[s1] += 1;
            }
            if (count[s2] < 16) {
                neighbors[s2][count[s2]] = v1;
                count[s2] += 1;
            }
        }
        for (0..n) |i| {
            std.mem.sort(u64, neighbors[i][0..count[i]], {}, std.sort.asc(u64));
            next[i] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(neighbors[i][0..count[i]]));
        }
        @memcpy(invar[0..n], next[0..n]);
    }
    std.mem.sort(u64, invar[0..n], {}, std.sort.asc(u64));
    var h = std.hash.Wyhash.init(@as(u64, bonds.len) << 32 | n);
    h.update(std.mem.sliceAsBytes(invar[0..n]));
    return h.final();
}

/// `FindUniqueSubgraphsOfLengthN(mol, length, useHs, useBO)`: the subgraphs of
/// `findAllSubgraphs`, one for each class of subgraphs that look alike (same
/// atoms and bonds up to the symmetry that a few rounds of Morgan refinement
/// can see; as RDKit's, the test is an approximation).
pub fn findUniqueSubgraphs(allocator: Allocator, mol: *const Mol, length: usize, options: struct {
    use_hs: bool = false,
    use_bond_order: bool = true,
}) Allocator.Error!PathList {
    var all = try findAllSubgraphs(allocator, mol, length, .{ .use_hs = options.use_hs });
    defer all.deinit();
    var builder = try PathBuilder.init(allocator);
    defer builder.deinit();
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(allocator);
    for (0..all.len()) |k| {
        const sub = all.get(k);
        const entry = try seen.getOrPut(allocator, discriminator(mol, sub, options.use_bond_order));
        if (entry.found_existing) continue;
        builder.add(sub);
    }
    return builder.finish();
}

pub const EnvironmentOptions = struct {
    use_hs: bool = false,
    /// Without it, a molecule smaller than the radius gives whatever is
    /// within reach; with it, nothing (RDKit's default).
    enforce_size: bool = true,
};

/// `FindAtomEnvironmentOfRadiusN(mol, radius, root)`: the bonds within
/// `radius` bonds of `root`, nearest first (what a Morgan environment is
/// made of). Empty for radius 0. The caller owns the slice.
pub fn atomEnvironment(allocator: Allocator, mol: *const Mol, radius: u32, start: AtomIdx, options: EnvironmentOptions) Allocator.Error![]BondIdx {
    var result: std.ArrayList(BondIdx) = .empty;
    errdefer result.deinit(allocator);
    if (radius == 0 or start >= mol.numAtoms()) return result.toOwnedSlice(allocator);
    const Step = struct { from: AtomIdx, bond: BondIdx };
    var layer: std.ArrayList(Step) = .empty;
    defer layer.deinit(allocator);
    var following: std.ArrayList(Step) = .empty;
    defer following.deinit(allocator);
    const in_env = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(in_env);
    @memset(in_env, false);
    for (mol.bondsOf(start)) |bi| {
        if (options.use_hs or mol.atoms.items[mol.neighbor(start, bi)].atomic_num != 1) try layer.append(allocator, .{ .from = start, .bond = bi });
    }
    var reached: u32 = 0;
    while (reached < radius) : (reached += 1) {
        if (layer.items.len == 0) break;
        following.clearRetainingCapacity();
        for (layer.items) |step| {
            if (in_env[step.bond]) continue;
            in_env[step.bond] = true;
            try result.append(allocator, step.bond);
            const o = mol.neighbor(step.from, step.bond);
            if (reached + 1 < radius) {
                for (mol.bondsOf(o)) |bi| {
                    if (in_env[bi]) continue;
                    if (options.use_hs or mol.atoms.items[mol.neighbor(o, bi)].atomic_num != 1) try following.append(allocator, .{ .from = o, .bond = bi });
                }
            }
        }
        std.mem.swap(std.ArrayList(Step), &layer, &following);
    }
    if (reached != radius and options.enforce_size) result.clearRetainingCapacity();
    return result.toOwnedSlice(allocator);
}

/// `GetShortestPath(mol, from, to)`: the atoms of one shortest path, both
/// ends included; empty if the atoms are in different fragments. Which of
/// several shortest paths comes out is not RDKit's choice.
pub fn shortestPath(allocator: Allocator, mol: *const Mol, from: AtomIdx, to: AtomIdx) Allocator.Error![]AtomIdx {
    const n = mol.numAtoms();
    if (from >= n or to >= n) return allocator.alloc(AtomIdx, 0);
    const none = std.math.maxInt(u32);
    const parent = try allocator.alloc(u32, n);
    defer allocator.free(parent);
    @memset(parent, none);
    const queue = try allocator.alloc(AtomIdx, n);
    defer allocator.free(queue);
    parent[from] = from;
    queue[0] = from;
    var head: usize = 0;
    var tail: usize = 1;
    while (head < tail and parent[to] == none) {
        const a = queue[head];
        head += 1;
        for (mol.bondsOf(a)) |bi| {
            const o = mol.neighbor(a, bi);
            if (parent[o] != none) continue;
            parent[o] = a;
            queue[tail] = o;
            tail += 1;
        }
    }
    if (parent[to] == none) return allocator.alloc(AtomIdx, 0);
    var length: usize = 1;
    var a = to;
    while (a != from) : (a = parent[a]) length += 1;
    const out = try allocator.alloc(AtomIdx, length);
    a = to;
    var i = length;
    while (true) {
        i -= 1;
        out[i] = a;
        if (a == from) break;
        a = parent[a];
    }
    return out;
}

/// `PathToSubmol(mol, bonds)`: a molecule of the given bonds and their atoms,
/// atoms in the order of the original. Hydrogen counts, aromatic flags and
/// coordinates are copied; the other bonds between the atoms are left out.
pub fn pathToSubmol(allocator: Allocator, mol: *const Mol, bonds: []const BondIdx) rgroup.Error!Mol {
    const keep = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(keep);
    @memset(keep, false);
    const drop = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(drop);
    @memset(drop, true);
    for (bonds) |bi| {
        const b = mol.bonds.items[bi];
        keep[b.begin] = true;
        keep[b.end] = true;
        drop[bi] = false;
    }
    var edited = try rgroup.extract(allocator, mol, keep, drop, &.{});
    return edited.takeMol();
}

// ---------------------------------------------------------------------------
// Components, rings, symmetry, numbering.

/// `GetMolFrags`: the connected component of every atom (`of`), numbered by
/// lowest atom, and their number (`count`).
pub const Components = standardize.Components;

pub fn connectedComponents(allocator: Allocator, mol: *const Mol) Allocator.Error!Components {
    return Components.find(allocator, mol);
}

/// Which rings the ring accessors look at. zchem perceives the relevant
/// cycles (every ring that is not the sum of smaller ones, all of them where
/// several are equally small); the SSSR is the subset of them that forms a
/// smallest set of smallest rings. RDKit's own ring info is the symmetrized
/// SSSR, which is usually the same as the relevant cycles but differs on
/// cages and macrocycles (see `docs/rdkit-differences.md`).
pub const RingSet = enum { relevant, sssr };

fn inSet(info: *const RingInfo, set: RingSet, ring: usize) bool {
    return set == .relevant or info.in_sssr[ring];
}

fn contains(list: []const u32, x: u32) bool {
    return std.mem.indexOfScalar(u32, list, x) != null;
}

/// The rings of `set` as atom lists in walk order (`RingInfo.AtomRings`).
/// The inner slices belong to `info`; the caller frees the outer one.
pub fn atomRings(allocator: Allocator, info: *const RingInfo, set: RingSet) Allocator.Error![]const []const AtomIdx {
    var out: std.ArrayList([]const AtomIdx) = .empty;
    errdefer out.deinit(allocator);
    for (info.atom_rings, 0..) |r, i| {
        if (inSet(info, set, i)) try out.append(allocator, r);
    }
    return out.toOwnedSlice(allocator);
}

/// The same rings as bond lists (`RingInfo.BondRings`); `bondRings(...)[k]`
/// goes with `atomRings(...)[k]`.
pub fn bondRings(allocator: Allocator, info: *const RingInfo, set: RingSet) Allocator.Error![]const []const BondIdx {
    var out: std.ArrayList([]const BondIdx) = .empty;
    errdefer out.deinit(allocator);
    for (info.bond_rings, 0..) |r, i| {
        if (inSet(info, set, i)) try out.append(allocator, r);
    }
    return out.toOwnedSlice(allocator);
}

/// `RingInfo.NumAtomRings`.
pub fn numAtomRings(info: *const RingInfo, set: RingSet, atom: AtomIdx) usize {
    if (set == .relevant) return info.atom_ring_count[atom];
    var n: usize = 0;
    for (info.atom_rings, 0..) |r, i| {
        if (info.in_sssr[i] and contains(r, atom)) n += 1;
    }
    return n;
}

/// `RingInfo.NumBondRings`.
pub fn numBondRings(info: *const RingInfo, set: RingSet, bond: BondIdx) usize {
    if (set == .relevant) return info.bond_ring_count[bond];
    var n: usize = 0;
    for (info.bond_rings, 0..) |r, i| {
        if (info.in_sssr[i] and contains(r, bond)) n += 1;
    }
    return n;
}

/// `RingInfo.IsAtomInRingOfSize`.
pub fn isAtomInRingOfSize(info: *const RingInfo, set: RingSet, atom: AtomIdx, size: usize) bool {
    for (info.atom_rings, 0..) |r, i| {
        if (inSet(info, set, i) and r.len == size and contains(r, atom)) return true;
    }
    return false;
}

/// `RingInfo.IsBondInRingOfSize`.
pub fn isBondInRingOfSize(info: *const RingInfo, set: RingSet, bond: BondIdx, size: usize) bool {
    for (info.bond_rings, 0..) |r, i| {
        if (inSet(info, set, i) and r.len == size and contains(r, bond)) return true;
    }
    return false;
}

/// `RingInfo.AreAtomsInSameRing`; with `size`, `AreAtomsInSameRingOfSize`.
pub fn areAtomsInSameRing(info: *const RingInfo, set: RingSet, a: AtomIdx, b: AtomIdx, size: ?usize) bool {
    for (info.atom_rings, 0..) |r, i| {
        if (!inSet(info, set, i)) continue;
        if (size) |s| if (r.len != s) continue;
        if (contains(r, a) and contains(r, b)) return true;
    }
    return false;
}

/// `RingInfo.AreBondsInSameRing`; with `size`, `AreBondsInSameRingOfSize`.
pub fn areBondsInSameRing(info: *const RingInfo, set: RingSet, a: BondIdx, b: BondIdx, size: ?usize) bool {
    for (info.bond_rings, 0..) |r, i| {
        if (!inSet(info, set, i)) continue;
        if (size) |s| if (r.len != s) continue;
        if (contains(r, a) and contains(r, b)) return true;
    }
    return false;
}

/// `RingInfo.MinAtomRingSize`: 0 for an atom outside rings. Rings of both
/// sets give the same minimum.
pub fn minAtomRingSize(info: *const RingInfo, atom: AtomIdx) usize {
    return info.minAtomRingSize(atom);
}

/// `CanonicalRankAtoms(mol, breakTies)`: canonical ranks of the atoms; with
/// `break_ties` false, symmetry classes (equal value means the atoms cannot
/// be told apart by the refinement, stereo and isotopes included; classes
/// are numbered by the atoms below them).
pub fn canonicalRanks(allocator: Allocator, mol: *Mol, break_ties: bool) Allocator.Error![]u32 {
    const info = try mol.ringInfo();
    return canon.rankAtoms(allocator, mol, info, .{ .break_ties = break_ties });
}

/// The automorphisms of the molecule as atom maps: map `k` sends atom `i` to
/// `get(k)[i]`. Bond orders, atoms' elements and charges must be kept, stereo
/// is not looked at. `complete` is false when the cap was reached.
pub const Automorphisms = struct {
    allocator: Allocator,
    n: usize,
    maps: []AtomIdx,
    complete: bool,

    pub fn len(self: *const Automorphisms) usize {
        return if (self.n == 0) 0 else self.maps.len / self.n;
    }

    pub fn get(self: *const Automorphisms, k: usize) []const AtomIdx {
        return self.maps[k * self.n ..][0..self.n];
    }

    pub fn deinit(self: *Automorphisms) void {
        self.allocator.free(self.maps);
        self.* = undefined;
    }
};

pub fn automorphisms(allocator: Allocator, mol: *const Mol, max_maps: usize) Allocator.Error!Automorphisms {
    var found = try align_mod.findMatches(allocator, mol, mol, .{
        .max_matches = max_maps,
        .symmetrize_terminal_groups = false,
    });
    defer found.deinit();
    const n = mol.numAtoms();
    const count = found.len();
    // `probe_atoms` is the identity for the whole molecule; map by index.
    const maps = try allocator.alloc(AtomIdx, count * n);
    for (0..count) |k| {
        const row = found.get(k);
        for (found.probe_atoms, row) |p, r| maps[k * n + p] = r;
    }
    return .{ .allocator = allocator, .n = n, .maps = maps, .complete = count < max_maps };
}

/// The orbits of the atoms under the given automorphisms: `orbit[a]` is the
/// lowest atom in the orbit of `a`. With an incomplete list of
/// automorphisms (see `Automorphisms.complete`) atoms that are in fact
/// equivalent may be left in separate orbits.
pub fn orbits(allocator: Allocator, auts: *const Automorphisms) Allocator.Error![]u32 {
    const n = auts.n;
    const parent = try allocator.alloc(u32, n);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    const find = struct {
        fn f(p: []u32, x: u32) u32 {
            var a = x;
            while (p[a] != a) {
                p[a] = p[p[a]];
                a = p[a];
            }
            return a;
        }
    }.f;
    for (0..auts.len()) |k| {
        for (auts.get(k), 0..) |image, i| {
            const ra = find(parent, @intCast(i));
            const rb = find(parent, image);
            if (ra == rb) continue;
            // The lower atom stays the root, so roots are orbit minima.
            if (ra < rb) parent[rb] = ra else parent[ra] = rb;
        }
    }
    for (0..n) |i| parent[i] = find(parent, @intCast(i));
    return parent;
}

pub const RenumberError = Allocator.Error || error{NotAPermutation};

/// `RenumberAtoms(mol, newOrder)`: `new_order[i]` is the old index of the atom
/// that becomes atom `i`. Bonds keep their indices (and every atom its bond
/// list), so chirality tags stay valid; coordinates, stereo groups, labels
/// and bond stereo references follow.
pub fn renumberAtoms(allocator: Allocator, mol: *const Mol, new_order: []const AtomIdx) RenumberError!Mol {
    const n = mol.numAtoms();
    if (new_order.len != n) return error.NotAPermutation;
    const map = try allocator.alloc(AtomIdx, n);
    defer allocator.free(map);
    @memset(map, mol_mod.removed_atom);
    for (new_order, 0..) |old, i| {
        if (old >= n or map[old] != mol_mod.removed_atom) return error.NotAPermutation;
        map[old] = @intCast(i);
    }
    var out = try mol.clone(allocator);
    errdefer out.deinit();
    const source_adj = mol.adjacency.items;
    for (new_order, 0..) |old, i| {
        out.atoms.items[i] = mol.atoms.items[old];
        out.adjacency.items[i].clearRetainingCapacity();
        try out.adjacency.items[i].appendSlice(allocator, source_adj[old].items);
    }
    for (out.bonds.items) |*b| {
        b.begin = map[b.begin];
        b.end = map[b.end];
        // The references of a bond without a mark can be left over from
        // atoms that are gone.
        b.stereo_atoms = if (b.stereo == .none) .{ 0, 0 } else .{ map[b.stereo_atoms[0]], map[b.stereo_atoms[1]] };
    }
    if (mol.coords) |c| {
        for (new_order, 0..) |old, i| out.coords.?[i] = c[old];
    }
    // The clone's groups and labels still use the old numbers.
    try out.remapStereoGroups(map);
    out.remapAtomLabels(map);
    out.invalidateRings();
    return out;
}

const testing = std.testing;
const root = @import("root.zig");

fn parse(smiles: []const u8) !Mol {
    return root.parseSmiles(testing.allocator, smiles, .{});
}

test "adjacency, distances and Laplacian" {
    var m = try parse("OC(=O)c1ccccc1");
    defer m.deinit();
    const n = m.numAtoms();
    const adj = try adjacencyMatrix(testing.allocator, &m, false);
    defer testing.allocator.free(adj);
    try testing.expectEqual(@as(f64, 1), adj[0 * n + 1]);
    try testing.expectEqual(@as(f64, 0), adj[0 * n + 2 + 1]);
    var list = try adjacencyList(testing.allocator, &m);
    defer list.deinit();
    try testing.expectEqual(@as(usize, 3), list.of(1).len);

    const d = try distanceMatrix(testing.allocator, &m, .{});
    defer testing.allocator.free(d);
    try testing.expectEqual(@as(f64, 2), d[0 * n + 2]);
    try testing.expectEqual(@as(f64, 4), d[0 * n + 7]);
    const w = try distanceMatrix(testing.allocator, &m, .{ .use_bond_order = true });
    defer testing.allocator.free(w);
    try testing.expectApproxEqAbs(@as(f64, 1.5), w[0 * n + 2], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1 + 1 + 2.0 / 3.0), w[0 * n + 4], 1e-12);

    const lap = try laplacianMatrix(testing.allocator, &m, false);
    defer testing.allocator.free(lap);
    try testing.expectEqual(@as(f64, 3), lap[1 * n + 1]);
    try testing.expectEqual(@as(f64, -1), lap[1 * n + 0]);
}

test "unreachable atoms, components and charge" {
    var m = try parse("[NH4+].[Cl-]");
    defer m.deinit();
    const d = try distanceMatrix(testing.allocator, &m, .{});
    defer testing.allocator.free(d);
    try testing.expectEqual(unreachable_distance, d[1]);
    var c = try connectedComponents(testing.allocator, &m);
    defer c.deinit();
    try testing.expectEqual(@as(u32, 2), c.count);
    try testing.expectEqual(@as(i32, 0), formalCharge(&m));
    const p = try shortestPath(testing.allocator, &m, 0, 1);
    defer testing.allocator.free(p);
    try testing.expectEqual(@as(usize, 0), p.len);
}

test "shortest path" {
    var m = try parse("C1CCC(C)CC1");
    defer m.deinit();
    const p = try shortestPath(testing.allocator, &m, 4, 0);
    defer testing.allocator.free(p);
    try testing.expectEqual(@as(usize, 5), p.len);
    try testing.expectEqual(@as(AtomIdx, 4), p[0]);
    try testing.expectEqual(@as(AtomIdx, 0), p[4]);
}

test "paths and subgraphs" {
    // Isobutane: three paths... of two bonds, three subgraphs of two bonds.
    var m = try parse("CC(C)C");
    defer m.deinit();
    var paths = try findAllPaths(testing.allocator, &m, 2, .{});
    defer paths.deinit();
    try testing.expectEqual(@as(usize, 3), paths.len());
    var sub = try findAllSubgraphs(testing.allocator, &m, 3, .{});
    defer sub.deinit();
    try testing.expectEqual(@as(usize, 1), sub.len());
    var p3 = try findAllPaths(testing.allocator, &m, 3, .{});
    defer p3.deinit();
    try testing.expectEqual(@as(usize, 0), p3.len());
    var uniq = try findUniqueSubgraphs(testing.allocator, &m, 2, .{});
    defer uniq.deinit();
    try testing.expectEqual(@as(usize, 1), uniq.len());

    // A ring: six paths of five bonds (the last bond closes nothing), and
    // six of six bonds closing it.
    var r = try parse("C1CCCCC1");
    defer r.deinit();
    var p5 = try findAllPaths(testing.allocator, &r, 5, .{});
    defer p5.deinit();
    try testing.expectEqual(@as(usize, 6), p5.len());
    var p6 = try findAllPaths(testing.allocator, &r, 6, .{});
    defer p6.deinit();
    try testing.expectEqual(@as(usize, 1), p6.len());
}

test "atom environment and sub-molecule" {
    var m = try parse("CC(C)CC");
    defer m.deinit();
    const env = try atomEnvironment(testing.allocator, &m, 2, 0, .{});
    defer testing.allocator.free(env);
    try testing.expectEqual(@as(usize, 3), env.len);
    const none = try atomEnvironment(testing.allocator, &m, 9, 0, .{});
    defer testing.allocator.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
    var sub = try pathToSubmol(testing.allocator, &m, env);
    defer sub.deinit();
    try testing.expectEqual(@as(u32, 4), sub.numAtoms());
    try testing.expectEqual(@as(u32, 3), sub.numBonds());
}

test "ring accessors" {
    var m = try parse("C1CC2CCC1CC2");
    defer m.deinit();
    const info = try m.ringInfo();
    try testing.expect(isAtomInRingOfSize(info, .relevant, 0, 6));
    try testing.expectEqual(@as(usize, 2), numAtomRings(info, .sssr, 2));
    try testing.expect(areAtomsInSameRing(info, .sssr, 0, 1, null));
    const rings = try atomRings(testing.allocator, info, .sssr);
    defer testing.allocator.free(rings);
    try testing.expectEqual(@as(usize, 2), rings.len);
}

test "symmetry classes, automorphisms and orbits" {
    var m = try parse("OC(C)C");
    defer m.deinit();
    const cls = try canonicalRanks(testing.allocator, &m, false);
    defer testing.allocator.free(cls);
    try testing.expectEqual(cls[2], cls[3]);
    try testing.expect(cls[0] != cls[2]);
    var auts = try automorphisms(testing.allocator, &m, 100);
    defer auts.deinit();
    try testing.expectEqual(@as(usize, 2), auts.len());
    try testing.expect(auts.complete);
    const orb = try orbits(testing.allocator, &auts);
    defer testing.allocator.free(orb);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 2 }, orb);
    const ties = try canonicalRanks(testing.allocator, &m, true);
    defer testing.allocator.free(ties);
    try testing.expect(ties[2] != ties[3]);
}

test "renumbering keeps the molecule" {
    var m = try parse("N[C@@H](C)C(=O)O");
    defer m.deinit();
    const order = [_]AtomIdx{ 5, 4, 3, 2, 1, 0 };
    var r = try renumberAtoms(testing.allocator, &m, &order);
    defer r.deinit();
    const a = try root.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(a);
    const b = try root.writeSmiles(testing.allocator, &r, .{});
    defer testing.allocator.free(b);
    try testing.expectEqualStrings(a, b);
    try testing.expectEqual(@as(u8, 8), r.atoms.items[0].atomic_num);
    try testing.expectError(error.NotAPermutation, renumberAtoms(testing.allocator, &m, &.{ 0, 0, 1, 2, 3, 4 }));
}

test "renumbering ignores the references of a bond without a mark" {
    // Hydrogen removal clears the mark (two hydrogens on one end) and
    // leaves the reference of the hydrogen that went, atom 3.
    var m = try parse("F/C=C(/[H])[H]");
    defer m.deinit();
    try testing.expectEqual(@as(u32, 3), m.numAtoms());
    var r = try renumberAtoms(testing.allocator, &m, &.{ 2, 1, 0 });
    defer r.deinit();
    try testing.expectEqual(@as(u8, 9), r.atoms.items[2].atomic_num);
}
