//! RASCAL maximum common edge subgraph (MCES) of two molecules, the search
//! RDKit's `rdRascalMCES.FindMCES` does.
//!
//! The common substructure is a set of bonds, with the atoms they join, that
//! occurs in both molecules. Unlike `mcs`, it may be disconnected (several
//! fragments that are each present in both molecules) and it is the largest
//! by number of bonds. The method is Raymond, Gardiner and Willett's
//! RASCAL (The Computer Journal 45, 631-644, 2002): the line graphs of the
//! two molecules (a vertex per bond, an edge where two bonds share an atom,
//! labelled with that atom's element) are combined into a modular product
//! graph, and a maximum clique of it is a maximum common edge subgraph.
//!
//! Two similarity screens run first (`Result.tier1_sim`, `tier2_sim`): the
//! first from the sorted degree sequences of the elements, the second from
//! an optimal assignment of the atoms by their bond labels. A pair below
//! `Options.similarity_threshold` on either is not searched (no result, or
//! one with no matches and just the screen values with
//! `Options.return_empty_mces`). The threshold also gives a lower bound on
//! the size of the clique, which prunes the search.
//!
//! The clique search is RDKit's: a branch and bound over partitions of the
//! product's vertices, each partition holding the pairs of one bond of the
//! smaller molecule; the upper bound of a partition set is the number of
//! partitions and the matchable bond labels. It follows `RascalMCES.cpp` and
//! `PartitionSet.cpp` step by step, so with the same atom and bond order the
//! first maximum clique found, and with it which of several equal MCESs is
//! returned, is RDKit's. `Options.canonical_order` renumbers the atoms by
//! canonical rank first, so that the answer does not depend on the order
//! the input was written in.
//!
//! Options follow RDKit's `RascalOptions`: `complete_aromatic_rings`,
//! `ring_matches_ring_only`, `complete_smallest_rings`,
//! `exact_connections_match`, `single_largest_frag`, `min_frag_size`,
//! `max_frag_separation`, `all_best_mcess`, `ignore_bond_orders`,
//! `ignore_atom_aromaticity`, `min_clique_size`, `equivalent_atoms`
//! (`EquivalentAtoms`), `do_equiv_bond_pruning`. The search is bounded by
//! `max_steps` and `interrupt` instead of a timeout in seconds; a
//! cut-short result says so (`Result.timed_out`). Clustering by MCES
//! (`RascalCluster`, `RascalButinaCluster`) is in `rascal_cluster.zig`.
//! Differences from RDKit are in `docs/rdkit-differences.md` ("RASCAL").

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings_mod = @import("rings.zig");
const canon = @import("canon.zig");
const graph = @import("graph.zig");
const kekulize_mod = @import("kekulize.zig");
const sanitize_mod = @import("sanitize.zig");
const smarts_mod = @import("smarts.zig");
const mhfp = @import("fingerprint_mhfp.zig");
const mhfp_smiles = @import("fingerprint_mhfp_smiles.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const BondOrder = mol_mod.BondOrder;

pub const Interrupt = substructure.Interrupt;

pub const Options = struct {
    /// No MCES is searched when either screen gives less.
    similarity_threshold: f64 = 0.7,
    /// Aromatic bonds only match when they lie in rings with the same
    /// structure (a partial aromatic ring is not matched to a different one).
    complete_aromatic_rings: bool = true,
    /// Ring bonds only match ring bonds.
    ring_matches_ring_only: bool = false,
    /// Bonds in rings only match when their rings have the same structure
    /// in both molecules. Implies the two options above.
    complete_smallest_rings: bool = false,
    /// Atoms only match atoms with the same number of connections.
    exact_connections_match: bool = false,
    /// Keep just the largest fragment of the MCES.
    single_largest_frag: bool = false,
    /// Fragments of the MCES need at least this many atoms (-1: any).
    min_frag_size: i32 = -1,
    /// Fragments of the MCES may be at most this far apart, in bonds, in
    /// both molecules (-1: no limit). Fragments too far from the others are
    /// dropped, the smaller of two first.
    max_frag_separation: i32 = -1,
    /// Return every MCES (up to `max_best_mcess`), best first.
    all_best_mcess: bool = false,
    max_best_mcess: u32 = 10000,
    /// Give up when the modular product has more vertices than this.
    max_bond_match_pairs: u32 = 1000,
    /// Return a result with no matches and the screen values when the
    /// similarity screens fail.
    return_empty_mces: bool = false,
    /// Treat every bond as the same, whatever its order.
    ignore_bond_orders: bool = false,
    /// When false, aromatic and aliphatic atoms of an element differ.
    ignore_atom_aromaticity: bool = true,
    /// Minimum number of bonds of the MCES, overriding the bound derived
    /// from `similarity_threshold` when above 0.
    min_clique_size: u32 = 0,
    /// Number of search steps after which the best clique so far is
    /// returned (0: no limit).
    max_steps: u64 = 0,
    interrupt: ?*Interrupt = null,
    /// Renumber the atoms by canonical rank first, so the result does not
    /// depend on the order the molecules were written in.
    canonical_order: bool = false,
    /// Classes of atoms that match each other whatever their elements
    /// (RDKit's `equivalentAtoms`), compiled by `EquivalentAtoms.compile`.
    equivalent_atoms: ?*const EquivalentAtoms = null,
    /// Skip a first bond pair whose two bonds are each symmetry-equivalent
    /// to those of a first pair already explored (RDKit's
    /// `doEquivBondPruning`). Only the search order changes: the size of
    /// the MCES does not, which of several equal ones is returned can.
    do_equiv_bond_pruning: bool = false,
};

/// RDKit's `RascalOptions::equivalentAtoms`: a space-separated list of up to
/// nine SMARTS, each a class of atoms that match each other (`[F,Cl,Br,I]`
/// makes the halogens interchangeable). The atoms each pattern matches are
/// given the atomic number 110 for the first class, 111 for the second and
/// so on (`assignEquivalentAtoms`), on copies of the molecules, before
/// anything else is computed; a later pattern does not match atoms an
/// earlier one took. In the SMARTS of a result such an atom is written as
/// a recursive SMARTS of its class.
pub const EquivalentAtoms = struct {
    allocator: Allocator,
    classes: []Class,

    pub const Class = struct {
        smarts: []const u8,
        query: @import("query.zig").Query,
    };

    pub const Error = error{ TooManyClasses, InvalidSmarts } || Allocator.Error;

    /// `diag` receives the parse position of an invalid pattern.
    pub fn compile(allocator: Allocator, text: []const u8, diag: ?*smarts_mod.Diagnostic) Error!EquivalentAtoms {
        var classes: std.ArrayList(Class) = .empty;
        errdefer {
            for (classes.items) |*c| {
                c.query.deinit();
                allocator.free(c.smarts);
            }
            classes.deinit(allocator);
        }
        var it = std.mem.tokenizeScalar(u8, text, ' ');
        while (it.next()) |smt| {
            if (classes.items.len == 9) return error.TooManyClasses;
            var query = smarts_mod.parse(allocator, smt, diag) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidSmarts,
            };
            errdefer query.deinit();
            const copy = try allocator.dupe(u8, smt);
            errdefer allocator.free(copy);
            try classes.append(allocator, .{ .smarts = copy, .query = query });
        }
        return .{ .allocator = allocator, .classes = try classes.toOwnedSlice(allocator) };
    }

    pub fn deinit(self: *EquivalentAtoms) void {
        for (self.classes) |*c| {
            c.query.deinit();
            self.allocator.free(c.smarts);
        }
        self.allocator.free(self.classes);
        self.* = undefined;
    }

    /// The SMARTS of the class an atomic number stands for, or null.
    fn classOf(self: *const EquivalentAtoms, z: u8) ?[]const u8 {
        if (z < first_class_z or z - first_class_z >= self.classes.len) return null;
        return self.classes[z - first_class_z].smarts;
    }

    /// `assignEquivalentAtoms` on a copy of `mol`.
    fn apply(self: *const EquivalentAtoms, gpa: Allocator, mol: *const Mol) Allocator.Error!Mol {
        var copy = try mol.clone(gpa);
        errdefer copy.deinit();
        for (self.classes, 0..) |*c, k| {
            var matches = try substructure.allMatches(gpa, &copy, &c.query, .{});
            defer matches.deinit();
            const z: u8 = @intCast(first_class_z + k);
            for (0..matches.len()) |m| {
                for (matches.get(m)) |a| copy.atoms.items[a].atomic_num = z;
            }
        }
        return copy;
    }

    const first_class_z = 110;
};

/// One MCES. `bond_matches` and `atom_matches` are pairs (index in the first
/// molecule, index in the second), sorted by the first.
pub const Result = struct {
    bond_matches: []const [2]u32 = &.{},
    atom_matches: []const [2]u32 = &.{},
    /// A SMARTS that matches both molecules, fragments separated by dots.
    smarts: []const u8 = "",
    /// Johnson similarity: (bonds + atoms)^2 / ((atoms1 + bonds1) * (atoms2 + bonds2)).
    similarity: f64 = 0,
    tier1_sim: f64 = -1,
    tier2_sim: f64 = -1,
    timed_out: bool = false,
    num_frags: u32 = 0,
    largest_frag_size: u32 = 0,
    ring_non_ring_bond_score: u32 = 0,
    atom_match_score: u32 = 0,
    max_delta_atom_atom_dist: u32 = 0,
};

pub const Results = struct {
    arena: std.heap.ArenaAllocator,
    items: []Result = &.{},
    /// The screening similarities (-1 when not reached).
    tier1_sim: f64 = -1,
    tier2_sim: f64 = -1,

    pub fn deinit(self: *Results) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const Pair = [2]u32;

// ---------------------------------------------------------------------
// Linear assignment (RDKit uses scipy's; any optimal solver gives the same
// total, which is all the screen uses).

/// Maximum total of an assignment of rows to columns of the `nr` by `nc`
/// matrix `cost` (every row of the smaller side gets its own partner).
fn assignmentMax(gpa: Allocator, cost: []const i32, nr_in: usize, nc_in: usize) Allocator.Error!i32 {
    if (nr_in == 0 or nc_in == 0) return 0;
    const transpose = nc_in < nr_in;
    const nr = if (transpose) nc_in else nr_in;
    const nc = if (transpose) nr_in else nc_in;
    // a[i][j], 1-based, minimising -cost.
    const a = try gpa.alloc(i32, (nr + 1) * (nc + 1));
    defer gpa.free(a);
    for (0..nr) |i| for (0..nc) |j| {
        const c = if (transpose) cost[j * nc_in + i] else cost[i * nc_in + j];
        a[(i + 1) * (nc + 1) + (j + 1)] = -c;
    };
    const u = try gpa.alloc(i64, nr + 1);
    defer gpa.free(u);
    const v = try gpa.alloc(i64, nc + 1);
    defer gpa.free(v);
    const p = try gpa.alloc(usize, nc + 1);
    defer gpa.free(p);
    const way = try gpa.alloc(usize, nc + 1);
    defer gpa.free(way);
    const minv = try gpa.alloc(i64, nc + 1);
    defer gpa.free(minv);
    const used = try gpa.alloc(bool, nc + 1);
    defer gpa.free(used);
    @memset(u, 0);
    @memset(v, 0);
    @memset(p, 0);
    @memset(way, 0);
    const inf = std.math.maxInt(i64) / 4;
    for (1..nr + 1) |i| {
        p[0] = i;
        var j0: usize = 0;
        @memset(minv, inf);
        @memset(used, false);
        while (true) {
            used[j0] = true;
            const row0 = p[j0];
            var delta: i64 = inf;
            var j1: usize = 0;
            for (1..nc + 1) |j| {
                if (used[j]) continue;
                const cur: i64 = a[row0 * (nc + 1) + j] - u[row0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (0..nc + 1) |j| {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if (p[j0] == 0) break;
        }
        while (true) {
            const j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if (j0 == 0) break;
        }
    }
    var total: i32 = 0;
    for (1..nc + 1) |j| {
        if (p[j] != 0) total -= a[p[j] * (nc + 1) + j];
    }
    return total;
}

// ---------------------------------------------------------------------
// Prepared molecules

const Side = struct {
    mol: *Mol,
    info: *const rings_mod.RingInfo,
    n_atoms: u32,
    n_bonds: u32,
    /// Topological distances between atoms, row-major; filled on demand.
    dist: ?[]u16 = null,
    /// Rings of each bond, as indices into `info.bond_rings`.
    bond_rings: [][]u32 = &.{},
    /// RDKit's SMILES of each ring (`ringSmiles`).
    ring_keys: [][]const u8 = &.{},

    fn init(mol: *Mol) Allocator.Error!Side {
        return .{
            .mol = mol,
            .info = try mol.ringInfo(),
            .n_atoms = mol.numAtoms(),
            .n_bonds = mol.numBonds(),
        };
    }

    fn distances(self: *Side, arena: Allocator) Allocator.Error![]const u16 {
        if (self.dist) |d| return d;
        const n = self.n_atoms;
        const d = try arena.alloc(u16, @as(usize, n) * n);
        @memset(d, std.math.maxInt(u16));
        const queue = try arena.alloc(u32, n);
        for (0..n) |s| {
            const row = d[s * n ..][0..n];
            var head: usize = 0;
            var tail: usize = 0;
            row[s] = 0;
            queue[tail] = @intCast(s);
            tail += 1;
            while (head < tail) {
                const a = queue[head];
                head += 1;
                for (self.mol.bondsOf(a)) |bi| {
                    const o = self.mol.neighbor(a, bi);
                    if (row[o] == std.math.maxInt(u16)) {
                        row[o] = row[a] + 1;
                        queue[tail] = o;
                        tail += 1;
                    }
                }
            }
        }
        self.dist = d;
        return d;
    }

    fn bondIsAromatic(self: *const Side, b: usize) bool {
        const bond = self.mol.bonds.items[b];
        return bond.is_aromatic or bond.order == .aromatic;
    }

    /// Ring membership and the structure of every ring, for the ring
    /// options.
    fn prepareRings(self: *Side, arena: Allocator) Allocator.Error!void {
        const info = self.info;
        const counts = try arena.alloc(u32, self.n_bonds);
        @memset(counts, 0);
        for (info.bond_rings) |ring| for (ring) |b| {
            counts[b] += 1;
        };
        self.bond_rings = try arena.alloc([]u32, self.n_bonds);
        for (self.bond_rings, 0..) |*list, b| {
            list.* = try arena.alloc(u32, counts[b]);
            counts[b] = 0;
        }
        for (info.bond_rings, 0..) |ring, r| for (ring) |b| {
            self.bond_rings[b][counts[b]] = @intCast(r);
            counts[b] += 1;
        };
        self.ring_keys = try arena.alloc([]const u8, info.atom_rings.len);
        for (self.ring_keys, 0..) |*key, r| key.* = try ringSmiles(arena, self.mol, r);
    }
};

/// RDKit's `extractRings` and the regular expression `buildPairs` applies
/// to its strings: the canonical SMILES of the molecule with every atom
/// outside ring `r` that ends a bond removed (atoms without bonds stay, as
/// fragments of their own), with `[nH]` and `[pH]` then written `n` and
/// `p`, so that an N-substituted pyrrole ring equals the plain one.
///
/// RDKit removes the atoms from a copy that it does not sanitize again, and
/// its SMILES writer recomputes the implicit hydrogens of the copy
/// (`updatePropertyCache(false)`): an atom that lost a substituent gets a
/// hydrogen in its place, unless it is a bracket atom (`noImplicit`), which
/// keeps the hydrogen count it was written with. The writer's stereo
/// clean-up drops every tetrahedral mark of the ring, and with it a lone
/// bracket hydrogen on an uncharged, non-aromatic atom
/// (`fingerprint_mhfp.unmarkHydrogen`). The text is RDKit's canonical
/// SMILES (`fingerprint_mhfp_smiles`, a port of its ranking and writer), so
/// two rings are equal exactly when RDKit finds them equal. One difference:
/// the E/Z marks of double bonds in rings of eight or more atoms are
/// written for every such bond (`fingerprint_mhfp.copyRingStereo`), where
/// RDKit keeps only those whose reference atoms, taken from the `/` and `\`
/// of the input, lie in the ring.
fn ringSmiles(arena: Allocator, mol: *Mol, r: usize) Allocator.Error![]const u8 {
    const info = try mol.ringInfo();
    const n = mol.numAtoms();
    const in_ring = try arena.alloc(bool, n);
    @memset(in_ring, false);
    for (info.atom_rings[r]) |a| in_ring[a] = true;

    var ring = Mol.init(arena);
    const map = try arena.alloc(?mol_mod.AtomIdx, n);
    @memset(map, null);
    var parts: std.ArrayList([]const u8) = .empty;
    for (mol.atoms.items, 0..) |src, i| {
        const lone = mol.degree(@intCast(i)) == 0;
        if (!in_ring[i] and !lone) continue;
        var copy = src;
        copy.explicit_valence = -1;
        copy.implicit_hs = -1;
        copy.chiral_tag = .none;
        copy.nontet = .none;
        mhfp.unmarkHydrogen(&copy);
        if (in_ring[i]) {
            map[i] = try ring.addAtom(copy);
        } else {
            var single = Mol.init(arena);
            _ = try single.addAtom(copy);
            var text: std.ArrayList(u8) = .empty;
            try mhfp_smiles.write(arena, &single, null, true, &text);
            try parts.append(arena, text.items);
        }
    }
    for (mol.bonds.items) |b| {
        const x = map[b.begin] orelse continue;
        const y = map[b.end] orelse continue;
        const bi = try ring.addBond(x, y, b.order);
        ring.bonds.items[bi].is_aromatic = b.is_aromatic;
    }
    mhfp.copyRingStereo(mol, &ring, info.bond_rings[r], map);
    var text: std.ArrayList(u8) = .empty;
    try mhfp_smiles.write(arena, &ring, null, true, &text);
    try parts.append(arena, text.items);
    // Canonical SMILES list their fragments in sorted order.
    std.mem.sort([]const u8, parts.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    var out: std.ArrayList(u8) = .empty;
    for (parts.items, 0..) |part, k| {
        if (k > 0) try out.append(arena, '.');
        var i: usize = 0;
        while (i < part.len) {
            if (i + 4 <= part.len and part[i] == '[' and (part[i + 1] == 'n' or part[i + 1] == 'p') and
                part[i + 2] == 'H' and part[i + 3] == ']')
            {
                try out.append(arena, part[i + 1]);
                i += 4;
            } else {
                try out.append(arena, part[i]);
                i += 1;
            }
        }
    }
    return out.items;
}

// ---------------------------------------------------------------------
// Screens

const DegEntry = struct { z: u8, deg: u32, idx: u32 };

fn degreeEntries(arena: Allocator, mol: *const Mol) Allocator.Error![]DegEntry {
    const out = try arena.alloc(DegEntry, mol.numAtoms());
    for (out, 0..) |*e, i| e.* = .{ .z = mol.atoms.items[i].atomic_num, .deg = mol.degree(@intCast(i)), .idx = @intCast(i) };
    std.mem.sort(DegEntry, out, {}, struct {
        fn less(_: void, a: DegEntry, b: DegEntry) bool {
            if (a.z != b.z) return a.z < b.z;
            if (a.deg != b.deg) return a.deg > b.deg;
            return a.idx < b.idx;
        }
    }.less);
    return out;
}

fn groupOf(entries: []const DegEntry, z: u8) []const DegEntry {
    var start: usize = 0;
    while (start < entries.len and entries[start].z != z) start += 1;
    var end = start;
    while (end < entries.len and entries[end].z == z) end += 1;
    return entries[start..end];
}

fn screenDenominator(a: *const Side, b: *const Side) f64 {
    const d1: u64 = a.n_atoms + a.n_bonds;
    const d2: u64 = b.n_atoms + b.n_bonds;
    return @floatFromInt(d1 * d2);
}

fn tier1Sim(a: *const Side, b: *const Side, e1: []const DegEntry, e2: []const DegEntry) f64 {
    var vg: i64 = 0;
    var eg: i64 = 0;
    var i: usize = 0;
    while (i < e1.len) {
        const z = e1[i].z;
        const g1 = groupOf(e1[i..], z);
        i += g1.len;
        const g2 = groupOf(e2, z);
        if (g2.len == 0) continue;
        const n = @min(g1.len, g2.len);
        vg += @intCast(n);
        for (0..n) |k| eg += @min(g1[k].deg, g2[k].deg);
    }
    eg = @divTrunc(eg, 2);
    const s: f64 = @floatFromInt((vg + eg) * (vg + eg));
    return s / screenDenominator(a, b);
}

fn atomBondLabels(mol: *const Mol, labels: []const u32, atom: u32, out: *std.ArrayList(u32), gpa: Allocator) Allocator.Error!void {
    out.clearRetainingCapacity();
    for (mol.bondsOf(atom)) |bi| try out.append(gpa, labels[bi]);
}

fn calcCost(l1: []const u32, l2: []const u32) i32 {
    var cost: i32 = 0;
    for (l1, 0..) |label, i| {
        // Count each distinct label once.
        if (std.mem.indexOfScalar(u32, l1[0..i], label) != null) continue;
        const n1 = std.mem.count(u32, l1, &.{label});
        const n2 = std.mem.count(u32, l2, &.{label});
        cost += @intCast(@min(n1, n2));
    }
    return cost;
}

fn tier2Sim(
    gpa: Allocator,
    a: *const Side,
    b: *const Side,
    e1: []const DegEntry,
    e2: []const DegEntry,
    labels1: []const u32,
    labels2: []const u32,
) Allocator.Error!f64 {
    var vg: i64 = 0;
    var eg: i64 = 0;
    var li: std.ArrayList(u32) = .empty;
    defer li.deinit(gpa);
    var lj: std.ArrayList(u32) = .empty;
    defer lj.deinit(gpa);
    var i: usize = 0;
    while (i < e1.len) {
        const z = e1[i].z;
        const g1 = groupOf(e1[i..], z);
        i += g1.len;
        const g2 = groupOf(e2, z);
        if (g2.len == 0) continue;
        vg += @intCast(@min(g1.len, g2.len));
        const costs = try gpa.alloc(i32, g1.len * g2.len);
        defer gpa.free(costs);
        for (g1, 0..) |x, r| {
            try atomBondLabels(a.mol, labels1, x.idx, &li, gpa);
            for (g2, 0..) |y, c| {
                try atomBondLabels(b.mol, labels2, y.idx, &lj, gpa);
                costs[r * g2.len + c] = calcCost(li.items, lj.items);
            }
        }
        eg += try assignmentMax(gpa, costs, g1.len, g2.len);
    }
    eg = @divTrunc(eg, 2);
    const s: f64 = @floatFromInt((vg + eg) * (vg + eg));
    return s / screenDenominator(a, b);
}

/// Dense labels for the bonds of both molecules: equal when the bond order
/// and the labels of the end atoms are.
fn bondLabels(
    arena: Allocator,
    a: *const Side,
    b: *const Side,
    options: Options,
) Allocator.Error!struct { []u32, []u32 } {
    var map: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    const out1 = try arena.alloc(u32, a.n_bonds);
    const out2 = try arena.alloc(u32, b.n_bonds);
    for ([2]*const Side{ a, b }, [2][]u32{ out1, out2 }) |side, out| {
        for (side.mol.bonds.items, 0..) |bond, bi| {
            const l1 = atomLabel(side.mol, bond.begin, options);
            const l2 = atomLabel(side.mol, bond.end, options);
            const hi = @max(l1, l2);
            const lo = @min(l1, l2);
            const type_code: u64 = if (options.ignore_bond_orders) 0 else @as(u64, @backingInt(bond.order)) + 1;
            const key: u64 = (@as(u64, hi) << 40) | (@as(u64, lo) << 16) | type_code;
            const gop = try map.getOrPut(arena, key);
            if (!gop.found_existing) gop.value_ptr.* = @intCast(map.count() - 1);
            out[bi] = gop.value_ptr.*;
        }
    }
    return .{ out1, out2 };
}

fn atomLabel(mol: *const Mol, atom: u32, options: Options) u32 {
    const at = mol.atoms.items[atom];
    var label: u32 = at.atomic_num;
    if (options.exact_connections_match) label |= (mol.degree(atom) + 1) << 8;
    if (!options.ignore_atom_aromaticity and at.is_aromatic) label |= 1 << 20;
    return label;
}

// ---------------------------------------------------------------------
// Modular product

/// Line graph as a dense matrix: the element of the atom two bonds share,
/// 0 when they share none.
fn lineGraph(arena: Allocator, side: *const Side) Allocator.Error![]u8 {
    const nb = side.n_bonds;
    const m = try arena.alloc(u8, @as(usize, nb) * nb);
    @memset(m, 0);
    for (0..side.n_atoms) |a| {
        const bonds = side.mol.bondsOf(@intCast(a));
        for (bonds) |b1| for (bonds) |b2| {
            if (b1 != b2) m[@as(usize, b1) * nb + b2] = side.mol.atoms.items[a].atomic_num;
        };
    }
    return m;
}

/// Shortest distances between the vertices of a line graph (bond counts);
/// unreachable pairs get n + 1.
fn lineGraphDistances(arena: Allocator, adj: []const u8, n: usize) Allocator.Error![]u32 {
    const d = try arena.alloc(u32, n * n);
    @memset(d, @intCast(n + 1));
    const queue = try arena.alloc(u32, n);
    for (0..n) |s| {
        const row = d[s * n ..][0..n];
        var head: usize = 0;
        var tail: usize = 0;
        row[s] = 0;
        queue[tail] = @intCast(s);
        tail += 1;
        while (head < tail) {
            const x = queue[head];
            head += 1;
            for (0..n) |y| {
                if (adj[x * n + y] != 0 and row[y] == n + 1) {
                    row[y] = row[x] + 1;
                    queue[tail] = @intCast(y);
                    tail += 1;
                }
            }
        }
    }
    return d;
}

fn checkRings(a: *const Side, b1: u32, b: *const Side, b2: u32, aromatic_only: bool) bool {
    if (aromatic_only and (!a.bondIsAromatic(b1) or !b.bondIsAromatic(b2))) return true;
    if (a.mol.bonds.items[b1].order != b.mol.bonds.items[b2].order) return false;
    const in1 = a.info.bond_in_ring[b1];
    const in2 = b.info.bond_in_ring[b2];
    if (!in1 and !in2) return true;
    for (a.bond_rings[b1]) |r1| for (b.bond_rings[b2]) |r2| {
        if (std.mem.eql(u8, a.ring_keys[r1], b.ring_keys[r2])) return true;
    };
    return false;
}

fn buildPairs(
    arena: Allocator,
    a: *const Side,
    labels1: []const u32,
    b: *const Side,
    labels2: []const u32,
    options: Options,
) Allocator.Error![]Pair {
    var pairs: std.ArrayList(Pair) = .empty;
    for (labels1, 0..) |l1, i| for (labels2, 0..) |l2, j| {
        if (l1 != l2) continue;
        const i32_: u32 = @intCast(i);
        const j32: u32 = @intCast(j);
        if (options.complete_smallest_rings) {
            if (!checkRings(a, i32_, b, j32, false)) continue;
        } else if (options.complete_aromatic_rings) {
            if (!checkRings(a, i32_, b, j32, true)) continue;
        }
        if (!options.complete_smallest_rings and options.ring_matches_ring_only and
            a.info.bond_in_ring[i] != b.info.bond_in_ring[j]) continue;
        try pairs.append(arena, .{ i32_, j32 });
    };
    return pairs.items;
}

/// The shared, read-only part of the search.
const Product = struct {
    n: usize,
    words: usize,
    bits: []u64,
    pairs: []const Pair,
    labels1: []const u32,
    labels2: []const u32,
    n_labels: usize,

    fn connected(self: *const Product, i: usize, j: usize) bool {
        return (self.bits[i * self.words + j / 64] >> @intCast(j % 64)) & 1 != 0;
    }

    fn set(self: *Product, i: usize, j: usize) void {
        self.bits[i * self.words + j / 64] |= @as(u64, 1) << @intCast(j % 64);
    }
};

// ---------------------------------------------------------------------
// Partition sets (PartitionSet.cpp)

const Part = struct { start: u32, len: u32 };

const PartitionSet = struct {
    product: *const Product,
    /// All vertices, each part a run starting at its `start`.
    verts: []u32,
    parts: []Part,
    n_parts: usize,
    /// Counts and type counts, side 1 then side 2 (`counts1`, `counts2`,
    /// `types1`, `types2`).
    ints: []i32,

    fn counts1(self: *const PartitionSet) []i32 {
        return self.ints[0..self.product.labels1.len];
    }
    fn counts2(self: *const PartitionSet) []i32 {
        const n1 = self.product.labels1.len;
        return self.ints[n1..][0..self.product.labels2.len];
    }
    fn types1(self: *const PartitionSet) []i32 {
        const n = self.product.labels1.len + self.product.labels2.len;
        return self.ints[n..][0..self.product.n_labels];
    }
    fn types2(self: *const PartitionSet) []i32 {
        const n = self.product.labels1.len + self.product.labels2.len + self.product.n_labels;
        return self.ints[n..][0..self.product.n_labels];
    }

    fn alloc(gpa: Allocator, product: *const Product, n_verts: usize, n_parts: usize) Allocator.Error!PartitionSet {
        const verts = try gpa.alloc(u32, n_verts);
        errdefer gpa.free(verts);
        const parts = try gpa.alloc(Part, n_parts);
        errdefer gpa.free(parts);
        const ints = try gpa.alloc(i32, product.labels1.len + product.labels2.len + 2 * product.n_labels);
        return .{ .product = product, .verts = verts, .parts = parts, .n_parts = n_parts, .ints = ints };
    }

    fn deinit(self: *PartitionSet, gpa: Allocator) void {
        gpa.free(self.verts);
        gpa.free(self.parts);
        gpa.free(self.ints);
    }

    fn clone(self: *const PartitionSet, gpa: Allocator) Allocator.Error!PartitionSet {
        var c = try alloc(gpa, self.product, self.verts.len, self.parts.len);
        @memcpy(c.verts, self.verts);
        @memcpy(c.parts, self.parts);
        c.n_parts = self.n_parts;
        @memcpy(c.ints, self.ints);
        return c;
    }

    /// PartitionSet::PartitionSet.
    fn init(gpa: Allocator, product: *const Product, lower_bound: u32) Allocator.Error!PartitionSet {
        const pairs = product.pairs;
        var lists: std.ArrayList(std.ArrayList(u32)) = .empty;
        defer {
            for (lists.items) |*l| l.deinit(gpa);
            lists.deinit(gpa);
        }
        var first: i64 = -1;
        const c1 = try gpa.alloc(i32, product.labels1.len);
        defer gpa.free(c1);
        const c2 = try gpa.alloc(i32, product.labels2.len);
        defer gpa.free(c2);
        @memset(c1, 0);
        @memset(c2, 0);
        for (pairs, 0..) |vp, i| {
            if (vp[0] != first) {
                try lists.append(gpa, .empty);
                first = vp[0];
            }
            try lists.items[lists.items.len - 1].append(gpa, @intCast(i));
            c1[vp[0]] += 1;
            c2[vp[1]] += 1;
        }
        sortLists(lists.items);
        // Move vertices from above the lower bound to partitions below it
        // where they are not connected to a member.
        if (lists.items.len > 0) {
            var i: usize = lists.items.len - 1;
            while (i > lower_bound) : (i -= 1) {
                var reassigned = false;
                for (lists.items[i].items) |*iv| {
                    var k: usize = 0;
                    while (k <= lower_bound) : (k += 1) {
                        var conn = false;
                        for (lists.items[k].items) |kv| {
                            if (product.connected(iv.*, kv)) {
                                conn = true;
                                break;
                            }
                        }
                        if (!conn) {
                            try lists.items[k].append(gpa, iv.*);
                            iv.* = std.math.maxInt(u32);
                            reassigned = true;
                            break;
                        }
                    }
                }
                if (reassigned) {
                    var w: usize = 0;
                    const items = lists.items[i].items;
                    for (items) |x| {
                        if (x != std.math.maxInt(u32)) {
                            items[w] = x;
                            w += 1;
                        }
                    }
                    lists.items[i].shrinkRetainingCapacity(w);
                }
                if (i == 0) break;
            }
        }
        var w: usize = 0;
        for (lists.items) |l| {
            if (l.items.len == 0) {
                var dead = l;
                dead.deinit(gpa);
            } else {
                lists.items[w] = l;
                w += 1;
            }
        }
        lists.shrinkRetainingCapacity(w);
        sortLists(lists.items);

        var ps = try alloc(gpa, product, pairs.len, lists.items.len);
        errdefer ps.deinit(gpa);
        var at: u32 = 0;
        for (lists.items, 0..) |l, pi| {
            ps.parts[pi] = .{ .start = at, .len = @intCast(l.items.len) };
            @memcpy(ps.verts[at..][0..l.items.len], l.items);
            at += @intCast(l.items.len);
        }
        @memcpy(ps.counts1(), c1);
        @memcpy(ps.counts2(), c2);
        @memset(ps.types1(), 0);
        @memset(ps.types2(), 0);
        for (c1, 0..) |c, i| if (c != 0) {
            ps.types1()[product.labels1[i]] += 1;
        };
        for (c2, 0..) |c, i| if (c != 0) {
            ps.types2()[product.labels2[i]] += 1;
        };
        return ps;
    }

    fn sortLists(lists: []std.ArrayList(u32)) void {
        std.mem.sort(std.ArrayList(u32), lists, {}, struct {
            fn less(_: void, a: std.ArrayList(u32), b: std.ArrayList(u32)) bool {
                if (a.items.len == b.items.len and a.items.len != 0) return a.items[0] < b.items[0];
                return a.items.len > b.items.len;
            }
        }.less);
    }

    fn sortParts(self: *PartitionSet) void {
        std.mem.sort(Part, self.parts[0..self.n_parts], self, struct {
            fn less(ps: *const PartitionSet, a: Part, b: Part) bool {
                if (a.len == b.len and a.len != 0) return ps.verts[a.start] < ps.verts[b.start];
                return a.len > b.len;
            }
        }.less);
    }

    fn isEmpty(self: *const PartitionSet) bool {
        return self.n_parts == 0;
    }

    fn upperBound(self: *const PartitionSet) usize {
        var ub: usize = 0;
        const t1 = self.types1();
        const t2 = self.types2();
        for (t1, t2) |a, b| ub += @intCast(@max(0, @min(a, b)));
        return ub;
    }

    fn decrement(self: *PartitionSet, v: u32) void {
        const p = self.product.pairs[v];
        const c1 = &self.counts1()[p[0]];
        c1.* -= 1;
        if (c1.* == 0) self.types1()[self.product.labels1[p[0]]] -= 1;
        const c2 = &self.counts2()[p[1]];
        c2.* -= 1;
        if (c2.* == 0) self.types2()[self.product.labels2[p[1]]] -= 1;
    }

    fn popLastVertex(self: *PartitionSet) u32 {
        const part = &self.parts[self.n_parts - 1];
        const v = self.verts[part.start + part.len - 1];
        part.len -= 1;
        if (part.len == 0) self.n_parts -= 1;
        self.decrement(v);
        return v;
    }

    fn pruneVertices(self: *PartitionSet, vtx: u32) void {
        for (self.parts[0..self.n_parts]) |*part| {
            var i: u32 = 0;
            while (i < part.len) {
                const slot = &self.verts[part.start + i];
                if (!self.product.connected(slot.*, vtx)) {
                    self.decrement(slot.*);
                    slot.* = self.verts[part.start + part.len - 1];
                    part.len -= 1;
                } else i += 1;
            }
        }
        var w: usize = 0;
        for (self.parts[0..self.n_parts]) |part| {
            if (part.len != 0) {
                self.parts[w] = part;
                w += 1;
            }
        }
        self.n_parts = w;
        self.sortParts();
    }
};

// ---------------------------------------------------------------------
// Clique search (RascalMCES.cpp)

const Starter = struct {
    s1: *Side,
    s2: *Side,
    swapped: bool,
    tier1: f64 = -1,
    tier2: f64 = -1,
    lower_bound: u32 = 0,
    delta_y_possible: bool = false,
    adj1: []u8 = &.{},
    adj2: []u8 = &.{},
    product: ?Product = null,
    /// `findEquivalentBonds` of each molecule, for `do_equiv_bond_pruning`.
    equiv1: []const i32 = &.{},
    equiv2: []const i32 = &.{},
    can_do_equivs: bool = false,
};

const Cliques = struct {
    list: std.ArrayList(std.ArrayList(u32)) = .empty,

    fn deinit(self: *Cliques, gpa: Allocator) void {
        for (self.list.items) |*c| c.deinit(gpa);
        self.list.deinit(gpa);
    }

    fn clear(self: *Cliques, gpa: Allocator) void {
        for (self.list.items) |*c| c.deinit(gpa);
        self.list.clearRetainingCapacity();
    }

    fn push(self: *Cliques, gpa: Allocator, clique: []const u32) Allocator.Error!void {
        var c: std.ArrayList(u32) = .empty;
        errdefer c.deinit(gpa);
        try c.appendSlice(gpa, clique);
        try self.list.append(gpa, c);
    }

    fn frontLen(self: *const Cliques) usize {
        return self.list.items[0].items.len;
    }
};

const Search = struct {
    gpa: Allocator,
    arena: Allocator,
    /// Temporaries of one step of `explore`, dropped before the next: the
    /// caller's allocator may be an arena that never frees.
    step: Allocator = undefined,
    /// Partition sets popped off the stack, reused by `cloneSet` (every
    /// set of a search has the sizes of the first).
    spare: std.ArrayList(PartitionSet) = .empty,
    options: Options,
    starter: *Starter,
    all_best: bool,
    steps: u64 = 0,
    timed_out: bool = false,

    fn deltaYInClique(self: *Search, clique: []const u32) Allocator.Error!bool {
        if (clique.len < 3) return false;
        const st = self.starter;
        const d1 = try self.step.alloc(u32, st.s1.n_atoms);
        const d2 = try self.step.alloc(u32, st.s2.n_atoms);
        @memset(d1, 0);
        @memset(d2, 0);
        for (clique) |v| {
            const p = st.product.?.pairs[v];
            const b1 = st.s1.mol.bonds.items[p[0]];
            d1[b1.begin] += 1;
            d1[b1.end] += 1;
            const b2 = st.s2.mol.bonds.items[p[1]];
            d2[b2.begin] += 1;
            d2[b2.end] += 1;
        }
        const s1 = try compactSorted(self.step, d1);
        const s2 = try compactSorted(self.step, d2);
        return !std.mem.eql(u32, s1, s2);
    }

    fn compactSorted(gpa: Allocator, values: []const u32) Allocator.Error![]u32 {
        var n: usize = 0;
        for (values) |v| n += @intFromBool(v != 0);
        const out = try gpa.alloc(u32, n);
        var i: usize = 0;
        for (values) |v| if (v != 0) {
            out[i] = v;
            i += 1;
        };
        std.mem.sort(u32, out, {}, std.sort.asc(u32));
        return out;
    }

    /// Fragments of the clique in molecule 1 are at least `min_frag_size`.
    fn cliqueOk(self: *Search, clique: []const u32) Allocator.Error!bool {
        if (self.options.min_frag_size <= 0) return true;
        const st = self.starter;
        const n = st.s1.n_atoms;
        const parent = try self.step.alloc(u32, n);
        const in_clique = try self.step.alloc(bool, n);
        for (parent, 0..) |*p, i| p.* = @intCast(i);
        @memset(in_clique, false);
        for (clique) |v| {
            const b = st.s1.mol.bonds.items[st.product.?.pairs[v][0]];
            in_clique[b.begin] = true;
            in_clique[b.end] = true;
            const ra = find(parent, b.begin);
            const rb = find(parent, b.end);
            if (ra != rb) parent[ra] = rb;
        }
        const sizes = try self.step.alloc(u32, n);
        @memset(sizes, 0);
        for (0..n) |i| if (in_clique[i]) {
            sizes[find(parent, @intCast(i))] += 1;
        };
        for (sizes) |s| {
            if (s != 0 and s < self.options.min_frag_size) return false;
        }
        return true;
    }

    fn find(parent: []u32, x: u32) u32 {
        var r = x;
        while (parent[r] != r) r = parent[r];
        var c = x;
        while (parent[c] != r) {
            const next = parent[c];
            parent[c] = r;
            c = next;
        }
        return r;
    }

    fn updateMaxClique(self: *Search, clique: []const u32, max: *Cliques) Allocator.Error!void {
        if (max.list.items.len != 0 and clique.len < max.frontLen()) return;
        const did_delta_y = if (self.starter.delta_y_possible) try self.deltaYInClique(clique) else false;
        if (did_delta_y) return;
        if (max.list.items.len == 0) {
            if (try self.cliqueOk(clique)) try max.push(self.gpa, clique);
        } else {
            var good = false;
            var did_ok = false;
            if (clique.len > max.frontLen()) {
                good = try self.cliqueOk(clique);
                did_ok = true;
                if (good) max.clear(self.gpa);
            }
            if (!did_ok) good = try self.cliqueOk(clique);
            if (good and max.list.items.len < self.options.max_best_mcess and
                (max.list.items.len == 0 or clique.len == max.frontLen()))
            {
                try max.push(self.gpa, clique);
            }
        }
        if (max.list.items.len != 0 and max.frontLen() > self.starter.lower_bound) {
            self.starter.lower_bound = @intCast(max.frontLen());
        }
    }

    /// RDKit's checkTimeout, with steps and the interrupt in place of the
    /// clock; returns true when the search must end.
    fn checkLimit(self: *Search, clique: []const u32, max: *Cliques) Allocator.Error!bool {
        self.steps += 1;
        var stop = false;
        if (self.options.max_steps != 0 and self.steps > self.options.max_steps) stop = true;
        if (self.options.interrupt) |it| {
            if (it.interrupted or (self.steps & 0xff == 0 and it.requested())) {
                it.interrupted = true;
                stop = true;
            }
        }
        if (!stop) return false;
        if (max.list.items.len == 0) {
            try max.push(self.gpa, clique);
        } else {
            if (clique.len > max.frontLen()) max.clear(self.gpa);
            if (max.list.items.len == 0 or clique.len >= max.frontLen()) try max.push(self.gpa, clique);
        }
        self.timed_out = true;
        return true;
    }

    /// A copy of `part`, in a spare set when there is one.
    fn cloneSet(self: *Search, part: *const PartitionSet) Allocator.Error!PartitionSet {
        var c = self.spare.pop() orelse return part.clone(self.gpa);
        std.debug.assert(c.verts.len == part.verts.len and c.parts.len == part.parts.len and c.ints.len == part.ints.len);
        @memcpy(c.verts, part.verts);
        @memcpy(c.parts, part.parts);
        c.n_parts = part.n_parts;
        @memcpy(c.ints, part.ints);
        return c;
    }

    fn releaseSet(self: *Search, set: PartitionSet) void {
        var s = set;
        self.spare.append(self.gpa, s) catch s.deinit(self.gpa);
    }

    fn explore(self: *Search, max: *Cliques) Allocator.Error!void {
        const st = self.starter;
        const product = &st.product.?;
        var step_arena = std.heap.ArenaAllocator.init(self.gpa);
        defer step_arena.deinit();
        self.step = step_arena.allocator();
        var parts: std.ArrayList(PartitionSet) = .empty;
        defer {
            for (parts.items) |*p| p.deinit(self.gpa);
            parts.deinit(self.gpa);
            for (self.spare.items) |*p| p.deinit(self.gpa);
            self.spare.deinit(self.gpa);
        }
        var clique: std.ArrayList(u32) = .empty;
        defer clique.deinit(self.gpa);
        var root_classes: std.AutoHashMapUnmanaged([2]i32, void) = .empty;
        defer root_classes.deinit(self.gpa);
        try parts.append(self.gpa, try PartitionSet.init(self.gpa, product, st.lower_bound));
        while (parts.items.len != 0) {
            _ = step_arena.reset(.retain_capacity);
            if (self.options.max_steps != 0 or self.options.interrupt != null) {
                if (try self.checkLimit(clique.items, max)) return;
            }
            const part = &parts.items[parts.items.len - 1];
            var go_deeper = false;
            var backtrack = false;
            if (self.all_best) {
                if (clique.items.len + part.n_parts < st.lower_bound) backtrack = true;
            } else {
                if (clique.items.len + part.n_parts <= st.lower_bound) backtrack = true;
            }
            if (!backtrack) {
                if (self.all_best) {
                    go_deeper = clique.items.len + part.upperBound() >= st.lower_bound;
                } else {
                    go_deeper = clique.items.len + part.upperBound() > st.lower_bound;
                }
                if (go_deeper) {
                    if (!part.isEmpty()) {
                        var next = try self.cloneSet(part);
                        errdefer next.deinit(self.gpa);
                        try clique.append(self.gpa, next.popLastVertex());
                        if (clique.items.len == 1 and st.can_do_equivs and
                            try equivalentRootAlreadyDone(self.gpa, st, clique.items[0], &root_classes))
                        {
                            _ = clique.pop();
                            self.releaseSet(next);
                            backtrack = true;
                        } else {
                            next.pruneVertices(clique.items[clique.items.len - 1]);
                            try self.updateMaxClique(clique.items, max);
                            try parts.append(self.gpa, next);
                        }
                    } else backtrack = true;
                } else backtrack = true;
            }
            if (backtrack or (parts.items.len != 0 and parts.items[parts.items.len - 1].isEmpty())) {
                while (parts.items.len != 0) {
                    const last = &parts.items[parts.items.len - 1];
                    if (last.isEmpty()) {
                        self.releaseSet(parts.pop().?);
                        if (clique.items.len != 0) _ = clique.pop();
                    } else {
                        _ = last.popLastVertex();
                        if (!last.isEmpty()) break;
                    }
                }
            }
        }
    }
};

fn calcLowerBound(s1: *const Side, s2: *const Side, sim_thresh: f64) u32 {
    var present: [256]bool = @splat(false);
    var max_no: u32 = 0;
    for (s1.mol.atoms.items) |a| {
        present[a.atomic_num] = true;
        max_no = @max(max_no, a.atomic_num);
    }
    var in2: [256]bool = @splat(false);
    for (s2.mol.atoms.items) |a| {
        if (a.atomic_num < max_no) in2[a.atomic_num] = true;
    }
    var delta: i64 = 0;
    for (0..256) |z| {
        if (present[z] and !in2[z]) delta += 1;
    }
    const d1: u64 = s1.n_atoms + s1.n_bonds;
    const d2: u64 = s2.n_atoms + s2.n_bonds;
    var lb: f64 = @sqrt(@as(f64, @floatFromInt(d1 * d2)));
    lb = lb * sim_thresh - @as(f64, @floatFromInt(s1.n_atoms)) + @as(f64, @floatFromInt(delta));
    if (lb < 0) lb = 0;
    const ilb: u32 = @intFromFloat(lb);
    return @max(ilb, 1);
}

fn hasSub(gpa: Allocator, mol: *Mol, smarts: []const u8) Allocator.Error!bool {
    var q = smarts_mod.parse(gpa, smarts, null) catch return false;
    defer q.deinit();
    return substructure.hasMatch(gpa, mol, &q, .{ .max_matches = 1 });
}

fn deltaYExchangePossible(gpa: Allocator, m1: *Mol, m2: *Mol) Allocator.Error!bool {
    const d1 = try hasSub(gpa, m1, "C1CC1");
    const y2 = try hasSub(gpa, m2, "C(C)C");
    if (d1 and y2) return true;
    const d2 = try hasSub(gpa, m2, "C1CC1");
    const y1 = try hasSub(gpa, m1, "C(C)C");
    return d2 and y1;
}

/// RDKit's makeInitialPartitionSet: the screens and the modular product.
fn makeStarter(gpa: Allocator, arena: Allocator, s1: *Side, s2: *Side, swapped: bool, options: Options) Allocator.Error!Starter {
    var st: Starter = .{ .s1 = s1, .s2 = s2, .swapped = swapped };
    const e1 = try degreeEntries(arena, s1.mol);
    const e2 = try degreeEntries(arena, s2.mol);
    st.tier1 = tier1Sim(s1, s2, e1, e2);
    if (st.tier1 < options.similarity_threshold) return st;
    const labels = try bondLabels(arena, s1, s2, options);
    st.tier2 = try tier2Sim(gpa, s1, s2, e1, e2, labels[0], labels[1]);
    if (st.tier2 < options.similarity_threshold) return st;

    if (options.complete_aromatic_rings or options.complete_smallest_rings) {
        try s1.prepareRings(arena);
        try s2.prepareRings(arena);
    }
    st.adj1 = try lineGraph(arena, s1);
    st.adj2 = try lineGraph(arena, s2);
    const pairs = try buildPairs(arena, s1, labels[0], s2, labels[1], options);
    if (pairs.len == 0 or pairs.len > options.max_bond_match_pairs) return st;

    const n = pairs.len;
    const words = (n + 63) / 64;
    var product: Product = .{
        .n = n,
        .words = words,
        .bits = try arena.alloc(u64, n * words),
        .pairs = pairs,
        .labels1 = labels[0],
        .labels2 = labels[1],
        .n_labels = 0,
    };
    var max_label: u32 = 0;
    for (labels[0]) |l| max_label = @max(max_label, l);
    for (labels[1]) |l| max_label = @max(max_label, l);
    product.n_labels = max_label + 1;
    @memset(product.bits, 0);
    var dist1: []u32 = &.{};
    var dist2: []u32 = &.{};
    if (options.max_frag_separation > -1) {
        dist1 = try lineGraphDistances(arena, st.adj1, s1.n_bonds);
        dist2 = try lineGraphDistances(arena, st.adj2, s2.n_bonds);
    }
    for (0..n - 1) |i| for (i + 1..n) |j| {
        const pi = pairs[i];
        const pj = pairs[j];
        if (pi[0] == pj[0] or pi[1] == pj[1]) continue;
        if (options.max_frag_separation != -1) {
            const d1: i64 = dist1[@as(usize, pi[0]) * s1.n_bonds + pj[0]];
            const d2: i64 = dist2[@as(usize, pi[1]) * s2.n_bonds + pj[1]];
            if (@abs(d1 - d2) > options.max_frag_separation) continue;
        }
        if (st.adj1[@as(usize, pi[0]) * s1.n_bonds + pj[0]] == st.adj2[@as(usize, pi[1]) * s2.n_bonds + pj[1]]) {
            product.set(i, j);
            product.set(j, i);
        }
    };
    st.product = product;
    st.lower_bound = if (options.min_clique_size > 0)
        options.min_clique_size
    else
        calcLowerBound(s1, s2, options.similarity_threshold);
    st.delta_y_possible = try deltaYExchangePossible(gpa, s1.mol, s2.mol);
    if (options.do_equiv_bond_pruning) {
        st.equiv1 = try findEquivalentBonds(arena, s1.mol);
        st.equiv2 = try findEquivalentBonds(arena, s2.mol);
        st.can_do_equivs = try checkEquivalentsAllowed(gpa, s1.mol) and try checkEquivalentsAllowed(gpa, s2.mol);
    }
    return st;
}

/// RDKit's `findEquivalentBonds`: bonds whose end atoms are in the same
/// symmetry classes (canonical ranks without tie breaking) share a class
/// number; -1 for a bond with no equivalent. Classes are handed out in
/// RDKit's order, pair by pair.
fn findEquivalentBonds(arena: Allocator, mol: *Mol) Allocator.Error![]i32 {
    const nb = mol.numBonds();
    const equiv = try arena.alloc(i32, nb);
    @memset(equiv, -1);
    const ranks = try graph.canonicalRanks(arena, mol, false);
    var next_class: i32 = 0;
    for (mol.bonds.items, 0..) |b1, i| for (mol.bonds.items, 0..) |b2, j| {
        if (i == j) continue;
        const same = (ranks[b1.begin] == ranks[b2.begin] and ranks[b1.end] == ranks[b2.end]) or
            (ranks[b1.begin] == ranks[b2.end] and ranks[b1.end] == ranks[b2.begin]);
        if (!same) continue;
        if (equiv[i] == -1 and equiv[j] == -1) {
            equiv[i] = next_class;
            equiv[j] = next_class;
            next_class += 1;
        } else if (equiv[i] == -1) {
            equiv[i] = equiv[j];
        } else if (equiv[j] == -1) {
            equiv[j] = equiv[i];
        }
    };
    return equiv;
}

/// RDKit's `checkEquivalentsAllowed`: no pruning for a molecule that is
/// just a bond, a ring of three with a tail, a bicyclobutane or a
/// tetrahedrane-like cage of five atoms.
fn checkEquivalentsAllowed(gpa: Allocator, mol: *Mol) Allocator.Error!bool {
    const not_smarts = [_][]const u8{ "*~*", "*~*1~*~*~1", "*12~*~*~2~*~1", "*14~*(~*~2~3~4)~*~2~*~3~1" };
    const not_stats = [_][2]u32{ .{ 2, 1 }, .{ 4, 4 }, .{ 4, 5 }, .{ 5, 8 } };
    for (not_smarts, not_stats) |smt, stats| {
        if (mol.numAtoms() == stats[0] and mol.numBonds() == stats[1] and try hasSub(gpa, mol, smt)) return false;
    }
    return true;
}

/// RDKit's `equivalentRootAlreadyDone`: whether a first vertex of a clique
/// pairs bonds of the same two classes as one tried before (`seen` holds
/// those).
fn equivalentRootAlreadyDone(gpa: Allocator, st: *const Starter, root_vtx: u32, seen: *std.AutoHashMapUnmanaged([2]i32, void)) Allocator.Error!bool {
    const p = st.product.?.pairs[root_vtx];
    const classes: [2]i32 = .{ st.equiv1[p[0]], st.equiv2[p[1]] };
    if (classes[0] == -1) return false;
    const gop = try seen.getOrPut(gpa, classes);
    return gop.found_existing;
}

// ---------------------------------------------------------------------
// Results (RascalResult.cpp)

/// A candidate MCES with the quantities `resultCompare` orders by.
const Candidate = struct {
    bonds: std.ArrayList(Pair) = .empty,
    atoms: std.ArrayList(Pair) = .empty,
    timed_out: bool = false,
    smarts: []const u8 = "",
    num_frags: u32 = 0,
    largest_frag: u32 = 0,
    ring_score: u32 = 0,
    atom_score: u32 = 0,
    max_delta: u32 = 0,
};

const Frags = struct {
    /// Fragment of each atom of molecule 1, or none.
    of_atom: []i32,
    count: u32,
    atom_count: []u32,
    bond_count: []u32,
};

/// Components of molecule `which` (0 or 1: the first or second member of
/// the pairs) over the matched bonds and atoms, numbered in order of their
/// first atom.
fn fragments(arena: Allocator, side: *const Side, cand: *const Candidate, which: u1) Allocator.Error!Frags {
    const n = side.n_atoms;
    const parent = try arena.alloc(u32, n);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    const in_set = try arena.alloc(bool, n);
    @memset(in_set, false);
    for (cand.atoms.items) |am| in_set[am[which]] = true;
    for (cand.bonds.items) |bm| {
        const b = side.mol.bonds.items[bm[which]];
        if (!in_set[b.begin] or !in_set[b.end]) continue;
        const ra = Search.find(parent, b.begin);
        const rb = Search.find(parent, b.end);
        if (ra != rb) parent[ra] = rb;
    }
    const of_atom = try arena.alloc(i32, n);
    @memset(of_atom, -1);
    const root_id = try arena.alloc(i32, n);
    @memset(root_id, -1);
    var count: u32 = 0;
    for (0..n) |i| {
        if (!in_set[i]) continue;
        const r = Search.find(parent, @intCast(i));
        if (root_id[r] < 0) {
            root_id[r] = @intCast(count);
            count += 1;
        }
        of_atom[i] = root_id[r];
    }
    const ac = try arena.alloc(u32, count);
    const bc = try arena.alloc(u32, count);
    @memset(ac, 0);
    @memset(bc, 0);
    for (of_atom) |f| if (f >= 0) {
        ac[@intCast(f)] += 1;
    };
    for (cand.bonds.items) |bm| {
        const b = side.mol.bonds.items[bm[which]];
        if (of_atom[b.begin] >= 0 and of_atom[b.end] >= 0) bc[@intCast(of_atom[b.begin])] += 1;
    }
    return .{ .of_atom = of_atom, .count = count, .atom_count = ac, .bond_count = bc };
}

fn commonAtom(a: mol_mod.Bond, b: mol_mod.Bond) i64 {
    if (a.begin == b.begin) return a.begin;
    if (a.end == b.begin) return a.end;
    if (a.begin == b.end) return a.begin;
    if (a.end == b.end) return a.end;
    return -1;
}

/// RascalResult::matchCliqueAtoms; `adj1` is the line graph of the first
/// molecule.
fn matchCliqueAtoms(arena: Allocator, cand: *Candidate, m1: *const Mol, m2: *const Mol, adj1: []const u8) Allocator.Error!void {
    if (cand.bonds.items.len == 0) return;
    const nb1 = m1.numBonds();
    const matches = try arena.alloc(i64, m1.numAtoms());
    @memset(matches, -1);
    for (cand.bonds.items) |bm| {
        const b = m1.bonds.items[bm[0]];
        matches[b.begin] = -2;
        matches[b.end] = -2;
    }
    const bm_items = cand.bonds.items;
    for (0..bm_items.len - 1) |i| {
        const p1 = bm_items[i];
        const b11 = m1.bonds.items[p1[0]];
        const b21 = m2.bonds.items[p1[1]];
        for (i + 1..bm_items.len) |j| {
            const p2 = bm_items[j];
            if (adj1[@as(usize, p1[0]) * nb1 + p2[0]] == 0) continue;
            const b12 = m1.bonds.items[p2[0]];
            const b22 = m2.bonds.items[p2[1]];
            const a1 = commonAtom(b11, b12);
            const a2 = commonAtom(b21, b22);
            if (a1 != -1) {
                matches[@intCast(a1)] = a2;
                const o1: u32 = b11.other(@intCast(a1));
                const o2: i64 = if (a2 < 0) -1 else b21.other(@intCast(a2));
                matches[o1] = o2;
                const o1b: u32 = b12.other(@intCast(a1));
                const o2b: i64 = if (a2 < 0) -1 else b22.other(@intCast(a2));
                matches[o1b] = o2b;
            }
        }
    }
    var any_undecided = false;
    for (matches) |m| if (m == -2) {
        any_undecided = true;
    };
    if (any_undecided) {
        for (bm_items) |p1| {
            const b1 = m1.bonds.items[p1[0]];
            if (matches[b1.begin] != -2 or matches[b1.end] != -2) continue;
            const b2 = m2.bonds.items[p1[1]];
            const z_b = m1.atoms.items[b1.begin].atomic_num;
            const z_e = m1.atoms.items[b1.end].atomic_num;
            var straight = true;
            if (z_b != z_e) {
                straight = z_b == m2.atoms.items[b2.begin].atomic_num;
            } else {
                const h_b = m1.atoms.items[b1.begin].totalHs();
                const h_e = m1.atoms.items[b1.end].totalHs();
                if (h_b != h_e) straight = h_b > h_e;
            }
            if (straight) {
                matches[b1.begin] = b2.begin;
                matches[b1.end] = b2.end;
            } else {
                matches[b1.begin] = b2.end;
                matches[b1.end] = b2.begin;
            }
        }
    }
    for (matches, 0..) |m, i| {
        if (m >= 0) try cand.atoms.append(arena, .{ @intCast(i), @intCast(m) });
    }
}

/// RascalResult::applyMaxFragSep. As in RDKit, fragment k of molecule 1 is
/// paired with fragment k of molecule 2 (each numbered by its lowest atom),
/// which are not always the same part of the MCES.
fn applyMaxFragSep(arena: Allocator, cand: *Candidate, s1: *Side, s2: *Side, max_sep: i32) Allocator.Error!void {
    const f1 = try fragments(arena, s1, cand, 0);
    if (f1.count < 2) return;
    const f2 = try fragments(arena, s2, cand, 1);
    const partner = try arena.alloc(i32, f1.count);
    for (partner, 0..) |*p, k| p.* = if (k < f2.count) @intCast(k) else -1;
    const d1 = try s1.distances(arena);
    const d2 = try s2.distances(arena);
    const alive = try arena.alloc(bool, f1.count);
    @memset(alive, true);
    const fragDist = struct {
        fn run(of_atom: []const i32, d: []const u16, n: u32, fa: i32, fb: i32) i32 {
            var min: i32 = std.math.maxInt(i32);
            for (of_atom, 0..) |x, i| {
                if (x != fa) continue;
                for (of_atom, 0..) |y, j| {
                    if (y != fb) continue;
                    min = @min(min, @as(i32, d[i * n + j]));
                }
            }
            return min;
        }
    }.run;
    var deleted = false;
    for (0..f1.count - 1) |i| for (i + 1..f1.count) |j| {
        if (!alive[i] or !alive[j]) continue;
        if (partner[i] < 0 or partner[j] < 0) continue;
        const dist1 = fragDist(f1.of_atom, d1, s1.n_atoms, @intCast(i), @intCast(j));
        const dist2 = fragDist(f2.of_atom, d2, s2.n_atoms, partner[i], partner[j]);
        if (dist1 > max_sep or dist2 > max_sep) {
            deleted = true;
            if (f1.atom_count[i] < f1.atom_count[j]) alive[i] = false else alive[j] = false;
        }
    };
    if (!deleted) return;
    var w: usize = 0;
    for (cand.bonds.items) |bm| {
        const b = s1.mol.bonds.items[bm[0]];
        const f = f1.of_atom[b.begin];
        if (f >= 0 and alive[@intCast(f)]) {
            cand.bonds.items[w] = bm;
            w += 1;
        }
    }
    cand.bonds.shrinkRetainingCapacity(w);
    w = 0;
    for (cand.atoms.items) |am| {
        const f = f1.of_atom[am[0]];
        if (f >= 0 and alive[@intCast(f)]) {
            cand.atoms.items[w] = am;
            w += 1;
        }
    }
    cand.atoms.shrinkRetainingCapacity(w);
}

/// RascalResult::largestFragOnly: keep the fragment with the most atoms
/// (then bonds) of molecule 1.
fn largestFragOnly(arena: Allocator, cand: *Candidate, s1: *Side) Allocator.Error!void {
    const f = try fragments(arena, s1, cand, 0);
    if (f.count < 1) return;
    var best: u32 = 0;
    for (1..f.count) |k| {
        if (f.atom_count[k] > f.atom_count[best] or
            (f.atom_count[k] == f.atom_count[best] and f.bond_count[k] > f.bond_count[best])) best = @intCast(k);
    }
    var w: usize = 0;
    for (cand.atoms.items) |am| {
        if (f.of_atom[am[0]] == best) {
            cand.atoms.items[w] = am;
            w += 1;
        }
    }
    cand.atoms.shrinkRetainingCapacity(w);
    w = 0;
    for (cand.bonds.items) |bm| {
        const b = s1.mol.bonds.items[bm[0]];
        if (f.of_atom[b.begin] == best and f.of_atom[b.end] == best) {
            cand.bonds.items[w] = bm;
            w += 1;
        }
    }
    cand.bonds.shrinkRetainingCapacity(w);
}

fn fillScores(arena: Allocator, cand: *Candidate, s1: *Side, s2: *Side) Allocator.Error!void {
    const f = try fragments(arena, s1, cand, 0);
    cand.num_frags = f.count;
    var largest: u32 = 0;
    for (f.atom_count) |c| largest = @max(largest, c);
    cand.largest_frag = largest;
    var ring: u32 = 0;
    for (cand.bonds.items) |bm| {
        if (s1.info.bond_in_ring[bm[0]] != s2.info.bond_in_ring[bm[1]]) ring += 1;
    }
    cand.ring_score = ring;
    var hs: u32 = 0;
    for (cand.atoms.items) |am| {
        const h1: i32 = s1.mol.atoms.items[am[0]].totalHs();
        const h2: i32 = s2.mol.atoms.items[am[1]].totalHs();
        hs += @abs(h1 - h2);
    }
    cand.atom_score = hs;
    var md: u32 = 0;
    if (cand.atoms.items.len > 1) {
        const d1 = try s1.distances(arena);
        const d2 = try s2.distances(arena);
        const at = cand.atoms.items;
        for (0..at.len - 1) |i| for (i + 1..at.len) |j| {
            const x: i32 = d1[@as(usize, at[i][0]) * s1.n_atoms + at[j][0]];
            const y: i32 = d2[@as(usize, at[i][1]) * s2.n_atoms + at[j][1]];
            md = @max(md, @abs(x - y));
        };
    }
    cand.max_delta = md;
}

fn pairsOrder(x: []const Pair, y: []const Pair) std.math.Order {
    for (x[0..@min(x.len, y.len)], y[0..@min(x.len, y.len)]) |p, q| {
        if (p[0] != q[0]) return std.math.order(p[0], q[0]);
        if (p[1] != q[1]) return std.math.order(p[1], q[1]);
    }
    return std.math.order(x.len, y.len);
}

fn candidateBefore(_: void, a: *const Candidate, b: *const Candidate) bool {
    if (a.bonds.items.len != b.bonds.items.len) return a.bonds.items.len > b.bonds.items.len;
    if (a.num_frags != b.num_frags) return a.num_frags < b.num_frags;
    if (a.largest_frag != b.largest_frag) return a.largest_frag > b.largest_frag;
    if (a.ring_score != b.ring_score) return a.ring_score < b.ring_score;
    if (a.atom_score != b.atom_score) return a.atom_score < b.atom_score;
    if (a.max_delta != b.max_delta) return a.max_delta < b.max_delta;
    return std.mem.lessThan(u8, a.smarts, b.smarts);
}

// ---------------------------------------------------------------------
// SMARTS

/// `#z`, or the recursive SMARTS of the equivalence class `z` stands for.
fn elementTerm(w: *std.ArrayList(u8), arena: Allocator, z: u8, eq: ?*const EquivalentAtoms) Allocator.Error!void {
    if (eq) |e| if (e.classOf(z)) |smt| {
        try w.print(arena, "$({s})", .{smt});
        return;
    };
    try w.print(arena, "#{d}", .{z});
}

fn bondSymbol(order: BondOrder, ignore_orders: bool) []const u8 {
    if (ignore_orders) return "~";
    return switch (order) {
        .single => "-",
        .double => "=",
        .triple => "#",
        .aromatic => ":",
        .quadruple => "$",
        else => "~",
    };
}

/// The SMARTS of the MCES: one atom primitive per matched atom and one bond
/// primitive per matched bond, written from molecule 1's numbering.
fn writeSmarts(arena: Allocator, cand: *const Candidate, s1: *Side, s2: *Side, options: Options) Allocator.Error![]const u8 {
    const m1 = s1.mol;
    const n = m1.numAtoms();
    const partner = try arena.alloc(i64, n);
    @memset(partner, -1);
    for (cand.atoms.items) |am| partner[am[0]] = am[1];
    const bond_partner = try arena.alloc(i64, m1.numBonds());
    @memset(bond_partner, -1);
    for (cand.bonds.items) |bm| {
        const b = m1.bonds.items[bm[0]];
        if (partner[b.begin] >= 0 and partner[b.end] >= 0) bond_partner[bm[0]] = bm[1];
    }
    var out: std.ArrayList(u8) = .empty;
    const visited = try arena.alloc(bool, n);
    @memset(visited, false);
    // Ring closure numbering: first find the DFS tree, then write.
    const Ctx = struct {
        arena: Allocator,
        s1: *Side,
        s2: *Side,
        options: Options,
        partner: []const i64,
        bond_partner: []const i64,
        visited: []bool,
        out: *std.ArrayList(u8),
        order_pos: []i32,
        closures: std.AutoHashMapUnmanaged(u32, u32) = .empty,
        next_closure: u32 = 1,
        tree_bond: []bool,
        counter: i32 = 0,

        fn atomText(self: *@This(), a: u32) Allocator.Error!void {
            const w = self.out;
            const a1 = self.s1.mol.atoms.items[a];
            const a2 = self.s2.mol.atoms.items[@intCast(self.partner[a])];
            try w.append(self.arena, '[');
            const eq = self.options.equivalent_atoms;
            try elementTerm(w, self.arena, a1.atomic_num, eq);
            if (a1.atomic_num != a2.atomic_num) {
                try w.append(self.arena, ',');
                try elementTerm(w, self.arena, a2.atomic_num, eq);
            }
            // RDKit's `cleanSmarts` replaces the atom of an equivalence
            // class, aromaticity test included, by the class's pattern.
            const class = if (eq) |e| e.classOf(a1.atomic_num) != null else false;
            const both_arom = !class and a1.is_aromatic and a2.is_aromatic;
            const both_aliph = !class and !a1.is_aromatic and !a2.is_aromatic;
            const multi = a1.atomic_num != a2.atomic_num;
            const sep: []const u8 = if (multi) ";" else "&";
            if (both_arom) {
                try w.print(self.arena, "{s}a", .{sep});
            } else if (both_aliph) {
                try w.print(self.arena, "{s}A", .{sep});
            }
            if (self.options.ring_matches_ring_only and both_aliph and
                self.s1.info.atom_ring_count[a] > 0 and self.s2.info.atom_ring_count[@intCast(self.partner[a])] > 0)
            {
                try w.print(self.arena, "{s}R", .{sep});
            }
            if (self.options.exact_connections_match) {
                try w.print(self.arena, "{s}D{d}", .{ sep, self.s1.mol.degree(a) });
            }
            try w.append(self.arena, ']');
        }

        fn bondText(self: *@This(), b: u32) Allocator.Error!void {
            const w = self.out;
            const b1 = self.s1.mol.bonds.items[b];
            const b2 = self.s2.mol.bonds.items[@intCast(self.bond_partner[b])];
            const ign = self.options.ignore_bond_orders;
            try w.appendSlice(self.arena, bondSymbol(b1.order, ign));
            if (!ign and b1.order != b2.order) {
                try w.append(self.arena, ',');
                try w.appendSlice(self.arena, bondSymbol(b2.order, ign));
            }
            if (self.options.ring_matches_ring_only and !self.s1.bondIsAromatic(b) and !self.s2.bondIsAromatic(@intCast(self.bond_partner[b])) and
                self.s1.info.bond_in_ring[b] and self.s2.info.bond_in_ring[@intCast(self.bond_partner[b])])
            {
                try w.appendSlice(self.arena, ";@");
            }
        }

        fn closureText(self: *@This(), id: u32) Allocator.Error!void {
            if (id < 10) {
                try self.out.print(self.arena, "{d}", .{id});
            } else if (id < 100) {
                try self.out.print(self.arena, "%{d}", .{id});
            } else {
                try self.out.print(self.arena, "%({d})", .{id});
            }
        }

        /// First pass: depth-first tree, marking the bonds that close rings.
        fn tree(self: *@This(), a: u32, via: ?u32) void {
            self.visited[a] = true;
            const mol = self.s1.mol;
            for (mol.bondsOf(a)) |bi| {
                if (self.bond_partner[bi] < 0) continue;
                if (via != null and via.? == bi) continue;
                const o = mol.neighbor(a, bi);
                if (!self.visited[o]) {
                    self.tree_bond[bi] = true;
                    self.tree(o, bi);
                }
            }
        }

        fn write(self: *@This(), a: u32, via: ?u32, pending: *std.AutoHashMapUnmanaged(u32, u32)) Allocator.Error!void {
            self.visited[a] = true;
            try self.atomText(a);
            const mol = self.s1.mol;
            // Ring closures at this atom.
            for (mol.bondsOf(a)) |bi| {
                if (self.bond_partner[bi] < 0 or self.tree_bond[bi]) continue;
                if (via != null and via.? == bi) continue;
                if (pending.get(bi)) |id| {
                    // Closing.
                    _ = pending.remove(bi);
                    try self.bondText(bi);
                    try self.closureText(id);
                } else {
                    const id = self.next_closure;
                    self.next_closure += 1;
                    try pending.put(self.arena, bi, id);
                    try self.bondText(bi);
                    try self.closureText(id);
                }
            }
            var kids: std.ArrayList(u32) = .empty;
            for (mol.bondsOf(a)) |bi| {
                if (self.bond_partner[bi] < 0 or !self.tree_bond[bi]) continue;
                if (via != null and via.? == bi) continue;
                const o = mol.neighbor(a, bi);
                if (self.visited[o]) continue;
                try kids.append(self.arena, bi);
            }
            // A bond can be reached from both ends of the tree walk only
            // through its tree parent, so every listed child is new.
            for (kids.items, 0..) |bi, k| {
                const o = mol.neighbor(a, bi);
                if (self.visited[o]) continue;
                const last = k + 1 == kids.items.len;
                if (!last) try self.out.append(self.arena, '(');
                try self.bondText(bi);
                try self.write(o, bi, pending);
                if (!last) try self.out.append(self.arena, ')');
            }
        }
    };
    var ctx: Ctx = .{
        .arena = arena,
        .s1 = s1,
        .s2 = s2,
        .options = options,
        .partner = partner,
        .bond_partner = bond_partner,
        .visited = visited,
        .out = &out,
        .order_pos = &.{},
        .tree_bond = try arena.alloc(bool, m1.numBonds()),
    };
    @memset(ctx.tree_bond, false);
    // Pass 1: tree.
    for (0..n) |i| {
        if (partner[i] >= 0 and !visited[i]) ctx.tree(@intCast(i), null);
    }
    @memset(visited, false);
    var pending: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    var first = true;
    for (0..n) |i| {
        if (partner[i] < 0 or visited[i]) continue;
        if (!first) try out.append(arena, '.');
        first = false;
        try ctx.write(@intCast(i), null, &pending);
    }
    return out.items;
}

// ---------------------------------------------------------------------
// Driver

fn johnson(n_bonds: usize, n_atoms: usize, s1: *const Side, s2: *const Side) f64 {
    const m: u64 = n_bonds + n_atoms;
    return @as(f64, @floatFromInt(m * m)) / screenDenominator(s1, s2);
}

/// The MCES of two molecules, by `Options`: the best one, or with
/// `all_best_mcess` every one of the maximum size. An empty list when the
/// molecules are below the similarity threshold or share nothing, unless
/// `return_empty_mces`. `mol1` and `mol2` are only changed through their
/// ring caches.
pub fn findMces(gpa: Allocator, mol1: *Mol, mol2: *Mol, options: Options) Allocator.Error!Results {
    var results: Results = .{ .arena = .init(gpa) };
    errdefer results.arena.deinit();
    const arena = results.arena.allocator();
    var scratch_arena: std.heap.ArenaAllocator = .init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    var ren: [2]?Renumbered = .{ null, null };
    defer for (&ren) |*r| if (r.*) |*rr| rr.deinit(gpa);
    var m1 = mol1;
    var m2 = mol2;
    if (options.canonical_order) {
        ren[0] = try renumber(gpa, mol1);
        ren[1] = try renumber(gpa, mol2);
        m1 = &ren[0].?.mol;
        m2 = &ren[1].?.mol;
    }
    var eq: [2]?Mol = .{ null, null };
    defer for (&eq) |*e| if (e.*) |*m| m.deinit();
    if (options.equivalent_atoms) |ea| {
        eq[0] = try ea.apply(gpa, m1);
        eq[1] = try ea.apply(gpa, m2);
        m1 = &eq[0].?;
        m2 = &eq[1].?;
    }

    var a = try Side.init(m1);
    var b = try Side.init(m2);
    const swapped = a.n_atoms > b.n_atoms;
    const small: *Side = if (swapped) &b else &a;
    const large: *Side = if (swapped) &a else &b;

    var st = try makeStarter(gpa, scratch, small, large, swapped, options);
    results.tier1_sim = st.tier1;
    results.tier2_sim = st.tier2;
    if (st.product == null) {
        if (options.return_empty_mces) {
            const items = try arena.alloc(Result, 1);
            items[0] = .{ .tier1_sim = st.tier1, .tier2_sim = st.tier2 };
            results.items = items;
        }
        return results;
    }

    var search: Search = .{
        .gpa = gpa,
        .arena = scratch,
        .options = options,
        .starter = &st,
        .all_best = options.all_best_mcess or options.single_largest_frag,
    };
    var cliques: Cliques = .{};
    defer cliques.deinit(gpa);
    try search.explore(&cliques);

    // Candidates, in the orientation of the arguments.
    var cands: std.ArrayList(Candidate) = .empty;
    const adj_first = if (swapped) st.adj2 else st.adj1;
    for (cliques.list.items) |clique| {
        var cand: Candidate = .{ .timed_out = search.timed_out };
        for (clique.items) |v| {
            const p = st.product.?.pairs[v];
            try cand.bonds.append(scratch, if (swapped) .{ p[1], p[0] } else p);
        }
        std.mem.sort(Pair, cand.bonds.items, {}, struct {
            fn less(_: void, x: Pair, y: Pair) bool {
                return if (x[0] != y[0]) x[0] < y[0] else x[1] < y[1];
            }
        }.less);
        try matchCliqueAtoms(scratch, &cand, a.mol, b.mol, adj_first);
        if (options.max_frag_separation != -1) try applyMaxFragSep(scratch, &cand, &a, &b, options.max_frag_separation);
        if (options.single_largest_frag) try largestFragOnly(scratch, &cand, &a);
        try fillScores(scratch, &cand, &a, &b);
        cand.smarts = try writeSmarts(scratch, &cand, &a, &b, options);
        try cands.append(scratch, cand);
    }

    if (options.single_largest_frag) {
        std.mem.sort(Candidate, cands.items, {}, struct {
            fn less(_: void, x: Candidate, y: Candidate) bool {
                if (x.atoms.items.len != y.atoms.items.len) return x.atoms.items.len > y.atoms.items.len;
                if (x.bonds.items.len != y.bonds.items.len) return x.bonds.items.len > y.bonds.items.len;
                const c = pairsOrder(x.atoms.items, y.atoms.items);
                if (c != .eq) return c == .lt;
                return pairsOrder(x.bonds.items, y.bonds.items) == .lt;
            }
        }.less);
        // Duplicates, and results smaller than the best.
        var w: usize = 0;
        for (cands.items, 0..) |c, i| {
            if (i > 0) {
                const prev = cands.items[w - 1];
                if (pairsOrder(prev.atoms.items, c.atoms.items) == .eq and pairsOrder(prev.bonds.items, c.bonds.items) == .eq) continue;
                if (c.atoms.items.len < cands.items[0].atoms.items.len or c.bonds.items.len < cands.items[0].bonds.items.len) continue;
            }
            cands.items[w] = c;
            w += 1;
        }
        cands.shrinkRetainingCapacity(w);
        if (!options.all_best_mcess and cands.items.len > 1) cands.shrinkRetainingCapacity(1);
    } else {
        const ptrs = try scratch.alloc(*const Candidate, cands.items.len);
        for (ptrs, cands.items) |*p, *c| p.* = c;
        std.mem.sort(*const Candidate, ptrs, {}, candidateBefore);
        const sorted = try scratch.alloc(Candidate, cands.items.len);
        for (sorted, ptrs) |*d, p| d.* = p.*;
        cands.items = sorted;
        if (!options.all_best_mcess and cands.items.len > 1) cands.shrinkRetainingCapacity(1);
    }

    if (cands.items.len == 0) {
        if (options.return_empty_mces) {
            const items = try arena.alloc(Result, 1);
            items[0] = .{ .tier1_sim = st.tier1, .tier2_sim = st.tier2 };
            results.items = items;
        }
        return results;
    }

    const items = try arena.alloc(Result, cands.items.len);
    for (items, cands.items) |*r, *c| {
        r.* = .{
            .bond_matches = try arena.dupe(Pair, c.bonds.items),
            .atom_matches = try arena.dupe(Pair, c.atoms.items),
            .smarts = try arena.dupe(u8, c.smarts),
            .similarity = johnson(c.bonds.items.len, c.atoms.items.len, &a, &b),
            .tier1_sim = st.tier1,
            .tier2_sim = st.tier2,
            .timed_out = c.timed_out,
            .num_frags = c.num_frags,
            .largest_frag_size = c.largest_frag,
            .ring_non_ring_bond_score = c.ring_score,
            .atom_match_score = c.atom_score,
            .max_delta_atom_atom_dist = c.max_delta,
        };
    }
    if (options.canonical_order) {
        try mapBack(items, arena, &ren[0].?, &ren[1].?);
    }
    results.items = items;
    return results;
}

/// RDKit's `johnsonSimilarity` of matches between `mol1` and `mol2`.
pub fn johnsonSimilarity(n_bonds: usize, n_atoms: usize, mol1: *const Mol, mol2: *const Mol) f64 {
    const m: f64 = @floatFromInt(n_bonds + n_atoms);
    const d1: f64 = @floatFromInt(mol1.numAtoms() + mol1.numBonds());
    const d2: f64 = @floatFromInt(mol2.numAtoms() + mol2.numBonds());
    return m * m / (d1 * d2);
}

/// `Bond::BondType` as a number, which RDKit's `getMcesMol` adds to a
/// hydrogen count.
fn rdkitBondType(order: BondOrder) u8 {
    return switch (order) {
        .zero => 21,
        .single => 1,
        .double => 2,
        .triple => 3,
        .quadruple => 4,
        .aromatic => 12,
        .dative => 17,
    };
}

/// RDKit's `RascalResult::getMcesMol`: the part of `mol1` (the first
/// molecule of the search) that `bond_matches` and `atom_matches` cover, as
/// a molecule of its own. The bonds are those of a Kekule form of `mol1`;
/// a bracket atom that loses a bond gets as many hydrogens as the bond's
/// order, the others get theirs from the valence model. (RDKit also adds
/// them to aromatic atoms other than carbon, but `KekulizeIfPossible` has
/// cleared the aromatic flags by then.) The result is sanitized again, which finds the
/// aromatic rings that are complete. Stereo marks are not kept (the
/// searches that use the result ignore them). Null when `mol1` cannot be
/// kekulized or the part cannot be sanitized, where RDKit raises.
pub fn mcesMol(allocator: Allocator, mol1: *const Mol, bond_matches: []const Pair, atom_matches: []const Pair) Allocator.Error!?Mol {
    var kekule = try mol1.clone(allocator);
    defer kekule.deinit();
    const info = try kekule.ringInfo();
    kekulize_mod.kekulize(allocator, &kekule, info) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const n = mol1.numAtoms();
    const keep_atom = try allocator.alloc(bool, n);
    defer allocator.free(keep_atom);
    @memset(keep_atom, false);
    for (atom_matches) |am| keep_atom[am[0]] = true;
    const keep_bond = try allocator.alloc(bool, mol1.numBonds());
    defer allocator.free(keep_bond);
    @memset(keep_bond, false);
    for (bond_matches) |bm| keep_bond[bm[0]] = true;

    const atoms = try allocator.dupe(mol_mod.Atom, mol1.atoms.items);
    defer allocator.free(atoms);
    for (kekule.bonds.items, 0..) |b, bi| {
        if (keep_bond[bi]) continue;
        for ([2]u32{ b.begin, b.end }) |x| {
            const a = &atoms[x];
            if (a.no_implicit) {
                a.explicit_hs +|= rdkitBondType(b.order);
            }
        }
    }
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(u32, n);
    defer allocator.free(map);
    for (atoms, 0..) |src, i| {
        if (!keep_atom[i]) continue;
        var copy = src;
        copy.is_aromatic = false;
        copy.chiral_tag = .none;
        copy.nontet = .none;
        copy.explicit_valence = -1;
        copy.implicit_hs = -1;
        map[i] = try out.addAtom(copy);
    }
    for (kekule.bonds.items, 0..) |b, bi| {
        if (!keep_bond[bi] or !keep_atom[b.begin] or !keep_atom[b.end]) continue;
        _ = try out.addBond(map[b.begin], map[b.end], b.order);
    }
    sanitize_mod.sanitize(allocator, &out, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            out.deinit();
            return null;
        },
    };
    return out;
}

/// A molecule with atoms and bonds in canonical order, and the maps back
/// to the original numbering.
const Renumbered = struct {
    mol: Mol,
    atom_old: []u32,
    bond_old: []u32,

    fn deinit(self: *Renumbered, gpa: Allocator) void {
        self.mol.deinit();
        gpa.free(self.atom_old);
        gpa.free(self.bond_old);
    }
};

fn renumber(gpa: Allocator, mol: *Mol) Allocator.Error!Renumbered {
    const info = try mol.ringInfo();
    const rank = try canon.rankAtoms(gpa, mol, info, .{ .stereo = false });
    defer gpa.free(rank);
    const n = mol.numAtoms();
    const atom_old = try gpa.alloc(u32, n);
    errdefer gpa.free(atom_old);
    for (rank, 0..) |r, old| atom_old[r] = @intCast(old);
    var out = Mol.init(gpa);
    errdefer out.deinit();
    for (atom_old) |old| _ = try out.addAtom(mol.atoms.items[old]);
    const nb = mol.numBonds();
    const bond_old = try gpa.alloc(u32, nb);
    errdefer gpa.free(bond_old);
    for (bond_old, 0..) |*b, i| b.* = @intCast(i);
    const Ctx = struct {
        mol: *const Mol,
        rank: []const u32,
        fn key(c: @This(), b: u32) [2]u32 {
            const bond = c.mol.bonds.items[b];
            const x = c.rank[bond.begin];
            const y = c.rank[bond.end];
            return .{ @min(x, y), @max(x, y) };
        }
        fn less(c: @This(), a: u32, b: u32) bool {
            const ka = c.key(a);
            const kb = c.key(b);
            return if (ka[0] != kb[0]) ka[0] < kb[0] else ka[1] < kb[1];
        }
    };
    std.mem.sort(u32, bond_old, Ctx{ .mol = mol, .rank = rank }, Ctx.less);
    for (bond_old) |old| {
        const b = mol.bonds.items[old];
        const bi = try out.addBond(rank[b.begin], rank[b.end], b.order);
        const nbond = &out.bonds.items[bi];
        nbond.is_aromatic = b.is_aromatic;
        // The ring SMILES write E/Z marks of large rings.
        if (b.stereo != .none) {
            nbond.stereo = b.stereo;
            nbond.stereo_atoms = .{ rank[b.stereo_atoms[0]], rank[b.stereo_atoms[1]] };
        }
    }
    return .{ .mol = out, .atom_old = atom_old, .bond_old = bond_old };
}

fn mapBack(items: []Result, arena: Allocator, r1: *const Renumbered, r2: *const Renumbered) Allocator.Error!void {
    const less = struct {
        fn f(_: void, x: Pair, y: Pair) bool {
            return if (x[0] != y[0]) x[0] < y[0] else x[1] < y[1];
        }
    }.f;
    for (items) |*item| {
        const bonds = try arena.dupe(Pair, item.bond_matches);
        for (bonds) |*p| p.* = .{ r1.bond_old[p[0]], r2.bond_old[p[1]] };
        std.mem.sort(Pair, bonds, {}, less);
        const atoms = try arena.dupe(Pair, item.atom_matches);
        for (atoms) |*p| p.* = .{ r1.atom_old[p[0]], r2.atom_old[p[1]] };
        std.mem.sort(Pair, atoms, {}, less);
        item.bond_matches = bonds;
        item.atom_matches = atoms;
    }
}

// ---------------------------------------------------------------------
// Tests

const testing = std.testing;
const root = @import("root.zig");

const Expected = struct { bonds: usize, atoms: usize, frags: u32 = 1 };

fn expectMces(a_smi: []const u8, b_smi: []const u8, options: Options, want: Expected) !void {
    var a = try root.parseSmiles(testing.allocator, a_smi, .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, b_smi, .{});
    defer b.deinit();
    var res = try findMces(testing.allocator, &a, &b, options);
    defer res.deinit();
    try testing.expectEqual(@as(usize, 1), res.items.len);
    const r = res.items[0];
    try testing.expectEqual(want.bonds, r.bond_matches.len);
    try testing.expectEqual(want.atoms, r.atom_matches.len);
    try testing.expectEqual(want.frags, r.num_frags);
    // The SMARTS matches both molecules.
    var q = try smarts_mod.parse(testing.allocator, r.smarts, null);
    defer q.deinit();
    try testing.expect(try substructure.hasMatch(testing.allocator, &a, &q, .{}));
    try testing.expect(try substructure.hasMatch(testing.allocator, &b, &q, .{}));
}

test "identical molecules" {
    try expectMces("c1ccccc1CCO", "c1ccccc1CCO", .{}, .{ .bonds = 9, .atoms = 9 });
}

test "a pair with a different substituent" {
    try expectMces("c1ccccc1CCO", "c1ccccc1CCN", .{}, .{ .bonds = 8, .atoms = 8 });
}

test "below the threshold" {
    var a = try root.parseSmiles(testing.allocator, "CCCCCCCC", .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, "c1ccccc1O", .{});
    defer b.deinit();
    var res = try findMces(testing.allocator, &a, &b, .{});
    defer res.deinit();
    try testing.expectEqual(@as(usize, 0), res.items.len);
    var res2 = try findMces(testing.allocator, &a, &b, .{ .return_empty_mces = true });
    defer res2.deinit();
    try testing.expectEqual(@as(usize, 1), res2.items.len);
    try testing.expectEqual(@as(usize, 0), res2.items[0].bond_matches.len);
}

test "assignment solver" {
    const cost = [_]i32{ 3, 1, 2, 2, 4, 6 };
    try testing.expectEqual(@as(i32, 9), try assignmentMax(testing.allocator, &cost, 2, 3));
    try testing.expectEqual(@as(i32, 9), try assignmentMax(testing.allocator, &[_]i32{ 3, 2, 1, 4, 2, 6 }, 3, 2));
}

fn mcesCount(a_smi: []const u8, b_smi: []const u8, options: Options) !struct { n: usize, bonds: usize, atoms: usize, frags: u32 } {
    var a = try root.parseSmiles(testing.allocator, a_smi, .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, b_smi, .{});
    defer b.deinit();
    var res = try findMces(testing.allocator, &a, &b, options);
    defer res.deinit();
    if (res.items.len == 0) return .{ .n = 0, .bonds = 0, .atoms = 0, .frags = 0 };
    const r = res.items[0];
    return .{ .n = res.items.len, .bonds = r.bond_matches.len, .atoms = r.atom_matches.len, .frags = r.num_frags };
}

// The expected values are those of RDKit 2026.09.2 (`rdRascalMCES.FindMCES`).
test "options against the answers of RDKit" {
    try expectMces("c1ccccc1CCCCc1ccncc1", "c1ccccc1COCc1ccncc1", .{ .similarity_threshold = 0.5 }, .{ .bonds = 14, .atoms = 14, .frags = 2 });
    try expectMces("CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O", .{}, .{ .bonds = 10, .atoms = 10 });
    try expectMces("CCCCc1ccccc1", "CCOc1ccccc1", .{ .similarity_threshold = 0.5, .ring_matches_ring_only = true }, .{ .bonds = 7, .atoms = 8, .frags = 2 });
    try expectMces("c1ccccc1CCCCc1ccncc1", "c1ccccc1COCc1ccncc1", .{ .similarity_threshold = 0.5, .single_largest_frag = true }, .{ .bonds = 7, .atoms = 7 });
    try expectMces("CCC(C)CC", "CCC(C)CC", .{ .exact_connections_match = true }, .{ .bonds = 5, .atoms = 6 });
    try expectMces("CCCCc1ccccc1O", "CCOc1ccccc1N", .{ .similarity_threshold = 0.5, .min_frag_size = 7 }, .{ .bonds = 7, .atoms = 7 });
    const all = try mcesCount("CCCCc1ccccc1O", "CCOc1ccccc1N", .{ .similarity_threshold = 0.5, .all_best_mcess = true });
    try testing.expectEqual(@as(usize, 6), all.n);
    try testing.expectEqual(@as(usize, 8), all.bonds);
}

test "canonical order does not depend on the input order" {
    const options: Options = .{ .similarity_threshold = 0.5, .canonical_order = true };
    const a = try mcesCount("c1ccccc1CCCCc1ccncc1", "c1ccccc1COCc1ccncc1", options);
    const b = try mcesCount("n1ccc(cc1)CCCCc1ccccc1", "C(OCc1ccccc1)c1ccncc1", options);
    try testing.expectEqual(a.bonds, b.bonds);
    try testing.expectEqual(a.atoms, b.atoms);
    try testing.expectEqual(a.frags, b.frags);
    try testing.expectEqual(@as(usize, 14), a.bonds);
}

test "an interrupted search says so" {
    var a = try root.parseSmiles(testing.allocator, "CCCCCCCCCCCCCCCCCC", .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, "CCCCCCCCCCCCCCCCCO", .{});
    defer b.deinit();
    var res = try findMces(testing.allocator, &a, &b, .{ .max_steps = 3 });
    defer res.deinit();
    try testing.expect(res.items.len == 1 and res.items[0].timed_out);
}

fn expectRingSmiles(smi: []const u8, want: []const []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var mol = try root.parseSmiles(arena, smi, .{});
    const info = try mol.ringInfo();
    try testing.expectEqual(want.len, info.atom_rings.len);
    for (want) |w| {
        const found = for (0..info.atom_rings.len) |r| {
            if (std.mem.eql(u8, w, try ringSmiles(arena, &mol, r))) break true;
        } else false;
        if (!found) {
            std.debug.print("{s}: no ring reads {s}\n", .{ smi, w });
            return error.TestExpectedEqual;
        }
    }
}

// The strings are RDKit 2026.09.2's (`extractRings` and the regex).
test "ring SMILES as RDKit writes them" {
    try expectRingSmiles("O=c1[nH]cc(F)c(=O)[nH]1", &.{"c1cncnc1"});
    try expectRingSmiles("O=c1[nH]ccc(=O)[nH]1", &.{"c1cncnc1"});
    try expectRingSmiles("Cc1cc(Cl)ccn1", &.{"c1ccncc1"});
    try expectRingSmiles("CN1CCCCC1", &.{"C1CCNCC1"});
    try expectRingSmiles("C[C@H]1CCCCN1", &.{"C1CCNCC1"});
    try expectRingSmiles("C1CC2CCC1C2.[Na+]", &.{ "C1CCCC1.[Na+]", "C1CCCC1.[Na+]" });
    try expectRingSmiles("[O-][n+]1ccccc1", &.{"c1cc[n+]cc1"});
    try expectRingSmiles("C[N+]1(C)CCCC1", &.{"C1CC[N+]C1"});
    try expectRingSmiles("C[Si]1(C)CCCC1", &.{"C1CC[Si]C1"});
    try expectRingSmiles("O=C1CC[C@@](C)(O)CC1", &.{"C1CCCCC1"});
    try expectRingSmiles("C1CC[S@@](=O)C1", &.{"C1CCSC1"});
    try expectRingSmiles("Cn1c(=O)c2ccccc2[nH]c1=O", &.{ "c1cncnc1", "c1ccccc1" });
    try expectRingSmiles("c1ccc2[nH]ccc2c1", &.{ "c1ccnc1", "c1ccccc1" });
    try expectRingSmiles("C1=C\\CCCCCCC/1", &.{"C1=C\\CCCCCCC/1"});
}

// RDKit 2026.09.2 with `equivalentAtoms` and a threshold of 0.3.
test "equivalent atoms" {
    const cases = [_]struct { []const u8, []const u8, []const u8, Expected }{
        .{ "c1ccccc1CCCl", "c1ccccc1CCBr", "[F,Cl,Br,I]", .{ .bonds = 9, .atoms = 9 } },
        .{ "Clc1ccc(Cl)cc1CC(=O)O", "Brc1ccc(F)cc1CC(=O)O", "[F,Cl,Br,I]", .{ .bonds = 12, .atoms = 12 } },
        .{ "c1ccncc1CCO", "c1ccccc1CCS", "[O,S] [c,n]", .{ .bonds = 9, .atoms = 9 } },
        .{ "c1ccncc1CCO", "c1ccccc1CCS", "[O,S]", .{ .bonds = 3, .atoms = 4 } },
        .{ "c1ccoc1CCO", "c1ccsc1CCO", "[o,s]", .{ .bonds = 8, .atoms = 8 } },
    };
    for (cases) |c| {
        var eq = try EquivalentAtoms.compile(testing.allocator, c[2], null);
        defer eq.deinit();
        try expectMces(c[0], c[1], .{ .similarity_threshold = 0.3, .equivalent_atoms = &eq }, c[3]);
    }
    try testing.expectError(error.TooManyClasses, EquivalentAtoms.compile(testing.allocator, "C N O F P S Cl Br I B", null));
    try testing.expectError(error.InvalidSmarts, EquivalentAtoms.compile(testing.allocator, "[F,Cl", null));
}

test "equivalent bond pruning finds MCESs of the same size" {
    const pairs = [_][2][]const u8{
        .{ "CC(C)(C)c1ccccc1", "CC(C)(C)c1ccccc1C" },
        .{ "c1ccccc1c1ccccc1", "c1ccccc1c1ccccc1C" },
        .{ "c1ccccc1CCCCc1ccncc1", "c1ccccc1COCc1ccncc1" },
        .{ "CC", "CCC" },
    };
    for (pairs) |p| {
        const plain = try mcesCount(p[0], p[1], .{ .similarity_threshold = 0.3 });
        const pruned = try mcesCount(p[0], p[1], .{ .similarity_threshold = 0.3, .do_equiv_bond_pruning = true });
        try testing.expectEqual(plain.bonds, pruned.bonds);
    }
}

test "the molecule of an MCES" {
    var a = try root.parseSmiles(testing.allocator, "Cn1ccc2ccccc21", .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, "c1ccc2[nH]ccc2c1", .{});
    defer b.deinit();
    var res = try findMces(testing.allocator, &a, &b, .{});
    defer res.deinit();
    const r = res.items[0];
    var m = (try mcesMol(testing.allocator, &a, r.bond_matches, r.atom_matches)).?;
    defer m.deinit();
    // The indole without its methyl: the nitrogen gets a hydrogen back.
    const smi = try root.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(smi);
    try testing.expectEqualStrings("c1cc2ccccc2[nH]1", smi);
}

test "SMARTS with more than 99 ring closures" {
    // A ladder of 104 four-membered rings, the atoms of varied elements so
    // that the modular product stays small.
    const elements = [_][]const u8{ "B", "C", "N", "Si", "P", "Ge", "As", "Sn", "Sb", "Al", "Ga", "In", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Sc", "Y", "La" };
    const n = 105;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    for (0..n) |i| {
        try text.print(testing.allocator, "[{s}]", .{elements[(i * 7) % elements.len]});
        if (i + 1 < n) try text.print(testing.allocator, "%({d})", .{i + 1});
    }
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        try text.print(testing.allocator, "[{s}]", .{elements[(i * 11 + 3) % elements.len]});
        if (i + 1 < n) try text.print(testing.allocator, "%({d})", .{i + 1});
    }
    try expectMces(text.items, text.items, .{ .max_bond_match_pairs = 100000 }, .{ .bonds = 3 * n - 2, .atoms = 2 * n });
}

test "a ring with and without a substituent reads the same" {
    // RDKit: 9 bonds (the pyridine ring and a carboxylic acid).
    try expectMces("c1cc(nc(c1)C(=O)O)C(=O)O", "c1ccc2c(c1)ccc(n2)C(=O)O", .{ .similarity_threshold = 0.5 }, .{ .bonds = 9, .atoms = 9 });
}
