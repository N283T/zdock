//! Maximum common substructure (MCS) of two or more molecules, the search
//! RDKit's `rdFMCS.FindMCS` does.
//!
//! The common substructure is a connected set of bonds (with the atoms they
//! join) that occurs in every molecule, or in a fraction of them given by
//! `Options.threshold`. It is not an induced subgraph: two atoms of the
//! substructure may be bonded in one molecule and not in another. By default
//! the largest one has the most bonds and, among those, the most atoms
//! (`Options.maximize_bonds`).
//!
//! Atoms and bonds are compared through equivalence classes (`AtomCompare`,
//! `BondCompare`): two atoms can correspond when their classes are equal,
//! and the same for bonds. With `ring_matches_ring_only` ring membership is
//! part of the class of atoms and bonds; with `complete_rings_only` it is
//! part of the class of bonds, and every bond of the substructure that is a
//! ring bond in the molecules must also lie on a ring of the substructure
//! itself, so no ring is left open.
//!
//! The search is a branch and bound in the style of McSplit (McCreesh,
//! Prosser and Trimble 2017), run on bonds instead of atoms. It grows one
//! bond correspondence between the two smallest molecules at a time,
//! starting from a bond pair and always extending from atoms already
//! mapped, so the substructure stays connected. The bonds not yet decided
//! are kept in classes ("domains") of bonds that are interchangeable as far
//! as the mapping so far can tell: same bond class, same atom classes at
//! the ends, same position relative to the mapped atoms. The size of a
//! domain on the two sides bounds how many of its bonds can still be
//! matched, which gives the bound. Every further molecule is checked as the
//! substructure grows (an embedding is kept per molecule and extended, with
//! a full search when extending fails); a branch whose substructure is
//! missing from too many molecules ends there.
//!
//! The answer does not depend on the atom order of the inputs or on their
//! order: molecules are renumbered by canonical rank before the search and
//! ordered by size and canonical SMILES, so equal inputs give equal
//! searches. The SMARTS is written from that numbering.
//!
//! The search can be bounded by a number of steps (`Options.max_steps`),
//! which makes a cut-short result reproducible, and abandoned from outside
//! through `Options.interrupt`. A cut-short result is the best found so far
//! and says so (`Result.canceled`).
//!
//! Differences from RDKit are described in `docs/rdkit-differences.md`
//! ("Maximum common substructure"). Chirality (`MatchChiralTag`), valences,
//! charges and ring fusion options are not available.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const canon = @import("canon.zig");
const query_mod = @import("query.zig");
const smarts_mod = @import("smarts.zig");
const smiles_writer = @import("smiles_writer.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondOrder = mol_mod.BondOrder;
const Query = query_mod.Query;

pub const Interrupt = substructure.Interrupt;

/// Which atoms may correspond (RDKit's `AtomCompare`).
pub const AtomCompare = enum {
    /// Same element.
    elements,
    /// Any atom.
    any,
    /// Same isotope label, whatever the element (0 for none).
    isotopes,
};

/// Which bonds may correspond (RDKit's `BondCompare`).
pub const BondCompare = enum {
    /// Same order, an aromatic bond counting as single.
    order,
    /// Same order, aromatic being an order of its own.
    order_exact,
    /// Any bond.
    any,
};

pub const Options = struct {
    atom_compare: AtomCompare = .elements,
    bond_compare: BondCompare = .order,
    /// Ring atoms correspond only to ring atoms and ring bonds only to ring
    /// bonds; chain atoms and bonds likewise.
    ring_matches_ring_only: bool = false,
    /// Ring bonds correspond only to ring bonds, and no ring of a molecule
    /// may be cut open: a bond that is a ring bond in the molecules must lie
    /// on a ring of the common substructure.
    complete_rings_only: bool = false,
    /// Largest means most bonds, then most atoms; false: most atoms, then
    /// most bonds.
    maximize_bonds: bool = true,
    /// Fraction of the molecules that must contain the substructure. At
    /// least two always must.
    threshold: f64 = 1.0,
    /// Stop after this many search steps and return the best substructure
    /// found so far, marked as `canceled`. A step is one node of the search
    /// tree or one step of an embedding search. Null: no limit.
    max_steps: ?u64 = null,
    /// Polled every few thousand steps; see `substructure.Interrupt`.
    interrupt: ?*Interrupt = null,
};

pub const Error = Allocator.Error || error{
    /// Fewer than two molecules.
    TooFewMolecules,
    /// A threshold above 1 or not a number.
    InvalidThreshold,
};

pub const Result = struct {
    allocator: Allocator,
    num_atoms: u32,
    num_bonds: u32,
    /// The substructure as SMARTS, empty when there is none. Atoms are
    /// written as atomic numbers (`[#6]`), with the elements of all
    /// molecules when atoms of any element may correspond (`[#6,#7]`), or as
    /// isotopes (`[13*]`); bonds with the orders found in the molecules
    /// (`-,:`). Ring options add `R`/`!R` to atoms that are not on a ring of
    /// the substructure and `@`/`!@` to bonds.
    smarts: []u8,
    /// `smarts` parsed, null when there is no substructure.
    query: ?Query,
    /// The search was cut short by `max_steps` or `interrupt`: the
    /// substructure is common but may not be the largest. Also set when
    /// the search for a molecule's mapping was cut short, so a null in
    /// `mappings` may then be a molecule that contains the substructure.
    canceled: bool,
    /// For each input molecule, in input order: the atom matching each atom
    /// of `query` (in SMARTS order), or null for a molecule that does not
    /// contain the substructure (possible with a threshold below 1).
    mappings: []?[]AtomIdx,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.smarts);
        if (self.query) |*q| q.deinit();
        for (self.mappings) |m| if (m) |slice| self.allocator.free(slice);
        self.allocator.free(self.mappings);
        self.* = undefined;
    }
};

/// Finds the maximum common substructure of two or more sanitized
/// molecules. The molecules are not changed apart from their cached ring
/// information.
pub fn findMcs(allocator: Allocator, mols: []const *Mol, options: Options) Error!Result {
    if (mols.len < 2) return error.TooFewMolecules;
    if (!(options.threshold <= 1.0)) return error.InvalidThreshold;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var labels: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    const graphs = try arena.alloc(Graph, mols.len);
    for (mols, graphs, 0..) |m, *g, i| g.* = try Graph.build(arena, m, i, options, &labels);
    std.mem.sort(Graph, graphs, {}, Graph.lessThan);

    const n = mols.len;
    const wanted: usize = @intFromFloat(@ceil(@as(f64, @floatFromInt(n)) * @max(options.threshold, 0.0)));
    const required = @min(n, @max(2, wanted));

    var search = try Search.init(arena, graphs, options, required, labels.count());
    try search.run();
    return search.result(allocator, n);
}

const none: u32 = std.math.maxInt(u32);

/// A molecule as the search sees it: atoms renumbered by canonical rank,
/// bonds sorted by their (renumbered) atoms, classes as small integers.
const Graph = struct {
    /// Position of the molecule in the caller's list.
    input: usize,
    n_atoms: u32,
    n_bonds: u32,
    /// Atom class, numbered densely across all molecules.
    atom_label: []u32,
    atom_in_ring: []bool,
    atomic_num: []u8,
    isotope: []u16,
    /// Bond ends, the lower numbered first.
    begin: []u32,
    end: []u32,
    /// The molecule's own first atom of each bond: the donor of a dative
    /// bond.
    donor: []u32,
    order: []BondOrder,
    bond_label: []u32,
    /// A dative bond whose direction must agree.
    directed: []bool,
    bond_in_ring: []bool,
    /// For a bond in exactly one ring: that ring. `none` otherwise.
    group: []u32,
    n_groups: u32,
    /// RDKit's seed weight: ring bond plus ring atoms at its ends.
    weight: []u8,
    adj_start: []u32,
    adj_atom: []u32,
    adj_bond: []u32,
    /// Atom index in the caller's molecule.
    orig_atom: []AtomIdx,
    /// Canonical SMILES, the last tie-breaker of the molecule order.
    smiles: []const u8,

    fn build(arena: Allocator, mol: *Mol, input: usize, options: Options, labels: *std.AutoHashMapUnmanaged(u32, u32)) Allocator.Error!Graph {
        const info = try mol.ringInfo();
        const n = mol.numAtoms();
        const nb = mol.numBonds();
        const rank = try canon.rankAtoms(arena, mol, info, .{ .stereo = false });
        const ring_atoms = options.ring_matches_ring_only;
        const ring_bonds = options.ring_matches_ring_only or options.complete_rings_only;

        var g: Graph = .{
            .input = input,
            .n_atoms = n,
            .n_bonds = nb,
            .atom_label = try arena.alloc(u32, n),
            .atom_in_ring = try arena.alloc(bool, n),
            .atomic_num = try arena.alloc(u8, n),
            .isotope = try arena.alloc(u16, n),
            .begin = try arena.alloc(u32, nb),
            .end = try arena.alloc(u32, nb),
            .donor = try arena.alloc(u32, nb),
            .order = try arena.alloc(BondOrder, nb),
            .bond_label = try arena.alloc(u32, nb),
            .directed = try arena.alloc(bool, nb),
            .bond_in_ring = try arena.alloc(bool, nb),
            .group = try arena.alloc(u32, nb),
            .n_groups = @intCast(info.atom_rings.len),
            .weight = try arena.alloc(u8, nb),
            .adj_start = try arena.alloc(u32, n + 1),
            .adj_atom = try arena.alloc(u32, 2 * nb),
            .adj_bond = try arena.alloc(u32, 2 * nb),
            .orig_atom = try arena.alloc(AtomIdx, n),
            .smiles = try smiles_writer.write(arena, mol, .{}),
        };

        for (mol.atoms.items, 0..) |a, old| {
            const i = rank[old];
            g.orig_atom[i] = @intCast(old);
            g.atomic_num[i] = a.atomic_num;
            g.isotope[i] = a.isotope;
            g.atom_in_ring[i] = info.atom_ring_count[old] > 0;
            var raw: u32 = switch (options.atom_compare) {
                .elements => a.atomic_num,
                .isotopes => a.isotope,
                .any => 0,
            };
            if (ring_atoms) raw = raw * 2 + @intFromBool(g.atom_in_ring[i]);
            const gop = try labels.getOrPut(arena, raw);
            if (!gop.found_existing) gop.value_ptr.* = labels.count() - 1;
            g.atom_label[i] = gop.value_ptr.*;
        }

        // Bonds in the order of their renumbered atoms.
        const order = try arena.alloc(u32, nb);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        const Ctx = struct {
            mol: *const Mol,
            rank: []const u32,
            fn key(self: @This(), b: u32) [2]u32 {
                const bond = self.mol.bonds.items[b];
                const x = self.rank[bond.begin];
                const y = self.rank[bond.end];
                return .{ @min(x, y), @max(x, y) };
            }
            fn lessThan(self: @This(), a: u32, b: u32) bool {
                const ka = self.key(a);
                const kb = self.key(b);
                return ka[0] < kb[0] or (ka[0] == kb[0] and ka[1] < kb[1]);
            }
        };
        std.mem.sort(u32, order, Ctx{ .mol = mol, .rank = rank }, Ctx.lessThan);
        const new_index = try arena.alloc(u32, nb);
        for (order, 0..) |old, i| new_index[old] = @intCast(i);

        @memset(g.group, none);
        for (order, 0..) |old, i| {
            const bond = mol.bonds.items[old];
            // Ends in canonical order: the direction a bond happens to be
            // written in must not steer the search.
            g.begin[i] = @min(rank[bond.begin], rank[bond.end]);
            g.end[i] = @max(rank[bond.begin], rank[bond.end]);
            g.donor[i] = rank[bond.begin];
            g.order[i] = bond.order;
            g.bond_in_ring[i] = info.bond_in_ring[old];
            var raw: u32 = switch (options.bond_compare) {
                .any => 0,
                .order_exact => @backingInt(bond.order),
                .order => @backingInt(if (bond.order == .aromatic) BondOrder.single else bond.order),
            };
            if (ring_bonds) raw = raw * 2 + @intFromBool(g.bond_in_ring[i]);
            g.bond_label[i] = raw;
            g.directed[i] = bond.order == .dative and options.bond_compare != .any;
            g.weight[i] = @as(u8, @intFromBool(g.bond_in_ring[i])) +
                @intFromBool(info.atom_ring_count[bond.begin] > 0) +
                @intFromBool(info.atom_ring_count[bond.end] > 0);
        }
        // A bond in exactly one ring can only lie on a cycle that contains
        // every other bond of that ring that is in no further ring. With a
        // truncated ring set the counts are not complete, so no groups.
        if (!info.truncated) {
            for (info.bond_rings, 0..) |ring, r| {
                for (ring) |old| {
                    if (info.bond_ring_count[old] == 1) g.group[new_index[old]] = @intCast(r);
                }
            }
        }

        // Adjacency, neighbours in increasing order.
        @memset(g.adj_start, 0);
        for (0..nb) |b| {
            g.adj_start[g.begin[b] + 1] += 1;
            g.adj_start[g.end[b] + 1] += 1;
        }
        for (0..n) |i| g.adj_start[i + 1] += g.adj_start[i];
        const fill = try arena.dupe(u32, g.adj_start[0..n]);
        for (0..nb) |b| {
            for ([2]u32{ g.begin[b], g.end[b] }) |a| {
                g.adj_atom[fill[a]] = g.other(@intCast(b), a);
                g.adj_bond[fill[a]] = @intCast(b);
                fill[a] += 1;
            }
        }
        for (0..n) |a| {
            const lo = g.adj_start[a];
            const hi = g.adj_start[a + 1];
            // Insertion sort: degrees are small.
            var i = lo + 1;
            while (i < hi) : (i += 1) {
                var j = i;
                while (j > lo and g.adj_atom[j - 1] > g.adj_atom[j]) : (j -= 1) {
                    std.mem.swap(u32, &g.adj_atom[j - 1], &g.adj_atom[j]);
                    std.mem.swap(u32, &g.adj_bond[j - 1], &g.adj_bond[j]);
                }
            }
        }
        return g;
    }

    fn lessThan(_: void, a: Graph, b: Graph) bool {
        if (a.n_bonds != b.n_bonds) return a.n_bonds < b.n_bonds;
        if (a.n_atoms != b.n_atoms) return a.n_atoms < b.n_atoms;
        return std.mem.order(u8, a.smiles, b.smiles) == .lt;
    }

    fn other(g: *const Graph, b: u32, a: u32) u32 {
        return if (g.begin[b] == a) g.end[b] else g.begin[b];
    }

    fn touches(g: *const Graph, b: u32, a: u32) bool {
        return g.begin[b] == a or g.end[b] == a;
    }

    fn nbrAtoms(g: *const Graph, a: u32) []const u32 {
        return g.adj_atom[g.adj_start[a]..g.adj_start[a + 1]];
    }

    fn nbrBonds(g: *const Graph, a: u32) []const u32 {
        return g.adj_bond[g.adj_start[a]..g.adj_start[a + 1]];
    }

    fn bondBetween(g: *const Graph, a: u32, c: u32) ?u32 {
        for (g.nbrAtoms(a), g.nbrBonds(a)) |x, b| {
            if (x == c) return b;
        }
        return null;
    }

    /// Relation of bond `b` to atom `a` for splitting domains: 0 not
    /// touching, 1 touching, 2 touching as the donor of a directed bond.
    fn touchKey(g: *const Graph, b: u32, a: u32) u32 {
        if (!g.touches(b, a)) return 0;
        return 1 + @as(u32, @intFromBool(g.directed[b] and g.donor[b] == a));
    }
};

/// Bond `x` of `g`, read from its atom `xa`, may correspond to bond `y` of
/// `t` read from `ya`.
fn bondsCompatible(g: *const Graph, x: u32, xa: u32, t: *const Graph, y: u32, ya: u32) bool {
    if (g.bond_label[x] != t.bond_label[y]) return false;
    if (!g.directed[x]) return true;
    return (g.donor[x] == xa) == (t.donor[y] == ya);
}

const Score = struct { bonds: u32, atoms: u32 };

/// Unmatched bonds of the first two molecules that are interchangeable
/// given the mapping so far, as ranges of `Search.pool`.
const Domain = struct {
    g: u32,
    g_len: u32,
    h: u32,
    h_len: u32,
    /// The bonds touch a mapped atom.
    adjacent: bool,
    /// The bonds join two mapped atoms: one bond on each side.
    closure: bool,
};

const Range = struct { start: u32, len: u32 };

const Undo = union(enum) {
    extend: struct { t: u32, z: u32, w: u32 },
    full: struct { t: u32, offset: u32 },
    kill: u32,
};

const Best = struct {
    score: Score = .{ .bonds = 0, .atoms = 0 },
    /// Graph holding the substructure, and its bonds and atoms there.
    q: usize = 0,
    bonds: []u32 = &.{},
    atoms: []u32 = &.{},
    /// Per graph (in search order): atom matching each atom of graph `q`,
    /// or null for a graph without the substructure.
    maps: []?[]u32 = &.{},
};

const Search = struct {
    arena: Allocator,
    opts: Options,
    graphs: []Graph,
    required: usize,
    cro: bool,

    // The current pair and the molecules checked alongside.
    qi: usize = 0,
    pi: usize = 0,
    g: *const Graph = undefined,
    h: *const Graph = undefined,
    others: []u32 = &.{},
    need: usize = 0,

    map_g: []u32,
    map_h: []u32,
    in_s: []bool,
    in_s_h: []bool,
    mapped: std.ArrayList(u32) = .empty,
    n_matched: u32 = 0,

    emb: [][]u32,
    inv: [][]u32,
    alive: []bool,
    n_alive: usize = 0,
    undo: std.ArrayList(Undo) = .empty,
    saved: std.ArrayList(u32) = .empty,

    pool: std.ArrayList(u32) = .empty,
    doms: std.ArrayList(Domain) = .empty,

    epoch: u32 = 0,
    g_bond_mark: []u32,
    g_atom_mark: []u32,
    h_bond_mark: []u32,
    h_atom_mark: []u32,
    queue_g: []u32,
    queue_h: []u32,
    count_g: []u32,
    count_h: []u32,
    touched: std.ArrayList(u32) = .empty,
    dead_g: []u32,
    dead_h: []u32,
    excluded: []bool,

    // Embedding search.
    ord: []u32,
    pos: []u32,
    par_atom: []u32,
    par_bond: []u32,
    clo_start: []u32,
    clo: std.ArrayList([2]u32) = .empty,

    steps: u64 = 0,
    stopped: bool = false,
    canceled: bool = false,
    best: Best = .{},

    fn init(arena: Allocator, graphs: []Graph, opts: Options, required: usize, n_labels: usize) Allocator.Error!Search {
        var max_atoms: usize = 1;
        var max_bonds: usize = 1;
        var max_groups: usize = 1;
        for (graphs) |g| {
            max_atoms = @max(max_atoms, g.n_atoms);
            max_bonds = @max(max_bonds, g.n_bonds);
            max_groups = @max(max_groups, g.n_groups);
        }
        const n = graphs.len;
        var s: Search = .{
            .arena = arena,
            .opts = opts,
            .graphs = graphs,
            .required = required,
            .cro = opts.complete_rings_only,
            .map_g = try arena.alloc(u32, max_atoms),
            .map_h = try arena.alloc(u32, max_atoms),
            .in_s = try arena.alloc(bool, max_bonds),
            .in_s_h = try arena.alloc(bool, max_bonds),
            .emb = try arena.alloc([]u32, n),
            .inv = try arena.alloc([]u32, n),
            .alive = try arena.alloc(bool, n),
            .g_bond_mark = try arena.alloc(u32, max_bonds),
            .g_atom_mark = try arena.alloc(u32, max_atoms),
            .h_bond_mark = try arena.alloc(u32, max_bonds),
            .h_atom_mark = try arena.alloc(u32, max_atoms),
            .queue_g = try arena.alloc(u32, max_atoms),
            .queue_h = try arena.alloc(u32, max_atoms),
            .count_g = try arena.alloc(u32, @max(n_labels, 1)),
            .count_h = try arena.alloc(u32, @max(n_labels, 1)),
            .dead_g = try arena.alloc(u32, max_groups),
            .dead_h = try arena.alloc(u32, max_groups),
            .excluded = try arena.alloc(bool, max_bonds),
            .ord = try arena.alloc(u32, max_atoms),
            .pos = try arena.alloc(u32, max_atoms),
            .par_atom = try arena.alloc(u32, max_atoms),
            .par_bond = try arena.alloc(u32, max_atoms),
            .clo_start = try arena.alloc(u32, max_atoms + 1),
        };
        for (s.emb, s.inv) |*e, *v| {
            e.* = try arena.alloc(u32, max_atoms);
            v.* = try arena.alloc(u32, max_atoms);
        }
        for ([_][]u32{ s.g_bond_mark, s.g_atom_mark, s.h_bond_mark, s.h_atom_mark, s.dead_g, s.dead_h }) |m| @memset(m, 0);
        @memset(s.count_g, 0);
        @memset(s.count_h, 0);
        s.best.maps = try arena.alloc(?[]u32, n);
        @memset(s.best.maps, null);
        return s;
    }

    fn better(self: *const Search, a: Score, b: Score) bool {
        if (self.opts.maximize_bonds) return a.bonds > b.bonds or (a.bonds == b.bonds and a.atoms > b.atoms);
        return a.atoms > b.atoms or (a.atoms == b.atoms and a.bonds > b.bonds);
    }

    fn canImprove(self: *const Search, limit: Score) bool {
        return self.better(limit, self.best.score);
    }

    /// Counts a step; true once the search must end.
    fn tick(self: *Search) bool {
        if (self.stopped) return true;
        self.steps += 1;
        if (self.opts.max_steps) |limit| {
            if (self.steps > limit) self.stop();
        }
        if (self.opts.interrupt) |interrupt| {
            if (interrupt.interrupted or (self.steps & 0xfff == 0 and interrupt.requested())) {
                interrupt.interrupted = true;
                self.stop();
            }
        }
        return self.stopped;
    }

    fn stop(self: *Search) void {
        self.stopped = true;
        self.canceled = true;
    }

    fn run(self: *Search) Error!void {
        const n = self.graphs.len;
        const last_q = n - self.required;
        // The molecules containing the substructure are a set of at least
        // `required`; its first two in search order are the pair searched,
        // the rest come after the second.
        for (0..last_q + 1) |qi| {
            if (self.graphs[qi].n_atoms == 0) continue;
            for (qi + 1..last_q + 2) |pi| {
                if (self.stopped) break;
                if (!self.canImprove(self.labelBound(&self.graphs[qi], &self.graphs[pi]))) continue;
                try self.runPair(qi, pi);
            }
        }
        if (self.best.score.bonds == 0) try self.singleAtom() else try self.mapRest();
    }

    /// Steps allowed for finding the substructure in a molecule that was
    /// not part of the search that found it.
    const map_rest_budget = 1_000_000;

    /// With a threshold below 1 the substructure may also occur in
    /// molecules the winning search did not check; finds it there.
    fn mapRest(self: *Search) Allocator.Error!void {
        var missing: std.ArrayList(u32) = .empty;
        for (self.best.maps, 0..) |m, i| {
            if (m == null) try missing.append(self.arena, @intCast(i));
        }
        if (missing.items.len == 0) return;
        const q = &self.graphs[self.best.q];
        self.qi = self.best.q;
        self.g = q;
        @memset(self.in_s[0..q.n_bonds], false);
        for (self.best.bonds) |b| self.in_s[b] = true;
        self.mapped.clearRetainingCapacity();
        try self.mapped.appendSlice(self.arena, self.best.atoms);
        self.others = missing.items;
        self.undo.clearRetainingCapacity();
        self.saved.clearRetainingCapacity();
        const stopped = self.stopped;
        const canceled = self.canceled;
        const limit = self.opts.max_steps;
        // An embedding cut short leaves a molecule without a mapping that
        // may contain the substructure: the result is then incomplete.
        var cut = false;
        defer {
            self.stopped = stopped;
            self.canceled = canceled or cut;
            self.opts.max_steps = limit;
        }
        for (missing.items, 0..) |gi, k| {
            @memset(self.emb[k][0..q.n_atoms], none);
            @memset(self.inv[k][0..self.graphs[gi].n_atoms], none);
            self.stopped = false;
            self.opts.max_steps = self.steps + map_rest_budget;
            if (try self.fullEmbed(@intCast(k))) {
                self.best.maps[gi] = try self.arena.dupe(u32, self.emb[k][0..q.n_atoms]);
            } else if (self.stopped) cut = true;
            if (self.opts.interrupt) |i| if (i.interrupted) break;
        }
        self.undoTo(0);
    }

    /// Bound from counting bond and atom classes alone.
    fn labelBound(self: *Search, g: *const Graph, h: *const Graph) Score {
        var bonds: u32 = 0;
        var used = std.AutoHashMapUnmanaged(u32, i64).empty;
        defer used.deinit(self.arena);
        for (g.bond_label[0..g.n_bonds]) |l| {
            const gop = used.getOrPut(self.arena, l) catch return .{ .bonds = std.math.maxInt(u32), .atoms = std.math.maxInt(u32) };
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
        for (h.bond_label[0..h.n_bonds]) |l| {
            if (used.getPtr(l)) |c| {
                if (c.* > 0) {
                    c.* -= 1;
                    bonds += 1;
                }
            }
        }
        var atoms: u32 = 0;
        for (g.atom_label[0..g.n_atoms]) |l| self.count_g[l] += 1;
        for (h.atom_label[0..h.n_atoms]) |l| {
            if (self.count_g[l] > 0) {
                self.count_g[l] -= 1;
                atoms += 1;
            }
        }
        for (g.atom_label[0..g.n_atoms]) |l| self.count_g[l] = 0;
        return .{ .bonds = bonds, .atoms = @min(atoms, bonds + 1) };
    }

    fn runPair(self: *Search, qi: usize, pi: usize) Error!void {
        const g = &self.graphs[qi];
        const h = &self.graphs[pi];
        self.qi = qi;
        self.pi = pi;
        self.g = g;
        self.h = h;
        const first_other: u32 = @intCast(pi + 1);
        self.others = try self.arena.alloc(u32, self.graphs.len - first_other);
        for (self.others, 0..) |*o, k| o.* = first_other + @as(u32, @intCast(k));
        self.need = self.required - 2;
        self.n_alive = self.others.len;
        for (self.others, 0..) |o, k| {
            self.alive[k] = true;
            @memset(self.emb[k][0..g.n_atoms], none);
            @memset(self.inv[k][0..self.graphs[o].n_atoms], none);
        }
        @memset(self.map_g[0..g.n_atoms], none);
        @memset(self.map_h[0..h.n_atoms], none);
        @memset(self.in_s[0..g.n_bonds], false);
        @memset(self.in_s_h[0..h.n_bonds], false);
        @memset(self.excluded[0..g.n_bonds], false);
        self.mapped.clearRetainingCapacity();
        self.n_matched = 0;
        self.pool.clearRetainingCapacity();
        self.doms.clearRetainingCapacity();
        self.undo.clearRetainingCapacity();
        self.saved.clearRetainingCapacity();

        // Root domains: bonds grouped by bond class and the classes of
        // their ends (in direction for directed bonds).
        const Key = struct { label: u32, a: u32, b: u32 };
        var groups: std.AutoArrayHashMapUnmanaged(Key, struct { g: std.ArrayList(u32), h: std.ArrayList(u32) }) = .empty;
        const rootKey = struct {
            fn f(gr: *const Graph, b: u32) Key {
                const la = gr.atom_label[gr.begin[b]];
                const lb = gr.atom_label[gr.end[b]];
                if (gr.directed[b]) {
                    const acceptor = gr.other(b, gr.donor[b]);
                    return .{ .label = gr.bond_label[b] * 2 + 1, .a = gr.atom_label[gr.donor[b]], .b = gr.atom_label[acceptor] };
                }
                return .{ .label = gr.bond_label[b] * 2, .a = @min(la, lb), .b = @max(la, lb) };
            }
        }.f;
        for (0..g.n_bonds) |b| {
            const gop = try groups.getOrPut(self.arena, rootKey(g, @intCast(b)));
            if (!gop.found_existing) gop.value_ptr.* = .{ .g = .empty, .h = .empty };
            try gop.value_ptr.g.append(self.arena, @intCast(b));
        }
        for (0..h.n_bonds) |b| {
            if (groups.getPtr(rootKey(h, @intCast(b)))) |grp| try grp.h.append(self.arena, @intCast(b));
        }
        const dom_of = try self.arena.alloc(u32, g.n_bonds);
        @memset(dom_of, none);
        var root_doms: std.ArrayList(Domain) = .empty;
        var root_pool: std.ArrayList(u32) = .empty;
        for (groups.values()) |grp| {
            if (grp.h.items.len == 0) continue;
            const d: Domain = .{
                .g = @intCast(root_pool.items.len),
                .g_len = @intCast(grp.g.items.len),
                .h = @intCast(root_pool.items.len + grp.g.items.len),
                .h_len = @intCast(grp.h.items.len),
                .adjacent = false,
                .closure = false,
            };
            for (grp.g.items) |b| dom_of[b] = @intCast(root_doms.items.len);
            try root_pool.appendSlice(self.arena, grp.g.items);
            try root_pool.appendSlice(self.arena, grp.h.items);
            try root_doms.append(self.arena, d);
        }

        // Starting bonds: ring bonds first (as RDKit orders its seeds),
        // then the rarer kinds.
        var roots: std.ArrayList(u32) = .empty;
        for (0..g.n_bonds) |b| {
            if (dom_of[b] != none) try roots.append(self.arena, @intCast(b));
        }
        const RootCtx = struct {
            g: *const Graph,
            dom_of: []const u32,
            doms: []const Domain,
            fn lessThan(c: @This(), a: u32, b: u32) bool {
                if (c.g.weight[a] != c.g.weight[b]) return c.g.weight[a] > c.g.weight[b];
                const ha = c.doms[c.dom_of[a]].h_len;
                const hb = c.doms[c.dom_of[b]].h_len;
                if (ha != hb) return ha < hb;
                return a < b;
            }
        };
        std.mem.sort(u32, roots.items, RootCtx{ .g = g, .dom_of = dom_of, .doms = root_doms.items }, RootCtx.lessThan);

        for (roots.items) |e| {
            if (self.stopped) return;
            // What is left without the bonds already tried as a start.
            var left: u32 = 0;
            for (root_doms.items) |d| {
                var count: u32 = 0;
                for (root_pool.items[d.g..][0..d.g_len]) |b| count += @intFromBool(!self.excluded[b]);
                left += @min(count, d.h_len);
            }
            if (!self.canImprove(.{ .bonds = left, .atoms = left + 1 })) break;

            const d = root_doms.items[dom_of[e]];
            for (root_pool.items[d.h..][0..d.h_len]) |hb| {
                const u = g.begin[e];
                const v = g.end[e];
                const x = h.begin[hb];
                const y = h.end[hb];
                if (g.atom_label[u] == h.atom_label[x] and g.atom_label[v] == h.atom_label[y] and
                    bondsCompatible(g, e, u, h, hb, x))
                {
                    try self.rootBranch(root_doms.items, root_pool.items, e, hb, u, v, x, y);
                }
                if (self.stopped) return;
                if (g.atom_label[u] == h.atom_label[y] and g.atom_label[v] == h.atom_label[x] and
                    bondsCompatible(g, e, u, h, hb, y))
                {
                    try self.rootBranch(root_doms.items, root_pool.items, e, hb, u, v, y, x);
                }
                if (self.stopped) return;
            }
            self.excluded[e] = true;
        }
    }

    fn rootBranch(self: *Search, root_doms: []const Domain, root_pool: []const u32, e: u32, hb: u32, u: u32, v: u32, x: u32, y: u32) Error!void {
        const pool_mark = self.pool.items.len;
        const dom_mark = self.doms.items.len;
        const undo_mark = self.undo.items.len;
        defer {
            self.pool.shrinkRetainingCapacity(pool_mark);
            self.doms.shrinkRetainingCapacity(dom_mark);
            self.undoTo(undo_mark);
        }
        self.map_g[u] = x;
        self.map_g[v] = y;
        self.map_h[x] = u;
        self.map_h[y] = v;
        self.in_s[e] = true;
        self.in_s_h[hb] = true;
        self.n_matched = 1;
        try self.mapped.append(self.arena, u);
        try self.mapped.append(self.arena, v);
        defer {
            self.map_g[u] = none;
            self.map_g[v] = none;
            self.map_h[x] = none;
            self.map_h[y] = none;
            self.in_s[e] = false;
            self.in_s_h[hb] = false;
            self.n_matched = 0;
            self.mapped.clearRetainingCapacity();
        }
        if (self.others.len > 0 and !try self.verify(e, null)) return;

        // The root domains without the bonds excluded as starts.
        const start: u32 = @intCast(self.doms.items.len);
        for (root_doms) |d| {
            const gs: u32 = @intCast(self.pool.items.len);
            for (root_pool[d.g..][0..d.g_len]) |b| {
                if (!self.excluded[b]) try self.pool.append(self.arena, b);
            }
            const g_len: u32 = @intCast(self.pool.items.len - gs);
            if (g_len == 0) {
                self.pool.shrinkRetainingCapacity(gs);
                continue;
            }
            const hs: u32 = @intCast(self.pool.items.len);
            try self.pool.appendSlice(self.arena, root_pool[d.h..][0..d.h_len]);
            try self.doms.append(self.arena, .{ .g = gs, .g_len = g_len, .h = hs, .h_len = d.h_len, .adjacent = false, .closure = false });
        }
        const base: Range = .{ .start = start, .len = @intCast(self.doms.items.len - start) };
        var child = try self.refine(base, e, hb, &.{ u, v }, &.{ x, y });
        if (self.cro and !self.applyCro(&child)) return;
        try self.explore(child);
    }

    fn explore(self: *Search, r: Range) Error!void {
        if (self.tick()) return;
        const limit = self.bound(r);
        if (!self.canImprove(limit)) return;
        try self.maybeRecord();
        const di = self.choose(r) orelse return;
        const d = self.doms.items[di];
        const e = self.pool.items[d.g];
        var k: u32 = 0;
        while (k < d.h_len) : (k += 1) {
            const hb = self.pool.items[d.h + k];
            try self.matchBranch(r, e, hb, d.closure);
            if (self.stopped or !self.canImprove(limit)) return;
        }
        // Between two molecules a closure is always worth taking; checked
        // against more, leaving it out may be what lets the rest fit.
        if (d.closure and self.others.len == 0) return;
        try self.excludeBranch(r, di, e);
    }

    fn matchBranch(self: *Search, r: Range, e: u32, hb: u32, closure: bool) Error!void {
        const g = self.g;
        const h = self.h;
        const pool_mark = self.pool.items.len;
        const dom_mark = self.doms.items.len;
        const undo_mark = self.undo.items.len;
        defer {
            self.pool.shrinkRetainingCapacity(pool_mark);
            self.doms.shrinkRetainingCapacity(dom_mark);
            self.undoTo(undo_mark);
        }
        var z: ?u32 = null;
        var t: u32 = none;
        if (!closure) {
            const u = if (self.map_g[g.begin[e]] != none) g.begin[e] else g.end[e];
            z = g.other(e, u);
            t = h.other(hb, self.map_g[u]);
            self.map_g[z.?] = t;
            self.map_h[t] = z.?;
            try self.mapped.append(self.arena, z.?);
        }
        self.in_s[e] = true;
        self.in_s_h[hb] = true;
        self.n_matched += 1;
        defer {
            self.in_s[e] = false;
            self.in_s_h[hb] = false;
            self.n_matched -= 1;
            if (z) |a| {
                self.map_g[a] = none;
                self.map_h[t] = none;
                _ = self.mapped.pop();
            }
        }
        if (self.others.len > 0 and !try self.verify(e, z)) return;
        var child = if (z) |a| try self.refine(r, e, hb, &.{a}, &.{t}) else try self.refine(r, e, hb, &.{}, &.{});
        if (self.cro and !self.applyCro(&child)) return;
        try self.explore(child);
    }

    fn excludeBranch(self: *Search, r: Range, di: u32, e: u32) Error!void {
        const pool_mark = self.pool.items.len;
        const dom_mark = self.doms.items.len;
        defer {
            self.pool.shrinkRetainingCapacity(pool_mark);
            self.doms.shrinkRetainingCapacity(dom_mark);
        }
        var total: usize = 0;
        for (self.doms.items[r.start..][0..r.len]) |d| total += d.g_len + d.h_len;
        try self.pool.ensureUnusedCapacity(self.arena, total);
        const start: u32 = @intCast(self.doms.items.len);
        for (r.start..r.start + r.len) |i| {
            const d = self.doms.items[i];
            var nd = d;
            nd.g = @intCast(self.pool.items.len);
            for (self.pool.items[d.g..][0..d.g_len]) |b| {
                if (i == di and b == e) continue;
                self.pool.appendAssumeCapacity(b);
            }
            nd.g_len = @intCast(self.pool.items.len - nd.g);
            if (nd.g_len == 0) {
                self.pool.shrinkRetainingCapacity(nd.g);
                continue;
            }
            // A copy of the other side too: clean-up for complete rings
            // edits the lists in place.
            nd.h = @intCast(self.pool.items.len);
            self.pool.appendSliceAssumeCapacity(self.pool.items[d.h..][0..d.h_len]);
            try self.doms.append(self.arena, nd);
        }
        var child: Range = .{ .start = start, .len = @intCast(self.doms.items.len - start) };
        if (self.cro and !self.applyCro(&child)) return;
        try self.explore(child);
    }

    /// Splits the domains of `r` by their relation to newly mapped atoms
    /// (`zs` in the first molecule, `ts` in the second), leaving out the
    /// bonds just matched.
    fn refine(self: *Search, r: Range, skip_g: u32, skip_h: u32, zs: []const u32, ts: []const u32) Allocator.Error!Range {
        var total: usize = 0;
        for (self.doms.items[r.start..][0..r.len]) |d| total += d.g_len + d.h_len;
        try self.pool.ensureUnusedCapacity(self.arena, total);
        try self.doms.ensureUnusedCapacity(self.arena, r.len * 9);
        const start: u32 = @intCast(self.doms.items.len);
        const g = self.g;
        const h = self.h;
        for (r.start..r.start + r.len) |i| {
            const d = self.doms.items[i];
            var g_count: [9]u32 = @splat(0);
            var h_count: [9]u32 = @splat(0);
            for (self.pool.items[d.g..][0..d.g_len]) |b| {
                if (b != skip_g) g_count[keyOf(g, b, zs)] += 1;
            }
            for (self.pool.items[d.h..][0..d.h_len]) |b| {
                if (b != skip_h) h_count[keyOf(h, b, ts)] += 1;
            }
            var g_off: [9]u32 = undefined;
            var h_off: [9]u32 = undefined;
            for (0..9) |k| {
                if (g_count[k] == 0 or h_count[k] == 0) continue;
                g_off[k] = @intCast(self.pool.items.len);
                self.pool.items.len += g_count[k];
                h_off[k] = @intCast(self.pool.items.len);
                self.pool.items.len += h_count[k];
                self.doms.appendAssumeCapacity(.{
                    .g = g_off[k],
                    .g_len = g_count[k],
                    .h = h_off[k],
                    .h_len = h_count[k],
                    .adjacent = d.adjacent or k != 0,
                    .closure = d.closure or (d.adjacent and k != 0),
                });
            }
            for (self.pool.items[d.g..][0..d.g_len]) |b| {
                if (b == skip_g) continue;
                const k = keyOf(g, b, zs);
                if (h_count[k] == 0) continue;
                self.pool.items[g_off[k]] = b;
                g_off[k] += 1;
            }
            for (self.pool.items[d.h..][0..d.h_len]) |b| {
                if (b == skip_h) continue;
                const k = keyOf(h, b, ts);
                if (g_count[k] == 0) continue;
                self.pool.items[h_off[k]] = b;
                h_off[k] += 1;
            }
        }
        return .{ .start = start, .len = @intCast(self.doms.items.len - start) };
    }

    fn keyOf(gr: *const Graph, b: u32, zs: []const u32) u32 {
        var k: u32 = 0;
        var mul: u32 = 1;
        for (zs) |z| {
            k += mul * gr.touchKey(b, z);
            mul *= 3;
        }
        return k;
    }

    /// Complete rings only: a bond in exactly one ring can only end up on a
    /// ring of the substructure together with the other bonds of that ring
    /// that are in no further ring. Once one of them is lost the rest are
    /// dropped, and a branch that already holds one of them ends.
    fn applyCro(self: *Search, r: *Range) bool {
        if (!self.croSide(r.*, self.g, self.in_s, self.g_bond_mark, self.dead_g, true)) return false;
        if (!self.croSide(r.*, self.h, self.in_s_h, self.h_bond_mark, self.dead_h, false)) return false;
        // Drop the bonds of dead groups.
        var out: u32 = r.start;
        const ep = self.epoch;
        for (r.start..r.start + r.len) |i| {
            var d = self.doms.items[i];
            var n: u32 = 0;
            for (0..d.g_len) |k| {
                const b = self.pool.items[d.g + k];
                const grp = self.g.group[b];
                if (grp != none and self.dead_g[grp] == ep) continue;
                self.pool.items[d.g + n] = b;
                n += 1;
            }
            d.g_len = n;
            n = 0;
            for (0..d.h_len) |k| {
                const b = self.pool.items[d.h + k];
                const grp = self.h.group[b];
                if (grp != none and self.dead_h[grp] == ep) continue;
                self.pool.items[d.h + n] = b;
                n += 1;
            }
            d.h_len = n;
            if (d.g_len == 0 or d.h_len == 0) continue;
            self.doms.items[out] = d;
            out += 1;
        }
        r.len = out - r.start;
        self.doms.shrinkRetainingCapacity(out);
        return true;
    }

    /// Marks the dead ring groups of one side with the current epoch;
    /// false when a matched bond belongs to one. The first side starts a
    /// new epoch.
    fn croSide(self: *Search, r: Range, gr: *const Graph, in_s: []const bool, bond_mark: []u32, dead: []u32, first: bool) bool {
        if (first) self.epoch += 1;
        const ep = self.epoch;
        for (self.doms.items[r.start..][0..r.len]) |d| {
            const lo = if (first) d.g else d.h;
            const len = if (first) d.g_len else d.h_len;
            for (self.pool.items[lo..][0..len]) |b| bond_mark[b] = ep;
        }
        for (0..gr.n_bonds) |b| {
            const grp = gr.group[b];
            if (grp == none) continue;
            if (bond_mark[b] != ep and !in_s[b]) dead[grp] = ep;
        }
        for (0..gr.n_bonds) |b| {
            const grp = gr.group[b];
            if (grp != none and in_s[b] and dead[grp] == ep) return false;
        }
        return true;
    }

    /// Upper bound on what any extension of the current mapping can reach.
    fn bound(self: *Search, r: Range) Score {
        self.epoch += 1;
        const ep = self.epoch;
        const g = self.g;
        const h = self.h;
        for (self.doms.items[r.start..][0..r.len]) |d| {
            for (self.pool.items[d.g..][0..d.g_len]) |b| self.g_bond_mark[b] = ep;
            for (self.pool.items[d.h..][0..d.h_len]) |b| self.h_bond_mark[b] = ep;
        }
        // Only bonds connected to the mapped atoms through undecided bonds
        // can still join.
        var n_g: usize = 0;
        for (self.mapped.items) |a| {
            self.g_atom_mark[a] = ep;
            self.queue_g[n_g] = a;
            n_g += 1;
        }
        n_g = reach(g, self.g_bond_mark, self.g_atom_mark, self.queue_g, n_g, ep);
        var n_h: usize = 0;
        for (self.mapped.items) |a| {
            const t = self.map_g[a];
            self.h_atom_mark[t] = ep;
            self.queue_h[n_h] = t;
            n_h += 1;
        }
        n_h = reach(h, self.h_bond_mark, self.h_atom_mark, self.queue_h, n_h, ep);

        var bonds = self.n_matched;
        for (self.doms.items[r.start..][0..r.len]) |d| {
            var cg: u32 = 0;
            for (self.pool.items[d.g..][0..d.g_len]) |b| cg += @intFromBool(self.g_atom_mark[g.begin[b]] == ep);
            var ch: u32 = 0;
            for (self.pool.items[d.h..][0..d.h_len]) |b| ch += @intFromBool(self.h_atom_mark[h.begin[b]] == ep);
            bonds += @min(cg, ch);
        }

        const n_mapped: u32 = @intCast(self.mapped.items.len);
        var extra: u32 = 0;
        for (self.queue_g[n_mapped..n_g]) |a| self.count_g[g.atom_label[a]] += 1;
        for (self.queue_h[n_mapped..n_h]) |a| {
            const l = h.atom_label[a];
            if (self.count_g[l] > 0) {
                self.count_g[l] -= 1;
                extra += 1;
            }
        }
        for (self.queue_g[n_mapped..n_g]) |a| self.count_g[g.atom_label[a]] = 0;
        return .{ .bonds = bonds, .atoms = n_mapped + @min(extra, bonds - self.n_matched) };
    }

    fn reach(gr: *const Graph, bond_mark: []const u32, atom_mark: []u32, queue: []u32, n_start: usize, ep: u32) usize {
        var head: usize = 0;
        var tail = n_start;
        while (head < tail) : (head += 1) {
            const a = queue[head];
            for (gr.nbrAtoms(a), gr.nbrBonds(a)) |x, b| {
                if (bond_mark[b] != ep or atom_mark[x] == ep) continue;
                atom_mark[x] = ep;
                queue[tail] = x;
                tail += 1;
            }
        }
        return tail;
    }

    /// The domain to branch on: a closure if there is one, else the
    /// smallest domain touching the mapped atoms.
    fn choose(self: *const Search, r: Range) ?u32 {
        var best: ?u32 = null;
        var best_size: u32 = std.math.maxInt(u32);
        for (r.start..r.start + r.len) |i| {
            const d = self.doms.items[i];
            if (!d.adjacent) continue;
            if (d.closure) return @intCast(i);
            const size = @max(d.g_len, d.h_len);
            if (size < best_size) {
                best = @intCast(i);
                best_size = size;
            }
        }
        return best;
    }

    // ------------------------------------------------------------------
    // The further molecules

    /// Checks the substructure, just extended by bond `e` (and atom `z`
    /// when it brought one), against every molecule still in play.
    fn verify(self: *Search, e: u32, z: ?u32) Allocator.Error!bool {
        for (self.others, 0..) |_, k| {
            if (!self.alive[k]) continue;
            if (self.mapped.items.len > 2 and self.fastExtend(@intCast(k), e, z)) continue;
            if (try self.fullEmbed(@intCast(k))) continue;
            if (self.stopped) return false;
            self.alive[k] = false;
            self.n_alive -= 1;
            try self.undo.append(self.arena, .{ .kill = @intCast(k) });
            if (self.n_alive < self.need) return false;
        }
        return true;
    }

    fn fastExtend(self: *Search, k: u32, e: u32, z: ?u32) bool {
        const g = self.g;
        const t = &self.graphs[self.others[k]];
        const emb = self.emb[k];
        const inv = self.inv[k];
        const a = z orelse {
            const u = g.begin[e];
            const w = g.end[e];
            const tb = t.bondBetween(emb[u], emb[w]) orelse return false;
            return bondsCompatible(g, e, u, t, tb, emb[u]);
        };
        const u = g.other(e, a);
        const tu = emb[u];
        for (t.nbrAtoms(tu), t.nbrBonds(tu)) |w, tb| {
            if (inv[w] != none or t.atom_label[w] != g.atom_label[a]) continue;
            if (!bondsCompatible(g, e, u, t, tb, tu)) continue;
            emb[a] = w;
            inv[w] = a;
            self.undo.append(self.arena, .{ .extend = .{ .t = k, .z = a, .w = w } }) catch {
                emb[a] = none;
                inv[w] = none;
                return false;
            };
            return true;
        }
        return false;
    }

    /// Searches an embedding of the whole substructure from scratch.
    fn fullEmbed(self: *Search, k: u32) Allocator.Error!bool {
        const g = self.g;
        const t = &self.graphs[self.others[k]];
        const offset: u32 = @intCast(self.saved.items.len);
        try self.saved.appendSlice(self.arena, self.emb[k][0..g.n_atoms]);
        try self.saved.appendSlice(self.arena, self.inv[k][0..t.n_atoms]);
        try self.undo.append(self.arena, .{ .full = .{ .t = k, .offset = offset } });
        @memset(self.emb[k][0..g.n_atoms], none);
        @memset(self.inv[k][0..t.n_atoms], none);

        // Breadth-first order over the substructure.
        for (self.mapped.items) |a| self.pos[a] = none;
        const n = self.mapped.items.len;
        self.ord[0] = self.mapped.items[0];
        self.pos[self.ord[0]] = 0;
        var tail: usize = 1;
        self.clo.clearRetainingCapacity();
        for (0..n) |i| {
            const a = self.ord[i];
            self.clo_start[i] = @intCast(self.clo.items.len);
            self.par_atom[i] = none;
            for (g.nbrAtoms(a), g.nbrBonds(a)) |x, b| {
                if (!self.in_s[b]) continue;
                if (self.pos[x] == none) {
                    self.pos[x] = @intCast(tail);
                    self.ord[tail] = x;
                    tail += 1;
                } else if (self.pos[x] < i) {
                    if (self.par_atom[i] == none) {
                        self.par_atom[i] = x;
                        self.par_bond[i] = b;
                    } else try self.clo.append(self.arena, .{ x, b });
                }
            }
        }
        self.clo_start[n] = @intCast(self.clo.items.len);
        return self.embedStep(k, t, 0, n);
    }

    fn embedStep(self: *Search, k: u32, t: *const Graph, i: usize, n: usize) bool {
        if (i == n) return true;
        if (self.tick()) return false;
        const g = self.g;
        const z = self.ord[i];
        const emb = self.emb[k];
        const inv = self.inv[k];
        if (self.par_atom[i] == none) {
            for (0..t.n_atoms) |w| {
                if (self.tryEmbed(k, t, i, n, z, @intCast(w))) return true;
                if (self.stopped) return false;
            }
            return false;
        }
        const u = self.par_atom[i];
        const tu = emb[u];
        for (t.nbrAtoms(tu), t.nbrBonds(tu)) |w, tb| {
            if (inv[w] != none) continue;
            if (!bondsCompatible(g, self.par_bond[i], u, t, tb, tu)) continue;
            if (self.tryEmbed(k, t, i, n, z, w)) return true;
            if (self.stopped) return false;
        }
        return false;
    }

    fn tryEmbed(self: *Search, k: u32, t: *const Graph, i: usize, n: usize, z: u32, w: u32) bool {
        const g = self.g;
        const emb = self.emb[k];
        const inv = self.inv[k];
        if (inv[w] != none or t.atom_label[w] != g.atom_label[z]) return false;
        for (self.clo.items[self.clo_start[i]..self.clo_start[i + 1]]) |c| {
            const ty = emb[c[0]];
            const tb = t.bondBetween(w, ty) orelse return false;
            if (!bondsCompatible(g, c[1], z, t, tb, w)) return false;
        }
        emb[z] = w;
        inv[w] = z;
        if (self.embedStep(k, t, i + 1, n)) return true;
        emb[z] = none;
        inv[w] = none;
        return false;
    }

    fn undoTo(self: *Search, mark: usize) void {
        while (self.undo.items.len > mark) {
            switch (self.undo.pop().?) {
                .extend => |x| {
                    self.emb[x.t][x.z] = none;
                    self.inv[x.t][x.w] = none;
                },
                .full => |x| {
                    const ng = self.g.n_atoms;
                    const nt = self.graphs[self.others[x.t]].n_atoms;
                    @memcpy(self.emb[x.t][0..ng], self.saved.items[x.offset..][0..ng]);
                    @memcpy(self.inv[x.t][0..nt], self.saved.items[x.offset + ng ..][0..nt]);
                    self.saved.shrinkRetainingCapacity(x.offset);
                },
                .kill => |t| {
                    self.alive[t] = true;
                    self.n_alive += 1;
                },
            }
        }
    }

    // ------------------------------------------------------------------
    // Results

    fn maybeRecord(self: *Search) Allocator.Error!void {
        const score: Score = .{ .bonds = self.n_matched, .atoms = @intCast(self.mapped.items.len) };
        if (!self.better(score, self.best.score)) return;
        if (self.cro and !try self.ringsClosed()) return;
        const g = self.g;
        var bonds: std.ArrayList(u32) = .empty;
        for (0..g.n_bonds) |b| {
            if (self.in_s[b]) try bonds.append(self.arena, @intCast(b));
        }
        self.best.score = score;
        self.best.q = self.qi;
        self.best.bonds = bonds.items;
        self.best.atoms = try self.arena.dupe(u32, self.mapped.items);
        @memset(self.best.maps, null);
        const own = try self.arena.alloc(u32, g.n_atoms);
        for (own, 0..) |*o, i| o.* = @intCast(i);
        self.best.maps[self.qi] = own;
        self.best.maps[self.pi] = try self.arena.dupe(u32, self.map_g[0..g.n_atoms]);
        for (self.others, 0..) |o, k| {
            if (self.alive[k]) self.best.maps[o] = try self.arena.dupe(u32, self.emb[k][0..g.n_atoms]);
        }
    }

    /// Every matched bond that is a ring bond of the molecules lies on a
    /// cycle of the substructure.
    fn ringsClosed(self: *Search) Allocator.Error!bool {
        const g = self.g;
        const bridges = try findBridges(self.arena, g, self.in_s[0..g.n_bonds], self.mapped.items);
        for (0..g.n_bonds) |b| {
            if (self.in_s[b] and g.bond_in_ring[b] and bridges[b]) return false;
        }
        return true;
    }

    /// Without a common bond, a single common atom (RDKit reports one).
    fn singleAtom(self: *Search) Allocator.Error!void {
        const n = self.graphs.len;
        for (0..n) |qi| {
            const g = &self.graphs[qi];
            var chosen: ?u32 = null;
            for (0..g.n_atoms) |ai| {
                const a: u32 = @intCast(ai);
                if (self.cro and g.atom_in_ring[a]) continue;
                var count: usize = 0;
                for (self.graphs) |*t| {
                    if (self.firstAtomLike(g, a, t) != null) count += 1;
                }
                if (count < self.required) continue;
                if (chosen) |c| {
                    const dc = g.adj_start[c + 1] - g.adj_start[c];
                    const da = g.adj_start[a + 1] - g.adj_start[a];
                    if (da < dc or (da == dc and g.atomic_num[a] <= g.atomic_num[c])) continue;
                }
                chosen = a;
            }
            const a = chosen orelse continue;
            self.best.score = .{ .bonds = 0, .atoms = 1 };
            self.best.q = qi;
            self.best.bonds = &.{};
            self.best.atoms = try self.arena.dupe(u32, &.{a});
            for (self.graphs, 0..) |*t, ti| {
                const m = self.firstAtomLike(g, a, t) orelse continue;
                const map = try self.arena.alloc(u32, g.n_atoms);
                @memset(map, none);
                map[a] = m;
                self.best.maps[ti] = map;
            }
            return;
        }
    }

    fn firstAtomLike(self: *const Search, g: *const Graph, a: u32, t: *const Graph) ?u32 {
        for (0..t.n_atoms) |w| {
            if (t.atom_label[w] != g.atom_label[a]) continue;
            if (self.cro and t.atom_in_ring[w]) continue;
            return @intCast(w);
        }
        return null;
    }

    fn result(self: *Search, allocator: Allocator, n_inputs: usize) Error!Result {
        const mappings = try allocator.alloc(?[]AtomIdx, n_inputs);
        @memset(mappings, null);
        errdefer {
            for (mappings) |m| if (m) |s| allocator.free(s);
            allocator.free(mappings);
        }
        if (self.best.score.atoms == 0) {
            return .{
                .allocator = allocator,
                .num_atoms = 0,
                .num_bonds = 0,
                .smarts = try allocator.alloc(u8, 0),
                .query = null,
                .canceled = self.canceled,
                .mappings = mappings,
            };
        }
        var writer: SmartsWriter = .{ .search = self, .q = &self.graphs[self.best.q] };
        const smarts = try writer.write(allocator);
        errdefer allocator.free(smarts);
        for (self.graphs, self.best.maps) |*t, map| {
            const m = map orelse continue;
            const out = try allocator.alloc(AtomIdx, writer.order.items.len);
            for (writer.order.items, out) |a, *o| o.* = t.orig_atom[m[a]];
            mappings[t.input] = out;
        }
        var query = smarts_mod.parse(allocator, smarts, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidSmarts => std.debug.panic("mcs: wrote invalid SMARTS {s}", .{smarts}),
        };
        errdefer query.deinit();
        return .{
            .allocator = allocator,
            .num_atoms = self.best.score.atoms,
            .num_bonds = self.best.score.bonds,
            .smarts = smarts,
            .query = query,
            .canceled = self.canceled,
            .mappings = mappings,
        };
    }
};

/// Bridges of the subgraph made of the bonds flagged in `in_sub` (over the
/// atoms `atoms`): bonds on no cycle of the subgraph.
fn findBridges(arena: Allocator, g: *const Graph, in_sub: []const bool, atoms: []const u32) Allocator.Error![]bool {
    const bridges = try arena.alloc(bool, g.n_bonds);
    @memset(bridges, false);
    const disc = try arena.alloc(u32, g.n_atoms);
    const low = try arena.alloc(u32, g.n_atoms);
    @memset(disc, none);
    var time: u32 = 0;
    const Dfs = struct {
        g: *const Graph,
        in_sub: []const bool,
        disc: []u32,
        low: []u32,
        bridges: []bool,
        time: *u32,
        fn visit(self: @This(), a: u32, parent_bond: u32) void {
            self.disc[a] = self.time.*;
            self.low[a] = self.time.*;
            self.time.* += 1;
            for (self.g.nbrAtoms(a), self.g.nbrBonds(a)) |x, b| {
                if (!self.in_sub[b] or b == parent_bond) continue;
                if (self.disc[x] == none) {
                    self.visit(x, b);
                    self.low[a] = @min(self.low[a], self.low[x]);
                    if (self.low[x] > self.disc[a]) self.bridges[b] = true;
                } else {
                    self.low[a] = @min(self.low[a], self.disc[x]);
                }
            }
        }
    };
    const dfs: Dfs = .{ .g = g, .in_sub = in_sub, .disc = disc, .low = low, .bridges = bridges, .time = &time };
    for (atoms) |a| {
        if (disc[a] == none) dfs.visit(a, none);
    }
    return bridges;
}

/// Writes the best substructure as SMARTS, depth first from its lowest
/// numbered atom, neighbours in increasing order.
const SmartsWriter = struct {
    search: *Search,
    q: *const Graph,
    out: std.ArrayList(u8) = .empty,
    /// Atoms in writing order.
    order: std.ArrayList(u32) = .empty,
    in_sub: []bool = &.{},
    visited: []bool = &.{},
    on_cycle: []bool = &.{},
    children: []std.ArrayList([2]u32) = &.{},
    opens: []std.ArrayList(u32) = &.{},
    closes: []std.ArrayList(u32) = &.{},
    closure_seen: []bool = &.{},
    digit_of: []u32 = &.{},
    /// Ring-closure digits in use; grows past 99 when that many are open.
    digit_used: std.ArrayList(bool) = .empty,

    fn write(self: *SmartsWriter, allocator: Allocator) Allocator.Error![]u8 {
        const arena = self.search.arena;
        const q = self.q;
        const best = &self.search.best;
        self.in_sub = try arena.alloc(bool, q.n_bonds);
        @memset(self.in_sub, false);
        for (best.bonds) |b| self.in_sub[b] = true;
        self.visited = try arena.alloc(bool, q.n_atoms);
        @memset(self.visited, false);
        self.closure_seen = try arena.alloc(bool, q.n_bonds);
        @memset(self.closure_seen, false);
        self.digit_of = try arena.alloc(u32, q.n_bonds);
        self.children = try arena.alloc(std.ArrayList([2]u32), q.n_atoms);
        self.opens = try arena.alloc(std.ArrayList(u32), q.n_atoms);
        self.closes = try arena.alloc(std.ArrayList(u32), q.n_atoms);
        for (self.children, self.opens, self.closes) |*c, *o, *x| {
            c.* = .empty;
            o.* = .empty;
            x.* = .empty;
        }
        const bridges = try findBridges(arena, q, self.in_sub, best.atoms);
        self.on_cycle = try arena.alloc(bool, q.n_atoms);
        @memset(self.on_cycle, false);
        for (best.bonds) |b| {
            if (bridges[b]) continue;
            self.on_cycle[q.begin[b]] = true;
            self.on_cycle[q.end[b]] = true;
        }

        var start = best.atoms[0];
        for (best.atoms) |a| start = @min(start, a);
        try self.plan(start, none);
        try self.emit(start);
        return allocator.dupe(u8, self.out.items);
    }

    fn plan(self: *SmartsWriter, a: u32, parent_bond: u32) Allocator.Error!void {
        const arena = self.search.arena;
        const q = self.q;
        self.visited[a] = true;
        try self.order.append(arena, a);
        for (q.nbrAtoms(a), q.nbrBonds(a)) |x, b| {
            if (!self.in_sub[b] or b == parent_bond) continue;
            if (self.visited[x]) {
                if (self.closure_seen[b]) continue;
                self.closure_seen[b] = true;
                try self.opens[x].append(arena, b);
                try self.closes[a].append(arena, b);
            } else if (!self.closure_seen[b]) {
                try self.children[a].append(arena, .{ x, b });
                self.closure_seen[b] = true;
                try self.plan(x, b);
            }
        }
    }

    fn emit(self: *SmartsWriter, a: u32) Allocator.Error!void {
        const arena = self.search.arena;
        try self.atomExpr(a);
        for (self.closes[a].items) |b| {
            try self.bondExpr(b, a, true);
            try self.digit(self.digit_of[b]);
        }
        for (self.opens[a].items) |b| {
            var d: u32 = 1;
            while (true) : (d += 1) {
                while (d >= self.digit_used.items.len) try self.digit_used.append(arena, false);
                if (!self.digit_used.items[d] and !self.closingHere(a, d)) break;
            }
            self.digit_used.items[d] = true;
            self.digit_of[b] = d;
            try self.digit(d);
        }
        for (self.closes[a].items) |b| self.digit_used.items[self.digit_of[b]] = false;
        const kids = self.children[a].items;
        for (kids, 0..) |c, i| {
            const last = i + 1 == kids.len;
            if (!last) try self.out.append(arena, '(');
            try self.bondExpr(c[1], a, false);
            try self.emit(c[0]);
            if (!last) try self.out.append(arena, ')');
        }
    }

    fn closingHere(self: *const SmartsWriter, a: u32, d: u32) bool {
        for (self.closes[a].items) |b| {
            if (self.digit_of[b] == d) return true;
        }
        return false;
    }

    fn digit(self: *SmartsWriter, d: u32) Allocator.Error!void {
        const arena = self.search.arena;
        if (d < 10) {
            try self.out.print(arena, "{d}", .{d});
        } else if (d < 100) {
            try self.out.print(arena, "%{d}", .{d});
        } else {
            try self.out.print(arena, "%({d})", .{d});
        }
    }

    fn atomExpr(self: *SmartsWriter, a: u32) Allocator.Error!void {
        const arena = self.search.arena;
        const s = self.search;
        const q = self.q;
        var prims: std.ArrayList(u8) = .empty;
        var n_prims: usize = 1;
        switch (s.opts.atom_compare) {
            .isotopes => try prims.print(arena, "{d}*", .{q.isotope[a]}),
            .elements, .any => {
                try prims.print(arena, "#{d}", .{q.atomic_num[a]});
                var seen: [256]bool = @splat(false);
                seen[q.atomic_num[a]] = true;
                for (s.graphs, s.best.maps) |*t, map| {
                    const m = map orelse continue;
                    seen[t.atomic_num[m[a]]] = true;
                }
                for (seen, 0..) |on, z| {
                    if (!on or z == q.atomic_num[a]) continue;
                    try prims.print(arena, ",#{d}", .{z});
                    n_prims += 1;
                }
            },
        }
        try self.out.append(arena, '[');
        try self.out.appendSlice(arena, prims.items);
        if (s.opts.ring_matches_ring_only and !self.on_cycle[a]) {
            try self.out.appendSlice(arena, if (n_prims == 1) "&" else ";");
            try self.out.appendSlice(arena, if (q.atom_in_ring[a]) "R" else "!R");
        }
        try self.out.append(arena, ']');
    }

    /// The bond `b`, written from atom `from` towards its other atom.
    fn bondExpr(self: *SmartsWriter, b: u32, from: u32, closure: bool) Allocator.Error!void {
        const arena = self.search.arena;
        const s = self.search;
        const q = self.q;
        const to = q.other(b, from);
        var seen: [8]bool = @splat(false);
        var any = false;
        var direction_kept = true;
        const q_forward = q.donor[b] == from;
        seen[@backingInt(q.order[b])] = true;
        for (s.graphs, s.best.maps) |*t, map| {
            const m = map orelse continue;
            const tb = t.bondBetween(m[from], m[to]).?;
            seen[@backingInt(t.order[tb])] = true;
            if (t.order[tb] == .dative and (t.donor[tb] == m[from]) != q_forward) direction_kept = false;
        }
        if (seen[@backingInt(BondOrder.zero)]) any = true;
        if (seen[@backingInt(BondOrder.dative)]) {
            const only_dative = for (seen, 0..) |on, o| {
                if (on and o != @backingInt(BondOrder.dative)) break false;
            } else true;
            if (closure or !only_dative or !direction_kept) any = true;
        }
        var n_prims: usize = 0;
        if (any) {
            try self.out.append(arena, '~');
            n_prims = 1;
        } else {
            const first = q.order[b];
            try self.out.appendSlice(arena, bondSymbol(first, q_forward));
            n_prims = 1;
            for (seen, 0..) |on, o| {
                if (!on or o == @backingInt(first)) continue;
                try self.out.append(arena, ',');
                try self.out.appendSlice(arena, bondSymbol(@fromBackingInt(@intCast(o)), q_forward));
                n_prims += 1;
            }
        }
        if (s.opts.ring_matches_ring_only or s.opts.complete_rings_only) {
            try self.out.appendSlice(arena, if (n_prims == 1) "&" else ";");
            try self.out.appendSlice(arena, if (q.bond_in_ring[b]) "@" else "!@");
        }
    }

    fn bondSymbol(order: BondOrder, forward: bool) []const u8 {
        return switch (order) {
            .zero => "~",
            .single => "-",
            .double => "=",
            .triple => "#",
            .quadruple => "$",
            .aromatic => ":",
            .dative => if (forward) "->" else "<-",
        };
    }
};

const testing = std.testing;
const root = @import("root.zig");

const Expect = struct { atoms: u32, bonds: u32 };

fn mcsOf(smiles: []const []const u8, options: Options) !Result {
    var mols: std.ArrayList(Mol) = .empty;
    defer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(testing.allocator);
    }
    for (smiles) |s| try mols.append(testing.allocator, try root.parseSmiles(testing.allocator, s, .{}));
    var ptrs: std.ArrayList(*Mol) = .empty;
    defer ptrs.deinit(testing.allocator);
    for (mols.items) |*m| try ptrs.append(testing.allocator, m);
    var res = try findMcs(testing.allocator, ptrs.items, options);
    errdefer res.deinit();
    // The SMARTS must match every molecule that has a mapping, and the
    // mapping must be one of its matches.
    if (res.query) |*q| {
        for (mols.items, res.mappings) |*m, map| {
            const mapping = map orelse continue;
            try testing.expectEqual(@as(usize, q.numAtoms()), mapping.len);
            var matches = try substructure.allMatches(testing.allocator, m, q, .{ .uniquify = false, .max_matches = 100000 });
            defer matches.deinit();
            var found = false;
            for (0..matches.len()) |i| {
                if (std.mem.eql(AtomIdx, matches.get(i), mapping)) found = true;
            }
            testing.expect(found) catch |err| {
                std.debug.print("mapping not a match of {s}\n", .{res.smarts});
                return err;
            };
        }
    }
    return res;
}

fn expectMcs(smiles: []const []const u8, options: Options, expected: Expect) !void {
    var res = try mcsOf(smiles, options);
    defer res.deinit();
    testing.expectEqual(expected.atoms, res.num_atoms) catch |err| {
        std.debug.print("{s}: {s}\n", .{ smiles[0], res.smarts });
        return err;
    };
    testing.expectEqual(expected.bonds, res.num_bonds) catch |err| {
        std.debug.print("{s}: {s}\n", .{ smiles[0], res.smarts });
        return err;
    };
    try testing.expect(!res.canceled);
}

test "pairs with known answers" {
    // Answers from RDKit's FindMCS with default options.
    try expectMcs(&.{ "c1ccccc1C", "CCCCCC" }, .{}, .{ .atoms = 6, .bonds = 5 });
    try expectMcs(&.{ "c1ccccc1C", "C1CCCCC1" }, .{}, .{ .atoms = 6, .bonds = 6 });
    // An aromatic bond counts as single, not double.
    try expectMcs(&.{ "c1ccccc1C", "C1=CCCCC1" }, .{}, .{ .atoms = 6, .bonds = 5 });
    try expectMcs(&.{ "CO", "CO" }, .{}, .{ .atoms = 2, .bonds = 1 });
    try expectMcs(&.{ "O", "O" }, .{}, .{ .atoms = 1, .bonds = 0 });
    try expectMcs(&.{ "O", "N" }, .{}, .{ .atoms = 0, .bonds = 0 });
    try expectMcs(&.{ "CC1CCC1", "CC(C)CC" }, .{}, .{ .atoms = 5, .bonds = 4 });
    try expectMcs(&.{ "N->[Cu]", "N->[Cu]" }, .{}, .{ .atoms = 2, .bonds = 1 });
    // Aspirin and salicylic acid share salicylic acid.
    try expectMcs(&.{ "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O" }, .{}, .{ .atoms = 10, .bonds = 10 });
    try expectMcs(&.{ "c1ccccc1C", "c1ccccc1C" }, .{ .bond_compare = .order_exact }, .{ .atoms = 7, .bonds = 7 });
    try expectMcs(&.{ "c1ccccc1C", "C1CCCCC1C" }, .{ .bond_compare = .order_exact }, .{ .atoms = 2, .bonds = 1 });
    try expectMcs(&.{ "c1ccccc1C", "C1=CCCCC1C" }, .{ .bond_compare = .any }, .{ .atoms = 7, .bonds = 7 });
    try expectMcs(&.{ "NCO", "CCO" }, .{ .atom_compare = .any }, .{ .atoms = 3, .bonds = 2 });
    try expectMcs(&.{ "[13CH3]CO", "CCO" }, .{ .atom_compare = .isotopes }, .{ .atoms = 2, .bonds = 1 });
}

test "ring options" {
    const rmro: Options = .{ .ring_matches_ring_only = true };
    try expectMcs(&.{ "c1ccccc1CC", "C1CCCCC1CC" }, rmro, .{ .atoms = 8, .bonds = 8 });
    // A ring bond no longer stands in for a chain bond.
    try expectMcs(&.{ "C1CCCCC1", "CCCCCC" }, .{}, .{ .atoms = 6, .bonds = 5 });
    try expectMcs(&.{ "C1CCCCC1", "CCCCCC" }, rmro, .{ .atoms = 0, .bonds = 0 });
    const cro: Options = .{ .complete_rings_only = true };
    try expectMcs(&.{ "c1ccccc1CC", "CCC" }, cro, .{ .atoms = 3, .bonds = 2 });
    // Cyclohexane would fit into cyclohexene as a chain, but not whole.
    try expectMcs(&.{ "C1CCCCC1", "C1CCCCC1" }, cro, .{ .atoms = 6, .bonds = 6 });
    try expectMcs(&.{ "CC1CCCCC1", "CC1CCCC=C1" }, cro, .{ .atoms = 2, .bonds = 1 });
    try expectMcs(&.{ "CC1CCCCC1", "CC1CCCC=C1" }, .{}, .{ .atoms = 7, .bonds = 6 });
    // Naphthalene against decalin with any bond: the whole ring system.
    try expectMcs(&.{ "c1ccc2ccccc2c1", "C1CCC2CCCCC2C1" }, .{ .complete_rings_only = true, .bond_compare = .any }, .{ .atoms = 10, .bonds = 11 });
    // Indane against tetralin: the benzene ring and its two substituents,
    // but neither second ring.
    try expectMcs(&.{ "c1ccc2CCCc2c1", "c1ccc2CCCCc2c1" }, cro, .{ .atoms = 6, .bonds = 6 });
    try expectMcs(&.{ "c1ccc2CCCc2c1", "c1ccc2CCCCc2c1" }, .{}, .{ .atoms = 9, .bonds = 9 });
}

test "threshold" {
    const mols = [_][]const u8{ "CCCO", "CCCN", "OCCC", "C" };
    try expectMcs(&mols, .{}, .{ .atoms = 1, .bonds = 0 });
    try expectMcs(&mols, .{ .threshold = 0.75 }, .{ .atoms = 3, .bonds = 2 });
    try expectMcs(&mols, .{ .threshold = 0.5 }, .{ .atoms = 4, .bonds = 3 });
    var res = try mcsOf(&mols, .{ .threshold = 0.5 });
    defer res.deinit();
    try testing.expect(res.mappings[0] != null);
    try testing.expect(res.mappings[1] == null);
    try testing.expect(res.mappings[2] != null);
    try testing.expect(res.mappings[3] == null);
    // Found in every molecule containing it, not only those searched.
    var three = try mcsOf(&.{ "CCCO", "CCCN", "C1CCC1", "OCCC", "CCCCO" }, .{ .threshold = 0.4 });
    defer three.deinit();
    try testing.expectEqual(@as(u32, 4), three.num_atoms);
    try testing.expect(three.mappings[0] != null and three.mappings[3] != null and three.mappings[4] != null);
    try testing.expectError(error.InvalidThreshold, mcsOf(&mols, .{ .threshold = 1.5 }));
    try testing.expectError(error.TooFewMolecules, mcsOf(mols[0..1], .{}));
}

test "maximize atoms instead of bonds" {
    // Cyclopropane plus a methyl (4 bonds, 4 atoms) against butane: three
    // bonds either way, but the chain has four atoms.
    try expectMcs(&.{ "CC1CC1", "CCCCC" }, .{}, .{ .atoms = 4, .bonds = 3 });
    // A fused ring system with few atoms against a long chain.
    try expectMcs(&.{ "C1CC2CCC1C2CCO", "C1CC2CCC1C2.CCCCCCCO" }, .{}, .{ .atoms = 7, .bonds = 8 });
    try expectMcs(&.{ "C1CC2CCC1C2CCO", "C1CC2CCC1C2.CCCCCCCO" }, .{ .maximize_bonds = false }, .{ .atoms = 8, .bonds = 7 });
}

test "several molecules" {
    try expectMcs(&.{ "c1ccccc1CCN", "c1ccccc1CCO", "c1ccccc1CC(=O)O" }, .{}, .{ .atoms = 8, .bonds = 8 });
    try expectMcs(&.{ "c1ccccc1CCN", "c1ccccc1CCO", "Cc1ccccc1" }, .{}, .{ .atoms = 7, .bonds = 7 });
    // The ring closure of the first two is missing from the third.
    try expectMcs(&.{ "C1CCCCC1", "C1CCCCC1C", "CCCCCCC" }, .{}, .{ .atoms = 6, .bonds = 5 });
}

test "independent of atom order and molecule order" {
    const sets = [_][]const []const u8{
        &.{ "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O", "c1ccccc1C(=O)OC" },
        &.{ "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CN1C=NC2=C1C(=O)NC(=O)N2C", "O=C1NC(=O)c2[nH]cnc2N1" },
        &.{ "c1ccc2ccccc2c1CCN", "c1ccc2ccccc2c1OCCN", "NCCc1ccc(O)cc1" },
    };
    for (sets) |set| {
        var reference = try mcsOf(set, .{});
        defer reference.deinit();
        var shuffled: [3][]u8 = undefined;
        for (0..4) |seed| {
            for (set, 0..) |s, i| {
                var m = try root.parseSmiles(testing.allocator, s, .{});
                defer m.deinit();
                shuffled[i] = try root.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed * 7 + i });
            }
            defer for (shuffled) |s| testing.allocator.free(s);
            // Rotate the molecule order as well.
            const r = seed % 3;
            const order = [3][]const u8{ shuffled[r], shuffled[(r + 1) % 3], shuffled[(r + 2) % 3] };
            var res = try mcsOf(&order, .{});
            defer res.deinit();
            try testing.expectEqual(reference.num_atoms, res.num_atoms);
            try testing.expectEqual(reference.num_bonds, res.num_bonds);
            try testing.expectEqualStrings(reference.smarts, res.smarts);
        }
    }
}

test "the work limit cuts the search short" {
    const pair = [_][]const u8{
        "CCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCC=CCCCCCCCC",
        "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCCCC",
    };
    var full = try mcsOf(&pair, .{});
    defer full.deinit();
    try testing.expect(!full.canceled);
    var cut = try mcsOf(&pair, .{ .max_steps = 10 });
    defer cut.deinit();
    try testing.expect(cut.canceled);
    try testing.expect(cut.num_bonds <= full.num_bonds);
    // The same limit gives the same answer.
    var again = try mcsOf(&pair, .{ .max_steps = 10 });
    defer again.deinit();
    try testing.expectEqualStrings(cut.smarts, again.smarts);

    const Flag = struct {
        fn always() bool {
            return true;
        }
    };
    var interrupt: Interrupt = .{ .requested = Flag.always, .interrupted = true };
    var stopped = try mcsOf(&pair, .{ .interrupt = &interrupt });
    defer stopped.deinit();
    try testing.expect(stopped.canceled);
}

test "a mapping search cut short marks the result canceled" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const smiles = [_][]const u8{ "CCCO", "CCCN", "OCCC", "C" };
    var mols: [smiles.len]Mol = undefined;
    for (&mols, smiles) |*m, s| m.* = try root.parseSmiles(arena, s, .{});
    const options: Options = .{ .threshold = 0.5 };
    var labels: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    var graphs: [smiles.len]Graph = undefined;
    for (&mols, &graphs, 0..) |*m, *g, i| g.* = try Graph.build(arena, m, i, options, &labels);
    std.mem.sort(Graph, &graphs, {}, Graph.lessThan);
    var search = try Search.init(arena, &graphs, options, 2, labels.count());
    try search.run();
    try testing.expect(!search.canceled);
    // Forget a mapping, then look for it again with an interrupt pending:
    // the molecule is left without one, and the result must say why.
    var dropped = false;
    for (search.best.maps, 0..) |m, i| {
        if (m != null and i != search.best.q) {
            search.best.maps[i] = null;
            dropped = true;
            break;
        }
    }
    try testing.expect(dropped);
    const Flag = struct {
        fn always() bool {
            return true;
        }
    };
    var interrupt: Interrupt = .{ .requested = Flag.always, .interrupted = true };
    search.opts.interrupt = &interrupt;
    try search.mapRest();
    try testing.expect(search.canceled);
}

test "SMARTS with more than 99 ring closures open at once" {
    // A wheel: every spoke but one closes a ring at the hub.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    const n = 105;
    try text.append(testing.allocator, '*');
    for (1..n) |i| try text.print(testing.allocator, "%({d})", .{i});
    try text.appendSlice(testing.allocator, "C%(500)");
    for (1..n) |i| try text.print(testing.allocator, "C%({d})", .{i});
    try text.appendSlice(testing.allocator, "%(500)");
    var res = try mcsOf(&.{ text.items, text.items }, .{});
    defer res.deinit();
    try testing.expectEqual(@as(u32, n + 1), res.num_atoms);
    try testing.expectEqual(@as(u32, 2 * n), res.num_bonds);
    try testing.expect(std.mem.indexOf(u8, res.smarts, "%(100)") != null);
}

test "SMARTS spells out the alternatives" {
    var res = try mcsOf(&.{ "c1ccccc1C", "C1CCCCC1" }, .{});
    defer res.deinit();
    try testing.expectEqualStrings("[#6]1-,:[#6]-,:[#6]-,:[#6]-,:[#6]-,:[#6]-,:1", res.smarts);
    var any = try mcsOf(&.{ "NCO", "CCO" }, .{ .atom_compare = .any });
    defer any.deinit();
    try testing.expect(std.mem.indexOf(u8, any.smarts, "[#6,#7]") != null);
    var ring = try mcsOf(&.{ "c1ccccc1CC", "C1CCCCC1CC" }, .{ .ring_matches_ring_only = true });
    defer ring.deinit();
    try testing.expect(std.mem.indexOf(u8, ring.smarts, "&!R") != null);
    try testing.expect(std.mem.indexOf(u8, ring.smarts, ";@") != null);
    var iso = try mcsOf(&.{ "[13CH3]CO", "CCO" }, .{ .atom_compare = .isotopes });
    defer iso.deinit();
    try testing.expectEqualStrings("[0*]-[0*]", iso.smarts);
}
