//! Clustering by RASCAL maximum common edge subgraphs: RDKit's
//! `rdRascalMCES.RascalCluster` (`RascalCluster.cpp`), the fuzzy clustering
//! of Raymond and Willett ("A line graph algorithm for clustering chemical
//! structures based on common substructural cores", MATCH 48, 197-207,
//! 2003), and `RascalButinaCluster` (`RascalButinaCluster.cpp`), Butina's
//! sphere exclusion over the same proximity graph. Ported function by
//! function; each names its counterpart.
//!
//! Both start from the proximity graph (`buildProximityGraph`): the MCES of
//! every pair of molecules at `Options.similarity_cutoff`, cut down to
//! fragments of at least three atoms and to the two largest fragments, and
//! its Johnson similarity; pairs at or above the cutoff are its edges.
//! `cluster` then splits the graph into connected parts, makes for every
//! molecule clusters of the neighbours whose MCESs with it share a large
//! enough MCES of their own (`makeSubClusters`, scored by `g_ij`), merges
//! clusters with enough members in common, and lists the molecules without
//! a neighbour as a last cluster (possibly empty); a molecule can be in
//! several clusters. `butinaCluster` puts every molecule in exactly one
//! cluster.
//!
//! RDKit sorts with `std::sort`, which leaves the order of equal elements
//! to the implementation; here those sorts are stable, so ties keep the
//! order of the molecule numbers. The clusters and their members are
//! RDKit's; the order of clusters of the same size, and of members with
//! the same mean similarity, can differ. The answer depends on the order of
//! the molecules, as RDKit's does (which neighbour starts a sub-cluster,
//! which of two equal Butina clusters is taken), and through the MCESs on
//! the order of their atoms unless `Options.search.canonical_order` is set.
//! Where RDKit raises (an MCES that cannot be sanitized as a molecule of
//! its own), the pair is kept in the graph but takes part in no sub-cluster
//! comparison.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rascal = @import("rascal.zig");
const parallel = @import("parallel.zig");

const Mol = mol_mod.Mol;
const Pair = rascal.Pair;

/// RDKit's `RascalClusterOptions`, with its defaults.
pub const Options = struct {
    /// Pairs of molecules with an MCES at least this similar are neighbours.
    similarity_cutoff: f64 = 0.7,
    /// Penalty for each fragment of an MCES beyond the first (`g_ij`).
    a: f64 = 0.05,
    /// Weight of bonds over atoms (`g_ij`).
    b: f64 = 2.0,
    /// Fragments with more bonds than this count in `g_ij` (p in the paper).
    min_frag_size: u32 = 3,
    /// Two neighbours of a molecule join its sub-cluster when the MCES of
    /// their MCESs with it scores above this (S_a in the paper).
    min_intra_cluster_sim: f64 = 0.9,
    /// Clusters are merged when the fraction of the smaller one they share
    /// is above this (S_b in the paper).
    cluster_merge_sim: f64 = 0.6,
    /// Fragments kept of each MCES of the proximity graph.
    max_num_frags: u32 = 2,
    /// Options of every MCES search, RDKit's defaults. The proximity graph
    /// replaces its `similarity_threshold` by `similarity_cutoff`; the
    /// searches between MCESs keep it, as RDKit's call with default
    /// options does. Its `interrupt` is not used: see `interrupt_requested`.
    search: rascal.Options = .{},
    /// Checked during each search, which then returns the best MCES so far
    /// (RDKit's per-search timeout). Called on the thread doing the search.
    interrupt_requested: ?*const fn () bool = null,
    /// Called on that thread before each search starts (to set a deadline).
    search_started: ?*const fn () void = null,
};

/// Lists of molecule indices.
pub const Clusters = struct {
    arena: std.heap.ArenaAllocator,
    items: []const []const u32,

    pub fn deinit(self: *Clusters) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// RDKit's `ClusNode`, for the pair (`i`, `j`), `i` < `j`.
const Node = struct {
    sim: f64 = 0,
    /// RDKit's `d_res` is set: the pair is an edge.
    edge: bool = false,
    /// `getMcesMol` of the edge's MCES (from molecule `i`); null when it
    /// could not be sanitized, or when not wanted.
    mces: ?Mol = null,
};

/// The proximity graph over `n` molecules: one node per unordered pair.
const Graph = struct {
    n: usize,
    nodes: []Node,

    fn index(self: *const Graph, i: usize, j: usize) usize {
        const lo = @min(i, j);
        const hi = @max(i, j);
        // Row lo holds pairs (lo, lo+1) .. (lo, n-1).
        return lo * self.n - lo * (lo + 1) / 2 + (hi - lo - 1);
    }

    fn get(self: *const Graph, i: usize, j: usize) *Node {
        return &self.nodes[self.index(i, j)];
    }

    fn isEdge(self: *const Graph, i: usize, j: usize) bool {
        return i != j and self.get(i, j).edge;
    }

    /// `proxGraph[i][j].d_sim` (0 on the diagonal).
    fn sim(self: *const Graph, i: usize, j: usize) f64 {
        return if (i == j) 0 else self.get(i, j).sim;
    }
};

/// Runs `body(context, worker_allocator, scratch, index)` for each index,
/// on the pool's workers or, without a pool, here. The first error is
/// returned once all items are done.
fn runItems(gpa: Allocator, pool: ?*parallel.Pool, n: usize, context: anytype, comptime body: anytype) !void {
    const errors = try gpa.alloc(?anyerror, n);
    defer gpa.free(errors);
    @memset(errors, null);
    const Ctx = @TypeOf(context);
    const Run = struct {
        context: Ctx,
        errors: []?anyerror,
        fn item(run: *const @This(), worker: *parallel.Worker, i: usize) void {
            body(run.context, worker.allocator(), worker.scratch(), i) catch |err| {
                run.errors[i] = err;
            };
        }
    };
    const run: Run = .{ .context = context, .errors = errors };
    if (pool) |p| {
        p.forEach(n, .{}, &run, Run.item);
    } else {
        var persistent: std.heap.ArenaAllocator = .init(gpa);
        defer persistent.deinit();
        var scratch: std.heap.ArenaAllocator = .init(gpa);
        defer scratch.deinit();
        for (0..n) |i| {
            _ = scratch.reset(.retain_capacity);
            body(context, persistent.allocator(), scratch.allocator(), i) catch |err| {
                errors[i] = err;
            };
        }
    }
    for (errors) |e| if (e) |err| return err;
}

/// One MCES search with the interrupt and the start hook of `options`, on
/// copies of the molecules (a `Mol` caches its rings, so the originals are
/// not touched by several threads).
fn search(scratch: Allocator, m1: *const Mol, m2: *const Mol, mces_options: rascal.Options, options: *const Options) !rascal.Results {
    var a = try m1.clone(scratch);
    var b = try m2.clone(scratch);
    var opts = mces_options;
    var interrupt: rascal.Interrupt = undefined;
    opts.interrupt = null;
    if (options.interrupt_requested) |f| {
        interrupt = .{ .requested = f };
        opts.interrupt = &interrupt;
    }
    if (options.search_started) |f| f();
    return rascal.findMces(scratch, &a, &b, opts);
}

/// Fragments of the matched part of molecule 1 (`makeMolFrags(1)` and
/// `getMolFrags`), numbered by their lowest atom.
const Frags = struct {
    of_atom: []i32,
    atoms: []u32,
    bonds: []u32,
};

fn fragments(arena: Allocator, mol: *const Mol, bonds: []const Pair, atoms: []const Pair) !Frags {
    const n = mol.numAtoms();
    const parent = try arena.alloc(u32, n);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    const in_set = try arena.alloc(bool, n);
    @memset(in_set, false);
    for (atoms) |am| in_set[am[0]] = true;
    const find = struct {
        fn f(par: []u32, x: u32) u32 {
            var r = x;
            while (par[r] != r) r = par[r];
            return r;
        }
    }.f;
    for (bonds) |bm| {
        const b = mol.bonds.items[bm[0]];
        if (!in_set[b.begin] or !in_set[b.end]) continue;
        const ra = find(parent, b.begin);
        const rb = find(parent, b.end);
        if (ra != rb) parent[@max(ra, rb)] = @min(ra, rb);
    }
    const of_atom = try arena.alloc(i32, n);
    @memset(of_atom, -1);
    const id_of_root = try arena.alloc(i32, n);
    @memset(id_of_root, -1);
    var count: u32 = 0;
    for (0..n) |i| {
        if (!in_set[i]) continue;
        const r = find(parent, @intCast(i));
        if (id_of_root[r] < 0) {
            id_of_root[r] = @intCast(count);
            count += 1;
        }
        of_atom[i] = id_of_root[r];
    }
    const ac = try arena.alloc(u32, count);
    const bc = try arena.alloc(u32, count);
    @memset(ac, 0);
    @memset(bc, 0);
    for (of_atom) |f| if (f >= 0) {
        ac[@intCast(f)] += 1;
    };
    for (bonds) |bm| {
        const b = mol.bonds.items[bm[0]];
        if (of_atom[b.begin] >= 0 and of_atom[b.end] >= 0) bc[@intCast(of_atom[b.begin])] += 1;
    }
    return .{ .of_atom = of_atom, .atoms = ac, .bonds = bc };
}

/// `rebuildFromFrags`: the matches in the fragments `keep` marks.
fn keepFrags(arena: Allocator, mol: *const Mol, f: Frags, keep: []const bool, bonds: *[]const Pair, atoms: *[]const Pair) !void {
    var nb: std.ArrayList(Pair) = .empty;
    for (bonds.*) |bm| {
        const fr = f.of_atom[mol.bonds.items[bm[0]].begin];
        if (fr >= 0 and keep[@intCast(fr)]) try nb.append(arena, bm);
    }
    var na: std.ArrayList(Pair) = .empty;
    for (atoms.*) |am| {
        const fr = f.of_atom[am[0]];
        if (fr >= 0 and keep[@intCast(fr)]) try na.append(arena, am);
    }
    bonds.* = nb.items;
    atoms.* = na.items;
}

/// `RascalResult::trimSmallFrags`: drops fragments of fewer than
/// `min_atoms` atoms.
fn trimSmallFrags(arena: Allocator, mol: *const Mol, bonds: *[]const Pair, atoms: *[]const Pair, min_atoms: u32) !void {
    const f = try fragments(arena, mol, bonds.*, atoms.*);
    const keep = try arena.alloc(bool, f.atoms.len);
    for (keep, f.atoms) |*k, a| k.* = a >= min_atoms;
    try keepFrags(arena, mol, f, keep, bonds, atoms);
}

/// `RascalResult::largestFragsOnly`: keeps the `num` fragments with the
/// most atoms, then bonds (nothing changes when there are fewer).
fn largestFragsOnly(arena: Allocator, mol: *const Mol, bonds: *[]const Pair, atoms: *[]const Pair, num: u32) !void {
    const f = try fragments(arena, mol, bonds.*, atoms.*);
    if (num < 1 or f.atoms.len < num) return;
    const order = try arena.alloc(u32, f.atoms.len);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, order, f, struct {
        fn less(fr: Frags, x: u32, y: u32) bool {
            if (fr.atoms[x] == fr.atoms[y]) return fr.bonds[x] > fr.bonds[y];
            return fr.atoms[x] > fr.atoms[y];
        }
    }.less);
    const keep = try arena.alloc(bool, f.atoms.len);
    @memset(keep, false);
    for (order[0..num]) |o| keep[o] = true;
    try keepFrags(arena, mol, f, keep, bonds, atoms);
}

const ProximityContext = struct {
    mols: []const Mol,
    graph: *Graph,
    pairs: []const [2]u32,
    options: *const Options,
    want_mces: bool,
};

/// `calcMolMolSimilarity`.
fn calcMolMolSimilarity(ctx: *const ProximityContext, keep: Allocator, scratch: Allocator, k: usize) !void {
    const i = ctx.pairs[k][0];
    const j = ctx.pairs[k][1];
    const node = ctx.graph.get(i, j);
    node.* = .{};
    var opts = ctx.options.search;
    opts.similarity_threshold = ctx.options.similarity_cutoff;
    opts.all_best_mcess = false;
    const res = try search(scratch, &ctx.mols[i], &ctx.mols[j], opts, ctx.options);
    if (res.items.len == 0 or res.items[0].bond_matches.len == 0) return;
    var bonds = res.items[0].bond_matches;
    var atoms = res.items[0].atom_matches;
    const m1 = &ctx.mols[i];
    try trimSmallFrags(scratch, m1, &bonds, &atoms, 3);
    try largestFragsOnly(scratch, m1, &bonds, &atoms, ctx.options.max_num_frags);
    node.sim = rascal.johnsonSimilarity(bonds.len, atoms.len, m1, &ctx.mols[j]);
    if (node.sim >= opts.similarity_threshold) {
        node.edge = true;
        if (ctx.want_mces) node.mces = try rascal.mcesMol(keep, m1, bonds, atoms);
    }
}

/// `buildProximityGraph`. The MCES molecules are copied to `arena` (they
/// are built in the workers' memory).
fn buildProximityGraph(gpa: Allocator, arena: Allocator, mols: []const Mol, options: *const Options, pool: ?*parallel.Pool, want_mces: bool) !Graph {
    const n = mols.len;
    var graph: Graph = .{ .n = n, .nodes = &.{} };
    if (n < 2) return graph;
    graph.nodes = try arena.alloc(Node, n * (n - 1) / 2);
    @memset(graph.nodes, .{});
    const pairs = try gpa.alloc([2]u32, graph.nodes.len);
    defer gpa.free(pairs);
    var k: usize = 0;
    for (0..n - 1) |i| for (i + 1..n) |j| {
        pairs[k] = .{ @intCast(i), @intCast(j) };
        k += 1;
    };
    const ctx: ProximityContext = .{ .mols = mols, .graph = &graph, .pairs = pairs, .options = options, .want_mces = want_mces };
    // Workers' memory lasts until the pool is reset; copy what is kept.
    defer if (pool) |p| p.reset();
    if (pool == null) {
        // Built straight into `arena`.
        for (0..pairs.len) |p| {
            var scratch: std.heap.ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            try calcMolMolSimilarity(&ctx, arena, scratch.allocator(), p);
        }
        return graph;
    }
    try runItems(gpa, pool, pairs.len, &ctx, calcMolMolSimilarity);
    for (graph.nodes) |*node| {
        if (node.mces) |*m| node.mces = try m.clone(arena);
    }
    return graph;
}

/// `disconnectProximityGraphs`: the connected parts of the graph, each
/// sorted, in order of their first molecule.
fn disconnectProximityGraphs(arena: Allocator, graph: *const Graph) ![]const []const u32 {
    const n = graph.n;
    var out: std.ArrayList([]const u32) = .empty;
    const done = try arena.alloc(bool, n);
    @memset(done, false);
    var queue: std.ArrayList(u32) = .empty;
    for (0..n) |start| {
        if (done[start]) continue;
        var nodes: std.ArrayList(u32) = .empty;
        queue.clearRetainingCapacity();
        try queue.append(arena, @intCast(start));
        try nodes.append(arena, @intCast(start));
        done[start] = true;
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const next = queue.items[head];
            for (0..n) |i| {
                if (!done[i] and graph.isEdge(next, i)) {
                    try queue.append(arena, @intCast(i));
                    try nodes.append(arena, @intCast(i));
                    done[i] = true;
                }
            }
        }
        std.mem.sort(u32, nodes.items, {}, std.sort.asc(u32));
        try out.append(arena, nodes.items);
    }
    return out.items;
}

/// `g_ij`: atoms plus weighted bonds of an MCES molecule, less a penalty
/// for each fragment beyond the first that has more than `p` bonds (all
/// fragments when none has).
fn gIJ(arena: Allocator, mol: *const Mol, a: f64, b: f64, p: u32) !f64 {
    const n = mol.numAtoms();
    const parent = try arena.alloc(u32, n);
    for (parent, 0..) |*x, i| x.* = @intCast(i);
    const find = struct {
        fn f(par: []u32, x: u32) u32 {
            var r = x;
            while (par[r] != r) r = par[r];
            return r;
        }
    }.f;
    for (mol.bonds.items) |bond| {
        const ra = find(parent, bond.begin);
        const rb = find(parent, bond.end);
        if (ra != rb) parent[ra] = rb;
    }
    const bonds_of_root = try arena.alloc(u32, n);
    @memset(bonds_of_root, 0);
    for (mol.bonds.items) |bond| bonds_of_root[find(parent, bond.begin)] += 1;
    var n_frags: u32 = 0;
    var big: u32 = 0;
    for (0..n) |i| {
        if (find(parent, @intCast(i)) != i) continue;
        n_frags += 1;
        if (bonds_of_root[i] > p) big += 1;
    }
    if (big == 0) big = n_frags;
    var g: f64 = @floatFromInt(n);
    g += b * (1.0 - a * (@as(f64, @floatFromInt(big)) - 1.0)) * @as(f64, @floatFromInt(mol.numBonds()));
    return g;
}

/// A neighbour of a molecule: an edge of the graph.
const Nbor = struct { lo: u32, hi: u32, sim: f64, mces: ?*const Mol };

/// `makeSubClusters` for the neighbours of one molecule, sorted by
/// similarity.
fn makeSubClusters(arena: Allocator, nbors: []const Nbor, options: *const Options) ![]const []const u32 {
    var out: std.ArrayList([]const u32) = .empty;
    var left: std.ArrayList(Nbor) = .empty;
    try left.appendSlice(arena, nbors);
    var taken: std.ArrayList(bool) = .empty;
    while (left.items.len != 0) {
        var members: std.ArrayList(u32) = .empty;
        const front = left.items[0];
        try members.appendSlice(arena, &.{ front.lo, front.hi });
        try taken.resize(arena, left.items.len);
        @memset(taken.items, false);
        if (front.mces) |m1| {
            const g12 = try gIJ(arena, m1, options.a, options.b, options.min_frag_size);
            for (left.items[1..], 1..) |other, k| {
                const m2 = other.mces orelse continue;
                const g13 = try gIJ(arena, m2, options.a, options.b, options.min_frag_size);
                var opts = options.search;
                opts.all_best_mcess = false;
                const res = try search(arena, m1, m2, opts, options);
                if (res.items.len == 0 or res.items[0].bond_matches.len == 0) continue;
                const r = res.items[0];
                var both = (try rascal.mcesMol(arena, m1, r.bond_matches, r.atom_matches)) orelse continue;
                const g1213 = try gIJ(arena, &both, options.a, options.b, options.min_frag_size);
                const s = g1213 / @min(g12, g13);
                if (s > options.min_intra_cluster_sim) {
                    try members.appendSlice(arena, &.{ other.hi, other.lo });
                    taken.items[k] = true;
                }
            }
        }
        taken.items[0] = true;
        var w: usize = 0;
        for (left.items, taken.items) |x, t| {
            if (t) continue;
            left.items[w] = x;
            w += 1;
        }
        left.shrinkRetainingCapacity(w);
        std.mem.sort(u32, members.items, {}, std.sort.asc(u32));
        try out.append(arena, dedupSorted(members.items));
    }
    return out.items;
}

fn dedupSorted(items: []u32) []u32 {
    if (items.len == 0) return items;
    var w: usize = 1;
    for (items[1..]) |x| {
        if (x != items[w - 1]) {
            items[w] = x;
            w += 1;
        }
    }
    return items[0..w];
}

/// The neighbours of molecule `i` within `part`, by decreasing similarity
/// (ties in molecule order).
fn neighbours(arena: Allocator, graph: *const Graph, part: []const u32, i: u32) ![]Nbor {
    var nbors: std.ArrayList(Nbor) = .empty;
    for (part) |j| {
        if (!graph.isEdge(i, j)) continue;
        const node = graph.get(i, j);
        try nbors.append(arena, .{
            .lo = @min(i, j),
            .hi = @max(i, j),
            .sim = node.sim,
            .mces = if (node.mces) |*m| m else null,
        });
    }
    std.mem.sort(Nbor, nbors.items, {}, struct {
        fn less(_: void, x: Nbor, y: Nbor) bool {
            return x.sim > y.sim;
        }
    }.less);
    return nbors.items;
}

const SubClusterContext = struct {
    graph: *const Graph,
    part: []const u32,
    options: *const Options,
    out: [][]const []const u32,
};

fn subClustersOf(ctx: *const SubClusterContext, keep: Allocator, scratch: Allocator, k: usize) !void {
    const nbors = try neighbours(scratch, ctx.graph, ctx.part, ctx.part[k]);
    if (nbors.len == 0) {
        ctx.out[k] = &.{};
        return;
    }
    const subs = try makeSubClusters(scratch, nbors, ctx.options);
    const copy = try keep.alloc([]const u32, subs.len);
    for (copy, subs) |*c, s| c.* = try keep.dupe(u32, s);
    ctx.out[k] = copy;
}

/// `formInitialClusters`, the sub-clusters of every molecule of a part,
/// sorted by size and first member, duplicates dropped.
fn formInitialClusters(gpa: Allocator, arena: Allocator, graph: *const Graph, part: []const u32, options: *const Options, pool: ?*parallel.Pool) ![][]u32 {
    var clusters: std.ArrayList([]u32) = .empty;
    if (part.len < 2) return clusters.items;
    const per = try gpa.alloc([]const []const u32, part.len);
    defer gpa.free(per);
    const ctx: SubClusterContext = .{ .graph = graph, .part = part, .options = options, .out = per };
    defer if (pool) |p| p.reset();
    if (pool == null) {
        for (0..part.len) |k| {
            var scratch: std.heap.ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            try subClustersOf(&ctx, arena, scratch.allocator(), k);
        }
    } else try runItems(gpa, pool, part.len, &ctx, subClustersOf);
    for (per) |subs| for (subs) |s| try clusters.append(arena, try arena.dupe(u32, s));
    // Clusters of the same size and first member keep the order they were
    // made in, and only neighbouring duplicates are dropped (`std::unique`):
    // the order decides which clusters `mergeClusters` compares while they
    // grow.
    std.mem.sort([]u32, clusters.items, {}, struct {
        fn less(_: void, x: []u32, y: []u32) bool {
            if (x.len != y.len) return x.len > y.len;
            return x[0] < y[0];
        }
    }.less);
    var w: usize = 0;
    for (clusters.items) |c| {
        if (w > 0 and std.mem.eql(u32, clusters.items[w - 1], c)) continue;
        clusters.items[w] = c;
        w += 1;
    }
    return clusters.items[0..w];
}

/// `mergeClusters`.
fn mergeClusters(arena: Allocator, clusters_in: [][]u32, options: *const Options) ![][]u32 {
    var out: std.ArrayList([]u32) = .empty;
    try out.appendSlice(arena, clusters_in);
    if (out.items.len < 2) return out.items;
    var i: usize = 0;
    while (i + 1 < out.items.len) : (i += 1) {
        for (i + 1..out.items.len) |j| {
            const ci = out.items[i];
            const cj = out.items[j];
            var common: usize = 0;
            var x: usize = 0;
            var y: usize = 0;
            while (x < ci.len and y < cj.len) {
                if (ci[x] < cj[y]) {
                    x += 1;
                } else if (cj[y] < ci[x]) {
                    y += 1;
                } else {
                    common += 1;
                    x += 1;
                    y += 1;
                }
            }
            // An emptied cluster gives 0/0, which is not above the limit.
            const s = @as(f64, @floatFromInt(common)) / @min(@as(f64, @floatFromInt(ci.len)), @as(f64, @floatFromInt(cj.len)));
            if (s > options.cluster_merge_sim) {
                var merged = try arena.alloc(u32, ci.len + cj.len);
                @memcpy(merged[0..ci.len], ci);
                @memcpy(merged[ci.len..], cj);
                std.mem.sort(u32, merged, {}, std.sort.asc(u32));
                out.items[i] = dedupSorted(merged);
                out.items[j] = &.{};
            }
        }
        var w: usize = 0;
        for (out.items) |c| {
            if (c.len == 0) continue;
            out.items[w] = c;
            w += 1;
        }
        out.shrinkRetainingCapacity(w);
    }
    return out.items;
}

/// `sortClusterMembersByMeanSim`: members by decreasing mean similarity to
/// the other members (ties in molecule order).
fn sortClusterMembersByMeanSim(arena: Allocator, graph: *const Graph, clusters: [][]u32) !void {
    const Entry = struct { mol: u32, mean: f64 };
    for (clusters) |clus| {
        const entries = try arena.alloc(Entry, clus.len);
        for (clus, entries) |m, *e| {
            var tot: f64 = 0;
            for (clus) |o| {
                if (o != m) tot += graph.sim(m, o);
            }
            e.* = .{ .mol = m, .mean = tot / @as(f64, @floatFromInt(clus.len -| 1)) };
        }
        std.mem.sort(Entry, entries, {}, struct {
            fn less(_: void, x: Entry, y: Entry) bool {
                return x.mean > y.mean;
            }
        }.less);
        for (clus, entries) |*m, e| m.* = e.mol;
    }
}

/// RDKit's `RascalCluster`: fuzzy clusters of `mols`, largest first, then
/// one last cluster of the molecules with no neighbour (empty when every
/// molecule has one). Members are sorted by their mean similarity to the
/// rest of their cluster. `pool` runs the MCES searches in parallel; the
/// answer is the same for any number of threads (unless a search is
/// interrupted).
pub fn cluster(gpa: Allocator, mols: []const Mol, options: Options, pool: ?*parallel.Pool) !Clusters {
    var result: Clusters = .{ .arena = .init(gpa), .items = &.{} };
    errdefer result.arena.deinit();
    const arena = result.arena.allocator();
    const graph = try buildProximityGraph(gpa, arena, mols, &options, pool, true);
    const parts = try disconnectProximityGraphs(arena, &graph);
    // `makeClusters`.
    var clusters: std.ArrayList([]u32) = .empty;
    for (parts) |part| {
        const initial = try formInitialClusters(gpa, arena, &graph, part, &options, pool);
        const merged = try mergeClusters(arena, initial, &options);
        try clusters.appendSlice(arena, merged);
    }
    std.mem.sort([]u32, clusters.items, {}, struct {
        fn less(_: void, x: []u32, y: []u32) bool {
            return x.len > y.len;
        }
    }.less);
    // `collectSingletons`.
    var singles: std.ArrayList(u32) = .empty;
    for (0..mols.len) |i| {
        const single = for (0..mols.len) |j| {
            if (graph.isEdge(i, j)) break false;
        } else true;
        if (single) try singles.append(arena, @intCast(i));
    }
    try clusters.append(arena, singles.items);
    try sortClusterMembersByMeanSim(arena, &graph, clusters.items);
    const items = try arena.alloc([]const u32, clusters.items.len);
    for (items, clusters.items) |*d, c| d.* = c;
    result.items = items;
    return result;
}

/// An edge of the proximity graph: molecules `i` < `j` and the similarity
/// of their trimmed MCES.
pub const Edge = struct { i: u32, j: u32, sim: f64 };

/// The edges of the proximity graph both clusterings start from
/// (`buildProximityGraph`), in order of `i`, then `j`.
pub fn proximityEdges(gpa: Allocator, mols: []const Mol, options: Options, pool: ?*parallel.Pool) ![]Edge {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const graph = try buildProximityGraph(gpa, arena_state.allocator(), mols, &options, pool, false);
    var edges: std.ArrayList(Edge) = .empty;
    errdefer edges.deinit(gpa);
    for (0..mols.len) |i| for (i + 1..mols.len) |j| {
        const node = graph.get(i, j);
        if (node.edge) try edges.append(gpa, .{ .i = @intCast(i), .j = @intCast(j), .sim = node.sim });
    };
    return edges.toOwnedSlice(gpa);
}

/// Butina's order of neighbour lists: longer first, then the larger list.
fn nborListBefore(_: void, x: []u32, y: []u32) bool {
    if (x.len == y.len) return std.mem.order(u32, x, y) == .gt;
    return x.len > y.len;
}

/// RDKit's `RascalButinaCluster`: every molecule in one cluster. Each
/// cluster is a molecule followed by its remaining neighbours in order of
/// decreasing similarity; clusters come in the order they were formed.
pub fn butinaCluster(gpa: Allocator, mols: []const Mol, options: Options, pool: ?*parallel.Pool) !Clusters {
    var result: Clusters = .{ .arena = .init(gpa), .items = &.{} };
    errdefer result.arena.deinit();
    const arena = result.arena.allocator();
    const graph = try buildProximityGraph(gpa, arena, mols, &options, pool, false);
    // `buildNborLists`.
    var lists: std.ArrayList([]u32) = .empty;
    const all = try arena.alloc(u32, mols.len);
    for (all, 0..) |*x, i| x.* = @intCast(i);
    for (0..mols.len) |i| {
        const nbors = try neighbours(arena, &graph, all, @intCast(i));
        const list = try arena.alloc(u32, nbors.len + 1);
        list[0] = @intCast(i);
        for (nbors, list[1..]) |nb, *l| l.* = if (nb.lo == i) nb.hi else nb.lo;
        try lists.append(arena, list);
    }
    std.mem.sort([]u32, lists.items, {}, nborListBefore);
    // `formClusters`.
    var clusters: std.ArrayList([]const u32) = .empty;
    const in_front = try arena.alloc(bool, mols.len);
    while (lists.items.len != 0) {
        const front = lists.items[0];
        try clusters.append(arena, front);
        @memset(in_front, false);
        for (front) |m| in_front[m] = true;
        lists.items[0] = &.{};
        var w: usize = 0;
        for (lists.items) |list| {
            var k: usize = 0;
            for (list) |m| {
                if (in_front[m]) continue;
                list[k] = m;
                k += 1;
            }
            if (k == 0) continue;
            lists.items[w] = list[0..k];
            w += 1;
        }
        lists.shrinkRetainingCapacity(w);
        std.mem.sort([]u32, lists.items, {}, nborListBefore);
    }
    result.items = clusters.items;
    return result;
}

// ---------------------------------------------------------------------
// Tests

const testing = std.testing;
const root = @import("root.zig");

fn readMols(smiles: []const []const u8) ![]Mol {
    const mols = try testing.allocator.alloc(Mol, smiles.len);
    for (mols, smiles) |*m, s| m.* = try root.parseSmiles(testing.allocator, s, .{});
    return mols;
}

fn freeMols(mols: []Mol) void {
    for (mols) |*m| m.deinit();
    testing.allocator.free(mols);
}

test "proximity graph index" {
    const g: Graph = .{ .n = 5, .nodes = &.{} };
    var k: usize = 0;
    for (0..4) |i| for (i + 1..5) |j| {
        try testing.expectEqual(k, g.index(i, j));
        try testing.expectEqual(k, g.index(j, i));
        k += 1;
    };
}

// RDKit 2026.09.2's `RascalCluster` and `RascalButinaCluster` give the same
// clusters for these molecules.
test "clusters of a small set" {
    const mols = try readMols(&.{
        "c1ccccc1CCN", "c1ccccc1CCO", "c1ccccc1CCCN",  "c1ccccc1CCS",
        "CCCCCCCCCC",  "CCCCCCCCCO",  "OC(=O)C1CCCC1",
    });
    defer freeMols(mols);
    var res = try cluster(testing.allocator, mols, .{}, null);
    defer res.deinit();
    var but = try butinaCluster(testing.allocator, mols, .{}, null);
    defer but.deinit();
    try expectClusters(&.{ &.{ 0, 1, 3, 2 }, &.{ 4, 5 }, &.{6} }, res.items);
    try expectClusters(&.{ &.{ 3, 0, 1, 2 }, &.{ 5, 4 }, &.{6} }, but.items);
    // The same answer on several threads.
    var pool = try parallel.Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit();
    var res3 = try cluster(testing.allocator, mols, .{}, &pool);
    defer res3.deinit();
    try expectClusters(res.items, res3.items);
}

fn expectClusters(want: []const []const u32, got: []const []const u32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqualSlices(u32, w, g);
}
