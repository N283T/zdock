//! Path and subgraph counts of the hydrogen-free graph: Chi (Kier-Hall
//! connectivity over paths, clusters, path-clusters and chains),
//! KappaShapeIndex, PathCount and MolecularId.
//!
//! RDKit's `FindAllSubgraphsOfLengthN` and `FindAllPathsOfLengthN` leave
//! out bonds to hydrogen atoms (deuterium and the like, which stay atoms);
//! so does the enumeration here. Subgraphs are the connected sets of bonds,
//! enumerated with Wernicke's ESU algorithm over the line graph so that each
//! set comes up once.

const std = @import("std");
const libm = @import("../libm.zig");
const ctx_mod = @import("context.zig");
const element = @import("../element.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;
const Allocator = std.mem.Allocator;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

// ---------------------------------------------------------------------------
// Atomic properties `d` (sigma electrons) and `dv` (valence electrons).

/// Number of neighbours other than hydrogen.
pub fn sigmaElectrons(g: *const Graph, i: u32) f64 {
    var n: u32 = 0;
    for (g.neighbors(i)) |j| n += @intFromBool(g.z[j] != 1);
    return fl(n);
}

/// mordred's `get_valence_electrons`, null where it divides by zero.
pub fn valenceElectrons(g: *const Graph, i: u32) ?f64 {
    const z = g.z[i];
    if (z == 1) return 0;
    const charge: f64 = fl(g.charge[i]);
    const zv = fl(element.outerElectrons(z)) - charge;
    const zz = fl(z) - charge;
    var h: u32 = g.hs[i];
    for (g.neighbors(i)) |j| h += @intFromBool(g.z[j] == 1);
    const den = zz - zv - 1;
    if (den == 0) return null;
    return (zv - fl(h)) / den;
}

// ---------------------------------------------------------------------------
// Subgraph enumeration.

pub const ChiType = enum(u2) { path, cluster, path_cluster, chain };

/// Per order, per type: number of subgraphs and the sums of
/// `prod(P)^-0.5` over them for P = d and P = dv; `bad` marks a product
/// that is not positive (mordred fails the descriptor).
pub const ChiSums = struct {
    count: [4]u64 = .{ 0, 0, 0, 0 },
    sum: [2][4]f64 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } },
    bad: [2][4]bool = .{ .{ false, false, false, false }, .{ false, false, false, false } },
};

const Enumerator = struct {
    g: *const Graph,
    /// Bonds usable in subgraphs (not to hydrogen) and their line-graph
    /// neighbours.
    usable: []const bool,
    props: [2][]const f64,
    order: usize,
    result: *ChiSums,
    sub: []u32,
    in_sub: []bool,
    /// For each bond, how many subgraph bonds it touches or is (the
    /// exclusive neighbourhood test of ESU).
    near: []u32,
    atom_count: []u32,
    scratch_atoms: []u32,
    /// Per depth: the extension still to try and the one handed down, and
    /// the line-graph neighbours of a bond. Reused, since the context's
    /// allocator is an arena that frees nothing until the molecule is done
    /// (lists made and freed per call grew without bound: hundreds of
    /// megabytes for one atom with 24 neighbours).
    rest: []std.ArrayList(u32),
    next: []std.ArrayList(u32),
    nbrs: std.ArrayList(u32) = .empty,
    /// Subgraphs classified since memory was last asked for. The lists
    /// above are reused, so a long enumeration would never ask: a caller
    /// that stops work by refusing memory is asked now and then.
    quiet: u32 = 0,
    ctx: *const Context,

    fn checkIn(self: *Enumerator) Error!void {
        self.quiet += 1;
        if (self.quiet < 1 << 16) return;
        self.quiet = 0;
        try self.ctx.checkIn();
    }

    fn adjacentBonds(self: *Enumerator, b: u32, out: *std.ArrayList(u32), allocator: Allocator) Error!void {
        out.clearRetainingCapacity();
        const e = self.g.bonds[b];
        for ([2]u32{ e.a, e.b }) |atom| {
            for (self.g.neighborBonds(atom)) |c| {
                if (c != b and self.usable[c]) try out.append(allocator, c);
            }
        }
    }

    fn mark(self: *Enumerator, b: u32, delta: i32) void {
        const e = self.g.bonds[b];
        // A bond is "near" the subgraph when it shares an atom with one of
        // its bonds; count per touching subgraph bond.
        for ([2]u32{ e.a, e.b }) |atom| {
            for (self.g.neighborBonds(atom)) |c| {
                if (c == b) continue;
                self.near[c] = @intCast(@as(i64, self.near[c]) + delta);
            }
        }
    }

    fn classify(self: *Enumerator, k: usize) void {
        const g = self.g;
        // Atom degrees inside the subgraph.
        var n_atoms: usize = 0;
        for (self.sub[0..k]) |b| {
            const e = g.bonds[b];
            for ([2]u32{ e.a, e.b }) |atom| {
                if (self.atom_count[atom] == 0) {
                    self.scratch_atoms[n_atoms] = atom;
                    n_atoms += 1;
                }
                self.atom_count[atom] += 1;
            }
        }
        // Connected with k bonds: acyclic exactly when it has k + 1 atoms.
        var t: ChiType = undefined;
        if (n_atoms != k + 1) {
            t = .chain;
        } else {
            var has2 = false;
            var has3 = false;
            for (self.scratch_atoms[0..n_atoms]) |a| {
                const d = self.atom_count[a];
                if (d == 2) has2 = true;
                if (d >= 3) has3 = true;
            }
            t = if (!has3) .path else if (has2) .path_cluster else .cluster;
        }
        const ti = @backingInt(t);
        self.result.count[ti] += 1;
        for (0..2) |p| {
            var c: f64 = 1;
            for (self.scratch_atoms[0..n_atoms]) |a| c *= self.props[p][a];
            if (c <= 0 or std.math.isNan(c)) {
                self.result.bad[p][ti] = true;
            } else {
                self.result.sum[p][ti] += 1.0 / @sqrt(c);
            }
        }
        for (self.scratch_atoms[0..n_atoms]) |a| self.atom_count[a] = 0;
    }

    /// ESU: extend the subgraph `sub[0..k]` (smallest bond `root`) with
    /// bonds from `ext`.
    fn extend(self: *Enumerator, allocator: Allocator, k: usize, ext: []const u32, root: u32) Error!void {
        if (k == self.order) {
            self.classify(k);
            try self.checkIn();
            return;
        }
        const rest = &self.rest[k];
        const next = &self.next[k];
        rest.clearRetainingCapacity();
        try rest.appendSlice(allocator, ext);
        while (rest.items.len > 0) {
            const w = rest.pop().?;
            // New extension: the rest plus the exclusive neighbours of w.
            next.clearRetainingCapacity();
            try next.appendSlice(allocator, rest.items);
            try self.adjacentBonds(w, &self.nbrs, allocator);
            for (self.nbrs.items) |u| {
                if (u <= root or self.in_sub[u] or self.near[u] > 0) continue;
                if (std.mem.indexOfScalar(u32, next.items, u) != null) continue;
                try next.append(allocator, u);
            }
            self.sub[k] = w;
            self.in_sub[w] = true;
            self.mark(w, 1);
            try self.extend(allocator, k + 1, next.items, root);
            self.mark(w, -1);
            self.in_sub[w] = false;
        }
    }
};

/// Chi sums for subgraphs of `order` bonds (order >= 1).
pub fn chiSums(ctx: *Context, order: usize, props: [2][]const f64) Error!ChiSums {
    const allocator = ctx.allocator;
    const g = &(try ctx.view(false, false)).graph;
    const nb = g.bonds.len;
    const usable = try allocator.alloc(bool, nb);
    for (g.bonds, usable) |b, *u| u.* = g.z[b.a] != 1 and g.z[b.b] != 1;
    var result: ChiSums = .{};
    var e: Enumerator = .{
        .ctx = ctx,
        .g = g,
        .usable = usable,
        .props = props,
        .order = order,
        .result = &result,
        .sub = try allocator.alloc(u32, order + 1),
        .in_sub = try allocator.alloc(bool, nb),
        .near = try allocator.alloc(u32, nb),
        .atom_count = try allocator.alloc(u32, g.n),
        .scratch_atoms = try allocator.alloc(u32, order + 2),
        .rest = try allocator.alloc(std.ArrayList(u32), order),
        .next = try allocator.alloc(std.ArrayList(u32), order),
    };
    @memset(e.rest, .empty);
    @memset(e.next, .empty);
    @memset(e.in_sub, false);
    @memset(e.near, 0);
    @memset(e.atom_count, 0);
    var nbrs: std.ArrayList(u32) = .empty;
    defer nbrs.deinit(allocator);
    var ext: std.ArrayList(u32) = .empty;
    defer ext.deinit(allocator);
    for (0..nb) |bi| {
        const b: u32 = @intCast(bi);
        if (!usable[b]) continue;
        try e.adjacentBonds(b, &nbrs, allocator);
        ext.clearRetainingCapacity();
        for (nbrs.items) |u| {
            if (u > b and std.mem.indexOfScalar(u32, ext.items, u) == null) try ext.append(allocator, u);
        }
        e.sub[0] = b;
        e.in_sub[b] = true;
        e.mark(b, 1);
        try e.extend(allocator, 1, ext.items, b);
        e.mark(b, -1);
        e.in_sub[b] = false;
    }
    return result;
}

const ChiCache = struct {
    sums: [8]?ChiSums = @splat(null),
    props: [2][]const f64,
    /// `dv` is undefined for some atom: every dv descriptor fails.
    dv_error: bool,
};

fn chiCache(ctx: *Context) Error!*ChiCache {
    if (ctx.cache.get("chi")) |p| return @ptrCast(@alignCast(p));
    const allocator = ctx.allocator;
    const g = &(try ctx.view(false, false)).graph;
    const d = try allocator.alloc(f64, g.n);
    const dv = try allocator.alloc(f64, g.n);
    var dv_error = false;
    for (0..g.n) |i| {
        d[i] = sigmaElectrons(g, @intCast(i));
        dv[i] = valenceElectrons(g, @intCast(i)) orelse blk: {
            dv_error = true;
            break :blk 0;
        };
    }
    const cache = try allocator.create(ChiCache);
    cache.* = .{ .props = .{ d, dv }, .dv_error = dv_error };
    try ctx.cache.put(allocator, "chi", cache);
    return cache;
}

fn sumsOf(ctx: *Context, order: usize) Error!ChiSums {
    const c = try chiCache(ctx);
    if (c.sums[order]) |s| return s;
    const s = try chiSums(ctx, order, c.props);
    c.sums[order] = s;
    return s;
}

// ---------------------------------------------------------------------------
// Chi

const ChiSpec = struct { t: ChiType, order: u8, prop: u1, averaged: bool };

const chi_specs = blk: {
    var specs: []const ChiSpec = &.{};
    for (0..2) |p| for (3..8) |l| {
        specs = specs ++ [1]ChiSpec{.{ .t = .chain, .order = l, .prop = p, .averaged = false }};
    };
    for (0..2) |p| for (3..7) |l| {
        specs = specs ++ [1]ChiSpec{.{ .t = .cluster, .order = l, .prop = p, .averaged = false }};
    };
    for (0..2) |p| for (4..7) |l| {
        specs = specs ++ [1]ChiSpec{.{ .t = .path_cluster, .order = l, .prop = p, .averaged = false }};
    };
    for (0..2) |p| for ([_]bool{ false, true }) |m| for (0..8) |l| {
        specs = specs ++ [1]ChiSpec{.{ .t = .path, .order = l, .prop = p, .averaged = m }};
    };
    break :blk specs;
};

fn chiName(comptime s: ChiSpec) []const u8 {
    const ct = switch (s.t) {
        .path => "p",
        .cluster => "c",
        .path_cluster => "pc",
        .chain => "ch",
    };
    return std.fmt.comptimePrint("{s}X{s}-{d}{s}", .{ if (s.averaged) "A" else "", ct, s.order, if (s.prop == 0) "d" else "dv" });
}

pub const chi: Family = .{
    .name = "Chi",
    .names = blk: {
        @setEvalBranchQuota(100_000);
        var names: []const []const u8 = &.{};
        for (chi_specs) |s| names = names ++ [1][]const u8{chiName(s)};
        break :blk names;
    },
    .compute = chiCompute,
};

fn chiCompute(ctx: *Context, out: []Value) Error!void {
    const cache = try chiCache(ctx);
    inline for (chi_specs, 0..) |s, k| {
        out[k] = try chiValue(ctx, cache, s);
    }
}

fn chiValue(ctx: *Context, cache: *ChiCache, comptime s: ChiSpec) Error!Value {
    if (s.prop == 1 and cache.dv_error) return .{ .missing = .division_by_zero };
    const p = cache.props[s.prop];
    var count: u64 = 0;
    var x: f64 = 0;
    if (s.order == 0) {
        for (p) |c| {
            if (c <= 0) return .{ .missing = .undefined };
            x += 1.0 / @sqrt(c);
        }
        count = p.len;
    } else {
        const sums = try sumsOf(ctx, s.order);
        const ti = @backingInt(s.t);
        if (sums.bad[s.prop][ti]) return .{ .missing = .undefined };
        x = sums.sum[s.prop][ti];
        count = sums.count[ti];
    }
    if (s.averaged) {
        if (count == 0) return .{ .missing = .division_by_zero };
        x /= fl(count);
    }
    return Value.of(x);
}

// ---------------------------------------------------------------------------
// KappaShapeIndex

pub const kappa_shape_index: Family = .{ .name = "KappaShapeIndex", .names = &.{ "Kier1", "Kier2", "Kier3" }, .compute = kappaCompute };

fn kappaCompute(ctx: *Context, out: []Value) Error!void {
    const a = fl(ctx.mol.numAtoms());
    for (1..4) |order| {
        const p = fl((try sumsOf(ctx, order)).count[@backingInt(ChiType.path)]);
        if (p == 0) {
            out[order - 1] = .{ .missing = .division_by_zero };
            continue;
        }
        const pmin = a - fl(order);
        const pmax: f64 = switch (order) {
            1 => 0.5 * a * (a - 1),
            2 => 0.5 * (a - 1) * (a - 2),
            else => if (@mod(a, 2) == 0) 0.25 * (a - 2) * (a - 2) else 0.25 * (a - 1) * (a - 3),
        };
        const f: f64 = if (order == 3) 4 else 2;
        out[order - 1] = Value.of(f * pmax * pmin / (p * p));
    }
}

// ---------------------------------------------------------------------------
// PathCount

pub const path_count: Family = .{
    .name = "PathCount",
    .names = ctx_mod.numbered("MPC", 2, 10, "") ++ &[_][]const u8{"TMPC10"} ++
        ctx_mod.numbered("piPC", 1, 10, "") ++ &[_][]const u8{"TpiPC10"},
    .compute = pathCount,
};

const PathWalker = struct {
    g: *const Graph,
    on_path: []bool,
    start: u32,
    count: *[11]f64,
    pi: *[11]f64,

    fn walk(self: *PathWalker, u: u32, len: usize, w: f64) void {
        if (len > 0 and u > self.start) {
            self.count[len] += 1;
            self.pi[len] += w;
        }
        if (len == 10) return;
        const nbrs = self.g.neighbors(u);
        const bonds = self.g.neighborBonds(u);
        for (nbrs, bonds) |v, b| {
            if (self.on_path[v] or self.g.z[v] == 1) continue;
            self.on_path[v] = true;
            self.walk(v, len + 1, w * self.g.bonds[b].asDouble());
            self.on_path[v] = false;
        }
    }
};

fn pathCount(ctx: *Context, out: []Value) Error!void {
    const g = &(try ctx.view(false, false)).graph;
    var count: [11]f64 = @splat(0);
    var pi: [11]f64 = @splat(0);
    const on_path = try ctx.allocator.alloc(bool, g.n);
    @memset(on_path, false);
    var walker: PathWalker = .{ .g = g, .on_path = on_path, .start = 0, .count = &count, .pi = &pi };
    for (0..g.n) |s| {
        if (g.z[s] == 1) continue;
        walker.start = @intCast(s);
        on_path[s] = true;
        walker.walk(@intCast(s), 0, 1);
        on_path[s] = false;
    }
    const n = fl(g.n);
    var total = n;
    var total_pi = n;
    for (1..11) |k| {
        total += count[k];
        total_pi += pi[k];
        if (k >= 2) out[k - 2] = Value.of(count[k]);
        out[10 + k - 1] = Value.of(libm.log(pi[k] + 1));
    }
    out[9] = Value.of(total);
    out[20] = Value.of(libm.log(total_pi + 1));
}

// ---------------------------------------------------------------------------
// MolecularId

pub const molecular_id: Family = .{
    .name = "MolecularId",
    .names = &.{ "MID", "AMID", "MID_h", "AMID_h", "MID_C", "AMID_C", "MID_N", "AMID_N", "MID_O", "AMID_O", "MID_X", "AMID_X" },
    .compute = molecularId,
};

const id_limit: u128 = 100_000_000_000_000_000_000; // int(1 / 1e-10 ** 2)

const IdSearch = struct {
    g: *const Graph,
    visited: []bool,
    id: f64 = 0,

    fn search(self: *IdSearch, u: u32, weight: u128) void {
        self.visited[u] = true;
        for (self.g.neighbors(u)) |v| {
            if (self.visited[v]) continue;
            self.visited[v] = true;
            const w = @as(u128, self.g.degree(u)) * self.g.degree(v) * weight;
            self.id += 1.0 / @sqrt(@as(f64, @floatFromInt(w)));
            if (w < id_limit) self.search(v, w);
            self.visited[v] = false;
        }
    }
};

fn molecularId(ctx: *Context, out: []Value) Error!void {
    if (ctx.n_frags != 1) {
        for (out) |*o| o.* = .{ .missing = .multiple_fragments };
        return;
    }
    const g = &(try ctx.view(false, false)).graph;
    const visited = try ctx.allocator.alloc(bool, g.n);
    var sums: [6]f64 = @splat(0);
    for (0..g.n) |i| {
        @memset(visited, false);
        var s: IdSearch = .{ .g = g, .visited = visited };
        s.search(@intCast(i), 1);
        const aid = 1 + s.id / 2.0;
        const z = g.z[i];
        sums[0] += aid;
        if (z != 1 and z != 6) sums[1] += aid;
        if (z == 6) sums[2] += aid;
        if (z == 7) sums[3] += aid;
        if (z == 8) sums[4] += aid;
        switch (z) {
            9, 17, 35, 53, 85, 117 => sums[5] += aid,
            else => {},
        }
    }
    const n = fl(g.n);
    for (sums, 0..) |v, k| {
        out[2 * k] = Value.of(v);
        out[2 * k + 1] = Value.of(v / n);
    }
}

test "subgraph enumeration memory does not grow with the number of subgraphs" {
    const gpa = std.testing.allocator;
    var shared = try ctx_mod.Shared.init(gpa);
    defer shared.deinit();
    // An atom with 16 neighbours: C(16, 7) = 11,440 clusters of 7 bonds.
    var mol = try @import("../root.zig").parseSmiles(gpa, "*(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)(C)", .{});
    defer mol.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ctx = try Context.init(arena.allocator(), &shared, &mol);
    const c = try chiCache(&ctx);
    const sums = try chiSums(&ctx, 7, c.props);
    try std.testing.expectEqual(@as(u64, 11_440), sums.count[@backingInt(ChiType.cluster)]);
    // The lists of the enumeration are reused, not made per subgraph (that
    // took several megabytes here).
    try std.testing.expect(arena.queryCapacity() < 256 * 1024);
}

test "a long subgraph enumeration asks the caller for memory now and then" {
    // The lists are reused and the context's allocator is an arena, so
    // nothing else would reach a caller that stops work by refusing memory.
    var ctx: Context = undefined;
    ctx.allocator = std.testing.allocator;
    ctx.backing = std.testing.failing_allocator;
    var e: Enumerator = undefined;
    e.ctx = &ctx;
    e.quiet = 0;
    for (0..(1 << 16) - 1) |_| try e.checkIn();
    try std.testing.expectError(error.OutOfMemory, e.checkIn());
    ctx.backing = null;
    e.quiet = (1 << 16) - 1;
    try e.checkIn();
    try std.testing.expectEqual(@as(u32, 0), e.quiet);
}
