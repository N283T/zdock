//! Matrix families: AdjacencyMatrix, DistanceMatrix, DetourMatrix (with
//! DetourIndex), BaryszMatrix and BCUT. Each reduces the eigen-
//! decomposition of a symmetric matrix of the hydrogen-free graph to
//! mordred's spectral attributes (`_matrix_attributes.py`); all of them need
//! a connected molecule.

const std = @import("std");
const libm = @import("../libm.zig");
const ctx_mod = @import("context.zig");
const props = @import("properties.zig");
const eigen = @import("eigen.zig");
const paths = @import("paths.zig");
const autocorrelation = @import("autocorrelation.zig");
const gasteiger = @import("../gasteiger.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;
const Prop = props.Prop;
const Allocator = std.mem.Allocator;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

const all_methods = [_][]const u8{ "SpAbs", "SpMax", "SpDiam", "SpAD", "SpMAD", "LogEE", "SM1", "VE1", "VE2", "VE3", "VR1", "VR2", "VR3" };
const methods_no_sm1 = [_][]const u8{ "SpAbs", "SpMax", "SpDiam", "SpAD", "SpMAD", "LogEE", "VE1", "VE2", "VE3", "VR1", "VR2", "VR3" };

fn methodNames(comptime methods: []const []const u8, comptime suffix: []const u8) []const []const u8 {
    comptime var out: []const []const u8 = &.{};
    inline for (methods) |m| out = out ++ [1][]const u8{m ++ suffix};
    return out;
}

/// Fills one value per method from the eigen-decomposition of `m` (n x n,
/// destroyed). `with_sm1` adds the trace after LogEE.
fn attributes(ctx: *Context, g: *const Graph, m: []f64, n: usize, with_sm1: bool, out: []Value) Error!void {
    var trace: f64 = 0;
    for (0..n) |i| trace += m[i * n + i];
    const w = try ctx.allocator.alloc(f64, n);
    eigen.symmetric(ctx.allocator, m, n, w, true) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NoConvergence => {
            for (out) |*o| o.* = .{ .missing = .not_a_number };
            return;
        },
    };
    // numpy's argmax / argmin: the first extreme value.
    var imax: usize = 0;
    var imin: usize = 0;
    for (w, 0..) |x, i| {
        if (x > w[imax]) imax = i;
        if (x < w[imin]) imin = i;
    }
    const nf = fl(n);
    var sp_abs: f64 = 0;
    var mean: f64 = 0;
    for (w) |x| {
        sp_abs += @abs(x);
        mean += x;
    }
    mean /= nf;
    var sp_ad: f64 = 0;
    for (w) |x| sp_ad += @abs(x - mean);
    const a = @max(w[imax], 0);
    var sx: f64 = 0;
    for (w) |x| sx += libm.exp(x - a);
    sx += libm.exp(-a);
    var ve1: f64 = 0;
    for (0..n) |i| ve1 += @abs(m[i * n + imax]);
    var vr1: f64 = 0;
    for (g.bonds) |b| vr1 += libm.pow(m[b.a * n + imax] * m[b.b * n + imax], -0.5);

    var k: usize = 0;
    const vals = [_]?f64{
        sp_abs,                      w[imax], w[imax] - w[imin], sp_ad,                       sp_ad / nf, a + libm.log(sx),
        trace,                       ve1,     ve1 / nf,          logPositive(0.1 * nf * ve1), vr1,        vr1 / nf,
        logPositive(0.1 * nf * vr1),
    };
    for (vals, 0..) |v, idx| {
        if (idx == 6 and !with_sm1) continue;
        out[k] = if (v) |x| Value.float(x) else .{ .missing = .division_by_zero };
        k += 1;
    }
}

/// `np.log` under `rethrow_zerodiv`: log(0) fails, log of a negative
/// number is NaN.
fn logPositive(x: f64) ?f64 {
    if (x == 0) return null;
    return libm.log(x);
}

fn fragmentsMissing(ctx: *Context, out: []Value) bool {
    if (ctx.n_frags == 1) return false;
    for (out) |*o| o.* = .{ .missing = .multiple_fragments };
    return true;
}

// ---------------------------------------------------------------------------
// AdjacencyMatrix, DistanceMatrix

pub const adjacency_matrix: Family = .{ .name = "AdjacencyMatrix", .names = methodNames(&methods_no_sm1, "_A"), .compute = adjacency };

fn adjacency(ctx: *Context, out: []Value) Error!void {
    if (fragmentsMissing(ctx, out)) return;
    const g = &(try ctx.view(false, false)).graph;
    const n: usize = g.n;
    const m = try ctx.allocator.alloc(f64, n * n);
    @memset(m, 0);
    for (g.bonds) |b| {
        m[b.a * n + b.b] = 1;
        m[b.b * n + b.a] = 1;
    }
    try attributes(ctx, g, m, n, false, out);
}

pub const distance_matrix: Family = .{ .name = "DistanceMatrix", .names = methodNames(&methods_no_sm1, "_D"), .compute = distance };

fn distance(ctx: *Context, out: []Value) Error!void {
    if (fragmentsMissing(ctx, out)) return;
    const v = try ctx.view(false, false);
    const n = v.graph.n;
    const m = try ctx.allocator.dupe(f64, try v.distances(ctx.allocator));
    try attributes(ctx, &v.graph, m, n, false, out);
}

// ---------------------------------------------------------------------------
// DetourMatrix

pub const detour_matrix: Family = .{
    .name = "DetourMatrix",
    .names = methodNames(&all_methods, "_Dt") ++ &[_][]const u8{"DetourIndex"},
    .compute = detour,
};

/// Work limit of the longest-path search, in DFS steps; mordred stops after
/// 60 seconds (`Timeout`).
const detour_step_limit: u64 = 200_000_000;

const LongestPaths = struct {
    g: *const Graph,
    /// Block id of every bond.
    bond_block: []const u32,
    block: u32,
    visited: []bool,
    best: []f64,
    steps: u64 = 0,

    fn search(self: *LongestPaths, u: u32, dist: f64) bool {
        self.visited[u] = true;
        for (self.g.neighbors(u), self.g.neighborBonds(u)) |v, b| {
            if (self.bond_block[b] != self.block or self.visited[v]) continue;
            self.steps += 1;
            if (self.steps > detour_step_limit) return false;
            const d = dist + 1;
            if (d > self.best[v]) self.best[v] = d;
            if (!self.search(v, d)) return false;
        }
        self.visited[u] = false;
        return true;
    }
};

/// Biconnected components by bond (Tarjan); returns the number of blocks.
fn blocks(allocator: Allocator, g: *const Graph, bond_block: []u32) Error!u32 {
    const n = g.n;
    const disc = try allocator.alloc(u32, n);
    defer allocator.free(disc);
    const low = try allocator.alloc(u32, n);
    defer allocator.free(low);
    @memset(disc, 0);
    var time: u32 = 0;
    var count: u32 = 0;
    var edge_stack: std.ArrayList(u32) = .empty;
    defer edge_stack.deinit(allocator);
    const Frame = struct { u: u32, parent_bond: u32, next: u32 };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);
    const none = std.math.maxInt(u32);
    for (0..n) |root| {
        if (disc[root] != 0) continue;
        time += 1;
        disc[root] = time;
        low[root] = time;
        try stack.append(allocator, .{ .u = @intCast(root), .parent_bond = none, .next = 0 });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const u = top.u;
            const nbrs = g.neighbors(u);
            if (top.next < nbrs.len) {
                const v = nbrs[top.next];
                const b = g.neighborBonds(u)[top.next];
                top.next += 1;
                if (b == top.parent_bond) continue;
                if (disc[v] == 0) {
                    try edge_stack.append(allocator, b);
                    time += 1;
                    disc[v] = time;
                    low[v] = time;
                    try stack.append(allocator, .{ .u = v, .parent_bond = b, .next = 0 });
                } else if (disc[v] < disc[u]) {
                    try edge_stack.append(allocator, b);
                    low[u] = @min(low[u], disc[v]);
                }
            } else {
                const pb = top.parent_bond;
                _ = stack.pop();
                if (stack.items.len == 0) break;
                const p = stack.items[stack.items.len - 1].u;
                low[p] = @min(low[p], low[u]);
                if (low[u] >= disc[p]) {
                    while (edge_stack.pop()) |e| {
                        bond_block[e] = count;
                        if (e == pb) break;
                    }
                    count += 1;
                }
            }
        }
    }
    return count;
}

fn detour(ctx: *Context, out: []Value) Error!void {
    if (fragmentsMissing(ctx, out)) return;
    const allocator = ctx.allocator;
    const g = &(try ctx.view(false, false)).graph;
    const n: usize = g.n;
    const bond_block = try allocator.alloc(u32, g.bonds.len);
    const n_blocks = try blocks(allocator, g, bond_block);
    // Atoms of each block.
    var block_atoms = try allocator.alloc(std.ArrayList(u32), n_blocks);
    for (block_atoms) |*l| l.* = .empty;
    var atom_blocks = try allocator.alloc(std.ArrayList(u32), n);
    for (atom_blocks) |*l| l.* = .empty;
    for (g.bonds, bond_block) |b, k| {
        for ([2]u32{ b.a, b.b }) |x| {
            if (std.mem.indexOfScalar(u32, atom_blocks[x].items, k) == null) {
                try atom_blocks[x].append(allocator, k);
                try block_atoms[k].append(allocator, x);
            }
        }
    }
    // Longest simple path within each block, for pairs of its atoms.
    const within = try allocator.alloc(f64, n * n);
    @memset(within, 0);
    const visited = try allocator.alloc(bool, n);
    @memset(visited, false);
    const best = try allocator.alloc(f64, n);
    var lp: LongestPaths = .{ .g = g, .bond_block = bond_block, .block = 0, .visited = visited, .best = best };
    for (0..n_blocks) |k| {
        lp.block = @intCast(k);
        for (block_atoms[k].items) |s| {
            for (block_atoms[k].items) |x| best[x] = 0;
            if (!lp.search(s, 0)) {
                for (out) |*o| o.* = .{ .missing = .undefined };
                return;
            }
            for (block_atoms[k].items) |x| within[s * n + x] = best[x];
        }
    }
    // Across blocks: add up along the block-cut tree.
    const m = try allocator.alloc(f64, n * n);
    @memset(m, 0);
    const block_seen = try allocator.alloc(bool, n_blocks);
    var stack: std.ArrayList(struct { u32, f64 }) = .empty;
    for (0..n) |i| {
        @memset(block_seen, false);
        stack.clearRetainingCapacity();
        try stack.append(allocator, .{ @intCast(i), 0 });
        while (stack.pop()) |top| {
            const a = top[0];
            for (atom_blocks[a].items) |k| {
                if (block_seen[k]) continue;
                block_seen[k] = true;
                for (block_atoms[k].items) |x| {
                    if (x == a) continue;
                    const d = top[1] + within[a * n + x];
                    m[i * n + x] = d;
                    if (atom_blocks[x].items.len > 1) try stack.append(allocator, .{ x, d });
                }
            }
        }
    }
    var sum: f64 = 0;
    for (m) |x| sum += x;
    out[13] = Value.of(@floor(0.5 * sum));
    try attributes(ctx, g, m, n, true, out[0..13]);
}

// ---------------------------------------------------------------------------
// BaryszMatrix

const barysz_props = props.propsWith(false, false);

pub const barysz_matrix: Family = .{
    .name = "BaryszMatrix",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for (barysz_props) |p| names = names ++ methodNames(&all_methods, "_Dz" ++ @tagName(p));
        break :blk names;
    },
    .compute = barysz,
};

fn barysz(ctx: *Context, out: []Value) Error!void {
    if (fragmentsMissing(ctx, out)) return;
    const allocator = ctx.allocator;
    const g = &(try ctx.view(false, false)).graph;
    const n: usize = g.n;
    const m = try allocator.alloc(f64, n * n);
    for (barysz_props, 0..) |p, pi| {
        const slot = out[pi * 13 ..][0..13];
        const c = p.elemental(6);
        const pv = try allocator.alloc(f64, n);
        var bad = false;
        for (pv, 0..) |*x, i| {
            x.* = p.elemental(g.z[i]);
            if (std.math.isNan(x.*)) bad = true;
        }
        if (bad) {
            for (slot) |*o| o.* = .{ .missing = .missing_property };
            continue;
        }
        @memset(m, std.math.inf(f64));
        for (0..n) |i| m[i * n + i] = 0;
        for (g.bonds) |b| {
            const den = pv[b.a] * pv[b.b] * b.asDouble();
            if (den == 0) {
                bad = true;
                break;
            }
            const w = (c * c) / den;
            m[b.a * n + b.b] = @min(m[b.a * n + b.b], w);
            m[b.b * n + b.a] = m[b.a * n + b.b];
        }
        if (bad) {
            for (slot) |*o| o.* = .{ .missing = .division_by_zero };
            continue;
        }
        // Floyd-Warshall.
        for (0..n) |k| {
            for (0..n) |i| {
                const ik = m[i * n + k];
                if (ik == std.math.inf(f64)) continue;
                for (0..n) |j| {
                    const via = ik + m[k * n + j];
                    if (via < m[i * n + j]) m[i * n + j] = via;
                }
            }
        }
        for (0..n) |i| m[i * n + i] = 1.0 - c / pv[i];
        try attributes(ctx, g, m, n, true, slot);
    }
}

// ---------------------------------------------------------------------------
// BCUT

const bcut_props = props.propsWith(true, true);

pub const bcut: Family = .{
    .name = "BCUT",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for (bcut_props) |p| names = names ++ [_][]const u8{ "BCUT" ++ @tagName(p) ++ "-1h", "BCUT" ++ @tagName(p) ++ "-1l" };
        break :blk names;
    },
    .compute = bcutCompute,
};

/// Heavy-atom property vector (mordred's `AtomicProperty(False, p)`), null
/// where a value is NaN.
fn heavyProperty(ctx: *Context, g: *const Graph, p: Prop) Error!?[]f64 {
    if (p != .c) return autocorrelation.propertyVector(ctx, g, p);
    // Gasteiger charge plus that of the counted hydrogens.
    const h = try ctx.allocator.alloc(f64, g.n);
    const q = try gasteiger.chargesAndHydrogens(ctx.allocator, ctx.mol, h);
    for (q, h) |*x, y| {
        x.* += y;
        if (std.math.isNan(x.*)) return null;
    }
    return q;
}

fn bcutCompute(ctx: *Context, out: []Value) Error!void {
    if (fragmentsMissing(ctx, out)) return;
    const allocator = ctx.allocator;
    const g = &(try ctx.view(false, false)).graph;
    const n: usize = g.n;
    const burden = try allocator.alloc(f64, n * n);
    @memset(burden, 0.001);
    for (g.bonds) |b| {
        var w = b.asDouble() / 10.0;
        if (g.degree(b.a) == 1 or g.degree(b.b) == 1) w += 0.01;
        burden[b.a * n + b.b] = w;
        burden[b.b * n + b.a] = w;
    }
    const m = try allocator.alloc(f64, n * n);
    const w = try allocator.alloc(f64, n);
    for (bcut_props, 0..) |p, pi| {
        const pv = try heavyProperty(ctx, g, p) orelse {
            out[2 * pi] = .{ .missing = .missing_property };
            out[2 * pi + 1] = .{ .missing = .missing_property };
            continue;
        };
        @memcpy(m, burden);
        for (0..n) |i| m[i * n + i] = pv[i];
        eigen.symmetric(allocator, m, n, w, false) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoConvergence => {
                out[2 * pi] = .{ .missing = .not_a_number };
                out[2 * pi + 1] = .{ .missing = .not_a_number };
                continue;
            },
        };
        out[2 * pi] = Value.float(w[n - 1]);
        out[2 * pi + 1] = Value.float(w[0]);
    }
}
