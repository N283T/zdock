//! Indices of the hydrogen-free graph built from its adjacency and distance
//! matrices: ABCIndex, BalabanJ, BertzCT, EccentricConnectivityIndex,
//! MolecularDistanceEdge, TopologicalCharge, TopologicalIndex,
//! VertexAdjacencyInformation, WalkCount, WienerIndex and ZagrebIndex.
//!
//! Distances between fragments are RDKit's 1e8, which mordred keeps: a
//! disconnected molecule has a radius of 1e8 and an enormous Wiener index.

const std = @import("std");
const libm = @import("../libm.zig");
const ctx_mod = @import("context.zig");
const topological = @import("../topological.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

const missing_zero_div: Value = .{ .missing = .division_by_zero };

/// The plain view's graph and distance matrix.
const Topo = struct {
    g: *const Graph,
    d: []const f64,
    n: usize,

    fn get(ctx: *Context) Error!Topo {
        const v = try ctx.view(false, false);
        return .{ .g = &v.graph, .d = try v.distances(ctx.allocator), .n = v.graph.n };
    }

    fn dist(self: Topo, i: usize, j: usize) f64 {
        return self.d[i * self.n + j];
    }

    fn valence(self: Topo, i: usize) f64 {
        return fl(self.g.degree(@intCast(i)));
    }

    fn eccentricity(self: Topo, i: usize) f64 {
        var e: f64 = 0;
        for (self.d[i * self.n ..][0..self.n]) |x| e = @max(e, x);
        return e;
    }
};

// ---------------------------------------------------------------------------
// ABCIndex

pub const abc_index: Family = .{ .name = "ABCIndex", .names = &.{ "ABC", "ABCGG" }, .compute = abcIndex };

fn abcIndex(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    var abc: f64 = 0;
    var abcgg: f64 = 0;
    for (t.g.bonds) |b| {
        const du = t.valence(b.a);
        const dv = t.valence(b.b);
        abc += @sqrt((du + dv - 2.0) / (du * dv));
        var nu: f64 = 0;
        var nv: f64 = 0;
        for (0..t.n) |k| {
            const x = t.dist(b.a, k);
            const y = t.dist(b.b, k);
            if (x < y) nu += 1;
            if (y < x) nv += 1;
        }
        abcgg += @sqrt((nu + nv - 2.0) / (nu * nv));
    }
    out[0] = Value.float(abc);
    out[1] = Value.float(abcgg);
}

// ---------------------------------------------------------------------------
// BalabanJ: RDKit's `BalabanJ` given mordred's topological distance matrix
// (not the bond-order weighted one RDKit computes by default).

pub const balaban_j: Family = .{ .name = "BalabanJ", .names = &.{"BalabanJ"}, .compute = balabanJ };

fn balabanJ(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    const s = try ctx.allocator.alloc(f64, t.n);
    for (s, 0..) |*v, i| {
        var sum: f64 = 0;
        for (t.d[i * t.n ..][0..t.n]) |x| sum += x;
        v.* = sum;
    }
    const q = fl(t.g.bonds.len);
    const mu = q - fl(t.n) + 1;
    var sum: f64 = 0;
    // RDKit walks the upper triangle of the adjacency matrix.
    for (0..t.n) |i| {
        for (t.g.neighbors(@intCast(i))) |j| {
            if (j >= i) sum += 1.0 / @sqrt(s[i] * s[j]);
        }
    }
    out[0] = Value.float(if (mu + 1 != 0) q / (mu + 1) * sum else 0);
}

// ---------------------------------------------------------------------------
// BertzCT

pub const bertz_ct: Family = .{ .name = "BertzCT", .names = &.{"BertzCT"}, .compute = bertzCt };

fn bertzCt(ctx: *Context, out: []Value) Error!void {
    out[0] = Value.float(try topological.bertzCT(ctx.allocator, ctx.mol));
}

// ---------------------------------------------------------------------------
// EccentricConnectivityIndex

pub const eccentric_connectivity: Family = .{ .name = "EccentricConnectivityIndex", .names = &.{"ECIndex"}, .compute = eccentricConnectivity };

fn eccentricConnectivity(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    var sum: f64 = 0;
    for (0..t.n) |i| sum += t.eccentricity(i) * t.valence(i);
    out[0] = Value.of(sum);
}

// ---------------------------------------------------------------------------
// MolecularDistanceEdge

const MdeSpec = struct { v1: u8, v2: u8, z: u8, name: []const u8 };

const mde_specs = blk: {
    var specs: []const MdeSpec = &.{};
    for ([_]struct { u8, []const u8 }{ .{ 6, "C" }, .{ 8, "O" }, .{ 7, "N" } }) |e| {
        for (1..11 - e[0]) |a| {
            for (a..11 - e[0]) |b| {
                specs = specs ++ [1]MdeSpec{.{
                    .v1 = a,
                    .v2 = b,
                    .z = e[0],
                    .name = std.fmt.comptimePrint("MDE{s}-{d}{d}", .{ e[1], a, b }),
                }};
            }
        }
    }
    break :blk specs;
};

pub const molecular_distance_edge: Family = .{
    .name = "MolecularDistanceEdge",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for (mde_specs) |s| names = names ++ [1][]const u8{s.name};
        break :blk names;
    },
    .compute = molecularDistanceEdge,
};

fn molecularDistanceEdge(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    for (mde_specs, out) |s, *o| {
        var n: usize = 0;
        var log_sum: f64 = 0;
        for (0..t.n) |i| {
            if (t.g.z[i] != s.z) continue;
            const vi = t.g.degree(@intCast(i));
            for (i + 1..t.n) |j| {
                if (t.g.z[j] != s.z) continue;
                const vj = t.g.degree(@intCast(j));
                if (!((vi == s.v1 and vj == s.v2) or (vj == s.v1 and vi == s.v2))) continue;
                n += 1;
                log_sum += libm.log(t.dist(i, j));
            }
        }
        if (n == 0) {
            o.* = missing_zero_div;
            continue;
        }
        const dx = libm.exp(log_sum / (2.0 * fl(n)));
        o.* = Value.float(fl(n) / (dx * dx));
    }
}

// ---------------------------------------------------------------------------
// TopologicalCharge

pub const topological_charge: Family = .{
    .name = "TopologicalCharge",
    .names = ctx_mod.numbered("GGI", 1, 10, "") ++ ctx_mod.numbered("JGI", 1, 10, "") ++ &[_][]const u8{"JGT10"},
    .compute = topologicalCharge,
};

fn topologicalCharge(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    const n = t.n;
    const allocator = ctx.allocator;
    // M = A D^-2 (zero diagonal), CT = M - M^T.
    const m = try allocator.alloc(f64, n * n);
    @memset(m, 0);
    for (0..n) |i| {
        for (t.g.neighbors(@intCast(i))) |k| {
            for (0..n) |j| {
                if (j == k) continue;
                const dkj = t.dist(k, j);
                if (dkj != 0) m[i * n + j] += 1.0 / (dkj * dkj);
            }
        }
    }
    var raw: [11]f64 = @splat(0);
    var count: [11]f64 = @splat(0);
    // Lower triangle, row by row as numpy's mask flattens it.
    const ct_abs = try allocator.alloc(f64, n * n);
    for (0..n) |i| {
        for (0..i) |j| {
            const d = t.dist(i, j);
            const ct = @abs(m[i * n + j] - m[j * n + i]);
            ct_abs[i * n + j] = ct;
            if (d >= 1 and d <= 10) {
                const k: usize = @intFromFloat(d);
                raw[k] += ct;
                count[k] += 1;
            }
        }
    }
    for (1..11) |k| {
        out[k - 1] = Value.of(raw[k]);
        out[10 + k - 1] = Value.of(if (count[k] > 0) raw[k] / count[k] else 0);
    }
    var global: f64 = 0;
    for (0..n) |i| {
        for (0..i) |j| {
            const d = t.dist(i, j);
            if (d >= 1 and d <= 10) global += ct_abs[i * n + j] / count[@intFromFloat(d)];
        }
    }
    out[20] = Value.of(global);
}

// ---------------------------------------------------------------------------
// TopologicalIndex

pub const topological_index: Family = .{
    .name = "TopologicalIndex",
    .names = &.{ "Diameter", "Radius", "TopoShapeIndex", "PetitjeanIndex" },
    .compute = topologicalIndex,
};

fn topologicalIndex(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    var diameter: f64 = 0;
    var radius: f64 = std.math.inf(f64);
    for (0..t.n) |i| {
        const e = t.eccentricity(i);
        diameter = @max(diameter, e);
        radius = @min(radius, e);
    }
    if (t.n == 0) radius = 0;
    out[0] = Value.of(diameter);
    out[1] = Value.of(radius);
    out[2] = if (radius == 0) missing_zero_div else Value.of((diameter - radius) / radius);
    out[3] = if (diameter == 0) missing_zero_div else Value.of((diameter - radius) / diameter);
}

// ---------------------------------------------------------------------------
// VertexAdjacencyInformation

pub const vertex_adjacency_information: Family = .{ .name = "VertexAdjacencyInformation", .names = &.{"VAdjMat"}, .compute = vertexAdjacency };

fn vertexAdjacency(ctx: *Context, out: []Value) Error!void {
    const g = &(try ctx.view(false, false)).graph;
    var m: usize = 0;
    for (g.bonds) |b| m += @intFromBool(g.z[b.a] != 1 and g.z[b.b] != 1);
    out[0] = if (m == 0) missing_zero_div else Value.of(1 + libm.log2(fl(m)));
}

// ---------------------------------------------------------------------------
// WalkCount

pub const walk_count: Family = .{
    .name = "WalkCount",
    .names = ctx_mod.numbered("MWC0", 1, 9, "") ++ &[_][]const u8{ "MWC10", "TMWC10" } ++
        ctx_mod.numbered("SRW0", 2, 9, "") ++ &[_][]const u8{ "SRW10", "TSRW10" },
    .compute = walkCount,
};

fn walkCount(ctx: *Context, out: []Value) Error!void {
    const g = &(try ctx.view(false, false)).graph;
    const n = g.n;
    const allocator = ctx.allocator;
    // Sum of all entries of A^k: propagate the all-ones vector.
    var total: [11]f64 = @splat(0);
    var trace: [11]f64 = @splat(0);
    const cur = try allocator.alloc(f64, n);
    const next = try allocator.alloc(f64, n);
    @memset(cur, 1);
    for (1..11) |k| {
        for (0..n) |i| {
            var s: f64 = 0;
            for (g.neighbors(@intCast(i))) |j| s += cur[j];
            next[i] = s;
        }
        @memcpy(cur, next);
        var sum: f64 = 0;
        for (cur) |x| sum += x;
        total[k] = sum;
    }
    // Diagonal of A^k: one propagation per start atom.
    for (0..n) |s| {
        @memset(cur, 0);
        cur[s] = 1;
        for (1..11) |k| {
            for (0..n) |i| {
                var acc: f64 = 0;
                for (g.neighbors(@intCast(i))) |j| acc += cur[j];
                next[i] = acc;
            }
            @memcpy(cur, next);
            trace[k] += cur[s];
        }
    }
    var t: f64 = fl(n);
    for (1..11) |k| {
        const w = if (k == 1) 0.5 * total[1] else libm.log(total[k] + 1);
        out[k - 1] = Value.of(w);
        t += w;
    }
    out[10] = Value.of(t);
    var ts: f64 = fl(n);
    for (2..11) |k| {
        const w = libm.log(trace[k] + 1);
        out[11 + k - 2] = Value.of(w);
        ts += w;
    }
    out[20] = Value.of(ts);
}

// ---------------------------------------------------------------------------
// WienerIndex

pub const wiener_index: Family = .{ .name = "WienerIndex", .names = &.{ "WPath", "WPol" }, .compute = wienerIndex };

fn wienerIndex(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    var sum: f64 = 0;
    var three: f64 = 0;
    for (t.d) |x| {
        sum += x;
        if (x == 3) three += 1;
    }
    out[0] = Value.of(@floor(0.5 * sum));
    out[1] = Value.of(@floor(0.5 * three));
}

// ---------------------------------------------------------------------------
// ZagrebIndex

pub const zagreb_index: Family = .{ .name = "ZagrebIndex", .names = &.{ "Zagreb1", "Zagreb2", "mZagreb1", "mZagreb2" }, .compute = zagrebIndex };

fn zagrebIndex(ctx: *Context, out: []Value) Error!void {
    const t = try Topo.get(ctx);
    var m1: f64 = 0;
    var mm1: f64 = 0;
    var isolated = false;
    for (0..t.n) |i| {
        const v = t.valence(i);
        m1 += v * v;
        if (v == 0) isolated = true else mm1 += 1.0 / (v * v);
    }
    var m2: f64 = 0;
    var mm2: f64 = 0;
    for (t.g.bonds) |b| {
        const p = t.valence(b.a) * t.valence(b.b);
        m2 += p;
        mm2 += 1.0 / p;
    }
    out[0] = Value.of(m1);
    out[1] = Value.of(m2);
    out[2] = if (isolated) missing_zero_div else Value.of(mm1);
    out[3] = Value.of(mm2);
}
