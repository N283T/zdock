//! Autocorrelation: Moreau-Broto (ATS, AATS, centred ATSC, AATSC), Moran
//! (MATS) and Geary (GATS) autocorrelations of lags 0 to 8 over the graph
//! with explicit hydrogens, weighted by mordred's atomic properties.

const std = @import("std");
const ctx_mod = @import("context.zig");
const props = @import("properties.zig");
const paths = @import("paths.zig");
const simple = @import("simple.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;
const Prop = props.Prop;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

const plain_props = props.propsWith(false, true);
const charge_props = props.propsWith(true, true);

fn names() []const []const u8 {
    @setEvalBranchQuota(1_000_000);
    comptime var out: []const []const u8 = &.{};
    inline for (.{ "ATS", "AATS" }) |kind| {
        inline for (plain_props) |p| out = out ++ ctx_mod.numbered(kind, 0, 8, @tagName(p));
    }
    inline for (.{ "ATSC", "AATSC" }) |kind| {
        inline for (charge_props) |p| out = out ++ ctx_mod.numbered(kind, 0, 8, @tagName(p));
    }
    inline for (.{ "MATS", "GATS" }) |kind| {
        inline for (charge_props) |p| out = out ++ ctx_mod.numbered(kind, 1, 8, @tagName(p));
    }
    return out;
}

pub const autocorrelation: Family = .{ .name = "Autocorrelation", .names = names(), .compute = compute };

/// mordred's atomic property vector over the graph with explicit hydrogens,
/// or null where `AtomicProperty` fails (a NaN for some atom).
pub fn propertyVector(ctx: *Context, g: *const Graph, p: Prop) Error!?[]f64 {
    const v = try ctx.allocator.alloc(f64, g.n);
    switch (p) {
        .c => {
            const q = try simple.gasteigerCharges(ctx) orelse return null;
            @memcpy(v, q);
        },
        .dv => for (v, 0..) |*x, i| {
            x.* = paths.valenceElectrons(g, @intCast(i)) orelse return null;
        },
        .d => for (v, 0..) |*x, i| {
            x.* = paths.sigmaElectrons(g, @intCast(i));
        },
        .s => for (v, 0..) |*x, i| {
            const d = paths.sigmaElectrons(g, @intCast(i));
            if (d == 0) return null;
            const dv = paths.valenceElectrons(g, @intCast(i)) orelse return null;
            const pn = props.period(g.z[i]);
            x.* = ((2.0 / pn) * (2.0 / pn) * dv + 1) / d;
        },
        else => for (v, 0..) |*x, i| {
            x.* = p.elemental(g.z[i]);
        },
    }
    for (v) |x| if (std.math.isNan(x)) return null;
    return v;
}

const Sums = struct {
    ats: [9]f64 = @splat(0),
    atsc: [9]f64 = @splat(0),
    geary: [9]f64 = @splat(0),
    c2: f64 = 0,
};

fn compute(ctx: *Context, out: []Value) Error!void {
    const view = try ctx.view(true, false);
    const g = &view.graph;
    const n = g.n;
    const d = try view.distances(ctx.allocator);
    // Pairs i < j by lag.
    var count: [9]f64 = @splat(0);
    count[0] = fl(n);
    for (0..n) |i| {
        for (i + 1..n) |j| {
            const k = d[i * n + j];
            if (k >= 1 and k <= 8) count[@intFromFloat(k)] += 1;
        }
    }

    var sums: [props.all_props.len]?Sums = @splat(null);
    for (props.all_props, 0..) |p, pi| {
        const w = try propertyVector(ctx, g, p) orelse continue;
        var mean: f64 = 0;
        for (w) |x| mean += x;
        mean /= fl(n);
        var s: Sums = .{};
        for (w) |x| {
            s.ats[0] += x * x;
            s.atsc[0] += (x - mean) * (x - mean);
        }
        s.c2 = s.atsc[0];
        for (0..n) |i| {
            for (i + 1..n) |j| {
                const k = d[i * n + j];
                if (!(k >= 1 and k <= 8)) continue;
                const l: usize = @intFromFloat(k);
                s.ats[l] += w[i] * w[j];
                s.atsc[l] += (w[i] - mean) * (w[j] - mean);
                s.geary[l] += 2 * (w[i] - w[j]) * (w[i] - w[j]);
            }
        }
        sums[pi] = s;
    }

    const missing: Value = .{ .missing = .missing_property };
    const zero_div: Value = .{ .missing = .division_by_zero };
    var k: usize = 0;
    // ATS, AATS
    for ([_]bool{ false, true }) |averaged| {
        for (plain_props) |p| {
            const s = sums[@backingInt(p)];
            for (0..9) |l| {
                out[k] = if (s) |v| blk: {
                    if (!averaged) break :blk Value.of(v.ats[l]);
                    break :blk if (count[l] == 0) zero_div else Value.of(v.ats[l] / count[l]);
                } else missing;
                k += 1;
            }
        }
    }
    // ATSC, AATSC
    for ([_]bool{ false, true }) |averaged| {
        for (charge_props) |p| {
            const s = sums[@backingInt(p)];
            for (0..9) |l| {
                out[k] = if (s) |v| blk: {
                    if (!averaged) break :blk Value.of(v.atsc[l]);
                    break :blk if (count[l] == 0) zero_div else Value.of(v.atsc[l] / count[l]);
                } else missing;
                k += 1;
            }
        }
    }
    // MATS
    for (charge_props) |p| {
        const s = sums[@backingInt(p)];
        for (1..9) |l| {
            out[k] = if (s) |v| blk: {
                if (count[l] == 0 or v.c2 == 0) break :blk zero_div;
                break :blk Value.of(fl(n) * (v.atsc[l] / count[l]) / v.c2);
            } else missing;
            k += 1;
        }
    }
    // GATS
    for (charge_props) |p| {
        const s = sums[@backingInt(p)];
        for (1..9) |l| {
            out[k] = if (s) |v| blk: {
                if (n <= 1) break :blk Value{ .missing = .undefined };
                if (count[l] == 0 or v.c2 == 0) break :blk zero_div;
                const num = v.geary[l] / (4 * count[l]);
                const den = v.c2 / fl(n - 1);
                break :blk Value.of(num / den);
            } else missing;
            k += 1;
        }
    }
}
