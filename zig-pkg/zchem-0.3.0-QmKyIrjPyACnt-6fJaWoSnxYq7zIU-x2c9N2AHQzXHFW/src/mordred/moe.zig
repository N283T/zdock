//! MoeType: Labute's approximate surface area and the MOE-like VSA
//! descriptors (`rdkit.Chem.MolSurf`, `rdkit.Chem.EState.EState_VSA`).
//! mordred registers bins 1 to k_max - 1 of each family, so the last bin of
//! every family is not among its descriptors.

const std = @import("std");
const ctx_mod = @import("context.zig");
const surface = @import("../surface.zig");
const element = @import("../element.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;

const estate_bins = [_]f64{ -0.390, 0.290, 0.717, 1.165, 1.540, 1.807, 2.05, 4.69, 9.17, 15.0 };
const vsa_bins = [_]f64{ 4.78, 5.00, 5.410, 5.740, 6.00, 6.07, 6.45, 7.00, 11.0 };

pub const moe_type: Family = .{
    .name = "MoeType",
    .names = &[_][]const u8{"LabuteASA"} ++ ctx_mod.numbered("PEOE_VSA", 1, 13, "") ++ ctx_mod.numbered("SMR_VSA", 1, 9, "") ++
        ctx_mod.numbered("SlogP_VSA", 1, 11, "") ++ ctx_mod.numbered("EState_VSA", 1, 10, "") ++ ctx_mod.numbered("VSA_EState", 1, 9, ""),
    .compute = compute,
};

fn principalQuantumNumber(z: u8) f64 {
    return if (z <= 2) 1 else if (z <= 10) 2 else if (z <= 18) 3 else if (z <= 36) 4 else if (z <= 54) 5 else if (z <= 86) 6 else 7;
}

/// RDKit's `EStateIndices` (Hall, Mohney and Kier 1991) on the molecule
/// with hydrogens as counts.
pub fn rdkitEStateIndices(ctx: *Context) Error![]const f64 {
    const v = try ctx.view(false, false);
    const g = &v.graph;
    const n = g.n;
    const is = try ctx.allocator.alloc(f64, n);
    for (0..n) |i| {
        const d = g.degree(@intCast(i));
        if (d == 0) {
            is[i] = 0;
            continue;
        }
        const dv = @as(f64, @floatFromInt(element.outerElectrons(g.z[i]))) - @as(f64, @floatFromInt(g.hs[i]));
        const pqn = principalQuantumNumber(g.z[i]);
        is[i] = (4.0 / (pqn * pqn) * dv + 1) / @as(f64, @floatFromInt(d));
    }
    const dist = try v.distances(ctx.allocator);
    const accum = try ctx.allocator.alloc(f64, n);
    @memset(accum, 0);
    for (0..n) |i| {
        for (i + 1..n) |j| {
            const p = dist[i * n + j] + 1;
            if (p < 1e6) {
                const tmp = (is[i] - is[j]) / (p * p);
                accum[i] += tmp;
                accum[j] -= tmp;
            }
        }
    }
    for (accum, is) |*a, s| a.* += s;
    return accum;
}

/// Python's `bisect.bisect_right`.
fn bisectRight(bins: []const f64, x: f64) usize {
    var k: usize = 0;
    while (k < bins.len and !(x < bins[k])) k += 1;
    return k;
}

fn compute(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const allocator = ctx.allocator;
    var labute = try surface.labuteContribs(allocator, m);
    out[0] = Value.of(labute.total());
    const vsa = try surface.vsa(allocator, m, &ctx.shared.crippen);
    var k: usize = 1;
    for (vsa.peoe[0..13]) |x| {
        out[k] = Value.of(x);
        k += 1;
    }
    for (vsa.smr[0..9]) |x| {
        out[k] = Value.of(x);
        k += 1;
    }
    for (vsa.slogp[0..11]) |x| {
        out[k] = Value.of(x);
        k += 1;
    }
    const estate = try rdkitEStateIndices(ctx);
    var by_estate: [estate_bins.len + 1]f64 = @splat(0);
    var by_vsa: [vsa_bins.len + 1]f64 = @splat(0);
    for (estate, labute.atoms) |e, a| {
        by_estate[bisectRight(&estate_bins, e)] += a;
        by_vsa[bisectRight(&vsa_bins, a)] += e;
    }
    for (by_estate[0..10]) |x| {
        out[k] = Value.of(x);
        k += 1;
    }
    for (by_vsa[0..9]) |x| {
        out[k] = Value.of(x);
        k += 1;
    }
}
