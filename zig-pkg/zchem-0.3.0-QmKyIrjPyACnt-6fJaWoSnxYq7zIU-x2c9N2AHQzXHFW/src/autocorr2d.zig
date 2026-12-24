//! RDKit's 2D autocorrelation vector (`rdMolDescriptors.CalcAUTOCORR2D`,
//! `Code/GraphMol/Descriptors/AUTOCORR2D.cpp`): 192 values, topological lags
//! 1 to 8 for the weights m, v, e, p, i, s (see `descriptors3d_vectors`).
//! Four blocks of 48 follow each other: the logarithm of the sum of
//! products w_i w_j (Broto-Moreau), the sum of |w_i - mean| |w_j - mean|,
//! the Moran-like sum of (w_i - mean)(w_j - mean) and the Geary-like sum of
//! (w_i - w_j)^2, each over atom pairs at the lag and, in the last two,
//! normalized as RDKit does. Values are rounded to three decimals.
//!
//! The sums use fused multiply-add (`@mulAdd`), as RDKit's compiler does for
//! `x += a * b` on arm64: values that sit exactly on a rounding boundary
//! (0.9375 and the like) fall on RDKit's side only that way; see
//! `docs/rdkit-differences.md`.
//!
//! Hydrogens count when they are atoms of the molecule (RDKit takes the
//! molecule as given); the custom-property variant is not ported.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Mol = @import("mol.zig").Mol;
const vectors = @import("descriptors3d_vectors.zig");

pub const len = 192;

/// `AUTOCORR2D_1` ... `AUTOCORR2D_192`, the names RDKit gives them.
pub const names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [len][]const u8 = undefined;
    for (0..len) |i| out[i] = std.fmt.comptimePrint("AUTOCORR2D_{d}", .{i + 1});
    break :blk out;
};

pub fn compute(allocator: Allocator, mol: *const Mol, out: *[len]f64) Allocator.Error!void {
    const n = mol.atoms.items.len;
    var weights = try vectors.Weights.init(allocator, mol);
    defer weights.deinit();
    const dist = try vectors.topologicalDistances(allocator, mol);
    defer allocator.free(dist);
    const w = [6][]const f64{ weights.m, weights.v, weights.e, weights.p, weights.i, weights.s };
    const nf: f64 = @floatFromInt(n);

    var wmean: [6]f64 = @splat(0);
    for (0..n) |i| {
        for (0..6) |t| wmean[t] += w[t][i] / nf;
    }
    var ssd: [6]f64 = @splat(0);
    for (0..n) |i| {
        for (0..6) |t| ssd[t] = @mulAdd(f64, w[t][i] - wmean[t], w[t][i] - wmean[t], ssd[t]);
    }

    var plain: [48]f64 = @splat(0);
    var abs_dev: [48]f64 = @splat(0);
    var moran: [48]f64 = @splat(0);
    var geary: [48]f64 = @splat(0);
    for (0..8) |k| {
        var pairs: u32 = 0;
        const lag: f64 = @floatFromInt(k + 1);
        for (0..n) |i| {
            for (i + 1..n) |j| {
                if (dist[j * n + i] != lag) continue;
                for (0..6) |t| {
                    const wi = w[t][i];
                    const wj = w[t][j];
                    moran[t * 8 + k] = @mulAdd(f64, wi - wmean[t], wj - wmean[t], moran[t * 8 + k]);
                    geary[t * 8 + k] = @mulAdd(f64, wi - wj, wi - wj, geary[t * 8 + k]);
                    plain[t * 8 + k] = @mulAdd(f64, wi, wj, plain[t * 8 + k]);
                    abs_dev[t * 8 + k] = @mulAdd(f64, @abs(wi - wmean[t]), @abs(wj - wmean[t]), abs_dev[t * 8 + k]);
                }
                pairs += 1;
            }
        }
        const pf: f64 = @floatFromInt(pairs);
        for (0..6) |t| {
            const idx = t * 8 + k;
            if (pairs > 0 and ssd[t] > 0) {
                plain[idx] = std.math.log1p(plain[idx]);
                geary[idx] = geary[idx] / ssd[t] / pf * (nf - 1) / 2.0;
                moran[idx] = moran[idx] / ssd[t] / pf * nf;
            } else {
                plain[idx] = 0;
                abs_dev[idx] = 0;
                moran[idx] = 0;
                geary[idx] = 0;
            }
        }
    }
    for (0..48) |i| {
        out[i] = vectors.round3(plain[i]);
        out[i + 48] = vectors.round3(abs_dev[i]);
        out[i + 96] = vectors.round3(moran[i]);
        out[i + 144] = vectors.round3(geary[i]);
    }
}

const testing = std.testing;

test "autocorrelation of ethanol" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    var v: [len]f64 = undefined;
    try compute(testing.allocator, &m, &v);
    // Three atoms: pairs at lag 1 and 2, none beyond.
    try testing.expect(v[0] != 0);
    try testing.expect(v[1] != 0);
    try testing.expectEqual(@as(f64, 0), v[2]);
    try testing.expectEqual(@as(f64, 0), v[7]);
}
