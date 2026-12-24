//! Eigenvalues and eigenvectors of small real symmetric matrices (3 x 3
//! inertia and gyration tensors, the 4 x 4 matrix of the quaternion
//! superposition) by the cyclic Jacobi method. No allocation, and it always
//! returns: rotations are applied until the off-diagonal part vanishes in
//! floating point or a fixed number of sweeps has passed, which for these
//! sizes is far more than ever needed.

const std = @import("std");

pub fn Result(comptime n: usize) type {
    return struct {
        /// Eigenvalues in ascending order.
        values: [n]f64,
        /// `vectors[i][k]` is component i of the unit eigenvector of
        /// `values[k]` (eigenvectors are the columns).
        vectors: [n][n]f64,
    };
}

/// Decomposes the symmetric matrix `a` (only its values are read; it is
/// used as given, so it should be symmetric).
pub fn symmetric(comptime n: usize, a_in: [n][n]f64) Result(n) {
    var a = a_in;
    var v: [n][n]f64 = undefined;
    for (0..n) |i| {
        for (0..n) |j| v[i][j] = if (i == j) 1.0 else 0.0;
    }
    var sweep: usize = 0;
    while (sweep < 100) : (sweep += 1) {
        var off: f64 = 0;
        var diag: f64 = 0;
        for (0..n) |i| {
            diag += a[i][i] * a[i][i];
            for (i + 1..n) |j| off += a[i][j] * a[i][j];
        }
        if (off == 0 or off <= 1e-32 * diag) break;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                const apq = a[p][q];
                if (apq == 0) continue;
                const theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                const t = (if (theta >= 0) @as(f64, 1.0) else -1.0) / (@abs(theta) + @sqrt(theta * theta + 1.0));
                const c = 1.0 / @sqrt(t * t + 1.0);
                const s = t * c;
                // A <- J^T A J, with J the rotation in the (p, q) plane.
                for (0..n) |k| {
                    const akp = a[k][p];
                    const akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (0..n) |k| {
                    const apk = a[p][k];
                    const aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                a[p][q] = 0;
                a[q][p] = 0;
                for (0..n) |k| {
                    const vkp = v[k][p];
                    const vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    var res: Result(n) = .{ .values = undefined, .vectors = v };
    for (0..n) |i| res.values[i] = a[i][i];
    // Selection sort, ascending, columns of the vectors along.
    for (0..n) |i| {
        var k = i;
        for (i + 1..n) |j| {
            if (res.values[j] < res.values[k]) k = j;
        }
        if (k != i) {
            std.mem.swap(f64, &res.values[i], &res.values[k]);
            for (0..n) |r| std.mem.swap(f64, &res.vectors[r][i], &res.vectors[r][k]);
        }
    }
    return res;
}

const testing = std.testing;

test "eigen decomposition of a symmetric 3 x 3 matrix" {
    const a = [3][3]f64{ .{ 4, 1, 2 }, .{ 1, 3, 0.5 }, .{ 2, 0.5, 6 } };
    const r = symmetric(3, a);
    try testing.expect(r.values[0] <= r.values[1] and r.values[1] <= r.values[2]);
    // A v = lambda v for every pair, and the trace is kept.
    for (0..3) |k| {
        for (0..3) |i| {
            var av: f64 = 0;
            for (0..3) |j| av += a[i][j] * r.vectors[j][k];
            try testing.expectApproxEqAbs(r.values[k] * r.vectors[i][k], av, 1e-12);
        }
    }
    try testing.expectApproxEqAbs(@as(f64, 13), r.values[0] + r.values[1] + r.values[2], 1e-12);
}

test "diagonal and degenerate matrices" {
    const r = symmetric(4, .{ .{ 2, 0, 0, 0 }, .{ 0, -1, 0, 0 }, .{ 0, 0, 2, 0 }, .{ 0, 0, 0, 0 } });
    try testing.expectEqualSlices(f64, &.{ -1, 0, 2, 2 }, &r.values);
    try testing.expectEqual(@as(f64, 1), @abs(r.vectors[1][0]));
}
