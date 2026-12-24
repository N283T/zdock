//! Eigenvalues and eigenvectors of a real symmetric matrix: Householder
//! reduction to tridiagonal form followed by the implicit QL algorithm with
//! Wilkinson-type shifts (the EISPACK `tred2`/`tql2` pair). O(n^3), and
//! accurate to a small multiple of machine precision times the norm of the
//! matrix, which is all the matrix descriptors need.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = Allocator.Error || error{NoConvergence};

/// Decomposes the symmetric `n` x `n` row-major matrix `a` in place.
/// Afterwards `w` holds the eigenvalues in ascending order and, when
/// `vectors` is set, column k of `a` (entries `a[i * n + k]`) the unit
/// eigenvector of `w[k]`. Without `vectors` the content of `a` is undefined.
pub fn symmetric(allocator: Allocator, a: []f64, n: usize, w: []f64, vectors: bool) Error!void {
    std.debug.assert(a.len == n * n and w.len == n);
    if (n == 0) return;
    const e = try allocator.alloc(f64, n);
    defer allocator.free(e);
    tred2(a, n, w, e, vectors);
    try tql2(a, n, w, e, vectors);
    sortAscending(a, n, w, vectors);
}

fn at(a: []f64, n: usize, i: usize, j: usize) *f64 {
    return &a[i * n + j];
}

/// Householder tridiagonalization (`tred2`): diagonal into `d`, the
/// subdiagonal into `e[1..]`, the accumulated transformation into `a`.
fn tred2(a: []f64, n: usize, d: []f64, e: []f64, vectors: bool) void {
    var i: usize = n - 1;
    while (i > 0) : (i -= 1) {
        const l = i - 1;
        var h: f64 = 0;
        var scale: f64 = 0;
        if (l > 0) {
            for (0..l + 1) |k| scale += @abs(at(a, n, i, k).*);
            if (scale == 0) {
                e[i] = at(a, n, i, l).*;
            } else {
                for (0..l + 1) |k| {
                    at(a, n, i, k).* /= scale;
                    h += at(a, n, i, k).* * at(a, n, i, k).*;
                }
                var f = at(a, n, i, l).*;
                var g = if (f >= 0) -@sqrt(h) else @sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                at(a, n, i, l).* = f - g;
                f = 0;
                for (0..l + 1) |j| {
                    if (vectors) at(a, n, j, i).* = at(a, n, i, j).* / h;
                    g = 0;
                    for (0..j + 1) |k| g += at(a, n, j, k).* * at(a, n, i, k).*;
                    for (j + 1..l + 1) |k| g += at(a, n, k, j).* * at(a, n, i, k).*;
                    e[j] = g / h;
                    f += e[j] * at(a, n, i, j).*;
                }
                const hh = f / (h + h);
                for (0..l + 1) |j| {
                    f = at(a, n, i, j).*;
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (0..j + 1) |k| at(a, n, j, k).* -= f * e[k] + g * at(a, n, i, k).*;
                }
            }
        } else {
            e[i] = at(a, n, i, l).*;
        }
        d[i] = h;
    }
    d[0] = 0;
    e[0] = 0;
    for (0..n) |ii| {
        if (vectors) {
            if (ii > 0 and d[ii] != 0) {
                for (0..ii) |j| {
                    var g: f64 = 0;
                    for (0..ii) |k| g += at(a, n, ii, k).* * at(a, n, k, j).*;
                    for (0..ii) |k| at(a, n, k, j).* -= g * at(a, n, k, ii).*;
                }
            }
            d[ii] = at(a, n, ii, ii).*;
            at(a, n, ii, ii).* = 1;
            for (0..ii) |j| {
                at(a, n, j, ii).* = 0;
                at(a, n, ii, j).* = 0;
            }
        } else {
            d[ii] = at(a, n, ii, ii).*;
        }
    }
}

/// Implicit QL on the tridiagonal matrix (`tqli`), applying the rotations
/// to the vectors in `z` when asked.
fn tql2(z: []f64, n: usize, d: []f64, e: []f64, vectors: bool) Error!void {
    for (1..n) |i| e[i - 1] = e[i];
    e[n - 1] = 0;
    const eps = std.math.floatEps(f64);
    for (0..n) |l| {
        var iter: usize = 0;
        while (true) {
            var m: usize = l;
            while (m + 1 < n) : (m += 1) {
                const dd = @abs(d[m]) + @abs(d[m + 1]);
                if (@abs(e[m]) <= eps * dd) break;
            }
            if (m == l) break;
            iter += 1;
            if (iter > 100) return error.NoConvergence;
            var g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            var r = std.math.hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (if (g >= 0) @abs(r) else -@abs(r)));
            var s: f64 = 1;
            var c: f64 = 1;
            var p: f64 = 0;
            var i: usize = m;
            var underflow = false;
            while (i > l) {
                i -= 1;
                var f = s * e[i];
                const b = c * e[i];
                r = std.math.hypot(f, g);
                e[i + 1] = r;
                if (r == 0) {
                    d[i + 1] -= p;
                    e[m] = 0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if (vectors) {
                    for (0..n) |k| {
                        f = z[k * n + i + 1];
                        z[k * n + i + 1] = s * z[k * n + i] + c * f;
                        z[k * n + i] = c * z[k * n + i] - s * f;
                    }
                }
            }
            if (underflow) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0;
        }
    }
}

fn sortAscending(a: []f64, n: usize, w: []f64, vectors: bool) void {
    // Selection sort keeps the column swaps simple; n is small.
    for (0..n) |i| {
        var k = i;
        for (i + 1..n) |j| {
            if (w[j] < w[k]) k = j;
        }
        if (k == i) continue;
        std.mem.swap(f64, &w[i], &w[k]);
        if (vectors) {
            for (0..n) |r| std.mem.swap(f64, &a[r * n + i], &a[r * n + k]);
        }
    }
}

test "eigenvalues of small symmetric matrices" {
    const gpa = std.testing.allocator;
    // Path graph P3: eigenvalues -sqrt2, 0, sqrt2.
    var a = [_]f64{ 0, 1, 0, 1, 0, 1, 0, 1, 0 };
    var w: [3]f64 = undefined;
    try symmetric(gpa, &a, 3, &w, true);
    try std.testing.expectApproxEqAbs(-std.math.sqrt2, w[0], 1e-14);
    try std.testing.expectApproxEqAbs(0, w[1], 1e-14);
    try std.testing.expectApproxEqAbs(std.math.sqrt2, w[2], 1e-14);
    // Leading eigenvector (1, sqrt2, 1) / 2 up to sign.
    const sign: f64 = if (a[2] < 0) -1 else 1;
    try std.testing.expectApproxEqAbs(0.5, sign * a[0 * 3 + 2], 1e-14);
    try std.testing.expectApproxEqAbs(std.math.sqrt2 / 2.0, sign * a[1 * 3 + 2], 1e-14);

    // A dense matrix: check A v = lambda v for every pair.
    const n = 6;
    var m: [n * n]f64 = undefined;
    var orig: [n * n]f64 = undefined;
    for (0..n) |i| for (0..n) |j| {
        const x = @as(f64, @floatFromInt((i * 7 + j * 3) % 11)) - 4.5 + @as(f64, @floatFromInt(@min(i, j)));
        m[i * n + j] = x;
        m[j * n + i] = x;
    };
    for (0..n) |i| for (0..i + 1) |j| {
        m[j * n + i] = m[i * n + j];
    };
    orig = m;
    var ev: [n]f64 = undefined;
    try symmetric(gpa, &m, n, &ev, true);
    for (0..n) |k| {
        for (0..n) |i| {
            var s: f64 = 0;
            for (0..n) |j| s += orig[i * n + j] * m[j * n + k];
            try std.testing.expectApproxEqAbs(ev[k] * m[i * n + k], s, 1e-11);
        }
        if (k > 0) try std.testing.expect(ev[k - 1] <= ev[k]);
    }
}
