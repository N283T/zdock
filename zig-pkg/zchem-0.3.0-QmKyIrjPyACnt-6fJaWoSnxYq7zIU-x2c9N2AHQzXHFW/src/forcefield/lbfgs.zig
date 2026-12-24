//! Limited-memory BFGS (Nocedal and Wright, "Numerical Optimization",
//! algorithm 7.4, the two-loop recursion) with a line search that enforces
//! the strong Wolfe conditions (algorithms 3.5 and 3.6, cubic
//! interpolation safeguarded by bisection). Memory and work per iteration
//! are linear in the number of coordinates, where `bfgs.zig` keeps a dense
//! inverse Hessian.
//!
//! It takes the same context as `bfgs.minimize` (`energy(pos)` and
//! `gradient(pos, grad) -> scale`) and the same `bfgs.Options`; the
//! gradient is divided by the scale the context applied, so the line search
//! sees the true gradient, and the convergence test is `bfgs.zig`'s, on the
//! gradient scaled by 0.1.

const std = @import("std");
const Allocator = std.mem.Allocator;
const bfgs = @import("bfgs.zig");

const c1 = 1e-4;
const c2 = 0.9;
const max_line_evaluations = 25;
/// No step moves any coordinate by more than this (Angstrom).
const max_move = 1.0;
const reference_scale = 0.1;

fn dot(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

const Point = struct { alpha: f64, f: f64, d: f64 };

/// A minimizer state: the position, value and true gradient at it.
fn Search(comptime Context: type) type {
    return struct {
        const Self = @This();
        context: Context,
        x0: []const f64,
        dir: []const f64,
        x: []f64,
        g: []f64,
        evaluations: u32 = 0,

        fn eval(self: *Self, alpha: f64) Point {
            for (self.x, self.x0, self.dir) |*x, x0, d| x.* = x0 + alpha * d;
            self.evaluations += 1;
            const f = self.context.energy(self.x);
            const s = self.context.gradient(self.x, self.g);
            if (s != 1.0) {
                for (self.g) |*v| v.* /= s;
            }
            return .{ .alpha = alpha, .f = f, .d = dot(self.g, self.dir) };
        }
    };
}

/// Minimizer of the cubic through two points with their slopes (N&W 3.59),
/// clamped to the interval.
fn interpolate(a: Point, b: Point) f64 {
    const lo = @min(a.alpha, b.alpha);
    const hi = @max(a.alpha, b.alpha);
    const d1 = a.d + b.d - 3.0 * (a.f - b.f) / (a.alpha - b.alpha);
    const disc = d1 * d1 - a.d * b.d;
    var t: f64 = 0.5 * (a.alpha + b.alpha);
    if (disc >= 0) {
        const d2 = std.math.sign(b.alpha - a.alpha) * @sqrt(disc);
        const denom = b.d - a.d + 2.0 * d2;
        if (denom != 0) {
            const cand = b.alpha - (b.alpha - a.alpha) * (b.d + d2 - d1) / denom;
            if (std.math.isFinite(cand)) t = cand;
        }
    }
    // Keep away from the ends of the interval.
    const margin = 0.1 * (hi - lo);
    return std.math.clamp(t, lo + margin, hi - margin);
}

const LineStatus = enum { ok, failed };

/// Finds a step along `search.dir` from the point with value `f0` and
/// slope `d0` (negative). On `.ok` `search.x`, `search.g` hold the new
/// point, whose value is `out_f`.
fn lineSearch(search: anytype, f0: f64, d0: f64, alpha_max: f64, alpha_first: f64, out_f: *f64) LineStatus {
    var prev: Point = .{ .alpha = 0, .f = f0, .d = d0 };
    var alpha = @min(alpha_first, alpha_max);
    var i: u32 = 0;
    while (search.evaluations < max_line_evaluations) : (i += 1) {
        const cur = search.eval(alpha);
        if (!std.math.isFinite(cur.f)) {
            // Back off from an overflow.
            alpha = 0.5 * (prev.alpha + alpha);
            if (alpha < 1e-12) return .failed;
            continue;
        }
        if (cur.f > f0 + c1 * alpha * d0 or (i > 0 and cur.f >= prev.f)) {
            return zoom(search, prev, cur, f0, d0, out_f);
        }
        if (@abs(cur.d) <= -c2 * d0) {
            out_f.* = cur.f;
            return .ok;
        }
        if (cur.d >= 0) return zoom(search, cur, prev, f0, d0, out_f);
        if (alpha >= alpha_max) {
            out_f.* = cur.f;
            return .ok;
        }
        prev = cur;
        alpha = @min(alpha * 2.0, alpha_max);
    }
    return .failed;
}

/// N&W algorithm 3.6: `lo` has the lower value and satisfies the sufficient
/// decrease; the minimizer of the Wolfe conditions lies between `lo` and
/// `hi`.
fn zoom(search: anytype, lo_in: Point, hi_in: Point, f0: f64, d0: f64, out_f: *f64) LineStatus {
    var lo = lo_in;
    var hi = hi_in;
    while (search.evaluations < max_line_evaluations) {
        if (@abs(hi.alpha - lo.alpha) < 1e-14) break;
        const alpha = interpolate(lo, hi);
        const cur = search.eval(alpha);
        if (!std.math.isFinite(cur.f) or cur.f > f0 + c1 * alpha * d0 or cur.f >= lo.f) {
            hi = if (std.math.isFinite(cur.f)) cur else .{ .alpha = alpha, .f = std.math.floatMax(f64) / 4, .d = 0 };
        } else {
            if (@abs(cur.d) <= -c2 * d0) {
                out_f.* = cur.f;
                return .ok;
            }
            if (cur.d * (hi.alpha - lo.alpha) >= 0) hi = lo;
            lo = cur;
        }
    }
    // No point met both conditions. Take the best one that decreased the
    // value, re-evaluated so the state matches it.
    if (lo.alpha > 0 and lo.f < f0) {
        const cur = search.eval(lo.alpha);
        out_f.* = cur.f;
        return .ok;
    }
    return .failed;
}

/// See `bfgs.minimize`; `options.history` is the number of correction
/// pairs kept.
pub fn minimize(allocator: Allocator, context: anytype, pos: []f64, options: bfgs.Options) Allocator.Error!bfgs.Result {
    const dim = pos.len;
    if (dim == 0) return .{ .status = .converged, .iterations = 0, .value = 0 };
    const m: usize = @max(options.history, 1);
    const work = try allocator.alloc(f64, 6 * dim + 2 * m * dim);
    defer allocator.free(work);
    const g = work[0..dim];
    const g_new = work[dim .. 2 * dim];
    const dir = work[2 * dim .. 3 * dim];
    const x_old = work[3 * dim .. 4 * dim];
    const x_new = work[4 * dim .. 5 * dim];
    const q = work[5 * dim .. 6 * dim];
    const s_store = work[6 * dim ..][0 .. m * dim];
    const y_store = work[6 * dim + m * dim ..][0 .. m * dim];
    const rho = try allocator.alloc(f64, 2 * m);
    defer allocator.free(rho);
    const alpha_c = rho[m..];

    var f = context.energy(pos);
    const scale = context.gradient(pos, g);
    for (g) |*v| v.* /= scale;
    var count: usize = 0; // pairs stored
    var head: usize = 0; // next slot

    var gmax: f64 = 0;
    for (g) |v| gmax = @max(gmax, @abs(v));
    if (gmax == 0.0) return .{ .status = .converged, .iterations = 0, .value = f };

    var iter: u32 = 1;
    while (iter <= options.max_iterations) : (iter += 1) {
        // Two-loop recursion: dir = -H g.
        @memcpy(q, g);
        var k: usize = 0;
        while (k < count) : (k += 1) {
            const slot = (head + m - 1 - k) % m;
            const s = s_store[slot * dim ..][0..dim];
            const y = y_store[slot * dim ..][0..dim];
            const a = rho[slot] * dot(s, q);
            alpha_c[slot] = a;
            for (q, y) |*qi, yi| qi.* -= a * yi;
        }
        if (count > 0) {
            const last = (head + m - 1) % m;
            const s = s_store[last * dim ..][0..dim];
            const y = y_store[last * dim ..][0..dim];
            const gamma = dot(s, y) / dot(y, y);
            for (q) |*qi| qi.* *= gamma;
        }
        k = 0;
        while (k < count) : (k += 1) {
            const slot = (head + m - count + k) % m;
            const s = s_store[slot * dim ..][0..dim];
            const y = y_store[slot * dim ..][0..dim];
            const b = rho[slot] * dot(y, q);
            for (q, s) |*qi, si| qi.* += (alpha_c[slot] - b) * si;
        }
        for (dir, q) |*d, qi| d.* = -qi;

        var slope = dot(dir, g);
        if (!(slope < 0.0)) {
            // Not a descent direction: restart from steepest descent.
            count = 0;
            for (dir, g) |*d, gi| d.* = -gi;
            slope = dot(dir, g);
            if (!(slope < 0.0)) return .{ .status = .bad_direction, .iterations = iter, .value = f };
        }

        var dmax: f64 = 0;
        for (dir) |d| dmax = @max(dmax, @abs(d));
        const alpha_max = max_move / dmax;
        // The first step is short: the gradient has no scale yet.
        const alpha_first = if (count == 0) @min(1.0, 0.1 / dmax) else 1.0;

        @memcpy(x_old, pos);
        var search: Search(@TypeOf(context)) = .{ .context = context, .x0 = x_old, .dir = dir, .x = x_new, .g = g_new };
        var f_new: f64 = f;
        var status = lineSearch(&search, f, slope, alpha_max, alpha_first, &f_new);
        if (status == .failed and count > 0) {
            // Retry along steepest descent before giving up.
            count = 0;
            for (dir, g) |*d, gi| d.* = -gi;
            slope = dot(dir, g);
            dmax = 0;
            for (dir) |d| dmax = @max(dmax, @abs(d));
            search.evaluations = 0;
            status = lineSearch(&search, f, slope, max_move / dmax, @min(1.0, 0.1 / dmax), &f_new);
        }
        if (status == .failed) {
            return .{ .status = if (gmax * reference_scale < options.gradient_tolerance) .converged else .bad_direction, .iterations = iter, .value = f };
        }

        // Update the memory with s = x_new - x_old, y = g_new - g. They are
        // formed in `q` and `dir` (free now) and stored only when the pair
        // is kept: with a full memory, slot `head` holds the oldest pair,
        // which must stay whole when this one is rejected.
        const s = q;
        const y = dir;
        var step_max: f64 = 0;
        for (0..dim) |i| {
            s[i] = x_new[i] - x_old[i];
            y[i] = g_new[i] - g[i];
            step_max = @max(step_max, @abs(s[i]) / @max(@abs(x_new[i]), 1.0));
        }
        const sy = dot(s, y);
        if (sy > 1e-10 * @sqrt(dot(s, s) * dot(y, y))) {
            const slot = head;
            @memcpy(s_store[slot * dim ..][0..dim], s);
            @memcpy(y_store[slot * dim ..][0..dim], y);
            rho[slot] = 1.0 / sy;
            head = (head + 1) % m;
            if (count < m) count += 1;
        }
        @memcpy(pos, x_new);
        @memcpy(g, g_new);
        f = f_new;

        if (step_max < 4.0 * 3e-8) return .{ .status = .converged, .iterations = iter, .value = f };
        var test_value: f64 = 0;
        gmax = 0;
        for (g, pos) |gi, xi| {
            test_value = @max(test_value, @abs(gi) * @max(@abs(xi), 1.0));
            gmax = @max(gmax, @abs(gi));
        }
        test_value = test_value * reference_scale / @max(@abs(f) * reference_scale, 1.0);
        if (test_value < options.gradient_tolerance) return .{ .status = .converged, .iterations = iter, .value = f };
    }
    return .{ .status = .max_iterations, .iterations = options.max_iterations, .value = f };
}

const testing = std.testing;

const Rosenbrock = struct {
    pub fn energy(_: Rosenbrock, x: []const f64) f64 {
        const a = 1.0 - x[0];
        const b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    }

    pub fn gradient(_: Rosenbrock, x: []const f64, g: []f64) f64 {
        const b = x[1] - x[0] * x[0];
        g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * b;
        g[1] = 200.0 * b;
        return 1.0;
    }
};

/// A chain of coupled quadratics with a 1000-fold spread of curvatures,
/// minimum at x_i = i.
const Chain = struct {
    pub fn energy(_: Chain, x: []const f64) f64 {
        var e: f64 = 0;
        for (x, 0..) |v, i| {
            const d = v - @as(f64, @floatFromInt(i));
            const w: f64 = if (i % 2 == 0) 1.0 else 1000.0;
            e += 0.5 * w * d * d;
            if (i > 0) {
                const c = v - x[i - 1] - 1.0;
                e += 0.5 * 5.0 * c * c;
            }
        }
        return e;
    }

    pub fn gradient(_: Chain, x: []const f64, g: []f64) f64 {
        for (x, 0..) |v, i| {
            const d = v - @as(f64, @floatFromInt(i));
            const w: f64 = if (i % 2 == 0) 1.0 else 1000.0;
            g[i] = w * d;
            if (i > 0) g[i] += 5.0 * (v - x[i - 1] - 1.0);
            if (i + 1 < x.len) g[i] -= 5.0 * (x[i + 1] - v - 1.0);
        }
        return 1.0;
    }
};

test "L-BFGS minimizes the Rosenbrock function" {
    var x = [_]f64{ -1.2, 1.0 };
    const result = try minimize(testing.allocator, Rosenbrock{}, &x, .{ .max_iterations = 500, .gradient_tolerance = 1e-8, .method = .lbfgs });
    try testing.expectEqual(bfgs.Status.converged, result.status);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[1], 1e-4);
}

test "L-BFGS through bfgs.minimize with a small history" {
    var x: [40]f64 = undefined;
    for (&x) |*v| v.* = 0;
    const result = try bfgs.minimize(testing.allocator, Chain{}, &x, .{ .max_iterations = 400, .gradient_tolerance = 1e-10, .method = .lbfgs, .history = 5 });
    try testing.expect(result.status != .max_iterations);
    for (x, 0..) |v, i| try testing.expectApproxEqAbs(@as(f64, @floatFromInt(i)), v, 1e-3);
}

test "a point that is already a minimum converges at once" {
    var x = [_]f64{ 1.0, 1.0 };
    const result = try minimize(testing.allocator, Rosenbrock{}, &x, .{ .method = .lbfgs });
    try testing.expect(result.status != .max_iterations);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[0], 1e-9);
}
