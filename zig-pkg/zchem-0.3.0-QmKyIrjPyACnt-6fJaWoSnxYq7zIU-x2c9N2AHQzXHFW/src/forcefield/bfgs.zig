//! BFGS minimizer with a backtracking line search: a port of RDKit's
//! `BFGSOpt.h` (Numerical Recipes, sections 9.7 and 10.7), including the
//! way `ForceField::minimize` scales the gradient before handing it over.
//! Keeping the same algorithm makes minimized energies comparable with
//! RDKit's from the same starting point.
//!
//! The inverse Hessian is dense, `dim * dim` doubles.

const std = @import("std");
const Allocator = std.mem.Allocator;

const function_tolerance = 1e-4;
const move_tolerance = 1e-7;
const eps = 3e-8;
const tol_x = 4.0 * eps;
const max_step_factor = 100.0;
const max_line_search_iterations = 1000;

pub const Status = enum {
    /// A minimum within the tolerances.
    converged,
    /// `max_iterations` steps were not enough; calling again continues.
    max_iterations,
    /// The search direction stopped being a descent direction. The position
    /// is the best one found.
    bad_direction,
};

/// Which minimizer `minimize` runs.
pub const Method = enum {
    /// RDKit's dense BFGS (the default).
    bfgs,
    /// Limited-memory BFGS with a Wolfe line search (`lbfgs.zig`): memory
    /// linear in the number of coordinates.
    lbfgs,
};

pub const Options = struct {
    max_iterations: u32 = 200,
    /// Convergence threshold on the scaled gradient (RDKit's `forceTol`).
    gradient_tolerance: f64 = 1e-4,
    method: Method = .bfgs,
    /// Correction pairs `.lbfgs` keeps.
    history: u32 = 20,
};

pub const Result = struct {
    status: Status,
    iterations: u32,
    /// Function value at the final position.
    value: f64,

    /// Whether the minimizer reached a minimum: `.converged` with a finite
    /// value. A bad search direction (RDKit raises for it) or a NaN or
    /// infinite energy is not.
    pub fn converged(self: Result) bool {
        return self.status == .converged and std.math.isFinite(self.value);
    }

    /// Why the minimization failed, or null when it converged or only ran
    /// out of steps (`.max_iterations`: calling again continues).
    pub fn failure(self: Result) ?Failure {
        if (!std.math.isFinite(self.value)) return .not_finite;
        if (self.status == .bad_direction) return .bad_direction;
        return null;
    }
};

/// A minimization that stopped without a minimum; more steps do not help.
pub const Failure = enum {
    /// The search direction stopped being a descent direction, or the
    /// geometry is degenerate (bonded atoms at one point).
    bad_direction,
    /// The energy is NaN or infinite.
    not_finite,

    pub fn describe(self: Failure) []const u8 {
        return switch (self) {
            .bad_direction => "no descent direction (a degenerate geometry, such as atoms at one point)",
            .not_finite => "the energy is not a finite number",
        };
    }
};

/// Whether a bond of `terms` (anything with fields `i` and `j`) has its
/// two atoms at the same position in the flat coordinates `pos`. There the
/// force fields' gradients are guarded to zero, so a minimizer would stop
/// at once and call it a minimum.
pub fn bondCollapsed(terms: anytype, pos: []const f64) bool {
    for (terms) |t| {
        const a = pos[3 * @as(usize, t.i) ..][0..3];
        const b = pos[3 * @as(usize, t.j) ..][0..3];
        if (a[0] == b[0] and a[1] == b[1] and a[2] == b[2]) return true;
    }
    return false;
}

/// RDKit's `calcGradient` functor: scales the gradient by 0.1, and further
/// down until its largest component is at most 10. Returns the scale.
pub fn scaleGradient(grad: []f64) f64 {
    var max_grad: f64 = -1e8;
    var scale: f64 = 0.1;
    for (grad) |*g| {
        g.* *= scale;
        max_grad = @max(max_grad, @abs(g.*));
    }
    if (!std.math.isFinite(max_grad)) {
        for (grad) |*g| {
            if (!std.math.isFinite(g.*)) g.* = 0.0;
        }
        return scale;
    }
    if (max_grad > 10.0) {
        while (max_grad * scale > 10.0 and scale > 0.0) scale *= 0.5;
        for (grad) |*g| g.* *= scale;
    }
    return scale;
}

const LineResult = enum { ok, small_step, bad_direction };

fn lineSearch(
    context: anytype,
    old: []const f64,
    old_value: f64,
    grad: []const f64,
    dir: []f64,
    new: []f64,
    new_value: *f64,
    max_step: f64,
) LineResult {
    var sum: f64 = 0;
    for (dir) |d| sum += d * d;
    sum = @sqrt(sum);
    if (sum > max_step) {
        for (dir) |*d| d.* *= max_step / sum;
    }
    var slope: f64 = 0;
    for (dir, grad) |d, g| slope += d * g;
    if (!(slope < 0.0)) return .bad_direction;

    var test_value: f64 = 0;
    for (dir, old) |d, x| test_value = @max(test_value, @abs(d) / @max(@abs(x), 1.0));
    const lambda_min = move_tolerance / test_value;
    var lambda: f64 = 1.0;
    var lambda2: f64 = 0;
    var value2: f64 = 0;
    var it: u32 = 0;
    while (it < max_line_search_iterations) : (it += 1) {
        if (lambda < lambda_min) {
            // The step got too small; the caller treats the old point as
            // the result.
            @memcpy(new, old);
            return .small_step;
        }
        for (new, old, dir) |*n, x, d| n.* = x + lambda * d;
        new_value.* = context.energy(new);
        if (new_value.* - old_value <= function_tolerance * lambda * slope) return .ok;
        var tmp: f64 = undefined;
        if (it == 0) {
            tmp = -slope / (2.0 * (new_value.* - old_value - slope));
        } else {
            const rhs1 = new_value.* - old_value - lambda * slope;
            const rhs2 = value2 - old_value - lambda2 * slope;
            const a = (rhs1 / (lambda * lambda) - rhs2 / (lambda2 * lambda2)) / (lambda - lambda2);
            const b = (-lambda2 * rhs1 / (lambda * lambda) + lambda * rhs2 / (lambda2 * lambda2)) / (lambda - lambda2);
            if (a == 0.0) {
                tmp = -slope / (2.0 * b);
            } else {
                const disc = b * b - 3 * a * slope;
                if (disc < 0.0) {
                    tmp = 0.5 * lambda;
                } else if (b <= 0.0) {
                    tmp = (-b + @sqrt(disc)) / (3.0 * a);
                } else {
                    tmp = -slope / (b + @sqrt(disc));
                }
            }
            if (tmp > 0.5 * lambda) tmp = 0.5 * lambda;
        }
        lambda2 = lambda;
        value2 = new_value.*;
        // A non-finite function value gives a non-finite estimate; halve.
        if (!std.math.isFinite(tmp)) tmp = 0.5 * lambda;
        lambda = @max(tmp, 0.1 * lambda);
    }
    @memcpy(new, old);
    return .small_step;
}

/// Minimizes `context.energy(pos)` starting from `pos`, which is updated in
/// place. `context.gradient(pos, grad)` fills the gradient and returns the
/// factor it scaled it by (1 when it does not scale; see `scaleGradient`).
pub fn minimize(allocator: Allocator, context: anytype, pos: []f64, options: Options) Allocator.Error!Result {
    const dim = pos.len;
    if (dim == 0) return .{ .status = .converged, .iterations = 0, .value = 0 };
    if (options.method == .lbfgs) return @import("lbfgs.zig").minimize(allocator, context, pos, options);
    const work = try allocator.alloc(f64, 8 * dim);
    defer allocator.free(work);
    const grad = work[0..dim];
    const d_grad = work[dim .. 2 * dim];
    const hess_d_grad = work[2 * dim .. 3 * dim];
    const xi = work[3 * dim .. 4 * dim];
    const new_pos = work[4 * dim .. 5 * dim];
    // Per-row factors of the Hessian update.
    const pxi = work[5 * dim .. 6 * dim];
    const hdgi = work[6 * dim .. 7 * dim];
    const dgi = work[7 * dim .. 8 * dim];
    const inv_hessian = try allocator.alloc(f64, dim * dim);
    defer allocator.free(inv_hessian);
    @memset(inv_hessian, 0);

    var fp = context.energy(pos);
    _ = context.gradient(pos, grad);
    var sum: f64 = 0;
    var stationary = true;
    for (0..dim) |i| {
        inv_hessian[i * dim + i] = 1.0;
        xi[i] = -grad[i];
        sum += pos[i] * pos[i];
        stationary = stationary and grad[i] == 0.0;
    }
    if (stationary) return .{ .status = .converged, .iterations = 0, .value = fp };
    const max_step = max_step_factor * @max(@sqrt(sum), @as(f64, @floatFromInt(dim)));

    var iter: u32 = 1;
    while (iter <= options.max_iterations) : (iter += 1) {
        var value: f64 = fp;
        const line = lineSearch(context, pos, fp, grad, xi, new_pos, &value, max_step);
        if (line == .bad_direction) return .{ .status = .bad_direction, .iterations = iter, .value = fp };
        if (line == .small_step) value = fp;
        fp = value;
        var test_value: f64 = 0;
        for (0..dim) |i| {
            xi[i] = new_pos[i] - pos[i];
            pos[i] = new_pos[i];
            test_value = @max(test_value, @abs(xi[i]) / @max(@abs(pos[i]), 1.0));
            d_grad[i] = grad[i];
        }
        if (test_value < tol_x) return .{ .status = .converged, .iterations = iter, .value = fp };

        const grad_scale = context.gradient(pos, grad);
        test_value = 0;
        const term = @max(@abs(value) * grad_scale, 1.0);
        for (0..dim) |i| {
            test_value = @max(test_value, @abs(grad[i]) * @max(@abs(pos[i]), 1.0));
            d_grad[i] = grad[i] - d_grad[i];
        }
        test_value /= term;
        if (test_value < options.gradient_tolerance) return .{ .status = .converged, .iterations = iter, .value = fp };

        var fac: f64 = 0;
        var fae: f64 = 0;
        var sum_d_grad: f64 = 0;
        var sum_xi: f64 = 0;
        symmetricProduct(inv_hessian, d_grad, hess_d_grad, .add);
        for (0..dim) |i| {
            fac += d_grad[i] * xi[i];
            fae += d_grad[i] * hess_d_grad[i];
            sum_d_grad += d_grad[i] * d_grad[i];
            sum_xi += xi[i] * xi[i];
        }
        if (fac > @sqrt(eps * sum_d_grad * sum_xi)) {
            fac = 1.0 / fac;
            const fad = 1.0 / fae;
            for (0..dim) |i| d_grad[i] = fac * xi[i] - fad * hess_d_grad[i];
            for (0..dim) |i| {
                pxi[i] = fac * xi[i];
                hdgi[i] = fad * hess_d_grad[i];
                dgi[i] = fae * d_grad[i];
            }
            // RDKit computes element (i, j), j >= i, as
            // h + pxi[i] * xi[j] - hdgi[i] * hess_d_grad[j] + dgi[i] * d_grad[j]
            // and copies it to (j, i). Row by row, the part left of the
            // diagonal is that expression with i and j swapped: the same
            // bits, without writing down columns.
            for (0..dim) |i| {
                const row = inv_hessian[i * dim ..][0..dim];
                updateRow(row[0..i], pxi[0..i], hdgi[0..i], dgi[0..i], xi[i], hess_d_grad[i], d_grad[i]);
                updateRow(row[i..], xi[i..], hess_d_grad[i..], d_grad[i..], pxi[i], hdgi[i], dgi[i]);
            }
        }
        symmetricProduct(inv_hessian, grad, xi, .subtract);
    }
    return .{ .status = .max_iterations, .iterations = options.max_iterations, .value = fp };
}

/// `row[j] = row[j] + a[j] * x - b[j] * y + c[j] * z`, evaluated in that
/// order.
fn updateRow(row: []f64, a: []const f64, b: []const f64, c: []const f64, x: f64, y: f64, z: f64) void {
    const V = @Vector(4, f64);
    const xv: V = @splat(x);
    const yv: V = @splat(y);
    const zv: V = @splat(z);
    var j: usize = 0;
    while (j + 4 <= row.len) : (j += 4) {
        const h: V = row[j..][0..4].*;
        const av: V = a[j..][0..4].*;
        const bv: V = b[j..][0..4].*;
        const cv: V = c[j..][0..4].*;
        row[j..][0..4].* = h + av * xv - bv * yv + cv * zv;
    }
    while (j < row.len) : (j += 1) row[j] = row[j] + a[j] * x - b[j] * y + c[j] * z;
}

/// `out[i]` = the sum over j of `m[i][j] * v[j]` (or its negative, as
/// `0 - m[i][0] * v[0] - ...`), accumulated in order of j, for a symmetric
/// `m` whose two halves hold the same bits. Several rows are accumulated at
/// once, read as neighbouring entries of row j (`m[j][i..]`); each sum
/// still goes through j in order, so the result is that of one row at a
/// time.
fn symmetricProduct(m: []const f64, v: []const f64, out: []f64, comptime op: enum { add, subtract }) void {
    const dim = v.len;
    var i: usize = 0;
    inline for (.{ 16, 4 }) |width| {
        const V = @Vector(width, f64);
        while (i + width <= dim) : (i += width) {
            var acc: V = @splat(0);
            for (v, 0..) |x, j| {
                const col: V = m[j * dim + i ..][0..width].*;
                const xv: V = @splat(x);
                acc = switch (op) {
                    .add => acc + col * xv,
                    .subtract => acc - col * xv,
                };
            }
            out[i..][0..width].* = acc;
        }
    }
    while (i < dim) : (i += 1) {
        const row = m[i * dim ..][0..dim];
        var acc: f64 = 0;
        for (row, v) |h, x| acc = switch (op) {
            .add => acc + h * x,
            .subtract => acc - h * x,
        };
        out[i] = acc;
    }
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

test "minimizes the Rosenbrock function" {
    var x = [_]f64{ -1.2, 1.0 };
    const result = try minimize(testing.allocator, Rosenbrock{}, &x, .{ .max_iterations = 500, .gradient_tolerance = 1e-8 });
    try testing.expectEqual(Status.converged, result.status);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[1], 1e-4);
    try testing.expect(result.value < 1e-8);
}

test "a point that is already a minimum converges at once" {
    var x = [_]f64{ 1.0, 1.0 };
    const result = try minimize(testing.allocator, Rosenbrock{}, &x, .{});
    try testing.expect(result.status != .max_iterations);
    try testing.expectApproxEqAbs(@as(f64, 1.0), x[0], 1e-9);
}

test "a NaN energy is not reported as converged" {
    const NanField = struct {
        pub fn energy(_: @This(), _: []const f64) f64 {
            return std.math.nan(f64);
        }
        pub fn gradient(_: @This(), _: []const f64, g: []f64) f64 {
            @memset(g, std.math.nan(f64));
            return 1.0;
        }
    };
    inline for (.{ Method.bfgs, Method.lbfgs }) |method| {
        var x = [_]f64{ 1.0, 2.0 };
        const result = try minimize(testing.allocator, NanField{}, &x, .{ .method = method });
        try testing.expect(!result.converged());
    }
    var y = [_]f64{ -1.2, 1.0 };
    const ok = try minimize(testing.allocator, Rosenbrock{}, &y, .{ .max_iterations = 500, .gradient_tolerance = 1e-8 });
    try testing.expect(ok.converged());
}

test "scaleGradient handles +inf without turning finite entries into NaN" {
    var g = [_]f64{ std.math.inf(f64), 3.0, -5.0 };
    _ = scaleGradient(&g);
    try testing.expectEqual(@as(f64, 0.0), g[0]);
    try testing.expect(std.math.isFinite(g[1]) and std.math.isFinite(g[2]));
}
