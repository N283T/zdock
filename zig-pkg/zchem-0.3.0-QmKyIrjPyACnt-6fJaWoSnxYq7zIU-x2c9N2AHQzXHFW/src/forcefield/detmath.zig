//! Sine, cosine, exponential and logarithm computed from additions and
//! multiplications only, so that they give the same bits on every platform.
//!
//! `@sin`, `@cos`, `@exp` and `@log` become calls into the C library where
//! one is linked, and C libraries round these functions differently. A
//! minimization amplifies a difference in the last bit of a bound or a
//! force constant into different coordinates, so the embedder and the force
//! field use these instead. They are accurate to a few units in the last
//! place over the arguments that occur (angles, bond orders, small
//! exponents), not correctly rounded.

const std = @import("std");

/// pi/2 split into a part with trailing zero bits and the rest, so that
/// `x - k * hi - k * lo` loses nothing for small `k`.
const half_pi_hi: f64 = 1.57079632673412561417e+00;
const half_pi_lo: f64 = 6.07710050650619224932e-11;
const ln2_hi: f64 = 6.93147180369123816490e-01;
const ln2_lo: f64 = 1.90821492927058770002e-10;

/// sin(r) for |r| <= pi/4.
fn sinKernel(r: f64) f64 {
    const r2 = r * r;
    // The Taylor series through r^21, from the small end:
    // r (1 - r^2/(2*3) (1 - r^2/(4*5) (1 - ...))).
    var p: f64 = 1.0;
    var k: i32 = 21;
    while (k >= 3) : (k -= 2) {
        p = 1.0 - r2 / @as(f64, @floatFromInt(k * (k - 1))) * p;
    }
    return r * p;
}

/// cos(r) for |r| <= pi/4.
fn cosKernel(r: f64) f64 {
    const r2 = r * r;
    // 1 - r^2/(1*2) (1 - r^2/(3*4) (1 - ...)), through r^20.
    var p: f64 = 1.0;
    var k: i32 = 20;
    while (k >= 2) : (k -= 2) {
        p = 1.0 - r2 / @as(f64, @floatFromInt(k * (k - 1))) * p;
    }
    return p;
}

const Reduced = struct { r: f64, quadrant: u2 };

fn reduce(x: f64) Reduced {
    const k = @round(x * (2.0 / std.math.pi));
    const r = (x - k * half_pi_hi) - k * half_pi_lo;
    const q: i64 = @intFromFloat(k);
    return .{ .r = r, .quadrant = @intCast(@mod(q, 4)) };
}

/// Sine of an angle in radians. Meant for angles of a few turns at most.
pub fn sin(x: f64) f64 {
    const red = reduce(x);
    return switch (red.quadrant) {
        0 => sinKernel(red.r),
        1 => cosKernel(red.r),
        2 => -sinKernel(red.r),
        3 => -cosKernel(red.r),
    };
}

/// Cosine of an angle in radians. Meant for angles of a few turns at most.
pub fn cos(x: f64) f64 {
    const red = reduce(x);
    return switch (red.quadrant) {
        0 => cosKernel(red.r),
        1 => -sinKernel(red.r),
        2 => -cosKernel(red.r),
        3 => sinKernel(red.r),
    };
}

/// e to the power `x`, for |x| up to a few hundred.
pub fn exp(x: f64) f64 {
    if (x > 700.0) return std.math.inf(f64);
    if (x < -700.0) return 0.0;
    const k = @round(x / std.math.ln2);
    const r = (x - k * ln2_hi) - k * ln2_lo;
    // |r| <= ln2/2: the series through r^17.
    var sum: f64 = 1.0;
    var n: i32 = 17;
    while (n >= 1) : (n -= 1) {
        sum = 1.0 + sum * r / @as(f64, @floatFromInt(n));
    }
    return std.math.scalbn(sum, @as(i32, @intFromFloat(k)));
}

/// Natural logarithm of a positive number.
pub fn log(x: f64) f64 {
    if (!(x > 0.0)) return if (x == 0.0) -std.math.inf(f64) else std.math.nan(f64);
    // x = m * 2^e with m in [sqrt(1/2), sqrt(2)).
    const parts = std.math.frexp(x);
    var m = parts.significand;
    var e = parts.exponent;
    if (m < std.math.sqrt1_2) {
        m *= 2.0;
        e -= 1;
    }
    // ln(m) = 2 atanh(s), s = (m - 1) / (m + 1), |s| < 0.1716.
    const s = (m - 1.0) / (m + 1.0);
    const s2 = s * s;
    var sum: f64 = 0.0;
    var n: i32 = 41;
    while (n >= 1) : (n -= 2) {
        sum = sum * s2 + 1.0 / @as(f64, @floatFromInt(n));
    }
    const ef: f64 = @floatFromInt(e);
    return (ef * ln2_hi + 2.0 * s * sum) + ef * ln2_lo;
}

const testing = std.testing;

test "agrees with the built-in functions" {
    var x: f64 = -7.0;
    while (x <= 7.0) : (x += 0.01) {
        try testing.expectApproxEqAbs(@sin(x), sin(x), 4e-16);
        try testing.expectApproxEqAbs(@cos(x), cos(x), 4e-16);
    }
    x = -30.0;
    while (x <= 30.0) : (x += 0.037) {
        try testing.expectApproxEqRel(@exp(x), exp(x), 4e-16);
    }
    x = 0.001;
    while (x <= 50.0) : (x *= 1.013) {
        try testing.expectApproxEqAbs(@log(x), log(x), 4e-16 * @max(1.0, @abs(@log(x))));
    }
    try testing.expectEqual(@as(f64, 0.0), log(1.0));
    try testing.expectEqual(@as(f64, 1.0), exp(0.0));
    try testing.expectEqual(@as(f64, 0.0), sin(0.0));
    try testing.expectEqual(@as(f64, 1.0), cos(0.0));
}
