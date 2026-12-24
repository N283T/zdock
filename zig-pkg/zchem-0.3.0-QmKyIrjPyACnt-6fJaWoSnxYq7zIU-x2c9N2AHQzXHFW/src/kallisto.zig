//! Atomic features from 3D coordinates after the kallisto package
//! (AstraZeneca; E. Caldeweyher, J. Open Source Softw. 2021, 6, 3050),
//! the ones the Jazzy model (`jazzy.zig`) is built on: covalent coordination
//! numbers, electronegativity equilibration (EEQ) partial charges, the
//! charge-dependent static polarizabilities of the D4 dispersion model and
//! van der Waals radii derived from them. A port of `kallisto/methods.py`,
//! function by function; each function names its counterpart.
//!
//! Everything works on atomic numbers and positions alone, in atomic units
//! (positions in Bohr; `bohr` is Angstrom per Bohr). Elements hydrogen to
//! radon are covered.
//!
//! Deliberately not kallisto: `getCoordinationNumbers` skips an atom's own
//! term with `i is j`, which Python answers by object identity. From index
//! 257 on, two equal integers are different objects, so every such atom
//! counts itself as a neighbour at distance 0 and its coordination number
//! comes out 0.98 too high. This port never counts an atom as its own
//! neighbour.

const std = @import("std");
const libm = @import("libm.zig");
const data = @import("kallisto_data.zig");
const Allocator = std.mem.Allocator;

pub const Coord = [3]f64;

/// Angstrom per Bohr, kallisto's value.
pub const bohr: f64 = data.bohr;

/// The highest atomic number with parameters (radon).
pub const max_atomic_num: u8 = data.elements;

pub const Error = error{
    /// An atomic number outside 1 to 86.
    UnsupportedElement,
    /// The EEQ equations have no solution (atoms at the same position).
    ChargesFailed,
} || Allocator.Error;

pub fn supports(atomic_num: u8) bool {
    return atomic_num >= 1 and atomic_num <= max_atomic_num;
}

pub fn checkElements(numbers: []const u8) error{UnsupportedElement}!void {
    for (numbers) |z| if (!supports(z)) return error.UnsupportedElement;
}

fn distanceSquared(a: Coord, b: Coord) f64 {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    return dx * dx + dy * dy + dz * dz;
}

/// `getCoordinationNumbers` with `cntype="cov"` and kallisto's default
/// threshold: the error-function counting of D4, each neighbour weighted by
/// the electronegativity difference (fitted to Wiberg bond orders of
/// diatomic molecules). Pairs further apart than `sqrt(800)` Bohr are left
/// out. The elements must be supported.
pub fn coordinationNumbers(numbers: []const u8, coords: []const Coord, out: []f64) void {
    const k4 = 4.10451;
    const k5 = 19.08857;
    const k6 = 2.0 * (11.28174 * 11.28174);
    const kn = 7.50;
    const threshold = 800.0;
    for (out, 0..) |*cn, i| {
        const ia = numbers[i] - 1;
        cn.* = 0;
        for (numbers, 0..) |zj, j| {
            if (i == j) continue;
            const ja = zj - 1;
            const r_squared = distanceSquared(coords[i], coords[j]);
            if (r_squared > threshold) continue;
            const r = @sqrt(r_squared);
            const rco = data.covalent_radius[ia] + data.covalent_radius[ja];
            const en = @abs(data.pauling_en[ia] - data.pauling_en[ja]) + k5;
            const den = k4 * libm.exp(-(en * en) / k6);
            cn.* += den * 0.5 * (1 + libm.erf(-kn * (r - rco) / rco));
        }
    }
}

/// `getAtomicPartialCharges`: the EEQ charges of a molecule of total charge
/// `charge`, from coordination numbers `cns`. Solves
///
///     | A  1 | | q |   | X |
///     | 1  0 | | l | = | Q |
///
/// with `A_ii = J_ii + sqrt(2/pi)/sqrt(a_i)`, `A_ij = erf(g_ij R_ij)/R_ij`,
/// `g_ij = 1/sqrt(a_i + a_j)` and `X_i = -EN_i + k_i sqrt(CN_i)`.
pub fn eeqCharges(allocator: Allocator, numbers: []const u8, coords: []const Coord, cns: []const f64, charge: f64, out: []f64) Error!void {
    try checkElements(numbers);
    const nat = numbers.len;
    const m = nat + 1;
    const sqrt2pi = @sqrt(2.0 / std.math.pi);
    const a = try allocator.alloc(f64, m * m);
    defer allocator.free(a);
    const x = try allocator.alloc(f64, m);
    defer allocator.free(x);
    @memset(a, 0);

    for (0..nat) |i| {
        const zi = numbers[i] - 1;
        const alpha_i = data.eeq_alp[zi] * data.eeq_alp[zi];
        a[i * m + i] = data.eeq_gamm[zi] + sqrt2pi / @sqrt(alpha_i);
        for (0..nat) |j| {
            if (i == j) continue;
            const zj = numbers[j] - 1;
            const alpha_j = data.eeq_alp[zj] * data.eeq_alp[zj];
            const r = @sqrt(distanceSquared(coords[i], coords[j]));
            const gamij = 1.0 / @sqrt(alpha_i + alpha_j);
            const v = libm.erf(gamij * r) / r;
            a[j * m + i] = v;
            a[i * m + j] = v;
        }
        x[i] = -data.eeq_en[zi] + data.eeq_cnfak[zi] * @sqrt(cns[i]);
        // The Lagrangian constraint: the charges sum to `charge`.
        a[i * m + nat] = 1.0;
        a[nat * m + i] = 1.0;
    }
    a[nat * m + nat] = 0.0;
    x[nat] = charge;

    solve(a, x, m) catch return error.ChargesFailed;
    for (x[0..nat]) |q| if (!std.math.isFinite(q)) return error.ChargesFailed;
    @memcpy(out, x[0..nat]);
}

/// Solves `a x = b` in place (`b` becomes `x`) by Gaussian elimination with
/// partial pivoting, as LAPACK's `gesv` behind `numpy.linalg.solve` does.
fn solve(a: []f64, b: []f64, n: usize) error{Singular}!void {
    for (0..n) |k| {
        var pivot = k;
        var best: f64 = @abs(a[k * n + k]);
        for (k + 1..n) |i| {
            const v = @abs(a[i * n + k]);
            if (v > best) {
                best = v;
                pivot = i;
            }
        }
        if (!(best > 0) or !std.math.isFinite(best)) return error.Singular;
        if (pivot != k) {
            for (0..n) |j| std.mem.swap(f64, &a[k * n + j], &a[pivot * n + j]);
            std.mem.swap(f64, &b[k], &b[pivot]);
        }
        const diagonal = a[k * n + k];
        for (k + 1..n) |i| {
            const factor = a[i * n + k] / diagonal;
            if (factor == 0) continue;
            a[i * n + k] = factor;
            for (k + 1..n) |j| a[i * n + j] -= factor * a[k * n + j];
            b[i] -= factor * b[k];
        }
    }
    var i = n;
    while (i > 0) {
        i -= 1;
        var sum = b[i];
        for (i + 1..n) |j| sum -= a[i * n + j] * b[j];
        b[i] = sum / a[i * n + i];
    }
}

/// `zeta` of `kallisto/utils/alpha.py`: the charge scaling of a reference
/// polarizability.
fn zeta(a: f64, c: f64, qref: f64, q: f64) f64 {
    if (q <= 0) return libm.exp(a);
    return libm.exp(a * (1.0 - libm.exp(c * (1.0 - qref / q))));
}

/// `cngw`: the Gaussian weight of a reference system.
fn cngw(wf: f64, cn: f64, cnref: f64) f64 {
    const d = cn - cnref;
    return libm.exp(-wf * (d * d));
}

/// `getPolarizabilities`: the static polarizability of every atom (atomic
/// units), interpolated between the reference systems of its element by
/// coordination number (`covcn`, `coordinationNumbers`) and scaled by its
/// partial charge (`charges`, `eeqCharges`), as the dftd4 program does.
/// The value is not a number when the coordination number is so far from
/// every reference that all weights vanish. The elements must be supported.
pub fn polarizabilities(numbers: []const u8, covcn: []const f64, charges: []const f64, out: []f64) void {
    const g_a = 3.0;
    const g_c = 2.0;
    const wf = 6.0;
    for (out, 0..) |*alpha, i| {
        const ia = numbers[i] - 1;
        const refs = data.reference[ia][0..data.reference_count[ia]];
        var norm: f64 = 0.0;
        for (refs) |ref| {
            for (0..ref.count) |iii| {
                const twf = @as(f64, @floatFromInt(iii + 1)) * wf;
                norm += cngw(twf, covcn[i], ref.cn);
            }
        }
        norm = 1.0 / norm;
        const iz = data.zeff[ia];
        alpha.* = 0;
        for (refs) |ref| {
            var gw: f64 = 0.0;
            for (0..ref.count) |iii| {
                const twf = @as(f64, @floatFromInt(iii + 1)) * wf;
                gw += cngw(twf, covcn[i], ref.cn) * norm;
            }
            const zetvec = gw * zeta(g_a, g_c * data.gam[ia], ref.x + iz, charges[i] + iz);
            alpha.* += zetvec * ref.alpha;
        }
    }
}

/// `getVanDerWaalsRadii` with `vdwtype="rahm"`: radii from polarizabilities
/// `alps` (Fedorov, Sadhukhan, Stoehr and Tkatchenko, Phys. Rev. Lett. 2018,
/// 121, 183401), scaled per element to match the radii of Rahm, Hoffmann
/// and Ashcroft (Chem. Eur. J. 2017, 23, 4017), times `scale` (`bohr` gives
/// Angstrom). The elements must be supported.
pub fn vdwRadiiRahm(numbers: []const u8, alps: []const f64, scale: f64, out: []f64) void {
    const osev = 1.0 / 7.0;
    const theta_a = 2.54;
    for (out, 0..) |*r, i| {
        const theta_b = data.rahm[numbers[i] - 1];
        r.* = scale * theta_b * theta_a * libm.pow(alps[i], osev);
    }
}

const testing = std.testing;

// kallisto 1.0.10 on the same positions (water and methanol from RDKit's
// ETDG with seed 11, as Jazzy embeds them).
test "coordination numbers, charges, polarizabilities and radii of water" {
    const numbers = [_]u8{ 8, 1, 1 };
    var coords = [_]Coord{
        .{ 0.008498, 0.401769, 0.0 },
        .{ -0.790558, -0.180286, 0.0 },
        .{ 0.782060, -0.221483, 0.0 },
    };
    for (&coords) |*c| for (c) |*v| {
        v.* /= bohr;
    };
    var cns: [3]f64 = undefined;
    coordinationNumbers(&numbers, &coords, &cns);
    var q: [3]f64 = undefined;
    try eeqCharges(testing.allocator, &numbers, &coords, &cns, 0, &q);
    try testing.expectApproxEqAbs(@as(f64, 0), q[0] + q[1] + q[2], 1e-12);
    try testing.expect(q[0] < -0.5 and q[1] > 0.25 and q[2] > 0.25);
    var alps: [3]f64 = undefined;
    polarizabilities(&numbers, &cns, &q, &alps);
    try testing.expect(alps[0] > 6 and alps[0] < 7.5);
    var radii: [3]f64 = undefined;
    vdwRadiiRahm(&numbers, &alps, bohr, &radii);
    try testing.expect(radii[0] > 1.5 and radii[0] < 2.0);
    try testing.expect(radii[1] > 1.0 and radii[1] < 1.6);
}

test "unsupported elements and coincident atoms" {
    const numbers = [_]u8{ 6, 92 };
    const coords = [_]Coord{ .{ 0, 0, 0 }, .{ 2, 0, 0 } };
    var q: [2]f64 = undefined;
    const cns = [_]f64{ 1, 1 };
    try testing.expectError(error.UnsupportedElement, eeqCharges(testing.allocator, &numbers, &coords, &cns, 0, &q));
    const same = [_]Coord{ .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    try testing.expectError(error.ChargesFailed, eeqCharges(testing.allocator, &[_]u8{ 6, 6 }, &same, &cns, 0, &q));
}

test "solve" {
    var a = [_]f64{ 0, 2, 1, 1, 1, 0, 2, 0, 3 };
    var b = [_]f64{ 7, 3, 11 };
    try solve(&a, &b, 3);
    try testing.expectApproxEqAbs(@as(f64, 1), b[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2), b[1], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 3), b[2], 1e-12);
}
