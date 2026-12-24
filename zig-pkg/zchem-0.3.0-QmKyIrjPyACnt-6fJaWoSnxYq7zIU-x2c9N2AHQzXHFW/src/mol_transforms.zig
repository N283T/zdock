//! Geometry helpers on a molecule's 3D coordinates, after RDKit's
//! `GraphMol/MolTransforms` (`MolTransforms.cpp`).
//!
//! - `centroid` and the covariance and inertia tensors about it;
//! - `principalAxesAndMoments` and `principalAxesFromGyration`;
//! - `computeCanonicalTransform` and `canonicalizeConformer`: translate the
//!   centroid to the origin and rotate so the axes of largest to smallest
//!   covariance are x, y and z. The sign of the axes follows RDKit, which
//!   takes the eigenvectors of Eigen's `SelfAdjointEigenSolver`; the same
//!   algorithm (Householder tridiagonalization of the 3 x 3 matrix, then
//!   implicit QL steps) is repeated here so the signs agree. The third axis
//!   is flipped when the three do not form a right-handed set.
//! - `bondLength`, `angle` and `dihedral` and their setters. A setter moves
//!   every atom on the far side of the bond: for `setBondLength(i, j)` and
//!   `setAngle(i, j, k)` the atoms reached from `j` and from `k`
//!   respectively without passing the first atom, and for `setDihedral` the
//!   atoms reached from `k` without passing `j`. RDKit does the same: it
//!   does not look for the smaller side.
//!
//! Positions are the molecule's single coordinate set (`Mol.coords`).

const std = @import("std");
const libm = @import("libm.zig");
const mol_mod = @import("mol.zig");
const align_mod = @import("align.zig");

const Allocator = std.mem.Allocator;
const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;
const AtomIdx = mol_mod.AtomIdx;

pub const Transform = align_mod.Transform;

pub const Error = error{
    NoCoordinates,
    NotBonded,
    BondInRing,
    BondsInRing,
    IdenticalPositions,
    NoConvergence,
    /// The atoms of an angle or dihedral are on one line, so the rotation
    /// axis is undefined (RDKit: "Cannot normalize a zero length vector").
    Collinear,
    /// The same atom given twice in an angle or dihedral.
    RepeatedAtoms,
    /// A NaN or infinite value to set (or a bond length not above 0).
    BadValue,
} || Allocator.Error;

fn coordsOf(mol: *const Mol) Error![]Coord {
    return mol.coords orelse error.NoCoordinates;
}

// ---------------------------------------------------------------------------
// Vector helpers

fn sub(a: Coord, b: Coord) Coord {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Coord, b: Coord) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn cross(a: Coord, b: Coord) Coord {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn lengthSq(a: Coord) f64 {
    return dot(a, a);
}

fn angleBetween(a: Coord, b: Coord) f64 {
    var d = dot(a, b) / @sqrt(lengthSq(a) * lengthSq(b));
    if (d < -1.0) d = -1.0 else if (d > 1.0) d = 1.0;
    return std.math.acos(d);
}

// ---------------------------------------------------------------------------
// Eigen's SelfAdjointEigenSolver for a real symmetric 3 x 3 matrix

pub const Eigen3 = struct {
    /// Ascending.
    values: [3]f64,
    /// Eigenvectors are the columns: `vectors[row][col]`.
    vectors: [3][3]f64,
};

const Givens = struct { c: f64, s: f64 };

/// `JacobiRotation::makeGivens(p, q)`.
fn makeGivens(p: f64, q: f64) Givens {
    if (q == 0) return .{ .c = if (p < 0) -1 else 1, .s = 0 };
    if (p == 0) return .{ .c = 0, .s = if (q < 0) 1 else -1 };
    if (@abs(p) > @abs(q)) {
        const t = q / p;
        var u = @sqrt(1.0 + t * t);
        if (p < 0) u = -u;
        const c = 1.0 / u;
        return .{ .c = c, .s = -t * c };
    }
    const t = p / q;
    var u = @sqrt(1.0 + t * t);
    if (q < 0) u = -u;
    const s = -1.0 / u;
    return .{ .c = -t * s, .s = s };
}

/// Eigen's `SelfAdjointEigenSolver<Matrix3d>`: eigenvalues ascending and
/// eigenvectors whose signs are the ones Eigen produces. Null when the QL
/// iteration does not converge.
pub fn eigenSelfAdjoint3(matrix: [3][3]f64) ?Eigen3 {
    // Only the lower triangle is read, scaled into [-1, 1].
    var scale: f64 = 0;
    for (0..3) |i| {
        for (0..i + 1) |j| scale = @max(scale, @abs(matrix[i][j]));
    }
    if (scale == 0) scale = 1;
    const m10 = matrix[1][0] / scale;
    const m20 = matrix[2][0] / scale;
    const m21 = matrix[2][1] / scale;
    const m00 = matrix[0][0] / scale;
    const m11 = matrix[1][1] / scale;
    const m22 = matrix[2][2] / scale;

    var diag: [3]f64 = undefined;
    var sub_d: [2]f64 = undefined;
    var q: [3][3]f64 = undefined;
    // tridiagonalization_inplace_selector<Matrix3d, 3>
    diag[0] = m00;
    const v1norm2 = m20 * m20;
    if (v1norm2 <= std.math.floatMin(f64)) {
        sub_d[0] = m10;
        sub_d[1] = m21;
        diag[1] = m11;
        diag[2] = m22;
        q = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    } else {
        const beta = @sqrt(m10 * m10 + v1norm2);
        const inv_beta = 1.0 / beta;
        const a01 = m10 * inv_beta;
        const a02 = m20 * inv_beta;
        const qq = 2.0 * a01 * m21 + a02 * (m22 - m11);
        diag[1] = m11 + a02 * qq;
        diag[2] = m22 - a02 * qq;
        sub_d[0] = beta;
        sub_d[1] = m21 - a01 * qq;
        q = .{ .{ 1, 0, 0 }, .{ 0, a01, a02 }, .{ 0, a02, -a01 } };
    }

    // computeFromTridiagonal_impl
    const n: usize = 3;
    const max_iterations: usize = 30;
    const min_pos = std.math.floatMin(f64);
    const precision_inv = 1.0 / std.math.floatEps(f64);
    var end: usize = n - 1;
    var start: usize = 0;
    var iter: usize = 0;
    while (end > 0) {
        var i = start;
        while (i < end) : (i += 1) {
            if (@abs(sub_d[i]) < min_pos) {
                sub_d[i] = 0;
            } else {
                const scaled = precision_inv * sub_d[i];
                if (scaled * scaled <= @abs(diag[i]) + @abs(diag[i + 1])) sub_d[i] = 0;
            }
        }
        while (end > 0 and sub_d[end - 1] == 0) end -= 1;
        if (end == 0) break;
        iter += 1;
        if (iter > max_iterations * n) break;
        start = end - 1;
        while (start > 0 and sub_d[start - 1] != 0) start -= 1;
        qrStep(&diag, &sub_d, start, end, &q);
    }
    if (iter > max_iterations * n) return null;

    // Selection sort, ascending, columns of Q follow.
    var i: usize = 0;
    while (i + 1 < n) : (i += 1) {
        var k: usize = 0;
        var best = diag[i];
        for (1..n - i) |d| {
            if (diag[i + d] < best) {
                best = diag[i + d];
                k = d;
            }
        }
        if (k > 0) {
            std.mem.swap(f64, &diag[i], &diag[i + k]);
            for (0..3) |r| std.mem.swap(f64, &q[r][i], &q[r][i + k]);
        }
    }
    return .{ .values = .{ diag[0] * scale, diag[1] * scale, diag[2] * scale }, .vectors = q };
}

/// `tridiagonal_qr_step` of Eigen.
fn qrStep(diag: *[3]f64, subd: *[2]f64, start: usize, end: usize, q: *[3][3]f64) void {
    const td = (diag[end - 1] - diag[end]) * 0.5;
    const e = subd[end - 1];
    var mu = diag[end];
    if (td == 0) {
        mu -= @abs(e);
    } else if (e != 0) {
        const e2 = e * e;
        const h = std.math.hypot(td, e);
        if (e2 == 0) {
            mu -= (e / (td + (if (td > 0) @as(f64, 1) else -1))) * (e / h);
        } else {
            mu -= e2 / (td + (if (td > 0) h else -h));
        }
    }
    var x = diag[start] - mu;
    var z = subd[start];
    var k = start;
    while (k < end and z != 0) : (k += 1) {
        const rot = makeGivens(x, z);
        const c = rot.c;
        const s = rot.s;
        const sdk = s * diag[k] + c * subd[k];
        const dkp1 = s * subd[k] + c * diag[k + 1];
        diag[k] = c * (c * diag[k] - s * subd[k]) - s * (c * subd[k] - s * diag[k + 1]);
        diag[k + 1] = s * sdk + c * dkp1;
        subd[k] = c * sdk - s * dkp1;
        if (k > start) subd[k - 1] = c * subd[k - 1] - s * z;
        x = subd[k];
        if (k < end - 1) {
            z = -s * subd[k + 1];
            subd[k + 1] = c * subd[k + 1];
        }
        // Q = Q * G on columns k and k + 1.
        for (0..3) |r| {
            const a = q[r][k];
            const b = q[r][k + 1];
            q[r][k] = c * a - s * b;
            q[r][k + 1] = s * a + c * b;
        }
    }
}

// ---------------------------------------------------------------------------
// Centroid, covariance, inertia

fn skip(mol: *const Mol, i: usize, ignore_hs: bool) bool {
    return ignore_hs and mol.atoms.items[i].atomic_num == 1;
}

/// `ignore_hs`, unless every atom is a hydrogen: then nothing would be left
/// and the centroid would be 0 / 0 (RDKit's NaN). Such a molecule uses all
/// its atoms.
fn ignoreHs(mol: *const Mol, ignore_hs: bool) bool {
    if (!ignore_hs) return false;
    for (mol.atoms.items) |a| {
        if (a.atomic_num != 1) return true;
    }
    return false;
}

/// `computeCentroid`: the weighted mean position; hydrogens are left out
/// when `ignore_hs`.
pub fn centroid(mol: *const Mol, coords: []const Coord, ignore_hs_in: bool, weights: ?[]const f64) Coord {
    const ignore_hs = ignoreHs(mol, ignore_hs_in);
    var res: Coord = .{ 0, 0, 0 };
    var w_sum: f64 = 0;
    for (coords, 0..) |p, i| {
        if (skip(mol, i, ignore_hs)) continue;
        const w = if (weights) |ws| ws[i] else 1.0;
        w_sum += w;
        for (0..3) |a| res[a] += p[a] * w;
    }
    for (0..3) |a| res[a] /= w_sum;
    return res;
}

/// Covariance terms about `center` as a symmetric matrix.
fn covariance(mol: *const Mol, coords: []const Coord, center: Coord, normalize: bool, ignore_hs: bool, weights: ?[]const f64) [3][3]f64 {
    var t: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    var w_sum: f64 = 0;
    for (coords, 0..) |p, i| {
        if (skip(mol, i, ignore_hs)) continue;
        const l = sub(p, center);
        const w = if (weights) |ws| ws[i] else 1.0;
        w_sum += w;
        t[0][0] += w * l[0] * l[0];
        t[0][1] += w * l[0] * l[1];
        t[0][2] += w * l[0] * l[2];
        t[1][1] += w * l[1] * l[1];
        t[1][2] += w * l[1] * l[2];
        t[2][2] += w * l[2] * l[2];
    }
    if (normalize) {
        t[0][0] /= w_sum;
        t[0][1] /= w_sum;
        t[0][2] /= w_sum;
        t[1][1] /= w_sum;
        t[1][2] /= w_sum;
        t[2][2] /= w_sum;
    }
    t[1][0] = t[0][1];
    t[2][0] = t[0][2];
    t[2][1] = t[1][2];
    return t;
}

fn inertia(mol: *const Mol, coords: []const Coord, center: Coord, ignore_hs: bool, weights: ?[]const f64) [3][3]f64 {
    var t: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (coords, 0..) |p, i| {
        if (skip(mol, i, ignore_hs)) continue;
        const l = sub(p, center);
        const w = if (weights) |ws| ws[i] else 1.0;
        t[0][0] += w * (l[1] * l[1] + l[2] * l[2]);
        t[1][1] += w * (l[0] * l[0] + l[2] * l[2]);
        t[2][2] += w * (l[1] * l[1] + l[0] * l[0]);
        t[0][1] -= w * l[0] * l[1];
        t[0][2] -= w * l[0] * l[2];
        t[1][2] -= w * l[2] * l[1];
    }
    t[1][0] = t[0][1];
    t[2][0] = t[0][2];
    t[2][1] = t[1][2];
    return t;
}

pub const Principal = struct {
    /// Axes are the columns: `axes[row][col]`, ascending moments.
    axes: [3][3]f64,
    moments: [3]f64,
};

/// `computePrincipalAxesAndMoments`: eigen decomposition of the inertia
/// tensor about the (weighted) centroid; the eigenvalues ascend.
pub fn principalAxesAndMoments(mol: *const Mol, ignore_hs_in: bool, weights: ?[]const f64) Error!Principal {
    const ignore_hs = ignoreHs(mol, ignore_hs_in);
    const coords = try coordsOf(mol);
    const origin = centroid(mol, coords, ignore_hs, weights);
    const e = eigenSelfAdjoint3(inertia(mol, coords, origin, ignore_hs, weights)) orelse return error.NoConvergence;
    return .{ .axes = e.vectors, .moments = e.values };
}

/// `computePrincipalAxesAndMomentsFromGyrationMatrix`: the same from the
/// normalized covariance matrix. The axes are not guaranteed right-handed.
pub fn principalAxesFromGyration(mol: *const Mol, ignore_hs_in: bool, weights: ?[]const f64) Error!Principal {
    const ignore_hs = ignoreHs(mol, ignore_hs_in);
    const coords = try coordsOf(mol);
    const origin = centroid(mol, coords, ignore_hs, weights);
    const e = eigenSelfAdjoint3(covariance(mol, coords, origin, true, ignore_hs, weights)) orelse return error.NoConvergence;
    return .{ .axes = e.vectors, .moments = e.values };
}

pub const CanonicalOptions = struct {
    /// Origin of the new frame; the centroid when null.
    center: ?Coord = null,
    /// Divide the covariance by the number of atoms (changes only the
    /// eigenvalues, not the axes).
    normalize_covar: bool = false,
    ignore_hs: bool = true,
};

/// `computeCanonicalTransform`: moves `center` to the origin and the axes
/// of largest, middle and smallest covariance onto x, y and z. Applying it
/// to `p` gives `rotation * (p - center)`.
pub fn computeCanonicalTransform(mol: *const Mol, options: CanonicalOptions) Error!Transform {
    const coords = try coordsOf(mol);
    const ignore_hs = ignoreHs(mol, options.ignore_hs);
    const origin = options.center orelse centroid(mol, coords, ignore_hs, null);
    var rot: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    if (coords.len > 1) {
        const cov = covariance(mol, coords, origin, options.normalize_covar, ignore_hs, null);
        if (eigenSelfAdjoint3(cov)) |e| {
            // Rows of the rotation are the eigenvectors, largest first. The
            // stable sort keeps Eigen's order among equal values, which
            // std::sort does not promise; ties are degenerate anyway.
            var order = [3]usize{ 0, 1, 2 };
            std.mem.sort(usize, &order, e.values, struct {
                fn greater(v: [3]f64, a: usize, b: usize) bool {
                    return v[a] > v[b];
                }
            }.greater);
            for (0..3) |row| {
                for (0..3) |col| rot[row][col] = e.vectors[col][order[row]];
            }
        }
    }
    // A right-handed set: the sign of the determinant, as RDKit computes it.
    const test_value =
        rot[0][2] * (rot[1][0] * rot[2][1] - rot[2][0] * rot[1][1]) +
        rot[1][2] * (rot[2][0] * rot[0][1] - rot[2][1] * rot[0][0]) +
        rot[2][2] * (rot[0][0] * rot[1][1] - rot[1][0] * rot[0][1]);
    if (test_value < 0.0) {
        for (0..3) |i| rot[2][i] = -rot[2][i];
    }
    var t: Transform = .{ .rotation = rot };
    const neg: Coord = .{ -origin[0], -origin[1], -origin[2] };
    t.translation = .{ 0, 0, 0 };
    t.translation = t.apply(neg);
    return t;
}

/// `CanonicalizeConformer`: applies the canonical transform to the
/// molecule's coordinates.
pub fn canonicalizeConformer(mol: *Mol, options: CanonicalOptions) Error!void {
    const t = try computeCanonicalTransform(mol, options);
    t.applyAll(mol.coords.?);
}

/// Applies `t` to every position of the molecule.
pub fn transformConformer(mol: *Mol, t: Transform) Error!void {
    t.applyAll(try coordsOf(mol));
}

// ---------------------------------------------------------------------------
// Bond lengths, angles, dihedrals

/// The atoms `setBondLength` and its relatives move: reached from `start`
/// without passing `blocked`, `start` itself included, in index order.
/// The caller owns the slice.
pub fn sideAtoms(allocator: Allocator, mol: *const Mol, blocked: AtomIdx, start: AtomIdx) Allocator.Error![]AtomIdx {
    const n = mol.numAtoms();
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    seen[blocked] = true;
    seen[start] = true;
    var stack: std.ArrayList(AtomIdx) = .empty;
    defer stack.deinit(allocator);
    try stack.append(allocator, start);
    while (stack.pop()) |u| {
        for (mol.bondsOf(u)) |bi| {
            const v = mol.neighbor(u, bi);
            if (seen[v]) continue;
            seen[v] = true;
            try stack.append(allocator, v);
        }
    }
    var out: std.ArrayList(AtomIdx) = .empty;
    errdefer out.deinit(allocator);
    for (0..n) |i| {
        if (seen[i] and i != blocked) try out.append(allocator, @intCast(i));
    }
    return out.toOwnedSlice(allocator);
}

fn bondInRing(mol: *Mol, a: AtomIdx, b: AtomIdx) Error!bool {
    const bi = mol.bondBetween(a, b) orelse return error.NotBonded;
    const info = try mol.ringInfo();
    return info.isBondInRing(bi);
}

pub fn bondLength(mol: *const Mol, i: AtomIdx, j: AtomIdx) Error!f64 {
    const pos = try coordsOf(mol);
    return @sqrt(lengthSq(sub(pos[i], pos[j])));
}

/// `SetBondLength`: atoms `i` and `j` must be bonded outside any ring; the
/// atoms on the side of `j` move.
pub fn setBondLength(allocator: Allocator, mol: *Mol, i: AtomIdx, j: AtomIdx, value: f64) Error!void {
    const pos = try coordsOf(mol);
    if (!std.math.isFinite(value) or !(value > 0)) return error.BadValue;
    if (mol.bondBetween(i, j) == null) return error.NotBonded;
    if (try bondInRing(mol, i, j)) return error.BondInRing;
    const v0 = sub(pos[i], pos[j]);
    const orig = @sqrt(lengthSq(v0));
    if (orig <= 1e-8) return error.IdenticalPositions;
    const moved = try sideAtoms(allocator, mol, i, j);
    defer allocator.free(moved);
    const f = value / orig - 1.0;
    const v: Coord = .{ v0[0] * f, v0[1] * f, v0[2] * f };
    for (moved) |a| pos[a] = sub(pos[a], v);
}

/// Angle at `j` between `i` and `k`, in radians.
pub fn angleRad(mol: *const Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx) Error!f64 {
    const pos = try coordsOf(mol);
    const r_ji = sub(pos[i], pos[j]);
    if (lengthSq(r_ji) <= 1e-16) return error.IdenticalPositions;
    const r_jk = sub(pos[k], pos[j]);
    if (lengthSq(r_jk) <= 1e-16) return error.IdenticalPositions;
    return angleBetween(r_ji, r_jk);
}

pub fn angleDeg(mol: *const Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx) Error!f64 {
    return std.math.radiansToDegrees(try angleRad(mol, i, j, k));
}

/// Rotation matrix of `angle` about the unit vector `axis`
/// (`Transform3D::SetRotation(angle, axis)`).
fn rotation(angle: f64, axis: Coord) [3][3]f64 {
    const c = libm.cos(angle);
    const s = libm.sin(angle);
    const t = 1 - c;
    const x = axis[0];
    const y = axis[1];
    const z = axis[2];
    return .{
        .{ t * x * x + c, t * x * y - s * z, t * x * z + s * y },
        .{ t * x * y + s * z, t * y * y + c, t * y * z - s * x },
        .{ t * x * z - s * y, t * y * z + s * x, t * z * z + c },
    };
}

fn rotateAbout(pos: []Coord, moved: []const AtomIdx, origin: Coord, angle: f64, axis: Coord) void {
    const r = rotation(angle, axis);
    for (moved) |a| {
        const p = sub(pos[a], origin);
        pos[a] = .{
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + origin[0],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + origin[1],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + origin[2],
        };
    }
}

fn normalized(v: Coord) Coord {
    const l = @sqrt(lengthSq(v));
    return .{ v[0] / l, v[1] / l, v[2] / l };
}

/// `SetAngleRad`: bonds `j-i` and `j-k` must exist and not both be in rings;
/// the atoms on the side of `k` rotate about the normal of the plane.
pub fn setAngleRad(allocator: Allocator, mol: *Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, value: f64) Error!void {
    const pos = try coordsOf(mol);
    if (!std.math.isFinite(value)) return error.BadValue;
    if (i == j or i == k or j == k) return error.RepeatedAtoms;
    if (mol.bondBetween(j, i) == null or mol.bondBetween(j, k) == null) return error.NotBonded;
    if (try bondInRing(mol, j, i) and try bondInRing(mol, j, k)) return error.BondsInRing;
    const r_ji = sub(pos[i], pos[j]);
    if (lengthSq(r_ji) <= 1e-16) return error.IdenticalPositions;
    const r_jk = sub(pos[k], pos[j]);
    if (lengthSq(r_jk) <= 1e-16) return error.IdenticalPositions;
    const delta = value - angleBetween(r_ji, r_jk);
    const origin = pos[j];
    const normal = cross(r_ji, r_jk);
    // RDKit's `Point3D::normalize` refuses a vector shorter than this.
    if (!(@sqrt(lengthSq(normal)) >= 1e-16)) return error.Collinear;
    const axis = normalized(normal);
    const moved = try sideAtoms(allocator, mol, j, k);
    defer allocator.free(moved);
    rotateAbout(pos, moved, origin, delta, axis);
}

pub fn setAngleDeg(allocator: Allocator, mol: *Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, value: f64) Error!void {
    return setAngleRad(allocator, mol, i, j, k, std.math.degreesToRadians(value));
}

/// The signed dihedral of RDKit's `GetDihedralRad`, with the vectors it
/// derives.
fn dihedralOf(pos: []const Coord, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) Error!struct { value: f64, r_jk: Coord } {
    const r_ij = sub(pos[j], pos[i]);
    if (lengthSq(r_ij) <= 1e-16) return error.IdenticalPositions;
    const r_jk = sub(pos[k], pos[j]);
    if (lengthSq(r_jk) <= 1e-16) return error.IdenticalPositions;
    const r_kl = sub(pos[l], pos[k]);
    if (lengthSq(r_kl) <= 1e-16) return error.IdenticalPositions;
    const n_ijk = cross(r_ij, r_jk);
    const n_jkl = cross(r_jk, r_kl);
    const m = cross(n_ijk, r_jk);
    const value = -std.math.atan2(
        dot(m, n_jkl) / @sqrt(lengthSq(n_jkl) * lengthSq(m)),
        dot(n_ijk, n_jkl) / @sqrt(lengthSq(n_ijk) * lengthSq(n_jkl)),
    );
    return .{ .value = value, .r_jk = r_jk };
}

/// Signed dihedral i-j-k-l in radians.
pub fn dihedralRad(mol: *const Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) Error!f64 {
    return (try dihedralOf(try coordsOf(mol), i, j, k, l)).value;
}

pub fn dihedralDeg(mol: *const Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) Error!f64 {
    return std.math.radiansToDegrees(try dihedralRad(mol, i, j, k, l));
}

/// `SetDihedralRad`: `j-k` must be a bond outside any ring; the atoms on the
/// side of `k` rotate about it.
pub fn setDihedralRad(allocator: Allocator, mol: *Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx, value: f64) Error!void {
    const pos = try coordsOf(mol);
    if (!std.math.isFinite(value)) return error.BadValue;
    if (i == j or i == k or i == l or j == k or j == l or k == l) return error.RepeatedAtoms;
    if (mol.bondBetween(j, k) == null) return error.NotBonded;
    if (try bondInRing(mol, j, k)) return error.BondInRing;
    const d = try dihedralOf(pos, i, j, k, l);
    // An end atom on the axis j-k: the dihedral is undefined (NaN).
    if (!std.math.isFinite(d.value)) return error.Collinear;
    const delta = value - d.value;
    const origin = pos[j];
    const axis = normalized(sub(pos[k], pos[j]));
    const moved = try sideAtoms(allocator, mol, j, k);
    defer allocator.free(moved);
    rotateAbout(pos, moved, origin, delta, axis);
}

pub fn setDihedralDeg(allocator: Allocator, mol: *Mol, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx, value: f64) Error!void {
    return setDihedralRad(allocator, mol, i, j, k, l, std.math.degreesToRadians(value));
}

// ---------------------------------------------------------------------------

const testing = std.testing;
test "eigen solver on a diagonal and a general matrix" {
    const e = eigenSelfAdjoint3(.{ .{ 3, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 2 } }).?;
    try testing.expectApproxEqAbs(@as(f64, 1), e.values[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 3), e.values[2], 1e-12);
    const m: [3][3]f64 = .{ .{ 4, 1, 2 }, .{ 1, 3, 0.5 }, .{ 2, 0.5, 5 } };
    const g = eigenSelfAdjoint3(m).?;
    // M v = lambda v for every pair.
    for (0..3) |c| {
        for (0..3) |r| {
            var mv: f64 = 0;
            for (0..3) |k| mv += m[r][k] * g.vectors[k][c];
            try testing.expectApproxEqAbs(g.values[c] * g.vectors[r][c], mv, 1e-12);
        }
    }
}

fn threeD(allocator: Allocator, atoms: []const mol_mod.Atom, bonds: []const [2]AtomIdx, pts: []const Coord) !Mol {
    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (atoms) |a| _ = try m.addAtom(a);
    for (bonds) |b| _ = try m.addBond(b[0], b[1], .single);
    try m.setCoords(pts, true);
    return m;
}

test "canonical transform puts the long axis on x" {
    const c: mol_mod.Atom = .{ .atomic_num = 6 };
    var m = try threeD(testing.allocator, &.{ c, c, c, c }, &.{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 } }, &.{
        .{ 1, 2, 3 }, .{ 1, 2, 4.5 }, .{ 1, 2.2, 6 }, .{ 1, 2.1, 7.5 },
    });
    defer m.deinit();
    try canonicalizeConformer(&m, .{});
    const p = m.coords.?;
    var sum: Coord = .{ 0, 0, 0 };
    for (p) |q| for (0..3) |a| {
        sum[a] += q[a];
    };
    for (sum) |s| try testing.expectApproxEqAbs(@as(f64, 0), s, 1e-9);
    // Almost all of the spread is along x now.
    try testing.expect(@abs(p[3][0] - p[0][0]) > 4.4);
    try testing.expect(@abs(p[3][1] - p[0][1]) < 0.2);
}

test "a molecule of hydrogens only is oriented on all its atoms" {
    const h: mol_mod.Atom = .{ .atomic_num = 1 };
    var m = try threeD(testing.allocator, &.{ h, h }, &.{.{ 0, 1 }}, &.{ .{ 1, 2, 3 }, .{ 1.3, 2.4, 3.5 } });
    defer m.deinit();
    try canonicalizeConformer(&m, .{});
    for (m.coords.?) |p| for (p) |x| try testing.expect(std.math.isFinite(x));
    try testing.expectApproxEqAbs(@as(f64, 0), m.coords.?[0][0] + m.coords.?[1][0], 1e-12);
    const pa = try principalAxesAndMoments(&m, true, null);
    for (pa.moments) |x| try testing.expect(std.math.isFinite(x));
    var one = try threeD(testing.allocator, &.{h}, &.{}, &.{.{ 1, 2, 3 }});
    defer one.deinit();
    try canonicalizeConformer(&one, .{});
    try testing.expectEqual(Coord{ 0, 0, 0 }, one.coords.?[0]);
}

test "dihedral setter reaches the requested angle and keeps lengths" {
    const c: mol_mod.Atom = .{ .atomic_num = 6 };
    var m = try threeD(testing.allocator, &.{ c, c, c, c, c }, &.{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 4 } }, &.{
        .{ 0, 1.2, 0.3 }, .{ 0.1, 0, 0 }, .{ 1.5, 0, 0.1 }, .{ 2.1, 1.3, 0.2 }, .{ 3.3, 1.4, 1.1 },
    });
    defer m.deinit();
    const l0 = try bondLength(&m, 3, 4);
    try setDihedralDeg(testing.allocator, &m, 0, 1, 2, 3, 60.0);
    try testing.expectApproxEqAbs(@as(f64, 60.0), try dihedralDeg(&m, 0, 1, 2, 3), 1e-9);
    try testing.expectApproxEqAbs(l0, try bondLength(&m, 3, 4), 1e-9);
    try setAngleDeg(testing.allocator, &m, 1, 2, 3, 100.0);
    try testing.expectApproxEqAbs(@as(f64, 100.0), try angleDeg(&m, 1, 2, 3), 1e-9);
    try setBondLength(testing.allocator, &m, 1, 2, 2.0);
    try testing.expectApproxEqAbs(@as(f64, 2.0), try bondLength(&m, 1, 2), 1e-9);
    try testing.expectError(error.NotBonded, setBondLength(testing.allocator, &m, 0, 2, 1.0));
}

test "setters refuse collinear atoms, repeated atoms and non-finite values" {
    const c: mol_mod.Atom = .{ .atomic_num = 6 };
    // Atoms 0-1-2 on one line, 3 off it.
    var m = try threeD(testing.allocator, &.{ c, c, c, c }, &.{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 } }, &.{
        .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 3.0, 0, 0 }, .{ 3.5, 1.4, 0 },
    });
    defer m.deinit();
    const before = try testing.allocator.dupe(Coord, m.coords.?);
    defer testing.allocator.free(before);
    try testing.expectError(error.Collinear, setAngleDeg(testing.allocator, &m, 0, 1, 2, 120.0));
    try testing.expectError(error.Collinear, setDihedralDeg(testing.allocator, &m, 0, 1, 2, 3, 60.0));
    try testing.expectError(error.RepeatedAtoms, setAngleDeg(testing.allocator, &m, 2, 1, 2, 90.0));
    try testing.expectError(error.RepeatedAtoms, setDihedralDeg(testing.allocator, &m, 3, 2, 1, 2, 60.0));
    try testing.expectError(error.BadValue, setBondLength(testing.allocator, &m, 0, 1, std.math.nan(f64)));
    try testing.expectError(error.BadValue, setBondLength(testing.allocator, &m, 0, 1, 0.0));
    try testing.expectError(error.BadValue, setAngleDeg(testing.allocator, &m, 1, 2, 3, std.math.inf(f64)));
    try testing.expectError(error.BadValue, setDihedralDeg(testing.allocator, &m, 0, 1, 2, 3, std.math.nan(f64)));
    // Nothing moved.
    try testing.expectEqualSlices(Coord, before, m.coords.?);
}
