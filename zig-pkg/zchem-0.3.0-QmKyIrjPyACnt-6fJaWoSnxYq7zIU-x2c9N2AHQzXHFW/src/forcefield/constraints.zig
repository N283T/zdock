//! Constraints added to a force field as extra terms: distance, angle,
//! torsion and position constraints and fixed atoms. A port of RDKit's
//! `Code/ForceField/{Distance,Angle,Torsion,Position}Constraint.cpp` and of
//! `ForceField::fixedPoints()`; the UFF and MMFF builders share them, as in
//! RDKit. Positions are flat (x, y, z per atom), energies in kcal/mol,
//! angles in degrees.
//!
//! A `Set` belongs to a force field (`ForceField.constraints`); it adds its
//! energy to the energy and its gradient to the gradient, and zeroes the
//! gradient of the fixed atoms. An empty set changes nothing.

const std = @import("std");
const Allocator = std.mem.Allocator;

const V3 = [3]f64;

inline fn at(pos: []const f64, i: u32) V3 {
    return pos[3 * i ..][0..3].*;
}
inline fn sub(a: V3, b: V3) V3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
inline fn dot(a: V3, b: V3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
inline fn scale(a: V3, s: f64) V3 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}
inline fn neg(a: V3) V3 {
    return .{ -a[0], -a[1], -a[2] };
}
inline fn length(a: V3) f64 {
    return @sqrt(dot(a, a));
}
inline fn addTo(grad: []f64, i: u32, v: V3) void {
    grad[3 * i] += v[0];
    grad[3 * i + 1] += v[1];
    grad[3 * i + 2] += v[2];
}

const rad2deg = 180.0 / std.math.pi;

/// RDKit's `normalizeAngleDeg`: into [-180, 180].
pub fn normalizeAngleDeg(angle: f64) f64 {
    var a = @rem(angle, 360.0);
    if (a < -180.0) {
        a += 360.0;
    } else if (a > 180.0) {
        a -= 360.0;
    }
    return a;
}

const Dihedral = struct { phi: f64, r: [4]V3 };

/// RDKit's `computeDihedral` (radians, IUPAC sign) with the vectors the
/// gradient needs.
fn dihedral(pos: []const f64, a1: u32, a2: u32, a3: u32, a4: u32) Dihedral {
    const r0 = sub(at(pos, a1), at(pos, a2));
    const r1 = sub(at(pos, a3), at(pos, a2));
    const r2 = neg(r1);
    const r3 = sub(at(pos, a4), at(pos, a3));
    var t0 = cross(r0, r1);
    t0 = scale(t0, 1.0 / @max(length(t0), 1.0e-5));
    var t1 = cross(r2, r3);
    t1 = scale(t1, 1.0 / @max(length(t1), 1.0e-5));
    const cos_phi = std.math.clamp(dot(t0, t1), -1.0, 1.0);
    const m = cross(t0, r1);
    const m_len = @max(length(m), 1.0e-5);
    return .{ .phi = -std.math.atan2(dot(m, t1) / m_len, cos_phi), .r = .{ r0, r1, r2, r3 } };
}

/// The dihedral a1-a2-a3-a4 of flat positions in degrees (RDKit's sign).
pub fn dihedralDegrees(pos: []const f64, a1: u32, a2: u32, a3: u32, a4: u32) f64 {
    return dihedral(pos, a1, a2, a3, a4).phi * rad2deg;
}

/// The angle i-j-k of flat positions in degrees, as RDKit's angle
/// constraint computes it.
pub fn angleDegrees(pos: []const f64, i: u32, j: u32, k: u32) f64 {
    return angleDeg(pos, i, j, k);
}

fn angleDeg(pos: []const f64, i: u32, j: u32, k: u32) f64 {
    const r0 = sub(at(pos, i), at(pos, j));
    const r1 = sub(at(pos, k), at(pos, j));
    const l0 = @max(1.0e-5, dot(r0, r0));
    const l1 = @max(1.0e-5, dot(r1, r1));
    const c = std.math.clamp(dot(r0, r1) / @sqrt(l0 * l1), -1.0, 1.0);
    return rad2deg * std.math.acos(c);
}

pub const Distance = struct {
    i: u32,
    j: u32,
    min: f64,
    max: f64,
    k: f64,
};

pub const Angle = struct {
    i: u32,
    j: u32,
    k_atom: u32,
    min_deg: f64,
    max_deg: f64,
    k: f64,
};

pub const Torsion = struct {
    i: u32,
    j: u32,
    k_atom: u32,
    l: u32,
    min_deg: f64,
    max_deg: f64,
    k: f64,
};

pub const Position = struct {
    i: u32,
    origin: V3,
    max_displacement: f64,
    k: f64,
};

pub const Constraint = union(enum) {
    distance: Distance,
    angle: Angle,
    torsion: Torsion,
    position: Position,
};

pub const Error = Allocator.Error || error{
    /// An atom index outside the molecule.
    BadAtom,
    /// The lower bound is above the upper one, or an angle is outside 0 to
    /// 180 degrees.
    BadBounds,
    /// A bound, force constant or displacement that is NaN or infinite (or
    /// a negative force constant or displacement).
    BadValue,
    /// The same atom twice in one constraint.
    RepeatedAtoms,
};

fn checkValues(values: []const f64) Error!void {
    for (values) |v| if (!std.math.isFinite(v)) return error.BadValue;
}

/// RDKit's `computeDihedralTerm`: how far the angle is from the allowed
/// range, in degrees, signed.
fn torsionTerm(phi_deg: f64, min_deg: f64, max_deg: f64) f64 {
    var target = phi_deg;
    if (!(phi_deg > min_deg and phi_deg < max_deg) and
        !(phi_deg > min_deg and min_deg > max_deg) and
        !(phi_deg < max_deg and min_deg > max_deg))
    {
        const to_min = normalizeAngleDeg(phi_deg - min_deg);
        const to_max = normalizeAngleDeg(phi_deg - max_deg);
        target = if (@abs(to_min) < @abs(to_max)) min_deg else max_deg;
    }
    return normalizeAngleDeg(phi_deg - target);
}

fn angleTerm(angle: f64, min_deg: f64, max_deg: f64) f64 {
    if (angle < min_deg) return angle - min_deg;
    if (angle > max_deg) return angle - max_deg;
    return 0.0;
}

pub const Set = struct {
    items: std.ArrayList(Constraint) = .empty,
    /// Atoms whose gradient is zeroed: the minimizer cannot move them.
    fixed: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *Set, allocator: Allocator) void {
        self.items.deinit(allocator);
        self.fixed.deinit(allocator);
        self.* = .{};
    }

    pub fn isEmpty(self: *const Set) bool {
        return self.items.items.len == 0 and self.fixed.items.len == 0;
    }

    pub fn clear(self: *Set) void {
        self.items.clearRetainingCapacity();
        self.fixed.clearRetainingCapacity();
    }

    fn checkAtom(pos: []const f64, i: u32) Error!void {
        if (3 * @as(usize, i) + 3 > pos.len) return error.BadAtom;
    }

    /// Keeps the distance of atoms `i` and `j` between `min` and `max`
    /// (`UFFAddDistanceConstraint`: energy 0.5 k d^2 outside the range).
    /// With `relative` the bounds are offsets from the distance at `pos`.
    pub fn addDistance(self: *Set, allocator: Allocator, pos: []const f64, i: u32, j: u32, relative: bool, min: f64, max: f64, k: f64) Error!void {
        try checkAtom(pos, i);
        try checkAtom(pos, j);
        if (i == j) return error.RepeatedAtoms;
        try checkValues(&.{ min, max, k });
        if (k < 0) return error.BadValue;
        if (max < min) return error.BadBounds;
        var lo = min;
        var hi = max;
        if (relative) {
            const d = length(sub(at(pos, i), at(pos, j)));
            lo = @max(d + min, 0.0);
            hi = @max(d + max, 0.0);
        }
        try self.items.append(allocator, .{ .distance = .{ .i = i, .j = j, .min = lo, .max = hi, .k = k } });
    }

    /// Keeps the angle i-j-k between `min_deg` and `max_deg` (energy
    /// k a^2 with the excess `a` in degrees).
    pub fn addAngle(self: *Set, allocator: Allocator, pos: []const f64, i: u32, j: u32, k_atom: u32, relative: bool, min_deg: f64, max_deg: f64, k: f64) Error!void {
        try checkAtom(pos, i);
        try checkAtom(pos, j);
        try checkAtom(pos, k_atom);
        if (i == j or i == k_atom or j == k_atom) return error.RepeatedAtoms;
        try checkValues(&.{ min_deg, max_deg, k });
        if (k < 0) return error.BadValue;
        if (min_deg > max_deg) return error.BadBounds;
        var lo = min_deg;
        var hi = max_deg;
        if (relative) {
            const a = angleDeg(pos, i, j, k_atom);
            lo += a;
            hi += a;
        }
        if (lo < 0.0 or lo > 180.0 or hi < 0.0 or hi > 180.0) return error.BadBounds;
        try self.items.append(allocator, .{ .angle = .{ .i = i, .j = j, .k_atom = k_atom, .min_deg = lo, .max_deg = hi, .k = k } });
    }

    /// Keeps the dihedral i-j-k-l (IUPAC sign) in the range from `min_deg`
    /// to `max_deg`, going up from the first to the second; the range may
    /// wrap around 180 degrees (energy k t^2 with the excess `t` in
    /// degrees).
    pub fn addTorsion(self: *Set, allocator: Allocator, pos: []const f64, i: u32, j: u32, k_atom: u32, l: u32, relative: bool, min_deg: f64, max_deg: f64, k: f64) Error!void {
        try checkAtom(pos, i);
        try checkAtom(pos, j);
        try checkAtom(pos, k_atom);
        try checkAtom(pos, l);
        if (i == j or i == k_atom or i == l or j == k_atom or j == l or k_atom == l) return error.RepeatedAtoms;
        try checkValues(&.{ min_deg, max_deg, k });
        if (k < 0) return error.BadValue;
        if (min_deg > max_deg) return error.BadBounds;
        var lo = min_deg;
        var hi = max_deg;
        if (relative) {
            const phi = dihedral(pos, i, j, k_atom, l).phi * rad2deg;
            lo += phi;
            hi += phi;
        }
        try self.items.append(allocator, .{ .torsion = .{
            .i = i,
            .j = j,
            .k_atom = k_atom,
            .l = l,
            .min_deg = normalizeAngleDeg(lo),
            .max_deg = normalizeAngleDeg(hi),
            .k = k,
        } });
    }

    /// Keeps atom `i` within `max_displacement` of where it is at `pos`
    /// (energy 0.5 k d^2 beyond).
    pub fn addPosition(self: *Set, allocator: Allocator, pos: []const f64, i: u32, max_displacement: f64, k: f64) Error!void {
        try checkAtom(pos, i);
        try checkValues(&.{ max_displacement, k });
        if (max_displacement < 0 or k < 0) return error.BadValue;
        try self.items.append(allocator, .{ .position = .{ .i = i, .origin = at(pos, i), .max_displacement = max_displacement, .k = k } });
    }

    /// Keeps atom `i` where it is: its gradient is zero.
    pub fn addFixed(self: *Set, allocator: Allocator, n_atoms: u32, i: u32) Error!void {
        if (i >= n_atoms) return error.BadAtom;
        for (self.fixed.items) |f| if (f == i) return;
        try self.fixed.append(allocator, i);
    }

    pub fn energy(self: *const Set, pos: []const f64) f64 {
        var total: f64 = 0;
        for (self.items.items) |c| {
            switch (c) {
                .distance => |d| {
                    const dist = length(sub(at(pos, d.i), at(pos, d.j)));
                    var term: f64 = 0;
                    if (dist < d.min) {
                        term = d.min - dist;
                    } else if (dist > d.max) {
                        term = dist - d.max;
                    }
                    total += 0.5 * d.k * term * term;
                },
                .angle => |a| {
                    const t = angleTerm(angleDeg(pos, a.i, a.j, a.k_atom), a.min_deg, a.max_deg);
                    total += a.k * t * t;
                },
                .torsion => |x| {
                    const phi = dihedral(pos, x.i, x.j, x.k_atom, x.l).phi * rad2deg;
                    const t = torsionTerm(phi, x.min_deg, x.max_deg);
                    total += x.k * t * t;
                },
                .position => |p| {
                    const dist = length(sub(at(pos, p.i), p.origin));
                    const term = @max(dist - p.max_displacement, 0.0);
                    total += 0.5 * p.k * term * term;
                },
            }
        }
        return total;
    }

    /// Adds the gradient of the constraints to `grad` and zeroes the
    /// entries of the fixed atoms (call after every other term).
    pub fn addGradient(self: *const Set, pos: []const f64, grad: []f64) void {
        for (self.items.items) |c| {
            switch (c) {
                .distance => |d| {
                    const p1 = at(pos, d.i);
                    const p2 = at(pos, d.j);
                    const dist = length(sub(p1, p2));
                    var pre: f64 = 0;
                    if (dist < d.min) {
                        pre = dist - d.min;
                    } else if (dist > d.max) {
                        pre = dist - d.max;
                    } else continue;
                    pre *= d.k;
                    const g = scale(sub(p1, p2), pre / @max(dist, 1.0e-8));
                    addTo(grad, d.i, g);
                    addTo(grad, d.j, neg(g));
                },
                .angle => |a| {
                    const r0 = sub(at(pos, a.i), at(pos, a.j));
                    const r1 = sub(at(pos, a.k_atom), at(pos, a.j));
                    const l0 = @max(1.0e-5, dot(r0, r0));
                    const l1 = @max(1.0e-5, dot(r1, r1));
                    const cos_t = std.math.clamp(dot(r0, r1) / @sqrt(l0 * l1), -1.0, 1.0);
                    const angle = rad2deg * std.math.acos(cos_t);
                    const t = angleTerm(angle, a.min_deg, a.max_deg);
                    const de_dtheta = 2.0 * rad2deg * a.k * t;
                    const rp = cross(r1, r0);
                    const prefactor = de_dtheta / @max(1.0e-5, length(rp));
                    const t0 = -prefactor / l0;
                    const t1 = prefactor / l1;
                    const g0 = scale(cross(r0, rp), t0);
                    const g2 = scale(cross(r1, rp), t1);
                    addTo(grad, a.i, g0);
                    addTo(grad, a.j, neg(.{ g0[0] + g2[0], g0[1] + g2[1], g0[2] + g2[2] }));
                    addTo(grad, a.k_atom, g2);
                },
                .torsion => |x| {
                    const dh = dihedral(pos, x.i, x.j, x.k_atom, x.l);
                    const r = dh.r;
                    const t = torsionTerm(dh.phi * rad2deg, x.min_deg, x.max_deg);
                    // Within the range the term adds nothing. Not RDKit,
                    // whose 0 / 0 gives NaN for a straight angle i-j-k or
                    // j-k-l; a straight angle outside the range gets no
                    // gradient from its side either (the torsion is not
                    // defined there), nor do j and k in one place.
                    if (t == 0) continue;
                    const de_dphi = 2.0 * rad2deg * x.k * t;
                    const d23 = length(sub(at(pos, x.j), at(pos, x.k_atom)));
                    if (d23 == 0) continue;
                    const r31 = sub(at(pos, x.k_atom), at(pos, x.i));
                    const r42 = sub(at(pos, x.l), at(pos, x.j));
                    const prefactor = de_dphi / d23;
                    const tt0 = cross(r[0], r[1]);
                    const tt1 = cross(r[2], r[3]);
                    const l0 = dot(tt0, tt0);
                    const l1 = dot(tt1, tt1);
                    const dedt0: V3 = if (l0 == 0) @splat(0) else scale(cross(tt0, r[2]), prefactor / l0);
                    const dedt1: V3 = if (l1 == 0) @splat(0) else scale(cross(tt1, r[1]), prefactor / l1);
                    const c3 = cross(r[3], dedt1);
                    const c42 = cross(r42, dedt1);
                    const g0 = cross(r[2], dedt0);
                    const g1 = sub(cross(r31, dedt0), c3);
                    const c0 = cross(r[0], dedt0);
                    const g2: V3 = .{ c0[0] + c42[0], c0[1] + c42[1], c0[2] + c42[2] };
                    const g3 = cross(r[2], dedt1);
                    addTo(grad, x.i, g0);
                    addTo(grad, x.j, g1);
                    addTo(grad, x.k_atom, g2);
                    addTo(grad, x.l, g3);
                },
                .position => |p| {
                    const q = at(pos, p.i);
                    const dist = length(sub(q, p.origin));
                    if (dist <= p.max_displacement) continue;
                    const pre = p.k * (dist - p.max_displacement);
                    addTo(grad, p.i, scale(sub(q, p.origin), pre / @max(dist, 1.0e-8)));
                },
            }
        }
        for (self.fixed.items) |f| {
            grad[3 * f] = 0;
            grad[3 * f + 1] = 0;
            grad[3 * f + 2] = 0;
        }
    }
};

const testing = std.testing;

fn finiteDifference(set: *const Set, pos: []f64, grad: []f64) void {
    const h = 1e-6;
    for (0..pos.len) |i| {
        const x = pos[i];
        pos[i] = x + h;
        const up = set.energy(pos);
        pos[i] = x - h;
        const down = set.energy(pos);
        pos[i] = x;
        grad[i] = (up - down) / (2 * h);
    }
}

test "constraint gradients agree with finite differences" {
    const gpa = testing.allocator;
    var pos = [_]f64{ 0.1, 0.0, 0.2, 1.4, 0.3, -0.1, 2.1, 1.3, 0.5, 3.2, 1.0, 1.6, -0.5, 0.9, 0.3 };
    const ref = pos;
    var set: Set = .{};
    defer set.deinit(gpa);
    try set.addDistance(gpa, &ref, 0, 3, false, 3.5, 4.0, 50.0);
    try set.addAngle(gpa, &ref, 0, 1, 2, false, 90.0, 100.0, 3.0);
    try set.addTorsion(gpa, &ref, 0, 1, 2, 3, false, 100.0, 110.0, 0.5);
    try set.addPosition(gpa, &ref, 4, 0.0, 10.0);
    // Move away from the reference so every term is active.
    pos[3] += 0.4;
    pos[10] -= 0.3;
    pos[13] += 0.5;
    var grad: [15]f64 = @splat(0);
    var fd: [15]f64 = @splat(0);
    set.addGradient(&pos, &grad);
    finiteDifference(&set, &pos, &fd);
    try testing.expect(set.energy(&pos) > 0);
    for (grad, fd) |g, f| try testing.expectApproxEqAbs(f, g, 1e-4);
}

test "fixed atoms have no gradient and bad input is refused" {
    const gpa = testing.allocator;
    var pos = [_]f64{ 0, 0, 0, 1, 0, 0, 2, 0, 0 };
    var set: Set = .{};
    defer set.deinit(gpa);
    try set.addDistance(gpa, &pos, 0, 1, true, 1.0, 1.0, 10.0);
    try set.addFixed(gpa, 3, 1);
    pos[3] = 3.0;
    var grad: [9]f64 = @splat(0);
    set.addGradient(&pos, &grad);
    try testing.expectEqual(@as(f64, 0), grad[3]);
    try testing.expect(grad[0] != 0);
    try testing.expectError(error.BadAtom, set.addFixed(gpa, 3, 3));
    try testing.expectError(error.BadBounds, set.addDistance(gpa, &pos, 0, 1, false, 2.0, 1.0, 1.0));
    try testing.expectError(error.BadAtom, set.addPosition(gpa, &pos, 5, 0.0, 1.0));
    const nan = std.math.nan(f64);
    try testing.expectError(error.BadValue, set.addDistance(gpa, &pos, 0, 1, false, 1.0, nan, 1.0));
    try testing.expectError(error.BadValue, set.addDistance(gpa, &pos, 0, 1, false, nan, 2.0, 1.0));
    try testing.expectError(error.BadValue, set.addDistance(gpa, &pos, 0, 1, false, 1.0, 2.0, nan));
    try testing.expectError(error.RepeatedAtoms, set.addDistance(gpa, &pos, 1, 1, false, 1.0, 2.0, 1.0));
    try testing.expectError(error.RepeatedAtoms, set.addAngle(gpa, &pos, 0, 1, 0, false, 90.0, 100.0, 1.0));
    try testing.expectError(error.BadValue, set.addAngle(gpa, &pos, 0, 1, 2, false, nan, 100.0, 1.0));
    try testing.expectError(error.RepeatedAtoms, set.addTorsion(gpa, &pos, 2, 0, 1, 0, false, 0.0, 10.0, 1.0));
    try testing.expectError(error.BadValue, set.addPosition(gpa, &pos, 0, nan, 1.0));
    try testing.expectError(error.BadValue, set.addPosition(gpa, &pos, 0, -1.0, 1.0));
}

test "a torsion constraint over a straight angle has a finite gradient" {
    const gpa = testing.allocator;
    // Atoms 0, 1 and 2 on a line: the torsion 0-1-2-3 is undefined.
    var pos = [_]f64{ 0, 0, 0, 1.5, 0, 0, 3.0, 0, 0, 3.5, 1.4, 0 };
    var set: Set = .{};
    defer set.deinit(gpa);
    try set.addTorsion(gpa, &pos, 0, 1, 2, 3, false, -10.0, 10.0, 5.0);
    try set.addTorsion(gpa, &pos, 0, 1, 2, 3, false, 40.0, 50.0, 5.0);
    var grad: [12]f64 = @splat(0);
    set.addGradient(&pos, &grad);
    for (grad) |g| try testing.expect(std.math.isFinite(g));
    try testing.expect(std.math.isFinite(set.energy(&pos)));
    // The second and third atom in one place.
    pos[3] = 3.0;
    grad = @splat(0);
    set.addGradient(&pos, &grad);
    for (grad) |g| try testing.expect(std.math.isFinite(g));
}

test "a torsion range may wrap around 180 degrees" {
    try testing.expectApproxEqAbs(@as(f64, 0), torsionTerm(-175.0, 170.0, -170.0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 5), torsionTerm(-165.0, 170.0, -170.0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -10), torsionTerm(160.0, 170.0, -170.0), 1e-12);
}
