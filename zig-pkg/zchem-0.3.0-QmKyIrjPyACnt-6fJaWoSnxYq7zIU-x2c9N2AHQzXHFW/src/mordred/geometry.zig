//! mordred's 3D descriptors (`require_3D`), the families
//! `Calculator(descriptors, ignore_3D=False)` adds: CPSA (the charged
//! partial surface areas; its two charge ratios are 2D and live in
//! `simple.zig`), GeometricalIndex, GravitationalIndex, MoRSE,
//! MomentOfInertia and PBF.
//!
//! Every family reads `Context.geometry`; without it (no 3D coordinates)
//! each value is missing with mordred's `Missing3DCoordinate`. Atom masses
//! are RDKit's `GetMass` (`descriptors.atomMass`), the MoRSE weights
//! mordred's property tables, the radii of the surface areas mordred's van
//! der Waals radii plus a solvent radius of 1.4.

const std = @import("std");
const libm = @import("../libm.zig");
const ctx_mod = @import("context.zig");
const props = @import("properties.zig");
const simple = @import("simple.zig");
const surface_area = @import("surface_area.zig");
const descriptors = @import("../descriptors.zig");
const descriptors3d = @import("../descriptors3d.zig");
const gasteiger = @import("../gasteiger.zig");
const small_eigen = @import("../small_eigen.zig");

const Context = ctx_mod.Context;
const Geometry = ctx_mod.Geometry;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Coord = ctx_mod.Coord;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

/// The geometry, or every value missing for want of coordinates.
fn geometryOrMissing(ctx: *Context, out: []Value) ?*Geometry {
    if (ctx.geometry) |g| return g;
    @memset(out, .{ .missing = .missing_3d_coordinate });
    return null;
}

fn masses(ctx: *Context, explicit_h: bool) Error![]f64 {
    const m = ctx.geometry.?.mol(explicit_h);
    const w = try ctx.allocator.alloc(f64, m.numAtoms());
    for (w, m.atoms.items) |*x, a| x.* = descriptors.atomMass(a);
    return w;
}

// ---------------------------------------------------------------------------
// CPSA

const versioned = [_][]const u8{ "PNSA", "PPSA", "DPSA", "FNSA", "FPSA", "WNSA", "WPSA" };

pub const cpsa: Family = .{
    .name = "CPSA",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for (versioned) |p| names = names ++ ctx_mod.numbered(p, 1, 5, "");
        break :blk names ++ &[_][]const u8{ "RNCG", "RPCG", "RNCS", "RPCS", "TASA", "TPSA", "RASA", "RPSA" };
    },
    .compute = cpsaCompute,
};

/// `AtomicSurfaceArea()`: solvent radius 1.4, mesh level 5.
const solvent_radius = 1.4;
pub const mesh_level = 5;

fn cpsaCompute(ctx: *Context, out: []Value) Error!void {
    // RNCG and RPCG need no coordinates.
    try simple.cpsa.compute(ctx, out[35..37]);
    const geom = ctx.geometry orelse {
        @memset(out[0..35], .{ .missing = .missing_3d_coordinate });
        @memset(out[37..], .{ .missing = .missing_3d_coordinate });
        return;
    };
    const allocator = ctx.allocator;
    const m = geom.mol(true);
    const n = m.numAtoms();
    const coords = geom.positions(true);

    const radii = try allocator.alloc(f64, n);
    for (radii, m.atoms.items) |*r, a| r.* = props.vdw_radii.get(a.atomic_num) + solvent_radius;
    const sa = try allocator.alloc(f64, n);
    try surface_area.atomicAreas(allocator, ctx.shared.mesh, radii, coords, sa);

    // mordred's AtomicCharge: Gasteiger charges of this molecule; NaN
    // fails the atomic property.
    const q = try gasteiger.charges(allocator, m);
    for (q) |c| if (std.math.isNan(c)) {
        @memset(out[0..35], .{ .missing = .missing_property });
        @memset(out[37..], .{ .missing = .missing_property });
        return;
    };

    const total = sum(sa);
    // PNSA (k = 0) and PPSA (k = 1), versions 1 to 5.
    var psa: [2][5]?f64 = undefined;
    for (0..2) |k| {
        const negative = k == 0;
        var q_sum: f64 = 0;
        var count: usize = 0;
        for (q) |c| if (selected(c, negative)) {
            q_sum += c;
            count += 1;
        };
        for (0..5) |v| {
            var s: f64 = 0;
            for (q, sa) |c, a| {
                if (!selected(c, negative)) continue;
                s += switch (v) {
                    0 => a,
                    1 => q_sum * a,
                    2 => c * a,
                    3 => q_sum / fl(n) * a,
                    else => q_sum / fl(count) * a,
                };
            }
            psa[k][v] = if (v == 4 and count == 0) null else s;
        }
    }
    for (0..5) |v| {
        const pn = psa[0][v];
        const pp = psa[1][v];
        out[v] = opt(pn);
        out[5 + v] = opt(pp);
        out[10 + v] = if (pn != null and pp != null) Value.float(pp.? - pn.?) else .{ .missing = .division_by_zero };
        out[15 + v] = if (pn) |x| Value.float(x / total) else .{ .missing = .division_by_zero };
        out[20 + v] = if (pp) |x| Value.float(x / total) else .{ .missing = .division_by_zero };
        out[25 + v] = if (pn) |x| Value.float(x * total / 1000.0) else .{ .missing = .division_by_zero };
        out[30 + v] = if (pp) |x| Value.float(x * total / 1000.0) else .{ .missing = .division_by_zero };
    }

    // RNCS, RPCS: area of the most charged atom of the sign over the
    // relative charge.
    for (0..2) |k| {
        const negative = k == 0;
        var q_sum: f64 = 0;
        var q_max: f64 = 0;
        var sa_max: f64 = 0;
        var found = false;
        for (q, sa) |c, a| {
            if (!selected(c, negative)) continue;
            q_sum += c;
            if (!found or @abs(c) > @abs(q_max)) {
                q_max = c;
                sa_max = a;
            }
            found = true;
        }
        out[37 + k] = if (!found) Value.of(0) else Value.float(sa_max / (q_max / q_sum));
    }

    // TASA, TPSA, RASA, RPSA: |q| < 0.2 hydrophobic, the rest polar.
    var tasa: f64 = 0;
    var tpsa: f64 = 0;
    for (q, sa) |c, a| {
        if (@abs(c) < 0.2) tasa += a else tpsa += a;
    }
    out[39] = Value.float(tasa);
    out[40] = Value.float(tpsa);
    out[41] = Value.float(tasa / total);
    out[42] = Value.float(tpsa / total);
}

fn selected(c: f64, negative: bool) bool {
    return if (negative) c < 0.0 else c > 0.0;
}

fn opt(x: ?f64) Value {
    return if (x) |v| Value.float(v) else .{ .missing = .division_by_zero };
}

fn sum(xs: []const f64) f64 {
    var s: f64 = 0;
    for (xs) |x| s += x;
    return s;
}

// ---------------------------------------------------------------------------
// GeometricalIndex

pub const geometrical_index: Family = .{
    .name = "GeometricalIndex",
    .names = &.{ "GeomDiameter", "GeomRadius", "GeomShapeIndex", "GeomPetitjeanIndex" },
    .compute = geometricalIndex,
};

fn geometricalIndex(ctx: *Context, out: []Value) Error!void {
    const geom = geometryOrMissing(ctx, out) orelse return;
    const d = try geom.distances(ctx.allocator, true);
    const n = geom.positions(true).len;
    // Eccentricity: column maxima (the matrix is symmetric).
    var diameter: f64 = 0;
    var radius: f64 = std.math.inf(f64);
    for (0..n) |i| {
        var e: f64 = 0;
        for (0..n) |j| e = @max(e, d[j * n + i]);
        diameter = @max(diameter, e);
        radius = @min(radius, e);
    }
    out[0] = Value.of(diameter);
    out[1] = Value.of(radius);
    out[2] = if (radius == 0) .{ .missing = .division_by_zero } else Value.float((diameter - radius) / radius);
    out[3] = if (diameter == 0) .{ .missing = .division_by_zero } else Value.float((diameter - radius) / diameter);
}

// ---------------------------------------------------------------------------
// GravitationalIndex

pub const gravitational_index: Family = .{
    .name = "GravitationalIndex",
    .names = &.{ "GRAV", "GRAVH", "GRAVp", "GRAVHp" },
    .compute = gravitationalIndex,
};

fn gravitationalIndex(ctx: *Context, out: []Value) Error!void {
    const geom = geometryOrMissing(ctx, out) orelse return;
    // GRAV, GRAVH, GRAVp, GRAVHp: heavy atoms or all, pairs or bonds.
    for ([_]bool{ false, true, false, true }, [_]bool{ false, false, true, true }, out) |explicit_h, pair, *o| {
        const m = geom.mol(explicit_h);
        const n: usize = m.numAtoms();
        const d = try geom.distances(ctx.allocator, explicit_h);
        const w = try masses(ctx, explicit_h);
        // mordred divides the whole matrix, so two atoms at the same place
        // fail the pair version too.
        var zero = false;
        for (0..n) |i| {
            for (0..n) |j| {
                if (i != j and d[i * n + j] == 0) zero = true;
            }
        }
        var s: f64 = 0;
        if (pair) {
            for (m.bonds.items) |b| {
                const r = d[b.begin * n + b.end];
                s += 2 * (w[b.begin] * w[b.end] / (r * r));
            }
        } else {
            for (0..n) |i| {
                for (0..n) |j| {
                    if (i == j) continue;
                    const r = d[i * n + j];
                    s += w[i] * w[j] / (r * r);
                }
            }
        }
        o.* = if (zero) .{ .missing = .division_by_zero } else Value.float(0.5 * s);
    }
}

// ---------------------------------------------------------------------------
// MoRSE

const morse_props = [_]?props.Prop{ null, .m, .v, .se, .p };

pub const morse: Family = .{
    .name = "MoRSE",
    .names = blk: {
        @setEvalBranchQuota(1_000_000);
        var names: []const []const u8 = &.{};
        for (morse_props) |p| {
            const suffix = if (p) |x| @tagName(x) else "";
            for (1..33) |k| names = names ++ [1][]const u8{std.fmt.comptimePrint("Mor{d:0>2}{s}", .{ k, suffix })};
        }
        break :blk names;
    },
    .compute = morseCompute,
};

fn morseCompute(ctx: *Context, out: []Value) Error!void {
    const geom = geometryOrMissing(ctx, out) orelse return;
    const allocator = ctx.allocator;
    const m = geom.mol(true);
    const n: usize = m.numAtoms();
    if (n <= 1) {
        @memset(out, .{ .missing = .undefined });
        return;
    }
    const d = try geom.distances(allocator, true);
    var coincident = false;
    for (0..n) |i| {
        for (0..n) |j| {
            if (i != j and d[i * n + j] == 0) coincident = true;
        }
    }
    // sin(s r) / (s r) for s = 0 .. 31, the diagonal 0.
    const sinc = try allocator.alloc(f64, n * n);
    const a = try allocator.alloc(f64, n);
    const row = try allocator.alloc(f64, n);
    for (0..32) |k| {
        for (0..n) |i| {
            for (0..n) |j| {
                sinc[i * n + j] = if (i == j) 0 else if (k == 0) 1 else blk: {
                    const sr = fl(k) * d[i * n + j];
                    break :blk libm.sin(sr) / sr;
                };
            }
        }
        for (morse_props, 0..) |p, pi| {
            const slot = &out[pi * 32 + k];
            if (k > 0 and coincident) {
                slot.* = .{ .missing = .division_by_zero };
                continue;
            }
            if (p) |prop| {
                const c = prop.elemental(6);
                var bad = false;
                for (a, m.atoms.items) |*x, atom| {
                    const v = prop.elemental(atom.atomic_num);
                    if (std.math.isNan(v)) bad = true;
                    x.* = v / c;
                }
                if (bad) {
                    slot.* = .{ .missing = .missing_property };
                    continue;
                }
            } else @memset(a, 1);
            // 0.5 * A n A^T, A as a row vector.
            @memset(row, 0);
            for (0..n) |i| {
                for (0..n) |j| row[j] += a[i] * sinc[i * n + j];
            }
            var s: f64 = 0;
            for (row, a) |r, x| s += r * x;
            slot.* = Value.float(0.5 * s);
        }
    }
}

// ---------------------------------------------------------------------------
// MomentOfInertia

pub const moment_of_inertia: Family = .{
    .name = "MomentOfInertia",
    .names = &.{ "MOMI-X", "MOMI-Y", "MOMI-Z" },
    .compute = momentOfInertia,
};

fn momentOfInertia(ctx: *Context, out: []Value) Error!void {
    const geom = geometryOrMissing(ctx, out) orelse return;
    const w = try masses(ctx, true);
    const coords = geom.positions(true);
    var center: [3]f64 = .{ 0, 0, 0 };
    var w_sum: f64 = 0;
    for (w, coords) |x, p| {
        w_sum += x;
        for (0..3) |k| center[k] += x * p[k];
    }
    for (&center) |*c| c.* /= w_sum;
    var t: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (w, coords) |x, p0| {
        const p = [3]f64{ p0[0] - center[0], p0[1] - center[1], p0[2] - center[2] };
        const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        for (0..3) |a| {
            for (0..3) |b| {
                t[a][b] += if (a == b) x * (r2 - p[a] * p[a]) else -x * (p[a] * p[b]);
            }
        }
    }
    const values = small_eigen.symmetric(3, t).values;
    // Descending: X is the largest moment.
    out[0] = Value.float(values[2]);
    out[1] = Value.float(values[1]);
    out[2] = Value.float(values[0]);
}

// ---------------------------------------------------------------------------
// PBF

pub const pbf: Family = .{ .name = "PBF", .names = &.{"PBF"}, .compute = pbfCompute };

fn pbfCompute(ctx: *Context, out: []Value) Error!void {
    const geom = geometryOrMissing(ctx, out) orelse return;
    out[0] = Value.float(descriptors3d.pbf(geom.mol(true), geom.positions(true)));
}
