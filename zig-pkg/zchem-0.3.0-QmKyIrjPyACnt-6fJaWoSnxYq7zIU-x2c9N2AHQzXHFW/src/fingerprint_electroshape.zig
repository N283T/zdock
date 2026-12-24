//! ElectroShape, the four-dimensional extension of USR with partial charge
//! (Armstrong et al., J. Comput. Aided Mol. Des. 24, 789, 2010).
//!
//! Every atom is a point (x, y, z, 25 q), the charge scaled by 25 to
//! angstroms. Five reference points are taken: the centroid c1, the point
//! farthest from c1 (c2), the point farthest from c2 (c3), and c4 and c5,
//! which lie at the spatial position `c1 + c` with the largest and the
//! smallest scaled charge as fourth coordinate, where `c` is the vector
//! perpendicular to c2 - c1 and c3 - c1 and of length
//! `|c2 - c1| / (2 |a x b|)` times their cross product (a and b the
//! spatial parts). Each of the five distance distributions is summarized
//! by its mean, its standard deviation (of the population) and the cube
//! root of its third central moment: 15 numbers, compared like USR with
//! `1 / (1 + sum |a - b| / 15)`.
//!
//! The reference is `oddt.shape.electroshape` (ODDT, BSD-3-Clause), whose
//! results this reproduces for the same points. Like it, every atom of the
//! molecule takes part, hydrogens included when they are atoms, and the
//! charge of a hydrogen is taken as zero (`hydrogen_charges` keeps it).
//! A molecule whose three reference points are collinear gives NaN. The
//! five-dimensional variant with lipophilicity is not implemented.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;

pub const Error = error{ NoCoordinates, BadCharges, TooFewAtoms } || Allocator.Error;

pub const Options = struct {
    /// Scale from electron charges to angstroms.
    charge_scale: f64 = 25,
    /// Use the charge given for hydrogen atoms (ODDT sets it to zero).
    hydrogen_charges: bool = false,
};

/// Number of values.
pub const length = 15;

const Point = [4]f64;

fn sub(a: Point, b: Point) Point {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3] };
}

fn norm(v: Point) f64 {
    return @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
}

/// The descriptor of the molecule's coordinates with one partial charge per
/// atom.
pub fn electroshape(allocator: Allocator, mol: *const Mol, charges: []const f64, options: Options) Error![length]f64 {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    if (charges.len != n) return error.BadCharges;
    if (n == 0) return error.TooFewAtoms;
    const points = try allocator.alloc(Point, n);
    defer allocator.free(points);
    var max_q: f64 = -std.math.inf(f64);
    var min_q: f64 = std.math.inf(f64);
    for (points, coords, charges, mol.atoms.items) |*p, c, q_raw, atom| {
        var q = if (std.math.isFinite(q_raw)) q_raw else 0;
        if (atom.atomic_num == 1 and !options.hydrogen_charges) q = 0;
        max_q = @max(max_q, q);
        min_q = @min(min_q, q);
        p.* = .{ c[0], c[1], c[2], q * options.charge_scale };
    }

    var c1: Point = .{ 0, 0, 0, 0 };
    for (points) |p| for (0..4) |k| {
        c1[k] += p[k];
    };
    for (&c1) |*x| x.* /= @floatFromInt(n);

    const d1 = try allocator.alloc(f64, n);
    defer allocator.free(d1);
    for (d1, points) |*d, p| d.* = norm(sub(p, c1));
    const c2 = points[argMax(d1)];
    const d2 = try allocator.alloc(f64, n);
    defer allocator.free(d2);
    for (d2, points) |*d, p| d.* = norm(sub(p, c2));
    const c3 = points[argMax(d2)];

    const a = sub(c2, c1);
    const b = sub(c3, c1);
    const cr: [3]f64 = .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
    const cr_norm = @sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    const factor = norm(a) / (2 * cr_norm);
    const c4: Point = .{ c1[0] + factor * cr[0], c1[1] + factor * cr[1], c1[2] + factor * cr[2], max_q * options.charge_scale };
    var c5 = c4;
    c5[3] = min_q * options.charge_scale;

    var out: [length]f64 = undefined;
    const d3 = try allocator.alloc(f64, n);
    defer allocator.free(d3);
    const d4 = try allocator.alloc(f64, n);
    defer allocator.free(d4);
    const d5 = try allocator.alloc(f64, n);
    defer allocator.free(d5);
    for (d3, d4, d5, points) |*x3, *x4, *x5, p| {
        x3.* = norm(sub(p, c3));
        x4.* = norm(sub(p, c4));
        x5.* = norm(sub(p, c5));
    }
    const sets = [5][]const f64{ d1, d2, d3, d4, d5 };
    for (sets, 0..) |d, i| {
        const m = mean(d);
        var sq: f64 = 0;
        var cube: f64 = 0;
        for (d) |x| {
            const e = x - m;
            sq += e * e;
            cube += e * e * e / @as(f64, @floatFromInt(d.len));
        }
        out[3 * i] = m;
        out[3 * i + 1] = @sqrt(sq / @as(f64, @floatFromInt(d.len)));
        out[3 * i + 2] = std.math.cbrt(cube);
    }
    return out;
}

fn mean(values: []const f64) f64 {
    var sum: f64 = 0;
    for (values) |v| sum += v;
    return sum / @as(f64, @floatFromInt(values.len));
}

/// The first index of the largest value.
fn argMax(values: []const f64) usize {
    var best: usize = 0;
    for (values, 0..) |v, i| {
        if (v > values[best]) best = i;
    }
    return best;
}

/// The similarity of two descriptors, `1 / (1 + mean |a - b|)`.
pub fn score(a: [length]f64, b: [length]f64) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @abs(x - y);
    return 1.0 / (1.0 + sum / length);
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "a molecule without coordinates" {
    var m = try @import("root.zig").parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.NoCoordinates, electroshape(testing.allocator, &m, &.{ 0, 0, 0 }, .{}));
}

// `oddt.shape.electroshape` (ODDT 0.7) on the first and third conformers of
// `testdata/conformers_3d.sdf` (hydrogens kept) with RDKit's Gasteiger
// charges (12 iterations), float32 as ODDT stores them.
test "agrees with ODDT" {
    const expected = [_][length]f64{
        .{ 4.278397, 2.897970, 3.087804, 11.145859, 4.744211, -4.221468, 9.592046, 4.731443, 3.537077, 11.280274, 3.942269, 4.121172, 12.582073, 3.640067, 1.764328 },
        .{ 4.147902, 2.870682, 3.389036, 12.364237, 3.880367, -4.929999, 6.510395, 3.942180, 4.444823, 8.869143, 3.172735, 4.079732, 13.426020, 2.821857, -3.092518 },
    };
    var input = std.Io.Reader.fixed(@embedFile("testdata/conformers_3d.sdf"));
    var reader = @import("sdf.zig").Reader.init(testing.allocator, &input, .{ .remove_hs = false });
    defer reader.deinit();
    var n: usize = 0;
    while (try reader.next()) |rec| : (n += 1) {
        var record = rec;
        defer record.deinit();
        if (n == 1) continue;
        const charges = try @import("gasteiger.zig").charges(testing.allocator, &record.mol);
        defer testing.allocator.free(charges);
        const got = try electroshape(testing.allocator, &record.mol, charges, .{});
        for (expected[n / 2], got) |want, x| try testing.expectApproxEqAbs(want, x, 1e-4);
    }
}

test "score of identical descriptors" {
    var d: [length]f64 = undefined;
    for (&d, 0..) |*x, i| x.* = @floatFromInt(i);
    try testing.expectEqual(@as(f64, 1), score(d, d));
}
