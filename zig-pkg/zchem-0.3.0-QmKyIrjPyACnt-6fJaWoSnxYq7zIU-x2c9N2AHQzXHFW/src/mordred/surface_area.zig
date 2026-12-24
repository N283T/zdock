//! Solvent accessible surface area, a port of mordred's `surface_area`
//! subpackage (`_mesh.py`, `_sasa.py`): each atom is a sphere of its van der
//! Waals radius plus the solvent radius, sampled by the vertices of a
//! subdivided icosahedron; the atom's area is its sphere's area times the
//! fraction of points that lie inside no other atom's sphere.
//!
//! The arithmetic follows numpy's operation by operation (the same
//! vertices, bit for bit, and the same tests), since a single point more or
//! less changes an atom's area by 1/5112 of its sphere.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Coord = @import("../mol.zig").Coord;

/// mordred's `SphereMesh(level).vertices`: the twelve vertices of the
/// icosahedron, then for each of `level - 1` subdivisions the midpoints of
/// the three edges of every face (A+B for all faces, then B+C, then A+C),
/// projected on the unit sphere. Shared edges give repeated points; they
/// stay, as in mordred.
pub fn sphereMesh(allocator: Allocator, level: u32) Allocator.Error![]Coord {
    const t = (1.0 + @sqrt(5.0)) / 2.0;
    var vertices: std.ArrayList(Coord) = .empty;
    errdefer vertices.deinit(allocator);
    try vertices.appendSlice(allocator, &[_]Coord{
        .{ -1, t, 0 }, .{ 1, t, 0 }, .{ -1, -t, 0 }, .{ 1, -t, 0 },
        .{ 0, -1, t }, .{ 0, 1, t }, .{ 0, -1, -t }, .{ 0, 1, -t },
        .{ t, 0, -1 }, .{ t, 0, 1 }, .{ -t, 0, -1 }, .{ -t, 0, 1 },
    });
    var faces: std.ArrayList([3]u32) = .empty;
    defer faces.deinit(allocator);
    try faces.appendSlice(allocator, &[_][3]u32{
        .{ 0, 11, 5 }, .{ 0, 5, 1 },  .{ 0, 1, 7 },   .{ 0, 7, 10 }, .{ 0, 10, 11 },
        .{ 1, 5, 9 },  .{ 5, 11, 4 }, .{ 11, 10, 2 }, .{ 10, 7, 6 }, .{ 7, 1, 8 },
        .{ 3, 9, 4 },  .{ 3, 4, 2 },  .{ 3, 2, 6 },   .{ 3, 6, 8 },  .{ 3, 8, 9 },
        .{ 4, 9, 5 },  .{ 2, 4, 11 }, .{ 6, 2, 10 },  .{ 8, 6, 7 },  .{ 9, 8, 1 },
    });
    normalize(vertices.items);

    var next: std.ArrayList([3]u32) = .empty;
    defer next.deinit(allocator);
    var l: u32 = 1;
    while (l < level) : (l += 1) {
        const nv: u32 = @intCast(vertices.items.len);
        const nf: u32 = @intCast(faces.items.len);
        try vertices.ensureUnusedCapacity(allocator, 3 * nf);
        // np.r_[vertices, Av + Bv, Bv + Cv, Av + Cv]
        for ([3][2]u8{ .{ 0, 1 }, .{ 1, 2 }, .{ 0, 2 } }) |e| {
            for (faces.items) |f| {
                const p = vertices.items[f[e[0]]];
                const q = vertices.items[f[e[1]]];
                vertices.appendAssumeCapacity(.{ p[0] + q[0], p[1] + q[1], p[2] + q[2] });
            }
        }
        normalize(vertices.items[nv..]);
        // Faces (A, AB, AC), (B, AB, BC), (C, AC, BC), (AB, AC, BC), each
        // block over all faces in order.
        next.clearRetainingCapacity();
        try next.ensureTotalCapacity(allocator, 4 * nf);
        for (0..4) |block| {
            for (faces.items, 0..) |f, k| {
                const ab = nv + @as(u32, @intCast(k));
                const bc = ab + nf;
                const ac = ab + 2 * nf;
                next.appendAssumeCapacity(switch (block) {
                    0 => .{ f[0], ab, ac },
                    1 => .{ f[1], ab, bc },
                    2 => .{ f[2], ac, bc },
                    else => .{ ab, ac, bc },
                });
            }
        }
        std.mem.swap(std.ArrayList([3]u32), &faces, &next);
    }
    return vertices.toOwnedSlice(allocator);
}

fn normalize(vs: []Coord) void {
    for (vs) |*v| {
        const norm = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (v) |*x| x.* /= norm;
    }
}

/// `SurfaceArea(radii, coords, level).surface_area()`: the accessible area
/// of every atom, `radii` already including the solvent radius.
pub fn atomicAreas(allocator: Allocator, mesh: []const Coord, radii: []const f64, coords: []const Coord, out: []f64) Allocator.Error!void {
    const n = radii.len;
    std.debug.assert(coords.len == n and out.len == n);
    const neighbors = try allocator.alloc(u32, n);
    defer allocator.free(neighbors);
    const n_points: f64 = @floatFromInt(mesh.len);
    for (0..n) |i| {
        const r = radii[i];
        const sa = 4.0 * std.math.pi * (r * r);
        // Atoms whose spheres touch this one (`d <= r_i + r_j`); the order
        // does not change which points survive.
        var count: usize = 0;
        for (0..n) |j| {
            if (j == i) continue;
            if (distance(coords[i], coords[j]) <= r + radii[j]) {
                neighbors[count] = @intCast(j);
                count += 1;
            }
        }
        if (count == 0) {
            out[i] = sa;
            continue;
        }
        const c = coords[i];
        var kept: usize = 0;
        for (mesh) |v| {
            const p = Coord{ v[0] * r + c[0], v[1] * r + c[1], v[2] * r + c[2] };
            const outside = for (neighbors[0..count]) |j| {
                const q = coords[j];
                const dx = p[0] - q[0];
                const dy = p[1] - q[1];
                const dz = p[2] - q[2];
                if (!(dx * dx + dy * dy + dz * dz > radii[j] * radii[j])) break false;
            } else true;
            kept += @intFromBool(outside);
        }
        out[i] = sa * @as(f64, @floatFromInt(kept)) / n_points;
    }
}

fn distance(a: Coord, b: Coord) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

test "sphere mesh sizes" {
    const gpa = std.testing.allocator;
    const m = try sphereMesh(gpa, 5);
    defer gpa.free(m);
    try std.testing.expectEqual(@as(usize, 5112), m.len);
    for (m) |v| try std.testing.expectApproxEqAbs(@as(f64, 1), @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1e-15);
}

test "two overlapping spheres" {
    const gpa = std.testing.allocator;
    const m = try sphereMesh(gpa, 5);
    defer gpa.free(m);
    var out: [2]f64 = undefined;
    try atomicAreas(gpa, m, &.{ 2, 2 }, &.{ .{ 0, 0, 0 }, .{ 10, 0, 0 } }, &out);
    try std.testing.expectEqual(4.0 * std.math.pi * 4.0, out[0]);
    try atomicAreas(gpa, m, &.{ 2, 2 }, &.{ .{ 0, 0, 0 }, .{ 2, 0, 0 } }, &out);
    // A cap of height 1 of each sphere is buried: 2 pi r h = 4 pi.
    const exact = 16.0 * std.math.pi - 4.0 * std.math.pi;
    try std.testing.expectApproxEqRel(exact, out[0], 0.01);
    try std.testing.expectEqual(out[0], out[1]);
}
