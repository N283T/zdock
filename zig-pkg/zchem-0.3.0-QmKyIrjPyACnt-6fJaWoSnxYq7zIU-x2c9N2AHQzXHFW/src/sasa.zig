//! Solvent accessible surface area by the Shrake-Rupley method, the
//! equivalent of RDKit's `rdFreeSASA.CalcSASA` (which hands the work to the
//! FreeSASA library) for molecules without PDB residue information: each
//! atom is a sphere of its radius plus the probe radius, covered by
//! `n_points` test points (a golden-spiral lattice on the unit sphere); the
//! atom's area is its sphere's area times the fraction of points that lie
//! inside no other atom's sphere.
//!
//! Radii are RDKit's periodic-table van der Waals radii (`ptable.GetRvdw`),
//! the radii a script passes to `CalcSASA` for a small molecule, since
//! `classifyAtoms` only knows protein atoms. Lee-Richards (RDKit's default
//! algorithm) is not ported. RDKit has no polar/apolar class for such
//! molecules; `isPolar` is zchem's: nitrogen and oxygen (and sulfur and
//! phosphorus on request), with the hydrogens attached to them, the
//! definition of Ertl's polar surface that `dclv` also uses.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;

/// FreeSASA's default probe radius and number of Shrake-Rupley points.
pub const default_probe_radius: f64 = 1.4;
pub const default_points: u32 = 100;

pub const Options = struct {
    probe_radius: f64 = default_probe_radius,
    n_points: u32 = default_points,
};

pub const Error = error{ NoCoordinates, InvalidOptions } || Allocator.Error;

/// RDKit's van der Waals radius of an element (`PeriodicTable::getRvdw`).
/// The table stores single precision; the shortest decimal that
/// round-trips is RDKit's double.
pub fn vdwRadius(atomic_num: u8) f64 {
    if (atomic_num > element.max_atomic_num) return 0;
    const f = element.get(atomic_num).rvdw;
    var buf: [32]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{f}) catch return f;
    return std.fmt.parseFloat(f64, text) catch f;
}

/// `ptable.GetRvdw` of every atom. The caller frees the result.
pub fn vdwRadii(allocator: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const radii = try allocator.alloc(f64, mol.atoms.items.len);
    for (mol.atoms.items, 0..) |a, i| radii[i] = vdwRadius(a.atomic_num);
    return radii;
}

/// Polar atoms in the sense of Ertl's polar surface: N and O, optionally S
/// and P, and (with `include_hs`) hydrogens attached to a polar heavy atom.
pub fn isPolar(mol: *const Mol, idx: u32, include_s_p: bool, include_hs: bool) bool {
    switch (mol.atoms.items[idx].atomic_num) {
        7, 8 => return true,
        15, 16 => return include_s_p,
        1 => {
            if (!include_hs) return false;
            for (mol.bondsOf(idx)) |b| {
                const o = mol.neighbor(idx, b);
                if (mol.atoms.items[o].atomic_num != 1 and isPolar(mol, o, include_s_p, false)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// FreeSASA's test points: a golden-spiral lattice on the unit sphere.
pub fn testPoints(allocator: Allocator, n: u32) Allocator.Error![]Coord {
    const pts = try allocator.alloc(Coord, n);
    const nf: f64 = @floatFromInt(n);
    const dz = 2.0 / nf;
    const dlong = std.math.pi * (3.0 - @sqrt(5.0));
    var long: f64 = 0;
    var z: f64 = 1.0 - dz / 2.0;
    for (pts) |*p| {
        const r = @sqrt(1.0 - z * z);
        p.* = .{ libm.cos(long) * r, libm.sin(long) * r, z };
        z -= dz;
        long += dlong;
    }
    return pts;
}

pub const Result = struct {
    allocator: Allocator,
    /// Total area.
    total: f64,
    /// Area of each atom.
    atoms: []f64,
    /// Area of the polar atoms (`isPolar`, S and P not polar, hydrogens
    /// attached to a polar atom polar) and of the others.
    polar: f64,
    apolar: f64,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.atoms);
    }
};

/// Shrake-Rupley accessible area of each atom. `radii` has one entry per
/// atom (use `vdwRadii`); atoms of radius 0 are left out (area 0, no
/// shielding).
pub fn compute(allocator: Allocator, mol: *const Mol, radii: []const f64, options: Options) Error!Result {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    if (radii.len != n or options.n_points == 0 or options.probe_radius < 0) return error.InvalidOptions;
    const points = try testPoints(allocator, options.n_points);
    defer allocator.free(points);
    const areas = try allocator.alloc(f64, n);
    errdefer allocator.free(areas);
    const rs = try allocator.alloc(f64, n);
    defer allocator.free(rs);
    for (radii, 0..) |r, i| rs[i] = if (r > 0) r + options.probe_radius else 0;
    const neighbors = try allocator.alloc(u32, n);
    defer allocator.free(neighbors);
    const np: f64 = @floatFromInt(options.n_points);

    for (0..n) |i| {
        areas[i] = 0;
        const ri = rs[i];
        if (ri == 0) continue;
        const ci = coords[i];
        var count: usize = 0;
        for (0..n) |j| {
            if (j == i or rs[j] == 0) continue;
            const dx = ci[0] - coords[j][0];
            const dy = ci[1] - coords[j][1];
            const dz = ci[2] - coords[j][2];
            const reach = ri + rs[j];
            if (dx * dx + dy * dy + dz * dz < reach * reach) {
                neighbors[count] = @intCast(j);
                count += 1;
            }
        }
        var accessible: u32 = 0;
        for (points) |p| {
            const x = ci[0] + ri * p[0];
            const y = ci[1] + ri * p[1];
            const z = ci[2] + ri * p[2];
            const buried = for (neighbors[0..count]) |j| {
                const dx = x - coords[j][0];
                const dy = y - coords[j][1];
                const dz = z - coords[j][2];
                if (dx * dx + dy * dy + dz * dz < rs[j] * rs[j]) break true;
            } else false;
            if (!buried) accessible += 1;
        }
        areas[i] = 4.0 * std.math.pi * ri * ri * @as(f64, @floatFromInt(accessible)) / np;
    }

    var total: f64 = 0;
    var polar: f64 = 0;
    for (areas, 0..) |a, i| {
        total += a;
        if (isPolar(mol, @intCast(i), false, true)) polar += a;
    }
    return .{ .allocator = allocator, .total = total, .atoms = areas, .polar = polar, .apolar = total - polar };
}

const testing = std.testing;

test "radii are RDKit's" {
    try testing.expectEqual(@as(f64, 1.2), vdwRadius(1));
    try testing.expectEqual(@as(f64, 1.7), vdwRadius(6));
    try testing.expectEqual(@as(f64, 0), vdwRadius(0));
}

test "an isolated sphere and two overlapping ones" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "[Ar].[Ar]", .{});
    defer m.deinit();
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 20, 0, 0 } }, true);
    const radii = [_]f64{ 2.0, 2.0 };
    var r = try compute(testing.allocator, &m, &radii, .{ .probe_radius = 0, .n_points = 1000 });
    defer r.deinit();
    try testing.expectEqual(4.0 * std.math.pi * 4.0, r.atoms[0]);
    // Touching spheres of radius 2 at distance 2: each loses a cap of
    // height 1, a quarter of its area.
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 2, 0, 0 } }, true);
    var r2 = try compute(testing.allocator, &m, &radii, .{ .probe_radius = 0, .n_points = 10000 });
    defer r2.deinit();
    try testing.expectApproxEqRel(0.75 * 4.0 * std.math.pi * 4.0, r2.atoms[0], 1e-3);
    try testing.expectEqual(r2.atoms[0] + r2.atoms[1], r2.total);
}

test "acetamide agrees with RDKit's FreeSASA" {
    var m = try @import("descriptors3d_vectors.zig").acetamide();
    defer m.deinit();
    const radii = try vdwRadii(testing.allocator, &m);
    defer testing.allocator.free(radii);
    var r = try compute(testing.allocator, &m, radii, .{});
    defer r.deinit();
    try testing.expectApproxEqRel(@as(f64, 215.67127814673535), r.total, 1e-9);
}
