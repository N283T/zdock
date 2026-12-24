//! Surface area and volume by the double cubic lattice method, after RDKit's
//! `DoubleCubicLatticeVolume` (`Code/GraphMol/Descriptors/DCLV.cpp`;
//! Eisenhaber et al., J. Comput. Chem. 1995, 16, 273): every atom is
//! covered by 320 standard dots on a sphere of its radius plus the probe
//! radius; the dots no neighbour covers give the atom's accessible area and,
//! through the Gauss-Ostrogradskii theorem, its share of the volume.
//!
//! RDKit finds the neighbours of an atom in a 16 x 16 x 16 voxel grid; the
//! grid only narrows the search, so zchem tests every pair (an atom is a
//! neighbour when the distance is below the sum of both radii and twice
//! the probe radius), which gives the same sets. Protein options of RDKit
//! (`isProtein`, `includeLigand`: exclusion of water and ligand residues by
//! PDB residue name) are not ported. Radii are RDKit's periodic table
//! (`sasa.vdwRadii`) unless given.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Mol = @import("mol.zig").Mol;
const Coord = @import("mol.zig").Coord;
const data = @import("descriptors3d_data.zig");
const sasa = @import("sasa.zig");

pub const num_dots = 320;
const standard_area: f64 = 12.3298;
const dot_area: f64 = 0.03853087;

pub const Error = error{ NoCoordinates, InvalidOptions } || Allocator.Error;

pub const Options = struct {
    probe_radius: f64 = 1.4,
};

pub const Result = struct {
    /// Solvent accessible surface area.
    surface_area: f64,
    /// Volume enclosed by the probe sphere surface.
    volume: f64,
    /// Van der Waals volume (probe radius 0).
    vdw_volume: f64,
    /// Surface area over the area of a sphere of the same volume.
    compactness: f64,
    /// Van der Waals volume over volume.
    packing_density: f64,
    /// Area of the polar atoms (`sasa.isPolar` with S, P and hydrogens).
    polar_surface_area: f64,
    /// Volume of the polar atoms.
    polar_volume: f64,
};

/// The DCLV state of one molecule: positions, radii and neighbour lists.
pub const Lattice = struct {
    allocator: Allocator,
    mol: *const Mol,
    positions: []const Coord,
    radii: []f64,
    owns_radii: bool,
    probe: f64,
    /// Neighbours of each atom, in one buffer.
    nbr_start: []u32,
    nbr: []u32,
    centre: Coord,

    /// `radii` is copied; null takes RDKit's periodic table.
    pub fn init(allocator: Allocator, mol: *const Mol, radii: ?[]const f64, options: Options) Error!Lattice {
        const positions = mol.coords orelse return error.NoCoordinates;
        const n = positions.len;
        if (options.probe_radius < 0 or (radii != null and radii.?.len != n)) return error.InvalidOptions;
        const rs = if (radii) |r| try allocator.dupe(f64, r) else try sasa.vdwRadii(allocator, mol);
        errdefer allocator.free(rs);
        var sum: Coord = .{ 0, 0, 0 };
        var used: f64 = 0;
        for (positions, 0..) |p, i| {
            if (rs[i] != 0) {
                used += 1;
                for (0..3) |a| sum[a] += p[a];
            }
        }
        const centre: Coord = .{ sum[0] / used, sum[1] / used, sum[2] / used };

        const start = try allocator.alloc(u32, n + 1);
        errdefer allocator.free(start);
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(allocator);
        for (0..n) |i| {
            start[i] = @intCast(list.items.len);
            if (rs[i] == 0) continue;
            const range = rs[i] + options.probe_radius + options.probe_radius;
            for (0..n) |j| {
                if (j == i or rs[j] == 0) continue;
                const dx = positions[i][0] - positions[j][0];
                const dy = positions[i][1] - positions[j][1];
                const dz = positions[i][2] - positions[j][2];
                const dist = range + rs[j];
                if (dx * dx + dy * dy + dz * dz < dist * dist) try list.append(allocator, @intCast(j));
            }
        }
        start[n] = @intCast(list.items.len);
        return .{
            .allocator = allocator,
            .mol = mol,
            .positions = positions,
            .radii = rs,
            .owns_radii = true,
            .probe = options.probe_radius,
            .nbr_start = start,
            .nbr = try list.toOwnedSlice(allocator),
            .centre = centre,
        };
    }

    pub fn deinit(self: *Lattice) void {
        self.allocator.free(self.radii);
        self.allocator.free(self.nbr_start);
        self.allocator.free(self.nbr);
    }

    fn neighbours(self: *const Lattice, i: usize) []const u32 {
        return self.nbr[self.nbr_start[i]..self.nbr_start[i + 1]];
    }

    fn covered(self: *const Lattice, p: Coord, solvent: f64, nbrs: []const u32) bool {
        for (nbrs) |j| {
            const q = self.positions[j];
            const dist = self.radii[j] + solvent;
            const dx = q[0] - p[0];
            const dy = q[1] - p[1];
            const dz = q[2] - p[2];
            if (dx * dx + dy * dy + dz * dz < dist * dist) return true;
        }
        return false;
    }

    /// `getAtomSurfaceArea`.
    pub fn atomSurfaceArea(self: *const Lattice, i: usize) f64 {
        const rad = self.radii[i];
        if (rad == 0) return 0;
        const pos = self.positions[i];
        const nbrs = self.neighbours(i);
        const factor = rad + self.probe;
        var area: f64 = 0;
        for (data.dclv_dots) |dot| {
            const p: Coord = .{
                pos[0] + @as(f64, dot[0]) * factor,
                pos[1] + @as(f64, dot[1]) * factor,
                pos[2] + @as(f64, dot[2]) * factor,
            };
            if (!self.covered(p, self.probe, nbrs)) area += dot_area;
        }
        return area * ((4.0 * std.math.pi) * (factor * factor)) / standard_area;
    }

    /// `getAtomVolume`: the atom's share of the volume inside the surface
    /// traced with a probe of `solvent` radius.
    pub fn atomVolume(self: *const Lattice, i: usize, solvent: f64) f64 {
        const rad = self.radii[i];
        if (rad == 0) return 0;
        const pos = self.positions[i];
        const nbrs = self.neighbours(i);
        const factor = rad + solvent;
        var sum: Coord = .{ 0, 0, 0 };
        var count: f64 = 0;
        for (data.dclv_dots) |dot| {
            const d: Coord = .{ dot[0], dot[1], dot[2] };
            const p: Coord = .{ pos[0] + d[0] * factor, pos[1] + d[1] * factor, pos[2] + d[2] * factor };
            if (!self.covered(p, solvent, nbrs)) {
                for (0..3) |a| sum[a] += d[a];
                count += 1;
            }
        }
        var v = (pos[0] - self.centre[0]) * sum[0] + (pos[1] - self.centre[1]) * sum[1] + (pos[2] - self.centre[2]) * sum[2];
        v = factor * factor * (v + factor * count);
        v *= ((4.0 / 3.0) * std.math.pi) / @as(f64, num_dots);
        return v;
    }

    pub fn surfaceArea(self: *const Lattice) f64 {
        var total: f64 = 0;
        for (0..self.radii.len) |i| {
            if (self.radii[i] != 0) total += self.atomSurfaceArea(i);
        }
        return total;
    }

    pub fn volume(self: *const Lattice) f64 {
        var total: f64 = 0;
        for (0..self.radii.len) |i| {
            if (self.radii[i] != 0) total += self.atomVolume(i, self.probe);
        }
        return total;
    }

    pub fn vdwVolume(self: *const Lattice) f64 {
        var total: f64 = 0;
        for (0..self.radii.len) |i| {
            if (self.radii[i] != 0) total += self.atomVolume(i, 0.0);
        }
        return total;
    }
};

/// All of RDKit's `DoubleCubicLatticeVolume` values for the molecule.
/// `radii` null takes the periodic-table radii.
pub fn compute(allocator: Allocator, mol: *const Mol, radii: ?[]const f64, options: Options) Error!Result {
    var lat = try Lattice.init(allocator, mol, radii, options);
    defer lat.deinit();
    const sa = lat.surfaceArea();
    const vol = lat.volume();
    const vdw = lat.vdwVolume();
    var psa: f64 = 0;
    var pv: f64 = 0;
    for (0..lat.radii.len) |i| {
        if (lat.radii[i] != 0 and sasa.isPolar(mol, @intCast(i), true, true)) {
            psa += lat.atomSurfaceArea(i);
            pv += lat.atomVolume(i, lat.probe);
        }
    }
    return .{
        .surface_area = sa,
        .volume = vol,
        .vdw_volume = vdw,
        .compactness = sa / std.math.cbrt(36.0 * std.math.pi * vol * vol),
        .packing_density = vdw / vol,
        .polar_surface_area = psa,
        .polar_volume = pv,
    };
}

const testing = std.testing;

test "a single atom: sphere area and volume" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "[Ar]", .{});
    defer m.deinit();
    try m.setCoords(&.{.{ 1, 2, 3 }}, true);
    const radii = [_]f64{2.0};
    const r = try compute(testing.allocator, &m, &radii, .{ .probe_radius = 1.4 });
    const big = 3.4;
    // The 320 dots represent the sphere to the accuracy of the dot area.
    try testing.expectApproxEqRel(4.0 * std.math.pi * big * big, r.surface_area, 1e-3);
    try testing.expectApproxEqRel(4.0 / 3.0 * std.math.pi * big * big * big, r.volume, 1e-3);
    try testing.expectApproxEqRel(4.0 / 3.0 * std.math.pi * 8.0, r.vdw_volume, 1e-3);
    try testing.expectApproxEqRel(@as(f64, 1.0), r.compactness, 1e-3);
}

test "two overlapping atoms bury part of the area" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "[Ar].[Ar]", .{});
    defer m.deinit();
    const radii = [_]f64{ 2.0, 2.0 };
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 30, 0, 0 } }, true);
    const apart = try compute(testing.allocator, &m, &radii, .{});
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 3, 0, 0 } }, true);
    const near = try compute(testing.allocator, &m, &radii, .{});
    try testing.expect(near.surface_area < apart.surface_area);
    try testing.expect(near.volume < apart.volume);
}

test "acetamide agrees with RDKit's DCLV" {
    var m = try @import("descriptors3d_vectors.zig").acetamide();
    defer m.deinit();
    const r = try compute(testing.allocator, &m, null, .{});
    try testing.expectApproxEqRel(@as(f64, 212.5614123469271), r.surface_area, 1e-9);
    try testing.expectApproxEqRel(@as(f64, 267.1819851898417), r.volume, 1e-9);
    try testing.expectApproxEqRel(@as(f64, 60.60890571995311), r.vdw_volume, 1e-9);
}
