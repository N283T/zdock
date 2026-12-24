//! Molecular shape on a 3D grid and shape comparison, after RDKit's
//! `GraphMol/ShapeHelpers` (`ShapeEncoder.cpp`, `ShapeUtils.cpp`) and the
//! grid of `Geometry/UniformGrid3D.cpp` and `GridUtils.cpp`
//! (`rdShapeHelpers.EncodeShape`, `ShapeTanimotoDist`, `ShapeTverskyIndex`,
//! `ShapeProtrudeDist`).
//!
//! A `Grid` is a box of regularly spaced points, each holding a small
//! integer occupancy (`bits` per point, 2 by default, so 0 to 3). Encoding a
//! molecule puts a sphere at every atom: points within `vdw_scale` times the
//! van der Waals radius carry the maximum value, and the value falls by one
//! step for each further layer of thickness `step_size` (at most `max_layers`
//! layers; with 2 bits the shell is three layers thick). Overlapping
//! spheres keep the larger value at each point.
//!
//! Comparing two conformers: the grid is sized to the union of their padded
//! boxes after both are put in the frame of the first one's principal axes
//! (`mol_transforms.computeCanonicalTransform` of conformer 1, applied to
//! both, so their relative placement is kept). Positions are used as they
//! are: nothing is optimized, so for an overlay both molecules must already
//! be aligned (`align.zig`), or `orientedTanimotoDist` can put each on its
//! own principal axes first. With the grid occupancies V1 and V2, the
//! L1 distance D = sum |V1 - V2| and the intersection I = (sum V1 + sum V2
//! - D) / 2:
//!
//! - `tanimotoDist` = D / (D + I);
//! - `tverskyIndex` = I / (alpha (sum V1 - I) + beta (sum V2 - I) + I);
//! - `protrudeDist` = (sum V1 - I) / sum V1, how much of molecule 1 sticks
//!   out of molecule 2; with `allow_reordering` the molecule of smaller
//!   total occupancy comes first.
//!
//! Hydrogens are left out of the encoding unless `ignore_hs` is off.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element_data = @import("element_data.zig");
const mol_transforms = @import("mol_transforms.zig");
const align_mod = @import("align.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;
const Transform = align_mod.Transform;

pub const Error = error{
    NoCoordinates,
    GridMismatch,
    BadGrid,
    /// More grid points than `max_grid_points`: a tiny spacing, or
    /// molecules far apart.
    GridTooLarge,
    /// A step size not above 0 or a van der Waals scale below 0 (or NaN).
    BadOptions,
    CenterOutside,
} || mol_transforms.Error || Allocator.Error;

/// Bits per grid value, RDKit's `DiscreteValueVect.DiscreteValueType`.
pub const ValueType = enum(u5) {
    one_bit = 1,
    two_bits = 2,
    four_bits = 4,
    eight_bits = 8,
    sixteen_bits = 16,
};

/// Padding RDKit adds around the conformers when it sizes a grid
/// (`computeConfBox`'s default).
pub const default_padding = 2.5;

/// The largest grid `Grid.init` makes (2^27 points, 256 MiB of values):
/// far more than a molecule needs at any sensible spacing (a box of
/// 100 Angstrom at 0.2 Angstrom has 1.25e8 points).
pub const max_grid_points: f64 = 134217728;

/// A box of grid points holding small integers (`UniformGrid3D`). Point
/// (x, y, z) is at index `z * nx * ny + y * nx + x` and at the position
/// `offset + spacing * (x, y, z)`.
pub const Grid = struct {
    allocator: Allocator,
    num: [3]u32,
    spacing: f64,
    offset: Coord,
    bits: ValueType,
    data: []u16,

    /// A grid of the given extent (`dims` in Angstrom, rounded to a whole
    /// number of points per axis). The offset is the position of point
    /// (0, 0, 0): the centre of the box when null.
    pub fn init(allocator: Allocator, dims: Coord, spacing: f64, bits: ValueType, offset: ?Coord) Error!Grid {
        if (!(dims[0] > 0 and dims[1] > 0 and dims[2] > 0 and spacing > 0)) return error.BadGrid;
        if (!std.math.isFinite(spacing)) return error.BadGrid;
        // The counts in floating point first: a tiny spacing or far-apart
        // (or huge) coordinates would overflow the integers.
        var counts: [3]f64 = undefined;
        var total_f: f64 = 1;
        for (0..3) |a| {
            counts[a] = @floor(dims[a] / spacing + 0.5);
            total_f *= counts[a];
        }
        if (!(total_f <= max_grid_points)) return error.GridTooLarge;
        var num: [3]u32 = undefined;
        for (0..3) |a| num[a] = @intFromFloat(counts[a]);
        const total = @as(usize, num[0]) * num[1] * num[2];
        const data = try allocator.alloc(u16, total);
        @memset(data, 0);
        return .{
            .allocator = allocator,
            .num = num,
            .spacing = spacing,
            .offset = offset orelse .{ -0.5 * dims[0], -0.5 * dims[1], -0.5 * dims[2] },
            .bits = bits,
            .data = data,
        };
    }

    pub fn deinit(self: *Grid) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }

    pub fn size(self: *const Grid) usize {
        return self.data.len;
    }

    pub fn maxVal(self: *const Grid) u32 {
        return (@as(u32, 1) << @backingInt(self.bits)) - 1;
    }

    /// Index of the grid point closest to `p`, null outside the grid.
    pub fn pointIndex(self: *const Grid, p: Coord) ?usize {
        var idx: [3]i64 = undefined;
        for (0..3) |a| {
            const t = (p[a] - self.offset[a]) / self.spacing;
            const f = @floor(t + 0.5);
            if (f < 0 or f >= @as(f64, @floatFromInt(self.num[a]))) return null;
            idx[a] = @intFromFloat(f);
        }
        return @intCast(idx[2] * @as(i64, self.num[0]) * self.num[1] + idx[1] * self.num[0] + idx[0]);
    }

    /// Value of the point closest to `p`, null outside the grid.
    pub fn valueAt(self: *const Grid, p: Coord) ?u32 {
        const i = self.pointIndex(p) orelse return null;
        return self.data[i];
    }

    /// Position of grid point `i`.
    pub fn pointLoc(self: *const Grid, i: usize) Coord {
        const nx: usize = self.num[0];
        const nxy = nx * self.num[1];
        return .{
            @as(f64, @floatFromInt(i % nx)) * self.spacing + self.offset[0],
            @as(f64, @floatFromInt((i % nxy) / nx)) * self.spacing + self.offset[1],
            @as(f64, @floatFromInt(i / nxy)) * self.spacing + self.offset[2],
        };
    }

    /// Sum of all values.
    pub fn totalVal(self: *const Grid) u64 {
        var sum: u64 = 0;
        for (self.data) |v| sum += v;
        return sum;
    }

    /// Whether two grids have the same shape, spacing and offset
    /// (`compareParams`).
    pub fn compatible(self: *const Grid, other: *const Grid) bool {
        if (!std.mem.eql(u32, &self.num, &other.num)) return false;
        if (@abs(self.spacing - other.spacing) > 1e-8) return false;
        var d2: f64 = 0;
        for (0..3) |a| {
            const d = self.offset[a] - other.offset[a];
            d2 += d * d;
        }
        return d2 <= 1e-8;
    }

    /// `setSphereOccupancy`: a sphere of base radius `radius` around
    /// `center`, surrounded by layers of thickness `step_size` whose value
    /// falls by `(maxVal + 1) / layers` each. A centre outside the grid is
    /// ignored, or an error when `ignore_out_of_bound` is off. `max_layers`
    /// of 0 or less, or more than the bits allow, uses the largest number
    /// the bits allow.
    pub fn setSphereOccupancy(self: *Grid, center: Coord, radius: f64, step_size: f64, max_layers: i32, ignore_out_of_bound: bool) Error!void {
        if (self.pointIndex(center) == null) {
            if (ignore_out_of_bound) return;
            return error.CenterOutside;
        }
        var g: Coord = undefined;
        for (0..3) |a| g[a] = (center[a] - self.offset[a]) / self.spacing;

        const max_val = self.maxVal();
        var n_layers: u32 = max_val;
        var val_step: u32 = 1;
        if (max_layers > 0 and @as(u32, @intCast(max_layers)) <= n_layers) {
            n_layers = @intCast(max_layers);
            val_step = (max_val + 1) / n_layers;
        }
        const bg_rad = radius / self.spacing;
        const g_step = step_size / self.spacing;
        const g_radius = bg_rad + @as(f64, @floatFromInt(n_layers)) * g_step;
        const g_rad2 = g_radius * g_radius;
        const bg_rad2 = bg_rad * bg_rad;

        const nx: i64 = self.num[0];
        const ny: i64 = self.num[1];
        const nz: i64 = self.num[2];
        // Points outside the grid are skipped below; clamping the range to
        // one past each end first keeps a huge radius (a large van der Waals
        // scale or step) from overflowing the integers.
        const xmax = clampIndex(@floor(g[0] + g_radius), nx);
        const xmin = clampIndex(@ceil(g[0] - g_radius), nx);
        const ymax = clampIndex(@floor(g[1] + g_radius), ny);
        const ymin = clampIndex(@ceil(g[1] - g_radius), ny);
        const zmax = clampIndex(@floor(g[2] + g_radius), nz);
        const zmin = clampIndex(@ceil(g[2] - g_radius), nz);

        var k = zmin;
        while (k <= zmax) : (k += 1) {
            if (k < 0 or k >= nz) continue;
            const dz = @as(f64, @floatFromInt(k)) - g[2];
            const dz2 = dz * dz;
            const id1 = k * nx * ny;
            var j = ymin;
            while (j <= ymax) : (j += 1) {
                if (j < 0 or j >= ny) continue;
                const dy = @as(f64, @floatFromInt(j)) - g[1];
                const dy2z2 = dy * dy + dz2;
                if (!(dy2z2 < g_rad2)) continue;
                const id2 = id1 + j * nx;
                var i = xmin;
                while (i <= xmax) : (i += 1) {
                    if (i < 0 or i >= nx) continue;
                    const slot = &self.data[@intCast(id2 + i)];
                    const oval: u32 = slot.*;
                    if (oval >= max_val) continue;
                    const dx = @as(f64, @floatFromInt(i)) - g[0];
                    const d2 = dx * dx + dy2z2;
                    if (!(d2 < g_rad2)) continue;
                    var val: u32 = undefined;
                    if (d2 < bg_rad2) {
                        val = max_val;
                    } else {
                        const d = @sqrt(d2);
                        const steps: u32 = @intFromFloat((d - bg_rad) / g_step + 1);
                        const change = steps * val_step;
                        val = if (change < max_val) max_val - change else 0;
                    }
                    if (val > oval) slot.* = @intCast(val);
                }
            }
        }
    }
};

/// A grid index in floating point, clamped to -1 .. n (one past each end).
fn clampIndex(x: f64, n: i64) i64 {
    return @intFromFloat(std.math.clamp(x, -1.0, @as(f64, @floatFromInt(n))));
}

/// L1 distance of two compatible grids (`computeL1Norm`).
pub fn l1Distance(a: *const Grid, b: *const Grid) Error!u64 {
    if (!a.compatible(b)) return error.GridMismatch;
    var sum: u64 = 0;
    for (a.data, b.data) |x, y| sum += if (x > y) x - y else y - x;
    return sum;
}

/// `RDGeom::tanimotoDistance` of two grids.
pub fn tanimotoDistance(a: *const Grid, b: *const Grid) Error!f64 {
    const dist: f64 = @floatFromInt(try l1Distance(a, b));
    const t1: f64 = @floatFromInt(a.totalVal());
    const t2: f64 = @floatFromInt(b.totalVal());
    const inter = 0.5 * (t1 + t2 - dist);
    return dist / (dist + inter);
}

/// `RDGeom::tverskyIndex` of two grids.
pub fn tverskyIndexGrids(a: *const Grid, b: *const Grid, alpha: f64, beta: f64) Error!f64 {
    const dist: f64 = @floatFromInt(try l1Distance(a, b));
    const t1: f64 = @floatFromInt(a.totalVal());
    const t2: f64 = @floatFromInt(b.totalVal());
    const inter = 0.5 * (t1 + t2 - dist);
    return inter / (alpha * (t1 - inter) + beta * (t2 - inter) + inter);
}

/// `RDGeom::protrudeDistance` of two grids. The intersection is computed
/// in integers, as RDKit does.
pub fn protrudeDistanceGrids(a: *const Grid, b: *const Grid) Error!f64 {
    const dist = try l1Distance(a, b);
    const t1 = a.totalVal();
    const t2 = b.totalVal();
    const intersect = (t1 + t2 - dist) / 2;
    return (@as(f64, @floatFromInt(t1)) - @as(f64, @floatFromInt(intersect))) / @as(f64, @floatFromInt(t1));
}

/// Van der Waals radius of an element as a double, the value RDKit's table
/// holds (the stored single-precision value has at most three decimals).
fn rvdw(atomic_num: u8) f64 {
    const r: f64 = element_data.table[atomic_num].rvdw;
    return @round(r * 1e4) / 1e4;
}

pub const Options = struct {
    grid_spacing: f64 = 0.5,
    bits: ValueType = .two_bits,
    /// Scale of the van der Waals radii that gives the base radius.
    vdw_scale: f64 = 0.8,
    /// Thickness of the layers outside the base radius.
    step_size: f64 = 0.25,
    /// Number of layers; 0 or less takes what the bits allow.
    max_layers: i32 = -1,
    ignore_hs: bool = true,
    /// `protrudeDist` only: put the molecule of smaller total occupancy
    /// first.
    allow_reordering: bool = true,
};

fn coordsOf(mol: *const Mol) Error![]const Coord {
    return mol.coords orelse error.NoCoordinates;
}

/// `EncodeShape`: puts a sphere at every atom of the molecule (after the
/// optional transform) on the grid. The molecule must have coordinates.
pub fn encodeShape(mol: *const Mol, grid: *Grid, trans: ?Transform, options: Options) Error!void {
    if (!(options.step_size > 0 and std.math.isFinite(options.step_size))) return error.BadOptions;
    if (!(options.vdw_scale >= 0 and std.math.isFinite(options.vdw_scale))) return error.BadOptions;
    const coords = try coordsOf(mol);
    for (mol.atoms.items, coords) |a, c| {
        if (a.atomic_num == 1 and options.ignore_hs) continue;
        const loc = if (trans) |t| t.apply(c) else c;
        try grid.setSphereOccupancy(loc, options.vdw_scale * rvdw(a.atomic_num), options.step_size, options.max_layers, true);
    }
}

/// The corners of the box around the (transformed) coordinates, grown by
/// `padding` on every side (`computeConfBox`). All atoms count, hydrogens
/// included.
pub fn computeConfBox(mol: *const Mol, trans: ?Transform, padding: f64) Error!struct { lb: Coord, rt: Coord } {
    const coords = try coordsOf(mol);
    var lb: Coord = .{ 1e8, 1e8, 1e8 };
    var rt: Coord = .{ -1e8, -1e8, -1e8 };
    for (coords) |c| {
        const p = if (trans) |t| t.apply(c) else c;
        for (0..3) |a| {
            rt[a] = @max(rt[a], p[a]);
            lb[a] = @min(lb[a], p[a]);
        }
    }
    for (0..3) |a| {
        lb[a] -= padding;
        rt[a] += padding;
    }
    return .{ .lb = lb, .rt = rt };
}

/// `computeUnionBox`: the smallest box around two boxes.
pub fn computeUnionBox(lb1: Coord, rt1: Coord, lb2: Coord, rt2: Coord) struct { lb: Coord, rt: Coord } {
    var lb: Coord = undefined;
    var rt: Coord = undefined;
    for (0..3) |a| {
        lb[a] = @min(lb1[a], lb2[a]);
        rt[a] = @max(rt1[a], rt2[a]);
    }
    return .{ .lb = lb, .rt = rt };
}

/// `getConfDimensions`: the extent of a box centred on `center` (the
/// centroid when null) that holds the padded conformer.
pub fn getConfDimensions(mol: *const Mol, padding: f64, center: ?Coord, ignore_hs: bool) Error!Coord {
    const coords = try coordsOf(mol);
    const box = try computeConfBox(mol, null, padding);
    const c = center orelse mol_transforms.centroid(mol, coords, ignore_hs, null);
    var out: Coord = undefined;
    for (0..3) |a| {
        const rb = box.rt[a] - c[a];
        const lb = -(box.lb[a] - c[a]);
        out[a] = 2.0 * @max(rb, lb);
    }
    return out;
}

/// The two grids of `createShapeGrids`.
const Pair = struct {
    g1: Grid,
    g2: Grid,

    fn deinit(self: *Pair) void {
        self.g1.deinit();
        self.g2.deinit();
    }
};

fn createShapeGrids(allocator: Allocator, mol1: *const Mol, mol2: *const Mol, options: Options) Error!Pair {
    // The frame of the first conformer's principal axes, for a compact
    // grid; both molecules go through it, so their relative placement
    // stays.
    const trans = try mol_transforms.computeCanonicalTransform(mol1, .{});
    const b1 = try computeConfBox(mol1, trans, default_padding);
    const b2 = try computeConfBox(mol2, trans, default_padding);
    const u = computeUnionBox(b1.lb, b1.rt, b2.lb, b2.rt);
    const dims: Coord = .{ u.rt[0] - u.lb[0], u.rt[1] - u.lb[1], u.rt[2] - u.lb[2] };
    var g1 = try Grid.init(allocator, dims, options.grid_spacing, options.bits, u.lb);
    errdefer g1.deinit();
    var g2 = try Grid.init(allocator, dims, options.grid_spacing, options.bits, u.lb);
    errdefer g2.deinit();
    try encodeShape(mol1, &g1, trans, options);
    try encodeShape(mol2, &g2, trans, options);
    return .{ .g1 = g1, .g2 = g2 };
}

/// `ShapeTanimotoDist`: 0 for identical shapes, 1 for no overlap.
pub fn tanimotoDist(allocator: Allocator, mol1: *const Mol, mol2: *const Mol, options: Options) Error!f64 {
    var p = try createShapeGrids(allocator, mol1, mol2, options);
    defer p.deinit();
    return tanimotoDistance(&p.g1, &p.g2);
}

/// `ShapeTverskyIndex`: 1 for identical shapes; `alpha` weighs the part of
/// molecule 1 outside molecule 2 and `beta` the reverse.
pub fn tverskyIndex(allocator: Allocator, mol1: *const Mol, mol2: *const Mol, alpha: f64, beta: f64, options: Options) Error!f64 {
    var p = try createShapeGrids(allocator, mol1, mol2, options);
    defer p.deinit();
    return tverskyIndexGrids(&p.g1, &p.g2, alpha, beta);
}

/// `ShapeProtrudeDist`: the fraction of molecule 1 outside molecule 2. As in
/// RDKit's molecule overload, the grid spacing is always 0.5, whatever
/// `options.grid_spacing` says.
pub fn protrudeDist(allocator: Allocator, mol1: *const Mol, mol2: *const Mol, options: Options) Error!f64 {
    var o = options;
    o.grid_spacing = 0.5;
    var p = try createShapeGrids(allocator, mol1, mol2, o);
    defer p.deinit();
    if (o.allow_reordering and p.g2.totalVal() < p.g1.totalVal()) {
        return protrudeDistanceGrids(&p.g2, &p.g1);
    }
    return protrudeDistanceGrids(&p.g1, &p.g2);
}

/// Shape Tanimoto distance after each molecule is put on its own principal
/// axes (`CanonicalizeConformer`, hydrogens ignored when `options.ignore_hs`
/// is on), on copies; the molecules passed in are unchanged. The two
/// frames are matched by axis order and RDKit's sign convention only, so
/// this is a quick overlay of similar shapes, not an optimization. With
/// `try_flips` the best of the four proper rotations of molecule 2 about
/// its axes (identity and half turns about x, y, z) is returned.
pub fn orientedTanimotoDist(allocator: Allocator, mol1: *const Mol, mol2: *const Mol, options: Options, try_flips: bool) Error!f64 {
    var a = try mol1.clone(allocator);
    defer a.deinit();
    var b = try mol2.clone(allocator);
    defer b.deinit();
    try mol_transforms.canonicalizeConformer(&a, .{ .ignore_hs = options.ignore_hs });
    try mol_transforms.canonicalizeConformer(&b, .{ .ignore_hs = options.ignore_hs });
    var best = try tanimotoDist(allocator, &a, &b, options);
    if (!try_flips) return best;
    const flips = [3][3]f64{ .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const orig = try allocator.dupe(Coord, b.coords.?);
    defer allocator.free(orig);
    for (flips) |f| {
        for (b.coords.?, orig) |*dst, src| dst.* = .{ src[0] * f[0], src[1] * f[1], src[2] * f[2] };
        best = @min(best, try tanimotoDist(allocator, &a, &b, options));
    }
    return best;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

test "sphere occupancy layers" {
    var g = try Grid.init(testing.allocator, .{ 10, 10, 10 }, 0.5, .two_bits, null);
    defer g.deinit();
    try g.setSphereOccupancy(.{ 0, 0, 0 }, 1.0, 0.25, -1, true);
    try testing.expectEqual(@as(?u32, 3), g.valueAt(.{ 0, 0, 0 }));
    try testing.expectEqual(@as(?u32, 3), g.valueAt(.{ 0.5, 0, 0 }));
    // Beyond the base radius the value drops one per 0.25 A layer.
    try testing.expectEqual(@as(?u32, 2), g.valueAt(.{ 1.0, 0, 0 }));
    try testing.expectEqual(@as(?u32, 0), g.valueAt(.{ 1.5, 0, 0 }));
    try testing.expectEqual(@as(?u32, 0), g.valueAt(.{ 3, 0, 0 }));
    try testing.expect(g.valueAt(.{ 20, 0, 0 }) == null);
}

test "grid size is bounded and bad options are refused" {
    try testing.expectError(error.GridTooLarge, Grid.init(testing.allocator, .{ 10, 10, 10 }, 1e-6, .two_bits, null));
    try testing.expectError(error.GridTooLarge, Grid.init(testing.allocator, .{ 10, 10, 10 }, 1e-12, .two_bits, null));
    try testing.expectError(error.GridTooLarge, Grid.init(testing.allocator, .{ 1e300, 10, 10 }, 0.5, .two_bits, null));
    try testing.expectError(error.BadGrid, Grid.init(testing.allocator, .{ 10, 10, 10 }, std.math.inf(f64), .two_bits, null));
    var a = try diatomic(testing.allocator, 0);
    defer a.deinit();
    var huge = try diatomic(testing.allocator, 1e300);
    defer huge.deinit();
    try testing.expectError(error.GridTooLarge, tanimotoDist(testing.allocator, &a, &huge, .{}));
    try testing.expectError(error.GridTooLarge, tanimotoDist(testing.allocator, &a, &a, .{ .grid_spacing = 1e-6 }));
    try testing.expectError(error.BadOptions, tanimotoDist(testing.allocator, &a, &a, .{ .step_size = -1 }));
    try testing.expectError(error.BadOptions, tanimotoDist(testing.allocator, &a, &a, .{ .step_size = 0 }));
    try testing.expectError(error.BadOptions, tanimotoDist(testing.allocator, &a, &a, .{ .vdw_scale = std.math.nan(f64) }));
    // Huge spheres cover the whole grid instead of overflowing its indices.
    try testing.expectEqual(@as(f64, 0), try tanimotoDist(testing.allocator, &a, &a, .{ .vdw_scale = 1e300 }));
    try testing.expectEqual(@as(f64, 0), try tanimotoDist(testing.allocator, &a, &a, .{ .step_size = 1e300 }));
}

fn diatomic(allocator: Allocator, shift: f64) !Mol {
    var m = try root.parseSmiles(allocator, "CC", .{});
    errdefer m.deinit();
    try m.setCoords(&.{ .{ shift, 0, 0 }, .{ shift + 1.54, 0, 0 } }, true);
    return m;
}

test "shape distances of identical and displaced molecules" {
    var a = try diatomic(testing.allocator, 0);
    defer a.deinit();
    var b = try diatomic(testing.allocator, 0);
    defer b.deinit();
    try testing.expectEqual(@as(f64, 0), try tanimotoDist(testing.allocator, &a, &b, .{}));
    try testing.expectEqual(@as(f64, 1), try tverskyIndex(testing.allocator, &a, &b, 1, 1, .{}));
    try testing.expectEqual(@as(f64, 0), try protrudeDist(testing.allocator, &a, &b, .{}));
    var far = try diatomic(testing.allocator, 30);
    defer far.deinit();
    try testing.expectEqual(@as(f64, 1), try tanimotoDist(testing.allocator, &a, &far, .{}));
    var near = try diatomic(testing.allocator, 1.0);
    defer near.deinit();
    const d = try tanimotoDist(testing.allocator, &a, &near, .{});
    try testing.expect(d > 0.05 and d < 0.9);
    const prot = try protrudeDist(testing.allocator, &a, &near, .{});
    try testing.expect(prot > 0 and prot < 1);
}

test "oriented distance ignores rotation and translation" {
    var a = try root.parseSmiles(testing.allocator, "CCCO", .{});
    defer a.deinit();
    try a.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.5, 0.3, 0 }, .{ 2.9, -0.4, 0.5 }, .{ 4.1, 0.4, 0.2 } }, true);
    var b = try a.clone(testing.allocator);
    defer b.deinit();
    // Rotate a quarter turn about z and move.
    for (b.coords.?) |*c| {
        const old = c.*;
        c.* = .{ -old[1] + 5, old[0] - 3, old[2] + 1 };
    }
    try testing.expectApproxEqAbs(@as(f64, 0), try orientedTanimotoDist(testing.allocator, &a, &b, .{}, true), 1e-12);
}

// Expected values: RDKit 2026.09.2 on the same coordinates (`GetUSR`,
// `GetUSRCAT`, `GetUSRScore`, `ShapeTanimotoDist`, `ShapeTverskyIndex`,
// `ShapeProtrudeDist`, `CanonicalizeConformer`).
test "USR, shape distances and canonical coordinates agree with RDKit" {
    const coords = [_]Coord{
        .{ 0, 0, 0 },   .{ 1.5, 0, 0 },    .{ 2.2, 1.2, 0 },    .{ 3.6, 1.2, 0.1 },
        .{ 4.3, 0, 0 }, .{ 3.6, -1.2, 0 }, .{ 2.2, -1.2, 0.2 }, .{ 1.5, -2.4, 0 },
    };
    var a = try root.parseSmiles(testing.allocator, "Cc1ccccc1O", .{});
    defer a.deinit();
    try a.setCoords(&coords, true);
    var b = try a.clone(testing.allocator);
    defer b.deinit();
    for (b.coords.?) |*c| c.* = .{ c[0] + 0.7, c[1] - 0.4, c[2] + 0.3 };
    var other = try root.parseSmiles(testing.allocator, "Cc1ccccc1N", .{});
    defer other.deinit();
    var moved: [coords.len]Coord = undefined;
    for (&moved, coords) |*m, c| m.* = .{ c[0] * 0.9, c[1] + 0.2, -c[2] };
    try other.setCoords(&moved, true);

    const usr_mod = @import("usr.zig");
    const v = try usr_mod.usr(testing.allocator, &a);
    const want_usr = [_]f64{ 1.68019142, 0.523587903, -0.63240537, 1.791529037, 0.850249205, -0.945141541, 2.655116493, 1.311623577, -0.892744058, 2.301938819, 1.282020933, -0.558953636 };
    for (want_usr, v) |w, g| try testing.expectApproxEqAbs(w, g, 1e-8);

    var model = try usr_mod.Model.init(testing.allocator);
    defer model.deinit();
    const cat_a = try usr_mod.usrcat(testing.allocator, &model, &a, null);
    defer testing.allocator.free(cat_a);
    const cat_o = try usr_mod.usrcat(testing.allocator, &model, &other, null);
    defer testing.allocator.free(cat_o);
    // The donor and acceptor blocks of RDKit's result.
    const want_tail = [_]f64{ 2.270531325, 0, 0, 2.4, 0, 0, 2.83019434, 0, 0, 3.687817783, 0, 0 };
    for (want_tail, cat_a[48..60]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-8);
    try testing.expectApproxEqAbs(@as(f64, 0.48350612278257066), try usr_mod.score(cat_a, cat_o, null), 1e-12);

    try testing.expectApproxEqAbs(@as(f64, 0.40833008952899963), try tanimotoDist(testing.allocator, &a, &b, .{}), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.19982038616973508), try tanimotoDist(testing.allocator, &a, &other, .{}), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.7422237413936227), try tverskyIndex(testing.allocator, &a, &b, 0.7, 0.3, .{}), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.25343811394891946), try protrudeDist(testing.allocator, &a, &b, .{}), 1e-12);

    try mol_transforms.canonicalizeConformer(&a, .{});
    const want_canon = [_]Coord{
        .{ -1.982585613, 1.319770939, -0.019273208 }, .{ -0.639180633, 0.652577635, -0.030050767 },
        .{ 0.52153767, 1.415947152, -0.030076928 },   .{ 1.775840357, 0.79254037, 0.059860566 },
        .{ 1.868508662, -0.592849866, -0.050168878 }, .{ 0.707790359, -1.356219383, -0.050142718 },
        .{ -0.54513821, -0.734891696, 0.159909436 },  .{ -1.706772592, -1.49687515, -0.040057503 },
    };
    for (want_canon, a.coords.?) |w, g| {
        for (0..3) |k| try testing.expectApproxEqAbs(w[k], g[k], 1e-8);
    }
}
