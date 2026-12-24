//! Precomputed 3D trilinear affinity grids (spacing 0.375 Å) for fast Vina docking
//! with exact analytical trilinear gradient interpolation.

const std = @import("std");
const Allocator = std.mem.Allocator;
const pdb_io = @import("pdb_io.zig");
const vt = @import("vina_types.zig");
const vs = @import("vina_score.zig");

pub const Vec3 = pdb_io.Vec3;
pub const XsType = vt.XsType;

pub const Box = struct {
    center: Vec3,
    size: Vec3,

    pub fn minCorner(self: Box) Vec3 {
        return .{
            self.center[0] - 0.5 * self.size[0],
            self.center[1] - 0.5 * self.size[1],
            self.center[2] - 0.5 * self.size[2],
        };
    }

    pub fn maxCorner(self: Box) Vec3 {
        return .{
            self.center[0] + 0.5 * self.size[0],
            self.center[1] + 0.5 * self.size[1],
            self.center[2] + 0.5 * self.size[2],
        };
    }
};

pub const AffinityGrid = struct {
    allocator: Allocator,
    min_pt: Vec3,
    max_pt: Vec3,
    spacing: f64,
    inv_spacing: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    // Maps XsType ordinal -> optional dense grid `[nx * ny * nz]` in f32
    grids: [XsType.count]?[]f32,
    slope: f64 = 100.0, // linear penalty outside box (kcal/mol/Å)

    pub fn build(
        allocator: Allocator,
        rec_atoms: []const pdb_io.ProteinAtom,
        rec_types: []const XsType,
        lig_types: []const XsType,
        box: Box,
        spacing: f64,
    ) !AffinityGrid {
        const min_pt = box.minCorner();
        const nx: usize = @max(2, @as(usize, @intFromFloat(@ceil(box.size[0] / spacing))) + 1);
        const ny: usize = @max(2, @as(usize, @intFromFloat(@ceil(box.size[1] / spacing))) + 1);
        const nz: usize = @max(2, @as(usize, @intFromFloat(@ceil(box.size[2] / spacing))) + 1);
        const max_pt: Vec3 = .{
            min_pt[0] + @as(f64, @floatFromInt(nx - 1)) * spacing,
            min_pt[1] + @as(f64, @floatFromInt(ny - 1)) * spacing,
            min_pt[2] + @as(f64, @floatFromInt(nz - 1)) * spacing,
        };

        // Determine unique XS types used by ligand.
        var needed: [XsType.count]bool = @splat(false);
        for (lig_types) |t| needed[@backingInt(t)] = true;

        var grids: [XsType.count]?[]f32 = @splat(null);
        errdefer {
            for (grids) |mg| if (mg) |g| allocator.free(g);
        }

        const n_cells = nx * ny * nz;
        var active_types: [XsType.count]XsType = undefined;
        var n_active: usize = 0;
        for (0..XsType.count) |ti| {
            if (!needed[ti]) continue;
            grids[ti] = try allocator.alloc(f32, n_cells);
            @memset(grids[ti].?, 0.0);
            active_types[n_active] = @fromBackingInt(@intCast(ti));
            n_active += 1;
        }

        // Pre-filter receptor atoms within (box + cutoff) for fast grid construction.
        const inv_s = 1.0 / spacing;
        const cut = vs.cutoff;
        const cut_sq = vs.cutoff_sq;

        for (rec_atoms, rec_types) |ra, rt| {
            const ax = ra.coord[0];
            const ay = ra.coord[1];
            const az = ra.coord[2];
            if (ax + cut < min_pt[0] or ax - cut > max_pt[0]) continue;
            if (ay + cut < min_pt[1] or ay - cut > max_pt[1]) continue;
            if (az + cut < min_pt[2] or az - cut > max_pt[2]) continue;

            const ix0_f = @floor((ax - cut - min_pt[0]) * inv_s);
            const iy0_f = @floor((ay - cut - min_pt[1]) * inv_s);
            const iz0_f = @floor((az - cut - min_pt[2]) * inv_s);
            const ix1_f = @ceil((ax + cut - min_pt[0]) * inv_s);
            const iy1_f = @ceil((ay + cut - min_pt[1]) * inv_s);
            const iz1_f = @ceil((az + cut - min_pt[2]) * inv_s);

            const ix0: usize = if (ix0_f <= 0) 0 else @min(nx - 1, @as(usize, @intFromFloat(ix0_f)));
            const iy0: usize = if (iy0_f <= 0) 0 else @min(ny - 1, @as(usize, @intFromFloat(iy0_f)));
            const iz0: usize = if (iz0_f <= 0) 0 else @min(nz - 1, @as(usize, @intFromFloat(iz0_f)));
            const ix1: usize = if (ix1_f <= 0) 0 else @min(nx - 1, @as(usize, @intFromFloat(ix1_f)));
            const iy1: usize = if (iy1_f <= 0) 0 else @min(ny - 1, @as(usize, @intFromFloat(iy1_f)));
            const iz1: usize = if (iz1_f <= 0) 0 else @min(nz - 1, @as(usize, @intFromFloat(iz1_f)));

            const rr = rt.radius();
            for (ix0..ix1 + 1) |ix| {
                const gx = min_pt[0] + @as(f64, @floatFromInt(ix)) * spacing;
                const dx = gx - ax;
                const dx2 = dx * dx;
                if (dx2 >= cut_sq) continue;
                const base_x = ix * ny * nz;
                for (iy0..iy1 + 1) |iy| {
                    const gy = min_pt[1] + @as(f64, @floatFromInt(iy)) * spacing;
                    const dy = gy - ay;
                    const dxy2 = dx2 + dy * dy;
                    if (dxy2 >= cut_sq) continue;
                    const base_xy = base_x + iy * nz;
                    for (iz0..iz1 + 1) |iz| {
                        const gz = min_pt[2] + @as(f64, @floatFromInt(iz)) * spacing;
                        const dz = gz - az;
                        const r2 = dxy2 + dz * dz;
                        if (r2 >= cut_sq) continue;
                        const r = if (r2 > 1e-12) @sqrt(r2) else 1e-6;
                        const cell = base_xy + iz;
                        for (active_types[0..n_active]) |lt| {
                            const ev = vs.evalSurface(r - lt.radius() - rr, lt, rt);
                            grids[@backingInt(lt)].?[cell] += @floatCast(ev.e);
                        }
                    }
                }
            }
        }

        return .{
            .allocator = allocator,
            .min_pt = min_pt,
            .max_pt = max_pt,
            .spacing = spacing,
            .inv_spacing = inv_s,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .grids = grids,
        };
    }

    pub fn deinit(self: *AffinityGrid) void {
        for (self.grids) |mg| if (mg) |g| self.allocator.free(g);
        self.* = undefined;
    }

    /// Trilinear evaluation of energy and analytical gradient `(dE/dx, dE/dy, dE/dz)` at point `p`.
    pub fn evalPoint(self: *const AffinityGrid, t: XsType, p: Vec3, grad_out: ?*Vec3) f64 {
        const g = self.grids[@backingInt(t)] orelse return 0.0;
        var penalty: f64 = 0.0;
        var px = p[0];
        var py = p[1];
        var pz = p[2];
        var gx_pen: f64 = 0.0;
        var gy_pen: f64 = 0.0;
        var gz_pen: f64 = 0.0;

        if (px < self.min_pt[0]) {
            const d = self.min_pt[0] - px;
            penalty += self.slope * d;
            gx_pen = -self.slope;
            px = self.min_pt[0];
        } else if (px > self.max_pt[0]) {
            const d = px - self.max_pt[0];
            penalty += self.slope * d;
            gx_pen = self.slope;
            px = self.max_pt[0];
        }
        if (py < self.min_pt[1]) {
            const d = self.min_pt[1] - py;
            penalty += self.slope * d;
            gy_pen = -self.slope;
            py = self.min_pt[1];
        } else if (py > self.max_pt[1]) {
            const d = py - self.max_pt[1];
            penalty += self.slope * d;
            gy_pen = self.slope;
            py = self.max_pt[1];
        }
        if (pz < self.min_pt[2]) {
            const d = self.min_pt[2] - pz;
            penalty += self.slope * d;
            gz_pen = -self.slope;
            pz = self.min_pt[2];
        } else if (pz > self.max_pt[2]) {
            const d = pz - self.max_pt[2];
            penalty += self.slope * d;
            gz_pen = self.slope;
            pz = self.max_pt[2];
        }

        const fx = (px - self.min_pt[0]) * self.inv_spacing;
        const fy = (py - self.min_pt[1]) * self.inv_spacing;
        const fz = (pz - self.min_pt[2]) * self.inv_spacing;

        const ix = @min(self.nx - 2, @as(usize, @intFromFloat(@floor(fx))));
        const iy = @min(self.ny - 2, @as(usize, @intFromFloat(@floor(fy))));
        const iz = @min(self.nz - 2, @as(usize, @intFromFloat(@floor(fz))));

        const u = fx - @as(f64, @floatFromInt(ix));
        const v = fy - @as(f64, @floatFromInt(iy));
        const w = fz - @as(f64, @floatFromInt(iz));
        const om_u = 1.0 - u;
        const om_v = 1.0 - v;
        const om_w = 1.0 - w;

        const stride_x = self.ny * self.nz;
        const stride_y = self.nz;
        const idx000 = ix * stride_x + iy * stride_y + iz;
        const c000: f64 = g[idx000];
        const c001: f64 = g[idx000 + 1];
        const c010: f64 = g[idx000 + stride_y];
        const c011: f64 = g[idx000 + stride_y + 1];
        const c100: f64 = g[idx000 + stride_x];
        const c101: f64 = g[idx000 + stride_x + 1];
        const c110: f64 = g[idx000 + stride_x + stride_y];
        const c111: f64 = g[idx000 + stride_x + stride_y + 1];

        const c00 = om_u * c000 + u * c100;
        const c01 = om_u * c001 + u * c101;
        const c10 = om_u * c010 + u * c110;
        const c11 = om_u * c011 + u * c111;
        const c0 = om_v * c00 + v * c10;
        const c1 = om_v * c01 + v * c11;
        const val = om_w * c0 + w * c1;

        if (grad_out) |go| {
            const dval_du = om_w * (om_v * (c100 - c000) + v * (c110 - c010)) +
                w * (om_v * (c101 - c001) + v * (c111 - c011));
            const dval_dv = om_w * (c10 - c00) + w * (c11 - c01);
            const dval_dw = c1 - c0;
            go.* = .{
                dval_du * self.inv_spacing + gx_pen,
                dval_dv * self.inv_spacing + gy_pen,
                dval_dw * self.inv_spacing + gz_pen,
            };
        }
        return val + penalty;
    }

    /// Evaluate intermolecular affinity grid energy for ligand + optional gradient accumulation.
    pub fn evalLigand(
        self: *const AffinityGrid,
        lig_coords: []const Vec3,
        lig_types: []const XsType,
        dE_dx: ?[]Vec3,
    ) f64 {
        var e: f64 = 0.0;
        if (dE_dx) |g| {
            for (lig_coords, lig_types, 0..) |c, t, i| {
                e += self.evalPoint(t, c, &g[i]);
            }
        } else {
            for (lig_coords, lig_types) |c, t| {
                e += self.evalPoint(t, c, null);
            }
        }
        return e;
    }
};

test "affinity grid matches exact pair potential and gradient" {
    const alloc = std.testing.allocator;
    var name: [4]u8 = .{ 'C', 'B', ' ', ' ' };
    const rec_atoms = [_]pdb_io.ProteinAtom{.{
        .coord = .{ 0.0, 0.0, 0.0 },
        .element = 6,
        .atom_name = name,
        .atom_name_len = 2,
        .res_name = "ALA".*,
        .chain_id = 'A',
        .res_seq = 1,
        .res_idx = 0,
        .is_hetatm = false,
    }};
    _ = &name;
    const rec_types = [_]XsType{.C_H};
    const lig_types = [_]XsType{.C_H};
    var grid = try AffinityGrid.build(alloc, &rec_atoms, &rec_types, &lig_types, .{
        .center = .{ 0, 0, 0 },
        .size = .{ 12, 12, 12 },
    }, 0.375);
    defer grid.deinit();

    const p: Vec3 = .{ 2.13, 1.87, -2.05 };
    var grad: Vec3 = undefined;
    const gval = grid.evalPoint(.C_H, p, &grad);
    const exact = vs.evalPair(@sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), .C_H, .C_H).e;
    try std.testing.expectApproxEqAbs(exact, gval, 0.05);

    const eps: f64 = 1e-4;
    inline for (0..3) |k| {
        var pp = p;
        var pm = p;
        pp[k] += eps;
        pm[k] -= eps;
        const fd = (grid.evalPoint(.C_H, pp, null) - grid.evalPoint(.C_H, pm, null)) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, grad[k], 1e-3);
    }
}
