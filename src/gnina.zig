//! Pure-Zig & Apple Metal GNINA 3D CNN pose & affinity scorer (`default2018` and `dense` architectures).
//!
//! Matches `gnina/gnina` (`libmolgrid` + `completerec`/`completelig`) and `RMeli/gnina-torch`:
//!   - 3D voxel grid: `dimension = 23.5 Å`, `resolution = 0.5 Å` -> `48 × 48 × 48` voxels
//!   - Channels: `28` (`0..13` receptor `completerec`, `14..27` ligand `completelig`)
//!   - Piecewise Gaussian (r <= R) + C1-continuous quadratic (R < r <= 1.5*R) atomic density
//!   - Architectures:
//!       * `Default2018Affinity`: 3× AvgPool3d(2) + 5× Conv3d (3x3x3 / 1x1x1) + ReLU + FC
//!       * `DenseAffinity`: MaxPool3d(2) + Conv3d + 3× DenseBlock (4× pre-BN Conv3d+ReLU) + Global MaxPool + FC
//!   - Default GNINA 2021 ensemble: `dense`, `general_default2018_3`, `dense_3`,
//!     `crossdock_default2018`, `redock_default2018_2`.
//!   - Optional GPU-resident single-CB Apple Metal backend (`metal_gnina.GninaMetal`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const pdb_io = @import("pdb_io.zig");
const st_mod = @import("safetensors.zig");
const vina_types = @import("vina_types.zig");
const metal_mod = @import("metal_matcha.zig");
const mg_mod = @import("metal_gnina.zig");

pub const GRID_DIM: usize = 48;
pub const NUM_CHANNELS: usize = 28;
pub const GRID_RES: f32 = 0.5;
pub const GRID_SIZE_ANG: f32 = 23.5;
pub const GRID_VOXELS: usize = GRID_DIM * GRID_DIM * GRID_DIM;
pub const GRID_TOTAL: usize = NUM_CHANNELS * GRID_VOXELS;

pub const DEFAULT_ENSEMBLE = [_][]const u8{
    "dense",
    "general_default2018_3",
    "dense_3",
    "crossdock_default2018",
    "redock_default2018_2",
};

/// Exact `libmolgrid` Gaussian-quadratic constants for `gaussian_radius_multiple = 1.0`.
const GRM: f32 = 1.0;
const FRM: f32 = 1.5;
const Q_A: f32 = 0.5413411329464509; // exp(-2) * 4
const Q_B: f32 = -1.6240233988393528; // -exp(-2) * 12
const Q_C: f32 = 1.2180175491295146; // exp(-2) * 9

pub const ScoreResult = struct {
    cnn_score: f32,
    cnn_affinity: f32,
    cnn_variance: f32 = 0.0,
};

fn isAromaticReceptorCarbon(res: []const u8, nm: []const u8) bool {
    if (std.mem.eql(u8, res, "PHE") or std.mem.eql(u8, res, "TYR")) {
        return std.mem.eql(u8, nm, "CG") or std.mem.eql(u8, nm, "CD1") or
            std.mem.eql(u8, nm, "CD2") or std.mem.eql(u8, nm, "CE1") or
            std.mem.eql(u8, nm, "CE2") or std.mem.eql(u8, nm, "CZ");
    }
    if (std.mem.eql(u8, res, "TRP")) {
        return std.mem.eql(u8, nm, "CG") or std.mem.eql(u8, nm, "CD1") or
            std.mem.eql(u8, nm, "CD2") or std.mem.eql(u8, nm, "CE2") or
            std.mem.eql(u8, nm, "CE3") or std.mem.eql(u8, nm, "CZ2") or
            std.mem.eql(u8, nm, "CZ3") or std.mem.eql(u8, nm, "CH2");
    }
    if (std.mem.eql(u8, res, "HIS")) {
        return std.mem.eql(u8, nm, "CG") or std.mem.eql(u8, nm, "CD2") or
            std.mem.eql(u8, nm, "CE1");
    }
    return false;
}

pub const TypedAtom = struct {
    channel: u8,
    radius: f32,
};

/// Map receptor heavy atom to `completerec` channel (0..13) and exact `smina` `xs_radius`.
pub fn typeReceptorGnina(atom: *const pdb_io.ProteinAtom) ?TypedAtom {
    const xs = vina_types.typeReceptorAtom(atom);
    const res = std.mem.trim(u8, atom.resName(), " ");
    const nm = atom.atomName();
    return switch (atom.element) {
        6 => {
            const arom = isAromaticReceptorCarbon(res, nm);
            const hyd = (xs == .C_H);
            const ch: u8 = if (arom) (if (hyd) 2 else 3) else (if (hyd) 0 else 1);
            return .{ .channel = ch, .radius = 1.90 };
        },
        9 => .{ .channel = 4, .radius = 1.50 },
        17 => .{ .channel = 4, .radius = 1.80 },
        35 => .{ .channel = 4, .radius = 2.00 },
        53 => .{ .channel = 4, .radius = 2.20 },
        7 => .{ .channel = if (xs == .N_D or xs == .N_DA) 6 else 5, .radius = 1.80 },
        8 => .{ .channel = if (xs == .O_D or xs == .O_DA) 8 else 7, .radius = 1.70 },
        16, 34 => .{ .channel = 9, .radius = 2.00 },
        15 => .{ .channel = 10, .radius = 2.10 },
        20 => .{ .channel = 11, .radius = 1.20 },
        30 => .{ .channel = 12, .radius = 1.20 },
        5 => .{ .channel = 13, .radius = 1.92 },
        12, 25, 26 => .{ .channel = 13, .radius = 1.20 },
        else => if (zchem.element.isMetal(atom.element)) .{ .channel = 13, .radius = 1.20 } else null,
    };
}

/// Map ligand heavy atom to `completelig` channel (14..27) and exact `smina` `xs_radius`.
pub fn typeLigandGnina(mol: *const zchem.mol.Mol, xs_types: []const vina_types.XsType, i: usize) ?TypedAtom {
    const atom = mol.atoms.items[i];
    const xs = xs_types[i];
    return switch (atom.atomic_num) {
        6 => {
            const arom = atom.is_aromatic;
            const hyd = (xs == .C_H);
            const ch: u8 = if (arom) (if (hyd) 16 else 17) else (if (hyd) 14 else 15);
            return .{ .channel = ch, .radius = 1.90 };
        },
        35 => .{ .channel = 18, .radius = 2.00 },
        53 => .{ .channel = 18, .radius = 2.20 },
        17 => .{ .channel = 19, .radius = 1.80 },
        9 => .{ .channel = 20, .radius = 1.50 },
        7 => .{ .channel = if (xs == .N_D or xs == .N_DA) 22 else 21, .radius = 1.80 },
        8 => .{ .channel = if (xs == .O_D or xs == .O_DA) 24 else 23, .radius = 1.70 },
        16, 34 => .{ .channel = 25, .radius = 2.00 },
        15 => .{ .channel = 26, .radius = 2.10 },
        5 => .{ .channel = 27, .radius = 1.92 },
        12, 20, 25, 26, 30 => .{ .channel = 27, .radius = 1.20 },
        else => if (zchem.element.isMetal(atom.atomic_num)) .{ .channel = 27, .radius = 1.20 } else null,
    };
}

fn bounds1D(origin: f32, coord: f32, density_rad: f32) struct { lo: usize, hi: usize } {
    var lo: usize = 0;
    const low_f = coord - density_rad - origin;
    if (low_f > 0.0) lo = @intFromFloat(@floor(low_f / GRID_RES));
    var hi: usize = 0;
    const high_f = coord + density_rad - origin;
    if (high_f > 0.0) {
        const h: usize = @intFromFloat(@ceil(high_f / GRID_RES));
        hi = @min(GRID_DIM, h);
    }
    return .{ .lo = lo, .hi = hi };
}

fn splatAtom(grid: []f32, ch: usize, ax: f32, ay: f32, az: f32, ar: f32, ox: f32, oy: f32, oz: f32) void {
    const density_rad = ar * FRM;
    const bx = bounds1D(ox, ax, density_rad);
    const by = bounds1D(oy, ay, density_rad);
    const bz = bounds1D(oz, az, density_rad);
    if (bx.lo >= bx.hi or by.lo >= by.hi or bz.lo >= bz.hi) return;

    const inv_ar = 1.0 / ar;
    const inv_ar2 = inv_ar * inv_ar;
    const grm_r = ar * GRM;
    const max_r = ar * FRM;
    const ch_base = ch * GRID_VOXELS;

    for (bx.lo..bx.hi) |i| {
        const dx = (ox + @as(f32, @floatFromInt(i)) * GRID_RES) - ax;
        const dx2 = dx * dx;
        const ix_base = ch_base + i * GRID_DIM * GRID_DIM;
        for (by.lo..by.hi) |j| {
            const dy = (oy + @as(f32, @floatFromInt(j)) * GRID_RES) - ay;
            const dxy2 = dx2 + dy * dy;
            const ij_base = ix_base + j * GRID_DIM;
            for (bz.lo..bz.hi) |k| {
                const dz = (oz + @as(f32, @floatFromInt(k)) * GRID_RES) - az;
                const dist = @sqrt(dxy2 + dz * dz);
                if (dist > max_r) continue;
                const val: f32 = if (dist <= grm_r)
                    @exp(-2.0 * (dxy2 + dz * dz) * inv_ar2)
                else blk: {
                    const dr = dist * inv_ar;
                    const q = (Q_A * dr + Q_B) * dr + Q_C;
                    break :blk if (q > 0.0) q else 0.0;
                };
                grid[ij_base + k] += val;
            }
        }
    }
}

fn computeCenter(lig_coords: []const pdb_io.Vec3, center_override: ?pdb_io.Vec3f) pdb_io.Vec3f {
    if (center_override) |c| return c;
    var center: pdb_io.Vec3f = .{ 0, 0, 0 };
    if (lig_coords.len > 0) {
        for (lig_coords) |c| {
            center[0] += @floatCast(c[0]);
            center[1] += @floatCast(c[1]);
            center[2] += @floatCast(c[2]);
        }
        const inv = 1.0 / @as(f32, @floatFromInt(lig_coords.len));
        center = .{ center[0] * inv, center[1] * inv, center[2] * inv };
    }
    return center;
}

/// Build the `[28, 48, 48, 48]` `libmolgrid`-compatible atomic density grid on CPU.
pub fn buildGrid(
    grid: []f32,
    rec_atoms: []const pdb_io.ProteinAtom,
    lig_mol: *const zchem.mol.Mol,
    lig_coords: []const pdb_io.Vec3,
    lig_xs: []const vina_types.XsType,
    center_override: ?pdb_io.Vec3f,
) void {
    std.debug.assert(grid.len == GRID_TOTAL);
    @memset(grid, 0.0);

    const center = computeCenter(lig_coords, center_override);
    const half = GRID_SIZE_ANG * 0.5;
    const ox = center[0] - half;
    const oy = center[1] - half;
    const oz = center[2] - half;
    const cull = half + 1.5 * 2.25;

    for (rec_atoms) |*a| {
        const ax: f32 = @floatCast(a.coord[0]);
        const ay: f32 = @floatCast(a.coord[1]);
        const az: f32 = @floatCast(a.coord[2]);
        if (@abs(ax - center[0]) > cull or @abs(ay - center[1]) > cull or @abs(az - center[2]) > cull) continue;
        const ta = typeReceptorGnina(a) orelse continue;
        splatAtom(grid, ta.channel, ax, ay, az, ta.radius, ox, oy, oz);
    }

    for (lig_coords, 0..) |c, i| {
        const ta = typeLigandGnina(lig_mol, lig_xs, i) orelse continue;
        splatAtom(grid, ta.channel, @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]), ta.radius, ox, oy, oz);
    }
}

/// Pack atoms inside the grid bounding box grouped by channel into `gm.atoms_buf` / `gm.ch_off_buf`.
fn packAtomsForGpu(
    allocator: Allocator,
    gm: *mg_mod.GninaMetal,
    rec_atoms: []const pdb_io.ProteinAtom,
    lig_mol: *const zchem.mol.Mol,
    lig_coords: []const pdb_io.Vec3,
    lig_xs: []const vina_types.XsType,
    center: pdb_io.Vec3f,
) !void {
    const half = GRID_SIZE_ANG * 0.5;
    const cull = half + 1.5 * 2.25;
    var buckets: [NUM_CHANNELS]std.ArrayList([4]f32) = @splat(.empty);
    defer for (&buckets) |*b| b.deinit(allocator);

    for (rec_atoms) |*a| {
        const ax: f32 = @floatCast(a.coord[0]);
        const ay: f32 = @floatCast(a.coord[1]);
        const az: f32 = @floatCast(a.coord[2]);
        if (@abs(ax - center[0]) > cull or @abs(ay - center[1]) > cull or @abs(az - center[2]) > cull) continue;
        const ta = typeReceptorGnina(a) orelse continue;
        try buckets[ta.channel].append(allocator, .{ ax, ay, az, ta.radius });
    }
    for (lig_coords, 0..) |c, i| {
        const ta = typeLigandGnina(lig_mol, lig_xs, i) orelse continue;
        try buckets[ta.channel].append(allocator, .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]), ta.radius });
    }

    var total: usize = 0;
    const ch_off = gm.ch_off_buf.sliceU32();
    for (0..NUM_CHANNELS) |ch| {
        ch_off[ch] = @intCast(total);
        total += buckets[ch].items.len;
    }
    ch_off[NUM_CHANNELS] = @intCast(total);
    if (!gm.ensureAtomsCap(@max(total, 1))) return error.OutOfMemory;
    const dst = gm.atoms_buf.sliceF32();
    var off: usize = 0;
    for (0..NUM_CHANNELS) |ch| {
        for (buckets[ch].items) |at| {
            dst[off * 4 + 0] = at[0];
            dst[off * 4 + 1] = at[1];
            dst[off * 4 + 2] = at[2];
            dst[off * 4 + 3] = at[3];
            off += 1;
        }
    }
    gm.ch_off_buf.syncToDevice(gm.mtl, (NUM_CHANNELS + 1) * 4);
    gm.atoms_buf.syncToDevice(gm.mtl, total * 16);
}

// --- 3D CNN Params (CPU + GPU) ---

const Conv3d = struct {
    in_ch: usize,
    out_ch: usize,
    k: usize,
    weight: []f32,
    bias: []f32,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, in_c: usize, out_c: usize, k: usize) !Conv3d {
        var b: [192]u8 = undefined;
        const w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.weight", .{prefix}), &.{ out_c, in_c, k, k, k });
        errdefer alloc.free(w);
        const bi = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.bias", .{prefix}), &.{out_c});
        return .{ .in_ch = in_c, .out_ch = out_c, .k = k, .weight = w, .bias = bi };
    }

    fn deinit(self: *Conv3d, alloc: Allocator) void {
        alloc.free(self.weight);
        alloc.free(self.bias);
    }
};

const GpuConv3d = struct {
    w: metal_mod.GpuBuf,
    b: metal_mod.GpuBuf,
    in_ch: u32,
    out_ch: u32,

    fn upload(mtl: *const metal_mod.MetalContext, c: *const Conv3d) ?GpuConv3d {
        const w = mtl.uploadF32(c.weight) orelse return null;
        const b = mtl.uploadF32(c.bias) orelse {
            w.deinit();
            return null;
        };
        return .{ .w = w, .b = b, .in_ch = @intCast(c.in_ch), .out_ch = @intCast(c.out_ch) };
    }

    fn deinit(self: *GpuConv3d) void {
        self.w.deinit();
        self.b.deinit();
    }
};

const BatchNorm3d = struct {
    ch: usize,
    scale: []f32,
    shift: []f32,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, ch: usize) !BatchNorm3d {
        var b: [192]u8 = undefined;
        const w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.weight", .{prefix}), &.{ch});
        defer alloc.free(w);
        const bi = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.bias", .{prefix}), &.{ch});
        defer alloc.free(bi);
        const rm = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.running_mean", .{prefix}), &.{ch});
        defer alloc.free(rm);
        const rv = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.running_var", .{prefix}), &.{ch});
        defer alloc.free(rv);

        const scale = try alloc.alloc(f32, ch);
        errdefer alloc.free(scale);
        const shift = try alloc.alloc(f32, ch);
        for (0..ch) |c| {
            const sc: f32 = @floatCast(@as(f64, w[c]) / @sqrt(@as(f64, rv[c]) + 1e-5));
            scale[c] = sc;
            shift[c] = @floatCast(@as(f64, bi[c]) - @as(f64, rm[c]) * @as(f64, sc));
        }
        return .{ .ch = ch, .scale = scale, .shift = shift };
    }

    fn deinit(self: *BatchNorm3d, alloc: Allocator) void {
        alloc.free(self.scale);
        alloc.free(self.shift);
    }
};

const GpuBn = struct {
    scale: metal_mod.GpuBuf,
    shift: metal_mod.GpuBuf,

    fn upload(mtl: *const metal_mod.MetalContext, bn: *const BatchNorm3d) ?GpuBn {
        const sc = mtl.uploadF32(bn.scale) orelse return null;
        const sh = mtl.uploadF32(bn.shift) orelse {
            sc.deinit();
            return null;
        };
        return .{ .scale = sc, .shift = sh };
    }

    fn deinit(self: *GpuBn) void {
        self.scale.deinit();
        self.shift.deinit();
    }
};

const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []f32,
    bias: []f32,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, in_d: usize, out_d: usize) !Linear {
        var b: [192]u8 = undefined;
        const w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.weight", .{prefix}), &.{ out_d, in_d });
        errdefer alloc.free(w);
        const bi = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.bias", .{prefix}), &.{out_d});
        return .{ .in_dim = in_d, .out_dim = out_d, .weight = w, .bias = bi };
    }

    fn deinit(self: *Linear, alloc: Allocator) void {
        alloc.free(self.weight);
        alloc.free(self.bias);
    }
};

const GpuLinear = struct {
    w: metal_mod.GpuBuf,
    b: metal_mod.GpuBuf,
    in_dim: u32,

    fn upload(mtl: *const metal_mod.MetalContext, l: *const Linear) ?GpuLinear {
        const w = mtl.uploadF32(l.weight) orelse return null;
        const b = mtl.uploadF32(l.bias) orelse {
            w.deinit();
            return null;
        };
        return .{ .w = w, .b = b, .in_dim = @intCast(l.in_dim) };
    }

    fn deinit(self: *GpuLinear) void {
        self.w.deinit();
        self.b.deinit();
    }
};

// --- CPU reference kernels ---

fn avgPool2x2x2(in: []const f32, out: []f32, ch: usize, s: usize) void {
    const os = s / 2;
    const s2 = s * s;
    const os2 = os * os;
    for (0..ch) |c| {
        const ic = in[c * s * s2 ..][0 .. s * s2];
        const oc = out[c * os * os2 ..][0 .. os * os2];
        for (0..os) |d| {
            const d0 = d * 2;
            for (0..os) |h| {
                const h0 = h * 2;
                for (0..os) |w| {
                    const w0 = w * 2;
                    const sum =
                        ic[(d0 * s + h0) * s + w0] + ic[(d0 * s + h0) * s + w0 + 1] +
                        ic[(d0 * s + h0 + 1) * s + w0] + ic[(d0 * s + h0 + 1) * s + w0 + 1] +
                        ic[((d0 + 1) * s + h0) * s + w0] + ic[((d0 + 1) * s + h0) * s + w0 + 1] +
                        ic[((d0 + 1) * s + h0 + 1) * s + w0] + ic[((d0 + 1) * s + h0 + 1) * s + w0 + 1];
                    oc[(d * os + h) * os + w] = sum * 0.125;
                }
            }
        }
    }
}

fn maxPool2x2x2(in: []const f32, out: []f32, ch: usize, s: usize) void {
    const os = s / 2;
    const s2 = s * s;
    const os2 = os * os;
    for (0..ch) |c| {
        const ic = in[c * s * s2 ..][0 .. s * s2];
        const oc = out[c * os * os2 ..][0 .. os * os2];
        for (0..os) |d| {
            const d0 = d * 2;
            for (0..os) |h| {
                const h0 = h * 2;
                for (0..os) |w| {
                    const w0 = w * 2;
                    var mx = ic[(d0 * s + h0) * s + w0];
                    mx = @max(mx, ic[(d0 * s + h0) * s + w0 + 1]);
                    mx = @max(mx, ic[(d0 * s + h0 + 1) * s + w0]);
                    mx = @max(mx, ic[(d0 * s + h0 + 1) * s + w0 + 1]);
                    mx = @max(mx, ic[((d0 + 1) * s + h0) * s + w0]);
                    mx = @max(mx, ic[((d0 + 1) * s + h0) * s + w0 + 1]);
                    mx = @max(mx, ic[((d0 + 1) * s + h0 + 1) * s + w0]);
                    mx = @max(mx, ic[((d0 + 1) * s + h0 + 1) * s + w0 + 1]);
                    oc[(d * os + h) * os + w] = mx;
                }
            }
        }
    }
}

fn conv3dRelu(conv: *const Conv3d, in: []const f32, out: []f32, s: usize) void {
    const s3 = s * s * s;
    const oc_n = conv.out_ch;
    const ic_n = conv.in_ch;
    if (conv.k == 1) {
        for (0..oc_n) |oc| {
            const orow = out[oc * s3 ..][0..s3];
            @memset(orow, conv.bias[oc]);
            const wrow = conv.weight[oc * ic_n ..][0..ic_n];
            for (0..ic_n) |ic| {
                const wv = wrow[ic];
                if (wv == 0.0) continue;
                const irow = in[ic * s3 ..][0..s3];
                const V = 8;
                const wvec: @Vector(V, f32) = @splat(wv);
                var p: usize = 0;
                while (p + V <= s3) : (p += V) {
                    const ov: @Vector(V, f32) = orow[p..][0..V].*;
                    const iv: @Vector(V, f32) = irow[p..][0..V].*;
                    orow[p..][0..V].* = @mulAdd(@Vector(V, f32), iv, wvec, ov);
                }
                while (p < s3) : (p += 1) orow[p] += irow[p] * wv;
            }
            for (orow) |*v| if (v.* < 0.0) {
                v.* = 0.0;
            };
        }
        return;
    }
    for (0..oc_n) |oc| {
        const orow = out[oc * s3 ..][0..s3];
        @memset(orow, conv.bias[oc]);
        const w_oc = conv.weight[oc * ic_n * 27 ..][0 .. ic_n * 27];
        for (0..ic_n) |ic| {
            const i_ic = in[ic * s3 ..][0..s3];
            const w_ic = w_oc[ic * 27 ..][0..27];
            for (0..3) |kd| {
                const d_lo: usize = if (kd == 0) 1 else 0;
                const d_hi: usize = if (kd == 2) s - 1 else s;
                const d_off: isize = @as(isize, @intCast(kd)) - 1;
                for (0..3) |kh| {
                    const h_lo: usize = if (kh == 0) 1 else 0;
                    const h_hi: usize = if (kh == 2) s - 1 else s;
                    const h_off: isize = @as(isize, @intCast(kh)) - 1;
                    for (0..3) |kw| {
                        const wv = w_ic[kd * 9 + kh * 3 + kw];
                        if (wv == 0.0) continue;
                        const w_lo: usize = if (kw == 0) 1 else 0;
                        const w_hi: usize = if (kw == 2) s - 1 else s;
                        const w_off: isize = @as(isize, @intCast(kw)) - 1;
                        for (d_lo..d_hi) |od| {
                            const id: usize = @intCast(@as(isize, @intCast(od)) + d_off);
                            for (h_lo..h_hi) |oh| {
                                const ih: usize = @intCast(@as(isize, @intCast(oh)) + h_off);
                                const o_base = (od * s + oh) * s;
                                const i_base = (id * s + ih) * s;
                                var ow = w_lo;
                                while (ow < w_hi) : (ow += 1) {
                                    const iw: usize = @intCast(@as(isize, @intCast(ow)) + w_off);
                                    orow[o_base + ow] = @mulAdd(f32, i_ic[i_base + iw], wv, orow[o_base + ow]);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (orow) |*v| if (v.* < 0.0) {
            v.* = 0.0;
        };
    }
}

fn applyBatchNorm(bn: *const BatchNorm3d, x: []const f32, out: []f32, s: usize) void {
    const s3 = s * s * s;
    for (0..bn.ch) |c| {
        const sc = bn.scale[c];
        const sh = bn.shift[c];
        const src = x[c * s3 ..][0..s3];
        const dst = out[c * s3 ..][0..s3];
        for (0..s3) |p| dst[p] = src[p] * sc + sh;
    }
}

fn linearForward(lin: *const Linear, x: []const f32, out: []f32) void {
    const k = lin.in_dim;
    for (0..lin.out_dim) |c| {
        const wr = lin.weight[c * k ..][0..k];
        const V = 8;
        var sum_v: @Vector(V, f32) = @splat(0.0);
        var i: usize = 0;
        while (i + V <= k) : (i += V) {
            const va: @Vector(V, f32) = x[i..][0..V].*;
            const vb: @Vector(V, f32) = wr[i..][0..V].*;
            sum_v = @mulAdd(@Vector(V, f32), va, vb, sum_v);
        }
        var acc: f32 = @reduce(.Add, sum_v);
        while (i < k) : (i += 1) acc += x[i] * wr[i];
        out[c] = acc + lin.bias[c];
    }
}

fn poseProbFromLogits(logits: [2]f32) f32 {
    const m = @max(logits[0], logits[1]);
    const e0 = @exp(logits[0] - m);
    const e1 = @exp(logits[1] - m);
    return e1 / (e0 + e1);
}

// --- Model structs ---

const GpuDefault2018 = struct {
    c1: GpuConv3d,
    c2: GpuConv3d,
    c3: GpuConv3d,
    c4: GpuConv3d,
    c5: GpuConv3d,
    pose: GpuLinear,
    affinity: GpuLinear,

    fn upload(mtl: *const metal_mod.MetalContext, m: *const Default2018Model) ?GpuDefault2018 {
        return .{
            .c1 = GpuConv3d.upload(mtl, &m.c1) orelse return null,
            .c2 = GpuConv3d.upload(mtl, &m.c2) orelse return null,
            .c3 = GpuConv3d.upload(mtl, &m.c3) orelse return null,
            .c4 = GpuConv3d.upload(mtl, &m.c4) orelse return null,
            .c5 = GpuConv3d.upload(mtl, &m.c5) orelse return null,
            .pose = GpuLinear.upload(mtl, &m.pose) orelse return null,
            .affinity = GpuLinear.upload(mtl, &m.affinity) orelse return null,
        };
    }

    fn deinit(self: *GpuDefault2018) void {
        self.c1.deinit();
        self.c2.deinit();
        self.c3.deinit();
        self.c4.deinit();
        self.c5.deinit();
        self.pose.deinit();
        self.affinity.deinit();
    }

    fn encode(self: *const GpuDefault2018, gm: *const mg_mod.GninaMetal, enc: metal_mod.Encoder, out_idx: u32) void {
        gm.encPool(enc, false, gm.grid_buf, gm.d24_a, 28, 48);
        gm.encConv3(enc, gm.d24_a, self.c1.w, self.c1.b, null, null, gm.d24_b, 28, 32, 24, 0);
        gm.encConv1(enc, gm.d24_b, self.c2.w, self.c2.b, gm.d24_a, 32, 32, 24, 0);
        gm.encPool(enc, false, gm.d24_a, gm.d12_a, 32, 24);
        gm.encConv3(enc, gm.d12_a, self.c3.w, self.c3.b, null, null, gm.d12_b, 32, 64, 12, 0);
        gm.encConv1(enc, gm.d12_b, self.c4.w, self.c4.b, gm.d12_a, 64, 64, 12, 0);
        gm.encPool(enc, false, gm.d12_a, gm.d6_a, 64, 12);
        gm.encConv3(enc, gm.d6_a, self.c5.w, self.c5.b, null, null, gm.d6_b, 64, 128, 6, 0);
        gm.encHeads(enc, gm.d6_b, self.pose.w, self.pose.b, self.affinity.w, self.affinity.b, 128 * 6 * 6 * 6, out_idx);
    }
};

const Default2018Model = struct {
    c1: Conv3d,
    c2: Conv3d,
    c3: Conv3d,
    c4: Conv3d,
    c5: Conv3d,
    pose: Linear,
    affinity: Linear,
    gpu: ?GpuDefault2018 = null,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator) !Default2018Model {
        return .{
            .c1 = try Conv3d.load(st, alloc, "unit1_conv", 28, 32, 3),
            .c2 = try Conv3d.load(st, alloc, "unit2_conv", 32, 32, 1),
            .c3 = try Conv3d.load(st, alloc, "unit3_conv", 32, 64, 3),
            .c4 = try Conv3d.load(st, alloc, "unit4_conv", 64, 64, 1),
            .c5 = try Conv3d.load(st, alloc, "unit5_conv", 64, 128, 3),
            .pose = try Linear.load(st, alloc, "pose_output", 128 * 6 * 6 * 6, 2),
            .affinity = try Linear.load(st, alloc, "affinity_output", 128 * 6 * 6 * 6, 1),
        };
    }

    fn deinit(self: *Default2018Model, alloc: Allocator) void {
        if (self.gpu) |*g| g.deinit();
        self.c1.deinit(alloc);
        self.c2.deinit(alloc);
        self.c3.deinit(alloc);
        self.c4.deinit(alloc);
        self.c5.deinit(alloc);
        self.pose.deinit(alloc);
        self.affinity.deinit(alloc);
    }

    fn score(self: *const Default2018Model, alloc: Allocator, grid: []const f32) !ScoreResult {
        const b24_a = try alloc.alloc(f32, 32 * 24 * 24 * 24);
        defer alloc.free(b24_a);
        const b24_b = try alloc.alloc(f32, 32 * 24 * 24 * 24);
        defer alloc.free(b24_b);
        const b12_a = try alloc.alloc(f32, 64 * 12 * 12 * 12);
        defer alloc.free(b12_a);
        const b12_b = try alloc.alloc(f32, 64 * 12 * 12 * 12);
        defer alloc.free(b12_b);
        const b6_in = try alloc.alloc(f32, 64 * 6 * 6 * 6);
        defer alloc.free(b6_in);
        const b6 = try alloc.alloc(f32, 128 * 6 * 6 * 6);
        defer alloc.free(b6);

        avgPool2x2x2(grid, b24_a, 28, 48);
        conv3dRelu(&self.c1, b24_a[0 .. 28 * 24 * 24 * 24], b24_b, 24);
        conv3dRelu(&self.c2, b24_b, b24_a, 24);
        avgPool2x2x2(b24_a, b12_a[0 .. 32 * 12 * 12 * 12], 32, 24);
        conv3dRelu(&self.c3, b12_a[0 .. 32 * 12 * 12 * 12], b12_b, 12);
        conv3dRelu(&self.c4, b12_b, b12_a, 12);
        avgPool2x2x2(b12_a, b6_in, 64, 12);
        conv3dRelu(&self.c5, b6_in, b6, 6);

        var pose_logits: [2]f32 = undefined;
        var aff: [1]f32 = undefined;
        linearForward(&self.pose, b6, &pose_logits);
        linearForward(&self.affinity, b6, &aff);
        return .{ .cnn_score = poseProbFromLogits(pose_logits), .cnn_affinity = aff[0] };
    }
};

const DenseBlockParams = struct {
    bns: [4]BatchNorm3d,
    convs: [4]Conv3d,
    in_ch: usize,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, lvl: usize, in_ch: usize) !DenseBlockParams {
        var b: [192]u8 = undefined;
        var db: DenseBlockParams = undefined;
        db.in_ch = in_ch;
        var cur = in_ch;
        for (0..4) |k| {
            db.bns[k] = try BatchNorm3d.load(st, alloc, try std.fmt.bufPrint(&b, "dense_block_{d}.data_enc_level{d}_batchnorm_conv{d}", .{ lvl, lvl, k }), cur);
            db.convs[k] = try Conv3d.load(st, alloc, try std.fmt.bufPrint(&b, "dense_block_{d}.data_enc_level{d}_conv{d}", .{ lvl, lvl, k }), cur, 16, 3);
            cur += 16;
        }
        return db;
    }

    fn deinit(self: *DenseBlockParams, alloc: Allocator) void {
        for (&self.bns) |*bn| bn.deinit(alloc);
        for (&self.convs) |*c| c.deinit(alloc);
    }

    fn run(self: *const DenseBlockParams, alloc: Allocator, buf: []f32, s: usize) !void {
        const s3 = s * s * s;
        var cur = self.in_ch;
        const norm_tmp = try alloc.alloc(f32, (self.in_ch + 48) * s3);
        defer alloc.free(norm_tmp);
        for (0..4) |k| {
            const x = buf[0 .. cur * s3];
            const nx = norm_tmp[0 .. cur * s3];
            applyBatchNorm(&self.bns[k], x, nx, s);
            const dst = buf[cur * s3 ..][0 .. 16 * s3];
            conv3dRelu(&self.convs[k], nx, dst, s);
            cur += 16;
        }
    }
};

const GpuDenseBlock = struct {
    bns: [4]GpuBn,
    convs: [4]GpuConv3d,
    in_ch: u32,

    fn upload(mtl: *const metal_mod.MetalContext, db: *const DenseBlockParams) ?GpuDenseBlock {
        var gd: GpuDenseBlock = undefined;
        gd.in_ch = @intCast(db.in_ch);
        for (0..4) |k| {
            gd.bns[k] = GpuBn.upload(mtl, &db.bns[k]) orelse return null;
            gd.convs[k] = GpuConv3d.upload(mtl, &db.convs[k]) orelse return null;
        }
        return gd;
    }

    fn deinit(self: *GpuDenseBlock) void {
        for (&self.bns) |*bn| bn.deinit();
        for (&self.convs) |*c| c.deinit();
    }

    fn encode(self: *const GpuDenseBlock, gm: *const mg_mod.GninaMetal, enc: metal_mod.Encoder, buf: metal_mod.GpuBuf, s: u32) void {
        var cur: u32 = self.in_ch;
        for (0..4) |k| {
            // Fused pre-activation BatchNorm3d + Conv3d(3x3x3) + ReLU + zero-copy concat into buf[cur..]
            gm.encConv3(enc, buf, self.convs[k].w, self.convs[k].b, self.bns[k].scale, self.bns[k].shift, buf, cur, 16, s, cur);
            cur += 16;
        }
    }
};

const GpuDense = struct {
    init_conv: GpuConv3d,
    blocks: [3]GpuDenseBlock,
    bottleneck0: GpuConv3d,
    bottleneck1: GpuConv3d,
    pose: GpuLinear,
    affinity: GpuLinear,

    fn upload(mtl: *const metal_mod.MetalContext, m: *const DenseModel) ?GpuDense {
        return .{
            .init_conv = GpuConv3d.upload(mtl, &m.init_conv) orelse return null,
            .blocks = .{
                GpuDenseBlock.upload(mtl, &m.blocks[0]) orelse return null,
                GpuDenseBlock.upload(mtl, &m.blocks[1]) orelse return null,
                GpuDenseBlock.upload(mtl, &m.blocks[2]) orelse return null,
            },
            .bottleneck0 = GpuConv3d.upload(mtl, &m.bottleneck0) orelse return null,
            .bottleneck1 = GpuConv3d.upload(mtl, &m.bottleneck1) orelse return null,
            .pose = GpuLinear.upload(mtl, &m.pose) orelse return null,
            .affinity = GpuLinear.upload(mtl, &m.affinity) orelse return null,
        };
    }

    fn deinit(self: *GpuDense) void {
        self.init_conv.deinit();
        for (&self.blocks) |*bl| bl.deinit();
        self.bottleneck0.deinit();
        self.bottleneck1.deinit();
        self.pose.deinit();
        self.affinity.deinit();
    }

    fn encode(self: *const GpuDense, gm: *const mg_mod.GninaMetal, enc: metal_mod.Encoder, out_idx: u32) void {
        gm.encPool(enc, true, gm.grid_buf, gm.d24_b, 28, 48);
        gm.encConv3(enc, gm.d24_b, self.init_conv.w, self.init_conv.b, null, null, gm.d24_a, 28, 32, 24, 0);
        self.blocks[0].encode(gm, enc, gm.d24_a, 24);
        gm.encConv1(enc, gm.d24_a, self.bottleneck0.w, self.bottleneck0.b, gm.d24_b, 96, 96, 24, 0);
        gm.encPool(enc, true, gm.d24_b, gm.d12_a, 96, 24);
        self.blocks[1].encode(gm, enc, gm.d12_a, 12);
        gm.encConv1(enc, gm.d12_a, self.bottleneck1.w, self.bottleneck1.b, gm.d12_b, 160, 160, 12, 0);
        gm.encPool(enc, true, gm.d12_b, gm.d6_a, 160, 12);
        self.blocks[2].encode(gm, enc, gm.d6_a, 6);
        gm.encGlobalMaxPool(enc, gm.d6_a, gm.pooled, 224, 6);
        gm.encHeads(enc, gm.pooled, self.pose.w, self.pose.b, self.affinity.w, self.affinity.b, 224, out_idx);
    }
};

const DenseModel = struct {
    init_conv: Conv3d,
    blocks: [3]DenseBlockParams,
    bottleneck0: Conv3d,
    bottleneck1: Conv3d,
    pose: Linear,
    affinity: Linear,
    gpu: ?GpuDense = null,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator) !DenseModel {
        return .{
            .init_conv = try Conv3d.load(st, alloc, "data_enc_init_conv", 28, 32, 3),
            .blocks = .{
                try DenseBlockParams.load(st, alloc, 0, 32),
                try DenseBlockParams.load(st, alloc, 1, 96),
                try DenseBlockParams.load(st, alloc, 2, 160),
            },
            .bottleneck0 = try Conv3d.load(st, alloc, "data_enc_level0_bottleneck", 96, 96, 1),
            .bottleneck1 = try Conv3d.load(st, alloc, "data_enc_level1_bottleneck", 160, 160, 1),
            .pose = try Linear.load(st, alloc, "pose_output", 224, 2),
            .affinity = try Linear.load(st, alloc, "affinity_output", 224, 1),
        };
    }

    fn deinit(self: *DenseModel, alloc: Allocator) void {
        if (self.gpu) |*g| g.deinit();
        self.init_conv.deinit(alloc);
        for (&self.blocks) |*bl| bl.deinit(alloc);
        self.bottleneck0.deinit(alloc);
        self.bottleneck1.deinit(alloc);
        self.pose.deinit(alloc);
        self.affinity.deinit(alloc);
    }

    fn score(self: *const DenseModel, alloc: Allocator, grid: []const f32) !ScoreResult {
        const s24 = 24 * 24 * 24;
        const s12 = 12 * 12 * 12;
        const s6 = 6 * 6 * 6;

        const p24 = try alloc.alloc(f32, 28 * s24);
        defer alloc.free(p24);
        maxPool2x2x2(grid, p24, 28, 48);

        const b0 = try alloc.alloc(f32, 96 * s24);
        defer alloc.free(b0);
        conv3dRelu(&self.init_conv, p24, b0[0 .. 32 * s24], 24);
        try self.blocks[0].run(alloc, b0, 24);

        const bn0 = try alloc.alloc(f32, 96 * s24);
        defer alloc.free(bn0);
        conv3dRelu(&self.bottleneck0, b0, bn0, 24);

        const b1 = try alloc.alloc(f32, 160 * s12);
        defer alloc.free(b1);
        maxPool2x2x2(bn0, b1[0 .. 96 * s12], 96, 24);
        try self.blocks[1].run(alloc, b1, 12);

        const bn1 = try alloc.alloc(f32, 160 * s12);
        defer alloc.free(bn1);
        conv3dRelu(&self.bottleneck1, b1, bn1, 12);

        const b2 = try alloc.alloc(f32, 224 * s6);
        defer alloc.free(b2);
        maxPool2x2x2(bn1, b2[0 .. 160 * s6], 160, 12);
        try self.blocks[2].run(alloc, b2, 6);

        var pooled: [224]f32 = undefined;
        for (0..224) |c| {
            const sl = b2[c * s6 ..][0..s6];
            var mx = sl[0];
            for (sl[1..]) |v| if (v > mx) {
                mx = v;
            };
            pooled[c] = mx;
        }
        var pose_logits: [2]f32 = undefined;
        var aff: [1]f32 = undefined;
        linearForward(&self.pose, &pooled, &pose_logits);
        linearForward(&self.affinity, &pooled, &aff);
        return .{ .cnn_score = poseProbFromLogits(pose_logits), .cnn_affinity = aff[0] };
    }
};

pub const GninaModel = union(enum) {
    default2018: Default2018Model,
    dense: DenseModel,

    pub fn load(allocator: Allocator, path: []const u8) !GninaModel {
        var st = try st_mod.SafeTensors.open(allocator, path);
        defer st.deinit();
        if (st.has("data_enc_init_conv.weight")) {
            return .{ .dense = try DenseModel.load(&st, allocator) };
        }
        return .{ .default2018 = try Default2018Model.load(&st, allocator) };
    }

    pub fn uploadGpu(self: *GninaModel, mtl: *const metal_mod.MetalContext) bool {
        switch (self.*) {
            .default2018 => |*m| {
                m.gpu = GpuDefault2018.upload(mtl, m);
                return m.gpu != null;
            },
            .dense => |*m| {
                m.gpu = GpuDense.upload(mtl, m);
                return m.gpu != null;
            },
        }
    }

    pub fn encodeGpu(self: *const GninaModel, gm: *const mg_mod.GninaMetal, enc: metal_mod.Encoder, out_idx: u32) void {
        switch (self.*) {
            .default2018 => |*m| m.gpu.?.encode(gm, enc, out_idx),
            .dense => |*m| m.gpu.?.encode(gm, enc, out_idx),
        }
    }

    pub fn deinit(self: *GninaModel, allocator: Allocator) void {
        switch (self.*) {
            .default2018 => |*m| m.deinit(allocator),
            .dense => |*m| m.deinit(allocator),
        }
    }

    pub fn scoreGrid(self: *const GninaModel, allocator: Allocator, grid: []const f32) !ScoreResult {
        return switch (self.*) {
            .default2018 => |*m| try m.score(allocator, grid),
            .dense => |*m| try m.score(allocator, grid),
        };
    }
};

pub const GninaEnsemble = struct {
    allocator: Allocator,
    models: []GninaModel,
    gpu: ?mg_mod.GninaMetal = null,

    pub fn load(allocator: Allocator, weights_dir: []const u8, cnn_name: []const u8) !GninaEnsemble {
        return try loadWithMetal(allocator, weights_dir, cnn_name, null);
    }

    pub fn loadWithMetal(
        allocator: Allocator,
        weights_dir: []const u8,
        cnn_name: []const u8,
        metal: ?*const metal_mod.MetalContext,
    ) !GninaEnsemble {
        var names_list: std.ArrayList([]const u8) = .empty;
        defer names_list.deinit(allocator);
        if (std.mem.eql(u8, cnn_name, "default")) {
            for (DEFAULT_ENSEMBLE) |n| try names_list.append(allocator, n);
        } else {
            try names_list.append(allocator, cnn_name);
        }
        const models = try allocator.alloc(GninaModel, names_list.items.len);
        var loaded: usize = 0;
        errdefer {
            for (0..loaded) |i| models[i].deinit(allocator);
            allocator.free(models);
        }
        for (names_list.items, 0..) |nm, i| {
            const p = try std.fmt.allocPrint(allocator, "{s}/{s}.safetensors", .{ weights_dir, nm });
            defer allocator.free(p);
            models[i] = try GninaModel.load(allocator, p);
            loaded = i + 1;
        }
        var gm_opt: ?mg_mod.GninaMetal = null;
        if (metal) |mtl| {
            if (mg_mod.GninaMetal.init(mtl)) |gm| {
                var all_ok = true;
                for (models) |*m| {
                    if (!m.uploadGpu(mtl)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    gm_opt = gm;
                } else {
                    var tmp = gm;
                    tmp.deinit();
                }
            }
        }
        return .{ .allocator = allocator, .models = models, .gpu = gm_opt };
    }

    pub fn deinit(self: *GninaEnsemble) void {
        if (self.gpu) |*g| g.deinit();
        for (self.models) |*m| m.deinit(self.allocator);
        self.allocator.free(self.models);
        self.* = undefined;
    }

    fn aggregateOutPair(self: *const GninaEnsemble, out_pair: []const f32) ScoreResult {
        var sum_score: f64 = 0.0;
        var sum_aff: f64 = 0.0;
        var sum_aff2: f64 = 0.0;
        for (0..self.models.len) |i| {
            const sc = out_pair[i * 2 + 0];
            const af = out_pair[i * 2 + 1];
            sum_score += sc;
            sum_aff += af;
            sum_aff2 += @as(f64, af) * @as(f64, af);
        }
        const n: f64 = @floatFromInt(self.models.len);
        const mean_score = sum_score / n;
        const mean_aff = sum_aff / n;
        const var_aff = @max(0.0, sum_aff2 / n - mean_aff * mean_aff);
        return .{
            .cnn_score = @floatCast(mean_score),
            .cnn_affinity = @floatCast(mean_aff),
            .cnn_variance = @floatCast(var_aff),
        };
    }

    /// Score a prebuilt `[28, 48, 48, 48]` grid (single-CB GPU when enabled, else CPU).
    pub fn scoreGrid(self: *const GninaEnsemble, allocator: Allocator, grid: []const f32) !ScoreResult {
        if (self.gpu) |*gm| {
            const pool = metal_mod.MetalContext.withPoolPush();
            defer metal_mod.MetalContext.withPoolPop(pool);
            gm.grid_buf.uploadSliceF32(gm.mtl, grid[0..GRID_TOTAL]);
            const enc = gm.mtl.beginEncoder() orelse return error.MetalEncodeFailed;
            for (self.models, 0..) |*m, i| {
                m.encodeGpu(gm, enc, @intCast(i));
            }
            enc.endAndWait();
            gm.out_pair.syncToHost(gm.mtl, self.models.len * 2 * 4);
            return self.aggregateOutPair(gm.out_pair.sliceF32());
        }
        var sum_score: f64 = 0.0;
        var sum_aff: f64 = 0.0;
        var sum_aff2: f64 = 0.0;
        for (self.models) |*m| {
            const r = try m.scoreGrid(allocator, grid);
            sum_score += r.cnn_score;
            sum_aff += r.cnn_affinity;
            sum_aff2 += @as(f64, r.cnn_affinity) * @as(f64, r.cnn_affinity);
        }
        const n: f64 = @floatFromInt(self.models.len);
        const mean_score = sum_score / n;
        const mean_aff = sum_aff / n;
        const var_aff = @max(0.0, sum_aff2 / n - mean_aff * mean_aff);
        return .{
            .cnn_score = @floatCast(mean_score),
            .cnn_affinity = @floatCast(mean_aff),
            .cnn_variance = @floatCast(var_aff),
        };
    }

    /// End-to-end gridding + ensemble inference (single Metal command buffer when GPU enabled!).
    pub fn scoreComplex(
        self: *GninaEnsemble,
        allocator: Allocator,
        rec_atoms: []const pdb_io.ProteinAtom,
        lig_mol: *const zchem.mol.Mol,
        lig_coords: []const pdb_io.Vec3,
        lig_xs: []const vina_types.XsType,
    ) !ScoreResult {
        if (self.gpu) |*gm| {
            const pool = metal_mod.MetalContext.withPoolPush();
            defer metal_mod.MetalContext.withPoolPop(pool);
            const center = computeCenter(lig_coords, null);
            try packAtomsForGpu(allocator, gm, rec_atoms, lig_mol, lig_coords, lig_xs, center);
            const half = GRID_SIZE_ANG * 0.5;
            const enc = gm.mtl.beginEncoder() orelse return error.MetalEncodeFailed;
            gm.encGridSplat(enc, center[0] - half, center[1] - half, center[2] - half, GRID_RES, GRID_DIM, NUM_CHANNELS);
            for (self.models, 0..) |*m, i| {
                m.encodeGpu(gm, enc, @intCast(i));
            }
            enc.endAndWait();
            gm.out_pair.syncToHost(gm.mtl, self.models.len * 2 * 4);
            return self.aggregateOutPair(gm.out_pair.sliceF32());
        }
        const grid = try allocator.alloc(f32, GRID_TOTAL);
        defer allocator.free(grid);
        buildGrid(grid, rec_atoms, lig_mol, lig_coords, lig_xs, null);
        return try self.scoreGrid(allocator, grid);
    }
};

test "gnina grid bounds and gaussian-quadratic continuity" {
    const cross_q = (Q_A * 1.0 + Q_B) * 1.0 + Q_C;
    const cross_g = @exp(@as(f32, -2.0));
    try std.testing.expectApproxEqAbs(cross_g, cross_q, 1e-6);
    const end_q = (Q_A * 1.5 + Q_B) * 1.5 + Q_C;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), end_q, 1e-6);
}
