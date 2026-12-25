//! GPU-resident Apple Metal compute backend for GNINA 3D CNN pose & affinity scoring.
//!
//! Shares `metal_matcha.MetalContext` (single `MTLDevice` and `MTLCommandQueue` across
//! ESM2-35M, Matcha, and GNINA). Features:
//!   - Deterministic zero-atomic GPU `[28, 48, 48, 48]` Gaussian-quadratic atomic density grid
//!   - Pre-uploaded GPU weights & reusable activation scratch buffers
//!   - Fused pre-activation BatchNorm3d + Conv3d(3x3x3) + ReLU + zero-copy DenseNet channel concat
//!   - Entire 5-model `default` ensemble (+ grid generation) encoded in a SINGLE `MTLCommandBuffer`

const std = @import("std");
const metal_mod = @import("metal_matcha.zig");

pub const enabled = metal_mod.enabled;
const Id = *anyopaque;

const gnina_msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct GridParams {
    \\    float ox;
    \\    float oy;
    \\    float oz;
    \\    float res;
    \\    uint dim;
    \\    uint n_ch;
    \\};
    \\
    \\// Deterministic zero-atomic 3D Gaussian + C1-quadratic atomic density grid builder.
    \\// atoms: float4(ax, ay, az, ar) grouped by channel; ch_offsets[ch..ch+1] gives slice.
    \\kernel void grid_splat(
    \\    device const float4* atoms [[buffer(0)]],
    \\    device const uint* ch_offsets [[buffer(1)]],
    \\    device float* grid [[buffer(2)]],
    \\    constant GridParams& p [[buffer(3)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint k = gid.x;
    \\    uint j = gid.y;
    \\    uint ic = gid.z; // ic = ch * dim + i
    \\    if (k >= p.dim || j >= p.dim || ic >= p.n_ch * p.dim) return;
    \\    uint ch = ic / p.dim;
    \\    uint i = ic - ch * p.dim;
    \\    uint a0 = ch_offsets[ch];
    \\    uint a1 = ch_offsets[ch + 1];
    \\    uint out_idx = (ic * p.dim + j) * p.dim + k;
    \\    if (a0 == a1) {
    \\        grid[out_idx] = 0.0f;
    \\        return;
    \\    }
    \\    float gx = p.ox + float(i) * p.res;
    \\    float gy = p.oy + float(j) * p.res;
    \\    float gz = p.oz + float(k) * p.res;
    \\    const float Q_A = 0.5413411329464509f;
    \\    const float Q_B = -1.6240233988393528f;
    \\    const float Q_C = 1.2180175491295146f;
    \\    float sum = 0.0f;
    \\    for (uint a = a0; a < a1; ++a) {
    \\        float4 at = atoms[a];
    \\        float dx = gx - at.x;
    \\        float dy = gy - at.y;
    \\        float dz = gz - at.z;
    \\        float ar = at.w;
    \\        float max_r = ar * 1.5f;
    \\        float d2 = dx * dx + dy * dy + dz * dz;
    \\        if (d2 > max_r * max_r) continue;
    \\        float inv_ar = 1.0f / ar;
    \\        float dist = sqrt(d2);
    \\        if (dist <= ar) {
    \\            sum += exp(-2.0f * d2 * inv_ar * inv_ar);
    \\        } else {
    \\            float dr = dist * inv_ar;
    \\            float q = (Q_A * dr + Q_B) * dr + Q_C;
    \\            if (q > 0.0f) sum += q;
    \\        }
    \\    }
    \\    grid[out_idx] = sum;
    \\}
    \\
    \\struct PoolParams {
    \\    uint ch;
    \\    uint s;
    \\};
    \\
    \\kernel void avg_pool3d_2(
    \\    device const float* in [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant PoolParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint os = p.s >> 1;
    \\    uint w = gid.x;
    \\    uint h = gid.y;
    \\    uint cd = gid.z; // c * os + d
    \\    if (w >= os || h >= os || cd >= p.ch * os) return;
    \\    uint c = cd / os;
    \\    uint d = cd - c * os;
    \\    uint s = p.s;
    \\    uint d0 = d << 1;
    \\    uint h0 = h << 1;
    \\    uint w0 = w << 1;
    \\    device const float* ic = in + c * s * s * s;
    \\    float sum =
    \\        ic[(d0 * s + h0) * s + w0] + ic[(d0 * s + h0) * s + w0 + 1] +
    \\        ic[(d0 * s + h0 + 1) * s + w0] + ic[(d0 * s + h0 + 1) * s + w0 + 1] +
    \\        ic[((d0 + 1) * s + h0) * s + w0] + ic[((d0 + 1) * s + h0) * s + w0 + 1] +
    \\        ic[((d0 + 1) * s + h0 + 1) * s + w0] + ic[((d0 + 1) * s + h0 + 1) * s + w0 + 1];
    \\    out[(cd * os + h) * os + w] = sum * 0.125f;
    \\}
    \\
    \\kernel void max_pool3d_2(
    \\    device const float* in [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant PoolParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint os = p.s >> 1;
    \\    uint w = gid.x;
    \\    uint h = gid.y;
    \\    uint cd = gid.z;
    \\    if (w >= os || h >= os || cd >= p.ch * os) return;
    \\    uint c = cd / os;
    \\    uint d = cd - c * os;
    \\    uint s = p.s;
    \\    uint d0 = d << 1;
    \\    uint h0 = h << 1;
    \\    uint w0 = w << 1;
    \\    device const float* ic = in + c * s * s * s;
    \\    float mx = ic[(d0 * s + h0) * s + w0];
    \\    mx = max(mx, ic[(d0 * s + h0) * s + w0 + 1]);
    \\    mx = max(mx, ic[(d0 * s + h0 + 1) * s + w0]);
    \\    mx = max(mx, ic[(d0 * s + h0 + 1) * s + w0 + 1]);
    \\    mx = max(mx, ic[((d0 + 1) * s + h0) * s + w0]);
    \\    mx = max(mx, ic[((d0 + 1) * s + h0) * s + w0 + 1]);
    \\    mx = max(mx, ic[((d0 + 1) * s + h0 + 1) * s + w0]);
    \\    mx = max(mx, ic[((d0 + 1) * s + h0 + 1) * s + w0 + 1]);
    \\    out[(cd * os + h) * os + w] = mx;
    \\}
    \\
    \\struct ConvParams {
    \\    uint in_ch;
    \\    uint out_ch;
    \\    uint s;
    \\    uint out_ch_off; // for zero-copy DenseNet channel concat
    \\    uint has_bn;
    \\};
    \\
    \\// 3x3x3 pad=1 stride=1 Conv3d + optional fused pre-activation BatchNorm3d + bias + ReLU
    \\kernel void conv3d_k3_relu(
    \\    device const float* in [[buffer(0)]],
    \\    device const float* weight [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device const float* bn_scale [[buffer(3)]],
    \\    device const float* bn_shift [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    constant ConvParams& p [[buffer(6)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint s = p.s;
    \\    uint ow = gid.x;
    \\    uint oh = gid.y;
    \\    uint ocd = gid.z; // oc * s + od
    \\    if (ow >= s || oh >= s || ocd >= p.out_ch * s) return;
    \\    uint oc = ocd / s;
    \\    uint od = ocd - oc * s;
    \\    uint s2 = s * s;
    \\    uint s3 = s * s2;
    \\
    \\    float acc = bias[oc];
    \\    device const float* w_oc = weight + oc * p.in_ch * 27;
    \\    int id0 = int(od) - 1;
    \\    int ih0 = int(oh) - 1;
    \\    int iw0 = int(ow) - 1;
    \\
    \\    for (uint ic = 0; ic < p.in_ch; ++ic) {
    \\        device const float* i_ic = in + ic * s3;
    \\        device const float* w_ic = w_oc + ic * 27;
    \\        float sum_c = 0.0f;
    \\        if (p.has_bn) {
    \\            float sc = bn_scale[ic];
    \\            float sh = bn_shift[ic];
    \\            for (int kd = 0; kd < 3; ++kd) {
    \\                int id = id0 + kd;
    \\                if (id < 0 || id >= int(s)) continue;
    \\                uint d_base = uint(id) * s2;
    \\                for (int kh = 0; kh < 3; ++kh) {
    \\                    int ih = ih0 + kh;
    \\                    if (ih < 0 || ih >= int(s)) continue;
    \\                    uint h_base = d_base + uint(ih) * s;
    \\                    uint wk_base = uint(kd * 9 + kh * 3);
    \\                    for (int kw = 0; kw < 3; ++kw) {
    \\                        int iw = iw0 + kw;
    \\                        if (iw < 0 || iw >= int(s)) continue;
    \\                        float xv = fma(i_ic[h_base + uint(iw)], sc, sh);
    \\                        sum_c = fma(xv, w_ic[wk_base + uint(kw)], sum_c);
    \\                    }
    \\                }
    \\            }
    \\        } else {
    \\            for (int kd = 0; kd < 3; ++kd) {
    \\                int id = id0 + kd;
    \\                if (id < 0 || id >= int(s)) continue;
    \\                uint d_base = uint(id) * s2;
    \\                for (int kh = 0; kh < 3; ++kh) {
    \\                    int ih = ih0 + kh;
    \\                    if (ih < 0 || ih >= int(s)) continue;
    \\                    uint h_base = d_base + uint(ih) * s;
    \\                    uint wk_base = uint(kd * 9 + kh * 3);
    \\                    for (int kw = 0; kw < 3; ++kw) {
    \\                        int iw = iw0 + kw;
    \\                        if (iw < 0 || iw >= int(s)) continue;
    \\                        sum_c = fma(i_ic[h_base + uint(iw)], w_ic[wk_base + uint(kw)], sum_c);
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        acc += sum_c;
    \\    }
    \\    uint out_idx = (((p.out_ch_off + oc) * s + od) * s + oh) * s + ow;
    \\    out[out_idx] = acc > 0.0f ? acc : 0.0f;
    \\}
    \\
    \\// 1x1x1 stride=1 Conv3d + bias + ReLU
    \\kernel void conv3d_k1_relu(
    \\    device const float* in [[buffer(0)]],
    \\    device const float* weight [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant ConvParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint s3 = p.s * p.s * p.s;
    \\    uint vox = gid.x;
    \\    uint oc = gid.y;
    \\    if (vox >= s3 || oc >= p.out_ch) return;
    \\    float acc = bias[oc];
    \\    device const float* w_oc = weight + oc * p.in_ch;
    \\    for (uint ic = 0; ic < p.in_ch; ++ic) {
    \\        acc = fma(in[ic * s3 + vox], w_oc[ic], acc);
    \\    }
    \\    out[(p.out_ch_off + oc) * s3 + vox] = acc > 0.0f ? acc : 0.0f;
    \\}
    \\
    \\kernel void global_max_pool3d(
    \\    device const float* in [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant PoolParams& p [[buffer(2)]],
    \\    uint c [[thread_position_in_grid]])
    \\{
    \\    if (c >= p.ch) return;
    \\    uint s3 = p.s * p.s * p.s;
    \\    device const float* sl = in + c * s3;
    \\    float mx = sl[0];
    \\    for (uint i = 1; i < s3; ++i) mx = max(mx, sl[i]);
    \\    out[c] = mx;
    \\}
    \\
    \\struct HeadParams {
    \\    uint in_dim;
    \\    uint out_idx; // writes [score, affinity] at out[out_idx*2 .. out_idx*2+1]
    \\};
    \\
    \\// Fused pose (Linear -> softmax[1]) and affinity (Linear -> scalar) heads.
    \\// One threadgroup (256 threads) per model.
    \\kernel void gnina_heads(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* pose_w [[buffer(1)]],
    \\    device const float* pose_b [[buffer(2)]],
    \\    device const float* aff_w [[buffer(3)]],
    \\    device const float* aff_b [[buffer(4)]],
    \\    device float* out_pair [[buffer(5)]],
    \\    constant HeadParams& p [[buffer(6)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tsz [[threads_per_threadgroup]])
    \\{
    \\    float s0 = 0.0f;
    \\    float s1 = 0.0f;
    \\    float sa = 0.0f;
    \\    uint n = p.in_dim;
    \\    for (uint i = tid; i < n; i += tsz) {
    \\        float xv = x[i];
    \\        s0 = fma(xv, pose_w[i], s0);
    \\        s1 = fma(xv, pose_w[n + i], s1);
    \\        sa = fma(xv, aff_w[i], sa);
    \\    }
    \\    threadgroup float b0[256];
    \\    threadgroup float b1[256];
    \\    threadgroup float ba[256];
    \\    b0[tid] = s0;
    \\    b1[tid] = s1;
    \\    ba[tid] = sa;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) {
    \\            b0[tid] += b0[tid + stride];
    \\            b1[tid] += b1[tid + stride];
    \\            ba[tid] += ba[tid + stride];
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (tid == 0) {
    \\        float l0 = b0[0] + pose_b[0];
    \\        float l1 = b1[0] + pose_b[1];
    \\        float m = max(l0, l1);
    \\        float e0 = exp(l0 - m);
    \\        float e1 = exp(l1 - m);
    \\        out_pair[p.out_idx * 2 + 0] = e1 / (e0 + e1);
    \\        out_pair[p.out_idx * 2 + 1] = ba[0] + aff_b[0];
    \\    }
    \\}
;

pub const GninaMetal = struct {
    mtl: *const metal_mod.MetalContext,
    library: ?Id = null,
    pso_grid: ?Id = null,
    pso_avg_pool: ?Id = null,
    pso_max_pool: ?Id = null,
    pso_conv3: ?Id = null,
    pso_conv1: ?Id = null,
    pso_gmax: ?Id = null,
    pso_heads: ?Id = null,

    // Shared scratch buffers (reused across all models and calls)
    grid_buf: metal_mod.GpuBuf, // [28 * 48^3]
    atoms_buf: metal_mod.GpuBuf, // dynamically grown
    ch_off_buf: metal_mod.GpuBuf, // [29] u32
    d24_a: metal_mod.GpuBuf, // [96 * 24^3]
    d24_b: metal_mod.GpuBuf, // [96 * 24^3]
    d12_a: metal_mod.GpuBuf, // [160 * 12^3]
    d12_b: metal_mod.GpuBuf, // [160 * 12^3]
    d6_a: metal_mod.GpuBuf, // [224 * 6^3]
    d6_b: metal_mod.GpuBuf, // [224 * 6^3]
    pooled: metal_mod.GpuBuf, // [224]
    out_pair: metal_mod.GpuBuf, // [16 * 2]
    atoms_cap: usize,

    pub fn init(mtl: *const metal_mod.MetalContext) ?GninaMetal {
        if (comptime !enabled) return null;
        const init_atoms_cap: usize = 4096;
        if (mtl.cuda_ctx != null) {
            return .{
                .mtl = mtl,
                .grid_buf = mtl.allocDeviceOnly(28 * 48 * 48 * 48 * 4) orelse return null,
                .atoms_buf = mtl.allocBuf(init_atoms_cap * 16) orelse return null,
                .ch_off_buf = mtl.allocBuf(29 * 4) orelse return null,
                .d24_a = mtl.allocDeviceOnly(96 * 24 * 24 * 24 * 4) orelse return null,
                .d24_b = mtl.allocDeviceOnly(96 * 24 * 24 * 24 * 4) orelse return null,
                .d12_a = mtl.allocDeviceOnly(160 * 12 * 12 * 12 * 4) orelse return null,
                .d12_b = mtl.allocDeviceOnly(160 * 12 * 12 * 12 * 4) orelse return null,
                .d6_a = mtl.allocDeviceOnly(224 * 6 * 6 * 6 * 4) orelse return null,
                .d6_b = mtl.allocDeviceOnly(224 * 6 * 6 * 6 * 4) orelse return null,
                .pooled = mtl.allocDeviceOnly(224 * 4) orelse return null,
                .out_pair = mtl.allocBuf(16 * 2 * 4) orelse return null,
                .atoms_cap = init_atoms_cap,
            };
        }
        const pool = metal_mod.MetalContext.withPoolPush();
        defer metal_mod.MetalContext.withPoolPop(pool);

        const lib = mtl.compileLibrary(gnina_msl_source) orelse return null;
        const dev = mtl.device orelse return null;
        return .{
            .mtl = mtl,
            .library = lib,
            .pso_grid = metal_mod.MetalContext.makePso(dev, lib, "grid_splat") orelse return null,
            .pso_avg_pool = metal_mod.MetalContext.makePso(dev, lib, "avg_pool3d_2") orelse return null,
            .pso_max_pool = metal_mod.MetalContext.makePso(dev, lib, "max_pool3d_2") orelse return null,
            .pso_conv3 = metal_mod.MetalContext.makePso(dev, lib, "conv3d_k3_relu") orelse return null,
            .pso_conv1 = metal_mod.MetalContext.makePso(dev, lib, "conv3d_k1_relu") orelse return null,
            .pso_gmax = metal_mod.MetalContext.makePso(dev, lib, "global_max_pool3d") orelse return null,
            .pso_heads = metal_mod.MetalContext.makePso(dev, lib, "gnina_heads") orelse return null,
            .grid_buf = mtl.allocBuf(28 * 48 * 48 * 48 * 4) orelse return null,
            .atoms_buf = mtl.allocBuf(init_atoms_cap * 16) orelse return null,
            .ch_off_buf = mtl.allocBuf(29 * 4) orelse return null,
            .d24_a = mtl.allocBuf(96 * 24 * 24 * 24 * 4) orelse return null,
            .d24_b = mtl.allocBuf(96 * 24 * 24 * 24 * 4) orelse return null,
            .d12_a = mtl.allocBuf(160 * 12 * 12 * 12 * 4) orelse return null,
            .d12_b = mtl.allocBuf(160 * 12 * 12 * 12 * 4) orelse return null,
            .d6_a = mtl.allocBuf(224 * 6 * 6 * 6 * 4) orelse return null,
            .d6_b = mtl.allocBuf(224 * 6 * 6 * 6 * 4) orelse return null,
            .pooled = mtl.allocBuf(224 * 4) orelse return null,
            .out_pair = mtl.allocBuf(16 * 2 * 4) orelse return null,
            .atoms_cap = init_atoms_cap,
        };
    }

    pub fn deinit(self: *GninaMetal) void {
        if (comptime !enabled) return;
        self.out_pair.deinit();
        self.pooled.deinit();
        self.d6_b.deinit();
        self.d6_a.deinit();
        self.d12_b.deinit();
        self.d12_a.deinit();
        self.d24_b.deinit();
        self.d24_a.deinit();
        self.ch_off_buf.deinit();
        self.atoms_buf.deinit();
        self.grid_buf.deinit();
        if (self.pso_heads) |o| metal_mod.release(o);
        if (self.pso_gmax) |o| metal_mod.release(o);
        if (self.pso_conv1) |o| metal_mod.release(o);
        if (self.pso_conv3) |o| metal_mod.release(o);
        if (self.pso_max_pool) |o| metal_mod.release(o);
        if (self.pso_avg_pool) |o| metal_mod.release(o);
        if (self.pso_grid) |o| metal_mod.release(o);
        if (self.library) |o| metal_mod.release(o);
        self.* = undefined;
    }

    pub fn ensureAtomsCap(self: *GninaMetal, n: usize) bool {
        if (n <= self.atoms_cap) return true;
        const new_cap = @max(n, self.atoms_cap * 2);
        const nb = self.mtl.allocBuf(new_cap * 16) orelse return false;
        self.atoms_buf.deinit();
        self.atoms_buf = nb;
        self.atoms_cap = new_cap;
        return true;
    }

    pub fn encGridSplat(self: *const GninaMetal, enc: metal_mod.Encoder, ox: f32, oy: f32, oz: f32, res: f32, dim: u32, n_ch: u32) void {
        const Params = extern struct { ox: f32, oy: f32, oz: f32, res: f32, dim: u32, n_ch: u32 };
        var p = Params{ .ox = ox, .oy = oy, .oz = oz, .res = res, .dim = dim, .n_ch = n_ch };
        const d: usize = dim;
        const total_z: usize = @as(usize, n_ch) * d;
        if (enc.cuda) |cu| {
            var p0 = self.atoms_buf.dev_ptr;
            var p1 = self.ch_off_buf.dev_ptr;
            var p2 = self.grid_buf.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p };
            cu.launch(cu.fn_grid_splat.?, (d + 15) / 16, (d + 3) / 4, total_z, 16, 4, 1, &args);
            return;
        }
        enc.setPso(self.pso_grid.?);
        enc.setBuf(self.atoms_buf, 0, 0);
        enc.setBuf(self.ch_off_buf, 0, 1);
        enc.setBuf(self.grid_buf, 0, 2);
        enc.setBytes(&p, @sizeOf(Params), 3);
        enc.dispatch(
            .{ .width = (d + 15) / 16, .height = (d + 3) / 4, .depth = total_z },
            .{ .width = 16, .height = 4, .depth = 1 },
        );
    }

    pub fn encPool(self: *const GninaMetal, enc: metal_mod.Encoder, is_max: bool, in: metal_mod.GpuBuf, out: metal_mod.GpuBuf, ch: u32, s: u32) void {
        const Params = extern struct { ch: u32, s: u32 };
        var p = Params{ .ch = ch, .s = s };
        const os: usize = s / 2;
        const tx: usize = @min(os, 8);
        const ty: usize = @min(os, 8);
        if (enc.cuda) |cu| {
            var p0 = in.dev_ptr;
            var p1 = out.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p };
            cu.launch(if (is_max) cu.fn_max_pool.? else cu.fn_avg_pool.?, (os + tx - 1) / tx, (os + ty - 1) / ty, @as(usize, ch) * os, tx, ty, 1, &args);
            return;
        }
        enc.setPso(if (is_max) self.pso_max_pool.? else self.pso_avg_pool.?);
        enc.setBuf(in, 0, 0);
        enc.setBuf(out, 0, 1);
        enc.setBytes(&p, @sizeOf(Params), 2);
        enc.dispatch(
            .{ .width = (os + tx - 1) / tx, .height = (os + ty - 1) / ty, .depth = @as(usize, ch) * os },
            .{ .width = tx, .height = ty, .depth = 1 },
        );
    }

    pub fn encConv3(
        self: *const GninaMetal,
        enc: metal_mod.Encoder,
        in: metal_mod.GpuBuf,
        weight: metal_mod.GpuBuf,
        bias: metal_mod.GpuBuf,
        bn_scale: ?metal_mod.GpuBuf,
        bn_shift: ?metal_mod.GpuBuf,
        out: metal_mod.GpuBuf,
        in_ch: u32,
        out_ch: u32,
        s: u32,
        out_ch_off: u32,
    ) void {
        const Params = extern struct { in_ch: u32, out_ch: u32, s: u32, out_ch_off: u32, has_bn: u32 };
        var p = Params{
            .in_ch = in_ch,
            .out_ch = out_ch,
            .s = s,
            .out_ch_off = out_ch_off,
            .has_bn = if (bn_scale != null and bn_shift != null) 1 else 0,
        };
        const su: usize = s;
        const tx: usize = if (su >= 24) 12 else 6;
        const ty: usize = 6;
        if (enc.cuda) |cu| {
            var p0 = in.dev_ptr;
            var p1 = weight.dev_ptr;
            var p2 = bias.dev_ptr;
            var p3 = if (bn_scale) |b| b.dev_ptr else cu.dummy_ptr;
            var p4 = if (bn_shift) |b| b.dev_ptr else cu.dummy_ptr;
            var p5 = out.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p3, &p4, &p5, &p };
            cu.launch(cu.fn_conv3.?, (su + tx - 1) / tx, (su + ty - 1) / ty, @as(usize, out_ch) * su, tx, ty, 1, &args);
            return;
        }
        enc.setPso(self.pso_conv3.?);
        enc.setBuf(in, 0, 0);
        enc.setBuf(weight, 0, 1);
        enc.setBuf(bias, 0, 2);
        enc.setBuf(bn_scale orelse self.mtl.dummy_buf, 0, 3);
        enc.setBuf(bn_shift orelse self.mtl.dummy_buf, 0, 4);
        enc.setBuf(out, 0, 5);
        enc.setBytes(&p, @sizeOf(Params), 6);
        enc.dispatch(
            .{ .width = (su + tx - 1) / tx, .height = (su + ty - 1) / ty, .depth = @as(usize, out_ch) * su },
            .{ .width = tx, .height = ty, .depth = 1 },
        );
    }

    pub fn encConv1(
        self: *const GninaMetal,
        enc: metal_mod.Encoder,
        in: metal_mod.GpuBuf,
        weight: metal_mod.GpuBuf,
        bias: metal_mod.GpuBuf,
        out: metal_mod.GpuBuf,
        in_ch: u32,
        out_ch: u32,
        s: u32,
        out_ch_off: u32,
    ) void {
        const Params = extern struct { in_ch: u32, out_ch: u32, s: u32, out_ch_off: u32, has_bn: u32 };
        var p = Params{ .in_ch = in_ch, .out_ch = out_ch, .s = s, .out_ch_off = out_ch_off, .has_bn = 0 };
        const s3: usize = @as(usize, s) * s * s;
        if (enc.cuda) |cu| {
            var p0 = in.dev_ptr;
            var p1 = weight.dev_ptr;
            var p2 = bias.dev_ptr;
            var p3 = out.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p3, &p };
            cu.launch(cu.fn_conv1.?, (s3 + 63) / 64, out_ch, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_conv1.?);
        enc.setBuf(in, 0, 0);
        enc.setBuf(weight, 0, 1);
        enc.setBuf(bias, 0, 2);
        enc.setBuf(out, 0, 3);
        enc.setBytes(&p, @sizeOf(Params), 4);
        enc.dispatch(
            .{ .width = (s3 + 63) / 64, .height = out_ch, .depth = 1 },
            .{ .width = 64, .height = 1, .depth = 1 },
        );
    }

    pub fn encGlobalMaxPool(self: *const GninaMetal, enc: metal_mod.Encoder, in: metal_mod.GpuBuf, out: metal_mod.GpuBuf, ch: u32, s: u32) void {
        const Params = extern struct { ch: u32, s: u32 };
        var p = Params{ .ch = ch, .s = s };
        if (enc.cuda) |cu| {
            var p0 = in.dev_ptr;
            var p1 = out.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p };
            cu.launch(cu.fn_gmax.?, (@as(usize, ch) + 63) / 64, 1, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_gmax.?);
        enc.setBuf(in, 0, 0);
        enc.setBuf(out, 0, 1);
        enc.setBytes(&p, @sizeOf(Params), 2);
        enc.dispatch(.{ .width = (@as(usize, ch) + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encHeads(
        self: *const GninaMetal,
        enc: metal_mod.Encoder,
        x: metal_mod.GpuBuf,
        pose_w: metal_mod.GpuBuf,
        pose_b: metal_mod.GpuBuf,
        aff_w: metal_mod.GpuBuf,
        aff_b: metal_mod.GpuBuf,
        in_dim: u32,
        out_idx: u32,
    ) void {
        const Params = extern struct { in_dim: u32, out_idx: u32 };
        var p = Params{ .in_dim = in_dim, .out_idx = out_idx };
        if (enc.cuda) |cu| {
            var p0 = x.dev_ptr;
            var p1 = pose_w.dev_ptr;
            var p2 = pose_b.dev_ptr;
            var p3 = aff_w.dev_ptr;
            var p4 = aff_b.dev_ptr;
            var p5 = self.out_pair.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p3, &p4, &p5, &p };
            cu.launch(cu.fn_heads.?, 1, 1, 1, 256, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_heads.?);
        enc.setBuf(x, 0, 0);
        enc.setBuf(pose_w, 0, 1);
        enc.setBuf(pose_b, 0, 2);
        enc.setBuf(aff_w, 0, 3);
        enc.setBuf(aff_b, 0, 4);
        enc.setBuf(self.out_pair, 0, 5);
        enc.setBytes(&p, @sizeOf(Params), 6);
        enc.dispatch(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
};
