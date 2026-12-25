//! Self-contained Apple Metal compute backend for `MatchaModel` and `Esm2T12Model`
//! via Objective-C runtime (`dlopen` + `objc_msgSend`). Requires no Xcode CLI tools
//! or extra link flags: MSL shaders are compiled at runtime.
//!
//! All weights and intermediate activation tensors stay GPU-resident in unified memory
//! (`MTLResourceStorageModeShared`). Each full Matcha `forwardStep` is encoded into a
//! single `MTLCommandBuffer` / `MTLComputeCommandEncoder` submission with zero
//! per-kernel buffer allocation or synchronization.
//! Gracefully disabled on non-macOS / non-arm64 targets.

const std = @import("std");
const builtin = @import("builtin");
const cuda_mod = @import("cuda_matcha.zig");

pub const metal_enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
pub const cuda_enabled = cuda_mod.enabled;
pub const enabled = metal_enabled or cuda_enabled;

pub const DeviceMode = enum {
    auto,
    cuda,
    metal,
    cpu,

    pub fn parse(s: []const u8) ?DeviceMode {
        if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(s, "cuda")) return .cuda;
        if (std.ascii.eqlIgnoreCase(s, "metal")) return .metal;
        if (std.ascii.eqlIgnoreCase(s, "cpu")) return .cpu;
        return null;
    }
};

const Id = *anyopaque;
const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var g_rt: ?Runtime = null;
var g_rt_once: std.atomic.Value(u8) = .init(0);

fn loadRt() ?*const Runtime {
    if (comptime !metal_enabled) return null;
    switch (g_rt_once.load(.acquire)) {
        1 => return null,
        2 => return &g_rt.?,
        else => {},
    }
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true });
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true });
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true });
    if (objc != null and mtl != null) {
        const ms = std.c.dlsym(objc, "objc_msgSend");
        const sr = std.c.dlsym(objc, "sel_registerName");
        const gc = std.c.dlsym(objc, "objc_getClass");
        const pp = std.c.dlsym(objc, "objc_autoreleasePoolPush");
        const po = std.c.dlsym(objc, "objc_autoreleasePoolPop");
        const cd = std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice");
        if (ms != null and sr != null and gc != null and pp != null and po != null and cd != null) {
            g_rt = .{
                .msg_send = ms.?,
                .sel_register = @ptrCast(@alignCast(sr.?)),
                .get_class = @ptrCast(@alignCast(gc.?)),
                .pool_push = @ptrCast(@alignCast(pp.?)),
                .pool_pop = @ptrCast(@alignCast(po.?)),
                .create_device = @ptrCast(@alignCast(cd.?)),
            };
            g_rt_once.store(2, .release);
            return &g_rt.?;
        }
    }
    g_rt_once.store(1, .release);
    return null;
}

inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(g_rt.?.msg_send));
}
inline fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = g_rt.?.sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}
inline fn cls(comptime name: [:0]const u8) ?Id {
    return g_rt.?.get_class(name.ptr);
}
pub inline fn release(obj: Id) void {
    if (comptime !metal_enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}
fn nsString(text: [*:0]const u8) ?Id {
    const c = cls("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(c, sel("stringWithUTF8String:"), text);
}

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const GpuBuf = struct {
    obj: ?Id = null,
    dev_ptr: u64 = 0,
    ptr: ?[*]u8 = null,
    len: usize = 0,
    is_cuda: bool = false,
    owns_host: bool = false,

    pub fn deinit(self: GpuBuf) void {
        if (self.is_cuda) {
            cuda_mod.CudaContext.freeDevice(self.dev_ptr);
            if (self.owns_host) {
                if (self.ptr) |p| {
                    const aligned: [*]align(64) u8 = @alignCast(p);
                    std.heap.smp_allocator.free(aligned[0..@max(self.len, 16)]);
                }
            }
            return;
        }
        if (comptime !metal_enabled) return;
        if (self.obj) |o| release(o);
    }

    pub fn sliceF32(self: GpuBuf) []f32 {
        const p: [*]f32 = @ptrCast(@alignCast(self.ptr.?));
        return p[0 .. self.len / 4];
    }

    pub fn sliceU32(self: GpuBuf) []u32 {
        const p: [*]u32 = @ptrCast(@alignCast(self.ptr.?));
        return p[0 .. self.len / 4];
    }

    pub fn sliceU8(self: GpuBuf) []u8 {
        return self.ptr.?[0..self.len];
    }

    pub fn syncToDevice(self: GpuBuf, ctx: *const MetalContext, n_bytes: usize) void {
        if (!self.is_cuda or n_bytes == 0) return;
        if (ctx.cuda_ctx) |*c| {
            const p = self.ptr orelse return;
            c.uploadBytes(self.dev_ptr, p[0..@min(n_bytes, self.len)]);
        }
    }

    pub fn syncToHost(self: GpuBuf, ctx: *const MetalContext, n_bytes: usize) void {
        if (!self.is_cuda or n_bytes == 0) return;
        if (ctx.cuda_ctx) |*c| {
            const p = self.ptr orelse return;
            c.downloadBytesSync(p[0..@min(n_bytes, self.len)], self.dev_ptr);
        }
    }

    pub fn uploadSliceF32(self: GpuBuf, ctx: *const MetalContext, data: []const f32) void {
        if (data.len == 0) return;
        if (self.is_cuda) {
            if (ctx.cuda_ctx) |*c| c.uploadBytes(self.dev_ptr, std.mem.sliceAsBytes(data));
            return;
        }
        @memcpy(self.sliceF32()[0..data.len], data);
    }
};

pub const GpuLinear = struct {
    weight: GpuBuf,
    bias: ?GpuBuf,
    in_dim: u32,
    out_dim: u32,

    pub fn deinit(self: GpuLinear) void {
        self.weight.deinit();
        if (self.bias) |b| b.deinit();
    }
};

pub const Encoder = struct {
    enc: ?Id = null,
    cb: ?Id = null,
    cuda: ?*const cuda_mod.CudaContext = null,

    pub inline fn setPso(self: Encoder, pso: Id) void {
        if (comptime !metal_enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(self.enc.?, sel("setComputePipelineState:"), pso);
    }
    pub inline fn setBuf(self: Encoder, buf: GpuBuf, offset: usize, idx: usize) void {
        if (comptime !metal_enabled) return;
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.enc.?, sel("setBuffer:offset:atIndex:"), buf.obj.?, offset, idx);
    }
    pub inline fn setBytes(self: Encoder, ptr: *const anyopaque, len: usize, idx: usize) void {
        if (comptime !metal_enabled) return;
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(self.enc.?, sel("setBytes:length:atIndex:"), ptr, len, idx);
    }
    pub inline fn dispatch(self: Encoder, grid_tg: MTLSize, tg_size: MTLSize) void {
        if (comptime !metal_enabled) return;
        send(fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void)(
            self.enc.?,
            sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            grid_tg,
            tg_size,
        );
    }
    pub fn endAndWait(self: Encoder) void {
        if (self.cuda) |c| {
            c.sync();
            return;
        }
        if (comptime !metal_enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(self.enc.?, sel("endEncoding"));
        send(fn (Id, Sel) callconv(.c) void)(self.cb.?, sel("commit"));
        send(fn (Id, Sel) callconv(.c) void)(self.cb.?, sel("waitUntilCompleted"));
    }
};

const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\// Minimax erff accurate to ~1.5e-7 over all float32 (Sun fdlibm / Abramowitz-Stegun 7.1.26)
    \\inline float fast_erf(float x) {
    \\    float ax = fabs(x);
    \\    // Abramowitz & Stegun 7.1.26: max error 1.5e-7
    \\    float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    \\    float y = 1.0f - poly * exp(-ax * ax);
    \\    return x >= 0.0f ? y : -y;
    \\}
    \\
    \\inline float silu_fn(float x) {
    \\    return x / (1.0f + exp(-x));
    \\}
    \\
    \\inline float gelu_exact_fn(float x) {
    \\    const float INV_SQRT2 = 0.70710678118654752440f;
    \\    if (x > 8.0f) return x;
    \\    if (x < -8.0f) return 0.0f;
    \\    return 0.5f * x * (1.0f + fast_erf(x * INV_SQRT2));
    \\}
    \\
    \\inline float gelu_tanh_fn(float x) {
    \\    const float S = 0.7978845608028654f;
    \\    float inner = S * (x + 0.044715f * x * x * x);
    \\    inner = clamp(inner, -12.0f, 12.0f);
    \\    float e = exp(-2.0f * inner);
    \\    float th = (1.0f - e) / (1.0f + e);
    \\    return 0.5f * x * (1.0f + th);
    \\}
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint has_bias;
    \\    uint act; // 0 = none, 1 = silu, 2 = gelu_exact, 3 = gelu_tanh
    \\};
    \\
    \\// High-throughput FP32 GEMM using Apple Silicon simdgroup_matrix (8x8 hardware MAC).
    \\// C[M, N] = act(A[M, K] * B[N, K]^T + bias[N])
    \\// Each threadgroup has 4 simdgroups (128 threads, 2x2 layout), computing a 32x32 output tile.
    \\kernel void gemm_nt_sg(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device float* C [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint sgid [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    // 4 simdgroups cover 32x32: each SG computes 16x16 (2x2 of 8x8 tiles).
    \\    const uint BM = 32;
    \\    const uint BN = 32;
    \\    const uint BK = 16;
    \\    uint row0 = gid.y * BM;
    \\    uint col0 = gid.x * BN;
    \\    uint sgr = sgid >> 1; // 0..1
    \\    uint sgc = sgid & 1;  // 0..1
    \\    uint tid = sgid * 32 + lane;
    \\
    \\    threadgroup float As[BM * BK];
    \\    threadgroup float Bs[BN * BK]; // stored row-major [BN, BK] so B^T is transposed on load
    \\    threadgroup float Cs[BM * BN];
    \\
    \\    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    for (uint k0 = 0; k0 < p.K; k0 += BK) {
    \\        // Load A tile [32, 16] = 512 floats / 128 threads = 4 floats each
    \\        for (uint e = 0; e < 4; ++e) {
    \\            uint idx = tid + e * 128;
    \\            uint r = idx >> 4;
    \\            uint c = idx & 15;
    \\            uint gr = row0 + r;
    \\            uint gc = k0 + c;
    \\            As[idx] = (gr < p.M && gc < p.K) ? A[gr * p.K + gc] : 0.0f;
    \\        }
    \\        // Load B tile [32, 16] = 512 floats / 128 threads = 4 floats each
    \\        for (uint e = 0; e < 4; ++e) {
    \\            uint idx = tid + e * 128;
    \\            uint r = idx >> 4;
    \\            uint c = idx & 15;
    \\            uint gr = col0 + r;
    \\            uint gc = k0 + c;
    \\            Bs[idx] = (gr < p.N && gc < p.K) ? B[gr * p.K + gc] : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma unroll
    \\        for (uint kk = 0; kk < BK; kk += 8) {
    \\            simdgroup_float8x8 a0, a1, b0, b1;
    \\            simdgroup_load(a0, As + (sgr * 16 + 0) * BK + kk, BK);
    \\            simdgroup_load(a1, As + (sgr * 16 + 8) * BK + kk, BK);
    \\            simdgroup_load(b0, Bs + (sgc * 16 + 0) * BK + kk, BK, ulong2(0, 0), true);
    \\            simdgroup_load(b1, Bs + (sgc * 16 + 8) * BK + kk, BK, ulong2(0, 0), true);
    \\            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    \\            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    \\            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    \\            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    // Store 32x32 result through threadgroup memory for safe arbitrary M/N bounds + fused bias/act.
    \\    simdgroup_store(acc00, Cs + (sgr * 16 + 0) * BN + (sgc * 16 + 0), BN);
    \\    simdgroup_store(acc01, Cs + (sgr * 16 + 0) * BN + (sgc * 16 + 8), BN);
    \\    simdgroup_store(acc10, Cs + (sgr * 16 + 8) * BN + (sgc * 16 + 0), BN);
    \\    simdgroup_store(acc11, Cs + (sgr * 16 + 8) * BN + (sgc * 16 + 8), BN);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = 0; e < 8; ++e) {
    \\        uint idx = tid + e * 128;
    \\        uint r = idx >> 5;
    \\        uint c = idx & 31;
    \\        uint gr = row0 + r;
    \\        uint gc = col0 + c;
    \\        if (gr < p.M && gc < p.N) {
    \\            float val = Cs[idx];
    \\            if (p.has_bias) val += bias[gc];
    \\            if (p.act == 1) val = silu_fn(val);
    \\            else if (p.act == 2) val = gelu_exact_fn(val);
    \\            else if (p.act == 3) val = gelu_tanh_fn(val);
    \\            C[gr * p.N + gc] = val;
    \\        }
    \\    }
    \\}
    \\
    \\// Fast gemv/small-M NT for M <= 8 (or fallback): C[M, N] = act(A[M, K] * B[N, K]^T + bias[N])
    \\kernel void gemm_nt_small(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device float* C [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint col = gid.x;
    \\    uint row = gid.y;
    \\    if (row >= p.M || col >= p.N) return;
    \\    device const float* arow = A + row * p.K;
    \\    device const float* brow = B + col * p.K;
    \\    float acc = 0.0f;
    \\    for (uint k = 0; k < p.K; ++k) acc = fma(arow[k], brow[k], acc);
    \\    if (p.has_bias) acc += bias[col];
    \\    if (p.act == 1) acc = silu_fn(acc);
    \\    else if (p.act == 2) acc = gelu_exact_fn(acc);
    \\    else if (p.act == 3) acc = gelu_tanh_fn(acc);
    \\    C[row * p.N + col] = acc;
    \\}
    \\
    \\struct AttnParams {
    \\    uint L;
    \\    uint H;
    \\    uint D;
    \\    uint has_bias;
    \\    uint update_bias;
    \\    float scale;
    \\};
    \\
    \\// Fast register-resident single-pass online-softmax MHA (zero stack spills, zero barriers).
    \\// Template parameter ND4 = head_dim / 4 (10 for Matcha D=40, 6 for ESM2-35M D=24).
    \\template <uint ND4>
    \\inline void biased_mha_impl(
    \\    device const float* Q,
    \\    device const float* K,
    \\    device const float* V,
    \\    device float* pair_bias,
    \\    device float* out,
    \\    constant AttnParams& p,
    \\    uint lane,
    \\    uint i,
    \\    uint h)
    \\{
    \\    if (i >= p.L || h >= p.H) return;
    \\    const uint C4 = (p.H * p.D) >> 2;
    \\    const uint h_off4 = (h * p.D) >> 2;
    \\    const uint pb_row = (h * p.L + i) * p.L;
    \\    device const float4* Q4 = reinterpret_cast<device const float4*>(Q);
    \\    device const float4* K4 = reinterpret_cast<device const float4*>(K);
    \\    device const float4* V4 = reinterpret_cast<device const float4*>(V);
    \\    device float4* O4 = reinterpret_cast<device float4*>(out);
    \\
    \\    float4 qreg[ND4];
    \\    float4 acc[ND4];
    \\    device const float4* q_ptr = Q4 + i * C4 + h_off4;
    \\    #pragma unroll
    \\    for (uint d = 0; d < ND4; ++d) {
    \\        qreg[d] = q_ptr[d];
    \\        acc[d] = float4(0.0f);
    \\    }
    \\
    \\    float m_i = -INFINITY;
    \\    float l_i = 0.0f;
    \\    for (uint j = lane; j < p.L; j += 32) {
    \\        device const float4* k_ptr = K4 + j * C4 + h_off4;
    \\        device const float4* v_ptr = V4 + j * C4 + h_off4;
    \\        float dot_v = 0.0f;
    \\        #pragma unroll
    \\        for (uint d = 0; d < ND4; ++d) dot_v += dot(qreg[d], k_ptr[d]);
    \\        float qk = dot_v * p.scale;
    \\        float pb = 0.0f;
    \\        if (p.has_bias) {
    \\            pb = pair_bias[pb_row + j];
    \\            if (p.update_bias) pair_bias[pb_row + j] = pb + qk;
    \\        }
    \\        float s = qk + pb;
    \\        float m_new = max(m_i, s);
    \\        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    \\        float w = exp(s - m_new);
    \\        l_i = l_i * alpha + w;
    \\        #pragma unroll
    \\        for (uint d = 0; d < ND4; ++d) acc[d] = acc[d] * alpha + w * v_ptr[d];
    \\        m_i = m_new;
    \\    }
    \\
    \\    float m_g = simd_max(m_i);
    \\    float w_t = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_g);
    \\    float inv_l = 1.0f / simd_sum(l_i * w_t);
    \\    device float4* o_ptr = O4 + i * C4 + h_off4;
    \\    #pragma unroll
    \\    for (uint d = 0; d < ND4; ++d) {
    \\        float4 r = acc[d] * w_t;
    \\        float4 vsum = float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w));
    \\        if (lane == 0) o_ptr[d] = vsum * inv_l;
    \\    }
    \\}
    \\
    \\kernel void biased_mha_d40(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device float* pair_bias [[buffer(3)]],
    \\    device float* out [[buffer(4)]],
    \\    constant AttnParams& p [[buffer(5)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    biased_mha_impl<10>(Q, K, V, pair_bias, out, p, lane, gid.x, gid.y);
    \\}
    \\
    \\kernel void biased_mha_d24(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device float* pair_bias [[buffer(3)]],
    \\    device float* out [[buffer(4)]],
    \\    constant AttnParams& p [[buffer(5)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    biased_mha_impl<6>(Q, K, V, pair_bias, out, p, lane, gid.x, gid.y);
    \\}
    \\
    \\// Generic fallback for arbitrary head_dim <= 64
    \\kernel void biased_mha_online(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device float* pair_bias [[buffer(3)]],
    \\    device float* out [[buffer(4)]],
    \\    constant AttnParams& p [[buffer(5)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    uint i = gid.x;
    \\    uint h = gid.y;
    \\    if (i >= p.L || h >= p.H) return;
    \\    uint C = p.H * p.D;
    \\    uint h_off = h * p.D;
    \\    uint pb_row = (h * p.L + i) * p.L;
    \\
    \\    float qreg[64];
    \\    device const float* q_ptr = Q + i * C + h_off;
    \\    for (uint d = 0; d < p.D; ++d) qreg[d] = q_ptr[d];
    \\
    \\    float m_i = -INFINITY;
    \\    float l_i = 0.0f;
    \\    float acc[64];
    \\    for (uint d = 0; d < p.D; ++d) acc[d] = 0.0f;
    \\
    \\    for (uint j = lane; j < p.L; j += 32) {
    \\        device const float* k_ptr = K + j * C + h_off;
    \\        device const float* v_ptr = V + j * C + h_off;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.D; ++d) dot = fma(qreg[d], k_ptr[d], dot);
    \\        float qk = dot * p.scale;
    \\        float pb = 0.0f;
    \\        if (p.has_bias) {
    \\            pb = pair_bias[pb_row + j];
    \\            if (p.update_bias) pair_bias[pb_row + j] = pb + qk;
    \\        }
    \\        float s = qk + pb;
    \\        float m_new = max(m_i, s);
    \\        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    \\        float w = exp(s - m_new);
    \\        l_i = l_i * alpha + w;
    \\        for (uint d = 0; d < p.D; ++d) acc[d] = fma(w, v_ptr[d], acc[d] * alpha);
    \\        m_i = m_new;
    \\    }
    \\
    \\    float m_g = simd_max(m_i);
    \\    float w_t = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_g);
    \\    float inv_l = 1.0f / simd_sum(l_i * w_t);
    \\    device float* o_ptr = out + i * C + h_off;
    \\    for (uint d = 0; d < p.D; ++d) {
    \\        float vsum = simd_sum(acc[d] * w_t);
    \\        if (lane == 0) o_ptr[d] = vsum * inv_l;
    \\    }
    \\}
    \\
    \\// Timestep sinusoidal embedding [256] for scalar t
    \\kernel void timestep_freq(
    \\    device float* out [[buffer(0)]],
    \\    constant float& t [[buffer(1)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    const uint HALF = 128;
    \\    if (tid >= HALF) return;
    \\    float neg_log_max = -log(10000.0f);
    \\    float f = exp(neg_log_max * float(tid) / float(HALF));
    \\    float arg = t * f;
    \\    out[tid] = cos(arg);
    \\    out[tid + HALF] = sin(arg);
    \\}
    \\
    \\// Elementwise ops
    \\kernel void add_vec(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    if (tid < n) dst[tid] += src[tid];
    \\}
    \\
    \\kernel void zero_buf(
    \\    device float* dst [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    if (tid < n) dst[tid] = 0.0f;
    \\}
    \\
    \\struct GateParams {
    \\    uint L;
    \\    uint D;
    \\    uint mod_off;
    \\};
    \\
    \\kernel void residual_gate_add(
    \\    device float* seq [[buffer(0)]],
    \\    device const float* tmp [[buffer(1)]],
    \\    device const float* mod_all [[buffer(2)]],
    \\    constant GateParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint r = gid.y;
    \\    if (r >= p.L || c >= p.D) return;
    \\    seq[r * p.D + c] += mod_all[p.mod_off + c] * tmp[r * p.D + c];
    \\}
    \\
    \\struct LnModParams {
    \\    uint L;
    \\    uint D;
    \\    uint shift_off;
    \\    uint scale_off;
    \\    float eps;
    \\};
    \\
    \\// Fused LayerNorm(no affine) + adaLN modulate: out = ((x - mean) * inv) * (1 + scale) + shift
    \\// One threadgroup (64 threads) per row.
    \\kernel void ln_no_affine_mod(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* mod_all [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant LnModParams& p [[buffer(3)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tsz [[threads_per_threadgroup]],
    \\    uint row [[threadgroup_position_in_grid]])
    \\{
    \\    if (row >= p.L) return;
    \\    device const float* xr = x + row * p.D;
    \\    device float* orow = out + row * p.D;
    \\    threadgroup float buf[64];
    \\
    \\    float s = 0.0f;
    \\    for (uint c = tid; c < p.D; c += tsz) s += xr[c];
    \\    buf[tid] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = buf[0] / float(p.D);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float vs = 0.0f;
    \\    for (uint c = tid; c < p.D; c += tsz) {
    \\        float d = xr[c] - mean;
    \\        vs = fma(d, d, vs);
    \\    }
    \\    buf[tid] = vs;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(buf[0] / float(p.D) + p.eps);
    \\    for (uint c = tid; c < p.D; c += tsz) {
    \\        float n = (xr[c] - mean) * inv;
    \\        orow[c] = n * (1.0f + mod_all[p.scale_off + c]) + mod_all[p.shift_off + c];
    \\    }
    \\}
    \\
    \\struct LnParams {
    \\    uint L;
    \\    uint D;
    \\    float eps;
    \\};
    \\
    \\// Affine LayerNorm (for torsion decoder and ESM2-35M)
    \\kernel void ln_affine(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* w [[buffer(1)]],
    \\    device const float* b [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant LnParams& p [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tsz [[threads_per_threadgroup]],
    \\    uint row [[threadgroup_position_in_grid]])
    \\{
    \\    if (row >= p.L) return;
    \\    device const float* xr = x + row * p.D;
    \\    device float* orow = out + row * p.D;
    \\    threadgroup float buf[64];
    \\
    \\    float s = 0.0f;
    \\    for (uint c = tid; c < p.D; c += tsz) s += xr[c];
    \\    buf[tid] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = buf[0] / float(p.D);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float vs = 0.0f;
    \\    for (uint c = tid; c < p.D; c += tsz) {
    \\        float d = xr[c] - mean;
    \\        vs = fma(d, d, vs);
    \\    }
    \\    buf[tid] = vs;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(buf[0] / float(p.D) + p.eps);
    \\    for (uint c = tid; c < p.D; c += tsz) {
    \\        orow[c] = (xr[c] - mean) * inv * w[c] + b[c];
    \\    }
    \\}
    \\
    \\struct ConcatParams {
    \\    uint n_lig_cls;
    \\    uint n_prot;
    \\    uint D;
    \\};
    \\
    \\kernel void concat_seq(
    \\    device const float* lig_seq [[buffer(0)]],
    \\    device const float* prot_seq [[buffer(1)]],
    \\    device float* seq [[buffer(2)]],
    \\    constant ConcatParams& p [[buffer(3)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    uint total = (p.n_lig_cls + p.n_prot) * p.D;
    \\    if (tid >= total) return;
    \\    uint lbytes = p.n_lig_cls * p.D;
    \\    seq[tid] = (tid < lbytes) ? lig_seq[tid] : prot_seq[tid - lbytes];
    \\}
    \\
    \\struct DistParams {
    \\    uint l_lig;
    \\    uint l_prot;
    \\    uint num_types;
    \\    uint has_prot;
    \\};
    \\
    \\// Compute Gaussian RBF [n_pairs, 128] and displacement vectors dlm_in [n_pairs, 3], dlm_neg [l_prot*l_lig, 3]
    \\// n_pairs = l_lig*l_lig + (has_prot ? l_prot*l_lig : 0)
    \\kernel void dist_bias_features(
    \\    device const float* pos [[buffer(0)]],       // [(l_lig + l_prot) * 3]
    \\    device const uint* node_types [[buffer(1)]], // [l_lig + l_prot]
    \\    device const float* means [[buffer(2)]],     // [128]
    \\    device const float* stds [[buffer(3)]],      // [128]
    \\    device const float* mul [[buffer(4)]],       // [num_types^2]
    \\    device const float* bias [[buffer(5)]],      // [num_types^2]
    \\    device float* g_in [[buffer(6)]],            // [n_pairs, 128]
    \\    device float* dlm_in [[buffer(7)]],          // [n_pairs, 3]
    \\    device float* dlm_neg [[buffer(8)]],         // [l_prot*l_lig, 3]
    \\    constant DistParams& p [[buffer(9)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    uint ll = p.l_lig * p.l_lig;
    \\    uint pl = p.has_prot ? p.l_prot * p.l_lig : 0;
    \\    uint n_pairs = ll + pl;
    \\    if (tid >= n_pairs) return;
    \\
    \\    uint i, j;
    \\    if (tid < ll) {
    \\        i = tid / p.l_lig;
    \\        j = tid - i * p.l_lig;
    \\    } else {
    \\        uint k = tid - ll;
    \\        i = p.l_lig + (k / p.l_lig);
    \\        j = k % p.l_lig;
    \\    }
    \\    float dx = pos[j * 3 + 0] - pos[i * 3 + 0];
    \\    float dy = pos[j * 3 + 1] - pos[i * 3 + 1];
    \\    float dz = pos[j * 3 + 2] - pos[i * 3 + 2];
    \\    dlm_in[tid * 3 + 0] = dx;
    \\    dlm_in[tid * 3 + 1] = dy;
    \\    dlm_in[tid * 3 + 2] = dz;
    \\    if (tid >= ll) {
    \\        uint k = tid - ll;
    \\        dlm_neg[k * 3 + 0] = -dx;
    \\        dlm_neg[k * 3 + 1] = -dy;
    \\        dlm_neg[k * 3 + 2] = -dz;
    \\    }
    \\    float dist = 1.0f / (dx * dx + dy * dy + dz * dz + 1.0f);
    \\    uint ti = node_types[i];
    \\    uint tj = node_types[j];
    \\    uint ea = ti * p.num_types + tj;
    \\    uint eb = tj * p.num_types + ti;
    \\    uint et = min(ea, eb);
    \\    float d_sc = mul[et] * dist + bias[et];
    \\    const float INV_SQRT_2PI = 1.0f / sqrt(2.0f * 3.14159f);
    \\    device float* out = g_in + tid * 128;
    \\    for (uint k = 0; k < 128; ++k) {
    \\        float stdv = fabs(stds[k]) + 1e-5f;
    \\        float inv_std = 1.0f / stdv;
    \\        float z = (d_sc - means[k]) * inv_std;
    \\        out[k] = exp(-0.5f * z * z) * (INV_SQRT_2PI * inv_std);
    \\    }
    \\}
    \\
    \\kernel void dist_bias_scatter(
    \\    device const float* edge_h [[buffer(0)]],    // [n_pairs, 8]
    \\    device const float* vec_h [[buffer(1)]],     // [n_pairs, 8]
    \\    device const float* vec_neg_h [[buffer(2)]], // [l_prot*l_lig, 8]
    \\    device float* out_pair [[buffer(3)]],        // [8, N, N] (already zeroed)
    \\    constant DistParams& p [[buffer(4)]],
    \\    uint tid [[thread_position_in_grid]])
    \\{
    \\    uint ll = p.l_lig * p.l_lig;
    \\    uint pl = p.has_prot ? p.l_prot * p.l_lig : 0;
    \\    uint n_pairs = ll + pl;
    \\    if (tid >= n_pairs) return;
    \\    uint N = p.l_lig + (p.has_prot ? p.l_prot : 0);
    \\    if (tid < ll) {
    \\        uint i = tid / p.l_lig;
    \\        uint j = tid - i * p.l_lig;
    \\        for (uint h = 0; h < 8; ++h) {
    \\            out_pair[(h * N + i) * N + j] = edge_h[tid * 8 + h] + vec_h[tid * 8 + h];
    \\        }
    \\    } else {
    \\        uint k = tid - ll;
    \\        uint pr = p.l_lig + (k / p.l_lig);
    \\        uint l = k % p.l_lig;
    \\        for (uint h = 0; h < 8; ++h) {
    \\            float e = edge_h[tid * 8 + h];
    \\            out_pair[(h * N + pr) * N + l] = e + vec_h[tid * 8 + h];
    \\            out_pair[(h * N + l) * N + pr] = e + vec_neg_h[k * 8 + h];
    \\        }
    \\    }
    \\}
    \\
    \\struct TorPoolParams {
    \\    uint nb;
    \\    uint n_lig;
    \\    uint D;
    \\};
    \\
    \\// Add mean-pooled ligand atom embeddings (skipping 2 CLS tokens) to tor_in
    \\kernel void tor_pool_add(
    \\    device float* tor_in [[buffer(0)]],           // [nb, D]
    \\    device const float* seq [[buffer(1)]],        // [(2 + n_lig + n_prot), D]
    \\    device const float* mask_rot [[buffer(2)]],   // [nb, n_lig] (0.0 or 1.0)
    \\    constant TorPoolParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint bi = gid.y;
    \\    if (bi >= p.nb || c >= p.D) return;
    \\    device const float* mask = mask_rot + bi * p.n_lig;
    \\    float sum = 0.0f;
    \\    float cnt = 0.0f;
    \\    for (uint ai = 0; ai < p.n_lig; ++ai) {
    \\        float m = mask[ai];
    \\        if (m != 0.0f) {
    \\            sum += seq[(2 + ai) * p.D + c];
    \\            cnt += 1.0f;
    \\        }
    \\    }
    \\    if (cnt > 0.0f) tor_in[bi * p.D + c] += sum / cnt;
    \\}
    \\
    \\struct RopeParams {
    \\    uint L;
    \\    uint H;
    \\    uint D;
    \\};
    \\
    \\// Apply HF split-half RoPE in place to Q or K [L, H*D]
    \\kernel void rope_1d(
    \\    device float* vec [[buffer(0)]],
    \\    device const float* inv_freq [[buffer(1)]],
    \\    constant RopeParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint half_d = p.D >> 1;
    \\    uint d = gid.x;
    \\    uint h = gid.y;
    \\    uint pos = gid.z;
    \\    if (d >= half_d || h >= p.H || pos >= p.L) return;
    \\    float ang = float(pos) * inv_freq[d];
    \\    float c = cos(ang);
    \\    float s = sin(ang);
    \\    uint base = pos * (p.H * p.D) + h * p.D;
    \\    float x0 = vec[base + d];
    \\    float x1 = vec[base + half_d + d];
    \\    vec[base + d] = x0 * c - x1 * s;
    \\    vec[base + half_d + d] = x1 * c + x0 * s;
    \\}
;

pub const MetalContext = struct {
    device: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    pso_gemm_sg: ?Id = null,
    pso_gemm_small: ?Id = null,
    pso_attn: ?Id = null,
    pso_attn_d40: ?Id = null,
    pso_attn_d24: ?Id = null,
    pso_timestep: ?Id = null,
    pso_add: ?Id = null,
    pso_zero: ?Id = null,
    pso_gate_add: ?Id = null,
    pso_ln_mod: ?Id = null,
    pso_ln_aff: ?Id = null,
    pso_concat: ?Id = null,
    pso_dist_feat: ?Id = null,
    pso_dist_scatter: ?Id = null,
    pso_tor_pool: ?Id = null,
    pso_rope: ?Id = null,
    dummy_buf: GpuBuf = .{},
    cuda_ctx: ?cuda_mod.CudaContext = null,

    pub fn init() ?MetalContext {
        return initDevice(.auto);
    }

    pub fn initDevice(mode: DeviceMode) ?MetalContext {
        if (mode == .cpu) return null;
        if (mode == .cuda or (mode == .auto and !metal_enabled and cuda_enabled)) {
            if (comptime !cuda_enabled) return null;
            const c = cuda_mod.CudaContext.init() orelse return null;
            return .{
                .cuda_ctx = c,
                .dummy_buf = .{ .dev_ptr = c.dummy_ptr, .len = 16, .is_cuda = true, .owns_host = false },
            };
        }
        if (comptime !metal_enabled) return null;
        if (loadRt() == null) {
            std.debug.print("metal_matcha: failed to load ObjC/Metal runtime\n", .{});
            return null;
        }
        const pool = g_rt.?.pool_push();
        defer g_rt.?.pool_pop(pool);

        const dev = g_rt.?.create_device() orelse {
            std.debug.print("metal_matcha: MTLCreateSystemDefaultDevice returned null\n", .{});
            return null;
        };
        const q = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            release(dev);
            return null;
        };
        const src_ns = nsString(msl_source.ptr) orelse {
            release(q);
            release(dev);
            return null;
        };
        var err: ?Id = null;
        const lib = send(fn (Id, Sel, Id, ?Id, *?Id) callconv(.c) ?Id)(
            dev,
            sel("newLibraryWithSource:options:error:"),
            src_ns,
            null,
            &err,
        ) orelse {
            if (err) |e| {
                const desc = send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription"));
                if (desc) |d| {
                    const utf8 = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(d, sel("UTF8String"));
                    if (utf8) |s| std.debug.print("metal_matcha shader error: {s}\n", .{std.mem.span(s)});
                }
            }
            release(q);
            release(dev);
            return null;
        };

        const dummy_obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(dev, sel("newBufferWithLength:options:"), 16, 0) orelse return null;
        const dummy_ptr: [*]u8 = @ptrCast(send(fn (Id, Sel) callconv(.c) *anyopaque)(dummy_obj, sel("contents")));

        return .{
            .device = dev,
            .queue = q,
            .library = lib,
            .pso_gemm_sg = makePso(dev, lib, "gemm_nt_sg") orelse return null,
            .pso_gemm_small = makePso(dev, lib, "gemm_nt_small") orelse return null,
            .pso_attn = makePso(dev, lib, "biased_mha_online") orelse return null,
            .pso_attn_d40 = makePso(dev, lib, "biased_mha_d40") orelse return null,
            .pso_attn_d24 = makePso(dev, lib, "biased_mha_d24") orelse return null,
            .pso_timestep = makePso(dev, lib, "timestep_freq") orelse return null,
            .pso_add = makePso(dev, lib, "add_vec") orelse return null,
            .pso_zero = makePso(dev, lib, "zero_buf") orelse return null,
            .pso_gate_add = makePso(dev, lib, "residual_gate_add") orelse return null,
            .pso_ln_mod = makePso(dev, lib, "ln_no_affine_mod") orelse return null,
            .pso_ln_aff = makePso(dev, lib, "ln_affine") orelse return null,
            .pso_concat = makePso(dev, lib, "concat_seq") orelse return null,
            .pso_dist_feat = makePso(dev, lib, "dist_bias_features") orelse return null,
            .pso_dist_scatter = makePso(dev, lib, "dist_bias_scatter") orelse return null,
            .pso_tor_pool = makePso(dev, lib, "tor_pool_add") orelse return null,
            .pso_rope = makePso(dev, lib, "rope_1d") orelse return null,
            .dummy_buf = .{ .obj = dummy_obj, .ptr = dummy_ptr, .len = 16 },
        };
    }

    pub fn backendName(self: *const MetalContext) []const u8 {
        return if (self.cuda_ctx != null) "cuda" else "metal";
    }

    pub fn compileLibrary(self: *const MetalContext, src: [:0]const u8) ?Id {
        if (comptime !metal_enabled) return null;
        const dev = self.device orelse return null;
        const src_ns = nsString(src.ptr) orelse return null;
        var err: ?Id = null;
        const lib = send(fn (Id, Sel, Id, ?Id, *?Id) callconv(.c) ?Id)(
            dev,
            sel("newLibraryWithSource:options:error:"),
            src_ns,
            null,
            &err,
        ) orelse {
            if (err) |e| {
                const desc = send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription"));
                if (desc) |d| {
                    const utf8 = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(d, sel("UTF8String"));
                    if (utf8) |s| std.debug.print("metal shader error: {s}\n", .{std.mem.span(s)});
                }
            }
            return null;
        };
        return lib;
    }

    pub fn makePso(dev: Id, lib: Id, name: [*:0]const u8) ?Id {
        if (comptime !metal_enabled) return null;
        const fn_obj = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), nsString(name).?) orelse {
            std.debug.print("metal_matcha: missing kernel {s}\n", .{std.mem.span(name)});
            return null;
        };
        defer release(fn_obj);
        var err: ?Id = null;
        const pso = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), fn_obj, &err) orelse {
            if (err) |e| {
                const desc = send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription"));
                if (desc) |d| {
                    const utf8 = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(d, sel("UTF8String"));
                    if (utf8) |s| std.debug.print("metal_matcha pso error ({s}): {s}\n", .{ std.mem.span(name), std.mem.span(s) });
                }
            }
            return null;
        };
        return pso;
    }

    pub fn deinit(self: *MetalContext) void {
        if (self.cuda_ctx) |*c| {
            c.deinit();
            self.* = undefined;
            return;
        }
        if (comptime !metal_enabled) return;
        self.dummy_buf.deinit();
        if (self.pso_rope) |o| release(o);
        if (self.pso_tor_pool) |o| release(o);
        if (self.pso_dist_scatter) |o| release(o);
        if (self.pso_dist_feat) |o| release(o);
        if (self.pso_concat) |o| release(o);
        if (self.pso_ln_aff) |o| release(o);
        if (self.pso_ln_mod) |o| release(o);
        if (self.pso_gate_add) |o| release(o);
        if (self.pso_zero) |o| release(o);
        if (self.pso_add) |o| release(o);
        if (self.pso_timestep) |o| release(o);
        if (self.pso_attn_d24) |o| release(o);
        if (self.pso_attn_d40) |o| release(o);
        if (self.pso_attn) |o| release(o);
        if (self.pso_gemm_small) |o| release(o);
        if (self.pso_gemm_sg) |o| release(o);
        if (self.library) |o| release(o);
        if (self.queue) |o| release(o);
        if (self.device) |o| release(o);
        self.* = undefined;
    }

    pub fn allocDeviceOnly(self: *const MetalContext, bytes: usize) ?GpuBuf {
        if (self.cuda_ctx) |*c| {
            const dptr = c.allocDevice(bytes) orelse return null;
            return .{ .dev_ptr = dptr, .ptr = null, .len = bytes, .is_cuda = true, .owns_host = false };
        }
        return self.allocBuf(bytes);
    }

    pub fn allocBuf(self: *const MetalContext, bytes: usize) ?GpuBuf {
        if (self.cuda_ctx) |*c| {
            const len = @max(bytes, 16);
            const dptr = c.allocDevice(len) orelse return null;
            const host = std.heap.smp_allocator.alignedAlloc(u8, .@"64", len) catch {
                cuda_mod.CudaContext.freeDevice(dptr);
                return null;
            };
            return .{ .dev_ptr = dptr, .ptr = host.ptr, .len = bytes, .is_cuda = true, .owns_host = true };
        }
        if (comptime !metal_enabled) return null;
        const len = @max(bytes, 16);
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.device.?, sel("newBufferWithLength:options:"), len, 0) orelse return null;
        const ptr: [*]u8 = @ptrCast(send(fn (Id, Sel) callconv(.c) *anyopaque)(obj, sel("contents")));
        return .{ .obj = obj, .ptr = ptr, .len = bytes };
    }

    pub fn uploadF32(self: *const MetalContext, data: []const f32) ?GpuBuf {
        if (self.cuda_ctx) |*c| {
            const dptr = c.allocDevice(data.len * 4) orelse return null;
            if (data.len > 0) c.uploadBytes(dptr, std.mem.sliceAsBytes(data));
            return .{ .dev_ptr = dptr, .ptr = null, .len = data.len * 4, .is_cuda = true, .owns_host = false };
        }
        const buf = self.allocBuf(data.len * 4) orelse return null;
        if (data.len > 0) @memcpy(buf.sliceF32()[0..data.len], data);
        return buf;
    }

    pub fn uploadLinear(self: *const MetalContext, w: []const f32, bias: ?[]const f32, in_d: usize, out_d: usize) ?GpuLinear {
        const wb = self.uploadF32(w) orelse return null;
        const bb: ?GpuBuf = if (bias) |b| (self.uploadF32(b) orelse {
            wb.deinit();
            return null;
        }) else null;
        return .{
            .weight = wb,
            .bias = bb,
            .in_dim = @intCast(in_d),
            .out_dim = @intCast(out_d),
        };
    }

    pub fn beginEncoder(self: *const MetalContext) ?Encoder {
        if (self.cuda_ctx) |*c| {
            c.makeCurrent();
            return .{ .cuda = c };
        }
        if (comptime !metal_enabled) return null;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBuffer")) orelse return null;
        const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse return null;
        return .{ .enc = enc, .cb = cb };
    }

    pub fn withPoolPush() ?*anyopaque {
        if (comptime !metal_enabled) return null;
        if (g_rt_once.load(.acquire) != 2) return null;
        return g_rt.?.pool_push();
    }

    pub fn withPoolPop(pool: ?*anyopaque) void {
        if (comptime !metal_enabled) return;
        if (pool != null and g_rt_once.load(.acquire) == 2) g_rt.?.pool_pop(pool);
    }

    // --- Encoded ops (zero sync, tensors stay resident on GPU) ---

    pub fn encGemm(
        self: *const MetalContext,
        enc: Encoder,
        a: GpuBuf,
        lin: GpuLinear,
        c: GpuBuf,
        m: u32,
        act: u32,
    ) void {
        self.encGemmOff(enc, a, 0, lin, c, 0, m, act);
    }

    pub fn encGemmOff(
        self: *const MetalContext,
        enc: Encoder,
        a: GpuBuf,
        a_off: usize,
        lin: GpuLinear,
        c: GpuBuf,
        c_off: usize,
        m: u32,
        act: u32,
    ) void {
        if (m == 0) return;
        if (enc.cuda) |cu| {
            cu.launchGemm(
                a.dev_ptr + a_off,
                lin.weight.dev_ptr,
                if (lin.bias) |b| b.dev_ptr else null,
                c.dev_ptr + c_off,
                m,
                lin.out_dim,
                lin.in_dim,
                act,
            );
            return;
        }
        const Params = extern struct { m: u32, n: u32, k: u32, has_bias: u32, act: u32 };
        const p = Params{
            .m = m,
            .n = lin.out_dim,
            .k = lin.in_dim,
            .has_bias = if (lin.bias != null) 1 else 0,
            .act = act,
        };
        const bias_buf = if (lin.bias) |b| b else self.dummy_buf;
        if (m <= 8) {
            enc.setPso(self.pso_gemm_small.?);
            enc.setBuf(a, a_off, 0);
            enc.setBuf(lin.weight, 0, 1);
            enc.setBuf(bias_buf, 0, 2);
            enc.setBuf(c, c_off, 3);
            enc.setBytes(&p, @sizeOf(Params), 4);
            const tx: usize = @min(@as(usize, 64), @max(@as(usize, 1), @as(usize, lin.out_dim)));
            enc.dispatch(
                .{ .width = (@as(usize, lin.out_dim) + tx - 1) / tx, .height = m, .depth = 1 },
                .{ .width = tx, .height = 1, .depth = 1 },
            );
        } else {
            enc.setPso(self.pso_gemm_sg.?);
            enc.setBuf(a, a_off, 0);
            enc.setBuf(lin.weight, 0, 1);
            enc.setBuf(bias_buf, 0, 2);
            enc.setBuf(c, c_off, 3);
            enc.setBytes(&p, @sizeOf(Params), 4);
            enc.dispatch(
                .{ .width = (@as(usize, lin.out_dim) + 31) / 32, .height = (@as(usize, m) + 31) / 32, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );
        }
    }

    pub fn encAttn(
        self: *const MetalContext,
        enc: Encoder,
        q: GpuBuf,
        k: GpuBuf,
        v: GpuBuf,
        pair_bias: ?GpuBuf,
        out: GpuBuf,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        update_bias: bool,
    ) void {
        if (seq_len == 0) return;
        const Params = extern struct { l: u32, h: u32, d: u32, has_bias: u32, update_bias: u32, scale: f32 };
        var p = Params{
            .l = seq_len,
            .h = num_heads,
            .d = head_dim,
            .has_bias = if (pair_bias != null) 1 else 0,
            .update_bias = if (pair_bias != null and update_bias) 1 else 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        if (enc.cuda) |cu| {
            var pq = q.dev_ptr;
            var pk = k.dev_ptr;
            var pv = v.dev_ptr;
            var ppb = if (pair_bias) |pb| pb.dev_ptr else cu.dummy_ptr;
            var po = out.dev_ptr;
            var args = [_]?*anyopaque{ &pq, &pk, &pv, &ppb, &po, &p };
            const func = if (head_dim == 40) cu.fn_attn_d40.? else if (head_dim == 24) cu.fn_attn_d24.? else cu.fn_attn.?;
            cu.launch(func, seq_len, num_heads, 1, 32, 1, 1, &args);
            return;
        }
        const attn_pso = if (head_dim == 40) self.pso_attn_d40.? else if (head_dim == 24) self.pso_attn_d24.? else self.pso_attn.?;
        enc.setPso(attn_pso);
        enc.setBuf(q, 0, 0);
        enc.setBuf(k, 0, 1);
        enc.setBuf(v, 0, 2);
        enc.setBuf(if (pair_bias) |pb| pb else self.dummy_buf, 0, 3);
        enc.setBuf(out, 0, 4);
        enc.setBytes(&p, @sizeOf(Params), 5);
        enc.dispatch(
            .{ .width = seq_len, .height = num_heads, .depth = 1 },
            .{ .width = 32, .height = 1, .depth = 1 },
        );
    }

    pub fn encTimestepFreq(self: *const MetalContext, enc: Encoder, out: GpuBuf, t: f32) void {
        if (enc.cuda) |cu| {
            var po = out.dev_ptr;
            var tv = t;
            var args = [_]?*anyopaque{ &po, &tv };
            cu.launch(cu.fn_timestep.?, 1, 1, 1, 128, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_timestep.?);
        enc.setBuf(out, 0, 0);
        enc.setBytes(&t, @sizeOf(f32), 1);
        enc.dispatch(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    pub fn encAdd(self: *const MetalContext, enc: Encoder, dst: GpuBuf, src: GpuBuf, n: u32) void {
        if (n == 0) return;
        if (enc.cuda) |cu| {
            var pd = dst.dev_ptr;
            var ps = src.dev_ptr;
            var nv = n;
            var args = [_]?*anyopaque{ &pd, &ps, &nv };
            cu.launch(cu.fn_add.?, (@as(usize, n) + 255) / 256, 1, 1, 256, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_add.?);
        enc.setBuf(dst, 0, 0);
        enc.setBuf(src, 0, 1);
        enc.setBytes(&n, @sizeOf(u32), 2);
        enc.dispatch(.{ .width = (@as(usize, n) + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encZero(self: *const MetalContext, enc: Encoder, dst: GpuBuf, n: u32) void {
        if (n == 0) return;
        if (enc.cuda) |cu| {
            var pd = dst.dev_ptr;
            var nv = n;
            var args = [_]?*anyopaque{ &pd, &nv };
            cu.launch(cu.fn_zero.?, (@as(usize, n) + 255) / 256, 1, 1, 256, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_zero.?);
        enc.setBuf(dst, 0, 0);
        enc.setBytes(&n, @sizeOf(u32), 1);
        enc.dispatch(.{ .width = (@as(usize, n) + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encGateAdd(self: *const MetalContext, enc: Encoder, seq: GpuBuf, tmp: GpuBuf, mod_all: GpuBuf, l: u32, d: u32, mod_off: u32) void {
        const Params = extern struct { l: u32, d: u32, mod_off: u32 };
        var p = Params{ .l = l, .d = d, .mod_off = mod_off };
        if (enc.cuda) |cu| {
            var ps = seq.dev_ptr;
            var pt = tmp.dev_ptr;
            var pm = mod_all.dev_ptr;
            var args = [_]?*anyopaque{ &ps, &pt, &pm, &p };
            cu.launch(cu.fn_gate_add.?, (@as(usize, d) + 63) / 64, (@as(usize, l) + 3) / 4, 1, 64, 4, 1, &args);
            return;
        }
        enc.setPso(self.pso_gate_add.?);
        enc.setBuf(seq, 0, 0);
        enc.setBuf(tmp, 0, 1);
        enc.setBuf(mod_all, 0, 2);
        enc.setBytes(&p, @sizeOf(Params), 3);
        enc.dispatch(
            .{ .width = (@as(usize, d) + 63) / 64, .height = (@as(usize, l) + 3) / 4, .depth = 1 },
            .{ .width = 64, .height = 4, .depth = 1 },
        );
    }

    pub fn encLnNoAffineMod(
        self: *const MetalContext,
        enc: Encoder,
        x: GpuBuf,
        mod_all: GpuBuf,
        out: GpuBuf,
        l: u32,
        d: u32,
        shift_off: u32,
        scale_off: u32,
        eps: f32,
    ) void {
        const Params = extern struct { l: u32, d: u32, shift_off: u32, scale_off: u32, eps: f32 };
        var p = Params{ .l = l, .d = d, .shift_off = shift_off, .scale_off = scale_off, .eps = eps };
        if (enc.cuda) |cu| {
            var px = x.dev_ptr;
            var pm = mod_all.dev_ptr;
            var po = out.dev_ptr;
            var args = [_]?*anyopaque{ &px, &pm, &po, &p };
            cu.launch(cu.fn_ln_mod.?, l, 1, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_ln_mod.?);
        enc.setBuf(x, 0, 0);
        enc.setBuf(mod_all, 0, 1);
        enc.setBuf(out, 0, 2);
        enc.setBytes(&p, @sizeOf(Params), 3);
        enc.dispatch(.{ .width = l, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encLnAffine(
        self: *const MetalContext,
        enc: Encoder,
        x: GpuBuf,
        w: GpuBuf,
        b: GpuBuf,
        out: GpuBuf,
        l: u32,
        d: u32,
        eps: f32,
    ) void {
        const Params = extern struct { l: u32, d: u32, eps: f32 };
        var p = Params{ .l = l, .d = d, .eps = eps };
        if (enc.cuda) |cu| {
            var px = x.dev_ptr;
            var pw = w.dev_ptr;
            var pb = b.dev_ptr;
            var po = out.dev_ptr;
            var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &p };
            cu.launch(cu.fn_ln_aff.?, l, 1, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_ln_aff.?);
        enc.setBuf(x, 0, 0);
        enc.setBuf(w, 0, 1);
        enc.setBuf(b, 0, 2);
        enc.setBuf(out, 0, 3);
        enc.setBytes(&p, @sizeOf(Params), 4);
        enc.dispatch(.{ .width = l, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encConcatSeq(self: *const MetalContext, enc: Encoder, lig_seq: GpuBuf, prot_seq: GpuBuf, seq: GpuBuf, n_lig_cls: u32, n_prot: u32, d: u32) void {
        const Params = extern struct { n_lig_cls: u32, n_prot: u32, d: u32 };
        var p = Params{ .n_lig_cls = n_lig_cls, .n_prot = n_prot, .d = d };
        const total = (n_lig_cls + n_prot) * d;
        if (enc.cuda) |cu| {
            var pl = lig_seq.dev_ptr;
            var pp = prot_seq.dev_ptr;
            var ps = seq.dev_ptr;
            var args = [_]?*anyopaque{ &pl, &pp, &ps, &p };
            cu.launch(cu.fn_concat.?, (@as(usize, total) + 255) / 256, 1, 1, 256, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_concat.?);
        enc.setBuf(lig_seq, 0, 0);
        enc.setBuf(prot_seq, 0, 1);
        enc.setBuf(seq, 0, 2);
        enc.setBytes(&p, @sizeOf(Params), 3);
        enc.dispatch(.{ .width = (@as(usize, total) + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encDistFeatures(
        self: *const MetalContext,
        enc: Encoder,
        pos: GpuBuf,
        node_types: GpuBuf,
        means: GpuBuf,
        stds: GpuBuf,
        mul: GpuBuf,
        bias: GpuBuf,
        g_in: GpuBuf,
        dlm_in: GpuBuf,
        dlm_neg: GpuBuf,
        l_lig: u32,
        l_prot: u32,
        num_types: u32,
        has_prot: bool,
    ) void {
        const Params = extern struct { l_lig: u32, l_prot: u32, num_types: u32, has_prot: u32 };
        var p = Params{ .l_lig = l_lig, .l_prot = l_prot, .num_types = num_types, .has_prot = if (has_prot) 1 else 0 };
        const n_pairs = l_lig * l_lig + (if (has_prot) l_prot * l_lig else 0);
        if (enc.cuda) |cu| {
            var p0 = pos.dev_ptr;
            var p1 = node_types.dev_ptr;
            var p2 = means.dev_ptr;
            var p3 = stds.dev_ptr;
            var p4 = mul.dev_ptr;
            var p5 = bias.dev_ptr;
            var p6 = g_in.dev_ptr;
            var p7 = dlm_in.dev_ptr;
            var p8 = dlm_neg.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8, &p };
            cu.launch(cu.fn_dist_feat.?, (@as(usize, n_pairs) + 63) / 64, 1, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_dist_feat.?);
        enc.setBuf(pos, 0, 0);
        enc.setBuf(node_types, 0, 1);
        enc.setBuf(means, 0, 2);
        enc.setBuf(stds, 0, 3);
        enc.setBuf(mul, 0, 4);
        enc.setBuf(bias, 0, 5);
        enc.setBuf(g_in, 0, 6);
        enc.setBuf(dlm_in, 0, 7);
        enc.setBuf(dlm_neg, 0, 8);
        enc.setBytes(&p, @sizeOf(Params), 9);
        enc.dispatch(.{ .width = (@as(usize, n_pairs) + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encDistScatter(
        self: *const MetalContext,
        enc: Encoder,
        edge_h: GpuBuf,
        vec_h: GpuBuf,
        vec_neg_h: GpuBuf,
        out_pair: GpuBuf,
        l_lig: u32,
        l_prot: u32,
        num_types: u32,
        has_prot: bool,
    ) void {
        const Params = extern struct { l_lig: u32, l_prot: u32, num_types: u32, has_prot: u32 };
        var p = Params{ .l_lig = l_lig, .l_prot = l_prot, .num_types = num_types, .has_prot = if (has_prot) 1 else 0 };
        const n_pairs = l_lig * l_lig + (if (has_prot) l_prot * l_lig else 0);
        if (enc.cuda) |cu| {
            var p0 = edge_h.dev_ptr;
            var p1 = vec_h.dev_ptr;
            var p2 = vec_neg_h.dev_ptr;
            var p3 = out_pair.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p3, &p };
            cu.launch(cu.fn_dist_scatter.?, (@as(usize, n_pairs) + 63) / 64, 1, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_dist_scatter.?);
        enc.setBuf(edge_h, 0, 0);
        enc.setBuf(vec_h, 0, 1);
        enc.setBuf(vec_neg_h, 0, 2);
        enc.setBuf(out_pair, 0, 3);
        enc.setBytes(&p, @sizeOf(Params), 4);
        enc.dispatch(.{ .width = (@as(usize, n_pairs) + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encTorPoolAdd(self: *const MetalContext, enc: Encoder, tor_in: GpuBuf, seq: GpuBuf, mask_rot: GpuBuf, nb: u32, n_lig: u32, d: u32) void {
        const Params = extern struct { nb: u32, n_lig: u32, d: u32 };
        var p = Params{ .nb = nb, .n_lig = n_lig, .d = d };
        if (enc.cuda) |cu| {
            var p0 = tor_in.dev_ptr;
            var p1 = seq.dev_ptr;
            var p2 = mask_rot.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p2, &p };
            cu.launch(cu.fn_tor_pool.?, (@as(usize, d) + 63) / 64, nb, 1, 64, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_tor_pool.?);
        enc.setBuf(tor_in, 0, 0);
        enc.setBuf(seq, 0, 1);
        enc.setBuf(mask_rot, 0, 2);
        enc.setBytes(&p, @sizeOf(Params), 3);
        enc.dispatch(.{ .width = (@as(usize, d) + 63) / 64, .height = nb, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn encRope1D(self: *const MetalContext, enc: Encoder, vec: GpuBuf, inv_freq: GpuBuf, l: u32, h: u32, d: u32) void {
        const Params = extern struct { l: u32, h: u32, d: u32 };
        var p = Params{ .l = l, .h = h, .d = d };
        const half_d: usize = d / 2;
        const tx: usize = @min(half_d, 32);
        if (enc.cuda) |cu| {
            var p0 = vec.dev_ptr;
            var p1 = inv_freq.dev_ptr;
            var args = [_]?*anyopaque{ &p0, &p1, &p };
            cu.launch(cu.fn_rope.?, (half_d + tx - 1) / tx, h, l, tx, 1, 1, &args);
            return;
        }
        enc.setPso(self.pso_rope.?);
        enc.setBuf(vec, 0, 0);
        enc.setBuf(inv_freq, 0, 1);
        enc.setBytes(&p, @sizeOf(Params), 2);
        enc.dispatch(
            .{ .width = (half_d + tx - 1) / tx, .height = h, .depth = l },
            .{ .width = tx, .height = 1, .depth = 1 },
        );
    }
};
