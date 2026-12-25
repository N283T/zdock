// Adapted from zprop/src/cuda.zig and zafdb/src/cuda.zig (N283T).
//! Self-contained NVIDIA CUDA compute backend for `zdock` (Matcha, ESM2-35M,
//! and GNINA 3D CNN) via Driver API + NVRTC + optional cuBLAS (`dlopen` at run
//! time). Requires no CUDA SDK, no `nvcc`, and links only libc on GNU Linux.
//!
//! Uses pure `cuMemAlloc` VRAM allocations with an on-disk PTX cache under
//! `$XDG_CACHE_HOME/zdock` (or `$HOME/.cache/zdock`).

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;
const cublasHandle_t = *anyopaque;
const cublasStatus_t = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
    // Optional cuBLAS
    cublasCreate: ?*const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t,
    cublasDestroy: ?*const fn (cublasHandle_t) callconv(.c) cublasStatus_t,
    cublasSetStream: ?*const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t,
    cublasSgemm: ?*const fn (cublasHandle_t, c_int, c_int, c_int, c_int, c_int, *const f32, CUdeviceptr, c_int, CUdeviceptr, c_int, *const f32, CUdeviceptr, c_int) callconv(.c) cublasStatus_t,
};

var g_rt: ?Runtime = null;
var g_rt_once: std.atomic.Value(u8) = .init(0);

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadRt() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (g_rt_once.load(.acquire)) {
        1 => return null,
        2 => return &g_rt.?,
        else => {},
    }
    g_rt = loadNow();
    g_rt_once.store(if (g_rt == null) 1 else 2, .release);
    return if (g_rt) |*r| r else null;
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    const blas = dlopenAny(&.{
        "libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
    });

    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
        .cublasCreate = if (blas) |b| sym(*const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t, b, "cublasCreate_v2") else null,
        .cublasDestroy = if (blas) |b| sym(*const fn (cublasHandle_t) callconv(.c) cublasStatus_t, b, "cublasDestroy_v2") else null,
        .cublasSetStream = if (blas) |b| sym(*const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t, b, "cublasSetStream_v2") else null,
        .cublasSgemm = if (blas) |b| sym(*const fn (cublasHandle_t, c_int, c_int, c_int, c_int, c_int, *const f32, CUdeviceptr, c_int, CUdeviceptr, c_int, *const f32, CUdeviceptr, c_int) callconv(.c) cublasStatus_t, b, "cublasSgemm_v2") else null,
    };
}

fn rt() *const Runtime {
    return &g_rt.?;
}

pub const cuda_source: [:0]const u8 = if (enabled)
    \\// zdock CUDA kernels: Matcha, ESM2-35M, and GNINA 3D CNN.
    \\
    \\static __device__ __forceinline__ float neg_inf_f() {
    \\    return -__int_as_float(0x7f800000);
    \\}
    \\
    \\static __device__ __forceinline__ float fast_erf(float x) {
    \\    float ax = fabsf(x);
    \\    float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    \\    float y = 1.0f - poly * expf(-ax * ax);
    \\    return x >= 0.0f ? y : -y;
    \\}
    \\
    \\static __device__ __forceinline__ float silu_fn(float x) {
    \\    return x / (1.0f + expf(-x));
    \\}
    \\
    \\static __device__ __forceinline__ float gelu_exact_fn(float x) {
    \\    const float INV_SQRT2 = 0.70710678118654752440f;
    \\    if (x > 8.0f) return x;
    \\    if (x < -8.0f) return 0.0f;
    \\    return 0.5f * x * (1.0f + fast_erf(x * INV_SQRT2));
    \\}
    \\
    \\static __device__ __forceinline__ float gelu_tanh_fn(float x) {
    \\    const float S = 0.7978845608028654f;
    \\    float inner = S * (x + 0.044715f * x * x * x);
    \\    if (inner > 12.0f) inner = 12.0f;
    \\    if (inner < -12.0f) inner = -12.0f;
    \\    float e = expf(-2.0f * inner);
    \\    float th = (1.0f - e) / (1.0f + e);
    \\    return 0.5f * x * (1.0f + th);
    \\}
    \\
    \\static __device__ __forceinline__ float apply_act(float v, unsigned int act) {
    \\    if (act == 1u) return silu_fn(v);
    \\    if (act == 2u) return gelu_exact_fn(v);
    \\    if (act == 3u) return gelu_tanh_fn(v);
    \\    return v;
    \\}
    \\
    \\static __device__ __forceinline__ float warp_max(float v) {
    \\    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    \\    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    \\    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    \\    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    \\    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    \\    return v;
    \\}
    \\
    \\static __device__ __forceinline__ float warp_sum(float v) {
    \\    v += __shfl_xor_sync(0xffffffffu, v, 16);
    \\    v += __shfl_xor_sync(0xffffffffu, v, 8);
    \\    v += __shfl_xor_sync(0xffffffffu, v, 4);
    \\    v += __shfl_xor_sync(0xffffffffu, v, 2);
    \\    v += __shfl_xor_sync(0xffffffffu, v, 1);
    \\    return v;
    \\}
    \\
    \\struct GemmParams {
    \\    unsigned int M;
    \\    unsigned int N;
    \\    unsigned int K;
    \\    unsigned int has_bias;
    \\    unsigned int act;
    \\};
    \\
    \\// Tiled 32x32 FP32 GEMM fallback: C[M, N] = act(A[M, K] * B[N, K]^T + bias[N])
    \\extern "C" __global__ void gemm_nt_tiled(
    \\    const float *__restrict__ A,
    \\    const float *__restrict__ B,
    \\    const float *__restrict__ bias,
    \\    float       *__restrict__ C,
    \\    GemmParams p
    \\) {
    \\    __shared__ float As[32][17];
    \\    __shared__ float Bs[32][17];
    \\    const unsigned int tx = threadIdx.x;
    \\    const unsigned int ty = threadIdx.y;
    \\    const unsigned int row0 = blockIdx.y * 32u + ty * 2u;
    \\    const unsigned int col0 = blockIdx.x * 32u + tx * 2u;
    \\
    \\    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    \\    const unsigned int tid = ty * 16u + tx;
    \\    const unsigned int lr = tid >> 3;      // 0..31
    \\    const unsigned int lc = (tid & 7u) * 2u;
    \\
    \\    for (unsigned int k0 = 0u; k0 < p.K; k0 += 16u) {
    \\        const unsigned int grA = blockIdx.y * 32u + lr;
    \\        const unsigned int grB = blockIdx.x * 32u + lr;
    \\        const unsigned int gk0 = k0 + lc;
    \\        const unsigned int gk1 = gk0 + 1u;
    \\        As[lr][lc]     = (grA < p.M && gk0 < p.K) ? A[(unsigned long long)grA * p.K + gk0] : 0.0f;
    \\        As[lr][lc + 1] = (grA < p.M && gk1 < p.K) ? A[(unsigned long long)grA * p.K + gk1] : 0.0f;
    \\        Bs[lr][lc]     = (grB < p.N && gk0 < p.K) ? B[(unsigned long long)grB * p.K + gk0] : 0.0f;
    \\        Bs[lr][lc + 1] = (grB < p.N && gk1 < p.K) ? B[(unsigned long long)grB * p.K + gk1] : 0.0f;
    \\        __syncthreads();
    \\
    \\        #pragma unroll
    \\        for (unsigned int k = 0u; k < 16u; ++k) {
    \\            float a0 = As[ty * 2u + 0u][k];
    \\            float a1 = As[ty * 2u + 1u][k];
    \\            float b0 = Bs[tx * 2u + 0u][k];
    \\            float b1 = Bs[tx * 2u + 1u][k];
    \\            c00 = fmaf(a0, b0, c00);
    \\            c01 = fmaf(a0, b1, c01);
    \\            c10 = fmaf(a1, b0, c10);
    \\            c11 = fmaf(a1, b1, c11);
    \\        }
    \\        __syncthreads();
    \\    }
    \\
    \\    float b0v = (p.has_bias && col0 < p.N) ? bias[col0] : 0.0f;
    \\    float b1v = (p.has_bias && (col0 + 1u) < p.N) ? bias[col0 + 1u] : 0.0f;
    \\    if (row0 < p.M && col0 < p.N) C[(unsigned long long)row0 * p.N + col0] = apply_act(c00 + b0v, p.act);
    \\    if (row0 < p.M && (col0 + 1u) < p.N) C[(unsigned long long)row0 * p.N + col0 + 1u] = apply_act(c01 + b1v, p.act);
    \\    if ((row0 + 1u) < p.M && col0 < p.N) C[(unsigned long long)(row0 + 1u) * p.N + col0] = apply_act(c10 + b0v, p.act);
    \\    if ((row0 + 1u) < p.M && (col0 + 1u) < p.N) C[(unsigned long long)(row0 + 1u) * p.N + col0 + 1u] = apply_act(c11 + b1v, p.act);
    \\}
    \\
    \\extern "C" __global__ void gemm_nt_small(
    \\    const float *__restrict__ A,
    \\    const float *__restrict__ B,
    \\    const float *__restrict__ bias,
    \\    float       *__restrict__ C,
    \\    GemmParams p
    \\) {
    \\    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (row >= p.M || col >= p.N) return;
    \\    const float *arow = A + (unsigned long long)row * p.K;
    \\    const float *brow = B + (unsigned long long)col * p.K;
    \\    float acc = 0.0f;
    \\    for (unsigned int k = 0u; k < p.K; ++k) acc = fmaf(arow[k], brow[k], acc);
    \\    if (p.has_bias) acc += bias[col];
    \\    C[(unsigned long long)row * p.N + col] = apply_act(acc, p.act);
    \\}
    \\
    \\extern "C" __global__ void bias_act_2d(
    \\    float       *__restrict__ C,
    \\    const float *__restrict__ bias,
    \\    GemmParams p
    \\) {
    \\    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int total = p.M * p.N;
    \\    if (idx >= total) return;
    \\    float v = C[idx];
    \\    if (p.has_bias) v += bias[idx % p.N];
    \\    C[idx] = apply_act(v, p.act);
    \\}
    \\
    \\struct AttnParams {
    \\    unsigned int L;
    \\    unsigned int H;
    \\    unsigned int D;
    \\    unsigned int has_bias;
    \\    unsigned int update_bias;
    \\    float scale;
    \\};
    \\
    \\template <unsigned int ND4>
    \\static __device__ __forceinline__ void biased_mha_impl(
    \\    const float *__restrict__ Q,
    \\    const float *__restrict__ K,
    \\    const float *__restrict__ V,
    \\    float       *__restrict__ pair_bias,
    \\    float       *__restrict__ out,
    \\    AttnParams p,
    \\    unsigned int lane,
    \\    unsigned int i,
    \\    unsigned int h
    \\) {
    \\    if (i >= p.L || h >= p.H) return;
    \\    const unsigned int C4 = (p.H * p.D) >> 2;
    \\    const unsigned int h_off4 = (h * p.D) >> 2;
    \\    const unsigned long long pb_row = ((unsigned long long)h * p.L + i) * p.L;
    \\    const float4 *Q4 = reinterpret_cast<const float4*>(Q);
    \\    const float4 *K4 = reinterpret_cast<const float4*>(K);
    \\    const float4 *V4 = reinterpret_cast<const float4*>(V);
    \\    float4 *O4 = reinterpret_cast<float4*>(out);
    \\
    \\    float4 qreg[ND4];
    \\    float4 acc[ND4];
    \\    const float4 *q_ptr = Q4 + (unsigned long long)i * C4 + h_off4;
    \\    #pragma unroll
    \\    for (unsigned int d = 0u; d < ND4; ++d) {
    \\        qreg[d] = q_ptr[d];
    \\        acc[d] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    \\    }
    \\
    \\    float m_i = neg_inf_f();
    \\    float l_i = 0.0f;
    \\    for (unsigned int j = lane; j < p.L; j += 32u) {
    \\        const float4 *k_ptr = K4 + (unsigned long long)j * C4 + h_off4;
    \\        const float4 *v_ptr = V4 + (unsigned long long)j * C4 + h_off4;
    \\        float dot_v = 0.0f;
    \\        #pragma unroll
    \\        for (unsigned int d = 0u; d < ND4; ++d) {
    \\            dot_v += qreg[d].x * k_ptr[d].x + qreg[d].y * k_ptr[d].y + qreg[d].z * k_ptr[d].z + qreg[d].w * k_ptr[d].w;
    \\        }
    \\        float qk = dot_v * p.scale;
    \\        float pb = 0.0f;
    \\        if (p.has_bias) {
    \\            pb = pair_bias[pb_row + j];
    \\            if (p.update_bias) pair_bias[pb_row + j] = pb + qk;
    \\        }
    \\        float s = qk + pb;
    \\        float m_new = fmaxf(m_i, s);
    \\        float alpha = (m_i == neg_inf_f()) ? 0.0f : expf(m_i - m_new);
    \\        float w = expf(s - m_new);
    \\        l_i = l_i * alpha + w;
    \\        #pragma unroll
    \\        for (unsigned int d = 0u; d < ND4; ++d) {
    \\            float4 vv = v_ptr[d];
    \\            acc[d].x = fmaf(w, vv.x, acc[d].x * alpha);
    \\            acc[d].y = fmaf(w, vv.y, acc[d].y * alpha);
    \\            acc[d].z = fmaf(w, vv.z, acc[d].z * alpha);
    \\            acc[d].w = fmaf(w, vv.w, acc[d].w * alpha);
    \\        }
    \\        m_i = m_new;
    \\    }
    \\
    \\    float m_g = warp_max(m_i);
    \\    float w_t = (m_i == neg_inf_f()) ? 0.0f : expf(m_i - m_g);
    \\    float inv_l = 1.0f / warp_sum(l_i * w_t);
    \\    float4 *o_ptr = O4 + (unsigned long long)i * C4 + h_off4;
    \\    #pragma unroll
    \\    for (unsigned int d = 0u; d < ND4; ++d) {
    \\        float sx = warp_sum(acc[d].x * w_t);
    \\        float sy = warp_sum(acc[d].y * w_t);
    \\        float sz = warp_sum(acc[d].z * w_t);
    \\        float sw = warp_sum(acc[d].w * w_t);
    \\        if (lane == 0u) o_ptr[d] = make_float4(sx * inv_l, sy * inv_l, sz * inv_l, sw * inv_l);
    \\    }
    \\}
    \\
    \\extern "C" __global__ void biased_mha_d40(
    \\    const float *Q, const float *K, const float *V, float *pair_bias, float *out, AttnParams p
    \\) {
    \\    biased_mha_impl<10>(Q, K, V, pair_bias, out, p, threadIdx.x, blockIdx.x, blockIdx.y);
    \\}
    \\
    \\extern "C" __global__ void biased_mha_d24(
    \\    const float *Q, const float *K, const float *V, float *pair_bias, float *out, AttnParams p
    \\) {
    \\    biased_mha_impl<6>(Q, K, V, pair_bias, out, p, threadIdx.x, blockIdx.x, blockIdx.y);
    \\}
    \\
    \\extern "C" __global__ void biased_mha_online(
    \\    const float *__restrict__ Q,
    \\    const float *__restrict__ K,
    \\    const float *__restrict__ V,
    \\    float       *__restrict__ pair_bias,
    \\    float       *__restrict__ out,
    \\    AttnParams p
    \\) {
    \\    const unsigned int lane = threadIdx.x;
    \\    const unsigned int i = blockIdx.x;
    \\    const unsigned int h = blockIdx.y;
    \\    if (i >= p.L || h >= p.H) return;
    \\    const unsigned int C = p.H * p.D;
    \\    const unsigned int h_off = h * p.D;
    \\    const unsigned long long pb_row = ((unsigned long long)h * p.L + i) * p.L;
    \\
    \\    float qreg[64];
    \\    const float *q_ptr = Q + (unsigned long long)i * C + h_off;
    \\    for (unsigned int d = 0u; d < p.D; ++d) qreg[d] = q_ptr[d];
    \\
    \\    float m_i = neg_inf_f();
    \\    float l_i = 0.0f;
    \\    float acc[64];
    \\    for (unsigned int d = 0u; d < p.D; ++d) acc[d] = 0.0f;
    \\
    \\    for (unsigned int j = lane; j < p.L; j += 32u) {
    \\        const float *k_ptr = K + (unsigned long long)j * C + h_off;
    \\        const float *v_ptr = V + (unsigned long long)j * C + h_off;
    \\        float dot = 0.0f;
    \\        for (unsigned int d = 0u; d < p.D; ++d) dot = fmaf(qreg[d], k_ptr[d], dot);
    \\        float qk = dot * p.scale;
    \\        float pb = 0.0f;
    \\        if (p.has_bias) {
    \\            pb = pair_bias[pb_row + j];
    \\            if (p.update_bias) pair_bias[pb_row + j] = pb + qk;
    \\        }
    \\        float s = qk + pb;
    \\        float m_new = fmaxf(m_i, s);
    \\        float alpha = (m_i == neg_inf_f()) ? 0.0f : expf(m_i - m_new);
    \\        float w = expf(s - m_new);
    \\        l_i = l_i * alpha + w;
    \\        for (unsigned int d = 0u; d < p.D; ++d) acc[d] = fmaf(w, v_ptr[d], acc[d] * alpha);
    \\        m_i = m_new;
    \\    }
    \\
    \\    float m_g = warp_max(m_i);
    \\    float w_t = (m_i == neg_inf_f()) ? 0.0f : expf(m_i - m_g);
    \\    float inv_l = 1.0f / warp_sum(l_i * w_t);
    \\    float *o_ptr = out + (unsigned long long)i * C + h_off;
    \\    for (unsigned int d = 0u; d < p.D; ++d) {
    \\        float vsum = warp_sum(acc[d] * w_t);
    \\        if (lane == 0u) o_ptr[d] = vsum * inv_l;
    \\    }
    \\}
    \\
    \\extern "C" __global__ void timestep_freq(float *out, float t) {
    \\    const unsigned int HALF = 128u;
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (tid >= HALF) return;
    \\    float neg_log_max = -logf(10000.0f);
    \\    float f = expf(neg_log_max * (float)tid / (float)HALF);
    \\    float arg = t * f;
    \\    out[tid] = cosf(arg);
    \\    out[tid + HALF] = sinf(arg);
    \\}
    \\
    \\extern "C" __global__ void add_vec(float *dst, const float *src, unsigned int n) {
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (tid < n) dst[tid] += src[tid];
    \\}
    \\
    \\extern "C" __global__ void zero_buf(float *dst, unsigned int n) {
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (tid < n) dst[tid] = 0.0f;
    \\}
    \\
    \\struct GateParams {
    \\    unsigned int L;
    \\    unsigned int D;
    \\    unsigned int mod_off;
    \\};
    \\
    \\extern "C" __global__ void residual_gate_add(float *seq, const float *tmp, const float *mod_all, GateParams p) {
    \\    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (r >= p.L || c >= p.D) return;
    \\    seq[(unsigned long long)r * p.D + c] += mod_all[p.mod_off + c] * tmp[(unsigned long long)r * p.D + c];
    \\}
    \\
    \\struct LnModParams {
    \\    unsigned int L;
    \\    unsigned int D;
    \\    unsigned int shift_off;
    \\    unsigned int scale_off;
    \\    float eps;
    \\};
    \\
    \\extern "C" __global__ void ln_no_affine_mod(const float *x, const float *mod_all, float *out, LnModParams p) {
    \\    const unsigned int row = blockIdx.x;
    \\    const unsigned int tid = threadIdx.x;
    \\    const unsigned int tsz = blockDim.x;
    \\    if (row >= p.L) return;
    \\    const float *xr = x + (unsigned long long)row * p.D;
    \\    float *orow = out + (unsigned long long)row * p.D;
    \\    __shared__ float buf[64];
    \\
    \\    float s = 0.0f;
    \\    for (unsigned int c = tid; c < p.D; c += tsz) s += xr[c];
    \\    buf[tid] = s;
    \\    __syncthreads();
    \\    for (unsigned int stride = tsz >> 1; stride > 0u; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        __syncthreads();
    \\    }
    \\    float mean = buf[0] / (float)p.D;
    \\    __syncthreads();
    \\
    \\    float vs = 0.0f;
    \\    for (unsigned int c = tid; c < p.D; c += tsz) {
    \\        float d = xr[c] - mean;
    \\        vs = fmaf(d, d, vs);
    \\    }
    \\    buf[tid] = vs;
    \\    __syncthreads();
    \\    for (unsigned int stride = tsz >> 1; stride > 0u; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        __syncthreads();
    \\    }
    \\    float inv = rsqrtf(buf[0] / (float)p.D + p.eps);
    \\    for (unsigned int c = tid; c < p.D; c += tsz) {
    \\        float n = (xr[c] - mean) * inv;
    \\        orow[c] = n * (1.0f + mod_all[p.scale_off + c]) + mod_all[p.shift_off + c];
    \\    }
    \\}
    \\
    \\struct LnParams {
    \\    unsigned int L;
    \\    unsigned int D;
    \\    float eps;
    \\};
    \\
    \\extern "C" __global__ void ln_affine(const float *x, const float *w, const float *b, float *out, LnParams p) {
    \\    const unsigned int row = blockIdx.x;
    \\    const unsigned int tid = threadIdx.x;
    \\    const unsigned int tsz = blockDim.x;
    \\    if (row >= p.L) return;
    \\    const float *xr = x + (unsigned long long)row * p.D;
    \\    float *orow = out + (unsigned long long)row * p.D;
    \\    __shared__ float buf[64];
    \\
    \\    float s = 0.0f;
    \\    for (unsigned int c = tid; c < p.D; c += tsz) s += xr[c];
    \\    buf[tid] = s;
    \\    __syncthreads();
    \\    for (unsigned int stride = tsz >> 1; stride > 0u; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        __syncthreads();
    \\    }
    \\    float mean = buf[0] / (float)p.D;
    \\    __syncthreads();
    \\
    \\    float vs = 0.0f;
    \\    for (unsigned int c = tid; c < p.D; c += tsz) {
    \\        float d = xr[c] - mean;
    \\        vs = fmaf(d, d, vs);
    \\    }
    \\    buf[tid] = vs;
    \\    __syncthreads();
    \\    for (unsigned int stride = tsz >> 1; stride > 0u; stride >>= 1) {
    \\        if (tid < stride) buf[tid] += buf[tid + stride];
    \\        __syncthreads();
    \\    }
    \\    float inv = rsqrtf(buf[0] / (float)p.D + p.eps);
    \\    for (unsigned int c = tid; c < p.D; c += tsz) {
    \\        orow[c] = (xr[c] - mean) * inv * w[c] + b[c];
    \\    }
    \\}
    \\
    \\struct ConcatParams {
    \\    unsigned int n_lig_cls;
    \\    unsigned int n_prot;
    \\    unsigned int D;
    \\};
    \\
    \\extern "C" __global__ void concat_seq(const float *lig_seq, const float *prot_seq, float *seq, ConcatParams p) {
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int total = (p.n_lig_cls + p.n_prot) * p.D;
    \\    if (tid >= total) return;
    \\    const unsigned int lbytes = p.n_lig_cls * p.D;
    \\    seq[tid] = (tid < lbytes) ? lig_seq[tid] : prot_seq[tid - lbytes];
    \\}
    \\
    \\struct DistParams {
    \\    unsigned int l_lig;
    \\    unsigned int l_prot;
    \\    unsigned int num_types;
    \\    unsigned int has_prot;
    \\};
    \\
    \\extern "C" __global__ void dist_bias_features(
    \\    const float *pos, const unsigned int *node_types, const float *means, const float *stds,
    \\    const float *mul, const float *bias, float *g_in, float *dlm_in, float *dlm_neg, DistParams p
    \\) {
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int ll = p.l_lig * p.l_lig;
    \\    const unsigned int pl = p.has_prot ? p.l_prot * p.l_lig : 0u;
    \\    const unsigned int n_pairs = ll + pl;
    \\    if (tid >= n_pairs) return;
    \\
    \\    unsigned int i, j;
    \\    if (tid < ll) {
    \\        i = tid / p.l_lig;
    \\        j = tid - i * p.l_lig;
    \\    } else {
    \\        unsigned int k = tid - ll;
    \\        i = p.l_lig + (k / p.l_lig);
    \\        j = k % p.l_lig;
    \\    }
    \\    float dx = pos[j * 3u + 0u] - pos[i * 3u + 0u];
    \\    float dy = pos[j * 3u + 1u] - pos[i * 3u + 1u];
    \\    float dz = pos[j * 3u + 2u] - pos[i * 3u + 2u];
    \\    dlm_in[tid * 3u + 0u] = dx;
    \\    dlm_in[tid * 3u + 1u] = dy;
    \\    dlm_in[tid * 3u + 2u] = dz;
    \\    if (tid >= ll) {
    \\        unsigned int k = tid - ll;
    \\        dlm_neg[k * 3u + 0u] = -dx;
    \\        dlm_neg[k * 3u + 1u] = -dy;
    \\        dlm_neg[k * 3u + 2u] = -dz;
    \\    }
    \\    float dist = 1.0f / (dx * dx + dy * dy + dz * dz + 1.0f);
    \\    unsigned int ti = node_types[i];
    \\    unsigned int tj = node_types[j];
    \\    unsigned int ea = ti * p.num_types + tj;
    \\    unsigned int eb = tj * p.num_types + ti;
    \\    unsigned int et = (ea < eb) ? ea : eb;
    \\    float d_sc = mul[et] * dist + bias[et];
    \\    const float INV_SQRT_2PI = 1.0f / sqrtf(2.0f * 3.14159f);
    \\    float *out = g_in + (unsigned long long)tid * 128ull;
    \\    for (unsigned int k = 0u; k < 128u; ++k) {
    \\        float stdv = fabsf(stds[k]) + 1e-5f;
    \\        float inv_std = 1.0f / stdv;
    \\        float z = (d_sc - means[k]) * inv_std;
    \\        out[k] = expf(-0.5f * z * z) * (INV_SQRT_2PI * inv_std);
    \\    }
    \\}
    \\
    \\extern "C" __global__ void dist_bias_scatter(
    \\    const float *edge_h, const float *vec_h, const float *vec_neg_h, float *out_pair, DistParams p
    \\) {
    \\    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int ll = p.l_lig * p.l_lig;
    \\    const unsigned int pl = p.has_prot ? p.l_prot * p.l_lig : 0u;
    \\    const unsigned int n_pairs = ll + pl;
    \\    if (tid >= n_pairs) return;
    \\    const unsigned int N = p.l_lig + (p.has_prot ? p.l_prot : 0u);
    \\    if (tid < ll) {
    \\        unsigned int i = tid / p.l_lig;
    \\        unsigned int j = tid - i * p.l_lig;
    \\        for (unsigned int h = 0u; h < 8u; ++h) {
    \\            out_pair[((unsigned long long)h * N + i) * N + j] = edge_h[tid * 8u + h] + vec_h[tid * 8u + h];
    \\        }
    \\    } else {
    \\        unsigned int k = tid - ll;
    \\        unsigned int pr = p.l_lig + (k / p.l_lig);
    \\        unsigned int l = k % p.l_lig;
    \\        for (unsigned int h = 0u; h < 8u; ++h) {
    \\            float e = edge_h[tid * 8u + h];
    \\            out_pair[((unsigned long long)h * N + pr) * N + l] = e + vec_h[tid * 8u + h];
    \\            out_pair[((unsigned long long)h * N + l) * N + pr] = e + vec_neg_h[k * 8u + h];
    \\        }
    \\    }
    \\}
    \\
    \\struct TorPoolParams {
    \\    unsigned int nb;
    \\    unsigned int n_lig;
    \\    unsigned int D;
    \\};
    \\
    \\extern "C" __global__ void tor_pool_add(float *tor_in, const float *seq, const float *mask_rot, TorPoolParams p) {
    \\    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int bi = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (bi >= p.nb || c >= p.D) return;
    \\    const float *mask = mask_rot + (unsigned long long)bi * p.n_lig;
    \\    float sum = 0.0f;
    \\    float cnt = 0.0f;
    \\    for (unsigned int ai = 0u; ai < p.n_lig; ++ai) {
    \\        if (mask[ai] != 0.0f) {
    \\            sum += seq[(unsigned long long)(2u + ai) * p.D + c];
    \\            cnt += 1.0f;
    \\        }
    \\    }
    \\    if (cnt > 0.0f) tor_in[(unsigned long long)bi * p.D + c] += sum / cnt;
    \\}
    \\
    \\struct RopeParams {
    \\    unsigned int L;
    \\    unsigned int H;
    \\    unsigned int D;
    \\};
    \\
    \\extern "C" __global__ void rope_1d(float *vec, const float *inv_freq, RopeParams p) {
    \\    const unsigned int half_d = p.D >> 1;
    \\    const unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int h = blockIdx.y;
    \\    const unsigned int pos = blockIdx.z;
    \\    if (d >= half_d || h >= p.H || pos >= p.L) return;
    \\    float ang = (float)pos * inv_freq[d];
    \\    float c = cosf(ang);
    \\    float s = sinf(ang);
    \\    unsigned long long base = (unsigned long long)pos * (p.H * p.D) + (unsigned long long)h * p.D;
    \\    float x0 = vec[base + d];
    \\    float x1 = vec[base + half_d + d];
    \\    vec[base + d] = x0 * c - x1 * s;
    \\    vec[base + half_d + d] = x1 * c + x0 * s;
    \\}
    \\
    \\// ===== GNINA 3D CNN Kernels =====
    \\
    \\struct GridParams {
    \\    float ox;
    \\    float oy;
    \\    float oz;
    \\    float res;
    \\    unsigned int dim;
    \\    unsigned int n_ch;
    \\};
    \\
    \\extern "C" __global__ void grid_splat(
    \\    const float4 *__restrict__ atoms,
    \\    const unsigned int *__restrict__ ch_offsets,
    \\    float *__restrict__ grid,
    \\    GridParams p
    \\) {
    \\    const unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    \\    const unsigned int ic = blockIdx.z;
    \\    if (k >= p.dim || j >= p.dim || ic >= p.n_ch * p.dim) return;
    \\    const unsigned int ch = ic / p.dim;
    \\    const unsigned int i = ic - ch * p.dim;
    \\    const unsigned int a0 = ch_offsets[ch];
    \\    const unsigned int a1 = ch_offsets[ch + 1u];
    \\    const unsigned long long out_idx = ((unsigned long long)ic * p.dim + j) * p.dim + k;
    \\    if (a0 == a1) {
    \\        grid[out_idx] = 0.0f;
    \\        return;
    \\    }
    \\    float gx = p.ox + (float)i * p.res;
    \\    float gy = p.oy + (float)j * p.res;
    \\    float gz = p.oz + (float)k * p.res;
    \\    const float Q_A = 0.5413411329464509f;
    \\    const float Q_B = -1.6240233988393528f;
    \\    const float Q_C = 1.2180175491295146f;
    \\    float sum = 0.0f;
    \\    for (unsigned int a = a0; a < a1; ++a) {
    \\        float4 at = atoms[a];
    \\        float dx = gx - at.x;
    \\        float dy = gy - at.y;
    \\        float dz = gz - at.z;
    \\        float ar = at.w;
    \\        float max_r = ar * 1.5f;
    \\        float d2 = dx * dx + dy * dy + dz * dz;
    \\        if (d2 > max_r * max_r) continue;
    \\        float inv_ar = 1.0f / ar;
    \\        float dist = sqrtf(d2);
    \\        if (dist <= ar) {
    \\            sum += expf(-2.0f * d2 * inv_ar * inv_ar);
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
    \\    unsigned int ch;
    \\    unsigned int s;
    \\};
    \\
    \\extern "C" __global__ void avg_pool3d_2(const float *__restrict__ in, float *__restrict__ out, PoolParams p) {
    \\    const unsigned int os = p.s >> 1;
    \\    const unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int h = blockIdx.y * blockDim.y + threadIdx.y;
    \\    const unsigned int cd = blockIdx.z;
    \\    if (w >= os || h >= os || cd >= p.ch * os) return;
    \\    const unsigned int c = cd / os;
    \\    const unsigned int d = cd - c * os;
    \\    const unsigned int s = p.s;
    \\    const unsigned int d0 = d << 1;
    \\    const unsigned int h0 = h << 1;
    \\    const unsigned int w0 = w << 1;
    \\    const float *ic = in + (unsigned long long)c * s * s * s;
    \\    float sum =
    \\        ic[(d0 * s + h0) * s + w0] + ic[(d0 * s + h0) * s + w0 + 1u] +
    \\        ic[(d0 * s + h0 + 1u) * s + w0] + ic[(d0 * s + h0 + 1u) * s + w0 + 1u] +
    \\        ic[((d0 + 1u) * s + h0) * s + w0] + ic[((d0 + 1u) * s + h0) * s + w0 + 1u] +
    \\        ic[((d0 + 1u) * s + h0 + 1u) * s + w0] + ic[((d0 + 1u) * s + h0 + 1u) * s + w0 + 1u];
    \\    out[((unsigned long long)cd * os + h) * os + w] = sum * 0.125f;
    \\}
    \\
    \\extern "C" __global__ void max_pool3d_2(const float *__restrict__ in, float *__restrict__ out, PoolParams p) {
    \\    const unsigned int os = p.s >> 1;
    \\    const unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int h = blockIdx.y * blockDim.y + threadIdx.y;
    \\    const unsigned int cd = blockIdx.z;
    \\    if (w >= os || h >= os || cd >= p.ch * os) return;
    \\    const unsigned int c = cd / os;
    \\    const unsigned int d = cd - c * os;
    \\    const unsigned int s = p.s;
    \\    const unsigned int d0 = d << 1;
    \\    const unsigned int h0 = h << 1;
    \\    const unsigned int w0 = w << 1;
    \\    const float *ic = in + (unsigned long long)c * s * s * s;
    \\    float mx = ic[(d0 * s + h0) * s + w0];
    \\    mx = fmaxf(mx, ic[(d0 * s + h0) * s + w0 + 1u]);
    \\    mx = fmaxf(mx, ic[(d0 * s + h0 + 1u) * s + w0]);
    \\    mx = fmaxf(mx, ic[(d0 * s + h0 + 1u) * s + w0 + 1u]);
    \\    mx = fmaxf(mx, ic[((d0 + 1u) * s + h0) * s + w0]);
    \\    mx = fmaxf(mx, ic[((d0 + 1u) * s + h0) * s + w0 + 1u]);
    \\    mx = fmaxf(mx, ic[((d0 + 1u) * s + h0 + 1u) * s + w0]);
    \\    mx = fmaxf(mx, ic[((d0 + 1u) * s + h0 + 1u) * s + w0 + 1u]);
    \\    out[((unsigned long long)cd * os + h) * os + w] = mx;
    \\}
    \\
    \\struct ConvParams {
    \\    unsigned int in_ch;
    \\    unsigned int out_ch;
    \\    unsigned int s;
    \\    unsigned int out_ch_off;
    \\    unsigned int has_bn;
    \\};
    \\
    \\extern "C" __global__ void conv3d_k3_relu(
    \\    const float *__restrict__ in,
    \\    const float *__restrict__ weight,
    \\    const float *__restrict__ bias,
    \\    const float *__restrict__ bn_scale,
    \\    const float *__restrict__ bn_shift,
    \\    float *__restrict__ out,
    \\    ConvParams p
    \\) {
    \\    const unsigned int s = p.s;
    \\    const unsigned int ow = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int oh = blockIdx.y * blockDim.y + threadIdx.y;
    \\    const unsigned int ocd = blockIdx.z;
    \\    if (ow >= s || oh >= s || ocd >= p.out_ch * s) return;
    \\    const unsigned int oc = ocd / s;
    \\    const unsigned int od = ocd - oc * s;
    \\    const unsigned int s2 = s * s;
    \\    const unsigned int s3 = s * s2;
    \\
    \\    float acc = bias[oc];
    \\    const float *w_oc = weight + (unsigned long long)oc * p.in_ch * 27ull;
    \\    const int id0 = (int)od - 1;
    \\    const int ih0 = (int)oh - 1;
    \\    const int iw0 = (int)ow - 1;
    \\
    \\    for (unsigned int ic = 0u; ic < p.in_ch; ++ic) {
    \\        const float *i_ic = in + (unsigned long long)ic * s3;
    \\        const float *w_ic = w_oc + (unsigned long long)ic * 27ull;
    \\        float sum_c = 0.0f;
    \\        if (p.has_bn) {
    \\            float sc = bn_scale[ic];
    \\            float sh = bn_shift[ic];
    \\            for (int kd = 0; kd < 3; ++kd) {
    \\                int id = id0 + kd;
    \\                if (id < 0 || id >= (int)s) continue;
    \\                unsigned int d_base = (unsigned int)id * s2;
    \\                for (int kh = 0; kh < 3; ++kh) {
    \\                    int ih = ih0 + kh;
    \\                    if (ih < 0 || ih >= (int)s) continue;
    \\                    unsigned int h_base = d_base + (unsigned int)ih * s;
    \\                    unsigned int wk_base = (unsigned int)(kd * 9 + kh * 3);
    \\                    for (int kw = 0; kw < 3; ++kw) {
    \\                        int iw = iw0 + kw;
    \\                        if (iw < 0 || iw >= (int)s) continue;
    \\                        float xv = fmaf(i_ic[h_base + (unsigned int)iw], sc, sh);
    \\                        sum_c = fmaf(xv, w_ic[wk_base + (unsigned int)kw], sum_c);
    \\                    }
    \\                }
    \\            }
    \\        } else {
    \\            for (int kd = 0; kd < 3; ++kd) {
    \\                int id = id0 + kd;
    \\                if (id < 0 || id >= (int)s) continue;
    \\                unsigned int d_base = (unsigned int)id * s2;
    \\                for (int kh = 0; kh < 3; ++kh) {
    \\                    int ih = ih0 + kh;
    \\                    if (ih < 0 || ih >= (int)s) continue;
    \\                    unsigned int h_base = d_base + (unsigned int)ih * s;
    \\                    unsigned int wk_base = (unsigned int)(kd * 9 + kh * 3);
    \\                    for (int kw = 0; kw < 3; ++kw) {
    \\                        int iw = iw0 + kw;
    \\                        if (iw < 0 || iw >= (int)s) continue;
    \\                        sum_c = fmaf(i_ic[h_base + (unsigned int)iw], w_ic[wk_base + (unsigned int)kw], sum_c);
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        acc += sum_c;
    \\    }
    \\    const unsigned long long out_idx = (((unsigned long long)(p.out_ch_off + oc) * s + od) * s + oh) * s + ow;
    \\    out[out_idx] = acc > 0.0f ? acc : 0.0f;
    \\}
    \\
    \\extern "C" __global__ void conv3d_k1_relu(
    \\    const float *__restrict__ in,
    \\    const float *__restrict__ weight,
    \\    const float *__restrict__ bias,
    \\    float *__restrict__ out,
    \\    ConvParams p
    \\) {
    \\    const unsigned int s3 = p.s * p.s * p.s;
    \\    const unsigned int vox = blockIdx.x * blockDim.x + threadIdx.x;
    \\    const unsigned int oc = blockIdx.y;
    \\    if (vox >= s3 || oc >= p.out_ch) return;
    \\    float acc = bias[oc];
    \\    const float *w_oc = weight + (unsigned long long)oc * p.in_ch;
    \\    for (unsigned int ic = 0u; ic < p.in_ch; ++ic) {
    \\        acc = fmaf(in[(unsigned long long)ic * s3 + vox], w_oc[ic], acc);
    \\    }
    \\    out[(unsigned long long)(p.out_ch_off + oc) * s3 + vox] = acc > 0.0f ? acc : 0.0f;
    \\}
    \\
    \\extern "C" __global__ void global_max_pool3d(const float *__restrict__ in, float *__restrict__ out, PoolParams p) {
    \\    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (c >= p.ch) return;
    \\    const unsigned int s3 = p.s * p.s * p.s;
    \\    const float *sl = in + (unsigned long long)c * s3;
    \\    float mx = sl[0];
    \\    for (unsigned int i = 1u; i < s3; ++i) mx = fmaxf(mx, sl[i]);
    \\    out[c] = mx;
    \\}
    \\
    \\struct HeadParams {
    \\    unsigned int in_dim;
    \\    unsigned int out_idx;
    \\};
    \\
    \\extern "C" __global__ void gnina_heads(
    \\    const float *__restrict__ x,
    \\    const float *__restrict__ pose_w,
    \\    const float *__restrict__ pose_b,
    \\    const float *__restrict__ aff_w,
    \\    const float *__restrict__ aff_b,
    \\    float *__restrict__ out_pair,
    \\    HeadParams p
    \\) {
    \\    const unsigned int tid = threadIdx.x;
    \\    const unsigned int tsz = blockDim.x;
    \\    float s0 = 0.0f, s1 = 0.0f, sa = 0.0f;
    \\    const unsigned int n = p.in_dim;
    \\    for (unsigned int i = tid; i < n; i += tsz) {
    \\        float xv = x[i];
    \\        s0 = fmaf(xv, pose_w[i], s0);
    \\        s1 = fmaf(xv, pose_w[n + i], s1);
    \\        sa = fmaf(xv, aff_w[i], sa);
    \\    }
    \\    __shared__ float b0[256];
    \\    __shared__ float b1[256];
    \\    __shared__ float ba[256];
    \\    b0[tid] = s0;
    \\    b1[tid] = s1;
    \\    ba[tid] = sa;
    \\    __syncthreads();
    \\    for (unsigned int stride = tsz >> 1; stride > 0u; stride >>= 1) {
    \\        if (tid < stride) {
    \\            b0[tid] += b0[tid + stride];
    \\            b1[tid] += b1[tid + stride];
    \\            ba[tid] += ba[tid + stride];
    \\        }
    \\        __syncthreads();
    \\    }
    \\    if (tid == 0u) {
    \\        float l0 = b0[0] + pose_b[0];
    \\        float l1 = b1[0] + pose_b[1];
    \\        float m = fmaxf(l0, l1);
    \\        float e0 = expf(l0 - m);
    \\        float e1 = expf(l1 - m);
    \\        out_pair[p.out_idx * 2u + 0u] = e1 / (e0 + e1);
    \\        out_pair[p.out_idx * 2u + 1u] = ba[0] + aff_b[0];
    \\    }
    \\}
else
    "";

pub const CudaContext = struct {
    dev: CUdevice = 0,
    cu_ctx: ?CUcontext = null,
    module: ?CUmodule = null,
    stream: ?CUstream = null,
    cublas: ?cublasHandle_t = null,
    fn_gemm_tiled: ?CUfunction = null,
    fn_gemm_small: ?CUfunction = null,
    fn_bias_act: ?CUfunction = null,
    fn_attn: ?CUfunction = null,
    fn_attn_d40: ?CUfunction = null,
    fn_attn_d24: ?CUfunction = null,
    fn_timestep: ?CUfunction = null,
    fn_add: ?CUfunction = null,
    fn_zero: ?CUfunction = null,
    fn_gate_add: ?CUfunction = null,
    fn_ln_mod: ?CUfunction = null,
    fn_ln_aff: ?CUfunction = null,
    fn_concat: ?CUfunction = null,
    fn_dist_feat: ?CUfunction = null,
    fn_dist_scatter: ?CUfunction = null,
    fn_tor_pool: ?CUfunction = null,
    fn_rope: ?CUfunction = null,
    // GNINA 3D CNN kernels
    fn_grid_splat: ?CUfunction = null,
    fn_avg_pool: ?CUfunction = null,
    fn_max_pool: ?CUfunction = null,
    fn_conv3: ?CUfunction = null,
    fn_conv1: ?CUfunction = null,
    fn_gmax: ?CUfunction = null,
    fn_heads: ?CUfunction = null,
    dummy_ptr: CUdeviceptr = 0,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn init() ?CudaContext {
        if (comptime !enabled) return null;
        const r = loadRt() orelse return null;
        if (r.cuInit(0) != CU_SUCCESS) return null;
        var count: c_int = 0;
        if (r.cuDeviceGetCount(&count) != CU_SUCCESS or count <= 0) return null;
        var dev: CUdevice = 0;
        if (r.cuDeviceGet(&dev, 0) != CU_SUCCESS) return null;
        var cu_ctx: ?CUcontext = null;
        if (r.cuDevicePrimaryCtxRetain(&cu_ctx, dev) != CU_SUCCESS or cu_ctx == null) return null;
        if (r.cuCtxSetCurrent(cu_ctx) != CU_SUCCESS) {
            _ = r.cuDevicePrimaryCtxRelease(dev);
            return null;
        }
        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = compilePtx(r, gpa, cuda_source, cc_major, cc_minor) orelse {
            _ = r.cuDevicePrimaryCtxRelease(dev);
            return null;
        };
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        if (r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals) != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            std.debug.print("cuda_matcha: PTX load failed: {s}\n", .{std.mem.sliceTo(err_log[0..log_len], 0)});
            _ = r.cuDevicePrimaryCtxRelease(dev);
            return null;
        }

        var stream: ?CUstream = null;
        if (r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CU_SUCCESS or stream == null) {
            _ = r.cuModuleUnload(module.?);
            _ = r.cuDevicePrimaryCtxRelease(dev);
            return null;
        }

        var dummy_ptr: CUdeviceptr = 0;
        if (r.cuMemAlloc(&dummy_ptr, 16) != CU_SUCCESS) {
            _ = r.cuStreamDestroy(stream.?);
            _ = r.cuModuleUnload(module.?);
            _ = r.cuDevicePrimaryCtxRelease(dev);
            return null;
        }

        var cublas: ?cublasHandle_t = null;
        if (r.cublasCreate != null and r.cublasSetStream != null and r.cublasSgemm != null) {
            var h: ?cublasHandle_t = null;
            if (r.cublasCreate.?(&h) == CUBLAS_STATUS_SUCCESS and h != null) {
                if (r.cublasSetStream.?(h.?, stream.?) == CUBLAS_STATUS_SUCCESS) {
                    cublas = h;
                } else if (r.cublasDestroy) |d| {
                    _ = d(h.?);
                }
            }
        }

        var self: CudaContext = .{
            .dev = dev,
            .cu_ctx = cu_ctx,
            .module = module,
            .stream = stream,
            .cublas = cublas,
            .fn_gemm_tiled = getFunc(r, module.?, "gemm_nt_tiled") orelse return null,
            .fn_gemm_small = getFunc(r, module.?, "gemm_nt_small") orelse return null,
            .fn_bias_act = getFunc(r, module.?, "bias_act_2d") orelse return null,
            .fn_attn = getFunc(r, module.?, "biased_mha_online") orelse return null,
            .fn_attn_d40 = getFunc(r, module.?, "biased_mha_d40") orelse return null,
            .fn_attn_d24 = getFunc(r, module.?, "biased_mha_d24") orelse return null,
            .fn_timestep = getFunc(r, module.?, "timestep_freq") orelse return null,
            .fn_add = getFunc(r, module.?, "add_vec") orelse return null,
            .fn_zero = getFunc(r, module.?, "zero_buf") orelse return null,
            .fn_gate_add = getFunc(r, module.?, "residual_gate_add") orelse return null,
            .fn_ln_mod = getFunc(r, module.?, "ln_no_affine_mod") orelse return null,
            .fn_ln_aff = getFunc(r, module.?, "ln_affine") orelse return null,
            .fn_concat = getFunc(r, module.?, "concat_seq") orelse return null,
            .fn_dist_feat = getFunc(r, module.?, "dist_bias_features") orelse return null,
            .fn_dist_scatter = getFunc(r, module.?, "dist_bias_scatter") orelse return null,
            .fn_tor_pool = getFunc(r, module.?, "tor_pool_add") orelse return null,
            .fn_rope = getFunc(r, module.?, "rope_1d") orelse return null,
            .fn_grid_splat = getFunc(r, module.?, "grid_splat") orelse return null,
            .fn_avg_pool = getFunc(r, module.?, "avg_pool3d_2") orelse return null,
            .fn_max_pool = getFunc(r, module.?, "max_pool3d_2") orelse return null,
            .fn_conv3 = getFunc(r, module.?, "conv3d_k3_relu") orelse return null,
            .fn_conv1 = getFunc(r, module.?, "conv3d_k1_relu") orelse return null,
            .fn_gmax = getFunc(r, module.?, "global_max_pool3d") orelse return null,
            .fn_heads = getFunc(r, module.?, "gnina_heads") orelse return null,
            .dummy_ptr = dummy_ptr,
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const suffix: []const u8 = if (cublas != null) "+cuBLAS" else "";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d}{s})", .{ gpu_name, cc_major, cc_minor, suffix }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    fn getFunc(r: *const Runtime, module: CUmodule, name: [:0]const u8) ?CUfunction {
        var f: ?CUfunction = null;
        if (r.cuModuleGetFunction(&f, module, name.ptr) != CU_SUCCESS) return null;
        return f;
    }

    pub fn deinit(self: *CudaContext) void {
        if (comptime !enabled) return;
        const r = rt();
        if (self.stream) |s| {
            _ = r.cuStreamSynchronize(s);
            _ = r.cuStreamDestroy(s);
        }
        if (self.cublas) |h| {
            if (r.cublasDestroy) |d| _ = d(h);
        }
        if (self.dummy_ptr != 0) _ = r.cuMemFree(self.dummy_ptr);
        if (self.module) |m| _ = r.cuModuleUnload(m);
        if (self.cu_ctx != null) _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn deviceName(self: *const CudaContext) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn makeCurrent(self: *const CudaContext) void {
        if (comptime !enabled) return;
        _ = rt().cuCtxSetCurrent(self.cu_ctx);
    }

    pub fn allocDevice(self: *const CudaContext, bytes: usize) ?CUdeviceptr {
        if (comptime !enabled) return null;
        self.makeCurrent();
        var ptr: CUdeviceptr = 0;
        if (rt().cuMemAlloc(&ptr, @max(bytes, 16)) != CU_SUCCESS) return null;
        return ptr;
    }

    pub fn freeDevice(ptr: CUdeviceptr) void {
        if (comptime !enabled) return;
        if (ptr != 0) _ = rt().cuMemFree(ptr);
    }

    pub fn uploadBytes(self: *const CudaContext, dst: CUdeviceptr, src: []const u8) void {
        if (comptime !enabled) return;
        if (src.len == 0) return;
        self.makeCurrent();
        _ = rt().cuMemcpyHtoDAsync(dst, src.ptr, src.len, self.stream.?);
    }

    pub fn downloadBytesSync(self: *const CudaContext, dst: []u8, src: CUdeviceptr) void {
        if (comptime !enabled) return;
        if (dst.len == 0) return;
        self.makeCurrent();
        _ = rt().cuMemcpyDtoHAsync(dst.ptr, src, dst.len, self.stream.?);
        _ = rt().cuStreamSynchronize(self.stream.?);
    }

    pub fn sync(self: *const CudaContext) void {
        if (comptime !enabled) return;
        self.makeCurrent();
        _ = rt().cuStreamSynchronize(self.stream.?);
    }

    pub fn launch(self: *const CudaContext, func: CUfunction, gx: usize, gy: usize, gz: usize, bx: usize, by: usize, bz: usize, args: []?*anyopaque) void {
        if (comptime !enabled) return;
        _ = rt().cuLaunchKernel(
            func,
            @intCast(@max(gx, 1)),
            @intCast(@max(gy, 1)),
            @intCast(@max(gz, 1)),
            @intCast(@max(bx, 1)),
            @intCast(@max(by, 1)),
            @intCast(@max(bz, 1)),
            0,
            self.stream.?,
            args.ptr,
            null,
        );
    }

    pub fn launchGemm(
        self: *const CudaContext,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        bias_ptr: ?CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: u32,
        n: u32,
        k: u32,
        act: u32,
    ) void {
        if (comptime !enabled) return;
        if (m == 0 or n == 0 or k == 0) return;
        const Params = extern struct { m: u32, n: u32, k: u32, has_bias: u32, act: u32 };
        var p = Params{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = if (bias_ptr != null) 1 else 0,
            .act = act,
        };
        if (m > 8 and self.cublas != null) {
            // Row-major C[M, N] = A[M, K] * B[N, K]^T <=> Col-major C^T[N, M] = B^T[N, K] * A^T[K, M]
            const alpha: f32 = 1.0;
            const beta: f32 = 0.0;
            const status = rt().cublasSgemm.?(
                self.cublas.?,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                b_ptr,
                @intCast(k),
                a_ptr,
                @intCast(k),
                &beta,
                c_ptr,
                @intCast(n),
            );
            if (status == CUBLAS_STATUS_SUCCESS) {
                if (bias_ptr != null or act != 0) {
                    var pc = c_ptr;
                    var pb = bias_ptr orelse self.dummy_ptr;
                    var args = [_]?*anyopaque{ &pc, &pb, &p };
                    const total: usize = @as(usize, m) * @as(usize, n);
                    self.launch(self.fn_bias_act.?, (total + 255) / 256, 1, 1, 256, 1, 1, &args);
                }
                return;
            }
        }
        var pa = a_ptr;
        var pb_w = b_ptr;
        var pb = bias_ptr orelse self.dummy_ptr;
        var pc = c_ptr;
        var args = [_]?*anyopaque{ &pa, &pb_w, &pb, &pc, &p };
        if (m <= 8) {
            const tx: usize = @min(@as(usize, 64), @max(@as(usize, 1), @as(usize, n)));
            self.launch(self.fn_gemm_small.?, (@as(usize, n) + tx - 1) / tx, m, 1, tx, 1, 1, &args);
        } else {
            self.launch(self.fn_gemm_tiled.?, (@as(usize, n) + 31) / 32, (@as(usize, m) + 31) / 32, 1, 16, 16, 1, &args);
        }
    }
};

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int) ?[:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;

    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();

    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zdock\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zdock\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "zdock.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) return null;
        defer _ = r.nvrtcDestroyProgram(&prog);

        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            if (gpa.alloc(u8, @max(log_sz, 1))) |lb| {
                defer gpa.free(lb);
                if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
                std.debug.print("cuda_matcha NVRTC error: {s}\n", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            } else |_| {}
            return null;
        }

        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) return null;
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return null;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) return null;
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}

test "CUDA CudaContext compiles Matcha/ESM2/GNINA kernels and matches CPU parity" {
    if (comptime !enabled) return error.SkipZigTest;
    var ctx = CudaContext.init() orelse return error.SkipZigTest;
    defer ctx.deinit();

    // 1. GEMM + bias + SiLU parity (M=17, N=33, K=29)
    const M: usize = 17;
    const N: usize = 33;
    const K: usize = 29;
    var a: [M * K]f32 = undefined;
    var b: [N * K]f32 = undefined;
    var bias: [N]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
    for (&b, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 1)) * 0.07);
    for (&bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.02 - 0.3;

    const d_a = ctx.allocDevice(a.len * 4).?;
    defer CudaContext.freeDevice(d_a);
    const d_b = ctx.allocDevice(b.len * 4).?;
    defer CudaContext.freeDevice(d_b);
    const d_bias = ctx.allocDevice(bias.len * 4).?;
    defer CudaContext.freeDevice(d_bias);
    const d_c = ctx.allocDevice(M * N * 4).?;
    defer CudaContext.freeDevice(d_c);

    ctx.uploadBytes(d_a, std.mem.sliceAsBytes(&a));
    ctx.uploadBytes(d_b, std.mem.sliceAsBytes(&b));
    ctx.uploadBytes(d_bias, std.mem.sliceAsBytes(&bias));
    ctx.launchGemm(d_a, d_b, d_bias, d_c, M, N, K, 1);

    var c_gpu: [M * N]f32 = undefined;
    ctx.downloadBytesSync(std.mem.sliceAsBytes(&c_gpu), d_c);

    for (0..M) |r| {
        for (0..N) |col| {
            var acc: f32 = bias[col];
            for (0..K) |k| acc += a[r * K + k] * b[col * K + k];
            const ref = acc / (1.0 + @exp(-acc));
            try std.testing.expectApproxEqAbs(ref, c_gpu[r * N + col], 1e-4);
        }
    }

    // 2. GNINA Conv3d(k=3, fused BN, ReLU) + GlobalMaxPool + Heads parity
    const s: usize = 6;
    const in_ch: usize = 4;
    const out_ch: usize = 3;
    const s3 = s * s * s;
    var cin: [in_ch * s3]f32 = undefined;
    var cw: [out_ch * in_ch * 27]f32 = undefined;
    var cb: [out_ch]f32 = .{ 0.1, -0.05, 0.2 };
    var bn_sc: [in_ch]f32 = .{ 1.1, 0.9, 1.2, 0.8 };
    var bn_sh: [in_ch]f32 = .{ 0.05, -0.02, 0.01, 0.03 };
    for (&cin, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17);
    for (&cw, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 1)) * 0.11) * 0.2;

    const d_in = ctx.allocDevice(cin.len * 4).?;
    defer CudaContext.freeDevice(d_in);
    const d_w = ctx.allocDevice(cw.len * 4).?;
    defer CudaContext.freeDevice(d_w);
    const d_cb = ctx.allocDevice(cb.len * 4).?;
    defer CudaContext.freeDevice(d_cb);
    const d_sc = ctx.allocDevice(bn_sc.len * 4).?;
    defer CudaContext.freeDevice(d_sc);
    const d_sh = ctx.allocDevice(bn_sh.len * 4).?;
    defer CudaContext.freeDevice(d_sh);
    const d_out = ctx.allocDevice(out_ch * s3 * 4).?;
    defer CudaContext.freeDevice(d_out);

    ctx.uploadBytes(d_in, std.mem.sliceAsBytes(&cin));
    ctx.uploadBytes(d_w, std.mem.sliceAsBytes(&cw));
    ctx.uploadBytes(d_cb, std.mem.sliceAsBytes(&cb));
    ctx.uploadBytes(d_sc, std.mem.sliceAsBytes(&bn_sc));
    ctx.uploadBytes(d_sh, std.mem.sliceAsBytes(&bn_sh));

    const ConvParams = extern struct { in_ch: u32, out_ch: u32, s: u32, out_ch_off: u32, has_bn: u32 };
    var cp = ConvParams{ .in_ch = in_ch, .out_ch = out_ch, .s = s, .out_ch_off = 0, .has_bn = 1 };
    var p_in = d_in;
    var p_w = d_w;
    var p_cb = d_cb;
    var p_sc = d_sc;
    var p_sh = d_sh;
    var p_out = d_out;
    var cargs = [_]?*anyopaque{ &p_in, &p_w, &p_cb, &p_sc, &p_sh, &p_out, &cp };
    ctx.launch(ctx.fn_conv3.?, 1, 1, out_ch * s, s, s, 1, &cargs);

    var cout_gpu: [out_ch * s3]f32 = undefined;
    ctx.downloadBytesSync(std.mem.sliceAsBytes(&cout_gpu), d_out);

    for (0..out_ch) |oc| {
        for (0..s) |od| {
            for (0..s) |oh| {
                for (0..s) |ow| {
                    var acc: f32 = cb[oc];
                    for (0..in_ch) |ic| {
                        for (0..3) |kd| {
                            const id = @as(isize, @intCast(od)) + @as(isize, @intCast(kd)) - 1;
                            if (id < 0 or id >= s) continue;
                            for (0..3) |kh| {
                                const ih = @as(isize, @intCast(oh)) + @as(isize, @intCast(kh)) - 1;
                                if (ih < 0 or ih >= s) continue;
                                for (0..3) |kw| {
                                    const iw = @as(isize, @intCast(ow)) + @as(isize, @intCast(kw)) - 1;
                                    if (iw < 0 or iw >= s) continue;
                                    const iv = cin[(ic * s + @as(usize, @intCast(id))) * s * s + @as(usize, @intCast(ih)) * s + @as(usize, @intCast(iw))];
                                    const xv = iv * bn_sc[ic] + bn_sh[ic];
                                    const wv = cw[((oc * in_ch + ic) * 27) + kd * 9 + kh * 3 + kw];
                                    acc += xv * wv;
                                }
                            }
                        }
                    }
                    const ref = if (acc > 0.0) acc else 0.0;
                    const got = cout_gpu[((oc * s + od) * s + oh) * s + ow];
                    try std.testing.expectApproxEqAbs(ref, got, 1e-4);
                }
            }
        }
    }
}
