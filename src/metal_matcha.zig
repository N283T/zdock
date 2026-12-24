//! Self-contained Apple Metal compute backend for `MatchaModel` via Objective-C runtime
//! (`dlopen` + `objc_msgSend`). Requires no Xcode CLI tools or extra link flags:
//! MSL shaders are compiled at runtime. Gracefully disabled on non-macOS targets.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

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
    if (comptime !enabled) return null;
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
inline fn sel(name: [*:0]const u8) Sel {
    return g_rt.?.sel_register(name).?;
}
inline fn cls(name: [*:0]const u8) ?Id {
    return g_rt.?.get_class(name);
}
inline fn release(obj: Id) void {
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}
fn nsString(text: [*:0]const u8) ?Id {
    const c = cls("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(c, sel("stringWithUTF8String:"), text);
}

const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint has_bias;
    \\};
    \\
    \\// Tiled C[M, N] = A[M, K] * B[N, K]^T + bias[N]
    \\kernel void gemm_nt(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device float* C [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint2 tid [[thread_position_in_threadgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    const uint TILE = 16;
    \\    threadgroup float As[TILE][TILE];
    \\    threadgroup float Bs[TILE][TILE];
    \\    uint row = gid.y * TILE + tid.y;
    \\    uint col = gid.x * TILE + tid.x;
    \\    float acc = 0.0f;
    \\    uint n_tiles = (p.K + TILE - 1) / TILE;
    \\    for (uint t = 0; t < n_tiles; ++t) {
    \\        uint ak = t * TILE + tid.x;
    \\        uint bk = t * TILE + tid.y;
    \\        As[tid.y][tid.x] = (row < p.M && ak < p.K) ? A[row * p.K + ak] : 0.0f;
    \\        uint brow = gid.x * TILE + tid.x;
    \\        Bs[tid.y][tid.x] = (brow < p.N && bk < p.K) ? B[brow * p.K + bk] : 0.0f;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint k = 0; k < TILE; ++k) {
    \\            acc = fma(As[tid.y][k], Bs[k][tid.x], acc);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.has_bias) acc += bias[col];
    \\        C[row * p.N + col] = acc;
    \\    }
    \\}
    \\
    \\struct AttnParams {
    \\    uint L;
    \\    uint H;
    \\    uint D;
    \\    uint update_bias;
    \\    float scale;
    \\};
    \\
    \\// Fused biased multi-head attention:
    \\//   Q, K, V: [L, H*D]
    \\//   pair_bias: [H, L, L] (optionally updated in place by += qk)
    \\//   out: [L, H*D]
    \\// One threadgroup per (head h, query row i), up to 128 threads cooperate over keys j.
    \\kernel void biased_mha(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device float* pair_bias [[buffer(3)]],
    \\    device float* out [[buffer(4)]],
    \\    constant AttnParams& p [[buffer(5)]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint2 tsz2 [[threads_per_threadgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    uint tid = tid2.x;
    \\    uint tsz = tsz2.x;
    \\    uint i = gid.x;
    \\    uint h = gid.y;
    \\    if (i >= p.L || h >= p.H) return;
    \\    uint C = p.H * p.D;
    \\    uint h_off = h * p.D;
    \\    uint pb_row = (h * p.L + i) * p.L;
    \\    device const float* q_ptr = Q + i * C + h_off;
    \\
    \\    threadgroup float scratch[256];
    \\
    \\    // 1. Find row max of (qk + bias)
    \\    float local_max = -INFINITY;
    \\    for (uint j = tid; j < p.L; j += tsz) {
    \\        device const float* k_ptr = K + j * C + h_off;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.D; ++d) dot = fma(q_ptr[d], k_ptr[d], dot);
    \\        float qk = dot * p.scale;
    \\        float s = qk + pair_bias[pb_row + j];
    \\        if (s > local_max) local_max = s;
    \\    }
    \\    scratch[tid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) scratch[tid] = max(scratch[tid], scratch[tid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float row_max = scratch[0];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // 2. Compute sum(exp(s - row_max))
    \\    float local_sum = 0.0f;
    \\    for (uint j = tid; j < p.L; j += tsz) {
    \\        device const float* k_ptr = K + j * C + h_off;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.D; ++d) dot = fma(q_ptr[d], k_ptr[d], dot);
    \\        float qk = dot * p.scale;
    \\        float pb = pair_bias[pb_row + j];
    \\        float e = exp((qk + pb) - row_max);
    \\        local_sum += e;
    \\    }
    \\    scratch[tid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\        if (tid < stride) scratch[tid] += scratch[tid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / scratch[0];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // 3. Accumulate weighted V and optionally update pair_bias += qk
    \\    // Use a fast per-thread accumulation for small D (head_dim=40).
    \\    float acc[64];
    \\    for (uint d = 0; d < p.D; ++d) acc[d] = 0.0f;
    \\    for (uint j = tid; j < p.L; j += tsz) {
    \\        device const float* k_ptr = K + j * C + h_off;
    \\        device const float* v_ptr = V + j * C + h_off;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.D; ++d) dot = fma(q_ptr[d], k_ptr[d], dot);
    \\        float qk = dot * p.scale;
    \\        float pb = pair_bias[pb_row + j];
    \\        float w = exp((qk + pb) - row_max) * inv_sum;
    \\        for (uint d = 0; d < p.D; ++d) acc[d] = fma(w, v_ptr[d], acc[d]);
    \\        if (p.update_bias) pair_bias[pb_row + j] = pb + qk;
    \\    }
    \\    // Reduce acc[0..D] across threads via scratch buffer (one dim at a time)
    \\    device float* o_ptr = out + i * C + h_off;
    \\    for (uint d = 0; d < p.D; ++d) {
    \\        scratch[tid] = acc[d];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint stride = tsz >> 1; stride > 0; stride >>= 1) {
    \\            if (tid < stride) scratch[tid] += scratch[tid + stride];
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        if (tid == 0) o_ptr[d] = scratch[0];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
;

pub const MetalContext = struct {
    device: Id,
    queue: Id,
    library: Id,
    pso_gemm: Id,
    pso_attn: Id,

    pub fn init() ?MetalContext {
        if (comptime !enabled) return null;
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

        const fn_gemm = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), nsString("gemm_nt").?) orelse return null;
        defer release(fn_gemm);
        const pso_gemm = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), fn_gemm, &err) orelse return null;

        const fn_attn = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), nsString("biased_mha").?) orelse return null;
        defer release(fn_attn);
        const pso_attn = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), fn_attn, &err) orelse return null;

        return .{
            .device = dev,
            .queue = q,
            .library = lib,
            .pso_gemm = pso_gemm,
            .pso_attn = pso_attn,
        };
    }

    pub fn deinit(self: *MetalContext) void {
        if (comptime !enabled) return;
        release(self.pso_attn);
        release(self.pso_gemm);
        release(self.library);
        release(self.queue);
        release(self.device);
        self.* = undefined;
    }

    fn allocShared(self: *const MetalContext, bytes: usize) ?Id {
        if (comptime !enabled) return null;
        const len = @max(bytes, 4);
        // MTLResourceStorageModeShared = 0
        return send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.device, sel("newBufferWithLength:options:"), len, 0);
    }

    fn bufContents(buf: Id) [*]f32 {
        return @ptrCast(@alignCast(send(fn (Id, Sel) callconv(.c) *anyopaque)(buf, sel("contents"))));
    }

    /// Compute `C[M, N] = A[M, K] @ B[N, K]^T + bias[N]` on Apple Metal GPU.
    pub fn gemmNT(
        self: *const MetalContext,
        a: []const f32,
        b: []const f32,
        bias: ?[]const f32,
        c: []f32,
        m: usize,
        n: usize,
        k: usize,
    ) bool {
        if (comptime !enabled) return false;
        if (m == 0 or n == 0 or k == 0) return true;
        const pool = g_rt.?.pool_push();
        defer g_rt.?.pool_pop(pool);

        const buf_a = self.allocShared(m * k * 4) orelse return false;
        defer release(buf_a);
        const buf_b = self.allocShared(n * k * 4) orelse return false;
        defer release(buf_b);
        const buf_bias = self.allocShared(n * 4) orelse return false;
        defer release(buf_bias);
        const buf_c = self.allocShared(m * n * 4) orelse return false;
        defer release(buf_c);

        @memcpy(bufContents(buf_a)[0 .. m * k], a[0 .. m * k]);
        @memcpy(bufContents(buf_b)[0 .. n * k], b[0 .. n * k]);
        if (bias) |bi| @memcpy(bufContents(buf_bias)[0..n], bi[0..n]);

        const Params = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
        const params = Params{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
        };

        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBuffer")) orelse return false;
        const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse return false;
        send(fn (Id, Sel, Id) callconv(.c) void)(enc, sel("setComputePipelineState:"), self.pso_gemm);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_a, 0, 0);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_b, 0, 1);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_bias, 0, 2);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_c, 0, 3);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &params, @sizeOf(Params), 4);

        const gx = (n + 15) / 16;
        const gy = (m + 15) / 16;
        send(fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void)(
            enc,
            sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            .{ .width = gx, .height = gy, .depth = 1 },
            .{ .width = 16, .height = 16, .depth = 1 },
        );
        send(fn (Id, Sel) callconv(.c) void)(enc, sel("endEncoding"));
        send(fn (Id, Sel) callconv(.c) void)(cb, sel("commit"));
        send(fn (Id, Sel) callconv(.c) void)(cb, sel("waitUntilCompleted"));

        @memcpy(c[0 .. m * n], bufContents(buf_c)[0 .. m * n]);
        return true;
    }

    /// Fused biased multi-head attention on Metal GPU (with optional in-place `pair_bias += qk`).
    pub fn biasedMha(
        self: *const MetalContext,
        q: []const f32,
        k: []const f32,
        v: []const f32,
        pair_bias: []f32,
        out: []f32,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        update_bias: bool,
    ) bool {
        if (comptime !enabled) return false;
        if (seq_len == 0 or head_dim > 64) return false;
        const pool = g_rt.?.pool_push();
        defer g_rt.?.pool_pop(pool);

        const qkv_n = seq_len * num_heads * head_dim;
        const pb_n = num_heads * seq_len * seq_len;

        const buf_q = self.allocShared(qkv_n * 4) orelse return false;
        defer release(buf_q);
        const buf_k = self.allocShared(qkv_n * 4) orelse return false;
        defer release(buf_k);
        const buf_v = self.allocShared(qkv_n * 4) orelse return false;
        defer release(buf_v);
        const buf_pb = self.allocShared(pb_n * 4) orelse return false;
        defer release(buf_pb);
        const buf_out = self.allocShared(qkv_n * 4) orelse return false;
        defer release(buf_out);

        @memcpy(bufContents(buf_q)[0..qkv_n], q[0..qkv_n]);
        @memcpy(bufContents(buf_k)[0..qkv_n], k[0..qkv_n]);
        @memcpy(bufContents(buf_v)[0..qkv_n], v[0..qkv_n]);
        @memcpy(bufContents(buf_pb)[0..pb_n], pair_bias[0..pb_n]);

        const Params = extern struct { l: u32, h: u32, d: u32, update_bias: u32, scale: f32 };
        const params = Params{
            .l = @intCast(seq_len),
            .h = @intCast(num_heads),
            .d = @intCast(head_dim),
            .update_bias = if (update_bias) 1 else 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };

        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBuffer")) orelse return false;
        const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse return false;
        send(fn (Id, Sel, Id) callconv(.c) void)(enc, sel("setComputePipelineState:"), self.pso_attn);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_q, 0, 0);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_k, 0, 1);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_v, 0, 2);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_pb, 0, 3);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_out, 0, 4);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &params, @sizeOf(Params), 5);

        const tsz: usize = 64;
        send(fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void)(
            enc,
            sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            .{ .width = seq_len, .height = num_heads, .depth = 1 },
            .{ .width = tsz, .height = 1, .depth = 1 },
        );
        send(fn (Id, Sel) callconv(.c) void)(enc, sel("endEncoding"));
        send(fn (Id, Sel) callconv(.c) void)(cb, sel("commit"));
        send(fn (Id, Sel) callconv(.c) void)(cb, sel("waitUntilCompleted"));

        @memcpy(out[0..qkv_n], bufContents(buf_out)[0..qkv_n]);
        if (update_bias) @memcpy(pair_bias[0..pb_n], bufContents(buf_pb)[0..pb_n]);
        return true;
    }
};
