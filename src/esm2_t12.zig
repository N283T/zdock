//! Standalone pure-Zig `facebook/esm2_t12_35M_UR50D` protein language model encoder.
//!
//! Architecture (12 layers, hidden=480, 20 heads, head_dim=24, FFN=1920):
//!   - Pre-LayerNorm (`eps = 1e-5`), split-half RoPE on Q and K, exact erf GELU.
//!   - HuggingFace `token_dropout = True` scaling factor `1 - 0.15 * 0.8 = 0.88`
//!     applied to input embeddings (no mask tokens at inference).
//!   - Input sequence encoded as `[<cls>, aa_0..aa_{L-1}, <eos>]`, sliced to `[1..L+1]`.
//!   - Supports both single-command-buffer Apple Metal GPU and SIMD CPU fallback.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st_mod = @import("safetensors.zig");
const metal_mod = @import("metal_matcha.zig");

pub const NUM_LAYERS: usize = 12;
pub const HIDDEN_DIM: usize = 480;
pub const NUM_HEADS: usize = 20;
pub const HEAD_DIM: usize = HIDDEN_DIM / NUM_HEADS; // 24
pub const FFN_DIM: usize = 1920;
pub const VOCAB_SIZE: usize = 33;
pub const CLS_TOKEN: u8 = 0;
pub const EOS_TOKEN: u8 = 2;
pub const TOKEN_DROPOUT_SCALE: f32 = 0.88; // 1.0 - 0.15 * 0.8

/// Map 1-letter amino acid code to ESM2 token ID (matching HF EsmTokenizer).
pub fn aaToTokenId(c: u8) u8 {
    return switch (std.ascii.toUpper(c)) {
        'L' => 4,
        'A' => 5,
        'G' => 6,
        'V' => 7,
        'S' => 8,
        'E' => 9,
        'R' => 10,
        'T' => 11,
        'I' => 12,
        'D' => 13,
        'P' => 14,
        'K' => 15,
        'Q' => 16,
        'N' => 17,
        'F' => 18,
        'Y' => 19,
        'M' => 20,
        'H' => 21,
        'W' => 22,
        'C' => 23,
        'X' => 24,
        'B' => 25,
        'U' => 26,
        'Z' => 27,
        'O' => 28,
        else => 24,
    };
}

const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []f32,
    bias: []f32,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, in_d: usize, out_d: usize) !Linear {
        var b: [128]u8 = undefined;
        const w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.weight", .{prefix}), &.{ out_d, in_d });
        errdefer alloc.free(w);
        const bi = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.bias", .{prefix}), &.{out_d});
        return .{ .in_dim = in_d, .out_dim = out_d, .weight = w, .bias = bi };
    }

    fn deinit(self: *Linear, alloc: Allocator) void {
        alloc.free(self.weight);
        alloc.free(self.bias);
    }

    fn upload(self: *const Linear, mtl: *const metal_mod.MetalContext) ?metal_mod.GpuLinear {
        return mtl.uploadLinear(self.weight, self.bias, self.in_dim, self.out_dim);
    }
};

const Layer = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    q: Linear,
    k: Linear,
    v: Linear,
    out_proj: Linear,
    inv_freq: []f32, // [HEAD_DIM / 2 = 12]
    ffn_ln_w: []f32,
    ffn_ln_b: []f32,
    fc1: Linear,
    fc2: Linear,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, i: usize) !Layer {
        var b: [128]u8 = undefined;
        return .{
            .attn_ln_w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "layers.{d}.attn_ln.weight", .{i}), &.{HIDDEN_DIM}),
            .attn_ln_b = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "layers.{d}.attn_ln.bias", .{i}), &.{HIDDEN_DIM}),
            .q = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.q_proj", .{i}), HIDDEN_DIM, HIDDEN_DIM),
            .k = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.k_proj", .{i}), HIDDEN_DIM, HIDDEN_DIM),
            .v = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.v_proj", .{i}), HIDDEN_DIM, HIDDEN_DIM),
            .out_proj = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.out_proj", .{i}), HIDDEN_DIM, HIDDEN_DIM),
            .inv_freq = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "layers.{d}.inv_freq", .{i}), &.{HEAD_DIM / 2}),
            .ffn_ln_w = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "layers.{d}.ffn_ln.weight", .{i}), &.{HIDDEN_DIM}),
            .ffn_ln_b = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "layers.{d}.ffn_ln.bias", .{i}), &.{HIDDEN_DIM}),
            .fc1 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.fc1", .{i}), HIDDEN_DIM, FFN_DIM),
            .fc2 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "layers.{d}.fc2", .{i}), FFN_DIM, HIDDEN_DIM),
        };
    }

    fn deinit(self: *Layer, alloc: Allocator) void {
        alloc.free(self.attn_ln_w);
        alloc.free(self.attn_ln_b);
        self.q.deinit(alloc);
        self.k.deinit(alloc);
        self.v.deinit(alloc);
        self.out_proj.deinit(alloc);
        alloc.free(self.inv_freq);
        alloc.free(self.ffn_ln_w);
        alloc.free(self.ffn_ln_b);
        self.fc1.deinit(alloc);
        self.fc2.deinit(alloc);
    }
};

const GpuLayer = struct {
    attn_ln_w: metal_mod.GpuBuf,
    attn_ln_b: metal_mod.GpuBuf,
    q: metal_mod.GpuLinear,
    k: metal_mod.GpuLinear,
    v: metal_mod.GpuLinear,
    out_proj: metal_mod.GpuLinear,
    inv_freq: metal_mod.GpuBuf,
    ffn_ln_w: metal_mod.GpuBuf,
    ffn_ln_b: metal_mod.GpuBuf,
    fc1: metal_mod.GpuLinear,
    fc2: metal_mod.GpuLinear,

    fn deinit(self: *GpuLayer) void {
        self.attn_ln_w.deinit();
        self.attn_ln_b.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.out_proj.deinit();
        self.inv_freq.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.fc1.deinit();
        self.fc2.deinit();
    }
};

const GpuWeights = struct {
    layers: [NUM_LAYERS]GpuLayer,
    final_ln_w: metal_mod.GpuBuf,
    final_ln_b: metal_mod.GpuBuf,

    fn upload(mtl: *const metal_mod.MetalContext, m: *const Esm2T12Model) ?GpuWeights {
        const pool = metal_mod.MetalContext.withPoolPush();
        defer metal_mod.MetalContext.withPoolPop(pool);
        var gw: GpuWeights = undefined;
        for (0..NUM_LAYERS) |i| {
            const l = &m.layers[i];
            gw.layers[i] = .{
                .attn_ln_w = mtl.uploadF32(l.attn_ln_w) orelse return null,
                .attn_ln_b = mtl.uploadF32(l.attn_ln_b) orelse return null,
                .q = l.q.upload(mtl) orelse return null,
                .k = l.k.upload(mtl) orelse return null,
                .v = l.v.upload(mtl) orelse return null,
                .out_proj = l.out_proj.upload(mtl) orelse return null,
                .inv_freq = mtl.uploadF32(l.inv_freq) orelse return null,
                .ffn_ln_w = mtl.uploadF32(l.ffn_ln_w) orelse return null,
                .ffn_ln_b = mtl.uploadF32(l.ffn_ln_b) orelse return null,
                .fc1 = l.fc1.upload(mtl) orelse return null,
                .fc2 = l.fc2.upload(mtl) orelse return null,
            };
        }
        gw.final_ln_w = mtl.uploadF32(m.final_ln_w) orelse return null;
        gw.final_ln_b = mtl.uploadF32(m.final_ln_b) orelse return null;
        return gw;
    }

    fn deinit(self: *GpuWeights) void {
        for (&self.layers) |*l| l.deinit();
        self.final_ln_w.deinit();
        self.final_ln_b.deinit();
    }
};

pub const Esm2T12Model = struct {
    allocator: Allocator,
    metal: ?*const metal_mod.MetalContext,
    gpu_weights: ?GpuWeights = null,
    embed_tokens: []f32, // [VOCAB_SIZE * HIDDEN_DIM]
    layers: [NUM_LAYERS]Layer,
    final_ln_w: []f32,
    final_ln_b: []f32,

    pub fn load(allocator: Allocator, path: []const u8, metal: ?*const metal_mod.MetalContext) !Esm2T12Model {
        var st = try st_mod.SafeTensors.open(allocator, path);
        defer st.deinit();

        var m: Esm2T12Model = undefined;
        m.allocator = allocator;
        m.metal = metal;
        m.gpu_weights = null;
        m.embed_tokens = try st.loadF32Alloc(allocator, "embed_tokens.weight", &.{ VOCAB_SIZE, HIDDEN_DIM });
        errdefer allocator.free(m.embed_tokens);

        var loaded: usize = 0;
        errdefer for (0..loaded) |i| m.layers[i].deinit(allocator);
        for (0..NUM_LAYERS) |i| {
            m.layers[i] = try Layer.load(&st, allocator, i);
            loaded = i + 1;
        }
        m.final_ln_w = try st.loadF32Alloc(allocator, "final_ln.weight", &.{HIDDEN_DIM});
        errdefer allocator.free(m.final_ln_w);
        m.final_ln_b = try st.loadF32Alloc(allocator, "final_ln.bias", &.{HIDDEN_DIM});

        if (metal) |mtl| {
            m.gpu_weights = GpuWeights.upload(mtl, &m);
        }
        return m;
    }

    pub fn deinit(self: *Esm2T12Model) void {
        if (self.gpu_weights) |*gw| gw.deinit();
        self.allocator.free(self.embed_tokens);
        for (&self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.final_ln_w);
        self.allocator.free(self.final_ln_b);
        self.* = undefined;
    }

    extern "c" fn erf(x: f64) f64;
    inline fn geluExact(x: f32) f32 {
        const inv_sqrt2: f64 = 0.70710678118654752440;
        const xf: f64 = x;
        return @floatCast(0.5 * xf * (1.0 + erf(xf * inv_sqrt2)));
    }

    fn dotSimd(a: []const f32, b: []const f32) f32 {
        const V = 8;
        var sum_v: @Vector(V, f32) = @splat(0.0);
        var i: usize = 0;
        while (i + V <= a.len) : (i += V) {
            const va: @Vector(V, f32) = a[i..][0..V].*;
            const vb: @Vector(V, f32) = b[i..][0..V].*;
            sum_v = @mulAdd(@Vector(V, f32), va, vb, sum_v);
        }
        var s: f32 = @reduce(.Add, sum_v);
        while (i < a.len) : (i += 1) s += a[i] * b[i];
        return s;
    }

    fn linearCpu(lin: *const Linear, x: []const f32, y: []f32, rows: usize) void {
        const k = lin.in_dim;
        const n = lin.out_dim;
        for (0..rows) |r| {
            const xr = x[r * k .. (r + 1) * k];
            const yr = y[r * n .. (r + 1) * n];
            for (0..n) |c| {
                yr[c] = dotSimd(xr, lin.weight[c * k .. (c + 1) * k]) + lin.bias[c];
            }
        }
    }

    fn layerNormCpu(x: []const f32, w: []const f32, b: []const f32, out: []f32, rows: usize) void {
        for (0..rows) |r| {
            const xr = x[r * HIDDEN_DIM .. (r + 1) * HIDDEN_DIM];
            const orow = out[r * HIDDEN_DIM .. (r + 1) * HIDDEN_DIM];
            var mean: f64 = 0.0;
            for (xr) |v| mean += v;
            mean /= @floatFromInt(HIDDEN_DIM);
            var vs: f64 = 0.0;
            for (xr) |v| {
                const d = @as(f64, v) - mean;
                vs += d * d;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(vs / @as(f64, @floatFromInt(HIDDEN_DIM)) + 1e-5));
            const mf: f32 = @floatCast(mean);
            for (0..HIDDEN_DIM) |c| orow[c] = (xr[c] - mf) * inv * w[c] + b[c];
        }
    }

    fn applyRopeCpu(vec: []f32, inv_freq: []const f32, n: usize) void {
        const half = HEAD_DIM / 2;
        for (0..n) |pos| {
            const pf: f32 = @floatFromInt(pos);
            for (0..NUM_HEADS) |h| {
                const base = pos * HIDDEN_DIM + h * HEAD_DIM;
                for (0..half) |d| {
                    const ang = pf * inv_freq[d];
                    const c = @cos(ang);
                    const s = @sin(ang);
                    const x0 = vec[base + d];
                    const x1 = vec[base + half + d];
                    vec[base + d] = x0 * c - x1 * s;
                    vec[base + half + d] = x1 * c + x0 * s;
                }
            }
        }
    }

    /// Encode a single protein chain sequence `[L]` -> newly allocated `[L * 480]` F32 slice.
    pub fn encodeSequence(self: *const Esm2T12Model, seq: []const u8) ![]f32 {
        if (self.gpu_weights != null) {
            if (try self.encodeSequenceGpu(seq)) |out| return out;
        }
        return try self.encodeSequenceCpu(seq);
    }

    fn encodeSequenceGpu(self: *const Esm2T12Model, seq: []const u8) !?[]f32 {
        const mtl = self.metal orelse return null;
        const gw = &(self.gpu_weights orelse return null);
        const l = seq.len;
        const n = l + 2;
        const n_u: u32 = @intCast(n);
        const c_u: u32 = HIDDEN_DIM;

        const pool = metal_mod.MetalContext.withPoolPush();
        defer metal_mod.MetalContext.withPoolPop(pool);

        const x_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer x_buf.deinit();
        const h_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer h_buf.deinit();
        const q_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer q_buf.deinit();
        const k_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer k_buf.deinit();
        const v_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer v_buf.deinit();
        const ao_buf = mtl.allocBuf(n * HIDDEN_DIM * 4) orelse return null;
        defer ao_buf.deinit();
        const ffn_buf = mtl.allocBuf(n * FFN_DIM * 4) orelse return null;
        defer ffn_buf.deinit();

        const xs = x_buf.sliceF32();
        for (0..n) |pos| {
            const tid: usize = if (pos == 0) CLS_TOKEN else if (pos == n - 1) EOS_TOKEN else aaToTokenId(seq[pos - 1]);
            const src = self.embed_tokens[tid * HIDDEN_DIM ..][0..HIDDEN_DIM];
            const dst = xs[pos * HIDDEN_DIM ..][0..HIDDEN_DIM];
            for (0..HIDDEN_DIM) |c| dst[c] = src[c] * TOKEN_DROPOUT_SCALE;
        }
        x_buf.syncToDevice(mtl, n * HIDDEN_DIM * 4);

        const enc = mtl.beginEncoder() orelse return null;
        for (&gw.layers) |*lay| {
            mtl.encLnAffine(enc, x_buf, lay.attn_ln_w, lay.attn_ln_b, h_buf, n_u, c_u, 1e-5);
            mtl.encGemm(enc, h_buf, lay.q, q_buf, n_u, 0);
            mtl.encGemm(enc, h_buf, lay.k, k_buf, n_u, 0);
            mtl.encGemm(enc, h_buf, lay.v, v_buf, n_u, 0);
            mtl.encRope1D(enc, q_buf, lay.inv_freq, n_u, NUM_HEADS, HEAD_DIM);
            mtl.encRope1D(enc, k_buf, lay.inv_freq, n_u, NUM_HEADS, HEAD_DIM);
            mtl.encAttn(enc, q_buf, k_buf, v_buf, null, ao_buf, n_u, NUM_HEADS, HEAD_DIM, false);
            mtl.encGemm(enc, ao_buf, lay.out_proj, h_buf, n_u, 0);
            mtl.encAdd(enc, x_buf, h_buf, n_u * c_u);

            mtl.encLnAffine(enc, x_buf, lay.ffn_ln_w, lay.ffn_ln_b, h_buf, n_u, c_u, 1e-5);
            mtl.encGemm(enc, h_buf, lay.fc1, ffn_buf, n_u, 2); // exact GELU
            mtl.encGemm(enc, ffn_buf, lay.fc2, h_buf, n_u, 0);
            mtl.encAdd(enc, x_buf, h_buf, n_u * c_u);
        }
        mtl.encLnAffine(enc, x_buf, gw.final_ln_w, gw.final_ln_b, h_buf, n_u, c_u, 1e-5);
        enc.endAndWait();
        h_buf.syncToHost(mtl, n * HIDDEN_DIM * 4);

        const out = try self.allocator.alloc(f32, l * HIDDEN_DIM);
        @memcpy(out, h_buf.sliceF32()[HIDDEN_DIM .. (l + 1) * HIDDEN_DIM]);
        return out;
    }

    pub fn encodeSequenceCpu(self: *const Esm2T12Model, seq: []const u8) ![]f32 {
        const a = self.allocator;
        const l = seq.len;
        const n = l + 2;

        const x = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(x);
        const h = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(h);
        const q = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(q);
        const k = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(k);
        const v = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(v);
        const ao = try a.alloc(f32, n * HIDDEN_DIM);
        defer a.free(ao);
        const ffn_h = try a.alloc(f32, n * FFN_DIM);
        defer a.free(ffn_h);
        const scores = try a.alloc(f32, n);
        defer a.free(scores);

        for (0..n) |pos| {
            const tid: usize = if (pos == 0) CLS_TOKEN else if (pos == n - 1) EOS_TOKEN else aaToTokenId(seq[pos - 1]);
            const src = self.embed_tokens[tid * HIDDEN_DIM ..][0..HIDDEN_DIM];
            const dst = x[pos * HIDDEN_DIM ..][0..HIDDEN_DIM];
            for (0..HIDDEN_DIM) |c| dst[c] = src[c] * TOKEN_DROPOUT_SCALE;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        for (&self.layers) |*lay| {
            layerNormCpu(x, lay.attn_ln_w, lay.attn_ln_b, h, n);
            linearCpu(&lay.q, h, q, n);
            linearCpu(&lay.k, h, k, n);
            linearCpu(&lay.v, h, v, n);
            applyRopeCpu(q, lay.inv_freq, n);
            applyRopeCpu(k, lay.inv_freq, n);

            @memset(ao, 0.0);
            for (0..NUM_HEADS) |hi| {
                const ho = hi * HEAD_DIM;
                for (0..n) |i| {
                    const qp = q[i * HIDDEN_DIM + ho ..][0..HEAD_DIM];
                    var rmax: f32 = -std.math.inf(f32);
                    for (0..n) |j| {
                        const kp = k[j * HIDDEN_DIM + ho ..][0..HEAD_DIM];
                        const s = dotSimd(qp, kp) * scale;
                        scores[j] = s;
                        if (s > rmax) rmax = s;
                    }
                    var sum_e: f32 = 0.0;
                    for (scores) |*s| {
                        s.* = @exp(s.* - rmax);
                        sum_e += s.*;
                    }
                    const inv_s = 1.0 / sum_e;
                    const op = ao[i * HIDDEN_DIM + ho ..][0..HEAD_DIM];
                    for (0..n) |j| {
                        const w = scores[j] * inv_s;
                        const vp = v[j * HIDDEN_DIM + ho ..][0..HEAD_DIM];
                        for (0..HEAD_DIM) |d| op[d] += w * vp[d];
                    }
                }
            }
            linearCpu(&lay.out_proj, ao, h, n);
            for (0..n * HIDDEN_DIM) |i| x[i] += h[i];

            layerNormCpu(x, lay.ffn_ln_w, lay.ffn_ln_b, h, n);
            linearCpu(&lay.fc1, h, ffn_h, n);
            for (ffn_h) |*val| val.* = geluExact(val.*);
            linearCpu(&lay.fc2, ffn_h, h, n);
            for (0..n * HIDDEN_DIM) |i| x[i] += h[i];
        }
        layerNormCpu(x, self.final_ln_w, self.final_ln_b, h, n);

        const out = try a.alloc(f32, l * HIDDEN_DIM);
        @memcpy(out, h[HIDDEN_DIM .. (l + 1) * HIDDEN_DIM]);
        return out;
    }
};

test "esm2_t12 aaToTokenId" {
    try std.testing.expectEqual(@as(u8, 4), aaToTokenId('L'));
    try std.testing.expectEqual(@as(u8, 5), aaToTokenId('a'));
    try std.testing.expectEqual(@as(u8, 22), aaToTokenId('W'));
    try std.testing.expectEqual(@as(u8, 24), aaToTokenId('?'));
}
