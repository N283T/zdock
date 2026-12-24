//! Pure-Zig `LigandPro/Matcha` v2 neural docking model and 3-stage Riemannian Flow Matching ODE engine.
//!
//! Architecture (matches `LigandPro/Matcha` safetensors checkpoints exactly):
//!   - `feature_dim = 320`, `num_heads = 8`, `head_dim = 40`
//!   - `llm_emb_dim = 480` (ESM2-t12-35M residue embeddings)
//!   - `num_ligand_blocks = 2`, `num_transformer_blocks = 12`
//!   - `num_kernel_pos_encoder = 128`
//!   - Stage 1 & 3: `use_qk_bias = true`; Stage 2: `use_qk_bias = false`
//!   - Torsion decoder: 2-layer ESM2 Encoder with RoPE (`layer_norm_eps = 1e-5`)
//!   - Supports Apple Metal GPU acceleration (`MetalContext`) and SIMD CPU execution.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st_mod = @import("safetensors.zig");
const metal_mod = @import("metal_matcha.zig");
const feat_mod = @import("matcha_feat.zig");
const pdb_io = @import("pdb_io.zig");

pub const Vec3f = pdb_io.Vec3f;

pub const D: usize = 320;
pub const H: usize = 8;
pub const HD: usize = D / H; // 40
pub const MLP_D: usize = D * 4; // 1280
pub const LLM_D: usize = 480;
pub const K_GAUSS: usize = 128;
pub const FREQ_D: usize = 256;
pub const N_LIG_BLOCKS: usize = 2;
pub const N_SELF_BLOCKS: usize = 12;
pub const N_TOR_LAYERS: usize = 2;
pub const N_LIG_ATOM_TYPES: usize = 24; // 23 + 1 padding
pub const N_AA_TYPES: usize = 21;
pub const LIG_NUM_TYPES: usize = N_LIG_ATOM_TYPES + 2; // 26
pub const COMPLEX_NUM_TYPES: usize = LIG_NUM_TYPES + N_AA_TYPES; // 47

const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []f32, // [out_dim, in_dim]
    bias: ?[]f32, // [out_dim]

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, in_d: usize, out_d: usize, has_bias: bool) !Linear {
        var buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
        const w = try st.loadF32Alloc(alloc, w_name, &.{ out_d, in_d });
        errdefer alloc.free(w);
        var b: ?[]f32 = null;
        if (has_bias) {
            const b_name = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
            b = try st.loadF32Alloc(alloc, b_name, &.{out_d});
        }
        return .{ .in_dim = in_d, .out_dim = out_d, .weight = w, .bias = b };
    }

    fn deinit(self: *Linear, alloc: Allocator) void {
        alloc.free(self.weight);
        if (self.bias) |b| alloc.free(b);
    }
};

const LayerNormParams = struct {
    weight: []f32,
    bias: []f32,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, dim: usize) !LayerNormParams {
        var buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
        const w = try st.loadF32Alloc(alloc, w_name, &.{dim});
        errdefer alloc.free(w);
        const b_name = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
        const b = try st.loadF32Alloc(alloc, b_name, &.{dim});
        return .{ .weight = w, .bias = b };
    }

    fn deinit(self: *LayerNormParams, alloc: Allocator) void {
        alloc.free(self.weight);
        alloc.free(self.bias);
    }
};

const DiTBlock = struct {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    mlp0: Linear,
    mlp2: Linear,
    adaln: Linear,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8) !DiTBlock {
        var b: [256]u8 = undefined;
        return .{
            .q_proj = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.attn.q_proj", .{prefix}), D, D, false),
            .k_proj = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.attn.k_proj", .{prefix}), D, D, false),
            .v_proj = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.attn.v_proj", .{prefix}), D, D, false),
            .out_proj = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.attn.out_proj", .{prefix}), D, D, true),
            .mlp0 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.mlp.0", .{prefix}), D, MLP_D, true),
            .mlp2 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.mlp.2", .{prefix}), MLP_D, D, true),
            .adaln = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.adaLN_modulation.1", .{prefix}), D, 6 * D, true),
        };
    }

    fn deinit(self: *DiTBlock, alloc: Allocator) void {
        self.q_proj.deinit(alloc);
        self.k_proj.deinit(alloc);
        self.v_proj.deinit(alloc);
        self.out_proj.deinit(alloc);
        self.mlp0.deinit(alloc);
        self.mlp2.deinit(alloc);
        self.adaln.deinit(alloc);
    }
};

const DistanceBias = struct {
    means: []f32, // [K_GAUSS]
    stds: []f32, // [K_GAUSS]
    mul: []f32, // [n_edge_types]
    bias: []f32, // [n_edge_types]
    out1: Linear,
    out2: Linear,
    vec1: Linear,
    vec2: Linear,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, prefix: []const u8, n_edge_types: usize) !DistanceBias {
        var b: [256]u8 = undefined;
        return .{
            .means = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.gaussian.means.weight", .{prefix}), &.{ 1, K_GAUSS }),
            .stds = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.gaussian.stds.weight", .{prefix}), &.{ 1, K_GAUSS }),
            .mul = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.gaussian.mul.weight", .{prefix}), &.{ n_edge_types, 1 }),
            .bias = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "{s}.gaussian.bias.weight", .{prefix}), &.{ n_edge_types, 1 }),
            .out1 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.out_proj.layer1", .{prefix}), K_GAUSS, K_GAUSS, true),
            .out2 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.out_proj.layer2", .{prefix}), K_GAUSS, H, true),
            .vec1 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.vector_proj.layer1", .{prefix}), 3, 128, true),
            .vec2 = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "{s}.vector_proj.layer2", .{prefix}), 128, H, true),
        };
    }

    fn deinit(self: *DistanceBias, alloc: Allocator) void {
        alloc.free(self.means);
        alloc.free(self.stds);
        alloc.free(self.mul);
        alloc.free(self.bias);
        self.out1.deinit(alloc);
        self.out2.deinit(alloc);
        self.vec1.deinit(alloc);
        self.vec2.deinit(alloc);
    }
};

const TorLayer = struct {
    attn_ln: LayerNormParams,
    q: Linear,
    k: Linear,
    v: Linear,
    out_dense: Linear,
    inv_freq: []f32, // [HD / 2 = 20]
    ffn_ln: LayerNormParams,
    inter_dense: Linear,
    ffn_dense: Linear,

    fn load(st: *const st_mod.SafeTensors, alloc: Allocator, idx: usize) !TorLayer {
        var b: [256]u8 = undefined;
        return .{
            .attn_ln = try LayerNormParams.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.LayerNorm", .{idx}), D),
            .q = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.self.query", .{idx}), D, D, true),
            .k = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.self.key", .{idx}), D, D, true),
            .v = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.self.value", .{idx}), D, D, true),
            .out_dense = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.output.dense", .{idx}), D, D, true),
            .inv_freq = try st.loadF32Alloc(alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.attention.self.rotary_embeddings.inv_freq", .{idx}), &.{HD / 2}),
            .ffn_ln = try LayerNormParams.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.LayerNorm", .{idx}), D),
            .inter_dense = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.intermediate.dense", .{idx}), D, MLP_D, true),
            .ffn_dense = try Linear.load(st, alloc, try std.fmt.bufPrint(&b, "tor_decoder.layer.{d}.output.dense", .{idx}), MLP_D, D, true),
        };
    }

    fn deinit(self: *TorLayer, alloc: Allocator) void {
        self.attn_ln.deinit(alloc);
        self.q.deinit(alloc);
        self.k.deinit(alloc);
        self.v.deinit(alloc);
        self.out_dense.deinit(alloc);
        alloc.free(self.inv_freq);
        self.ffn_ln.deinit(alloc);
        self.inter_dense.deinit(alloc);
        self.ffn_dense.deinit(alloc);
    }
};

pub const ForwardOutput = struct {
    v_tr: Vec3f,
    v_rot: Vec3f,
    v_tor: []f32, // owned by caller
};

pub const MatchaModel = struct {
    allocator: Allocator,
    use_qk_bias: bool,
    metal: ?*const metal_mod.MetalContext,

    cls_token_tr: []f32, // [D]
    cls_token_rot: []f32, // [D]

    t_mlp0: Linear,
    t_mlp2: Linear,

    atom_embs: [16][]f32, // each [(dim+1), D]

    prot_fc1: Linear,
    prot_fc2: Linear,

    coord_mlp0: Linear,
    coord_mlp2: Linear,

    lig_dist: DistanceBias,
    cplx_dist: DistanceBias,

    lig_blocks: [N_LIG_BLOCKS]DiTBlock,
    self_blocks: [N_SELF_BLOCKS]DiTBlock,

    tr_fc1: Linear,
    tr_fc2: Linear,
    rot_fc1: Linear,
    rot_fc2: Linear,

    tor_vec0: Linear,
    tor_vec2: Linear,
    tor_layers: [N_TOR_LAYERS]TorLayer,
    tor_ln_after: LayerNormParams,
    tor_fc1: Linear,
    tor_fc2: Linear,

    pub fn load(
        allocator: Allocator,
        safetensors_path: []const u8,
        use_qk_bias: bool,
        metal: ?*const metal_mod.MetalContext,
    ) !MatchaModel {
        var st = try st_mod.SafeTensors.open(allocator, safetensors_path);
        defer st.deinit();

        var m: MatchaModel = undefined;
        m.allocator = allocator;
        m.use_qk_bias = use_qk_bias;
        m.metal = metal;

        m.cls_token_tr = try st.loadF32Alloc(allocator, "cls_token_tr", &.{ 1, 1, D });
        m.cls_token_rot = try st.loadF32Alloc(allocator, "cls_token_rot", &.{ 1, 1, D });
        m.t_mlp0 = try Linear.load(&st, allocator, "timestep_embedding.mlp.0", FREQ_D, D, true);
        m.t_mlp2 = try Linear.load(&st, allocator, "timestep_embedding.mlp.2", D, D, true);

        var buf: [256]u8 = undefined;
        for (0..16) |fi| {
            const name = try std.fmt.bufPrint(&buf, "ligand_atom_encoder.atom_embedding_list.{d}.weight", .{fi});
            m.atom_embs[fi] = try st.loadF32Alloc(allocator, name, &.{ feat_mod.lig_feature_dims[fi] + 1, D });
        }

        m.prot_fc1 = try Linear.load(&st, allocator, "protein_embedder.fc1", LLM_D, LLM_D, true);
        m.prot_fc2 = try Linear.load(&st, allocator, "protein_embedder.fc2", LLM_D, D, true);

        m.coord_mlp0 = try Linear.load(&st, allocator, "coord_pos_encoding.mlp.0", 3, D, true);
        m.coord_mlp2 = try Linear.load(&st, allocator, "coord_pos_encoding.mlp.2", D, D, true);

        m.lig_dist = try DistanceBias.load(&st, allocator, "ligand_distance_encoder", LIG_NUM_TYPES * LIG_NUM_TYPES);
        m.cplx_dist = try DistanceBias.load(&st, allocator, "complex_distance_encoder", COMPLEX_NUM_TYPES * COMPLEX_NUM_TYPES);

        for (0..N_LIG_BLOCKS) |i| {
            m.lig_blocks[i] = try DiTBlock.load(&st, allocator, try std.fmt.bufPrint(&buf, "ligand_attention_block_list.{d}", .{i}));
        }
        for (0..N_SELF_BLOCKS) |i| {
            m.self_blocks[i] = try DiTBlock.load(&st, allocator, try std.fmt.bufPrint(&buf, "self_attention_block_list.{d}", .{i}));
        }

        m.tr_fc1 = try Linear.load(&st, allocator, "tr_head.fc1", D, D, true);
        m.tr_fc2 = try Linear.load(&st, allocator, "tr_head.fc2", D, 3, true);
        m.rot_fc1 = try Linear.load(&st, allocator, "rot_head.fc1", D, D, true);
        m.rot_fc2 = try Linear.load(&st, allocator, "rot_head.fc2", D, 3, true);

        m.tor_vec0 = try Linear.load(&st, allocator, "torsion_vector_encoding.mlp.0", 3, D, true);
        m.tor_vec2 = try Linear.load(&st, allocator, "torsion_vector_encoding.mlp.2", D, D, true);
        for (0..N_TOR_LAYERS) |i| {
            m.tor_layers[i] = try TorLayer.load(&st, allocator, i);
        }
        m.tor_ln_after = try LayerNormParams.load(&st, allocator, "tor_decoder.emb_layer_norm_after", D);
        m.tor_fc1 = try Linear.load(&st, allocator, "tor_head.fc1", D, D, true);
        m.tor_fc2 = try Linear.load(&st, allocator, "tor_head.fc2", D, 1, true);
        return m;
    }

    pub fn deinit(self: *MatchaModel) void {
        const a = self.allocator;
        a.free(self.cls_token_tr);
        a.free(self.cls_token_rot);
        self.t_mlp0.deinit(a);
        self.t_mlp2.deinit(a);
        for (&self.atom_embs) |e| a.free(e);
        self.prot_fc1.deinit(a);
        self.prot_fc2.deinit(a);
        self.coord_mlp0.deinit(a);
        self.coord_mlp2.deinit(a);
        self.lig_dist.deinit(a);
        self.cplx_dist.deinit(a);
        for (&self.lig_blocks) |*b| b.deinit(a);
        for (&self.self_blocks) |*b| b.deinit(a);
        self.tr_fc1.deinit(a);
        self.tr_fc2.deinit(a);
        self.rot_fc1.deinit(a);
        self.rot_fc2.deinit(a);
        self.tor_vec0.deinit(a);
        self.tor_vec2.deinit(a);
        for (&self.tor_layers) |*l| l.deinit(a);
        self.tor_ln_after.deinit(a);
        self.tor_fc1.deinit(a);
        self.tor_fc2.deinit(a);
        self.* = undefined;
    }

    // --- Activations & Norms ---
    inline fn silu(x: f32) f32 {
        return x / (1.0 + @exp(-x));
    }
    extern "c" fn erf(x: f64) f64;
    inline fn geluExact(x: f32) f32 {
        // Exact erf-based GELU matching PyTorch F.gelu (approximate='none')
        const inv_sqrt2: f64 = 0.70710678118654752440;
        const xf: f64 = x;
        return @floatCast(0.5 * xf * (1.0 + erf(xf * inv_sqrt2)));
    }
    inline fn geluTanh(x: f32) f32 {
        const s: f32 = 0.7978845608028654; // sqrt(2/pi)
        const inner = s * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + std.math.tanh(inner));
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

    fn linearForwardCpu(lin: *const Linear, x: []const f32, y: []f32, rows: usize) void {
        const k = lin.in_dim;
        const n = lin.out_dim;
        for (0..rows) |r| {
            const xr = x[r * k .. (r + 1) * k];
            const yr = y[r * n .. (r + 1) * n];
            for (0..n) |c| {
                const wr = lin.weight[c * k .. (c + 1) * k];
                var acc = dotSimd(xr, wr);
                if (lin.bias) |b| acc += b[c];
                yr[c] = acc;
            }
        }
    }

    fn linearForward(self: *const MatchaModel, lin: *const Linear, x: []const f32, y: []f32, rows: usize) void {
        // Dispatch large GEMMs to Apple Metal GPU when enabled.
        if (self.metal) |mtl| {
            if (rows * lin.out_dim * lin.in_dim >= 64 * 1024 * 8) {
                if (mtl.gemmNT(x, lin.weight, lin.bias, y, rows, lin.out_dim, lin.in_dim)) return;
            }
        }
        linearForwardCpu(lin, x, y, rows);
    }

    fn layerNormNoAffine(x: []const f32, out: []f32, rows: usize, dim: usize, eps: f32) void {
        for (0..rows) |r| {
            const xr = x[r * dim .. (r + 1) * dim];
            const orow = out[r * dim .. (r + 1) * dim];
            var mean: f64 = 0.0;
            for (xr) |v| mean += v;
            mean /= @floatFromInt(dim);
            var var_sum: f64 = 0.0;
            for (xr) |v| {
                const d = @as(f64, v) - mean;
                var_sum += d * d;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(dim)) + eps));
            const mf: f32 = @floatCast(mean);
            for (0..dim) |c| orow[c] = (xr[c] - mf) * inv;
        }
    }

    fn layerNormAffine(x: []const f32, out: []f32, ln: *const LayerNormParams, rows: usize, dim: usize, eps: f32) void {
        for (0..rows) |r| {
            const xr = x[r * dim .. (r + 1) * dim];
            const orow = out[r * dim .. (r + 1) * dim];
            var mean: f64 = 0.0;
            for (xr) |v| mean += v;
            mean /= @floatFromInt(dim);
            var var_sum: f64 = 0.0;
            for (xr) |v| {
                const d = @as(f64, v) - mean;
                var_sum += d * d;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(dim)) + eps));
            const mf: f32 = @floatCast(mean);
            for (0..dim) |c| orow[c] = (xr[c] - mf) * inv * ln.weight[c] + ln.bias[c];
        }
    }

    fn computeTimestepEmb(self: *const MatchaModel, t: f32, out: []f32) void {
        // TimestepEmbedder with scale_factor = 1, frequency_embedding_size = 256
        var freq: [FREQ_D]f32 = undefined;
        const half = FREQ_D / 2;
        const neg_log_max: f64 = -@log(@as(f64, 10000.0));
        for (0..half) |i| {
            const f: f32 = @floatCast(@exp(neg_log_max * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half))));
            const arg = t * f;
            freq[i] = @cos(arg);
            freq[i + half] = @sin(arg);
        }
        var h: [D]f32 = undefined;
        linearForwardCpu(&self.t_mlp0, &freq, &h, 1);
        for (&h) |*v| v.* = silu(v.*);
        linearForwardCpu(&self.t_mlp2, &h, out, 1);
    }

    fn addCoordPosEncoding(self: *const MatchaModel, pos: []const Vec3f, seq: []f32) !void {
        const n = pos.len;
        const flat = try self.allocator.alloc(f32, n * 3);
        defer self.allocator.free(flat);
        for (pos, 0..) |p, i| {
            flat[i * 3 + 0] = p[0];
            flat[i * 3 + 1] = p[1];
            flat[i * 3 + 2] = p[2];
        }
        const h = try self.allocator.alloc(f32, n * D);
        defer self.allocator.free(h);
        linearForwardCpu(&self.coord_mlp0, flat, h, n);
        for (h) |*v| v.* = silu(v.*);
        const o = try self.allocator.alloc(f32, n * D);
        defer self.allocator.free(o);
        self.linearForward(&self.coord_mlp2, h, o, n);
        for (0..n * D) |i| seq[i] += o[i];
    }

    fn computeDistanceBias(
        self: *const MatchaModel,
        db: *const DistanceBias,
        pos: []const Vec3f,
        lig_toks: []const u32,
        prot_toks: ?[]const u8,
        out_pair: []f32, // [H, N, N]
    ) !void {
        const a = self.allocator;
        const n = pos.len;
        const l_prot = if (prot_toks) |pt| pt.len else 0;
        const l_lig = n - l_prot;
        const num_types = if (prot_toks != null) COMPLEX_NUM_TYPES else LIG_NUM_TYPES;

        const node_types = try a.alloc(usize, n);
        defer a.free(node_types);
        node_types[0] = num_types - 2; // cls_tr
        node_types[1] = num_types - 1; // cls_rot
        for (lig_toks, 0..) |lt, i| node_types[2 + i] = lt;
        if (prot_toks) |pt| {
            for (pt, 0..) |aa, i| node_types[2 + lig_toks.len + i] = @as(usize, aa) + N_LIG_ATOM_TYPES;
        }

        @memset(out_pair, 0.0);

        const symEdge = struct {
            fn f(nt: []const usize, ntypes: usize, i: usize, j: usize) usize {
                const ea = nt[i] * ntypes + nt[j];
                const eb = nt[j] * ntypes + nt[i];
                return @min(ea, eb);
            }
        }.f;

        // Precompute batched Gaussian features for unique active (i, j) pairs:
        //   ligand-only: l_lig * l_lig pairs
        //   complex:     l_lig * l_lig + l_prot * l_lig unique distance pairs (reuse for symmetric transpose)
        const n_pairs = if (prot_toks == null) l_lig * l_lig else l_lig * l_lig + l_prot * l_lig;
        const g_in = try a.alloc(f32, n_pairs * K_GAUSS);
        defer a.free(g_in);
        const dlm_in = try a.alloc(f32, n_pairs * 3);
        defer a.free(dlm_in);

        const inv_sqrt_2pi: f32 = 1.0 / @sqrt(2.0 * @as(f32, 3.14159));
        var inv_stds: [K_GAUSS]f32 = undefined;
        var scales_k: [K_GAUSS]f32 = undefined;
        for (0..K_GAUSS) |k| {
            const stdv = @abs(db.stds[k]) + 1e-5;
            inv_stds[k] = 1.0 / stdv;
            scales_k[k] = inv_sqrt_2pi * inv_stds[k];
        }

        var pidx: usize = 0;
        for (0..l_lig) |i| {
            for (0..l_lig) |j| {
                const dx = pos[j][0] - pos[i][0];
                const dy = pos[j][1] - pos[i][1];
                const dz = pos[j][2] - pos[i][2];
                dlm_in[pidx * 3 + 0] = dx;
                dlm_in[pidx * 3 + 1] = dy;
                dlm_in[pidx * 3 + 2] = dz;
                const dist = 1.0 / (dx * dx + dy * dy + dz * dz + 1.0);
                const et = symEdge(node_types, num_types, i, j);
                const d_sc = db.mul[et] * dist + db.bias[et];
                const row = g_in[pidx * K_GAUSS .. (pidx + 1) * K_GAUSS];
                for (0..K_GAUSS) |k| {
                    const z = (d_sc - db.means[k]) * inv_stds[k];
                    row[k] = @exp(-0.5 * z * z) * scales_k[k];
                }
                pidx += 1;
            }
        }
        if (prot_toks != null) {
            for (l_lig..n) |p| {
                for (0..l_lig) |l| {
                    // Row p (prot), col l (lig): pos[l] - pos[p]
                    const dx = pos[l][0] - pos[p][0];
                    const dy = pos[l][1] - pos[p][1];
                    const dz = pos[l][2] - pos[p][2];
                    dlm_in[pidx * 3 + 0] = dx;
                    dlm_in[pidx * 3 + 1] = dy;
                    dlm_in[pidx * 3 + 2] = dz;
                    const dist = 1.0 / (dx * dx + dy * dy + dz * dz + 1.0);
                    const et = symEdge(node_types, num_types, p, l);
                    const d_sc = db.mul[et] * dist + db.bias[et];
                    const row = g_in[pidx * K_GAUSS .. (pidx + 1) * K_GAUSS];
                    for (0..K_GAUSS) |k| {
                        const z = (d_sc - db.means[k]) * inv_stds[k];
                        row[k] = @exp(-0.5 * z * z) * scales_k[k];
                    }
                    pidx += 1;
                }
            }
        }

        // Batched out_proj(g_in) -> [n_pairs, H]
        const gh = try a.alloc(f32, n_pairs * K_GAUSS);
        defer a.free(gh);
        self.linearForward(&db.out1, g_in, gh, n_pairs);
        for (gh) |*v| v.* = geluExact(v.*);
        const edge_h = try a.alloc(f32, n_pairs * H);
        defer a.free(edge_h);
        self.linearForward(&db.out2, gh, edge_h, n_pairs);

        // Batched vector_proj(dlm_in) -> [n_pairs, H]
        const vh = try a.alloc(f32, n_pairs * 128);
        defer a.free(vh);
        self.linearForward(&db.vec1, dlm_in, vh, n_pairs);
        for (vh) |*v| v.* = geluExact(v.*);
        const vec_h = try a.alloc(f32, n_pairs * H);
        defer a.free(vec_h);
        self.linearForward(&db.vec2, vh, vec_h, n_pairs);

        // Scatter lig-lig
        pidx = 0;
        for (0..l_lig) |i| {
            for (0..l_lig) |j| {
                for (0..H) |h| out_pair[(h * n + i) * n + j] = edge_h[pidx * H + h] + vec_h[pidx * H + h];
                pidx += 1;
            }
        }

        // Complex prot-lig + lig-prot (only compute vector_proj(-dlm) for the prot-lig slice!)
        if (prot_toks != null) {
            const n_pl = l_prot * l_lig;
            const dlm_neg = try a.alloc(f32, n_pl * 3);
            defer a.free(dlm_neg);
            const base_pl = l_lig * l_lig;
            for (0..n_pl * 3) |q| dlm_neg[q] = -dlm_in[base_pl * 3 + q];
            const vhn = try a.alloc(f32, n_pl * 128);
            defer a.free(vhn);
            self.linearForward(&db.vec1, dlm_neg, vhn, n_pl);
            for (vhn) |*v| v.* = geluExact(v.*);
            const vec_neg_h = try a.alloc(f32, n_pl * H);
            defer a.free(vec_neg_h);
            self.linearForward(&db.vec2, vhn, vec_neg_h, n_pl);

            var pli: usize = 0;
            for (l_lig..n) |p| {
                for (0..l_lig) |l| {
                    const ep = edge_h[(base_pl + pli) * H ..][0..H];
                    const vp = vec_h[(base_pl + pli) * H ..][0..H];
                    const vn = vec_neg_h[pli * H ..][0..H];
                    for (0..H) |h| {
                        out_pair[(h * n + p) * n + l] = ep[h] + vp[h];
                        out_pair[(h * n + l) * n + p] = ep[h] + vn[h];
                    }
                    pli += 1;
                }
            }
        }
    }

    fn runDiTBlock(
        self: *const MatchaModel,
        blk: *const DiTBlock,
        seq: []f32, // [L, D]
        time_emb: *const [D]f32,
        pair_emb: []f32, // [H, L, L]
        seq_len: usize,
    ) !void {
        const a = self.allocator;
        // 1. adaLN modulation: SiLU(time_emb) -> Linear(D -> 6D)
        var t_silu: [D]f32 = undefined;
        for (0..D) |i| t_silu[i] = silu(time_emb[i]);
        var mod_all: [6 * D]f32 = undefined;
        linearForwardCpu(&blk.adaln, &t_silu, &mod_all, 1);
        const shift_msa = mod_all[0..D];
        const scale_msa = mod_all[D .. 2 * D];
        const gate_msa = mod_all[2 * D .. 3 * D];
        const shift_mlp = mod_all[3 * D .. 4 * D];
        const scale_mlp = mod_all[4 * D .. 5 * D];
        const gate_mlp = mod_all[5 * D .. 6 * D];

        // 2. modulate(norm1(x))
        const tmp = try a.alloc(f32, seq_len * D);
        defer a.free(tmp);
        layerNormNoAffine(seq, tmp, seq_len, D, 1e-6);
        for (0..seq_len) |i| {
            const row = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| row[c] = row[c] * (1.0 + scale_msa[c]) + shift_msa[c];
        }

        // 3. Q, K, V projections
        const q = try a.alloc(f32, seq_len * D);
        defer a.free(q);
        const k = try a.alloc(f32, seq_len * D);
        defer a.free(k);
        const v = try a.alloc(f32, seq_len * D);
        defer a.free(v);
        self.linearForward(&blk.q_proj, tmp, q, seq_len);
        self.linearForward(&blk.k_proj, tmp, k, seq_len);
        self.linearForward(&blk.v_proj, tmp, v, seq_len);

        // 4. Biased multi-head attention (Metal GPU or CPU)
        const attn_out = try a.alloc(f32, seq_len * D);
        defer a.free(attn_out);
        var used_gpu = false;
        if (self.metal) |mtl| {
            if (seq_len >= 64) {
                used_gpu = mtl.biasedMha(q, k, v, pair_emb, attn_out, seq_len, H, HD, self.use_qk_bias);
            }
        }
        if (!used_gpu) {
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
            const scores = try a.alloc(f32, seq_len);
            defer a.free(scores);
            @memset(attn_out, 0.0);
            for (0..H) |h| {
                const h_off = h * HD;
                for (0..seq_len) |i| {
                    const q_ptr = q[i * D + h_off ..][0..HD];
                    const pb_row = pair_emb[(h * seq_len + i) * seq_len ..][0..seq_len];
                    var row_max: f32 = -std.math.inf(f32);
                    for (0..seq_len) |j| {
                        const k_ptr = k[j * D + h_off ..][0..HD];
                        const qk = dotSimd(q_ptr, k_ptr) * scale;
                        const s = qk + pb_row[j];
                        scores[j] = s;
                        if (self.use_qk_bias) pb_row[j] += qk;
                        if (s > row_max) row_max = s;
                    }
                    var sum_exp: f32 = 0.0;
                    for (scores) |*s| {
                        s.* = @exp(s.* - row_max);
                        sum_exp += s.*;
                    }
                    const inv_sum = 1.0 / sum_exp;
                    const o_ptr = attn_out[i * D + h_off ..][0..HD];
                    for (0..seq_len) |j| {
                        const w = scores[j] * inv_sum;
                        const v_ptr = v[j * D + h_off ..][0..HD];
                        for (0..HD) |d| o_ptr[d] += w * v_ptr[d];
                    }
                }
            }
        }

        // 5. out_proj + residual gate_msa
        self.linearForward(&blk.out_proj, attn_out, tmp, seq_len);
        for (0..seq_len) |i| {
            const sr = seq[i * D .. (i + 1) * D];
            const tr = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| sr[c] += gate_msa[c] * tr[c];
        }

        // 6. modulate(norm2(x)) -> MLP (GELU tanh) -> residual gate_mlp
        layerNormNoAffine(seq, tmp, seq_len, D, 1e-6);
        for (0..seq_len) |i| {
            const row = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| row[c] = row[c] * (1.0 + scale_mlp[c]) + shift_mlp[c];
        }
        const h_mlp = try a.alloc(f32, seq_len * MLP_D);
        defer a.free(h_mlp);
        self.linearForward(&blk.mlp0, tmp, h_mlp, seq_len);
        for (h_mlp) |*val| val.* = geluTanh(val.*);
        self.linearForward(&blk.mlp2, h_mlp, tmp, seq_len);
        for (0..seq_len) |i| {
            const sr = seq[i * D .. (i + 1) * D];
            const tr = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| sr[c] += gate_mlp[c] * tr[c];
        }
    }

    fn applyRope(vec: []f32, inv_freq: []const f32, seq_len: usize) void {
        // HF EsmSelfAttention RotaryEmbedding:
        // half = HD/2 = 20; cos/sin repeated [0..20, 0..20]; rotate_half(x) = [-x[20..40], x[0..20]]
        const half = HD / 2;
        for (0..seq_len) |pos| {
            const pf: f32 = @floatFromInt(pos);
            for (0..H) |h| {
                const base = pos * D + h * HD;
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

    fn predictTorsions(
        self: *const MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        lig_pos: []const Vec3f, // [n_lig]
        lig_atom_seq: []const f32, // [n_lig * D] (after stripping 2 CLS tokens)
    ) ![]f32 {
        const a = self.allocator;
        const nb = lig_feat.nRotBonds();
        if (nb == 0) return try a.alloc(f32, 0);
        const n_lig = lig_feat.n_atoms;

        // 1. torsion_vector_encoding(pos[u] - pos[v])
        const rot_vecs = try a.alloc(f32, nb * 3);
        defer a.free(rot_vecs);
        for (lig_feat.rot_bonds, 0..) |rb, bi| {
            const pu = lig_pos[rb[0]];
            const pv = lig_pos[rb[1]];
            rot_vecs[bi * 3 + 0] = pu[0] - pv[0];
            rot_vecs[bi * 3 + 1] = pu[1] - pv[1];
            rot_vecs[bi * 3 + 2] = pu[2] - pv[2];
        }
        const tor_h = try a.alloc(f32, nb * D);
        defer a.free(tor_h);
        linearForwardCpu(&self.tor_vec0, rot_vecs, tor_h, nb);
        for (tor_h) |*v| v.* = silu(v.*);
        const tor_in = try a.alloc(f32, nb * D);
        defer a.free(tor_in);
        linearForwardCpu(&self.tor_vec2, tor_h, tor_in, nb);

        // 2. Add mean-pooled rotated-fragment embeddings
        for (0..nb) |bi| {
            const mask = lig_feat.mask_rotate[bi * n_lig .. (bi + 1) * n_lig];
            var cnt: f32 = 0.0;
            var acc: [D]f32 = @splat(0.0);
            for (0..n_lig) |ai| {
                if (!mask[ai]) continue;
                cnt += 1.0;
                const sr = lig_atom_seq[ai * D .. (ai + 1) * D];
                for (0..D) |c| acc[c] += sr[c];
            }
            if (cnt > 0.0) {
                const inv = 1.0 / cnt;
                for (0..D) |c| tor_in[bi * D + c] += acc[c] * inv;
            }
        }

        // 3. 2-layer Pre-LN EsmEncoder with RoPE
        const tmp = try a.alloc(f32, nb * D);
        defer a.free(tmp);
        const q = try a.alloc(f32, nb * D);
        defer a.free(q);
        const k = try a.alloc(f32, nb * D);
        defer a.free(k);
        const v = try a.alloc(f32, nb * D);
        defer a.free(v);
        const attn_out = try a.alloc(f32, nb * D);
        defer a.free(attn_out);
        const scores = try a.alloc(f32, nb);
        defer a.free(scores);
        const ffn_h = try a.alloc(f32, nb * MLP_D);
        defer a.free(ffn_h);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

        for (&self.tor_layers) |*layer| {
            // Self-attention (Pre-LN)
            layerNormAffine(tor_in, tmp, &layer.attn_ln, nb, D, 1e-5);
            linearForwardCpu(&layer.q, tmp, q, nb);
            linearForwardCpu(&layer.k, tmp, k, nb);
            linearForwardCpu(&layer.v, tmp, v, nb);
            applyRope(q, layer.inv_freq, nb);
            applyRope(k, layer.inv_freq, nb);

            @memset(attn_out, 0.0);
            for (0..H) |h| {
                const h_off = h * HD;
                for (0..nb) |i| {
                    const qp = q[i * D + h_off ..][0..HD];
                    var rmax: f32 = -std.math.inf(f32);
                    for (0..nb) |j| {
                        const kp = k[j * D + h_off ..][0..HD];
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
                    const op = attn_out[i * D + h_off ..][0..HD];
                    for (0..nb) |j| {
                        const w = scores[j] * inv_s;
                        const vp = v[j * D + h_off ..][0..HD];
                        for (0..HD) |d| op[d] += w * vp[d];
                    }
                }
            }
            linearForwardCpu(&layer.out_dense, attn_out, tmp, nb);
            for (0..nb * D) |i| tor_in[i] += tmp[i];

            // FFN (Pre-LN)
            layerNormAffine(tor_in, tmp, &layer.ffn_ln, nb, D, 1e-5);
            linearForwardCpu(&layer.inter_dense, tmp, ffn_h, nb);
            for (ffn_h) |*val| val.* = geluExact(val.*);
            linearForwardCpu(&layer.ffn_dense, ffn_h, tmp, nb);
            for (0..nb * D) |i| tor_in[i] += tmp[i];
        }

        // emb_layer_norm_after
        layerNormAffine(tor_in, tmp, &self.tor_ln_after, nb, D, 1e-5);

        // tor_head (timm.Mlp: exact GELU)
        const head_h = try a.alloc(f32, nb * D);
        defer a.free(head_h);
        linearForwardCpu(&self.tor_fc1, tmp, head_h, nb);
        for (head_h) |*val| val.* = geluExact(val.*);
        const out_tor = try a.alloc(f32, nb);
        linearForwardCpu(&self.tor_fc2, head_h, out_tor, nb);
        return out_tor;
    }

    /// Single Matcha forward pass on a single protein-ligand complex (centered coordinates).
    pub fn forwardStep(
        self: *const MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        lig_pos: []const Vec3f, // [n_lig]
        prot_ca_pos: []const Vec3f, // [n_prot]
        prot_aa_tokens: []const u8, // [n_prot]
        prot_esm_emb: []const f32, // [n_prot * 480]
        t: f32,
    ) !ForwardOutput {
        const a = self.allocator;
        const n_lig = lig_feat.n_atoms;
        const n_prot = prot_ca_pos.len;
        const n_lig_cls = n_lig + 2;
        const n_total = n_lig_cls + n_prot;

        // 1. Time embedding
        var time_emb: [D]f32 = undefined;
        self.computeTimestepEmb(t, &time_emb);

        // 2. Ligand atom encoder + 2 CLS tokens
        const lig_seq = try a.alloc(f32, n_lig_cls * D);
        defer a.free(lig_seq);
        @memcpy(lig_seq[0..D], self.cls_token_tr);
        @memcpy(lig_seq[D .. 2 * D], self.cls_token_rot);
        for (0..n_lig) |i| {
            const dst = lig_seq[(2 + i) * D .. (3 + i) * D];
            @memset(dst, 0.0);
            const row_x = lig_feat.x[i * 16 .. (i + 1) * 16];
            for (0..16) |fi| {
                const idx = row_x[fi];
                const emb = self.atom_embs[fi][idx * D .. (idx + 1) * D];
                for (0..D) |c| dst[c] += emb[c];
            }
        }

        // Ligand positions including 2 CLS tokens at ligand centroid
        var lig_center: Vec3f = .{ 0, 0, 0 };
        for (lig_pos) |p| {
            lig_center[0] += p[0];
            lig_center[1] += p[1];
            lig_center[2] += p[2];
        }
        const inv_nl = 1.0 / @as(f32, @floatFromInt(n_lig));
        lig_center = .{ lig_center[0] * inv_nl, lig_center[1] * inv_nl, lig_center[2] * inv_nl };

        const lig_pos_cls = try a.alloc(Vec3f, n_lig_cls);
        defer a.free(lig_pos_cls);
        lig_pos_cls[0] = lig_center;
        lig_pos_cls[1] = lig_center;
        @memcpy(lig_pos_cls[2..], lig_pos);

        // Ligand token 0 slice for DistanceBias
        const lig_tok0 = try a.alloc(u32, n_lig);
        defer a.free(lig_tok0);
        for (0..n_lig) |i| lig_tok0[i] = lig_feat.x[i * 16];

        // 3. Ligand distance bias + 2 ligand DiT blocks
        const lig_pair = try a.alloc(f32, H * n_lig_cls * n_lig_cls);
        defer a.free(lig_pair);
        try self.computeDistanceBias(&self.lig_dist, lig_pos_cls, lig_tok0, null, lig_pair);
        for (&self.lig_blocks) |*blk| {
            try self.runDiTBlock(blk, lig_seq, &time_emb, lig_pair, n_lig_cls);
        }
        try self.addCoordPosEncoding(lig_pos_cls, lig_seq);

        // 4. Protein embedder (480 -> 480 -> GELU -> 320) + coord pos encoding
        const prot_h = try a.alloc(f32, n_prot * LLM_D);
        defer a.free(prot_h);
        self.linearForward(&self.prot_fc1, prot_esm_emb, prot_h, n_prot);
        for (prot_h) |*v| v.* = geluExact(v.*);
        const prot_seq = try a.alloc(f32, n_prot * D);
        defer a.free(prot_seq);
        self.linearForward(&self.prot_fc2, prot_h, prot_seq, n_prot);
        try self.addCoordPosEncoding(prot_ca_pos, prot_seq);

        // 5. Concatenate ligand + protein sequences and positions
        const seq = try a.alloc(f32, n_total * D);
        defer a.free(seq);
        @memcpy(seq[0 .. n_lig_cls * D], lig_seq);
        @memcpy(seq[n_lig_cls * D ..], prot_seq);

        const pos = try a.alloc(Vec3f, n_total);
        defer a.free(pos);
        @memcpy(pos[0..n_lig_cls], lig_pos_cls);
        @memcpy(pos[n_lig_cls..], prot_ca_pos);

        // 6. Complex distance bias + 12 complex DiT blocks
        const cplx_pair = try a.alloc(f32, H * n_total * n_total);
        defer a.free(cplx_pair);
        try self.computeDistanceBias(&self.cplx_dist, pos, lig_tok0, prot_aa_tokens, cplx_pair);
        for (&self.self_blocks) |*blk| {
            try self.runDiTBlock(blk, seq, &time_emb, cplx_pair, n_total);
        }

        // 7. Translation & rotation heads (timm.Mlp: exact GELU)
        var head_h: [D]f32 = undefined;
        var v_tr: Vec3f = undefined;
        var v_rot: Vec3f = undefined;

        linearForwardCpu(&self.tr_fc1, seq[0..D], &head_h, 1);
        for (&head_h) |*v| v.* = geluExact(v.*);
        linearForwardCpu(&self.tr_fc2, &head_h, &v_tr, 1);

        linearForwardCpu(&self.rot_fc1, seq[D .. 2 * D], &head_h, 1);
        for (&head_h) |*v| v.* = geluExact(v.*);
        linearForwardCpu(&self.rot_fc2, &head_h, &v_rot, 1);

        // 8. Torsion decoder
        const v_tor = try self.predictTorsions(lig_feat, lig_pos, seq[2 * D .. n_lig_cls * D]);

        return .{
            .v_tr = v_tr,
            .v_rot = v_rot,
            .v_tor = v_tor,
        };
    }
};

// --- Riemannian Flow Matching SO(3) / SO(2) / R^3 Updates (matching `rotation.py` & `transforms.py`) ---

pub fn expmSO3(omega: Vec3f, dt: f32) [9]f32 {
    const theta = @sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
    const denom = theta + 1e-8;
    const ox = omega[0] / denom;
    const oy = omega[1] / denom;
    const oz = omega[2] / denom;
    const s = @sin(theta * dt);
    const omc = 1.0 - @cos(theta * dt);
    // Omega_normalized = [[0, -oz, oy], [oz, 0, -ox], [-oy, ox, 0]]
    // Omega_normalized^2:
    const k00 = -(oy * oy + oz * oz);
    const k01 = ox * oy;
    const k02 = ox * oz;
    const k11 = -(ox * ox + oz * oz);
    const k12 = oy * oz;
    const k22 = -(ox * ox + oy * oy);
    return .{
        1.0 + omc * k00,     -s * oz + omc * k01, s * oy + omc * k02,
        s * oz + omc * k01,  1.0 + omc * k11,     -s * ox + omc * k12,
        -s * oy + omc * k02, s * ox + omc * k12,  1.0 + omc * k22,
    };
}

pub fn rotvecToRotmat(rotvec: Vec3f) [9]f32 {
    const theta = @sqrt(rotvec[0] * rotvec[0] + rotvec[1] * rotvec[1] + rotvec[2] * rotvec[2]);
    if (theta < 1e-12) return .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const n1 = rotvec[0] / theta;
    const n2 = rotvec[1] / theta;
    const n3 = rotvec[2] / theta;
    const c = @cos(theta);
    const s = @sin(theta);
    const omc = 1.0 - c;
    return .{
        c + n1 * n1 * omc,      n1 * n2 * omc - n3 * s, n1 * n3 * omc + n2 * s,
        n1 * n2 * omc + n3 * s, c + n2 * n2 * omc,      n2 * n3 * omc - n1 * s,
        n1 * n3 * omc - n2 * s, n2 * n3 * omc + n1 * s, c + n3 * n3 * omc,
    };
}

pub fn meanPos(pos: []const Vec3f) Vec3f {
    if (pos.len == 0) return .{ 0, 0, 0 };
    var s: Vec3f = .{ 0, 0, 0 };
    for (pos) |p| {
        s[0] += p[0];
        s[1] += p[1];
        s[2] += p[2];
    }
    const inv = 1.0 / @as(f32, @floatFromInt(pos.len));
    return .{ s[0] * inv, s[1] * inv, s[2] * inv };
}

pub fn applyTorChangesInplace(
    pos: []Vec3f,
    lig_feat: *const feat_mod.LigFeatures,
    tor_updates: []const f32,
) void {
    const nb = lig_feat.nRotBonds();
    if (nb == 0) return;
    const n = pos.len;
    const init_mean = meanPos(pos);
    for (0..nb) |bi| {
        const u = lig_feat.rot_bonds[bi][0];
        const v = lig_feat.rot_bonds[bi][1];
        const rv_raw: Vec3f = .{ pos[u][0] - pos[v][0], pos[u][1] - pos[v][1], pos[u][2] - pos[v][2] };
        const norm = @sqrt(rv_raw[0] * rv_raw[0] + rv_raw[1] * rv_raw[1] + rv_raw[2] * rv_raw[2]);
        if (norm < 1e-8) continue;
        const sc = tor_updates[bi] / norm;
        const r = rotvecToRotmat(.{ rv_raw[0] * sc, rv_raw[1] * sc, rv_raw[2] * sc });
        const pv = pos[v];
        const mask = lig_feat.mask_rotate[bi * n .. (bi + 1) * n];
        for (0..n) |ai| {
            if (!mask[ai]) continue;
            const dx = pos[ai][0] - pv[0];
            const dy = pos[ai][1] - pv[1];
            const dz = pos[ai][2] - pv[2];
            pos[ai] = .{
                r[0] * dx + r[1] * dy + r[2] * dz + pv[0],
                r[3] * dx + r[4] * dy + r[5] * dz + pv[1],
                r[6] * dx + r[7] * dy + r[8] * dz + pv[2],
            };
        }
    }
    const new_mean = meanPos(pos);
    for (pos) |*p| {
        p[0] += init_mean[0] - new_mean[0];
        p[1] += init_mean[1] - new_mean[1];
        p[2] += init_mean[2] - new_mean[2];
    }
}

pub fn applyTrRotInplace(pos: []Vec3f, tr: Vec3f, rot: [9]f32) void {
    const m = meanPos(pos);
    for (pos) |*p| {
        const dx = p[0] - m[0];
        const dy = p[1] - m[1];
        const dz = p[2] - m[2];
        p[0] = rot[0] * dx + rot[1] * dy + rot[2] * dz + tr[0];
        p[1] = rot[3] * dx + rot[4] * dy + rot[5] * dz + tr[1];
        p[2] = rot[6] * dx + rot[7] * dy + rot[8] * dz + tr[2];
    }
}

/// Integrate one Matcha stage via Euler ODE (`num_steps`, default 10) matching `matcha/utils/inference.py`.
pub fn runEulerStage(
    allocator: Allocator,
    model: *const MatchaModel,
    lig_feat: *const feat_mod.LigFeatures,
    pos: []Vec3f, // mutated in-place (in protein-centered frame)
    prot_ca_pos: []const Vec3f,
    prot_aa_tokens: []const u8,
    prot_esm_emb: []const f32,
    num_steps: usize,
) !Vec3f {
    const h: f32 = 1.0 / @as(f32, @floatFromInt(num_steps));
    var tr = meanPos(pos);
    var t: f32 = 0.0;
    const tor_step = try allocator.alloc(f32, lig_feat.nRotBonds());
    defer allocator.free(tor_step);

    for (0..num_steps) |_| {
        const out = try model.forwardStep(lig_feat, pos, prot_ca_pos, prot_aa_tokens, prot_esm_emb, t);
        defer allocator.free(out.v_tor);

        tr = .{ tr[0] + h * out.v_tr[0], tr[1] + h * out.v_tr[1], tr[2] + h * out.v_tr[2] };
        const r = expmSO3(out.v_rot, h);
        for (tor_step, out.v_tor) |*dst, src| dst.* = h * src;

        applyTorChangesInplace(pos, lig_feat, tor_step);
        applyTrRotInplace(pos, tr, r);
        t += h;
    }
    return tr;
}

test "expmSO3 identity and orthogonality" {
    const r0 = expmSO3(.{ 0, 0, 0 }, 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), r0[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), r0[1], 1e-5);
    const r1 = expmSO3(.{ 0.3, -0.7, 1.1 }, 0.1);
    // R^T R == I
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f32 = 0;
            for (0..3) |k| s += r1[k * 3 + i] * r1[k * 3 + j];
            const exp: f32 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(exp, s, 1e-5);
        }
    }
}
