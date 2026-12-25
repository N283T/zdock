//! Pure-Zig `LigandPro/Matcha` v2 neural docking model and 3-stage Riemannian Flow Matching ODE engine.
//!
//! Architecture (matches `LigandPro/Matcha` safetensors checkpoints exactly):
//!   - `feature_dim = 320`, `num_heads = 8`, `head_dim = 40`
//!   - `llm_emb_dim = 480` (ESM2-t12-35M residue embeddings)
//!   - `num_ligand_blocks = 2`, `num_transformer_blocks = 12`
//!   - `num_kernel_pos_encoder = 128`
//!   - Stage 1 & 3: `use_qk_bias = true`; Stage 2: `use_qk_bias = false`
//!   - Torsion decoder: 2-layer ESM2 Encoder with RoPE (`layer_norm_eps = 1e-5`)
//!   - Supports GPU-resident single-command-buffer Apple Metal execution and SIMD CPU execution.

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

    fn upload(self: *const Linear, mtl: *const metal_mod.MetalContext) ?metal_mod.GpuLinear {
        return mtl.uploadLinear(self.weight, self.bias, self.in_dim, self.out_dim);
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

// --- GPU-resident weight & scratch structures ---

const GpuDiTBlock = struct {
    q_proj: metal_mod.GpuLinear,
    k_proj: metal_mod.GpuLinear,
    v_proj: metal_mod.GpuLinear,
    out_proj: metal_mod.GpuLinear,
    mlp0: metal_mod.GpuLinear,
    mlp2: metal_mod.GpuLinear,
    adaln: metal_mod.GpuLinear,

    fn deinit(self: *GpuDiTBlock) void {
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.out_proj.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
        self.adaln.deinit();
    }
};

const GpuDistanceBias = struct {
    means: metal_mod.GpuBuf,
    stds: metal_mod.GpuBuf,
    mul: metal_mod.GpuBuf,
    bias: metal_mod.GpuBuf,
    out1: metal_mod.GpuLinear,
    out2: metal_mod.GpuLinear,
    vec1: metal_mod.GpuLinear,
    vec2: metal_mod.GpuLinear,

    fn deinit(self: *GpuDistanceBias) void {
        self.means.deinit();
        self.stds.deinit();
        self.mul.deinit();
        self.bias.deinit();
        self.out1.deinit();
        self.out2.deinit();
        self.vec1.deinit();
        self.vec2.deinit();
    }
};

const GpuTorLayer = struct {
    attn_ln_w: metal_mod.GpuBuf,
    attn_ln_b: metal_mod.GpuBuf,
    q: metal_mod.GpuLinear,
    k: metal_mod.GpuLinear,
    v: metal_mod.GpuLinear,
    out_dense: metal_mod.GpuLinear,
    inv_freq: metal_mod.GpuBuf,
    ffn_ln_w: metal_mod.GpuBuf,
    ffn_ln_b: metal_mod.GpuBuf,
    inter_dense: metal_mod.GpuLinear,
    ffn_dense: metal_mod.GpuLinear,

    fn deinit(self: *GpuTorLayer) void {
        self.attn_ln_w.deinit();
        self.attn_ln_b.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.out_dense.deinit();
        self.inv_freq.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.inter_dense.deinit();
        self.ffn_dense.deinit();
    }
};

const GpuWeights = struct {
    t_mlp0: metal_mod.GpuLinear,
    t_mlp2: metal_mod.GpuLinear,
    prot_fc1: metal_mod.GpuLinear,
    prot_fc2: metal_mod.GpuLinear,
    coord_mlp0: metal_mod.GpuLinear,
    coord_mlp2: metal_mod.GpuLinear,
    lig_dist: GpuDistanceBias,
    cplx_dist: GpuDistanceBias,
    lig_blocks: [N_LIG_BLOCKS]GpuDiTBlock,
    self_blocks: [N_SELF_BLOCKS]GpuDiTBlock,
    tr_fc1: metal_mod.GpuLinear,
    tr_fc2: metal_mod.GpuLinear,
    rot_fc1: metal_mod.GpuLinear,
    rot_fc2: metal_mod.GpuLinear,
    tor_vec0: metal_mod.GpuLinear,
    tor_vec2: metal_mod.GpuLinear,
    tor_layers: [N_TOR_LAYERS]GpuTorLayer,
    tor_ln_after_w: metal_mod.GpuBuf,
    tor_ln_after_b: metal_mod.GpuBuf,
    tor_fc1: metal_mod.GpuLinear,
    tor_fc2: metal_mod.GpuLinear,

    fn uploadDist(mtl: *const metal_mod.MetalContext, db: *const DistanceBias) ?GpuDistanceBias {
        return .{
            .means = mtl.uploadF32(db.means) orelse return null,
            .stds = mtl.uploadF32(db.stds) orelse return null,
            .mul = mtl.uploadF32(db.mul) orelse return null,
            .bias = mtl.uploadF32(db.bias) orelse return null,
            .out1 = db.out1.upload(mtl) orelse return null,
            .out2 = db.out2.upload(mtl) orelse return null,
            .vec1 = db.vec1.upload(mtl) orelse return null,
            .vec2 = db.vec2.upload(mtl) orelse return null,
        };
    }

    fn uploadDiT(mtl: *const metal_mod.MetalContext, b: *const DiTBlock) ?GpuDiTBlock {
        return .{
            .q_proj = b.q_proj.upload(mtl) orelse return null,
            .k_proj = b.k_proj.upload(mtl) orelse return null,
            .v_proj = b.v_proj.upload(mtl) orelse return null,
            .out_proj = b.out_proj.upload(mtl) orelse return null,
            .mlp0 = b.mlp0.upload(mtl) orelse return null,
            .mlp2 = b.mlp2.upload(mtl) orelse return null,
            .adaln = b.adaln.upload(mtl) orelse return null,
        };
    }

    fn uploadTor(mtl: *const metal_mod.MetalContext, l: *const TorLayer) ?GpuTorLayer {
        return .{
            .attn_ln_w = mtl.uploadF32(l.attn_ln.weight) orelse return null,
            .attn_ln_b = mtl.uploadF32(l.attn_ln.bias) orelse return null,
            .q = l.q.upload(mtl) orelse return null,
            .k = l.k.upload(mtl) orelse return null,
            .v = l.v.upload(mtl) orelse return null,
            .out_dense = l.out_dense.upload(mtl) orelse return null,
            .inv_freq = mtl.uploadF32(l.inv_freq) orelse return null,
            .ffn_ln_w = mtl.uploadF32(l.ffn_ln.weight) orelse return null,
            .ffn_ln_b = mtl.uploadF32(l.ffn_ln.bias) orelse return null,
            .inter_dense = l.inter_dense.upload(mtl) orelse return null,
            .ffn_dense = l.ffn_dense.upload(mtl) orelse return null,
        };
    }

    fn upload(mtl: *const metal_mod.MetalContext, m: *const MatchaModel) ?GpuWeights {
        const pool = metal_mod.MetalContext.withPoolPush();
        defer metal_mod.MetalContext.withPoolPop(pool);

        var gw: GpuWeights = undefined;
        gw.t_mlp0 = m.t_mlp0.upload(mtl) orelse return null;
        gw.t_mlp2 = m.t_mlp2.upload(mtl) orelse return null;
        gw.prot_fc1 = m.prot_fc1.upload(mtl) orelse return null;
        gw.prot_fc2 = m.prot_fc2.upload(mtl) orelse return null;
        gw.coord_mlp0 = m.coord_mlp0.upload(mtl) orelse return null;
        gw.coord_mlp2 = m.coord_mlp2.upload(mtl) orelse return null;
        gw.lig_dist = uploadDist(mtl, &m.lig_dist) orelse return null;
        gw.cplx_dist = uploadDist(mtl, &m.cplx_dist) orelse return null;
        for (0..N_LIG_BLOCKS) |i| {
            gw.lig_blocks[i] = uploadDiT(mtl, &m.lig_blocks[i]) orelse return null;
        }
        for (0..N_SELF_BLOCKS) |i| {
            gw.self_blocks[i] = uploadDiT(mtl, &m.self_blocks[i]) orelse return null;
        }
        gw.tr_fc1 = m.tr_fc1.upload(mtl) orelse return null;
        gw.tr_fc2 = m.tr_fc2.upload(mtl) orelse return null;
        gw.rot_fc1 = m.rot_fc1.upload(mtl) orelse return null;
        gw.rot_fc2 = m.rot_fc2.upload(mtl) orelse return null;
        gw.tor_vec0 = m.tor_vec0.upload(mtl) orelse return null;
        gw.tor_vec2 = m.tor_vec2.upload(mtl) orelse return null;
        for (0..N_TOR_LAYERS) |i| {
            gw.tor_layers[i] = uploadTor(mtl, &m.tor_layers[i]) orelse return null;
        }
        gw.tor_ln_after_w = mtl.uploadF32(m.tor_ln_after.weight) orelse return null;
        gw.tor_ln_after_b = mtl.uploadF32(m.tor_ln_after.bias) orelse return null;
        gw.tor_fc1 = m.tor_fc1.upload(mtl) orelse return null;
        gw.tor_fc2 = m.tor_fc2.upload(mtl) orelse return null;
        return gw;
    }

    fn deinit(self: *GpuWeights) void {
        self.t_mlp0.deinit();
        self.t_mlp2.deinit();
        self.prot_fc1.deinit();
        self.prot_fc2.deinit();
        self.coord_mlp0.deinit();
        self.coord_mlp2.deinit();
        self.lig_dist.deinit();
        self.cplx_dist.deinit();
        for (&self.lig_blocks) |*b| b.deinit();
        for (&self.self_blocks) |*b| b.deinit();
        self.tr_fc1.deinit();
        self.tr_fc2.deinit();
        self.rot_fc1.deinit();
        self.rot_fc2.deinit();
        self.tor_vec0.deinit();
        self.tor_vec2.deinit();
        for (&self.tor_layers) |*l| l.deinit();
        self.tor_ln_after_w.deinit();
        self.tor_ln_after_b.deinit();
        self.tor_fc1.deinit();
        self.tor_fc2.deinit();
    }
};

const GpuScratch = struct {
    cap_lig: usize = 0,
    cap_prot: usize = 0,
    cap_rot: usize = 0,

    // Inputs
    lig_seq_init: metal_mod.GpuBuf = undefined, // [n_lig_cls, D]
    lig_pos_cls: metal_mod.GpuBuf = undefined, // [n_lig_cls, 3]
    prot_esm: metal_mod.GpuBuf = undefined, // [n_prot, LLM_D]
    prot_ca: metal_mod.GpuBuf = undefined, // [n_prot, 3]
    pos_all: metal_mod.GpuBuf = undefined, // [n_total, 3]
    lig_node_types: metal_mod.GpuBuf = undefined, // [n_lig_cls] u32
    cplx_node_types: metal_mod.GpuBuf = undefined, // [n_total] u32
    mask_rot_f32: metal_mod.GpuBuf = undefined, // [nb, n_lig] f32
    rot_vecs: metal_mod.GpuBuf = undefined, // [nb, 3] f32

    // Activations
    t_freq: metal_mod.GpuBuf = undefined, // [FREQ_D]
    t_h: metal_mod.GpuBuf = undefined, // [D]
    time_emb: metal_mod.GpuBuf = undefined, // [D]
    mod_all: metal_mod.GpuBuf = undefined, // [6 * D]
    lig_seq: metal_mod.GpuBuf = undefined, // [n_lig_cls, D]
    prot_h: metal_mod.GpuBuf = undefined, // [n_prot, LLM_D]
    prot_seq: metal_mod.GpuBuf = undefined, // [n_prot, D]
    seq: metal_mod.GpuBuf = undefined, // [n_total, D]
    tmp: metal_mod.GpuBuf = undefined, // [n_total, D]
    q: metal_mod.GpuBuf = undefined, // [n_total, D]
    k: metal_mod.GpuBuf = undefined, // [n_total, D]
    v: metal_mod.GpuBuf = undefined, // [n_total, D]
    attn_out: metal_mod.GpuBuf = undefined, // [n_total, D]
    h_mlp: metal_mod.GpuBuf = undefined, // [n_total, MLP_D]
    coord_h: metal_mod.GpuBuf = undefined, // [n_total, D]
    coord_o: metal_mod.GpuBuf = undefined, // [n_total, D]

    // Distance bias scratch
    lig_pair: metal_mod.GpuBuf = undefined, // [H, n_lig_cls, n_lig_cls]
    cplx_pair: metal_mod.GpuBuf = undefined, // [H, n_total, n_total]
    dist_g_in: metal_mod.GpuBuf = undefined, // [n_pairs_max, K_GAUSS]
    dist_dlm_in: metal_mod.GpuBuf = undefined, // [n_pairs_max, 3]
    dist_dlm_neg: metal_mod.GpuBuf = undefined, // [n_pl_max, 3]
    dist_gh: metal_mod.GpuBuf = undefined, // [n_pairs_max, K_GAUSS]
    dist_edge_h: metal_mod.GpuBuf = undefined, // [n_pairs_max, H]
    dist_vh: metal_mod.GpuBuf = undefined, // [n_pairs_max, 128]
    dist_vec_h: metal_mod.GpuBuf = undefined, // [n_pairs_max, H]
    dist_vhn: metal_mod.GpuBuf = undefined, // [n_pl_max, 128]
    dist_vec_neg_h: metal_mod.GpuBuf = undefined, // [n_pl_max, H]

    // Heads + torsion scratch
    head_h_tr: metal_mod.GpuBuf = undefined, // [D]
    head_h_rot: metal_mod.GpuBuf = undefined, // [D]
    v_tr: metal_mod.GpuBuf = undefined, // [3]
    v_rot: metal_mod.GpuBuf = undefined, // [3]
    tor_h: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_in: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_tmp: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_q: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_k: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_v: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_attn: metal_mod.GpuBuf = undefined, // [nb, D]
    tor_ffn: metal_mod.GpuBuf = undefined, // [nb, MLP_D]
    tor_head_h: metal_mod.GpuBuf = undefined, // [nb, D]
    v_tor: metal_mod.GpuBuf = undefined, // [nb]

    allocated: bool = false,

    fn deinit(self: *GpuScratch) void {
        if (!self.allocated) return;
        self.lig_seq_init.deinit();
        self.lig_pos_cls.deinit();
        self.prot_esm.deinit();
        self.prot_ca.deinit();
        self.pos_all.deinit();
        self.lig_node_types.deinit();
        self.cplx_node_types.deinit();
        self.mask_rot_f32.deinit();
        self.rot_vecs.deinit();
        self.t_freq.deinit();
        self.t_h.deinit();
        self.time_emb.deinit();
        self.mod_all.deinit();
        self.lig_seq.deinit();
        self.prot_h.deinit();
        self.prot_seq.deinit();
        self.seq.deinit();
        self.tmp.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.attn_out.deinit();
        self.h_mlp.deinit();
        self.coord_h.deinit();
        self.coord_o.deinit();
        self.lig_pair.deinit();
        self.cplx_pair.deinit();
        self.dist_g_in.deinit();
        self.dist_dlm_in.deinit();
        self.dist_dlm_neg.deinit();
        self.dist_gh.deinit();
        self.dist_edge_h.deinit();
        self.dist_vh.deinit();
        self.dist_vec_h.deinit();
        self.dist_vhn.deinit();
        self.dist_vec_neg_h.deinit();
        self.head_h_tr.deinit();
        self.head_h_rot.deinit();
        self.v_tr.deinit();
        self.v_rot.deinit();
        self.tor_h.deinit();
        self.tor_in.deinit();
        self.tor_tmp.deinit();
        self.tor_q.deinit();
        self.tor_k.deinit();
        self.tor_v.deinit();
        self.tor_attn.deinit();
        self.tor_ffn.deinit();
        self.tor_head_h.deinit();
        self.v_tor.deinit();
        self.allocated = false;
    }

    fn ensure(self: *GpuScratch, mtl: *const metal_mod.MetalContext, n_lig: usize, n_prot: usize, nb: usize) bool {
        const req_lig = @max(n_lig, 1);
        const req_prot = @max(n_prot, 1);
        const req_rot = @max(nb, 1);
        if (self.allocated and req_lig <= self.cap_lig and req_prot <= self.cap_prot and req_rot <= self.cap_rot) {
            return true;
        }
        self.deinit();
        const cl = @max(req_lig, self.cap_lig);
        const cp = @max(req_prot, self.cap_prot);
        const cr = @max(req_rot, self.cap_rot);
        const clc = cl + 2;
        const ct = clc + cp;
        const n_pl = cp * clc;
        const n_pairs = clc * clc + n_pl;

        self.lig_seq_init = mtl.allocBuf(clc * D * 4) orelse return false;
        self.lig_pos_cls = mtl.allocBuf(clc * 3 * 4) orelse return false;
        self.prot_esm = mtl.allocBuf(cp * LLM_D * 4) orelse return false;
        self.prot_ca = mtl.allocBuf(cp * 3 * 4) orelse return false;
        self.pos_all = mtl.allocBuf(ct * 3 * 4) orelse return false;
        self.lig_node_types = mtl.allocBuf(clc * 4) orelse return false;
        self.cplx_node_types = mtl.allocBuf(ct * 4) orelse return false;
        self.mask_rot_f32 = mtl.allocBuf(cr * cl * 4) orelse return false;
        self.rot_vecs = mtl.allocBuf(cr * 3 * 4) orelse return false;
        self.t_freq = mtl.allocBuf(FREQ_D * 4) orelse return false;
        self.t_h = mtl.allocBuf(D * 4) orelse return false;
        self.time_emb = mtl.allocBuf(D * 4) orelse return false;
        self.mod_all = mtl.allocBuf(6 * D * 4) orelse return false;
        self.lig_seq = mtl.allocBuf(clc * D * 4) orelse return false;
        self.prot_h = mtl.allocBuf(cp * LLM_D * 4) orelse return false;
        self.prot_seq = mtl.allocBuf(cp * D * 4) orelse return false;
        self.seq = mtl.allocBuf(ct * D * 4) orelse return false;
        self.tmp = mtl.allocBuf(ct * D * 4) orelse return false;
        self.q = mtl.allocBuf(ct * D * 4) orelse return false;
        self.k = mtl.allocBuf(ct * D * 4) orelse return false;
        self.v = mtl.allocBuf(ct * D * 4) orelse return false;
        self.attn_out = mtl.allocBuf(ct * D * 4) orelse return false;
        self.h_mlp = mtl.allocBuf(ct * MLP_D * 4) orelse return false;
        self.coord_h = mtl.allocBuf(ct * D * 4) orelse return false;
        self.coord_o = mtl.allocBuf(ct * D * 4) orelse return false;
        self.lig_pair = mtl.allocBuf(H * clc * clc * 4) orelse return false;
        self.cplx_pair = mtl.allocBuf(H * ct * ct * 4) orelse return false;
        self.dist_g_in = mtl.allocBuf(n_pairs * K_GAUSS * 4) orelse return false;
        self.dist_dlm_in = mtl.allocBuf(n_pairs * 3 * 4) orelse return false;
        self.dist_dlm_neg = mtl.allocBuf(n_pl * 3 * 4) orelse return false;
        self.dist_gh = mtl.allocBuf(n_pairs * K_GAUSS * 4) orelse return false;
        self.dist_edge_h = mtl.allocBuf(n_pairs * H * 4) orelse return false;
        self.dist_vh = mtl.allocBuf(n_pairs * 128 * 4) orelse return false;
        self.dist_vec_h = mtl.allocBuf(n_pairs * H * 4) orelse return false;
        self.dist_vhn = mtl.allocBuf(n_pl * 128 * 4) orelse return false;
        self.dist_vec_neg_h = mtl.allocBuf(n_pl * H * 4) orelse return false;
        self.head_h_tr = mtl.allocBuf(D * 4) orelse return false;
        self.head_h_rot = mtl.allocBuf(D * 4) orelse return false;
        self.v_tr = mtl.allocBuf(3 * 4) orelse return false;
        self.v_rot = mtl.allocBuf(3 * 4) orelse return false;
        self.tor_h = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_in = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_tmp = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_q = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_k = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_v = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_attn = mtl.allocBuf(cr * D * 4) orelse return false;
        self.tor_ffn = mtl.allocBuf(cr * MLP_D * 4) orelse return false;
        self.tor_head_h = mtl.allocBuf(cr * D * 4) orelse return false;
        self.v_tor = mtl.allocBuf(cr * 4) orelse return false;

        self.cap_lig = cl;
        self.cap_prot = cp;
        self.cap_rot = cr;
        self.allocated = true;
        return true;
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
    gpu_weights: ?GpuWeights = null,
    gpu_scratch: GpuScratch = .{},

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
        m.gpu_weights = null;
        m.gpu_scratch = .{};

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

        if (metal) |mtl| {
            m.gpu_weights = GpuWeights.upload(mtl, &m);
        }
        return m;
    }

    pub fn deinit(self: *MatchaModel) void {
        self.gpu_scratch.deinit();
        if (self.gpu_weights) |*gw| gw.deinit();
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

    // --- Activations & Norms (CPU) ---
    inline fn silu(x: f32) f32 {
        return x / (1.0 + @exp(-x));
    }
    extern "c" fn erf(x: f64) f64;
    inline fn geluExact(x: f32) f32 {
        const inv_sqrt2: f64 = 0.70710678118654752440;
        const xf: f64 = x;
        return @floatCast(0.5 * xf * (1.0 + erf(xf * inv_sqrt2)));
    }
    inline fn geluTanh(x: f32) f32 {
        const s: f32 = 0.7978845608028654;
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

    // --- Single-command-buffer GPU forwardStep ---

    /// Prepare static per-complex inputs (ligand atom embeddings, node types, protein CA/ESM, torsion mask)
    /// into unified-memory GPU scratch buffers. Called once per Euler stage or per standalone forwardStep.
    pub fn prepareGpuStatic(
        self: *MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        prot_ca_pos: []const Vec3f,
        prot_aa_tokens: []const u8,
        prot_esm_emb: []const f32,
    ) bool {
        const mtl = self.metal orelse return false;
        if (self.gpu_weights == null) return false;
        const n_lig = lig_feat.n_atoms;
        const n_prot = prot_ca_pos.len;
        const n_lig_cls = n_lig + 2;
        const nb = lig_feat.nRotBonds();
        if (!self.gpu_scratch.ensure(mtl, n_lig, n_prot, nb)) return false;

        const sc = &self.gpu_scratch;

        // 1. Ligand atom embeddings + 2 CLS tokens
        const lsi = sc.lig_seq_init.sliceF32();
        @memcpy(lsi[0..D], self.cls_token_tr);
        @memcpy(lsi[D .. 2 * D], self.cls_token_rot);
        for (0..n_lig) |i| {
            const dst = lsi[(2 + i) * D .. (3 + i) * D];
            @memset(dst, 0.0);
            const row_x = lig_feat.x[i * 16 .. (i + 1) * 16];
            for (0..16) |fi| {
                const idx = row_x[fi];
                const emb = self.atom_embs[fi][idx * D .. (idx + 1) * D];
                for (0..D) |c| dst[c] += emb[c];
            }
        }

        // 2. Node types for ligand-only and complex DistanceBias
        const lnt = sc.lig_node_types.sliceU32();
        lnt[0] = @intCast(LIG_NUM_TYPES - 2);
        lnt[1] = @intCast(LIG_NUM_TYPES - 1);
        for (0..n_lig) |i| lnt[2 + i] = lig_feat.x[i * 16];

        const cnt = sc.cplx_node_types.sliceU32();
        cnt[0] = @intCast(COMPLEX_NUM_TYPES - 2);
        cnt[1] = @intCast(COMPLEX_NUM_TYPES - 1);
        for (0..n_lig) |i| cnt[2 + i] = lig_feat.x[i * 16];
        for (prot_aa_tokens, 0..) |aa, i| cnt[n_lig_cls + i] = @as(u32, aa) + @as(u32, N_LIG_ATOM_TYPES);

        // 3. Protein ESM embeddings + CA coordinates
        @memcpy(sc.prot_esm.sliceF32()[0 .. n_prot * LLM_D], prot_esm_emb[0 .. n_prot * LLM_D]);
        const pca = sc.prot_ca.sliceF32();
        for (prot_ca_pos, 0..) |p, i| {
            pca[i * 3 + 0] = p[0];
            pca[i * 3 + 1] = p[1];
            pca[i * 3 + 2] = p[2];
        }
        // Also populate static protein portion of pos_all
        @memcpy(sc.pos_all.sliceF32()[n_lig_cls * 3 .. (n_lig_cls + n_prot) * 3], pca[0 .. n_prot * 3]);

        // 4. Torsion mask as f32
        if (nb > 0) {
            const mr = sc.mask_rot_f32.sliceF32();
            for (0..nb * n_lig) |k| mr[k] = if (lig_feat.mask_rotate[k]) 1.0 else 0.0;
            sc.mask_rot_f32.syncToDevice(mtl, nb * n_lig * 4);
        }
        sc.lig_node_types.syncToDevice(mtl, n_lig_cls * 4);
        sc.cplx_node_types.syncToDevice(mtl, (n_lig_cls + n_prot) * 4);
        sc.prot_esm.syncToDevice(mtl, n_prot * LLM_D * 4);
        sc.prot_ca.syncToDevice(mtl, n_prot * 3 * 4);
        sc.pos_all.syncToDevice(mtl, (n_lig_cls + n_prot) * 3 * 4);
        return true;
    }

    fn encodeGpuDiTBlock(
        mtl: *const metal_mod.MetalContext,
        enc: metal_mod.Encoder,
        blk: *const GpuDiTBlock,
        sc: *const GpuScratch,
        seq_buf: metal_mod.GpuBuf,
        pair_buf: metal_mod.GpuBuf,
        l_u32: u32,
        update_bias: bool,
    ) void {
        const d_u32: u32 = D;
        const h_u32: u32 = H;
        const hd_u32: u32 = HD;

        // adaLN modulation: SiLU(time_emb) -> Linear(D -> 6D)
        // We store SiLU(time_emb) into t_h (or fuse into gemm_nt_small? No, act is on output! Compute via t_mlp2 act=1 -> time_emb already SiLU'd? Wait: time_emb is used directly as input to adaln with SiLU!)
        // Wait: in Matcha, time_emb is reused across all 14 blocks with silu(time_emb). We compute silu(time_emb) ONCE in forwardStepGpu into sc.t_h!
        mtl.encGemm(enc, sc.t_h, blk.adaln, sc.mod_all, 1, 0);

        // modulate(norm1(x))
        mtl.encLnNoAffineMod(enc, seq_buf, sc.mod_all, sc.tmp, l_u32, d_u32, 0, D, 1e-6);

        // Q, K, V
        mtl.encGemm(enc, sc.tmp, blk.q_proj, sc.q, l_u32, 0);
        mtl.encGemm(enc, sc.tmp, blk.k_proj, sc.k, l_u32, 0);
        mtl.encGemm(enc, sc.tmp, blk.v_proj, sc.v, l_u32, 0);

        // Fused single-pass online-softmax biased MHA
        mtl.encAttn(enc, sc.q, sc.k, sc.v, pair_buf, sc.attn_out, l_u32, h_u32, hd_u32, update_bias);

        // out_proj + gate_msa residual
        mtl.encGemm(enc, sc.attn_out, blk.out_proj, sc.tmp, l_u32, 0);
        mtl.encGateAdd(enc, seq_buf, sc.tmp, sc.mod_all, l_u32, d_u32, 2 * D);

        // modulate(norm2(x)) -> MLP (GELU tanh) -> gate_mlp residual
        mtl.encLnNoAffineMod(enc, seq_buf, sc.mod_all, sc.tmp, l_u32, d_u32, 3 * D, 4 * D, 1e-6);
        mtl.encGemm(enc, sc.tmp, blk.mlp0, sc.h_mlp, l_u32, 3); // act=3: gelu_tanh
        mtl.encGemm(enc, sc.h_mlp, blk.mlp2, sc.tmp, l_u32, 0);
        mtl.encGateAdd(enc, seq_buf, sc.tmp, sc.mod_all, l_u32, d_u32, 5 * D);
    }

    fn encodeGpuDistBias(
        mtl: *const metal_mod.MetalContext,
        enc: metal_mod.Encoder,
        db: *const GpuDistanceBias,
        sc: *const GpuScratch,
        pos_buf: metal_mod.GpuBuf,
        node_types_buf: metal_mod.GpuBuf,
        out_pair: metal_mod.GpuBuf,
        l_lig: u32,
        l_prot: u32,
        has_prot: bool,
    ) void {
        const n_tot: u32 = l_lig + (if (has_prot) l_prot else 0);
        const num_types: u32 = if (has_prot) COMPLEX_NUM_TYPES else LIG_NUM_TYPES;
        const n_pairs: u32 = l_lig * l_lig + (if (has_prot) l_prot * l_lig else 0);
        const n_pl: u32 = if (has_prot) l_prot * l_lig else 0;

        mtl.encZero(enc, out_pair, @as(u32, H) * n_tot * n_tot);
        mtl.encDistFeatures(enc, pos_buf, node_types_buf, db.means, db.stds, db.mul, db.bias, sc.dist_g_in, sc.dist_dlm_in, sc.dist_dlm_neg, l_lig, l_prot, num_types, has_prot);

        // out_proj(g_in) -> [n_pairs, H] (GELU exact)
        mtl.encGemm(enc, sc.dist_g_in, db.out1, sc.dist_gh, n_pairs, 2);
        mtl.encGemm(enc, sc.dist_gh, db.out2, sc.dist_edge_h, n_pairs, 0);

        // vector_proj(dlm_in) -> [n_pairs, H] (GELU exact)
        mtl.encGemm(enc, sc.dist_dlm_in, db.vec1, sc.dist_vh, n_pairs, 2);
        mtl.encGemm(enc, sc.dist_vh, db.vec2, sc.dist_vec_h, n_pairs, 0);

        if (has_prot and n_pl > 0) {
            mtl.encGemm(enc, sc.dist_dlm_neg, db.vec1, sc.dist_vhn, n_pl, 2);
            mtl.encGemm(enc, sc.dist_vhn, db.vec2, sc.dist_vec_neg_h, n_pl, 0);
        }

        mtl.encDistScatter(enc, sc.dist_edge_h, sc.dist_vec_h, sc.dist_vec_neg_h, out_pair, l_lig, l_prot, num_types, has_prot);
    }

    /// Execute one full Matcha `forwardStep` in a SINGLE Metal command buffer submission.
    /// Assumes `prepareGpuStatic` has already been called for this complex.
    pub fn forwardStepGpuPrepared(
        self: *MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        lig_pos: []const Vec3f,
        n_prot: usize,
        t: f32,
    ) !ForwardOutput {
        const mtl = self.metal orelse return error.NoMetal;
        const gw = &(self.gpu_weights orelse return error.NoMetal);
        const sc = &self.gpu_scratch;
        const n_lig = lig_feat.n_atoms;
        const n_lig_cls = n_lig + 2;
        const n_total = n_lig_cls + n_prot;
        const nb = lig_feat.nRotBonds();

        const pool = metal_mod.MetalContext.withPoolPush();
        defer metal_mod.MetalContext.withPoolPop(pool);

        // Write dynamic per-step host inputs (tiny: ~400 bytes for 32-atom ligand!)
        var lig_center: Vec3f = .{ 0, 0, 0 };
        for (lig_pos) |p| {
            lig_center[0] += p[0];
            lig_center[1] += p[1];
            lig_center[2] += p[2];
        }
        const inv_nl = 1.0 / @as(f32, @floatFromInt(n_lig));
        lig_center = .{ lig_center[0] * inv_nl, lig_center[1] * inv_nl, lig_center[2] * inv_nl };

        const lp = sc.lig_pos_cls.sliceF32();
        lp[0] = lig_center[0];
        lp[1] = lig_center[1];
        lp[2] = lig_center[2];
        lp[3] = lig_center[0];
        lp[4] = lig_center[1];
        lp[5] = lig_center[2];
        for (lig_pos, 0..) |p, i| {
            lp[(2 + i) * 3 + 0] = p[0];
            lp[(2 + i) * 3 + 1] = p[1];
            lp[(2 + i) * 3 + 2] = p[2];
        }
        @memcpy(sc.pos_all.sliceF32()[0 .. n_lig_cls * 3], lp[0 .. n_lig_cls * 3]);

        // Copy initial ligand embeddings (10 KB) into working buffer `lig_seq`
        @memcpy(sc.lig_seq.sliceF32()[0 .. n_lig_cls * D], sc.lig_seq_init.sliceF32()[0 .. n_lig_cls * D]);

        // Torsion bond vectors
        if (nb > 0) {
            const rv = sc.rot_vecs.sliceF32();
            for (lig_feat.rot_bonds, 0..) |rb, bi| {
                const pu = lig_pos[rb[0]];
                const pv = lig_pos[rb[1]];
                rv[bi * 3 + 0] = pu[0] - pv[0];
                rv[bi * 3 + 1] = pu[1] - pv[1];
                rv[bi * 3 + 2] = pu[2] - pv[2];
            }
            sc.rot_vecs.syncToDevice(mtl, nb * 3 * 4);
        }
        sc.lig_pos_cls.syncToDevice(mtl, n_lig_cls * 3 * 4);
        sc.pos_all.syncToDevice(mtl, n_lig_cls * 3 * 4);
        sc.lig_seq.syncToDevice(mtl, n_lig_cls * D * 4);

        // Encode entire forwardStep into a SINGLE MTLCommandBuffer / MTLComputeCommandEncoder
        const enc = mtl.beginEncoder() orelse return error.MetalEncodeFailed;
        const n_lc_u: u32 = @intCast(n_lig_cls);
        const n_p_u: u32 = @intCast(n_prot);
        const n_t_u: u32 = @intCast(n_total);
        const d_u: u32 = D;

        // 1. Time embedding: freq(t) -> mlp0(SiLU -> time_emb) -> mlp2(SiLU -> t_h for adaLN)
        mtl.encTimestepFreq(enc, sc.t_freq, t);
        mtl.encGemm(enc, sc.t_freq, gw.t_mlp0, sc.time_emb, 1, 1); // SiLU
        mtl.encGemm(enc, sc.time_emb, gw.t_mlp2, sc.t_h, 1, 1); // SiLU directly into t_h

        // 2. Ligand distance bias + 2 ligand DiT blocks + coord_pos_encoding
        encodeGpuDistBias(mtl, enc, &gw.lig_dist, sc, sc.lig_pos_cls, sc.lig_node_types, sc.lig_pair, n_lc_u, 0, false);
        for (&gw.lig_blocks) |*blk| {
            encodeGpuDiTBlock(mtl, enc, blk, sc, sc.lig_seq, sc.lig_pair, n_lc_u, self.use_qk_bias);
        }
        mtl.encGemm(enc, sc.lig_pos_cls, gw.coord_mlp0, sc.coord_h, n_lc_u, 1);
        mtl.encGemm(enc, sc.coord_h, gw.coord_mlp2, sc.coord_o, n_lc_u, 0);
        mtl.encAdd(enc, sc.lig_seq, sc.coord_o, n_lc_u * d_u);

        // 3. Protein embedder (480 -> 480 GELU_exact -> 320) + coord_pos_encoding
        mtl.encGemm(enc, sc.prot_esm, gw.prot_fc1, sc.prot_h, n_p_u, 2);
        mtl.encGemm(enc, sc.prot_h, gw.prot_fc2, sc.prot_seq, n_p_u, 0);
        mtl.encGemm(enc, sc.prot_ca, gw.coord_mlp0, sc.coord_h, n_p_u, 1);
        mtl.encGemm(enc, sc.coord_h, gw.coord_mlp2, sc.coord_o, n_p_u, 0);
        mtl.encAdd(enc, sc.prot_seq, sc.coord_o, n_p_u * d_u);

        // 4. Concat ligand + protein sequence
        mtl.encConcatSeq(enc, sc.lig_seq, sc.prot_seq, sc.seq, n_lc_u, n_p_u, d_u);

        // 5. Complex distance bias + 12 complex DiT blocks
        encodeGpuDistBias(mtl, enc, &gw.cplx_dist, sc, sc.pos_all, sc.cplx_node_types, sc.cplx_pair, n_lc_u, n_p_u, true);
        for (&gw.self_blocks) |*blk| {
            encodeGpuDiTBlock(mtl, enc, blk, sc, sc.seq, sc.cplx_pair, n_t_u, self.use_qk_bias);
        }

        // 6. Translation & rotation heads (timm.Mlp: exact GELU)
        mtl.encGemmOff(enc, sc.seq, 0, gw.tr_fc1, sc.head_h_tr, 0, 1, 2);
        mtl.encGemmOff(enc, sc.head_h_tr, 0, gw.tr_fc2, sc.v_tr, 0, 1, 0);
        mtl.encGemmOff(enc, sc.seq, D * 4, gw.rot_fc1, sc.head_h_rot, 0, 1, 2);
        mtl.encGemmOff(enc, sc.head_h_rot, 0, gw.rot_fc2, sc.v_rot, 0, 1, 0);

        // 7. Torsion decoder
        if (nb > 0) {
            const nb_u: u32 = @intCast(nb);
            mtl.encGemm(enc, sc.rot_vecs, gw.tor_vec0, sc.tor_h, nb_u, 1); // SiLU
            mtl.encGemm(enc, sc.tor_h, gw.tor_vec2, sc.tor_in, nb_u, 0);
            mtl.encTorPoolAdd(enc, sc.tor_in, sc.seq, sc.mask_rot_f32, nb_u, @intCast(n_lig), d_u);

            for (&gw.tor_layers) |*lay| {
                mtl.encLnAffine(enc, sc.tor_in, lay.attn_ln_w, lay.attn_ln_b, sc.tor_tmp, nb_u, d_u, 1e-5);
                mtl.encGemm(enc, sc.tor_tmp, lay.q, sc.tor_q, nb_u, 0);
                mtl.encGemm(enc, sc.tor_tmp, lay.k, sc.tor_k, nb_u, 0);
                mtl.encGemm(enc, sc.tor_tmp, lay.v, sc.tor_v, nb_u, 0);
                mtl.encRope1D(enc, sc.tor_q, lay.inv_freq, nb_u, H, HD);
                mtl.encRope1D(enc, sc.tor_k, lay.inv_freq, nb_u, H, HD);
                mtl.encAttn(enc, sc.tor_q, sc.tor_k, sc.tor_v, null, sc.tor_attn, nb_u, H, HD, false);
                mtl.encGemm(enc, sc.tor_attn, lay.out_dense, sc.tor_tmp, nb_u, 0);
                mtl.encAdd(enc, sc.tor_in, sc.tor_tmp, nb_u * d_u);

                mtl.encLnAffine(enc, sc.tor_in, lay.ffn_ln_w, lay.ffn_ln_b, sc.tor_tmp, nb_u, d_u, 1e-5);
                mtl.encGemm(enc, sc.tor_tmp, lay.inter_dense, sc.tor_ffn, nb_u, 2); // exact GELU
                mtl.encGemm(enc, sc.tor_ffn, lay.ffn_dense, sc.tor_tmp, nb_u, 0);
                mtl.encAdd(enc, sc.tor_in, sc.tor_tmp, nb_u * d_u);
            }

            mtl.encLnAffine(enc, sc.tor_in, gw.tor_ln_after_w, gw.tor_ln_after_b, sc.tor_tmp, nb_u, d_u, 1e-5);
            mtl.encGemm(enc, sc.tor_tmp, gw.tor_fc1, sc.tor_head_h, nb_u, 2); // exact GELU
            mtl.encGemm(enc, sc.tor_head_h, gw.tor_fc2, sc.v_tor, nb_u, 0);
        }

        enc.endAndWait();

        sc.v_tr.syncToHost(mtl, 3 * 4);
        sc.v_rot.syncToHost(mtl, 3 * 4);
        if (nb > 0) sc.v_tor.syncToHost(mtl, nb * 4);

        const tr_s = sc.v_tr.sliceF32();
        const rot_s = sc.v_rot.sliceF32();
        const v_tor = try self.allocator.alloc(f32, nb);
        if (nb > 0) @memcpy(v_tor, sc.v_tor.sliceF32()[0..nb]);

        return .{
            .v_tr = .{ tr_s[0], tr_s[1], tr_s[2] },
            .v_rot = .{ rot_s[0], rot_s[1], rot_s[2] },
            .v_tor = v_tor,
        };
    }

    // --- CPU reference path ---

    fn computeTimestepEmb(self: *const MatchaModel, t: f32, out: []f32) void {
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
        linearForwardCpu(&self.coord_mlp2, h, o, n);
        for (0..n * D) |i| seq[i] += o[i];
    }

    fn computeDistanceBias(
        self: *const MatchaModel,
        db: *const DistanceBias,
        pos: []const Vec3f,
        lig_toks: []const u32,
        prot_toks: ?[]const u8,
        out_pair: []f32,
    ) !void {
        const a = self.allocator;
        const n = pos.len;
        const l_prot = if (prot_toks) |pt| pt.len else 0;
        const l_lig = n - l_prot;
        const num_types = if (prot_toks != null) COMPLEX_NUM_TYPES else LIG_NUM_TYPES;

        const node_types = try a.alloc(usize, n);
        defer a.free(node_types);
        node_types[0] = num_types - 2;
        node_types[1] = num_types - 1;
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

        const gh = try a.alloc(f32, n_pairs * K_GAUSS);
        defer a.free(gh);
        linearForwardCpu(&db.out1, g_in, gh, n_pairs);
        for (gh) |*v| v.* = geluExact(v.*);
        const edge_h = try a.alloc(f32, n_pairs * H);
        defer a.free(edge_h);
        linearForwardCpu(&db.out2, gh, edge_h, n_pairs);

        const vh = try a.alloc(f32, n_pairs * 128);
        defer a.free(vh);
        linearForwardCpu(&db.vec1, dlm_in, vh, n_pairs);
        for (vh) |*v| v.* = geluExact(v.*);
        const vec_h = try a.alloc(f32, n_pairs * H);
        defer a.free(vec_h);
        linearForwardCpu(&db.vec2, vh, vec_h, n_pairs);

        pidx = 0;
        for (0..l_lig) |i| {
            for (0..l_lig) |j| {
                for (0..H) |h| out_pair[(h * n + i) * n + j] = edge_h[pidx * H + h] + vec_h[pidx * H + h];
                pidx += 1;
            }
        }

        if (prot_toks != null) {
            const n_pl = l_prot * l_lig;
            const dlm_neg = try a.alloc(f32, n_pl * 3);
            defer a.free(dlm_neg);
            const base_pl = l_lig * l_lig;
            for (0..n_pl * 3) |q| dlm_neg[q] = -dlm_in[base_pl * 3 + q];
            const vhn = try a.alloc(f32, n_pl * 128);
            defer a.free(vhn);
            linearForwardCpu(&db.vec1, dlm_neg, vhn, n_pl);
            for (vhn) |*v| v.* = geluExact(v.*);
            const vec_neg_h = try a.alloc(f32, n_pl * H);
            defer a.free(vec_neg_h);
            linearForwardCpu(&db.vec2, vhn, vec_neg_h, n_pl);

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
        seq: []f32,
        time_emb: *const [D]f32,
        pair_emb: []f32,
        seq_len: usize,
    ) !void {
        const a = self.allocator;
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

        const tmp = try a.alloc(f32, seq_len * D);
        defer a.free(tmp);
        layerNormNoAffine(seq, tmp, seq_len, D, 1e-6);
        for (0..seq_len) |i| {
            const row = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| row[c] = row[c] * (1.0 + scale_msa[c]) + shift_msa[c];
        }

        const q = try a.alloc(f32, seq_len * D);
        defer a.free(q);
        const k = try a.alloc(f32, seq_len * D);
        defer a.free(k);
        const v = try a.alloc(f32, seq_len * D);
        defer a.free(v);
        linearForwardCpu(&blk.q_proj, tmp, q, seq_len);
        linearForwardCpu(&blk.k_proj, tmp, k, seq_len);
        linearForwardCpu(&blk.v_proj, tmp, v, seq_len);

        const attn_out = try a.alloc(f32, seq_len * D);
        defer a.free(attn_out);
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

        linearForwardCpu(&blk.out_proj, attn_out, tmp, seq_len);
        for (0..seq_len) |i| {
            const sr = seq[i * D .. (i + 1) * D];
            const tr = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| sr[c] += gate_msa[c] * tr[c];
        }

        layerNormNoAffine(seq, tmp, seq_len, D, 1e-6);
        for (0..seq_len) |i| {
            const row = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| row[c] = row[c] * (1.0 + scale_mlp[c]) + shift_mlp[c];
        }
        const h_mlp = try a.alloc(f32, seq_len * MLP_D);
        defer a.free(h_mlp);
        linearForwardCpu(&blk.mlp0, tmp, h_mlp, seq_len);
        for (h_mlp) |*val| val.* = geluTanh(val.*);
        linearForwardCpu(&blk.mlp2, h_mlp, tmp, seq_len);
        for (0..seq_len) |i| {
            const sr = seq[i * D .. (i + 1) * D];
            const tr = tmp[i * D .. (i + 1) * D];
            for (0..D) |c| sr[c] += gate_mlp[c] * tr[c];
        }
    }

    fn applyRope(vec: []f32, inv_freq: []const f32, seq_len: usize) void {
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
        lig_pos: []const Vec3f,
        lig_atom_seq: []const f32,
    ) ![]f32 {
        const a = self.allocator;
        const nb = lig_feat.nRotBonds();
        if (nb == 0) return try a.alloc(f32, 0);
        const n_lig = lig_feat.n_atoms;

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

            layerNormAffine(tor_in, tmp, &layer.ffn_ln, nb, D, 1e-5);
            linearForwardCpu(&layer.inter_dense, tmp, ffn_h, nb);
            for (ffn_h) |*val| val.* = geluExact(val.*);
            linearForwardCpu(&layer.ffn_dense, ffn_h, tmp, nb);
            for (0..nb * D) |i| tor_in[i] += tmp[i];
        }

        layerNormAffine(tor_in, tmp, &self.tor_ln_after, nb, D, 1e-5);
        const head_h = try a.alloc(f32, nb * D);
        defer a.free(head_h);
        linearForwardCpu(&self.tor_fc1, tmp, head_h, nb);
        for (head_h) |*val| val.* = geluExact(val.*);
        const out_tor = try a.alloc(f32, nb);
        linearForwardCpu(&self.tor_fc2, head_h, out_tor, nb);
        return out_tor;
    }

    /// Single Matcha forward pass (automatically dispatches to GPU-resident single-CB Metal when enabled).
    pub fn forwardStep(
        self: *MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        lig_pos: []const Vec3f,
        prot_ca_pos: []const Vec3f,
        prot_aa_tokens: []const u8,
        prot_esm_emb: []const f32,
        t: f32,
    ) !ForwardOutput {
        if (self.gpu_weights != null) {
            if (self.prepareGpuStatic(lig_feat, prot_ca_pos, prot_aa_tokens, prot_esm_emb)) {
                return try self.forwardStepGpuPrepared(lig_feat, lig_pos, prot_ca_pos.len, t);
            }
        }
        return try self.forwardStepCpu(lig_feat, lig_pos, prot_ca_pos, prot_aa_tokens, prot_esm_emb, t);
    }

    pub fn forwardStepCpu(
        self: *const MatchaModel,
        lig_feat: *const feat_mod.LigFeatures,
        lig_pos: []const Vec3f,
        prot_ca_pos: []const Vec3f,
        prot_aa_tokens: []const u8,
        prot_esm_emb: []const f32,
        t: f32,
    ) !ForwardOutput {
        const a = self.allocator;
        const n_lig = lig_feat.n_atoms;
        const n_prot = prot_ca_pos.len;
        const n_lig_cls = n_lig + 2;
        const n_total = n_lig_cls + n_prot;

        var time_emb: [D]f32 = undefined;
        self.computeTimestepEmb(t, &time_emb);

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

        const lig_tok0 = try a.alloc(u32, n_lig);
        defer a.free(lig_tok0);
        for (0..n_lig) |i| lig_tok0[i] = lig_feat.x[i * 16];

        const lig_pair = try a.alloc(f32, H * n_lig_cls * n_lig_cls);
        defer a.free(lig_pair);
        try self.computeDistanceBias(&self.lig_dist, lig_pos_cls, lig_tok0, null, lig_pair);
        for (&self.lig_blocks) |*blk| {
            try self.runDiTBlock(blk, lig_seq, &time_emb, lig_pair, n_lig_cls);
        }
        try self.addCoordPosEncoding(lig_pos_cls, lig_seq);

        const prot_h = try a.alloc(f32, n_prot * LLM_D);
        defer a.free(prot_h);
        linearForwardCpu(&self.prot_fc1, prot_esm_emb, prot_h, n_prot);
        for (prot_h) |*v| v.* = geluExact(v.*);
        const prot_seq = try a.alloc(f32, n_prot * D);
        defer a.free(prot_seq);
        linearForwardCpu(&self.prot_fc2, prot_h, prot_seq, n_prot);
        try self.addCoordPosEncoding(prot_ca_pos, prot_seq);

        const seq = try a.alloc(f32, n_total * D);
        defer a.free(seq);
        @memcpy(seq[0 .. n_lig_cls * D], lig_seq);
        @memcpy(seq[n_lig_cls * D ..], prot_seq);

        const pos = try a.alloc(Vec3f, n_total);
        defer a.free(pos);
        @memcpy(pos[0..n_lig_cls], lig_pos_cls);
        @memcpy(pos[n_lig_cls..], prot_ca_pos);

        const cplx_pair = try a.alloc(f32, H * n_total * n_total);
        defer a.free(cplx_pair);
        try self.computeDistanceBias(&self.cplx_dist, pos, lig_tok0, prot_aa_tokens, cplx_pair);
        for (&self.self_blocks) |*blk| {
            try self.runDiTBlock(blk, seq, &time_emb, cplx_pair, n_total);
        }

        var head_h: [D]f32 = undefined;
        var v_tr: Vec3f = undefined;
        var v_rot: Vec3f = undefined;

        linearForwardCpu(&self.tr_fc1, seq[0..D], &head_h, 1);
        for (&head_h) |*v| v.* = geluExact(v.*);
        linearForwardCpu(&self.tr_fc2, &head_h, &v_tr, 1);

        linearForwardCpu(&self.rot_fc1, seq[D .. 2 * D], &head_h, 1);
        for (&head_h) |*v| v.* = geluExact(v.*);
        linearForwardCpu(&self.rot_fc2, &head_h, &v_rot, 1);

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

/// Draw a uniform random unit quaternion rotation matrix (Shoemake method).
pub fn randomRotmat(rng: std.Random) [9]f32 {
    const r1 = rng.float(f32);
    const r2 = rng.float(f32) * (2.0 * std.math.pi);
    const r3 = rng.float(f32) * (2.0 * std.math.pi);
    const s1 = @sqrt(1.0 - r1);
    const s2 = @sqrt(r1);
    const qx = s1 * @sin(r2);
    const qy = s1 * @cos(r2);
    const qz = s2 * @sin(r3);
    const qw = s2 * @cos(r3);
    return .{
        1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw),
        2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw),
        2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy),
    };
}

/// Randomize ligand pose matching upstream Matcha `randomize_ligand_with_preds`:
///   tr ~ N(center, tr_std^2), rot ~ Uniform(SO(3)), tor ~ Uniform(-pi, pi).
pub fn randomizePoseInplace(
    allocator: Allocator,
    pos: []Vec3f,
    lig_feat: *const feat_mod.LigFeatures,
    rng: std.Random,
    center: Vec3f,
    tr_std: f32,
) !void {
    const tr: Vec3f = .{
        center[0] + @as(f32, @floatCast(rng.floatNorm(f64))) * tr_std,
        center[1] + @as(f32, @floatCast(rng.floatNorm(f64))) * tr_std,
        center[2] + @as(f32, @floatCast(rng.floatNorm(f64))) * tr_std,
    };
    const rot = randomRotmat(rng);
    applyTrRotInplace(pos, tr, rot);
    const nb = lig_feat.nRotBonds();
    if (nb > 0) {
        const tor = try allocator.alloc(f32, nb);
        defer allocator.free(tor);
        for (tor) |*a| a.* = (rng.float(f32) * 2.0 - 1.0) * std.math.pi;
        applyTorChangesInplace(pos, lig_feat, tor);
    }
}

/// Integrate one Matcha stage via Euler ODE (`num_steps`, default 10) matching `matcha/utils/inference.py`.
/// Uploads static complex tensors to GPU once per stage when Metal is enabled.
pub fn runEulerStage(
    allocator: Allocator,
    model: *MatchaModel,
    lig_feat: *const feat_mod.LigFeatures,
    pos: []Vec3f,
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

    const use_gpu = model.gpu_weights != null and
        model.prepareGpuStatic(lig_feat, prot_ca_pos, prot_aa_tokens, prot_esm_emb);

    for (0..num_steps) |_| {
        const out = if (use_gpu)
            try model.forwardStepGpuPrepared(lig_feat, pos, prot_ca_pos.len, t)
        else
            try model.forwardStepCpu(lig_feat, pos, prot_ca_pos, prot_aa_tokens, prot_esm_emb, t);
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
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f32 = 0;
            for (0..3) |k| s += r1[k * 3 + i] * r1[k * 3 + j];
            const exp: f32 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(exp, s, 1e-5);
        }
    }
}
