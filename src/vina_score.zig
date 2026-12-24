//! Exact AutoDock Vina 5-term empirical scoring function with analytical derivatives.
//!
//! Reference: Trott & Olson, J. Comput. Chem. 31, 455–461 (2010).
//! Cutoff: 8.0 Å; `d = r - r_xs(i) - r_xs(j)`.
//! Weights:
//!   gauss1      = -0.035579  * exp(-(d / 0.5)^2)
//!   gauss2      = -0.005156  * exp(-((d - 3.0) / 2.0)^2)
//!   repulsion   =  0.840245  * (d^2 if d < 0 else 0)
//!   hydrophobic = -0.035069  * linear(d; 0.5, 1.5)   (if both hydrophobic)
//!   hbond       = -0.587439  * linear(d; -0.7, 0.0)  (if donor-acceptor pair)
//!   torsion norm: E_inter / (1 + 0.05846 * N_rot)

const std = @import("std");
const pdb_io = @import("pdb_io.zig");
const vt = @import("vina_types.zig");
const tt = @import("torsion_tree.zig");

pub const Vec3 = pdb_io.Vec3;
pub const XsType = vt.XsType;

pub const cutoff: f64 = 8.0;
pub const cutoff_sq: f64 = cutoff * cutoff;

pub const w_gauss1: f64 = -0.035579;
pub const w_gauss2: f64 = -0.005156;
pub const w_repulsion: f64 = 0.840245;
pub const w_hydrophobic: f64 = -0.035069;
pub const w_hbond: f64 = -0.587439;
pub const w_rot: f64 = 0.05846;

pub const TermBreakdown = struct {
    gauss1: f64 = 0.0,
    gauss2: f64 = 0.0,
    repulsion: f64 = 0.0,
    hydrophobic: f64 = 0.0,
    hbond: f64 = 0.0,

    pub fn add(self: *TermBreakdown, other: TermBreakdown) void {
        self.gauss1 += other.gauss1;
        self.gauss2 += other.gauss2;
        self.repulsion += other.repulsion;
        self.hydrophobic += other.hydrophobic;
        self.hbond += other.hbond;
    }

    pub fn weightedSum(self: TermBreakdown) f64 {
        return w_gauss1 * self.gauss1 +
            w_gauss2 * self.gauss2 +
            w_repulsion * self.repulsion +
            w_hydrophobic * self.hydrophobic +
            w_hbond * self.hbond;
    }
};

pub const ScoreResult = struct {
    inter_terms: TermBreakdown = .{},
    intra_terms: TermBreakdown = .{},
    e_inter: f64 = 0.0,
    e_intra: f64 = 0.0,
    n_rot: usize = 0,
    affinity: f64 = 0.0, // e_inter / (1 + 0.05846 * n_rot)
};

pub const EvalPair = struct {
    e: f64,
    de_dd: f64, // dE/dd (so dE/dr_i = (de_dd / r) * (r_i - r_j))
    terms: TermBreakdown,
};

/// Evaluate the 5-term Vina potential and exact derivative dE/dd for surface distance `d = r - r_a - r_b`.
pub inline fn evalSurface(d: f64, a: XsType, b: XsType) EvalPair {
    // Gauss 1: exp(-(d/0.5)^2) = exp(-4 d^2)
    const g1_u = d * 2.0; // d / 0.5
    const g1 = @exp(-(g1_u * g1_u));
    const dg1 = -8.0 * d * g1;

    // Gauss 2: exp(-((d - 3.0) / 2.0)^2)
    const g2_u = (d - 3.0) * 0.5;
    const g2 = @exp(-(g2_u * g2_u));
    const dg2 = -0.5 * (d - 3.0) * g2;

    // Repulsion
    var rep: f64 = 0.0;
    var drep: f64 = 0.0;
    if (d < 0.0) {
        rep = d * d;
        drep = 2.0 * d;
    }

    // Hydrophobic
    var hyd: f64 = 0.0;
    var dhyd: f64 = 0.0;
    if (vt.xsIsHydrophobicPair(a, b)) {
        if (d <= 0.5) {
            hyd = 1.0;
        } else if (d < 1.5) {
            hyd = 1.5 - d;
            dhyd = -1.0;
        }
    }

    // Hydrogen bond
    var hb: f64 = 0.0;
    var dhb: f64 = 0.0;
    if (vt.xsIsHBond(a, b)) {
        if (d <= -0.7) {
            hb = 1.0;
        } else if (d < 0.0) {
            hb = -d / 0.7;
            dhb = -1.0 / 0.7;
        }
    }

    const e = w_gauss1 * g1 + w_gauss2 * g2 + w_repulsion * rep + w_hydrophobic * hyd + w_hbond * hb;
    const de_dd = w_gauss1 * dg1 + w_gauss2 * dg2 + w_repulsion * drep + w_hydrophobic * dhyd + w_hbond * dhb;
    return .{
        .e = e,
        .de_dd = de_dd,
        .terms = .{
            .gauss1 = g1,
            .gauss2 = g2,
            .repulsion = rep,
            .hydrophobic = hyd,
            .hbond = hb,
        },
    };
}

/// Evaluate pairwise potential for distance `r` with cutoff `8.0 Å`.
pub inline fn evalPair(r: f64, a: XsType, b: XsType) EvalPair {
    if (r >= cutoff or r < 1e-12) return .{ .e = 0.0, .de_dd = 0.0, .terms = .{} };
    const d = r - a.radius() - b.radius();
    return evalSurface(d, a, b);
}

/// Evaluate exact intermolecular + intramolecular Vina energy and optionally accumulate `dE_dx` gradients on ligand atoms.
pub fn scoreExact(
    rec_atoms: []const pdb_io.ProteinAtom,
    rec_types: []const XsType,
    lig_coords: []const Vec3,
    lig_types: []const XsType,
    intra_pairs: []const tt.IntraPair,
    n_rot: usize,
    dE_dx: ?[]Vec3,
) ScoreResult {
    var res: ScoreResult = .{ .n_rot = n_rot };
    if (dE_dx) |g| @memset(g, .{ 0, 0, 0 });

    // Intermolecular pairs (within 8.0 Å)
    for (lig_coords, lig_types, 0..) |lc, lt, li| {
        const lr = lt.radius();
        for (rec_atoms, rec_types) |ra, rt| {
            const dx = lc[0] - ra.coord[0];
            if (@abs(dx) >= cutoff) continue;
            const dy = lc[1] - ra.coord[1];
            if (@abs(dy) >= cutoff) continue;
            const dz = lc[2] - ra.coord[2];
            if (@abs(dz) >= cutoff) continue;
            const r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= cutoff_sq) continue;
            const r = if (r2 > 1e-12) @sqrt(r2) else 1e-6;
            const ev = evalSurface(r - lr - rt.radius(), lt, rt);
            res.inter_terms.add(ev.terms);
            res.e_inter += ev.e;
            if (dE_dx) |g| {
                const s = ev.de_dd / r;
                g[li][0] += s * dx;
                g[li][1] += s * dy;
                g[li][2] += s * dz;
            }
        }
    }

    // Intramolecular 1-4+ non-bonded pairs
    for (intra_pairs) |p| {
        const i = p.i;
        const j = p.j;
        const dx = lig_coords[i][0] - lig_coords[j][0];
        const dy = lig_coords[i][1] - lig_coords[j][1];
        const dz = lig_coords[i][2] - lig_coords[j][2];
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= cutoff_sq) continue;
        const r = if (r2 > 1e-12) @sqrt(r2) else 1e-6;
        const ev = evalSurface(r - lig_types[i].radius() - lig_types[j].radius(), lig_types[i], lig_types[j]);
        res.intra_terms.add(ev.terms);
        res.e_intra += ev.e;
        if (dE_dx) |g| {
            const s = ev.de_dd / r;
            g[i][0] += s * dx;
            g[i][1] += s * dy;
            g[i][2] += s * dz;
            g[j][0] -= s * dx;
            g[j][1] -= s * dy;
            g[j][2] -= s * dz;
        }
    }

    res.affinity = res.e_inter / (1.0 + w_rot * @as(f64, @floatFromInt(n_rot)));
    return res;
}

/// Evaluate intramolecular term only (fast helper for grid-based optimization).
pub fn scoreIntra(
    lig_coords: []const Vec3,
    lig_types: []const XsType,
    intra_pairs: []const tt.IntraPair,
    dE_dx: ?[]Vec3,
) f64 {
    var e: f64 = 0.0;
    for (intra_pairs) |p| {
        const i = p.i;
        const j = p.j;
        const dx = lig_coords[i][0] - lig_coords[j][0];
        const dy = lig_coords[i][1] - lig_coords[j][1];
        const dz = lig_coords[i][2] - lig_coords[j][2];
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= cutoff_sq) continue;
        const r = if (r2 > 1e-12) @sqrt(r2) else 1e-6;
        const ev = evalSurface(r - lig_types[i].radius() - lig_types[j].radius(), lig_types[i], lig_types[j]);
        e += ev.e;
        if (dE_dx) |g| {
            const s = ev.de_dd / r;
            g[i][0] += s * dx;
            g[i][1] += s * dy;
            g[i][2] += s * dz;
            g[j][0] -= s * dx;
            g[j][1] -= s * dy;
            g[j][2] -= s * dz;
        }
    }
    return e;
}

test "evalSurface derivative matches finite differences" {
    const eps: f64 = 1e-6;
    const ds = [_]f64{ -1.2, -0.5, -0.1, 0.2, 0.8, 1.2, 2.5, 4.0 };
    for (ds) |d| {
        const ev = evalSurface(d, .O_DA, .N_DA);
        const ep = evalSurface(d + eps, .O_DA, .N_DA).e;
        const em = evalSurface(d - eps, .O_DA, .N_DA).e;
        const fd = (ep - em) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, ev.de_dd, 1e-5);

        const ev_h = evalSurface(d, .C_H, .C_H);
        const ep_h = evalSurface(d + eps, .C_H, .C_H).e;
        const em_h = evalSurface(d - eps, .C_H, .C_H).e;
        try std.testing.expectApproxEqAbs((ep_h - em_h) / (2.0 * eps), ev_h.de_dd, 1e-5);
    }
}
