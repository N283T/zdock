//! ExtendedTopochemicalAtom: the ETA indices of Roy and co-workers
//! (doi:10.1021/ci0342066) on the Kekulized molecule, its reference alkane
//! (every atom carbon, every bond single) and its saturated skeleton (C-C
//! bonds single, the others kept).

const std = @import("std");
const ctx_mod = @import("context.zig");
const props = @import("properties.zig");
const simple = @import("simple.zig");
const mol_mod = @import("../mol.zig");
const sanitize_mod = @import("../sanitize.zig");
const element = @import("../element.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;
const View = ctx_mod.View;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

pub const eta: Family = .{
    .name = "ExtendedTopochemicalAtom",
    .names = &.{
        "ETA_alpha",     "AETA_alpha",     "ETA_shape_p",    "ETA_shape_y",    "ETA_shape_x",
        "ETA_beta",      "AETA_beta",      "ETA_beta_s",     "AETA_beta_s",    "ETA_beta_ns",
        "AETA_beta_ns",  "ETA_beta_ns_d",  "AETA_beta_ns_d", "ETA_eta",        "AETA_eta",
        "ETA_eta_L",     "AETA_eta_L",     "ETA_eta_R",      "AETA_eta_R",     "ETA_eta_RL",
        "AETA_eta_RL",   "ETA_eta_F",      "AETA_eta_F",     "ETA_eta_FL",     "AETA_eta_FL",
        "ETA_eta_B",     "AETA_eta_B",     "ETA_eta_BR",     "AETA_eta_BR",    "ETA_dAlpha_A",
        "ETA_dAlpha_B",  "ETA_epsilon_1",  "ETA_epsilon_2",  "ETA_epsilon_3",  "ETA_epsilon_4",
        "ETA_epsilon_5", "ETA_dEpsilon_A", "ETA_dEpsilon_B", "ETA_dEpsilon_C", "ETA_dEpsilon_D",
        "ETA_dBeta",     "AETA_dBeta",     "ETA_psi_1",      "ETA_dPsi_A",     "ETA_dPsi_B",
    },
    .compute = compute,
};

/// Python's `max(a, b)`: keeps `a` unless `b` is larger, so a NaN first
/// argument survives.
fn pyMax(a: f64, b: f64) f64 {
    return if (b > a) b else a;
}

/// `get_core_count`; null where mordred divides by zero (helium).
fn coreCount(z: u8) ?f64 {
    if (z == 1) return 0;
    const zv = props.outerElectrons(z);
    const pn = props.period(z);
    const den = zv * (pn - 1);
    if (den == 0) return null;
    return (fl(z) - zv) / den;
}

fn epsilon(z: u8) ?f64 {
    return 0.3 * props.outerElectrons(z) - (coreCount(z) orelse return null);
}

/// Per-atom ETA quantities of one molecule.
const Atoms = struct {
    core: []f64,
    eps: []f64,
    beta_s: []f64,
    beta_ns: []f64,
    delta: []f64,
    /// Some atom's core count divides by zero: everything fails.
    failed: bool,
};

fn atomValues(ctx: *Context, v: *View) Error!Atoms {
    const g = &v.graph;
    const n = g.n;
    const allocator = ctx.allocator;
    var a: Atoms = .{
        .core = try allocator.alloc(f64, n),
        .eps = try allocator.alloc(f64, n),
        .beta_s = try allocator.alloc(f64, n),
        .beta_ns = try allocator.alloc(f64, n),
        .delta = try allocator.alloc(f64, n),
        .failed = false,
    };
    for (0..n) |i| {
        a.core[i] = coreCount(g.z[i]) orelse blk: {
            a.failed = true;
            break :blk 0;
        };
        a.eps[i] = epsilon(g.z[i]) orelse 0;
    }
    const info = try ctx.mol.ringInfo();
    for (0..n) |i| {
        const ii: u32 = @intCast(i);
        var bs: f64 = 0;
        var bns: f64 = 0;
        for (g.neighbors(ii), g.neighborBonds(ii)) |j, bi| {
            if (g.z[j] == 1) continue;
            bs += if (@abs(a.eps[j] - a.eps[i]) <= 0.3) 0.5 else 0.75;
            const e = g.bonds[bi];
            if (e.order == .single) continue;
            const f: f64 = if (e.order == .triple) 2 else 1;
            const y: f64 = if (e.aromatic) 2.0 else if (@abs(a.eps[i] - a.eps[j]) > 0.3) 1.5 else 1.0;
            bns += y * f;
        }
        a.beta_s[i] = bs;
        a.beta_ns[i] = bns;
        // get_eta_beta_delta
        var delta: f64 = 0;
        const in_ring = i < ctx.mol.numAtoms() and info.isAtomInRing(ii);
        const atom = v.mol.atoms.items[i];
        const total_valence = @as(i32, atom.explicit_valence) + @max(atom.implicit_hs, 0);
        if (!g.aromatic[i] and !in_ring and @as(i32, element.outerElectrons(g.z[i])) - total_valence > 0) {
            for (g.neighbors(ii)) |j| {
                if (g.aromatic[j]) {
                    delta = 0.5;
                    break;
                }
            }
        }
        a.delta[i] = delta;
    }
    return a;
}

fn gamma(a: Atoms, i: usize) f64 {
    const beta = a.beta_s[i] + a.beta_ns[i] + a.delta[i];
    if (beta == 0) return std.math.nan(f64);
    return a.core[i] / beta;
}

/// Sum over pairs of sqrt(gamma_i gamma_j / r^2), all pairs or neighbours.
fn etaSum(n: usize, dist: []const f64, gammas: []const f64, include: []const bool, local: bool) f64 {
    var v: f64 = 0;
    for (0..n) |i| {
        if (!include[i]) continue;
        for (i + 1..n) |j| {
            if (!include[j]) continue;
            const r = dist[i * n + j];
            if (local and r != 1) continue;
            if (!local and r == 0) continue;
            v += @sqrt(gammas[i] * gammas[j] / (r * r));
        }
    }
    return v;
}

/// Distances over the atoms other than hydrogen only (the reference alkane).
fn heavyDistances(ctx: *Context, g: *const Graph) Error![]f64 {
    const n: usize = g.n;
    const allocator = ctx.allocator;
    const d = try allocator.alloc(f64, n * n);
    @memset(d, ctx_mod.unreachable_distance);
    const queue = try allocator.alloc(u32, n);
    const level = try allocator.alloc(u32, n);
    for (0..n) |s| {
        if (g.z[s] == 1) continue;
        @memset(level, std.math.maxInt(u32));
        level[s] = 0;
        queue[0] = @intCast(s);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const u = queue[head];
            d[s * n + u] = fl(level[u]);
            for (g.neighbors(u)) |w| {
                if (g.z[w] == 1 or level[w] != std.math.maxInt(u32)) continue;
                level[w] = level[u] + 1;
                queue[tail] = w;
                tail += 1;
            }
        }
    }
    return d;
}

/// The reference alkane fails when an atom of the source has more than
/// four neighbours (counted on the molecule it is built from).
fn referenceFails(g: *const Graph) bool {
    for (g.bonds) |b| {
        if (g.degree(b.a) > 4 or g.degree(b.b) > 4) return true;
    }
    return false;
}

fn heavyDegree(g: *const Graph, i: u32) u32 {
    var d: u32 = 0;
    for (g.neighbors(i)) |j| d += @intFromBool(g.z[j] != 1);
    return d;
}

/// Average epsilon of the saturated skeleton with explicit hydrogens
/// (`AlterMolecule(saturated=True)` then `AddHs`); null when it does not
/// sanitize.
fn saturatedEpsilon(ctx: *Context, v: *View) Error!?f64 {
    const g = &v.graph;
    var m = mol_mod.Mol.init(ctx.allocator);
    const map = try ctx.allocator.alloc(u32, g.n);
    for (0..g.n) |i| {
        if (g.z[i] == 1) continue;
        map[i] = try m.addAtom(.{ .atomic_num = g.z[i], .formal_charge = g.charge[i] });
    }
    for (g.bonds) |b| {
        if (g.z[b.a] == 1 or g.z[b.b] == 1) continue;
        const order: mol_mod.BondOrder = if (g.z[b.a] != 6 or g.z[b.b] != 6) b.order else .single;
        _ = try m.addBond(map[b.a], map[b.b], order);
    }
    sanitize_mod.sanitize(ctx.allocator, &m, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    var sum: f64 = 0;
    var count: f64 = 0;
    for (m.atoms.items) |a| {
        sum += epsilon(a.atomic_num) orelse return null;
        const h = fl(a.totalHs());
        sum += 0.3 * h;
        count += 1 + h;
    }
    return sum / count;
}

fn compute(ctx: *Context, out: []Value) Error!void {
    if (ctx.n_frags != 1) {
        for (out) |*o| o.* = .{ .missing = .multiple_fragments };
        return;
    }
    const allocator = ctx.allocator;
    const v = try ctx.view(false, true);
    const g = &v.graph;
    const n = g.n;
    const nf = fl(n);
    const a = try atomValues(ctx, v);
    const dist = try v.distances(allocator);

    // Reference alkane over the atoms other than hydrogen.
    const ref_fails = referenceFails(g);
    const include_all = try allocator.alloc(bool, n);
    @memset(include_all, true);
    const include_heavy = try allocator.alloc(bool, n);
    const ref_gamma = try allocator.alloc(f64, n);
    var n_ref: usize = 0;
    for (0..n) |i| {
        include_heavy[i] = g.z[i] != 1;
        if (!include_heavy[i]) continue;
        n_ref += 1;
        const d = heavyDegree(g, @intCast(i));
        // core 0.5 over beta 0.5 per neighbour.
        ref_gamma[i] = if (d == 0) std.math.nan(f64) else 1.0 / fl(d);
    }
    const ref_dist = try heavyDistances(ctx, g);
    const nr = fl(n_ref);

    const gammas = try allocator.alloc(f64, n);
    for (gammas, 0..) |*x, i| x.* = gamma(a, i);

    const failed: Value = .{ .missing = .division_by_zero };
    const ref_failed: Value = .{ .missing = .undefined };

    var alpha: f64 = 0;
    var shape = [_]f64{ 0, 0, 0 };
    var beta_s: f64 = 0;
    var beta_ns: f64 = 0;
    var beta_d: f64 = 0;
    var eps2: f64 = 0;
    for (0..n) |i| {
        alpha += a.core[i];
        const deg = g.degree(@intCast(i));
        if (deg == 1) shape[0] += a.core[i];
        if (deg == 3) shape[1] += a.core[i];
        if (deg == 4) shape[2] += a.core[i];
        beta_s += a.beta_s[i] / 2.0;
        beta_ns += a.beta_ns[i] / 2.0 + a.delta[i];
        beta_d += a.delta[i];
        eps2 += a.eps[i];
    }
    eps2 /= nf;
    const alpha_r = 0.5 * nr;

    const ok = !a.failed;
    out[0] = if (ok) Value.float(alpha) else failed;
    out[1] = if (ok) Value.float(alpha / nf) else failed;
    for (0..3) |k| out[2 + k] = if (!ok or alpha == 0) failed else Value.float(shape[k] / alpha);
    const betas = [_]f64{ beta_s + beta_ns, beta_s, beta_ns, beta_d };
    for (betas, 0..) |b, k| {
        out[5 + 2 * k] = if (ok) Value.float(b) else failed;
        out[6 + 2 * k] = if (ok) Value.float(b / nf) else failed;
    }
    // ETA_eta, _L, _R, _RL and averages.
    const eta_n = etaSum(n, dist, gammas, include_all, false);
    const eta_l = etaSum(n, dist, gammas, include_all, true);
    const eta_r = etaSum(n, ref_dist, ref_gamma, include_heavy, false);
    const eta_rl = etaSum(n, ref_dist, ref_gamma, include_heavy, true);
    out[13] = if (ok) Value.float(eta_n) else failed;
    out[14] = if (ok) Value.float(eta_n / nf) else failed;
    out[15] = if (ok) Value.float(eta_l) else failed;
    out[16] = if (ok) Value.float(eta_l / nf) else failed;
    out[17] = if (ref_fails) ref_failed else Value.float(eta_r);
    out[18] = if (ref_fails) ref_failed else Value.float(eta_r / nr);
    out[19] = if (ref_fails) ref_failed else Value.float(eta_rl);
    out[20] = if (ref_fails) ref_failed else Value.float(eta_rl / nr);
    // Functionality: eta_R - eta.
    const f_ok = ok and !ref_fails;
    out[21] = if (f_ok) Value.float(eta_r - eta_n) else failed;
    out[22] = if (f_ok) Value.float((eta_r - eta_n) / nf) else failed;
    out[23] = if (f_ok) Value.float(eta_rl - eta_l) else failed;
    out[24] = if (f_ok) Value.float((eta_rl - eta_l) / nf) else failed;
    // Branching.
    const n_rings = fl((try simple.ringSets(ctx, false)).len);
    for (0..2) |ring| {
        const k = 25 + 2 * ring;
        if (ref_fails or n <= 1) {
            out[k] = ref_failed;
            out[k + 1] = ref_failed;
            continue;
        }
        const eta_nl: f64 = if (n == 2) 1.0 else std.math.sqrt2 + 0.5 * (nf - 3);
        const b = eta_nl - eta_rl + 0.086 * (if (ring == 1) n_rings else 0);
        out[k] = Value.float(b);
        out[k + 1] = Value.float(b / nf);
    }
    // Delta alpha.
    out[29] = if (f_ok) Value.float(pyMax((alpha - alpha_r) / nf, 0)) else failed;
    out[30] = if (f_ok) Value.float(pyMax((alpha_r - alpha) / nf, 0)) else failed;

    // Epsilons.
    const h = try ctx.view(true, true);
    const hg = &h.graph;
    var e1: ?f64 = 0;
    var e5_sum: f64 = 0;
    var e5_n: f64 = 0;
    for (0..hg.n) |i| {
        const e = epsilon(hg.z[i]) orelse {
            e1 = null;
            break;
        };
        e1.? += e;
        const nbrs = hg.neighbors(@intCast(i));
        if (hg.z[i] == 1 and nbrs.len == 0) {
            // mordred indexes the first neighbour of every hydrogen.
            e1 = null;
            break;
        }
        if (hg.z[i] != 1 or hg.z[nbrs[0]] != 6) {
            e5_sum += e;
            e5_n += 1;
        }
    }
    const eps1: ?f64 = if (e1) |s| s / fl(hg.n) else null;
    const eps5: ?f64 = if (e1 != null) e5_sum / e5_n else null;
    const eps2v: ?f64 = if (ok) eps2 else null;
    var eps3: ?f64 = null;
    if (!referenceFails(hg)) {
        var nc: f64 = 0;
        var nh: f64 = 0;
        for (0..hg.n) |i| {
            if (hg.z[i] == 1) continue;
            nc += 1;
            nh += 4 - fl(heavyDegree(hg, @intCast(i)));
        }
        eps3 = (0.7 * nc + 0.3 * nh) / (nc + nh);
    }
    const eps4 = try saturatedEpsilon(ctx, h);
    const epsilons = [_]?f64{ eps1, eps2v, eps3, eps4, eps5 };
    for (epsilons, 0..) |e, k| out[31 + k] = if (e) |x| Value.float(x) else failed;
    const pairs = [_][2]usize{ .{ 0, 2 }, .{ 0, 3 }, .{ 2, 3 }, .{ 1, 4 } };
    for (pairs, 0..) |p, k| {
        out[36 + k] = if (epsilons[p[0]] != null and epsilons[p[1]] != null)
            Value.float(epsilons[p[0]].? - epsilons[p[1]].?)
        else
            failed;
    }
    out[40] = if (ok) Value.float(beta_ns - beta_s) else failed;
    out[41] = if (ok) Value.float((beta_ns - beta_s) / nf) else failed;
    if (!ok or eps2 == 0) {
        out[42] = failed;
        out[43] = failed;
        out[44] = failed;
    } else {
        const psi = alpha / (nf * eps2);
        out[42] = Value.float(psi);
        out[43] = Value.float(pyMax(0.714 - psi, 0));
        out[44] = Value.float(pyMax(psi - 0.714, 0));
    }
}
