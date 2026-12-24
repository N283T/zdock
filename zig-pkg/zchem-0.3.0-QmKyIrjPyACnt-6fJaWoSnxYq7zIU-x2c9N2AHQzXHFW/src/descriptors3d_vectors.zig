//! RDKit's 3D descriptor vectors (`rdMolDescriptors.CalcAUTOCORR3D`,
//! `CalcRDF`, `CalcMORSE`, `CalcWHIM`, `CalcGETAWAY`) and the Coulomb
//! matrix, after `Code/GraphMol/Descriptors/{AUTOCORR3D,RDF,MORSE,WHIM,
//! GETAWAY,CoulombMat}.cpp`. The Dragon-style weights (`MolData3Ddescriptors`)
//! are shared with the 2D autocorrelation in `autocorr2d.zig`.
//!
//! Every atom takes part, hydrogens included when they are graph atoms (RDKit
//! computes these on a molecule with explicit hydrogens). Weights, in
//! RDKit's order: `u` unit, `m` relative mass, `v` van der Waals volume, `e`
//! electronegativity, `p` polarizability, `i` ionization potential, `s`
//! I-state, `r` covalent radius (AUTOCORR3D only). Values are rounded to
//! three decimals as RDKit does. The vectors have RDKit's layout; `names`
//! gives Dragon's names.
//!
//! The custom-property variants of RDKit (`customAtomPropName`) are not
//! ported.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const data = @import("descriptors3d_data.zig");
const small_eigen = @import("small_eigen.zig");
const eigen = @import("mordred/eigen.zig");
const descriptors3d = @import("descriptors3d.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;

pub const Error = error{NoCoordinates} || Allocator.Error;

pub const autocorr3d_len = 80;
pub const rdf_len = 210;
pub const morse_len = 224;
pub const whim_len = 114;
pub const getaway_len = 273;

/// RDKit's `roundn(x, 3)`: `std::round(x * 1000) / 1000`.
pub fn round3(x: f64) f64 {
    return @round(x * 1000) / 1000;
}

// ---------------------------------------------------------------- weights

/// Atom weights of `MolData3Ddescriptors`, one vector per kind.
pub const Weights = struct {
    allocator: Allocator,
    u: []f64,
    m: []f64,
    v: []f64,
    e: []f64,
    p: []f64,
    i: []f64,
    s: []f64,
    r: []f64,

    pub fn init(allocator: Allocator, mol: *const Mol) Allocator.Error!Weights {
        const n = mol.atoms.items.len;
        const buf = try allocator.alloc(f64, 8 * n);
        errdefer allocator.free(buf);
        var w: Weights = .{
            .allocator = allocator,
            .u = buf[0..n],
            .m = buf[n .. 2 * n],
            .v = buf[2 * n .. 3 * n],
            .e = buf[3 * n .. 4 * n],
            .p = buf[4 * n .. 5 * n],
            .i = buf[5 * n .. 6 * n],
            .s = buf[6 * n .. 7 * n],
            .r = buf[7 * n .. 8 * n],
        };
        const rcov_c = data.rcov[5];
        for (mol.atoms.items, 0..) |atom, k| {
            const z = atom.atomic_num;
            w.u[k] = 1.0;
            w.m[k] = tableValue(&data.mw, z);
            w.v[k] = tableValue(&data.vdw, z);
            w.e[k] = tableValue(&data.neg, z);
            w.p[k] = tableValue(&data.pol, z);
            w.i[k] = tableValue(&data.ionpol, z);
            w.r[k] = tableValue(&data.rcov, z) / rcov_c;
        }
        iState(mol, w.s);
        return w;
    }

    pub fn deinit(self: *Weights) void {
        // The eight vectors share one allocation that starts at `u`.
        self.allocator.free(self.u.ptr[0 .. 8 * self.u.len]);
    }
};

fn tableValue(table: *const [110]f64, z: u8) f64 {
    if (z == 0 or z > table.len) return 0;
    return table[z - 1];
}

fn principalQuantumNumber(z: u8) u32 {
    if (z <= 2) return 1;
    if (z <= 10) return 2;
    if (z <= 18) return 3;
    if (z <= 36) return 4;
    if (z <= 54) return 5;
    if (z <= 86) return 6;
    return 7;
}

/// Hydrogens of an atom, as `Atom::getTotalNumHs(true)`: implicit and
/// explicit counts plus neighbouring hydrogen atoms.
pub fn totalHsWithNeighbours(mol: *const Mol, idx: u32) u32 {
    var h: u32 = mol.atoms.items[idx].totalHs();
    for (mol.bondsOf(idx)) |b| {
        const other = mol.neighbor(idx, b);
        if (mol.atoms.items[other].atomic_num == 1) h += 1;
    }
    return h;
}

/// `MolData3Ddescriptors::GetIState` (and `GetIStateDrag`, which computes
/// the same numbers): the intrinsic state of each atom, 1 for hydrogens.
pub fn iState(mol: *const Mol, out: []f64) void {
    for (mol.atoms.items, 0..) |atom, k| {
        out[k] = 1.0;
        const z = atom.atomic_num;
        const idx: u32 = @intCast(k);
        const degree = mol.degree(idx);
        if (degree > 0 and z > 1) {
            const h = totalHsWithNeighbours(mol, idx);
            const dv: f64 = @floatFromInt(@as(i32, element.outerElectrons(z)) - @as(i32, @intCast(h)));
            const nq = principalQuantumNumber(z);
            const d: f64 = @floatFromInt(@as(i32, @intCast(degree)) - @as(i32, @intCast(h)));
            if (d > 0) {
                const n2: f64 = @floatFromInt(nq * nq);
                out[k] = @round(1000 * (4.0 / n2 * dv + 1.0) / d) / 1000;
            }
        }
    }
}

/// Topological distance matrix (`MolOps::getDistanceMat(mol, false)`),
/// row-major `n` x `n`; atoms of different fragments are 1e8 apart.
pub fn topologicalDistances(allocator: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n = mol.atoms.items.len;
    const dist = try allocator.alloc(f64, n * n);
    errdefer allocator.free(dist);
    @memset(dist, 1e8);
    const queue = try allocator.alloc(u32, n);
    defer allocator.free(queue);
    for (0..n) |s| {
        const row = dist[s * n ..][0..n];
        row[s] = 0;
        var head: usize = 0;
        var tail: usize = 1;
        queue[0] = @intCast(s);
        while (head < tail) {
            const a = queue[head];
            head += 1;
            for (mol.bondsOf(a)) |b| {
                const o = mol.neighbor(a, b);
                if (row[o] == 1e8) {
                    row[o] = row[a] + 1;
                    queue[tail] = o;
                    tail += 1;
                }
            }
        }
    }
    return dist;
}

/// Euclidean distance matrix of the coordinates (`get3DDistanceMat`).
pub fn distances3d(allocator: Allocator, coords: []const Coord) Allocator.Error![]f64 {
    const n = coords.len;
    const dist = try allocator.alloc(f64, n * n);
    for (0..n) |i| {
        dist[i * n + i] = 0;
        for (0..i) |j| {
            const dx = coords[i][0] - coords[j][0];
            const dy = coords[i][1] - coords[j][1];
            const dz = coords[i][2] - coords[j][2];
            const d = @sqrt(dx * dx + dy * dy + dz * dz);
            dist[i * n + j] = d;
            dist[j * n + i] = d;
        }
    }
    return dist;
}

// ---------------------------------------------------------------- names

fn weightLetters(comptime letters: []const u8) []const u8 {
    return letters;
}

/// `TDB01u` ... `TDB10r`: lags 1 to 10 for each of the weights u m v e p i s r.
pub const autocorr3d_names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [autocorr3d_len][]const u8 = undefined;
    const ws = "umvepisr";
    for (ws, 0..) |w, t| {
        for (0..10) |k| out[t * 10 + k] = std.fmt.comptimePrint("TDB{d:0>2}{c}", .{ k + 1, w });
    }
    break :blk out;
};

/// `RDF010u` ... `RDF155s`: radii 1.0 to 15.5 in steps of 0.5, per weight.
pub const rdf_names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [rdf_len][]const u8 = undefined;
    const ws = "umvepis";
    for (ws, 0..) |w, t| {
        for (0..30) |k| out[t * 30 + k] = std.fmt.comptimePrint("RDF{d:0>3}{c}", .{ 10 + 5 * k, w });
    }
    break :blk out;
};

/// `Mor01u` ... `Mor32s`, per weight.
pub const morse_names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [morse_len][]const u8 = undefined;
    const ws = "umvepis";
    for (ws, 0..) |w, t| {
        for (0..32) |k| out[t * 32 + k] = std.fmt.comptimePrint("Mor{d:0>2}{c}", .{ k + 1, w });
    }
    break :blk out;
};

/// Dragon's list: L1 L2 L3 P1 P2 G1 G2 G3 E1 E2 E3 per weight, then T, A,
/// G (u and m only), K, D and V per weight.
pub const whim_names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [whim_len][]const u8 = undefined;
    const ws = "umvepis";
    const per = [_][]const u8{ "L1", "L2", "L3", "P1", "P2", "G1", "G2", "G3", "E1", "E2", "E3" };
    for (ws, 0..) |w, t| {
        for (per, 0..) |p, k| out[t * 11 + k] = std.fmt.comptimePrint("{s}{c}", .{ p, w });
    }
    for (ws, 0..) |w, t| {
        out[77 + t] = std.fmt.comptimePrint("T{c}", .{w});
        out[84 + t] = std.fmt.comptimePrint("A{c}", .{w});
        out[93 + t] = std.fmt.comptimePrint("K{c}", .{w});
        out[100 + t] = std.fmt.comptimePrint("D{c}", .{w});
        out[107 + t] = std.fmt.comptimePrint("V{c}", .{w});
    }
    out[91] = "Gu";
    out[92] = "Gm";
    break :blk out;
};

pub const getaway_names = blk: {
    @setEvalBranchQuota(1000000);
    var out: [getaway_len][]const u8 = undefined;
    out[0] = "ITH";
    out[1] = "ISH";
    out[2] = "HIC";
    out[3] = "HGM";
    const ws = "umvepis";
    for (ws, 0..) |w, t| {
        const b = 4 + 20 * t;
        for (0..9) |k| {
            out[b + k] = std.fmt.comptimePrint("H{d}{c}", .{ k, w });
            out[b + 10 + k] = std.fmt.comptimePrint("HATS{d}{c}", .{ k, w });
        }
        out[b + 9] = std.fmt.comptimePrint("HT{c}", .{w});
        out[b + 19] = std.fmt.comptimePrint("HATS{c}", .{w});
    }
    out[144] = "RCON";
    out[145] = "RARS";
    out[146] = "REIG";
    for (ws, 0..) |w, t| {
        const b = 147 + 18 * t;
        for (0..8) |k| {
            out[b + k] = std.fmt.comptimePrint("R{d}{c}", .{ k + 1, w });
            out[b + 9 + k] = std.fmt.comptimePrint("R{d}{c}+", .{ k + 1, w });
        }
        out[b + 8] = std.fmt.comptimePrint("RT{c}", .{w});
        out[b + 17] = std.fmt.comptimePrint("RT{c}+", .{w});
    }
    break :blk out;
};

// ---------------------------------------------------------------- AUTOCORR3D

/// `CalcAUTOCORR3D`: for each weight w and topological lag 1..10,
/// sum over ordered atom pairs at that lag of d3D * w_i * w_j, divided by
/// n (n - 1).
pub fn autocorr3d(allocator: Allocator, mol: *const Mol, out: *[autocorr3d_len]f64) Error!void {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    var weights = try Weights.init(allocator, mol);
    defer weights.deinit();
    const topo = try topologicalDistances(allocator, mol);
    defer allocator.free(topo);
    const d3 = try distances3d(allocator, coords);
    defer allocator.free(d3);
    const sets = [8][]const f64{ weights.u, weights.m, weights.v, weights.e, weights.p, weights.i, weights.s, weights.r };
    const pairs: f64 = @floatFromInt(n * (n -% 1));
    for (sets, 0..) |w, t| {
        var acc: [10]f64 = @splat(0);
        for (0..n) |j| {
            for (0..n) |k| {
                const lag = topo[j * n + k];
                if (lag >= 1 and lag <= 10 and lag == @floor(lag)) {
                    acc[@intFromFloat(lag - 1)] += w[j] * d3[j * n + k] * w[k];
                }
            }
        }
        for (acc, 0..) |a, lag| {
            const v = if (std.math.isNan(a)) 0.0 else a;
            out[t * 10 + lag] = @round(1000 * v / pairs) / 1000;
        }
    }
}

// ---------------------------------------------------------------- RDF, MORSE

/// `CalcRDF`: radial distribution function at radii 1.0, 1.5 ... 15.5 with
/// a smoothing of 100, per weight (u m v e p i s).
pub fn rdf(allocator: Allocator, mol: *const Mol, out: *[rdf_len]f64) Error!void {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    var weights = try Weights.init(allocator, mol);
    defer weights.deinit();
    const d3 = try distances3d(allocator, coords);
    defer allocator.free(d3);
    const sets = [7][]const f64{ weights.u, weights.m, weights.v, weights.e, weights.p, weights.i, weights.s };
    for (0..30) |i| {
        const r = 1.0 + @as(f64, @floatFromInt(i)) * 0.5;
        var acc: [7]f64 = @splat(0);
        for (0..n -| 1) |j| {
            for (j + 1..n) |k| {
                const diff = r - d3[j * n + k];
                const p = libm.exp(-100 * (diff * diff));
                // The first set is the unit weight: u_j u_k p = p exactly.
                inline for (0..7) |t| {
                    acc[t] += if (t == 0) p else sets[t][j] * sets[t][k] * p;
                }
            }
        }
        for (0..7) |t| out[t * 30 + i] = @round(1000 * acc[t]) / 1000;
    }
}

/// `CalcMORSE`: 3D-MoRSE, sum of w_i w_j sin(s r_ij) / (s r_ij) for
/// s = 0 .. 31, per weight (u m v e p i s).
pub fn morse(allocator: Allocator, mol: *const Mol, out: *[morse_len]f64) Error!void {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    var weights = try Weights.init(allocator, mol);
    defer weights.deinit();
    const d3 = try distances3d(allocator, coords);
    defer allocator.free(d3);
    const sets = [7][]const f64{ weights.u, weights.m, weights.v, weights.e, weights.p, weights.i, weights.s };
    for (0..32) |i| {
        const s: f64 = @floatFromInt(i);
        var acc: [7]f64 = @splat(0);
        for (0..n -| 1) |j| {
            for (j + 1..n) |k| {
                const p = if (i == 0) 1.0 else libm.sin(s * d3[j * n + k]) / (s * d3[j * n + k]);
                inline for (0..7) |t| {
                    acc[t] += if (t == 0) p else sets[t][j] * sets[t][k] * p;
                }
            }
        }
        for (0..7) |t| out[t * 32 + i] = @round(1000 * acc[t]) / 1000;
    }
}

// ---------------------------------------------------------------- WHIM

/// RDKit's default WHIM symmetry threshold.
pub const whim_default_threshold: f64 = 0.001;

const WhimBlock = [18]f64;

/// `getWhimD`: the 18 values L1 L2 L3 T A V P1 P2 P3 K E1 E2 E3 D G1 G2 G3 G
/// of one weighting scheme, from the centred coordinates `xc`.
fn whimBlock(allocator: Allocator, w: []const f64, xc: []const Coord, th: f64) Allocator.Error!WhimBlock {
    const n = xc.len;
    var weight: f64 = 0;
    for (w) |x| weight += x;
    if (@abs(weight) < 1e-4) weight = 1.0;

    // Weighted covariance X' W X / weight; its singular values and right
    // singular vectors (the matrix is symmetric, so these are the absolute
    // eigenvalues and the eigenvectors, in decreasing order).
    var cov: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (xc, 0..) |p, j| {
        for (0..3) |a| {
            for (0..3) |b| cov[a][b] += p[a] * w[j] * p[b];
        }
    }
    for (0..3) |a| {
        for (0..3) |b| cov[a][b] /= weight;
    }
    const eig = small_eigen.symmetric(3, cov);
    var order = [3]usize{ 0, 1, 2 };
    std.mem.sort(usize, &order, eig.values, struct {
        fn gt(vals: [3]f64, a: usize, b: usize) bool {
            return @abs(vals[a]) > @abs(vals[b]);
        }
    }.gt);
    var sv: [3]f64 = undefined;
    for (0..3) |k| sv[k] = @abs(eig.values[order[k]]);

    var out: WhimBlock = undefined;
    out[0] = sv[0];
    out[1] = sv[1];
    out[2] = sv[2];
    out[3] = sv[0] + sv[1] + sv[2]; // T
    out[4] = sv[0] * sv[1] + sv[0] * sv[2] + sv[1] * sv[2]; // A
    out[5] = out[3] + out[4] + sv[0] * sv[1] * sv[2]; // V
    out[6] = sv[0] / (sv[0] + sv[1] + sv[2]);
    out[7] = sv[1] / (sv[0] + sv[1] + sv[2]);
    out[8] = sv[2] / (sv[0] + sv[1] + sv[2]);
    var res: f64 = 0;
    for (0..3) |k| res += @abs(out[k] / out[3] - 1.0 / 3.0);
    out[9] = 3.0 / 4.0 * res; // K

    // Scores: centred coordinates on the principal axes.
    const scores = try allocator.alloc([3]f64, n);
    defer allocator.free(scores);
    for (xc, 0..) |p, j| {
        for (0..3) |k| {
            var s: f64 = 0;
            for (0..3) |a| s += p[a] * eig.vectors[a][order[k]];
            scores[j][k] = s;
        }
    }
    const nf: f64 = @floatFromInt(n);
    for (0..3) |k| {
        var fourth: f64 = 0;
        for (scores) |s| fourth += s[k] * s[k] * s[k] * s[k];
        out[10 + k] = if (fourth > 0) nf * (out[k] * out[k]) / fourth else 0.0;
    }
    out[13] = (out[10] + out[11] + out[12]) / 3.0;

    // Symmetry of the atoms about each principal plane.
    for (scores) |*s| {
        for (s) |*x| x.* = round3(x.*);
    }
    const sym = try allocator.alloc(f64, 2 * n);
    defer allocator.free(sym);
    var gamma: [3]f64 = undefined;
    for (0..3) |i| {
        @memset(sym, 0);
        var ns: f64 = 0;
        var na: f64 = 0;
        for (0..n) |j| {
            var amatch = false;
            for (0..n) |k| {
                if (j == k) continue;
                if (@abs(scores[j][i] + scores[k][i]) <= th) {
                    ns += 1;
                    amatch = true;
                    sym[j] = 1.0;
                    sym[j + n] = 2.0;
                    sym[k] = 1.0;
                    sym[k + n] = 2.0;
                    break;
                }
            }
            if (!amatch) {
                na += 1;
                sym[j] = 0.0;
                sym[j + n] = @abs(scores[j][i]);
            }
        }
        for (0..n) |aj| {
            if (sym[aj + n] < th and sym[aj] < 1.0) {
                ns += 1;
                na -= 1;
            }
        }
        var gammainv: f64 = 1.0;
        if (ns == 0) {
            gammainv = 1.0 - (na / nf) * libm.log(1.0 / nf) / libm.log(2.0);
        }
        if (ns > 0) {
            gammainv = 1.0 - ((ns / nf) * libm.log(ns / nf) / libm.log(2.0) + (na / nf) * libm.log(1.0 / nf) / libm.log(2.0));
        }
        gamma[i] = 1.0 / gammainv;
    }
    out[14] = gamma[0];
    out[15] = gamma[1];
    out[16] = gamma[2];
    out[17] = libm.pow(gamma[0] * gamma[1] * gamma[2], 1.0 / 3.0);
    return out;
}

/// `CalcWHIM` with threshold `th` (RDKit's default is 0.001): Dragon's 114
/// WHIM descriptors. Weights are applied to unweighted-centred
/// coordinates, as in RDKit.
pub fn whim(allocator: Allocator, mol: *const Mol, th: f64, out: *[whim_len]f64) Error!void {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    var weights = try Weights.init(allocator, mol);
    defer weights.deinit();
    const xc = try allocator.alloc(Coord, n);
    defer allocator.free(xc);
    var mean: Coord = .{ 0, 0, 0 };
    for (coords) |p| {
        for (0..3) |a| mean[a] += p[a];
    }
    for (0..3) |a| mean[a] /= @as(f64, @floatFromInt(n));
    for (coords, 0..) |p, j| xc[j] = .{ p[0] - mean[0], p[1] - mean[1], p[2] - mean[2] };

    const sets = [7][]const f64{ weights.u, weights.m, weights.v, weights.e, weights.p, weights.i, weights.s };
    var blocks: [7]WhimBlock = undefined;
    for (sets, 0..) |w, t| blocks[t] = try whimBlock(allocator, w, xc, th);

    const map1 = [11]usize{ 0, 1, 2, 6, 7, 14, 15, 16, 10, 11, 12 };
    for (0..7) |k| {
        for (0..11) |i| out[i + 11 * k] = round3(blocks[k][map1[i]]);
    }
    for (0..2) |i| out[i + 13 * 7] = round3(blocks[i][17]);
    for (0..7) |i| {
        out[i + 11 * 7] = round3(blocks[i][3]);
        out[i + 12 * 7] = round3(blocks[i][4]);
        out[i + 13 * 7 + 2] = round3(blocks[i][9]);
        out[i + 14 * 7 + 2] = round3(blocks[i][13]);
        out[i + 15 * 7 + 2] = round3(blocks[i][5]);
    }
}

// ---------------------------------------------------------------- GETAWAY

/// C's `%.{prec}g` of `x` into `buf` (what `sprintf("%.*g")` and a C++
/// stream with precision `prec` write). A precision above 17 is taken as
/// 17: those digits already identify the double, so the text reads back
/// as the same number. `buf` needs 32 bytes.
pub fn formatG(buf: []u8, x: f64, prec_in: u32) []const u8 {
    if (std.math.isNan(x)) return "nan";
    if (std.math.isInf(x)) return if (x < 0) "-inf" else "inf";
    const prec: usize = std.math.clamp(prec_in, 1, 17);
    var tmp: [96]u8 = undefined;
    // Scientific form with prec - 1 decimals gives the rounded digits and
    // the exponent that %g's choice of style depends on.
    const sci = std.fmt.bufPrint(&tmp, "{[v]e:.[p]}", .{ .v = x, .p = prec - 1 }) catch return "?";
    var pos: usize = 0;
    var neg = false;
    if (sci[0] == '-') {
        neg = true;
        pos = 1;
    }
    const epos = std.mem.indexOfScalar(u8, sci, 'e') orelse return "?";
    const exp = std.fmt.parseInt(i32, sci[epos + 1 ..], 10) catch 0;
    var digits: [64]u8 = undefined;
    var nd: usize = 0;
    for (sci[pos..epos]) |c| {
        if (c != '.') {
            digits[nd] = c;
            nd += 1;
        }
    }
    // Strip trailing zeros of the significant digits (no '#' flag).
    while (nd > 1 and digits[nd - 1] == '0') nd -= 1;
    var w: usize = 0;
    if (neg) {
        buf[w] = '-';
        w += 1;
    }
    const p_i: i32 = @intCast(prec);
    if (exp < -4 or exp >= p_i) {
        buf[w] = digits[0];
        w += 1;
        if (nd > 1) {
            buf[w] = '.';
            w += 1;
            @memcpy(buf[w .. w + nd - 1], digits[1..nd]);
            w += nd - 1;
        }
        const tail = std.fmt.bufPrint(buf[w..], "e{c}{d:0>2}", .{ @as(u8, if (exp < 0) '-' else '+'), @abs(exp) }) catch return "?";
        w += tail.len;
    } else if (exp >= 0) {
        const int_digits: usize = @intCast(exp + 1);
        var k: usize = 0;
        while (k < int_digits) : (k += 1) {
            buf[w] = if (k < nd) digits[k] else '0';
            w += 1;
        }
        if (nd > int_digits) {
            buf[w] = '.';
            w += 1;
            @memcpy(buf[w .. w + nd - int_digits], digits[int_digits..nd]);
            w += nd - int_digits;
        }
    } else {
        buf[w] = '0';
        buf[w + 1] = '.';
        w += 2;
        var z: i32 = exp + 1;
        while (z < 0) : (z += 1) {
            buf[w] = '0';
            w += 1;
        }
        @memcpy(buf[w .. w + nd], digits[0..nd]);
        w += nd;
    }
    return buf[0..w];
}

/// C's `atoi`: optional sign and leading digits.
fn atoi(s: []const u8) i32 {
    var i: usize = 0;
    var neg = false;
    if (i < s.len and (s[i] == '-' or s[i] == '+')) {
        neg = s[i] == '-';
        i += 1;
    }
    var v: i32 = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) v = v *% 10 +% @as(i32, s[i] - '0');
    return if (neg) -v else v;
}

fn countZeros(s: []const u8) usize {
    var n: usize = 0;
    for (s) |c| {
        if (c != '0') break;
        n += 1;
    }
    return n;
}

/// RDKit's `IsClose2` (GETAWAY.cpp): compares the text after the decimal
/// point of the two values as written by a stream (six significant
/// digits); close when equally long and within one in the last digit.
fn isClose2(a: f64, b: f64) bool {
    var ba: [64]u8 = undefined;
    var bb: [64]u8 = undefined;
    const sa = formatG(&ba, a, 6);
    const sb = formatG(&bb, b, 6);
    var ta_buf: [66]u8 = undefined;
    var tb_buf: [66]u8 = undefined;
    // `find('.') + 1` is 0 when there is no point: the whole text.
    const ta_src = if (std.mem.indexOfScalar(u8, sa, '.')) |p| sa[p + 1 ..] else sa;
    const tb_src = if (std.mem.indexOfScalar(u8, sb, '.')) |p| sb[p + 1 ..] else sb;
    @memcpy(ta_buf[0..ta_src.len], ta_src);
    @memcpy(tb_buf[0..tb_src.len], tb_src);
    var ta_len = ta_src.len;
    var tb_len = tb_src.len;
    if (countZeros(ta_buf[0..ta_len]) == countZeros(tb_buf[0..tb_len])) {
        if (ta_len > tb_len) {
            tb_buf[tb_len] = '0';
            tb_len += 1;
        }
        if (ta_len < tb_len) {
            ta_buf[ta_len] = '0';
            ta_len += 1;
        }
    }
    if (ta_len == tb_len) {
        const d = atoi(ta_buf[0..ta_len]) -% atoi(tb_buf[0..tb_len]);
        return @abs(d) < 2;
    }
    return false;
}

/// RDKit's `clusterArray2`: group sizes of the descending sorted values.
/// Faithful to the original, including how it counts runs of equal values
/// more than once.
fn clusterArray2(allocator: Allocator, values: []const f64, store: *std.ArrayList(f64)) Allocator.Error!void {
    const b = try allocator.dupe(f64, values);
    defer allocator.free(b);
    std.mem.sort(f64, b, {}, std.sort.desc(f64));
    var head: usize = 0;
    var count: f64 = 0;
    while (head < b.len) {
        const dk = b[head];
        head += 1;
        count += 1;
        if (head == b.len) try store.append(allocator, count);
        var i: usize = 0;
        while (i < b.len - head) : (i += 1) {
            if (isClose2(dk, b[head + i])) {
                count += 1;
            } else {
                try store.append(allocator, count);
                head += i;
                count = 0;
                break;
            }
            if (i == b.len - head - 1) {
                try store.append(allocator, count);
                head += 1;
                count = 0;
            }
        }
    }
}

/// `CalcGETAWAY`: 273 GETAWAY descriptors (geometry, topology and atom
/// weights) from the leverage matrix of the centred coordinates.
/// `precision` is the number of significant digits of the leverages that
/// ITH and ISH compare (RDKit's default is 2).
pub fn getaway(allocator: Allocator, mol: *const Mol, precision: u32, out: *[getaway_len]f64) Error!void {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    // Nothing to describe, and no eigenvalue to take below.
    if (n == 0) {
        @memset(out, 0);
        return;
    }
    var weights = try Weights.init(allocator, mol);
    defer weights.deinit();

    // Leverage matrix H = X (X'X)^+ X' of the centred coordinates; the
    // pseudo-inverse drops singular values below 1e-3.
    var mean: Coord = .{ 0, 0, 0 };
    for (coords) |p| {
        for (0..3) |a| mean[a] += p[a];
    }
    for (0..3) |a| mean[a] /= @as(f64, @floatFromInt(n));
    const xc = try allocator.alloc(Coord, n);
    defer allocator.free(xc);
    for (coords, 0..) |p, j| xc[j] = .{ p[0] - mean[0], p[1] - mean[1], p[2] - mean[2] };
    var c: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (xc) |p| {
        for (0..3) |a| {
            for (0..3) |b| c[a][b] += p[a] * p[b];
        }
    }
    const eig = small_eigen.symmetric(3, c);
    var pinv: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |k| {
        const sv = @abs(eig.values[k]);
        if (sv > 1.0e-3) {
            for (0..3) |a| {
                for (0..3) |b| pinv[a][b] += eig.vectors[a][k] * (1.0 / sv) * eig.vectors[b][k];
            }
        }
    }
    const h = try allocator.alloc(f64, n * n);
    defer allocator.free(h);
    {
        const t = try allocator.alloc(Coord, n); // X P
        defer allocator.free(t);
        for (xc, 0..) |p, j| {
            for (0..3) |b| t[j][b] = p[0] * pinv[0][b] + p[1] * pinv[1][b] + p[2] * pinv[2][b];
        }
        for (0..n) |i| {
            for (0..n) |j| h[i * n + j] = t[i][0] * xc[j][0] + t[i][1] * xc[j][1] + t[i][2] * xc[j][2];
        }
    }

    const dm = try distances3d(allocator, coords);
    defer allocator.free(dm);
    const r = try allocator.alloc(f64, n * n);
    defer allocator.free(r);
    @memset(r, 0);
    for (0..n -| 1) |i| {
        for (i + 1..n) |j| {
            const v = @sqrt(h[i * n + i] * h[j * n + j]) / dm[i * n + j];
            r[i * n + j] = v;
            r[j * n + i] = v;
        }
    }
    const topo = try topologicalDistances(allocator, mol);
    defer allocator.free(topo);

    // Leverages of the heavy atoms: ITH and ISH.
    var heavy_lev: std.ArrayList(f64) = .empty;
    defer heavy_lev.deinit(allocator);
    for (mol.atoms.items, 0..) |atom, i| {
        if (atom.atomic_num > 1) {
            var buf: [64]u8 = undefined;
            const text = formatG(&buf, h[i * n + i], precision);
            try heavy_lev.append(allocator, std.fmt.parseFloat(f64, text) catch std.math.nan(f64));
        }
    }
    var clus: std.ArrayList(f64) = .empty;
    defer clus.deinit(allocator);
    try clusterArray2(allocator, heavy_lev.items, &clus);
    const num_heavy: f64 = @floatFromInt(heavy_lev.items.len);
    const ith0 = num_heavy * libm.log(num_heavy) / libm.log(2.0);
    var ith = ith0;
    for (clus.items) |cl| ith -= cl * libm.log(cl) / libm.log(2.0);
    out[0] = round3(ith);
    out[1] = round3(ith / ith0);

    const pbf = descriptors3d.pbf(mol, coords);
    const dim: f64 = if (pbf < 1.0e-5) 2.0 else 3.0;
    var hic: f64 = 0;
    for (0..n) |i| {
        const hii = h[i * n + i];
        hic -= hii / dim * libm.log(hii / dim) / libm.log(2.0);
    }
    out[2] = round3(hic);
    var hgm: f64 = 1.0;
    for (0..n) |i| hgm = hgm * h[i * n + i];
    hgm = 100.0 * libm.pow(hgm, 1.0 / @as(f64, @floatFromInt(n)));
    out[3] = round3(hgm);

    const vsr = try allocator.alloc(f64, n);
    defer allocator.free(vsr);
    var rsum: f64 = 0;
    for (0..n) |i| {
        var s: f64 = 0;
        for (0..n) |j| s += r[i * n + j];
        vsr[i] = s;
        rsum += s;
    }
    const rars = rsum / @as(f64, @floatFromInt(n));
    var rcon: f64 = 0;
    for (0..n -| 1) |i| {
        for (i + 1..n) |j| {
            if (topo[i * n + j] == 1) rcon += @sqrt(vsr[i] * vsr[j]);
        }
    }
    // Largest singular value of R, a symmetric matrix: the largest absolute
    // eigenvalue.
    const rcopy = try allocator.dupe(f64, r);
    defer allocator.free(rcopy);
    const ev = try allocator.alloc(f64, n);
    defer allocator.free(ev);
    // Atoms on one point put infinities into R, which has no eigenvalues
    // then: that is not a lack of memory.
    const reig = if (eigen.symmetric(allocator, rcopy, n, ev, false)) |_|
        @max(@abs(ev[0]), @abs(ev[n - 1]))
    else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NoConvergence => std.math.nan(f64),
    };

    const sets = [7][]const f64{ weights.u, weights.m, weights.v, weights.e, weights.p, weights.i, weights.s };
    var hats_k: [7][9]f64 = undefined;
    var h_k: [7][9]f64 = undefined;
    var r_k: [7][8]f64 = undefined;
    var r_p: [7][8]f64 = undefined;
    var hats_t: [7]f64 = @splat(0);
    var h_t: [7]f64 = @splat(0);
    var r_t: [7]f64 = @splat(0);
    for (0..7) |t| {
        hats_k[t] = @as([9]f64, @splat(0));
        h_k[t] = @as([9]f64, @splat(0));
        r_k[t] = @as([8]f64, @splat(0));
        r_p[t] = @as([8]f64, @splat(0));
    }

    // Distance 0: the atoms themselves, where the leverage is positive.
    for (0..7) |t| {
        const w = sets[t];
        for (0..n) |j| {
            const hjj = h[j * n + j];
            if (hjj > 0) {
                hats_k[t][0] += w[j] * hjj * w[j] * hjj;
                h_k[t][0] += w[j] * hjj * w[j];
            }
        }
    }

    // Distances 1 to 8 one by one, in atom order within each; the longer
    // ones in increasing order of distance, as RDKit visits them.
    var long_distances: std.ArrayList(i64) = .empty;
    defer long_distances.deinit(allocator);
    for (0..n -| 1) |j| {
        for (j + 1..n) |k| {
            const d: i64 = @intFromFloat(topo[j * n + k]);
            if (d >= 9) {
                var seen = false;
                for (long_distances.items) |x| {
                    if (x == d) seen = true;
                }
                if (!seen) try long_distances.append(allocator, d);
            }
        }
    }
    std.mem.sort(i64, long_distances.items, {}, std.sort.asc(i64));

    for (1..9) |d| {
        for (0..7) |t| {
            const w = sets[t];
            var hats: f64 = 0;
            var h0: f64 = 0;
            var r0: f64 = 0;
            var rmax: f64 = 0;
            for (0..n -| 1) |j| {
                for (j + 1..n) |k| {
                    if (topo[j * n + k] != @as(f64, @floatFromInt(d))) continue;
                    hats += w[j] * h[j * n + j] * w[k] * h[k * n + k];
                    if (h[j * n + k] > 0) h0 += w[j] * h[j * n + k] * w[k];
                    const tmp = w[j] * r[j * n + k] * w[k];
                    r0 += tmp;
                    if (tmp > rmax) rmax = tmp;
                }
            }
            hats_k[t][d] = hats;
            h_k[t][d] = h0;
            r_k[t][d - 1] = r0;
            r_p[t][d - 1] = rmax;
        }
    }
    for (long_distances.items) |d| {
        for (0..7) |t| {
            const w = sets[t];
            for (0..n -| 1) |j| {
                for (j + 1..n) |k| {
                    if (@as(i64, @intFromFloat(topo[j * n + k])) != d) continue;
                    hats_t[t] += 2 * (w[j] * h[j * n + j] * w[k] * h[k * n + k]);
                    if (h[j * n + k] > 0) h_t[t] += 2 * (w[j] * h[j * n + k] * w[k]);
                    r_t[t] += 2 * (w[j] * r[j * n + k] * w[k]);
                }
            }
        }
    }

    for (0..7) |t| {
        var hats_total = hats_k[t][0] + hats_t[t];
        var h_total = h_k[t][0] + h_t[t];
        for (1..9) |ii| {
            hats_total += 2 * hats_k[t][ii];
            h_total += 2.0 * h_k[t][ii];
        }
        var rt: f64 = 0;
        var rtm: f64 = 0;
        for (0..8) |ii| {
            rt += 2.0 * r_k[t][ii];
            if (r_p[t][ii] > rtm) rtm = r_p[t][ii];
        }
        const b = 4 + 20 * t;
        for (0..9) |i| {
            out[b + i] = round3(h_k[t][i]);
            out[b + 10 + i] = round3(hats_k[t][i]);
        }
        out[b + 9] = round3(h_total);
        out[b + 19] = round3(hats_total);
        const rb = 147 + 18 * t;
        for (0..8) |i| {
            out[rb + i] = round3(r_k[t][i]);
            out[rb + 9 + i] = round3(r_p[t][i]);
        }
        out[rb + 8] = round3(rt + r_t[t]);
        out[rb + 17] = round3(rtm);
    }
    out[144] = round3(rcon);
    out[145] = round3(rars);
    out[146] = round3(reig);
}

// ---------------------------------------------------------------- Coulomb

/// `CalcCoulombMat`: Z_i Z_j / r_ij off the diagonal and 0.5 Z_i^2.4 on
/// it, row-major `n` x `n`. The caller frees the result.
pub fn coulombMatrix(allocator: Allocator, mol: *const Mol) Error![]f64 {
    const coords = mol.coords orelse return error.NoCoordinates;
    const n = coords.len;
    const m = try allocator.alloc(f64, n * n);
    errdefer allocator.free(m);
    const d = try distances3d(allocator, coords);
    defer allocator.free(d);
    for (0..n) |i| {
        const zi: f64 = @floatFromInt(mol.atoms.items[i].atomic_num);
        m[i * n + i] = 0.5 * libm.pow(zi, 2.4);
        for (0..i) |j| {
            const zj: f64 = @floatFromInt(mol.atoms.items[j].atomic_num);
            const v = zi * zj / d[i * n + j];
            m[i * n + j] = v;
            m[j * n + i] = v;
        }
    }
    return m;
}

// ---------------------------------------------------------------- tests

const testing = std.testing;
const root = @import("root.zig");

fn methane() !Mol {
    var m = try root.parseSmiles(testing.allocator, "C([H])([H])([H])[H]", .{ .remove_hs = false });
    errdefer m.deinit();
    const a: f64 = 0.629;
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ a, a, a }, .{ a, -a, -a }, .{ -a, a, -a }, .{ -a, -a, a } }, true);
    return m;
}

test "formatG follows C's %g" {
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("0.12", formatG(&buf, 0.12345, 2));
    try testing.expectEqualStrings("0.12", formatG(&buf, 0.123456789, 6)[0..4]);
    try testing.expectEqualStrings("0.123457", formatG(&buf, 0.123456789, 6));
    try testing.expectEqualStrings("9.8e-05", formatG(&buf, 9.8e-5, 6));
    try testing.expectEqualStrings("1", formatG(&buf, 1.0, 6));
    try testing.expectEqualStrings("100000", formatG(&buf, 100000.0, 6));
    try testing.expectEqualStrings("1e+06", formatG(&buf, 1000000.0, 6));
    try testing.expectEqualStrings("-0.5", formatG(&buf, -0.5, 6));
    try testing.expectEqualStrings("0", formatG(&buf, 0.0, 6));
    try testing.expectEqualStrings("0.0094", formatG(&buf, 0.00942, 2));
    try testing.expectEqualStrings("12", formatG(&buf, 12.3, 2));
    try testing.expectEqualStrings("1.2e+02", formatG(&buf, 123.0, 2));
    // Any precision: more than 17 digits read back as the same double.
    for ([_]u32{ 17, 18, 40, 400, std.math.maxInt(u32) }) |p| {
        for ([_]f64{ 0.1, -1.0 / 3.0, 1e-300, 1.7976931348623157e308, 4.9e-324 }) |x| {
            try testing.expectEqual(x, try std.fmt.parseFloat(f64, formatG(&buf, x, p)));
        }
    }
}

test "IsClose2 compares the last digit" {
    try testing.expect(isClose2(0.12, 0.13));
    try testing.expect(!isClose2(0.12, 0.14));
    try testing.expect(!isClose2(0.099, 0.1));
    try testing.expect(isClose2(0.5, 0.5));
}

test "i-state of methane" {
    var m = try methane();
    defer m.deinit();
    var s: [5]f64 = undefined;
    iState(&m, &s);
    // C: Zv 4 - 4 H, degree 4 - 4 = 0: hydrogens count as neighbours, so d = 0 and the state stays 1.
    try testing.expectEqual(@as(f64, 1.0), s[0]);
    try testing.expectEqual(@as(f64, 1.0), s[1]);
}

test "methane is symmetric in every vector" {
    var m = try methane();
    defer m.deinit();
    var ac: [autocorr3d_len]f64 = undefined;
    try autocorr3d(testing.allocator, &m, &ac);
    // TDB01u: 4 C-H bonds, both orders, d = 1.0893 (a * sqrt 3), over 5 * 4.
    try testing.expectApproxEqAbs(round3(2 * 4 * 0.629 * @sqrt(3.0) / 20.0), ac[0], 1e-9);
    var wh: [whim_len]f64 = undefined;
    try whim(testing.allocator, &m, whim_default_threshold, &wh);
    // Spherical top: equal axes, P1 = P2 = 1/3 for the unit weights.
    try testing.expectApproxEqAbs(@as(f64, 0.333), wh[3], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.333), wh[4], 1e-9);
    var rd: [rdf_len]f64 = undefined;
    try rdf(testing.allocator, &m, &rd);
    var mo: [morse_len]f64 = undefined;
    try morse(testing.allocator, &m, &mo);
    // Ten pairs: the first MoRSE term (s = 0) counts them.
    try testing.expectEqual(@as(f64, 10.0), mo[0]);
    var ga: [getaway_len]f64 = undefined;
    try getaway(testing.allocator, &m, 2, &ga);
    // The carbon sits at the centroid: zero leverage, so HGM is 0 and ITH
    // counts the one heavy atom.
    try testing.expectEqual(@as(f64, 0), ga[3]);
    try testing.expectEqual(@as(f64, 0), ga[0]);
}

/// Acetamide with RDKit's ETKDG coordinates (written to a Mol block, so
/// four decimals); the expected values are RDKit 2026.09.2's on them.
pub fn acetamide() !Mol {
    var m = try root.parseSmiles(testing.allocator, "CC(=O)N", .{});
    errdefer m.deinit();
    try hydrogens_mod.addHs(&m);
    try m.setCoords(&.{
        .{ -1.1198, 0.0544, -0.1149 }, .{ 0.1963, -0.1372, 0.5363 },   .{ 0.3579, -0.4318, 1.7318 },
        .{ 1.3706, 0.027, -0.2623 },   .{ -0.9819, -0.0426, -1.2083 }, .{ -1.4785, 1.0617, 0.1251 },
        .{ -1.8508, -0.6906, 0.2584 }, .{ 2.2474, 0.2335, 0.2284 },    .{ 1.2588, -0.0743, -1.2946 },
    }, true);
    return m;
}
const hydrogens_mod = @import("hydrogens.zig");

test "vectors of acetamide agree with RDKit" {
    var m = try acetamide();
    defer m.deinit();
    const tol = 1e-9;
    var ac: [autocorr3d_len]f64 = undefined;
    try autocorr3d(testing.allocator, &m, &ac);
    for ([_][2]f64{ .{ 0, 0.265 }, .{ 1, 0.695 }, .{ 40, 0.13 }, .{ 70, 0.168 } }) |c| try testing.expectApproxEqAbs(c[1], ac[@intFromFloat(c[0])], tol);
    var rd: [rdf_len]f64 = undefined;
    try rdf(testing.allocator, &m, &rd);
    for ([_][2]f64{ .{ 0, 2.798 }, .{ 1, 1.575 }, .{ 150, 3.998 } }) |c| try testing.expectApproxEqAbs(c[1], rd[@intFromFloat(c[0])], tol);
    var mo: [morse_len]f64 = undefined;
    try morse(testing.allocator, &m, &mo);
    for ([_][2]f64{ .{ 0, 36 }, .{ 1, 11.696 }, .{ 9, -0.325 }, .{ 100, -0.771 } }) |c| try testing.expectApproxEqAbs(c[1], mo[@intFromFloat(c[0])], tol);
    var wh: [whim_len]f64 = undefined;
    try whim(testing.allocator, &m, whim_default_threshold, &wh);
    for ([_][2]f64{ .{ 0, 1.835 }, .{ 1, 0.748 }, .{ 25, 0.617 }, .{ 77, 2.78 } }) |c| try testing.expectApproxEqAbs(c[1], wh[@intFromFloat(c[0])], tol);
    var ga: [getaway_len]f64 = undefined;
    try getaway(testing.allocator, &m, 2, &ga);
    for ([_][2]f64{ .{ 0, 8 }, .{ 25, 0.267 }, .{ 77, 1.657 }, .{ 143, 41.74 }, .{ 146, 1.097 }, .{ 150, 0.751 } }) |c| try testing.expectApproxEqAbs(c[1], ga[@intFromFloat(c[0])], tol);
}

test "Coulomb matrix" {
    var m = try methane();
    defer m.deinit();
    const c = try coulombMatrix(testing.allocator, &m);
    defer testing.allocator.free(c);
    try testing.expectApproxEqAbs(0.5 * libm.pow(6.0, 2.4), c[0], 1e-12);
    try testing.expectApproxEqAbs(6.0 / (0.629 * @sqrt(3.0)), c[1], 1e-12);
    try testing.expectEqual(c[1], c[5]);
}
