//! Electrotopological state (Hall, Mohney and Kier, J. Chem. Inf. Comput.
//! Sci. 31, 76-81, 1991) as RDKit computes it in `Chem/EState/EState.py`,
//! and the hybrid E-state/VSA descriptors of `Chem/EState/EState_VSA.py`
//! (`EState_VSA1` to `11`, `VSA_EState1` to `10`).
//!
//! The molecule is taken as it is: hydrogens are the counts on each atom,
//! the degree is the number of neighbours in the graph. Distances are
//! topological (bond counts); atoms of different fragments do not interact.
//!
//! `mordred/estate.zig` has the E-state atom types of mordred, which use the
//! same indices through its own context; this module is RDKit's standalone
//! version.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const surface = @import("surface.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// `GetPrincipleQuantumNumber`.
pub fn principalQuantumNumber(atomic_num: u8) f64 {
    if (atomic_num <= 2) return 1;
    if (atomic_num <= 10) return 2;
    if (atomic_num <= 18) return 3;
    if (atomic_num <= 36) return 4;
    if (atomic_num <= 54) return 5;
    if (atomic_num <= 86) return 6;
    return 7;
}

/// The E-state index of every atom (`EStateIndices`). The caller frees the
/// result.
pub fn indices(allocator: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n = mol.numAtoms();
    const is = try allocator.alloc(f64, n);
    errdefer allocator.free(is);
    for (mol.atoms.items, is, 0..) |a, *out, i| {
        const d = mol.degree(@intCast(i));
        if (d == 0) {
            out.* = 0;
            continue;
        }
        const dv = @as(f64, @floatFromInt(element.outerElectrons(a.atomic_num))) -
            @as(f64, @floatFromInt(a.totalHs()));
        const pqn = principalQuantumNumber(a.atomic_num);
        out.* = (4.0 / (pqn * pqn) * dv + 1) / @as(f64, @floatFromInt(d));
    }

    // Breadth-first distances from every atom, one row at a time.
    const accum = try allocator.alloc(f64, n);
    defer allocator.free(accum);
    @memset(accum, 0);
    const unreached = std.math.maxInt(u32);
    const dist = try allocator.alloc(u32, n);
    defer allocator.free(dist);
    const queue = try allocator.alloc(AtomIdx, n);
    defer allocator.free(queue);
    for (0..n) |i| {
        @memset(dist, unreached);
        dist[i] = 0;
        queue[0] = @intCast(i);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const u = queue[head];
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (dist[v] != unreached) continue;
                dist[v] = dist[u] + 1;
                queue[tail] = v;
                tail += 1;
            }
        }
        for (i + 1..n) |j| {
            if (dist[j] == unreached) continue;
            const p: f64 = @floatFromInt(dist[j] + 1);
            const tmp = (is[i] - is[j]) / (p * p);
            accum[i] += tmp;
            accum[j] -= tmp;
        }
    }
    for (is, accum) |*s, a| s.* += a;
    return is;
}

/// `EState_VSA` bins (`estateBins`).
pub const estate_bins = [10]f64{ -0.390, 0.290, 0.717, 1.165, 1.540, 1.807, 2.05, 4.69, 9.17, 15.0 };
/// `VSA_EState` bins (`vsaBins`).
pub const vsa_bins = [9]f64{ 4.78, 5.00, 5.410, 5.740, 6.00, 6.07, 6.45, 7.00, 11.0 };

/// Python's `bisect.bisect_right`; NaN ends up past the last edge.
fn bisectRight(bins: []const f64, x: f64) usize {
    var k: usize = 0;
    while (k < bins.len and !(x < bins[k])) k += 1;
    return k;
}

pub const Vsa = struct {
    /// `EState_VSA1` to `EState_VSA11`: the Labute contributions summed by
    /// the E-state of the atom.
    estate_vsa: [estate_bins.len + 1]f64,
    /// `VSA_EState1` to `VSA_EState10`: the E-states summed by the Labute
    /// contribution of the atom.
    vsa_estate: [vsa_bins.len + 1]f64,
};

/// Both hybrid families from the E-state indices and the Labute
/// contributions of the atoms.
pub fn vsa(estate: []const f64, labute_atoms: []const f64) Vsa {
    var out: Vsa = .{
        .estate_vsa = @as([estate_bins.len + 1]f64, @splat(0)),
        .vsa_estate = @as([vsa_bins.len + 1]f64, @splat(0)),
    };
    for (estate, labute_atoms) |e, v| {
        out.estate_vsa[bisectRight(&estate_bins, e)] += v;
        out.vsa_estate[bisectRight(&vsa_bins, v)] += e;
    }
    return out;
}

/// `MaxEStateIndex`, `MinEStateIndex`, `MaxAbsEStateIndex` and
/// `MinAbsEStateIndex`; NaN for a molecule without atoms (RDKit raises).
pub const Extremes = struct { max: f64, min: f64, max_abs: f64, min_abs: f64 };

pub fn extremes(estate: []const f64) Extremes {
    if (estate.len == 0) {
        const nan = std.math.nan(f64);
        return .{ .max = nan, .min = nan, .max_abs = nan, .min_abs = nan };
    }
    var r: Extremes = .{
        .max = -std.math.inf(f64),
        .min = std.math.inf(f64),
        .max_abs = -std.math.inf(f64),
        .min_abs = std.math.inf(f64),
    };
    for (estate) |e| {
        r.max = @max(r.max, e);
        r.min = @min(r.min, e);
        r.max_abs = @max(r.max_abs, @abs(e));
        r.min_abs = @min(r.min_abs, @abs(e));
    }
    return r;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "E-state indices of butane and ethanol" {
    // Butane: the ends and the middles agree, and the perturbations cancel.
    var butane = try parseSmiles(testing.allocator, "CCCC", .{});
    defer butane.deinit();
    const e = try indices(testing.allocator, &butane);
    defer testing.allocator.free(e);
    try testing.expectApproxEqAbs(e[0], e[3], 1e-12);
    try testing.expectApproxEqAbs(e[1], e[2], 1e-12);
    const ex = extremes(e);
    try testing.expectEqual(e[0], ex.max);
    try testing.expectEqual(e[1], ex.min);

    // Ethanol, EStateIndices of RDKit 2026.09.2.
    var ethanol = try parseSmiles(testing.allocator, "CCO", .{});
    defer ethanol.deinit();
    const f = try indices(testing.allocator, &ethanol);
    defer testing.allocator.free(f);
    try testing.expectApproxEqAbs(@as(f64, 1.6805555555555556), f[0], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.25), f[1], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 7.569444444444445), f[2], 1e-9);
}
