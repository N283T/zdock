//! Gasteiger-Marsili partial charges (RDKit `ComputeGasteigerCharges`;
//! J. Gasteiger and M. Marsili, Tetrahedron 36 (1980) 3219).
//!
//! A port of `PartialCharges/GasteigerCharges.cpp` with the default of 12
//! iterations. Hydrogens that are counts on their atom take part through
//! the charge shift to and from that atom, as in RDKit. Formal charges in a
//! conjugated system are first shared out between atoms of one element.
//! Atoms without parameters (an unusual element or hybridization) get the
//! all-zero parameters of RDKit's default entry, which makes their charge
//! and that of their neighbours NaN, as it does in RDKit.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const stereo = @import("stereo.zig");
const topological = @import("topological.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// The three parameters of the energy polynomial of an atom state:
/// `a + b q + c q^2` (`GasteigerParams.cpp`).
const Params = [3]f64;

/// Parameters of hydrogen.
const hydrogen_params: Params = .{ 7.17, 6.24, -0.56 };
const ion_x_hydrogen: f64 = 20.02;
const damp_scale: f64 = 0.5;
const initial_damp: f64 = 0.5;
const iterations = 12;

const Mode = enum { sp3, sp2, sp, so, so2, other };

/// Parameters for an element and mode, null when the table has none.
fn lookUp(atomic_num: u8, mode: Mode) ?Params {
    return switch (atomic_num) {
        1 => if (mode == .other) hydrogen_params else null,
        6 => switch (mode) {
            .sp3 => .{ 7.98, 9.18, 1.88 },
            .sp2 => .{ 8.79, 9.32, 1.51 },
            .sp => .{ 10.39, 9.45, 0.73 },
            else => null,
        },
        7 => switch (mode) {
            .sp3 => .{ 11.54, 10.82, 1.36 },
            .sp2 => .{ 12.87, 11.15, 0.85 },
            .sp => .{ 15.68, 11.7, -0.27 },
            else => null,
        },
        8 => switch (mode) {
            .sp3 => .{ 14.18, 12.92, 1.39 },
            .sp2 => .{ 17.07, 13.79, 0.47 },
            else => null,
        },
        9 => if (mode == .sp3) .{ 14.66, 13.85, 2.31 } else null,
        17 => if (mode == .sp3) .{ 11.00, 9.69, 1.35 } else null,
        35 => if (mode == .sp3) .{ 10.08, 8.47, 1.16 } else null,
        53 => if (mode == .sp3) .{ 9.9, 7.96, 0.96 } else null,
        16 => switch (mode) {
            .sp3, .so => .{ 10.14, 9.13, 1.38 },
            .so2 => .{ 12.00, 10.81, 1.20 },
            .sp2 => .{ 10.88, 9.49, 1.33 },
            else => null,
        },
        15 => switch (mode) {
            .sp3 => .{ 8.90, 8.24, 0.96 },
            .sp2 => .{ 9.665, 8.530, 0.735 },
            else => null,
        },
        14 => switch (mode) {
            .sp3 => .{ 7.300, 6.567, 0.657 },
            .sp2 => .{ 7.905, 6.748, 0.443 },
            .sp => .{ 9.065, 7.027, -0.002 },
            else => null,
        },
        5 => switch (mode) {
            .sp3 => .{ 5.980, 6.820, 1.605 },
            .sp2 => .{ 6.420, 6.807, 1.322 },
            else => null,
        },
        4 => switch (mode) {
            .sp3 => .{ 3.845, 6.755, 3.165 },
            .sp2 => .{ 4.005, 6.725, 3.035 },
            else => null,
        },
        12 => switch (mode) {
            .sp2 => .{ 3.565, 5.572, 2.197 },
            .sp3 => .{ 3.300, 5.587, 2.447 },
            .sp => .{ 4.040, 5.472, 1.823 },
            else => null,
        },
        13 => switch (mode) {
            .sp3 => .{ 5.375, 4.953, 0.867 },
            .sp2 => .{ 5.795, 5.020, 0.695 },
            else => null,
        },
        else => null,
    };
}

/// RDKit's choice of mode: the hybridization, and for atoms without a
/// usable one, hydrogen as "*" and sulfur by its oxygen neighbours.
fn modeOf(mol: *const Mol, idx: AtomIdx, hybridization: i8) Mode {
    switch (hybridization) {
        3 => return .sp3,
        2 => return .sp2,
        1 => return .sp,
        else => {},
    }
    const a = mol.atoms.items[idx];
    if (a.atomic_num == 1) return .other;
    if (a.atomic_num == 16) {
        var oxygens: u32 = 0;
        for (mol.bondsOf(idx)) |bi| {
            if (mol.atoms.items[mol.neighbor(idx, bi)].atomic_num == 8) oxygens += 1;
        }
        return switch (oxygens) {
            2 => .so2,
            1 => .so,
            else => .sp3,
        };
    }
    return .other;
}

/// `splitChargeConjugated`: a formal charge on an atom in a conjugated
/// system is shared out over the atoms of that element one conjugated bond
/// pair away.
fn splitChargeConjugated(allocator: Allocator, mol: *const Mol, conjugated: []const bool, q: []f64) Allocator.Error!void {
    var marker: std.ArrayList(AtomIdx) = .empty;
    defer marker.deinit(allocator);
    for (mol.atoms.items, 0..) |at, i| {
        const aix: AtomIdx = @intCast(i);
        var formal: f64 = @floatFromInt(at.formal_charge);
        marker.clearRetainingCapacity();
        if (@abs(formal) > std.math.floatEps(f64) and @abs(q[aix]) < std.math.floatEps(f64)) {
            try marker.append(allocator, aix);
            for (mol.bondsOf(aix)) |b1| {
                if (!conjugated[b1]) continue;
                const aax = mol.neighbor(aix, b1);
                for (mol.bondsOf(aax)) |b2| {
                    if (b1 == b2 or !conjugated[b2]) continue;
                    const yax = mol.neighbor(aax, b2);
                    if (at.atomic_num == mol.atoms.items[yax].atomic_num) {
                        formal += @as(f64, @floatFromInt(mol.atoms.items[yax].formal_charge));
                        try marker.append(allocator, yax);
                    }
                }
            }
            const share = formal / @as(f64, @floatFromInt(marker.items.len));
            for (marker.items) |m| q[m] = share;
        }
    }
}

/// Whether the table has parameters for every atom of a sanitized
/// molecule in the mode `charges` uses for it. RDKit's
/// `computeGasteigerCharges` with `throwOnParamFailure` raises when not;
/// without it, as `charges`, such an atom gets zeros.
pub fn hasAllParams(allocator: Allocator, mol: *const Mol) Allocator.Error!bool {
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);
    for (mol.atoms.items, 0..) |a, i| {
        const hyb = topological.hybridization(mol, conjugated, @intCast(i));
        if (lookUp(a.atomic_num, modeOf(mol, @intCast(i), hyb)) == null) return false;
    }
    return true;
}

/// Gasteiger charges of the heavy atoms of a sanitized molecule, one per
/// atom, after 12 iterations (`ComputeGasteigerCharges` defaults). The
/// charge of the hydrogens counted on an atom is not part of it. The caller
/// frees the result.
pub fn charges(allocator: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const h_charge = try allocator.alloc(f64, mol.numAtoms());
    defer allocator.free(h_charge);
    return chargesAndHydrogens(allocator, mol, h_charge);
}

/// `charges`, also filling `h_charge` (one entry per atom) with the summed
/// charge of the hydrogens counted on each atom (RDKit's
/// `_GasteigerHCharge`).
pub fn chargesAndHydrogens(allocator: Allocator, mol: *const Mol, h_charge: []f64) Allocator.Error![]f64 {
    const n = mol.numAtoms();
    std.debug.assert(h_charge.len == n);
    const q = try allocator.alloc(f64, n);
    errdefer allocator.free(q);
    @memset(q, 0);
    const scratch = try allocator.alloc(f64, 2 * n);
    defer allocator.free(scratch);
    const ion_x = scratch[0..n];
    const energy = scratch[n .. 2 * n];
    @memset(h_charge, 0);
    @memset(ion_x, 0);
    @memset(energy, 0);
    const params = try allocator.alloc(Params, n);
    defer allocator.free(params);
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);

    try splitChargeConjugated(allocator, mol, conjugated, q);

    const zeros: Params = .{ 0, 0, 0 };
    for (mol.atoms.items, 0..) |a, i| {
        const hyb = topological.hybridization(mol, conjugated, @intCast(i));
        params[i] = lookUp(a.atomic_num, modeOf(mol, @intCast(i), hyb)) orelse zeros;
        ion_x[i] = if (a.atomic_num == 1) ion_x_hydrogen else params[i][0] + params[i][1] + params[i][2];
    }

    // The products and sums are fused (`@mulAdd`) where a C++ compiler that
    // contracts floating-point expressions (clang's default) fuses RDKit's:
    // the charges are then RDKit's to the last bit, which decides which of
    // two equivalent atoms counts as the most charged (mordred's RNCS and
    // RPCS). Unfused, about a quarter of the charges differ in the last
    // place.
    var damp: f64 = initial_damp;
    for (0..iterations) |_| {
        for (0..n) |i| energy[i] = @mulAdd(f64, q[i], @mulAdd(f64, params[i][2], q[i], params[i][1]), params[i][0]);
        for (mol.atoms.items, 0..) |a, i| {
            const aix: AtomIdx = @intCast(i);
            var dq: f64 = 0;
            for (mol.bondsOf(aix)) |bi| {
                const nbr = mol.neighbor(aix, bi);
                const dx = energy[nbr] - energy[aix];
                const sgn: f64 = if (dx < 0.0) 0 else 1;
                dq += dx / ((sgn * (ion_x[aix] - ion_x[nbr])) + ion_x[nbr]);
            }
            // The hydrogens counted on the atom, which connect to nothing
            // else and so are updated together.
            const n_hs = a.totalHs();
            if (n_hs > 0) {
                const hs: f64 = @floatFromInt(n_hs);
                const q_hs = h_charge[aix] / hs;
                const enr = @mulAdd(f64, q_hs, @mulAdd(f64, hydrogen_params[2], q_hs, hydrogen_params[1]), hydrogen_params[0]);
                const dx = enr - energy[aix];
                const sgn: f64 = if (dx < 0.0) 0 else 1;
                const dq_h = dx / ((sgn * (ion_x[aix] - ion_x_hydrogen)) + ion_x_hydrogen);
                dq = @mulAdd(f64, hs, dq_h, dq);
                h_charge[aix] = @mulAdd(f64, -(hs * dq_h), damp, h_charge[aix]);
            }
            q[aix] = @mulAdd(f64, damp, dq, q[aix]);
        }
        damp *= damp_scale;
    }
    return q;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectCharges(smiles: []const u8, expected: []const f64) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const got = try charges(testing.allocator, &m);
    defer testing.allocator.free(got);
    try testing.expectEqual(expected.len, got.len);
    for (expected, got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-10);
}

// rdPartialCharges.ComputeGasteigerCharges, RDKit 2026.09.2.
const cases = [_]struct { []const u8, []const f64 }{
    // BEGIN
    .{ "CCO", &.{ -0.04183848615477238, 0.040220581749086416, -0.3966637147812598 } },
    .{ "CC(=O)Oc1ccccc1C(=O)O", &.{ 0.034389027346495966, 0.30754918369195744, -0.25216467802823983, -0.4258032245136218, 0.14488032343492122, -0.01827078196669841, -0.05850689106118347, -0.06113461324230246, -0.0438697898793592, 0.10217175308712857, 0.33900378687731025, -0.2462373342824576, -0.4775395271554559 } },
    .{ "C[N+](C)(C)C", &.{ 0.06746072022008485, -0.3333510191671373, 0.06746072022008485, 0.06746072022008485, 0.06746072022008485 } },
    .{ "CC(=O)[O-]", &.{ -0.02496536893238246, 0.038278598921139766, -0.5504770280073037, -0.5504770280073037 } },
    .{ "NC(=[NH2+])c1ccccc1", &.{ -0.2870402722363663, 0.270171173915778, -0.2870402722363663, 0.06272829297613325, -0.046778139556846926, -0.06136648795468343, -0.062215913427421096, -0.06136648795468343, -0.046778139556846926 } },
    .{ "c1ccc2[nH]ccc2c1", &.{ -0.061519367462107837, -0.06015925310155525, -0.03801366779938736, 0.04533934729771151, -0.3611762912891017, 0.0016848125718519314, -0.03679112591387422, -0.0006550537532633698, -0.05284293183341588 } },
    .{ "CS(=O)(=O)N", &.{ 0.05275788715962957, 0.20568094766963493, -0.2129552085199291, -0.2129552085199291, -0.2289698205422251 } },
    .{ "O=S(C)C", &.{ -0.2601579626577377, 0.014804214088221839, 0.011644363018606118, 0.011644363018606118 } },
    .{ "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", &.{ -0.30262816829351175, 0.46917068506123877, -0.22833215650584604, -0.30262816829351175, -0.28429148802628446, 0.08757558920822377, 0.11274929462102404, -0.34657229553904195, 0.16536102020652907, -0.2852884077906604, 0.09942015168851993, -0.23092832910918315, 0.1497886167536756, 0.15462261618094483, -0.3817311583572804, -0.21735363229602273, 0.1199262558857275, -0.2164321071827863, 0.1671385059511591, 0.12767716828656384, -0.3855677441332418, 0.11281493498272849, -0.38741947596718945 } },
    .{ "FC(F)(F)c1ccccc1Cl", &.{ -0.1660728416701056, 0.41734201277837224, -0.1660728416701056, -0.1660728416701056, 0.07409804712811822, -0.0484967557663278, -0.061559893006536734, -0.0607564521891807, -0.042905820948838304, 0.05277424940164561, -0.08369032897973396 } },
    .{ "C#N", &.{ 0.04616338344477472, -0.20196724530973323 } },
    .{ "[Na+].[Cl-]", &.{ 1.0, -1.0 } },
    .{ "C=CC=O", &.{ -0.09582535468760559, -0.0294620831091088, 0.14174582194221017, -0.29858708973922715 } },
    // END
};

test "gasteiger charges" {
    for (cases) |c| try expectCharges(c[0], c[1]);
}
