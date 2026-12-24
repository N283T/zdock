//! Small published property models: functions of zchem's own descriptors
//! (and, where a model needs one, an input the caller supplies: pKa, logD,
//! a melting point, an activity). The parameters are written into the code
//! next to the citation of the paper they come from; none was fitted here.
//!
//! | model | source | inputs |
//! | --- | --- | --- |
//! | ESOL | Delaney, J. Chem. Inf. Comput. Sci. 44 (2004) 1000 | Crippen logP, MW, rotatable bonds, aromatic proportion |
//! | general solubility equation | Jain and Yalkowsky, J. Pharm. Sci. 90 (2001) 234 | logP, melting point |
//! | CNS MPO | Wager et al., ACS Chem. Neurosci. 1 (2010) 435 | ClogP, ClogD, MW, TPSA, HBD, pKa |
//! | BBB score | Gupta et al., J. Med. Chem. 62 (2019) 9824 | aromatic rings, heavy atoms, MW, HBA, HBD, TPSA, pKa |
//! | LE, LLE, BEI, SEI | Hopkins et al. 2004; Leeson and Springthorpe 2007; Abad-Zapatero and Metz 2005 | pActivity and size, logP, MW, TPSA |
//! | flatness | Lovering et al., J. Med. Chem. 52 (2009) 6752; Ritchie and Macdonald 2009 | Fsp3, aromatic rings |
//!
//! Applicability: ESOL was fitted to 2,874 measured solubilities of
//! mostly neutral organic compounds with ClogP of the Daylight software;
//! with Wildman-Crippen logP the result is close to, not equal to, the
//! published predictions. The general solubility equation gives the
//! intrinsic solubility of a non-ionized compound; it needs a measured
//! melting point (use 25 or less for a liquid). CNS MPO is defined with
//! ClogD at pH 7.4 and the most basic pKa, neither of which zchem
//! computes: the caller supplies them (for the molecule's logD, a
//! measurement or another tool's estimate; with Crippen logP in its place
//! the score is only a rough guide). The BBB score likewise needs a pKa
//! (the most basic or the most acidic center, as in the paper) from
//! outside; the functions, coefficients, ranges and weights are those of
//! Table 1 of the paper (equations 1 and 2 give their form), checked
//! against the paper's worked examples (Tables 3 and 4) and the authors'
//! calculator in the Supporting Information. The ligand-efficiency metrics are
//! defined for an activity of one target and are not comparable across
//! assay formats.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");
const crippen = @import("crippen.zig");

const Mol = mol_mod.Mol;

// ---------------------------------------------------------------------------
// Aqueous solubility.

/// Delaney's ESOL coefficients: logS = intercept + logp * ClogP + mw * MW +
/// rb * rotatable bonds + ap * aromatic proportion (Delaney 2004, final
/// equation).
pub const esol_coefficients = struct {
    pub const intercept: f64 = 0.16;
    pub const logp: f64 = -0.63;
    pub const mol_weight: f64 = -0.0062;
    pub const rotatable_bonds: f64 = 0.066;
    pub const aromatic_proportion: f64 = -0.74;
};

pub const EsolInputs = struct {
    logp: f64,
    mol_weight: f64,
    rotatable_bonds: f64,
    /// Aromatic heavy atoms over heavy atoms.
    aromatic_proportion: f64,
};

/// log10 of the aqueous solubility in mol/L by ESOL.
pub fn esol(i: EsolInputs) f64 {
    const c = esol_coefficients;
    return c.intercept + c.logp * i.logp + c.mol_weight * i.mol_weight +
        c.rotatable_bonds * i.rotatable_bonds + c.aromatic_proportion * i.aromatic_proportion;
}

/// Fraction of heavy atoms that are aromatic; 0 without heavy atoms.
pub fn aromaticProportion(mol: *const Mol) f64 {
    var heavy: u32 = 0;
    var aromatic: u32 = 0;
    for (mol.atoms.items) |a| {
        if (a.atomic_num <= 1) continue;
        heavy += 1;
        aromatic += @intFromBool(a.is_aromatic);
    }
    if (heavy == 0) return 0;
    return @as(f64, @floatFromInt(aromatic)) / @as(f64, @floatFromInt(heavy));
}

/// ESOL inputs of a sanitized molecule (Wildman-Crippen logP).
pub fn esolInputs(allocator: Allocator, model: *const crippen.Model, mol: *Mol) Allocator.Error!EsolInputs {
    const c = try model.calc(allocator, mol);
    return .{
        .logp = c.logp,
        .mol_weight = descriptors.molWeight(mol),
        .rotatable_bonds = @floatFromInt(try descriptors.rotatableBondCount(mol)),
        .aromatic_proportion = aromaticProportion(mol),
    };
}

/// ESOL logS of a sanitized molecule.
pub fn esolMol(allocator: Allocator, model: *const crippen.Model, mol: *Mol) Allocator.Error!f64 {
    return esol(try esolInputs(allocator, model, mol));
}

/// General solubility equation: logS0 = 0.5 - 0.01 (mp - 25) - logP, the
/// melting point in degrees Celsius; the melting term is dropped for a
/// liquid at 25 degrees (mp below 25).
pub fn generalSolubility(logp: f64, melting_point_celsius: f64) f64 {
    return 0.5 - 0.01 * @max(melting_point_celsius - 25.0, 0.0) - logp;
}

// ---------------------------------------------------------------------------
// Desirability functions and CNS MPO.

/// Linear desirability falling from 1 at `full` (and below) to 0 at `zero`
/// (and above): Wager's "monotonic decreasing" transform.
pub fn monotonicDecreasing(x: f64, full: f64, zero: f64) f64 {
    if (x <= full) return 1.0;
    if (x > zero) return 0.0;
    return (zero - x) / (zero - full);
}

/// Wager's "hump" transform: 0 up to `zero_low`, rising linearly to 1 at
/// `full_low`, 1 up to `full_high`, falling linearly to 0 at `zero_high`.
pub fn hump(x: f64, zero_low: f64, full_low: f64, full_high: f64, zero_high: f64) f64 {
    if (x <= zero_low or x > zero_high) return 0.0;
    if (x < full_low) return (x - zero_low) / (full_low - zero_low);
    if (x <= full_high) return 1.0;
    return (zero_high - x) / (zero_high - full_high);
}

pub const CnsMpoInputs = struct {
    clogp: f64,
    /// Distribution coefficient at pH 7.4.
    clogd: f64,
    mol_weight: f64,
    tpsa: f64,
    /// Hydrogen-bond donors (N and O hydrogens, as Wager counts them).
    h_bond_donors: f64,
    /// pKa of the most basic center.
    pka: f64,
};

pub const CnsMpo = struct {
    clogp: f64,
    clogd: f64,
    mol_weight: f64,
    tpsa: f64,
    h_bond_donors: f64,
    pka: f64,

    /// The sum, 0 to 6; 4 and above is the paper's "desirable" range.
    pub fn total(self: CnsMpo) f64 {
        return self.clogp + self.clogd + self.mol_weight + self.tpsa + self.h_bond_donors + self.pka;
    }
};

/// The six T0 desirability scores of CNS MPO (Wager et al. 2010, Table 1):
/// ClogP 1 up to 3, 0 above 5; ClogD 1 up to 2, 0 above 4; MW 1 up to 360,
/// 0 above 500; TPSA 0 up to 20, 1 for 40 to 90, 0 above 120; HBD 1 up to
/// 0.5, 0 above 3.5; pKa 1 up to 8, 0 above 10. Between the limits the
/// score is linear.
pub fn cnsMpo(i: CnsMpoInputs) CnsMpo {
    return .{
        .clogp = monotonicDecreasing(i.clogp, 3.0, 5.0),
        .clogd = monotonicDecreasing(i.clogd, 2.0, 4.0),
        .mol_weight = monotonicDecreasing(i.mol_weight, 360.0, 500.0),
        .tpsa = hump(i.tpsa, 20.0, 40.0, 90.0, 120.0),
        .h_bond_donors = monotonicDecreasing(i.h_bond_donors, 0.5, 3.5),
        .pka = monotonicDecreasing(i.pka, 8.0, 10.0),
    };
}

/// CNS MPO of a sanitized molecule with Crippen logP as ClogP; ClogD and
/// the pKa of the most basic center come from the caller. The donors are
/// the hydrogens on nitrogen and oxygen.
pub fn cnsMpoMol(allocator: Allocator, model: *const crippen.Model, mol: *Mol, clogd: f64, pka: f64) Allocator.Error!CnsMpo {
    const c = try model.calc(allocator, mol);
    return cnsMpo(.{
        .clogp = c.logp,
        .clogd = clogd,
        .mol_weight = descriptors.molWeight(mol),
        .tpsa = try descriptors.tpsa(mol, .{}),
        .h_bond_donors = @floatFromInt(descriptors.lipinskiDonorCount(mol)),
        .pka = pka,
    });
}

// ---------------------------------------------------------------------------
// BBB score.

pub const BbbInputs = struct {
    aromatic_rings: u32,
    heavy_atoms: u32,
    mol_weight: f64,
    h_bond_acceptors: u32,
    h_bond_donors: u32,
    tpsa: f64,
    pka: f64,
};

pub const BbbScore = struct {
    aromatic_rings: f64,
    heavy_atoms: f64,
    /// Weighted by 1.5.
    mwhbn: f64,
    /// Weighted by 2.
    tpsa: f64,
    /// Weighted by 0.5.
    pka: f64,

    /// Weighted sum, 0 to 6; 4 and above is the paper's CNS-like range.
    pub fn total(self: BbbScore) f64 {
        return self.aromatic_rings + self.heavy_atoms + 1.5 * self.mwhbn + 2.0 * self.tpsa + 0.5 * self.pka;
    }
};

/// The five desirability scores of the BBB score, Table 1 of Gupta et al.
/// 2019, each 0 to 1. MWHBN is (HBA + HBD) / sqrt(MW). Aromatic rings is a
/// step function; heavy atoms (5 < x <= 45), MWHBN (0.05 < x <= 0.45),
/// TPSA (0 < x <= 120) and pKa (3 < x <= 11) are cubic, cubic, linear and
/// quartic polynomials scaled by the reciprocal of their local maximum, and
/// 0 outside those ranges. No rounding is applied to the inputs. The
/// Table 1 puts MWHBN = 0.05 in both branches (0.05 <= x <= 0.45 and
/// x <= 0.05); the authors' spreadsheet in the Supporting Information gives
/// 0 there, and so does zchem.
pub fn bbbScore(i: BbbInputs) BbbScore {
    const aro: f64 = switch (i.aromatic_rings) {
        0 => 0.336376,
        1 => 0.816016,
        2 => 1.0,
        3 => 0.691115,
        4 => 0.199399,
        else => 0.0,
    };
    const ha: f64 = @floatFromInt(i.heavy_atoms);
    const p_ha: f64 = if (ha > 5 and ha <= 45)
        (0.0000443 * ha * ha * ha - 0.004556 * ha * ha + 0.12775 * ha - 0.463) / 0.624231
    else
        0.0;
    const hbn: f64 = @floatFromInt(i.h_bond_acceptors + i.h_bond_donors);
    const m = hbn / @sqrt(i.mol_weight);
    const p_mwhbn: f64 = if (m > 0.05 and m <= 0.45)
        (26.733 * m * m * m - 31.495 * m * m + 9.5202 * m - 0.1358) / 0.72258
    else
        0.0;
    const t = i.tpsa;
    const p_tpsa: f64 = if (t > 0 and t <= 120) (-0.0067 * t + 0.9598) / 0.9598 else 0.0;
    const k = i.pka;
    const p_pka: f64 = if (k > 3 and k <= 11)
        (0.00045068 * k * k * k * k - 0.016331 * k * k * k + 0.18618 * k * k - 0.71043 * k + 0.8579) / 0.597488
    else
        0.0;
    return .{ .aromatic_rings = aro, .heavy_atoms = p_ha, .mwhbn = p_mwhbn, .tpsa = p_tpsa, .pka = p_pka };
}

/// BBB score of a sanitized molecule; the pKa comes from the caller.
pub fn bbbScoreMol(mol: *Mol, pka: f64) Allocator.Error!BbbScore {
    return bbbScore(.{
        .aromatic_rings = try descriptors.aromaticRingCount(mol),
        .heavy_atoms = descriptors.heavyAtomCount(mol),
        .mol_weight = descriptors.molWeight(mol),
        .h_bond_acceptors = try descriptors.hBondAcceptorCount(mol),
        .h_bond_donors = descriptors.hBondDonorCount(mol),
        .tpsa = try descriptors.tpsa(mol, .{}),
        .pka = pka,
    });
}

// ---------------------------------------------------------------------------
// Ligand efficiency metrics. `p_activity` is -log10 of the activity in mol/L
// (pIC50, pKi or pKd).

/// kcal/mol per unit of pActivity: R T ln 10 at 300 K with R = 1.987204e-3
/// kcal/(mol K), the factor of Hopkins' ligand efficiency (1.37).
pub const le_factor: f64 = 1.987204e-3 * 300.0 * std.math.ln10;

/// Ligand efficiency, kcal/mol per heavy atom (Hopkins, Groom and Alex,
/// Drug Discov. Today 9 (2004) 430): -dG / HA with dG = -RT ln(10) pActivity.
pub fn ligandEfficiency(p_activity: f64, heavy_atoms: u32) f64 {
    return le_factor * p_activity / @as(f64, @floatFromInt(heavy_atoms));
}

/// Lipophilic ligand efficiency (LLE, LipE; Leeson and Springthorpe, Nat.
/// Rev. Drug Discov. 6 (2007) 881): pActivity - logP (or logD).
pub fn lipophilicEfficiency(p_activity: f64, logp: f64) f64 {
    return p_activity - logp;
}

/// Binding efficiency index (Abad-Zapatero and Metz, Drug Discov. Today 10
/// (2005) 464): pActivity per kDa of molecular weight.
pub fn bindingEfficiencyIndex(p_activity: f64, mol_weight: f64) f64 {
    return p_activity / (mol_weight / 1000.0);
}

/// Surface-binding efficiency index (Abad-Zapatero and Metz 2005):
/// pActivity per 100 square angstroms of polar surface.
pub fn surfaceEfficiencyIndex(p_activity: f64, tpsa: f64) f64 {
    return p_activity / (tpsa / 100.0);
}

// ---------------------------------------------------------------------------
// Flatness.

pub const Flatness = struct {
    /// Fraction of carbons that are sp3 (Lovering et al. 2009).
    fsp3: f64,
    /// Number of aromatic rings (Ritchie and Macdonald, Drug Discov. Today 14
    /// (2009) 1011: more than three is a risk).
    aromatic_rings: u32,
    /// Aromatic heavy atoms over heavy atoms.
    aromatic_proportion: f64,
    /// Tetrahedral stereocentres, specified or not (Lovering's other
    /// complexity measure).
    stereocenters: u32,
};

pub fn flatness(allocator: Allocator, mol: *Mol) Allocator.Error!Flatness {
    return .{
        .fsp3 = descriptors.fractionCsp3(mol),
        .aromatic_rings = try descriptors.aromaticRingCount(mol),
        .aromatic_proportion = aromaticProportion(mol),
        .stereocenters = try descriptors.stereocenterCount(allocator, mol),
    };
}

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "ESOL by hand" {
    // benzene-like inputs: 0.16 - 0.63 * 1.7 - 0.0062 * 78 + 0 - 0.74 * 1
    const v = esol(.{ .logp = 1.7, .mol_weight = 78.0, .rotatable_bonds = 0, .aromatic_proportion = 1.0 });
    try testing.expectApproxEqAbs(@as(f64, 0.16 - 1.071 - 0.4836 - 0.74), v, 1e-12);
}

test "general solubility equation" {
    try testing.expectApproxEqAbs(@as(f64, -2.0), generalSolubility(3.0 - 0.5, 25.0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5 - 1.0 - 2.0), generalSolubility(2.0, 125.0), 1e-12);
    // A liquid has no melting term.
    try testing.expectApproxEqAbs(@as(f64, 0.5 - 2.0), generalSolubility(2.0, -40.0), 1e-12);
}

test "desirability functions" {
    try testing.expectEqual(@as(f64, 1.0), monotonicDecreasing(2.0, 3.0, 5.0));
    try testing.expectEqual(@as(f64, 0.5), monotonicDecreasing(4.0, 3.0, 5.0));
    try testing.expectEqual(@as(f64, 0.0), monotonicDecreasing(5.1, 3.0, 5.0));
    try testing.expectEqual(@as(f64, 0.5), hump(30.0, 20.0, 40.0, 90.0, 120.0));
    try testing.expectEqual(@as(f64, 1.0), hump(60.0, 20.0, 40.0, 90.0, 120.0));
    try testing.expectEqual(@as(f64, 0.5), hump(105.0, 20.0, 40.0, 90.0, 120.0));
    try testing.expectEqual(@as(f64, 0.0), hump(10.0, 20.0, 40.0, 90.0, 120.0));
}

test "CNS MPO of an ideal and a hopeless molecule" {
    const ideal = cnsMpo(.{ .clogp = 2, .clogd = 1, .mol_weight = 300, .tpsa = 60, .h_bond_donors = 0, .pka = 7 });
    try testing.expectEqual(@as(f64, 6.0), ideal.total());
    const bad = cnsMpo(.{ .clogp = 6, .clogd = 5, .mol_weight = 600, .tpsa = 150, .h_bond_donors = 4, .pka = 11 });
    try testing.expectEqual(@as(f64, 0.0), bad.total());
    const mid = cnsMpo(.{ .clogp = 4, .clogd = 3, .mol_weight = 430, .tpsa = 105, .h_bond_donors = 2, .pka = 9 });
    try testing.expectApproxEqAbs(@as(f64, 0.5 + 0.5 + 0.5 + 0.5 + 0.5 + 0.5), mid.total(), 1e-12);
}

test "BBB score against the paper" {
    // Cinnarizine, the Supporting Information's calculator: T0 values and
    // the total as the spreadsheet computes them from its own inputs.
    const c = bbbScore(.{
        .aromatic_rings = 3,
        .heavy_atoms = 28,
        .mol_weight = 368.52,
        .h_bond_acceptors = 2,
        .h_bond_donors = 0,
        .tpsa = 6.48,
        .pka = 8.1,
    });
    try testing.expectApproxEqAbs(@as(f64, 0.691115), c.aromatic_rings, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.8243256102308276), c.heavy_atoms, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.753446812518061), c.mwhbn, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.9547655761617004), c.tpsa, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.9703181503695548), c.pka, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 5.040301056516096), c.total(), 1e-12);

    // Table 3 of the paper (totals printed to two decimals): penfluridol,
    // tazobactam and ibandronate.
    const rows = [_]struct { i: BbbInputs, total: f64 }{
        .{ .i = .{ .aromatic_rings = 3, .heavy_atoms = 36, .mol_weight = 523.97, .h_bond_acceptors = 2, .h_bond_donors = 1, .tpsa = 23.47, .pka = 8.96 }, .total = 4.65 },
        .{ .i = .{ .aromatic_rings = 1, .heavy_atoms = 20, .mol_weight = 300.29, .h_bond_acceptors = 7, .h_bond_donors = 1, .tpsa = 122.46, .pka = 2.86 }, .total = 1.82 },
        .{ .i = .{ .aromatic_rings = 0, .heavy_atoms = 19, .mol_weight = 319.23, .h_bond_acceptors = 8, .h_bond_donors = 5, .tpsa = 138.53, .pka = 9.92 }, .total = 1.8 },
    };
    for (rows) |r| try testing.expectApproxEqAbs(r.total, bbbScore(r.i).total(), 0.006);

    try testing.expectEqual(@as(f64, 0.336376), bbbScore(.{ .aromatic_rings = 0, .heavy_atoms = 5, .mol_weight = 100, .h_bond_acceptors = 0, .h_bond_donors = 0, .tpsa = 0, .pka = 3 }).aromatic_rings);
    try testing.expectEqual(@as(f64, 0.0), bbbScore(.{ .aromatic_rings = 5, .heavy_atoms = 50, .mol_weight = 700, .h_bond_acceptors = 0, .h_bond_donors = 0, .tpsa = 200, .pka = 1 }).total());
}

test "ligand efficiency metrics" {
    try testing.expectApproxEqAbs(@as(f64, 1.37), le_factor, 0.005);
    try testing.expectApproxEqAbs(le_factor * 8.0 / 25.0, ligandEfficiency(8.0, 25), 1e-12);
    try testing.expectEqual(@as(f64, 5.0), lipophilicEfficiency(8.0, 3.0));
    try testing.expectEqual(@as(f64, 20.0), bindingEfficiencyIndex(8.0, 400.0));
    try testing.expectEqual(@as(f64, 10.0), surfaceEfficiencyIndex(8.0, 80.0));
}

test "model functions on a molecule" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    var m = try parseSmiles(testing.allocator, "CC(=O)Nc1ccc(O)cc1", .{});
    defer m.deinit();
    const s = try esolMol(testing.allocator, &model, &m);
    try testing.expect(s < 0 and s > -4);
    const f = try flatness(testing.allocator, &m);
    try testing.expectEqual(@as(u32, 1), f.aromatic_rings);
    try testing.expectApproxEqAbs(@as(f64, 1.0 / 8.0), f.fsp3, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 6.0 / 11.0), f.aromatic_proportion, 1e-12);
    const b = try bbbScoreMol(&m, 9.89);
    try testing.expect(b.total() > 4);
    const c = try cnsMpoMol(testing.allocator, &model, &m, 0.5, 9.89);
    try testing.expect(c.total() > 4);
}
