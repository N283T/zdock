//! Drug-likeness rules: Lipinski's rule of five, Veber, Ghose, Egan,
//! Muegge, a lead-like filter and Congreve's rule of three. Each rule is a
//! list of limits on molecular properties; `evaluate` returns which of them
//! a molecule breaks.
//!
//! RDKit has no module for these (it offers the descriptors, and the
//! Lipinski counts). The limits below are the published ones, in the form
//! the SwissADME web tool applies them where a paper leaves room:
//!
//! | rule | limits |
//! | --- | --- |
//! | Lipinski (Adv. Drug Deliv. Rev. 23 (1997) 3) | MW <= 500, logP <= 5, donors <= 5 (NH and OH hydrogens), acceptors <= 10 (N and O atoms); passes with at most one violation |
//! | Veber (J. Med. Chem. 45 (2002) 2615) | rotatable bonds <= 10, TPSA <= 140 |
//! | Ghose (J. Comb. Chem. 1 (1999) 55) | 160 <= MW <= 480, -0.4 <= logP <= 5.6, 40 <= MR <= 130, 20 <= atoms <= 70 (hydrogens counted) |
//! | Egan (J. Med. Chem. 43 (2000) 3867) | logP <= 5.88, TPSA <= 131.6 |
//! | Muegge (J. Med. Chem. 44 (2001) 1841) | 200 <= MW <= 600, -2 <= logP <= 5, TPSA <= 150, rings <= 7, carbons > 4, heteroatoms > 1, rotatable bonds <= 15, acceptors <= 10, donors <= 5 |
//! | lead-like (Teague et al., Angew. Chem. Int. Ed. 38 (1999) 3743; limits as in SwissADME) | 250 <= MW <= 350, logP <= 3.5, rotatable bonds <= 7 |
//! | rule of three (Congreve et al., Drug Discov. Today 8 (2003) 876) | MW <= 300, logP <= 3, donors <= 3, acceptors <= 3, rotatable bonds <= 3 |
//!
//! logP is Wildman-Crippen (`crippen`) throughout, where the papers use
//! other estimates (ClogP for Lipinski, ALogP98 for Ghose, XLogP for
//! Muegge); the numbers are therefore close to, not equal to, the
//! originals. Donors and acceptors are the Lipinski counts for the rule of
//! five and Muegge, RDKit's `NumHDonors` and `NumHAcceptors` for the rule of
//! three.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");
const crippen = @import("crippen.zig");

const Mol = mol_mod.Mol;

pub const Rule = enum {
    lipinski,
    veber,
    ghose,
    egan,
    muegge,
    lead_like,
    rule_of_three,
};

pub const Criterion = enum {
    mol_weight,
    logp,
    h_bond_donors,
    h_bond_acceptors,
    rotatable_bonds,
    tpsa,
    molar_refractivity,
    atom_count,
    rings,
    carbons,
    heteroatoms,
};

/// The properties the rules look at.
pub const Properties = struct {
    mol_weight: f64,
    logp: f64,
    molar_refractivity: f64,
    tpsa: f64,
    /// Hydrogens on nitrogen and oxygen (`NHOHCount`).
    lipinski_donors: u32,
    /// Nitrogen and oxygen atoms (`NOCount`).
    lipinski_acceptors: u32,
    /// `NumHDonors`.
    h_bond_donors: u32,
    /// `NumHAcceptors`.
    h_bond_acceptors: u32,
    rotatable_bonds: u32,
    /// Rings as RDKit counts them (`CalcNumRings`: every relevant cycle).
    rings: u32,
    carbons: u32,
    heteroatoms: u32,
    /// Atoms with the hydrogens counted.
    atom_count: u32,

    /// Computes the properties of a sanitized molecule.
    pub fn calc(allocator: Allocator, model: *const crippen.Model, mol: *Mol) Allocator.Error!Properties {
        const c = try model.calc(allocator, mol);
        var carbons: u32 = 0;
        var atoms: u32 = 0;
        for (mol.atoms.items) |a| {
            carbons += @intFromBool(a.atomic_num == 6);
            atoms += 1 + a.totalHs();
        }
        return .{
            .mol_weight = descriptors.molWeight(mol),
            .logp = c.logp,
            .molar_refractivity = c.mr,
            .tpsa = try descriptors.tpsa(mol, .{}),
            .lipinski_donors = descriptors.lipinskiDonorCount(mol),
            .lipinski_acceptors = descriptors.lipinskiAcceptorCount(mol),
            .h_bond_donors = descriptors.hBondDonorCount(mol),
            .h_bond_acceptors = try descriptors.hBondAcceptorCount(mol),
            .rotatable_bonds = try descriptors.rotatableBondCount(mol),
            .rings = try descriptors.relevantRingCount(mol),
            .carbons = carbons,
            .heteroatoms = descriptors.heteroatomCount(mol),
            .atom_count = atoms,
        };
    }
};

/// The criteria of one rule a molecule fails.
pub const Verdict = struct {
    failed: std.EnumSet(Criterion) = .empty,
    /// Whether the molecule passes the rule: no failed criterion, except
    /// for the rule of five, which allows one.
    passes: bool = true,

    /// Number of failed criteria.
    pub fn violations(self: Verdict) usize {
        return self.failed.count();
    }

    pub fn fails(self: Verdict, criterion: Criterion) bool {
        return self.failed.contains(criterion);
    }
};

/// Violations of the rule of five that still pass.
pub const lipinski_allowed_violations = 1;

fn above(v: Verdict, criterion: Criterion, value: anytype, limit: anytype) Verdict {
    var out = v;
    if (value > limit) out.failed.insert(criterion);
    return out;
}

fn outside(v: Verdict, criterion: Criterion, value: anytype, low: anytype, high: anytype) Verdict {
    var out = v;
    if (value < low or value > high) out.failed.insert(criterion);
    return out;
}

/// Checks one rule.
pub fn evaluate(rule: Rule, p: Properties) Verdict {
    var v: Verdict = .{};
    switch (rule) {
        .lipinski => {
            v = above(v, .mol_weight, p.mol_weight, 500.0);
            v = above(v, .logp, p.logp, 5.0);
            v = above(v, .h_bond_donors, p.lipinski_donors, 5);
            v = above(v, .h_bond_acceptors, p.lipinski_acceptors, 10);
            v.passes = v.violations() <= lipinski_allowed_violations;
            return v;
        },
        .veber => {
            v = above(v, .rotatable_bonds, p.rotatable_bonds, 10);
            v = above(v, .tpsa, p.tpsa, 140.0);
        },
        .ghose => {
            v = outside(v, .mol_weight, p.mol_weight, 160.0, 480.0);
            v = outside(v, .logp, p.logp, -0.4, 5.6);
            v = outside(v, .molar_refractivity, p.molar_refractivity, 40.0, 130.0);
            v = outside(v, .atom_count, p.atom_count, 20, 70);
        },
        .egan => {
            v = above(v, .logp, p.logp, 5.88);
            v = above(v, .tpsa, p.tpsa, 131.6);
        },
        .muegge => {
            v = outside(v, .mol_weight, p.mol_weight, 200.0, 600.0);
            v = outside(v, .logp, p.logp, -2.0, 5.0);
            v = above(v, .tpsa, p.tpsa, 150.0);
            v = above(v, .rings, p.rings, 7);
            if (p.carbons <= 4) v.failed.insert(.carbons);
            if (p.heteroatoms <= 1) v.failed.insert(.heteroatoms);
            v = above(v, .rotatable_bonds, p.rotatable_bonds, 15);
            v = above(v, .h_bond_acceptors, p.lipinski_acceptors, 10);
            v = above(v, .h_bond_donors, p.lipinski_donors, 5);
        },
        .lead_like => {
            v = outside(v, .mol_weight, p.mol_weight, 250.0, 350.0);
            v = above(v, .logp, p.logp, 3.5);
            v = above(v, .rotatable_bonds, p.rotatable_bonds, 7);
        },
        .rule_of_three => {
            v = above(v, .mol_weight, p.mol_weight, 300.0);
            v = above(v, .logp, p.logp, 3.0);
            v = above(v, .h_bond_donors, p.h_bond_donors, 3);
            v = above(v, .h_bond_acceptors, p.h_bond_acceptors, 3);
            v = above(v, .rotatable_bonds, p.rotatable_bonds, 3);
        },
    }
    v.passes = v.violations() == 0;
    return v;
}

/// Further rules, kept apart from `Rule` so that the rules `zchem rules`
/// and `check` report stay as they were. Both come with `zchem rules --all`.
///
/// | rule | limits |
/// | --- | --- |
/// | Pfizer 3/75 (Hughes et al., Bioorg. Med. Chem. Lett. 18 (2008) 4872) | a molecule with logP > 3 and TPSA < 75 is in the high-risk region for in vivo toxicity; it fails when both hold (the verdict lists both) |
/// | GSK 4/400 (Gleeson, J. Med. Chem. 51 (2008) 817) | MW <= 400 and logP <= 4 for generally favourable ADMET properties |
///
/// logP is Wildman-Crippen where the papers use ClogP. These are
/// guidelines about populations of compounds, not filters for single ones.
/// REOS, Oprea's lead-like window, the beyond-rule-of-5 ranges, CNS
/// drug-likeness limits and the golden triangle are not here: their limits
/// could not be checked against the publications.
pub const ExtendedRule = enum {
    pfizer_3_75,
    gsk_4_400,
};

/// Checks one of the further rules.
pub fn evaluateExtended(rule: ExtendedRule, p: Properties) Verdict {
    var v: Verdict = .{};
    switch (rule) {
        .pfizer_3_75 => {
            if (p.logp > 3.0 and p.tpsa < 75.0) {
                v.failed.insert(.logp);
                v.failed.insert(.tpsa);
            }
        },
        .gsk_4_400 => {
            v = above(v, .mol_weight, p.mol_weight, 400.0);
            v = above(v, .logp, p.logp, 4.0);
        },
    }
    v.passes = v.violations() == 0;
    return v;
}

/// The verdicts of every rule, indexed by `Rule`.
pub const Report = struct {
    properties: Properties,
    verdicts: std.EnumArray(Rule, Verdict),

    pub fn get(self: *const Report, rule: Rule) Verdict {
        return self.verdicts.get(rule);
    }
};

/// Computes the properties of a sanitized molecule and checks every rule.
pub fn check(allocator: Allocator, model: *const crippen.Model, mol: *Mol) Allocator.Error!Report {
    const p = try Properties.calc(allocator, model, mol);
    var verdicts: std.EnumArray(Rule, Verdict) = .initUndefined();
    for (std.enums.values(Rule)) |rule| verdicts.set(rule, evaluate(rule, p));
    return .{ .properties = p, .verdicts = verdicts };
}

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn checkSmiles(model: *const crippen.Model, smiles: []const u8) !Report {
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return check(testing.allocator, model, &m);
}

test "aspirin is drug-like and not lead-like" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    const r = try checkSmiles(&model, "CC(=O)Oc1ccccc1C(=O)O");
    try testing.expectEqual(@as(u32, 21), r.properties.atom_count);
    for ([_]Rule{ .lipinski, .veber, .egan, .rule_of_three }) |rule| {
        try testing.expect(r.get(rule).passes);
    }
    // Weight 180 is under the lead-like and Muegge windows.
    try testing.expect(r.get(.lead_like).fails(.mol_weight));
    try testing.expect(r.get(.muegge).fails(.mol_weight));
    try testing.expect(r.get(.ghose).passes);
}

test "a large lipophilic molecule breaks the rule of five" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    // An ester of two long alkyl chains: heavy and greasy.
    const r = try checkSmiles(&model, "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC");
    const v = r.get(.lipinski);
    try testing.expect(v.fails(.mol_weight));
    try testing.expect(v.fails(.logp));
    try testing.expect(!v.passes);
    try testing.expect(r.get(.egan).fails(.logp));
    try testing.expect(r.get(.veber).fails(.rotatable_bonds));
}

test "the rule of five allows one violation" {
    var p: Properties = .{
        .mol_weight = 501,
        .logp = 1,
        .molar_refractivity = 80,
        .tpsa = 60,
        .lipinski_donors = 1,
        .lipinski_acceptors = 4,
        .h_bond_donors = 1,
        .h_bond_acceptors = 3,
        .rotatable_bonds = 4,
        .rings = 2,
        .carbons = 20,
        .heteroatoms = 4,
        .atom_count = 40,
    };
    var v = evaluate(.lipinski, p);
    try testing.expectEqual(@as(usize, 1), v.violations());
    try testing.expect(v.passes);
    p.lipinski_acceptors = 11;
    v = evaluate(.lipinski, p);
    try testing.expectEqual(@as(usize, 2), v.violations());
    try testing.expect(!v.passes);
}

test "limits are inclusive" {
    const p: Properties = .{
        .mol_weight = 300,
        .logp = 3,
        .molar_refractivity = 40,
        .tpsa = 140,
        .lipinski_donors = 3,
        .lipinski_acceptors = 3,
        .h_bond_donors = 3,
        .h_bond_acceptors = 3,
        .rotatable_bonds = 3,
        .rings = 1,
        .carbons = 5,
        .heteroatoms = 2,
        .atom_count = 20,
    };
    try testing.expect(evaluate(.rule_of_three, p).passes);
    try testing.expect(evaluate(.veber, p).passes);
    try testing.expect(evaluate(.ghose, p).passes);
    try testing.expect(evaluate(.muegge, p).passes);
}

test "Pfizer 3/75 needs both lipophilicity and low polarity" {
    var p: Properties = .{
        .mol_weight = 350,
        .logp = 3.5,
        .molar_refractivity = 80,
        .tpsa = 60,
        .lipinski_donors = 1,
        .lipinski_acceptors = 4,
        .h_bond_donors = 1,
        .h_bond_acceptors = 3,
        .rotatable_bonds = 4,
        .rings = 2,
        .carbons = 20,
        .heteroatoms = 4,
        .atom_count = 40,
    };
    try testing.expect(!evaluateExtended(.pfizer_3_75, p).passes);
    p.tpsa = 75;
    try testing.expect(evaluateExtended(.pfizer_3_75, p).passes);
    p.tpsa = 60;
    p.logp = 3;
    try testing.expect(evaluateExtended(.pfizer_3_75, p).passes);
}

test "GSK 4/400 limits are inclusive" {
    var p: Properties = .{
        .mol_weight = 400,
        .logp = 4,
        .molar_refractivity = 80,
        .tpsa = 60,
        .lipinski_donors = 1,
        .lipinski_acceptors = 4,
        .h_bond_donors = 1,
        .h_bond_acceptors = 3,
        .rotatable_bonds = 4,
        .rings = 2,
        .carbons = 20,
        .heteroatoms = 4,
        .atom_count = 40,
    };
    try testing.expect(evaluateExtended(.gsk_4_400, p).passes);
    p.mol_weight = 400.5;
    const v = evaluateExtended(.gsk_4_400, p);
    try testing.expect(!v.passes and v.fails(.mol_weight));
}
