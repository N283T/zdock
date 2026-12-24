//! Atom and bond values as RDKit's getters report them on the molecule
//! `MolFromSmiles` builds, for code that must reproduce numbers computed
//! with RDKit (featurizers of machine-learning models trained on them):
//! `GetHybridization`, `GetChiralTag`, `GetBondType`, `GetStereo`,
//! `GetIsConjugated`, `GetMass` and `GetTotalDegree`, with RDKit's enum
//! values (`@intFromEnum` gives what Python's `int(...)` does).
//!
//! RDKit stores a tetrahedral chirality tag relative to the atom's bonds in
//! the order its SMILES reader numbers them: the bonds as written, then the
//! ring closures by ring number. zchem numbers a ring closure where the ring
//! closes, so `chiralTag` needs that order, which `parseSmiles` gives with
//! `ParseOptions.rdkit_bond_order`. For a lone-pair centre with one
//! ring-closure digit RDKit reads the opposite configuration from what
//! OpenSMILES says; parse with `.smiles_dialect = .rdkit` to get RDKit's
//! tag for those too.
//!
//! The other values do not depend on bond numbering. Everything expects a
//! sanitized molecule.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const stereo = @import("stereo.zig");
const legacy_cip = @import("legacy_cip.zig");
const allene = @import("allene.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

/// RDKit's `Atom::HybridizationType`.
pub const Hybridization = enum(u8) {
    unspecified = 0,
    s = 1,
    sp = 2,
    sp2 = 3,
    sp3 = 4,
    sp2d = 5,
    sp3d = 6,
    sp3d2 = 7,
    /// Never assigned by perception; listed for completeness.
    other = 8,
};

/// RDKit's `Atom::ChiralType`.
pub const ChiralType = enum(u8) {
    unspecified = 0,
    tetrahedral_cw = 1,
    tetrahedral_ccw = 2,
    other = 3,
    tetrahedral = 4,
    allene = 5,
    square_planar = 6,
    trigonal_bipyramidal = 7,
    octahedral = 8,
};

/// RDKit's `Bond::BondType` (the kinds zchem has; the others are listed so
/// that the numbers are RDKit's).
pub const BondType = enum(u8) {
    unspecified = 0,
    single = 1,
    double = 2,
    triple = 3,
    quadruple = 4,
    quintuple = 5,
    hextuple = 6,
    one_and_a_half = 7,
    two_and_a_half = 8,
    three_and_a_half = 9,
    four_and_a_half = 10,
    five_and_a_half = 11,
    aromatic = 12,
    ionic = 13,
    hydrogen = 14,
    three_center = 15,
    dative_one = 16,
    dative = 17,
    dative_l = 18,
    dative_r = 19,
    other = 20,
    zero = 21,
};

/// RDKit's `Bond::BondStereo`.
pub const BondStereo = enum(u8) {
    none = 0,
    any = 1,
    z = 2,
    e = 3,
    cis = 4,
    trans = 5,
    atrop_cw = 6,
    atrop_ccw = 7,
};

/// `GetTotalDegree`: neighbours, hydrogen atoms among them, plus implicit
/// and explicit hydrogen counts.
pub fn totalDegree(mol: *const Mol, idx: AtomIdx) u32 {
    return mol.degree(idx) + @as(u32, @intCast(mol.atoms.items[idx].totalHs()));
}

/// `GetMass`: the standard atomic weight, or for an atom with an isotope
/// that isotope's mass (its mass number when the table lacks it; 0 for a
/// dummy atom).
pub fn mass(atom: Atom) f64 {
    if (atom.isotope == 0) return element.atomicWeight(atom.atomic_num);
    if (element.isotopeMass(atom.atomic_num, atom.isotope)) |m| return m;
    return if (atom.atomic_num == 0) 0 else @floatFromInt(atom.isotope);
}

/// `GetBondType`. zchem keeps aromatic bonds both as an order and as a
/// flag on a Kekule order; either way RDKit says `AROMATIC`.
pub fn bondType(mol: *const Mol, bi: BondIdx) BondType {
    const b = mol.bonds.items[bi];
    if (b.is_aromatic) return .aromatic;
    return switch (b.order) {
        .zero => .zero,
        .single => .single,
        .double => .double,
        .triple => .triple,
        .quadruple => .quadruple,
        .aromatic => .aromatic,
        .dative => .dative,
    };
}

/// `GetIsConjugated` of every bond (RDKit's `setConjugation`). The caller
/// owns the slice.
pub fn conjugatedBonds(allocator: Allocator, mol: *const Mol) Allocator.Error![]bool {
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    stereo.findConjugatedBonds(mol, conjugated);
    return conjugated;
}

/// `GetHybridization` (RDKit's `MolOps::setHybridization`,
/// `ConjugHybrid.cpp`). `conjugated` is `conjugatedBonds`. A chirality
/// mark whose shape matches the coordination decides; otherwise the number
/// of bonds plus lone pairs (the total degree from actinium on). Dummy
/// atoms, and atoms with more than six such places, are `unspecified`.
///
/// RDKit assigns hybridization before its stereo perception drops marks
/// that are not stereocentres, so a tetrahedral mark zchem's clean-up
/// dropped from a four-coordinate atom with five or six places (rare:
/// hypervalent centres) would make RDKit say `sp3` where this says
/// `sp3d` or `sp3d2`.
pub fn hybridization(mol: *const Mol, conjugated: []const bool, idx: AtomIdx) Hybridization {
    const a = mol.atoms.items[idx];
    if (a.atomic_num == 0) return .unspecified;
    const total_degree = totalDegree(mol, idx);
    if (a.chiral_tag != .none and total_degree == 4) return .sp3;
    switch (a.nontet.shape) {
        .none => {},
        .square_planar => if (total_degree >= 2 and total_degree <= 4) return .sp2d,
        .trigonal_bipyramidal => if (total_degree >= 2 and total_degree <= 5) return .sp3d,
        .octahedral => if (total_degree >= 2 and total_degree <= 6) return .sp3d2,
    }
    const norbs: i32 = if (a.atomic_num < 89) stereo.stericNumber(mol, idx) else @intCast(total_degree);
    return switch (norbs) {
        0, 1 => .s,
        2 => .sp,
        3 => .sp2,
        4 => if (total_degree > 3 or !stereo.hasConjugatedBond(mol, conjugated, idx)) .sp3 else .sp2,
        5 => .sp3d,
        6 => .sp3d2,
        else => .unspecified,
    };
}

/// `GetHybridization` of every atom. The caller owns the slice.
pub fn hybridizations(allocator: Allocator, mol: *const Mol) Allocator.Error![]Hybridization {
    const conjugated = try conjugatedBonds(allocator, mol);
    defer allocator.free(conjugated);
    const out = try allocator.alloc(Hybridization, mol.numAtoms());
    for (out, 0..) |*h, i| h.* = hybridization(mol, conjugated, @intCast(i));
    return out;
}

/// `GetChiralTag`. A tetrahedral mark is turned into RDKit's, relative to
/// the atom's bonds in RDKit's order: `bond_order` gives each bond its
/// RDKit index (`ParseOptions.rdkit_bond_order`); null takes zchem's own
/// order, which is RDKit's for a molecule from any reader but SMILES, and
/// for SMILES whose rings close in the order of their numbers. Square
/// planar, trigonal bipyramidal and octahedral marks give their shape
/// (RDKit's permutation number is not returned). RDKit's `MolFromSmiles`
/// keeps no mark on the middle atom of an allene, which zchem uses for the
/// axis, so that is `unspecified`.
pub fn chiralTag(mol: *const Mol, idx: AtomIdx, bond_order: ?[]const u32) ChiralType {
    const a = mol.atoms.items[idx];
    switch (a.nontet.shape) {
        .none => {},
        .square_planar => return .square_planar,
        .trigonal_bipyramidal => return .trigonal_bipyramidal,
        .octahedral => return .octahedral,
    }
    if (a.chiral_tag == .none) return .unspecified;
    if (allene.find(mol, idx) != null) return .unspecified;
    const tag = if (bond_order) |order| relativeTo(mol, idx, order) else a.chiral_tag;
    return switch (tag) {
        .none => .unspecified,
        .cw => .tetrahedral_cw,
        .ccw => .tetrahedral_ccw,
    };
}

/// The tetrahedral tag of an atom relative to its bonds sorted by `order`
/// instead of zchem's bond list: flipped for an odd permutation.
pub fn relativeTo(mol: *const Mol, idx: AtomIdx, order: []const u32) mol_mod.ChiralTag {
    const tag = mol.atoms.items[idx].chiral_tag;
    const bonds = mol.bondsOf(idx);
    var inversions: usize = 0;
    for (bonds, 0..) |x, i| for (bonds[i + 1 ..]) |y| {
        if (order[x] > order[y]) inversions += 1;
    };
    return if (inversions % 2 == 1) tag.flipped() else tag;
}

/// `GetStereo` of every bond as `MolFromSmiles` leaves it: `z` and `e`
/// from RDKit's legacy CIP ranks (`legacy_cip`) for marked double bonds,
/// `atrop_cw` / `atrop_ccw` for atropisomer bonds, `none` elsewhere. The
/// caller owns the slice. (The molecule is taken as mutable only for its
/// ring cache.)
pub fn bondStereo(allocator: Allocator, mol: *Mol) Allocator.Error![]BondStereo {
    var labels = try legacy_cip.assign(allocator, mol);
    defer labels.deinit();
    const out = try allocator.alloc(BondStereo, mol.numBonds());
    for (out, labels.bonds, mol.bonds.items) |*o, l, b| {
        o.* = switch (l) {
            .z => .z,
            .e => .e,
            .none => switch (b.atrop) {
                .none => .none,
                .cw => .atrop_cw,
                .ccw => .atrop_ccw,
            },
        };
    }
    return out;
}

const testing = std.testing;
const root = @import("root.zig");

fn parseWithOrder(smiles: []const u8, order: *std.ArrayList(u32)) !Mol {
    return root.parseSmiles(testing.allocator, smiles, .{ .rdkit_bond_order = order });
}

test "RDKit numbers ring closures by ring number, not where they close" {
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(testing.allocator);
    // Ring 2 closes first; RDKit makes the ring-1 bond (6-0) before the
    // ring-2 bond (5-2).
    var m = try parseWithOrder("C1CC2CCC2C1", &order);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 8), order.items.len);
    const b60 = m.bondBetween(6, 0).?;
    const b52 = m.bondBetween(5, 2).?;
    try testing.expectEqual(@as(u32, 6), order.items[b60]);
    try testing.expectEqual(@as(u32, 7), order.items[b52]);
}

test "ring numbers used again pair from left to right" {
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(testing.allocator);
    // RDKit: bonds 0-4 as written, then ring 1 (0-2, 3-5) in that order.
    var m = try parseWithOrder("C1CC1C1CC1", &order);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 5), order.items[m.bondBetween(0, 2).?]);
    try testing.expectEqual(@as(u32, 6), order.items[m.bondBetween(3, 5).?]);
}

test "explicit hydrogens leave the order of the other bonds" {
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(testing.allocator);
    var m = try parseWithOrder("[H]C1([H])CC2CCC2C1", &order);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 7), m.numAtoms());
    // Bonds of the result: chain 0-1 ... and closures 5-2 (ring 2) and
    // 6-0 (ring 1); RDKit's indices after RemoveHs: 0-5 chain, 6 for
    // ring 1, 7 for ring 2.
    try testing.expectEqual(@as(u32, 6), order.items[m.bondBetween(6, 0).?]);
    try testing.expectEqual(@as(u32, 7), order.items[m.bondBetween(5, 2).?]);
    var seen: [8]bool = @splat(false);
    for (order.items) |r| seen[r] = true;
    for (seen) |s| try testing.expect(s);
}

test "chiral tag relative to RDKit's bond order" {
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(testing.allocator);
    // `GetChiralTag` of RDKit 2026.09.2: atom 1 opens rings 2 and 1 and
    // ring 2 closes first, so RDKit's bond order (ring 1 before ring 2)
    // differs from zchem's; both atoms are CHI_TETRAHEDRAL_CCW.
    var m = try parseWithOrder("O[C@@]21CCCC[C@@H]2CCC1", &order);
    defer m.deinit();
    try testing.expectEqual(ChiralType.tetrahedral_ccw, chiralTag(&m, 1, order.items));
    try testing.expectEqual(ChiralType.tetrahedral_cw, chiralTag(&m, 1, null));
    try testing.expectEqual(ChiralType.tetrahedral_ccw, chiralTag(&m, 6, order.items));
}

test "hybridization, square planar and allene" {
    var m = try root.parseSmiles(testing.allocator, "F[Pt@SP1](Cl)(Br)I", .{});
    defer m.deinit();
    const h = try hybridizations(testing.allocator, &m);
    defer testing.allocator.free(h);
    try testing.expectEqual(Hybridization.sp2d, h[1]);
    try testing.expectEqual(ChiralType.square_planar, chiralTag(&m, 1, null));
    try testing.expectEqual(@as(u8, 6), @backingInt(chiralTag(&m, 1, null)));

    var a = try root.parseSmiles(testing.allocator, "CC=[C@]=CC", .{});
    defer a.deinit();
    try testing.expectEqual(ChiralType.unspecified, chiralTag(&a, 2, null));

    var d = try root.parseSmiles(testing.allocator, "*C(=O)O", .{});
    defer d.deinit();
    const hd = try hybridizations(testing.allocator, &d);
    defer testing.allocator.free(hd);
    try testing.expectEqual(Hybridization.unspecified, hd[0]);
    try testing.expectEqual(Hybridization.sp2, hd[1]);
}

test "bond stereo and types" {
    var m = try root.parseSmiles(testing.allocator, "F/C=C/c1ccccc1", .{});
    defer m.deinit();
    const st = try bondStereo(testing.allocator, &m);
    defer testing.allocator.free(st);
    try testing.expectEqual(BondStereo.e, st[m.bondBetween(1, 2).?]);
    try testing.expectEqual(@as(u8, 3), @backingInt(st[m.bondBetween(1, 2).?]));
    try testing.expectEqual(BondType.aromatic, bondType(&m, m.bondBetween(3, 4).?));
    try testing.expectEqual(BondType.double, bondType(&m, m.bondBetween(1, 2).?));
    try testing.expectApproxEqAbs(@as(f64, 18.998), mass(m.atoms.items[0]), 1e-3);
}

fn expectRdkitTags(smiles: []const u8, expected: []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var tags: std.ArrayList(ChiralType) = .empty;
    defer tags.deinit(testing.allocator);
    var m = try root.parseSmiles(testing.allocator, smiles, .{ .smiles_dialect = .rdkit, .rdkit_chiral_tags = &tags });
    defer m.deinit();
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(testing.allocator);
    for (tags.items) |t| try got.append(testing.allocator, '0' + @backingInt(t));
    try testing.expectEqualStrings(expected, got.items);
}

// `int(GetChiralTag())` per atom after `Chem.MolFromSmiles` in RDKit
// 2026.09.2.
test "chiral tags RDKit keeps" {
    // A cage bridgehead zchem drops, and the olean spiro mark zchem keeps.
    try expectRdkitTags("C[C@]12CC[C@](C)(CC1)C2", "020020000");
    try expectRdkitTags("C1CC[C@]2(CCCCO2)OC1", "00000000000");
    try expectRdkitTags("O[C@@]21CCCC[C@@H]2CCC1", "0200002000");
    try expectRdkitTags("C[C@H](F)C", "0000");
    try expectRdkitTags("C[C@H]1CC[C@@H](C)CC1", "01001000");
    try expectRdkitTags("CC=[C@]=CC", "00000");
    try expectRdkitTags("C[N@@](CC)(CCC)->[Cu]", "00000000");
}
