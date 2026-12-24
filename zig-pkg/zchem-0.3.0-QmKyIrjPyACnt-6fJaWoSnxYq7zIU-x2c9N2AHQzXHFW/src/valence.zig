//! Valence model: explicit valence, implicit hydrogens and radicals.
//!
//! This follows RDKit's model (`Atom::calcExplicitValence`,
//! `Atom::calcImplicitValence`, `MolOps::assignRadicals`) so that hydrogen
//! counts agree with it. The key idea is the *effective atomic number*: a
//! charged atom takes the valences of the isoelectronic neutral element, so
//! `[NH4+]` is checked against carbon and `[O-]` against fluorine.

const std = @import("std");
const mol_mod = @import("mol.zig");
const element = @import("element.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;

pub const ValenceError = error{
    /// An atom has more bonds than any of its allowed valences.
    InvalidValence,
};

/// Optional detail about a valence failure.
pub const Diagnostic = struct {
    atom: AtomIdx = 0,
};

fn hasValenceModel(atomic_num: u8) bool {
    const v = element.valences(atomic_num);
    return v.len > 1 or v[0] != -1;
}

/// Atomic number of the neutral element isoelectronic with `atom`, or the
/// atom's own number when its element has no valence model.
fn effectiveAtomicNum(atom: Atom) u8 {
    if (!hasValenceModel(atom.atomic_num)) return atom.atomic_num;
    const eff = @as(i32, atom.atomic_num) - @as(i32, atom.formal_charge);
    return @intCast(std.math.clamp(eff, 0, @as(i32, element.max_atomic_num)));
}

/// Default valence of an atom in its charge state, -1 when its element has
/// no valence model.
pub fn defaultValenceOf(atom: Atom) i8 {
    return element.defaultValence(effectiveAtomicNum(atom));
}

/// Negatively charged P, S, As and Se keep their own hypervalent states even
/// though they are isoelectronic with halogens and noble gases.
fn canBeHypervalent(atom: Atom, eff: u8) bool {
    return (eff > 16 and (atom.atomic_num == 15 or atom.atomic_num == 16)) or
        (eff > 34 and (atom.atomic_num == 33 or atom.atomic_num == 34));
}

/// Bond order sum with every aromatic bond counted as single: the lowest
/// valence any Kekule form could give the atom.
fn minBondOrderSum(mol: *const Mol, idx: AtomIdx) f64 {
    var twice: u32 = 0;
    for (mol.bondsOf(idx)) |bi| {
        const b = mol.bonds.items[bi];
        twice += if (b.is_aromatic or b.order == .aromatic) 2 else b.valenceTwiceFor(idx);
    }
    return @as(f64, @floatFromInt(twice)) / 2.0;
}

fn bondOrderSum(mol: *const Mol, idx: AtomIdx) f64 {
    var twice: u32 = 0;
    for (mol.bondsOf(idx)) |bi| twice += mol.bonds.items[bi].valenceTwiceFor(idx);
    return @as(f64, @floatFromInt(twice)) / 2.0;
}

/// Explicit valence of an atom: bond orders plus explicit hydrogens.
/// Returns `error.InvalidValence` in strict mode when it exceeds every
/// allowed valence.
pub fn calcExplicit(mol: *const Mol, idx: AtomIdx, strict: bool) ValenceError!i8 {
    return calcExplicitAs(mol, idx, mol.atoms.items[idx], strict);
}

/// `calcExplicit` for atom `idx` with the fields of `atom` in place of its
/// own.
fn calcExplicitAs(mol: *const Mol, idx: AtomIdx, atom: Atom, strict: bool) ValenceError!i8 {
    var accum = bondOrderSum(mol, idx) + @as(f64, @floatFromInt(atom.explicit_hs));

    const own_valences = element.valences(atom.atomic_num);
    const eff = effectiveAtomicNum(atom);
    const dv = element.defaultValence(eff);
    const valences = element.valences(eff);

    if (accum > @as(f64, @floatFromInt(dv)) and mol.isAromaticAtom(idx)) {
        // An aromatic atom over its default valence gets no hydrogens. Snap
        // down to the largest allowed valence not above the bond order sum:
        // the N in c1cccn1C sums to 4 but kekulizes to 3.
        var pval: i32 = dv;
        for (valences) |v| {
            if (v == -1 or @as(f64, @floatFromInt(v)) > accum) break;
            pval = v;
        }
        // Only if some Kekule form can actually reach that valence: `[nH]`
        // with three single bonds cannot, and stays overvalent.
        const min_accum = minBondOrderSum(mol, idx) + @as(f64, @floatFromInt(atom.explicit_hs));
        const p: f64 = @floatFromInt(pval);
        if (min_accum - p <= 0.1 and accum - p <= 1.5) accum = p;
    }
    // Round x.5 up: C1ccccC1 style input has carbons at 2.5 that should end
    // up with valence 3.
    accum += 0.1;
    const res: i32 = @intFromFloat(@round(accum));

    if (strict) {
        var max_valence: i32 = valences[valences.len - 1];
        var offset: i32 = 0;
        if (canBeHypervalent(atom, eff)) {
            max_valence = own_valences[own_valences.len - 1];
            offset -= atom.formal_charge;
        }
        // Two-coordinate hydride is accepted for historical compatibility.
        if (atom.atomic_num == 1 and atom.formal_charge == -1) max_valence = 2;
        if (max_valence >= 0 and own_valences[own_valences.len - 1] >= 0 and res + offset > max_valence) {
            return error.InvalidValence;
        }
    }
    // Absurd valences only matter to the strict check; elsewhere saturate so
    // that non-strict callers never fail.
    return std.math.cast(i8, res) orelse if (strict) error.InvalidValence else std.math.maxInt(i8);
}

/// Number of implicit hydrogens, given `explicit_valence` (bond orders plus
/// explicit hydrogens).
pub fn calcImplicit(mol: *const Mol, idx: AtomIdx, explicit_valence: i8, strict: bool) ValenceError!i8 {
    return calcImplicitAs(mol, idx, mol.atoms.items[idx], explicit_valence, strict);
}

fn calcImplicitAs(mol: *const Mol, idx: AtomIdx, atom: Atom, explicit_valence: i8, strict: bool) ValenceError!i8 {
    if (atom.no_implicit) return 0;
    if (atom.atomic_num == 0) return 0;
    // RDKit gives an atom with a bond-order query bond no implicit
    // hydrogens (`hasComplexBondTypeQuery` in `calculateImplicitValence`).
    for (mol.bondsOf(idx)) |bi| {
        if (mol.bonds.items[bi].query == .order) return 0;
    }

    if (explicit_valence == 0 and atom.radical_electrons == 0 and atom.atomic_num == 1) {
        return switch (atom.formal_charge) {
            1, -1 => 0,
            0 => 1,
            else => if (strict) error.InvalidValence else 0,
        };
    }

    var explicit_plus_rad: i32 = @as(i32, explicit_valence) + atom.radical_electrons;
    var eff = effectiveAtomicNum(atom);
    if (eff == 0) return 0;

    // Transition metals and friends have no default valence: never add Hs.
    const dv: i32 = element.defaultValence(eff);
    if (dv == -1) return 0;

    const own_valences = element.valences(atom.atomic_num);
    if (canBeHypervalent(atom, eff)) {
        eff = atom.atomic_num;
        explicit_plus_rad -= atom.formal_charge;
    }
    const valences = element.valences(eff);

    if (mol.isAromaticAtom(idx)) {
        // Aromatic atoms only fill up to the default valence.
        if (explicit_plus_rad <= dv) return @intCast(dv - explicit_plus_rad);
        var satisfied = false;
        for (valences) |v| {
            if (v <= 0) break;
            if (explicit_plus_rad == v) {
                satisfied = true;
                break;
            }
        }
        if (!satisfied and strict) return error.InvalidValence;
        return 0;
    }

    // Otherwise fill up to the next allowed valence.
    for (valences) |v| {
        if (v < 0) break;
        if (explicit_plus_rad <= v) return @intCast(v - explicit_plus_rad);
    }
    if (strict and valences[valences.len - 1] != -1 and own_valences[own_valences.len - 1] > 0) {
        return error.InvalidValence;
    }
    return 0;
}

/// The hydrogens atom `idx` has when it is read without brackets (no
/// hydrogen count of its own), with its bonds as they are: what a SMILES
/// writer may leave unsaid.
pub fn hydrogensWithoutBrackets(mol: *const Mol, idx: AtomIdx) i8 {
    var atom = mol.atoms.items[idx];
    atom.explicit_hs = 0;
    atom.no_implicit = false;
    const ev = calcExplicitAs(mol, idx, atom, false) catch unreachable;
    return calcImplicitAs(mol, idx, atom, ev, false) catch unreachable;
}

/// Recomputes `explicit_valence` and `implicit_hs` for one atom.
pub fn updateAtom(mol: *Mol, idx: AtomIdx, strict: bool) ValenceError!void {
    const ev = try calcExplicit(mol, idx, strict);
    const atom = &mol.atoms.items[idx];
    atom.explicit_valence = ev;
    atom.implicit_hs = try calcImplicit(mol, idx, ev, strict);
}

/// Recomputes valences for every atom.
pub fn update(mol: *Mol, strict: bool, diag: ?*Diagnostic) ValenceError!void {
    for (0..mol.numAtoms()) |i| {
        updateAtom(mol, @intCast(i), strict) catch |err| {
            if (diag) |d| d.atom = @intCast(i);
            return err;
        };
    }
}

/// Assigns radical electron counts to atoms that cannot take implicit
/// hydrogens (bracket atoms), from the gap between their bonding and the
/// octet. Expects a kekulized molecule.
pub fn assignRadicals(mol: *Mol) void {
    for (mol.atoms.items, 0..) |*atom, i| {
        if (!atom.no_implicit or atom.atomic_num == 0) continue;
        const idx: AtomIdx = @intCast(i);
        const valences = element.valences(atom.atomic_num);
        const chg: i32 = atom.formal_charge;
        const n_outer: i32 = element.outerElectrons(atom.atomic_num);

        if (hasValenceModel(atom.atomic_num)) {
            const accum = bondOrderSum(mol, idx) + @as(f64, @floatFromInt(atom.explicit_hs));
            const total: i32 = @intFromFloat(accum + 0.1);
            const base: i32 = if (atom.atomic_num <= 2) 2 else 8;

            // Later (more electronegative) elements fill towards the octet.
            var radicals = base - n_outer - total + chg;
            if (radicals < 0) {
                radicals = 0;
                if (valences.len > 1) {
                    for (valences) |v| {
                        if (@as(i32, v) - total + chg >= 0) {
                            radicals = @as(i32, v) - total + chg;
                            break;
                        }
                    }
                }
            }
            // Earlier elements are limited by the electrons they have.
            const radicals2 = n_outer - total - chg;
            if (radicals2 >= 0) radicals = @min(radicals, radicals2);
            atom.radical_electrons = @intCast(radicals);
        } else if (mol.degree(idx) > 0) {
            atom.radical_electrons = 0;
        } else {
            const n_valence = @max(n_outer - chg, 0);
            atom.radical_electrons = @intCast(@mod(n_valence, 2));
        }
    }
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

fn expectHs(smiles: []const u8, expected: []const u8) !void {
    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    try update(&m, true, null);
    try testing.expectEqual(expected.len, m.atoms.items.len);
    for (m.atoms.items, expected) |a, e| try testing.expectEqual(e, a.totalHs());
}

test "implicit hydrogens on organic atoms" {
    try expectHs("C", &.{4});
    try expectHs("CC=O", &.{ 3, 1, 0 });
    try expectHs("N", &.{3});
    try expectHs("O", &.{2});
    try expectHs("CS(=O)(=O)C", &.{ 3, 0, 0, 0, 3 });
    try expectHs("CS(C)=O", &.{ 3, 0, 3, 0 });
    try expectHs("CP(=O)(O)O", &.{ 3, 0, 0, 1, 1 });
    try expectHs("Cl", &.{1});
    try expectHs("C#N", &.{ 1, 0 });
}

test "bracket atoms take no implicit hydrogens" {
    try expectHs("[CH3][C].[NH4+]", &.{ 3, 0, 4 });
    try expectHs("[Na+].[Cl-]", &.{ 0, 0 });
}

test "aromatic atoms" {
    try expectHs("c1ccccc1", &.{ 1, 1, 1, 1, 1, 1 });
    try expectHs("c1ccncc1", &.{ 1, 1, 1, 0, 1, 1 });
    try expectHs("c1cc[nH]c1", &.{ 1, 1, 1, 1, 1 });
    try expectHs("c1ccsc1", &.{ 1, 1, 1, 0, 1 });
    try expectHs("Cn1cccc1", &.{ 3, 0, 1, 1, 1, 1 });
}

test "valence errors" {
    var m = try parseRaw(testing.allocator, "C(C)(C)(C)(C)C", null);
    defer m.deinit();
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidValence, update(&m, true, &diag));
    try testing.expectEqual(@as(AtomIdx, 0), diag.atom);
    try update(&m, false, null);

    var f = try parseRaw(testing.allocator, "FC(F)=F", null);
    defer f.deinit();
    try testing.expectError(error.InvalidValence, update(&f, true, null));
}

test "aromatic atoms cannot hide extra bonds" {
    var m = try parseRaw(testing.allocator, "C[nH]1CCCCC1", null);
    defer m.deinit();
    try testing.expectError(error.InvalidValence, update(&m, true, null));
}

test "charged atoms use the isoelectronic element" {
    try expectHs("C[N+](C)(C)C", &.{ 3, 0, 3, 3, 3 });
    try expectHs("C[O-]", &.{ 3, 0 });
    try expectHs("C[S-]", &.{ 3, 0 });
    // [N+] with implicit Hs allowed behaves like carbon.
    var m = try parseRaw(testing.allocator, "C[N+](=O)[O-]", null);
    defer m.deinit();
    try update(&m, true, null);
}

test "radicals" {
    var m = try parseRaw(testing.allocator, "[CH3].[OH].[C].[Na].[Fe].[O-]C", null);
    defer m.deinit();
    try update(&m, true, null);
    assignRadicals(&m);
    const a = m.atoms.items;
    try testing.expectEqual(@as(u8, 1), a[0].radical_electrons);
    try testing.expectEqual(@as(u8, 1), a[1].radical_electrons);
    try testing.expectEqual(@as(u8, 4), a[2].radical_electrons);
    try testing.expectEqual(@as(u8, 1), a[3].radical_electrons);
    try testing.expectEqual(@as(u8, 0), a[4].radical_electrons);
    try testing.expectEqual(@as(u8, 0), a[5].radical_electrons);
}
