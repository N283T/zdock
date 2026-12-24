//! Molecular descriptors that need no substructure search engine.
//!
//! Definitions follow RDKit (`MolProps.cpp`, `Descriptors/Lipinski.cpp`,
//! `Descriptors/MolSurf.cpp`) so that values can be compared one to one.
//! Where RDKit defines a descriptor by a SMARTS pattern, the pattern is
//! quoted next to the hand-written predicate that implements it. Crippen
//! logP and molar refractivity, which do run on the SMARTS matcher and need
//! a pattern table compiled first, are in `crippen.zig`.
//!
//! All functions expect a sanitized molecule (`parseSmiles` with default
//! options): valences computed and aromaticity perceived.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = @import("rings.zig").RingInfo;
const relevant_cycles = @import("relevant_cycles.zig");

/// Gasteiger partial charges, one per atom; see `gasteiger.zig`.
pub const gasteigerCharges = @import("gasteiger.zig").charges;

/// Electron rest mass in unified atomic mass units, as used by RDKit.
pub const electron_mass: f64 = 0.00054857991;

// ---------------------------------------------------------------------------
// Atom-level helpers shared by the pattern ports.

/// Hydrogens on `atom` that are graph atoms of their own (isotopes and the
/// like), which `Atom.totalHs` does not see.
fn hydrogenNeighbors(mol: *const Mol, atom: AtomIdx) u32 {
    var n: u32 = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == 1) n += 1;
    }
    return n;
}

/// SMARTS `H<n>`: every hydrogen on the atom, counted or drawn.
fn hCount(mol: *const Mol, atom: AtomIdx) u32 {
    return mol.atoms.items[atom].totalHs() + hydrogenNeighbors(mol, atom);
}

/// SMARTS `X<n>`: neighbours plus hydrogen count.
fn totalDegree(mol: *const Mol, atom: AtomIdx) u32 {
    return mol.degree(atom) + mol.atoms.items[atom].totalHs();
}

/// SMARTS `v<n>`.
fn totalValence(a: Atom) i32 {
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    return @as(i32, a.explicit_valence) + implicit;
}

/// An upper-case SMARTS symbol: the element, not aromatic.
fn isAliphatic(a: Atom, atomic_num: u8) bool {
    return a.atomic_num == atomic_num and !a.is_aromatic;
}

fn isAliphaticOneOf(a: Atom, comptime atomic_nums: []const u8) bool {
    if (a.is_aromatic) return false;
    inline for (atomic_nums) |z| {
        if (a.atomic_num == z) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Composition and mass.

/// Mass of an atom without its hydrogens: the isotope's exact mass when the
/// atom has an isotope label, the standard atomic weight otherwise. An
/// isotope missing from the table weighs its mass number.
pub fn atomMass(a: Atom) f64 {
    if (a.isotope == 0) return element.atomicWeight(a.atomic_num);
    if (element.isotopeMass(a.atomic_num, a.isotope)) |m| return m;
    return if (a.atomic_num == 0) 0.0 else @floatFromInt(a.isotope);
}

/// Average molecular weight. Isotope-labelled atoms count with their
/// isotope mass.
pub fn molWeight(mol: *const Mol) f64 {
    var sum: f64 = 0;
    const h = element.atomicWeight(1);
    for (mol.atoms.items) |a| {
        sum += atomMass(a);
        sum += @as(f64, @floatFromInt(a.totalHs())) * h;
    }
    return sum;
}

/// Monoisotopic mass: every unlabelled atom as its most abundant isotope,
/// corrected for the electrons gained or lost with the formal charge.
pub fn exactMass(mol: *const Mol) f64 {
    var sum: f64 = 0;
    var n_h: u32 = 0;
    for (mol.atoms.items) |a| {
        sum += if (a.isotope == 0) element.commonIsotopeMass(a.atomic_num) else atomMass(a);
        sum -= electron_mass * @as(f64, @floatFromInt(a.formal_charge));
        n_h += a.totalHs();
    }
    return sum + @as(f64, @floatFromInt(n_h)) * element.commonIsotopeMass(1);
}

/// Net formal charge.
pub fn formalCharge(mol: *const Mol) i32 {
    var q: i32 = 0;
    for (mol.atoms.items) |a| q += a.formal_charge;
    return q;
}

fn symbolLessThan(_: void, a: u8, b: u8) bool {
    return std.mem.lessThan(u8, element.symbol(a), element.symbol(b));
}

/// Molecular formula in Hill order with a charge suffix ("C2H6O",
/// "H4N+", "O4S-2"), like RDKit's `CalcMolFormula` with default options:
/// carbon, then hydrogen, then the other elements alphabetically; hydrogen
/// comes second even without carbon; isotopes are not distinguished.
/// The caller owns the returned string.
pub fn formula(allocator: Allocator, mol: *const Mol) Allocator.Error![]u8 {
    var counts: [element.max_atomic_num + 1]u32 = @splat(0);
    for (mol.atoms.items) |a| {
        counts[a.atomic_num] += 1;
        counts[1] += a.totalHs();
    }

    var order: [element.max_atomic_num + 1]u8 = undefined;
    var n: usize = 0;
    for (counts, 0..) |c, z| {
        if (c == 0 or z == 6 or z == 1) continue;
        order[n] = @intCast(z);
        n += 1;
    }
    std.mem.sort(u8, order[0..n], {}, symbolLessThan);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const leading = [_]u8{ 6, 1 };
    for (leading) |z| {
        if (counts[z] != 0) try appendElement(allocator, &out, z, counts[z]);
    }
    for (order[0..n]) |z| try appendElement(allocator, &out, z, counts[z]);

    const charge = formalCharge(mol);
    if (charge != 0) {
        try out.append(allocator, if (charge > 0) '+' else '-');
        if (@abs(charge) > 1) try out.print(allocator, "{d}", .{@abs(charge)});
    }
    return out.toOwnedSlice(allocator);
}

fn appendElement(allocator: Allocator, out: *std.ArrayList(u8), atomic_num: u8, n: u32) Allocator.Error!void {
    try out.appendSlice(allocator, element.symbol(atomic_num));
    if (n > 1) try out.print(allocator, "{d}", .{n});
}

/// Atoms other than hydrogen. Dummy atoms (`*`) are not counted, as in
/// RDKit's `GetNumHeavyAtoms`.
pub fn heavyAtomCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items) |a| n += @intFromBool(a.atomic_num > 1);
    return n;
}

/// Atoms that are neither carbon nor hydrogen (SMARTS `[!#6;!#1]`), which
/// includes dummy atoms.
pub fn heteroatomCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items) |a| n += @intFromBool(a.atomic_num != 6 and a.atomic_num != 1);
    return n;
}

/// Fraction of carbon atoms with four neighbours, hydrogens included.
/// Zero for a molecule without carbon.
pub fn fractionCsp3(mol: *const Mol) f64 {
    var n_c: u32 = 0;
    var n_sp3: u32 = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num != 6) continue;
        n_c += 1;
        n_sp3 += @intFromBool(totalDegree(mol, @intCast(i)) == 4);
    }
    if (n_c == 0) return 0;
    return @as(f64, @floatFromInt(n_sp3)) / @as(f64, @floatFromInt(n_c));
}

// ---------------------------------------------------------------------------
// Rings.

/// Size of a smallest set of smallest rings. Unlike the rings themselves
/// this number does not depend on a choice: it is the number of ring bonds
/// minus ring atoms plus ring systems.
pub fn ringCount(mol: *Mol) Allocator.Error!u32 {
    const info = try mol.ringInfo();
    return @intCast(info.numSssr());
}

/// Number of relevant cycles, every member of every family (RDKit's
/// `CalcNumRings`, `Descriptors.RingCount`): cubane has six, a
/// beta-cyclodextrin 70 (7 pyranoses and 2^6 equally long macrocycles).
pub fn relevantRingCount(mol: *Mol) Allocator.Error!u32 {
    var set = try relevant_cycles.ofMol(mol.allocator, mol);
    defer set.deinit();
    return @intCast(set.numRings());
}

/// Rings whose bonds are all aromatic, counted over the relevant cycles so
/// the result does not depend on which SSSR was picked.
pub fn aromaticRingCount(mol: *Mol) Allocator.Error!u32 {
    const info = try mol.ringInfo();
    var n: u32 = 0;
    for (info.bond_rings) |ring| {
        for (ring) |bi| {
            if (!mol.bonds.items[bi].is_aromatic) break;
        } else n += 1;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Hydrogen bonding.

/// Number of nitrogen and oxygen atoms (Lipinski's acceptor count; RDKit
/// `NOCount`, `CalcNumLipinskiHBA`).
pub fn lipinskiAcceptorCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items) |a| n += @intFromBool(a.atomic_num == 7 or a.atomic_num == 8);
    return n;
}

/// Number of hydrogens on nitrogen and oxygen (Lipinski's donor count; RDKit
/// `NHOHCount`, `CalcNumLipinskiHBD`). Counts hydrogens, not atoms: an
/// amine NH2 contributes two.
pub fn lipinskiDonorCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num == 7 or a.atomic_num == 8) n += hCount(mol, @intCast(i));
    }
    return n;
}

/// Hydrogen-bond donor atoms (RDKit `CalcNumHBD`):
/// `[N&!H0&v3,N&!H0&+1&v4,O&H1&+0,S&H1&+0,n&H1&+0]`.
pub fn hBondDonorCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (0..mol.numAtoms()) |i| n += @intFromBool(isDonor(mol, @intCast(i)));
    return n;
}

fn isDonor(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    const h = hCount(mol, atom);
    switch (a.atomic_num) {
        7 => {
            if (a.is_aromatic) return h == 1 and a.formal_charge == 0;
            const v = totalValence(a);
            return h != 0 and (v == 3 or (v == 4 and a.formal_charge == 1));
        },
        8, 16 => return !a.is_aromatic and h == 1 and a.formal_charge == 0,
        else => return false,
    }
}

/// `$(*=[O,N,P,S])`, optionally `$(*=!@[O,N,P,S])`.
fn hasDoubleBondToHetero(mol: *const Mol, info: *const RingInfo, atom: AtomIdx, acyclic_only: bool) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order != .double) continue;
        if (acyclic_only and info.isBondInRing(bi)) continue;
        if (isAliphaticOneOf(mol.atoms.items[mol.neighbor(atom, bi)], &.{ 7, 8, 15, 16 })) return true;
    }
    return false;
}

/// Hydrogen-bond acceptor atoms (RDKit `CalcNumHBA`):
///
///     [$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),
///      $([O,S;H0;v2]),
///      $([O,S;-]),
///      $([N;v3;!$(N-*=!@[O,N,P,S])]),
///      $([nH0X2,o,s;+0])]
pub fn hBondAcceptorCount(mol: *Mol) Allocator.Error!u32 {
    const info = try mol.ringInfo();
    var n: u32 = 0;
    for (0..mol.numAtoms()) |i| n += @intFromBool(isAcceptor(mol, info, @intCast(i)));
    return n;
}

fn isAcceptor(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    if (a.atomic_num != 7 and a.atomic_num != 8 and a.atomic_num != 16) return false;
    const h = hCount(mol, atom);
    if (a.is_aromatic) {
        if (a.formal_charge != 0) return false;
        return a.atomic_num != 7 or (h == 0 and totalDegree(mol, atom) == 2);
    }
    const v = totalValence(a);
    if (a.atomic_num == 7) {
        if (v != 3) return false;
        // Amide-like nitrogens (next to an acyclic C=O, S=O, C=N, ...) do
        // not accept.
        for (mol.bondsOf(atom)) |bi| {
            if (mol.bonds.items[bi].order != .single) continue;
            if (hasDoubleBondToHetero(mol, info, mol.neighbor(atom, bi), true)) return false;
        }
        return true;
    }
    if (a.formal_charge == -1) return true;
    if (v != 2) return false;
    if (h == 0) return true;
    if (h != 1) return false;
    // Hydroxyl and thiol, unless acidic (carboxylic, sulfonic, ...).
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order != .single) continue;
        if (!hasDoubleBondToHetero(mol, info, mol.neighbor(atom, bi), false)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Rotatable bonds.

/// A SMARTS bond left implicit between two atoms: single or aromatic.
fn isDefaultBond(b: mol_mod.Bond) bool {
    return b.order == .single or b.order == .aromatic;
}

/// `$(C(X)(X)X)` for a halogen X: an aliphatic carbon with three of them.
fn isTrihalomethyl(mol: *const Mol, atom: AtomIdx, halogen: u8) bool {
    var n: u32 = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (!isDefaultBond(mol.bonds.items[bi])) continue;
        n += @intFromBool(mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == halogen);
    }
    return n >= 3;
}

/// `[CH3]`.
fn isMethyl(mol: *const Mol, atom: AtomIdx) bool {
    return isAliphatic(mol.atoms.items[atom], 6) and hCount(mol, atom) == 3;
}

/// `$(C([CH3])([CH3])[CH3])`.
fn isTertButylCarbon(mol: *const Mol, atom: AtomIdx) bool {
    var n: u32 = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (!isDefaultBond(mol.bonds.items[bi])) continue;
        n += @intFromBool(isMethyl(mol, mol.neighbor(atom, bi)));
    }
    return n >= 3;
}

/// The end of a bond that never counts as rotatable:
/// `[$(*#*),D1,$(C(F)(F)F),$(C(Cl)(Cl)Cl),$(C(Br)(Br)Br),$(C([CH3])([CH3])[CH3]),$([CH3])]`.
fn isRotorBlocker(mol: *const Mol, atom: AtomIdx) bool {
    if (mol.degree(atom) == 1) return true;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order == .triple) return true;
    }
    if (!isAliphatic(mol.atoms.items[atom], 6)) return false;
    return hCount(mol, atom) == 3 or
        isTrihalomethyl(mol, atom, 9) or isTrihalomethyl(mol, atom, 17) or isTrihalomethyl(mol, atom, 35) or
        isTertButylCarbon(mol, atom);
}

/// `[CD3]=[N,O,S]`: the carbon of an amide, ester, amidine, ...
fn isAmideCarbon(mol: *const Mol, atom: AtomIdx) bool {
    if (!isAliphatic(mol.atoms.items[atom], 6) or mol.degree(atom) != 3) return false;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order != .double) continue;
        if (isAliphaticOneOf(mol.atoms.items[mol.neighbor(atom, bi)], &.{ 7, 8, 16 })) return true;
    }
    return false;
}

/// `[#7,O,S!D1]`: the heteroatom on the other side.
fn isAmidePartner(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    return a.atomic_num == 7 or isAliphatic(a, 8) or (isAliphatic(a, 16) and mol.degree(atom) != 1);
}

/// Whether the atom sits on either side of an acyclic amide-like single
/// bond, whose rotation is hindered:
///
///     $([CD3](=[N,O,S])-!@[#7,O,S!D1])   $([#7,O,S!D1]-!@[CD3]=[N,O,S])
///
/// RDKit's pattern also lists `$([CD3](=[N+])-!@[#7!D1])` and its mirror
/// image; everything they match is already matched by the two above.
fn isInAmideBond(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) bool {
    const as_carbon = isAmideCarbon(mol, atom);
    const as_partner = isAmidePartner(mol, atom);
    if (!as_carbon and !as_partner) return false;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order != .single or info.isBondInRing(bi)) continue;
        const nbr = mol.neighbor(atom, bi);
        if (as_carbon and isAmidePartner(mol, nbr)) return true;
        if (as_partner and isAmideCarbon(mol, nbr)) return true;
    }
    return false;
}

/// Number of rotatable bonds, RDKit's strict definition
/// (`CalcNumRotatableBonds` default): acyclic single bonds between two
/// non-terminal atoms, leaving out bonds to triple-bonded atoms, to CH3,
/// CF3, CCl3, CBr3 and tert-butyl carbons, and bonds from an atom that takes
/// part in an amide-like bond.
///
/// The SMARTS is `[!B;!A]-,:;!@[!B]` with `B` the blocker pattern of
/// `isRotorBlocker` and `A` the amide patterns of `isInAmideBond`. It is not
/// symmetric: one end only has to pass `!B`. A bond counts when either
/// assignment of its two atoms matches.
pub fn rotatableBondCount(mol: *Mol) Allocator.Error!u32 {
    const info = try mol.ringInfo();
    var n: u32 = 0;
    for (mol.bonds.items, 0..) |b, i| {
        if (!isDefaultBond(b) or info.isBondInRing(@intCast(i))) continue;
        if (isRotorBlocker(mol, b.begin) or isRotorBlocker(mol, b.end)) continue;
        if (isInAmideBond(mol, info, b.begin) and isInAmideBond(mol, info, b.end)) continue;
        n += 1;
    }
    return n;
}

/// The bonds `rotatableBondCount` counts, in bond order. The molecule must
/// not have hydrogens as atoms (their degree would hide terminal atoms); see
/// `conformers.rotors` for one that has. The caller owns the slice.
pub fn rotatableBonds(allocator: Allocator, mol: *Mol) Allocator.Error![]mol_mod.BondIdx {
    const info = try mol.ringInfo();
    var out: std.ArrayList(mol_mod.BondIdx) = .empty;
    errdefer out.deinit(allocator);
    for (mol.bonds.items, 0..) |b, i| {
        if (!isDefaultBond(b) or info.isBondInRing(@intCast(i))) continue;
        if (isRotorBlocker(mol, b.begin) or isRotorBlocker(mol, b.end)) continue;
        if (isInAmideBond(mol, info, b.begin) and isInAmideBond(mol, info, b.end)) continue;
        try out.append(allocator, @intCast(i));
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Stereo.

/// Tetrahedral stereocentres without a specified configuration; see
/// `stereo.countUnspecifiedCenters` for what counts.
pub fn unspecifiedStereocenterCount(allocator: Allocator, mol: *Mol) Allocator.Error!u32 {
    return stereo.countUnspecifiedCenters(allocator, mol);
}

/// Tetrahedral stereocentres, specified or not. The specified ones are the
/// chirality marks left after zchem's stereo perception, which removes
/// marks that mean nothing.
pub fn stereocenterCount(allocator: Allocator, mol: *Mol) Allocator.Error!u32 {
    var n = try unspecifiedStereocenterCount(allocator, mol);
    for (mol.atoms.items) |a| n += @intFromBool(a.chiral_tag != .none);
    return n;
}

// ---------------------------------------------------------------------------
// Topological polar surface area.

pub const TpsaOptions = struct {
    /// Add the sulfur and phosphorus contributions of Ertl's table. RDKit
    /// leaves them out by default, and so does this.
    include_s_and_p: bool = false,
};

/// What Ertl's table looks at: heavy-atom neighbours, hydrogens, charge and
/// the number of bonds of each kind.
const PolarEnv = struct {
    nbrs: i32,
    hs: i32,
    charge: i32,
    single: i32 = 0,
    double: i32 = 0,
    triple: i32 = 0,
    aromatic: i32 = 0,
    in_3ring: bool,
};

fn polarEnv(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) PolarEnv {
    const a = mol.atoms.items[atom];
    var env: PolarEnv = .{
        .nbrs = @intCast(mol.degree(atom)),
        .hs = a.totalHs(),
        .charge = a.formal_charge,
        .in_3ring = info.minAtomRingSize(atom) == 3,
    };
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        if (mol.atoms.items[b.other(atom)].atomic_num == 1) {
            env.nbrs -= 1;
            env.hs += 1;
        } else if (b.is_aromatic) {
            env.aromatic += 1;
        } else switch (b.order) {
            .single => env.single += 1,
            .double => env.double += 1,
            .triple => env.triple += 1,
            // Dative, zero-order and quadruple bonds count as neighbours
            // but fit no row of the table.
            else => {},
        }
    }
    return env;
}

/// One row of the contribution table: hydrogens, charge, then the number of
/// single, double, triple and aromatic bonds. The bond counts of every row
/// add up to its number of neighbours, so comparing all four is the same as
/// RDKit's comparing only the non-zero ones.
const PolarRow = struct {
    hs: i32,
    charge: i32,
    bonds: [4]i32,
    value: f64,
    /// Value when the atom is in a three-membered ring, if different.
    value_3ring: ?f64 = null,
};

fn lookUp(rows: []const PolarRow, e: PolarEnv) ?f64 {
    for (rows) |row| {
        const total = row.bonds[0] + row.bonds[1] + row.bonds[2] + row.bonds[3];
        if (total != e.nbrs or row.hs != e.hs or row.charge != e.charge) continue;
        if (row.bonds[0] != e.single or row.bonds[1] != e.double or
            row.bonds[2] != e.triple or row.bonds[3] != e.aromatic) continue;
        return if (e.in_3ring) row.value_3ring orelse row.value else row.value;
    }
    return null;
}

// Contributions from Ertl, Rohde and Selzer, J. Med. Chem. 43 (2000) 3714,
// as tabulated in RDKit's `getTPSAAtomContribs`.

const nitrogen_rows = [_]PolarRow{
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 0, 1, 0 }, .value = 23.79 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 0, 1, 0, 0 }, .value = 23.85 },
    .{ .hs = 2, .charge = 0, .bonds = .{ 1, 0, 0, 0 }, .value = 26.02 },
    .{ .hs = 2, .charge = 1, .bonds = .{ 0, 1, 0, 0 }, .value = 25.59 },
    .{ .hs = 3, .charge = 1, .bonds = .{ 1, 0, 0, 0 }, .value = 27.64 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 1, 1, 0, 0 }, .value = 12.36 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 1, 1, 0 }, .value = 13.60 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 2, 0, 0, 0 }, .value = 12.03, .value_3ring = 21.94 },
    .{ .hs = 0, .charge = 1, .bonds = .{ 1, 0, 1, 0 }, .value = 4.36 },
    .{ .hs = 1, .charge = 1, .bonds = .{ 1, 1, 0, 0 }, .value = 13.97 },
    .{ .hs = 2, .charge = 1, .bonds = .{ 2, 0, 0, 0 }, .value = 16.61 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 0, 0, 2 }, .value = 12.89 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 0, 0, 0, 2 }, .value = 15.79 },
    .{ .hs = 1, .charge = 1, .bonds = .{ 0, 0, 0, 2 }, .value = 14.14 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 3, 0, 0, 0 }, .value = 3.24, .value_3ring = 3.01 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 1, 2, 0, 0 }, .value = 11.68 },
    .{ .hs = 0, .charge = 1, .bonds = .{ 2, 1, 0, 0 }, .value = 3.01 },
    .{ .hs = 1, .charge = 1, .bonds = .{ 3, 0, 0, 0 }, .value = 4.44 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 0, 0, 3 }, .value = 4.41 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 1, 0, 0, 2 }, .value = 4.93 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 1, 0, 2 }, .value = 8.39 },
    .{ .hs = 0, .charge = 1, .bonds = .{ 0, 0, 0, 3 }, .value = 4.10 },
    .{ .hs = 0, .charge = 1, .bonds = .{ 1, 0, 0, 2 }, .value = 3.88 },
    .{ .hs = 0, .charge = 1, .bonds = .{ 4, 0, 0, 0 }, .value = 0.0 },
};

const oxygen_rows = [_]PolarRow{
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 1, 0, 0 }, .value = 17.07 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 1, 0, 0, 0 }, .value = 20.23 },
    .{ .hs = 0, .charge = -1, .bonds = .{ 1, 0, 0, 0 }, .value = 23.06 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 2, 0, 0, 0 }, .value = 9.23, .value_3ring = 12.53 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 0, 0, 2 }, .value = 13.14 },
};

const phosphorus_rows = [_]PolarRow{
    .{ .hs = 0, .charge = 0, .bonds = .{ 1, 1, 0, 0 }, .value = 34.14 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 3, 0, 0, 0 }, .value = 13.59 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 2, 1, 0, 0 }, .value = 23.47 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 3, 1, 0, 0 }, .value = 9.81 },
};

const sulfur_rows = [_]PolarRow{
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 1, 0, 0 }, .value = 32.09 },
    .{ .hs = 1, .charge = 0, .bonds = .{ 1, 0, 0, 0 }, .value = 38.80 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 2, 0, 0, 0 }, .value = 25.30 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 0, 0, 2 }, .value = 28.24 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 0, 1, 0, 2 }, .value = 21.70 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 2, 1, 0, 0 }, .value = 19.21 },
    .{ .hs = 0, .charge = 0, .bonds = .{ 2, 2, 0, 0 }, .value = 8.38 },
};

/// Ertl's fallback for nitrogen and oxygen environments missing from the
/// table.
fn estimate(base: f64, per_neighbor: f64, e: PolarEnv) f64 {
    const v = base - @as(f64, @floatFromInt(e.nbrs)) * per_neighbor + @as(f64, @floatFromInt(e.hs)) * 1.5;
    return @max(v, 0.0);
}

fn polarContribution(mol: *const Mol, info: *const RingInfo, atom: AtomIdx, options: TpsaOptions) f64 {
    const z = mol.atoms.items[atom].atomic_num;
    if (z != 7 and z != 8 and !(options.include_s_and_p and (z == 15 or z == 16))) return 0.0;
    const e = polarEnv(mol, info, atom);
    return switch (z) {
        7 => lookUp(&nitrogen_rows, e) orelse estimate(30.5, 8.2, e),
        8 => lookUp(&oxygen_rows, e) orelse estimate(28.5, 8.6, e),
        15 => lookUp(&phosphorus_rows, e) orelse 0.0,
        else => lookUp(&sulfur_rows, e) orelse 0.0,
    };
}

/// Topological polar surface area in square Angstrom (Ertl's fragment
/// method, RDKit `CalcTPSA`).
pub fn tpsa(mol: *Mol, options: TpsaOptions) Allocator.Error!f64 {
    const info = try mol.ringInfo();
    var sum: f64 = 0;
    for (0..mol.numAtoms()) |i| sum += polarContribution(mol, info, @intCast(i), options);
    return sum;
}

// ---------------------------------------------------------------------------
// Amides, ring kinds, spiro and bridgehead atoms, electrons.

/// Number of `C(=[O;!R])N` matches (`CalcNumAmideBonds`): an aliphatic
/// carbon with a double bond to a non-ring oxygen and a single bond to an
/// aliphatic nitrogen. Matches are unique atom sets, so a urea counts twice.
pub fn amideBondCount(mol: *Mol) Allocator.Error!u32 {
    const info = try mol.ringInfo();
    var n: u32 = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (!isAliphatic(a, 6)) continue;
        var oxygens: u32 = 0;
        var nitrogens: u32 = 0;
        for (mol.bondsOf(@intCast(i))) |bi| {
            const b = mol.bonds.items[bi];
            const nbr_idx = b.other(@intCast(i));
            const nbr = mol.atoms.items[nbr_idx];
            if (b.order == .double and !b.is_aromatic and isAliphatic(nbr, 8) and !info.isAtomInRing(nbr_idx)) {
                oxygens += 1;
            } else if (isDefaultBond(b) and isAliphatic(nbr, 7)) {
                nitrogens += 1;
            }
        }
        n += oxygens * nitrogens;
    }
    return n;
}

/// Ring counts of RDKit's `Lipinski` module, over every relevant cycle
/// (`relevant_cycles`), RDKit's ring set.
pub const RingKinds = struct {
    /// `NumHeterocycles`: rings with an atom other than carbon.
    heterocycles: u32 = 0,
    /// `NumSaturatedRings`: every bond single and not aromatic.
    saturated: u32 = 0,
    /// `NumAliphaticRings`: at least one bond not aromatic.
    aliphatic: u32 = 0,
    aromatic_heterocycles: u32 = 0,
    aromatic_carbocycles: u32 = 0,
    saturated_heterocycles: u32 = 0,
    saturated_carbocycles: u32 = 0,
    aliphatic_heterocycles: u32 = 0,
    aliphatic_carbocycles: u32 = 0,
};

pub fn ringKinds(mol: *Mol) Allocator.Error!RingKinds {
    var set = try relevant_cycles.ofMol(mol.allocator, mol);
    defer set.deinit();
    return ringKindsIn(mol, &set);
}

/// `ringKinds` with the relevant cycles already found.
pub fn ringKindsIn(mol: *const Mol, set: *const relevant_cycles.Set) RingKinds {
    var kinds: RingKinds = .{};
    for (set.bond_rings, set.atom_rings) |bond_ring, atom_ring| {
        var all_aromatic = true;
        var all_single = true;
        for (bond_ring) |bi| {
            const b = mol.bonds.items[bi];
            if (!b.is_aromatic) all_aromatic = false;
            if (b.order != .single or b.is_aromatic) all_single = false;
        }
        var hetero = false;
        for (atom_ring) |ai| {
            if (mol.atoms.items[ai].atomic_num != 6) hetero = true;
        }
        if (hetero) kinds.heterocycles += 1;
        if (all_single) {
            kinds.saturated += 1;
            if (hetero) kinds.saturated_heterocycles += 1 else kinds.saturated_carbocycles += 1;
        }
        if (!all_aromatic) {
            kinds.aliphatic += 1;
            if (hetero) kinds.aliphatic_heterocycles += 1 else kinds.aliphatic_carbocycles += 1;
        } else if (hetero) {
            kinds.aromatic_heterocycles += 1;
        } else {
            kinds.aromatic_carbocycles += 1;
        }
    }
    return kinds;
}

/// Atoms shared by exactly one pair of rings that has no other atom in
/// common (`CalcNumSpiroAtoms`).
pub fn spiroAtomCount(mol: *Mol) Allocator.Error!u32 {
    const allocator = mol.allocator;
    const info = try mol.ringInfo();
    const stamp = try allocator.alloc(u32, mol.numAtoms());
    defer allocator.free(stamp);
    @memset(stamp, 0);
    const is_spiro = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(is_spiro);
    @memset(is_spiro, false);
    for (info.atom_rings, 0..) |ri, i| {
        for (ri) |a| stamp[a] = @intCast(i + 1);
        for (info.atom_rings[i + 1 ..]) |rj| {
            var shared: u32 = 0;
            var last: AtomIdx = 0;
            for (rj) |a| {
                if (stamp[a] == i + 1) {
                    shared += 1;
                    last = a;
                }
            }
            if (shared == 1) is_spiro[last] = true;
        }
    }
    var n: u32 = 0;
    for (is_spiro) |s| n += @intFromBool(s);
    return n;
}

/// Ring atoms where two rings that share a bond path of at least two bonds
/// meet: the end atoms of the shared path (`CalcNumBridgeheadAtoms`, which
/// counts the atoms of the shared bonds that have one shared bond only).
pub fn bridgeheadAtomCount(mol: *Mol) Allocator.Error!u32 {
    const allocator = mol.allocator;
    const info = try mol.ringInfo();
    const stamp = try allocator.alloc(u32, mol.numBonds());
    defer allocator.free(stamp);
    @memset(stamp, 0);
    const counts = try allocator.alloc(u8, mol.numAtoms());
    defer allocator.free(counts);
    @memset(counts, 0);
    const is_bridgehead = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(is_bridgehead);
    @memset(is_bridgehead, false);
    var shared: std.ArrayList(BondIdx) = .empty;
    defer shared.deinit(allocator);

    for (info.bond_rings, 0..) |ri, i| {
        for (ri) |b| stamp[b] = @intCast(i + 1);
        for (info.bond_rings[i + 1 ..]) |rj| {
            shared.clearRetainingCapacity();
            for (rj) |b| {
                if (stamp[b] == i + 1) try shared.append(allocator, b);
            }
            if (shared.items.len < 2) continue;
            for (shared.items) |b| {
                counts[mol.bonds.items[b].begin] += 1;
                counts[mol.bonds.items[b].end] += 1;
            }
            for (shared.items) |b| {
                for ([2]AtomIdx{ mol.bonds.items[b].begin, mol.bonds.items[b].end }) |a| {
                    if (counts[a] == 1) is_bridgehead[a] = true;
                }
            }
            for (shared.items) |b| {
                counts[mol.bonds.items[b].begin] = 0;
                counts[mol.bonds.items[b].end] = 0;
            }
        }
    }
    var n: u32 = 0;
    for (is_bridgehead) |s| n += @intFromBool(s);
    return n;
}

/// Same as `lipinskiDonorCount` (RDKit's `NHOHCount`).
pub const nhohCount = lipinskiDonorCount;
/// Same as `lipinskiAcceptorCount` (RDKit's `NOCount`).
pub const noCount = lipinskiAcceptorCount;

/// Valence electrons (`Descriptors.NumValenceElectrons`): outer electrons of
/// each atom minus its formal charge plus its hydrogens.
pub fn valenceElectronCount(mol: *const Mol) i64 {
    var sum: i64 = 0;
    for (mol.atoms.items) |a| {
        sum += @as(i64, element.outerElectrons(a.atomic_num)) - a.formal_charge + a.totalHs();
    }
    return sum;
}

/// Radical electrons (`Descriptors.NumRadicalElectrons`).
pub fn radicalElectronCount(mol: *const Mol) u32 {
    var sum: u32 = 0;
    for (mol.atoms.items) |a| sum += a.radical_electrons;
    return sum;
}

/// Average molecular weight without hydrogen atoms or hydrogen counts
/// (`Descriptors.HeavyAtomMolWt`).
pub fn heavyAtomMolWeight(mol: *const Mol) f64 {
    var sum: f64 = 0;
    for (mol.atoms.items) |a| {
        if (a.atomic_num != 1) sum += atomMass(a);
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Everything at once.

pub const Descriptors = struct {
    allocator: Allocator,
    formula: []u8,
    mol_weight: f64,
    exact_mass: f64,
    formal_charge: i32,
    heavy_atoms: u32,
    heteroatoms: u32,
    rings: u32,
    aromatic_rings: u32,
    rotatable_bonds: u32,
    h_bond_donors: u32,
    h_bond_acceptors: u32,
    lipinski_donors: u32,
    lipinski_acceptors: u32,
    fraction_csp3: f64,
    stereocenters: u32,
    unspecified_stereocenters: u32,
    tpsa: f64,
    amide_bonds: u32,
    spiro_atoms: u32,
    bridgehead_atoms: u32,
    ring_kinds: RingKinds,
    valence_electrons: i64,
    radical_electrons: u32,
    heavy_atom_mol_weight: f64,

    pub fn deinit(self: *Descriptors) void {
        self.allocator.free(self.formula);
        self.* = undefined;
    }
};

/// Computes every descriptor of this module with default options.
pub fn calcAll(allocator: Allocator, mol: *Mol) Allocator.Error!Descriptors {
    const formula_text = try formula(allocator, mol);
    errdefer allocator.free(formula_text);
    return .{
        .allocator = allocator,
        .formula = formula_text,
        .mol_weight = molWeight(mol),
        .exact_mass = exactMass(mol),
        .formal_charge = formalCharge(mol),
        .heavy_atoms = heavyAtomCount(mol),
        .heteroatoms = heteroatomCount(mol),
        .rings = try ringCount(mol),
        .aromatic_rings = try aromaticRingCount(mol),
        .rotatable_bonds = try rotatableBondCount(mol),
        .h_bond_donors = hBondDonorCount(mol),
        .h_bond_acceptors = try hBondAcceptorCount(mol),
        .lipinski_donors = lipinskiDonorCount(mol),
        .lipinski_acceptors = lipinskiAcceptorCount(mol),
        .fraction_csp3 = fractionCsp3(mol),
        .stereocenters = try stereocenterCount(allocator, mol),
        .unspecified_stereocenters = try unspecifiedStereocenterCount(allocator, mol),
        .tpsa = try tpsa(mol, .{}),
        .amide_bonds = try amideBondCount(mol),
        .spiro_atoms = try spiroAtomCount(mol),
        .bridgehead_atoms = try bridgeheadAtomCount(mol),
        .ring_kinds = try ringKinds(mol),
        .valence_electrons = valenceElectronCount(mol),
        .radical_electrons = radicalElectronCount(mol),
        .heavy_atom_mol_weight = heavyAtomMolWeight(mol),
    };
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Reference = struct {
    smi: []const u8,
    formula: []const u8,
    mw: f64,
    exact: f64,
    heavy: u32,
    hetero: u32,
    rings: u32,
    arom: u32,
    rot: u32,
    hbd: u32,
    hba: u32,
    nhoh: u32,
    no: u32,
    fsp3: f64,
    tpsa: f64,
    tpsa_sp: f64,
};

// Values computed with RDKit 2026.09.2.
const references = [_]Reference{
    .{ .smi = "CCO", .formula = "C2H6O", .mw = 46.0690, .exact = 46.041865, .heavy = 3, .hetero = 1, .rings = 0, .arom = 0, .rot = 0, .hbd = 1, .hba = 1, .nhoh = 1, .no = 1, .fsp3 = 1.0000, .tpsa = 20.23, .tpsa_sp = 20.23 },
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .formula = "C9H8O4", .mw = 180.1590, .exact = 180.042259, .heavy = 13, .hetero = 4, .rings = 1, .arom = 1, .rot = 2, .hbd = 1, .hba = 3, .nhoh = 1, .no = 4, .fsp3 = 0.1111, .tpsa = 63.60, .tpsa_sp = 63.60 },
    .{ .smi = "CC(=O)NCCc1ccccc1", .formula = "C10H13NO", .mw = 163.2200, .exact = 163.099714, .heavy = 12, .hetero = 2, .rings = 1, .arom = 1, .rot = 3, .hbd = 1, .hba = 1, .nhoh = 1, .no = 2, .fsp3 = 0.3000, .tpsa = 29.10, .tpsa_sp = 29.10 },
    .{ .smi = "OC(=O)[C@H](C)N", .formula = "C3H7NO2", .mw = 89.0940, .exact = 89.047678, .heavy = 6, .hetero = 3, .rings = 0, .arom = 0, .rot = 1, .hbd = 2, .hba = 2, .nhoh = 3, .no = 3, .fsp3 = 0.6667, .tpsa = 63.32, .tpsa_sp = 63.32 },
    .{ .smi = "[NH4+]", .formula = "H4N+", .mw = 18.0390, .exact = 18.033826, .heavy = 1, .hetero = 1, .rings = 0, .arom = 0, .rot = 0, .hbd = 1, .hba = 0, .nhoh = 4, .no = 1, .fsp3 = 0.0000, .tpsa = 36.50, .tpsa_sp = 36.50 },
    .{ .smi = "[O-]S(=O)(=O)[O-]", .formula = "O4S-2", .mw = 96.0630, .exact = 95.952827, .heavy = 5, .hetero = 5, .rings = 0, .arom = 0, .rot = 0, .hbd = 0, .hba = 4, .nhoh = 0, .no = 4, .fsp3 = 0.0000, .tpsa = 80.26, .tpsa_sp = 88.64 },
    .{ .smi = "[13CH4]", .formula = "CH4", .mw = 17.0354, .exact = 17.034655, .heavy = 1, .hetero = 0, .rings = 0, .arom = 0, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 0, .no = 0, .fsp3 = 1.0000, .tpsa = 0.00, .tpsa_sp = 0.00 },
    .{ .smi = "[2H]O[2H]", .formula = "H2O", .mw = 20.0272, .exact = 20.023118, .heavy = 1, .hetero = 1, .rings = 0, .arom = 0, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 2, .no = 1, .fsp3 = 0.0000, .tpsa = 31.50, .tpsa_sp = 31.50 },
    .{ .smi = "c1ccc2[nH]ccc2c1", .formula = "C8H7N", .mw = 117.1510, .exact = 117.057849, .heavy = 9, .hetero = 1, .rings = 2, .arom = 2, .rot = 0, .hbd = 1, .hba = 0, .nhoh = 1, .no = 1, .fsp3 = 0.0000, .tpsa = 15.79, .tpsa_sp = 15.79 },
    .{ .smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", .formula = "C8H10N4O2", .mw = 194.1940, .exact = 194.080376, .heavy = 14, .hetero = 6, .rings = 2, .arom = 2, .rot = 0, .hbd = 0, .hba = 3, .nhoh = 0, .no = 6, .fsp3 = 0.3750, .tpsa = 61.82, .tpsa_sp = 61.82 },
    .{ .smi = "CC(C)(C)c1ccccc1C(F)(F)F", .formula = "C11H13F3", .mw = 202.2190, .exact = 202.096935, .heavy = 14, .hetero = 3, .rings = 1, .arom = 1, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 0, .no = 0, .fsp3 = 0.4545, .tpsa = 0.00, .tpsa_sp = 0.00 },
    .{ .smi = "NC(=N)NCCC[C@H](N)C(=O)O", .formula = "C6H14N4O2", .mw = 174.2040, .exact = 174.111676, .heavy = 12, .hetero = 6, .rings = 0, .arom = 0, .rot = 5, .hbd = 5, .hba = 3, .nhoh = 7, .no = 6, .fsp3 = 0.6667, .tpsa = 125.22, .tpsa_sp = 125.22 },
    .{ .smi = "C1CC1N", .formula = "C3H7N", .mw = 57.0960, .exact = 57.057849, .heavy = 4, .hetero = 1, .rings = 1, .arom = 0, .rot = 0, .hbd = 1, .hba = 1, .nhoh = 2, .no = 1, .fsp3 = 1.0000, .tpsa = 26.02, .tpsa_sp = 26.02 },
    .{ .smi = "CS(=O)(=O)N", .formula = "CH5NO2S", .mw = 95.1230, .exact = 95.004099, .heavy = 5, .hetero = 4, .rings = 0, .arom = 0, .rot = 0, .hbd = 1, .hba = 2, .nhoh = 2, .no = 3, .fsp3 = 1.0000, .tpsa = 60.16, .tpsa_sp = 68.54 },
    .{ .smi = "C#CCOC(=O)N(C)C", .formula = "C6H9NO2", .mw = 127.1430, .exact = 127.063329, .heavy = 9, .hetero = 3, .rings = 0, .arom = 0, .rot = 1, .hbd = 0, .hba = 2, .nhoh = 0, .no = 3, .fsp3 = 0.5000, .tpsa = 29.54, .tpsa_sp = 29.54 },
    .{ .smi = "*c1ccccc1", .formula = "C6H5*", .mw = 77.1060, .exact = 77.039125, .heavy = 6, .hetero = 1, .rings = 1, .arom = 1, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 0, .no = 0, .fsp3 = 0.0000, .tpsa = 0.00, .tpsa_sp = 0.00 },
    .{ .smi = "[Na+].[Cl-]", .formula = "ClNa", .mw = 58.4430, .exact = 57.958622, .heavy = 2, .hetero = 2, .rings = 0, .arom = 0, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 0, .no = 0, .fsp3 = 0.0000, .tpsa = 0.00, .tpsa_sp = 0.00 },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .formula = "C10H14N5O7P", .mw = 347.2240, .exact = 347.063084, .heavy = 23, .hetero = 13, .rings = 3, .arom = 2, .rot = 4, .hbd = 5, .hba = 9, .nhoh = 6, .no = 12, .fsp3 = 0.5000, .tpsa = 186.07, .tpsa_sp = 195.88 },
    .{ .smi = "C12C3C4C1C5C2C3C45", .formula = "C8H8", .mw = 104.1520, .exact = 104.062600, .heavy = 8, .hetero = 0, .rings = 5, .arom = 0, .rot = 0, .hbd = 0, .hba = 0, .nhoh = 0, .no = 0, .fsp3 = 1.0000, .tpsa = 0.00, .tpsa_sp = 0.00 },
    .{ .smi = "CSC(=S)N", .formula = "C2H5NS2", .mw = 107.2030, .exact = 106.986341, .heavy = 5, .hetero = 3, .rings = 0, .arom = 0, .rot = 0, .hbd = 1, .hba = 2, .nhoh = 2, .no = 1, .fsp3 = 0.5000, .tpsa = 26.02, .tpsa_sp = 83.41 },
};

test "descriptors agree with RDKit" {
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        var d = try calcAll(testing.allocator, &m);
        defer d.deinit();
        try testing.expectEqualStrings(ref.formula, d.formula);
        try testing.expectApproxEqAbs(ref.mw, d.mol_weight, 1e-4);
        try testing.expectApproxEqAbs(ref.exact, d.exact_mass, 1e-6);
        try testing.expectEqual(ref.heavy, d.heavy_atoms);
        try testing.expectEqual(ref.hetero, d.heteroatoms);
        try testing.expectEqual(ref.rings, d.rings);
        try testing.expectEqual(ref.arom, d.aromatic_rings);
        try testing.expectEqual(ref.rot, d.rotatable_bonds);
        try testing.expectEqual(ref.hbd, d.h_bond_donors);
        try testing.expectEqual(ref.hba, d.h_bond_acceptors);
        try testing.expectEqual(ref.nhoh, d.lipinski_donors);
        try testing.expectEqual(ref.no, d.lipinski_acceptors);
        try testing.expectApproxEqAbs(ref.fsp3, d.fraction_csp3, 1e-4);
        try testing.expectApproxEqAbs(ref.tpsa, d.tpsa, 0.005);
        try testing.expectApproxEqAbs(ref.tpsa_sp, try tpsa(&m, .{ .include_s_and_p = true }), 0.005);
    }
}

test "formula charge suffix and element order" {
    const cases = [_][2][]const u8{
        .{ "[Ca+2]", "Ca+2" },
        .{ "[Cl-]", "Cl-" },
        .{ "[NH4+]", "H4N+" },
        .{ "O", "H2O" },
        .{ "BrC(Cl)I", "CHBrClI" },
        .{ "", "" },
    };
    for (cases) |c| {
        var m = try parseSmiles(testing.allocator, c[0], .{});
        defer m.deinit();
        const text = try formula(testing.allocator, &m);
        defer testing.allocator.free(text);
        try testing.expectEqualStrings(c[1], text);
    }
}

test "isotope masses" {
    var m = try parseSmiles(testing.allocator, "[14CH4]", .{});
    defer m.deinit();
    const c14 = element.isotopeMass(6, 14).?;
    try testing.expectApproxEqAbs(14.0032, c14, 1e-4);
    try testing.expectApproxEqAbs(c14 + 4 * 1.008, molWeight(&m), 1e-9);
    try testing.expectApproxEqAbs(c14 + 4 * 1.007825032, exactMass(&m), 1e-9);

    // An isotope the table does not list weighs its mass number.
    var odd = try parseSmiles(testing.allocator, "[99CH4]", .{});
    defer odd.deinit();
    try testing.expectApproxEqAbs(99.0 + 4 * 1.008, molWeight(&odd), 1e-9);
}

test "exact mass accounts for the electrons of a charge" {
    var m = try parseSmiles(testing.allocator, "[Na+]", .{});
    defer m.deinit();
    try testing.expectApproxEqAbs(22.98976928 - electron_mass, exactMass(&m), 1e-12);
}

fn expectRotatable(expected: u32, smiles: []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    try testing.expectEqual(expected, try rotatableBondCount(&m));
}

test "rotatable bonds" {
    try expectRotatable(1, "CCCC");
    try expectRotatable(0, "CC(C)(C)C(C)(C)C");
    try expectRotatable(0, "CC#CC");
    // The amide C-N bond does not count, the bonds next to it do.
    try expectRotatable(2, "CCC(=O)NCC");
    try expectRotatable(2, "CCOC(=O)CC");
    // Ring bonds never count; the bond between two rings does.
    try expectRotatable(1, "c1ccccc1-c1ccccc1");
    try expectRotatable(0, "C1CCCCC1");
    try expectRotatable(0, "FC(F)(F)CC(Cl)(Cl)Cl");
    // Guanidinium: the C-N bonds are amide-like.
    try expectRotatable(1, "CCNC(N)=[NH2+]");
}

test "hydrogen bond donors and acceptors" {
    const cases = [_]struct { smi: []const u8, hbd: u32, hba: u32 }{
        // Carboxylic acid: the hydroxyl donates, only the carbonyl accepts.
        .{ .smi = "CC(=O)O", .hbd = 1, .hba = 1 },
        .{ .smi = "CC(=O)[O-]", .hbd = 0, .hba = 2 },
        // Amide nitrogen does not accept.
        .{ .smi = "CC(=O)N", .hbd = 1, .hba = 1 },
        .{ .smi = "CN(C)C", .hbd = 0, .hba = 1 },
        .{ .smi = "C[NH3+]", .hbd = 1, .hba = 0 },
        // Pyridine accepts, pyrrole donates.
        .{ .smi = "c1ccncc1", .hbd = 0, .hba = 1 },
        .{ .smi = "c1cc[nH]c1", .hbd = 1, .hba = 0 },
        .{ .smi = "c1ccoc1", .hbd = 0, .hba = 1 },
        .{ .smi = "CSC", .hbd = 0, .hba = 1 },
        .{ .smi = "CS", .hbd = 1, .hba = 1 },
        .{ .smi = "C[N+](=O)[O-]", .hbd = 0, .hba = 2 },
    };
    for (cases) |c| {
        errdefer std.debug.print("smiles: {s}\n", .{c.smi});
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        try testing.expectEqual(c.hbd, hBondDonorCount(&m));
        try testing.expectEqual(c.hba, try hBondAcceptorCount(&m));
    }
}

test "stereocentre counts" {
    const cases = [_]struct { smi: []const u8, all: u32, unspecified: u32 }{
        .{ .smi = "C[C@H](N)C(=O)O", .all = 1, .unspecified = 0 },
        .{ .smi = "CC(N)C(=O)O", .all = 1, .unspecified = 1 },
        // A mark on an atom with two equal neighbours is dropped on parsing.
        .{ .smi = "C[C@H](C)O", .all = 0, .unspecified = 0 },
        .{ .smi = "C[C@H]1CC[C@H](C)CC1", .all = 2, .unspecified = 0 },
        .{ .smi = "C[C@H](F)C(Cl)Br", .all = 2, .unspecified = 1 },
    };
    for (cases) |c| {
        errdefer std.debug.print("smiles: {s}\n", .{c.smi});
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        try testing.expectEqual(c.all, try stereocenterCount(testing.allocator, &m));
        try testing.expectEqual(c.unspecified, try unspecifiedStereocenterCount(testing.allocator, &m));
    }
}

test "tpsa of three-membered rings" {
    var aziridine = try parseSmiles(testing.allocator, "C1CN1", .{});
    defer aziridine.deinit();
    try testing.expectApproxEqAbs(21.94, try tpsa(&aziridine, .{}), 1e-9);
    var oxirane = try parseSmiles(testing.allocator, "C1CO1", .{});
    defer oxirane.deinit();
    try testing.expectApproxEqAbs(12.53, try tpsa(&oxirane, .{}), 1e-9);
}

const CountReference = struct {
    smi: []const u8,
    amide: u32,
    spiro: u32,
    bridge: u32,
    sat_rings: u32,
    ali_rings: u32,
    arom_het: u32,
    arom_carbo: u32,
    sat_het: u32,
    sat_carbo: u32,
    ali_het: u32,
    ali_carbo: u32,
    het: u32,
    valence: i64,
    radical: u32,
    heavy_mw: f64,
};

// rdMolDescriptors.CalcNum*, Descriptors.NumValenceElectrons,
// NumRadicalElectrons and HeavyAtomMolWt of RDKit 2026.09.2.
const count_references = [_]CountReference{
    // BEGIN
    .{ .smi = "CC(=O)NC", .amide = 1, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 30, .radical = 0, .heavy_mw = 66.039 },
    .{ .smi = "NC(=O)N", .amide = 2, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 24, .radical = 0, .heavy_mw = 56.024 },
    .{ .smi = "O=C1NCCC1", .amide = 1, .spiro = 0, .bridge = 0, .sat_rings = 1, .ali_rings = 1, .arom_het = 0, .arom_carbo = 0, .sat_het = 1, .sat_carbo = 0, .ali_het = 1, .ali_carbo = 0, .het = 1, .valence = 34, .radical = 0, .heavy_mw = 78.04999999999998 },
    .{ .smi = "C1CCC2(CC1)CCCC2", .amide = 0, .spiro = 1, .bridge = 0, .sat_rings = 2, .ali_rings = 2, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 2, .ali_het = 0, .ali_carbo = 2, .het = 0, .valence = 58, .radical = 0, .heavy_mw = 120.10999999999997 },
    .{ .smi = "C1CC2CCC1C2", .amide = 0, .spiro = 0, .bridge = 2, .sat_rings = 2, .ali_rings = 2, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 2, .ali_het = 0, .ali_carbo = 2, .het = 0, .valence = 40, .radical = 0, .heavy_mw = 84.07699999999998 },
    .{ .smi = "C12C3C4C1C5C2C3C45", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 6, .ali_rings = 6, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 6, .ali_het = 0, .ali_carbo = 6, .het = 0, .valence = 40, .radical = 0, .heavy_mw = 96.08799999999998 },
    .{ .smi = "c1ccc2[nH]ccc2c1", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 1, .arom_carbo = 1, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 1, .valence = 44, .radical = 0, .heavy_mw = 110.09499999999998 },
    .{ .smi = "C1CCNCC1", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 1, .ali_rings = 1, .arom_het = 0, .arom_carbo = 0, .sat_het = 1, .sat_carbo = 0, .ali_het = 1, .ali_carbo = 0, .het = 1, .valence = 36, .radical = 0, .heavy_mw = 74.062 },
    .{ .smi = "C1=CCNCC1", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 1, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 1, .ali_carbo = 0, .het = 1, .valence = 34, .radical = 0, .heavy_mw = 74.062 },
    .{ .smi = "O=C1C=CC(=O)C=C1", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 1, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 1, .het = 0, .valence = 40, .radical = 0, .heavy_mw = 104.06399999999998 },
    .{ .smi = "c1ccncc1C1CCCCC1", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 1, .ali_rings = 1, .arom_het = 1, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 1, .ali_het = 0, .ali_carbo = 1, .het = 1, .valence = 64, .radical = 0, .heavy_mw = 146.128 },
    .{ .smi = "[CH3]", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 7, .radical = 1, .heavy_mw = 12.011 },
    .{ .smi = "[NH4+]", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 8, .radical = 0, .heavy_mw = 14.007 },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 1, .ali_rings = 1, .arom_het = 2, .arom_carbo = 0, .sat_het = 1, .sat_carbo = 0, .ali_het = 1, .ali_carbo = 0, .het = 3, .valence = 126, .radical = 0, .heavy_mw = 333.1120000000001 },
    .{ .smi = "[2H]C([2H])([2H])O", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 0, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 14, .radical = 0, .heavy_mw = 28.009999999999998 },
    .{ .smi = "c1ccc2c(c1)ccc1ccccc12", .amide = 0, .spiro = 0, .bridge = 0, .sat_rings = 0, .ali_rings = 0, .arom_het = 0, .arom_carbo = 3, .sat_het = 0, .sat_carbo = 0, .ali_het = 0, .ali_carbo = 0, .het = 0, .valence = 66, .radical = 0, .heavy_mw = 168.15399999999997 },
    // END
};

test "ring, amide and electron counts agree with RDKit" {
    for (count_references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        try testing.expectEqual(ref.amide, try amideBondCount(&m));
        try testing.expectEqual(ref.spiro, try spiroAtomCount(&m));
        try testing.expectEqual(ref.bridge, try bridgeheadAtomCount(&m));
        const k = try ringKinds(&m);
        try testing.expectEqual(ref.sat_rings, k.saturated);
        try testing.expectEqual(ref.ali_rings, k.aliphatic);
        try testing.expectEqual(ref.arom_het, k.aromatic_heterocycles);
        try testing.expectEqual(ref.arom_carbo, k.aromatic_carbocycles);
        try testing.expectEqual(ref.sat_het, k.saturated_heterocycles);
        try testing.expectEqual(ref.sat_carbo, k.saturated_carbocycles);
        try testing.expectEqual(ref.ali_het, k.aliphatic_heterocycles);
        try testing.expectEqual(ref.ali_carbo, k.aliphatic_carbocycles);
        try testing.expectEqual(ref.het, k.heterocycles);
        try testing.expectEqual(ref.valence, valenceElectronCount(&m));
        try testing.expectEqual(ref.radical, radicalElectronCount(&m));
        try testing.expectApproxEqAbs(ref.heavy_mw, heavyAtomMolWeight(&m), 1e-9);
    }
}
