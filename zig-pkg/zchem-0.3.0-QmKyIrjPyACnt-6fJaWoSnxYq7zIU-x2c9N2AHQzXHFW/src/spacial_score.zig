//! Spacial score (SPS, Krzyzanowski et al., J. Med. Chem. 2023) as in
//! RDKit's `Chem/SpacialScore.py`: the sum over heavy atoms of
//! hybridization term x stereo term x ring term x (heavy-atom degree)^2,
//! divided by the number of heavy atoms (`SPS` is normalized by default).
//!
//! Hybridization term: SP 1, SP2 2, SP3 3, anything else 4. Stereo term: 2
//! for a tetrahedral stereocentre (specified or not) and for either atom of
//! a double bond that has, or could have, a cis/trans configuration; else 1.
//! Ring term: 2 for a non-aromatic ring atom, else 1.
//!
//! The stereocentres are those of RDKit's new stereo perception
//! (`FindMolChiralCenters(..., useLegacyImplementation=False)`), which
//! `SpacialScore.py` asks for: `potential_stereo`, on the double bonds as
//! `FindPotentialStereoBonds` left them. It flags ring and bridgehead
//! centres that zchem's own perception does not (1,4-disubstituted
//! cyclohexanes, adamantane bridgeheads).
//!
//! The double bonds that could have a configuration are those RDKit's
//! `FindPotentialStereoBonds` marks: not in a ring, both atoms with two or
//! three neighbours, at least one single-bonded substituent on each, and
//! different substituents on each atom with two of them. RDKit compares CIP ranks; this compares symmetry classes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const stereo = @import("stereo.zig");
const canon = @import("canon.zig");
const topological = @import("topological.zig");
const relevant_cycles = @import("relevant_cycles.zig");
const potential_stereo = @import("potential_stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// The neighbours of `atom` other than `partner` that are joined by a single
/// or aromatic bond (`findAtomNeighborsHelper`), at most three of them.
fn otherNeighbors(mol: *const Mol, atom: AtomIdx, partner: AtomIdx, out: *[3]AtomIdx) usize {
    var k: usize = 0;
    for (mol.bondsOf(atom)) |bi| {
        const nb = mol.neighbor(atom, bi);
        if (nb == partner) continue;
        const order = mol.bonds.items[bi].order;
        if (order != .single and order != .aromatic) continue;
        out[k] = nb;
        k += 1;
    }
    return k;
}

/// `FindPotentialStereoBonds` for one double bond that is not in a ring.
fn potentialStereoBond(mol: *const Mol, class: []const u32, begin: AtomIdx, end: AtomIdx) bool {
    const db = mol.degree(begin);
    const de = mol.degree(end);
    if ((db != 2 and db != 3) or (de != 2 and de != 3)) return false;
    var nb: [3]AtomIdx = undefined;
    var ne: [3]AtomIdx = undefined;
    const kb = otherNeighbors(mol, begin, end, &nb);
    const ke = otherNeighbors(mol, end, begin, &ne);
    if (kb == 0 or ke == 0) return false;
    if (kb == 2 and class[nb[0]] == class[nb[1]]) return false;
    if (ke == 2 and class[ne[0]] == class[ne[1]]) return false;
    return true;
}

/// SPS of a sanitized molecule; `normalize` divides by the heavy atoms
/// (NaN without any, where RDKit raises a division by zero).
pub fn spacialScore(allocator: Allocator, mol: *Mol, normalize: bool) Allocator.Error!f64 {
    var set = try relevant_cycles.ofMol(allocator, mol);
    defer set.deinit();
    return spacialScoreWith(allocator, mol, &set, normalize);
}

/// `spacialScore` with the molecule's relevant cycles already found.
pub fn spacialScoreWith(allocator: Allocator, mol: *Mol, set: *const relevant_cycles.Set, normalize: bool) Allocator.Error!f64 {
    const n = mol.numAtoms();
    const info = try mol.ringInfo();

    // `FindPotentialStereoBonds`: double bonds with a configuration, or one
    // possible (STEREOANY).
    const stereo_bond = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(stereo_bond);
    var class: ?[]u32 = null;
    defer if (class) |c| allocator.free(c);
    for (mol.bonds.items, stereo_bond, 0..) |b, *marked, bi| {
        marked.* = false;
        if (b.order != .double) continue;
        marked.* = b.stereo != .none;
        if (!marked.* and !info.isBondInRing(@intCast(bi))) {
            if (class == null) class = try canon.rankAtoms(allocator, mol, info, .{ .break_ties = false });
            marked.* = potentialStereoBond(mol, class.?, b.begin, b.end);
        }
    }

    const is_stereo = try allocator.alloc(bool, n);
    defer allocator.free(is_stereo);
    try potential_stereo.tetrahedralAtoms(allocator, mol, set, stereo_bond, is_stereo);
    for (mol.bonds.items, stereo_bond) |b, marked| {
        if (marked) {
            is_stereo[b.begin] = true;
            is_stereo[b.end] = true;
        }
    }

    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);

    var score: f64 = 0;
    var heavy: u32 = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num > 1) heavy += 1;
        const atom: AtomIdx = @intCast(i);
        const hybridization: f64 = switch (topological.hybridization(mol, conjugated, atom)) {
            1 => 1,
            2 => 2,
            3 => 3,
            else => 4,
        };
        const stereo_term: f64 = if (is_stereo[i]) 2 else 1;
        const ring_term: f64 = if (!a.is_aromatic and info.isAtomInRing(atom)) 2 else 1;
        const degree: f64 = @floatFromInt(mol.degree(atom));
        score += hybridization * stereo_term * ring_term * degree * degree;
    }
    if (!normalize) return score;
    if (heavy == 0) return std.math.nan(f64);
    return score / @as(f64, @floatFromInt(heavy));
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "spacial score of simple molecules" {
    // Ethane: two SP3 carbons with one neighbour each, 3 * 1 * 1 * 1 apiece.
    var ethane = try parseSmiles(testing.allocator, "CC", .{});
    defer ethane.deinit();
    try testing.expectApproxEqAbs(3.0, try spacialScore(testing.allocator, &ethane, true), 1e-12);
    // Benzene: six aromatic SP2 carbons with two neighbours: 2 * 4 each.
    var benzene = try parseSmiles(testing.allocator, "c1ccccc1", .{});
    defer benzene.deinit();
    try testing.expectApproxEqAbs(48.0, try spacialScore(testing.allocator, &benzene, false), 1e-12);
}

test "normalized spacial score is NaN without heavy atoms" {
    for ([_][]const u8{ "[H][H]", "[2H][2H]", "**", "[*:1][*:2]", "*1***1", "*", "[H+]" }) |smiles| {
        var m = try parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        try testing.expect(std.math.isNan(try spacialScore(testing.allocator, &m, true)));
    }
}
