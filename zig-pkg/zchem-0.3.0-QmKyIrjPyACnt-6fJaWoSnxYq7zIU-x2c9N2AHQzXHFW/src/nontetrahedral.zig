//! Non-tetrahedral stereo: square planar (`@SP1` to `@SP3`), trigonal
//! bipyramidal (`@TB1` to `@TB20`) and octahedral (`@OH1` to `@OH30`)
//! centres, as OpenSMILES defines them and RDKit implements them
//! (`NontetrahedralStereo.cpp`; the tables below are RDKit's).
//!
//! A mark (`mol.NonTetStereo`) is a shape and a permutation number relative
//! to a reference order of the centre's positions: its bond list, followed
//! by empty places up to the shape's number of positions. An implicit
//! hydrogen fills one of the empty places, and the empty places are
//! interchangeable: two numbers that differ by a swap of empty places say
//! the same, and `minOverTies` picks the smallest. Everything here works on
//! sequences of keys, one per position: two sequences with the same keys in
//! different orders describe the same centre, and `reorder` re-expresses a
//! number from one to the other through RDKit's swap tables
//! (`Chirality::getChiralPermutation`). Empty places have key `empty`.
//!
//! Which marks an atom may keep follows RDKit's `cleanupChirality`: two to
//! as many neighbours (hydrogens included) as the shape has positions.
//! Unlike tetrahedral marks, a mark is kept whatever the neighbours are:
//! `[Pt@SP1](Cl)(Cl)(Cl)Cl` says the centre is square planar. CIP labels
//! for these centres are not implemented.

const std = @import("std");
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
pub const Shape = mol_mod.NonTetShape;
pub const Stereo = mol_mod.NonTetStereo;
const Replacement = @import("allene.zig").Replacement;

/// Key of an empty place (an implicit hydrogen, a vacancy) in a sequence.
pub const empty: i64 = -1;

/// Number of positions of a shape.
pub fn maxNeighbors(shape: Shape) usize {
    return switch (shape) {
        .none => 0,
        .square_planar => 4,
        .trigonal_bipyramidal => 5,
        .octahedral => 6,
    };
}

/// Highest permutation number of a shape.
pub fn maxPermutation(shape: Shape) u8 {
    return switch (shape) {
        .none => 0,
        .square_planar => 3,
        .trigonal_bipyramidal => 20,
        .octahedral => 30,
    };
}

/// The SMILES spelling of a shape, after `@`.
pub fn symbol(shape: Shape) []const u8 {
    return switch (shape) {
        .none => "",
        .square_planar => "SP",
        .trigonal_bipyramidal => "TB",
        .octahedral => "OH",
    };
}

// RDKit's tables (`NontetrahedralStereo.cpp`): the permutation number after
// swapping positions x < y, one column per pair in the order (0,1), (0,2),
// ..., (1,2), ...
const swap_squareplanar = [4][6]u8{
    .{ 0, 0, 0, 0, 0, 0 },
    .{ 3, 1, 2, 2, 1, 3 }, // SP1
    .{ 2, 3, 1, 1, 3, 2 }, // SP2
    .{ 1, 2, 3, 3, 2, 1 }, // SP3
};

const swap_trigonalbipyramidal = [21][10]u8{
    .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    .{ 9, 20, 17, 2, 2, 2, 7, 2, 6, 3 }, // TB1
    .{ 11, 15, 18, 1, 1, 1, 8, 1, 5, 4 }, // TB2
    .{ 10, 19, 4, 18, 4, 8, 4, 5, 4, 1 }, // TB3
    .{ 12, 16, 3, 17, 3, 7, 3, 6, 3, 2 }, // TB4
    .{ 13, 6, 16, 20, 7, 6, 6, 3, 2, 6 }, // TB5
    .{ 14, 5, 19, 15, 8, 5, 5, 4, 1, 5 }, // TB6
    .{ 8, 14, 10, 11, 5, 4, 1, 8, 8, 8 }, // TB7
    .{ 7, 13, 12, 9, 6, 3, 2, 7, 7, 7 }, // TB8
    .{ 1, 11, 11, 8, 15, 18, 11, 11, 14, 10 }, // TB9
    .{ 3, 12, 7, 12, 16, 12, 17, 13, 12, 9 }, // TB10
    .{ 2, 9, 9, 7, 20, 17, 9, 9, 13, 12 }, // TB11
    .{ 4, 10, 8, 10, 19, 10, 18, 14, 10, 11 }, // TB12
    .{ 5, 8, 14, 14, 14, 19, 15, 10, 11, 14 }, // TB13
    .{ 6, 7, 13, 13, 13, 16, 20, 12, 9, 13 }, // TB14
    .{ 20, 2, 20, 6, 9, 20, 13, 17, 20, 16 }, // TB15
    .{ 19, 4, 5, 19, 10, 14, 19, 19, 18, 15 }, // TB16
    .{ 18, 18, 1, 4, 18, 11, 10, 15, 19, 18 }, // TB17
    .{ 17, 17, 2, 3, 17, 9, 12, 20, 16, 17 }, // TB18
    .{ 16, 3, 6, 16, 12, 13, 16, 16, 17, 20 }, // TB19
    .{ 15, 1, 15, 5, 11, 15, 14, 18, 15, 19 }, // TB20
};

const swap_octahedral = [31][15]u8{
    .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    .{ 17, 16, 30, 21, 2, 14, 2, 10, 25, 8, 2, 22, 4, 7, 3 }, // OH1
    .{ 7, 3, 25, 22, 1, 4, 1, 8, 30, 10, 1, 21, 14, 17, 16 }, // OH2
    .{ 18, 2, 29, 16, 22, 15, 16, 26, 11, 9, 21, 16, 6, 5, 1 }, // OH3
    .{ 15, 18, 19, 28, 14, 2, 8, 14, 27, 14, 10, 24, 1, 6, 5 }, // OH4
    .{ 14, 17, 20, 15, 27, 16, 9, 28, 15, 15, 23, 11, 7, 3, 4 }, // OH5
    .{ 16, 14, 18, 26, 24, 17, 29, 18, 13, 19, 12, 18, 3, 4, 7 }, // OH6
    .{ 2, 15, 17, 23, 25, 18, 30, 12, 17, 20, 17, 13, 5, 1, 6 }, // OH7
    .{ 23, 26, 11, 12, 10, 10, 4, 2, 29, 1, 14, 20, 10, 13, 9 }, // OH8
    .{ 24, 25, 10, 11, 13, 11, 5, 30, 16, 3, 19, 15, 12, 11, 8 }, // OH9
    .{ 20, 29, 9, 13, 8, 8, 14, 1, 26, 2, 4, 23, 8, 12, 11 }, // OH10
    .{ 19, 30, 8, 9, 12, 9, 15, 25, 3, 16, 24, 5, 13, 9, 10 }, // OH11
    .{ 22, 27, 13, 8, 11, 13, 28, 7, 18, 21, 6, 17, 9, 10, 13 }, // OH12
    .{ 21, 28, 12, 10, 9, 12, 27, 17, 6, 22, 18, 7, 11, 8, 12 }, // OH13
    .{ 5, 6, 24, 27, 4, 1, 10, 4, 28, 4, 8, 19, 2, 18, 15 }, // OH14
    .{ 4, 7, 23, 5, 28, 3, 11, 27, 5, 5, 20, 9, 17, 16, 14 }, // OH15
    .{ 6, 1, 26, 3, 21, 5, 3, 29, 9, 11, 22, 3, 18, 15, 2 }, // OH16
    .{ 1, 5, 7, 20, 30, 6, 25, 13, 7, 23, 7, 12, 15, 2, 18 }, // OH17
    .{ 3, 4, 6, 29, 19, 7, 26, 6, 12, 24, 13, 6, 16, 14, 17 }, // OH18
    .{ 11, 24, 4, 30, 18, 25, 23, 24, 22, 6, 9, 14, 21, 24, 20 }, // OH19
    .{ 10, 23, 5, 17, 29, 26, 24, 21, 23, 7, 15, 8, 23, 22, 19 }, // OH20
    .{ 13, 22, 28, 1, 16, 27, 22, 20, 24, 12, 3, 2, 19, 23, 22 }, // OH21
    .{ 12, 21, 27, 2, 3, 28, 21, 23, 19, 13, 16, 1, 24, 20, 21 }, // OH22
    .{ 8, 20, 15, 7, 26, 29, 19, 22, 20, 17, 5, 10, 20, 21, 24 }, // OH23
    .{ 9, 19, 14, 25, 6, 30, 20, 19, 21, 18, 11, 4, 22, 19, 23 }, // OH24
    .{ 30, 9, 2, 24, 7, 19, 17, 11, 1, 29, 30, 28, 27, 30, 26 }, // OH25
    .{ 29, 8, 16, 6, 23, 20, 18, 3, 10, 30, 27, 29, 29, 28, 25 }, // OH26
    .{ 28, 12, 22, 14, 5, 21, 13, 15, 4, 28, 26, 30, 25, 29, 28 }, // OH27
    .{ 27, 13, 21, 4, 15, 22, 12, 5, 14, 27, 29, 25, 30, 26, 27 }, // OH28
    .{ 26, 10, 3, 18, 20, 23, 6, 16, 8, 25, 28, 26, 26, 27, 30 }, // OH29
    .{ 25, 11, 1, 19, 17, 24, 7, 9, 2, 26, 25, 27, 28, 25, 29 }, // OH30
};

// RDKit's `Atom::invertChirality`: the number of the mirror image.
const invert_trigonalbipyramidal = [21]u8{ 0, 2, 1, 4, 3, 6, 5, 8, 7, 11, 12, 9, 10, 14, 13, 20, 19, 18, 17, 16, 15 };
const invert_octahedral = [31]u8{ 0, 2, 1, 16, 14, 15, 18, 17, 10, 11, 8, 9, 13, 12, 4, 5, 3, 7, 6, 24, 23, 22, 21, 20, 19, 30, 29, 28, 27, 26, 25 };

/// The permutation number after swapping positions `x` and `y` of the
/// reference order (RDKit's `swap_squareplanar` and friends); 0 for an
/// invalid number or position.
pub fn swap(shape: Shape, perm: u8, x: usize, y: usize) u8 {
    if (x == y) return perm;
    const lo = @min(x, y);
    const hi = @max(x, y);
    const n = maxNeighbors(shape);
    if (hi >= n or perm == 0 or perm > maxPermutation(shape)) return 0;
    // Column of the pair (lo, hi): the pairs with a smaller first position
    // come before it.
    var col: usize = 0;
    for (0..lo) |k| col += n - 1 - k;
    col += hi - lo - 1;
    return switch (shape) {
        .none => 0,
        .square_planar => swap_squareplanar[perm][col],
        .trigonal_bipyramidal => swap_trigonalbipyramidal[perm][col],
        .octahedral => swap_octahedral[perm][col],
    };
}

/// The number of the mirror image (RDKit's `Atom::invertChirality`).
/// Square planar centres are their own mirror image.
pub fn inverted(shape: Shape, perm: u8) u8 {
    return switch (shape) {
        .none => 0,
        .square_planar => perm,
        .trigonal_bipyramidal => if (perm <= 20) invert_trigonalbipyramidal[perm] else 0,
        .octahedral => if (perm <= 30) invert_octahedral[perm] else 0,
    };
}

/// Re-expresses `perm`, given for the positions in the order of the keys
/// `from`, for the same positions in the order `to` (a rearrangement of
/// the same keys). Equal keys are matched first to first. Returns 0 when
/// the sequences do not hold the same keys.
pub fn reorder(shape: Shape, perm: u8, from: []const i64, to: []const i64) u8 {
    std.debug.assert(from.len == to.len and from.len <= 6);
    var cur: [6]i64 = undefined;
    @memcpy(cur[0..from.len], from);
    var p = perm;
    var i: usize = 0;
    while (i + 1 < to.len) : (i += 1) {
        if (cur[i] == to[i]) continue;
        const j = std.mem.indexOfScalarPos(i64, cur[0..from.len], i + 1, to[i]) orelse return 0;
        p = swap(shape, p, i, j);
        std.mem.swap(i64, &cur[i], &cur[j]);
    }
    if (from.len > 0 and cur[from.len - 1] != to[from.len - 1]) return 0;
    return p;
}

/// The smallest number that describes the same centre once the positions
/// with equal keys are taken as interchangeable (empty places, or
/// neighbours that cannot be told apart).
pub fn minOverTies(shape: Shape, perm: u8, keys: []const i64) u8 {
    if (perm == 0) return 0;
    var seen: u32 = @as(u32, 1) << @intCast(perm);
    var changed = true;
    while (changed) {
        changed = false;
        for (1..@as(usize, maxPermutation(shape)) + 1) |p| {
            if (seen & (@as(u32, 1) << @intCast(p)) == 0) continue;
            for (keys, 0..) |k1, x| {
                for (keys[x + 1 ..], x + 1..) |k2, y| {
                    if (k1 != k2) continue;
                    const q = swap(shape, @intCast(p), x, y);
                    const bit = @as(u32, 1) << @intCast(q);
                    if (seen & bit == 0) {
                        seen |= bit;
                        changed = true;
                    }
                }
            }
        }
    }
    return @intCast(@ctz(seen));
}

/// Number of empty places of a marked atom: positions beyond its bonds.
pub fn emptyPlaces(mol: *const Mol, atom: AtomIdx) usize {
    const n = maxNeighbors(mol.atoms.items[atom].nontet.shape);
    return n -| mol.degree(atom);
}

/// The reference order of a marked atom as keys: its bond indices in
/// bond-list order, then the empty places. Null when the atom has more
/// bonds than the shape has positions.
pub fn storageKeys(mol: *const Mol, atom: AtomIdx, buf: *[6]i64) ?[]i64 {
    const n = maxNeighbors(mol.atoms.items[atom].nontet.shape);
    const bonds = mol.bondsOf(atom);
    if (bonds.len > n) return null;
    for (bonds, 0..) |bi, k| buf[k] = bi;
    for (bonds.len..n) |k| buf[k] = empty;
    return buf[0..n];
}

/// Whether the mark of `atom` may stay, as RDKit's `cleanupChirality`
/// decides: a number in range, and two to as many neighbours (hydrogens
/// included) as the shape has positions.
pub fn isValid(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    const s = a.nontet;
    if (s.shape == .none) return false;
    if (s.perm == 0 or s.perm > maxPermutation(s.shape)) return false;
    const total = mol.degree(atom) + a.totalHs();
    return total >= 2 and total <= maxNeighbors(s.shape);
}

/// Whether some atom has a non-tetrahedral mark.
pub fn anyMark(mol: *const Mol) bool {
    for (mol.atoms.items) |a| {
        if (a.nontet.shape != .none) return true;
    }
    return false;
}

/// Clears the marks `isValid` rejects.
pub fn dropInvalid(mol: *Mol) void {
    for (mol.atoms.items, 0..) |*a, i| {
        if (a.nontet.shape != .none and !isValid(mol, @intCast(i))) a.nontet = .none;
    }
}

/// The mark after the bonds flagged in `gone` (one entry per bond of the
/// molecule) leave the atom's bond list, the others keeping their order:
/// the places of the lost neighbours become empty places.
pub fn dropPositions(mol: *const Mol, atom: AtomIdx, gone: []const bool) Stereo {
    const s = mol.atoms.items[atom].nontet;
    if (s.shape == .none) return s;
    var from_buf: [6]i64 = undefined;
    const from = storageKeys(mol, atom, &from_buf) orelse return .none;
    var lost = false;
    for (from) |*k| {
        if (k.* != empty and gone[@intCast(k.*)]) {
            k.* = empty;
            lost = true;
        }
    }
    if (!lost) return s;
    var to: [6]i64 = undefined;
    var n: usize = 0;
    for (from) |k| {
        if (k == empty) continue;
        to[n] = k;
        n += 1;
    }
    while (n < from.len) : (n += 1) to[n] = empty;
    const p = reorder(s.shape, s.perm, from, to[0..from.len]);
    if (p == 0) return .none;
    return .{ .shape = s.shape, .perm = @intCast(minOverTies(s.shape, p, to[0..from.len])) };
}

/// Largest ligand `ligandHash` looks at.
const max_ligand_atoms = 32;

fn mix(a: u64, b: u64) u64 {
    // splitmix64's finalizer over a combination of the two.
    var z = a *% 0x9e3779b97f4a7c15 +% b +% 0x632be59bd9b4e5f;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Structural hash of the monodentate ligand bonded to `atom` through
/// `bond`: the neighbour and everything reached from it without passing
/// `atom`. Two such ligands with the same hash are taken as the same
/// ligand, and swapping them changes nothing in the molecule, so the
/// centre's permutation number may be taken either way. Null when the
/// neighbour is not such a ligand: its atoms connect back to `atom` (a
/// chelate or a ring), carry a stereo mark, or number more than
/// `max_ligand_atoms`. The hash is colour refinement on the ligand's
/// atoms (complete for trees, as for the canonical ranking).
pub fn ligandHash(mol: *const Mol, atom: AtomIdx, bond: BondIdx) ?u64 {
    const centre_bond = mol.bonds.items[bond];
    if (centre_bond.stereo != .none or centre_bond.atrop != .none) return null;
    var atoms: [max_ligand_atoms]AtomIdx = undefined;
    atoms[0] = mol.neighbor(atom, bond);
    var n: usize = 1;
    var head: usize = 0;
    while (head < n) : (head += 1) {
        const a = atoms[head];
        const at = mol.atoms.items[a];
        if (at.chiral_tag != .none or at.nontet.shape != .none) return null;
        if (mol.degree(a) > 16) return null;
        for (mol.bondsOf(a)) |bi| {
            if (bi == bond) continue;
            const b = mol.bonds.items[bi];
            if (b.stereo != .none or b.atrop != .none) return null;
            const u = mol.neighbor(a, bi);
            if (u == atom) return null;
            if (std.mem.indexOfScalar(AtomIdx, atoms[0..n], u) != null) continue;
            if (n == max_ligand_atoms) return null;
            atoms[n] = u;
            n += 1;
        }
    }
    var h: [max_ligand_atoms]u64 = undefined;
    var next: [max_ligand_atoms]u64 = undefined;
    for (atoms[0..n], 0..) |a, i| {
        const at = mol.atoms.items[a];
        var x = mix(at.atomic_num, @as(u8, @bitCast(at.formal_charge)));
        x = mix(x, at.isotope);
        x = mix(x, at.totalHs());
        x = mix(x, @intFromBool(at.is_aromatic));
        x = mix(x, at.radical_electrons);
        x = mix(x, at.atom_map);
        h[i] = x;
    }
    // The donor atom: how it is bonded to the centre.
    const donor_side: u64 = if (centre_bond.order == .dative) (if (centre_bond.begin == atoms[0]) 1 else 2) else 0;
    h[0] = mix(h[0], mix(@backingInt(centre_bond.order), donor_side));
    var pairs: [16]u64 = undefined;
    for (0..n) |_| {
        for (atoms[0..n], 0..) |a, i| {
            var k: usize = 0;
            for (mol.bondsOf(a)) |bi| {
                if (bi == bond) continue;
                const b = mol.bonds.items[bi];
                const u = mol.neighbor(a, bi);
                const j = std.mem.indexOfScalar(AtomIdx, atoms[0..n], u).?;
                const side: u64 = if (b.order == .dative) (if (b.begin == a) 1 else 2) else 0;
                pairs[k] = mix(h[j], mix(@backingInt(b.order), side));
                k += 1;
            }
            std.mem.sort(u64, pairs[0..k], {}, std.sort.asc(u64));
            var x = h[i];
            for (pairs[0..k]) |q| x = mix(x, q);
            next[i] = x;
        }
        @memcpy(h[0..n], next[0..n]);
    }
    return h[0];
}

/// Keys for `minOverTies` over the positions of `atom` in the order
/// `order` (bond indices, `empty` for empty places): equal for empty
/// places and for monodentate ligands with the same `ligandHash`, distinct
/// otherwise.
pub fn interchangeableKeys(mol: *const Mol, atom: AtomIdx, order: []const i64, out: []i64) void {
    var hashes: [6]?u64 = undefined;
    for (order, 0..) |k, i| {
        hashes[i] = if (k == empty) null else ligandHash(mol, atom, @intCast(k));
        out[i] = @intCast(i);
        if (k == empty) {
            out[i] = empty;
            continue;
        }
        const hi = hashes[i] orelse continue;
        for (0..i) |j| {
            if (hashes[j] != null and hashes[j].? == hi) {
                out[i] = out[j];
                break;
            }
        }
    }
}

/// Re-expresses the non-tetrahedral marks of `src` on `dst`, a molecule
/// built from it whose atoms may hold their neighbours in another order or
/// have lost some (fragments, scaffolds, R-groups, standardization), as
/// `atrop.carryMarks` does for atropisomers: `map` gives the index in
/// `dst` of each atom of `src` (`mol.removed_atom` for one that is gone;
/// null for the same indices), `replacements` the atoms that stand in for
/// lost neighbours. A lost neighbour leaves an empty place. Every mark of
/// `dst` is replaced; one that cannot be carried (a new neighbour that
/// stands in for nothing) is lost rather than wrong.
pub fn carryMarks(src: *const Mol, dst: *Mol, map: ?[]const AtomIdx, replacements: []const Replacement) void {
    for (dst.atoms.items) |*a| a.nontet = .none;
    if (!anyMark(src)) return;
    const n_dst = dst.numAtoms();
    for (src.atoms.items, 0..) |a, i| {
        if (a.nontet.shape == .none) continue;
        const di = if (map) |m| m[i] else @as(AtomIdx, @intCast(i));
        if (di == mol_mod.removed_atom or di >= n_dst) continue;
        var from_buf: [6]i64 = undefined;
        const from = storageKeys(src, @intCast(i), &from_buf) orelse continue;
        for (from) |*k| {
            if (k.* == empty) continue;
            const x = src.neighbor(@intCast(i), @intCast(k.*));
            var y: ?AtomIdx = null;
            for (replacements) |r| {
                if (r.end == i and r.nbr == x) y = r.atom;
            }
            if (y == null) {
                const mx = if (map) |m| m[x] else x;
                if (mx != mol_mod.removed_atom and mx < n_dst) y = mx;
            }
            const b = if (y) |yy| dst.bondBetween(di, yy) else null;
            k.* = if (b) |bb| bb else empty;
        }
        dst.atoms.items[di].nontet = a.nontet;
        var to_buf: [6]i64 = undefined;
        const to = storageKeys(dst, di, &to_buf) orelse {
            dst.atoms.items[di].nontet = .none;
            continue;
        };
        const p = reorder(a.nontet.shape, a.nontet.perm, from, to);
        dst.atoms.items[di].nontet = if (p == 0) .none else .{ .shape = a.nontet.shape, .perm = @intCast(minOverTies(a.nontet.shape, p, to)) };
    }
}

/// Descriptor of a marked atom relative to classes of its neighbours, for
/// canonical ranking, offset by shape so that shapes do not collide (and
/// not with the tetrahedral parities 1 and 2): the permutation number for
/// the positions sorted with empty places first, then monodentate ligands
/// by `ligandHash`, then the other neighbours by class; the smallest over
/// empty places and over equal ligands. Equal ligands can trade places
/// without changing the molecule, so they leave nothing to decide and the
/// descriptor does not depend on how ties between them are broken. Null
/// when two other neighbours share a class.
pub fn descriptorIn(mol: *const Mol, classes: anytype, atom: AtomIdx) ?u8 {
    const s = mol.atoms.items[atom].nontet;
    if (s.shape == .none) return null;
    const n = maxNeighbors(s.shape);
    const bonds = mol.bondsOf(atom);
    if (bonds.len > n) return null;
    const Key = struct { cat: u8, val: u64 };
    var keys: [6]Key = undefined;
    for (0..n) |i| {
        if (i >= bonds.len) {
            keys[i] = .{ .cat = 0, .val = 0 };
        } else if (ligandHash(mol, atom, bonds[i])) |h| {
            keys[i] = .{ .cat = 1, .val = h };
        } else {
            keys[i] = .{ .cat = 2, .val = classes.of(mol.neighbor(atom, bonds[i])) };
        }
    }
    var order: [6]u8 = undefined;
    for (0..n) |i| order[i] = @intCast(i);
    const lessThan = struct {
        fn f(k: *const [6]Key, a: u8, b: u8) bool {
            const x = k[a];
            const y = k[b];
            if (x.cat != y.cat) return x.cat < y.cat;
            if (x.val != y.val) return x.val < y.val;
            return a < b;
        }
    }.f;
    std.mem.sort(u8, order[0..n], &keys, lessThan);
    var from: [6]i64 = undefined;
    var to: [6]i64 = undefined;
    var group: [6]i64 = undefined;
    for (0..n) |i| {
        from[i] = @intCast(i);
        to[i] = order[i];
        const k = keys[order[i]];
        group[i] = @intCast(i);
        if (i > 0) {
            const prev = keys[order[i - 1]];
            if (k.cat == prev.cat and k.val == prev.val) {
                if (k.cat == 2) return null;
                group[i] = group[i - 1];
            }
        }
    }
    const p = reorder(s.shape, s.perm, from[0..n], to[0..n]);
    if (p == 0) return null;
    const offset: u8 = switch (s.shape) {
        .none => unreachable,
        .square_planar => 10,
        .trigonal_bipyramidal => 20,
        .octahedral => 50,
    };
    return offset + minOverTies(s.shape, p, group[0..n]);
}

fn sub(a: Coord, b: Coord) Coord {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Coord, b: Coord) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn cross(a: Coord, b: Coord) Coord {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn normalized(a: Coord) Coord {
    const len = @sqrt(dot(a, a));
    if (len == 0) return a;
    return .{ a[0] / len, a[1] / len, a[2] / len };
}

/// RDKit's `VOLTEST`.
fn volTest(v: []const Coord, x: usize, y: usize, z: usize) bool {
    return dot(v[x], cross(v[y], v[z])) >= 0;
}

/// Cosine of 100 degrees: RDKit's `angleTo(...) < 100 degrees` is
/// `cos > cos_100`.
const cos_100 = -0.17364817766693033;

fn octahedralFrom3D(pair: [6]u8, v: []const Coord) u8 {
    return switch (pair[0]) {
        2 => switch (pair[2]) { // a-b
            4 => if (volTest(v, 0, 3, 4)) 28 else 27,
            5 => if (volTest(v, 0, 2, 3)) 25 else 30,
            else => if (volTest(v, 0, 2, 3)) 26 else 29,
        },
        3 => switch (pair[1]) { // a-c
            4 => if (volTest(v, 0, 3, 4)) 22 else 21,
            5 => if (volTest(v, 0, 1, 3)) 19 else 24,
            else => if (volTest(v, 0, 1, 3)) 20 else 23,
        },
        4 => switch (pair[1]) { // a-d
            3 => if (volTest(v, 0, 2, 4)) 13 else 12,
            5 => if (volTest(v, 0, 1, 2)) 6 else 18,
            else => if (volTest(v, 0, 1, 2)) 7 else 17,
        },
        5 => switch (pair[1]) { // a-e
            3 => if (volTest(v, 0, 2, 3)) 11 else 9,
            4 => if (volTest(v, 0, 1, 2)) 3 else 16,
            else => if (volTest(v, 0, 1, 2)) 5 else 15,
        },
        else => switch (pair[1]) { // a-f
            3 => if (volTest(v, 0, 2, 3)) 10 else 8,
            4 => if (volTest(v, 0, 1, 2)) 1 else 2,
            else => if (volTest(v, 0, 1, 2)) 4 else 14,
        },
    };
}

/// The non-tetrahedral mark of `atom` read from 3D coordinates, as RDKit's
/// `assignNontetrahedralChiralTypeFrom3D` reads it: elements from
/// phosphorus on, three to six neighbours, and at least one pair of
/// neighbours on opposite sides (an angle above about 154 degrees). A
/// T-shape or four neighbours in a plane are square planar, a see-saw
/// trigonal bipyramidal or octahedral (by the angle between the two other
/// neighbours), five neighbours trigonal bipyramidal or square pyramidal
/// (octahedral with an empty place), six octahedral. Null for anything
/// else; the caller then tries a tetrahedral centre.
pub fn fromPositions(mol: *const Mol, coords: []const Coord, atom: AtomIdx) ?Stereo {
    const tolerance = 0.1;
    if (mol.atoms.items[atom].atomic_num < 15) return null;
    const bonds = mol.bondsOf(atom);
    if (bonds.len < 3 or bonds.len > 6) return null;
    var v: [6]Coord = undefined;
    for (bonds, 0..) |bi, k| v[k] = normalized(sub(coords[mol.neighbor(atom, bi)], coords[atom]));
    const count = bonds.len;

    // pair[i]: 1 + the neighbour opposite neighbour i, or 0.
    var pair: [6]u8 = @splat(0);
    var pairs: usize = 0;
    for (0..count) |i| {
        for (i + 1..count) |j| {
            if (dot(v[i], v[j]) < -(1 - tolerance)) {
                if (pair[i] != 0 or pair[j] != 0) return null;
                pair[i] = @intCast(j + 1);
                pair[j] = @intCast(i + 1);
                pairs += 1;
            }
        }
    }
    const SP: Shape = .square_planar;
    const TB: Shape = .trigonal_bipyramidal;
    const OH: Shape = .octahedral;
    const cosAngle = struct {
        fn f(a: Coord, b: Coord) f64 {
            return dot(a, b);
        }
    }.f;
    switch (pairs) {
        1 => switch (count) {
            3 => { // T-shape
                const perm: u8 = if (pair[0] == 0) 3 else if (pair[0] == 2) 2 else 1;
                return .{ .shape = SP, .perm = @intCast(perm) };
            },
            4 => { // see-saw
                var shape: Shape = undefined;
                var perm: u8 = undefined;
                if (pair[0] == 2) {
                    if (cosAngle(v[2], v[3]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 2, 3)) 25 else 29;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 0, 2, 3)) 7 else 8;
                    }
                } else if (pair[0] == 3) {
                    if (cosAngle(v[1], v[3]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 1, 3)) 19 else 23;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 0, 1, 3)) 5 else 6;
                    }
                } else if (pair[0] == 4) {
                    if (cosAngle(v[1], v[2]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 1, 2)) 6 else 17;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 0, 1, 2)) 3 else 4;
                    }
                } else if (pair[1] == 3) {
                    if (cosAngle(v[0], v[3]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 1, 3)) 10 else 8;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 1, 0, 3)) 13 else 14;
                    }
                } else if (pair[1] == 4) {
                    if (cosAngle(v[0], v[2]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 1, 3)) 1 else 2;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 1, 0, 2)) 10 else 12;
                    }
                } else { // c-d
                    if (cosAngle(v[0], v[1]) > cos_100) {
                        shape = OH;
                        perm = if (volTest(&v, 0, 1, 3)) 4 else 14;
                    } else {
                        shape = TB;
                        perm = if (volTest(&v, 3, 0, 1)) 16 else 19;
                    }
                }
                return .{ .shape = shape, .perm = @intCast(perm) };
            },
            5 => { // trigonal bipyramidal
                const perm: u8 = if (pair[0] == 2)
                    (if (volTest(&v, 0, 2, 3)) 7 else 8)
                else if (pair[0] == 3)
                    (if (volTest(&v, 0, 1, 3)) 5 else 6)
                else if (pair[0] == 4)
                    (if (volTest(&v, 0, 1, 2)) 3 else 4)
                else if (pair[0] == 5)
                    (if (volTest(&v, 0, 1, 2)) 1 else 2)
                else if (pair[1] == 3)
                    (if (volTest(&v, 1, 0, 3)) 13 else 14)
                else if (pair[1] == 4)
                    (if (volTest(&v, 1, 0, 2)) 10 else 12)
                else if (pair[1] == 5)
                    (if (volTest(&v, 1, 0, 2)) 9 else 11)
                else if (pair[2] == 4)
                    (if (volTest(&v, 2, 0, 1)) 16 else 19)
                else if (pair[2] == 5)
                    (if (volTest(&v, 2, 0, 1)) 15 else 20)
                else
                    (if (volTest(&v, 3, 0, 1)) 17 else 18);
                return .{ .shape = TB, .perm = @intCast(perm) };
            },
            else => return null,
        },
        2 => {
            if (count == 4) { // square planar
                const perm: u8 = if (pair[0] == 2) 2 else if (pair[0] == 3) 1 else 3;
                return .{ .shape = SP, .perm = @intCast(perm) };
            }
            if (count == 5) { // square pyramidal
                return .{ .shape = OH, .perm = @intCast(octahedralFrom3D(pair, &v)) };
            }
            return null;
        },
        3 => {
            if (count == 6) return .{ .shape = OH, .perm = @intCast(octahedralFrom3D(pair, &v)) };
            return null;
        },
        else => return null,
    }
}

const testing = std.testing;

test "swap tables are involutions" {
    for ([_]Shape{ .square_planar, .trigonal_bipyramidal, .octahedral }) |shape| {
        const n = maxNeighbors(shape);
        for (1..@as(usize, maxPermutation(shape)) + 1) |p| {
            for (0..n) |x| {
                for (x + 1..n) |y| {
                    const q = swap(shape, @intCast(p), x, y);
                    try testing.expect(q != 0);
                    try testing.expectEqual(@as(u8, @intCast(p)), swap(shape, q, x, y));
                }
            }
            const m = inverted(shape, @intCast(p));
            try testing.expectEqual(@as(u8, @intCast(p)), inverted(shape, m));
        }
    }
}

test "reorder round trip and placeholders" {
    const from = [_]i64{ 3, 1, empty, 7 };
    const to = [_]i64{ 7, empty, 3, 1 };
    for (1..4) |p| {
        const q = reorder(.square_planar, @intCast(p), &from, &to);
        try testing.expectEqual(@as(u8, @intCast(p)), reorder(.square_planar, q, &to, &from));
    }
    // Two empty places of a square planar centre: swapping them gives
    // another number for the same centre.
    const keys = [_]i64{ 0, 1, empty, empty };
    try testing.expectEqual(minOverTies(.square_planar, 1, &keys), minOverTies(.square_planar, swap(.square_planar, 1, 2, 3), &keys));
}

const root = @import("root.zig");

fn canonical(smiles: []const u8) ![]u8 {
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return root.writeSmiles(testing.allocator, &m, .{});
}

test "SMILES spellings as RDKit writes them" {
    const cases = [_][2][]const u8{
        .{ "F[Pt@SP1](Cl)Br", "[F][Pt@SP1]([Cl])[Br]" },
        .{ "F[Pt@SP1H](Cl)Br", "[F][Pt@SP1H]([Cl])[Br]" },
        .{ "Cl[Pt@SP1](F)(Br)I", "[F][Pt@SP3]([Cl])([Br])[I]" },
        .{ "Cl[Pt@SP3](F)(Br)I", "[F][Pt@SP1]([Cl])([Br])[I]" },
        .{ "F[P@TB1](Cl)(Br)(I)C", "C[P@TB8](F)(Cl)(Br)I" },
        .{ "C1CC[Pt@SP3]1(Cl)Br", "[Cl][Pt@SP3]1([Br])[CH2]C[CH2]1" },
        // Without a number the mark says nothing.
        .{ "F[Pt@SP](Cl)(Br)I", "[F][Pt]([Cl])([Br])[I]" },
    };
    for (cases) |case| {
        const got = try canonical(case[0]);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(case[1], got);
    }
    try testing.expectError(error.InvalidSmiles, root.parseSmiles(testing.allocator, "F[Pt@SP4](Cl)(Br)I", .{}));
    try testing.expectError(error.InvalidSmiles, root.parseSmiles(testing.allocator, "F[Co@OH31](Cl)(Br)(I)(N)C", .{}));
}

test "cis and trans square planar centres" {
    // SP1 and SP3 put the two chlorides cis here, SP2 trans.
    const cis = try canonical("Cl[Pt@SP1](Cl)([NH3])[NH3]");
    defer testing.allocator.free(cis);
    const cis2 = try canonical("[NH3][Pt@SP3](Cl)([NH3])Cl");
    defer testing.allocator.free(cis2);
    const trans = try canonical("Cl[Pt@SP2](Cl)([NH3])[NH3]");
    defer testing.allocator.free(trans);
    try testing.expectEqualStrings(cis, cis2);
    try testing.expect(!std.mem.eql(u8, cis, trans));
}

test "canonical SMILES with non-tetrahedral centres do not depend on the atom order" {
    const inputs = [_][]const u8{
        "Cl[Pt@SP2](Cl)([NH3])[NH3]",
        "F[Co@OH7](F)(Cl)(Cl)(Br)Br",
        "Br[Ru@OH7](Br)(Br)(Br)(Br)NCCN[Ru@OH11](Br)(Br)(Br)(Br)Br",
        "[Co@OH5]%81%82%83%84%85%86.N%81CCN%82.N%83CCN%84.N%85CCN%86",
        "[Co@OH19]%81%82%83%84(Cl)Cl.N%81CCN%82.N%83CC(=O)O%84",
        "F[P@TB13](Cl)(Cl)(F)C",
        "F[Pt@SP2H](Cl)Cl",
    };
    for (inputs) |smiles| {
        const want = try canonical(smiles);
        defer testing.allocator.free(want);
        for (1..9) |seed| {
            var m = try root.parseSmiles(testing.allocator, smiles, .{});
            defer m.deinit();
            const shuffled = try root.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
            defer testing.allocator.free(shuffled);
            const got = try canonical(shuffled);
            defer testing.allocator.free(got);
            try testing.expectEqualStrings(want, got);
        }
    }
}

test "hydrogens on a non-tetrahedral centre stay atoms; removed bonds leave empty places" {
    var m = try root.parseSmiles(testing.allocator, "[H][Pt@SP1](F)(Cl)Br", .{});
    defer m.deinit();
    try testing.expectEqual(@as(u32, 5), m.numAtoms());
    try testing.expect(m.atoms.items[1].nontet.shape == .square_planar);
    // Dropping the bond to the hydrogen: the same as reading it as a
    // bracket hydrogen.
    const gone = [_]bool{ true, false, false, false };
    const dropped = dropPositions(&m, 1, &gone);
    var h = try root.parseSmiles(testing.allocator, "[Pt@SP1H](F)(Cl)Br", .{});
    defer h.deinit();
    try testing.expectEqual(h.atoms.items[0].nontet, dropped);
}

test "non-tetrahedral marks carried to a molecule without some atoms" {
    var m = try root.parseSmiles(testing.allocator, "F[Co@OH19](Cl)(Br)(I)(N)O", .{});
    defer m.deinit();
    for (0..m.numAtoms()) |gone_atom| {
        if (gone_atom == 1) continue;
        var remove: [7]bool = @splat(false);
        remove[gone_atom] = true;
        var gone: [6]bool = @splat(false);
        gone[m.bondBetween(1, @intCast(gone_atom)).?] = true;
        const want = dropPositions(&m, 1, &gone);
        var out = try root.scaffold.withoutAtoms(testing.allocator, &m, &remove);
        defer out.deinit();
        try testing.expectEqual(want, out.atoms.items[if (gone_atom < 1) 0 else 1].nontet);
    }
}

test "non-tetrahedral marks from 3D follow any order of the bonds" {
    const shapes = [_]struct { smiles: []const u8, dirs: []const Coord }{
        .{ .smiles = "[Co](F)(Cl)(Br)(I)(N)O", .dirs = &.{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 }, .{ 0, 0, -1 } } },
        .{ .smiles = "P(F)(Cl)(Br)(I)C", .dirs = &.{ .{ 0, 0, 1 }, .{ 0, 0, -1 }, .{ 1, 0, 0 }, .{ -0.5, 0.866, 0 }, .{ -0.5, -0.866, 0 } } },
        .{ .smiles = "[Pt](F)(Cl)(Br)I", .dirs = &.{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ -1, 0, 0 }, .{ 0, -1, 0 } } },
        .{ .smiles = "[Ru](F)(Cl)(Br)(I)N", .dirs = &.{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 } } },
    };
    for (shapes) |case| {
        var m = try root.parseSmiles(testing.allocator, case.smiles, .{});
        defer m.deinit();
        const n = m.numAtoms();
        var coords: [7]Coord = undefined;
        coords[0] = .{ 0, 0, 0 };
        for (case.dirs, 1..) |d, i| coords[i] = .{ 2 * d[0], 2 * d[1], 2 * d[2] };
        const s = fromPositions(&m, coords[0..n], 0).?;
        m.atoms.items[0].nontet = s;
        var from_buf: [6]i64 = undefined;
        const from = storageKeys(&m, 0, &from_buf).?;
        const k = m.adjacency.items[0].items.len;
        for (1..k) |_| {
            std.mem.rotate(BondIdx, m.adjacency.items[0].items, 1);
            var to_buf: [6]i64 = undefined;
            const to = storageKeys(&m, 0, &to_buf).?;
            const got = fromPositions(&m, coords[0..n], 0).?;
            try testing.expectEqual(s.shape, got.shape);
            try testing.expectEqual(reorder(s.shape, s.perm, from, to), got.perm);
        }
    }
}
