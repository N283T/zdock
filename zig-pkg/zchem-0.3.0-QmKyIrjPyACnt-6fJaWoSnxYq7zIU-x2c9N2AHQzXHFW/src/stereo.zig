//! Stereochemistry perception and clean-up.
//!
//! Two kinds of stereo are handled: tetrahedral centres (`Atom.chiral_tag`,
//! also on the middle atom of an allene, see `allene.zig`) and cis/trans
//! double bonds (`Bond.stereo`). After parsing, stereo marks
//! that cannot mean anything are removed, so that two inputs describing the
//! same molecule end up with the same marks:
//!
//! - a centre must be able to be tetrahedral (sp3, right coordination; the
//!   rules for nitrogen, phosphorus and sulfur follow RDKit and InChI);
//! - its neighbours must be distinguishable, with an exception for ring
//!   stereo such as cis/trans-1,4-dimethylcyclohexane, where two ring
//!   neighbours are equivalent but the relative configuration is real;
//! - a double bond needs distinguishable substituents on both ends and must
//!   not sit in a ring smaller than eight atoms;
//! - the bridgeheads of a small cage only invert together
//!   (`cage_locks.zig`): their marks go when inverting the whole cage gives
//!   the same molecule.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const rings_mod = @import("rings.zig");
const canon = @import("canon.zig");
const aromaticity = @import("aromaticity.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const cage_locks = @import("cage_locks.zig");
const nontetrahedral = @import("nontetrahedral.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondDir = mol_mod.BondDir;
const RingInfo = rings_mod.RingInfo;

/// Double bonds in rings smaller than this cannot be cis/trans isomers.
pub const min_ring_size_for_bond_stereo = 8;

fn flip(dir: BondDir) BondDir {
    return switch (dir) {
        .none => .none,
        .up => .down,
        .down => .up,
    };
}

/// Direction of the first marked single bond at `atom` other than `skip`,
/// read from `atom` towards the substituent.
fn markedSubstituent(mol: *const Mol, atom: AtomIdx, skip: BondIdx) ?struct { atom: AtomIdx, dir: BondDir } {
    for (mol.bondsOf(atom)) |bi| {
        if (bi == skip) continue;
        const b = mol.bonds.items[bi];
        if (b.dir == .none) continue;
        if (b.order != .single and b.order != .aromatic) continue;
        return .{ .atom = b.other(atom), .dir = if (b.begin == atom) b.dir else flip(b.dir) };
    }
    return null;
}

/// Converts `/` and `\` bond directions into cis/trans marks on the double
/// bonds between them, then clears the directions.
pub fn assignBondStereoFromDirections(mol: *Mol) void {
    for (mol.bonds.items, 0..) |*b, i| {
        if (b.order != .double) continue;
        const bi: BondIdx = @intCast(i);
        const deg_a = mol.degree(b.begin);
        const deg_b = mol.degree(b.end);
        if (deg_a < 2 or deg_a > 3 or deg_b < 2 or deg_b > 3) continue;
        const x = markedSubstituent(mol, b.begin, bi) orelse continue;
        const y = markedSubstituent(mol, b.end, bi) orelse continue;
        b.stereo = if (x.dir == y.dir) .cis else .trans;
        b.stereo_atoms = .{ x.atom, y.atom };
    }
    for (mol.bonds.items) |*b| b.dir = .none;
}

fn totalValence(a: mol_mod.Atom) i32 {
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    return @as(i32, a.explicit_valence) + implicit;
}

fn totalDegree(mol: *const Mol, atom: AtomIdx) i32 {
    return @as(i32, @intCast(mol.degree(atom))) + mol.atoms.items[atom].totalHs();
}

fn isConjugationCandidate(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    const vals = element.valences(a.atomic_num);
    // Hypervalent neutral atoms do not conjugate.
    if (a.formal_charge == 0 and vals[0] >= 0 and totalValence(a) > vals[0]) return false;
    const n_outer = element.outerElectrons(a.atomic_num);
    // Beyond the first row, group 15/16 atoms only count when terminal
    // chalcogens (the P in Pc1ccccc1 is not sp2).
    const allowed = a.atomic_num <= 10 or (n_outer != 5 and n_outer != 6) or
        (n_outer == 6 and totalDegree(mol, atom) < 2);
    return allowed and aromaticity.countElectrons(mol, atom) > 0;
}

/// Marks conjugated bonds: aromatic bonds, and bonds around an atom that
/// joins a multiple bond to another pi-capable atom.
pub fn findConjugatedBonds(mol: *const Mol, conjugated: []bool) void {
    for (mol.bonds.items, conjugated) |b, *c| c.* = b.is_aromatic;
    for (0..mol.numAtoms()) |i| {
        const atom: AtomIdx = @intCast(i);
        if (!isConjugationCandidate(mol, atom)) continue;
        const sbo = totalDegree(mol, atom);
        if (sbo < 2 or sbo > 3) continue;
        for (mol.bondsOf(atom)) |b1| {
            if (mol.bonds.items[b1].valenceTwiceFor(atom) < 3) continue;
            if (!isConjugationCandidate(mol, mol.neighbor(atom, b1))) continue;
            for (mol.bondsOf(atom)) |b2| {
                if (b1 == b2) continue;
                const at2 = mol.neighbor(atom, b2);
                if (totalDegree(mol, at2) > 3) continue;
                if (isConjugationCandidate(mol, at2)) {
                    conjugated[b1] = true;
                    conjugated[b2] = true;
                }
            }
        }
    }
}

pub fn hasConjugatedBond(mol: *const Mol, conjugated: []const bool, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (conjugated[bi]) return true;
    }
    return false;
}

/// Sigma bonds plus lone pairs (plus radicals when below an octet).
pub fn stericNumber(mol: *const Mol, atom: AtomIdx) i32 {
    const a = mol.atoms.items[atom];
    var deg = totalDegree(mol, atom);
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        if (b.order == .zero or (b.order == .dative and b.end != atom)) deg -= 1;
    }
    if (a.atomic_num <= 1) return deg;
    const n_outer: i32 = element.outerElectrons(a.atomic_num);
    const tv = totalValence(a);
    const chg: i32 = a.formal_charge;
    const free = n_outer - (tv + chg);
    if (tv + n_outer - chg < 8) {
        const radicals: i32 = a.radical_electrons;
        return deg + @divTrunc(free - radicals, 2) + radicals;
    }
    return deg + @divTrunc(free, 2);
}

pub fn isSp3(mol: *const Mol, conjugated: []const bool, atom: AtomIdx) bool {
    return isSp3Opt(mol, conjugated, atom, false);
}

/// `isSp3`, optionally letting a dummy atom with four neighbours keep a
/// tetrahedral mark (see `CleanupOptions.dummy_centers`).
fn isSp3Opt(mol: *const Mol, conjugated: []const bool, atom: AtomIdx, dummy_centers: bool) bool {
    const a = mol.atoms.items[atom];
    if (a.atomic_num == 0) {
        if (!dummy_centers) return false;
        const n = totalDegree(mol, atom);
        return n == 3 or n == 4;
    }
    const td = totalDegree(mol, atom);
    // A tetrahedral mark on a four-coordinate atom is taken at face value.
    if (a.chiral_tag != .none and td == 4) return true;
    const norbs = if (a.atomic_num < 89) stericNumber(mol, atom) else td;
    if (norbs != 4) return false;
    return td > 3 or !hasConjugatedBond(mol, conjugated, atom);
}

/// Three or more ring bonds, each in a ring that shares at least two bonds
/// with another ring through this atom.
pub fn isBridgehead(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) bool {
    var ring_bonds: [8]BondIdx = undefined;
    var n_ring_bonds: usize = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (!info.isBondInRing(bi)) continue;
        if (n_ring_bonds == ring_bonds.len) return false;
        ring_bonds[n_ring_bonds] = bi;
        n_ring_bonds += 1;
    }
    if (n_ring_bonds < 3) return false;

    var covered: [8]bool = @splat(false);
    for (info.bond_rings, info.atom_rings, 0..) |ring_i, atoms_i, i| {
        if (std.mem.indexOfScalar(AtomIdx, atoms_i, atom) == null) continue;
        for (info.bond_rings[i + 1 ..], info.atom_rings[i + 1 ..]) |ring_j, atoms_j| {
            if (std.mem.indexOfScalar(AtomIdx, atoms_j, atom) == null) continue;
            var shared: usize = 0;
            for (ring_i) |b| {
                if (std.mem.indexOfScalar(BondIdx, ring_j, b) != null) shared += 1;
            }
            if (shared < 2) continue;
            for (ring_bonds[0..n_ring_bonds], 0..) |rb, k| {
                if (std.mem.indexOfScalar(BondIdx, ring_i, rb) != null or
                    std.mem.indexOfScalar(BondIdx, ring_j, rb) != null) covered[k] = true;
            }
        }
    }
    for (covered[0..n_ring_bonds]) |c| {
        if (!c) return false;
    }
    return true;
}

/// Whether the atom's coordination allows a tetrahedral stereocentre at all.
pub fn isPotentialCenter(mol: *const Mol, info: *const RingInfo, conjugated: []const bool, atom: AtomIdx) bool {
    return isPotentialCenterOpt(mol, info, conjugated, atom, false);
}

fn isPotentialCenterOpt(mol: *const Mol, info: *const RingInfo, conjugated: []const bool, atom: AtomIdx, dummy_centers: bool) bool {
    const a = mol.atoms.items[atom];
    // A dummy atom with three neighbours is a candidate for ring
    // stereochemistry only; `cleanupMarks` drops its mark unless the ring
    // ties allow it.
    if (dummy_centers and a.atomic_num == 0 and mol.degree(atom) == 3) return true;
    const degree: i32 = @intCast(mol.degree(atom));
    const hs: i32 = a.totalHs();
    const total = degree + hs;
    if (total > 4 or total < 3) return false;
    const is_pnictogen = a.atomic_num == 15 or a.atomic_num == 33;
    if (degree < 3 and !is_pnictogen) return false;
    if (degree != 3) return true;
    if (hs == 1) return true;

    // Truly three-coordinate: only with a configurationally stable lone pair.
    switch (a.atomic_num) {
        7 => return isSp3(mol, conjugated, atom) and !hasConjugatedBond(mol, conjugated, atom) and
            (info.minAtomRingSize(atom) == 3 or isBridgehead(mol, info, atom)),
        15, 33 => return true,
        16, 34 => return a.explicit_valence == 4 or (a.explicit_valence == 3 and a.formal_charge == 1),
        else => return false,
    }
}

/// Makes the stereo of double bond `bi` refer to neighbours its ends are
/// bonded to by a bond that can carry a direction (single or aromatic). A
/// neighbour held by a dative bond is no reference: SMILES cannot put a
/// direction on that bond, so a mark that depends on it could not be
/// written. Neither is one held by a multiple bond: `C1CCCCCc/c=c/C1` is
/// read with a mark on `c=c` that refers to the aromatic bond before it,
/// which kekulization makes the other double bond of an allene. With
/// another substituent on that end the reference moves to it; otherwise
/// there is nothing to refer to and the result is false.
fn referToCovalentNeighbors(mol: *Mol, bi: BondIdx) bool {
    const b = &mol.bonds.items[bi];
    const ends = [2]AtomIdx{ b.begin, b.end };
    for (ends, 0..) |end, k| {
        const ref = b.stereo_atoms[k];
        const ref_bond = mol.bondBetween(end, ref) orelse return false;
        if (carriesDirection(mol.bonds.items[ref_bond].order)) continue;
        var other: ?AtomIdx = null;
        for (mol.bondsOf(end)) |obi| {
            if (obi == bi or obi == ref_bond) continue;
            if (carriesDirection(mol.bonds.items[obi].order)) other = mol.neighbor(end, obi);
        }
        b.stereo_atoms[k] = other orelse return false;
        b.stereo = if (b.stereo == .cis) .trans else .cis;
    }
    return true;
}

/// Whether a bond of this order can be written with `/` or `\`.
fn carriesDirection(order: mol_mod.BondOrder) bool {
    return order == .single or order == .aromatic;
}

/// Removes chirality marks from atoms that cannot be tetrahedral centres.
/// Does not look at whether the neighbours differ; see `cleanup`.
pub fn removeImpossibleCenters(allocator: Allocator, mol: *Mol, info: *const RingInfo) Allocator.Error!void {
    return removeImpossibleCentersOpt(allocator, mol, info, .{});
}

fn removeImpossibleCentersOpt(allocator: Allocator, mol: *Mol, info: *const RingInfo, options: CleanupOptions) Allocator.Error!void {
    const dummy_centers = options.dummy_centers;
    var any = false;
    for (mol.atoms.items) |a| any = any or a.chiral_tag != .none;
    if (!any) return;

    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    if (options.conjugated) |given| {
        @memcpy(conjugated, given);
    } else {
        findConjugatedBonds(mol, conjugated);
    }
    for (mol.atoms.items, 0..) |*a, i| {
        if (a.chiral_tag == .none) continue;
        const atom: AtomIdx = @intCast(i);
        if (mol.degree(atom) == 2) {
            if (allene.find(mol, atom)) |axis| {
                if (!isPossibleAxis(mol, info, axis)) a.chiral_tag = .none;
                continue;
            }
        }
        // An aromatic atom is planar. It only has a fourth neighbour when
        // the ring coordinates a metal, and a mark there would say on which
        // face the metal sits, once per ring atom.
        if (a.is_aromatic or !isSp3Opt(mol, conjugated, atom, dummy_centers) or !isPotentialCenterOpt(mol, info, conjugated, atom, dummy_centers)) a.chiral_tag = .none;
    }
}

/// Whether an allene can be stereogenic: two substituents on each terminal
/// and no cumulated bond in a ring too small to hold a twisted chain (the
/// limit for double bonds is used; cyclonona-1,2-diene is chiral).
fn isPossibleAxis(mol: *const Mol, info: *const RingInfo, axis: allene.Axis) bool {
    if (!allene.isPossible(mol, axis)) return false;
    for (axis.end_bonds) |bi| {
        const size = info.minBondRingSize(bi);
        if (size != 0 and size < min_ring_size_for_bond_stereo) return false;
    }
    return true;
}

/// Whether `atom` is trigonal planar for the purpose of an atropisomer:
/// three electron domains, or a conjugated atom with a lone pair (the
/// nitrogen of an amide or an aniline), as RDKit's hybridization makes
/// both SP2.
fn isAtropSp2(mol: *const Mol, conjugated: []const bool, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    if (a.atomic_num <= 1) return false;
    const td = totalDegree(mol, atom);
    if (td < 2 or td > 3) return false;
    const norbs = stericNumber(mol, atom);
    if (norbs == 3) return true;
    return norbs == 4 and hasConjugatedBond(mol, conjugated, atom);
}

/// Drops atropisomer marks on bonds that cannot be atropisomeric: not a
/// single bond between two sp2 atoms with one or two substituents on each
/// end, or in a ring smaller than eight atoms (RDKit's
/// `cleanupAtropisomers` uses the same limit). `given` stands in for the
/// conjugation of the bonds (`CleanupOptions.conjugated`): a molecular
/// hash that turned an aryl into radicals keeps its marks, as RDKit does.
fn removeImpossibleAtropisomers(allocator: Allocator, mol: *Mol, info: *const RingInfo, given: ?[]const bool) Allocator.Error!void {
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    if (given) |g| @memcpy(conjugated, g) else findConjugatedBonds(mol, conjugated);
    for (mol.bonds.items, 0..) |*b, i| {
        if (b.atrop == .none) continue;
        const bi: BondIdx = @intCast(i);
        const ok = atrop.isCandidateShape(mol, bi) and
            isAtropSp2(mol, conjugated, b.begin) and isAtropSp2(mol, conjugated, b.end) and
            blk: {
                const size = info.minBondRingSize(bi);
                break :blk size == 0 or size >= min_ring_size_for_bond_stereo;
            };
        if (!ok) b.atrop = .none;
    }
}

/// Whether an end of atropisomer bond `bi` has two substituents in the
/// same class. Deliberately not RDKit: RDKit keeps such a mark (it has no
/// symmetry check for atropisomers), but rotating the end by 180 degrees
/// then gives the same molecule, so the mark could be read either way and
/// canonical output would depend on atom order. Ring ties are not
/// examined further (a mark could be real relative to another axis
/// through a symmetric ring); such marks are dropped too.
fn atropEndsTie(mol: *const Mol, class: []const u32, bi: BondIdx) bool {
    const e = atrop.ends(mol, bi) orelse return true;
    for (0..2) |k| {
        const s = e.second(k) orelse continue;
        if (class[e.ref(k)] == class[s]) return true;
    }
    return false;
}

/// Ties of an allene: those of the substituents of each terminal.
fn classifyAxisTies(info: *const RingInfo, mol: *const Mol, class: []const u32, axis: allene.Axis) Ties {
    var result: Ties = .none;
    for (0..2) |e| {
        const first = axis.refs[2 * e];
        const second = axis.refs[2 * e + 1];
        if (second == allene.implicit or class[first] != class[second]) continue;
        const end = axis.ends[e];
        const b1 = mol.bondBetween(end, first).?;
        const b2 = mol.bondBetween(end, second).?;
        if (!info.isBondInRing(b1) and !info.isBondInRing(b2)) return .symmetric;
        result = .ring;
    }
    return result;
}

/// How the neighbours of a marked centre compare under the symmetry classes.
pub const Ties = enum {
    /// All different: a stereocentre.
    none,
    /// The mark cannot mean anything: two equivalent neighbours on acyclic
    /// bonds (swapping the branches is a symmetry), or three equivalent
    /// neighbours held together by rings (an adamantane bridgehead, where
    /// the cage allows only one arrangement).
    symmetric,
    /// Pairs of equivalent neighbours through ring bonds: may still be
    /// stereogenic relative to other centres (cis/trans ring substitution,
    /// spiro atoms).
    ring,
};

/// Labels the neighbours of `atom` by the connected component they fall in
/// once `atom` is removed. A spiro atom splits its neighbours into two
/// rings; a cage atom keeps them together.
fn neighborComponents(allocator: Allocator, mol: *const Mol, atom: AtomIdx, out: []u32) Allocator.Error!void {
    const unset = std.math.maxInt(u32);
    const label = try allocator.alloc(u32, mol.numAtoms());
    defer allocator.free(label);
    @memset(label, unset);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);

    var next: u32 = 0;
    for (mol.bondsOf(atom), 0..) |bi, k| {
        const start = mol.neighbor(atom, bi);
        if (label[start] == unset) {
            label[start] = next;
            queue.clearRetainingCapacity();
            try queue.append(allocator, start);
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                for (mol.bondsOf(cur)) |nb| {
                    const nbr = mol.neighbor(cur, nb);
                    if (nbr == atom or label[nbr] != unset) continue;
                    label[nbr] = next;
                    try queue.append(allocator, nbr);
                }
            }
            next += 1;
        }
        out[k] = label[start];
    }
}

pub fn classifyTies(allocator: Allocator, mol: *const Mol, info: *const RingInfo, class: []const u32, atom: AtomIdx, skip: ?BondIdx) Allocator.Error!Ties {
    const bonds = mol.bondsOf(atom);
    var result: Ties = .none;
    var crowded = false;
    for (bonds, 0..) |b1, i| {
        if (skip != null and skip.? == b1) continue;
        var same: usize = 1;
        for (bonds[i + 1 ..]) |b2| {
            if (skip != null and skip.? == b2) continue;
            if (class[mol.neighbor(atom, b1)] != class[mol.neighbor(atom, b2)]) continue;
            same += 1;
            if (!info.isBondInRing(b1) and !info.isBondInRing(b2)) return .symmetric;
            result = .ring;
        }
        if (same >= 3) crowded = true;
    }
    if (!crowded) return result;

    // Three or more equivalent neighbours: fine if they belong to different
    // rings (spiro), meaningless if one ring system holds three of them.
    var comp: [16]u32 = undefined;
    if (bonds.len > comp.len) return .symmetric;
    try neighborComponents(allocator, mol, atom, comp[0..bonds.len]);
    for (bonds, 0..) |b1, i| {
        var same: usize = 1;
        for (bonds[i + 1 ..], i + 1..) |b2, j| {
            if (comp[i] == comp[j] and class[mol.neighbor(atom, b1)] == class[mol.neighbor(atom, b2)]) same += 1;
        }
        if (same >= 3) return .symmetric;
    }
    return result;
}

/// Removes stereo marks that do not describe real stereoisomerism. Valences
/// must be current and bond stereo already derived from directions. Atoms
/// left without a mark leave their stereo group.
pub fn cleanup(allocator: Allocator, mol: *Mol) Allocator.Error!void {
    return cleanupWith(allocator, mol, .{});
}

pub const CleanupOptions = struct {
    /// Keep a tetrahedral mark on a dummy atom with four distinguishable
    /// neighbours. Readers drop such marks (RDKit does too); the molecular
    /// hashes (`molhash`) turn atoms into dummies after the fact and keep
    /// the marks RDKit keeps there.
    dummy_centers: bool = false,
    /// Conjugation flags of the bonds to use instead of perceiving them
    /// from the molecule as it is: the hashes change bond orders and keep
    /// what RDKit keeps, the flags of the molecule they started from.
    conjugated: ?[]const bool = null,
};

/// `cleanup` with options.
pub fn cleanupWith(allocator: Allocator, mol: *Mol, options: CleanupOptions) Allocator.Error!void {
    const grouped = hasOrAndGroup(mol);
    try cleanupMarks(allocator, mol, options);
    if (mol.stereo_groups.items.len != 0) {
        try mol.pruneStereoGroups();
        // An OR or AND group turns the cage rule off (`leaveOutGrouped`).
        // When every such group named only atoms that lost their marks,
        // judge again without them, as the molecule written and read back
        // would be: a group that is dropped must not change the result.
        if (grouped and !hasOrAndGroup(mol)) {
            try cleanupMarks(allocator, mol, options);
            try mol.pruneStereoGroups();
        }
        try mol.completeAtropStereoGroups();
    }
}

fn hasOrAndGroup(mol: *const Mol) bool {
    for (mol.stereo_groups.items) |g| {
        if (g.kind != .absolute) return true;
    }
    return false;
}

fn cleanupMarks(allocator: Allocator, mol: *Mol, options: CleanupOptions) Allocator.Error!void {
    // Non-tetrahedral marks stay unless the coordination rules them out
    // (RDKit's `cleanupChirality`); see `nontetrahedral.zig`.
    nontetrahedral.dropInvalid(mol);
    var any = false;
    for (mol.atoms.items) |a| any = any or a.chiral_tag != .none;
    for (mol.bonds.items) |b| any = any or b.stereo != .none or b.atrop != .none;
    if (!any) return;

    const info = try mol.ringInfo();
    try removeImpossibleCentersOpt(allocator, mol, info, options);
    if (atrop.hasAny(mol)) try removeImpossibleAtropisomers(allocator, mol, info, options.conjugated);

    // Double bonds in small rings have only one possible geometry, and each
    // end needs one or two substituents.
    for (mol.bonds.items, 0..) |*b, i| {
        if (b.stereo == .none) continue;
        // A mark on a bond that turned out aromatic was read from one Kekule
        // form; the other form would carry it on different bonds.
        if (b.is_aromatic or b.order == .aromatic) {
            b.stereo = .none;
            continue;
        }
        const ring_size = info.minBondRingSize(@intCast(i));
        if (ring_size != 0 and ring_size < min_ring_size_for_bond_stereo) b.stereo = .none;
        if (b.stereo != .none and !referToCovalentNeighbors(mol, @intCast(i))) b.stereo = .none;
    }

    // Bridgeheads of small cages are examined together: only the cage and
    // its mirror image exist, not every combination of their marks.
    var locks: ?cage_locks.Locks = null;
    defer if (locks) |*l| l.deinit();
    if (hasMarkedBridgehead(mol, info)) {
        const conjugated = try allocator.alloc(bool, mol.numBonds());
        defer allocator.free(conjugated);
        if (options.conjugated) |given| @memcpy(conjugated, given) else findConjugatedBonds(mol, conjugated);
        locks = try cage_locks.find(allocator, mol, info, conjugated);
        locks.?.leaveOutGrouped(mol);
        if (locks.?.numComponents() == 0) {
            locks.?.deinit();
            locks = null;
        }
    }
    var cage_listed: []bool = &.{};
    defer allocator.free(cage_listed);
    if (locks) |l| cage_listed = try allocator.alloc(bool, l.numComponents());

    var uncertain: std.ArrayList(Mark) = .empty;
    defer uncertain.deinit(allocator);
    var certifier: ?canon.Certifier = null;
    defer if (certifier) |*c| c.deinit();
    // Fragments whose remaining marks have been examined and all kept.
    var settled: []bool = &.{};
    defer allocator.free(settled);

    // Removing one mark can make other atoms equivalent, so repeat until
    // nothing changes.
    while (true) {
        const class = try canon.rankAtoms(allocator, mol, info, .{ .break_ties = false, .aromatic_charges = true });
        defer allocator.free(class);
        var changed = false;
        uncertain.clearRetainingCapacity();
        @memset(cage_listed, false);

        // Dummy atoms with three neighbours are judged by the ties of their
        // neighbours without the marks, as RDKit's ring-stereo rule does.
        var plain: ?[]u32 = null;
        defer if (plain) |c| allocator.free(c);
        for (mol.atoms.items, 0..) |*a, i| {
            if (a.chiral_tag == .none) continue;
            if (options.dummy_centers and a.atomic_num == 0 and mol.degree(@intCast(i)) == 3) {
                if (plain == null) plain = try canon.rankAtoms(allocator, mol, info, .{ .break_ties = false, .stereo = false, .aromatic_charges = true });
                switch (try classifyTies(allocator, mol, info, plain.?, @intCast(i), null)) {
                    // Three distinct neighbours and nothing else: no centre.
                    .none, .symmetric => {
                        a.chiral_tag = .none;
                        changed = true;
                    },
                    .ring => try uncertain.append(allocator, .{ .atom = @intCast(i) }),
                }
                continue;
            }
            const axis = if (mol.degree(@intCast(i)) == 2) allene.find(mol, @intCast(i)) else null;
            const ties = if (axis) |x| classifyAxisTies(info, mol, class, x) else try classifyTies(allocator, mol, info, class, @intCast(i), null);
            if (ties == .symmetric) {
                a.chiral_tag = .none;
                changed = true;
                continue;
            }
            // A locked bridgehead goes with its cage, whatever its ties: an
            // achiral cage says nothing through any of its marks.
            if (locks) |*l| {
                const c = l.component[i];
                if (c != cage_locks.none and l.markedValue(mol, c) == .value) {
                    if (!cage_listed[c]) {
                        cage_listed[c] = true;
                        try uncertain.append(allocator, .{ .cage = l.members[c] });
                    }
                    continue;
                }
            }
            if (ties == .ring) try uncertain.append(allocator, .{ .atom = @intCast(i) });
        }
        for (mol.bonds.items, 0..) |*b, i| {
            if (b.atrop != .none and atropEndsTie(mol, class, @intCast(i))) {
                b.atrop = .none;
                changed = true;
            }
            if (b.stereo == .none) continue;
            const bi: BondIdx = @intCast(i);
            const ta = try classifyTies(allocator, mol, info, class, b.begin, bi);
            const tb = try classifyTies(allocator, mol, info, class, b.end, bi);
            if (ta == .symmetric or tb == .symmetric) {
                b.stereo = .none;
                changed = true;
            } else if (ta == .ring or tb == .ring) {
                try uncertain.append(allocator, .{ .bond = bi });
            }
        }
        if (changed) continue;
        if (uncertain.items.len == 0) break;

        // Marks in different fragments have nothing to do with each other,
        // so each fragment is examined on its own, and only once unless
        // one of its marks goes.
        if (certifier == null) {
            certifier = try canon.Certifier.init(allocator, mol, info);
            settled = try allocator.alloc(bool, certifier.?.numFragments());
            @memset(settled, false);
        }
        const cert = &certifier.?;
        const FragmentOrder = struct {
            mol: *const Mol,
            cert: *const canon.Certifier,
            fn lessThan(c: @This(), x: Mark, y: Mark) bool {
                return c.cert.fragmentOf(x.anchor(c.mol)) < c.cert.fragmentOf(y.anchor(c.mol));
            }
        };
        std.mem.sort(Mark, uncertain.items, FragmentOrder{ .mol = mol, .cert = cert }, FragmentOrder.lessThan);
        var dropped = false;
        var lo: usize = 0;
        while (lo < uncertain.items.len) {
            const f = cert.fragmentOf(uncertain.items[lo].anchor(mol));
            var hi = lo + 1;
            while (hi < uncertain.items.len and cert.fragmentOf(uncertain.items[hi].anchor(mol)) == f) hi += 1;
            if (!settled[f]) {
                if (try dropMeaninglessMarks(allocator, mol, cert, f, uncertain.items[lo..hi], if (locks) |*l| l else null)) {
                    dropped = true;
                } else {
                    settled[f] = true;
                }
            }
            lo = hi;
        }
        if (!dropped) break;
    }
}

/// Examines the marks of fragment `f` that sit on atoms with equivalent
/// ring neighbours, and removes those that turn out to say nothing. Returns
/// whether any was removed.
fn dropMeaninglessMarks(allocator: Allocator, mol: *Mol, certifier: *canon.Certifier, f: usize, marks: []Mark, locks: ?*const cage_locks.Locks) Allocator.Error!bool {
    // A cage is examined with every bridgehead marked the way the marks
    // given imply: inverting the cage inverts them all, the ones not
    // written too. The marks added go again afterwards.
    var filled: std.ArrayList(AtomIdx) = .empty;
    defer {
        for (filled.items) |a| mol.atoms.items[a].chiral_tag = .none;
        filled.deinit(allocator);
    }
    if (locks) |l| for (marks) |mark| switch (mark) {
        .cage => |members| {
            const value = switch (l.markedValue(mol, l.component[members[0]])) {
                .value => |v| v,
                else => continue,
            };
            for (members) |a| {
                if (mol.atoms.items[a].chiral_tag != .none) continue;
                try filled.append(allocator, a);
                mol.atoms.items[a].chiral_tag = l.tagFor(a, value);
            }
        },
        else => {},
    };
    const size = certifier.certificateSize(f);
    const reference = try allocator.alloc(u8, size);
    defer allocator.free(reference);
    const flipped = try allocator.alloc(u8, size);
    defer allocator.free(flipped);
    const rankings = try certifier.certificate(f, reference);
    // Each mark costs about as much again. Past the limit the marks are
    // kept: the safe side.
    if (marks.len * rankings * certifier.fragmentSize(f) > max_flip_work) return false;

    // A mark is a candidate for removal if inverting it alone gives the
    // same molecule.
    var n_candidates: usize = 0;
    for (marks) |mark| {
        mark.flip(mol);
        const result = certifier.certificate(f, flipped);
        mark.flip(mol);
        _ = try result;
        if (std.mem.eql(u8, reference, flipped)) {
            marks[n_candidates] = mark;
            n_candidates += 1;
        }
    }
    const candidates = marks[0..n_candidates];
    if (candidates.len == 0) return false;
    // With this many interdependent candidates the joint test below is
    // too expensive; keeping the marks is the safe side.
    if (candidates.len > max_joint_candidates) return false;

    // That is not enough to remove it. In r-1,c-3,t-5-cyclohexanetriol
    // inverting either of the two cis centres gives the same molecule,
    // yet removing both marks would leave the all-cis isomer
    // indistinguishable. A mark goes only if inverting it never matters,
    // whatever the other candidates are set to.
    const n_masks = @as(usize, 1) << @intCast(candidates.len);
    const certs = try allocator.alloc(u8, n_masks * size);
    defer allocator.free(certs);
    for (0..n_masks) |mask| {
        for (candidates, 0..) |mark, bit| {
            if ((mask >> @intCast(bit)) & 1 == 1) mark.flip(mol);
        }
        const result = certifier.certificate(f, certs[mask * size ..][0..size]);
        for (candidates, 0..) |mark, bit| {
            if ((mask >> @intCast(bit)) & 1 == 1) mark.flip(mol);
        }
        _ = try result;
    }
    var dropped = false;
    for (candidates, 0..) |mark, bit| {
        const flag = @as(usize, 1) << @intCast(bit);
        var matters = false;
        for (0..n_masks) |mask| {
            if (mask & flag != 0) continue;
            if (!std.mem.eql(u8, certs[mask * size ..][0..size], certs[(mask | flag) * size ..][0..size])) {
                matters = true;
                break;
            }
        }
        if (matters) continue;
        mark.clear(mol);
        dropped = true;
    }
    return dropped;
}

/// Beyond this many candidate marks in one fragment they are all kept
/// without the joint test (which needs two to this power canonicalizations).
const max_joint_candidates = 8;

/// Upper bound on marks times rankings times atoms of a fragment for the
/// test of its marks one by one.
const max_flip_work = 1 << 22;

/// Whether some marked atom has three or more ring bonds.
fn hasMarkedBridgehead(mol: *const Mol, info: *const RingInfo) bool {
    for (mol.atoms.items, 0..) |a, i| {
        if (a.chiral_tag == .none) continue;
        var n: usize = 0;
        for (mol.bondsOf(@intCast(i))) |bi| n += @intFromBool(info.isBondInRing(bi));
        if (n >= 3) return true;
    }
    return false;
}

/// A stereo mark on an atom or a double bond, or the marks of the locked
/// bridgeheads of a cage (`cage_locks.zig`), which only invert together.
const Mark = union(enum) {
    atom: AtomIdx,
    bond: BondIdx,
    /// The members of a component of locked bridgeheads; the ones without
    /// a mark are skipped.
    cage: []const AtomIdx,

    fn flip(self: Mark, mol: *Mol) void {
        switch (self) {
            .atom => |a| {
                const atom = &mol.atoms.items[a];
                atom.chiral_tag = atom.chiral_tag.flipped();
            },
            .bond => |b| {
                const bond = &mol.bonds.items[b];
                bond.stereo = if (bond.stereo == .cis) .trans else .cis;
            },
            .cage => |members| for (members) |a| {
                const atom = &mol.atoms.items[a];
                atom.chiral_tag = atom.chiral_tag.flipped();
            },
        }
    }

    /// An atom of the fragment the mark is in.
    fn anchor(self: Mark, mol: *const Mol) AtomIdx {
        return switch (self) {
            .atom => |a| a,
            .bond => |b| mol.bonds.items[b].begin,
            .cage => |members| members[0],
        };
    }

    fn clear(self: Mark, mol: *Mol) void {
        switch (self) {
            .atom => |a| mol.atoms.items[a].chiral_tag = .none,
            .bond => |b| mol.bonds.items[b].stereo = .none,
            .cage => |members| for (members) |a| {
                mol.atoms.items[a].chiral_tag = .none;
            },
        }
    }
};

/// Counts atoms without a chirality mark that would be stereocentres if they
/// had one: the coordination allows a tetrahedral centre and all neighbours
/// are in different symmetry classes. Expects a molecule that went through
/// `cleanup`.
///
/// Unmarked ring stereo (the two substituted atoms of
/// 1,4-dimethylcyclohexane) is not counted: whether such an atom is a
/// centre depends on its partners having a configuration too.
pub fn countUnspecifiedCenters(allocator: Allocator, mol: *Mol) Allocator.Error!u32 {
    const flags = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(flags);
    try unspecifiedCenters(allocator, mol, flags);
    var n: u32 = 0;
    for (flags) |f| n += @intFromBool(f);
    return n;
}

/// Sets `flags[i]` for the atoms `countUnspecifiedCenters` counts.
/// `flags` must have one entry per atom.
pub fn unspecifiedCenters(allocator: Allocator, mol: *Mol, flags: []bool) Allocator.Error!void {
    std.debug.assert(flags.len == mol.numAtoms());
    @memset(flags, false);
    const info = try mol.ringInfo();
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    findConjugatedBonds(mol, conjugated);

    var class: ?[]u32 = null;
    defer if (class) |c| allocator.free(c);
    for (mol.atoms.items, 0..) |a, i| {
        const atom: AtomIdx = @intCast(i);
        // Two hydrogens are two equal neighbours.
        if (a.chiral_tag != .none or a.totalHs() > 1) continue;
        if (!isSp3(mol, conjugated, atom) or !isPotentialCenter(mol, info, conjugated, atom)) continue;
        // Ranking is the expensive part; most molecules get here rarely.
        if (class == null) class = try canon.rankAtoms(allocator, mol, info, .{ .break_ties = false, .aromatic_charges = true });
        if (try classifyTies(allocator, mol, info, class.?, atom, null) == .none) flags[i] = true;
    }
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

test "bond stereo from directions" {
    const cases = [_]struct { smi: []const u8, stereo: mol_mod.BondStereo }{
        .{ .smi = "F/C=C/F", .stereo = .trans },
        .{ .smi = "F\\C=C\\F", .stereo = .trans },
        .{ .smi = "F/C=C\\F", .stereo = .cis },
        .{ .smi = "F\\C=C/F", .stereo = .cis },
        .{ .smi = "C(\\F)=C/F", .stereo = .trans },
        .{ .smi = "C(/F)=C/F", .stereo = .cis },
        .{ .smi = "FC=CF", .stereo = .none },
        .{ .smi = "F/C=CF", .stereo = .none },
    };
    for (cases) |c| {
        var m = try parseRaw(testing.allocator, c.smi, null);
        defer m.deinit();
        assignBondStereoFromDirections(&m);
        var found: mol_mod.BondStereo = .none;
        for (m.bonds.items) |b| {
            if (b.order == .double) found = b.stereo;
            try testing.expectEqual(BondDir.none, b.dir);
        }
        try testing.expectEqual(c.stereo, found);
    }
}

test "no cis/trans mark that refers to a neighbour across a double bond" {
    // The aromatic bond before the marked double bond becomes the other
    // double bond of an allene: nothing is left for the mark to refer to.
    // It used to stay, written as one `/` that the reader then dropped.
    try expectCanonical("C1CCCCCc/c=c/C1", "C1CCCCCC=C=CC1");
    const out = try canonicalFor("C1CCCCCc/c=c/C1");
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOfAny(u8, out, "/\\") == null);
    // An end with another double bond and a single bond to refer to keeps it.
    try expectCanonical("C/C=S(=O)/C", "C/C=[SH](/C)=O");
    const kept = try canonicalFor("C/C=S(=O)/C");
    defer testing.allocator.free(kept);
    try testing.expect(std.mem.indexOfScalar(u8, kept, '/') != null);
}

test "ring closure directions" {
    // The ring bond carries the direction at either end.
    var a = try parseRaw(testing.allocator, "F/C=C/1CCCCCCCCC1", null);
    defer a.deinit();
    assignBondStereoFromDirections(&a);
    var b = try parseRaw(testing.allocator, "F/C=C1/CCCCCCCCC1", null);
    defer b.deinit();
    assignBondStereoFromDirections(&b);
    try testing.expect(a.bonds.items[1].stereo != .none);
    try testing.expect(b.bonds.items[1].stereo != .none);
}

test "unspecified centres" {
    const parseSmiles = @import("root.zig").parseSmiles;
    const cases = [_]struct { smi: []const u8, n: u32 }{
        .{ .smi = "CC(F)Cl", .n = 1 },
        .{ .smi = "C[C@H](F)Cl", .n = 0 },
        .{ .smi = "CC(C)(F)Cl", .n = 0 },
        .{ .smi = "CCC", .n = 0 },
        .{ .smi = "CC(F)C(O)C(F)C", .n = 2 },
        // The middle carbon becomes a centre once its two arms differ.
        .{ .smi = "C[C@H](F)C(O)[C@H](F)C", .n = 1 },
        .{ .smi = "CS(=O)CC", .n = 1 },
        .{ .smi = "CN(CC)C(C)C", .n = 0 },
        .{ .smi = "CC1CCC(C)CC1", .n = 0 },
    };
    for (cases) |c| {
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        testing.expectEqual(c.n, try countUnspecifiedCenters(testing.allocator, &m)) catch |err| {
            std.debug.print("smiles: {s}\n", .{c.smi});
            return err;
        };
    }
}

fn canonicalFor(smiles: []const u8) ![]u8 {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return root.writeSmiles(testing.allocator, &m, .{});
}

/// `smiles` and three shuffles of it give the canonical SMILES of `want`.
fn expectCanonical(smiles: []const u8, want: []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    const root = @import("root.zig");
    const expected = try canonicalFor(want);
    defer testing.allocator.free(expected);
    const got = try canonicalFor(smiles);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(expected, got);
    for (1..4) |seed| {
        var m = try root.parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        const shuffled = try root.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
        defer testing.allocator.free(shuffled);
        const again = try canonicalFor(shuffled);
        defer testing.allocator.free(again);
        try testing.expectEqualStrings(expected, again);
    }
}

test "cage bridgeheads go with their cage" {
    // Marks as read from 3D coordinates. These cages are achiral, and their
    // bridgehead marks go, as they would from the SMILES without them.
    try expectCanonical("O=C(NCCn1ccnn1)C12[C@H]3[C@@H]4C5[C@@H]([C@@H]41)[C@@H]2[C@H]53", "O=C(NCCn1ccnn1)C12C3C4C5C3C2C5C41");
    try expectCanonical("NC12C[C@H]3C[C@H](C[C@H](C3)C1)C2", "NC12CC3CC(CC(C3)C1)C2");
    try expectCanonical("NC1CCC2(CC1)[C@H]1C[C@@H]3C[C@H](C1)C[C@H]2C3", "NC1CCC2(CC1)C1CC3CC(C1)CC2C3");
    // A tropane whose 3-position is not given: the bridgeheads alone say
    // nothing.
    try expectCanonical("CN1[C@@H]2CCC[C@H]1CC(C2)Nc3ccccc3Br", "CN1C2CCCC1CC(C2)Nc3ccccc3Br");
    // Given, the 3-position needs the bridgeheads (endo or exo).
    try expectCanonical("O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2", "O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2");
    // One bridgehead stands for the whole cage: without the 2-position it
    // says nothing either.
    try expectCanonical("OC1[C@H]2CC3CC1CC(F)(C3)C2", "OC1C2CC3CC1CC(F)(C3)C2");
    // Hexaazaisowurtzitane: C3 and C9 (and C5 and C11) are bridgeheads of
    // a bicycle with two rings of eight atoms, sums of the rings of the ring
    // set; it joins the two halves of the cage.
    try expectCanonical(
        "CC(=O)N1[C@H]2[C@@H]3N(C(C)=O)[C@@H]4[C@H](N2C(C)=O)N(C(C)=O)[C@H]([C@H]1N3C(C)=O)N4C(C)=O",
        "CC(=O)N1C2C3N(C(C)=O)C1C1N(C(C)=O)C(C(N1C(C)=O)N3C(C)=O)N2C(C)=O",
    );
    // Marks no cage can have are left as they are.
    try expectCanonical("O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@@](F)(C3)C2", "O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@@](F)(C3)C2");

    // A chiral cage (2,6-disubstituted adamantane) keeps its marks, and its
    // mirror image is another molecule.
    const a = try canonicalFor("C[C@@]1(F)[C@H]2C[C@H]3C[C@@H]1C[C@@H](C2)[C@H]3O");
    defer testing.allocator.free(a);
    const b = try canonicalFor("C[C@]1(F)[C@@H]2C[C@@H]3C[C@H]1C[C@H](C2)[C@@H]3O");
    defer testing.allocator.free(b);
    try testing.expect(!std.mem.eql(u8, a, b));
    try testing.expect(std.mem.indexOfScalar(u8, a, '@') != null);
    try expectCanonical("C[C@@]1(F)[C@H]2C[C@H]3C[C@@H]1C[C@@H](C2)[C@H]3O", a);

    // 1,7-Dioxaspiro[5.5]undecane (olean) is chiral: the spiro centre joins
    // two identical rings, but each has its oxygen on one side of it.
    const r = try canonicalFor("C1CC[C@]2(CCCCO2)OC1");
    defer testing.allocator.free(r);
    const s = try canonicalFor("C1CC[C@@]2(CCCCO2)OC1");
    defer testing.allocator.free(s);
    try testing.expect(!std.mem.eql(u8, r, s));
    try testing.expect(std.mem.indexOfScalar(u8, r, '@') != null);
}

test "cage bridgeheads with OR and AND groups" {
    // With an OR or AND group the cages are judged mark by mark: the
    // canonical CXSMILES may write either setting of a group, and the result
    // must not depend on which.
    const root = @import("root.zig");
    const inputs = [_][]const u8{
        "C[C@]12[C@]3(C)[C@@]4(C)CC(C(=O)NNc5c(Cl)cccc5)(C(C[C@@]14C)C2)C3 |o1:4|",
        "O1[C@@H]2[C@H](C(=O)O)[C@H](C(O)=O)[C@H]1CC2 |a:10,o1:1,&1:2,&2:6|",
        "C(CCCN1C(=O)[C@H]2[C@@]3(Cl)C(Cl)=C(Cl)[C@@](Cl)([C@H]2C1=O)C3(Cl)Cl)CC(=O)O |a:8,o1:16|",
    };
    for (inputs) |text| {
        errdefer std.debug.print("smiles: {s}\n", .{text});
        var m = try root.parseSmiles(testing.allocator, text, .{ .smiles_dialect = .rdkit });
        defer m.deinit();
        const first = try root.writeSmiles(testing.allocator, &m, .{ .cx = true });
        defer testing.allocator.free(first);
        for (0..4) |seed| {
            var again = try root.parseSmiles(testing.allocator, first, .{});
            defer again.deinit();
            const shuffled = try root.writeSmiles(testing.allocator, &again, .{ .cx = true, .shuffle_seed = if (seed == 0) null else seed });
            defer testing.allocator.free(shuffled);
            var back = try root.parseSmiles(testing.allocator, shuffled, .{});
            defer back.deinit();
            const out = try root.writeSmiles(testing.allocator, &back, .{ .cx = true });
            defer testing.allocator.free(out);
            try testing.expectEqualStrings(first, out);
        }
    }

    // A group whose atoms lose their marks (or never had any) is dropped,
    // and leaves the cage rule as it would be without it.
    const dropped = [_][2][]const u8{
        .{ "CN1[C@@H]4CC[C@H]1CC(N)C4.C[C@H](C)C |&1:11|", "CC(C)C.CN1C2CCC1CC(N)C2" },
        .{ "CN1[C@@H]4CC[C@H]1CC(N)C4 |&1:0|", "CN1C2CCC1CC(N)C2" },
        .{ "CN1[C@@H]4CC[C@H]1CC(N)C4 |o1:0|", "CN1C2CCC1CC(N)C2" },
    };
    for (dropped) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case[0]});
        var m = try root.parseSmiles(testing.allocator, case[0], .{});
        defer m.deinit();
        const out = try root.writeSmiles(testing.allocator, &m, .{ .cx = true });
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(case[1], out);
    }
}
