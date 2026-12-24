//! Axial stereo of allenes and of longer cumulenes with an even number of
//! double bonds (`CC=[C@]=CC`, `CC=C=[C@@]=C=CC`).
//!
//! The mark sits on the central atom as a tetrahedral `ChiralTag`, read as
//! if the four substituents of the two terminal atoms were bonded to the
//! centre (OpenSMILES "extended tetrahedral"). The reference order is
//! structural: two positions per terminal, the terminal reached through the
//! centre's first bond first. A terminal fills its positions with its
//! substituents in bond-list order (the cumulene bond left out); one with a
//! single substituent has `implicit` in the second position, where its
//! hydrogen is. That is also where `hydrogens.addHs` puts a hydrogen, so
//! the tag stays valid when hydrogens are added; removing one that comes
//! first in the terminal's bond list flips it (`hydrogens.removeHs`).
//!
//! In SMILES the four substituents are taken in the order they appear in
//! the string, with an implicit hydrogen at the place of its terminal atom,
//! as CDK reads and writes them. RDKit has no allene stereo and drops the
//! mark; see "Allenes" in `docs/rdkit-differences.md`.

const std = @import("std");
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const ChiralTag = mol_mod.ChiralTag;
const Coord = mol_mod.Coord;

/// A reference position taken by a hydrogen count or by nothing.
pub const implicit: AtomIdx = std.math.maxInt(AtomIdx);

pub const Axis = struct {
    center: AtomIdx,
    /// Terminal atoms: `ends[0]` is reached through the centre's first bond.
    ends: [2]AtomIdx,
    /// Each terminal's double bond towards the centre.
    end_bonds: [2]BondIdx,
    /// Reference positions of the tag, two per terminal (see the module
    /// documentation).
    refs: [4]AtomIdx,
    /// Atoms between the centre and each terminal, the centre excluded.
    length: u32,
};

/// A cumulated carbon: two double bonds and nothing else.
fn isCumulated(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    if (a.atomic_num != 6 or a.is_aromatic or a.explicit_hs != 0) return false;
    const bonds = mol.bondsOf(atom);
    if (bonds.len != 2) return false;
    for (bonds) |bi| {
        const b = mol.bonds.items[bi];
        if (b.order != .double or b.is_aromatic) return false;
    }
    return true;
}

const Walk = struct { end: AtomIdx, bond: BondIdx, steps: u32 };

/// Follows the cumulene from `center` through `first` to its terminal.
fn walk(mol: *const Mol, center: AtomIdx, first: BondIdx) ?Walk {
    var prev = center;
    var bond = first;
    var cur = mol.neighbor(center, first);
    var steps: u32 = 1;
    while (isCumulated(mol, cur)) {
        if (cur == center or steps > mol.numAtoms()) return null;
        const bonds = mol.bondsOf(cur);
        const next_bond = if (bonds[0] == bond) bonds[1] else bonds[0];
        prev = cur;
        bond = next_bond;
        cur = mol.neighbor(prev, bond);
        steps += 1;
    }
    if (cur == center) return null;
    return .{ .end = cur, .bond = bond, .steps = steps };
}

/// The cumulene `center` is the middle atom of, judged from the graph alone
/// (bond orders and neighbours, no hydrogen counts): both of its bonds are
/// double, the chain is symmetric about it, and each terminal has one or
/// two single bonds besides its double bond. Null otherwise.
pub fn find(mol: *const Mol, center: AtomIdx) ?Axis {
    if (!isCumulated(mol, center)) return null;
    const bonds = mol.bondsOf(center);
    const w0 = walk(mol, center, bonds[0]) orelse return null;
    const w1 = walk(mol, center, bonds[1]) orelse return null;
    if (w0.steps != w1.steps or w0.end == w1.end) return null;
    var axis: Axis = .{
        .center = center,
        .ends = .{ w0.end, w1.end },
        .end_bonds = .{ w0.bond, w1.bond },
        .refs = @splat(implicit),
        .length = w0.steps,
    };
    for (0..2) |e| {
        const end = axis.ends[e];
        if (mol.atoms.items[end].is_aromatic) return null;
        var n: usize = 0;
        for (mol.bondsOf(end)) |bi| {
            if (bi == axis.end_bonds[e]) continue;
            const b = mol.bonds.items[bi];
            if (b.order != .single or n == 2) return null;
            axis.refs[2 * e + n] = b.other(end);
            n += 1;
        }
        if (n == 0) return null;
    }
    return axis;
}

/// Whether the hydrogen counts allow the axis to be stereogenic: each
/// terminal has exactly two substituents, hydrogens included, and the
/// cumulated atoms carry no charge or radical. Valences must be current.
pub fn isPossible(mol: *const Mol, axis: Axis) bool {
    for (0..2) |e| {
        const end = mol.atoms.items[axis.ends[e]];
        const n_real: usize = @as(usize, @intFromBool(axis.refs[2 * e + 1] != implicit)) + 1;
        if (n_real + end.totalHs() != 2) return false;
        if (end.radical_electrons != 0) return false;
    }
    const c = mol.atoms.items[axis.center];
    return c.formal_charge == 0 and c.radical_electrons == 0 and c.totalHs() == 0;
}

/// The axis whose terminal is `atom` and whose centre carries a mark.
pub fn markedAxisAt(mol: *const Mol, atom: AtomIdx) ?Axis {
    for (mol.bondsOf(atom)) |first| {
        if (mol.bonds.items[first].order != .double) continue;
        var prev = atom;
        var bond = first;
        var steps: u32 = 0;
        while (steps <= mol.numAtoms()) : (steps += 1) {
            const cur = mol.neighbor(prev, bond);
            if (!isCumulated(mol, cur)) break;
            if (mol.atoms.items[cur].chiral_tag != .none) {
                if (find(mol, cur)) |axis| {
                    if (axis.ends[0] == atom or axis.ends[1] == atom) return axis;
                }
            }
            const bonds = mol.bondsOf(cur);
            bond = if (bonds[0] == bond) bonds[1] else bonds[0];
            prev = cur;
        }
    }
    return null;
}

/// Parity of the reference order relative to `position` (smaller first):
/// whether the tag written for that order is the flipped stored tag.
/// `position` gives each atom's place; an `implicit` reference takes the
/// place of its terminal.
pub fn orderIsOdd(axis: Axis, position: anytype) bool {
    var pos: [4]u64 = undefined;
    for (axis.refs, 0..) |r, k| {
        const atom = if (r == implicit) axis.ends[k / 2] else r;
        pos[k] = position.of(atom);
    }
    var inversions: usize = 0;
    for (0..4) |i| {
        for (i + 1..4) |j| {
            if (pos[i] > pos[j]) inversions += 1;
        }
    }
    return inversions % 2 == 1;
}

/// The tag `tag` of the source axis `axis` expressed for the molecule
/// `dst`, where `p` is the image of the centre; null when it cannot be
/// carried (`p` is no centre of an axis, the terminals are not the
/// images of the source's, or a terminal's substituents do not match).
/// `map.of(atom)` gives the image of a source atom, or null when it has
/// none; it must map `implicit` to `implicit`. A map with a `ref(end,
/// atom)` method gives the image of the substituent `atom` of the source
/// terminal `end` with it instead (a dummy that stands in for a cut
/// neighbour).
///
/// With `pair_replaced`, a terminal that keeps one of its two source
/// references may have the other replaced: by a new atom (a dummy at a
/// cut), by a hydrogen (`implicit`), or the other way round. The
/// replacement takes the place of what it replaces, since a terminal has
/// no other place to put it. Without it, both references must map.
pub fn carriedTag(axis: Axis, tag: ChiralTag, dst: *const Mol, p: AtomIdx, map: anytype, pair_replaced: bool) ?ChiralTag {
    const px = find(dst, p) orelse return null;
    var out = tag;
    for (0..2) |e| {
        // The source terminal this terminal comes from; taking the
        // terminals in the other order is an even permutation.
        const f: usize = if (map.of(axis.ends[0]) == px.ends[e]) 0 else if (map.of(axis.ends[1]) == px.ends[e]) 1 else return null;
        // The product slot of each source reference.
        var slot: [2]?usize = .{ null, null };
        var taken = [2]bool{ false, false };
        for (0..2) |k| {
            const r = axis.refs[2 * f + k];
            const image = if (comptime @hasDecl(@TypeOf(map), "ref")) map.ref(axis.ends[f], r) else map.of(r);
            const m = image orelse continue;
            for (0..2) |j| {
                if (!taken[j] and px.refs[2 * e + j] == m) {
                    slot[k] = j;
                    taken[j] = true;
                    break;
                }
            }
        }
        if (slot[0] == null and slot[1] == null) return null;
        if (slot[0] == null or slot[1] == null) {
            if (!pair_replaced) return null;
            if (slot[0] == null) slot[0] = 1 - slot[1].? else slot[1] = 1 - slot[0].?;
        }
        if (slot[0].? != 0) out = out.flipped();
    }
    return out;
}

/// A new atom of a built molecule that stands in for the neighbour `nbr`
/// of `end` (indices of the source): a dummy at a cut bond.
pub const Replacement = struct { end: AtomIdx, nbr: AtomIdx, atom: AtomIdx };

/// Re-expresses the allene marks of `src` on `dst`, a molecule built from
/// it, whose terminals may hold their substituents in another order or
/// have lost or gained some (fragmentation, scaffolds, R-groups). `map`
/// gives the index in `dst` of each atom of `src` (`mol.removed_atom` for
/// one that is gone); null means the same indices. `replacements` name the
/// atoms that stand in for lost neighbours. Each image of a marked centre
/// gets the carried tag (`carriedTag` with replacements paired), or no
/// mark when it cannot be carried: a lost mark rather than a wrong one.
/// Whether the axis is still stereogenic is left to `stereo.cleanup`.
pub fn carryMarks(src: *const Mol, dst: *Mol, map: ?[]const AtomIdx, replacements: []const Replacement) void {
    const Map = struct {
        map: ?[]const AtomIdx,
        replacements: []const Replacement,
        n: usize,
        pub fn of(self: @This(), x: AtomIdx) ?AtomIdx {
            if (x == implicit) return implicit;
            const y = if (self.map) |m| m[x] else x;
            return if (y == mol_mod.removed_atom or y >= self.n) null else y;
        }
        pub fn ref(self: @This(), end: AtomIdx, x: AtomIdx) ?AtomIdx {
            for (self.replacements) |r| {
                if (r.end == end and r.nbr == x) return r.atom;
            }
            return self.of(x);
        }
    };
    const m: Map = .{ .map = map, .replacements = replacements, .n = dst.numAtoms() };
    for (src.atoms.items, 0..) |a, i| {
        const c: AtomIdx = @intCast(i);
        if (a.chiral_tag == .none or src.degree(c) != 2) continue;
        const axis = find(src, c) orelse continue;
        const p = m.of(c) orelse continue;
        dst.atoms.items[p].chiral_tag = carriedTag(axis, a.chiral_tag, dst, p, m, true) orelse .none;
    }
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

/// The tag the positions show, or null when they are degenerate. `pos`
/// gives the position of every atom (the terminals and the real
/// references). Each terminal contributes the direction from its second
/// reference to its first (from the terminal itself to the first when the
/// second is implicit); the sign of the triple product of the two
/// directions with the axis decides. This equals the sign of the chiral
/// volume of the four references treated as tetrahedral neighbours, the
/// way `coord_stereo.assignChiralTagsFrom3D` reads a centre.
pub fn tagFromPositions(axis: Axis, pos: []const Coord) ?ChiralTag {
    var d: [2]Coord = undefined;
    for (0..2) |e| {
        const first = pos[axis.refs[2 * e]];
        const second = if (axis.refs[2 * e + 1] == implicit) pos[axis.ends[e]] else pos[axis.refs[2 * e + 1]];
        d[e] = sub(first, second);
    }
    const along = sub(pos[axis.ends[1]], pos[axis.ends[0]]);
    const vol = dot(d[0], cross(along, d[1]));
    const scale = @sqrt(dot(d[0], d[0]) * dot(d[1], d[1]) * dot(along, along));
    if (scale == 0 or @abs(vol) < 1e-2 * scale) return null;
    return if (vol < 0) .ccw else .cw;
}

const testing = std.testing;

test "allene axes" {
    const parseRaw = @import("smiles_parser.zig").parseRaw;
    const cases = [_]struct { smi: []const u8, center: AtomIdx, ok: bool }{
        .{ .smi = "CC=C=CC", .center = 2, .ok = true },
        .{ .smi = "CC=C=C=C=CC", .center = 3, .ok = true },
        .{ .smi = "CC=C=C=CC", .center = 2, .ok = false },
        .{ .smi = "C=C=C", .center = 1, .ok = false },
        .{ .smi = "CC=C=O", .center = 2, .ok = false },
        .{ .smi = "CC=C=C(C)(C)C", .center = 2, .ok = false },
    };
    for (cases) |c| {
        var m = try parseRaw(testing.allocator, c.smi, null);
        defer m.deinit();
        try testing.expectEqual(c.ok, find(&m, c.center) != null);
    }
}

test "positions agree with a tetrahedral reading of the references" {
    // An ideal allene along z: the first terminal's substituents in the xz
    // plane, the second's in the yz plane.
    var m = try @import("smiles_parser.zig").parseRaw(testing.allocator, "FC(Cl)=C=C(Br)I", null);
    defer m.deinit();
    const axis = find(&m, 3).?;
    const pos = [_]Coord{
        .{ 1, 0, -2 },  .{ 0, 0, -1.3 }, .{ -1, 0, -2 }, .{ 0, 0, 0 },
        .{ 0, 0, 1.3 }, .{ 0, 1, 2 },    .{ 0, -1, 2 },
    };
    // Tetrahedral reading: looking from F, the rest counter-clockwise iff
    // the volume of the first three relative to the centre is positive.
    const v = [_]Coord{ pos[0], pos[2], pos[5] };
    const tetra: ChiralTag = if (dot(v[0], cross(v[1], v[2])) > 0) .ccw else .cw;
    try testing.expectEqual(@as(?ChiralTag, tetra), tagFromPositions(axis, &pos));
}

fn canonicalOf(smiles: []const u8) ![]u8 {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return root.writeSmiles(testing.allocator, &m, .{});
}

fn expectSameCanonical(a: []const u8, b: []const u8, same: bool) !void {
    const x = try canonicalOf(a);
    defer testing.allocator.free(x);
    const y = try canonicalOf(b);
    defer testing.allocator.free(y);
    testing.expectEqual(same, std.mem.eql(u8, x, y)) catch |err| {
        std.debug.print("{s} -> {s}, {s} -> {s}\n", .{ a, x, b, y });
        return err;
    };
}

test "allene marks are read in order of appearance and canonicalized" {
    // The same molecule written from either end, with hydrogens implicit,
    // in brackets or as atoms.
    try expectSameCanonical("CC=[C@]=CC", "CC=[C@@]=CC", false);
    try expectSameCanonical("C[CH]=[C@]=[CH]C", "CC=[C@]=CC", true);
    try expectSameCanonical("C(C)=[C@@]=CC", "CC=[C@]=CC", true);
    try expectSameCanonical("[H]C(C)=[C@@]=CC", "CC=[C@]=CC", true);
    try expectSameCanonical("C([H])(C)=[C@@]=CC", "CC=[C@]=CC", true);
    try expectSameCanonical("FC(Cl)=[C@]=C(Br)I", "IC(Br)=[C@]=C(Cl)F", true);
    try expectSameCanonical("FC(Cl)=[C@]=C(Br)I", "ClC(F)=[C@@]=C(Br)I", true);
    try expectSameCanonical("FC(Cl)=[C@]=C(Br)I", "ClC(F)=[C@]=C(Br)I", false);
    try expectSameCanonical("CC=C=[C@]=C=CC", "CC=C=[C@@]=C=CC", false);
    // Not stereogenic: two equal substituents on a terminal, a small ring,
    // a ring tie without a partner mark.
    try expectSameCanonical("CC=[C@]=C(C)C", "CC=C=C(C)C", true);
    try expectSameCanonical("C1CCC=[C@]=C1", "C1CCC=C=C1", true);
    try expectSameCanonical("CC=[C@]=C1CC(C)C1", "CC=C=C1CC(C)C1", true);
    // Axial together with a ring centre.
    try expectSameCanonical("CC=[C@]=C1C[C@H](C)C1", "CC=[C@@]=C1C[C@H](C)C1", false);
    try expectSameCanonical("CC=[C@]=C1C[C@H](C)C1", "CC=[C@@]=C1C[C@@H](C)C1", true);
}
