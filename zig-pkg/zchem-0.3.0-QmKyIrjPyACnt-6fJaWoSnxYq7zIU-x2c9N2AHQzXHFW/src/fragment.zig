//! Cutting a molecule at chosen bonds (RDKit `Chem.FragmentOnBonds`,
//! `MolFragmenter::fragmentOnBonds`).
//!
//! Each cut bond is removed. By default each of its two atoms gets a dummy
//! atom (`*`) in its place, bonded to the other atom by a bond of the same
//! order: the dummy stands where the partner was, so tetrahedral centres
//! and double-bond geometry on either side keep their configuration. The
//! dummies carry an isotope label: by default the index of the atom they
//! replace, as RDKit labels them, or the labels the caller gives (BRICS
//! uses its environment numbers).
//!
//! Without dummies the bond simply goes. Its atoms get the hydrogen RDKit
//! gives them (an explicit one where the hydrogen count is fixed, such as on
//! aromatic nitrogen), and a centre keeps its configuration with the new
//! hydrogen where the partner was. (RDKit 2026.09.2 gives the mirror image:
//! `CC[C@](F)(Cl)Br` cut between the carbons is `F[C@H](Cl)Br` there and
//! `F[C@@H](Cl)Br`, the same as `[H][C@](F)(Cl)Br`, here.)
//!
//! The result is one molecule with as many connected pieces as the cuts
//! make; `standardize.fragments` splits it. It is not sanitized: valences
//! are updated without the strict check, and cutting a ring bond of an
//! aromatic ring leaves aromatic flags that may not survive sanitization.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
const stereo = @import("stereo.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;

pub const Error = error{
    /// A bond index occurs twice, or is out of range.
    InvalidBond,
} || Allocator.Error;

pub const Options = struct {
    /// Put a dummy atom on each side of every cut.
    add_dummies: bool = true,
    /// Isotope labels of the dummies, one pair per cut bond: `[0]` for the
    /// dummy that replaces the bond's `begin` atom (and is bonded to `end`),
    /// `[1]` for the one that replaces `end`. Null: the index of the atom
    /// replaced.
    dummy_labels: ?[]const [2]u16 = null,
    /// Order of the bonds to the dummies, one per cut bond. Null: the order
    /// of the cut bond.
    bond_orders: ?[]const BondOrder = null,
};

/// A copy of `mol` cut at `bonds`; see the module documentation. Atoms keep
/// their indices; dummies are added after them, two per cut, in the order of
/// `bonds`. The caller owns the result.
pub fn fragmentOnBonds(allocator: Allocator, mol: *const Mol, bonds: []const BondIdx, options: Options) Error!Mol {
    if (options.dummy_labels) |l| std.debug.assert(l.len >= bonds.len);
    if (options.bond_orders) |o| std.debug.assert(o.len >= bonds.len);
    for (bonds, 0..) |bi, i| {
        if (bi >= mol.numBonds()) return error.InvalidBond;
        if (std.mem.indexOfScalar(BondIdx, bonds[0..i], bi) != null) return error.InvalidBond;
    }

    var out = try mol.clone(allocator);
    errdefer out.deinit();
    if (bonds.len == 0) return out;

    if (!options.add_dummies) {
        try removeBonds(allocator, &out, bonds);
        allene.carryMarks(mol, &out, null, &.{});
        atrop.carryMarks(mol, &out, null, &.{});
        nontetrahedral.carryMarks(mol, &out, null, &.{});
        valence.update(&out, false, null) catch {};
        return out;
    }

    // `addAtom` drops coordinates; they are put back with the dummies'.
    const old_coords = out.coords;
    const coords_3d = out.coords_3d;
    out.coords = null;
    defer if (old_coords) |c| allocator.free(c);
    var new_coords: std.ArrayList(mol_mod.Coord) = .empty;
    defer new_coords.deinit(allocator);
    var stand_ins: std.ArrayList(allene.Replacement) = .empty;
    defer stand_ins.deinit(allocator);
    if (old_coords) |c| try new_coords.appendSlice(allocator, c);

    for (bonds, 0..) |bi, i| {
        const cut = out.bonds.items[bi];
        const begin = cut.begin;
        const end = cut.end;
        const order = if (options.bond_orders) |o| o[i] else cut.order;
        const labels: [2]u16 = if (options.dummy_labels) |l| l[i] else .{ @intCast(begin), @intCast(end) };

        // `for_begin` replaces `begin` and is bonded to `end`; `for_end`
        // the other way round.
        const for_begin = try out.addAtom(.{ .atomic_num = 0, .isotope = labels[0] });
        const for_end = try out.addAtom(.{ .atomic_num = 0, .isotope = labels[1] });
        if (old_coords) |c| try new_coords.appendSlice(allocator, &.{ c[begin], c[end] });
        try stand_ins.appendSlice(allocator, &.{
            .{ .end = begin, .nbr = end, .atom = for_end },
            .{ .end = end, .nbr = begin, .atom = for_begin },
        });

        // The cut bond becomes begin-for_end and keeps its place in
        // `begin`'s list; a new bond for_begin-end takes its place in
        // `end`'s list. Neither atom sees its neighbour order change.
        try out.adjacency.items[for_end].append(allocator, bi);
        const nb = try out.addBond(for_begin, end, order);
        const end_list = &out.adjacency.items[end].items;
        std.debug.assert(end_list.*[end_list.len - 1] == nb);
        end_list.len -= 1;
        end_list.*[std.mem.indexOfScalar(BondIdx, end_list.*, bi).?] = nb;
        const b = &out.bonds.items[bi];
        b.end = for_end;
        b.order = order;
        b.is_aromatic = order == .aromatic;
        b.stereo = .none;
        b.dir = .none;
        out.invalidateRings();

        // Double bonds next to the cut that referred to the partner now
        // refer to the dummy in its place.
        for ([2]AtomIdx{ begin, end }) |atom| {
            for (out.bondsOf(atom)) |obi| {
                const ob = &out.bonds.items[obi];
                if (ob.stereo == .none) continue;
                for (&ob.stereo_atoms) |*s| {
                    if (atom == begin and s.* == end) s.* = for_end;
                    if (atom == end and s.* == begin) s.* = for_begin;
                }
            }
        }
    }
    if (old_coords != null) {
        try out.setCoords(new_coords.items, coords_3d);
    }
    // Code that rebuilds a molecule (`hydrogens.removeHs`) adds the bonds
    // in index order and so expects every atom's bonds in that order. The
    // new bonds sit where the cut ones were; sort them into place and let
    // the chirality tags follow.
    for (out.adjacency.items, out.atoms.items) |*list, *atom| {
        const items = list.items;
        var inversions: usize = 0;
        for (items, 0..) |x, i| {
            for (items[i + 1 ..]) |y| inversions += @intFromBool(x > y);
        }
        if (inversions == 0) continue;
        std.mem.sort(BondIdx, items, {}, std.sort.asc(BondIdx));
        if (inversions % 2 == 1) atom.chiral_tag = atom.chiral_tag.flipped();
    }
    // Allene and atropisomer marks refer to bond lists, which the sorting
    // (or a lost neighbour) changes; the dummy or hydrogen stands where the
    // partner was.
    allene.carryMarks(mol, &out, null, stand_ins.items);
    atrop.carryMarks(mol, &out, null, stand_ins.items);
    nontetrahedral.carryMarks(mol, &out, null, stand_ins.items);
    valence.update(&out, false, null) catch {};
    return out;
}

/// Sanitizes a fragment made by a reaction or a cut, as RDKit's
/// `SanitizeMol` does: stereo marks stay even where the fragment no longer
/// makes them meaningful. A later cut can make them meaningful again (two
/// arms of a centre that were the same until one of them is cut further),
/// and the configuration is the parent's. `canonicalSmiles` cleans them up
/// on a copy.
pub fn sanitizeKeepingStereo(allocator: Allocator, m: *Mol) sanitize_mod.SanitizeError!void {
    try hydrogens.removeHs(m);
    try sanitize_mod.sanitize(allocator, m, null);
}

/// Canonical SMILES of a fragment from `sanitizeKeepingStereo`: the marks
/// that say nothing are dropped first, on a copy.
pub fn canonicalSmiles(allocator: Allocator, m: *const Mol) Allocator.Error![]u8 {
    var copy = try cleanedCopy(allocator, m);
    defer copy.deinit();
    return smiles_writer.write(allocator, &copy, .{});
}

/// A copy of a fragment from `sanitizeKeepingStereo` with the marks that
/// say nothing dropped, as a reader leaves a molecule.
pub fn cleanedCopy(allocator: Allocator, m: *const Mol) Allocator.Error!Mol {
    var copy = try m.clone(allocator);
    errdefer copy.deinit();
    try stereo.cleanup(allocator, &copy);
    try hydrogens.removeHs(&copy);
    return copy;
}

/// Removes `bonds` from `m` in place. Atoms with a fixed hydrogen count gain
/// a hydrogen per lost bond, as RDKit's `fragmentOnBonds` gives them; a
/// centre gets its new hydrogen where the partner was.
fn removeBonds(allocator: Allocator, m: *Mol, bonds: []const BondIdx) Allocator.Error!void {
    const n_bonds = m.numBonds();
    const gone = try allocator.alloc(bool, n_bonds);
    defer allocator.free(gone);
    @memset(gone, false);
    for (bonds) |bi| gone[bi] = true;

    for (m.atoms.items, 0..) |*a, i| {
        const list = m.adjacency.items[i].items;
        var lost: u8 = 0;
        var swaps: usize = 0;
        // Moving each lost neighbour to the end of the list (where the
        // implicit hydrogen goes) passes the kept neighbours after it.
        var kept_after: usize = 0;
        var k = list.len;
        while (k > 0) {
            k -= 1;
            if (gone[list[k]]) {
                lost += 1;
                swaps += kept_after;
            } else kept_after += 1;
        }
        if (lost == 0) continue;
        // The lost neighbours line up behind the kept ones in their old
        // order, then come the old hydrogens; the new hydrogens are counted
        // before the old ones, which changes nothing when there is one.
        if (a.chiral_tag != .none and swaps % 2 == 1) a.chiral_tag = a.chiral_tag.flipped();
        if (a.no_implicit or (a.is_aromatic and a.atomic_num != 6)) a.explicit_hs += lost;
    }

    // Double bonds that referred across a removed bond take the other
    // substituent of that end (flipping the mark) or lose the mark.
    for (m.bonds.items, 0..) |*b, bi| {
        if (gone[bi] or b.stereo == .none) continue;
        for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
            const ref_bond = m.bondBetween(end, b.stereo_atoms[k]) orelse continue;
            if (!gone[ref_bond]) continue;
            var other: ?AtomIdx = null;
            for (m.bondsOf(end)) |obi| {
                if (obi == bi or obi == ref_bond or gone[obi]) continue;
                other = m.neighbor(end, obi);
            }
            if (other) |o| {
                b.stereo_atoms[k] = o;
                b.stereo = if (b.stereo == .cis) .trans else .cis;
            } else {
                b.stereo = .none;
                break;
            }
        }
    }

    const new_index = try allocator.alloc(BondIdx, n_bonds);
    defer allocator.free(new_index);
    var n: BondIdx = 0;
    for (0..n_bonds) |bi| {
        if (gone[bi]) continue;
        new_index[bi] = n;
        m.bonds.items[n] = m.bonds.items[bi];
        // The caller expresses atropisomer marks again (`atrop.carryMarks`).
        m.bonds.items[n].atrop = .none;
        n += 1;
    }
    m.bonds.items.len = n;
    for (m.adjacency.items) |*list| {
        var w: usize = 0;
        for (list.items) |bi| {
            if (gone[bi]) continue;
            list.items[w] = new_index[bi];
            w += 1;
        }
        list.items.len = w;
    }
    m.invalidateRings();
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn cutAndWrite(smiles: []const u8, atoms: []const [2]AtomIdx, options: Options) ![]u8 {
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var bonds: [8]BondIdx = undefined;
    for (atoms, 0..) |pair, i| bonds[i] = m.bondBetween(pair[0], pair[1]).?;
    var out = try fragmentOnBonds(testing.allocator, &m, bonds[0..atoms.len], options);
    defer out.deinit();
    try @import("reaction.zig").sanitizeProduct(testing.allocator, &out);
    return root.writeSmiles(testing.allocator, &out, .{});
}

fn expectCanonical(got: []const u8, want: []const u8) !void {
    var w = try root.parseSmiles(testing.allocator, want, .{});
    defer w.deinit();
    const text = try root.writeSmiles(testing.allocator, &w, .{});
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(text, got);
}

// Expected values: RDKit 2026.09.2, `Chem.FragmentOnBonds` followed by
// `SanitizeMol` and `MolToSmiles`.
test "fragment on bonds with dummies" {
    const a = try cutAndWrite("CCOCC", &.{.{ 1, 2 }}, .{});
    defer testing.allocator.free(a);
    try expectCanonical(a, "[1*]OCC.[2*]CC");

    const b = try cutAndWrite("CCOCC", &.{ .{ 1, 2 }, .{ 2, 3 } }, .{ .dummy_labels = &.{ .{ 3, 4 }, .{ 5, 6 } } });
    defer testing.allocator.free(b);
    try expectCanonical(b, "[4*]CC.[3*]O[6*].[5*]CC");

    // The configuration of a centre on either side is kept.
    const c = try cutAndWrite("C[C@H](N)C(=O)OC", &.{.{ 1, 3 }}, .{});
    defer testing.allocator.free(c);
    try expectCanonical(c, "[1*]C(=O)OC.[3*][C@H](C)N");

    // So is double-bond geometry, also when the dummy takes the place of
    // the reference atom.
    const d = try cutAndWrite("C/C=C/CO", &.{.{ 3, 4 }}, .{});
    defer testing.allocator.free(d);
    try expectCanonical(d, "[3*]O.[4*]C/C=C/C");
    const e = try cutAndWrite("C/C=C/CO", &.{.{ 0, 1 }}, .{});
    defer testing.allocator.free(e);
    try expectCanonical(e, "*/C=C/CO.[1*]C");
}

test "fragment on bonds without dummies" {
    const a = try cutAndWrite("c1ccccc1OC", &.{.{ 5, 6 }}, .{ .add_dummies = false });
    defer testing.allocator.free(a);
    try expectCanonical(a, "CO.c1ccccc1");
    // Aromatic nitrogen keeps its fixed hydrogen count, plus one.
    const b = try cutAndWrite("c1cccn1C", &.{.{ 4, 5 }}, .{ .add_dummies = false });
    defer testing.allocator.free(b);
    try expectCanonical(b, "C.c1cc[nH]c1");
    // A centre keeps its configuration with the hydrogen in the place of
    // the lost neighbour: [C@](F)(Cl)(Br)C loses C -> [C@H](F)(Cl)Br.
    const c = try cutAndWrite("[C@](F)(Cl)(Br)CC", &.{.{ 0, 4 }}, .{ .add_dummies = false });
    defer testing.allocator.free(c);
    try expectCanonical(c, "CC.F[C@H](Cl)Br");
    const d = try cutAndWrite("C[C@](F)(Cl)Br", &.{.{ 0, 1 }}, .{ .add_dummies = false });
    defer testing.allocator.free(d);
    try expectCanonical(d, "C.[C@H](F)(Cl)Br");
}

test "fragment on bonds rejects repeated bonds" {
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.InvalidBond, fragmentOnBonds(testing.allocator, &m, &.{ 0, 0 }, .{}));
    try testing.expectError(error.InvalidBond, fragmentOnBonds(testing.allocator, &m, &.{5}, .{}));
}

test "fragment on bonds does not depend on atom order" {
    // The centre is the end of the cut bond in one input and its begin in
    // the other; the explicit hydrogen makes sanitization rebuild the
    // molecule, which expects bonds in index order.
    var texts: [2][]u8 = undefined;
    for ([_][]const u8{ "c1([C@@]23N/C(=N\\[H])N(C)C(=O)[C@@H]2CN(C)C3)cccs1", "C1(=N/[H])/N[C@@]2(c3sccc3)CN(C)C[C@H]2C(=O)N1C" }, &texts) |s, *text| {
        var m = try root.parseSmiles(testing.allocator, s, .{});
        defer m.deinit();
        var cut: BondIdx = undefined;
        for (m.bonds.items, 0..) |b, i| {
            const x = m.atoms.items[b.begin];
            const y = m.atoms.items[b.end];
            if (x.is_aromatic != y.is_aromatic and x.atomic_num == 6 and y.atomic_num == 6) cut = @intCast(i);
        }
        var out = try fragmentOnBonds(testing.allocator, &m, &.{cut}, .{ .dummy_labels = &.{.{ 9, 9 }} });
        defer out.deinit();
        try @import("reaction.zig").sanitizeProduct(testing.allocator, &out);
        text.* = try root.writeSmiles(testing.allocator, &out, .{});
    }
    defer for (texts) |t| testing.allocator.free(t);
    try testing.expectEqualStrings(texts[0], texts[1]);
}

test "fragment on bonds keeps allene configurations" {
    // The dummy (or the hydrogen) takes the place of the partner, so the
    // configuration written in order of appearance stays the same. The
    // cut bond comes first in the terminal's bond list here, and is put
    // last when the lists are sorted.
    const a = try cutAndWrite("OCC(C)=[C@]=CC", &.{.{ 1, 2 }}, .{});
    defer testing.allocator.free(a);
    try expectCanonical(a, "OC[2*].[1*]C(C)=[C@]=CC");
    const b = try cutAndWrite("OCC(C)=[C@@]=CC", &.{.{ 1, 2 }}, .{});
    defer testing.allocator.free(b);
    try expectCanonical(b, "OC[2*].[1*]C(C)=[C@@]=CC");
    const c = try cutAndWrite("OCC(C)=[C@]=CC", &.{.{ 1, 2 }}, .{ .add_dummies = false });
    defer testing.allocator.free(c);
    try expectCanonical(c, "OC.[H]C(C)=[C@]=CC");
    const d = try cutAndWrite("CC(CO)=[C@]=CC", &.{.{ 1, 2 }}, .{ .add_dummies = false });
    defer testing.allocator.free(d);
    try expectCanonical(d, "OC.CC([H])=[C@]=CC");
    // Both substituents of a terminal cut: each dummy stands for its own.
    const e = try cutAndWrite("FC(Cl)=[C@]=CC", &.{ .{ 0, 1 }, .{ 1, 2 } }, .{});
    defer testing.allocator.free(e);
    try expectCanonical(e, "F[1*].Cl[1*].*C([2*])=[C@]=CC");
}

test "fragment on bonds keeps atropisomer configurations" {
    // Every bond but the axis cut in turn, with and without dummies: the
    // sorted bond lists and the lost partners re-express the mark, which
    // must still be the one the coordinates show.
    const a = testing.allocator;
    var m = try atrop.testEmbedded(a, "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|");
    defer m.deinit();
    try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&m));
    for (m.bonds.items, 0..) |b, i| {
        if (b.atrop != .none) continue;
        for ([_]bool{ true, false }) |dummies| {
            var out = try fragmentOnBonds(a, &m, &.{@intCast(i)}, .{ .add_dummies = dummies });
            defer out.deinit();
            try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&out));
        }
    }
    // The axis itself: gone.
    for (m.bonds.items, 0..) |b, i| {
        if (b.atrop == .none) continue;
        var out = try fragmentOnBonds(a, &m, &.{@intCast(i)}, .{});
        defer out.deinit();
        try testing.expectEqual(@as(usize, 0), try atrop.expectMarksFromCoords(&out));
    }
}
