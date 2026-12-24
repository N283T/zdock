//! Joining molecules at labelled dummy atoms (`Chem.molzip`,
//! `ChemTransforms/MolZip.cpp`).
//!
//! `zip` takes one or more molecules, which it treats as one combined
//! molecule (the atoms of the second after those of the first). Atoms that
//! carry a label come in pairs; each pair is replaced by a bond between the
//! atoms they are attached to: `[*:1]CC.[*:1]O` is `OCC`. How an atom is
//! labelled is `Params.label`:
//!
//! - `atom_map`: a dummy atom with an atom map number (the default);
//! - `isotope`: a dummy atom with an isotope;
//! - `fragment_on_bonds`: what `fragment.fragmentOnBonds` writes with its
//!   default labels. A dummy's isotope is the index (in the combined
//!   molecule) of the atom it stands for; the dummy of the other side of the
//!   cut is found from that;
//! - `atom_type`: any atom whose element symbol is in `atom_symbols`, the
//!   label being the position in the list;
//! - `atom_property`: the labels the caller gives, one per atom of the
//!   combined molecule (`no_label` for none).
//!
//! The new bond has the order of the bond to the first dummy of the pair, or
//! of the second when that one is single. A labelled atom attached to
//! another labelled atom is a linker: `[*:1][*:2].[*:1]C.[*:2]S` joins C and
//! S by a bond of the linker's order and drops all four dummies. A label
//! that occurs once stays in the result, with its dummy; three or more atoms
//! with one label are an error, and so is a join of two atoms that are
//! bonded already.
//!
//! The new neighbour takes the place of the dummy in its atom's bond list,
//! so tetrahedral configurations and the reference atoms of double bond
//! marks are kept as they were. Coordinates, enhanced stereo groups and
//! atom labels of the inputs are not carried over. The result is not
//! sanitized, as in RDKit.
//!
//! RDKit's `FragmentOnBonds` mode keeps one record per label, and a label
//! that several dummies share (cuts at one atom) overwrites a record; zchem
//! finds every cut bond from the dummies on its atoms and does not depend on
//! the order of the atoms (the linker bond need not come first either).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;

pub const no_label: u32 = std.math.maxInt(u32);

pub const Label = enum { atom_map, isotope, fragment_on_bonds, atom_type, atom_property };

pub const Params = struct {
    label: Label = .atom_map,
    /// For `atom_type`.
    atom_symbols: []const []const u8 = &.{},
    /// For `atom_property`: one label per atom of the combined molecule.
    properties: []const u32 = &.{},
    /// For `fragment_on_bonds`: a label counts only the atoms that are not
    /// dummies, as `fragmentOnBonds` numbers them (its dummies come after
    /// the atoms). For molecules read from text, where dummies sit among the
    /// atoms.
    real_atom_labels: bool = false,
};

pub const Error = error{
    /// An atom to join has no single neighbour, a label occurs three times
    /// or more, a `fragment_on_bonds` dummy has no partner, or the labels
    /// of a linker do not fit.
    InvalidLabels,
    /// The atoms to join are bonded already.
    DuplicateBond,
} || Allocator.Error;

const Pair = struct {
    /// The atoms to bond and the labelled atoms they replace.
    a: AtomIdx,
    da: AtomIdx,
    b: AtomIdx,
    db: AtomIdx,
    /// Order of a linker bond; null: from the dummies' bonds.
    order: ?BondOrder = null,
    /// The atoms of a linker bond, which go as well.
    linker: ?[2]AtomIdx = null,
};

/// Zips `mols`, taken as one molecule; see the module documentation. The
/// caller owns the result.
pub fn zip(allocator: Allocator, mols: []const *const Mol, params: Params) Error!Mol {
    var w = Mol.init(allocator);
    defer w.deinit();
    for (mols) |m| {
        const atom_off: AtomIdx = @intCast(w.atoms.items.len);
        const bond_off: BondIdx = @intCast(w.bonds.items.len);
        try w.atoms.appendSlice(allocator, m.atoms.items);
        for (m.bonds.items) |b| {
            var nb = b;
            nb.begin += atom_off;
            nb.end += atom_off;
            nb.stereo_atoms = .{ b.stereo_atoms[0] + atom_off, b.stereo_atoms[1] + atom_off };
            try w.bonds.append(allocator, nb);
        }
        for (m.adjacency.items) |list| {
            var copy: std.ArrayList(BondIdx) = .empty;
            errdefer copy.deinit(allocator);
            for (list.items) |bi| try copy.append(allocator, bi + bond_off);
            try w.adjacency.append(allocator, copy);
        }
    }
    const n_atoms = w.atoms.items.len;

    var pairs: std.ArrayList(Pair) = .empty;
    defer pairs.deinit(allocator);
    if (params.label == .fragment_on_bonds) {
        try findFragmentPairs(&w, allocator, params, &pairs);
    } else {
        try findLabelPairs(&w, allocator, params, &pairs);
    }

    const doomed = try allocator.alloc(bool, n_atoms);
    defer allocator.free(doomed);
    @memset(doomed, false);
    for (pairs.items) |p| {
        if (p.a == p.b) return error.InvalidLabels;
        if (w.bondBetween(p.a, p.b) != null) {
            // A bond that is mended from both of its cut atoms.
            if (params.label == .fragment_on_bonds) {
                doomed[p.da] = true;
                doomed[p.db] = true;
                continue;
            }
            return error.DuplicateBond;
        }
        applyPair(&w, p);
        doomed[p.da] = true;
        doomed[p.db] = true;
        if (p.linker) |l| {
            doomed[l[0]] = true;
            doomed[l[1]] = true;
        }
    }
    return compact(allocator, &w, doomed);
}

/// Bonds `p.a` and `p.b` in place of the bonds to their dummies: the bond
/// to `da` is redirected to `b`, and takes the place of the bond to `db` in
/// `b`'s list. The bond to `db` is left behind, its atom doomed.
fn applyPair(w: *Mol, p: Pair) void {
    const bi_a = w.bondBetween(p.a, p.da).?;
    const bi_b = w.bondBetween(p.b, p.db).?;
    const order_a = w.bonds.items[bi_a].order;
    const order_b = w.bonds.items[bi_b].order;
    const order = p.order orelse if (order_a != .single) order_a else if (order_b != .single) order_b else BondOrder.single;
    // Marks on double bonds that refer to a dummy refer to the new neighbour.
    redirectStereo(w, p.a, p.da, p.b);
    redirectStereo(w, p.b, p.db, p.a);
    const bond = &w.bonds.items[bi_a];
    bond.begin = p.a;
    bond.end = p.b;
    bond.order = order;
    bond.is_aromatic = order == .aromatic;
    bond.dir = .none;
    bond.stereo = .none;
    const list = w.adjacency.items[p.b].items;
    list[std.mem.indexOfScalar(BondIdx, list, bi_b).?] = bi_a;
}

fn redirectStereo(w: *Mol, atom: AtomIdx, from: AtomIdx, to: AtomIdx) void {
    for (w.adjacency.items[atom].items) |bi| {
        const bond = &w.bonds.items[bi];
        if (bond.stereo == .none) continue;
        for (&bond.stereo_atoms) |*s| {
            if (s.* == from) s.* = to;
        }
    }
}

/// The label of `atom`, or `no_label`.
fn labelOf(w: *const Mol, params: Params, atom: AtomIdx) u32 {
    const a = w.atoms.items[atom];
    switch (params.label) {
        .atom_map => return if (a.atomic_num == 0 and a.atom_map != 0) a.atom_map else no_label,
        .isotope => return if (a.atomic_num == 0 and a.isotope != 0) a.isotope else no_label,
        .atom_type => {
            const sym = a.symbol();
            for (params.atom_symbols, 0..) |s, i| {
                if (std.mem.eql(u8, s, sym)) return @intCast(i);
            }
            return no_label;
        },
        .atom_property => return if (atom < params.properties.len) params.properties[atom] else no_label,
        .fragment_on_bonds => unreachable,
    }
}

fn soleNeighbor(w: *const Mol, atom: AtomIdx) ?AtomIdx {
    if (w.degree(atom) != 1) return null;
    return w.neighbor(atom, w.bondsOf(atom)[0]);
}

fn findLabelPairs(w: *const Mol, allocator: Allocator, params: Params, pairs: *std.ArrayList(Pair)) Error!void {
    const n = w.atoms.items.len;
    const labels = try allocator.alloc(u32, n);
    defer allocator.free(labels);
    for (labels, 0..) |*l, i| l.* = labelOf(w, params, @intCast(i));
    const used = try allocator.alloc(bool, n);
    defer allocator.free(used);
    @memset(used, false);

    // Linkers first: a labelled atom attached to a labelled atom.
    for (0..n) |i| {
        if (labels[i] == no_label) continue;
        const x: AtomIdx = @intCast(i);
        const y = soleNeighbor(w, x) orelse continue;
        if (labels[y] == no_label or y < x or soleNeighbor(w, y) == null) continue;
        // x and y are the link bond; the lower label joins the first end.
        var lx = labels[x];
        var ly = labels[y];
        var ex = x;
        var ey = y;
        if (lx > ly) {
            std.mem.swap(u32, &lx, &ly);
            std.mem.swap(AtomIdx, &ex, &ey);
        }
        const p = otherWithLabel(labels, lx, x, y) orelse return error.InvalidLabels;
        const r = otherWithLabel(labels, ly, x, y) orelse return error.InvalidLabels;
        const q = soleNeighbor(w, p) orelse return error.InvalidLabels;
        const s = soleNeighbor(w, r) orelse return error.InvalidLabels;
        const link = w.bondBetween(x, y).?;
        try pairs.append(allocator, .{ .a = q, .da = p, .b = s, .db = r, .order = w.bonds.items[link].order, .linker = .{ x, y } });
        for ([_]AtomIdx{ x, y, p, r }) |u| used[u] = true;
    }

    // Plain pairs, in the order of their first atom.
    for (0..n) |i| {
        if (labels[i] == no_label or used[i]) continue;
        const x: AtomIdx = @intCast(i);
        var partner: ?AtomIdx = null;
        for (i + 1..n) |j| {
            if (labels[j] != labels[i] or used[j]) continue;
            if (partner != null) return error.InvalidLabels;
            partner = @intCast(j);
        }
        const y = partner orelse continue;
        used[x] = true;
        used[y] = true;
        const ax = soleNeighbor(w, x) orelse return error.InvalidLabels;
        const ay = soleNeighbor(w, y) orelse return error.InvalidLabels;
        try pairs.append(allocator, .{ .a = ax, .da = x, .b = ay, .db = y });
    }
}

/// The only atom with `label` other than `x` and `y` (the link bond).
fn otherWithLabel(labels: []const u32, label: u32, x: AtomIdx, y: AtomIdx) ?AtomIdx {
    var found: ?AtomIdx = null;
    for (labels, 0..) |l, i| {
        if (l != label or i == x or i == y) continue;
        if (found != null) return null;
        found = @intCast(i);
    }
    return found;
}

fn findFragmentPairs(w: *const Mol, allocator: Allocator, params: Params, pairs: *std.ArrayList(Pair)) Error!void {
    const n = w.atoms.items.len;
    // With `real_atom_labels`, labels count the atoms that are not dummies.
    var real: std.ArrayList(AtomIdx) = .empty;
    defer real.deinit(allocator);
    const real_pos = try allocator.alloc(u32, n);
    defer allocator.free(real_pos);
    for (w.atoms.items, 0..) |a, i| {
        real_pos[i] = @intCast(real.items.len);
        if (a.atomic_num != 0) try real.append(allocator, @intCast(i));
    }
    for (0..n) |i| {
        const d = w.atoms.items[i];
        if (d.atomic_num != 0) continue;
        const dummy: AtomIdx = @intCast(i);
        const attached = soleNeighbor(w, dummy) orelse return error.InvalidLabels;
        var partner_atom: AtomIdx = d.isotope;
        var attached_label: u32 = attached;
        if (params.real_atom_labels) {
            if (partner_atom >= real.items.len) return error.InvalidLabels;
            partner_atom = real.items[partner_atom];
            attached_label = real_pos[attached];
        }
        if (partner_atom >= n) return error.InvalidLabels;
        // The dummy on the partner that stands for `attached`.
        var other: ?AtomIdx = null;
        for (w.bondsOf(partner_atom)) |bi| {
            const nb = w.neighbor(partner_atom, bi);
            const nd = w.atoms.items[nb];
            if (nd.atomic_num == 0 and nd.isotope == attached_label) {
                other = nb;
                break;
            }
        }
        const other_dummy = other orelse return error.InvalidLabels;
        // Each bond is described from both sides; take it once.
        if (other_dummy < dummy) continue;
        try pairs.append(allocator, .{ .a = attached, .da = dummy, .b = partner_atom, .db = other_dummy });
    }
}

/// The molecule without the doomed atoms, atoms and bonds in their order and
/// each atom's bonds in the order they had (chirality marks refer to it),
/// then put in index order as the rest of zchem expects.
fn compact(allocator: Allocator, w: *Mol, doomed: []const bool) Error!Mol {
    const n = w.atoms.items.len;
    const new_atom = try allocator.alloc(AtomIdx, n);
    defer allocator.free(new_atom);
    var out = Mol.init(allocator);
    errdefer out.deinit();
    for (w.atoms.items, 0..) |atom, i| {
        if (doomed[i]) {
            new_atom[i] = mol_mod.removed_atom;
            continue;
        }
        new_atom[i] = @intCast(out.atoms.items.len);
        try out.atoms.append(allocator, atom);
        try out.adjacency.append(allocator, .empty);
    }
    const none = std.math.maxInt(BondIdx);
    const new_bond = try allocator.alloc(BondIdx, w.bonds.items.len);
    defer allocator.free(new_bond);
    for (w.bonds.items, 0..) |b, i| {
        if (doomed[b.begin] or doomed[b.end]) {
            new_bond[i] = none;
            continue;
        }
        new_bond[i] = @intCast(out.bonds.items.len);
        var nb = b;
        nb.begin = new_atom[b.begin];
        nb.end = new_atom[b.end];
        for (&nb.stereo_atoms) |*s| {
            s.* = if (s.* < n and new_atom[s.*] != mol_mod.removed_atom) new_atom[s.*] else 0;
        }
        try out.bonds.append(allocator, nb);
    }
    for (w.adjacency.items, 0..) |list, i| {
        if (doomed[i]) continue;
        const dst = &out.adjacency.items[new_atom[i]];
        for (list.items) |bi| {
            if (new_bond[bi] != none) try dst.append(allocator, new_bond[bi]);
        }
        const items = dst.items;
        var inversions: usize = 0;
        for (items, 0..) |x, k| {
            for (items[k + 1 ..]) |y| inversions += @intFromBool(x > y);
        }
        if (inversions == 0) continue;
        std.mem.sort(BondIdx, items, {}, std.sort.asc(BondIdx));
        if (inversions % 2 == 1) {
            const atom = &out.atoms.items[new_atom[i]];
            atom.chiral_tag = atom.chiral_tag.flipped();
        }
    }
    // `applyPair` put each partner in the place of its dummy, so the marks
    // of `w` hold; expressed again on the sorted lists.
    atrop.carryMarks(w, &out, new_atom, &.{});
    nontetrahedral.carryMarks(w, &out, new_atom, &.{});
    valence.update(&out, false, null) catch {};
    return out;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn zipText(parts: []const []const u8, params: Params) ![]u8 {
    const mols = try testing.allocator.alloc(Mol, parts.len);
    defer testing.allocator.free(mols);
    const ptrs = try testing.allocator.alloc(*const Mol, parts.len);
    defer testing.allocator.free(ptrs);
    var n: usize = 0;
    defer for (mols[0..n]) |*m| m.deinit();
    for (parts, mols, ptrs) |s, *m, *p| {
        m.* = try root.parseSmiles(testing.allocator, s, .{});
        n += 1;
        p.* = m;
    }
    var z = try zip(testing.allocator, ptrs, params);
    defer z.deinit();
    try @import("reaction.zig").sanitizeProduct(testing.allocator, &z);
    return root.writeSmiles(testing.allocator, &z, .{});
}

fn expectCanonical(want: []const u8, got: []const u8) !void {
    var m = try root.parseSmiles(testing.allocator, want, .{});
    defer m.deinit();
    const text = try root.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(text, got);
}

test "zip by atom map and isotope" {
    const a = try zipText(&.{ "[*:1]CC", "[*:1]O" }, .{});
    defer testing.allocator.free(a);
    try expectCanonical("OCC", a);

    const b = try zipText(&.{"[1*]CC.[1*]O"}, .{ .label = .isotope });
    defer testing.allocator.free(b);
    try expectCanonical("OCC", b);

    // A label that occurs once stays.
    const c = try zipText(&.{"[*:1]CC.[*:2]O.[*:2]N"}, .{});
    defer testing.allocator.free(c);
    try expectCanonical("NO.[*:1]CC", c);

    // The order of the dummy's bond.
    const d = try zipText(&.{ "[*:1]=CC", "[*:1]C" }, .{});
    defer testing.allocator.free(d);
    try expectCanonical("C=CC", d);
}

test "zip linker and errors" {
    const a = try zipText(&.{"[*:1][*:2].[*:1]C.[*:2]S"}, .{});
    defer testing.allocator.free(a);
    try expectCanonical("CS", a);
    try testing.expectError(error.InvalidLabels, zipText(&.{"[*:1]C.[*:1]O.[*:1]N"}, .{}));
    try testing.expectError(error.DuplicateBond, zipText(&.{"[*:1]CC[*:1]"}, .{}));
}

test "zip keeps stereo" {
    // The new neighbour takes the dummy's place.
    const a = try zipText(&.{ "[*:1][C@H](F)Cl", "[*:1]Br" }, .{});
    defer testing.allocator.free(a);
    try expectCanonical("Br[C@H](F)Cl", a);
    const b = try zipText(&.{ "F[C@H](Cl)[*:1]", "[*:1]Br" }, .{});
    defer testing.allocator.free(b);
    try expectCanonical("F[C@H](Cl)Br", b);
}
