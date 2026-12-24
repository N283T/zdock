//! Murcko scaffolds (RDKit `MurckoDecompose`, `MurckoScaffold.GetScaffoldForMol`
//! and `MakeScaffoldGeneric`).
//!
//! The Murcko scaffold of a molecule is its ring systems and the chains that
//! link them. Everything else is cut off, except atoms joined by a double
//! bond to a kept atom (`C=O` on a ring, `=CH2`), which RDKit keeps without
//! their own substituents. The neighbours of the atoms cut off are repaired
//! the way RDKit repairs them: aromatic heteroatoms and aromatic carbocations
//! get one explicit hydrogen, and other atoms that had hydrogens fixed by
//! brackets or a chirality mark lose both (so `[C@H]` next to a removed group
//! is a plain carbon).
//!
//! The generic scaffold turns every atom into carbon and every bond into a
//! single bond.
//!
//! Like RDKit, a molecule without rings has an empty scaffold.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");
const stereo = @import("stereo.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const hydrogens = @import("hydrogens.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Error = Allocator.Error || valence.ValenceError;

/// A copy of `mol` without the atoms flagged in `remove`. Bonds are added in
/// index order, which keeps each atom's bond order, which chirality tags
/// depend on. A double-bond mark that referred to a removed atom is dropped.
pub fn withoutAtoms(allocator: Allocator, mol: *const Mol, remove: []const bool) Allocator.Error!Mol {
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(AtomIdx, mol.numAtoms());
    defer allocator.free(map);
    for (mol.atoms.items, 0..) |a, i| {
        map[i] = if (remove[i]) mol_mod.removed_atom else try out.addAtom(a);
    }
    for (mol.bonds.items, 0..) |b, bi| {
        if (remove[b.begin] or remove[b.end]) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        var copy = b;
        copy.begin = map[b.begin];
        copy.end = map[b.end];
        copy.dir = .none;
        if (b.stereo != .none) {
            // A reference atom that goes is replaced by the other
            // substituent of its end, which flips the mark; with none left
            // there is no geometry to keep.
            var refs = b.stereo_atoms;
            ends: for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
                if (!remove[refs[k]]) continue;
                var other: ?AtomIdx = null;
                for (mol.bondsOf(end)) |obi| {
                    if (obi == bi) continue;
                    const cand = mol.neighbor(end, obi);
                    if (cand != refs[k] and !remove[cand]) other = cand;
                }
                if (other) |o| {
                    refs[k] = o;
                    copy.stereo = if (copy.stereo == .cis) .trans else .cis;
                } else {
                    copy.stereo = .none;
                    break :ends;
                }
            }
            if (copy.stereo != .none) copy.stereo_atoms = .{ map[refs[0]], map[refs[1]] };
        }
        out.bonds.items[nb] = copy;
    }
    // Allene marks refer to the terminals' substituents in bond-list
    // order; a removed one leaves its place to the hydrogen.
    allene.carryMarks(mol, &out, map, &.{});
    atrop.carryMarks(mol, &out, map, &.{});
    nontetrahedral.carryMarks(mol, &out, map, &.{});
    if (mol.coords) |coords| {
        const kept = try allocator.alloc(mol_mod.Coord, out.numAtoms());
        for (coords, 0..) |c, i| {
            if (!remove[i]) kept[map[i]] = c;
        }
        out.coords = kept;
        out.coords_3d = mol.coords_3d;
    }
    // Enhanced stereo groups keep the members that are left, as RDKit's
    // `removeAtom` leaves them; `stereo.cleanup` later drops the members
    // that are no longer centres.
    if (mol.stereo_groups.items.len > 0) {
        for (mol.stereo_groups.items) |g| try out.addStereoGroup(g.kind, g.id, g.atoms);
        try out.remapStereoGroups(map);
    }
    // Atom labels stay on the atoms that are left, as RDKit's `removeAtom`
    // leaves the other atoms' properties.
    if (mol.atom_labels.items.len > 0) {
        for (mol.atom_labels.items) |l| try out.setAtomLabel(l.atom, l.text);
        out.remapAtomLabels(map);
    }
    return out;
}

/// Atoms on a shortest path between two ring systems (the system's lowest
/// atom stands for it): the linkers. Ring atoms are marked by the caller.
fn markLinkers(allocator: Allocator, mol: *Mol, keep: []bool) Allocator.Error!void {
    const n = mol.numAtoms();
    const info = try mol.ringInfo();

    // Ring systems: atoms joined by ring bonds.
    const system = try allocator.alloc(u32, n);
    defer allocator.free(system);
    for (system, 0..) |*s, i| s.* = @intCast(i);
    const Find = struct {
        fn root(parent: []u32, x: u32) u32 {
            var r = x;
            while (parent[r] != r) r = parent[r];
            var c = x;
            while (parent[c] != r) {
                const next = parent[c];
                parent[c] = r;
                c = next;
            }
            return r;
        }
    };
    for (mol.bonds.items, 0..) |b, bi| {
        if (!info.isBondInRing(@intCast(bi))) continue;
        const a = Find.root(system, b.begin);
        const c = Find.root(system, b.end);
        if (a != c) system[@max(a, c)] = @min(a, c);
    }
    var representatives: std.ArrayList(AtomIdx) = .empty;
    defer representatives.deinit(allocator);
    for (0..n) |i| {
        if (info.isAtomInRing(@intCast(i)) and Find.root(system, @intCast(i)) == i) {
            try representatives.append(allocator, @intCast(i));
        }
    }
    if (representatives.items.len < 2) return;

    // Breadth-first search from each representative; the walk from every
    // earlier representative towards it marks the atoms in between.
    const parent = try allocator.alloc(AtomIdx, n);
    defer allocator.free(parent);
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    for (representatives.items[1..], 1..) |target, k| {
        @memset(seen, false);
        queue.clearRetainingCapacity();
        seen[target] = true;
        parent[target] = target;
        try queue.append(allocator, target);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const u = queue.items[head];
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (seen[v]) continue;
                seen[v] = true;
                parent[v] = u;
                try queue.append(allocator, v);
            }
        }
        for (representatives.items[0..k]) |start| {
            if (!seen[start]) continue;
            var at = start;
            while (at != target) {
                keep[at] = true;
                at = parent[at];
            }
        }
    }
}

/// The Murcko scaffold of a sanitized molecule, as a new molecule owned by
/// `allocator`; empty when `mol` has no ring. Valences are updated without
/// the strict check, as RDKit's `UpdatePropertyCache`.
pub fn murckoScaffold(allocator: Allocator, mol: *Mol) Error!Mol {
    const n = mol.numAtoms();
    const info = try mol.ringInfo();
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    for (keep, 0..) |*k, i| k.* = info.isAtomInRing(@intCast(i));
    try markLinkers(allocator, mol, keep);

    var work = try mol.clone(allocator);
    defer work.deinit();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    @memset(remove, false);

    for (0..n) |i| {
        if (keep[i]) continue;
        var remove_it = true;
        for (mol.bondsOf(@intCast(i))) |bi| {
            const nbr_idx = mol.neighbor(@intCast(i), bi);
            if (!keep[nbr_idx]) continue;
            if (mol.bonds.items[bi].order == .double) {
                remove_it = false;
                break;
            }
            const nbr = &work.atoms.items[nbr_idx];
            if (nbr.is_aromatic and nbr.atomic_num != 6) {
                nbr.explicit_hs = 1;
            } else if (nbr.is_aromatic and nbr.atomic_num == 6 and nbr.formal_charge == 1) {
                nbr.explicit_hs = 1;
            } else if (nbr.no_implicit or nbr.chiral_tag != .none) {
                nbr.no_implicit = false;
                nbr.explicit_hs = 0;
                nbr.chiral_tag = .none;
            }
        }
        remove[i] = remove_it;
    }

    var out = try withoutAtoms(allocator, &work, remove);
    errdefer out.deinit();
    try valence.update(&out, false, null);
    try stereo.cleanup(allocator, &out);
    return out;
}

/// RDKit's `MakeScaffoldGeneric`: every atom becomes a neutral carbon
/// without isotope, aromaticity, chirality or fixed hydrogen count, every
/// bond a single bond (so no double-bond stereo remains), and hydrogen atoms
/// are folded into counts. Fails when a carbon ends up with more than four
/// bonds. Radical electrons are kept.
pub fn genericScaffold(allocator: Allocator, mol: *const Mol) Error!Mol {
    var out = try mol.clone(allocator);
    errdefer out.deinit();
    for (out.atoms.items) |*a| {
        if (a.atomic_num != 1) a.atomic_num = 6;
        a.is_aromatic = false;
        a.isotope = 0;
        a.formal_charge = 0;
        a.chiral_tag = .none;
        a.nontet = .none;
        a.no_implicit = false;
        a.explicit_hs = 0;
        a.atom_map = 0;
    }
    for (out.bonds.items) |*b| {
        b.order = .single;
        b.is_aromatic = false;
        b.stereo = .none;
        b.dir = .none;
    }
    out.invalidateRings();
    // Without chirality no enhanced stereo group has a member left.
    try out.pruneStereoGroups();
    try hydrogens.removeHs(&out);
    try valence.update(&out, true, null);
    return out;
}

test "scaffolds keep the atom labels of the atoms left" {
    var m = try root.parseSmiles(testing.allocator, "*1ccccc1CCO |$R1_p;;;;;;;;$|", .{});
    defer m.deinit();
    var s = try murckoScaffold(testing.allocator, &m);
    defer s.deinit();
    const cx = try @import("smiles_writer.zig").write(testing.allocator, &s, .{ .cx = true });
    defer testing.allocator.free(cx);
    try testing.expect(std.mem.indexOf(u8, cx, "$R1_p") != null);
    try testing.expectEqual(@as(usize, 1), s.atom_labels.items.len);
}

test "scaffolds keep the enhanced stereo groups of their centres" {
    // RDKit 2025.9.1: `c1ccc([C@H]2CCC[C@H]2c2ccccc2)cc1 |o1:4,&1:8|`, and
    // no groups in the generic scaffold.
    var m = try root.parseSmiles(testing.allocator, "O[C@H]1C[C@@H](c2ccccc2)[C@H](c2ccccc2)C1 |o1:1,3,&2:10|", .{});
    defer m.deinit();
    var s = try murckoScaffold(testing.allocator, &m);
    defer s.deinit();
    try testing.expectEqual(@as(usize, 2), s.stereo_groups.items.len);
    const smiles_writer = @import("smiles_writer.zig");
    const cx = try smiles_writer.write(testing.allocator, &s, .{ .cx = true });
    defer testing.allocator.free(cx);
    var back = try root.parseSmiles(testing.allocator, "c1ccc([C@H]2CCC[C@H]2c2ccccc2)cc1 |o1:4,&1:8|", .{});
    defer back.deinit();
    const want = try smiles_writer.write(testing.allocator, &back, .{ .cx = true });
    defer testing.allocator.free(want);
    try testing.expectEqualStrings(want, cx);
    var g = try genericScaffold(testing.allocator, &s);
    defer g.deinit();
    try testing.expectEqual(@as(usize, 0), g.stereo_groups.items.len);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectScaffold(smiles: []const u8, expected: []const u8, generic: bool) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var s = try murckoScaffold(testing.allocator, &m);
    defer s.deinit();
    if (generic) {
        const g = try genericScaffold(testing.allocator, &s);
        s.deinit();
        s = g;
    }
    const text = try root.writeSmiles(testing.allocator, &s, .{});
    defer testing.allocator.free(text);
    // RDKit's text, in zchem's canonical form.
    var want = try root.parseSmiles(testing.allocator, expected, .{});
    defer want.deinit();
    const want_text = try root.writeSmiles(testing.allocator, &want, .{});
    defer testing.allocator.free(want_text);
    try testing.expectEqualStrings(want_text, text);
}

// Expected values: RDKit's MurckoScaffold.GetScaffoldForMol and
// MakeScaffoldGeneric, written by MolToSmiles. (The C++ MurckoDecompose of
// release 2026.09.2 raises "bad any cast", so they come from 2025.09.1.)
test "murcko scaffold" {
    try expectScaffold("Cc1cc(Oc2nccc(CCC)c2)ccc1", "c1ccc(Oc2ccccn2)cc1", false);
    try expectScaffold("CCO", "", false);
    try expectScaffold("c1ccccc1", "c1ccccc1", false);
    try expectScaffold("CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", false);
    try expectScaffold("O=C1CCCCC1C", "O=C1CCCCC1", false);
    try expectScaffold("C=C1CCCCC1", "C=C1CCCCC1", false);
    try expectScaffold("CC=C1CCCCC1", "C=C1CCCCC1", false);
    try expectScaffold("Cn1cccc1", "c1cc[nH]c1", false);
    try expectScaffold("C[n+]1ccccc1", "c1cc[nH+]cc1", false);
    try expectScaffold("[O-][n+]1ccccc1", "c1cc[nH+]cc1", false);
    try expectScaffold("C1[NH2+]C1", "C1C[NH2+]1", false);
    try expectScaffold("O=C(c1ccccc1)c1ccccc1", "O=C(c1ccccc1)c1ccccc1", false);
    try expectScaffold("c1ccccc1C(C)(C)C(C)(C)c1ccccc1", "c1ccc(CCc2ccccc2)cc1", false);
    try expectScaffold("C/C=C/c1ccccc1", "c1ccccc1", false);
    try expectScaffold("C(/C=C/c1ccccc1)=C/c1ccccc1", "C(=C\\c1ccccc1)\\C=C\\c1ccccc1", false);
    // Chirality is lost next to a removed group, kept elsewhere.
    try expectScaffold("C[C@H]1CCCC[C@@H]1O", "C1CCCCC1", false);
    try expectScaffold("C[C@]12CCCC[C@@]1(C)CCCC2", "C1CCC2CCCCC2C1", false);
    try expectScaffold("C1[C@](Cl)(F)O1", "C1CO1", false);
    // An allene in a linker keeps its configuration, the hydrogen in the
    // place of the removed substituent.
    try expectScaffold("OCC(c1ccccc1)=[C@]=CC1CC1", "[H]C(c1ccccc1)=[C@]=CC1CC1", false);
    try expectScaffold("OCC(c1ccccc1)=[C@@]=CC1CC1", "[H]C(c1ccccc1)=[C@@]=CC1CC1", false);
    try expectScaffold("c1ccccc1C(CO)=[C@]=CC1CC1", "c1ccccc1C([H])=[C@]=CC1CC1", false);
}

test "generic scaffold" {
    try expectScaffold("Cc1cc(Oc2nccc(CCC)c2)ccc1", "C1CCC(CC2CCCCC2)CC1", true);
    try expectScaffold("c1[nH]ccc1", "C1CCCC1", true);
    try expectScaffold("C1[NH2+]C1", "C1CC1", true);
    try expectScaffold("O=C1CCCCC1C", "CC1CCCCC1", true);
    try expectScaffold("O=C(c1ccccc1)c1ccccc1", "CC(C1CCCCC1)C1CCCCC1", true);
}

test "murcko scaffold keeps atropisomer configurations" {
    // The hydroxymethyl and the ethyl go; the ortho carbons they leave
    // still differ from the ones with rings, so the axis stays, with the
    // configuration the coordinates show.
    const a = testing.allocator;
    for ([_][]const u8{ "OCc1cccc(C2CC2)c1-c1c(C3CCC3)cccc1CC |wU:10.11|", "OCc1cccc(C2CC2)c1-c1c(C3CCC3)cccc1CC |wD:10.11|" }) |smiles| {
        var m = try atrop.testEmbedded(a, smiles);
        defer m.deinit();
        try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&m));
        var s = try murckoScaffold(a, &m);
        defer s.deinit();
        try testing.expect(s.numAtoms() < m.numAtoms());
        try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&s));
    }
}
