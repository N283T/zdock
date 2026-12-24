//! Core and side-chain replacement: RDKit's `ReplaceCore`, `ReplaceSidechains`,
//! `DeleteSubstructs` and `ReplaceSubstructs`
//! (`Code/GraphMol/ChemTransforms/ChemTransforms.cpp`).
//!
//! - `replaceCore` removes the atoms a core query matches and puts a dummy
//!   atom where each remaining atom was bonded to the core. The dummies carry
//!   isotope labels: 1, 2, ... in the order of the core atoms they replace
//!   (or the core atom index with `label_by_index`).
//! - `replaceSidechains` keeps the matched core and turns the first atom of
//!   every side chain into a dummy with an isotope label 1, 2, ...
//! - `deleteSubstructs` removes every match of a query (or, with
//!   `only_frags`, only the fragments that are entirely a match).
//! - `replaceSubstructs` puts a replacement molecule in place of each match:
//!   the bonds of the first matched atom to atoms outside the match go to
//!   the replacement's connection point.
//!
//! The results are not sanitized, as in RDKit: valences are recomputed
//! without the strict check, so an aromatic atom cut out of its ring stays
//! aromatic. Stereo marks that no longer describe stereoisomerism are
//! dropped (`stereo.cleanup`). Chirality is kept relative to each atom's
//! neighbours: a dummy takes the place of the atom it replaces in the bond
//! list.
//!
//! RDKit's `ReplaceCore` and `ReplaceSidechains` use the first match its
//! search finds, which depends on the atom order, and number dummies on one
//! core atom in atom order. Here every match is tried and the result with
//! the smallest canonical SMILES is kept, and dummies on one core atom are
//! numbered in canonical-rank order, so the result does not depend on the
//! input atom order. `replaceSubstructs` likewise takes, for each set of
//! matched atoms, the mapping whose first atom has the lowest canonical
//! rank. See "Core replacement" in `docs/rdkit-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const substructure = @import("substructure.zig");
const valence = @import("valence.zig");
const stereo = @import("stereo.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const canon = @import("canon.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const Query = query_mod.Query;
const removed_atom = mol_mod.removed_atom;

pub const Error = Allocator.Error;

/// RDKit's `minRingSizeForDoubleBondStereo`: a double bond in a smaller ring
/// cannot be trans.
const min_ring_size_for_double_bond_stereo = 8;

/// A bond to cut: `atom` stays and gets a new dummy atom in place of its
/// neighbour across `bond`.
pub const Cut = struct {
    bond: BondIdx,
    atom: AtomIdx,
    dummy: Atom = .{},
    /// Order of the bond to the dummy; null keeps the bond's.
    order: ?BondOrder = null,
};

/// A molecule made from part of another one.
pub const Edited = struct {
    mol: Mol,
    /// New index of each old atom, or `removed_atom`.
    map: []AtomIdx,
    /// New index of the dummy of each cut, in the order of the cuts.
    dummies: []AtomIdx,
    allocator: Allocator,

    pub fn deinit(self: *Edited) void {
        self.mol.deinit();
        self.allocator.free(self.map);
        self.allocator.free(self.dummies);
        self.* = undefined;
    }

    /// Hands over the molecule and frees the rest.
    pub fn takeMol(self: *Edited) Mol {
        const m = self.mol;
        self.allocator.free(self.map);
        self.allocator.free(self.dummies);
        self.* = undefined;
        return m;
    }
};

/// Copies the atoms flagged in `keep` and the bonds between them (except
/// those flagged in `drop_bond`), then adds a dummy atom for each cut. Every
/// kept atom keeps its bonds in their original order, a dummy standing where
/// the neighbour it replaces stood, so chirality tags stay valid. Cis/trans
/// marks whose reference atom is gone refer to the dummy that replaced it,
/// or are dropped, as RDKit's `removeAtom` drops them. Valences are updated
/// without the strict check.
pub fn extract(allocator: Allocator, mol: *const Mol, keep: []const bool, drop_bond: ?[]const bool, cuts: []const Cut) Error!Edited {
    const n = mol.numAtoms();
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(AtomIdx, n);
    errdefer allocator.free(map);
    const dummies = try allocator.alloc(AtomIdx, cuts.len);
    errdefer allocator.free(dummies);

    for (0..n) |i| {
        map[i] = if (keep[i]) try out.addAtom(mol.atoms.items[i]) else removed_atom;
    }
    for (cuts, dummies) |c, *d| d.* = try out.addAtom(c.dummy);

    const new_bond = try allocator.alloc(?BondIdx, mol.numBonds());
    defer allocator.free(new_bond);
    @memset(new_bond, null);
    for (mol.bonds.items, 0..) |b, bi| {
        if (!keep[b.begin] or !keep[b.end]) continue;
        if (drop_bond) |d| if (d[bi]) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        var copy = b;
        copy.begin = map[b.begin];
        copy.end = map[b.end];
        out.bonds.items[nb] = copy;
        new_bond[bi] = nb;
    }
    const cut_bond = try allocator.alloc(BondIdx, cuts.len);
    defer allocator.free(cut_bond);
    for (cuts, dummies, cut_bond) |c, d, *cb| {
        const b = mol.bonds.items[c.bond];
        const order = c.order orelse b.order;
        // The dummy takes the place of the other end, so a direction read
        // from begin to end keeps its meaning.
        const nb = if (c.atom == b.begin)
            try out.addBond(map[c.atom], d, order)
        else
            try out.addBond(d, map[c.atom], order);
        var copy = out.bonds.items[nb];
        copy.dir = b.dir;
        copy.is_aromatic = if (c.order == null) b.is_aromatic else order == .aromatic;
        out.bonds.items[nb] = copy;
        cb.* = nb;
    }

    // Bond lists in the original order.
    for (0..n) |i| {
        if (!keep[i]) continue;
        const list = &out.adjacency.items[map[i]];
        list.clearRetainingCapacity();
        for (mol.bondsOf(@intCast(i))) |bi| {
            // A bond that stays can be cut as well (its dummy follows it).
            if (new_bond[bi]) |nb| list.appendAssumeCapacity(nb);
            for (cuts, cut_bond) |c, cb| {
                if (c.bond == bi and c.atom == i) list.appendAssumeCapacity(cb);
            }
        }
    }

    // Cis/trans reference atoms.
    for (mol.bonds.items, 0..) |b, bi| {
        const nb = new_bond[bi] orelse continue;
        if (b.stereo == .none) continue;
        const copy = &out.bonds.items[nb];
        const refs = b.stereo_atoms;
        var mark = b.stereo;
        var new_refs: [2]AtomIdx = undefined;
        for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
            if (findReplacement(mol, keep, drop_bond, cuts, dummies, end, refs[k], map)) |r| {
                new_refs[k] = r;
                continue;
            }
            // RDKit's `removeAtom` drops a mark whose reference atom goes.
            mark = .none;
            break;
        }
        copy.stereo = mark;
        if (mark != .none) copy.stereo_atoms = new_refs;
    }
    // A cut double bond cannot keep its geometry.
    for (cut_bond) |cb| out.bonds.items[cb].stereo = .none;
    // Allene and atropisomer marks refer to substituents in bond-list
    // order; a lost one leaves its place to the dummy or the hydrogen.
    {
        const stand_ins = try allocator.alloc(allene.Replacement, cuts.len);
        defer allocator.free(stand_ins);
        for (cuts, dummies, stand_ins) |c, d, *r| r.* = .{ .end = c.atom, .nbr = mol.bonds.items[c.bond].other(c.atom), .atom = d };
        allene.carryMarks(mol, &out, map, stand_ins);
        atrop.carryMarks(mol, &out, map, stand_ins);
        nontetrahedral.carryMarks(mol, &out, map, stand_ins);
    }

    if (mol.coords) |coords| {
        const pos = try allocator.alloc(mol_mod.Coord, out.numAtoms());
        for (coords, 0..) |c, i| {
            if (keep[i]) pos[map[i]] = c;
        }
        for (cuts, dummies) |c, d| pos[d] = coords[mol.bonds.items[c.bond].other(c.atom)];
        out.coords = pos;
        out.coords_3d = mol.coords_3d;
    }
    if (mol.stereo_groups.items.len > 0) {
        for (mol.stereo_groups.items) |g| try out.addStereoGroup(g.kind, g.id, g.atoms);
        try out.remapStereoGroups(map);
    }
    if (mol.atom_labels.items.len > 0) {
        for (mol.atom_labels.items) |l| try out.setAtomLabel(l.atom, l.text);
        out.remapAtomLabels(map);
    }
    out.invalidateRings();
    valence.update(&out, false, null) catch {};

    // An atom whose hydrogen count is fixed (a bracket atom) and that lost a
    // bond is left with an unpaired electron, as in RDKit, where its count
    // of explicit hydrogens stays: recount its radicals.
    var any_lost = false;
    const saved = try allocator.alloc(u8, out.numAtoms());
    defer allocator.free(saved);
    for (out.atoms.items, saved) |a, *s| s.* = a.radical_electrons;
    const lost = try allocator.alloc(bool, out.numAtoms());
    defer allocator.free(lost);
    @memset(lost, false);
    for (0..n) |i| {
        if (!keep[i] or !mol.atoms.items[i].no_implicit) continue;
        if (out.degree(map[i]) < mol.degree(@intCast(i))) {
            lost[map[i]] = true;
            any_lost = true;
        }
    }
    if (any_lost) {
        valence.assignRadicals(&out);
        for (out.atoms.items, saved, lost) |*a, s, l| {
            if (!l) a.radical_electrons = s;
        }
    }
    return .{ .mol = out, .map = map, .dummies = dummies, .allocator = allocator };
}

/// New index of `nbr` as a neighbour of `end`: the atom itself when it and
/// the bond stay, the dummy of a cut of that bond at `end`, else null.
fn findReplacement(mol: *const Mol, keep: []const bool, drop_bond: ?[]const bool, cuts: []const Cut, dummies: []const AtomIdx, end: AtomIdx, nbr: AtomIdx, map: []const AtomIdx) ?AtomIdx {
    const bi = mol.bondBetween(end, nbr) orelse return null;
    const dropped = if (drop_bond) |d| d[bi] else false;
    if (keep[nbr] and !dropped) return map[nbr];
    for (cuts, dummies) |c, d| {
        if (c.bond == bi and c.atom == end) return d;
    }
    return null;
}

/// Drops stereo marks that no longer describe stereoisomerism.
pub fn finish(allocator: Allocator, m: *Mol) Error!void {
    m.invalidateRings();
    valence.update(m, false, null) catch {};
    try stereo.cleanup(allocator, m);
}

/// Whether query atom `i` is a dummy (`*`, `[#0]`, or a dummy atom of a
/// molecule used as a query).
pub fn isDummyQueryAtom(q: *const Query, i: AtomIdx) bool {
    return isDummyExpr(q, q.pattern.atoms[i].expr);
}

fn isDummyExpr(q: *const Query, e: query_mod.ExprIdx) bool {
    return switch (q.atom_exprs[e]) {
        .any => true,
        .element => |z| z == 0,
        .both => |c| isDummyExpr(q, c[0]) or isDummyExpr(q, c[1]),
        else => false,
    };
}

/// Canonical ranks with ties broken (equal atoms get arbitrary but
/// equivalent ranks).
pub fn canonicalRanks(allocator: Allocator, mol: *Mol) Error![]u32 {
    return canon.rankAtoms(allocator, mol, try mol.ringInfo(), .{});
}

// ---------------------------------------------------------------------------
// ReplaceCore

pub const ReplaceCoreOptions = struct {
    /// Remove the atoms matched by dummy atoms of the core too. Without it
    /// they stay, as side-chain atoms.
    replace_dummies: bool = true,
    /// Label each dummy with the index of the core atom it replaces instead
    /// of numbering them 1, 2, ... in that order.
    label_by_index: bool = false,
    /// Give no result unless every side chain is attached to a dummy atom
    /// of the core.
    require_dummy_match: bool = false,
    use_chirality: bool = false,
    /// Upper bound on the core matches tried.
    max_matches: usize = 1000,
};

/// RDKit's `ReplaceCore`: the side chains left when the core is removed,
/// each attachment point a dummy atom with an isotope label. Null when the
/// core does not match (or, with `require_dummy_match`, when a side chain
/// is attached to a core atom that is not a dummy). Of all core matches the
/// one giving the smallest canonical SMILES is used.
pub fn replaceCore(allocator: Allocator, mol: *Mol, core: *const Query, options: ReplaceCoreOptions) Error!?Mol {
    var matches = try substructure.allMatches(allocator, mol, core, .{
        .uniquify = false,
        .use_chirality = options.use_chirality,
        .max_matches = options.max_matches,
    });
    defer matches.deinit();
    const ranks = try canonicalRanks(allocator, mol);
    defer allocator.free(ranks);
    var best: ?Mol = null;
    errdefer if (best) |*b| b.deinit();
    var best_text: ?[]u8 = null;
    defer if (best_text) |t| allocator.free(t);
    for (0..matches.len()) |k| {
        var result = (try replaceCoreRanked(allocator, mol, core, matches.get(k), options, ranks)) orelse continue;
        const text = try smiles_writer.write(allocator, &result, .{});
        if (best_text == null or std.mem.order(u8, text, best_text.?) == .lt) {
            if (best) |*b| b.deinit();
            if (best_text) |t| allocator.free(t);
            best = result;
            best_text = text;
        } else {
            allocator.free(text);
            result.deinit();
        }
    }
    return best;
}

/// `replaceCore` for one given match (`match[i]` is the molecule atom of
/// core atom `i`), as RDKit's overload taking a match vector. Dummies on one
/// core atom are numbered in canonical-rank order of their side-chain atoms.
pub fn replaceCoreWithMatch(allocator: Allocator, mol: *Mol, core: *const Query, match: []const AtomIdx, options: ReplaceCoreOptions) Error!?Mol {
    const ranks = try canonicalRanks(allocator, mol);
    defer allocator.free(ranks);
    return replaceCoreRanked(allocator, mol, core, match, options, ranks);
}

fn replaceCoreRanked(allocator: Allocator, mol: *Mol, core: *const Query, match: []const AtomIdx, options: ReplaceCoreOptions, ranks: []const u32) Error!?Mol {
    const n = mol.numAtoms();
    // matching[t]: core atom whose match removes t; all[t]: core atom of t.
    const matching = try allocator.alloc(i32, n);
    defer allocator.free(matching);
    const all = try allocator.alloc(i32, n);
    defer allocator.free(all);
    @memset(matching, -1);
    @memset(all, -1);
    for (match, 0..) |t, ci| {
        if (options.replace_dummies or !isDummyQueryAtom(core, @intCast(ci))) matching[t] = @intCast(ci);
        all[t] = @intCast(ci);
    }

    // Side-chain atoms in the order of their core index (-1 for atoms
    // outside the core), then of canonical rank.
    const order = try allocator.alloc(AtomIdx, n);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        all: []const i32,
        ranks: []const u32,
        fn less(ctx: @This(), a: AtomIdx, b: AtomIdx) bool {
            if (ctx.all[a] != ctx.all[b]) return ctx.all[a] < ctx.all[b];
            return ctx.ranks[a] < ctx.ranks[b];
        }
    };
    std.mem.sort(AtomIdx, order, Ctx{ .all = all, .ranks = ranks }, Ctx.less);

    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    for (keep, 0..) |*k, i| k.* = matching[i] < 0;

    var cuts: std.ArrayList(Cut) = .empty;
    defer cuts.deinit(allocator);
    var mappings: std.ArrayList(i32) = .empty;
    defer mappings.deinit(allocator);
    for (order) |s| {
        if (matching[s] >= 0) continue;
        for (mol.bondsOf(s)) |bi| {
            const t = mol.neighbor(s, bi);
            if (matching[t] < 0) continue;
            if (options.require_dummy_match and !isDummyQueryAtom(core, @intCast(matching[t]))) return null;
            // The label belongs to the side-chain atom when a core dummy
            // matched it and is bonded to t's core atom, else to t.
            var mapping = all[s];
            const core_bond = all[s] >= 0 and all[t] >= 0 and
                queryBondBetween(core, @intCast(all[s]), @intCast(all[t]));
            if (!core_bond) mapping = all[t];
            try cuts.append(allocator, .{ .bond = bi, .atom = s, .dummy = .{ .atomic_num = 0 } });
            try mappings.append(allocator, if (mapping != -1) mapping else matching[t]);
        }
    }

    if (options.label_by_index) {
        for (cuts.items, mappings.items) |*c, m| c.dummy.isotope = @intCast(m);
    } else {
        const idx = try allocator.alloc(usize, cuts.items.len);
        defer allocator.free(idx);
        for (idx, 0..) |*x, i| x.* = i;
        std.sort.insertion(usize, idx, mappings.items, struct {
            fn less(m: []const i32, a: usize, b: usize) bool {
                return m[a] < m[b];
            }
        }.less);
        for (idx, 1..) |c, label| cuts.items[c].dummy.isotope = @intCast(label);
    }

    var edited = try extract(allocator, mol, keep, null, cuts.items);
    errdefer edited.deinit();
    try brokenRingStereo(allocator, mol, keep, cuts.items, &edited);
    var out = edited.takeMol();
    errdefer out.deinit();
    try finish(allocator, &out);
    return out;
}

fn queryBondBetween(q: *const Query, a: AtomIdx, b: AtomIdx) bool {
    for (q.pattern.bondsOf(a)) |bi| {
        if (q.pattern.bonds[bi].other(a) == b) return true;
    }
    return false;
}

/// RDKit's `setSubMolBrokenRingStereo`: a double bond of a small ring that
/// was cut open keeps its (cis) geometry, relative to the ring neighbours or
/// the dummies that replaced them.
fn brokenRingStereo(allocator: Allocator, mol: *Mol, keep: []const bool, cuts: []const Cut, edited: *Edited) Error!void {
    const info = try mol.ringInfo();
    var removed_ring_atom = false;
    for (keep, 0..) |k, i| {
        if (!k and info.isAtomInRing(@intCast(i))) removed_ring_atom = true;
    }
    if (!removed_ring_atom) return;
    _ = allocator;
    for (info.bond_rings) |ring| {
        var affected = false;
        for (ring) |bi| {
            const b = mol.bonds.items[bi];
            if (!keep[b.begin] or !keep[b.end]) affected = true;
        }
        if (!affected) continue;
        for (ring) |bi| {
            const b = mol.bonds.items[bi];
            if (b.order != .double or b.stereo != .none) continue;
            if (info.minBondRingSize(bi) >= min_ring_size_for_double_bond_stereo) continue;
            if (!keep[b.begin] or !keep[b.end]) continue;
            const r0 = ringNeighbor(mol, keep, cuts, edited, ring, bi, b.begin) orelse continue;
            const r1 = ringNeighbor(mol, keep, cuts, edited, ring, bi, b.end) orelse continue;
            const nb = edited.mol.bondBetween(edited.map[b.begin], edited.map[b.end]) orelse continue;
            const out_bond = &edited.mol.bonds.items[nb];
            out_bond.stereo = .cis;
            out_bond.stereo_atoms = if (out_bond.begin == edited.map[b.begin]) .{ r0, r1 } else .{ r1, r0 };
        }
    }
}

/// The neighbour of `atom` along `ring` in the edited molecule: the ring
/// atom itself if it stays, else the dummy that replaced it.
fn ringNeighbor(mol: *const Mol, keep: []const bool, cuts: []const Cut, edited: *const Edited, ring: []const BondIdx, double: BondIdx, atom: AtomIdx) ?AtomIdx {
    for (mol.bondsOf(atom)) |bi| {
        if (bi == double or std.mem.indexOfScalar(BondIdx, ring, bi) == null) continue;
        const nbr = mol.neighbor(atom, bi);
        if (keep[nbr]) return edited.map[nbr];
        for (cuts, edited.dummies) |c, d| {
            if (c.bond == bi and c.atom == atom) return d;
        }
    }
    return null;
}

// ---------------------------------------------------------------------------
// ReplaceSidechains

pub const ReplaceSidechainsOptions = struct {
    use_chirality: bool = false,
    max_matches: usize = 1000,
};

/// RDKit's `ReplaceSidechains`: the matched core with the first atom of each
/// side chain turned into a dummy atom (isotope 1, 2, ... in core atom
/// order), the rest of the side chains removed. As in RDKit the dummy keeps
/// the formal charge of the atom it replaces. Null when the core does not
/// match. Of all core matches the one giving the smallest canonical SMILES
/// is used.
pub fn replaceSidechains(allocator: Allocator, mol: *Mol, core: *const Query, options: ReplaceSidechainsOptions) Error!?Mol {
    var matches = try substructure.allMatches(allocator, mol, core, .{
        .uniquify = false,
        .use_chirality = options.use_chirality,
        .max_matches = options.max_matches,
    });
    defer matches.deinit();
    const ranks = try canonicalRanks(allocator, mol);
    defer allocator.free(ranks);
    var best: ?Mol = null;
    errdefer if (best) |*b| b.deinit();
    var best_text: ?[]u8 = null;
    defer if (best_text) |t| allocator.free(t);
    for (0..matches.len()) |k| {
        var result = try sidechainsForMatch(allocator, mol, core, matches.get(k), ranks);
        const text = try smiles_writer.write(allocator, &result, .{});
        if (best_text == null or std.mem.order(u8, text, best_text.?) == .lt) {
            if (best) |*b| b.deinit();
            if (best_text) |t| allocator.free(t);
            best = result;
            best_text = text;
        } else {
            allocator.free(text);
            result.deinit();
        }
    }
    return best;
}

fn sidechainsForMatch(allocator: Allocator, mol: *Mol, core: *const Query, match: []const AtomIdx, ranks: []const u32) Error!Mol {
    const n = mol.numAtoms();
    const matched = try allocator.alloc(bool, n);
    defer allocator.free(matched);
    @memset(matched, false);
    for (match) |t| matched[t] = true;
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    @memcpy(keep, matched);

    var work = try mol.clone(allocator);
    defer work.deinit();
    var dummies: std.ArrayList(AtomIdx) = .empty;
    defer dummies.deinit(allocator);
    var nbrs: std.ArrayList(AtomIdx) = .empty;
    defer nbrs.deinit(allocator);
    for (match, 0..) |t, ci| {
        if (mol.degree(t) <= core.pattern.degree(@intCast(ci))) continue;
        nbrs.clearRetainingCapacity();
        for (mol.bondsOf(t)) |bi| {
            const nbr = mol.neighbor(t, bi);
            if (!matched[nbr]) try nbrs.append(allocator, nbr);
        }
        std.mem.sort(AtomIdx, nbrs.items, ranks, struct {
            fn less(r: []const u32, a: AtomIdx, b: AtomIdx) bool {
                return r[a] < r[b];
            }
        }.less);
        for (nbrs.items) |nbr| {
            keep[nbr] = true;
            try dummies.append(allocator, nbr);
            const bi = mol.bondBetween(t, nbr).?;
            const b = &work.bonds.items[bi];
            b.is_aromatic = false;
            b.order = .single;
            const a = &work.atoms.items[nbr];
            a.atomic_num = 0;
            a.explicit_hs = 0;
            a.is_aromatic = false;
            a.isotope = @intCast(dummies.items.len);
            a.chiral_tag = .none;
            a.nontet = .none;
        }
    }
    // Bonds between two of the new dummies go.
    const drop = try allocator.alloc(bool, work.numBonds());
    defer allocator.free(drop);
    @memset(drop, false);
    for (dummies.items, 0..) |a, i| {
        for (dummies.items[i + 1 ..]) |b| {
            if (work.bondBetween(a, b)) |bi| drop[bi] = true;
        }
    }
    var edited = try extract(allocator, &work, keep, drop, &.{});
    var out = edited.takeMol();
    errdefer out.deinit();
    try finish(allocator, &out);
    return out;
}

// ---------------------------------------------------------------------------
// DeleteSubstructs

pub const DeleteOptions = struct {
    /// Delete only fragments that are, as a whole, one match.
    only_frags: bool = false,
    use_chirality: bool = false,
    max_matches: usize = 1000,
};

/// RDKit's `DeleteSubstructs`: a copy of the molecule without the atoms of
/// any match of `q`.
pub fn deleteSubstructs(allocator: Allocator, mol: *Mol, q: *const Query, options: DeleteOptions) Error!Mol {
    const n = mol.numAtoms();
    var matches = try substructure.allMatches(allocator, mol, q, .{
        .use_chirality = options.use_chirality,
        .max_matches = options.max_matches,
    });
    defer matches.deinit();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    @memset(remove, false);
    if (options.only_frags) {
        const comp = try components(allocator, mol);
        defer allocator.free(comp);
        const in_match = try allocator.alloc(bool, n);
        defer allocator.free(in_match);
        for (0..matches.len()) |k| {
            const m = matches.get(k);
            @memset(in_match, false);
            for (m) |t| in_match[t] = true;
            // The match must be exactly one whole fragment.
            const f = comp[m[0]];
            var whole = true;
            for (0..n) |i| {
                if ((comp[i] == f) != in_match[i]) whole = false;
            }
            if (whole) {
                for (m) |t| remove[t] = true;
            }
        }
    } else {
        for (0..matches.len()) |k| {
            for (matches.get(k)) |t| remove[t] = true;
        }
    }
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    for (keep, remove) |*k, r| k.* = !r;
    var edited = try extract(allocator, mol, keep, null, &.{});
    var out = edited.takeMol();
    errdefer out.deinit();
    try finish(allocator, &out);
    return out;
}

/// Connected component of each atom.
pub fn components(allocator: Allocator, mol: *const Mol) Error![]u32 {
    const n = mol.numAtoms();
    const comp = try allocator.alloc(u32, n);
    errdefer allocator.free(comp);
    @memset(comp, std.math.maxInt(u32));
    var stack: std.ArrayList(AtomIdx) = .empty;
    defer stack.deinit(allocator);
    var next: u32 = 0;
    for (0..n) |start| {
        if (comp[start] != std.math.maxInt(u32)) continue;
        comp[start] = next;
        try stack.append(allocator, @intCast(start));
        while (stack.pop()) |a| {
            for (mol.bondsOf(a)) |bi| {
                const b = mol.neighbor(a, bi);
                if (comp[b] != std.math.maxInt(u32)) continue;
                comp[b] = next;
                try stack.append(allocator, b);
            }
        }
        next += 1;
    }
    return comp;
}

// ---------------------------------------------------------------------------
// ReplaceSubstructs

pub const ReplaceSubstructsOptions = struct {
    /// Replace every match in one product instead of making one product per
    /// match.
    replace_all: bool = false,
    /// Atom of the replacement that takes over the bonds of the first
    /// matched atom.
    connection_point: AtomIdx = 0,
    use_chirality: bool = false,
    max_matches: usize = 1000,
};

/// RDKit's `ReplaceSubstructs`: one product per match (or one for all with
/// `replace_all`) in which the matched atoms are replaced by `replacement`,
/// its connection point bonded to every atom outside the match that the
/// first matched atom was bonded to (with the same bond orders). Without a
/// match the result is a copy of the molecule. The products are in the
/// order of their canonical SMILES. The caller owns the slice and the
/// molecules.
pub fn replaceSubstructs(allocator: Allocator, mol: *Mol, q: *const Query, replacement: *const Mol, options: ReplaceSubstructsOptions) Error![]Mol {
    std.debug.assert(options.connection_point < replacement.numAtoms());
    const n = mol.numAtoms();
    var raw = try substructure.allMatches(allocator, mol, q, .{
        .uniquify = false,
        .use_chirality = options.use_chirality,
        .max_matches = options.max_matches,
    });
    defer raw.deinit();
    const ranks = try canonicalRanks(allocator, mol);
    defer allocator.free(ranks);

    // One mapping per set of atoms: the one whose first atom ranks lowest
    // (the first found among those).
    var chosen: std.ArrayList(usize) = .empty;
    defer chosen.deinit(allocator);
    var seen: std.StringHashMapUnmanaged(usize) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        seen.deinit(allocator);
    }
    for (0..raw.len()) |k| {
        const m = raw.get(k);
        const key = try allocator.alloc(u8, n);
        @memset(key, 0);
        for (m) |t| key[t] = 1;
        const gop = try seen.getOrPut(allocator, key);
        if (gop.found_existing) {
            allocator.free(key);
            const prev = raw.get(chosen.items[gop.value_ptr.*]);
            if (ranks[m[0]] < ranks[prev[0]]) chosen.items[gop.value_ptr.*] = k;
        } else {
            gop.value_ptr.* = chosen.items.len;
            try chosen.append(allocator, k);
        }
    }

    var products: std.ArrayList(Mol) = .empty;
    errdefer {
        for (products.items) |*p| p.deinit();
        products.deinit(allocator);
    }
    if (chosen.items.len == 0) {
        var copy = try mol.clone(allocator);
        errdefer copy.deinit();
        try products.append(allocator, copy);
        return products.toOwnedSlice(allocator);
    }
    if (options.replace_all) {
        const p = try replaceMatches(allocator, mol, &raw, chosen.items, replacement, options.connection_point);
        try products.append(allocator, p);
    } else {
        for (chosen.items) |k| {
            const p = try replaceMatches(allocator, mol, &raw, &.{k}, replacement, options.connection_point);
            try products.append(allocator, p);
        }
        try sortBySmiles(allocator, products.items);
    }
    return products.toOwnedSlice(allocator);
}

fn replaceMatches(allocator: Allocator, mol: *Mol, raw: *const substructure.MatchList, which: []const usize, replacement: *const Mol, point: AtomIdx) Error!Mol {
    const n = mol.numAtoms();
    var work = try mol.clone(allocator);
    defer work.deinit();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    @memset(remove, false);
    for (which) |k| {
        const m = raw.get(k);
        const in_match = try allocator.alloc(bool, n);
        defer allocator.free(in_match);
        @memset(in_match, false);
        for (m) |t| in_match[t] = true;
        // Insert the replacement.
        const base = work.numAtoms();
        for (replacement.atoms.items) |a| _ = try work.addAtom(a);
        for (replacement.bonds.items) |b| {
            const nb = try work.addBond(base + b.begin, base + b.end, b.order);
            var copy = b;
            copy.begin += base;
            copy.end += base;
            if (copy.stereo != .none) copy.stereo_atoms = .{ copy.stereo_atoms[0] + base, copy.stereo_atoms[1] + base };
            work.bonds.items[nb] = copy;
            // The replacement's own atropisomer marks are not carried
            // (`atrop.carryMarks` below replaces every mark).
            work.bonds.items[nb].atrop = .none;
        }
        const first = m[0];
        for (mol.bondsOf(first)) |bi| {
            const nbr = mol.neighbor(first, bi);
            if (in_match[nbr]) continue;
            const nb = try work.addBond(base + point, nbr, mol.bonds.items[bi].order);
            // The new bond takes the place of the old one in the
            // neighbour's bond list, so its chirality keeps its meaning.
            // (RDKit appends it, which inverts some centres.)
            const list = work.adjacency.items[nbr].items;
            const at = std.mem.indexOfScalar(BondIdx, list, bi).?;
            std.mem.copyBackwards(BondIdx, list[at + 1 ..], list[at .. list.len - 1]);
            list[at] = nb;
        }
        for (m) |t| remove[t] = true;
    }
    const keep = try allocator.alloc(bool, work.numAtoms());
    defer allocator.free(keep);
    @memset(keep, true);
    for (0..n) |i| keep[i] = !remove[i];
    var edited = try extract(allocator, &work, keep, null, &.{});
    // The replacement's connection point takes the place of the first
    // matched atom at an allene terminal or an atropisomer end; `extract`
    // saw the atom with both bonds and could not carry the mark.
    allene.carryMarks(mol, &edited.mol, edited.map[0..n], &.{});
    atrop.carryMarks(mol, &edited.mol, edited.map[0..n], &.{});
    nontetrahedral.carryMarks(mol, &edited.mol, edited.map[0..n], &.{});
    var out = edited.takeMol();
    errdefer out.deinit();
    try finish(allocator, &out);
    return out;
}

/// Sorts molecules by their canonical SMILES.
pub fn sortBySmiles(allocator: Allocator, mols: []Mol) Error!void {
    const texts = try allocator.alloc([]u8, mols.len);
    defer {
        for (texts) |t| allocator.free(t);
        allocator.free(texts);
    }
    for (mols, texts) |*m, *t| t.* = try smiles_writer.write(allocator, m, .{});
    // Insertion sort keeps the pairing simple; product lists are short.
    var i: usize = 1;
    while (i < mols.len) : (i += 1) {
        var j = i;
        while (j > 0 and std.mem.order(u8, texts[j], texts[j - 1]) == .lt) : (j -= 1) {
            std.mem.swap([]u8, &texts[j], &texts[j - 1]);
            std.mem.swap(Mol, &mols[j], &mols[j - 1]);
        }
    }
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectSmiles(m: *Mol, want: []const u8) !void {
    const got = try smiles_writer.write(testing.allocator, m, .{});
    defer testing.allocator.free(got);
    var w = try root.parseSmiles(testing.allocator, want, .{ .sanitize = false });
    defer w.deinit();
    try finish(testing.allocator, &w);
    const want_text = try smiles_writer.write(testing.allocator, &w, .{});
    defer testing.allocator.free(want_text);
    try testing.expectEqualStrings(want_text, got);
}

// Expected values from RDKit 2026.09.2 (Chem.ReplaceCore and friends).
test "replace core" {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "CCc1ccc(Cl)cc1C(=O)O", .{});
    defer m.deinit();
    var core = try root.parseSmarts(a, "c1ccccc1", .{});
    defer core.deinit();
    var r = (try replaceCore(a, &m, &core, .{})).?;
    defer r.deinit();
    // RDKit: [1*]CC.[2*]Cl.[3*]C(=O)O for the first match; the labels
    // follow the core atom order of the match used.
    const text = try smiles_writer.write(a, &r, .{});
    defer a.free(text);
    var stripped = try r.clone(a);
    defer stripped.deinit();
    for (stripped.atoms.items) |*at| at.isotope = 0;
    try expectSmiles(&stripped, "*CC.*Cl.*C(=O)O");

    var by_index = (try replaceCore(a, &m, &core, .{ .label_by_index = true })).?;
    defer by_index.deinit();
    var labels: [3]u16 = undefined;
    var k: usize = 0;
    for (by_index.atoms.items) |at| {
        if (at.atomic_num == 0) {
            labels[k] = at.isotope;
            k += 1;
        }
    }
    try testing.expectEqual(@as(usize, 3), k);

    var none = try root.parseSmarts(a, "c1ccncc1", .{});
    defer none.deinit();
    try testing.expect((try replaceCore(a, &m, &none, .{})) == null);
}

test "replace core keeps chirality next to the core" {
    const a = testing.allocator;
    // RDKit: ReplaceCore(C[C@](Cl)(N)F, N) gives [1*][C@@](C)(F)Cl, the
    // same centre.
    var m = try root.parseSmiles(a, "C[C@](Cl)(N)F", .{});
    defer m.deinit();
    var core = try root.parseSmarts(a, "N", .{});
    defer core.deinit();
    var r = (try replaceCore(a, &m, &core, .{})).?;
    defer r.deinit();
    try expectSmiles(&r, "[1*][C@@](C)(F)Cl");
}

test "replace core with dummies kept" {
    const a = testing.allocator;
    // RDKit: ReplaceCore(CCc1ccccc1, MolFromSmarts('[*]c1ccccc1'),
    // replaceDummies=False) gives [1*]CC... the ethyl stays attached to a
    // dummy in place of the ring carbon.
    var m = try root.parseSmiles(a, "CCc1ccccc1", .{});
    defer m.deinit();
    var core = try root.parseSmarts(a, "[*]c1ccccc1", .{});
    defer core.deinit();
    var r = (try replaceCore(a, &m, &core, .{ .replace_dummies = false })).?;
    defer r.deinit();
    try expectSmiles(&r, "[1*]CC");
    var dummies_too = (try replaceCore(a, &m, &core, .{ .require_dummy_match = true })).?;
    defer dummies_too.deinit();
    try expectSmiles(&dummies_too, "[1*]C");
    // A side chain on a ring carbon is not on a core dummy.
    var cl = try root.parseSmiles(a, "CCc1ccc(Cl)cc1", .{});
    defer cl.deinit();
    try testing.expect((try replaceCore(a, &cl, &core, .{ .require_dummy_match = true })) == null);
}

test "replace sidechains" {
    const a = testing.allocator;
    // RDKit: ReplaceSidechains(CCc1ccccc1C(=O)O, c1ccccc1) gives
    // [1*]c1ccccc1[2*] (labels by core order).
    var m = try root.parseSmiles(a, "CCc1ccccc1C(=O)O", .{});
    defer m.deinit();
    var core = try root.parseSmarts(a, "c1ccccc1", .{});
    defer core.deinit();
    var r = (try replaceSidechains(a, &m, &core, .{})).?;
    defer r.deinit();
    var stripped = try r.clone(a);
    defer stripped.deinit();
    for (stripped.atoms.items) |*at| at.isotope = 0;
    try expectSmiles(&stripped, "*c1ccccc1*");
    // The charge of the replaced atom stays on the dummy.
    var ion = try root.parseSmiles(a, "[O-]c1ccccc1", .{});
    defer ion.deinit();
    var r2 = (try replaceSidechains(a, &ion, &core, .{})).?;
    defer r2.deinit();
    try expectSmiles(&r2, "[1*-]c1ccccc1");
}

test "delete substructs" {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "CC(=O)O.Cl", .{});
    defer m.deinit();
    var q = try root.parseSmarts(a, "Cl", .{});
    defer q.deinit();
    var r = try deleteSubstructs(a, &m, &q, .{});
    defer r.deinit();
    try expectSmiles(&r, "CC(=O)O");
    var q2 = try root.parseSmarts(a, "C(=O)[OH]", .{});
    defer q2.deinit();
    var r2 = try deleteSubstructs(a, &m, &q2, .{ .only_frags = true });
    defer r2.deinit();
    try expectSmiles(&r2, "CC(=O)O.Cl");
    var r3 = try deleteSubstructs(a, &m, &q2, .{});
    defer r3.deinit();
    try expectSmiles(&r3, "C.Cl");
}

test "replace substructs" {
    const a = testing.allocator;
    // RDKit: ReplaceSubstructs(CCOC(=O)CCC(=O)O, [OH], N) gives
    // CCOC(=O)CCC(N)=O; with replaceAll on two acids both are replaced.
    var m = try root.parseSmiles(a, "OC(=O)CCC(=O)O", .{});
    defer m.deinit();
    var q = try root.parseSmarts(a, "[OH]", .{});
    defer q.deinit();
    var rep = try root.parseSmiles(a, "N", .{});
    defer rep.deinit();
    const one = try replaceSubstructs(a, &m, &q, &rep, .{});
    defer {
        for (one) |*p| p.deinit();
        a.free(one);
    }
    try testing.expectEqual(@as(usize, 2), one.len);
    try expectSmiles(&one[0], "NC(=O)CCC(=O)O");
    const all = try replaceSubstructs(a, &m, &q, &rep, .{ .replace_all = true });
    defer {
        for (all) |*p| p.deinit();
        a.free(all);
    }
    try testing.expectEqual(@as(usize, 1), all.len);
    try expectSmiles(&all[0], "NC(=O)CCC(N)=O");
}

test "allene marks follow their terminals' substituents" {
    const a = testing.allocator;
    // The configurations below are written in order of appearance, the
    // new substituent (or hydrogen) where the old one was.
    // `[H]C(C)=[C@]=CC` is `CC=[C@@]=CC`.
    var m = try root.parseSmiles(a, "OC(C)=[C@]=CC", .{});
    defer m.deinit();
    var q = try root.parseSmarts(a, "[OH]", .{});
    defer q.deinit();
    var del = try deleteSubstructs(a, &m, &q, .{});
    defer del.deinit();
    try expectSmiles(&del, "CC=[C@@]=CC");
    var core = (try replaceCore(a, &m, &q, .{})).?;
    defer core.deinit();
    try expectSmiles(&core, "[1*]C(C)=[C@]=CC");
    var rep = try root.parseSmiles(a, "N", .{});
    defer rep.deinit();
    const replaced = try replaceSubstructs(a, &m, &q, &rep, .{});
    defer {
        for (replaced) |*p| p.deinit();
        a.free(replaced);
    }
    try expectSmiles(&replaced[0], "NC(C)=[C@]=CC");
    // A substituent that is not first in the terminal's list.
    var m2 = try root.parseSmiles(a, "CC(O)=[C@]=CC", .{});
    defer m2.deinit();
    var del2 = try deleteSubstructs(a, &m2, &q, .{});
    defer del2.deinit();
    try expectSmiles(&del2, "CC=[C@]=CC");
}

fn canonicalCx(m: *Mol) ![]u8 {
    return smiles_writer.write(testing.allocator, m, .{ .cx = true });
}

fn expectCx(m: *Mol, want: []const u8) !void {
    const got = try canonicalCx(m);
    defer testing.allocator.free(got);
    var w = try root.parseSmiles(testing.allocator, want, .{});
    defer w.deinit();
    const want_text = try canonicalCx(&w);
    defer testing.allocator.free(want_text);
    try testing.expect(std.mem.indexOf(u8, want_text, "|w") != null);
    try testing.expectEqualStrings(want_text, got);
}

test "atropisomer marks follow their ends' substituents" {
    const a = testing.allocator;
    // Deleting atoms keeps the coordinates: the carried marks must be the
    // ones the coordinates show. The ethyl is on the N end of the axis.
    var m = try atrop.testEmbedded(a, "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|");
    defer m.deinit();
    try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&m));
    for ([_][]const u8{ "[CH2][CH3]", "[CH3][CH2]", "C(=O)[CH3]", "Cl", "[CH3]c" }) |pattern| {
        var q = try root.parseSmarts(a, pattern, .{});
        defer q.deinit();
        var del = try deleteSubstructs(a, &m, &q, .{});
        defer del.deinit();
        errdefer std.debug.print("pattern {s}\n", .{pattern});
        try testing.expectEqual(@as(usize, 1), try atrop.expectMarksFromCoords(&del));
        if (try replaceCore(a, &m, &q, .{})) |core| {
            var c = core;
            defer c.deinit();
            try testing.expect(try atrop.expectMarksFromCoords(&c) <= 1);
        }
    }

    // A replacement takes the place of the first matched atom; written
    // with the atoms of the axis in the same relative order, the expected
    // molecule carries the same wedge.
    var s = try root.parseSmiles(a, "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", .{});
    defer s.deinit();
    var q = try root.parseSmarts(a, "[CH2][CH3]", .{});
    defer q.deinit();
    var rep = try root.parseSmiles(a, "O", .{});
    defer rep.deinit();
    const replaced = try replaceSubstructs(a, &s, &q, &rep, .{});
    defer {
        for (replaced) |*p| p.deinit();
        a.free(replaced);
    }
    try expectCx(&replaced[0], "CC(=O)N(O)c1c(C)cccc1Cl |wU:5.5|");
    var del = try deleteSubstructs(a, &s, &q, .{});
    defer del.deinit();
    try expectCx(&del, "CC(=O)[NH]c1c(C)cccc1Cl |wU:4.4|");
}

test "extract: a cut of a bond whose ends both stay" {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "CCO", .{});
    defer m.deinit();
    const keep = [_]bool{ true, true, true };
    const cuts = [_]Cut{.{ .bond = 0, .atom = 0, .dummy = .{ .atomic_num = 0 } }};
    var e = try extract(a, &m, &keep, null, &cuts);
    defer e.deinit();
    // Every bond is listed at both of its atoms.
    for (e.mol.bonds.items, 0..) |b, bi| {
        try testing.expect(std.mem.indexOfScalar(BondIdx, e.mol.bondsOf(b.begin), @intCast(bi)) != null);
        try testing.expect(std.mem.indexOfScalar(BondIdx, e.mol.bondsOf(b.end), @intCast(bi)) != null);
    }
    try testing.expectEqual(@as(usize, 2), e.mol.degree(0));
}

test "extract keeps atom labels" {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "CC.*CN |$;;_AP1;;Nx$|", .{});
    defer m.deinit();
    const keep = [_]bool{ false, false, true, true, true };
    var e = try extract(a, &m, &keep, null, &.{});
    defer e.deinit();
    try testing.expectEqual(@as(usize, 2), e.mol.atom_labels.items.len);
    try testing.expectEqualStrings("_AP1", e.mol.atomLabel(0).?);
    try testing.expectEqualStrings("Nx", e.mol.atomLabel(2).?);
}
