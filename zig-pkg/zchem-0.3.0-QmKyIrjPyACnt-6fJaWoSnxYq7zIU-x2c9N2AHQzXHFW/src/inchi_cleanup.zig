//! Clean-up of the structures the InChI library reconstructs from an InChI
//! (`GetStructFromINCHI`), before zchem's sanitization: a port of the
//! `cleanUp` of RDKit's `External/INCHI-API/inchi.cpp` (`InchiToMol`),
//! function by function (each names its counterpart).
//!
//! The library writes some charge-separated groups as neutral hypervalent
//! atoms or puts the charge on the wrong atom: a sulfonate next to an
//! ammonium as `[S-](=O)(=O)=O`, a tetrazolide as a four-valent `[N-]`, a
//! pyridinium next to an enolate as a five-valent nitrogen. These
//! functions move the charges and bonds back to the forms valence rules
//! accept.
//!
//! Not ported: `_Valence5NCleanUp6` to `_Valence5NCleanUp9`, four
//! substructure patterns around five-valent ring nitrogens that RDKit
//! found in PubChem; a molecule that needs them fails sanitization here.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;

const Cleaner = struct {
    allocator: Allocator,
    m: *Mol,
    /// The best path found, as a stack: the last bond is the top, which is
    /// the bond at the start atom.
    path: std.ArrayList(BondIdx) = .empty,
    visited: []bool,

    fn explicitValence(self: *Cleaner, idx: AtomIdx) i32 {
        return valence.calcExplicit(self.m, idx, false) catch -1;
    }

    fn atom(self: *Cleaner, idx: AtomIdx) *mol_mod.Atom {
        return &self.m.atoms.items[idx];
    }

    fn bond(self: *Cleaner, idx: BondIdx) *mol_mod.Bond {
        return &self.m.bonds.items[idx];
    }

    /// `findAlternatingBonds`: a path from `current` through bonds of
    /// alternating order (starting with `next`) to an atom with the given
    /// element and charge reached by an `ending` bond; the shortest one
    /// found ends up in `path`. `next == null` is RDKit's UNSPECIFIED.
    fn findAlternating(
        self: *Cleaner,
        current: AtomIdx,
        atomic_num: u8,
        charge: i8,
        next: ?BondOrder,
        ending: BondOrder,
        length: usize,
        max_length: usize,
        last: ?BondIdx,
    ) Allocator.Error!?AtomIdx {
        if (last == null) {
            @memset(self.visited, false);
            self.path.clearRetainingCapacity();
        }
        self.visited[current] = true;

        const a = self.atom(current).*;
        if (last) |lb| {
            if (a.atomic_num == atomic_num and self.bond(lb).order == ending and a.formal_charge == charge) {
                if (self.path.items.len == 0 or self.path.items.len > length) {
                    self.path.clearRetainingCapacity();
                    try self.path.append(self.allocator, lb);
                    return current;
                }
                return null;
            }
        }
        if (max_length <= length) return null;

        var target: ?AtomIdx = null;
        for (self.m.bondsOf(current)) |bi| {
            const nbr = self.m.neighbor(current, bi);
            if (self.visited[nbr]) continue;
            const order = self.bond(bi).order;
            if (next != null and order == next.?) {
                // SINGLE by default allows a triple bond followed by a single
                // one (`_Valence5NCleanUp2`).
                const following: BondOrder = if (next.? == .single) .double else .single;
                if (try self.findAlternating(nbr, atomic_num, charge, following, ending, length + 1, max_length, bi)) |t| target = t;
            } else if (ending != .single and ending != .double and order == ending) {
                if (try self.findAlternating(nbr, atomic_num, charge, null, ending, length + 1, 0, bi)) |t| target = t;
            }
        }
        if (target) |t| {
            if (last) |lb| try self.path.append(self.allocator, lb);
            return t;
        }
        return null;
    }

    fn top(self: *Cleaner) BondIdx {
        return self.path.items[self.path.items.len - 1];
    }

    /// Single bonds of the path become double and the others single.
    fn flipPath(self: *Cleaner, path: []const BondIdx) void {
        for (path) |bi| {
            const b = self.bond(bi);
            b.order = if (b.order == .double) .single else .double;
        }
    }

    /// `_Valence4NCleanUp1`: a tetrazolide written `C1=NN=[N-]=N1`.
    fn valence4N1(self: *Cleaner, idx: AtomIdx) bool {
        const a = self.atom(idx).*;
        if (a.atomic_num != 7 or a.formal_charge != -1 or self.explicitValence(idx) != 4) return false;
        // The pattern C0-N1=X2=N3-N4=C0, counted as RDKit's uniquified
        // matches: one per ring.
        var found: ?[5]BondIdx = null;
        var count: usize = 0;
        const bonds = self.m.bondsOf(idx);
        for (bonds) |b12| {
            for (bonds) |b23| {
                if (b12 == b23) continue;
                if (self.bond(b12).order != .double or self.bond(b23).order != .double) continue;
                const n1 = self.m.neighbor(idx, b12);
                const n3 = self.m.neighbor(idx, b23);
                if (self.atom(n1).atomic_num != 7 or self.atom(n3).atomic_num != 7) continue;
                for (self.m.bondsOf(n3)) |b34| {
                    const n4 = self.m.neighbor(n3, b34);
                    if (n4 == idx or self.bond(b34).order != .single or self.atom(n4).atomic_num != 7) continue;
                    for (self.m.bondsOf(n4)) |b40| {
                        const c0 = self.m.neighbor(n4, b40);
                        if (c0 == n3 or self.bond(b40).order != .double or self.atom(c0).atomic_num != 6) continue;
                        const b01 = self.m.bondBetween(c0, n1) orelse continue;
                        if (self.bond(b01).order != .single) continue;
                        count += 1;
                        found = .{ b01, b12, b23, b34, b40 };
                    }
                }
            }
        }
        if (count != 1) return false;
        const p = found.?;
        self.bond(p[0]).order = .double;
        self.bond(p[1]).order = .single;
        self.bond(p[2]).order = .single;
        self.bond(p[3]).order = .double;
        self.bond(p[4]).order = .single;
        return true;
    }

    /// `_Valence4NCleanUp2`: `[N-]` double-bonded to a neutral N.
    fn valence4N2(self: *Cleaner, idx: AtomIdx) !bool {
        const t = try self.findAlternating(idx, 7, 0, .double, .double, 0, 1, null) orelse return false;
        self.bond(self.top()).order = .single;
        self.atom(idx).formal_charge = 0;
        self.atom(t).formal_charge = -1;
        return true;
    }

    /// `_Valence5NCleanUp1`: connected to an N+ through alternating bonds.
    fn valence5N1(self: *Cleaner, idx: AtomIdx) !bool {
        const t = try self.findAlternating(idx, 7, 1, .double, .double, 0, 5, null) orelse return false;
        self.atom(t).formal_charge = 0;
        self.flipPath(self.path.items);
        self.atom(idx).formal_charge = 1;
        return true;
    }

    /// `_Valence5NCleanUp2`: connected to an N- through a triple and then a
    /// single bond.
    fn valence5N2(self: *Cleaner, idx: AtomIdx) !bool {
        const t = try self.findAlternating(idx, 7, -1, .triple, .single, 0, 2, null) orelse return false;
        const first = self.top();
        const b = self.bond(first);
        b.order = .single;
        self.atom(b.other(idx)).formal_charge = -1;
        self.bond(self.path.items[self.path.items.len - 2]).order = .double;
        self.atom(t).formal_charge = 0;
        return true;
    }

    /// `_Valence5NCleanUp3`: double-bonded to a neutral N, unless also to an
    /// O (`CN(=O)=N(=O)C`, RDKit's GitHub #1572).
    fn valence5N3(self: *Cleaner, idx: AtomIdx) !bool {
        const t = try self.findAlternating(idx, 7, 0, .double, .double, 0, 1, null) orelse return false;
        const first = self.top();
        if (try self.findAlternating(idx, 8, 0, .double, .double, 0, 1, null) == null) {
            self.atom(t).formal_charge = -1;
            self.bond(first).order = .single;
            self.atom(idx).formal_charge = 1;
        }
        return true;
    }

    /// `_Valence5NCleanUp4`: double-bonded to two Si-.
    fn valence5N4(self: *Cleaner, idx: AtomIdx) bool {
        var found: [2]BondIdx = undefined;
        var n: usize = 0;
        for (self.m.bondsOf(idx)) |bi| {
            const nbr = self.atom(self.m.neighbor(idx, bi));
            if (nbr.atomic_num == 14 and nbr.formal_charge == -1 and self.bond(bi).order == .double) {
                if (n >= 2) return false;
                found[n] = bi;
                n += 1;
            }
        }
        if (n != 2) return false;
        for (found) |bi| {
            self.atom(self.m.neighbor(idx, bi)).formal_charge = 0;
            self.bond(bi).order = .single;
        }
        return true;
    }

    /// `_Valence5NCleanUp5`: connected through alternating bonds to an
    /// atom of `atomic_num` (O, S, F or Cl), neutral or with a +1 charge.
    fn valence5N5(self: *Cleaner, idx: AtomIdx, atomic_num: u8) !bool {
        const uncharged = try self.findAlternating(idx, atomic_num, 0, .double, .double, 0, 7, null);
        const path_uncharged = try self.allocator.dupe(BondIdx, self.path.items);
        const charged = try self.findAlternating(idx, atomic_num, 1, .double, .double, 0, 7, null);
        if (uncharged == null and charged == null) return false;
        const path = if (uncharged != null) path_uncharged else self.path.items;
        if (uncharged != null and charged != null) {
            // Its hydrogen goes to the uncharged one.
            self.atom(charged.?).formal_charge = 0;
            self.atom(charged.?).explicit_hs = 0;
        }
        self.atom(idx).formal_charge = 1;
        self.flipPath(path);
        if (uncharged != null and charged != null) {
            self.atom(uncharged.?).explicit_hs = 1;
        } else if (uncharged) |u| {
            self.atom(u).formal_charge = -1;
        } else {
            self.atom(charged.?).formal_charge = 0;
        }
        return true;
    }

    /// `_Valence5NCleanUpA`: connected through alternating bonds to an
    /// N=N elsewhere in the molecule.
    fn valence5NA(self: *Cleaner, idx: AtomIdx) !bool {
        const a = self.atom(idx).*;
        if (a.atomic_num != 7 or a.formal_charge != 0 or self.explicitValence(idx) != 5) return false;
        var best: std.ArrayList(BondIdx) = .empty;
        for (self.m.bonds.items) |b| {
            if (b.order != .double or self.atom(b.begin).atomic_num != 7 or self.atom(b.end).atomic_num != 7) continue;
            if (b.begin == idx or b.end == idx) continue;
            // RDKit marks the pair by turning it into tin.
            self.atom(b.begin).atomic_num = 50;
            self.atom(b.end).atomic_num = 50;
            const t = try self.findAlternating(idx, 50, 0, .double, .double, 0, 9, null);
            if (t != null and (best.items.len == 0 or self.path.items.len < best.items.len)) {
                best.clearRetainingCapacity();
                try best.appendSlice(self.allocator, self.path.items);
            }
            self.atom(b.begin).atomic_num = 7;
            self.atom(b.end).atomic_num = 7;
        }
        if (best.items.len == 0) return false;
        self.flipPath(best.items);
        self.atom(idx).formal_charge = 1;
        return true;
    }

    /// `_Valence5NCleanUpB`, the last resort: double-bonded to a C.
    fn valence5NB(self: *Cleaner, idx: AtomIdx) !bool {
        const t = try self.findAlternating(idx, 6, 0, .double, .double, 0, 1, null) orelse return false;
        self.atom(t).formal_charge = -1;
        self.bond(self.top()).order = .single;
        self.atom(idx).formal_charge = 1;
        return true;
    }

    fn isS7Anion(self: *Cleaner, idx: AtomIdx) bool {
        const a = self.atom(idx).*;
        return a.atomic_num == 16 and a.formal_charge == -1 and self.explicitValence(idx) == 7;
    }

    /// `_Valence7SCleanUp1`: `C[S-](=O)(=O)=O` becomes `CS(=O)(=O)[O-]`.
    fn valence7S1(self: *Cleaner, idx: AtomIdx) bool {
        if (!self.isS7Anion(idx)) return false;
        var carbons: usize = 0;
        var oxygens: usize = 0;
        var oxygen_bond: ?BondIdx = null;
        for (self.m.bondsOf(idx)) |bi| {
            const other = self.atom(self.m.neighbor(idx, bi)).atomic_num;
            const order = self.bond(bi).order;
            if (other == 8) {
                if (order != .double) {
                    oxygens = 100;
                    break;
                }
                oxygen_bond = bi;
                oxygens += 1;
            } else if (other == 6) {
                if (order != .single) {
                    carbons = 100;
                    break;
                }
                carbons += 1;
            } else {
                carbons = 100;
                break;
            }
        }
        // RDKit's `nid` is the last oxygen seen before any break.
        const ob = oxygen_bond orelse return false;
        if (!(carbons == 1 or oxygens == 3)) return false;
        self.bond(ob).order = .single;
        self.atom(self.m.neighbor(idx, ob)).formal_charge = -1;
        self.atom(idx).formal_charge = 0;
        return true;
    }

    /// `_Valence7SCleanUp2`: `[S-]=CC#N`.
    fn valence7S2(self: *Cleaner, idx: AtomIdx) !bool {
        if (!self.isS7Anion(idx)) return false;
        _ = try self.findAlternating(idx, 7, 0, .double, .triple, 0, 3, null) orelse return false;
        for (self.path.items) |bi| {
            const b = self.bond(bi);
            b.order = switch (b.order) {
                .single => .double,
                .double => .single,
                .triple => .double,
                else => b.order,
            };
        }
        self.atom(idx).formal_charge = 0;
        return true;
    }

    /// `_Valence7SCleanUp3`: `[S-]` double-bonded to an N.
    fn valence7S3(self: *Cleaner, idx: AtomIdx) !bool {
        if (!self.isS7Anion(idx)) return false;
        const t = try self.findAlternating(idx, 7, 0, .double, .double, 0, 1, null) orelse return false;
        self.bond(self.top()).order = .single;
        self.atom(t).formal_charge = -1;
        self.atom(idx).formal_charge = 0;
        return true;
    }

    /// `_Valence8SCleanUp1`: `[S-]` connected to an N through alternating
    /// bonds.
    fn valence8S1(self: *Cleaner, idx: AtomIdx) !bool {
        if (!self.isS7Anion(idx)) return false;
        const t = try self.findAlternating(idx, 7, 0, .double, .double, 0, 9, null) orelse return false;
        self.flipPath(self.path.items);
        self.atom(t).formal_charge = -1;
        self.atom(t).explicit_hs = 0;
        self.atom(idx).formal_charge = 0;
        return true;
    }

    /// `_Valence8ClCleanUp1`: `[Cl-](=O)(=O)(=O)=O` becomes
    /// `[Cl+3]([O-])([O-])([O-])[O-]`.
    fn valence8Cl1(self: *Cleaner, idx: AtomIdx) bool {
        if (self.explicitValence(idx) != 8 or self.atom(idx).formal_charge != -1) return false;
        for (self.m.bondsOf(idx)) |bi| {
            if (self.atom(self.m.neighbor(idx, bi)).atomic_num != 8) return false;
        }
        self.atom(idx).formal_charge = 3;
        for (self.m.bondsOf(idx)) |bi| {
            if (self.bond(bi).order != .double) continue;
            self.bond(bi).order = .single;
            self.atom(self.m.neighbor(idx, bi)).formal_charge = -1;
        }
        return true;
    }

    /// `_Valence5ClCleanUp1`: `[Cl+][O-]` becomes `Cl=O` (RDKit checks a
    /// valence of 6 despite the name).
    fn valence5Cl1(self: *Cleaner, idx: AtomIdx) !bool {
        if (self.explicitValence(idx) != 6 or self.atom(idx).formal_charge != 1) return false;
        const t = try self.findAlternating(idx, 8, -1, .single, .single, 0, 1, null) orelse return false;
        self.bond(self.top()).order = .double;
        self.atom(idx).formal_charge = 0;
        self.atom(t).formal_charge = 0;
        return true;
    }

    /// `_Valence3ClCleanUp1`: `Cl#S` becomes `ClS`.
    fn valence3Cl1(self: *Cleaner, idx: AtomIdx) !bool {
        if (self.explicitValence(idx) != 3 or self.atom(idx).formal_charge != 0) return false;
        _ = try self.findAlternating(idx, 16, 0, .triple, .triple, 0, 1, null) orelse return false;
        self.bond(self.top()).order = .single;
        return true;
    }
};

/// RDKit's `cleanUp` of `InchiToMol`, run on the bare reconstructed graph.
pub fn cleanUp(allocator: Allocator, m: *Mol) Allocator.Error!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var cl: Cleaner = .{ .allocator = arena, .m = m, .visited = try arena.alloc(bool, m.numAtoms()) };

    for (0..m.numAtoms()) |i| {
        const idx: AtomIdx = @intCast(i);
        const a = m.atoms.items[i];
        switch (a.atomic_num) {
            7 => {
                if (cl.explicitValence(idx) == 4) {
                    if (cl.valence4N1(idx)) continue;
                    if (m.atoms.items[i].formal_charge == -1) _ = try cl.valence4N2(idx);
                    continue;
                }
                if (a.formal_charge != 0) continue;
                const aromatic = a.is_aromatic;
                m.atoms.items[i].is_aromatic = false;
                defer if (aromatic) {
                    m.atoms.items[i].is_aromatic = true;
                };
                if (cl.explicitValence(idx) == 5) {
                    _ = try cl.valence5NA(idx) or
                        try cl.valence5N1(idx) or
                        try cl.valence5N2(idx) or
                        try cl.valence5N3(idx) or
                        cl.valence5N4(idx) or
                        try cl.valence5N5(idx, 8) or
                        try cl.valence5N5(idx, 16) or
                        try cl.valence5N5(idx, 9) or
                        try cl.valence5N5(idx, 17) or
                        try cl.valence5NB(idx);
                }
            },
            17 => {
                const v = cl.explicitValence(idx);
                if (v == 8 and cl.valence8Cl1(idx)) continue;
                if (v == 5 and try cl.valence5Cl1(idx)) continue;
                if (v == 3) _ = try cl.valence3Cl1(idx);
            },
            16 => {
                const v = cl.explicitValence(idx);
                if (v == 7) {
                    if (cl.valence7S1(idx)) continue;
                    if (try cl.valence7S2(idx)) continue;
                    if (try cl.valence7S3(idx)) continue;
                    _ = try cl.valence8S1(idx);
                } else if (v == 8) {
                    _ = try cl.valence8S1(idx);
                }
            },
            35 => {
                // Connected to Se (PubChem 10787526).
                if (cl.explicitValence(idx) == 3 and a.formal_charge == 0 and m.degree(idx) == 1) {
                    const bi = m.bondsOf(idx)[0];
                    if (m.atoms.items[m.neighbor(idx, bi)].atomic_num == 34) m.bonds.items[bi].order = .single;
                }
            },
            else => {},
        }
    }
}

const testing = std.testing;

test "sulfonate next to an ammonium" {
    // C[N](C)(C)CC[S-](=O)(=O)=O as the library writes the zwitterion.
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    const n = try m.addAtom(.{ .atomic_num = 7, .formal_charge = 1, .no_implicit = true });
    for (0..3) |_| {
        const c = try m.addAtom(.{ .atomic_num = 6, .explicit_hs = 3, .no_implicit = true });
        _ = try m.addBond(n, c, .single);
    }
    const c1 = try m.addAtom(.{ .atomic_num = 6, .explicit_hs = 2, .no_implicit = true });
    const s = try m.addAtom(.{ .atomic_num = 16, .formal_charge = -1, .no_implicit = true });
    _ = try m.addBond(n, c1, .single);
    _ = try m.addBond(c1, s, .single);
    for (0..3) |_| {
        const o = try m.addAtom(.{ .atomic_num = 8, .no_implicit = true });
        _ = try m.addBond(s, o, .double);
    }
    try cleanUp(testing.allocator, &m);
    try testing.expectEqual(@as(i8, 0), m.atoms.items[s].formal_charge);
    var charged: usize = 0;
    for (m.atoms.items) |a| {
        if (a.atomic_num == 8 and a.formal_charge == -1) charged += 1;
    }
    try testing.expectEqual(@as(usize, 1), charged);
}
