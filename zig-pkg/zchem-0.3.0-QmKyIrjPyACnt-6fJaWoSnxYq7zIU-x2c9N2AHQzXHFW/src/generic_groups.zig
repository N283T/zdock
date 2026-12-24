//! Generic groups: Markush-style labels on query atoms (`ARY`, `ALK`, ...)
//! that stand for "a group of this kind is attached here". A port of
//! RDKit's `GenericGroups` (`Code/GraphMol/GenericGroups/GenericGroups.cpp`):
//! the matchers of `genericMatchers`, `setGenericQueriesFromProperties` and
//! `genericAtomMatcher`, the final check `SubstructMatch` runs with
//! `useGenericMatchers`.
//!
//! A labelled query atom with at most one query neighbour is matched as
//! usual; once the whole query is mapped, the group's predicate is run on
//! the target atom it took, over the part of the target reachable from that
//! atom without entering an atom of the match. Two kinds of predicate:
//!
//! - chains (`Group`, `Alkyl`, `Acyclic`, ...; RDKit's `AllAtomsMatch`):
//!   every reachable atom and bond passes a test, and some atom or bond
//!   passes a second one;
//! - ring systems (`Carboaryl`, `Cyclic`, ...; RDKit's `FusedRingMatch`):
//!   the attachment atom is in a ring, and the rings fused to it (sharing
//!   two atoms) pass per-ring tests and may not run through the match.
//!   Substituents on the ring system are not looked at.
//!
//! Ring membership of atoms and bonds is the same in zchem and RDKit. The
//! ring systems differ, as described under "Generic groups" in
//! `docs/rdkit-differences.md`: zchem's rings are its relevant cycles,
//! RDKit's the symmetrized SSSR, and RDKit's result depends on the order
//! of its ring list twice. It starts from the first ring through the
//! attachment atom (at a spiro atom, one of two ring systems) and collects
//! the fused rings in a single pass, missing a ring fused only to a ring
//! listed after it. zchem starts from every ring through the atom and
//! repeats the pass until nothing is added, so the result does not depend
//! on the ring order.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings_mod = @import("rings.zig");
const query_mod = @import("query.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = rings_mod.RingInfo;
const Query = query_mod.Query;
const AtomExpr = query_mod.AtomExpr;
const QueryAtom = query_mod.QueryAtom;

/// The groups RDKit knows, in the order of `names` (two labels each).
pub const Group = enum(u8) {
    group,
    group_h,
    group_star,
    group_star_h,
    alkyl,
    alkyl_h,
    alkenyl,
    alkenyl_h,
    alkynyl,
    alkynyl_h,
    carbocyclic,
    carbocyclic_h,
    carbocycloalkyl,
    carbocycloalkyl_h,
    carbocycloalkenyl,
    carbocycloalkenyl_h,
    carboaryl,
    carboaryl_h,
    cyclic,
    cyclic_h,
    acyclic,
    acyclic_h,
    carboacyclic,
    carboacyclic_h,
    heteroacyclic,
    heteroacyclic_h,
    alkoxy,
    alkoxy_h,
    heterocyclic,
    heterocyclic_h,
    heteroaryl,
    heteroaryl_h,
    no_carbon_ring,
    no_carbon_ring_h,

    /// The short label (`ARY`).
    pub fn abbreviation(self: Group) []const u8 {
        return names[2 * @backingInt(self) + 1];
    }
};

/// The labels RDKit knows (`GenericGroups::genericMatchers`), long and short
/// form of each `Group` in turn.
pub const names = [_][]const u8{
    "Group",              "G",   "GroupH",           "GH",  "Group*",            "G*",
    "GroupH*",            "GH*", "Alkyl",            "ALK", "AlkylH",            "ALH",
    "Alkenyl",            "AEL", "AlkenylH",         "AEH", "Alkynyl",           "AYL",
    "AlkynylH",           "AYH", "Carbocyclic",      "CBC", "CarbocyclicH",      "CBH",
    "Carbocycloalkyl",    "CAL", "CarbocycloalkylH", "CAH", "Carbocycloalkenyl", "CEL",
    "CarbocycloalkenylH", "CEH", "Carboaryl",        "ARY", "CarboarylH",        "ARH",
    "Cyclic",             "CYC", "CyclicH",          "CYH", "Acyclic",           "ACY",
    "AcyclicH",           "ACH", "Carboacyclic",     "ABC", "CarboacyclicH",     "ABH",
    "Heteroacyclic",      "AHC", "HeteroacyclicH",   "AHH", "Alkoxy",            "AOX",
    "AlkoxyH",            "AOH", "Heterocyclic",     "CHC", "HeterocyclicH",     "CHH",
    "Heteroaryl",         "HAR", "HeteroarylH",      "HAH", "NoCarbonRing",      "CXX",
    "NoCarbonRingH",      "CXH",
};

comptime {
    std.debug.assert(names.len == 2 * @typeInfo(Group).@"enum".field_names.len);
}

pub fn isLabel(text: []const u8) bool {
    return fromLabel(text) != null;
}

/// The group of a label, long or short form, or null.
pub fn fromLabel(text: []const u8) ?Group {
    for (names, 0..) |l, i| {
        if (std.mem.eql(u8, l, text)) return @fromBackingInt(@intCast(i / 2));
    }
    return null;
}

/// The group of an atom label (CXSMILES `$...$`): as `fromLabel` after
/// RDKit's removal of a pseudo-atom suffix `_p` from labels longer than
/// four characters (`ARY_p`, not `G_p`).
pub fn fromAtomLabel(text: []const u8) ?Group {
    var label = text;
    if (label.len > 4 and std.mem.endsWith(u8, label, "_p")) label = label[0 .. label.len - 2];
    return fromLabel(label);
}

/// Groups for Mol block labels (`molfile_query.QueryMol.labels`).
pub fn fromLabels(allocator: Allocator, labels: []const ?[]const u8) Allocator.Error![]?Group {
    const out = try allocator.alloc(?Group, labels.len);
    for (labels, out) |l, *g| g.* = if (l) |text| fromLabel(text) else null;
    return out;
}

/// Groups of a molecule's atom labels (a CXSMILES molecule used as a
/// query, atom order kept).
pub fn fromMolLabels(allocator: Allocator, mol: *const Mol) Allocator.Error![]?Group {
    const out = try allocator.alloc(?Group, mol.numAtoms());
    @memset(out, null);
    for (mol.atom_labels.items) |l| out[l.atom] = fromAtomLabel(l.text);
    return out;
}

/// Groups from the `$...$` field of a CXSMILES block (`|$ARY_p;;$|`), for
/// a SMARTS whose atoms are numbered as written. Labels past `n_atoms` are
/// ignored; a block without labels gives none.
pub fn fromCxBlock(allocator: Allocator, block: []const u8, n_atoms: usize) Allocator.Error![]?Group {
    const out = try allocator.alloc(?Group, n_atoms);
    @memset(out, null);
    const body = std.mem.trim(u8, block, "|");
    var pos: usize = 0;
    while (pos < body.len) {
        // A field starts at the beginning or after a comma.
        if (body[pos] == '$' and !std.mem.startsWith(u8, body[pos..], "$_AV:")) {
            const end = std.mem.indexOfScalarPos(u8, body, pos + 1, '$') orelse break;
            var it = std.mem.splitScalar(u8, body[pos + 1 .. end], ';');
            var k: usize = 0;
            while (it.next()) |entry| : (k += 1) {
                if (k < n_atoms and entry.len > 0) out[k] = fromAtomLabel(entry);
            }
            break;
        }
        // Skip to the next top-level comma; `$` fields may hold commas.
        var depth_dollar = false;
        while (pos < body.len) : (pos += 1) {
            if (body[pos] == '$') depth_dollar = !depth_dollar;
            if (body[pos] == ',' and !depth_dollar) break;
        }
        pos += 1;
    }
    return out;
}

/// What `setGenericQueriesFromProperties` does to the atom tests: a
/// labelled atom whose test is only "atomic number 0" (a generic atom
/// symbol of a Mol block, `[#0]`, a `*` read from SMILES) matches any atom.
/// Atoms whose label names no group keep their test.
pub fn prepareQuery(query: *Query, groups: []const ?Group) Allocator.Error!void {
    var any_changed = false;
    for (query.pattern.atoms, 0..) |qa, i| {
        if (i < groups.len and groups[i] != null and isPlainDummy(query.atom_exprs[qa.expr])) any_changed = true;
    }
    if (!any_changed) return;
    const a = query.arena.allocator();
    const exprs = try a.alloc(AtomExpr, query.atom_exprs.len + 1);
    @memcpy(exprs[0..query.atom_exprs.len], query.atom_exprs);
    const any_idx: query_mod.ExprIdx = @intCast(query.atom_exprs.len);
    exprs[any_idx] = .any;
    const atoms = try a.dupe(QueryAtom, query.pattern.atoms);
    for (atoms, 0..) |*qa, i| {
        if (i < groups.len and groups[i] != null and isPlainDummy(query.atom_exprs[qa.expr])) qa.expr = any_idx;
    }
    query.atom_exprs = exprs;
    query.pattern.atoms = atoms;
    query.refreshElementScreen();
}

fn isPlainDummy(expr: AtomExpr) bool {
    return expr == .element and expr.element == 0;
}

/// Whether `group` holds at target atom `atom` of `mol`, `ignore` marking
/// the atoms of the match (RDKit's matcher functions; `ignore` is copied,
/// as RDKit passes it by value). `scratch` is used for working memory.
pub fn atomMatches(scratch: Allocator, mol: *const Mol, rings: *const RingInfo, group: Group, atom: AtomIdx, ignore: []const bool) Allocator.Error!bool {
    const c: Ctx = .{ .mol = mol, .rings = rings };
    const has_h_variant = switch (group) {
        .group_h, .group_star_h, .alkenyl_h, .alkynyl_h, .carbocyclic_h, .carbocycloalkyl_h, .carbocycloalkenyl_h, .carboaryl_h, .cyclic_h, .heteroacyclic_h, .alkoxy_h, .heterocyclic_h, .heteroaryl_h, .no_carbon_ring_h => true,
        else => false,
    };
    // IsHydrogen: a hydrogen atom with one neighbour.
    if (has_h_variant and mol.atoms.items[atom].atomic_num == 1 and mol.degree(atom) == 1) return true;
    return switch (group) {
        .group, .group_h => c.allAtoms(scratch, atom, ignore, null, null, notHydrogen, null),
        .group_star, .group_star_h => c.allAtoms(scratch, atom, ignore, null, null, notHydrogen, bondInRing),
        .alkyl => c.allAtoms(scratch, atom, ignore, aliphaticCH, chainSingle, isCarbon, null),
        .alkyl_h => c.allAtoms(scratch, atom, ignore, aliphaticCH, chainSingle, null, null),
        .acyclic => c.allAtoms(scratch, atom, ignore, notInRing, null, notHydrogen, null),
        .acyclic_h => c.allAtoms(scratch, atom, ignore, notInRing, null, null, null),
        .carboacyclic => c.allAtoms(scratch, atom, ignore, acyclicCH, null, isCarbon, null),
        .carboacyclic_h => c.allAtoms(scratch, atom, ignore, acyclicCH, null, null, null),
        .heteroacyclic, .heteroacyclic_h => c.allAtoms(scratch, atom, ignore, notInRing, null, isHetero, null),
        .alkoxy, .alkoxy_h => c.alkoxy(scratch, atom, ignore),
        .alkenyl, .alkenyl_h => c.allAtoms(scratch, atom, ignore, aliphaticCH, chainSingleOrDouble, null, isDouble),
        .alkynyl, .alkynyl_h => c.allAtoms(scratch, atom, ignore, aliphaticCH, chainSingleOrTriple, null, isTriple),
        .carbocycloalkyl, .carbocycloalkyl_h => c.fusedRings(scratch, atom, ignore, aliphaticCarbon, nonAromaticSingle, null, null, null),
        .carbocycloalkenyl, .carbocycloalkenyl_h => c.fusedRings(scratch, atom, ignore, isCarbon, null, null, doubleOrAromatic, null),
        .carboaryl, .carboaryl_h => c.fusedRings(scratch, atom, ignore, aromaticCarbon, aromaticBond, null, null, null),
        .carbocyclic, .carbocyclic_h => c.fusedRings(scratch, atom, ignore, isCarbon, null, null, null, null),
        .no_carbon_ring, .no_carbon_ring_h => c.fusedRings(scratch, atom, ignore, notCarbon, null, null, null, null),
        .heterocyclic, .heterocyclic_h => c.fusedRings(scratch, atom, ignore, null, null, null, null, isHetero),
        .heteroaryl, .heteroaryl_h => c.fusedRings(scratch, atom, ignore, isAromatic, aromaticBond, null, null, isHetero),
        .cyclic, .cyclic_h => c.fusedRings(scratch, atom, ignore, inRing, null, null, null, null),
    };
}

const AtomPred = ?*const fn (Ctx, AtomIdx) bool;
const BondPred = ?*const fn (Ctx, BondIdx) bool;

fn notHydrogen(c: Ctx, a: AtomIdx) bool {
    return c.mol.atoms.items[a].atomic_num != 1;
}
fn isCarbon(c: Ctx, a: AtomIdx) bool {
    return c.mol.atoms.items[a].atomic_num == 6;
}
fn notCarbon(c: Ctx, a: AtomIdx) bool {
    return c.mol.atoms.items[a].atomic_num != 6;
}
fn isHetero(c: Ctx, a: AtomIdx) bool {
    const z = c.mol.atoms.items[a].atomic_num;
    return z != 6 and z != 1;
}
fn isAromatic(c: Ctx, a: AtomIdx) bool {
    return c.mol.atoms.items[a].is_aromatic;
}
fn aliphaticCH(c: Ctx, a: AtomIdx) bool {
    const at = c.mol.atoms.items[a];
    return !at.is_aromatic and (at.atomic_num == 6 or at.atomic_num == 1);
}
fn aliphaticCarbon(c: Ctx, a: AtomIdx) bool {
    const at = c.mol.atoms.items[a];
    return !at.is_aromatic and at.atomic_num == 6;
}
fn aromaticCarbon(c: Ctx, a: AtomIdx) bool {
    const at = c.mol.atoms.items[a];
    return at.is_aromatic and at.atomic_num == 6;
}
fn inRing(c: Ctx, a: AtomIdx) bool {
    return c.rings.atom_ring_count[a] > 0;
}
fn notInRing(c: Ctx, a: AtomIdx) bool {
    return c.rings.atom_ring_count[a] == 0;
}
fn acyclicCH(c: Ctx, a: AtomIdx) bool {
    const z = c.mol.atoms.items[a].atomic_num;
    return (z == 6 or z == 1) and notInRing(c, a);
}

fn bondAromatic(c: Ctx, b: BondIdx) bool {
    const bond = c.mol.bonds.items[b];
    return bond.is_aromatic or bond.order == .aromatic;
}
fn bondInRing(c: Ctx, b: BondIdx) bool {
    return c.rings.bond_in_ring[b];
}
fn chainOf(c: Ctx, b: BondIdx, extra: mol_mod.BondOrder) bool {
    const bond = c.mol.bonds.items[b];
    return (bond.order == .single or bond.order == extra) and !bond.is_aromatic and !c.rings.bond_in_ring[b];
}
fn chainSingle(c: Ctx, b: BondIdx) bool {
    return chainOf(c, b, .single);
}
fn chainSingleOrDouble(c: Ctx, b: BondIdx) bool {
    return chainOf(c, b, .double);
}
fn chainSingleOrTriple(c: Ctx, b: BondIdx) bool {
    return chainOf(c, b, .triple);
}
fn isDouble(c: Ctx, b: BondIdx) bool {
    return c.mol.bonds.items[b].order == .double;
}
fn isTriple(c: Ctx, b: BondIdx) bool {
    return c.mol.bonds.items[b].order == .triple;
}
fn nonAromaticSingle(c: Ctx, b: BondIdx) bool {
    const bond = c.mol.bonds.items[b];
    return !bond.is_aromatic and bond.order == .single;
}
fn doubleOrAromatic(c: Ctx, b: BondIdx) bool {
    const bond = c.mol.bonds.items[b];
    return bond.is_aromatic or bond.order == .double or bond.order == .aromatic;
}
fn aromaticBond(c: Ctx, b: BondIdx) bool {
    return bondAromatic(c, b);
}

const Ctx = struct {
    mol: *const Mol,
    rings: *const RingInfo,

    /// RDKit's `AllAtomsMatch`: a breadth-first walk from `start` that does
    /// not enter ignored atoms; every atom reached passes `atom_test` and
    /// every bond walked `bond_test`, and some atom reached passes
    /// `at_least_atom`, some bond walked `at_least_bond`.
    fn allAtoms(c: Ctx, scratch: Allocator, start: AtomIdx, ignore_in: []const bool, atom_test: AtomPred, bond_test: BondPred, at_least_atom: AtomPred, at_least_bond: BondPred) Allocator.Error!bool {
        if (atom_test) |t| if (!t(c, start)) return false;
        var atom_ok = at_least_atom == null;
        var bond_ok = at_least_bond == null;
        const ignore = try scratch.dupe(bool, ignore_in);
        var queue: std.ArrayList(AtomIdx) = .empty;
        try queue.append(scratch, start);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const atm = queue.items[head];
            if (!atom_ok and at_least_atom.?(c, atm)) atom_ok = true;
            ignore[atm] = true;
            for (c.mol.bondsOf(atm)) |b| {
                const nbr = c.mol.bonds.items[b].other(atm);
                if (ignore[nbr]) continue;
                if (atom_test) |t| if (!t(c, nbr)) return false;
                if (bond_test) |t| if (!t(c, b)) return false;
                if (!bond_ok and at_least_bond.?(c, b)) bond_ok = true;
                try queue.append(scratch, nbr);
            }
        }
        return atom_ok and bond_ok;
    }

    /// RDKit's `AlkoxyacyclicAtomMatcher`: an oxygen with two neighbours,
    /// the one outside the match the start of an alkyl chain.
    fn alkoxy(c: Ctx, scratch: Allocator, atom: AtomIdx, ignore: []const bool) Allocator.Error!bool {
        if (c.mol.degree(atom) != 2 or c.mol.atoms.items[atom].atomic_num != 8) return false;
        for (c.mol.bondsOf(atom)) |b| {
            const nbr = c.mol.bonds.items[b].other(atom);
            if (ignore[nbr]) continue;
            return c.allAtoms(scratch, nbr, ignore, aliphaticCH, chainSingle, isCarbon, null);
        }
        return false;
    }

    /// RDKit's `checkAtomRing` and `checkBondRing` for ring `r`.
    fn ringPasses(c: Ctx, r: usize, start: AtomIdx, ignore: []const bool, atom_test: AtomPred, bond_test: BondPred, per_ring_atom: AtomPred, per_ring_bond: BondPred) bool {
        var atom_ok = per_ring_atom == null;
        for (c.rings.atom_rings[r]) |a| {
            if (a != start) {
                if (ignore[a]) return false;
                if (atom_test) |t| if (!t(c, a)) return false;
            }
            if (!atom_ok and per_ring_atom.?(c, a)) atom_ok = true;
        }
        if (!atom_ok) return false;
        var bond_ok = per_ring_bond == null;
        for (c.rings.bond_rings[r]) |b| {
            if (bond_test) |t| if (!t(c, b)) return false;
            if (!bond_ok and per_ring_bond.?(c, b)) bond_ok = true;
        }
        return bond_ok;
    }

    /// RDKit's `FusedRingMatch`: the rings of the fused system through
    /// `start` (rings sharing at least two atoms with the system so far)
    /// all pass the tests, and some atom of the system passes
    /// `at_least_atom`. Unlike RDKit, the system starts from every ring
    /// through `start`, and the rings are gone through until none is
    /// added (see the module documentation).
    fn fusedRings(c: Ctx, scratch: Allocator, start: AtomIdx, ignore: []const bool, atom_test: AtomPred, bond_test: BondPred, per_ring_atom: AtomPred, per_ring_bond: BondPred, at_least_atom: AtomPred) Allocator.Error!bool {
        if (atom_test) |t| if (!t(c, start)) return false;
        if (c.rings.atom_ring_count[start] == 0) return false;
        const in_system = try scratch.alloc(bool, c.mol.numAtoms());
        @memset(in_system, false);
        const n_rings = c.rings.numRings();
        // Every ring through the atom; RDKit starts from the first one in
        // its list, which at a spiro atom leaves out the other ring system.
        for (0..n_rings) |r| {
            if (std.mem.indexOfScalar(AtomIdx, c.rings.atom_rings[r], start) == null) continue;
            if (!c.ringPasses(r, start, ignore, atom_test, bond_test, per_ring_atom, per_ring_bond)) return false;
            for (c.rings.atom_rings[r]) |a| in_system[a] = true;
        }
        var added = true;
        while (added) {
            added = false;
            for (0..n_rings) |r| {
                const ring = c.rings.atom_rings[r];
                var new: usize = 0;
                for (ring) |a| new += @intFromBool(!in_system[a]);
                if (new == 0 or ring.len - new < 2) continue;
                if (!c.ringPasses(r, start, ignore, atom_test, bond_test, per_ring_atom, per_ring_bond)) return false;
                for (ring) |a| in_system[a] = true;
                added = true;
            }
        }
        if (at_least_atom) |t| {
            for (in_system, 0..) |in, a| {
                if (in and t(c, @intCast(a))) return true;
            }
            return false;
        }
        return true;
    }
};

/// The final check of a match (RDKit's `genericAtomMatcher`), as a
/// `substructure.Filter`.
pub const Checker = struct {
    mol: *const Mol,
    rings: *const RingInfo,
    query: *const Query,
    groups: []const ?Group,
    arena: std.heap.ArenaAllocator,
    ignore: []bool,

    pub fn init(allocator: Allocator, mol: *const Mol, rings: *const RingInfo, query: *const Query, groups: []const ?Group) Allocator.Error!Checker {
        const ignore = try allocator.alloc(bool, mol.numAtoms());
        return .{ .mol = mol, .rings = rings, .query = query, .groups = groups, .arena = .init(allocator), .ignore = ignore };
    }

    pub fn deinit(self: *Checker) void {
        self.arena.child_allocator.free(self.ignore);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn filter(self: *Checker) substructure.Filter {
        return .{ .context = self, .accept = accept };
    }

    /// Whether every labelled query atom with at most one neighbour has
    /// its group at the target atom it is mapped to.
    pub fn check(self: *Checker, map: []const AtomIdx) Allocator.Error!bool {
        _ = self.arena.reset(.retain_capacity);
        @memset(self.ignore, false);
        for (map) |t| self.ignore[t] = true;
        for (self.groups, 0..) |g, qi| {
            const group = g orelse continue;
            if (qi >= map.len or self.query.pattern.degree(@intCast(qi)) > 1) continue;
            if (!try atomMatches(self.arena.allocator(), self.mol, self.rings, group, map[qi], self.ignore)) return false;
        }
        return true;
    }

    fn accept(context: *anyopaque, map: []const AtomIdx) Allocator.Error!bool {
        const self: *Checker = @ptrCast(@alignCast(context));
        return self.check(map);
    }
};

/// Whether some group is set.
pub fn any(groups: []const ?Group) bool {
    for (groups) |g| {
        if (g != null) return true;
    }
    return false;
}

/// All matches of `query` in `target` (prepared from `mol`) that satisfy
/// the generic groups (`groups[i]` for query atom `i`), as
/// `SubstructMatch` with `useGenericMatchers`. `options.filter` must be
/// null: this sets it.
pub fn allMatches(allocator: Allocator, target: *substructure.Target, mol: *Mol, query: *const Query, groups: []const ?Group, options: substructure.Options) Allocator.Error!substructure.MatchList {
    std.debug.assert(options.filter == null);
    if (!any(groups)) return target.allMatches(allocator, query, options);
    var checker = try Checker.init(allocator, mol, try mol.ringInfo(), query, groups);
    defer checker.deinit();
    const f = checker.filter();
    var opts = options;
    opts.filter = &f;
    return target.allMatches(allocator, query, opts);
}

/// `allMatches` on a molecule.
pub fn matches(allocator: Allocator, mol: *Mol, query: *const Query, groups: []const ?Group, options: substructure.Options) Allocator.Error!substructure.MatchList {
    var target = try substructure.Target.init(allocator, mol);
    defer target.deinit();
    return allMatches(allocator, &target, mol, query, groups, options);
}

const testing = std.testing;
const smarts = @import("smarts.zig");
const root = @import("root.zig");

/// Matches of `*C=O` with group `label` on the dummy, as RDKit's
/// `generic_tests.cpp` builds its CXSMILES queries.
fn countGeneric(label: []const u8, smiles: []const u8) !usize {
    const text = try std.fmt.allocPrint(testing.allocator, "*C=O |${s};;$|", .{label});
    defer testing.allocator.free(text);
    const parts = @import("cxsmiles.zig").split(text);
    var q = try smarts.parse(testing.allocator, parts.smiles, null);
    defer q.deinit();
    const groups = try fromCxBlock(testing.allocator, parts.block.?, q.numAtoms());
    defer testing.allocator.free(groups);
    try prepareQuery(&q, groups);
    var m = try root.parseSmiles(testing.allocator, smiles, .{ .remove_hs = false });
    defer m.deinit();
    var found = try matches(testing.allocator, &m, &q, groups, .{});
    defer found.deinit();
    return found.len();
}

const Case = struct { []const u8, usize };

fn expectGroup(labels: []const []const u8, cases: []const Case) !void {
    for (labels) |label| {
        for (cases) |c| {
            const n = try countGeneric(label, c[0]);
            if (n != c[1]) {
                std.debug.print("{s} on {s}: {d} matches, expected {d}\n", .{ label, c[0], n, c[1] });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "labels" {
    try testing.expectEqual(Group.carboaryl, fromLabel("ARY").?);
    try testing.expectEqual(Group.carboaryl, fromLabel("Carboaryl").?);
    try testing.expectEqual(Group.no_carbon_ring_h, fromLabel("CXH").?);
    try testing.expectEqual(Group.carboaryl, fromAtomLabel("ARY_p").?);
    try testing.expect(fromAtomLabel("G_p") == null);
    try testing.expectEqualStrings("ALK", Group.alkyl.abbreviation());
    try testing.expect(!isLabel("Foo"));
}

// The cases of RDKit's `generic_tests.cpp`.
test "chains" {
    try expectGroup(&.{ "Alkyl", "ALK" }, &.{ .{ "O=CCC", 1 }, .{ "O=CC=C", 0 }, .{ "O=CCC=C", 0 }, .{ "O=CCO", 0 }, .{ "O=CC", 1 }, .{ "O=CC[H]", 1 }, .{ "O=C[H]", 0 }, .{ "O=CC.CC(C=O)C", 2 }, .{ "O=CCC1CC1", 0 } });
    try expectGroup(&.{ "AlkylH", "ALH" }, &.{ .{ "O=CCC", 1 }, .{ "O=CC=C", 0 }, .{ "O=CCC=C", 0 }, .{ "O=CCO", 0 }, .{ "O=CC", 1 }, .{ "O=CC[H]", 1 }, .{ "O=C[H]", 1 }, .{ "O=CC.CC(C=O)C", 2 }, .{ "O=CCC1CC1", 0 } });
    try expectGroup(&.{ "Carboacyclic", "ABC" }, &.{ .{ "O=CC1CC1", 0 }, .{ "O=CCCCC1CCC1", 0 }, .{ "O=CCCCC", 1 }, .{ "O=CC([H])([H])([H])", 1 }, .{ "O=CCCCO", 0 }, .{ "O=C[H]", 0 } });
    try expectGroup(&.{ "Heteroacyclic", "AHC" }, &.{ .{ "O=CC1OC1", 0 }, .{ "O=CCCCC1CCC1", 0 }, .{ "O=CCCCC", 0 }, .{ "O=CCCCO", 1 }, .{ "O=C[H]", 0 } });
    try expectGroup(&.{ "HeteroacyclicH", "AHH" }, &.{ .{ "O=CCCCO", 1 }, .{ "O=C[H]", 1 } });
    try expectGroup(&.{ "Alkoxy", "AOX" }, &.{ .{ "O=CCC", 0 }, .{ "O=COC", 1 }, .{ "O=COC=C", 0 }, .{ "O=COCO", 0 }, .{ "O=CO", 0 }, .{ "O=CO[H]", 0 }, .{ "O=COC1CC1", 0 }, .{ "O=C([H])[H]", 0 } });
    try expectGroup(&.{ "AlkoxyH", "AOH" }, &.{ .{ "O=COC", 1 }, .{ "O=C([H])[H]", 2 } });
}

test "ring systems" {
    try expectGroup(&.{ "Carboaryl", "ARY" }, &.{ .{ "O=CC1CCCCC1", 0 }, .{ "O=Cc1ccccc1", 1 }, .{ "O=CC1=CC=CC2=C1CCCC2", 0 }, .{ "O=Cc1cccnc1", 0 }, .{ "O=CC1=CC=CC2=C1CCNC2", 0 }, .{ "O=C([H])[H]", 0 } });
    try expectGroup(&.{ "CarboarylH", "ARH" }, &.{ .{ "O=Cc1ccccc1", 1 }, .{ "O=C([H])[H]", 2 } });
    try expectGroup(&.{ "Heteroaryl", "HAR" }, &.{ .{ "O=CC1OC1", 0 }, .{ "O=CCC1COC1", 0 }, .{ "O=CC1CCC2C1CNC2", 0 }, .{ "O=Cc1cccc2c1ccnc2", 1 }, .{ "O=Cc1ccccc1", 0 }, .{ "O=Cc1cccnc1", 1 } });
}

test "the filter only sees complete mappings and does not change plain matching" {
    var q = try smarts.parse(testing.allocator, "*C=O", null);
    defer q.deinit();
    var m = try root.parseSmiles(testing.allocator, "CC(=O)c1ccccc1", .{});
    defer m.deinit();
    const groups = [_]?Group{ .carboaryl, null, null };
    var plain = try substructure.allMatches(testing.allocator, &m, &q, .{});
    defer plain.deinit();
    try testing.expectEqual(@as(usize, 2), plain.len());
    var generic = try matches(testing.allocator, &m, &q, &groups, .{});
    defer generic.deinit();
    try testing.expectEqual(@as(usize, 1), generic.len());
    try testing.expectEqual(@as(AtomIdx, 3), generic.get(0)[0]);
}
