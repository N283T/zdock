//! Abbreviations: RDKit's `rdAbbreviations` (`Code/GraphMol/Abbreviations`).
//!
//! An abbreviation is a group such as a methoxy or a nitro group, defined by
//! SMARTS whose first atom is a dummy standing for the rest of the molecule
//! (`*OC`). `condense` replaces each group found by one dummy atom labelled
//! with the abbreviation's name (`Mol.atom_labels`), which CXSMILES writes
//! as `$...$` and `svg.write` draws as text; `label` only reports the
//! groups, as RDKit's `LabelMolAbbreviations` records them as `SUP`
//! substance groups.
//!
//! The definitions and the rules for choosing among overlapping matches
//! are RDKit's: every atom of a group but the dummy keeps its degree and
//! stays out of rings, a group may cover at most `max_coverage` of the
//! molecule's atoms, groups are tried in the order of the list (longest
//! first), and a group is dropped when its attachment atom is itself the
//! first atom of another group. RDKit's substructure search reports a
//! pattern's matches in the order it finds them; zchem takes them sorted by
//! the matched atoms, query atom by query atom, which is the order RDKit's
//! search finds them in for these patterns (the dummy first, then outwards).
//!
//! `CondenseAbbreviationSubstanceGroups` (abbreviations read from a
//! Molfile's `SUP` groups) is not implemented: zchem keeps no substance
//! groups.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const query = @import("query.zig");
const smarts = @import("smarts.zig");
const query_adjust = @import("query_adjust.zig");
const substructure = @import("substructure.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query.Query;

/// RDKit's default abbreviations (`defaultAbbreviations` in
/// `AbbreviationsUtils.cpp`, adapted there from the OSRA superatom list):
/// label, SMARTS without the leading dummy, display label, display label
/// for a bond coming from the right.
pub const default_abbreviations =
    \\CO2Et    C(=O)OCC  CO<sub>2</sub>Et    EtO<sub>2</sub>C
    \\COOEt    C(=O)OCC  CO<sub>2</sub>Et    EtO<sub>2</sub>C
    \\OiBu     OCC(C)C   OiBu     iBuO
    \\nDec     CCCCCCCCCC  nDec
    \\nNon     CCCCCCCCC   nNon
    \\nOct     CCCCCCCC    nOct
    \\nHept    CCCCCCC     nHept
    \\nHex     CCCCCC      nHex
    \\nPent    CCCCC       nPent
    \\iPent    C(C)CCC     iPent
    \\tBu      C(C)(C)C    tBu
    \\iBu      C(C)CC      iBu
    \\nBu      CCCC        nBu
    \\iPr      C(C)C       iPr
    \\nPr      CCC         nPr
    \\Et       CC          Et
    \\NCF3     NC(F)(F)F NCF<sub>3</sub>     F<sub>3</sub>CN
    \\CF3      C(F)(F)F  CF<sub>3</sub>      F<sub>3</sub>C
    \\CCl3     C(Cl)(Cl)Cl CCl<sub>3</sub>     Cl<sub>3</sub>C
    \\CN       C#N       CN       NC
    \\NC       [N+]#[C-] NC       CN
    \\N(OH)CH3 N([OH])C    N(OH)CH<sub>3</sub> CH<sub>3</sub>(OH)N
    \\NO2      [N+](=O)[O-]  NO<sub>2</sub>      O<sub>2</sub>N
    \\NO       N=O   NO       ON
    \\SO3H     S(=O)(=O)[OH] SO<sub>3</sub>H     HO<sub>3</sub>S
    \\CO2H     C(=O)[OH] CO<sub>2</sub>H     HO<sub>2</sub>C
    \\COOH     C(=O)[OH] COOH     HOOC
    \\OEt      OCC   OEt      EtO
    \\OAc      OC(=O)C   OAc      AcO
    \\NHAc     NC(=O)C   NHAc     AcNH
    \\Ac       C(=O)C    Ac
    \\CHO      C=O   CHO      OHC
    \\NMe      NC    NMe      MeN
    \\SMe      SC    SMe      MeS
    \\OMe      OC    OMe      MeO
    \\CO2-     C(=O)[O-]   COO<sup>-</sup>     <sup>-</sup>OOC
    \\COO-     C(=O)[O-]   COO<sup>-</sup>     <sup>-</sup>OOC
;

/// RDKit's default linkers (`defaultLinkers`): groups between two
/// attachment points.
pub const default_linkers =
    \\PEG6  *OCCOCCOCCOCCOCCOCC* PEG6
    \\PEG5  *OCCOCCOCCOCCOCC* PEG5
    \\PEG4  *OCCOCCOCCOCC* PEG4
    \\PEG3  *OCCOCCOCC* PEG3
    \\Dec   *CCCCCCCCCC*
    \\Non   *CCCCCCCCC*
    \\Oct   *CCCCCCCC*
    \\Hept  *CCCCCCC*
;

pub const Definition = struct {
    label: []const u8,
    display_label: []const u8 = "",
    display_label_w: []const u8 = "",
    smarts: []const u8,
    /// The pattern, its atom 0 the attachment point.
    query: Query,
    /// `*` written in the SMARTS (the leading one included), less those
    /// removed from a linker: what does not count towards the coverage.
    num_dummies: u32,
};

/// A list of definitions, owning their patterns and text.
pub const Definitions = struct {
    allocator: Allocator,
    items: []Definition,

    pub fn deinit(self: *Definitions) void {
        for (self.items) |*d| d.query.deinit();
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

pub const ParseError = smarts.ParseError;

/// Reads definitions, one per line: `label SMARTS [displayLabel
/// [displayLabelW]]` (RDKit's `parseAbbreviations`). A leading `*` is added
/// to the SMARTS when it has none. With `remove_extra_dummies` (linkers)
/// the dummies after the first are removed once the pattern is adjusted,
/// and with `allow_connection_to_dummies` the attachment may be a dummy of
/// the molecule. Lines whose SMARTS does not parse or that have fewer than
/// two atoms are skipped, as RDKit skips them. `text` must outlive the
/// result, which points into it.
pub fn parseDefinitions(allocator: Allocator, text: []const u8, remove_extra_dummies: bool, allow_connection_to_dummies: bool) Allocator.Error!Definitions {
    var list: std.ArrayList(Definition) = .empty;
    errdefer {
        for (list.items) |*d| d.query.deinit();
        list.deinit(allocator);
    }
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeAny(u8, line, " \t\r");
        const name = fields.next() orelse continue;
        const pattern = fields.next() orelse continue;
        const display = fields.next() orelse "";
        const display_w = fields.next() orelse "";
        const q = (try makeQuery(allocator, pattern, remove_extra_dummies, allow_connection_to_dummies)) orelse continue;
        try list.append(allocator, .{
            .label = name,
            .display_label = display,
            .display_label_w = display_w,
            .smarts = pattern,
            .query = q.query,
            .num_dummies = q.num_dummies,
        });
    }
    return .{ .allocator = allocator, .items = try list.toOwnedSlice(allocator) };
}

/// RDKit's `GetDefaultAbbreviations`.
pub fn defaultAbbreviations(allocator: Allocator) Allocator.Error!Definitions {
    return parseDefinitions(allocator, default_abbreviations, false, false);
}

/// RDKit's `GetDefaultLinkers`.
pub fn defaultLinkers(allocator: Allocator) Allocator.Error!Definitions {
    return parseDefinitions(allocator, default_linkers, true, true);
}

/// The pattern of a definition (RDKit's `createAbbreviationMol`): the
/// SMARTS behind a dummy, every other atom with its degree and ring count
/// fixed, the dummy not matching a dummy.
fn makeQuery(allocator: Allocator, pattern: []const u8, remove_extra_dummies: bool, allow_connection_to_dummies: bool) Allocator.Error!?struct { query: Query, num_dummies: u32 } {
    const text = if (pattern.len > 0 and pattern[0] == '*')
        try allocator.dupe(u8, pattern)
    else
        try std.mem.concat(allocator, u8, &.{ "*", pattern });
    defer allocator.free(text);
    var parsed = smarts.parse(allocator, text, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidSmarts => return null,
    };
    defer parsed.deinit();
    if (parsed.numAtoms() < 2) return null;

    var num_dummies: u32 = @intCast(std.mem.count(u8, text, "*"));
    const n = parsed.numAtoms();
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    @memset(keep, true);
    if (remove_extra_dummies) {
        for (parsed.pattern.atoms[1..], 1..) |qa, i| {
            if (parsed.atom_exprs[qa.expr] == .any) {
                keep[i] = false;
                num_dummies -= 1;
            }
        }
    }
    var adjusted = try query_adjust.adjustQueryKeeping(allocator, &parsed, .{
        .adjust_degree = true,
        .adjust_degree_flags = query_adjust.ignore_dummies,
        .adjust_ring_count = true,
        .adjust_ring_count_flags = query_adjust.ignore_dummies,
    }, keep);
    if (allow_connection_to_dummies) return .{ .query = adjusted, .num_dummies = num_dummies };

    // The attachment point is not a dummy: `& !#0` on atom 0.
    defer adjusted.deinit();
    var b = try query.Builder.init(allocator);
    errdefer b.deinit();
    const a = b.allocator;
    try b.atom_exprs.appendSlice(a, adjusted.atom_exprs);
    try b.bond_exprs.appendSlice(a, adjusted.bond_exprs);
    var g: query.GraphBuilder = .{};
    for (adjusted.pattern.atoms, 0..) |qa, i| {
        var copy = qa;
        if (i == 0) {
            const not_dummy = try b.atomExpr(.{ .not = try b.atomExpr(.{ .element = 0 }) });
            copy.expr = try b.atomBoth(qa.expr, not_dummy);
        }
        _ = try g.addAtom(&b, copy);
    }
    for (adjusted.pattern.bonds) |bond| _ = try g.addBond(&b, bond);
    // Recursive environments point into `adjusted`, which goes away.
    for (adjusted.recursive) |r| _ = try b.addRecursive(try query_adjust.copyPattern(a, &r));
    const p = try g.finish(&b, false);
    var out = b.finish(p);
    out.uses_hybridization = adjusted.uses_hybridization;
    return .{ .query = out, .num_dummies = num_dummies };
}

/// One group found: `atoms[k]` is the molecule's atom matched by pattern
/// atom k, `atoms[0]` the atom the group hangs from, `atoms[1]` the one that
/// becomes the labelled dummy.
pub const Match = struct {
    definition: usize,
    atoms: []AtomIdx,
};

pub const Matches = struct {
    allocator: Allocator,
    items: []Match,

    pub fn deinit(self: *Matches) void {
        for (self.items) |m| self.allocator.free(m.atoms);
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

/// RDKit's `findApplicableAbbreviationMatches`: the groups that `condense`
/// would replace, at most `max_coverage` of the atoms each (0 for no
/// limit; RDKit's default is 0.4).
pub fn findApplicableMatches(allocator: Allocator, mol: *Mol, defs: []const Definition, max_coverage: f64) Allocator.Error!Matches {
    var result: std.ArrayList(Match) = .empty;
    errdefer {
        for (result.items) |m| allocator.free(m.atoms);
        result.deinit(allocator);
    }
    const n = mol.numAtoms();
    if (n == 0 or defs.len == 0) return .{ .allocator = allocator, .items = try result.toOwnedSlice(allocator) };

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const first_atom = try arena.alloc(bool, n);
    const covered = try arena.alloc(bool, n);
    @memset(first_atom, false);
    @memset(covered, false);
    var tentative: std.ArrayList(Match) = .empty;

    var target = try substructure.Target.init(arena, mol);
    defer target.deinit();
    for (defs, 0..) |*def, di| {
        if (max_coverage > 0) {
            const size: f64 = @floatFromInt(def.query.numAtoms() - def.num_dummies);
            if (size / @as(f64, @floatFromInt(n)) >= max_coverage) continue;
        }
        var all = try target.allMatches(arena, &def.query, .{ .uniquify = false, .max_matches = 100_000 });
        const width = all.width;
        const order = try arena.alloc(usize, all.len());
        for (order, 0..) |*o, i| o.* = i;
        const Ctx = struct {
            list: *const substructure.MatchList,
            fn lessThan(c: @This(), x: usize, y: usize) bool {
                return std.mem.order(AtomIdx, c.list.get(x), c.list.get(y)) == .lt;
            }
        };
        std.mem.sort(usize, order, Ctx{ .list = &all }, Ctx.lessThan);
        // One mapping per set of atoms, the first in that order.
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        const sorted = try arena.alloc(AtomIdx, width);
        for (order) |oi| {
            const match = all.get(oi);
            @memcpy(sorted, match);
            std.mem.sort(AtomIdx, sorted, {}, std.sort.asc(AtomIdx));
            const gop = try seen.getOrPut(arena, std.mem.sliceAsBytes(sorted));
            if (gop.found_existing) continue;
            gop.key_ptr.* = try arena.dupe(u8, std.mem.sliceAsBytes(sorted));

            if (first_atom[match[1]] or covered[match[1]]) continue;
            var keep = true;
            for (match[2..]) |a| {
                if (covered[a]) {
                    keep = false;
                    break;
                }
            }
            if (!keep) continue;
            for (match[1..]) |a| covered[a] = true;
            first_atom[match[1]] = true;
            if (!first_atom[match[0]]) try tentative.append(arena, .{ .definition = di, .atoms = try arena.dupe(AtomIdx, match) });
        }
    }
    for (tentative.items) |m| {
        // Dropped when the atom it hangs from became a group of its own.
        if (first_atom[m.atoms[0]]) continue;
        try result.ensureUnusedCapacity(allocator, 1);
        result.appendAssumeCapacity(.{ .definition = m.definition, .atoms = try allocator.dupe(AtomIdx, m.atoms) });
    }
    return .{ .allocator = allocator, .items = try result.toOwnedSlice(allocator) };
}

/// RDKit's `applyMatches`: each group's second atom becomes a dummy atom
/// labelled with the abbreviation, the rest of the group is removed. Atoms
/// are renumbered; their order is kept.
pub fn applyMatches(mol: *Mol, defs: []const Definition, matches: []const Match) Allocator.Error!void {
    const allocator = mol.allocator;
    const n = mol.numAtoms();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    @memset(remove, false);
    for (matches) |m| {
        const connect = m.atoms[1];
        const a = &mol.atoms.items[connect];
        a.atomic_num = 0;
        a.formal_charge = 0;
        a.isotope = 0;
        a.is_aromatic = false;
        // Bracket hydrogens stay (`[NH2+]` becomes `[*H2]`), as in RDKit;
        // a chiral tag has nothing left to describe. (RDKit keeps the tag,
        // and its writer then leaves out the hydrogens of the dummy.)
        a.chiral_tag = .none;
        a.nontet = .none;
        a.implicit_hs = 0;
        a.no_implicit = true;
        try mol.setAtomLabel(connect, defs[m.definition].label);
        const pattern = &defs[m.definition].query.pattern;
        for (m.atoms[2..], 2..) |r, k| {
            remove[r] = true;
            // An atom with more neighbours than its pattern atom (the end
            // of a linker, whose far dummy was removed from the pattern):
            // its neighbours outside the group are bonded to the dummy.
            if (mol.degree(r) <= pattern.degree(@intCast(k))) continue;
            var outside: std.ArrayList(AtomIdx) = .empty;
            defer outside.deinit(allocator);
            for (mol.bondsOf(r)) |bi| {
                const nbr = mol.neighbor(r, bi);
                if (std.mem.indexOfScalar(AtomIdx, m.atoms, nbr) == null) try outside.append(allocator, nbr);
            }
            for (outside.items) |nbr| {
                if (mol.bondBetween(nbr, connect) == null) _ = try mol.addBond(nbr, connect, .single);
            }
        }
    }
    try removeAtoms(mol, remove);
}

/// Rebuilds `mol` without the atoms marked in `remove`, keeping the order of
/// the others and of their bonds.
fn removeAtoms(mol: *Mol, remove: []const bool) Allocator.Error!void {
    const allocator = mol.allocator;
    const n = mol.numAtoms();
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(AtomIdx, n);
    defer allocator.free(map);
    for (mol.atoms.items, 0..) |a, i| {
        map[i] = if (remove[i]) mol_mod.removed_atom else try out.addAtom(a);
    }
    for (mol.bonds.items) |b| {
        if (remove[b.begin] or remove[b.end]) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        var copy = b;
        copy.begin = map[b.begin];
        copy.end = map[b.end];
        if (b.stereo != .none) {
            const r0 = map[b.stereo_atoms[0]];
            const r1 = map[b.stereo_atoms[1]];
            if (r0 == mol_mod.removed_atom or r1 == mol_mod.removed_atom) copy.stereo = .none else copy.stereo_atoms = .{ r0, r1 };
        }
        out.bonds.items[nb] = copy;
    }
    // The dummy of a condensed group keeps its atom's place.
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
    std.mem.swap(std.ArrayList(mol_mod.StereoGroup), &out.stereo_groups, &mol.stereo_groups);
    try out.remapStereoGroups(map);
    std.mem.swap(std.ArrayList(Mol.AtomLabel), &out.atom_labels, &mol.atom_labels);
    out.remapAtomLabels(map);
    mol.deinit();
    mol.* = out;
}

/// RDKit's `CondenseMolAbbreviations`: finds the groups and replaces them by
/// labelled dummy atoms.
pub fn condense(allocator: Allocator, mol: *Mol, defs: []const Definition, max_coverage: f64) Allocator.Error!void {
    var matches = try findApplicableMatches(allocator, mol, defs, max_coverage);
    defer matches.deinit();
    try applyMatches(mol, defs, matches.items);
    // A centre or double bond left with two dummy atoms as equal neighbours
    // is no longer stereo. RDKit keeps the marks on the molecule but its
    // SMILES writer drops them; zchem drops them here (labels do not take
    // part in ranking).
    if (matches.items.len != 0) try stereo.cleanup(allocator, mol);
}

/// What RDKit's `LabelMolAbbreviations` records as a `SUP` substance group.
pub const Label = struct {
    label: []const u8,
    /// The atoms of the group, in pattern order (the attachment atom left
    /// out).
    atoms: []AtomIdx,
    /// The bond from the group to the rest of the molecule.
    bond: BondIdx,
    /// The atom of the rest of the molecule the group hangs from.
    attached_to: AtomIdx,
};

pub const Labels = struct {
    allocator: Allocator,
    items: []Label,

    pub fn deinit(self: *Labels) void {
        for (self.items) |l| self.allocator.free(l.atoms);
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

/// RDKit's `LabelMolAbbreviations`: the groups `condense` would replace,
/// without changing the molecule.
pub fn label(allocator: Allocator, mol: *Mol, defs: []const Definition, max_coverage: f64) Allocator.Error!Labels {
    var matches = try findApplicableMatches(allocator, mol, defs, max_coverage);
    defer matches.deinit();
    var out: std.ArrayList(Label) = .empty;
    errdefer {
        for (out.items) |l| allocator.free(l.atoms);
        out.deinit(allocator);
    }
    for (matches.items) |m| {
        try out.ensureUnusedCapacity(allocator, 1);
        out.appendAssumeCapacity(.{
            .label = defs[m.definition].label,
            .atoms = try allocator.dupe(AtomIdx, m.atoms[1..]),
            .bond = mol.bondBetween(m.atoms[0], m.atoms[1]).?,
            .attached_to = m.atoms[0],
        });
    }
    return .{ .allocator = allocator, .items = try out.toOwnedSlice(allocator) };
}

const testing = std.testing;

fn expectCondensed(smiles: []const u8, linkers: bool, expected: []const u8) !void {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var defs = if (linkers) try defaultLinkers(testing.allocator) else try defaultAbbreviations(testing.allocator);
    defer defs.deinit();
    try condense(testing.allocator, &m, defs.items, 0.4);
    const out = try root.writeSmiles(testing.allocator, &m, .{ .canonical = false, .cx = true });
    defer testing.allocator.free(out);
    testing.expectEqualStrings(expected, out) catch |err| {
        std.debug.print("input: {s}\n", .{smiles});
        return err;
    };
}

test "default abbreviations" {
    var defs = try defaultAbbreviations(testing.allocator);
    defer defs.deinit();
    try testing.expectEqual(@as(usize, 37), defs.items.len);
    var linkers = try defaultLinkers(testing.allocator);
    defer linkers.deinit();
    try testing.expectEqual(@as(usize, 8), linkers.items.len);
    // The far dummy of a linker is gone.
    try testing.expectEqual(@as(u32, 8), linkers.items[7].query.numAtoms());
    try testing.expectEqual(@as(u32, 1), linkers.items[7].num_dummies);
}

test "condensed groups become labelled dummies" {
    // RDKit: *c1ccc(*)c(*)c1 |$CO2H;;;;;OMe;;Et;$| for the same molecule.
    try expectCondensed("COc1ccc(C(=O)O)cc1CC", false, "*c1ccc(*)cc1* |$OMe;;;;;CO2H;;;Et$|");
    try expectCondensed("CC(C)(C)c1ccccc1OC", false, "*c1ccccc1* |$tBu;;;;;;;OMe$|");
    // Too large a part of the molecule.
    try expectCondensed("COC", false, "COC");
    try expectCondensed("CCCCCCCCCCOCCOCCOCCOc1ccccc1", true, "C**Oc1ccccc1 |$;Non;PEG3;;;;;;;$|");
}

test "labels" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "CCOC(=O)c1ccccc1[N+](=O)[O-]", .{});
    defer m.deinit();
    var defs = try defaultAbbreviations(testing.allocator);
    defer defs.deinit();
    var labels = try label(testing.allocator, &m, defs.items, 0.4);
    defer labels.deinit();
    try testing.expectEqual(@as(usize, 2), labels.items.len);
    try testing.expectEqualStrings("CO2Et", labels.items[0].label);
    try testing.expectEqualSlices(AtomIdx, &.{ 3, 4, 2, 1, 0 }, labels.items[0].atoms);
    try testing.expectEqualStrings("NO2", labels.items[1].label);
    try testing.expectEqualSlices(AtomIdx, &.{ 11, 12, 13 }, labels.items[1].atoms);
}
