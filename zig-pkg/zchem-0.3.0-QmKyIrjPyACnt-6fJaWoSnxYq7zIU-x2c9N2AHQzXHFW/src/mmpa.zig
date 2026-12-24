//! Matched molecular pair fragmentation: RDKit's `rdMMPA.FragmentMol`
//! (`Code/GraphMol/MMPA/MMPA.cpp`).
//!
//! Every bond matched by a cut pattern (by default an acyclic single bond
//! from an uncharged carbon that has no double or triple bond to a
//! heteroatom) is a candidate cut. Each set of one to `max_cuts` candidate
//! bonds is cut, both ends of a cut bond getting a dummy atom with the same
//! label:
//!
//! - one cut gives no core and the two pieces as side chains
//!   (`C[*:1].c1ccccc1[*:1]`);
//! - two or more cuts give the core (the piece with the most attachment
//!   points) and the side chains (the pieces with one); a set of three cuts
//!   counts only if some piece carries `max_cuts` attachment points.
//!
//! Results that are the same up to their labels are reported once. RDKit
//! compares only the pieces (by a hash), so two cut sets that give the same
//! pieces joined differently (the acyl group on CF2 or on CF in
//! `CC(=O)C(F)(F)C(F)(F)F` with two fluorines cut) count as one there, and
//! which one it keeps depends on the atom order; here both are kept. Labels
//! are numbered 1, 2, ... in the order of the side chains' canonical SMILES
//! and the core takes the same numbers, as RDKit does with its own
//! canonical order; so a result can carry its labels in a different order
//! than RDKit's (`[*:1]`/`[*:2]` swapped on core and chains alike).
//! Dummy atoms of the input keep their map numbers, and the cut labels
//! start above the largest of them (`[*:2]C` gives `C[*:3].[*:2][*:3]`;
//! RDKit relabels input dummies as if they were cut points). See
//! "Matched molecular pairs" in `docs/rdkit-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const smiles_writer = @import("smiles_writer.zig");
const rgroup = @import("rgroup.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;

pub const Error = Allocator.Error;

/// RDKit's default cut pattern.
pub const default_pattern = "[#6+0;!$(*=,#[!#6])]!@!=!#[*]";

pub const Options = struct {
    min_cuts: u32 = 1,
    max_cuts: u32 = 3,
    /// No fragmentation at all when the pattern matches more bonds.
    max_cut_bonds: u32 = 20,
    /// Cut pattern (two atoms and the bond between them); null for
    /// `default_pattern`.
    pattern: ?*const Query = null,
};

/// One fragmentation: the core (null for a single cut) and the side
/// chains, as SMILES with the attachment points as `[*:n]`.
pub const Fragmentation = struct {
    core: ?[]const u8,
    chains: []const u8,
};

pub const Result = struct {
    arena: std.heap.ArenaAllocator,
    items: []Fragmentation,

    pub fn deinit(self: *Result) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Fragments a sanitized molecule. The fragmentations come in the order of
/// the cut sets (bonds in the order of the pattern matches, smaller sets
/// first within each prefix), duplicates removed.
pub fn fragmentMol(allocator: Allocator, mol: *Mol, options: Options) Error!Result {
    std.debug.assert(options.min_cuts >= 1 and options.min_cuts <= options.max_cuts);
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var own_pattern: ?Query = null;
    defer if (own_pattern) |*p| p.deinit();
    const pattern = options.pattern orelse blk: {
        own_pattern = smarts.parse(allocator, default_pattern, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        break :blk &own_pattern.?;
    };

    var matches = try substructure.allMatches(allocator, mol, pattern, .{});
    defer matches.deinit();
    var bonds: std.ArrayList(BondIdx) = .empty;
    defer bonds.deinit(allocator);
    for (0..matches.len()) |k| {
        const m = matches.get(k);
        const bi = mol.bondBetween(m[0], m[1]) orelse continue;
        if (std.mem.indexOfScalar(BondIdx, bonds.items, bi) == null) try bonds.append(allocator, bi);
    }
    var out: std.ArrayList(Fragmentation) = .empty;
    if (bonds.items.len == 0 or bonds.items.len > options.max_cut_bonds) {
        return .{ .arena = arena, .items = out.items };
    }
    // Canonical order of the candidate bonds, so that which of two equal
    // results comes first does not depend on the atom order.
    const ranks = try rgroup.canonicalRanks(allocator, mol);
    defer allocator.free(ranks);
    std.mem.sort(BondIdx, bonds.items, BondOrderCtx{ .mol = mol, .ranks = ranks }, BondOrderCtx.less);

    // Dummy atoms of the input keep their map numbers; the cut labels are
    // numbered above the largest of them, so the two cannot be confused.
    var label_offset: u32 = 0;
    for (mol.atoms.items) |at| {
        if (at.atomic_num == 0) label_offset = @max(label_offset, at.atom_map);
    }
    if (label_offset > std.math.maxInt(u32) - 16) return .{ .arena = arena, .items = out.items };

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(allocator);
    // What one cut set takes, dropped before the next; results and keys
    // are copied to `a`.
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    var state: State = .{
        .allocator = allocator,
        .scratch = &scratch,
        .arena = a,
        .mol = mol,
        .options = options,
        .bonds = bonds.items,
        .out = &out,
        .seen = &seen,
        .label_offset = label_offset,
    };
    try state.cuts(0);
    return .{ .arena = arena, .items = out.items };
}

const BondOrderCtx = struct {
    mol: *const Mol,
    ranks: []const u32,

    fn key(self: BondOrderCtx, bi: BondIdx) [2]u32 {
        const b = self.mol.bonds.items[bi];
        const x = self.ranks[b.begin];
        const y = self.ranks[b.end];
        return .{ @min(x, y), @max(x, y) };
    }

    fn less(self: BondOrderCtx, a: BondIdx, b: BondIdx) bool {
        const ka = self.key(a);
        const kb = self.key(b);
        return ka[0] < kb[0] or (ka[0] == kb[0] and ka[1] < kb[1]);
    }
};

const State = struct {
    allocator: Allocator,
    scratch: *std.heap.ArenaAllocator,
    arena: Allocator,
    mol: *Mol,
    options: Options,
    bonds: []const BondIdx,
    out: *std.ArrayList(Fragmentation),
    seen: *std.StringHashMapUnmanaged(void),
    selected: [16]BondIdx = undefined,
    n_selected: usize = 0,
    /// Cut labels are `label_offset + 1`, ...: above the map numbers of
    /// the input's own dummy atoms.
    label_offset: u32 = 0,

    /// RDKit's `processCuts`.
    fn cuts(self: *State, start: usize) Error!void {
        const max = @min(self.options.max_cuts, self.selected.len);
        for (start..self.bonds.len) |x| {
            self.selected[self.n_selected] = self.bonds[x];
            self.n_selected += 1;
            if (self.n_selected >= self.options.min_cuts) try self.addResult();
            if (self.n_selected < max) try self.cuts(x + 1);
            self.n_selected -= 1;
        }
    }

    /// RDKit's `addResult`.
    fn addResult(self: *State) Error!void {
        _ = self.scratch.reset(.retain_capacity);
        const allocator = self.scratch.allocator();
        const mol = self.mol;
        const selected = self.selected[0..self.n_selected];
        const n = mol.numAtoms();

        const keep = try allocator.alloc(bool, n);
        defer allocator.free(keep);
        @memset(keep, true);
        const drop = try allocator.alloc(bool, mol.numBonds());
        defer allocator.free(drop);
        @memset(drop, false);
        var cut_list: std.ArrayList(rgroup.Cut) = .empty;
        defer cut_list.deinit(allocator);
        for (selected, 1..) |bi, label| {
            drop[bi] = true;
            const b = mol.bonds.items[bi];
            const dummy: mol_mod.Atom = .{ .atomic_num = 0, .atom_map = self.label_offset + @as(u32, @intCast(label)) };
            try cut_list.append(allocator, .{ .bond = bi, .atom = b.begin, .dummy = dummy });
            try cut_list.append(allocator, .{ .bond = bi, .atom = b.end, .dummy = dummy });
        }
        var edited = try rgroup.extract(allocator, mol, keep, drop, cut_list.items);
        defer edited.deinit();
        const frag = &edited.mol;
        try rgroup.finish(allocator, frag);

        const comp = try rgroup.components(allocator, frag);
        defer allocator.free(comp);
        var n_frags: u32 = 0;
        for (comp) |c| n_frags = @max(n_frags, c + 1);
        // Attachment points per piece.
        const attachments = try allocator.alloc(u32, n_frags);
        defer allocator.free(attachments);
        @memset(attachments, 0);
        for (edited.dummies) |d| attachments[comp[d]] += 1;

        var core_frag: ?u32 = null;
        if (selected.len >= 2) {
            if (selected.len >= 3) {
                var valid = false;
                for (attachments) |c| valid = valid or c >= self.options.max_cuts;
                if (!valid) return;
            }
            var max_attachments: u32 = 0;
            for (attachments, 0..) |c, f| {
                max_attachments = @max(max_attachments, c);
                if (c != 1 and c >= max_attachments) core_frag = @intCast(f);
            }
        }

        // The side chains (pieces with one attachment point; with one cut,
        // both pieces) and the core as separate molecules.
        const in_chains = try allocator.alloc(bool, frag.numAtoms());
        defer allocator.free(in_chains);
        const in_core = try allocator.alloc(bool, frag.numAtoms());
        defer allocator.free(in_core);
        for (comp, in_chains, in_core) |c, *ch, *co| {
            ch.* = selected.len == 1 or attachments[c] == 1;
            co.* = core_frag != null and c == core_frag.?;
        }
        var chains_edit = try rgroup.extract(allocator, frag, in_chains, null, &.{});
        defer chains_edit.deinit();
        var core_edit: ?rgroup.Edited = if (core_frag != null) try rgroup.extract(allocator, frag, in_core, null, &.{}) else null;
        defer if (core_edit) |*c| c.deinit();

        // Labels in the order of the side chains' canonical SMILES.
        var group: [17]u32 = undefined;
        const off = self.label_offset;
        const relabel = try chainOrder(allocator, &chains_edit.mol, selected.len, off, group[0 .. selected.len + 1]);
        defer allocator.free(relabel);

        // Duplicates: the same pieces joined the same way, whatever the
        // labels. (RDKit compares the pieces only, which also merges
        // results that join them differently, keeping the one found
        // first.)
        var key: std.ArrayList(u8) = .empty;
        defer key.deinit(allocator);
        {
            const chains_plain = try withoutMaps(allocator, &chains_edit.mol, off);
            defer allocator.free(chains_plain);
            try key.appendSlice(allocator, chains_plain);
            try key.append(allocator, '|');
            if (core_edit) |*c| {
                var copy = try c.mol.clone(allocator);
                defer copy.deinit();
                for (copy.atoms.items) |*at| {
                    if (at.atomic_num == 0 and at.atom_map > off) {
                        at.isotope = @intCast(group[at.atom_map - off]);
                        at.atom_map = 0;
                    }
                }
                const core_plain = try smiles_writer.write(allocator, &copy, .{});
                defer allocator.free(core_plain);
                try key.appendSlice(allocator, core_plain);
            }
        }
        if (self.seen.contains(key.items)) return;
        try self.seen.put(self.allocator, try self.arena.dupe(u8, key.items), {});

        for (chains_edit.mol.atoms.items) |*at| {
            if (at.atomic_num == 0 and at.atom_map > off) at.atom_map = off + relabel[at.atom_map - off];
        }
        if (core_edit) |*c| {
            for (c.mol.atoms.items) |*at| {
                if (at.atomic_num == 0 and at.atom_map > off) at.atom_map = off + relabel[at.atom_map - off];
            }
        }
        const chains_text = try self.arena.dupe(u8, try smiles_writer.write(allocator, &chains_edit.mol, .{}));
        const core_text: ?[]const u8 = if (core_edit) |*c| try self.arena.dupe(u8, try smiles_writer.write(allocator, &c.mol, .{})) else null;
        try self.out.append(self.arena, .{ .core = core_text, .chains = chains_text });
    }
};

/// Canonical SMILES with the cut labels (map numbers above `off`) of
/// dummies cleared.
fn withoutMaps(allocator: Allocator, m: *const Mol, off: u32) Error![]u8 {
    var copy = try m.clone(allocator);
    defer copy.deinit();
    for (copy.atoms.items) |*at| {
        if (at.atomic_num == 0 and at.atom_map > off) at.atom_map = 0;
    }
    return smiles_writer.write(allocator, &copy, .{});
}

/// New label of each old label (index = old label): side chains ordered by
/// their canonical SMILES without labels, then by their labels, numbered
/// from 1 as they come. Labels are cut labels less `off`; map numbers up
/// to `off` belong to the input's dummies and are left alone.
fn chainOrder(allocator: Allocator, chains: *const Mol, n_labels: usize, off: u32, group: []u32) Error![]u32 {
    const map = try allocator.alloc(u32, n_labels + 1);
    @memset(map, 0);
    const comp = try rgroup.components(allocator, chains);
    defer allocator.free(comp);
    var n_frags: u32 = 0;
    for (comp) |c| n_frags = @max(n_frags, c + 1);
    const Piece = struct { text: []u8, label: u32 };
    const pieces = try allocator.alloc(Piece, n_frags);
    defer {
        for (pieces) |p| allocator.free(p.text);
        allocator.free(pieces);
    }
    const keep = try allocator.alloc(bool, chains.numAtoms());
    defer allocator.free(keep);
    for (pieces, 0..) |*p, f| {
        for (comp, keep) |c, *k| k.* = c == f;
        var e = try rgroup.extract(allocator, chains, keep, null, &.{});
        defer e.deinit();
        var label: u32 = std.math.maxInt(u32);
        for (e.mol.atoms.items) |*at| {
            if (at.atomic_num == 0 and at.atom_map > off) {
                label = @min(label, at.atom_map - off);
                at.atom_map = 0;
            }
        }
        p.* = .{ .text = try smiles_writer.write(allocator, &e.mol, .{}), .label = label };
    }
    std.mem.sort(Piece, pieces, {}, struct {
        fn less(_: void, x: Piece, y: Piece) bool {
            const o = std.mem.order(u8, x.text, y.text);
            if (o != .eq) return o == .lt;
            return x.label < y.label;
        }
    }.less);
    @memset(group, 0);
    var n_groups: u32 = 0;
    for (pieces, 0..) |p, i| {
        if (i == 0 or !std.mem.eql(u8, p.text, pieces[i - 1].text)) n_groups += 1;
        if (p.label <= n_labels) group[p.label] = n_groups;
    }
    var next: u32 = 0;
    for (pieces) |p| {
        if (p.label > n_labels or map[p.label] != 0) continue;
        next += 1;
        map[p.label] = next;
    }
    // Labels on no side chain (cannot happen with a valid result).
    for (map[1..]) |*m| {
        if (m.* == 0) {
            next += 1;
            m.* = next;
        }
    }
    return map;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

/// zchem's canonical SMILES of `text` with every atom map cleared.
fn unlabelled(text: []const u8) ![]u8 {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, text, .{});
    defer m.deinit();
    for (m.atoms.items) |*at| at.atom_map = 0;
    return smiles_writer.write(a, &m, .{});
}

/// Compares with RDKit's results, labels erased (they follow each
/// toolkit's canonical order).
fn expectFragments(smiles: []const u8, want: []const [2][]const u8) !void {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, smiles, .{});
    defer m.deinit();
    var res = try fragmentMol(a, &m, .{});
    defer res.deinit();
    errdefer for (res.items) |f| std.debug.print("{s} {s}\n", .{ f.core orelse "", f.chains });
    try testing.expectEqual(want.len, res.items.len);
    const used = try a.alloc(bool, res.items.len);
    defer a.free(used);
    @memset(used, false);
    for (want) |w| {
        const wc: ?[]u8 = if (w[0].len == 0) null else try unlabelled(w[0]);
        defer if (wc) |t| a.free(t);
        const ws = try unlabelled(w[1]);
        defer a.free(ws);
        var found = false;
        for (res.items, used) |f, *u| {
            if (u.*) continue;
            if ((f.core == null) != (wc == null)) continue;
            if (f.core) |c| {
                const t = try unlabelled(c);
                defer a.free(t);
                if (!std.mem.eql(u8, t, wc.?)) continue;
            }
            const t = try unlabelled(f.chains);
            defer a.free(t);
            if (!std.mem.eql(u8, t, ws)) continue;
            u.* = true;
            found = true;
            break;
        }
        errdefer std.debug.print("missing {s} {s}\n", .{ w[0], w[1] });
        try testing.expect(found);
    }
}

// RDKit 2026.09.2: rdMMPA.FragmentMol(mol, resultsAsMols=False).
test "matched molecular pair fragmentation" {
    try expectFragments("CCc1ccccc1", &.{
        .{ "", "C[*:1].c1ccc(C[*:1])cc1" },
        .{ "C([*:1])[*:2]", "C[*:1].c1ccc([*:2])cc1" },
        .{ "", "CC[*:1].c1ccc([*:1])cc1" },
    });
    try expectFragments("CC(=O)O", &.{
        .{ "", "C[*:1].O=C(O)[*:1]" },
    });
    try expectFragments("CNC(C)C", &.{
        .{ "", "CC(C)N[*:1].C[*:1]" },
        .{ "N([*:1])[*:2]", "CC(C)[*:2].C[*:1]" },
        .{ "CC(N[*:1])[*:2]", "C[*:1].C[*:2]" },
        .{ "N(C([*:2])[*:3])[*:1]", "C[*:1].C[*:2].C[*:3]" },
        .{ "", "CC(C)[*:1].CN[*:1]" },
        .{ "CC([*:1])[*:2]", "CN[*:2].C[*:1]" },
        .{ "C([*:1])([*:2])[*:3]", "CN[*:3].C[*:1].C[*:2]" },
        .{ "", "CNC(C)[*:1].C[*:1]" },
        .{ "CNC([*:1])[*:2]", "C[*:1].C[*:2]" },
    });
    // Three equivalent methyls give each fragmentation once.
    try expectFragments("CC(C)(C)c1ccc(O)cc1", &.{
        .{ "", "CC(C)(c1ccc(O)cc1)[*:1].C[*:1]" },
        .{ "CC(c1ccc(O)cc1)([*:1])[*:2]", "C[*:1].C[*:2]" },
        .{ "Oc1ccc(C([*:1])([*:2])[*:3])cc1", "C[*:1].C[*:2].C[*:3]" },
        .{ "CC([*:1])([*:2])[*:3]", "C[*:1].C[*:2].Oc1ccc([*:3])cc1" },
        .{ "CC(c1ccc([*:3])cc1)([*:1])[*:2]", "C[*:1].C[*:2].O[*:3]" },
        .{ "CC(C)([*:1])[*:2]", "C[*:1].Oc1ccc([*:2])cc1" },
        .{ "CC(C)(c1ccc([*:2])cc1)[*:1]", "C[*:1].O[*:2]" },
        .{ "", "CC(C)(C)[*:1].Oc1ccc([*:1])cc1" },
        .{ "c1cc([*:2])ccc1[*:1]", "CC(C)(C)[*:1].O[*:2]" },
        .{ "", "CC(C)(C)c1ccc([*:1])cc1.O[*:1]" },
    });
}

test "fragmentation keeps stereocentres" {
    const a = testing.allocator;
    // RDKit: '' 'C[*:1].N[C@H](c1ccccc1)[*:1]' among others.
    var m = try root.parseSmiles(a, "C[C@H](N)c1ccccc1", .{});
    defer m.deinit();
    var res = try fragmentMol(a, &m, .{});
    defer res.deinit();
    try testing.expectEqual(@as(usize, 7), res.items.len);
    var want = try root.parseSmiles(a, "C[*:1].N[C@H](c1ccccc1)[*:1]", .{});
    defer want.deinit();
    const want_text = try smiles_writer.write(a, &want, .{});
    defer a.free(want_text);
    var found = false;
    for (res.items) |f| found = found or std.mem.eql(u8, f.chains, want_text);
    try testing.expect(found);
}

test "too many cut bonds" {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "CCCCCCCCCC", .{});
    defer m.deinit();
    var res = try fragmentMol(a, &m, .{ .max_cut_bonds = 5 });
    defer res.deinit();
    try testing.expectEqual(@as(usize, 0), res.items.len);
}

test "fragmentation keeps allene configurations" {
    const a = testing.allocator;
    // In order of appearance the input is O, CH3, H, CH3 around the axis;
    // the core below has the dummies of the second CH3, the H, the first
    // CH3 and O, the reverse order, an even permutation. Two dummies on
    // one terminal, each standing in for its own neighbour.
    var m = try root.parseSmiles(a, "c1ccccc1OC(C)=[C@]=CC", .{});
    defer m.deinit();
    var res = try fragmentMol(a, &m, .{});
    defer res.deinit();
    const want = [_][2][]const u8{
        .{ "[*:1]C=[C@]=C([*:2])[*:3]", "[*:1]C.[*:2]C.[*:3]Oc1ccccc1" },
        .{ "[*:1]C=[C@@]=C([*:2])C", "[*:1]C.[*:2]Oc1ccccc1" },
        .{ "", "[*:1]C.[*:1]C(=[C@@]=CC)Oc1ccccc1" },
    };
    for (want) |w| {
        const core: ?[]u8 = if (w[0].len == 0) null else try canonical(a, w[0]);
        defer if (core) |c| a.free(c);
        const chains = try canonical(a, w[1]);
        defer a.free(chains);
        var found = false;
        for (res.items) |f| {
            if ((f.core == null) != (core == null)) continue;
            if (f.core) |c| if (!std.mem.eql(u8, c, core.?)) continue;
            found = found or std.mem.eql(u8, f.chains, chains);
        }
        errdefer std.debug.print("missing {s} {s}\n", .{ w[0], w[1] });
        try testing.expect(found);
    }
}

fn canonical(a: Allocator, smiles: []const u8) ![]u8 {
    var m = try root.parseSmiles(a, smiles, .{});
    defer m.deinit();
    return smiles_writer.write(a, &m, .{});
}

test "dummy atoms of the input keep their map numbers" {
    const a = testing.allocator;
    // RDKit relabels these dummies as if they were cut points
    // (`[*:1]C` gives `C[*:1].[*:1][*:1]`) or raises; here the cut labels
    // are numbered above the input's.
    {
        var m = try root.parseSmiles(a, "[*:2]C", .{});
        defer m.deinit();
        var res = try fragmentMol(a, &m, .{});
        defer res.deinit();
        try testing.expectEqual(@as(usize, 1), res.items.len);
        try testing.expect(res.items[0].core == null);
        const want = try canonical(a, "C[*:3].[*:2][*:3]");
        defer a.free(want);
        try testing.expectEqualStrings(want, res.items[0].chains);
    }
    for ([_][]const u8{ "[*:1]C", "[*:7]CC[*:1]", "[*:3]CC", "[*:2]CC.N", "C[*:2]", "[*:2]CCc1ccccc1", "[*:5]CC(C[*:6])c1ccccc1" }) |smiles| {
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        var input_maps: u32 = 0;
        var off: u32 = 0;
        for (m.atoms.items) |at| if (at.atomic_num == 0) {
            input_maps += 1;
            off = @max(off, at.atom_map);
        };
        var res = try fragmentMol(a, &m, .{});
        defer res.deinit();
        try testing.expect(res.items.len > 0);
        for (res.items) |f| {
            // Every input dummy is there once, with its own number.
            var all: std.ArrayList(u8) = .empty;
            defer all.deinit(a);
            try all.appendSlice(a, f.chains);
            if (f.core) |c| {
                try all.append(a, '.');
                try all.appendSlice(a, c);
            }
            var pieces = try root.parseSmiles(a, all.items, .{});
            defer pieces.deinit();
            var seen_input: u32 = 0;
            for (pieces.atoms.items) |at| {
                if (at.atomic_num != 0) continue;
                if (at.atom_map <= off) seen_input += 1 else try testing.expect(at.atom_map <= off + 3);
            }
            try testing.expectEqual(input_maps, seen_input);
        }
    }
}
