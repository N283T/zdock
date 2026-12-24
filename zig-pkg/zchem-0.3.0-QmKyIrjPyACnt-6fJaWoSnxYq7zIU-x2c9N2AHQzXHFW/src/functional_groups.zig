//! Functional groups after Ertl, J. Cheminform. 2017, 9:36 ("An algorithm to
//! identify functional groups in organic molecules"), as RDKit ships it in
//! `Contrib/IFG/ifg.py` (Richard Hall and Guillaume Godin, BSD license).
//!
//! Marked are every atom that is neither carbon nor hydrogen, and the atoms of
//! four kinds of carbon pattern: an atom joined by a non-aromatic double or
//! triple bond to a hetero atom (`A=,#[!#6]`), carbon atoms of a non-aromatic
//! C=C or C#C (`C=,#C`), acetal carbons with their hetero atoms
//! (`[CX4](-[O,N,S])-[O,N,S]`) and the atoms of oxirane, aziridine and
//! thiirane rings (`[O,N,S]1CC1`). Connected marked atoms form one group.
//! A group is reported with its atoms, the SMILES of just those atoms
//! (`atoms`) and the SMILES of the group together with the carbon atoms next
//! to it (`type`, RDKit's `MolFragmentToSmiles`). Both strings are written
//! without stereochemistry (ifg.py writes isomeric SMILES), so the types of
//! E and Z alkenes, or of two configurations of one group, are the same type.
//!
//! `Finder` holds the compiled patterns; `Table` counts the types over many
//! molecules.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const Error = Allocator.Error;

/// The four carbon patterns of `ifg.py`.
pub const pattern_smarts = [_][]const u8{
    "A=,#[!#6]",
    "C=,#C",
    "[CX4](-[O,N,S])-[O,N,S]",
    "[O,N,S]1CC1",
};

pub const Group = struct {
    /// Atoms of the group, ascending.
    atoms: []AtomIdx,
    /// SMILES of the atoms alone (ifg.py `atoms`).
    atoms_smiles: []u8,
    /// SMILES of the atoms and the carbon atoms next to them (ifg.py
    /// `type`).
    type: []u8,

    pub fn deinit(self: *Group, allocator: Allocator) void {
        allocator.free(self.atoms);
        allocator.free(self.atoms_smiles);
        allocator.free(self.type);
        self.* = undefined;
    }
};

pub fn freeGroups(allocator: Allocator, groups: []Group) void {
    for (groups) |*g| g.deinit(allocator);
    allocator.free(groups);
}

pub const Finder = struct {
    allocator: Allocator,
    patterns: [pattern_smarts.len]query_mod.Query,

    pub fn init(allocator: Allocator) Allocator.Error!Finder {
        var f: Finder = .{ .allocator = allocator, .patterns = undefined };
        var n: usize = 0;
        errdefer for (f.patterns[0..n]) |*p| p.deinit();
        for (pattern_smarts) |text| {
            f.patterns[n] = smarts.parse(allocator, text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            n += 1;
        }
        return f;
    }

    pub fn deinit(self: *Finder) void {
        for (&self.patterns) |*p| p.deinit();
        self.* = undefined;
    }

    /// The functional groups of the sanitized molecule, ordered by their
    /// lowest atom. The caller frees them with `freeGroups`.
    pub fn identify(self: *const Finder, allocator: Allocator, mol: *Mol) Error![]Group {
        const n = mol.numAtoms();
        const marked = try allocator.alloc(bool, n);
        defer allocator.free(marked);
        for (mol.atoms.items, marked) |a, *m| m.* = a.atomic_num != 6 and a.atomic_num != 1;
        for (&self.patterns) |*p| {
            var matches = try substructure.allMatches(allocator, mol, p, .{ .max_matches = std.math.maxInt(usize) });
            defer matches.deinit();
            for (matches.atoms) |a| marked[a] = true;
        }

        var out: std.ArrayList(Group) = .empty;
        errdefer {
            for (out.items) |*g| g.deinit(allocator);
            out.deinit(allocator);
        }
        const seen = try allocator.alloc(bool, n);
        defer allocator.free(seen);
        @memset(seen, false);
        var queue: std.ArrayList(AtomIdx) = .empty;
        defer queue.deinit(allocator);
        var with_carbons: std.ArrayList(AtomIdx) = .empty;
        defer with_carbons.deinit(allocator);
        const in_env = try allocator.alloc(bool, n);
        defer allocator.free(in_env);

        for (0..n) |start| {
            if (!marked[start] or seen[start]) continue;
            queue.clearRetainingCapacity();
            seen[start] = true;
            try queue.append(allocator, @intCast(start));
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const u = queue.items[head];
                for (mol.bondsOf(u)) |bi| {
                    const v = mol.neighbor(u, bi);
                    if (marked[v] and !seen[v]) {
                        seen[v] = true;
                        try queue.append(allocator, v);
                    }
                }
            }
            std.mem.sort(AtomIdx, queue.items, {}, std.sort.asc(AtomIdx));
            @memset(in_env, false);
            for (queue.items) |u| in_env[u] = true;
            for (queue.items) |u| {
                for (mol.bondsOf(u)) |bi| {
                    const v = mol.neighbor(u, bi);
                    if (mol.atoms.items[v].atomic_num == 6) in_env[v] = true;
                }
            }
            with_carbons.clearRetainingCapacity();
            for (in_env, 0..) |e, i| {
                if (e) try with_carbons.append(allocator, @intCast(i));
            }
            const atoms = try allocator.dupe(AtomIdx, queue.items);
            errdefer allocator.free(atoms);
            const atoms_smiles = try smiles_writer.write(allocator, mol, .{ .atoms = atoms, .isomeric = false });
            errdefer allocator.free(atoms_smiles);
            const type_smiles = try smiles_writer.write(allocator, mol, .{ .atoms = with_carbons.items, .isomeric = false });
            errdefer allocator.free(type_smiles);
            try out.append(allocator, .{ .atoms = atoms, .atoms_smiles = atoms_smiles, .type = type_smiles });
        }
        return out.toOwnedSlice(allocator);
    }
};

/// Counts of functional-group types over many molecules.
pub const Table = struct {
    allocator: Allocator,
    entries: std.ArrayList(Entry) = .empty,
    index: std.StringHashMapUnmanaged(u32) = .empty,
    n_molecules: u32 = 0,
    n_groups: u32 = 0,

    pub const Entry = struct {
        /// The `type` string.
        type: []u8,
        /// The `atoms` string of the first occurrence.
        atoms_smiles: []u8,
        count: u32,
        /// Molecules with the group.
        n_molecules: u32,
        last_molecule: u32,
    };

    pub fn init(allocator: Allocator) Table {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Table) void {
        for (self.entries.items) |e| {
            self.allocator.free(e.type);
            self.allocator.free(e.atoms_smiles);
        }
        self.entries.deinit(self.allocator);
        self.index.deinit(self.allocator);
        self.* = undefined;
    }

    /// Counts the groups of one molecule.
    pub fn add(self: *Table, groups: []const Group) Allocator.Error!void {
        self.n_molecules += 1;
        for (groups) |g| {
            self.n_groups += 1;
            // Room for a new entry first: once the index holds the copied
            // key, nothing may fail.
            try self.entries.ensureUnusedCapacity(self.allocator, 1);
            const gop = try self.index.getOrPut(self.allocator, g.type);
            if (!gop.found_existing) {
                errdefer _ = self.index.remove(g.type);
                const t = try self.allocator.dupe(u8, g.type);
                errdefer self.allocator.free(t);
                const a = try self.allocator.dupe(u8, g.atoms_smiles);
                gop.key_ptr.* = t;
                gop.value_ptr.* = @intCast(self.entries.items.len);
                self.entries.appendAssumeCapacity(.{ .type = t, .atoms_smiles = a, .count = 0, .n_molecules = 0, .last_molecule = 0 });
            }
            const e = &self.entries.items[gop.value_ptr.*];
            e.count += 1;
            if (e.last_molecule != self.n_molecules) {
                e.last_molecule = self.n_molecules;
                e.n_molecules += 1;
            }
        }
    }

    /// Entries by descending count, then by type.
    pub fn sorted(self: *const Table, allocator: Allocator) Allocator.Error![]Entry {
        const copy = try allocator.dupe(Entry, self.entries.items);
        std.mem.sort(Entry, copy, {}, struct {
            fn less(_: void, a: Entry, b: Entry) bool {
                if (a.count != b.count) return a.count > b.count;
                return std.mem.order(u8, a.type, b.type) == .lt;
            }
        }.less);
        return copy;
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectGroups(smiles: []const u8, expected: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var f = try Finder.init(testing.allocator);
    defer f.deinit();
    const groups = try f.identify(testing.allocator, &m);
    defer freeGroups(testing.allocator, groups);
    try testing.expectEqual(expected.len, groups.len);
    for (expected, groups) |want, got| {
        var buf: [64]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        for (got.atoms, 0..) |a, i| {
            if (i > 0) try w.writeByte(' ');
            try w.print("{d}", .{a});
        }
        try testing.expectEqualStrings(want, w.buffered());
    }
}

// Expected: RDKit 2025.09.1 `Contrib/IFG/ifg.py` (`atomIds`, `atoms`, `type`).
test "functional groups of simple molecules" {
    // Ester: the carbonyl C=O and the oxygen are one group.
    try expectGroups("CC(=O)OC", &.{"1 2 3"});
    // Phenol and amine: separate groups.
    try expectGroups("Nc1ccc(O)cc1", &.{ "0", "5" });
    // Alkene.
    try expectGroups("CC=CC", &.{"1 2"});
    // Acetal carbon with both oxygens (not the methyl ethers' carbons).
    try expectGroups("COC(C)OC", &.{"1 2 4"});
    // Oxirane: all three ring atoms.
    try expectGroups("C1CO1", &.{"0 1 2"});
    // Amide, sulfonamide, the C=C of an allyl group.
    try expectGroups("COc1cc(cc(C(=O)NCC2CCCN2CC=C)c1OC)S(=O)(=O)N", &.{ "1", "7 8 9", "15", "17 18", "20", "22 23 24 25" });
}

test "group strings" {
    var m = try root.parseSmiles(testing.allocator, "CC(=O)OC", .{});
    defer m.deinit();
    var f = try Finder.init(testing.allocator);
    defer f.deinit();
    const groups = try f.identify(testing.allocator, &m);
    defer freeGroups(testing.allocator, groups);
    try testing.expectEqual(@as(usize, 1), groups.len);
    try testing.expectEqualStrings("O=CO", groups[0].atoms_smiles);
    try testing.expectEqualStrings("COC(C)=O", groups[0].type);
}

test "table counts types over molecules" {
    var f = try Finder.init(testing.allocator);
    defer f.deinit();
    var table = Table.init(testing.allocator);
    defer table.deinit();
    for ([_][]const u8{ "CC(=O)OC", "CC(=O)OC.CC(=O)OC", "CCO" }) |s| {
        var m = try root.parseSmiles(testing.allocator, s, .{});
        defer m.deinit();
        const groups = try f.identify(testing.allocator, &m);
        defer freeGroups(testing.allocator, groups);
        try table.add(groups);
    }
    try testing.expectEqual(@as(u32, 3), table.n_molecules);
    const rows = try table.sorted(testing.allocator);
    defer testing.allocator.free(rows);
    try testing.expectEqual(@as(usize, 2), rows.len);
    try testing.expectEqualStrings("COC(C)=O", rows[0].type);
    try testing.expectEqual(@as(u32, 3), rows[0].count);
    try testing.expectEqual(@as(u32, 2), rows[0].n_molecules);
}

test "table stays consistent when an allocation fails" {
    var f = try Finder.init(testing.allocator);
    defer f.deinit();
    var m = try root.parseSmiles(testing.allocator, "CC(=O)OC.Nc1ccc(O)cc1.CC=CC", .{});
    defer m.deinit();
    const groups = try f.identify(testing.allocator, &m);
    defer freeGroups(testing.allocator, groups);
    var fail_index: usize = 0;
    while (fail_index < 40) : (fail_index += 1) {
        var failing: std.testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = fail_index });
        var table = Table.init(failing.allocator());
        defer table.deinit();
        table.add(groups) catch {};
        // Every key of the index names an entry, which owns the key.
        try testing.expectEqual(table.entries.items.len, table.index.count());
        var it = table.index.iterator();
        while (it.next()) |e| try testing.expectEqual(table.entries.items[e.value_ptr.*].type.ptr, e.key_ptr.ptr);
    }
}
