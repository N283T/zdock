//! Functional group counts of RDKit's `Chem/Fragments.py` (`fr_Al_COO`,
//! `fr_benzene`, ...): the number of unique matches of each of the 85
//! SMARTS in `Data/FragmentDescriptors.csv`, which is embedded unchanged
//! (`fragments_data/FragmentDescriptors.csv`).
//!
//! RDKit builds the descriptor names from the first column by replacing `=`
//! and `-` with `_`; so does `entries` at compile time. `Model` holds the
//! compiled patterns and is immutable, so one can serve every molecule.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const query_mod = @import("query.zig");
const relevant_cycles = @import("relevant_cycles.zig");

const Mol = mol_mod.Mol;
const Query = query_mod.Query;

pub const csv = @embedFile("fragments_data/FragmentDescriptors.csv");

pub const Entry = struct {
    /// The descriptor name, as `Fragments.py` makes it.
    name: []const u8,
    smarts: []const u8,
};

/// The patterns in file order.
pub const entries: []const Entry = blk: {
    @setEvalBranchQuota(2_000_000);
    var list: []const Entry = &.{};
    var lines = std.mem.splitScalar(u8, csv, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const code = fields.next() orelse continue;
        _ = fields.next() orelse continue;
        const pattern = fields.next() orelse continue;
        var name: [code.len]u8 = undefined;
        for (code, 0..) |c, i| name[i] = if (c == '=' or c == '-') '_' else c;
        const final = name;
        list = list ++ [1]Entry{.{ .name = &final, .smarts = pattern }};
    }
    break :blk list;
};

/// The compiled patterns.
pub const Model = struct {
    allocator: Allocator,
    queries: []Query,

    pub fn init(allocator: Allocator) Allocator.Error!Model {
        const queries = try allocator.alloc(Query, entries.len);
        errdefer allocator.free(queries);
        var done: usize = 0;
        errdefer for (queries[0..done]) |*q| q.deinit();
        for (entries, 0..) |e, i| {
            queries[i] = smarts.parse(allocator, e.smarts, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done = i + 1;
        }
        return .{ .allocator = allocator, .queries = queries };
    }

    pub fn deinit(self: *Model) void {
        for (self.queries) |*q| q.deinit();
        self.allocator.free(self.queries);
        self.* = undefined;
    }

    /// The count of every pattern, in the order of `entries`: unique
    /// matches, at most 1000 per pattern (`GetSubstructMatches`' default).
    /// Ring primitives count every relevant cycle, RDKit's ring set
    /// (`fr_bicyclic`, `[R2][R2]`, differs for macrocycles otherwise).
    /// `counts` must have `entries.len` slots.
    pub fn count(self: *const Model, allocator: Allocator, mol: *Mol, counts: []u32) Allocator.Error!void {
        var set = try relevant_cycles.ofMol(allocator, mol);
        defer set.deinit();
        return self.countWith(allocator, mol, &set, counts);
    }

    /// `count` with the molecule's relevant cycles already found.
    pub fn countWith(self: *const Model, allocator: Allocator, mol: *Mol, set: *const relevant_cycles.Set, counts: []u32) Allocator.Error!void {
        std.debug.assert(counts.len == entries.len);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var target = try substructure.Target.initWithRingSet(arena.allocator(), mol, set);
        for (self.queries, counts) |*q, *c| c.* = @intCast(try target.countMatches(q, .{}));
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "the table has RDKit's 85 patterns" {
    try testing.expectEqual(@as(usize, 85), entries.len);
    try testing.expectEqualStrings("fr_C_O", entries[0].name);
}

test "fragment counts" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    var counts: [entries.len]u32 = undefined;
    try model.count(testing.allocator, &m, &counts);
    for (entries, counts) |e, c| {
        if (std.mem.eql(u8, e.name, "fr_benzene")) try testing.expectEqual(@as(u32, 1), c);
        if (std.mem.eql(u8, e.name, "fr_ester")) try testing.expectEqual(@as(u32, 1), c);
        if (std.mem.eql(u8, e.name, "fr_COO")) try testing.expectEqual(@as(u32, 1), c);
    }
}
