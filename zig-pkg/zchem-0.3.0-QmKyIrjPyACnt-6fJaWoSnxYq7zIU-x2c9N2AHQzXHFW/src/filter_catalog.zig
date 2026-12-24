//! Filter catalogs: lists of named SMARTS patterns that flag unwanted or
//! interfering substructures (RDKit's `FilterCatalog` with its built-in
//! sets).
//!
//! Built in, as in RDKit: PAINS A, B and C (Baell and Holloway, J. Med.
//! Chem. 53 (2010) 2719), BRENK (Brenk et al., ChemMedChem 3 (2008) 435),
//! NIH (Doveston et al., Org. Biomol. Chem. 13 (2014) 859; Jadhav et al.,
//! J. Med. Chem. 53 (2010) 37), ZINC (blaster.docking.org/filtering) and
//! the seven ChEMBL structural-alert sets (Glaxo, Dundee, BMS,
//! SureChEMBL, MLSMR, Inpharmatica, LINT). The tables are RDKit's, kept as
//! tab-separated files in `src/filter_data/` and embedded at compile time
//! (`scripts/gen_filter_data.py` writes them from RDKit's sources).
//!
//! An entry has a name (which is also its description, as in RDKit), a
//! SMARTS pattern and a count limit. A molecule matches the entry when the
//! pattern occurs at least `min_count` times, counting distinct sets of
//! atoms: one for most entries, more for the property-style entries of
//! ZINC where the table gives the largest number that is still allowed
//! (`carbons`, 40, becomes `>= 41` occurrences of a carbon). Patterns are
//! read with explicit hydrogen atoms folded into hydrogen counts on their
//! neighbours (`smarts.ParseOptions.merge_hs`), as RDKit does for these
//! tables.
//!
//! A `Catalog` compiles its patterns once and is immutable afterwards.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Query = query_mod.Query;

/// The built-in sets.
pub const Id = enum {
    pains_a,
    pains_b,
    pains_c,
    brenk,
    nih,
    zinc,
    chembl_glaxo,
    chembl_dundee,
    chembl_bms,
    chembl_surechembl,
    chembl_mlsmr,
    chembl_inpharmatica,
    chembl_lint,

    /// The table of the set: one `name TAB max TAB smarts` row per entry.
    pub fn table(self: Id) []const u8 {
        return switch (self) {
            inline else => |id| @embedFile("filter_data/" ++ @tagName(id) ++ ".tsv"),
        };
    }

    /// RDKit's name of the set (`FilterSet` property).
    pub fn setName(self: Id) []const u8 {
        return switch (self) {
            .pains_a => "PAINS_A",
            .pains_b => "PAINS_B",
            .pains_c => "PAINS_C",
            .brenk => "BRENK",
            .nih => "NIH",
            .zinc => "ZINC",
            .chembl_glaxo => "ChEMBL23_Glaxo",
            .chembl_dundee => "ChEMBL23_Dundee",
            .chembl_bms => "ChEMBL23_BMS",
            .chembl_surechembl => "ChEMBL23_SureChEMBL",
            .chembl_mlsmr => "ChEMBL23_MLSMR",
            .chembl_inpharmatica => "ChEMBL23_Inpharmatica",
            .chembl_lint => "ChEMBL23_LINT",
        };
    }
};

/// RDKit's `FilterCatalogs.PAINS`.
pub const pains = [_]Id{ .pains_a, .pains_b, .pains_c };
/// RDKit's `FilterCatalogs.CHEMBL`.
pub const chembl = [_]Id{ .chembl_glaxo, .chembl_dundee, .chembl_bms, .chembl_surechembl, .chembl_mlsmr, .chembl_inpharmatica, .chembl_lint };
/// RDKit's `FilterCatalogs.ALL`.
pub const all = [_]Id{
    .pains_a,      .pains_b,       .pains_c,    .brenk,             .nih,          .zinc,
    .chembl_glaxo, .chembl_dundee, .chembl_bms, .chembl_surechembl, .chembl_mlsmr, .chembl_inpharmatica,
    .chembl_lint,
};

/// Most matches RDKit looks for when counting (`SubstructMatch`'s default).
const max_matches = 1000;

pub const Entry = struct {
    catalog: Id,
    /// Also the description, as in RDKit's built-in entries.
    name: []const u8,
    smarts: []const u8,
    /// Occurrences needed to match.
    min_count: u32,
    query: Query,

    pub fn description(self: *const Entry) []const u8 {
        return self.name;
    }
};

/// What went wrong when a pattern of a built-in table was rejected.
pub const Failure = struct {
    catalog: Id,
    name: []const u8,
    smarts: []const u8,
    /// Byte offset into the pattern.
    pos: usize,
    message: []const u8,
};

pub const InitError = error{InvalidSmarts} || Allocator.Error;

/// One entry that matched: the entry and every set of matched atoms (each
/// `entry.query.numAtoms()` long, indexed by query atom). An entry that
/// needs one occurrence reports only the first.
pub const Match = struct {
    entry: *const Entry,
    mappings: substructure.MatchList,

    pub fn count(self: *const Match) usize {
        return self.mappings.len();
    }

    pub fn atoms(self: *const Match, i: usize) []const AtomIdx {
        return self.mappings.get(i);
    }
};

pub const Matches = struct {
    allocator: Allocator,
    items: []Match,

    pub fn deinit(self: *Matches) void {
        for (self.items) |*m| m.mappings.deinit();
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

pub const Catalog = struct {
    allocator: Allocator,
    entries: []Entry,

    /// Compiles the given sets, in order. Fails with `error.InvalidSmarts`
    /// if a pattern is rejected, which no built-in one is.
    pub fn init(allocator: Allocator, ids: []const Id) InitError!Catalog {
        return initDiagnosed(allocator, ids, null);
    }

    /// `init` that says which pattern was rejected.
    pub fn initDiagnosed(allocator: Allocator, ids: []const Id, failure: ?*Failure) InitError!Catalog {
        var entries: std.ArrayList(Entry) = .empty;
        errdefer {
            for (entries.items) |*e| e.query.deinit();
            entries.deinit(allocator);
        }
        for (ids) |id| {
            var lines = std.mem.splitScalar(u8, id.table(), '\n');
            while (lines.next()) |line| {
                if (line.len == 0) continue;
                var fields = std.mem.splitScalar(u8, line, '\t');
                const name = fields.next().?;
                const max_text = fields.next().?;
                const pattern = fields.next().?;
                const max = std.fmt.parseInt(u32, max_text, 10) catch unreachable;
                var diag: smarts.Diagnostic = .{};
                const q = smarts.parseWith(allocator, pattern, &diag, .{ .merge_hs = true }) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidSmarts => {
                        if (failure) |f| f.* = .{ .catalog = id, .name = name, .smarts = pattern, .pos = diag.pos, .message = diag.message };
                        return error.InvalidSmarts;
                    },
                };
                errdefer {
                    var tmp = q;
                    tmp.deinit();
                }
                // RDKit: the table gives the largest count that is allowed.
                try entries.append(allocator, .{
                    .catalog = id,
                    .name = name,
                    .smarts = pattern,
                    .min_count = if (max != 0) max + 1 else 1,
                    .query = q,
                });
            }
        }
        return .{ .allocator = allocator, .entries = try entries.toOwnedSlice(allocator) };
    }

    pub fn deinit(self: *Catalog) void {
        for (self.entries) |*e| e.query.deinit();
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    fn entryMatches(entry: *const Entry, target: *substructure.Target) Allocator.Error!bool {
        if (entry.min_count == 1) return target.hasMatch(&entry.query, .{});
        const n = try target.countMatches(&entry.query, .{ .max_matches = max_matches });
        return n >= entry.min_count;
    }

    /// Whether any entry matches the sanitized molecule.
    pub fn hasMatch(self: *const Catalog, allocator: Allocator, mol: *Mol) Allocator.Error!bool {
        return (try self.firstMatchIndex(allocator, mol)) != null;
    }

    /// Index into `entries` of the first entry that matches.
    pub fn firstMatchIndex(self: *const Catalog, allocator: Allocator, mol: *Mol) Allocator.Error!?usize {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var target = try substructure.Target.initWithoutRings(arena.allocator(), mol);
        for (self.entries, 0..) |*entry, i| {
            if (try entryMatches(entry, &target)) return i;
        }
        return null;
    }

    /// The first entry that matches, in the order the sets were added.
    pub fn firstMatch(self: *const Catalog, allocator: Allocator, mol: *Mol) Allocator.Error!?*const Entry {
        const i = (try self.firstMatchIndex(allocator, mol)) orelse return null;
        return &self.entries[i];
    }

    /// Every entry that matches, with its matched atoms.
    pub fn matches(self: *const Catalog, allocator: Allocator, mol: *Mol) Allocator.Error!Matches {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var target = try substructure.Target.initWithoutRings(arena.allocator(), mol);
        var out: std.ArrayList(Match) = .empty;
        errdefer {
            for (out.items) |*m| m.mappings.deinit();
            out.deinit(allocator);
        }
        for (self.entries) |*entry| {
            if (!try entryMatches(entry, &target)) continue;
            // One occurrence: the first; else all distinct ones.
            const limit: usize = if (entry.min_count == 1) 1 else max_matches;
            var list = try target.allMatches(allocator, &entry.query, .{ .max_matches = limit, .uniquify = entry.min_count != 1 });
            errdefer list.deinit();
            try out.append(allocator, .{ .entry = entry, .mappings = list });
        }
        return .{ .allocator = allocator, .items = try out.toOwnedSlice(allocator) };
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectNames(catalog: *const Catalog, smiles: []const u8, expected: []const []const u8) !void {
    var mol = try root.parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    var found = try catalog.matches(testing.allocator, &mol);
    defer found.deinit();
    try testing.expectEqual(expected.len, found.items.len);
    for (expected, found.items) |want, got| try testing.expectEqualStrings(want, got.entry.name);
    try testing.expectEqual(expected.len != 0, try catalog.hasMatch(testing.allocator, &mol));
    const first = try catalog.firstMatch(testing.allocator, &mol);
    if (expected.len == 0) {
        try testing.expect(first == null);
    } else {
        try testing.expectEqualStrings(expected[0], first.?.name);
    }
}

test "every pattern of every built-in set parses" {
    var failure: Failure = undefined;
    var catalog = Catalog.initDiagnosed(testing.allocator, &all, &failure) catch |err| {
        std.debug.print("{s} {s}: {s} at {d}: {s}\n", .{ failure.catalog.setName(), failure.name, failure.message, failure.pos, failure.smarts });
        return err;
    };
    defer catalog.deinit();
    const expected = [_]usize{ 16, 55, 409, 105, 180, 50, 55, 105, 180, 166, 116, 91, 57 };
    var counts: [13]usize = @splat(0);
    for (catalog.entries) |e| counts[@backingInt(e.catalog)] += 1;
    try testing.expectEqualSlices(usize, &expected, &counts);
}

test "PAINS, which spells hydrogens as atoms" {
    var catalog = try Catalog.init(testing.allocator, &pains);
    defer catalog.deinit();
    // A rhodanine-like ene_rhod: matches only through its pattern.
    try expectNames(&catalog, "S=C1SC(=Cc2ccccc2)C(=O)N1c1ccccc1", &.{"ene_rhod_A(235)"});
    try expectNames(&catalog, "CCO", &.{});
    // Azobenzene: azo_A.
    try expectNames(&catalog, "c1ccccc1N=Nc1ccccc1", &.{"azo_A(324)"});
}

test "BRENK" {
    var catalog = try Catalog.init(testing.allocator, &.{.brenk});
    defer catalog.deinit();
    try expectNames(&catalog, "CC=O", &.{"aldehyde"});
    try expectNames(&catalog, "CCO", &.{});
}

test "ZINC count limits" {
    var catalog = try Catalog.init(testing.allocator, &.{.zinc});
    defer catalog.deinit();
    // Seven fluorines are allowed, eight are not.
    try expectNames(&catalog, "C(F)(F)(F)C(F)(F)C(F)F", &.{});
    var found: std.ArrayList(u8) = .empty;
    defer found.deinit(testing.allocator);
    var mol = try root.parseSmiles(testing.allocator, "C(F)(F)(F)C(F)(F)C(F)(F)C(F)F", .{});
    defer mol.deinit();
    var matches = try catalog.matches(testing.allocator, &mol);
    defer matches.deinit();
    var has_fluorines = false;
    for (matches.items) |m| {
        if (std.mem.eql(u8, m.entry.name, "Fluorines")) {
            has_fluorines = true;
            try testing.expectEqual(@as(usize, 9), m.count());
        }
    }
    try testing.expect(has_fluorines);
}

test "merged hydrogens test the neighbour's hydrogen count" {
    var q = try smarts.parseWith(testing.allocator, "[#6]([#1])[#7]", null, .{ .merge_hs = true });
    defer q.deinit();
    try testing.expectEqual(@as(u32, 2), q.numAtoms());
    var yes = try root.parseSmiles(testing.allocator, "CN", .{});
    defer yes.deinit();
    var no = try root.parseSmiles(testing.allocator, "C(C)(C)(C)N", .{});
    defer no.deinit();
    try testing.expect(try substructure.hasMatch(testing.allocator, &yes, &q, .{}));
    try testing.expect(!try substructure.hasMatch(testing.allocator, &no, &q, .{}));
}

test "matches free their mappings when an allocation fails" {
    var catalog = try Catalog.init(testing.allocator, &.{.brenk});
    defer catalog.deinit();
    // Two BRENK entries match: a Michael acceptor and an aldehyde.
    var mol = try root.parseSmiles(testing.allocator, "C=CC(=O)CC=O", .{});
    defer mol.deinit();
    const Run = struct {
        fn run(allocator: Allocator, c: *const Catalog, m: *Mol) !void {
            var found = try c.matches(allocator, m);
            found.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Run.run, .{ &catalog, &mol });
}
