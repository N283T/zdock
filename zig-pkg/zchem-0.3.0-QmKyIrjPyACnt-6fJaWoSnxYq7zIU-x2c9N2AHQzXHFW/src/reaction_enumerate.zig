//! Library enumeration: a reaction run on combinations of building blocks.
//!
//! `enumerateLibraryFromReaction` is RDKit's `AllChem.EnumerateLibrary-
//! FromReaction`: every combination of one building block per reactant
//! template, the first list varying slowest, each run with
//! `Reaction.runReactants`.
//!
//! `Enumerator` is RDKit's `rdChemReactions.EnumerateLibrary`
//! (`Code/GraphMol/ChemReactions/Enumerate`): building blocks that do not
//! match their template (or match it more often than
//! `reagent_max_match_count`) are dropped first, then a strategy picks one
//! building block per template at each step:
//!
//! - `cartesian` (`CartesianProductStrategy`): every combination once, the
//!   first list varying fastest;
//! - `random` (`RandomSampleStrategy`): an independent uniform choice per
//!   list at each step, without end;
//! - `random_all_bbs` (`RandomSampleAllBBsStrategy`): every list advanced
//!   by one at each step, a random restart once the longest list has been
//!   walked through, so that every building block is used.
//!
//! The random strategies draw from the generator RDKit uses
//! (`boost::minstd_rand`, seeded with 1 unless `seed` says otherwise, and
//! boost's `uniform_int_distribution`), so with the default seed they pick
//! the same building blocks as RDKit. `EvenSamplePairsStrategy` is not
//! implemented.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const substructure = @import("substructure.zig");
const reaction = @import("reaction.zig");

const Mol = mol_mod.Mol;
const Reaction = reaction.Reaction;
const ProductSets = reaction.ProductSets;

pub const Error = reaction.RunError;

/// Product sets of an enumeration, each with the building blocks it was
/// made from.
pub const Library = struct {
    allocator: Allocator,
    /// One list per product set, `width` products each.
    mols: std.ArrayList(Mol) = .empty,
    width: usize,
    /// For each product set, the index of the building block used for each
    /// reactant template (`numReactants` entries per set).
    picks: std.ArrayList(u32) = .empty,
    n_reactants: usize,

    pub fn deinit(self: *Library) void {
        for (self.mols.items) |*m| m.deinit();
        self.mols.deinit(self.allocator);
        self.picks.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn len(self: *const Library) usize {
        return if (self.width == 0) 0 else self.mols.items.len / self.width;
    }

    pub fn get(self: *const Library, i: usize) []Mol {
        return self.mols.items[i * self.width ..][0..self.width];
    }

    pub fn reactantsOf(self: *const Library, i: usize) []const u32 {
        return self.picks.items[i * self.n_reactants ..][0..self.n_reactants];
    }

    /// Moves the first `n` product sets into the library and frees the
    /// others.
    fn take(self: *Library, sets: *ProductSets, pick: []const u32, n: usize) Allocator.Error!void {
        const keep = n * sets.width;
        try self.mols.ensureUnusedCapacity(self.allocator, keep);
        try self.picks.ensureUnusedCapacity(self.allocator, n * pick.len);
        for (0..n) |_| self.picks.appendSliceAssumeCapacity(pick);
        self.mols.appendSliceAssumeCapacity(sets.mols[0..keep]);
        for (sets.mols[keep..]) |*m| m.deinit();
        // The molecules now belong to the library. The whole slice is
        // freed: freeing a shortened one is invalid.
        sets.allocator.free(sets.mols);
        sets.mols = &.{};
    }
};

pub const LibraryOptions = struct {
    /// Passed to each run (RDKit: `RunReactants`' `maxProducts`).
    run: reaction.RunOptions = .{},
    /// Stop after this many product sets in all; 0 for no limit.
    max_products: usize = 0,
};

/// RDKit's `EnumerateLibraryFromReaction`: every combination of building
/// blocks, one from each of `lists` (one list per reactant template), the
/// first list varying slowest, and every product set of each.
pub fn enumerateLibraryFromReaction(gpa: Allocator, rxn: *const Reaction, lists: []const []const *Mol, options: LibraryOptions) Error!Library {
    if (lists.len != rxn.numReactants()) return error.ReactantCountMismatch;
    var lib: Library = .{ .allocator = gpa, .width = rxn.numProducts(), .n_reactants = lists.len };
    errdefer lib.deinit();
    for (lists) |l| {
        if (l.len == 0) return lib;
    }
    const pick = try gpa.alloc(u32, lists.len);
    defer gpa.free(pick);
    @memset(pick, 0);
    const mols = try gpa.alloc(*Mol, lists.len);
    defer gpa.free(mols);
    outer: while (true) {
        for (lists, pick, mols) |l, p, *m| m.* = l[p];
        var sets = try rxn.runReactants(gpa, mols, options.run);
        defer sets.deinit();
        if (options.max_products != 0) {
            const room = options.max_products - lib.len();
            if (sets.len() > room) {
                // Keep the first `room` sets.
                try lib.take(&sets, pick, room);
                break :outer;
            }
        }
        try lib.take(&sets, pick, sets.len());
        if (options.max_products != 0 and lib.len() >= options.max_products) break;
        // The last list varies fastest.
        var level = lists.len;
        while (level > 0) {
            level -= 1;
            pick[level] += 1;
            if (pick[level] < lists[level].len) continue :outer;
            pick[level] = 0;
        }
        break;
    }
    return lib;
}

// ---------------------------------------------------------------------------
// EnumerateLibrary

pub const Strategy = enum { cartesian, random, random_all_bbs };

pub const EnumerateOptions = struct {
    strategy: Strategy = .cartesian,
    /// Drop building blocks that match their template more often than this
    /// (unique matches, chirality respected); null for no limit.
    reagent_max_match_count: ?usize = null,
    /// Drop building blocks for which some product template yields no
    /// product that can be sanitized when the building block is run alone
    /// (`sanePartialProducts`).
    sane_partial_products: bool = false,
    /// Seed of the random strategies (RDKit's default is 1).
    seed: u32 = 1,
    run: reaction.RunOptions = .{},
};

/// `boost::minstd_rand`: x <- 48271 x mod (2^31 - 1).
const MinStd = struct {
    state: u32,

    fn init(seed: u32) MinStd {
        // boost reduces the seed modulo m and replaces 0 by 1.
        var s = seed % 2147483647;
        if (s == 0) s = 1;
        return .{ .state = s };
    }

    fn next(self: *MinStd) u32 {
        self.state = @intCast((@as(u64, self.state) * 48271) % 2147483647);
        return self.state;
    }

    /// boost's `uniform_int_distribution<int>(0, max)` on this engine.
    fn uniform(self: *MinStd, max: u32) u32 {
        const brange: u64 = 2147483646 - 1;
        const range: u64 = max;
        if (range == brange) return self.next() - 1;
        const bucket = (brange + 1) / (range + 1);
        while (true) {
            const r = (@as(u64, self.next()) - 1) / bucket;
            if (r <= range) return @intCast(r);
        }
    }
};

/// RDKit's `EnumerateLibrary` with one of its strategies.
pub const Enumerator = struct {
    gpa: Allocator,
    rxn: *const Reaction,
    /// The building blocks kept for each template (pointers into the
    /// caller's lists) and their indices in those lists.
    kept: [][]*Mol,
    kept_index: [][]u32,
    options: EnumerateOptions,
    position: []u32,
    sizes: []u32,
    steps: u64 = 0,
    total: ?u64,
    rng: MinStd,
    offset: usize = 0,
    max_offset: usize = 0,

    /// Filters the building blocks as RDKit's `removeNonmatchingReagents`
    /// does and sets up the strategy.
    pub fn init(gpa: Allocator, rxn: *const Reaction, lists: []const []const *Mol, options: EnumerateOptions) Error!Enumerator {
        if (lists.len != rxn.numReactants()) return error.ReactantCountMismatch;
        const n = lists.len;
        const kept = try gpa.alloc([]*Mol, n);
        const kept_index = try gpa.alloc([]u32, n);
        var done: usize = 0;
        errdefer {
            for (kept[0..done], kept_index[0..done]) |k, ki| {
                gpa.free(k);
                gpa.free(ki);
            }
            gpa.free(kept);
            gpa.free(kept_index);
        }
        for (lists, 0..) |l, t| {
            var keep: std.ArrayList(*Mol) = .empty;
            errdefer keep.deinit(gpa);
            var keep_i: std.ArrayList(u32) = .empty;
            errdefer keep_i.deinit(gpa);
            for (l, 0..) |m, i| {
                if (!try usable(gpa, rxn, t, m, options)) continue;
                try keep.append(gpa, m);
                try keep_i.append(gpa, @intCast(i));
            }
            kept[t] = try keep.toOwnedSlice(gpa);
            kept_index[t] = keep_i.toOwnedSlice(gpa) catch |err| {
                gpa.free(kept[t]);
                return err;
            };
            done += 1;
        }
        const position = try gpa.alloc(u32, n);
        errdefer gpa.free(position);
        @memset(position, 0);
        const sizes = try gpa.alloc(u32, n);
        errdefer gpa.free(sizes);
        var total: ?u64 = 1;
        var max_size: usize = 0;
        for (kept, sizes) |k, *s| {
            s.* = @intCast(k.len);
            max_size = @max(max_size, k.len);
            if (total) |t| total = std.math.mul(u64, t, k.len) catch null;
        }
        return .{
            .gpa = gpa,
            .rxn = rxn,
            .kept = kept,
            .kept_index = kept_index,
            .options = options,
            .position = position,
            .sizes = sizes,
            .total = total,
            .rng = .init(options.seed),
            .max_offset = max_size,
        };
    }

    pub fn deinit(self: *Enumerator) void {
        for (self.kept, self.kept_index) |k, ki| {
            self.gpa.free(k);
            self.gpa.free(ki);
        }
        self.gpa.free(self.kept);
        self.gpa.free(self.kept_index);
        self.gpa.free(self.position);
        self.gpa.free(self.sizes);
        self.* = undefined;
    }

    /// Whether `next` has another step (always, for the random
    /// strategies, as long as every list has a building block).
    pub fn hasNext(self: *const Enumerator) bool {
        for (self.sizes) |s| {
            if (s == 0) return false;
        }
        return switch (self.options.strategy) {
            .cartesian => if (self.total) |t| self.steps < t else true,
            .random, .random_all_bbs => true,
        };
    }

    /// The building blocks of the next step: indices into the caller's
    /// lists, valid until the next call.
    pub fn nextPick(self: *Enumerator, out: []u32) void {
        switch (self.options.strategy) {
            .cartesian => {
                if (self.steps > 0) self.increment(0);
            },
            .random => {
                for (self.position, self.sizes) |*p, s| p.* = self.rng.uniform(s - 1);
            },
            .random_all_bbs => {
                if (self.offset >= self.max_offset) {
                    for (self.position, self.sizes) |*p, s| p.* = self.rng.uniform(s - 1);
                    self.offset = 0;
                } else {
                    for (self.position, self.sizes) |*p, s| p.* = (p.* + 1) % s;
                    self.offset += 1;
                }
            },
        }
        self.steps += 1;
        for (out, self.position, self.kept_index) |*o, p, ki| o.* = ki[p];
    }

    fn increment(self: *Enumerator, row: usize) void {
        if (row >= self.position.len) return;
        self.position[row] += 1;
        if (self.position[row] >= self.sizes[row]) {
            self.position[row] = 0;
            self.increment(row + 1);
        }
    }

    /// Runs the reaction on the next combination (RDKit's `next`). `pick`
    /// receives the building blocks' indices in the caller's lists.
    pub fn next(self: *Enumerator, allocator: Allocator, pick: []u32) Error!ProductSets {
        self.nextPick(pick);
        const mols = try self.gpa.alloc(*Mol, self.kept.len);
        defer self.gpa.free(mols);
        for (mols, self.kept, self.position) |*m, k, p| m.* = k[p];
        return self.rxn.runReactants(allocator, mols, self.options.run);
    }
};

/// RDKit's test in `removeNonmatchingReagents`.
fn usable(gpa: Allocator, rxn: *const Reaction, t: usize, m: *Mol, options: EnumerateOptions) Error!bool {
    const limit: usize = if (options.reagent_max_match_count) |c| c + 1 else 1000;
    var matches = try substructure.allMatches(gpa, m, &rxn.reactants[t], .{ .uniquify = true, .use_chirality = true, .max_matches = limit });
    defer matches.deinit();
    const count = matches.len();
    if (count == 0) return false;
    if (options.reagent_max_match_count) |c| {
        if (count > c) return false;
    }
    if (options.sane_partial_products) {
        var sets = try rxn.runReactant(gpa, m, t, options.run);
        defer sets.deinit();
        for (0..sets.len()) |i| {
            var sane: usize = 0;
            for (sets.get(i)) |*p| {
                var copy = try p.clone(gpa);
                defer copy.deinit();
                reaction.sanitizeProduct(gpa, &copy) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => continue,
                };
                sane += 1;
            }
            if (sane == 0) return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const root = @import("root.zig");

fn parseAll(texts: []const []const u8, out: []Mol, ptrs: []*Mol) !void {
    for (texts, out, ptrs) |t, *m, *p| {
        m.* = try root.parseSmiles(testing.allocator, t, .{});
        p.* = m;
    }
}

test "library from reaction: every combination, first list slowest" {
    var rxn = try Reaction.parse(testing.allocator, "[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    var acids: [2]Mol = undefined;
    var acid_ptrs: [2]*Mol = undefined;
    try parseAll(&.{ "CC(=O)O", "OC(=O)c1ccccc1" }, &acids, &acid_ptrs);
    defer for (&acids) |*m| m.deinit();
    var amines: [3]Mol = undefined;
    var amine_ptrs: [3]*Mol = undefined;
    try parseAll(&.{ "CN", "CCN", "C" }, &amines, &amine_ptrs);
    defer for (&amines) |*m| m.deinit();
    var lib = try enumerateLibraryFromReaction(testing.allocator, &rxn, &.{ &acid_ptrs, &amine_ptrs }, .{});
    defer lib.deinit();
    try testing.expectEqual(@as(usize, 4), lib.len());
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, lib.reactantsOf(0));
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, lib.reactantsOf(1));
    try testing.expectEqualSlices(u32, &.{ 1, 1 }, lib.reactantsOf(3));
    var limited = try enumerateLibraryFromReaction(testing.allocator, &rxn, &.{ &acid_ptrs, &amine_ptrs }, .{ .max_products = 3 });
    defer limited.deinit();
    try testing.expectEqual(@as(usize, 3), limited.len());
}

test "a library limit reached inside one run keeps the first sets" {
    // Two product sets from one run, one kept: the shortened list used to
    // be freed with the wrong length.
    var rxn = try Reaction.parse(testing.allocator, "[C:1][O:2]>>[C:1].[O:2]", null);
    defer rxn.deinit();
    var ms: [1]Mol = undefined;
    var ptrs: [1]*Mol = undefined;
    try parseAll(&.{"OCCCO"}, &ms, &ptrs);
    defer ms[0].deinit();
    var lib = try enumerateLibraryFromReaction(testing.allocator, &rxn, &.{&ptrs}, .{ .max_products = 1 });
    defer lib.deinit();
    try testing.expectEqual(@as(usize, 1), lib.len());
}

test "enumerator: building blocks filtered, cartesian first list fastest" {
    var rxn = try Reaction.parse(testing.allocator, "[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    var acids: [3]Mol = undefined;
    var acid_ptrs: [3]*Mol = undefined;
    try parseAll(&.{ "CC(=O)O", "CC", "OC(=O)c1ccccc1" }, &acids, &acid_ptrs);
    defer for (&acids) |*m| m.deinit();
    var amines: [2]Mol = undefined;
    var amine_ptrs: [2]*Mol = undefined;
    try parseAll(&.{ "CN", "CCN" }, &amines, &amine_ptrs);
    defer for (&amines) |*m| m.deinit();
    var e = try Enumerator.init(testing.allocator, &rxn, &.{ &acid_ptrs, &amine_ptrs }, .{});
    defer e.deinit();
    var pick: [2]u32 = undefined;
    var seen: std.ArrayList([2]u32) = .empty;
    defer seen.deinit(testing.allocator);
    while (e.hasNext()) {
        var sets = try e.next(testing.allocator, &pick);
        sets.deinit();
        try seen.append(testing.allocator, pick);
    }
    try testing.expectEqual(@as(usize, 4), seen.items.len);
    try testing.expectEqual([2]u32{ 0, 0 }, seen.items[0]);
    try testing.expectEqual([2]u32{ 2, 0 }, seen.items[1]);
    try testing.expectEqual([2]u32{ 0, 1 }, seen.items[2]);
}

test "minstd_rand and uniform_int_distribution follow boost" {
    var r = MinStd.init(1);
    try testing.expectEqual(@as(u32, 48271), r.next());
    try testing.expectEqual(@as(u32, 182605794), r.next());
    var u = MinStd.init(1);
    // (48271 - 1) / (2147483646 / 10) = 0.
    try testing.expectEqual(@as(u32, 0), u.uniform(9));
}
