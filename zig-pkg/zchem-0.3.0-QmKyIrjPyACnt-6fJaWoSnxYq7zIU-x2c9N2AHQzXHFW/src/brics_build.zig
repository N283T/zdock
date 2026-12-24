//! Building molecules from BRICS fragments (`BRICSBuild` of
//! `rdkit/Chem/BRICS.py`).
//!
//! A fragment carries labelled dummy atoms (`[4*]CCC`, as `Brics.decompose`
//! writes them). Two dummies join when their labels are a BRICS bond type
//! (`3` with `4`, `16` with `16`, ...): both dummies go and their
//! neighbours are bonded by a single bond. The joins are the 43 reactions
//! of `BRICS.py`'s `reverseReactions`, run on the seed and on each fragment.
//!
//! `Builder` is a generator: `next` returns one molecule at a time, in the
//! order RDKit yields them (without its shuffling, `scrambleReagents` off).
//! A seed is processed as a whole, so all molecules made from one seed and
//! one fragment are computed together; a seed's own extensions (the
//! molecules that still have dummies) are searched after its direct
//! products have been returned, `max_depth` levels deep.
//!
//! RDKit's loop is kept as it is, including two quirks:
//!
//! - when a fragment fits both sides of a bond type, only the join with the
//!   fragment as second reactant is made (the other overwrites it);
//! - `uniquify` remembers molecules per level: a molecule seen at an outer
//!   level can come out again from a deeper one only if that level's own
//!   memory did not see it, and the outer level then drops it.
//!
//! Joined molecules are sanitized and compared as canonical SMILES (RDKit
//! compares the unsanitized product's SMILES). A join that cannot be
//! sanitized is left out. The bond made is the type's: double for BRICS 7
//! (the reverse reaction's product has the bond of the forward reaction's
//! reactant), single for the others.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const reaction = @import("reaction.zig");
const brics = @import("brics.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;

pub const InitError = reaction.ParseError;

pub const Error = reaction.RunError;

/// The 43 join reactions, compiled once.
pub const Rules = struct {
    allocator: Allocator,
    reactions: [brics.bond_types.len]reaction.Reaction,

    pub fn init(allocator: Allocator) InitError!Rules {
        var self: Rules = .{ .allocator = allocator, .reactions = undefined };
        var n: usize = 0;
        errdefer for (self.reactions[0..n]) |*r| r.deinit();
        for (brics.bond_types, 0..) |t, i| {
            const text = try std.fmt.allocPrint(allocator, "[{d}*]-[*:1].[{d}*]-[*:2]>>[*:1]{s}[*:2]", .{ t.a.label(), t.b.label(), if (t.double) "=" else "-" });
            defer allocator.free(text);
            self.reactions[i] = try reaction.Reaction.parse(allocator, text, null);
            n += 1;
        }
        return self;
    }

    pub fn deinit(self: *Rules) void {
        for (&self.reactions) |*r| r.deinit();
        self.* = undefined;
    }
};

pub const Options = struct {
    /// Only molecules without dummy atoms (`onlyCompleteMols`).
    only_complete_mols: bool = true,
    /// Levels of extension of the molecules that still have dummies
    /// (`maxDepth`).
    max_depth: u32 = 3,
    /// Return a molecule once (`uniquify`).
    uniquify: bool = true,
    /// Stop after this many molecules; 0 for no limit.
    max_products: usize = 0,
};

/// True when `m` has a dummy that a template `[label*]` finds: RDKit's
/// `HasSubstructMatch(MolFromSmiles('[label*]'))` accepts a dummy with that
/// isotope or none.
fn hasLabel(m: *const Mol, label: u16) bool {
    for (m.atoms.items) |a| {
        if (a.atomic_num == 0 and (a.isotope == label or a.isotope == 0)) return true;
    }
    return false;
}

fn hasDummy(m: *const Mol) bool {
    for (m.atoms.items) |a| {
        if (a.atomic_num == 0) return true;
    }
    return false;
}

const Frame = struct {
    seeds: []Mol,
    /// The seeds are the caller's fragments, not owned.
    borrowed: bool,
    next_seed: usize = 0,
    depth_left: u32,
    seen: std.StringHashMapUnmanaged(void) = .empty,
    /// Molecules of the current seed to return, and where we are in them.
    pending: std.ArrayList(Mol) = .empty,
    pending_head: usize = 0,
    /// Molecules of the current seed that still have dummies.
    next_steps: std.ArrayList(Mol) = .empty,
};

/// Iterator over the molecules built from `fragments`; see the module
/// documentation. The fragments (and seeds) must outlive the builder.
pub const Builder = struct {
    allocator: Allocator,
    rules: *const Rules,
    fragments: []Mol,
    options: Options,
    frames: std.ArrayList(Frame) = .empty,
    produced: usize = 0,

    /// `seeds` null: the fragments themselves are the seeds.
    pub fn init(allocator: Allocator, rules: *const Rules, fragments: []Mol, seeds: ?[]Mol, options: Options) Allocator.Error!Builder {
        var self: Builder = .{ .allocator = allocator, .rules = rules, .fragments = fragments, .options = options };
        errdefer self.deinit();
        const start = if (seeds) |s| (if (s.len > 0) s else fragments) else fragments;
        try self.frames.append(allocator, .{ .seeds = start, .borrowed = true, .depth_left = options.max_depth });
        return self;
    }

    pub fn deinit(self: *Builder) void {
        for (self.frames.items) |*f| self.freeFrame(f);
        self.frames.deinit(self.allocator);
    }

    fn freeFrame(self: *Builder, f: *Frame) void {
        const a = self.allocator;
        if (!f.borrowed) {
            for (f.seeds) |*m| m.deinit();
            a.free(f.seeds);
        }
        var it = f.seen.keyIterator();
        while (it.next()) |k| a.free(k.*);
        f.seen.deinit(a);
        for (f.pending.items[f.pending_head..]) |*m| m.deinit();
        f.pending.deinit(a);
        for (f.next_steps.items) |*m| m.deinit();
        f.next_steps.deinit(a);
    }

    /// The next molecule, or null at the end. The caller owns it.
    pub fn next(self: *Builder) Error!?Mol {
        const a = self.allocator;
        if (self.options.max_products != 0 and self.produced >= self.options.max_products) return null;
        while (true) {
            const depth = self.frames.items.len - 1;
            var top = &self.frames.items[depth];
            if (top.pending_head < top.pending.items.len) {
                var m = top.pending.items[top.pending_head];
                top.pending_head += 1;
                // Through the filters of the outer levels, innermost first.
                var keep = true;
                if (self.options.uniquify) {
                    var level = depth;
                    while (level > 0) {
                        level -= 1;
                        if (!try self.markSeen(&self.frames.items[level], &m)) {
                            keep = false;
                            break;
                        }
                    }
                }
                if (keep) {
                    self.produced += 1;
                    return m;
                }
                m.deinit();
                continue;
            }
            top.pending.clearRetainingCapacity();
            top.pending_head = 0;
            if (top.next_steps.items.len > 0) {
                if (top.depth_left > 0) {
                    const seeds = try top.next_steps.toOwnedSlice(a);
                    try self.frames.append(a, .{ .seeds = seeds, .borrowed = false, .depth_left = top.depth_left - 1 });
                    continue;
                }
                for (top.next_steps.items) |*m| m.deinit();
                top.next_steps.clearRetainingCapacity();
            }
            if (top.next_seed < top.seeds.len) {
                const seed = &top.seeds[top.next_seed];
                top.next_seed += 1;
                try self.processSeed(depth, seed);
                continue;
            }
            if (depth == 0) return null;
            var done = self.frames.pop().?;
            self.freeFrame(&done);
        }
    }

    /// Records `m` in `frame.seen`; false when it was there.
    fn markSeen(self: *Builder, frame: *Frame, m: *Mol) Allocator.Error!bool {
        const text = try smiles_writer.write(self.allocator, m, .{});
        errdefer self.allocator.free(text);
        const gop = try frame.seen.getOrPut(self.allocator, text);
        if (gop.found_existing) {
            self.allocator.free(text);
            return false;
        }
        return true;
    }

    /// One pass of `BRICSBuild`'s loop body for `seed`.
    fn processSeed(self: *Builder, depth: usize, seed: *Mol) Error!void {
        const a = self.allocator;
        var seed_is_r1 = false;
        var seed_is_r2 = false;
        for (brics.bond_types, 0..) |t, ri| {
            const label_a = t.a.label();
            const label_b = t.b.label();
            if (hasLabel(seed, label_a)) seed_is_r1 = true;
            if (hasLabel(seed, label_b)) seed_is_r2 = true;
            const rxn = &self.rules.reactions[ri];
            for (self.fragments) |*frag| {
                var sets: ?reaction.ProductSets = null;
                defer if (sets) |*s| s.deinit();
                if (hasLabel(frag, label_a) and seed_is_r2) {
                    sets = try rxn.runReactants(a, &.{ frag, seed }, .{});
                }
                if (hasLabel(frag, label_b) and seed_is_r1) {
                    if (sets) |*s| s.deinit();
                    sets = null;
                    sets = try rxn.runReactants(a, &.{ seed, frag }, .{});
                }
                const found = sets orelse continue;
                for (0..found.len()) |k| {
                    // Take the product out of the set.
                    const slot = &found.mols[k * found.width];
                    var p = slot.*;
                    slot.* = Mol.init(a);
                    var keep = false;
                    defer if (!keep) p.deinit();
                    reaction.sanitizeProduct(a, &p) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => continue,
                    };
                    if (self.options.uniquify) {
                        if (!try self.markSeen(&self.frames.items[depth], &p)) continue;
                    }
                    const top = &self.frames.items[depth];
                    if (hasDummy(&p)) {
                        if (self.options.only_complete_mols) {
                            // Only continues the search: a copy stays here.
                            try top.next_steps.append(a, p);
                            keep = true;
                        } else {
                            var copy = try p.clone(a);
                            errdefer copy.deinit();
                            try top.next_steps.append(a, copy);
                            try top.pending.append(a, p);
                            keep = true;
                        }
                    } else {
                        try top.pending.append(a, p);
                        keep = true;
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn collect(frags: []const []const u8, options: Options) ![][]u8 {
    var rules = try Rules.init(testing.allocator);
    defer rules.deinit();
    const mols = try testing.allocator.alloc(Mol, frags.len);
    defer {
        for (mols) |*m| m.deinit();
        testing.allocator.free(mols);
    }
    for (frags, mols) |s, *m| m.* = try root.parseSmiles(testing.allocator, s, .{});
    var b = try Builder.init(testing.allocator, &rules, mols, null, options);
    defer b.deinit();
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |s| testing.allocator.free(s);
        out.deinit(testing.allocator);
    }
    while (try b.next()) |mm| {
        var m = mm;
        defer m.deinit();
        try out.append(testing.allocator, try root.writeSmiles(testing.allocator, &m, .{}));
    }
    const list = try out.toOwnedSlice(testing.allocator);
    std.mem.sort([]u8, list, {}, struct {
        fn lt(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);
    return list;
}

fn freeList(list: [][]u8) void {
    for (list) |s| testing.allocator.free(s);
    testing.allocator.free(list);
}

test "BRICSBuild doctest" {
    // RDKit's docstring: 21 molecules, the first three sorted.
    const list = try collect(&.{ "[14*]c1ccccn1", "[16*]c1cccc([16*])c1", "[3*]O[3*]", "[4*]CCC", "[4*]C[8*]" }, .{});
    defer freeList(list);
    try testing.expectEqual(@as(usize, 21), list.len);
    var canon: [3][]u8 = undefined;
    for ([_][]const u8{ "CCCOCCC", "CCCOCc1cccc(-c2ccccn2)c1", "CCCOCc1ccccn1" }, &canon) |s, *c| {
        var m = try root.parseSmiles(testing.allocator, s, .{});
        defer m.deinit();
        c.* = try root.writeSmiles(testing.allocator, &m, .{});
    }
    defer for (canon) |c| testing.allocator.free(c);
    for (canon) |c| {
        var found = false;
        for (list) |s| found = found or std.mem.eql(u8, s, c);
        try testing.expect(found);
    }
}

test "BRICSBuild limit and depth" {
    const frags = [_][]const u8{ "[3*]O[3*]", "[4*]CCC" };
    const full = try collect(&frags, .{});
    defer freeList(full);
    try testing.expectEqual(@as(usize, 1), full.len);
    try testing.expectEqualStrings("CCCOCCC", full[0]);

    // Depth 0 reaches only one join of O(3,3) with two propyls: none.
    const shallow = try collect(&frags, .{ .max_depth = 0 });
    defer freeList(shallow);
    try testing.expectEqual(@as(usize, 0), shallow.len);

    const partial = try collect(&frags, .{ .only_complete_mols = false });
    defer freeList(partial);
    try testing.expect(partial.len >= 2);

    const limited = try collect(&frags, .{ .only_complete_mols = false, .max_products = 1 });
    defer freeList(limited);
    try testing.expectEqual(@as(usize, 1), limited.len);
}
