//! BRICS fragmentation (Degen et al., ChemMedChem 2008, 3, 1503-1507), as
//! RDKit implements it in `rdkit/Chem/BRICS.py` and
//! `MolFragmenter::fragmentOnBRICSBonds`.
//!
//! BRICS cuts acyclic bonds between atoms in 16 chemical environments
//! (`L1` to `L16`; there is no `L2`) when the pair of environments is one of
//! the listed bond types. Each side of a cut gets a dummy atom whose isotope
//! is the environment number of the atom it is attached to: `[4*]CCC`.
//!
//! - `Brics.findBonds` lists the bonds BRICS would cut with their labels
//!   (`FindBRICSBonds`).
//! - `Brics.breakBonds` cuts them all at once, or the given ones
//!   (`BreakBRICSBonds`, which without bonds is `FragmentOnBRICSBonds`).
//! - `Brics.decompose` is `BRICSDecompose`: the bond types are applied as
//!   reactions, group by group, to the molecule and to every fragment they
//!   produce, and the result is the set of canonical SMILES of the
//!   fragments that no reaction cuts further (or of every fragment met on
//!   the way). Cutting a bond can change the environment of the atoms next
//!   to it, so this is not always the same as cutting every bond
//!   `findBonds` lists; and a bond two bond types match is cut in both
//!   ways, giving fragments with each label.
//!
//! Like RDKit, `decompose` turns a cut double bond (type 7) into single
//! bonds to the dummies (`[7*]CC` from `CC=CC`), while `breakBonds` keeps
//! the double bond (`[7*]=CC`).
//!
//! Where RDKit's result depends on the order of the atoms, zchem's does not
//! (see "Fragmentation and stereoisomers" in `docs/rdkit-differences.md`):
//! a bond whose two atoms both fit both environments of a bond type gets
//! its labels by canonical atom rank.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const reaction = @import("reaction.zig");
const fragment = @import("fragment.zig");
const smiles_writer = @import("smiles_writer.zig");
const sanitize_mod = @import("sanitize.zig");
const canon = @import("canon.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;

/// The atom environments, as `environs` in `BRICS.py`. `L7a` and `L7b` are
/// the same pattern (both ends of a cut double bond).
pub const Environment = enum(u8) {
    L1,
    L3,
    L4,
    L5,
    L6,
    L7a,
    L7b,
    L8,
    L9,
    L10,
    L11,
    L12,
    L13,
    L14,
    L15,
    L16,

    /// The SMARTS pattern of the environment.
    pub fn smarts(self: Environment) []const u8 {
        return environment_smarts[@backingInt(self)];
    }

    /// The number the dummy atoms of this environment are labelled with.
    pub fn label(self: Environment) u16 {
        return environment_labels[@backingInt(self)];
    }
};

const environment_smarts = [_][]const u8{
    "[C;D3]([#0,#6,#7,#8])(=O)",
    "[O;D2]-;!@[#0,#6,#1]",
    "[C;!D1;!$(C=*)]-;!@[#6]",
    "[N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]",
    "[C;D3;!R](=O)-;!@[#0,#6,#7,#8]",
    "[C;D2,D3]-[#6]",
    "[C;D2,D3]-[#6]",
    "[C;!R;!D1;!$(C!-*)]",
    "[n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]",
    "[N;R;$(N(@C(=O))@[C,N,O,S])]",
    "[S;D2](-;!@[#0,#6])",
    "[S;D4]([#6,#0])(=O)(=O)",
    "[C;$(C(-;@[C,N,O,S])-;@[N,O,S])]",
    "[c;$(c(:[c,n,o,s]):[n,o,s])]",
    "[C;$(C(-;@C)-;@C)]",
    "[c;$(c(:c):c)]",
};

const environment_labels = [_]u16{ 1, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

const n_environments = environment_smarts.len;

/// One bond type: an acyclic bond between an atom in environment `a` and
/// one in environment `b`. `group` is the position of its list in
/// `reactionDefs`, which `decompose` works through in order.
pub const BondType = struct {
    group: u8,
    a: Environment,
    b: Environment,
    double: bool = false,
};

/// `reactionDefs` of `BRICS.py`, in order (the same list, flattened, as
/// `constructBRICSBondTypes` in `MolFragmenter.cpp`).
pub const bond_types = [_]BondType{
    .{ .group = 0, .a = .L1, .b = .L3 },
    .{ .group = 0, .a = .L1, .b = .L5 },
    .{ .group = 0, .a = .L1, .b = .L10 },
    .{ .group = 1, .a = .L3, .b = .L4 },
    .{ .group = 1, .a = .L3, .b = .L13 },
    .{ .group = 1, .a = .L3, .b = .L14 },
    .{ .group = 1, .a = .L3, .b = .L15 },
    .{ .group = 1, .a = .L3, .b = .L16 },
    .{ .group = 2, .a = .L4, .b = .L5 },
    .{ .group = 2, .a = .L4, .b = .L11 },
    .{ .group = 3, .a = .L5, .b = .L12 },
    .{ .group = 3, .a = .L5, .b = .L14 },
    .{ .group = 3, .a = .L5, .b = .L16 },
    .{ .group = 3, .a = .L5, .b = .L13 },
    .{ .group = 3, .a = .L5, .b = .L15 },
    .{ .group = 4, .a = .L6, .b = .L13 },
    .{ .group = 4, .a = .L6, .b = .L14 },
    .{ .group = 4, .a = .L6, .b = .L15 },
    .{ .group = 4, .a = .L6, .b = .L16 },
    .{ .group = 5, .a = .L7a, .b = .L7b, .double = true },
    .{ .group = 6, .a = .L8, .b = .L9 },
    .{ .group = 6, .a = .L8, .b = .L10 },
    .{ .group = 6, .a = .L8, .b = .L13 },
    .{ .group = 6, .a = .L8, .b = .L14 },
    .{ .group = 6, .a = .L8, .b = .L15 },
    .{ .group = 6, .a = .L8, .b = .L16 },
    .{ .group = 7, .a = .L9, .b = .L13 },
    .{ .group = 7, .a = .L9, .b = .L14 },
    .{ .group = 7, .a = .L9, .b = .L15 },
    .{ .group = 7, .a = .L9, .b = .L16 },
    .{ .group = 8, .a = .L10, .b = .L13 },
    .{ .group = 8, .a = .L10, .b = .L14 },
    .{ .group = 8, .a = .L10, .b = .L15 },
    .{ .group = 8, .a = .L10, .b = .L16 },
    .{ .group = 9, .a = .L11, .b = .L13 },
    .{ .group = 9, .a = .L11, .b = .L14 },
    .{ .group = 9, .a = .L11, .b = .L15 },
    .{ .group = 9, .a = .L11, .b = .L16 },
    .{ .group = 10, .a = .L13, .b = .L14 },
    .{ .group = 10, .a = .L13, .b = .L15 },
    .{ .group = 10, .a = .L13, .b = .L16 },
    .{ .group = 11, .a = .L14, .b = .L14 },
    .{ .group = 11, .a = .L14, .b = .L15 },
    .{ .group = 11, .a = .L14, .b = .L16 },
    .{ .group = 12, .a = .L15, .b = .L16 },
    .{ .group = 13, .a = .L16, .b = .L16 },
};

const n_groups = bond_types[bond_types.len - 1].group + 1;

fn bondSymbol(t: BondType) []const u8 {
    return if (t.double) "=" else "-";
}

/// `[$(A)]-;!@[$(B)]`: the bond pattern of a bond type.
fn bondSmarts(comptime t: BondType) []const u8 {
    return std.fmt.comptimePrint("[$({s})]{s};!@[$({s})]", .{ t.a.smarts(), bondSymbol(t), t.b.smarts() });
}

/// `[$(A):1]-;!@[$(B):2]>>[a*]-[*:1].[b*]-[*:2]`: the reaction
/// `BRICSDecompose` runs for a bond type.
fn reactionSmarts(comptime t: BondType) []const u8 {
    return std.fmt.comptimePrint("[$({s}):1]{s};!@[$({s}):2]>>[{d}*]-[*:1].[{d}*]-[*:2]", .{
        t.a.smarts(), bondSymbol(t), t.b.smarts(), t.a.label(), t.b.label(),
    });
}

const bond_smarts = blk: {
    var out: [bond_types.len][]const u8 = undefined;
    for (bond_types, 0..) |t, i| out[i] = bondSmarts(t);
    break :blk out;
};

const reaction_smarts = blk: {
    @setEvalBranchQuota(100_000);
    var out: [bond_types.len][]const u8 = undefined;
    for (bond_types, 0..) |t, i| out[i] = reactionSmarts(t);
    break :blk out;
};

/// A bond BRICS cuts: its atoms and the labels of the dummies that go on
/// them (`labels[k]` on the dummy bonded to `atoms[k]`).
pub const Bond = struct {
    atoms: [2]AtomIdx,
    labels: [2]u16,
};

pub const InitError = smarts.ParseError || reaction.ParseError;

pub const Error = sanitize_mod.SanitizeError || reaction.RunError;

/// Options of `decompose`, with RDKit's defaults.
pub const DecomposeOptions = struct {
    /// Fragments with fewer atoms than this, not counting dummies, are not
    /// made: a cut that would give one is not done (`minFragmentSize`).
    min_fragment_size: u32 = 1,
    /// Return every fragment met, the molecule itself included, not only
    /// the ones that cannot be cut further (`keepNonLeafNodes`).
    keep_non_leaf_nodes: bool = false,
    /// Cut one bond of the molecule at a time and stop there; the molecule
    /// and those fragments are returned (`singlePass`).
    single_pass: bool = false,
};

/// The compiled BRICS patterns and reactions. Build once, use for many
/// molecules; read-only after `init`.
pub const Brics = struct {
    allocator: Allocator,
    environments: [n_environments]Query,
    bonds: [bond_types.len]Query,
    reactions: [bond_types.len]reaction.Reaction,

    pub fn init(allocator: Allocator) InitError!Brics {
        var self: Brics = .{ .allocator = allocator, .environments = undefined, .bonds = undefined, .reactions = undefined };
        var n_env: usize = 0;
        var n_bonds: usize = 0;
        var n_rxn: usize = 0;
        errdefer {
            for (self.environments[0..n_env]) |*q| q.deinit();
            for (self.bonds[0..n_bonds]) |*q| q.deinit();
            for (self.reactions[0..n_rxn]) |*r| r.deinit();
        }
        for (&self.environments, environment_smarts) |*q, text| {
            q.* = try smarts.parse(allocator, text, null);
            n_env += 1;
        }
        for (&self.bonds, bond_smarts) |*q, text| {
            q.* = try smarts.parse(allocator, text, null);
            n_bonds += 1;
        }
        for (&self.reactions, reaction_smarts) |*r, text| {
            r.* = try reaction.Reaction.parse(allocator, text, null);
            n_rxn += 1;
        }
        return self;
    }

    pub fn deinit(self: *Brics) void {
        for (&self.environments) |*q| q.deinit();
        for (&self.bonds) |*q| q.deinit();
        for (&self.reactions) |*r| r.deinit();
        self.* = undefined;
    }

    /// The bonds BRICS cuts in a sanitized molecule (`FindBRICSBonds`). A
    /// bond that several bond types match is listed once, with the labels
    /// of the first type in `bond_types` order. Bonds come in that order,
    /// then by bond index. The caller owns the slice.
    pub fn findBonds(self: *const Brics, allocator: Allocator, mol: *Mol) Allocator.Error![]Bond {
        return self.collect(allocator, mol, .first);
    }

    const Precedence = enum { first, last };

    /// Bonds matched by the bond types, each claimed by the first type to
    /// match it in `bond_types` order (`FindBRICSBonds`) or the last
    /// (`fragmentOnBRICSBonds`, which walks the list backwards).
    fn collect(self: *const Brics, allocator: Allocator, mol: *Mol, precedence: Precedence) Allocator.Error![]Bond {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        var target = try substructure.Target.init(scratch, mol);
        var env_ok: [n_environments]bool = undefined;
        for (&env_ok, &self.environments) |*ok, *q| ok.* = try target.hasMatch(q, .{});

        const claimed = try scratch.alloc(bool, mol.numBonds());
        @memset(claimed, false);
        var rank: ?[]const u32 = null;
        var out: std.ArrayList(Bond) = .empty;
        errdefer out.deinit(allocator);
        // Bonds of one type, with how they matched.
        const Found = struct { bond: BondIdx, atoms: [2]AtomIdx, both_ways: bool };
        var found: std.ArrayList(Found) = .empty;

        for (0..bond_types.len) |step| {
            const ti = if (precedence == .first) step else bond_types.len - 1 - step;
            const t = bond_types[ti];
            if (!env_ok[@backingInt(t.a)] or !env_ok[@backingInt(t.b)]) continue;
            var matches = try target.allMatches(scratch, &self.bonds[ti], .{ .uniquify = false, .max_matches = std.math.maxInt(usize) });
            found.clearRetainingCapacity();
            for (0..matches.len()) |k| {
                const m = matches.get(k);
                const bi = mol.bondBetween(m[0], m[1]).?;
                if (claimed[bi]) continue;
                for (found.items) |*f| {
                    if (f.bond == bi) {
                        f.both_ways = true;
                        break;
                    }
                } else try found.append(scratch, .{ .bond = bi, .atoms = .{ m[0], m[1] }, .both_ways = false });
            }
            std.mem.sort(Found, found.items, {}, struct {
                fn lessThan(_: void, x: Found, y: Found) bool {
                    return x.bond < y.bond;
                }
            }.lessThan);
            for (found.items) |f| {
                claimed[f.bond] = true;
                var atoms = f.atoms;
                if (f.both_ways and t.a.label() != t.b.label()) {
                    // Both atoms fit both environments; RDKit labels by
                    // whichever mapping it finds first. The lower canonical
                    // rank takes environment `a`.
                    if (rank == null) {
                        rank = try canon.rankAtoms(scratch, mol, try mol.ringInfo(), .{});
                    }
                    if (rank.?[atoms[0]] > rank.?[atoms[1]]) std.mem.swap(AtomIdx, &atoms[0], &atoms[1]);
                }
                try out.append(allocator, .{ .atoms = atoms, .labels = .{ t.a.label(), t.b.label() } });
            }
        }
        return out.toOwnedSlice(allocator);
    }

    /// Cuts the molecule at BRICS bonds and sanitizes the result: at
    /// `bonds`, or when that is null at every bond BRICS cuts, labelled the
    /// way `fragmentOnBRICSBonds` labels them (a bond several types match
    /// gets the labels of the last). A cut double bond stays double to its
    /// dummies. The pieces stay in one molecule; `standardize.fragments`
    /// splits it. The caller owns the result.
    pub fn breakBonds(self: *const Brics, allocator: Allocator, mol: *Mol, bonds: ?[]const Bond) Error!Mol {
        const owned = if (bonds == null) try self.collect(allocator, mol, .last) else null;
        defer if (owned) |o| allocator.free(o);
        const list = bonds orelse owned.?;

        const indices = try allocator.alloc(BondIdx, list.len);
        defer allocator.free(indices);
        const labels = try allocator.alloc([2]u16, list.len);
        defer allocator.free(labels);
        for (list, indices, labels) |b, *idx, *lab| {
            idx.* = mol.bondBetween(b.atoms[0], b.atoms[1]) orelse return error.InvalidReaction;
            // The dummy that replaces the bond's `begin` is bonded to `end`.
            const begin = mol.bonds.items[idx.*].begin;
            lab.* = if (begin == b.atoms[0]) .{ b.labels[1], b.labels[0] } else b.labels;
        }
        var out = fragment.fragmentOnBonds(allocator, mol, indices, .{ .dummy_labels = labels }) catch |err| switch (err) {
            error.InvalidBond => return error.InvalidReaction,
            error.OutOfMemory => return error.OutOfMemory,
        };
        errdefer out.deinit();
        try reaction.sanitizeProduct(allocator, &out);
        return out;
    }

    /// The BRICS decomposition of a sanitized molecule (`BRICSDecompose`):
    /// canonical SMILES, sorted, owned by the caller (free with
    /// `freeSmiles`). A molecule without BRICS bonds gives itself.
    pub fn decompose(self: *const Brics, allocator: Allocator, mol: *const Mol, options: DecomposeOptions) Error![][]u8 {
        // `a` holds the nodes (names and molecules); `scratch` what one
        // node's reactions make, dropped before the next node. Products
        // that become nodes are copied to `a`.
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var scratch_arena = std.heap.ArenaAllocator.init(allocator);
        defer scratch_arena.deinit();
        const scratch = scratch_arena.allocator();

        var all_nodes: std.StringHashMapUnmanaged(void) = .empty;
        var found: std.ArrayList([]const u8) = .empty;
        var active: std.StringArrayHashMapUnmanaged(Mol) = .empty;

        var start = try mol.clone(a);
        const start_smiles = try smiles_writer.write(a, &start, .{});
        try all_nodes.put(a, start_smiles, {});
        try found.append(a, start_smiles);
        try active.put(a, start_smiles, start);

        for (0..n_groups) |group| {
            var next_pool: std.StringArrayHashMapUnmanaged(Mol) = .empty;
            while (active.count() > 0) {
                const node_smiles = active.keys()[0];
                var node = active.values()[0];
                active.orderedRemoveAt(0);
                _ = scratch_arena.reset(.retain_capacity);
                var matched = false;
                for (bond_types, 0..) |t, ti| {
                    if (t.group != group) continue;
                    var sets = try self.reactions[ti].runReactant(scratch, &node, 0, .{});
                    for (0..sets.len()) |si| {
                        const products = sets.get(si);
                        std.debug.assert(products.len == 2);
                        var names: [2]?[]const u8 = .{ null, null };
                        var seq_ok = true;
                        for (products, 0..) |*p, k| {
                            // RDKit skips a product it cannot sanitize (and
                            // then fails on it); zchem leaves it out.
                            fragment.sanitizeKeepingStereo(scratch, p) catch |err| switch (err) {
                                error.OutOfMemory => return error.OutOfMemory,
                                else => continue,
                            };
                            if (options.min_fragment_size > 0 and realAtoms(p) < options.min_fragment_size) {
                                seq_ok = false;
                                break;
                            }
                            names[k] = try fragment.canonicalSmiles(scratch, p);
                        }
                        if (!seq_ok) continue;
                        matched = true;
                        for (products, names) |*p, name| {
                            const n = name orelse continue;
                            const gop = try all_nodes.getOrPut(a, n);
                            if (gop.found_existing) continue;
                            gop.key_ptr.* = try a.dupe(u8, n);
                            try found.append(a, gop.key_ptr.*);
                            if (!options.single_pass) try active.put(a, gop.key_ptr.*, try p.clone(a));
                        }
                    }
                }
                if (options.single_pass or options.keep_non_leaf_nodes or !matched) {
                    try next_pool.put(a, node_smiles, node);
                }
            }
            active = next_pool;
        }

        const names: []const []const u8 = if (options.single_pass or options.keep_non_leaf_nodes) found.items else active.keys();
        return sortedCopy(allocator, names);
    }
};

/// Atoms other than dummies.
fn realAtoms(m: *const Mol) u32 {
    var n: u32 = 0;
    for (m.atoms.items) |atom| {
        if (atom.atomic_num != 0) n += 1;
    }
    return n;
}

fn lessThanString(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

/// Copies of `names`, sorted bytewise, owned by `allocator`.
pub fn sortedCopy(allocator: Allocator, names: []const []const u8) Allocator.Error![][]u8 {
    const out = try allocator.alloc([]u8, names.len);
    var n: usize = 0;
    errdefer {
        for (out[0..n]) |s| allocator.free(s);
        allocator.free(out);
    }
    for (names) |s| {
        out[n] = try allocator.dupe(u8, s);
        n += 1;
    }
    std.mem.sort([]u8, out, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return lessThanString({}, x, y);
        }
    }.lessThan);
    return out;
}

/// Frees what `decompose` returned.
pub fn freeSmiles(allocator: Allocator, list: [][]u8) void {
    for (list) |s| allocator.free(s);
    allocator.free(list);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

/// The expected SMILES, each canonicalized by zchem, sorted.
fn expectSet(got: []const []const u8, want: []const []const u8) !void {
    var canon_want: std.ArrayList([]u8) = .empty;
    defer {
        for (canon_want.items) |s| testing.allocator.free(s);
        canon_want.deinit(testing.allocator);
    }
    for (want) |w| {
        var m = try root.parseSmiles(testing.allocator, w, .{});
        defer m.deinit();
        try canon_want.append(testing.allocator, try root.writeSmiles(testing.allocator, &m, .{}));
    }
    std.mem.sort([]u8, canon_want.items, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return lessThanString({}, x, y);
        }
    }.lessThan);
    errdefer {
        std.debug.print("got:", .{});
        for (got) |g| std.debug.print(" {s}", .{g});
        std.debug.print("\nwant:", .{});
        for (canon_want.items) |g| std.debug.print(" {s}", .{g});
        std.debug.print("\n", .{});
    }
    try testing.expectEqual(canon_want.items.len, got.len);
    for (canon_want.items, got) |w, g| try testing.expectEqualStrings(w, g);
}

fn expectDecompose(brics: *const Brics, smiles: []const u8, options: DecomposeOptions, want: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const got = try brics.decompose(testing.allocator, &m, options);
    defer freeSmiles(testing.allocator, got);
    try expectSet(got, want);
}

// Expected values: RDKit 2026.09.2 (`BRICS.py` doctests and runs).
test "brics decompose" {
    var brics = try Brics.init(testing.allocator);
    defer brics.deinit();
    try expectDecompose(&brics, "CCCOCC", .{}, &.{ "[3*]O[3*]", "[4*]CC", "[4*]CCC" });
    try expectDecompose(&brics, "CCCOCC", .{ .keep_non_leaf_nodes = true }, &.{ "CCCOCC", "[3*]OCC", "[3*]OCCC", "[3*]O[3*]", "[4*]CC", "[4*]CCC" });
    try expectDecompose(&brics, "CCCOCC", .{ .keep_non_leaf_nodes = true, .min_fragment_size = 2 }, &.{ "CCCOCC", "[3*]OCC", "[3*]OCCC", "[4*]CC", "[4*]CCC" });
    try expectDecompose(&brics, "CCCOCC", .{ .keep_non_leaf_nodes = true, .min_fragment_size = 3 }, &.{ "CCCOCC", "[3*]OCC", "[4*]CCC" });
    try expectDecompose(&brics, "CCCOCC", .{ .min_fragment_size = 2 }, &.{ "[3*]OCC", "[3*]OCCC", "[4*]CC", "[4*]CCC" });
    try expectDecompose(&brics, "CCCOCc1cc(c2ncccc2)ccc1", .{}, &.{ "[14*]c1ccccn1", "[16*]c1cccc([16*])c1", "[3*]O[3*]", "[4*]CCC", "[4*]C[8*]" });
    try expectDecompose(&brics, "CCCOCc1cc(c2ncccc2)ccc1", .{ .single_pass = true }, &.{ "CCCOCc1cccc(-c2ccccn2)c1", "[14*]c1ccccn1", "[16*]c1cccc(-c2ccccn2)c1", "[16*]c1cccc(COCCC)c1", "[3*]OCCC", "[3*]OCc1cccc(-c2ccccn2)c1", "[4*]CCC", "[4*]Cc1cccc(-c2ccccn2)c1", "[8*]COCCC" });
    try expectDecompose(&brics, "CNC(=O)C1=NC=CC(OC2=CC=C(NC(=O)NC3=CC(=C(Cl)C=C3)C(F)(F)F)C=C2)=C1", .{}, &.{ "[1*]C([1*])=O", "[1*]C([6*])=O", "[14*]c1cc([16*])ccn1", "[16*]c1ccc(Cl)c([16*])c1", "[16*]c1ccc([16*])cc1", "[3*]O[3*]", "[5*]NC", "[5*]N[5*]", "[8*]C(F)(F)F" });
    try expectDecompose(&brics, "CC=CC", .{}, &.{"[7*]CC"});
    // Allene marks stay with the configuration (zchem only: RDKit has no
    // allene stereo).
    try expectDecompose(&brics, "c1ccccc1OC(C)=[C@]=CC", .{}, &.{ "[16*]c1ccccc1", "[3*]OC(C)=[C@]=CC" });
    try expectDecompose(&brics, "CCOC(c1ccccc1)=[C@@]=CC", .{}, &.{ "[3*]OC(=[C@@]=CC)c1ccccc1", "[4*]CC" });
    try expectDecompose(&brics, "C[C@H](N)C(=O)OCc1ccccc1", .{}, &.{ "[1*]C(=O)[C@H](C)N", "[16*]c1ccccc1", "[3*]O[3*]", "[4*]C[8*]" });
    // No BRICS bond: the molecule itself; ring bonds are never cut.
    try expectDecompose(&brics, "O=C1NCCC1", .{}, &.{"O=C1CCCN1"});
    try expectDecompose(&brics, "CC1(C)CCCCC1", .{}, &.{"CC1(C)CCCCC1"});
    // A centre whose arms become equal on the way keeps its configuration
    // for the cuts that make them differ again (`[3*]OCC(CO[3*])...` has no
    // mark, `[3*]OC[C@@H](C[4*])...` from it has one).
    try expectDecompose(&brics, "CCOC[C@H](COC(=O)CC)OP(=O)(O)O", .{ .keep_non_leaf_nodes = true }, &.{ "CCOC[C@H](COC(=O)CC)OP(=O)(O)O", "[1*]C(=O)CC", "[3*]OC(=O)CC", "[3*]OCC", "[3*]OCC(CO[3*])OP(=O)(O)O", "[3*]OCC([4*])CO[3*]", "[3*]OC[C@@H](COCC)OP(=O)(O)O", "[3*]OC[C@@H](C[4*])OP(=O)(O)O", "[3*]OC[C@@H]([4*])COC(=O)CC", "[3*]OC[C@@H]([4*])C[4*]", "[3*]OC[C@H](COC(=O)CC)OP(=O)(O)O", "[3*]OC[C@H](C[4*])OP(=O)(O)O", "[3*]OC[C@H]([4*])COCC", "[3*]OC[C@H]([4*])C[4*]", "[3*]OP(=O)(O)O", "[3*]O[3*]", "[4*]CC", "[4*]CC(C[4*])OP(=O)(O)O", "[4*]CC([4*])C[4*]", "[4*]C[C@@H](COCC)OP(=O)(O)O", "[4*]C[C@@H]([4*])COC(=O)CC", "[4*]C[C@H](COC(=O)CC)OP(=O)(O)O", "[4*]C[C@H]([4*])COCC", "[4*][C@H](COCC)COC(=O)CC" });
}

fn expectFind(brics: *const Brics, smiles: []const u8, want: []const Bond) !void {
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const got = try brics.findBonds(testing.allocator, &m);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(Bond, want, got);
}

test "brics bonds" {
    var brics = try Brics.init(testing.allocator);
    defer brics.deinit();
    try expectFind(&brics, "CCCOCC", &.{ .{ .atoms = .{ 3, 2 }, .labels = .{ 3, 4 } }, .{ .atoms = .{ 3, 4 }, .labels = .{ 3, 4 } } });
    try expectFind(&brics, "CCCOCCC(=O)c1ccccc1", &.{
        .{ .atoms = .{ 3, 2 }, .labels = .{ 3, 4 } },
        .{ .atoms = .{ 3, 4 }, .labels = .{ 3, 4 } },
        .{ .atoms = .{ 6, 8 }, .labels = .{ 6, 16 } },
    });
    try expectFind(&brics, "CC=CC", &.{.{ .atoms = .{ 1, 2 }, .labels = .{ 7, 7 } }});
    try expectFind(&brics, "O=C1NCCC1", &.{});
    try expectFind(&brics, "CC1(C)CCCCC1", &.{});

    const cases = [_]struct { []const u8, []const u8 }{
        .{ "CCCOCC", "[3*]O[3*].[4*]CC.[4*]CCC" },
        .{ "CCCOCCC(=O)c1ccccc1", "[16*]c1ccccc1.[3*]O[3*].[4*]CCC.[4*]CCC([6*])=O" },
        .{ "CC=CC", "[7*]=CC.[7*]=CC" },
        .{ "C[C@H](N)C(=O)OCc1ccccc1", "[1*]C(=O)[C@H](C)N.[16*]c1ccccc1.[3*]O[3*].[4*]C[8*]" },
    };
    for (cases) |c| {
        var m = try root.parseSmiles(testing.allocator, c[0], .{});
        defer m.deinit();
        var broken = try brics.breakBonds(testing.allocator, &m, null);
        defer broken.deinit();
        const text = try root.writeSmiles(testing.allocator, &broken, .{});
        defer testing.allocator.free(text);
        var want = try root.parseSmiles(testing.allocator, c[1], .{});
        defer want.deinit();
        const want_text = try root.writeSmiles(testing.allocator, &want, .{});
        defer testing.allocator.free(want_text);
        try testing.expectEqualStrings(want_text, text);
    }

    // Both atoms of the bond fit L13 and L15; RDKit's labels depend on the
    // atom order, zchem's do not.
    var texts: [3][]u8 = undefined;
    for ([_][]const u8{ "C1CCN2CCCC2(C1)C34CCCN3CCC(C)C4", "C1CC2(C34CCCN3CCCC4)CC(C)CCN2C1", "CC1CCN2C(C34CCCN3CCCC4)(CCC2)C1" }, &texts) |s, *t| {
        var x = try root.parseSmiles(testing.allocator, s, .{});
        defer x.deinit();
        var cut = try brics.breakBonds(testing.allocator, &x, null);
        defer cut.deinit();
        t.* = try root.writeSmiles(testing.allocator, &cut, .{});
    }
    defer for (texts) |t| testing.allocator.free(t);
    try testing.expectEqualStrings(texts[0], texts[1]);
    try testing.expectEqualStrings(texts[0], texts[2]);

    // A chosen subset of the bonds.
    var m = try root.parseSmiles(testing.allocator, "CCCOCC", .{});
    defer m.deinit();
    var broken = try brics.breakBonds(testing.allocator, &m, &.{.{ .atoms = .{ 3, 2 }, .labels = .{ 3, 4 } }});
    defer broken.deinit();
    const text = try root.writeSmiles(testing.allocator, &broken, .{});
    defer testing.allocator.free(text);
    var want = try root.parseSmiles(testing.allocator, "[3*]OCC.[4*]CCC", .{});
    defer want.deinit();
    const want_text = try root.writeSmiles(testing.allocator, &want, .{});
    defer testing.allocator.free(want_text);
    try testing.expectEqualStrings(want_text, text);
}
