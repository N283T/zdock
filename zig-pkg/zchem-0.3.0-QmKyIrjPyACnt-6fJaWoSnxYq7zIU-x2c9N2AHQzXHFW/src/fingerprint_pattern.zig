//! Pattern fingerprint for substructure screening (RDKit
//! `Chem.PatternFingerprint`, `PatternFingerprints.cpp`).
//!
//! A handful of generic SMARTS patterns (chains, branches, small rings) is
//! matched against the molecule. Every mapping of a pattern sets one bit
//! that hashes the elements and bond types it landed on, and one bit that
//! only counts mappings. If A is a substructure of B, every bit of A's
//! fingerprint is set in B's, so a failed bit test rules a candidate out
//! without a substructure search.
//!
//! The bits are identical to RDKit's for molecules both toolkits perceive
//! the same way. The tautomer variant is not supported. For a query
//! (SMARTS), `QueryScreen` gives the bits every match must have; RDKit
//! instead fingerprints the query molecule, leaving out the bits of atoms
//! and bonds that carry a query.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const fingerprint = @import("fingerprint.zig");

const Mol = mol_mod.Mol;
const Query = query_mod.Query;

/// RDKit's `pqs`, in order: the position of a pattern is hashed.
pub const patterns = [_][]const u8{
    "[*]~[*]",
    "[*]~[*]~[*]",
    "[R]~1~[R]~[R]~1",
    "[*]~[*](~[*])~[*]",
    "[R]~1[R]~[R]~[R]~1",
    "[*]~[*]~[*](~[*])~[*]",
    "[R]~1~[R]~[R]~[R]~[R]~1",
    "[R]~1~[R]~[R]~[R]~[R]~[R]~1",
    "[R](@[R])(@[R])~[R]~[R](@[R])(@[R])",
    "[R](@[R])(@[R])~[R]@[R]~[R](@[R])(@[R])",
    "[*]~[R](@[R])@[R](@[R])~[*]",
    "[*]~[R](@[R])@[R]@[R](@[R])~[*]",
    "[*]",
};

/// RDKit's default size.
pub const default_size = 2048;

/// The compiled patterns. Immutable once built; one generator serves any
/// number of molecules.
pub const Generator = struct {
    queries: [patterns.len]Query,

    pub fn init(allocator: Allocator) Allocator.Error!Generator {
        var self: Generator = undefined;
        var done: usize = 0;
        errdefer for (self.queries[0..done]) |*q| q.deinit();
        for (patterns, &self.queries) |text, *q| {
            q.* = smarts.parse(allocator, text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done += 1;
        }
        return self;
    }

    pub fn deinit(self: *Generator) void {
        for (&self.queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// Computes the fingerprint of the sanitized molecule into `words`,
    /// which must hold `fingerprint.wordCount(n_bits)` words and is
    /// overwritten.
    pub fn bits(self: *const Generator, allocator: Allocator, mol: *Mol, n_bits: usize, words: []u64) Allocator.Error!void {
        return self.bitsInterruptible(allocator, mol, n_bits, words, null);
    }

    /// `bits` with a way out: an atom with very many neighbours has more
    /// mappings of the branched patterns than anyone wants to wait for.
    /// When `interrupt.interrupted` is set afterwards, `words` is garbage.
    pub fn bitsInterruptible(
        self: *const Generator,
        allocator: Allocator,
        mol: *Mol,
        n_bits: usize,
        words: []u64,
        interrupt: ?*substructure.Interrupt,
    ) Allocator.Error!void {
        std.debug.assert(n_bits > 0 and words.len == fingerprint.wordCount(n_bits));
        @memset(words, 0);
        var target = try substructure.Target.init(allocator, mol);
        defer target.deinit();

        for (&self.queries, 1..) |*q, number| {
            // Every mapping counts, symmetric ones included.
            var matches = try target.allMatches(allocator, q, .{
                .uniquify = false,
                .max_matches = std.math.maxInt(usize),
                .interrupt = interrupt,
            });
            defer matches.deinit();
            if (interrupt) |i| {
                if (i.interrupted) return;
            }

            const pattern_id: u32 = @intCast(number);
            var count_id: u32 = pattern_id + q.numAtoms() + q.numBonds();
            for (0..matches.len()) |i| {
                const map = matches.get(i);
                // One bit per occurrence: the hash is chained, so the n-th
                // mapping of a pattern always sets the same bit.
                count_id = fingerprint.hashCombine(count_id, 0xBEEF);
                setBit(words, count_id % n_bits);

                var id = pattern_id;
                for (map) |atom| id = fingerprint.hashCombine(id, mol.atoms.items[atom].atomic_num);
                for (q.pattern.bonds) |qbond| {
                    const bond = mol.bonds.items[mol.bondBetween(map[qbond.begin], map[qbond.end]).?];
                    id = fingerprint.hashCombine(id, fingerprint.bondTypeCode(bond));
                }
                setBit(words, id % n_bits);
            }
        }
    }

    /// Fingerprint of a size fixed at compile time.
    pub fn bitVector(self: *const Generator, comptime n_bits: usize, allocator: Allocator, mol: *Mol) Allocator.Error!fingerprint.BitVector(n_bits) {
        var out: fingerprint.BitVector(n_bits) = .{};
        try self.bits(allocator, mol, n_bits, &out.words);
        return out;
    }
};

// ---------------------------------------------------------------------------
// Screening a query.

/// Atomic number every atom matching the expression has, if there is one.
fn requiredElement(query: *const Query, expr: query_mod.ExprIdx) ?u8 {
    return switch (query.atom_exprs[expr]) {
        .element, .aliphatic_element, .aromatic_element => |z| z,
        .both => |c| requiredElement(query, c[0]) orelse requiredElement(query, c[1]),
        .either => |c| blk: {
            const a = requiredElement(query, c[0]) orelse break :blk null;
            const b = requiredElement(query, c[1]) orelse break :blk null;
            break :blk if (a == b) a else null;
        },
        // The atom is the first atom of the environment.
        .recursive => |r| requiredElement(query, query.recursive[r].atoms[0].expr),
        else => null,
    };
}

/// What a bond expression guarantees about every bond matching it.
const BondFacts = struct {
    /// The bond has this order, and the order decides what is hashed for
    /// it. Only single, double and aromatic qualify: a triple bond can be
    /// flagged aromatic and is then hashed as aromatic.
    order: ?mol_mod.BondOrder = null,
    /// The bond is of a kind that closes rings (not dative, not zero
    /// order), so a cycle of such bonds in the query is a ring in the
    /// target.
    closes_rings: bool = false,
};

fn bondFacts(query: *const Query, expr: query_mod.ExprIdx) BondFacts {
    return switch (query.bond_exprs[expr]) {
        .any, .not => .{},
        .order => |o| switch (o) {
            .single, .double, .aromatic => .{ .order = o, .closes_rings = true },
            .triple, .quadruple => .{ .closes_rings = true },
            .dative, .zero => .{},
        },
        .single_or_aromatic, .in_ring => .{ .closes_rings = true },
        .ring_count => |r| .{ .closes_rings = r.min >= 1 },
        .both => |c| blk: {
            const a = bondFacts(query, c[0]);
            const b = bondFacts(query, c[1]);
            break :blk .{ .order = a.order orelse b.order, .closes_rings = a.closes_rings or b.closes_rings };
        },
        .either => |c| blk: {
            const a = bondFacts(query, c[0]);
            const b = bondFacts(query, c[1]);
            break :blk .{
                .order = if (a.order != null and b.order != null and a.order.? == b.order.?) a.order else null,
                .closes_rings = a.closes_rings and b.closes_rings,
            };
        },
    };
}

/// Environments every match must contain: those reached from an atom's
/// expression through conjunctions only, and the ones inside them.
fn collectRequired(allocator: Allocator, query: *const Query, expr: query_mod.ExprIdx, out: *std.ArrayList(u32)) Allocator.Error!void {
    switch (query.atom_exprs[expr]) {
        .both => |c| {
            try collectRequired(allocator, query, c[0], out);
            try collectRequired(allocator, query, c[1], out);
        },
        .recursive => |r| {
            if (std.mem.indexOfScalar(u32, out.items, r) != null) return;
            try out.append(allocator, r);
            for (query.recursive[r].atoms) |a| try collectRequired(allocator, query, a.expr, out);
        },
        else => {},
    }
}

/// Query screening, on the `Generator` because it shares the patterns.
pub const QueryScreen = struct {
    /// Computes into `words` bits that every molecule matching `query` has
    /// in its fingerprint of the same size (`bits`): a candidate lacking
    /// one of them cannot match, and `isSubset(words, fingerprint)` rules
    /// it out without a search. The more of the query is written as plain
    /// elements and bond orders, the more bits there are; `[!#6]~*` gives
    /// almost none, which is correct and screens nothing.
    ///
    /// The query is treated as a molecule whose atoms and bonds are partly
    /// unknown. A mapping of a pattern onto the query graph is a mapping
    /// onto every molecule containing it, so the bits that count mappings
    /// always hold. The bit that hashes the elements and bond types of a
    /// mapping is set when the query fixes all of them. A cycle counts as a
    /// ring only if none of its bonds can match a dative or zero-order
    /// bond, which do not close rings. Environments (`$(...)`) that every
    /// match must contain add their element bits the same way.
    pub fn bits(
        generator: *const Generator,
        allocator: Allocator,
        query: *const Query,
        n_bits: usize,
        words: []u64,
        interrupt: ?*substructure.Interrupt,
    ) Allocator.Error!void {
        std.debug.assert(n_bits > 0 and words.len == fingerprint.wordCount(n_bits));
        @memset(words, 0);
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        try patternBits(generator, arena, query, &query.pattern, true, n_bits, words, interrupt);
        var required: std.ArrayList(u32) = .empty;
        for (query.pattern.atoms) |a| try collectRequired(arena, query, a.expr, &required);
        for (required.items) |r| {
            if (interrupt) |i| if (i.interrupted) return;
            try patternBits(generator, arena, query, &query.recursive[r], false, n_bits, words, interrupt);
        }
    }

    fn patternBits(
        generator: *const Generator,
        arena: Allocator,
        query: *const Query,
        pattern: *const query_mod.Pattern,
        count_bits: bool,
        n_bits: usize,
        words: []u64,
        interrupt: ?*substructure.Interrupt,
    ) Allocator.Error!void {
        // The query graph as a molecule: unknown atoms are dummies, bonds
        // that may not close rings are zero-order.
        var mol = Mol.init(arena);
        const atom_known = try arena.alloc(bool, pattern.atoms.len);
        for (pattern.atoms, atom_known) |qatom, *known| {
            const z = requiredElement(query, qatom.expr);
            known.* = z != null;
            _ = try mol.addAtom(.{ .atomic_num = z orelse 0, .no_implicit = true });
        }
        // Per bond of `mol`: whether the query fixes what is hashed for it.
        var bond_known: std.ArrayList(bool) = .empty;
        for (pattern.bonds) |qbond| {
            const facts = bondFacts(query, qbond.expr);
            const order: mol_mod.BondOrder = facts.order orelse if (facts.closes_rings) .single else .zero;
            // A second bond between two atoms matches nothing.
            if (qbond.begin == qbond.end or mol.bondBetween(qbond.begin, qbond.end) != null) continue;
            _ = try mol.addBond(qbond.begin, qbond.end, order);
            try bond_known.append(arena, facts.order != null);
        }

        var target = try substructure.Target.init(arena, &mol);
        for (&generator.queries, 1..) |*q, number| {
            var matches = try target.allMatches(arena, q, .{
                .uniquify = false,
                .max_matches = std.math.maxInt(usize),
                .interrupt = interrupt,
            });
            defer matches.deinit();
            if (interrupt) |i| if (i.interrupted) return;

            const pattern_id: u32 = @intCast(number);
            var count_id: u32 = pattern_id + q.numAtoms() + q.numBonds();
            for (0..matches.len()) |i| {
                const map = matches.get(i);
                count_id = fingerprint.hashCombine(count_id, 0xBEEF);
                if (count_bits) setBit(words, count_id % n_bits);

                var id = pattern_id;
                var known = true;
                for (map) |atom| {
                    known = known and atom_known[atom];
                    id = fingerprint.hashCombine(id, mol.atoms.items[atom].atomic_num);
                }
                for (q.pattern.bonds) |gbond| {
                    const bi = mol.bondBetween(map[gbond.begin], map[gbond.end]).?;
                    known = known and bond_known.items[bi];
                    id = fingerprint.hashCombine(id, fingerprint.bondTypeCode(mol.bonds.items[bi]));
                }
                if (known) setBit(words, id % n_bits);
            }
        }
    }
};

fn setBit(words: []u64, bit: usize) void {
    words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
}

/// Whether every bit of `sub` is set in `super`: the screening test. False
/// means the molecule behind `sub` cannot be a substructure of the one
/// behind `super`.
pub fn isSubset(sub: []const u64, super: []const u64) bool {
    std.debug.assert(sub.len == super.len);
    for (sub, super) |a, b| {
        if (a & ~b != 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectPattern(generator: *const Generator, smiles: []const u8, expected: []const u16) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const fp = try generator.bitVector(256, testing.allocator, &m);
    var on: std.ArrayList(u16) = .empty;
    defer on.deinit(testing.allocator);
    for (0..256) |bit| {
        if (fp.isSet(bit)) try on.append(testing.allocator, @intCast(bit));
    }
    try testing.expectEqualSlices(u16, expected, on.items);
}

// Chem.PatternFingerprint(mol, fpSize=256) of RDKit 2026.09.2.
test "bits agree with RDKit" {
    var generator = try Generator.init(testing.allocator);
    defer generator.deinit();
    try expectPattern(&generator, "CCO", &.{ 9, 10, 15, 37, 54, 106, 110, 173, 178, 199, 212, 217, 247, 254 });
    try expectPattern(&generator, "c1ccccc1", &.{
        9,   11,  15,  21,  29,  37,  38,  71,  105, 107, 110, 130, 131, 133, 134,
        136, 137, 138, 140, 141, 151, 154, 155, 158, 169, 173, 178, 185, 190, 195,
        199, 204, 209, 212, 213, 217, 227, 228, 230, 235, 239, 251, 254,
    });
    try expectPattern(&generator, "C1CC1N", &.{
        9,   10,  14,  15,  20,  37,  84,  86,  92,  97,  99,  105, 110,
        134, 136, 137, 141, 155, 158, 161, 167, 169, 173, 177, 186, 190,
        195, 197, 199, 203, 209, 212, 213, 217, 219, 227, 235, 254,
    });
    // Atoms without bonds only match the single-atom pattern.
    try expectPattern(&generator, "[Na+].[Cl-]", &.{ 0, 10, 37, 212 });
    try expectPattern(&generator, "C", &.{ 15, 37 });
    // Hydrogens kept as atoms take part like any other atom.
    try expectPattern(&generator, "[2H]O[2H]", &.{ 9, 37, 110, 127, 173, 199, 204, 212, 217, 240, 242, 254 });
    try expectPattern(&generator, "", &.{});
}

test "a substructure's bits are a subset" {
    var generator = try Generator.init(testing.allocator);
    defer generator.deinit();
    var aspirin = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer aspirin.deinit();
    const whole = try generator.bitVector(2048, testing.allocator, &aspirin);
    const parts = [_][]const u8{ "c1ccccc1", "CC(=O)O", "OC(=O)c1ccccc1O", "CC(=O)Oc1ccccc1" };
    for (parts) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        const part = try generator.bitVector(2048, testing.allocator, &m);
        try testing.expect(isSubset(&part.words, &whole.words));
        try testing.expect(!isSubset(&whole.words, &part.words));
    }
    var other = try parseSmiles(testing.allocator, "c1ccncc1", .{});
    defer other.deinit();
    const pyridine = try generator.bitVector(2048, testing.allocator, &other);
    try testing.expect(!isSubset(&pyridine.words, &whole.words));
}

test "a query's screening bits are in every molecule it matches" {
    const a = testing.allocator;
    var generator = try Generator.init(a);
    defer generator.deinit();

    const patterns_ = [_][]const u8{
        "c1ccccc1",                    "c[OX2H]",               "C(=O)[OH]",      "[NX3;H2,H1;!$(NC=O)]",
        "[#6]1~[#6]~[#6]~[#6]~[#6]~1", "[F,Cl,Br,I]",           "[$(C=O)]N",      "[R2]",
        "C=C-C=O",                     "[#7]-[#6](=[#8])-[#6]", "c:n",            "[C;$(C(=O)O)]",
        "*~*~*",                       "[!#6]~[!#6]",           "C#N",            "[#6]@[#7]",
        "C1CC1",                       "[C,N]1~*~*~*~1",        "N->[Cu]",        "C.C=O",
        "[$([#6]-[#8]),$([#6]-[#7])]", "[CX4][Cl,Br]",          "c1ccc2ccccc2c1", "[S;D2](-C)-C",
    };
    const molecules = [_][]const u8{
        "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OC(=O)CC(O)(CC(O)=O)C(O)=O",
        "c1ccc2ccccc2c1",        "C1CC1C(=O)NCc1ccncc1",         "N#Cc1ccccc1Cl",
        "CSCC[C@H](N)C(=O)O",    "[NH3]->[Cu]",                  "ClC(Cl)Cl.CC=O",
        "O=C1CCCN1",             "C=CC(=O)OC",                   "FC(F)(F)c1ccc(Br)cc1",
        "C1CC2CCC1C2",           "OCC1OC(O)C(O)C(O)C1O",         "CCN(CC)CC",
    };
    var screened: usize = 0;
    var matched: usize = 0;
    for (patterns_) |text| {
        var query = try smarts.parse(a, text, null);
        defer query.deinit();
        var screen: fingerprint.BitVector(default_size) = .{};
        try QueryScreen.bits(&generator, a, &query, default_size, &screen.words, null);
        for (molecules) |smi| {
            var m = try parseSmiles(a, smi, .{});
            defer m.deinit();
            const fp = try generator.bitVector(default_size, a, &m);
            const passes = isSubset(&screen.words, &fp.words);
            if (try substructure.hasMatch(a, &m, &query, .{})) {
                matched += 1;
                try testing.expect(passes);
            } else if (!passes) screened += 1;
        }
    }
    // The property above is the point; these show the test has teeth.
    try testing.expect(matched > 40);
    try testing.expect(screened > 150);
}

test "a query that fixes nothing screens nothing" {
    const a = testing.allocator;
    var generator = try Generator.init(a);
    defer generator.deinit();
    var query = try smarts.parse(a, "[!#6]", null);
    defer query.deinit();
    var screen: fingerprint.BitVector(default_size) = .{};
    try QueryScreen.bits(&generator, a, &query, default_size, &screen.words, null);
    // One atom: the single-atom pattern's counting bit only.
    try testing.expect(fingerprint.popCount(&screen.words) <= 1);

    // A ring closed by a bond that may be dative is not known to be a ring.
    var loose = try smarts.parse(a, "C1~C~C~1", null);
    defer loose.deinit();
    var tight = try smarts.parse(a, "C1CC1", null);
    defer tight.deinit();
    var loose_bits: fingerprint.BitVector(default_size) = .{};
    var tight_bits: fingerprint.BitVector(default_size) = .{};
    try QueryScreen.bits(&generator, a, &loose, default_size, &loose_bits.words, null);
    try QueryScreen.bits(&generator, a, &tight, default_size, &tight_bits.words, null);
    try testing.expect(fingerprint.popCount(&tight_bits.words) > fingerprint.popCount(&loose_bits.words));
}

test "an interrupted fingerprint frees its matches" {
    const a = testing.allocator;
    var generator = try Generator.init(a);
    defer generator.deinit();
    // A long chain: the first pattern has thousands of mappings, more than
    // the matcher takes steps between two looks at the interrupt.
    const chain: [3000]u8 = @splat('C');
    var m = try parseSmiles(a, &chain, .{});
    defer m.deinit();
    const Always = struct {
        fn requested() bool {
            return true;
        }
    };
    var interrupt: substructure.Interrupt = .{ .requested = Always.requested };
    var words: [fingerprint.wordCount(default_size)]u64 = undefined;
    try generator.bitsInterruptible(a, &m, default_size, &words, &interrupt);
    try testing.expect(interrupt.interrupted);
}
