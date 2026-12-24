//! MACCS keys: the 166 public MDL keys as defined by RDKit
//! (`MACCSkeys.GenMACCSKeys`, `Fingerprints/MACCS.cpp`).
//!
//! The fingerprint has 167 bits; bit `n` is key `n` and bit 0 is never set.
//! Neither is key 1 (isotope), which RDKit does not implement. Most keys ask
//! whether a SMARTS pattern occurs, some whether it occurs more than a
//! number of times (counting sets of atoms, not mappings), a few are element
//! tests, and two are computed directly: key 125 (more than one aromatic
//! ring) and key 166 (more than one fragment).
//!
//! Key 125 counts rings over zchem's relevant cycles where RDKit counts over
//! its symmetrized SSSR; see `descriptors.aromaticRingCount`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const fingerprint = @import("fingerprint.zig");
const descriptors = @import("descriptors.zig");

const Mol = mol_mod.Mol;
const Query = query_mod.Query;

pub const bit_count = 167;
pub const Bits = fingerprint.BitVector(bit_count);

const Key = struct {
    bit: u8,
    smarts: []const u8,
    /// The key is set when the pattern matches at least this many distinct
    /// sets of atoms.
    min_count: u8 = 1,
};

/// Keys defined by a pattern, by bit. Several bits share a pattern with
/// different thresholds.
pub const keys = [_]Key{
    .{ .bit = 8, .smarts = "[!#6!#1]1~*~*~*~1" },
    .{ .bit = 11, .smarts = "*1~*~*~*~1" },
    .{ .bit = 13, .smarts = "[#8]~[#7](~[#6])~[#6]" },
    .{ .bit = 14, .smarts = "[#16]-[#16]" },
    .{ .bit = 15, .smarts = "[#8]~[#6](~[#8])~[#8]" },
    .{ .bit = 16, .smarts = "[!#6!#1]1~*~*~1" },
    .{ .bit = 17, .smarts = "[#6]#[#6]" },
    .{ .bit = 19, .smarts = "*1~*~*~*~*~*~*~1" },
    .{ .bit = 20, .smarts = "[#14]" },
    .{ .bit = 21, .smarts = "[#6]=[#6](~[!#6!#1])~[!#6!#1]" },
    .{ .bit = 22, .smarts = "*1~*~*~1" },
    .{ .bit = 23, .smarts = "[#7]~[#6](~[#8])~[#8]" },
    .{ .bit = 24, .smarts = "[#7]-[#8]" },
    .{ .bit = 25, .smarts = "[#7]~[#6](~[#7])~[#7]" },
    .{ .bit = 26, .smarts = "[#6]=@[#6](@*)@*" },
    .{ .bit = 28, .smarts = "[!#6!#1]~[CH2]~[!#6!#1]" },
    .{ .bit = 30, .smarts = "[#6]~[!#6!#1](~[#6])(~[#6])~*" },
    .{ .bit = 31, .smarts = "[!#6!#1]~[F,Cl,Br,I]" },
    .{ .bit = 32, .smarts = "[#6]~[#16]~[#7]" },
    .{ .bit = 33, .smarts = "[#7]~[#16]" },
    .{ .bit = 34, .smarts = "[CH2]=*" },
    .{ .bit = 36, .smarts = "[#16R]" },
    .{ .bit = 37, .smarts = "[#7]~[#6](~[#8])~[#7]" },
    .{ .bit = 38, .smarts = "[#7]~[#6](~[#6])~[#7]" },
    .{ .bit = 39, .smarts = "[#8]~[#16](~[#8])~[#8]" },
    .{ .bit = 40, .smarts = "[#16]-[#8]" },
    .{ .bit = 41, .smarts = "[#6]#[#7]" },
    .{ .bit = 43, .smarts = "[!#6!#1!H0]~*~[!#6!#1!H0]" },
    .{ .bit = 44, .smarts = "[!#1;!#6;!#7;!#8;!#9;!#14;!#15;!#16;!#17;!#35;!#53]" },
    .{ .bit = 45, .smarts = "[#6]=[#6]~[#7]" },
    .{ .bit = 47, .smarts = "[#16]~*~[#7]" },
    .{ .bit = 48, .smarts = "[#8]~[!#6!#1](~[#8])~[#8]" },
    .{ .bit = 49, .smarts = "[!+0]" },
    .{ .bit = 50, .smarts = "[#6]=[#6](~[#6])~[#6]" },
    .{ .bit = 51, .smarts = "[#6]~[#16]~[#8]" },
    .{ .bit = 52, .smarts = "[#7]~[#7]" },
    .{ .bit = 53, .smarts = "[!#6!#1!H0]~*~*~*~[!#6!#1!H0]" },
    .{ .bit = 54, .smarts = "[!#6!#1!H0]~*~*~[!#6!#1!H0]" },
    .{ .bit = 55, .smarts = "[#8]~[#16]~[#8]" },
    .{ .bit = 56, .smarts = "[#8]~[#7](~[#8])~[#6]" },
    .{ .bit = 57, .smarts = "[#8R]" },
    .{ .bit = 58, .smarts = "[!#6!#1]~[#16]~[!#6!#1]" },
    .{ .bit = 59, .smarts = "[#16]!:*:*" },
    .{ .bit = 60, .smarts = "[#16]=[#8]" },
    .{ .bit = 61, .smarts = "*~[#16](~*)~*" },
    .{ .bit = 62, .smarts = "*@*!@*@*" },
    .{ .bit = 63, .smarts = "[#7]=[#8]" },
    .{ .bit = 64, .smarts = "*@*!@[#16]" },
    .{ .bit = 65, .smarts = "c:n" },
    .{ .bit = 66, .smarts = "[#6]~[#6](~[#6])(~[#6])~*" },
    .{ .bit = 67, .smarts = "[!#6!#1]~[#16]" },
    .{ .bit = 68, .smarts = "[!#6!#1!H0]~[!#6!#1!H0]" },
    .{ .bit = 69, .smarts = "[!#6!#1]~[!#6!#1!H0]" },
    .{ .bit = 70, .smarts = "[!#6!#1]~[#7]~[!#6!#1]" },
    .{ .bit = 71, .smarts = "[#7]~[#8]" },
    .{ .bit = 72, .smarts = "[#8]~*~*~[#8]" },
    .{ .bit = 73, .smarts = "[#16]=*" },
    .{ .bit = 74, .smarts = "[CH3]~*~[CH3]" },
    .{ .bit = 75, .smarts = "*!@[#7]@*" },
    .{ .bit = 76, .smarts = "[#6]=[#6](~*)~*" },
    .{ .bit = 77, .smarts = "[#7]~*~[#7]" },
    .{ .bit = 78, .smarts = "[#6]=[#7]" },
    .{ .bit = 79, .smarts = "[#7]~*~*~[#7]" },
    .{ .bit = 80, .smarts = "[#7]~*~*~*~[#7]" },
    .{ .bit = 81, .smarts = "[#16]~*(~*)~*" },
    .{ .bit = 82, .smarts = "*~[CH2]~[!#6!#1!H0]" },
    .{ .bit = 83, .smarts = "[!#6!#1]1~*~*~*~*~1" },
    .{ .bit = 84, .smarts = "[NH2]" },
    .{ .bit = 85, .smarts = "[#6]~[#7](~[#6])~[#6]" },
    .{ .bit = 86, .smarts = "[C;H2,H3][!#6!#1][C;H2,H3]" },
    .{ .bit = 87, .smarts = "[F,Cl,Br,I]!@*@*" },
    .{ .bit = 89, .smarts = "[#8]~*~*~*~[#8]" },
    .{ .bit = 90, .smarts = "[$([!#6!#1!H0]~*~*~[CH2]~*),$([!#6!#1!H0R]1@[R]@[R]@[CH2R]1),$([!#6!#1!H0]~[R]1@[R]@[CH2R]1)]" },
    .{ .bit = 91, .smarts = "[$([!#6!#1!H0]~*~*~*~[CH2]~*),$([!#6!#1!H0R]1@[R]@[R]@[R]@[CH2R]1),$([!#6!#1!H0]~[R]1@[R]@[R]@[CH2R]1),$([!#6!#1!H0]~*~[R]1@[R]@[CH2R]1)]" },
    .{ .bit = 92, .smarts = "[#8]~[#6](~[#7])~[#6]" },
    .{ .bit = 93, .smarts = "[!#6!#1]~[CH3]" },
    .{ .bit = 94, .smarts = "[!#6!#1]~[#7]" },
    .{ .bit = 95, .smarts = "[#7]~*~*~[#8]" },
    .{ .bit = 96, .smarts = "*1~*~*~*~*~1" },
    .{ .bit = 97, .smarts = "[#7]~*~*~*~[#8]" },
    .{ .bit = 98, .smarts = "[!#6!#1]1~*~*~*~*~*~1" },
    .{ .bit = 99, .smarts = "[#6]=[#6]" },
    .{ .bit = 100, .smarts = "*~[CH2]~[#7]" },
    .{ .bit = 101, .smarts = "[$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1)]" },
    .{ .bit = 102, .smarts = "[!#6!#1]~[#8]" },
    .{ .bit = 104, .smarts = "[!#6!#1!H0]~*~[CH2]~*" },
    .{ .bit = 105, .smarts = "*@*(@*)@*" },
    .{ .bit = 106, .smarts = "[!#6!#1]~*(~[!#6!#1])~[!#6!#1]" },
    .{ .bit = 107, .smarts = "[F,Cl,Br,I]~*(~*)~*" },
    .{ .bit = 108, .smarts = "[CH3]~*~*~*~[CH2]~*" },
    .{ .bit = 109, .smarts = "*~[CH2]~[#8]" },
    .{ .bit = 110, .smarts = "[#7]~[#6]~[#8]" },
    .{ .bit = 111, .smarts = "[#7]~*~[CH2]~*" },
    .{ .bit = 112, .smarts = "*~*(~*)(~*)~*" },
    .{ .bit = 113, .smarts = "[#8]!:*:*" },
    .{ .bit = 114, .smarts = "[CH3]~[CH2]~*" },
    .{ .bit = 115, .smarts = "[CH3]~*~[CH2]~*" },
    .{ .bit = 116, .smarts = "[$([CH3]~*~*~[CH2]~*),$([CH3]~*1~*~[CH2]1)]" },
    .{ .bit = 117, .smarts = "[#7]~*~[#8]" },
    .{ .bit = 118, .smarts = "[$(*~[CH2]~[CH2]~*),$(*1~[CH2]~[CH2]1)]", .min_count = 2 },
    .{ .bit = 119, .smarts = "[#7]=*" },
    .{ .bit = 120, .smarts = "[!#6R]", .min_count = 2 },
    .{ .bit = 121, .smarts = "[#7R]" },
    .{ .bit = 122, .smarts = "*~[#7](~*)~*" },
    .{ .bit = 123, .smarts = "[#8]~[#6]~[#8]" },
    .{ .bit = 124, .smarts = "[!#6!#1]~[!#6!#1]" },
    .{ .bit = 126, .smarts = "*!@[#8]!@*" },
    .{ .bit = 127, .smarts = "*@*!@[#8]", .min_count = 2 },
    .{ .bit = 128, .smarts = "[$(*~[CH2]~*~*~*~[CH2]~*),$([R]1@[CH2R]@[R]@[R]@[R]@[CH2R]1),$(*~[CH2]~[R]1@[R]@[R]@[CH2R]1),$(*~[CH2]~*~[R]1@[R]@[CH2R]1)]" },
    .{ .bit = 129, .smarts = "[$(*~[CH2]~*~*~[CH2]~*),$([R]1@[CH2]@[R]@[R]@[CH2R]1),$(*~[CH2]~[R]1@[R]@[CH2R]1)]" },
    .{ .bit = 130, .smarts = "[!#6!#1]~[!#6!#1]", .min_count = 2 },
    .{ .bit = 131, .smarts = "[!#6!#1!H0]", .min_count = 2 },
    .{ .bit = 132, .smarts = "[#8]~*~[CH2]~*" },
    .{ .bit = 133, .smarts = "*@*!@[#7]" },
    .{ .bit = 135, .smarts = "[#7]!:*:*" },
    .{ .bit = 136, .smarts = "[#8]=*", .min_count = 2 },
    .{ .bit = 137, .smarts = "[!C!cR]" },
    .{ .bit = 138, .smarts = "[!#6!#1]~[CH2]~*", .min_count = 2 },
    .{ .bit = 139, .smarts = "[O!H0]" },
    .{ .bit = 140, .smarts = "[#8]", .min_count = 4 },
    .{ .bit = 141, .smarts = "[CH3]", .min_count = 3 },
    .{ .bit = 142, .smarts = "[#7]", .min_count = 2 },
    .{ .bit = 143, .smarts = "*@*!@[#8]" },
    .{ .bit = 144, .smarts = "*!:*:*!:*" },
    .{ .bit = 145, .smarts = "*1~*~*~*~*~*~1", .min_count = 2 },
    .{ .bit = 146, .smarts = "[#8]", .min_count = 3 },
    .{ .bit = 147, .smarts = "[$(*~[CH2]~[CH2]~*),$([R]1@[CH2R]@[CH2R]1)]" },
    .{ .bit = 148, .smarts = "*~[!#6!#1](~*)~*" },
    .{ .bit = 149, .smarts = "[C;H3,H4]", .min_count = 2 },
    .{ .bit = 150, .smarts = "*!@*@*!@*" },
    .{ .bit = 151, .smarts = "[#7!H0]" },
    .{ .bit = 152, .smarts = "[#8]~[#6](~[#6])~[#6]" },
    .{ .bit = 153, .smarts = "[!#6!#1]~[CH2]~*" },
    .{ .bit = 154, .smarts = "[#6]=[#8]" },
    .{ .bit = 155, .smarts = "*!@[CH2]!@*" },
    .{ .bit = 156, .smarts = "[#7]~*(~*)~*" },
    .{ .bit = 157, .smarts = "[#6]-[#8]" },
    .{ .bit = 158, .smarts = "[#6]-[#7]" },
    .{ .bit = 159, .smarts = "[#8]", .min_count = 2 },
    .{ .bit = 160, .smarts = "[C;H3,H4]" },
    .{ .bit = 161, .smarts = "[#7]" },
    .{ .bit = 162, .smarts = "a" },
    .{ .bit = 163, .smarts = "*1~*~*~*~*~*~1" },
    .{ .bit = 164, .smarts = "[#8]" },
    .{ .bit = 165, .smarts = "[R]" },
};

/// Bits set by the mere presence of an element.
fn elementBits(atomic_num: u8) []const u8 {
    return switch (atomic_num) {
        3, 11, 19, 37, 55, 87 => &.{35},
        4, 12, 20, 38, 56, 88 => &.{10},
        5, 13, 31, 49, 81 => &.{18},
        9 => &.{ 42, 134 },
        15 => &.{29},
        16 => &.{88},
        17 => &.{ 103, 134 },
        21, 22, 39, 40, 72 => &.{5},
        23, 24, 25, 41, 42, 43, 73, 74, 75 => &.{7},
        26, 27, 28, 44, 45, 46, 76, 77, 78 => &.{9},
        29, 30, 47, 48, 79, 80 => &.{12},
        32, 33, 34, 50, 51, 52, 82, 83, 84 => &.{3},
        35 => &.{ 46, 134 },
        53 => &.{ 27, 134 },
        57...71 => &.{6},
        89...103 => &.{4},
        104 => &.{2},
        else => &.{},
    };
}

/// Whether the molecule falls apart into more than one piece.
fn hasSeveralFragments(allocator: Allocator, mol: *const Mol) Allocator.Error!bool {
    const n = mol.numAtoms();
    if (n < 2) return false;
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    var stack: std.ArrayList(mol_mod.AtomIdx) = .empty;
    defer stack.deinit(allocator);
    try stack.append(allocator, 0);
    seen[0] = true;
    var reached: usize = 1;
    while (stack.pop()) |atom| {
        for (mol.bondsOf(atom)) |bi| {
            const nbr = mol.neighbor(atom, bi);
            if (seen[nbr]) continue;
            seen[nbr] = true;
            reached += 1;
            try stack.append(allocator, nbr);
        }
    }
    return reached < n;
}

/// The compiled key patterns. Immutable once built; one generator serves
/// any number of molecules.
pub const Generator = struct {
    allocator: Allocator,
    queries: []Query,

    pub fn init(allocator: Allocator) Allocator.Error!Generator {
        const queries = try allocator.alloc(Query, keys.len);
        errdefer allocator.free(queries);
        var done: usize = 0;
        errdefer for (queries[0..done]) |*q| q.deinit();
        for (keys, queries) |key, *q| {
            q.* = smarts.parse(allocator, key.smarts, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done += 1;
        }
        return .{ .allocator = allocator, .queries = queries };
    }

    pub fn deinit(self: *Generator) void {
        for (self.queries) |*q| q.deinit();
        self.allocator.free(self.queries);
        self.* = undefined;
    }

    /// MACCS keys of the sanitized molecule.
    pub fn bits(self: *const Generator, allocator: Allocator, mol: *Mol) Allocator.Error!Bits {
        var out: Bits = .{};
        if (mol.numAtoms() == 0) return out;

        for (mol.atoms.items) |a| {
            for (elementBits(a.atomic_num)) |bit| out.set(bit);
        }

        var target = try substructure.Target.init(allocator, mol);
        defer target.deinit();
        for (keys, self.queries) |key, *q| {
            const found = try target.countMatches(q, .{ .max_matches = key.min_count });
            if (found >= key.min_count) out.set(key.bit);
        }

        if (try descriptors.aromaticRingCount(mol) > 1) out.set(125);
        if (try hasSeveralFragments(allocator, mol)) out.set(166);
        return out;
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectKeys(generator: *const Generator, smiles: []const u8, expected: []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const fp = try generator.bits(testing.allocator, &m);
    var on: std.ArrayList(u8) = .empty;
    defer on.deinit(testing.allocator);
    for (0..bit_count) |bit| {
        if (fp.isSet(bit)) try on.append(testing.allocator, @intCast(bit));
    }
    try testing.expectEqualSlices(u8, expected, on.items);
}

// MACCSkeys.GenMACCSKeys(mol) of RDKit 2026.09.2.
test "keys agree with RDKit" {
    var generator = try Generator.init(testing.allocator);
    defer generator.deinit();
    try expectKeys(&generator, "CCO", &.{ 82, 109, 114, 139, 153, 155, 157, 160, 164 });
    try expectKeys(&generator, "c1ccccc1", &.{ 162, 163, 165 });
    try expectKeys(&generator, "CC(=O)Oc1ccccc1C(=O)O", &.{
        89,  113, 123, 126, 127, 136, 139, 140, 143, 144, 146,
        150, 152, 154, 157, 159, 160, 162, 163, 164, 165,
    });
    try expectKeys(&generator, "C1CC1N", &.{ 22, 84, 90, 104, 111, 133, 147, 151, 156, 158, 161, 165 });
    try expectKeys(&generator, "C", &.{160});
    try expectKeys(&generator, "[2H]O[2H]", &.{ 126, 139, 164 });
    // Element keys, charge and the fragment key.
    try expectKeys(&generator, "[Na+].[Cl-]", &.{ 35, 44, 49, 103, 134, 166 });
    try expectKeys(&generator, "[Fe+2].[U].Brc1ccccc1I", &.{ 4, 9, 27, 44, 46, 49, 87, 107, 134, 144, 150, 162, 163, 165, 166 });
    // Two aromatic rings set key 125; fused or not.
    try expectKeys(&generator, "CS(=O)(=O)Nc1ccc2[nH]ccc2c1", &.{
        32,  33,  51,  55,  58,  60,  61,  65,  67,  69,  73,  83,  88,  93,  94,
        96,  101, 102, 105, 106, 112, 117, 121, 124, 125, 130, 131, 133, 135, 136,
        137, 142, 148, 151, 156, 158, 159, 160, 161, 162, 163, 164, 165,
    });
    try expectKeys(&generator, "FC(F)(F)c1ccccc1-c1ccncc1", &.{
        42, 62, 65, 98, 106, 107, 112, 121, 125, 134, 137, 144, 145, 150, 161, 162, 163, 165,
    });
    // Counted keys: four or more oxygens (140), three (146), two (159).
    try expectKeys(&generator, "OCC(O)C(O)C(O)C(O)CO", &.{
        53,  54,  72,  82,  89,  90,  91,  104, 109, 131, 132,
        138, 139, 140, 146, 152, 153, 155, 157, 159, 164,
    });
    try expectKeys(&generator, "CC(C)(C)[Si](C)(C)OCC#N", &.{
        20,  30,  41,  66,  74,  86,  93,  95,  102, 108, 109, 111, 112,
        116, 124, 126, 141, 148, 149, 153, 155, 157, 160, 161, 164,
    });
    // An eight-membered ring (101).
    try expectKeys(&generator, "C1CCCCCCC1", &.{ 101, 118, 128, 129, 147, 165 });
    try expectKeys(&generator, "", &.{});
}

test "every key has a distinct bit below 167" {
    var seen: Bits = .{};
    for (keys) |key| {
        try testing.expect(key.bit < bit_count);
        try testing.expect(!seen.isSet(key.bit));
        seen.set(key.bit);
    }
}
