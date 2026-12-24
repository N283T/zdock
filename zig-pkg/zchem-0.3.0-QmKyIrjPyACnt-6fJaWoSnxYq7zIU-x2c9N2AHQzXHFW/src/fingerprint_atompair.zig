//! Atom-pair fingerprint (Carhart, Smith and Venkataraghavan, J. Chem. Inf.
//! Comput. Sci. 25, 64-73, 1985) as RDKit's `GetAtomPairGenerator` computes
//! it with default settings: every pair of atoms with its topological
//! distance, each atom described by a small code of element, number of pi
//! electrons and number of neighbours (`atomCode`, also used by the
//! topological torsions in `fingerprint_torsion.zig`).
//!
//! Three forms, as the generator's methods:
//!
//! - `counts`: unfolded, the 64-bit pair codes with their counts
//!   (`GetSparseCountFingerprint`);
//! - `hashedCounts`: pairs hashed and counted per bit (`GetCountFingerprint`);
//! - `bits`: pairs hashed and folded with count simulation
//!   (`GetFingerprint`): a quarter of the bits for the pairs, and four bits
//!   for each, set when the pair occurs at least 1, 2, 4 and 8 times.
//!
//! With `Options.coords` the distance of a pair is the distance between the
//! atoms in space, in angstroms rounded down (`use2D=False`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const stereo = @import("stereo.zig");
const fingerprint = @import("fingerprint.zig");
const legacy_cip = @import("legacy_cip.zig");
const output = @import("fingerprint_output.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const hashCombine = fingerprint.hashCombine;

// The code layout (`AtomPairs.h`): branches in the low bits, then pi
// electrons, then the element type, then (with chirality) R or S.
pub const num_branch_bits = 3;
pub const max_num_branches = (1 << num_branch_bits) - 1;
pub const num_pi_bits = 2;
pub const max_num_pi = (1 << num_pi_bits) - 1;
pub const num_type_bits = 4;
pub const num_chiral_bits = 2;
pub const code_size = num_type_bits + num_pi_bits + num_branch_bits;
pub const num_path_bits = 5;
pub const max_path_len = (1 << num_path_bits) - 1;

/// Elements with a type of their own; every other element is type 15.
pub const atom_number_types = [_]u8{ 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 51, 52, 53 };

pub const Options = struct {
    /// Pairs closer or farther apart than this, in bonds (or angstroms with
    /// `coords`), are left out.
    min_distance: u32 = 1,
    max_distance: u32 = max_path_len - 1,
    /// Add two bits to each atom code for its legacy R/S label
    /// (`legacy_cip`). This changes the codes of every atom, chiral or not.
    include_chirality: bool = false,
    /// Count bounds for count simulation in `bits`; null folds each pair
    /// into one bit.
    count_bounds: ?[]const u32 = &fingerprint.default_count_bounds,
    /// Pi electrons of each atom, used instead of `piElectrons` (reaction
    /// templates, whose hybridization RDKit leaves unperceived).
    pi_electrons: ?[]const u32 = null,
    /// Only pairs with at least one of these atoms (RDKit `fromAtoms`).
    from_atoms: ?[]const AtomIdx = null,
    /// No pair with any of these atoms (RDKit `ignoreAtoms`).
    ignore_atoms: ?[]const AtomIdx = null,
    /// Atom codes to use instead of the computed ones, one per atom (RDKit
    /// `customAtomInvariants`).
    atom_invariants: ?[]const u32 = null,
    /// Distances from these coordinates (one per atom, usually
    /// `mol.coords`) instead of bonds: RDKit's `use2D=False`, which takes
    /// `floor` of `Get3DDistanceMatrix`. Atoms of different fragments then
    /// pair too.
    coords: ?[]const mol_mod.Coord = null,
};

/// Data the atom codes need beyond the graph.
pub const CodeContext = struct {
    allocator: Allocator,
    conjugated: []bool,
    labels: ?legacy_cip.Labels = null,
    /// Overrides `piElectrons` when set (see `Options.pi_electrons`).
    pi_electrons: ?[]const u32 = null,

    pub fn init(allocator: Allocator, mol: *Mol, include_chirality: bool) Allocator.Error!CodeContext {
        const conjugated = try allocator.alloc(bool, mol.numBonds());
        errdefer allocator.free(conjugated);
        stereo.findConjugatedBonds(mol, conjugated);
        const labels = if (include_chirality) try legacy_cip.assign(allocator, mol) else null;
        return .{ .allocator = allocator, .conjugated = conjugated, .labels = labels };
    }

    pub fn deinit(self: *CodeContext) void {
        self.allocator.free(self.conjugated);
        if (self.labels) |*l| l.deinit();
    }
};

/// RDKit's `numPiElectrons`: 1 for an aromatic atom, 0 for an sp3 one, and
/// otherwise the bond orders beyond one summed over the bonds.
pub fn piElectrons(mol: *const Mol, conjugated: []const bool, atom: AtomIdx) u32 {
    const a = mol.atoms.items[atom];
    if (a.is_aromatic) return 1;
    // RDKit leaves the hybridization of dummy atoms unspecified, not sp3.
    if (a.atomic_num != 0 and stereo.isSp3(mol, conjugated, atom)) return 0;
    var physical: i32 = a.explicit_hs;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].valenceTwiceFor(atom) != 0) physical += 1;
    }
    const valence: i32 = a.explicit_valence;
    return if (valence > physical) @intCast(valence - physical) else 0;
}

/// RDKit's `getAtomCode(atom, branchSubtract, includeChirality)`.
pub fn atomCode(mol: *const Mol, context: *const CodeContext, atom: AtomIdx, branch_subtract: u32) u32 {
    const a = mol.atoms.items[atom];
    const degree = mol.degree(atom);
    const branches = if (degree > branch_subtract) degree - branch_subtract else 0;
    var code: u32 = branches % max_num_branches;
    const pi = if (context.pi_electrons) |p| p[atom] else piElectrons(mol, context.conjugated, atom);
    code |= (pi % max_num_pi) << num_branch_bits;
    const type_index: u32 = for (atom_number_types, 0..) |n, i| {
        if (n == a.atomic_num) break @intCast(i);
    } else atom_number_types.len;
    code |= type_index << (num_branch_bits + num_pi_bits);
    if (context.labels) |labels| {
        const offset = num_branch_bits + num_pi_bits + num_type_bits;
        code |= @as(u32, switch (labels.atoms[atom]) {
            .none => 0,
            .r => 1,
            .s => 2,
        }) << offset;
    }
    return code;
}

const Pair = struct {
    first: u32,
    second: u32,
    distance: u32,
    a: AtomIdx = 0,
    b: AtomIdx = 0,
};

/// Calls `sink.add(pair)` for every pair in range, with the atom codes.
/// The distances are found by a breadth-first search from each atom that
/// stops at the largest distance asked for; every bond counts, as in
/// RDKit's distance matrix.
fn forEachPair(allocator: Allocator, mol: *Mol, options: Options, sink: anytype) Allocator.Error!void {
    const n = mol.numAtoms();
    const max_distance = @min(options.max_distance, max_path_len);
    if (n < 2 or options.min_distance > max_distance) return;
    var context = try CodeContext.init(allocator, mol, options.include_chirality);
    defer context.deinit();
    context.pi_electrons = options.pi_electrons;
    const codes = try allocator.alloc(u32, n);
    defer allocator.free(codes);
    for (codes, 0..) |*c, i| c.* = if (options.atom_invariants) |custom| custom[i] else atomCode(mol, &context, @intCast(i), 0);

    const from = try allocator.alloc(bool, n);
    defer allocator.free(from);
    const ignore = try allocator.alloc(bool, n);
    defer allocator.free(ignore);
    @memset(from, options.from_atoms == null);
    @memset(ignore, false);
    for (options.from_atoms orelse &.{}) |a| from[a] = true;
    for (options.ignore_atoms orelse &.{}) |a| ignore[a] = true;

    if (options.coords) |xyz| {
        std.debug.assert(xyz.len == n);
        // `AtomPairEnvGenerator::getEnvironments`: every pair i < j.
        for (0..n) |i| {
            if (ignore[i]) continue;
            for (i + 1..n) |j| {
                if (ignore[j] or !(from[i] or from[j])) continue;
                const dx = xyz[i][0] - xyz[j][0];
                const dy = xyz[i][1] - xyz[j][1];
                const dz = xyz[i][2] - xyz[j][2];
                const length = @floor(@sqrt(dx * dx + dy * dy + dz * dz));
                if (length < @as(f64, @floatFromInt(options.min_distance)) or length > @as(f64, @floatFromInt(max_distance))) continue;
                const d: u32 = @intFromFloat(length);
                try sink.add(.{ .first = codes[i], .second = codes[j], .distance = d, .a = @intCast(i), .b = @intCast(j) });
            }
        }
        return;
    }

    // Distance from the current start, valid where `seen` holds the start.
    const distance = try allocator.alloc(u8, n);
    defer allocator.free(distance);
    const seen = try allocator.alloc(u32, n);
    defer allocator.free(seen);
    @memset(seen, std.math.maxInt(u32));
    const queue = try allocator.alloc(AtomIdx, n);
    defer allocator.free(queue);
    for (0..n) |i| {
        if (ignore[i]) continue;
        const start: AtomIdx = @intCast(i);
        seen[start] = start;
        distance[start] = 0;
        queue[0] = start;
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const cur = queue[head];
            const d = distance[cur];
            if (cur > start and d >= options.min_distance and !ignore[cur] and (from[start] or from[cur])) {
                try sink.add(.{ .first = codes[start], .second = codes[cur], .distance = d, .a = start, .b = cur });
            }
            if (d == max_distance) continue;
            for (mol.bondsOf(cur)) |bi| {
                const nbr = mol.neighbor(cur, bi);
                if (seen[nbr] == start) continue;
                seen[nbr] = start;
                distance[nbr] = d + 1;
                queue[tail] = nbr;
                tail += 1;
            }
        }
    }
}

fn chiralBits(options: Options) u5 {
    return if (options.include_chirality) num_chiral_bits else 0;
}

/// RDKit's hashed pair code (`AtomPairAtomEnv::getBitId` with hashing).
fn hashedCode(pair: Pair, options: Options) u32 {
    const limit: u32 = (@as(u32, 1) << (code_size + chiralBits(options))) - 1;
    const a = pair.first % limit;
    const b = pair.second % limit;
    var code: u32 = 0;
    code = hashCombine(code, @min(a, b));
    code = hashCombine(code, pair.distance);
    code = hashCombine(code, @max(a, b));
    return code;
}

/// RDKit's unhashed pair code (`getAtomPairCode`): the distance, then the
/// smaller atom code, then the larger.
fn pairCode(pair: Pair, options: Options) u64 {
    const limit: u32 = (@as(u32, 1) << (code_size + chiralBits(options))) - 1;
    const a = pair.first % limit;
    const b = pair.second % limit;
    var code: u64 = pair.distance;
    code |= @as(u64, @min(a, b)) << num_path_bits;
    code |= @as(u64, @max(a, b)) << (num_path_bits + code_size + chiralBits(options));
    return code;
}

fn hashedCodes(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!std.ArrayList(u32) {
    const Sink = struct {
        allocator: Allocator,
        options: Options,
        list: std.ArrayList(u32) = .empty,
        fn add(self: *@This(), pair: Pair) Allocator.Error!void {
            try self.list.append(self.allocator, hashedCode(pair, self.options));
        }
    };
    var sink: Sink = .{ .allocator = allocator, .options = options };
    errdefer sink.list.deinit(allocator);
    try forEachPair(allocator, mol, options, &sink);
    return sink.list;
}

/// Folded atom-pair fingerprint (`GetFingerprint` with `fpSize = n_bits`),
/// with count simulation unless `options.count_bounds` is null. `words`
/// must hold `fingerprint.wordCount(n_bits)` words and is overwritten.
/// `error.InvalidFingerprintSize` when `n_bits` is too small for count
/// simulation (`fingerprint.validFoldSize`).
pub fn bits(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, words: []u64) fingerprint.FoldError!void {
    var codes = try hashedCodes(allocator, mol, options);
    defer codes.deinit(allocator);
    try fingerprint.foldCodes(codes.items, n_bits, options.count_bounds, words);
}

/// Folded atom-pair fingerprint of a size fixed at compile time.
pub fn bitVector(comptime n_bits: usize, allocator: Allocator, mol: *Mol, options: Options) fingerprint.FoldError!fingerprint.BitVector(n_bits) {
    var out: fingerprint.BitVector(n_bits) = .{};
    try bits(allocator, mol, options, n_bits, &out.words);
    return out;
}

/// Pairs counted per bit of an `n_bits` fingerprint (`GetCountFingerprint`).
pub fn hashedCounts(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize) Allocator.Error!fingerprint.CountFingerprint {
    var codes = try hashedCodes(allocator, mol, options);
    defer codes.deinit(allocator);
    return fingerprint.foldCounts(allocator, codes.items, n_bits);
}

/// Unfolded count fingerprint of the pair codes
/// (`GetSparseCountFingerprint`).
pub fn counts(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!fingerprint.CountFingerprint64 {
    const Sink = struct {
        allocator: Allocator,
        options: Options,
        list: std.ArrayList(u64) = .empty,
        fn add(self: *@This(), pair: Pair) Allocator.Error!void {
            try self.list.append(self.allocator, pairCode(pair, self.options));
        }
    };
    var sink: Sink = .{ .allocator = allocator, .options = options };
    defer sink.list.deinit(allocator);
    try forEachPair(allocator, mol, options, &sink);
    return fingerprint.CountFingerprint64.fromCodes(allocator, sink.list.items);
}

/// RDKit's `AdditionalOutput` of the folded fingerprint (`n_bits` bits,
/// count simulation with `options.count_bounds`) or, with `n_bits` 0, of
/// the unfolded one: `bit_info` holds the two atoms of each pair.
pub fn additionalOutput(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize) fingerprint.FoldError!output.Output {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Sink = struct {
        arena: Allocator,
        options: Options,
        hashed: bool,
        list: std.ArrayList(output.Feature) = .empty,
        fn add(self: *@This(), pair: Pair) Allocator.Error!void {
            const atoms = try self.arena.alloc(u32, 2);
            atoms[0] = pair.a;
            atoms[1] = pair.b;
            const code: u64 = if (self.hashed) hashedCode(pair, self.options) else pairCode(pair, self.options);
            try self.list.append(self.arena, .{ .code = code, .atoms = atoms, .info = .{ pair.a, pair.b } });
        }
    };
    var sink: Sink = .{ .arena = arena, .options = options, .hashed = n_bits > 0 };
    try forEachPair(allocator, mol, options, &sink);
    return output.build(allocator, mol.numAtoms(), sink.list.items, n_bits, if (n_bits > 0) options.count_bounds else null);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;
const Item64 = fingerprint.CountFingerprint64.Item;

fn expectCounts(smiles: []const u8, options: Options, expected: []const Item64) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var fp = try counts(testing.allocator, &m, options);
    defer fp.deinit();
    try testing.expectEqualSlices(Item64, expected, fp.items);
}

fn expectBits(smiles: []const u8, options: Options, comptime n_bits: usize, expected: []const u16) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const fp = try bitVector(n_bits, testing.allocator, &m, options);
    var on: std.ArrayList(u16) = .empty;
    defer on.deinit(testing.allocator);
    for (0..n_bits) |bit| {
        if (fp.isSet(bit)) try on.append(testing.allocator, @intCast(bit));
    }
    try testing.expectEqualSlices(u16, expected, on.items);
}

// Reference values from RDKit 2026.09.2, rdFingerprintGenerator
// .GetAtomPairGenerator with default settings unless stated.

test "unfolded atom pairs agree with RDKit" {
    try expectCounts("CCO", .{}, &.{
        .{ .code = 558113, .count = 1 }, .{ .code = 1590306, .count = 1 }, .{ .code = 1590337, .count = 1 },
    });
    try expectCounts("C1CC1N", .{}, &.{
        .{ .code = 558145, .count = 1 },  .{ .code = 574529, .count = 2 },
        .{ .code = 1066050, .count = 2 }, .{ .code = 1066081, .count = 1 },
    });
    // Pi electrons of the carbonyl and the vinyl group.
    try expectCounts("OC(=O)C=C", .{}, &.{
        .{ .code = 689441, .count = 1 },  .{ .code = 705826, .count = 1 },  .{ .code = 705857, .count = 1 },
        .{ .code = 1590563, .count = 1 }, .{ .code = 1590594, .count = 1 }, .{ .code = 1590625, .count = 1 },
        .{ .code = 1721635, .count = 1 }, .{ .code = 1721666, .count = 1 }, .{ .code = 1721697, .count = 1 },
        .{ .code = 1723426, .count = 1 },
    });
    try expectCounts("", .{}, &.{});
    try expectCounts("C", .{}, &.{});
    // Fragments are too far apart to pair.
    try expectCounts("C.C", .{}, &.{});
}

// GetAtomPairGenerator(use2D=False).GetSparseCountFingerprint of RDKit
// 2026.09.2 with these coordinates: the C-C pair is 2.5 apart (distance 2,
// not one bond).
test "atom pairs over coordinates agree with RDKit" {
    const xyz = [_]mol_mod.Coord{ .{ 0, 0, 0 }, .{ 2.5, 0, 0 }, .{ 3.2, 1.2, 0 }, .{ 3.3, -1.3, 0.1 } };
    try expectCounts("CC(=O)N", .{ .coords = &xyz }, &.{
        .{ .code = 705570, .count = 1 },  .{ .code = 1066019, .count = 1 }, .{ .code = 1066337, .count = 1 },
        .{ .code = 1721379, .count = 1 }, .{ .code = 1721697, .count = 1 }, .{ .code = 1722402, .count = 1 },
    });
}

test "atom pairs with chirality agree with RDKit" {
    // GetAtomPairGenerator(includeChirality=True); the same molecule
    // written twice.
    const expected = [_]Item64{
        .{ .code = 2819106, .count = 1 },  .{ .code = 4260898, .count = 1 },  .{ .code = 4261218, .count = 1 },
        .{ .code = 6358051, .count = 1 },  .{ .code = 6358369, .count = 1 },  .{ .code = 6359075, .count = 1 },
        .{ .code = 6882339, .count = 1 },  .{ .code = 6882657, .count = 1 },  .{ .code = 6883363, .count = 1 },
        .{ .code = 6884386, .count = 1 },  .{ .code = 69403681, .count = 1 }, .{ .code = 69404001, .count = 1 },
        .{ .code = 69404705, .count = 1 }, .{ .code = 69405730, .count = 1 }, .{ .code = 69405986, .count = 1 },
    };
    try expectCounts("C[C@H](N)C(=O)O", .{ .include_chirality = true }, &expected);
    try expectCounts("N[C@@H](C)C(=O)O", .{ .include_chirality = true }, &expected);
}

test "folded atom pairs agree with RDKit" {
    // Count simulation: four bits per slot of a 512-slot fingerprint.
    try expectBits("CC(=O)Oc1ccccc1C(=O)O", .{}, 2048, &.{
        16,   68,   284,  285,  296,  320,  321,  324,  376,  380,  448,  460,  496,  536,
        548,  552,  592,  604,  632,  636,  712,  713,  764,  765,  768,  769,  780,  796,
        797,  800,  801,  804,  805,  840,  856,  864,  872,  964,  965,  968,  984,  1016,
        1017, 1018, 1020, 1056, 1080, 1081, 1216, 1244, 1245, 1246, 1248, 1249, 1250, 1312,
        1340, 1360, 1496, 1497, 1508, 1509, 1812, 1813, 1816, 1884, 1908, 1912,
    });
    // GetAtomPairGenerator(countSimulation=False, fpSize=1024).
    try expectBits("CC(=O)Oc1ccccc1C(=O)O", .{ .count_bounds = null }, 1024, &.{
        4,   17,  71,  74,  80,  81,  94,  95,  112, 115, 124, 134, 137, 138, 158, 159, 178,
        191, 200, 201, 210, 218, 241, 242, 246, 254, 255, 270, 311, 312, 328, 335, 340, 374,
        377, 453, 471, 477, 478, 660, 663, 704, 707, 711, 726, 728, 776, 816, 823, 966,
    });

    // GetCountFingerprint: pairs counted per bit of 2048.
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    var fp = try hashedCounts(testing.allocator, &m, .{}, 2048);
    defer fp.deinit();
    const expected = [_][2]u32{
        .{ 4, 1 },    .{ 71, 2 },   .{ 74, 1 },   .{ 94, 1 },   .{ 95, 1 },   .{ 115, 1 },  .{ 124, 1 },
        .{ 134, 1 },  .{ 137, 1 },  .{ 138, 1 },  .{ 158, 1 },  .{ 159, 1 },  .{ 178, 3 },  .{ 191, 3 },
        .{ 200, 2 },  .{ 201, 2 },  .{ 241, 3 },  .{ 246, 1 },  .{ 254, 6 },  .{ 255, 1 },  .{ 270, 2 },
        .{ 311, 2 },  .{ 312, 5 },  .{ 335, 1 },  .{ 374, 3 },  .{ 377, 2 },  .{ 453, 2 },  .{ 477, 1 },
        .{ 704, 2 },  .{ 711, 2 },  .{ 728, 1 },  .{ 776, 1 },  .{ 816, 1 },  .{ 823, 2 },  .{ 1041, 1 },
        .{ 1104, 2 }, .{ 1105, 1 }, .{ 1136, 1 }, .{ 1234, 1 }, .{ 1242, 1 }, .{ 1266, 1 }, .{ 1352, 1 },
        .{ 1364, 1 }, .{ 1495, 1 }, .{ 1502, 1 }, .{ 1684, 1 }, .{ 1687, 1 }, .{ 1731, 1 }, .{ 1750, 1 },
        .{ 1990, 1 },
    };
    try testing.expectEqual(expected.len, fp.items.len);
    for (expected, fp.items) |e, item| {
        try testing.expectEqual(e[0], item.code);
        try testing.expectEqual(e[1], item.count);
    }
}

test "count simulation needs more bits than count bounds" {
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    var words: [1]u64 = undefined;
    for (1..5) |n| {
        try testing.expectError(error.InvalidFingerprintSize, bits(testing.allocator, &m, .{}, n, &words));
        try testing.expectError(error.InvalidFingerprintSize, additionalOutput(testing.allocator, &m, .{}, n));
    }
    try bits(testing.allocator, &m, .{}, 5, &words);
    try bits(testing.allocator, &m, .{ .count_bounds = null }, 1, &words);
    var table = try additionalOutput(testing.allocator, &m, .{}, 5);
    table.deinit();
}
