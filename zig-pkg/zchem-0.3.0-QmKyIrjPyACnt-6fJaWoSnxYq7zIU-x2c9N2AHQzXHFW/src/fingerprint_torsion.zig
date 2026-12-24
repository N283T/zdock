//! Topological-torsion fingerprint (Nilakantan, Bauman, Dixon and
//! Venkataraghavan, J. Chem. Inf. Comput. Sci. 27, 82-85, 1987) as RDKit's
//! `GetTopologicalTorsionGenerator` computes it with default settings:
//! every path of four atoms, each described by its atom-pair code
//! (`atom_pair.atomCode`) less its bonds within the path.
//!
//! The paths are RDKit's (`findAllPathsOfLengthN` without hydrogens): simple
//! paths, plus the closed path around a ring of three that a path of four
//! atoms can make, which starts and ends at the ring atom with the smallest
//! index. Hydrogen atoms are left out of the paths.
//!
//! The same three forms as the atom pairs: `counts` (unfolded 64-bit codes),
//! `hashedCounts` and `bits` (with count simulation).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const atom_pair = @import("fingerprint_atompair.zig");
const output = @import("fingerprint_output.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const Options = struct {
    /// Atoms in a torsion.
    torsion_atom_count: u32 = 4,
    /// Add two bits to each atom code for its legacy R/S label.
    include_chirality: bool = false,
    /// Count bounds for count simulation in `bits`; null folds each torsion
    /// into one bit.
    count_bounds: ?[]const u32 = &fingerprint.default_count_bounds,
    /// Pi electrons of each atom, used instead of perceiving them (see
    /// `fingerprint_atompair.Options.pi_electrons`).
    pi_electrons: ?[]const u32 = null,
    /// Only torsions that start or end at one of these atoms (RDKit
    /// `fromAtoms`).
    from_atoms: ?[]const AtomIdx = null,
    /// No torsion through any of these atoms (RDKit `ignoreAtoms`).
    ignore_atoms: ?[]const AtomIdx = null,
    /// Atom codes to use instead of the computed ones, one per atom (RDKit
    /// `customAtomInvariants`).
    atom_invariants: ?[]const u32 = null,
};

/// The atom codes along a path, made independent of its direction: the
/// direction whose codes compare smaller from the ends inwards.
fn canonicalCodes(codes: []u32) void {
    var i: usize = 0;
    var j: usize = codes.len - 1;
    while (i < j) : ({
        i += 1;
        j -= 1;
    }) {
        if (codes[i] > codes[j]) {
            std.mem.reverse(u32, codes);
            return;
        }
        if (codes[i] < codes[j]) return;
    }
}

/// Enumerates the torsions and calls `sink.add(codes)` with the codes of
/// each, in canonical direction.
fn forEachTorsion(allocator: Allocator, mol: *Mol, options: Options, sink: anytype) Allocator.Error!void {
    const n = mol.numAtoms();
    const len = options.torsion_atom_count;
    if (len < 2 or n == 0) return;

    var context = try atom_pair.CodeContext.init(allocator, mol, options.include_chirality);
    defer context.deinit();
    context.pi_electrons = options.pi_electrons;
    const atom_codes = try allocator.alloc(u32, n);
    defer allocator.free(atom_codes);
    // `getAtomCode - 2` (the torsion correction), wrapping like the C++.
    for (atom_codes, 0..) |*c, i| c.* = if (options.atom_invariants) |custom| custom[i] else atom_pair.atomCode(mol, &context, @intCast(i), 0) -% 2;
    const from = try allocator.alloc(bool, n);
    defer allocator.free(from);
    const ignore = try allocator.alloc(bool, n);
    defer allocator.free(ignore);
    @memset(from, options.from_atoms == null);
    @memset(ignore, false);
    for (options.from_atoms orelse &.{}) |a| from[a] = true;
    for (options.ignore_atoms orelse &.{}) |a| ignore[a] = true;

    const path = try allocator.alloc(AtomIdx, len);
    defer allocator.free(path);
    const codes = try allocator.alloc(u32, len);
    defer allocator.free(codes);
    const on_path = try allocator.alloc(bool, n);
    defer allocator.free(on_path);
    @memset(on_path, false);

    const Walk = struct {
        mol: *const Mol,
        path: []AtomIdx,
        codes: []u32,
        on_path: []bool,
        atom_codes: []const u32,
        from: []const bool,
        ignore: []const bool,

        fn isHydrogen(self: @This(), atom: AtomIdx) bool {
            return self.mol.atoms.items[atom].atomic_num == 1;
        }

        fn emit(self: @This(), s: anytype) Allocator.Error!void {
            if (!self.from[self.path[0]] and !self.from[self.path[self.path.len - 1]]) return;
            for (self.path) |atom| {
                if (self.ignore[atom]) return;
            }
            const limit: u32 = (1 << atom_pair.code_size) - 1;
            for (self.path, self.codes, 0..) |atom, *c, k| {
                c.* = self.atom_codes[atom] % limit + 1;
                // Interior atoms lose one more branch.
                if (k != 0 and k + 1 != self.path.len) c.* -%= 1;
            }
            canonicalCodes(self.codes);
            try s.add(self.codes, self.path);
        }

        fn extend(self: @This(), depth: usize, s: anytype) Allocator.Error!void {
            const last = self.path[depth - 1];
            for (self.mol.bondsOf(last)) |bi| {
                const next = self.mol.neighbor(last, bi);
                if (self.isHydrogen(next)) continue;
                if (depth + 1 == self.path.len) {
                    if (self.on_path[next]) {
                        // Back to the start around a ring, once: from the
                        // atom of smallest index, towards its smaller
                        // neighbour in the ring.
                        if (depth >= 3 and next == self.path[0] and
                            std.mem.min(AtomIdx, self.path[0..depth]) == next and
                            self.path[1] < self.path[depth - 1])
                        {
                            self.path[depth] = next;
                            try self.emit(s);
                        }
                        continue;
                    }
                    // Each simple path once, from its smaller end.
                    if (next < self.path[0]) continue;
                    self.path[depth] = next;
                    try self.emit(s);
                    continue;
                }
                if (self.on_path[next]) continue;
                self.path[depth] = next;
                self.on_path[next] = true;
                try self.extend(depth + 1, s);
                self.on_path[next] = false;
            }
        }
    };
    const walk: Walk = .{ .mol = mol, .path = path, .codes = codes, .on_path = on_path, .atom_codes = atom_codes, .from = from, .ignore = ignore };
    for (0..n) |start| {
        const atom: AtomIdx = @intCast(start);
        if (walk.isHydrogen(atom)) continue;
        path[0] = atom;
        on_path[atom] = true;
        try walk.extend(1, sink);
        on_path[atom] = false;
    }
}

/// RDKit's `getTopologicalTorsionHash`.
fn hashCodes(codes: []const u32) u32 {
    var h: u32 = 0;
    for (codes) |c| h = fingerprint.hashCombine(h, c);
    return h;
}

/// RDKit's `getTopologicalTorsionCode`: the codes side by side.
fn packCodes(codes: []const u32, options: Options) u64 {
    const shift: u6 = @intCast(atom_pair.code_size + @as(u32, if (options.include_chirality) atom_pair.num_chiral_bits else 0));
    var code: u64 = 0;
    for (codes, 0..) |c, k| {
        const at = shift * k;
        if (at < 64) code |= @as(u64, c) << @intCast(at);
    }
    return code;
}

fn hashedCodes(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!std.ArrayList(u32) {
    const Sink = struct {
        allocator: Allocator,
        list: std.ArrayList(u32) = .empty,
        fn add(self: *@This(), codes: []const u32, _: []const AtomIdx) Allocator.Error!void {
            try self.list.append(self.allocator, hashCodes(codes));
        }
    };
    var sink: Sink = .{ .allocator = allocator };
    errdefer sink.list.deinit(allocator);
    try forEachTorsion(allocator, mol, options, &sink);
    return sink.list;
}

/// Folded torsion fingerprint (`GetFingerprint` with `fpSize = n_bits`),
/// with count simulation unless `options.count_bounds` is null. `words`
/// must hold `fingerprint.wordCount(n_bits)` words and is overwritten.
/// `error.InvalidFingerprintSize` when `n_bits` is too small for count
/// simulation (`fingerprint.validFoldSize`).
pub fn bits(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, words: []u64) fingerprint.FoldError!void {
    var codes = try hashedCodes(allocator, mol, options);
    defer codes.deinit(allocator);
    try fingerprint.foldCodes(codes.items, n_bits, options.count_bounds, words);
}

/// Folded torsion fingerprint of a size fixed at compile time.
pub fn bitVector(comptime n_bits: usize, allocator: Allocator, mol: *Mol, options: Options) fingerprint.FoldError!fingerprint.BitVector(n_bits) {
    var out: fingerprint.BitVector(n_bits) = .{};
    try bits(allocator, mol, options, n_bits, &out.words);
    return out;
}

/// Torsions counted per bit of an `n_bits` fingerprint
/// (`GetCountFingerprint`).
pub fn hashedCounts(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize) Allocator.Error!fingerprint.CountFingerprint {
    var codes = try hashedCodes(allocator, mol, options);
    defer codes.deinit(allocator);
    return fingerprint.foldCounts(allocator, codes.items, n_bits);
}

/// Unfolded count fingerprint of the torsion codes
/// (`GetSparseCountFingerprint`).
pub fn counts(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!fingerprint.CountFingerprint64 {
    const Sink = struct {
        allocator: Allocator,
        options: Options,
        list: std.ArrayList(u64) = .empty,
        fn add(self: *@This(), codes: []const u32, _: []const AtomIdx) Allocator.Error!void {
            try self.list.append(self.allocator, packCodes(codes, self.options));
        }
    };
    var sink: Sink = .{ .allocator = allocator, .options = options };
    defer sink.list.deinit(allocator);
    try forEachTorsion(allocator, mol, options, &sink);
    return fingerprint.CountFingerprint64.fromCodes(allocator, sink.list.items);
}

/// RDKit's `AdditionalOutput` of the folded fingerprint (`n_bits` bits,
/// count simulation with `options.count_bounds`) or, with `n_bits` 0, of
/// the unfolded one: `bit_paths` holds the atoms of each torsion in the
/// order they were walked (RDKit's direction may be the reverse).
pub fn additionalOutput(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize) fingerprint.FoldError!output.Output {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Sink = struct {
        arena: Allocator,
        options: Options,
        hashed: bool,
        list: std.ArrayList(output.Feature) = .empty,
        fn add(self: *@This(), codes: []const u32, path: []const AtomIdx) Allocator.Error!void {
            const atoms = try self.arena.dupe(u32, path);
            const code: u64 = if (self.hashed) hashCodes(codes) else packCodes(codes, self.options);
            try self.list.append(self.arena, .{ .code = code, .atoms = atoms, .path = atoms });
        }
    };
    var sink: Sink = .{ .arena = arena, .options = options, .hashed = n_bits > 0 };
    try forEachTorsion(allocator, mol, options, &sink);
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

// Reference values from RDKit 2026.09.2, rdFingerprintGenerator
// .GetTopologicalTorsionGenerator with default settings unless stated.

test "unfolded torsions agree with RDKit" {
    try expectCounts("CCCC", .{}, &.{.{ .code = 4303372320, .count = 1 }});
    // The ring of three gives one closed path besides the two open ones.
    try expectCounts("CC1CC1", .{}, &.{ .{ .code = 4437590560, .count = 2 }, .{ .code = 4571807778, .count = 1 } });
    try expectCounts("CCC(C)C", .{}, &.{.{ .code = 4303634464, .count = 2 }});
    try expectCounts("OC(=O)C=C", .{}, &.{ .{ .code = 12895670312, .count = 1 }, .{ .code = 13969412136, .count = 1 } });
    try expectCounts("CCC", .{}, &.{});
    try expectCounts("", .{}, &.{});
}

test "torsions with chirality agree with RDKit" {
    const expected = [_]Item64{
        .{ .code = 309409808416, .count = 1 }, .{ .code = 833395693600, .count = 1 },
        .{ .code = 833395693632, .count = 1 }, .{ .code = 893525235744, .count = 1 },
        .{ .code = 893525235776, .count = 1 }, .{ .code = 893525360672, .count = 1 },
    };
    try expectCounts("C[C@H](N)C(=O)OC", .{ .include_chirality = true }, &expected);
    try expectCounts("N[C@@H](C)C(=O)OC", .{ .include_chirality = true }, &expected);
}

test "folded torsions agree with RDKit" {
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    const fp = try bitVector(2048, testing.allocator, &m, .{});
    const expected = [_]u16{ 12, 28, 48, 49, 376, 377, 408, 852, 1072, 1172, 1600, 1636, 1656, 1712, 1716, 1868, 1872, 1964 };
    var on: std.ArrayList(u16) = .empty;
    defer on.deinit(testing.allocator);
    for (0..2048) |bit| {
        if (fp.isSet(bit)) try on.append(testing.allocator, @intCast(bit));
    }
    try testing.expectEqualSlices(u16, &expected, on.items);

    var hashed = try hashedCounts(testing.allocator, &m, .{}, 2048);
    defer hashed.deinit();
    const expected_counts = [_][2]u32{
        .{ 7, 1 },   .{ 94, 3 },  .{ 102, 1 }, .{ 213, 1 }, .{ 409, 1 },  .{ 414, 1 },  .{ 428, 1 },  .{ 429, 1 },
        .{ 467, 1 }, .{ 468, 1 }, .{ 491, 1 }, .{ 805, 1 }, .{ 1424, 1 }, .{ 1539, 1 }, .{ 1548, 2 }, .{ 1804, 1 },
    };
    try testing.expectEqual(expected_counts.len, hashed.items.len);
    for (expected_counts, hashed.items) |e, item| {
        try testing.expectEqual(e[0], item.code);
        try testing.expectEqual(e[1], item.count);
    }
}

test "count simulation needs more bits than count bounds" {
    var m = try parseSmiles(testing.allocator, "CCCO", .{});
    defer m.deinit();
    var words: [1]u64 = undefined;
    for (1..5) |n| {
        try testing.expectError(error.InvalidFingerprintSize, bits(testing.allocator, &m, .{}, n, &words));
        try testing.expectError(error.InvalidFingerprintSize, additionalOutput(testing.allocator, &m, .{}, n));
    }
    try bits(testing.allocator, &m, .{}, 5, &words);
    try bits(testing.allocator, &m, .{ .count_bounds = null }, 1, &words);
}
