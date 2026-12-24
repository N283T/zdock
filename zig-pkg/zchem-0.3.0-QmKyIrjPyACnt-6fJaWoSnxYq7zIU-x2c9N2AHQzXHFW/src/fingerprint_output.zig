//! RDKit's `AdditionalOutput` of the fingerprint generators: what produced
//! each bit. A generator reports its features (one per environment, pair or
//! path) with the atoms they cover; `build` turns them into the same
//! tables RDKit fills in `FingerprintGenerator::getFingerprintHelper`.
//!
//! - `bit_info` (RDKit `bitInfoMap`): for each bit, one `[2]u32` per
//!   feature: (atom, radius) for Morgan, (atom, atom) for atom pairs.
//!   Torsion and RDKit-path fingerprints leave it empty.
//! - `atom_to_bits`: for each atom, the bits of the features it is in.
//! - `atom_counts`: for each atom, the number of features it is in.
//! - `bit_paths`: for each bit, the atom path (torsions) or bond path
//!   (RDKit fingerprint) of every feature.
//! - `atoms_per_bit`: for each bit, the atoms of every feature.
//!
//! The bit of a feature is its code modulo the size of the fingerprint. With
//! count simulation (`GetFingerprint`) the size is divided by the number of
//! count bounds and a slot that is set sets one bit per bound it reaches;
//! the tables follow (RDKit's `duplicateAdditionalOutputBit`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const fingerprint = @import("fingerprint.zig");

/// What a generator knows about one of its features.
pub const Feature = struct {
    /// The hash or code before it is folded.
    code: u64,
    /// The atoms the feature covers, with repeats where RDKit counts them
    /// (`atom_counts` and `atom_to_bits` get one entry per item).
    atoms: []const u32,
    /// The entry of `bit_info`, if the generator has one.
    info: ?[2]u32 = null,
    /// The entry of `bit_paths`, if the generator has one.
    path: ?[]const u32 = null,
    /// `atom_to_bits` lists a bit once per atom (RDKit fingerprint).
    unique_bits: bool = false,
};

pub const BitInfo = struct { bit: u64, items: []const [2]u32 };
pub const BitPaths = struct { bit: u64, paths: []const []const u32 };
pub const AtomsPerBit = BitPaths;

pub const Output = struct {
    arena: std.heap.ArenaAllocator,
    bit_info: []const BitInfo = &.{},
    atom_to_bits: []const []const u64 = &.{},
    atom_counts: []const u32 = &.{},
    bit_paths: []const BitPaths = &.{},
    atoms_per_bit: []const AtomsPerBit = &.{},

    pub fn deinit(self: *Output) void {
        self.arena.deinit();
    }
};

const Slot = struct {
    count: u32 = 0,
    features: std.ArrayList(usize) = .empty,
};

/// Builds the tables of a fingerprint of `fp_size` bits (0: unfolded).
/// `count_bounds` is set for count simulation, where `fp_size` is the size
/// of the final bit vector: `error.InvalidFingerprintSize` unless it is
/// larger than the number of count bounds.
pub fn build(
    allocator: Allocator,
    n_atoms: usize,
    features: []const Feature,
    fp_size: u64,
    count_bounds: ?[]const u32,
) fingerprint.FoldError!Output {
    if (fp_size > 0 and !fingerprint.validFoldSize(fp_size, count_bounds)) return error.InvalidFingerprintSize;
    var out: Output = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer out.deinit();
    const arena = out.arena.allocator();

    const effective: u64 = if (fp_size == 0) 0 else if (count_bounds) |b| fp_size / b.len else fp_size;
    const bits = try arena.alloc(u64, features.len);
    for (features, bits) |f, *b| b.* = if (effective == 0) f.code else f.code % effective;

    // Per folded bit: its features, in the order they were found.
    var slots: std.AutoArrayHashMapUnmanaged(u64, Slot) = .empty;
    for (bits, 0..) |b, i| {
        const entry = try slots.getOrPut(arena, b);
        if (!entry.found_existing) entry.value_ptr.* = .{};
        entry.value_ptr.count += 1;
        try entry.value_ptr.features.append(arena, i);
    }
    const Less = struct {
        keys: []const u64,
        fn lt(self: @This(), a: usize, b: usize) bool {
            return self.keys[a] < self.keys[b];
        }
    };
    const order = try arena.alloc(usize, slots.count());
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, Less{ .keys = slots.keys() }, Less.lt);

    // The folded bits that end up in the fingerprint, with the original
    // bit they come from.
    const Final = struct { bit: u64, from: u64 };
    var final: std.ArrayList(Final) = .empty;
    for (order) |oi| {
        const orig = slots.keys()[oi];
        const slot = slots.values()[oi];
        if (count_bounds) |bounds| {
            for (bounds, 0..) |bound, k| {
                if (slot.count >= bound) try final.append(arena, .{ .bit = orig * bounds.len + k, .from = orig });
            }
        } else try final.append(arena, .{ .bit = orig, .from = orig });
    }

    // atom_counts and atom_to_bits of the features, before count simulation.
    const counts = try arena.alloc(u32, n_atoms);
    @memset(counts, 0);
    const lists = try arena.alloc(std.ArrayList(u64), n_atoms);
    @memset(lists, .empty);
    for (features, bits) |f, b| {
        for (f.atoms) |a| {
            counts[a] += 1;
            if (f.unique_bits and std.mem.indexOfScalar(u64, lists[a].items, b) != null) continue;
            try lists[a].append(arena, b);
        }
    }
    out.atom_counts = counts;

    const atom_to_bits = try arena.alloc([]const u64, n_atoms);
    for (atom_to_bits, lists) |*dst, list| {
        if (count_bounds == null) {
            dst.* = list.items;
            continue;
        }
        var mapped: std.ArrayList(u64) = .empty;
        for (final.items) |f| {
            // RDKit looks the original bit up once per set bit.
            if (std.mem.indexOfScalar(u64, list.items, f.from) != null) try mapped.append(arena, f.bit);
        }
        dst.* = mapped.items;
    }
    out.atom_to_bits = atom_to_bits;

    var info: std.ArrayList(BitInfo) = .empty;
    var paths: std.ArrayList(BitPaths) = .empty;
    var per_bit: std.ArrayList(AtomsPerBit) = .empty;
    for (final.items) |f| {
        const slot = slots.get(f.from).?;
        var items: std.ArrayList([2]u32) = .empty;
        var ps: std.ArrayList([]const u32) = .empty;
        var aps: std.ArrayList([]const u32) = .empty;
        for (slot.features.items) |fi| {
            if (features[fi].info) |x| try items.append(arena, x);
            // Copies: the features may live in memory the caller frees
            // before the output is read.
            if (features[fi].path) |p| try ps.append(arena, try arena.dupe(u32, p));
            try aps.append(arena, try arena.dupe(u32, features[fi].atoms));
        }
        if (items.items.len > 0) try info.append(arena, .{ .bit = f.bit, .items = items.items });
        if (ps.items.len > 0) try paths.append(arena, .{ .bit = f.bit, .paths = ps.items });
        try per_bit.append(arena, .{ .bit = f.bit, .paths = aps.items });
    }
    out.bit_info = info.items;
    out.bit_paths = paths.items;
    out.atoms_per_bit = per_bit.items;
    return out;
}

/// Writes the table `kind` as one line of text: `bitinfo`, `atomtobits`,
/// `atomcounts`, `bitpaths` or `atomsperbit`. Entries are separated by
/// `;`, a bit and its items by `:`, items by `,`, the numbers of an item by
/// `.`; lists are sorted so that the text does not depend on the order
/// features were found in.
pub fn writeTable(allocator: Allocator, out: *std.Io.Writer, output: *const Output, kind: Kind) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    switch (kind) {
        .bitinfo => for (output.bit_info, 0..) |e, i| {
            if (i > 0) try out.writeByte(';');
            const texts = try arena.alloc([]const u8, e.items.len);
            for (e.items, texts) |x, *t| t.* = try std.fmt.allocPrint(arena, "{d}.{d}", .{ x[0], x[1] });
            try writeSorted(out, e.bit, texts);
        },
        .atomtobits => for (output.atom_to_bits, 0..) |list, i| {
            if (i > 0) try out.writeByte(';');
            const texts = try arena.alloc([]const u8, list.len);
            for (list, texts) |b, *t| t.* = try std.fmt.allocPrint(arena, "{d}", .{b});
            try writeSorted(out, i, texts);
        },
        .atomcounts => for (output.atom_counts, 0..) |c, i| {
            if (i > 0) try out.writeByte(';');
            try out.print("{d}:{d}", .{ i, c });
        },
        .bitpaths, .atomsperbit => {
            const table = if (kind == .bitpaths) output.bit_paths else output.atoms_per_bit;
            for (table, 0..) |e, i| {
                if (i > 0) try out.writeByte(';');
                const texts = try arena.alloc([]const u8, e.paths.len);
                for (e.paths, texts) |p, *t| {
                    var text: std.ArrayList(u8) = .empty;
                    for (p, 0..) |a, k| {
                        if (k > 0) try text.append(arena, '.');
                        try text.print(arena, "{d}", .{a});
                    }
                    t.* = text.items;
                }
                try writeSorted(out, e.bit, texts);
            }
        },
    }
}

pub const Kind = enum { bitinfo, atomtobits, atomcounts, bitpaths, atomsperbit };

fn writeSorted(out: *std.Io.Writer, key: u64, texts: [][]const u8) !void {
    std.mem.sort([]const u8, texts, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    try out.print("{d}:", .{key});
    for (texts, 0..) |t, i| {
        if (i > 0) try out.writeByte(',');
        try out.writeAll(t);
    }
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "count simulation duplicates the tables like RDKit" {
    // Three features in a 15-bit fingerprint with bounds 1, 2, 4: effective
    // size 5; codes 7 and 12 share slot 2 (bits 6 and 7), code 3 is slot 3
    // (bit 9).
    const feats = [_]Feature{
        .{ .code = 7, .atoms = &.{0}, .info = .{ 0, 0 } },
        .{ .code = 12, .atoms = &.{ 0, 1 }, .info = .{ 1, 1 } },
        .{ .code = 3, .atoms = &.{1}, .info = .{ 1, 0 } },
    };
    var out = try build(testing.allocator, 2, &feats, 15, &.{ 1, 2, 4 });
    defer out.deinit();
    try testing.expectEqualSlices(u32, &.{ 2, 2 }, out.atom_counts);
    try testing.expectEqual(@as(usize, 3), out.bit_info.len);
    try testing.expectEqual(@as(u64, 6), out.bit_info[0].bit);
    try testing.expectEqual(@as(usize, 2), out.bit_info[0].items.len);
    try testing.expectEqualSlices(u64, &.{ 6, 7 }, out.atom_to_bits[0]);
    try testing.expectEqualSlices(u64, &.{ 6, 7, 9 }, out.atom_to_bits[1]);
}
