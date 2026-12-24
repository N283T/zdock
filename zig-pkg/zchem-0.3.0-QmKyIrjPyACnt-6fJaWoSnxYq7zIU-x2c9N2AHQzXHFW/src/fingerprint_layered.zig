//! RDKit's layered fingerprint (`Chem.LayeredFingerprint`,
//! `LayeredFingerprintMol` in `Fingerprints.cpp`), meant for substructure
//! screening.
//!
//! Every connected subgraph of `min_path` to `max_path` bonds is described
//! once per layer, each layer with more detail than the one before:
//!
//! 1. topology: per bond, its neighbours in the subgraph and the subgraph
//!    degrees of its atoms;
//! 2. bond orders, with single and aromatic bonds hashed alike;
//! 3. atomic numbers;
//! 4. ring membership of the bonds;
//! 5. size of the smallest ring through each bond;
//! 6. aromaticity of the atoms.
//!
//! The per-bond values of a layer are sorted, the number of atoms and the
//! layer number appended, and the hash of that list sets one bit. Bonds to
//! hydrogen atoms are left out, as RDKit's subgraph search does without
//! `useHs`.
//!
//! The bits are identical to RDKit's for molecules both toolkits perceive
//! the same way. Layer 5 uses the smallest ring through a bond from
//! zchem's relevant cycles, RDKit from its symmetrized SSSR; the two agree
//! except where the SSSR misses the smallest ring through some bond.
//! Linear paths only (`branchedPaths=False`), `fromAtoms`, `atomCounts`
//! and `setOnlyBits` are not supported; there are no query molecules, so
//! the query handling of RDKit does not apply.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");

const Mol = mol_mod.Mol;
const BondIdx = mol_mod.BondIdx;
const hashCombine = fingerprint.hashCombine;

/// RDKit's default size.
pub const default_size = 2048;

/// The six layers, as `Options.layers` bits.
pub const Layer = struct {
    pub const topology: u32 = 0x01;
    pub const bond_order: u32 = 0x02;
    pub const atom_type: u32 = 0x04;
    pub const ring: u32 = 0x08;
    pub const ring_size: u32 = 0x10;
    pub const aromaticity: u32 = 0x20;
    pub const all: u32 = 0x3f;
};

pub const Options = struct {
    /// Which layers to set bits for (RDKit `layerFlags`, default all).
    layers: u32 = Layer.all,
    /// Smallest and largest subgraph, in bonds. RDKit's defaults.
    min_path: u32 = 1,
    max_path: u32 = 7,
};

/// Longest subgraph `Options.max_path` may ask for.
pub const max_path_limit = fingerprint.rdkit.max_path_limit;

const n_layers = 6;

const Visitor = struct {
    mol: *const Mol,
    info: *const @import("rings.zig").RingInfo,
    layers: u32,
    words: []u64,
    n_bits: usize,
    /// Zero outside `subgraph`.
    atom_degree: []u8,

    pub fn subgraph(self: *Visitor, path: []const BondIdx) Allocator.Error!void {
        const mol = self.mol;
        const degree = self.atom_degree;
        for (path) |b| {
            const bond = mol.bonds.items[b];
            degree[bond.begin] += 1;
            degree[bond.end] += 1;
        }
        var values: [n_layers][max_path_limit + 2]u32 = undefined;
        var lens: [n_layers]usize = @splat(0);
        for (path) |b| {
            const bond = mol.bonds.items[b];
            const a1 = mol.atoms.items[bond.begin];
            const a2 = mol.atoms.items[bond.end];
            var deg1: u32 = degree[bond.begin];
            var deg2: u32 = degree[bond.end];
            // Bonds of the subgraph sharing an atom with this one (two
            // bonds never share both atoms).
            const neighbors = deg1 + deg2 - 2;
            const high = @max(deg1, deg2);
            const low = @min(deg1, deg2);
            if (self.layers & Layer.topology != 0) {
                values[0][lens[0]] = (neighbors % 8) | ((high % 8) << 3) | ((low % 8) << 6);
                lens[0] += 1;
            }
            if (self.layers & Layer.bond_order != 0) {
                // Aromatic and single bonds hash alike.
                const order: u32 = if (!bond.is_aromatic and bond.order != .single and bond.order != .aromatic)
                    fingerprint.bondInvariant(bond.order)
                else
                    1;
                values[1][lens[1]] = (order % 8) | ((neighbors % 8) << 3) | ((high % 8) << 6) | ((low % 8) << 9);
                lens[1] += 1;
            }
            if (self.layers & Layer.atom_type != 0) {
                var z1: u32 = a1.atomic_num % 128;
                var z2: u32 = a2.atomic_num % 128;
                if (z1 < z2) {
                    std.mem.swap(u32, &z1, &z2);
                    std.mem.swap(u32, &deg1, &deg2);
                } else if (z1 == z2 and deg1 < deg2) {
                    std.mem.swap(u32, &deg1, &deg2);
                }
                values[2][lens[2]] = z1 | (z2 << 7) | ((deg1 % 8) << 14) | ((deg2 % 8) << 17) | ((neighbors % 8) << 20);
                lens[2] += 1;
            }
            if (self.layers & Layer.ring != 0 and self.info.isBondInRing(b)) {
                values[3][lens[3]] = 1;
                lens[3] += 1;
            }
            if (self.layers & Layer.ring_size != 0) {
                values[4][lens[4]] = @intCast(self.info.minBondRingSize(b) % 8);
                lens[4] += 1;
            }
            if (self.layers & Layer.aromaticity != 0) {
                const ar1 = a1.is_aromatic;
                const ar2 = a2.is_aromatic;
                const first: u32 = @intFromBool(ar1 or ar2);
                const second: u32 = @intFromBool(ar1 and ar2);
                values[5][lens[5]] = first | (second << 1) | ((neighbors % 8) << 5);
                lens[5] += 1;
            }
        }
        var n_atoms: u32 = 0;
        for (path) |b| {
            const bond = mol.bonds.items[b];
            n_atoms += @intFromBool(degree[bond.begin] != 0);
            degree[bond.begin] = 0;
            n_atoms += @intFromBool(degree[bond.end] != 0);
            degree[bond.end] = 0;
        }
        for (&values, lens, 0..) |*layer, len, l| {
            if (len == 0) continue;
            const list = layer[0..len];
            std.mem.sort(u32, list, {}, std.sort.asc(u32));
            // The number of atoms tells C1CC1 from CC(C)C.
            var seed: u32 = 0;
            for (list) |v| seed = hashCombine(seed, v);
            seed = hashCombine(seed, n_atoms);
            seed = hashCombine(seed, @intCast(l + 1));
            const bit = seed % self.n_bits;
            self.words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
        }
    }
};

/// Computes the fingerprint of the sanitized molecule into `n_bits` bits
/// (RDKit `LayeredFingerprint(mol, layerFlags, minPath, maxPath, fpSize)`).
/// `words` must hold `fingerprint.wordCount(n_bits)` words and is
/// overwritten.
pub fn bits(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, words: []u64) Allocator.Error!void {
    std.debug.assert(n_bits > 0 and words.len == fingerprint.wordCount(n_bits));
    std.debug.assert(options.min_path >= 1 and options.min_path <= options.max_path);
    std.debug.assert(options.max_path <= max_path_limit);
    @memset(words, 0);
    if (mol.numBonds() == 0) return;
    const info = try mol.ringInfo();
    const atom_degree = try allocator.alloc(u8, mol.numAtoms());
    defer allocator.free(atom_degree);
    @memset(atom_degree, 0);
    var visitor: Visitor = .{
        .mol = mol,
        .info = info,
        .layers = options.layers,
        .words = words,
        .n_bits = n_bits,
        .atom_degree = atom_degree,
    };
    try fingerprint.rdkit.forEachSubgraph(allocator, mol, .{
        .min_path = options.min_path,
        .max_path = options.max_path,
        .use_hs = false,
    }, &visitor);
}

/// Fingerprint of a size fixed at compile time.
pub fn bitVector(comptime n_bits: usize, allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!fingerprint.BitVector(n_bits) {
    var out: fingerprint.BitVector(n_bits) = .{};
    try bits(allocator, mol, options, n_bits, &out.words);
    return out;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectBits(smiles: []const u8, options: Options, expected: []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const fp = try bitVector(128, testing.allocator, &m, options);
    var on: std.ArrayList(u8) = .empty;
    defer on.deinit(testing.allocator);
    for (0..128) |bit| {
        if (fp.isSet(bit)) try on.append(testing.allocator, @intCast(bit));
    }
    try testing.expectEqualSlices(u8, expected, on.items);
}

// Chem.LayeredFingerprint(mol, fpSize=128, ...) of RDKit 2026.09.2.
test "bits agree with RDKit" {
    try expectBits("CCO", .{}, &.{ 20, 34, 84, 87, 92, 98, 99, 104, 119, 120 });
    try expectBits("c1ccccc1", .{}, &.{
        5,  18, 19, 20, 28, 33, 34, 47, 48, 51,  54,  55,  59,  65,  70,  75,
        77, 78, 82, 86, 88, 96, 97, 98, 99, 103, 104, 106, 110, 114, 119,
    });
    try expectBits("C1CC1N", .{}, &.{
        15, 16, 17, 19, 20, 23, 26, 29, 34, 45,  54,  62,  64,  66,  69,  73,
        77, 78, 81, 82, 84, 87, 97, 98, 99, 104, 106, 112, 117, 118, 119, 120,
    });
    // Bonds to hydrogen atoms are left out.
    try expectBits("[2H]C([2H])O", .{}, &.{ 34, 92, 98, 99, 104 });
    try expectBits("C#CC=C", .{}, &.{ 10, 20, 31, 34, 55, 78, 84, 85, 87, 89, 91, 97, 98, 99, 102, 104 });
    try expectBits("C", .{}, &.{});
    try expectBits("", .{}, &.{});
}

test "layers and path lengths" {
    const aspirin = "CC(=O)Oc1ccccc1C(=O)O";
    try expectBits(aspirin, .{ .layers = Layer.topology }, &.{
        8,  10, 30, 31, 34, 39, 40, 45,  48,  49,  59,  62,  71,
        73, 75, 76, 77, 96, 98, 99, 102, 106, 108, 114, 127,
    });
    try expectBits(aspirin, .{ .layers = Layer.atom_type | Layer.ring_size, .max_path = 4 }, &.{
        4,  7,  14, 20, 25, 30, 37, 43, 46,  47,  50,  55,  60,  67,  70,  73,  76,
        83, 84, 85, 86, 89, 92, 97, 98, 103, 104, 110, 114, 118, 119, 120, 122,
    });
    try expectBits("C1CC2CCC1C2", .{ .layers = Layer.ring | Layer.ring_size }, &.{
        1, 17, 19, 24, 33, 35, 39, 44, 46, 54, 64, 82, 83, 87, 94, 96, 98,
    });
}

test "fingerprint does not depend on atom order" {
    const spellings = [_][]const u8{ "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O", "c1ccc(OC(=O)C)c(c1)C(O)=O" };
    var first = try parseSmiles(testing.allocator, spellings[0], .{});
    defer first.deinit();
    const reference = try bitVector(2048, testing.allocator, &first, .{});
    for (spellings[1..]) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        const fp = try bitVector(2048, testing.allocator, &m, .{});
        try testing.expectEqualSlices(u64, &reference.words, &fp.words);
    }
}
