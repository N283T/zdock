//! MinHash fingerprints MHFP and SECFP of Probst and Reymond (J.
//! Cheminform. 10, 66, 2018), as RDKit computes them
//! (`rdMHFPFingerprint.MHFPEncoder`, `MHFP.cpp`).
//!
//! A molecule is described by a "shingling": the SMILES of each of its
//! rings, and the SMILES of the circular environment of radius 1 to 3
//! around each atom, written from that atom. MHFP hashes every shingle
//! (FNV-1a) and keeps, for each of `n_permutations` random hash functions
//! `a h + b` (modulo 2^32), the smallest value: a MinHash, compared with
//! `distance`. SECFP folds the shingle hashes into a bit vector instead.
//!
//! The values are RDKit's because the shingles are RDKit's strings: the
//! SMILES come from a port of RDKit's canonical SMILES writer
//! (`fingerprint_mhfp_smiles.zig`), with RDKit's hydrogen and bracket
//! conventions for fragments. Deliberate differences and limits:
//!
//! - The rings are zchem's relevant cycles, where RDKit uses its
//!   symmetrized SSSR; they agree on ordinary molecules.
//! - RDKit drops the tetrahedral marks of ring fragments in its stereo
//!   clean-up, and with them a hydrogen written only for the mark; that is
//!   done here without the clean-up. The E/Z marks of double bonds in
//!   rings of eight or more atoms are written as `/` and `\`, as RDKit
//!   writes them, but for every such bond: RDKit keeps a mark only where
//!   the input SMILES put directions on the ring's own bonds
//!   (`copyRingStereo`).
//! - A hydrogen in brackets on an atom whose stereo mark zchem removed
//!   (`C[C@H](C)C`) is treated as implicit, as RDKit's clean-up makes it;
//!   so is one written in brackets without a mark (`C[CH](C)C`), which
//!   RDKit keeps. Elements outside the organic subset (`[SiH]`) keep
//!   their bracket hydrogens.
//! - `isomeric` and `kekulize` shingles and `min_radius` 0 are not
//!   supported.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const smiles = @import("fingerprint_mhfp_smiles.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Options = struct {
    /// Largest and smallest environment radius (RDKit `radius`,
    /// `min_radius`). `min_radius` must be at least 1.
    radius: u32 = 3,
    min_radius: u32 = 1,
    /// Add the SMILES of each ring (RDKit `rings`).
    rings: bool = true,
};

/// RDKit's defaults.
pub const default_permutations = 2048;
pub const default_seed = 42;
pub const default_secfp_size = 2048;

/// 32-bit FNV-1a, RDKit's `MHFPFingerprints::FNV::hash`.
pub fn fnv1a(text: []const u8) u32 {
    var h: u32 = 0x811C9DC5;
    for (text) |c| h = (c ^ h) *% 0x01000193;
    return h;
}

/// `boost::mt19937`.
const Mt19937 = struct {
    state: [n]u32,
    index: usize,

    const n = 624;
    const m = 397;

    fn init(seed: u32) Mt19937 {
        var self: Mt19937 = .{ .state = undefined, .index = n };
        self.state[0] = seed;
        for (1..n) |i| {
            const prev = self.state[i - 1];
            self.state[i] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(i));
        }
        return self;
    }

    fn next(self: *Mt19937) u32 {
        if (self.index >= n) {
            for (0..n) |i| {
                const y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % n] & 0x7fffffff);
                var v = self.state[(i + m) % n] ^ (y >> 1);
                if (y & 1 != 0) v ^= 0x9908b0df;
                self.state[i] = v;
            }
            self.index = 0;
        }
        var y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        return y;
    }

    /// `boost::random::uniform_int_distribution<uint32_t>(1, 2^32 - 1)`.
    fn positive(self: *Mt19937) u32 {
        while (true) {
            const x = self.next();
            if (x != std.math.maxInt(u32)) return x + 1;
        }
    }
};

/// The hash functions of a MinHash. Fingerprints made with different
/// numbers of permutations or seeds cannot be compared.
pub const Encoder = struct {
    allocator: Allocator,
    perms_a: []u32,
    perms_b: []u32,

    /// RDKit's `MHFPEncoder(n_permutations, seed)`.
    pub fn init(allocator: Allocator, n_permutations: u32, seed: u32) Allocator.Error!Encoder {
        const a = try allocator.alloc(u32, n_permutations);
        errdefer allocator.free(a);
        const b = try allocator.alloc(u32, n_permutations);
        @memset(a, 0);
        @memset(b, 0);
        var rng = Mt19937.init(seed);
        for (0..n_permutations) |i| {
            var x = rng.positive();
            var y = rng.next();
            // RDKit searches the whole vectors, unused zeros included, and
            // redraws a repeated b from the distribution of a.
            while (std.mem.indexOfScalar(u32, a, x) != null) x = rng.positive();
            while (std.mem.indexOfScalar(u32, b, y) != null) y = rng.positive();
            a[i] = x;
            b[i] = y;
        }
        return .{ .allocator = allocator, .perms_a = a, .perms_b = b };
    }

    pub fn deinit(self: *Encoder) void {
        self.allocator.free(self.perms_a);
        self.allocator.free(self.perms_b);
        self.* = undefined;
    }

    pub fn permutations(self: *const Encoder) usize {
        return self.perms_a.len;
    }

    /// MinHash of 32-bit values (RDKit `FromArray`) into `out`, which must
    /// hold `permutations()` values.
    pub fn fromArray(self: *const Encoder, values: []const u32, out: []u32) void {
        std.debug.assert(out.len == self.perms_a.len);
        @memset(out, std.math.maxInt(u32));
        for (values) |h| {
            for (out, self.perms_a, self.perms_b) |*o, a, b| o.* = @min(o.*, a *% h +% b);
        }
    }

    /// MinHash of strings (RDKit `FromStringArray`).
    pub fn fromStrings(self: *const Encoder, strings: []const []const u8, out: []u32) void {
        std.debug.assert(out.len == self.perms_a.len);
        @memset(out, std.math.maxInt(u32));
        for (strings) |s| {
            const h = fnv1a(s);
            for (out, self.perms_a, self.perms_b) |*o, a, b| o.* = @min(o.*, a *% h +% b);
        }
    }

    /// MHFP of a sanitized molecule (RDKit `EncodeMol`) into `out`.
    pub fn encode(self: *const Encoder, allocator: Allocator, mol: *Mol, options: Options, out: []u32) Allocator.Error!void {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const strings = try shingling(arena_state.allocator(), mol, options);
        self.fromStrings(strings, out);
    }
};

/// Fraction of positions where two MinHashes differ (RDKit
/// `MHFPEncoder.Distance`); an estimate of the Jaccard distance.
pub fn distance(a: []const u32, b: []const u32) f64 {
    std.debug.assert(a.len == b.len);
    if (a.len == 0) return 0;
    var mismatches: usize = 0;
    for (a, b) |x, y| mismatches += @intFromBool(x != y);
    return @as(f64, @floatFromInt(mismatches)) / @as(f64, @floatFromInt(a.len));
}

/// SECFP of a sanitized molecule into `n_bits` bits (RDKit
/// `EncodeSECFPMol` with `length = n_bits`). `words` must hold
/// `fingerprint.wordCount(n_bits)` words and is overwritten.
pub fn secfp(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, words: []u64) Allocator.Error!void {
    std.debug.assert(n_bits > 0 and words.len == fingerprint.wordCount(n_bits));
    @memset(words, 0);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    for (try shingling(arena_state.allocator(), mol, options)) |s| {
        const bit = fnv1a(s) % n_bits;
        words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
    }
}

/// The bonds of the environment of radius `radius` around `root` (RDKit
/// `findAtomEnvironmentOfRadiusN` without hydrogens, size enforced): empty
/// when the molecule does not reach that far from the atom.
pub fn environment(arena: Allocator, mol: *const Mol, radius: u32, root: AtomIdx, in_env: []bool) Allocator.Error![]BondIdx {
    @memset(in_env, false);
    const Item = struct { start: AtomIdx, bond: BondIdx };
    var stack: std.ArrayList(Item) = .empty;
    var next: std.ArrayList(Item) = .empty;
    var result: std.ArrayList(BondIdx) = .empty;
    const isH = struct {
        fn f(m: *const Mol, a: AtomIdx) bool {
            return m.atoms.items[a].atomic_num == 1;
        }
    }.f;
    for (mol.bondsOf(root)) |bi| {
        if (!isH(mol, mol.neighbor(root, bi))) try stack.append(arena, .{ .start = root, .bond = bi });
    }
    var i: u32 = 0;
    while (i < radius) : (i += 1) {
        if (stack.items.len == 0) break;
        next.clearRetainingCapacity();
        for (stack.items) |item| {
            if (in_env[item.bond]) continue;
            in_env[item.bond] = true;
            try result.append(arena, item.bond);
            const other = mol.neighbor(item.start, item.bond);
            if (i + 1 < radius) {
                for (mol.bondsOf(other)) |bi| {
                    if (in_env[bi]) continue;
                    if (!isH(mol, mol.neighbor(other, bi))) try next.append(arena, .{ .start = other, .bond = bi });
                }
            }
        }
        std.mem.swap(std.ArrayList(Item), &stack, &next);
    }
    if (i != radius) return &.{};
    return result.items;
}

/// The shingling of a sanitized molecule (RDKit `CreateShingling`): ring
/// SMILES, then environment SMILES atom by atom. Owned by `arena`.
pub fn shingling(arena: Allocator, mol: *Mol, options: Options) Allocator.Error![]const []const u8 {
    std.debug.assert(options.min_radius >= 1);
    const n = mol.numAtoms();
    // RDKit's stereo clean-up makes a hydrogen that was written only for a
    // stereo mark implicit once the mark goes.
    const atoms = try arena.dupe(mol_mod.Atom, mol.atoms.items);
    for (atoms) |*a| {
        if (a.chiral_tag == .none) unmarkHydrogen(a);
    }
    const map = try arena.alloc(?AtomIdx, n);
    var out: std.ArrayList([]const u8) = .empty;
    if (n == 0) return out.items;

    // RDKit works on a copy of the molecule renumbered in canonical order,
    // and its fragments keep that order.
    const info = try mol.ringInfo();
    var labels = try fingerprint.legacy_cip.assign(arena, mol);
    const bond_stereo = try arena.alloc(u8, mol.numBonds());
    for (labels.bonds, bond_stereo) |l, *st| st.* = switch (l) {
        .none => 0,
        .z => 2,
        .e => 3,
    };
    _ = &labels;
    const ranks = try smiles.rankAtoms(arena, mol, info.atom_ring_count, true, .{ .bond_stereo = bond_stereo });
    const order = try arena.alloc(AtomIdx, n);
    for (ranks, 0..) |r, i| order[r] = @intCast(i);

    if (options.rings) {
        for (info.bond_rings) |ring| {
            var frag = try smiles.fragment(arena, mol, atoms, order, ring, map);
            for (frag.atoms.items) |*a| {
                if (a.chiral_tag == .none) continue;
                a.chiral_tag = .none;
                a.nontet = .none;
                unmarkHydrogen(a);
            }
            copyRingStereo(mol, &frag, ring, map);
            var text: std.ArrayList(u8) = .empty;
            try smiles.write(arena, &frag, null, true, &text);
            try out.append(arena, text.items);
        }
    }

    const in_env = try arena.alloc(bool, mol.numBonds());
    for (0..n) |i| {
        const root: AtomIdx = @intCast(i);
        var r = options.min_radius;
        while (r <= options.radius) : (r += 1) {
            const bonds = try environment(arena, mol, r, root, in_env);
            if (bonds.len == 0) continue;
            var frag = try smiles.fragment(arena, mol, atoms, order, bonds, map);
            var text: std.ArrayList(u8) = .empty;
            try smiles.write(arena, &frag, map[i].?, false, &text);
            if (text.items.len > 0) try out.append(arena, text.items);
        }
    }
    return out.items;
}

/// The cis/trans marks of the double bonds of a ring in its fragment, as
/// RDKit's copy keeps them (`copyMolSubset` moves a reference atom outside
/// the ring to the ring neighbour and inverts the mark, `handleBondStereo`)
/// and its stereo perception of the copy keeps them (rings of eight or more
/// atoms). The fragment's bonds get marks relative to their ring
/// neighbours.
///
/// RDKit's legacy perception of the copy reads the marks from the `/` and
/// `\` the input put on the ring's own bonds, so RDKit drops a mark when
/// the input SMILES only marked a bond outside the ring at one end
/// (`C/C1=C/CCCCCCC1`). zchem keeps no such directions and writes every
/// mark, as RDKit does for a SMILES that marks the ring bonds
/// (`C1=C\CCCCCCC/1`).
pub fn copyRingStereo(mol: *const Mol, frag: *Mol, ring: []const BondIdx, map: []const ?AtomIdx) void {
    if (ring.len < stereo.min_ring_size_for_bond_stereo) return;
    for (ring) |bi| {
        const b = mol.bonds.items[bi];
        if (b.order != .double or b.stereo == .none) continue;
        const begin = map[b.begin].?;
        const end = map[b.end].?;
        const fbi = frag.bondBetween(begin, end).?;
        // In a ring fragment each end has exactly one other neighbour.
        const ring_nbr = struct {
            fn f(m: *const Mol, atom: AtomIdx, skip: BondIdx) AtomIdx {
                for (m.bondsOf(atom)) |x| {
                    if (x != skip) return m.neighbor(atom, x);
                }
                unreachable;
            }
        }.f;
        const nb = ring_nbr(frag, begin, fbi);
        const ne = ring_nbr(frag, end, fbi);
        var flip = false;
        if (map[b.stereo_atoms[0]] != nb) flip = !flip;
        if (map[b.stereo_atoms[1]] != ne) flip = !flip;
        const fb = &frag.bonds.items[fbi];
        fb.stereo = if (!flip) b.stereo else switch (b.stereo) {
            .cis => .trans,
            .trans => .cis,
            .none => unreachable,
        };
        fb.stereo_atoms = .{ nb, ne };
    }
}

/// "Issue 194" of RDKit's `assignStereochemistry`: a single bracket
/// hydrogen on an uncharged, non-aromatic atom becomes implicit.
pub fn unmarkHydrogen(a: *mol_mod.Atom) void {
    // Elements outside the organic subset are bracketed in any SMILES, so
    // their hydrogen count does not betray a removed mark.
    const organic = switch (a.atomic_num) {
        5, 6, 7, 8, 9, 15, 16, 17, 35, 53 => true,
        else => false,
    };
    if (organic and a.no_implicit and a.explicit_hs == 1 and a.formal_charge == 0 and !a.is_aromatic and a.radical_electrons == 0) {
        a.explicit_hs = 0;
        a.no_implicit = false;
    }
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectShingling(smi: []const u8, expected: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smi});
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var m = try parseSmiles(arena, smi, .{});
    const got = try arena.dupe([]const u8, try shingling(arena, &m, .{}));
    const want = try arena.dupe([]const u8, expected);
    const lt = struct {
        fn f(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.f;
    std.mem.sort([]const u8, got, {}, lt);
    std.mem.sort([]const u8, want, {}, lt);
    errdefer for (got) |g| std.debug.print("  got {s}\n", .{g});
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

// MHFPEncoder().CreateShinglingFromMol of RDKit 2026.09.2 (as multisets).
test "shingling agrees with RDKit" {
    try expectShingling("CC(=O)Oc1ccccc1C(=O)O", &.{
        "c1ccccc1",                "CC",                 "CC(=O)O",            "CC(=O)Oc",
        "O=C",                     "O=C(C)O",            "O=C(C)Oc",           "O=C",
        "O=C(c)O",                 "O=C(O)c(c)c",        "OC",                 "OC(c)=O",
        "OC(=O)c(c)c",             "c(c)c",              "c(cc)cc",            "c1cccc(O)c1",
        "c(c)c",                   "c(cc)cc",            "c1cccc(C)c1",        "c(c)c",
        "c(cc)c(c)O",              "c1cccc(C)c1OC",      "c(c)c",              "c(cc)c(c)C",
        "c1cccc(O)c1C(=O)O",       "O(C)c",              "O(C(C)=O)c(c)c",     "O(C(C)=O)c(cc)c(c)C",
        "C(C)(=O)O",               "C(C)(=O)Oc",         "C(C)(=O)Oc(c)c",     "C(c)(=O)O",
        "C(=O)(O)c(c)c",           "C(=O)(O)c(cc)c(c)O", "c(c)(c)O",           "c(cc)(OC)c(c)C",
        "c1(OC(C)=O)ccccc1C(=O)O", "c(c)(c)C",           "c(cc)(C(=O)O)c(c)O", "c1(C(=O)O)ccccc1OC",
    });
    try expectShingling("C[C@H](N)C(=O)O", &.{
        "C[CH]",        "CC(C)N",        "CC(N)C(=O)O", "N[CH]",         "NC(C)C",     "NC(C)C(=O)O",
        "O=C",          "O=C([CH])O",    "O=C(O)C(C)N", "OC",            "OC([CH])=O", "OC(=O)C(C)N",
        "C([CH])(=O)O", "C(=O)(O)C(C)N", "C(C)(C)N",    "C(C)(N)C(=O)O",
    });
    try expectShingling("C[NH3+]", &.{ "C[NH3+]", "[NH3+]C" });
    try expectShingling("CC[2H]", &.{ "[H]C", "[H]CC", "CC", "CC" });
    try expectShingling("C[C@H]1CCCC[C@@H]1C", &.{
        "C1CCCCC1",      "C[CH]",        "CC([CH])C",      "CC(CC)C(C)C",   "C[CH]",
        "CC([CH])C",     "CC(CC)C(C)C",  "C(C)C",          "C(C[CH])CC",    "C1CC[CH]C(C)C1",
        "C(C)C",         "C(C[CH])CC",   "C1CC[CH]C(C)C1", "C([CH])C",      "C(CC)C([CH])C",
        "C1CCCC(C)C1C",  "C([CH])C",     "C(CC)C([CH])C",  "C1CCCC(C)C1C",  "C([CH])(C)C",
        "C(C)(CC)C(C)C", "C1(C)CCCCC1C", "C([CH])(C)C",    "C(C)(CC)C(C)C", "C1(C)CCCCC1C",
    });
}

// The same, for double bonds with a cis/trans mark in rings of eight or
// more atoms: the ring shingles carry `/` and `\`. The inputs mark the
// ring bonds, not substituents (see `copyRingStereo`).
test "ring shingles with E/Z marks agree with RDKit" {
    try expectShingling("C1CCC/C=C\\CCC1", &.{
        "C1=C\\CCCCCCC/1", "C(=C)C",     "C(=CC)CC",   "C(=CCC)CCC", "C(=C)C",     "C(=CC)CC",   "C(=CCC)CCC",
        "C(C)C",           "C(C=C)CC",   "C(C=CC)CCC", "C(C)C",      "C(C=C)CC",   "C(C=CC)CCC", "C(C)C",
        "C(CC)CC",         "C(CC=C)CCC", "C(C)C",      "C(CC)CC",    "C(CC=C)CCC", "C(C)C",      "C(CC)CC",
        "C(CCC)CCC",       "C(C)C",      "C(CC)CC",    "C(CCC)CCC",  "C(C)C",      "C(CC)CC",    "C(CCC)CCC",
    });
    try expectShingling("C1CC/C=C/C=C\\CC1", &.{
        "C1=C\\CCCCC/C=C/1", "C(=C)C",     "C(C=C)=CC",   "C(C=CC)=CCC", "C(=C)C",     "C(=CC)CC",    "C(=CC=C)CCC",
        "C(=C)C",            "C(C=C)=CC",  "C(C=CC)=CCC", "C(=C)C",      "C(=CC)CC",   "C(=CC=C)CCC", "C(C)C",
        "C(C=C)CC",          "C(C=CC)CCC", "C(C)C",       "C(C=C)CC",    "C(C=CC)CCC", "C(C)C",       "C(CC)CC",
        "C(CC=C)CCC",        "C(C)C",      "C(CC)CC",     "C(CC=C)CCC",  "C(C)C",      "C(CC)CC",     "C(CCC)CCC",
    });
    try expectShingling("O=C1CC/C=C/CCC1", &.{
        "C1=C/CCCCCC/1",  "O=C",       "O=C(C)C",     "O=C(CC)CC",      "C(=C)C", "C(=CC)CC",
        "C(=CCC)CCC",     "C(=C)C",    "C(=CC)CC",    "C(=CCC)CCC",     "C(C)C",  "C(C=C)CC",
        "C(C=CC)CCC",     "C(C)C",     "C(C=C)CC",    "C(C=CC)CC(C)=O", "C(C)C",  "C(CC)CC",
        "C(CC=C)CC(C)=O", "C(C)C",     "C(CC)C(C)=O", "C(CC=C)C(=O)CC", "C(C)C",  "C(CC)C(C)=O",
        "C(CCC)C(=O)CC",  "C(C)(C)=O", "C(=O)(CC)CC", "C(=O)(CCC)CCC",
    });
    try expectShingling("C1=C/N=C\\CCSC/1", &.{
        "C1=N\\C=C\\CSCC/1", "C(C)=N", "C(CC)=NC",  "C(CCS)=NC=C", "C(=C)C", "C(=CN)CS",
        "C(=CN=C)CSC",       "C(=C)N", "C(=CC)N=C", "C(=CCS)N=CC", "C(C)C",  "C(C=N)CS",
        "C(C=NC)CSC",        "C(C)S",  "C(C=C)SC",  "C(C=CN)SCC",  "C(C)S",  "C(CC)SC",
        "C(CC=N)SCC",        "N(=C)C", "N(C=C)=CC", "N(C=CC)=CCC", "S(C)C",  "S(CC)CC",
        "S(CC=C)CCC",
    });
    // A CCD macrocycle (three marked double bonds in an 11-membered ring).
    try expectShingling("C/C/1=C\\C[C@H](/C(=C/CC(/C=C/C1)(C)C)/C)O", &.{
        "C1=C/CC/C=C/CC/C=C/C/1",  "CC",                   "CC(=C)C",              "CC(=CC)CC",
        "CC",                      "CC([CH])=C",           "CC(=CC)C(C)O",         "CC",
        "CC(C)(C)C",               "CC(C)(C=C)CC",         "CC",                   "CC(C)(C)C",
        "CC(C)(C=C)CC",            "O[CH]",                "OC(C)C",               "OC(CC)C(=C)C",
        "C(=C)C",                  "C(=CC)CC",             "C(=CC(C)(C)C)CC(=C)C", "C(=C)C",
        "C(=CC)C(C)(C)C",          "C(=CCC)C(C)(C)CC",     "C(=C)C",               "C(C[CH])=C(C)C",
        "C(CC(C)O)=C(C)CC",        "C(=C)C",               "C(CC)=C([CH])C",       "C(CC(C)(C)C)=C(C)C(C)O",
        "C(C)C",                   "C(C=C)C(=C)C",         "C(C=CC)C(C)=CC",       "C([CH])C",
        "C(C=C)C(C)O",             "C(C=C(C)C)C(O)C(=C)C", "C(C)C",                "C(C=C)C(C)(C)C",
        "C(C=C([CH])C)C(C)(C)C=C", "C(=C)(C)C",            "C(C)(=CC)CC",          "C(C)(=CC[CH])CC=C",
        "C([CH])(=C)C",            "C(C)(=CC)C(C)O",       "C(C)(=CCC)C(O)CC",     "C(C)(C)O",
        "C(O)(CC)C(=C)C",          "C(O)(CC=C)C(C)=CC",    "C(C)(C)(C)C",          "C(C)(C)(C=C)CC",
        "C(C)(C)(C=CC)CC=C",
    });
    // MHFPEncoder(4, 42).EncodeMol of RDKit 2026.09.2.
    var enc = try Encoder.init(testing.allocator, 4, 42);
    defer enc.deinit();
    var mh: [4]u32 = undefined;
    var m = try parseSmiles(testing.allocator, "C1=C/N=C\\CCSC/1", .{});
    defer m.deinit();
    try enc.encode(testing.allocator, &m, .{}, &mh);
    try testing.expectEqualSlices(u32, &.{ 79510618, 272106679, 12635887, 50692245 }, &mh);
}

test "encoder follows RDKit" {
    // MHFPEncoder(4, 42) of RDKit 2026.09.2.
    var enc = try Encoder.init(testing.allocator, 4, 42);
    defer enc.deinit();
    var mh: [4]u32 = undefined;
    enc.fromArray(&.{ 1, 2, 3 }, &mh);
    try testing.expectEqualSlices(u32, &.{ 734796314, 152805157, 1046592797, 839703249 }, &mh);
    enc.fromStrings(&.{"a"}, &mh);
    try testing.expectEqualSlices(u32, &.{ 2212273767, 2998144522, 3220240811, 4193089936 }, &mh);

    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try enc.encode(testing.allocator, &m, .{}, &mh);
    try testing.expectEqualSlices(u32, &.{ 998603975, 113829445, 99459723, 323656167 }, &mh);
    var phenol = try parseSmiles(testing.allocator, "c1ccccc1O", .{});
    defer phenol.deinit();
    try enc.encode(testing.allocator, &phenol, .{}, &mh);
    try testing.expectEqualSlices(u32, &.{ 36322170, 425879586, 25979618, 379965217 }, &mh);

    var bits: [1]u64 = undefined;
    try secfp(testing.allocator, &phenol, .{}, 64, &bits);
    var expected: u64 = 0;
    for ([_]u6{ 1, 5, 17, 27, 30, 33, 36, 39, 42, 43, 59 }) |b| expected |= @as(u64, 1) << b;
    try testing.expectEqual(expected, bits[0]);
}

test "distance agrees with RDKit" {
    var enc = try Encoder.init(testing.allocator, default_permutations, default_seed);
    defer enc.deinit();
    var a = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer a.deinit();
    var b = try parseSmiles(testing.allocator, "OC(=O)c1ccccc1O", .{});
    defer b.deinit();
    var ma: [default_permutations]u32 = undefined;
    var mb: [default_permutations]u32 = undefined;
    try enc.encode(testing.allocator, &a, .{}, &ma);
    try enc.encode(testing.allocator, &b, .{}, &mb);
    try testing.expectEqual(@as(f64, 0.50927734375), distance(&ma, &mb));
    try testing.expectEqual(@as(f64, 0), distance(&ma, &ma));
}
