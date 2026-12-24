//! RDKit's path-based ("Daylight-like") fingerprint: `Chem.RDKFingerprint`
//! and `rdFingerprintGenerator.GetRDKitFPGenerator`.
//!
//! Every connected subgraph of `min_path` to `max_path` bonds, branched ones
//! included, is hashed from its bonds: each bond by its type, the
//! (element, aromaticity) of its two atoms and how they are connected inside
//! the subgraph. The hash sets one bit and seeds a small Mersenne twister
//! that picks the remaining `bits_per_feature - 1` bits.
//!
//! The result is identical to RDKit's, bit for bit, for molecules both
//! toolkits perceive the same way. Linear paths (`branchedPaths=False`) and
//! custom atom invariants are not supported.
//!
//! `from_atoms` keeps the subgraphs that contain at least one of the atoms,
//! once for every listed atom they contain (RDKit enumerates the paths
//! rooted at each atom in turn, so a subgraph through two of them counts
//! twice: counts, count simulation and the additional output see both);
//! `ignore_atoms` leaves out every bond at one of its atoms.
//! `additionalOutput` gives RDKit's `AdditionalOutput` of the generator.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const output = @import("fingerprint_output.zig");

const Mol = mol_mod.Mol;
const BondIdx = mol_mod.BondIdx;
const hashCombine = fingerprint.hashCombine;

/// Longest subgraph `Options.max_path` may ask for.
pub const max_path_limit = 16;

/// The largest `bits_per_feature` the command line accepts: each bit is a
/// random draw per subgraph, so a huge value only costs time (RDKit sets
/// no limit).
pub const max_bits_per_feature = 1024;

pub const Options = struct {
    /// Smallest and largest subgraph, in bonds. RDKit's defaults.
    min_path: u32 = 1,
    max_path: u32 = 7,
    /// Bits set per subgraph (RDKit `nBitsPerHash`, `numBitsPerFeature`).
    bits_per_feature: u32 = 2,
    /// Include bonds to hydrogen atoms that are part of the graph.
    use_hs: bool = true,
    /// Distinguish bond types. Without it only connectivity is hashed.
    use_bond_order: bool = true,
    /// Only subgraphs that contain one of these atoms (RDKit `fromAtoms`).
    from_atoms: ?[]const mol_mod.AtomIdx = null,
    /// No subgraph with a bond at any of these atoms (RDKit `ignoreAtoms`).
    ignore_atoms: ?[]const mol_mod.AtomIdx = null,
    /// Count bounds for count simulation in `bits` (RDKit `countSimulation`
    /// with `countBounds`); null sets the bits directly.
    count_bounds: ?[]const u32 = null,
};

/// RDKit's default size.
pub const default_size = 2048;

/// The errors of the functions that take user `Options`: allocation, or
/// options `validate` rejects.
pub const Error = Allocator.Error || error{InvalidOptions} || fingerprint.SizeError;

/// For a caller whose options and size are constants (or passed `validate`
/// and `fingerprint.validFoldSize`): only
/// running out of memory remains, `catch |e| return fp_rdkit.validOnly(e)`.
pub fn validOnly(err: Error) Allocator.Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidOptions, error.InvalidFingerprintSize => unreachable,
    };
}

/// Rejects options the enumeration cannot run with: `min_path` must be at
/// least 1 and at most `max_path`, `max_path` at most `max_path_limit`, and
/// `bits_per_feature` at least 1.
pub fn validate(options: Options) error{InvalidOptions}!void {
    if (options.min_path < 1 or options.min_path > options.max_path or
        options.max_path > max_path_limit or options.bits_per_feature < 1)
        return error.InvalidOptions;
}

/// The generator RDKit seeds with each subgraph hash: a Mersenne twister
/// with the tempering of MT19937 but a state of four words, so that seeding
/// is cheap (`boost::random::mersenne_twister<uint32_t, 32, 4, 2, 31, ...>`).
const Twister = struct {
    state: [n]u32,
    next: usize,

    const n = 4;
    const m = 2;
    const a: u32 = 0x9908b0df;
    const upper: u32 = 0x80000000;
    const lower: u32 = 0x7fffffff;

    fn init(seed: u32) Twister {
        var x: [n]u32 = undefined;
        x[0] = seed;
        for (1..n) |i| {
            x[i] = 1812433253 *% (x[i - 1] ^ (x[i - 1] >> 30)) +% @as(u32, @intCast(i));
        }
        // Boost replaces the low bits of the first word by what the
        // recurrence run backwards says they were, and refuses an all-zero
        // state.
        var y0 = x[m - 1] ^ x[n - 1];
        y0 = if (y0 & upper != 0) ((y0 ^ a) << 1) | 1 else y0 << 1;
        x[0] = (x[0] & upper) | (y0 & lower);
        if (x[0] == 0 and x[1] == 0 and x[2] == 0 and x[3] == 0) x[0] = upper;
        return .{ .state = x, .next = n };
    }

    fn twist(self: *Twister) void {
        const x = &self.state;
        for (0..n) |j| {
            const following = x[(j + 1) % n];
            const y = (x[j] & upper) | (following & lower);
            x[j] = x[(j + m) % n] ^ (y >> 1) ^ ((following & 1) *% a);
        }
        self.next = 0;
    }

    fn word(self: *Twister) u32 {
        if (self.next == n) self.twist();
        var z = self.state[self.next];
        self.next += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c5680;
        z ^= (z << 15) & 0xefc60000;
        z ^= z >> 18;
        return z;
    }

    /// `boost::uniform_int<>(0, INT_MAX)`: with a 32-bit source that is the
    /// upper 31 bits of one word.
    fn draw(self: *Twister) u32 {
        return self.word() >> 1;
    }
};

/// What is hashed for one bond, apart from its position in a subgraph.
const BondKey = struct {
    begin: mol_mod.AtomIdx,
    end: mol_mod.AtomIdx,
    begin_invariant: u32,
    end_invariant: u32,
    bond_type: u32,
};

/// RDKit's default atom invariant for this fingerprint.
fn atomInvariant(a: mol_mod.Atom) u32 {
    return (@as(u32, a.atomic_num % 128) << 1) | @intFromBool(a.is_aromatic);
}

const Walker = struct {
    options: Options,
    keys: []const BondKey,
    /// Bonds sharing an atom with bond `i`:
    /// `adjacent[offsets[i]..offsets[i + 1]]`.
    offsets: []const u32,
    adjacent: []const BondIdx,
    /// One set of bonds per recursion level, `words_per_set` words each:
    /// the bonds that may no longer be added below that level.
    forbidden: []u64,
    words_per_set: usize,
    /// Bonds that could extend the subgraph, one stack per level.
    candidates: []std.ArrayList(BondIdx),
    allocator: Allocator,
    /// Zero outside `hash`.
    atom_degree: []u8,
    path: [max_path_limit]BondIdx = undefined,

    fn level(self: *Walker, depth: usize) []u64 {
        return self.forbidden[depth * self.words_per_set ..][0..self.words_per_set];
    }

    fn isSet(set: []const u64, bond: BondIdx) bool {
        return (set[bond / 64] >> @intCast(bond % 64)) & 1 == 1;
    }

    fn mark(set: []u64, bond: BondIdx) void {
        set[bond / 64] |= @as(u64, 1) << @intCast(bond % 64);
    }

    /// Enumerates every connected subgraph once: subgraphs grow one bond at
    /// a time from a root bond, and a bond that has had its turn at some
    /// level is forbidden in everything grown from that level afterwards.
    ///
    /// With `rooted_at` only the subgraphs with a bond at that atom are
    /// visited (RDKit's `rootedAtAtom`): the bonds at the atom take their
    /// turns as before and no other bond is forbidden.
    fn run(self: *Walker, base: []const u64, rooted_at: ?mol_mod.AtomIdx, sink: anytype) Allocator.Error!void {
        const root = self.level(0);
        @memcpy(root, base);
        for (0..self.keys.len) |i| {
            const bond: BondIdx = @intCast(i);
            if (rooted_at) |atom| {
                if (self.keys[i].begin != atom and self.keys[i].end != atom) continue;
            }
            if (isSet(root, bond)) continue;
            mark(root, bond);
            self.path[0] = bond;
            if (self.options.max_path > 1) {
                @memcpy(self.level(1), root);
                const cands = &self.candidates[1];
                cands.clearRetainingCapacity();
                try cands.appendSlice(self.allocator, self.adjacent[self.offsets[bond]..self.offsets[bond + 1]]);
            }
            try self.extend(1, sink);
        }
    }

    /// `len` bonds are on the path; `level(len)` and `candidates[len]`
    /// belong to this call.
    fn extend(self: *Walker, len: usize, sink: anytype) Allocator.Error!void {
        if (len >= self.options.min_path) try sink.subgraph(self, self.path[0..len]);
        if (len == self.options.max_path) return;
        const forbidden = self.level(len);
        const cands = &self.candidates[len];
        while (cands.pop()) |next| {
            if (isSet(forbidden, next)) continue;
            mark(forbidden, next);
            self.path[len] = next;
            if (len + 1 < self.options.max_path) {
                @memcpy(self.level(len + 1), forbidden);
                const child = &self.candidates[len + 1];
                child.clearRetainingCapacity();
                try child.appendSlice(self.allocator, cands.items);
                for (self.adjacent[self.offsets[next]..self.offsets[next + 1]]) |b| {
                    if (!isSet(forbidden, b)) try child.append(self.allocator, b);
                }
            }
            try self.extend(len + 1, sink);
        }
    }

    /// Hash of a subgraph, independent of the order of its bonds.
    fn hash(self: *Walker, path: []const BondIdx) u32 {
        const degree = self.atom_degree;
        for (path) |b| {
            degree[self.keys[b].begin] += 1;
            degree[self.keys[b].end] += 1;
        }
        var hashes: [max_path_limit + 1]u32 = undefined;
        var n_atoms: u32 = 0;
        for (path, 0..) |b, i| {
            const key = self.keys[b];
            var inv1 = key.begin_invariant;
            var inv2 = key.end_invariant;
            var deg1: u32 = degree[key.begin];
            var deg2: u32 = degree[key.end];
            // Bonds of the subgraph sharing an atom with this one.
            const neighbors = deg1 + deg2 - 2;
            if (inv1 < inv2) {
                std.mem.swap(u32, &inv1, &inv2);
                std.mem.swap(u32, &deg1, &deg2);
            } else if (inv1 == inv2 and deg1 < deg2) {
                std.mem.swap(u32, &deg1, &deg2);
            }
            var h = neighbors;
            h = hashCombine(h, key.bond_type);
            h = hashCombine(h, inv1);
            h = hashCombine(h, deg1);
            h = hashCombine(h, inv2);
            h = hashCombine(h, deg2);
            hashes[i] = h;
        }
        for (path) |b| {
            const key = self.keys[b];
            n_atoms += @intFromBool(degree[key.begin] != 0);
            degree[key.begin] = 0;
            n_atoms += @intFromBool(degree[key.end] != 0);
            degree[key.end] = 0;
        }
        if (path.len == 1) return hashes[0];
        sortHashes(&hashes, path.len);
        // The number of atoms tells a ring from a branched chain with the
        // same bonds.
        hashes[path.len] = n_atoms;
        var seed: u32 = 0;
        for (hashes[0 .. path.len + 1]) |h| seed = hashCombine(seed, h);
        return seed;
    }
};

/// Sorts `hashes[0..len]` in increasing order; the entries after them are
/// overwritten. This runs once per subgraph, on eight values at most with
/// the default path lengths: those go through a sorting network without a
/// data-dependent branch, padded with the largest value.
fn sortHashes(hashes: *[max_path_limit + 1]u32, len: usize) void {
    if (len > 8) return std.mem.sort(u32, hashes[0..len], {}, std.sort.asc(u32));
    const v: *[8]u32 = hashes[0..8];
    for (len..8) |i| v[i] = std.math.maxInt(u32);
    const network = [_][2]u8{
        .{ 0, 2 }, .{ 1, 3 }, .{ 4, 6 }, .{ 5, 7 }, .{ 0, 4 }, .{ 1, 5 }, .{ 2, 6 },
        .{ 3, 7 }, .{ 0, 1 }, .{ 2, 3 }, .{ 4, 5 }, .{ 6, 7 }, .{ 2, 4 }, .{ 3, 5 },
        .{ 1, 4 }, .{ 3, 6 }, .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 },
    };
    inline for (network) |pair| {
        const lo = @min(v[pair[0]], v[pair[1]]);
        const hi = @max(v[pair[0]], v[pair[1]]);
        v[pair[0]] = lo;
        v[pair[1]] = hi;
    }
}

test "sortHashes" {
    var prng = std.Random.DefaultPrng.init(1);
    const random = prng.random();
    for (0..2000) |round| {
        const len = 1 + round % max_path_limit;
        var hashes: [max_path_limit + 1]u32 = undefined;
        var expected: [max_path_limit + 1]u32 = undefined;
        // Few distinct values, so that ties and the padding value occur.
        for (hashes[0..len]) |*h| h.* = if (round % 3 == 0) random.int(u32) else std.math.maxInt(u32) - random.uintLessThan(u32, 3);
        @memcpy(expected[0..len], hashes[0..len]);
        std.mem.sort(u32, expected[0..len], {}, std.sort.asc(u32));
        sortHashes(&hashes, len);
        try std.testing.expectEqualSlices(u32, expected[0..len], hashes[0..len]);
    }
}

/// Calls `sink.subgraph(walker, bonds)` for every subgraph.
fn enumerate(allocator: Allocator, mol: *const Mol, options: Options, sink: anytype) Allocator.Error!void {
    std.debug.assert(options.min_path >= 1 and options.min_path <= options.max_path);
    std.debug.assert(options.max_path <= max_path_limit);
    std.debug.assert(options.bits_per_feature >= 1);
    const n_bonds = mol.numBonds();
    if (n_bonds == 0) return;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    const keys = try scratch.alloc(BondKey, n_bonds);
    const words_per_set = (n_bonds + 63) / 64;
    const forbidden = try scratch.alloc(u64, words_per_set * options.max_path);
    @memset(forbidden, 0);
    for (mol.bonds.items, keys, 0..) |b, *key, i| {
        const begin = mol.atoms.items[b.begin];
        const end = mol.atoms.items[b.end];
        key.* = .{
            .begin = b.begin,
            .end = b.end,
            .begin_invariant = atomInvariant(begin),
            .end_invariant = atomInvariant(end),
            .bond_type = if (options.use_bond_order) fingerprint.bondTypeCode(b) else 1,
        };
        if (!options.use_hs and (begin.atomic_num == 1 or end.atomic_num == 1)) {
            Walker.mark(forbidden[0..words_per_set], @intCast(i));
        }
    }
    for (options.ignore_atoms orelse &.{}) |atom| {
        for (mol.bondsOf(atom)) |bond| Walker.mark(forbidden[0..words_per_set], bond);
    }
    const base = try scratch.dupe(u64, forbidden[0..words_per_set]);

    const offsets = try scratch.alloc(u32, n_bonds + 1);
    var total: u32 = 0;
    for (mol.bonds.items, 0..) |b, i| {
        offsets[i] = total;
        total += mol.degree(b.begin) + mol.degree(b.end) - 2;
    }
    offsets[n_bonds] = total;
    const adjacent = try scratch.alloc(BondIdx, total);
    for (mol.bonds.items, 0..) |b, i| {
        var at = offsets[i];
        for ([2]mol_mod.AtomIdx{ b.begin, b.end }) |atom| {
            for (mol.bondsOf(atom)) |other| {
                if (other == i) continue;
                adjacent[at] = other;
                at += 1;
            }
        }
    }

    const candidates = try scratch.alloc(std.ArrayList(BondIdx), options.max_path);
    @memset(candidates, .empty);
    const atom_degree = try scratch.alloc(u8, mol.numAtoms());
    @memset(atom_degree, 0);

    var walker: Walker = .{
        .options = options,
        .keys = keys,
        .offsets = offsets,
        .adjacent = adjacent,
        .forbidden = forbidden,
        .words_per_set = words_per_set,
        .candidates = candidates,
        .allocator = scratch,
        .atom_degree = atom_degree,
    };
    if (options.from_atoms) |from| {
        for (from) |atom| {
            if (atom < mol.numAtoms()) try walker.run(base, atom, sink);
        }
    } else try walker.run(base, null, sink);
}

/// Calls `visitor.subgraph(bonds)` once for every connected subgraph of
/// `options.min_path` to `options.max_path` bonds (RDKit
/// `findAllSubgraphsOfLengthsMtoN`); without `options.use_hs` bonds to
/// hydrogen atoms are left out. `bonds` is only valid during the call.
/// The other options are ignored. The options must pass `validate`.
pub fn forEachSubgraph(allocator: Allocator, mol: *const Mol, options: Options, visitor: anytype) Allocator.Error!void {
    const Adapter = struct {
        inner: @TypeOf(visitor),
        fn subgraph(self: *@This(), _: *Walker, path: []const BondIdx) Allocator.Error!void {
            try self.inner.subgraph(path);
        }
    };
    var adapter: Adapter = .{ .inner = visitor };
    try enumerate(allocator, mol, options, &adapter);
}

const BitSink = struct {
    words: []u64,
    n_bits: usize,

    fn set(self: *BitSink, code: u32) void {
        const bit = code % self.n_bits;
        self.words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
    }

    fn subgraph(self: *BitSink, walker: *Walker, path: []const BondIdx) Allocator.Error!void {
        const seed = walker.hash(path);
        const bits_per_feature = walker.options.bits_per_feature;
        self.set(seed);
        if (bits_per_feature == 1) return;
        var rng = Twister.init(seed);
        for (1..bits_per_feature) |_| self.set(rng.draw());
    }
};

const CountSink = struct {
    allocator: Allocator,
    counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    fn add(self: *CountSink, code: u32) Allocator.Error!void {
        const gop = try self.counts.getOrPut(self.allocator, code);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }

    fn subgraph(self: *CountSink, walker: *Walker, path: []const BondIdx) Allocator.Error!void {
        const seed = walker.hash(path);
        const bits_per_feature = walker.options.bits_per_feature;
        try self.add(seed);
        if (bits_per_feature == 1) return;
        var rng = Twister.init(seed);
        for (1..bits_per_feature) |_| try self.add(rng.draw());
    }
};

/// Computes the fingerprint of the sanitized molecule folded into `n_bits`
/// bits (RDKit `RDKFingerprint(mol, fpSize=n_bits)`). `words` must hold
/// `fingerprint.wordCount(n_bits)` words and is overwritten.
/// `error.InvalidFingerprintSize` when `n_bits` is 0 or too small for
/// count simulation (`fingerprint.validFoldSize`), `error.InvalidOptions`
/// for path lengths `validate` rejects.
pub fn bits(allocator: Allocator, mol: *const Mol, options: Options, n_bits: usize, words: []u64) Error!void {
    try validate(options);
    if (!fingerprint.validFoldSize(n_bits, options.count_bounds)) return error.InvalidFingerprintSize;
    std.debug.assert(words.len == fingerprint.wordCount(n_bits));
    @memset(words, 0);
    if (options.count_bounds) |bounds| {
        var sink: CodeSink = .{ .allocator = allocator };
        defer sink.list.deinit(allocator);
        try enumerate(allocator, mol, options, &sink);
        try fingerprint.foldCodes(sink.list.items, n_bits, bounds, words);
        return;
    }
    var sink: BitSink = .{ .words = words, .n_bits = n_bits };
    try enumerate(allocator, mol, options, &sink);
}

/// Every code a subgraph produces (the hash and the draws it seeds), kept
/// in the order they were found.
const CodeSink = struct {
    allocator: Allocator,
    list: std.ArrayList(u32) = .empty,

    fn subgraph(self: *CodeSink, walker: *Walker, path: []const BondIdx) Allocator.Error!void {
        const seed = walker.hash(path);
        try self.list.append(self.allocator, seed);
        if (walker.options.bits_per_feature == 1) return;
        var rng = Twister.init(seed);
        for (1..walker.options.bits_per_feature) |_| try self.list.append(self.allocator, rng.draw());
    }
};

/// RDKit's `AdditionalOutput` of the generator (`GetFingerprint` with
/// `fpSize = n_bits`, count simulation with `options.count_bounds`; with
/// `n_bits` 0 the unfolded fingerprint). One feature per subgraph and code,
/// as RDKit reports each of the `bits_per_feature` bits of a subgraph:
/// `bit_paths` holds its bonds (ascending, RDKit lists them in the order it
/// walked them), `atoms_per_bit` and `atom_to_bits` its atoms, and
/// `atom_counts` counts a subgraph once per bit. `bit_info` stays empty.
pub fn additionalOutput(allocator: Allocator, mol: *const Mol, options: Options, n_bits: usize) Error!output.Output {
    try validate(options);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Sink = struct {
        arena: Allocator,
        list: std.ArrayList(output.Feature) = .empty,

        fn subgraph(self: *@This(), walker: *Walker, path: []const BondIdx) Allocator.Error!void {
            const bonds = try self.arena.dupe(u32, path);
            std.mem.sort(u32, bonds, {}, std.sort.asc(u32));
            var atoms: std.ArrayList(u32) = .empty;
            for (path) |b| {
                for ([2]u32{ walker.keys[b].begin, walker.keys[b].end }) |a| {
                    if (std.mem.indexOfScalar(u32, atoms.items, a) == null) try atoms.append(self.arena, a);
                }
            }
            std.mem.sort(u32, atoms.items, {}, std.sort.asc(u32));
            const seed = walker.hash(path);
            try self.list.append(self.arena, .{ .code = seed, .atoms = atoms.items, .path = bonds, .unique_bits = true });
            if (walker.options.bits_per_feature == 1) return;
            var rng = Twister.init(seed);
            for (1..walker.options.bits_per_feature) |_| {
                try self.list.append(self.arena, .{ .code = rng.draw(), .atoms = atoms.items, .path = bonds, .unique_bits = true });
            }
        }
    };
    var sink: Sink = .{ .arena = arena };
    try enumerate(allocator, mol, options, &sink);
    return output.build(allocator, mol.numAtoms(), sink.list.items, n_bits, if (n_bits > 0) options.count_bounds else null);
}

const AtomBitSink = struct {
    mol: *const Mol,
    words: []u64,
    n_bits: usize,
    per_atom: usize,

    fn set(self: *AtomBitSink, path: []const BondIdx, code: u32) void {
        const bit = code % self.n_bits;
        for (path) |bi| {
            const b = self.mol.bonds.items[bi];
            for ([2]mol_mod.AtomIdx{ b.begin, b.end }) |atom| {
                self.words[atom * self.per_atom + bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
            }
        }
    }

    fn subgraph(self: *AtomBitSink, walker: *Walker, path: []const BondIdx) Allocator.Error!void {
        const seed = walker.hash(path);
        const bits_per_feature = walker.options.bits_per_feature;
        self.set(path, seed);
        if (bits_per_feature == 1) return;
        var rng = Twister.init(seed);
        for (1..bits_per_feature) |_| self.set(path, rng.draw());
    }
};

/// The bits each atom takes part in (RDKit `RDKFingerprint(mol, atomBits=...)`):
/// every bit set by a subgraph that contains the atom. `words` holds
/// `fingerprint.wordCount(n_bits)` words per atom, one atom after the other,
/// and is overwritten.
pub fn atomBits(allocator: Allocator, mol: *const Mol, options: Options, n_bits: usize, words: []u64) Error!void {
    try validate(options);
    const per_atom = fingerprint.wordCount(n_bits);
    std.debug.assert(n_bits > 0 and words.len == per_atom * mol.numAtoms());
    @memset(words, 0);
    var sink: AtomBitSink = .{ .mol = mol, .words = words, .n_bits = n_bits, .per_atom = per_atom };
    try enumerate(allocator, mol, options, &sink);
}

/// Fingerprint of a size fixed at compile time.
pub fn bitVector(comptime n_bits: usize, allocator: Allocator, mol: *const Mol, options: Options) Error!fingerprint.BitVector(n_bits) {
    var out: fingerprint.BitVector(n_bits) = .{};
    try bits(allocator, mol, options, n_bits, &out.words);
    return out;
}

/// Unfolded count fingerprint (RDKit `GetSparseCountFingerprint` of the
/// RDKit fingerprint generator): how often each 32-bit code is produced.
pub fn counts(allocator: Allocator, mol: *const Mol, options: Options) Error!fingerprint.CountFingerprint {
    try validate(options);
    var sink: CountSink = .{ .allocator = allocator };
    defer sink.counts.deinit(allocator);
    try enumerate(allocator, mol, options, &sink);

    const items = try allocator.alloc(fingerprint.CountFingerprint.Item, sink.counts.count());
    var it = sink.counts.iterator();
    var i: usize = 0;
    while (it.next()) |entry| : (i += 1) {
        items[i] = .{ .code = entry.key_ptr.*, .count = entry.value_ptr.* };
    }
    const lessThan = struct {
        fn lessThan(_: void, a: fingerprint.CountFingerprint.Item, b: fingerprint.CountFingerprint.Item) bool {
            return a.code < b.code;
        }
    }.lessThan;
    std.mem.sort(fingerprint.CountFingerprint.Item, items, {}, lessThan);
    return .{ .allocator = allocator, .items = items };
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

// Chem.RDKFingerprint(mol, fpSize=128, ...) of RDKit 2026.09.2.
test "bits agree with RDKit" {
    try expectBits("CCO", .{}, &.{ 28, 31, 50, 59, 64, 108 });
    try expectBits("c1ccccc1", .{}, &.{ 2, 7, 24, 33, 38, 66, 74, 97, 103, 115, 120 });
    try expectBits("C1CC1N", .{}, &.{ 13, 14, 16, 21, 23, 28, 34, 69, 70, 81, 108, 112, 127 });
    try expectBits("[2H]O[2H]", .{}, &.{ 40, 72, 92, 113 });
    // No bonds, no bits.
    try expectBits("[Na+].[Cl-]", .{}, &.{});
    try expectBits("C", .{}, &.{});
    try expectBits("", .{}, &.{});
}

test "options the enumeration cannot run with are rejected" {
    var m = try parseSmiles(testing.allocator, "CCN", .{});
    defer m.deinit();
    var words: [2]u64 = undefined;
    const bad = [_]Options{
        .{ .max_path = max_path_limit + 1 },
        .{ .max_path = 0 },
        .{ .min_path = 0 },
        .{ .min_path = 3, .max_path = 2 },
        .{ .bits_per_feature = 0 },
    };
    for (bad) |o| {
        try testing.expectError(error.InvalidOptions, bits(testing.allocator, &m, o, 128, &words));
        try testing.expectError(error.InvalidOptions, counts(testing.allocator, &m, o));
        try testing.expectError(error.InvalidOptions, additionalOutput(testing.allocator, &m, o, 128));
    }
    try bits(testing.allocator, &m, .{ .max_path = max_path_limit }, 128, &words);
}

test "options" {
    const aspirin = "CC(=O)Oc1ccccc1C(=O)O";
    try expectBits(aspirin, .{ .max_path = 3 }, &.{
        1,  2,  9,  13, 21, 23,  24,  25,  28,  31,  33,  34,  36,  38,  41,
        44, 50, 51, 58, 59, 60,  62,  63,  64,  69,  70,  74,  76,  78,  79,
        81, 83, 86, 91, 97, 104, 108, 112, 114, 115, 117, 118, 120, 126,
    });
    try expectBits(aspirin, .{ .min_path = 2, .max_path = 4, .bits_per_feature = 1 }, &.{
        9,  13, 21, 23, 29, 32, 33, 38, 41, 44,  51,  58,  60,  63,  64,  66,  69,  70,
        77, 80, 81, 83, 87, 92, 96, 97, 99, 100, 104, 106, 107, 112, 115, 120, 121, 124,
    });
    try expectBits(aspirin, .{ .bits_per_feature = 4, .max_path = 2 }, &.{
        2,  4,  9,  15, 16, 21, 22, 25,  28,  31,  33,  34,  36,  38,  41,  44,
        45, 50, 51, 56, 59, 61, 62, 63,  64,  65,  66,  67,  70,  73,  74,  76,
        83, 85, 87, 91, 93, 97, 98, 100, 101, 104, 108, 112, 115, 117, 120, 126,
    });
    try expectBits(aspirin, .{ .use_bond_order = false, .max_path = 3 }, &.{
        3,  6,  7,  8,  12, 14, 20, 21, 27,  28,  31,  34,  36,  37,  42,  44,  50,  58,
        59, 64, 67, 69, 73, 83, 91, 95, 102, 103, 104, 107, 108, 114, 118, 119, 120, 121,
    });
    try expectBits("[2H]C([2H])O", .{ .use_hs = true }, &.{ 8, 16, 50, 59, 60, 68, 83, 92, 106, 125 });
    try expectBits("[2H]C([2H])O", .{ .use_hs = false }, &.{ 50, 59 });
}

// GetRDKitFPGenerator(fpSize=128).GetFingerprint(mol, fromAtoms=..., ignoreAtoms=...)
// of RDKit 2026.09.2.
test "from_atoms and ignore_atoms agree with RDKit" {
    try expectBits("CC(=O)O", .{ .from_atoms = &.{ 1, 2 } }, &.{ 1, 28, 31, 33, 41, 50, 51, 59, 64, 97, 108, 112, 115, 126 });
    // An atom listed twice or out of range changes nothing for the bits.
    try expectBits("CC(=O)O", .{ .from_atoms = &.{ 2, 1, 2, 99 } }, &.{ 1, 28, 31, 33, 41, 50, 51, 59, 64, 97, 108, 112, 115, 126 });
    // Everything runs through the carbonyl carbon: no bond is left.
    try expectBits("CC(=O)O", .{ .ignore_atoms = &.{1} }, &.{});
    try expectBits("CCO", .{ .ignore_atoms = &.{2} }, &.{ 28, 108 });
}

test "additional output agrees with RDKit" {
    var m = try parseSmiles(testing.allocator, "CC(=O)O", .{});
    defer m.deinit();
    var out = try additionalOutput(testing.allocator, &m, .{ .from_atoms = &.{ 1, 2 } }, 128);
    defer out.deinit();
    // A subgraph through both atoms counts twice, and every subgraph once
    // for each of its two bits.
    try testing.expectEqualSlices(u32, &.{ 12, 22, 16, 12 }, out.atom_counts);
    const expected_atom_to_bits = [4][]const u64{
        &.{ 28, 108, 97, 41, 64, 31, 112, 1 },
        &.{ 51, 115, 28, 108, 59, 50, 33, 126, 97, 41, 64, 31, 112, 1 },
        &.{ 51, 115, 33, 126, 97, 41, 112, 1 },
        &.{ 59, 50, 33, 126, 64, 31, 112, 1 },
    };
    for (expected_atom_to_bits, out.atom_to_bits) |want, got| {
        try testing.expectEqual(want.len, got.len);
        for (want) |bit| try testing.expect(std.mem.indexOfScalar(u64, got, bit) != null);
    }
    // Bit 33 is set by the two bonds at the carbonyl carbon, found from
    // both of the atoms.
    for (out.bit_paths) |entry| {
        if (entry.bit != 33) continue;
        try testing.expectEqual(@as(usize, 2), entry.paths.len);
        try testing.expectEqualSlices(u32, &.{ 1, 2 }, entry.paths[0]);
    }
}

fn expectCounts(smiles: []const u8, expected: []const fingerprint.CountFingerprint.Item) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var fp = try counts(testing.allocator, &m, .{});
    defer fp.deinit();
    try testing.expectEqualSlices(fingerprint.CountFingerprint.Item, expected, fp.items);
}

// rdFingerprintGenerator.GetRDKitFPGenerator().GetSparseCountFingerprint.
test "unfolded counts agree with RDKit" {
    // Three subgraphs (two bonds and the pair), two codes each.
    try expectCounts("CCO", &.{
        .{ .code = 54413874, .count = 1 },   .{ .code = 986785516, .count = 1 },
        .{ .code = 1135572127, .count = 1 }, .{ .code = 1524090560, .count = 1 },
        .{ .code = 4274652475, .count = 1 }, .{ .code = 4275705116, .count = 1 },
    });
    // Three single bonds, three pairs and the ring.
    try expectCounts("C1CC1", &.{
        .{ .code = 986785516, .count = 3 },  .{ .code = 1433230021, .count = 3 },
        .{ .code = 1509327429, .count = 1 }, .{ .code = 1940446997, .count = 3 },
        .{ .code = 2172292514, .count = 1 }, .{ .code = 4275705116, .count = 3 },
    });
}

test "subgraphs are enumerated once each" {
    const Counter = struct {
        n: usize = 0,
        fn subgraph(self: *@This(), _: *Walker, _: []const BondIdx) Allocator.Error!void {
            self.n += 1;
        }
    };
    const cases = [_]struct { smi: []const u8, max_path: u32, expected: usize }{
        // A chain of n bonds has n - k + 1 sub-chains of k bonds.
        .{ .smi = "CCCCCC", .max_path = 7, .expected = 5 + 4 + 3 + 2 + 1 },
        // Neopentane: any subset of the four bonds is connected.
        .{ .smi = "CC(C)(C)C", .max_path = 7, .expected = 15 },
        // A ring of six bonds: six connected subsets of each size below six,
        // and the ring itself.
        .{ .smi = "C1CCCCC1", .max_path = 7, .expected = 5 * 6 + 1 },
        .{ .smi = "C1CCCCC1", .max_path = 2, .expected = 12 },
    };
    for (cases) |c| {
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        var counter: Counter = .{};
        try enumerate(testing.allocator, &m, .{ .max_path = c.max_path }, &counter);
        try testing.expectEqual(c.expected, counter.n);
    }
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

test "twister follows boost" {
    // More draws than the state has words, so that a second twist is
    // covered. The last seed is the hash of a C-C single bond, whose first
    // draw is the other code RDKit reports for ethane.
    const cases = [_]struct { seed: u32, draws: [6]u32 }{
        .{ .seed = 42, .draws = .{ 941989602, 688576677, 593658773, 1512393823, 310686971, 1806571483 } },
        .{ .seed = 0, .draws = .{ 1496176932, 2105222867, 660608917, 1451901304, 1928877777, 474653706 } },
        .{ .seed = 4275705116, .draws = .{ 986785516, 1101930808, 100920919, 1121667437, 1998816498, 1282995050 } },
    };
    for (cases) |c| {
        var rng = Twister.init(c.seed);
        for (c.draws) |expected| try testing.expectEqual(expected, rng.draw());
    }
}

test "count simulation needs more bits than count bounds" {
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    var words: [1]u64 = undefined;
    const simulated: Options = .{ .count_bounds = &fingerprint.default_count_bounds };
    for (1..5) |n| {
        try testing.expectError(error.InvalidFingerprintSize, bits(testing.allocator, &m, simulated, n, &words));
        try testing.expectError(error.InvalidFingerprintSize, additionalOutput(testing.allocator, &m, simulated, n));
    }
    try testing.expectError(error.InvalidFingerprintSize, bits(testing.allocator, &m, .{}, 0, words[0..0]));
    try bits(testing.allocator, &m, simulated, 5, &words);
    try bits(testing.allocator, &m, .{}, 1, &words);
}
