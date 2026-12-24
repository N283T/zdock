//! MAP4, the MinHashed atom-pair fingerprint of Capecchi, Probst and
//! Reymond (J. Cheminform. 12, 43, 2020), after the reference code of
//! `reymond-group/map4` (`map4/map4.py`, MIT licence).
//!
//! For every pair of atoms (each unordered pair once) and every radius
//! `1..radius`, the shingle is `SMILES_a|distance|SMILES_b`: the SMILES of
//! the circular substructure around each atom (rooted at it, no
//! stereochemistry), the two sorted as strings, around the topological
//! distance of the atoms. The shingles of a molecule form a set that is
//! MinHashed.
//!
//! The reference hashes with `tmap.Minhash` (the TMAP library, seed 42).
//! `encode` hashes the shingles with RDKit's MHFP MinHash
//! (`fingerprint_mhfp.Encoder`, FNV-1a of the shingle, seed 42), as the
//! `mapchiral` release on PyPI (the only MAP4 release there) does: the
//! shingle sets are the reference's, the numbers are not TMAP's.
//! `Tmap` and `encodeTmap` are TMAP's own MinHash (`minhash.cc` of
//! reymond-group/tmap, MIT licence; `FromStringArray`), whose numbers are
//! those of the reference's `MAP4Calculator.calculate`.
//! 1024 permutations is the reference's default.
//!
//! The environment SMILES are the ones MHFP hashes (`fingerprint_mhfp_smiles
//! .zig`), and carry the same limits (see `fingerprint_mhfp.zig`): the
//! fragments are written the way RDKit writes `PathToSubmol` fragments, but
//! the atoms keep the order of the molecule, as RDKit's do.
//! Counted shingles (`is_counted`) and the folded variant (`is_folded`) are
//! not supported; MAP4C (chirality) is not implemented.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const mhfp = @import("fingerprint_mhfp.zig");
const smiles = @import("fingerprint_mhfp_smiles.zig");
const diversity = @import("diversity.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Options = struct {
    /// Largest environment radius (the reference's `radius`).
    radius: u32 = 2,
};

/// The reference's default number of dimensions.
pub const default_permutations = 1024;

/// The SMILES of the environment of each atom at each radius, row by atom:
/// `result[atom * radius + r - 1]` for radius `r`; empty where the molecule
/// does not reach that far. Owned by `arena`.
pub fn environments(arena: Allocator, mol: *Mol, options: Options) Allocator.Error![][]const u8 {
    const n = mol.numAtoms();
    const out = try arena.alloc([]const u8, n * options.radius);
    @memset(out, "");
    const atoms = try arena.dupe(mol_mod.Atom, mol.atoms.items);
    for (atoms) |*a| {
        if (a.chiral_tag == .none) mhfp.unmarkHydrogen(a);
    }
    const map = try arena.alloc(?AtomIdx, n);
    const in_env = try arena.alloc(bool, mol.numBonds());
    // RDKit's fragments keep the atom order of the molecule.
    const order = try arena.alloc(AtomIdx, n);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    for (0..n) |i| {
        const root: AtomIdx = @intCast(i);
        var r: u32 = 1;
        while (r <= options.radius) : (r += 1) {
            const bonds = try mhfp.environment(arena, mol, r, root, in_env);
            if (bonds.len == 0) continue;
            var frag = try smiles.fragment(arena, mol, atoms, order, bonds, map);
            var text: std.ArrayList(u8) = .empty;
            try smiles.write(arena, &frag, map[i].?, false, &text);
            out[i * options.radius + r - 1] = text.items;
        }
    }
    return out;
}

/// The shingles of a sanitized molecule, each once, in no particular order
/// (`MAP4Calculator._calculate`). Owned by `arena`.
pub fn shingles(arena: Allocator, mol: *Mol, options: Options) Allocator.Error![]const []const u8 {
    const n = mol.numAtoms();
    const env = try environments(arena, mol, options);

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var list: std.ArrayList([]const u8) = .empty;
    const dist = try arena.alloc(u32, n);
    const queue = try arena.alloc(AtomIdx, n);
    const unreached = std.math.maxInt(u32);
    for (0..n) |i| {
        @memset(dist, unreached);
        dist[i] = 0;
        queue[0] = @intCast(i);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const cur = queue[head];
            for (mol.bondsOf(cur)) |bi| {
                const nbr = mol.neighbor(cur, bi);
                if (dist[nbr] != unreached) continue;
                dist[nbr] = dist[cur] + 1;
                queue[tail] = nbr;
                tail += 1;
            }
        }
        for (i + 1..n) |j| {
            // RDKit's distance matrix holds 1e8 between fragments, which
            // `int` prints in full.
            const d: u64 = if (dist[j] == unreached) 100000000 else dist[j];
            for (0..options.radius) |r| {
                const a = env[i * options.radius + r];
                const b = env[j * options.radius + r];
                const lo, const hi = if (std.mem.order(u8, a, b) == .gt) .{ b, a } else .{ a, b };
                const text = try std.fmt.allocPrint(arena, "{s}|{d}|{s}", .{ lo, d, hi });
                const entry = try seen.getOrPut(arena, text);
                if (!entry.found_existing) try list.append(arena, text);
            }
        }
    }
    return list.items;
}

/// MAP4 of a sanitized molecule into `out`, which must hold
/// `encoder.permutations()` values.
pub fn encode(encoder: *const mhfp.Encoder, allocator: Allocator, mol: *Mol, options: Options, out: []u32) Allocator.Error!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    encoder.fromStrings(try shingles(arena_state.allocator(), mol, options), out);
}

/// TMAP's MinHash of string arrays (`tmap.Minhash(d, seed)`). The
/// permutations `a * h + b` (mod 2^32) come from `std::mt19937`: `a` and
/// `b` are drawn in `[1, 2^32 - 1]` and `[0, 2^32 - 1]` and drawn again
/// (with the range of `a`, as the library does) when they are already among
/// the earlier ones; `h` is the 32-bit FNV-1a hash of the string.
pub const Tmap = struct {
    allocator: Allocator,
    a: []u32,
    b: []u32,

    pub const default_seed = 42;

    pub fn init(allocator: Allocator, count: usize, seed: u32) Allocator.Error!Tmap {
        const a = try allocator.alloc(u32, count);
        errdefer allocator.free(a);
        const b = try allocator.alloc(u32, count);
        errdefer allocator.free(b);
        // The library finds duplicates in arrays that start as zeros, so a
        // zero `b` is always drawn again.
        const a_tmp = try allocator.alloc(u32, count);
        defer allocator.free(a_tmp);
        const b_tmp = try allocator.alloc(u32, count);
        defer allocator.free(b_tmp);
        @memset(a_tmp, 0);
        @memset(b_tmp, 0);
        var rng = diversity.Mt19937.init(seed);
        for (0..count) |i| {
            var x = drawNonzero(&rng);
            while (std.mem.indexOfScalar(u32, a_tmp, x) != null) x = drawNonzero(&rng);
            var y = rng.next();
            while (std.mem.indexOfScalar(u32, b_tmp, y) != null) y = drawNonzero(&rng);
            a_tmp[i] = x;
            b_tmp[i] = y;
            a[i] = x;
            b[i] = y;
        }
        return .{ .allocator = allocator, .a = a, .b = b };
    }

    /// `uniform_int_distribution(1, 2^32 - 1)` over a 32-bit engine.
    fn drawNonzero(rng: *diversity.Mt19937) u32 {
        while (true) {
            const u = rng.next();
            if (u != std.math.maxInt(u32)) return u + 1;
        }
    }

    pub fn deinit(self: *Tmap) void {
        self.allocator.free(self.a);
        self.allocator.free(self.b);
        self.* = undefined;
    }

    pub fn permutations(self: *const Tmap) usize {
        return self.a.len;
    }

    /// The MinHash of the strings into `out`, `permutations()` values; the
    /// empty set gives 2^32 - 1 everywhere.
    pub fn fromStrings(self: *const Tmap, strings: []const []const u8, out: []u32) void {
        std.debug.assert(out.len == self.a.len);
        @memset(out, std.math.maxInt(u32));
        for (strings) |text| {
            const h = mhfp.fnv1a(text);
            for (out, self.a, self.b) |*m, a, b| m.* = @min(m.*, a *% h +% b);
        }
    }
};

/// MAP4 of a sanitized molecule with TMAP's MinHash (the reference's
/// numbers) into `out`, which must hold `minhash.permutations()` values.
pub fn encodeTmap(minhash: *const Tmap, allocator: Allocator, mol: *Mol, options: Options, out: []u32) Allocator.Error!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    minhash.fromStrings(try shingles(arena_state.allocator(), mol, options), out);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectShingles(smi: []const u8, expected: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smi});
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var m = try parseSmiles(arena, smi, .{});
    const got = try arena.dupe([]const u8, try shingles(arena, &m, .{}));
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

// MAP4Calculator(return_strings=True)._calculate of reymond-group/map4
// (tmap stubbed out), RDKit 2026.09.2.
test "shingles agree with the reference" {
    try expectShingles("CCO", &.{ "C(C)O|1|CC", "C(C)O|1|OC", "CCO|2|OCC", "CC|2|OC", "|1|CCO", "|1|OCC" });
    try expectShingles("C[C@H](N)C(=O)O", &.{
        "C(=O)(O)C(C)N|1|C(C)(N)C(=O)O", "C(=O)(O)C(C)N|1|O=C([CH])O", "C(=O)(O)C(C)N|1|OC([CH])=O",
        "C(=O)(O)C(C)N|2|CC(C)N",        "C(=O)(O)C(C)N|2|NC(C)C",     "C(C)(C)N|1|C([CH])(=O)O",
        "C(C)(C)N|1|C[CH]",              "C(C)(C)N|1|N[CH]",           "C(C)(C)N|2|O=C",
        "C(C)(C)N|2|OC",                 "C(C)(N)C(=O)O|1|CC(C)N",     "C(C)(N)C(=O)O|1|NC(C)C",
        "C(C)(N)C(=O)O|2|O=C([CH])O",    "C(C)(N)C(=O)O|2|OC([CH])=O", "C([CH])(=O)O|1|O=C",
        "C([CH])(=O)O|1|OC",             "C([CH])(=O)O|2|C[CH]",       "C([CH])(=O)O|2|N[CH]",
        "CC(C)N|2|NC(C)C",               "CC(C)N|3|O=C([CH])O",        "CC(C)N|3|OC([CH])=O",
        "C[CH]|2|N[CH]",                 "C[CH]|3|O=C",                "C[CH]|3|OC",
        "NC(C)C|3|O=C([CH])O",           "NC(C)C|3|OC([CH])=O",        "N[CH]|3|O=C",
        "N[CH]|3|OC",                    "O=C([CH])O|2|OC([CH])=O",    "O=C|2|OC",
    });
}

// tmap.Minhash(8).from_string_array(["a", "b"]) of TMAP 1.0.16.
test "TMAP's MinHash agrees with the library" {
    var minhash = try Tmap.init(testing.allocator, 8, Tmap.default_seed);
    defer minhash.deinit();
    var values: [8]u32 = undefined;
    minhash.fromStrings(&.{ "a", "b" }, &values);
    try testing.expectEqualSlices(u32, &.{ 2212273767, 865464383, 3220240811, 4162827301, 2148924828, 1244008474, 1151029678, 363547692 }, &values);
    minhash.fromStrings(&.{}, &values);
    for (values) |v| try testing.expectEqual(@as(u32, std.math.maxInt(u32)), v);
}
