//! The Morgan fingerprint with every option of RDKit's
//! `rdFingerprintGenerator.GetMorganGenerator` and of its fingerprint calls
//! (`MorganGenerator.cpp`, `FingerprintGenerator.cpp`), and the
//! `AdditionalOutput` tables.
//!
//! `fingerprint.morganBits` and friends cover the common case with a
//! search tuned for speed. This module is the plain port, one environment
//! search that follows RDKit line by line, for what that search does not
//! offer:
//!
//! - `use_bond_types = false`: every bond hashes as 1;
//! - `include_ring_membership = false`: the atom invariant leaves out the
//!   ring component;
//! - `only_nonzero_invariants`: atoms with a zero invariant (those without
//!   a feature in an FCFP) start no environment, and are tried last when
//!   several atoms reach the same one;
//! - `include_redundant_environments`: environments that repeat a set of
//!   bonds are kept, and atoms never go dead;
//! - `from_atoms`: only the environments of these atoms are reported (all
//!   atoms still grow);
//! - `atom_invariants`, `bond_invariants`: custom invariants
//!   (`customAtomInvariants`, `customBondInvariants`);
//! - count simulation (`count_bounds`) in `bits`.
//!
//! The neighbourhoods are bit sets with a bit per bond for every atom, as in
//! RDKit, so memory grows with atoms times bonds; use `fingerprint.morganBits`
//! for very large molecules. `ignoreAtoms` has no effect in RDKit's Morgan
//! generator and is not offered.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const descriptors = @import("descriptors.zig");
const fingerprint = @import("fingerprint.zig");
const feature = @import("fingerprint_feature.zig");
const legacy_cip = @import("legacy_cip.zig");
const output = @import("fingerprint_output.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const hashCombine = fingerprint.hashCombine;
pub const Environment = fingerprint.Environment;

pub const Options = struct {
    radius: u32 = 2,
    /// FCFP: start from pharmacophoric features.
    features: bool = false,
    feature_patterns: ?*const feature.Patterns = null,
    include_chirality: bool = false,
    use_bond_types: bool = true,
    include_ring_membership: bool = true,
    only_nonzero_invariants: bool = false,
    include_redundant_environments: bool = false,
    from_atoms: ?[]const AtomIdx = null,
    /// Replace the atom invariants (one per atom).
    atom_invariants: ?[]const u32 = null,
    /// Replace the bond invariants (one per bond).
    bond_invariants: ?[]const u32 = null,
};

/// RDKit's `getConnectivityInvariants(mol, invars, includeRingMembership)`.
fn connectivityInvariants(allocator: Allocator, mol: *Mol, ring_membership: bool) Allocator.Error![]u32 {
    const info = try mol.ringInfo();
    const out = try allocator.alloc(u32, mol.numAtoms());
    for (mol.atoms.items, out, 0..) |a, *inv, i| {
        const atom: AtomIdx = @intCast(i);
        var h_neighbors: u32 = 0;
        for (mol.bondsOf(atom)) |bi| {
            h_neighbors += @intFromBool(mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == 1);
        }
        const delta_mass: i32 = @intFromFloat(descriptors.atomMass(a) - element.atomicWeight(a.atomic_num));
        const components = [_]u32{
            a.atomic_num,
            mol.degree(atom) + a.totalHs(),
            a.totalHs() + h_neighbors,
            @bitCast(@as(i32, a.formal_charge)),
            @bitCast(delta_mass),
            1,
        };
        const len: usize = if (ring_membership and info.isAtomInRing(atom)) 6 else 5;
        var seed: u32 = 0;
        for (components[0..len]) |c| seed = hashCombine(seed, c);
        inv.* = seed;
    }
    return out;
}

/// RDKit's `MorganBondInvGenerator`.
fn bondInvariants(allocator: Allocator, mol: *Mol, options: Options, labels: ?legacy_cip.Labels) Allocator.Error![]u32 {
    const out = try allocator.alloc(u32, mol.numBonds());
    for (mol.bonds.items, out, 0..) |b, *code, i| {
        code.* = 1;
        if (!options.use_bond_types) continue;
        code.* = fingerprint.bondInvariant(b.order);
        if (labels) |l| switch (l.bonds[i]) {
            .none => {},
            .z => code.* = 100 + 10 * fingerprint.bondInvariant(.double) + 2,
            .e => code.* = 100 + 10 * fingerprint.bondInvariant(.double) + 3,
        };
    }
    return out;
}

const Pair = struct {
    bond: i32,
    invariant: u32,
    fn lt(_: void, a: Pair, b: Pair) bool {
        if (a.bond != b.bond) return a.bond < b.bond;
        return a.invariant < b.invariant;
    }
};

const SetContext = struct {
    pub fn hash(_: SetContext, key: []const u64) u64 {
        var h: u64 = 0;
        for (key) |w| h = (h ^ w) *% 0x9e3779b97f4a7c15;
        return h;
    }
    pub fn eql(_: SetContext, a: []const u64, b: []const u64) bool {
        return std.mem.eql(u64, a, b);
    }
};

/// The environments of `mol`, in RDKit's order: radius 0 by atom, then each
/// round sorted by neighbourhood, code and atom. The caller owns the result.
pub fn environments(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error![]Environment {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const n = mol.numAtoms();
    const n_bonds = mol.numBonds();
    var result: std.ArrayList(Environment) = .empty;
    errdefer result.deinit(allocator);

    var labels: ?legacy_cip.Labels = null;
    if (options.include_chirality) labels = try legacy_cip.assign(arena, mol);
    const initial: []u32 = blk: {
        if (options.atom_invariants) |custom| break :blk try arena.dupe(u32, custom);
        if (options.features) {
            if (options.feature_patterns) |p| break :blk try p.invariants(arena, mol);
            break :blk try feature.invariants(arena, mol);
        }
        break :blk try connectivityInvariants(arena, mol, options.include_ring_membership);
    };
    const bond_codes = if (options.bond_invariants) |custom|
        try arena.dupe(u32, custom)
    else
        try bondInvariants(arena, mol, options, labels);
    std.debug.assert(initial.len >= n and bond_codes.len >= n_bonds);

    var current = try arena.dupe(u32, initial);
    var next = try arena.alloc(u32, n);
    @memset(next, 0);

    const include = try arena.alloc(bool, n);
    if (options.from_atoms) |from| {
        @memset(include, false);
        for (from) |a| include[a] = true;
    } else @memset(include, true);

    const words: usize = (n_bonds + 63) / 64;
    var neighborhoods = try arena.alloc(u64, n * words);
    @memset(neighborhoods, 0);
    var round = try arena.dupe(u64, neighborhoods);
    const dead = try arena.alloc(bool, n);
    @memset(dead, false);
    const chiral = try arena.alloc(bool, n);
    @memset(chiral, false);

    // Atoms with zero invariants come last when only the others count.
    const order = try arena.alloc(AtomIdx, n);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    if (options.only_nonzero_invariants) {
        std.mem.sort(AtomIdx, order, initial, struct {
            fn lt(inv: []const u32, a: AtomIdx, b: AtomIdx) bool {
                const za = inv[a] == 0;
                const zb = inv[b] == 0;
                if (za != zb) return !za;
                return a < b;
            }
        }.lt);
    }

    for (0..n) |i| {
        if (include[i] and (!options.only_nonzero_invariants or current[i] != 0)) {
            try result.append(allocator, .{ .code = current[i], .atom = @intCast(i), .radius = 0 });
        }
    }

    var seen: std.HashMapUnmanaged([]const u64, void, SetContext, std.hash_map.default_max_load_percentage) = .empty;
    const Tuple = struct { atom: AtomIdx, code: u32 };
    var tuples: std.ArrayList(Tuple) = .empty;
    var keys: std.ArrayList(Pair) = .empty;
    for (0..options.radius) |layer| {
        tuples.clearRetainingCapacity();
        for (order) |atom| {
            if (dead[atom]) continue;
            if (mol.degree(atom) == 0) {
                dead[atom] = true;
                continue;
            }
            const set = round[atom * words ..][0..words];
            keys.clearRetainingCapacity();
            for (mol.bondsOf(atom)) |bi| {
                set[bi / 64] |= @as(u64, 1) << @intCast(bi % 64);
                const other = mol.neighbor(atom, bi);
                for (set, neighborhoods[other * words ..][0..words]) |*w, o| w.* |= o;
                try keys.append(arena, .{ .bond = @bitCast(bond_codes[bi]), .invariant = current[other] });
            }
            std.mem.sort(Pair, keys.items, {}, Pair.lt);
            var code = hashCombine(@intCast(layer), current[atom]);
            var looks_chiral = mol.atoms.items[atom].chiral_tag != .none;
            for (keys.items, 0..) |k, ki| {
                // hash_combine of a std::pair hashes its two members in turn.
                code = hashCombine(code, hashCombine(hashCombine(0, @bitCast(k.bond)), k.invariant));
                if (options.include_chirality and looks_chiral and !chiral[atom]) {
                    if (k.bond != 1) {
                        looks_chiral = false;
                    } else if (ki > 0 and k.invariant == keys.items[ki - 1].invariant) {
                        looks_chiral = false;
                    }
                }
            }
            if (options.include_chirality and looks_chiral) {
                chiral[atom] = true;
                code = hashCombine(code, switch (labels.?.atoms[atom]) {
                    .r => 3,
                    .s => 2,
                    .none => 1,
                });
            }
            next[atom] = code;
            try tuples.append(arena, .{ .atom = atom, .code = code });
        }

        const SortContext = struct {
            round: []const u64,
            words: usize,
            fn lt(self: @This(), a: Tuple, b: Tuple) bool {
                const sa = self.round[a.atom * self.words ..][0..self.words];
                const sb = self.round[b.atom * self.words ..][0..self.words];
                switch (std.mem.order(u64, sa, sb)) {
                    .lt => return true,
                    .gt => return false,
                    .eq => {},
                }
                if (a.code != b.code) return a.code < b.code;
                return a.atom < b.atom;
            }
        };
        std.mem.sort(Tuple, tuples.items, SortContext{ .round = round, .words = words }, SortContext.lt);
        for (tuples.items) |t| {
            const set = round[t.atom * words ..][0..words];
            if (options.include_redundant_environments or !seen.contains(set)) {
                if (!options.only_nonzero_invariants or initial[t.atom] != 0) {
                    if (include[t.atom]) {
                        try result.append(allocator, .{ .code = t.code, .atom = t.atom, .radius = @intCast(layer + 1) });
                        try seen.put(arena, try arena.dupe(u64, set), {});
                    }
                }
            } else dead[t.atom] = true;
        }

        std.mem.swap([]u32, &current, &next);
        @memset(next, 0);
        @memcpy(neighborhoods, round);
    }
    return result.toOwnedSlice(allocator);
}

fn codes(allocator: Allocator, envs: []const Environment) Allocator.Error![]u32 {
    const out = try allocator.alloc(u32, envs.len);
    for (envs, out) |e, *c| c.* = e.code;
    return out;
}

/// Folded bit vector (`GetFingerprint` with `fpSize = n_bits`); with
/// `count_bounds`, count simulation. `words` must hold
/// `fingerprint.wordCount(n_bits)` words. `error.InvalidFingerprintSize`
/// when `n_bits` is too small for count simulation.
pub fn bits(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, count_bounds: ?[]const u32, words: []u64) fingerprint.FoldError!void {
    const envs = try environments(allocator, mol, options);
    defer allocator.free(envs);
    const list = try codes(allocator, envs);
    defer allocator.free(list);
    try fingerprint.foldCodes(list, n_bits, count_bounds, words);
}

/// Unfolded count fingerprint (`GetSparseCountFingerprint`).
pub fn counts(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!fingerprint.CountFingerprint {
    const envs = try environments(allocator, mol, options);
    defer allocator.free(envs);
    const list = try codes(allocator, envs);
    defer allocator.free(list);
    return fingerprint.CountFingerprint.fromCodes(allocator, list);
}

/// The additional output of a fingerprint of `n_bits` bits (0 for the
/// unfolded one), with count simulation if `count_bounds` is set.
pub fn additionalOutput(allocator: Allocator, mol: *Mol, options: Options, n_bits: usize, count_bounds: ?[]const u32) fingerprint.FoldError!output.Output {
    const envs = try environments(allocator, mol, options);
    defer allocator.free(envs);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const features = try arena.alloc(output.Feature, envs.len);
    for (envs, features) |e, *f| {
        const atom = try arena.alloc(u32, 1);
        atom[0] = e.atom;
        f.* = .{ .code = e.code, .atoms = atom, .info = .{ e.atom, e.radius } };
    }
    return output.build(allocator, mol.numAtoms(), features, n_bits, count_bounds);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "default options give the usual fingerprint" {
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    var a: [32]u64 = undefined;
    var b: [32]u64 = undefined;
    try bits(testing.allocator, &m, .{}, 2048, null, &a);
    try fingerprint.morganBits(testing.allocator, &m, .{}, 2048, &b);
    try testing.expectEqualSlices(u64, &a, &b);
}

test "count simulation needs more bits than count bounds" {
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    var words: [1]u64 = undefined;
    const bounds = &fingerprint.default_count_bounds;
    for (1..5) |n| {
        try testing.expectError(error.InvalidFingerprintSize, bits(testing.allocator, &m, .{}, n, bounds, &words));
        try testing.expectError(error.InvalidFingerprintSize, additionalOutput(testing.allocator, &m, .{}, n, bounds));
    }
    try bits(testing.allocator, &m, .{}, 5, bounds, &words);
}
