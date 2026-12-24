//! Fingerprints and similarity measures.
//!
//! This file holds the Morgan (circular, ECFP-like) fingerprint, the bit
//! vector and count fingerprint types and the similarity measures. More
//! fingerprints live in files of their own and are reachable from here:
//! `pattern` (substructure screening), `rdkit` (hashed subgraphs), `maccs`
//! (MACCS keys), `atom_pair` (atom pairs) and `torsion` (topological
//! torsions).
//!
//! The Morgan fingerprints are meant to be identical to those of RDKit's
//! `rdFingerprintGenerator.GetMorganGenerator(radius, fpSize)` with default
//! settings: same atom invariants, same hash function, same handling of
//! duplicate environments. That makes fingerprints interchangeable between
//! the toolkits wherever both perceive the molecule the same way. Two
//! options follow the generator's options of the same name:
//!
//! - `features` swaps the atom invariants for pharmacophoric features
//!   (FCFP, `GetMorganFeatureAtomInvGen`), see `feature`;
//! - `include_chirality` adds the configuration of stereocentres and double
//!   bonds. RDKit hashes the labels of its legacy CIP assignment there, not
//!   real CIP labels, so this uses `legacy_cip`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const descriptors = @import("descriptors.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// Pattern fingerprint for substructure screening (RDKit
/// `PatternFingerprint`).
pub const pattern = @import("fingerprint_pattern.zig");
/// Hashed-subgraph fingerprint (RDKit `RDKFingerprint`).
pub const rdkit = @import("fingerprint_rdkit.zig");
/// MACCS keys.
pub const maccs = @import("fingerprint_maccs.zig");
/// Atom-pair fingerprint (RDKit `GetAtomPairGenerator`).
pub const atom_pair = @import("fingerprint_atompair.zig");
/// Topological-torsion fingerprint (RDKit `GetTopologicalTorsionGenerator`).
pub const torsion = @import("fingerprint_torsion.zig");
/// Layered fingerprint (RDKit `LayeredFingerprint`).
pub const layered = @import("fingerprint_layered.zig");
/// Extended reduced graph fingerprint (RDKit `GetErGFingerprint`).
pub const erg = @import("fingerprint_erg.zig");
/// 2D pharmacophore fingerprints (RDKit `Pharm2D`).
pub const pharm2d = @import("fingerprint_pharm2d.zig");
/// MinHash fingerprints MHFP and SECFP (RDKit `MHFPEncoder`).
pub const mhfp = @import("fingerprint_mhfp.zig");
/// Molecular Quantum Numbers (RDKit `MQNs_`).
pub const mqn = @import("fingerprint_mqn.zig");
/// MAP4 MinHashed atom-pair fingerprint (reymond-group/map4).
pub const map4 = @import("fingerprint_map4.zig");
/// E3FP, the 3D extended fingerprint of a conformer (Axen et al. 2017).
pub const e3fp = @import("fingerprint_e3fp.zig");
/// ElectroShape, USR with partial charge as a fourth dimension.
pub const electroshape = @import("fingerprint_electroshape.zig");
/// RDKit's `AdditionalOutput` tables of the fingerprint generators.
pub const output = @import("fingerprint_output.zig");
/// Morgan fingerprint with all options of RDKit's generator.
pub const morgan_generator = @import("fingerprint_morgan_generator.zig");
/// Pharmacophoric atom invariants for feature Morgan fingerprints.
pub const feature = @import("fingerprint_feature.zig");
/// RDKit's legacy R/S and E/Z labels, which its fingerprints hash.
pub const legacy_cip = @import("legacy_cip.zig");

// ---------------------------------------------------------------------------
// Hashing.

/// `boost::hash_combine` as vendored by RDKit (`RDGeneral/hash/hash.hpp`),
/// where the seed is 32 bits wide on every platform and overflow wraps.
pub fn hashCombine(seed: u32, value: u32) u32 {
    return seed ^ (value +% 0x9e3779b9 +% (seed << 6) +% (seed >> 2));
}

fn hashRange(values: []const u32) u32 {
    var seed: u32 = 0;
    for (values) |v| seed = hashCombine(seed, v);
    return seed;
}

/// Numeric value of RDKit's `Bond::BondType`, which is what its Morgan
/// generator hashes for a bond.
pub fn bondInvariant(order: mol_mod.BondOrder) u32 {
    return switch (order) {
        .single => 1,
        .double => 2,
        .triple => 3,
        .quadruple => 4,
        .aromatic => 12,
        .dative => 17,
        .zero => 21,
    };
}

/// What RDKit's pattern and path fingerprints hash for a bond: its type,
/// with every aromatic bond counting as aromatic whatever its order says.
pub fn bondTypeCode(bond: mol_mod.Bond) u32 {
    return if (bond.is_aromatic) bondInvariant(.aromatic) else bondInvariant(bond.order);
}

/// Initial atom identifiers (RDKit `getConnectivityInvariants`): a hash of
/// atomic number, number of neighbours including hydrogens, hydrogen count,
/// formal charge, isotope mass difference and ring membership. The caller
/// owns the result.
pub fn connectivityInvariants(allocator: Allocator, mol: *Mol) Allocator.Error![]u32 {
    const in_ring = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(in_ring);
    const info = try mol.ringInfo();
    for (in_ring, 0..) |*r, i| r.* = info.isAtomInRing(@intCast(i));

    const out = try allocator.alloc(u32, mol.numAtoms());
    for (mol.atoms.items, out, in_ring, 0..) |a, *inv, ring, i| {
        const atom: AtomIdx = @intCast(i);
        var h_neighbors: u32 = 0;
        for (mol.bondsOf(atom)) |bi| {
            h_neighbors += @intFromBool(mol.atoms.items[mol.neighbor(atom, bi)].atomic_num == 1);
        }
        // Truncated towards zero like the C++ cast, so 13C gives 0 and 14C
        // gives 1.
        const delta_mass: i32 = @intFromFloat(descriptors.atomMass(a) - element.atomicWeight(a.atomic_num));
        const components: [6]u32 = .{
            a.atomic_num,
            mol.degree(atom) + a.totalHs(),
            a.totalHs() + h_neighbors,
            @bitCast(@as(i32, a.formal_charge)),
            @bitCast(delta_mass),
            1,
        };
        // Ring atoms hash one more component; other atoms do not hash a 0
        // in its place.
        const len: usize = if (ring) 6 else 5;
        inv.* = hashRange(components[0..len]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Environments.

pub const MorganOptions = struct {
    /// Number of growth rounds: 2 corresponds to ECFP4, 3 to ECFP6.
    radius: u32 = 2,
    /// Start from pharmacophoric features (donor, acceptor, aromatic,
    /// halogen, basic, acidic) instead of the connectivity invariants: the
    /// feature Morgan fingerprint, FCFP.
    features: bool = false,
    /// Compiled feature patterns for `features`. When null they are
    /// compiled for each molecule; pass them when fingerprinting many.
    feature_patterns: ?*const feature.Patterns = null,
    /// Hash the configuration of stereocentres and double bonds, as RDKit's
    /// `includeChirality` does: an atom with a chirality mark whose
    /// neighbours all differ adds its legacy R/S label (`legacy_cip`) from
    /// that round on, and a double bond with a legacy E/Z label hashes as a
    /// bond type of its own.
    include_chirality: bool = false,
};

/// The per-molecule data `include_chirality` needs.
const Chirality = struct {
    labels: legacy_cip.Labels,
    /// The bond invariants, with labelled double bonds set apart.
    bond_codes: []u32,
    /// Atoms that have been found chiral; they add their label in every
    /// round from then on.
    chiral: []bool,

    fn init(allocator: Allocator, mol: *Mol) Allocator.Error!Chirality {
        var labels = try legacy_cip.assign(allocator, mol);
        errdefer labels.deinit();
        const bond_codes = try allocator.alloc(u32, mol.numBonds());
        errdefer allocator.free(bond_codes);
        for (mol.bonds.items, bond_codes, labels.bonds) |b, *code, label| {
            // RDKit: 100 + 10 * bond type + bond stereo, with STEREOZ = 2
            // and STEREOE = 3.
            code.* = switch (label) {
                .none => bondInvariant(b.order),
                .z => 100 + 10 * bondInvariant(.double) + 2,
                .e => 100 + 10 * bondInvariant(.double) + 3,
            };
        }
        const chiral = try allocator.alloc(bool, mol.numAtoms());
        @memset(chiral, false);
        return .{ .labels = labels, .bond_codes = bond_codes, .chiral = chiral };
    }

    fn deinit(self: *Chirality, allocator: Allocator) void {
        self.labels.deinit();
        allocator.free(self.bond_codes);
        allocator.free(self.chiral);
    }

    /// `code` with the label of `atom` added if the atom is chiral; `keys`
    /// are its neighbours in sorted order.
    fn apply(self: *Chirality, mol: *const Mol, atom: AtomIdx, keys: []const NeighborKey, code: u32) u32 {
        if (mol.atoms.items[atom].chiral_tag == .none) return code;
        if (!self.chiral[atom]) {
            // Only single bonds, to neighbours that differ so far.
            for (keys, 0..) |key, k| {
                if (key.bond != bondInvariant(.single)) return code;
                if (k > 0 and key.invariant == keys[k - 1].invariant) return code;
            }
            self.chiral[atom] = true;
        }
        return hashCombine(code, switch (self.labels.atoms[atom]) {
            .r => 3,
            .s => 2,
            .none => 1,
        });
    }
};

/// One feature of a Morgan fingerprint: the hash of the environment of
/// `atom` up to `radius` bonds away.
pub const Environment = struct {
    code: u32,
    atom: AtomIdx,
    radius: u32,
};

const NeighborKey = struct {
    bond: u32,
    invariant: u32,

    fn lessThan(_: void, a: NeighborKey, b: NeighborKey) bool {
        // RDKit sorts pairs of (int32 bond type, uint32 invariant); bond
        // types are small positive numbers, so unsigned order is the same.
        if (a.bond != b.bond) return a.bond < b.bond;
        return a.invariant < b.invariant;
    }

    fn hash(self: NeighborKey) u32 {
        return hashCombine(hashCombine(0, self.bond), self.invariant);
    }
};

/// Knobs of the environment search. Only the tests set them.
const Tuning = struct {
    /// Molecules with at most this many bonds keep one bit per bond for
    /// every atom; larger ones keep bond lists.
    dense_max_bonds: usize = default_dense_max_bonds,
    /// Applied to the hash of every bond in the sparse search. The tests
    /// clear bits to make different bond sets hash alike.
    hash_mask: u64 = ~@as(u64, 0),
};

/// Up to here the bit sets of a molecule take a few words each, and
/// or-ing them is cheaper than walking bond lists.
const default_dense_max_bonds = 512;

/// Atom identifiers of the previous round and of the one in progress.
const Codes = struct {
    current: []u32,
    next: []u32,
    neighbors: std.ArrayList(NeighborKey) = .empty,
    /// Set with `include_chirality`.
    chirality: ?*Chirality = null,

    fn deinit(self: *Codes, allocator: Allocator) void {
        allocator.free(self.current);
        allocator.free(self.next);
        self.neighbors.deinit(allocator);
    }

    /// The identifier of `atom` after round `layer`.
    fn grow(self: *Codes, allocator: Allocator, mol: *const Mol, atom: AtomIdx, layer: usize) Allocator.Error!u32 {
        const bonds = mol.bondsOf(atom);
        try self.neighbors.ensureTotalCapacity(allocator, bonds.len);
        // Sorted while they are collected: there is a handful at most.
        const keys = self.neighbors.allocatedSlice();
        for (bonds, 0..) |bi, n| {
            const key: NeighborKey = .{
                .bond = if (self.chirality) |c| c.bond_codes[bi] else bondInvariant(mol.bonds.items[bi].order),
                .invariant = self.current[mol.neighbor(atom, bi)],
            };
            var at = n;
            while (at > 0 and NeighborKey.lessThan({}, key, keys[at - 1])) : (at -= 1) keys[at] = keys[at - 1];
            keys[at] = key;
        }

        var code = hashCombine(@intCast(layer), self.current[atom]);
        for (keys[0..bonds.len]) |key| code = hashCombine(code, key.hash());
        if (self.chirality) |c| code = c.apply(mol, atom, keys[0..bonds.len], code);
        self.next[atom] = code;
        return code;
    }

    /// Atoms that were already dead keep a zero identifier from here on,
    /// which their neighbours hash; RDKit does the same.
    fn advance(self: *Codes) void {
        @memcpy(self.current, self.next);
        @memset(self.next, 0);
    }
};

/// Enumerates the atom environments of a Morgan fingerprint: one per atom
/// at radius 0, then one per atom and round as long as the environment
/// covers a set of bonds not seen before. Among atoms that reach the same
/// set in the same round, the one with the smallest code (then the smallest
/// index) reports it. The environments come ordered by radius and atom.
/// The caller owns the result.
///
/// Working memory is proportional to the size of the molecule plus the
/// number of environments reported, and time to the number of bonds that
/// enter the environments round by round; see the notes above
/// `sparseRounds`.
pub fn morganEnvironments(allocator: Allocator, mol: *Mol, options: MorganOptions) Allocator.Error![]Environment {
    return environmentList(allocator, mol, options, .{});
}

fn environmentList(allocator: Allocator, mol: *Mol, options: MorganOptions, tuning: Tuning) Allocator.Error![]Environment {
    var list: std.ArrayList(Environment) = .empty;
    errdefer list.deinit(allocator);
    try findEnvironments(allocator, mol, options, tuning, .{ .environments = &list });
    return list.toOwnedSlice(allocator);
}

/// Where the environments go as they are found. The fingerprints take them
/// one by one: a large molecule can have millions.
const Sink = union(enum) {
    environments: *std.ArrayList(Environment),
    codes: *std.ArrayList(u32),
    bits: struct { words: []u64, n_bits: usize },

    fn ensureUnusedCapacity(self: Sink, allocator: Allocator, n: usize) Allocator.Error!void {
        switch (self) {
            inline .environments, .codes => |list| try list.ensureUnusedCapacity(allocator, n),
            .bits => {},
        }
    }

    fn addAssumeCapacity(self: Sink, env: Environment) void {
        switch (self) {
            .environments => |list| list.appendAssumeCapacity(env),
            .codes => |list| list.appendAssumeCapacity(env.code),
            .bits => |fp| {
                const bit = env.code % fp.n_bits;
                fp.words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
            },
        }
    }
};

fn findEnvironments(allocator: Allocator, mol: *Mol, options: MorganOptions, tuning: Tuning, sink: Sink) Allocator.Error!void {
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();

    const initial = if (!options.features)
        try connectivityInvariants(allocator, mol)
    else if (options.feature_patterns) |patterns|
        try patterns.invariants(allocator, mol)
    else
        try feature.invariants(allocator, mol);
    var codes: Codes = .{ .current = initial, .next = &.{} };
    defer codes.deinit(allocator);
    var chirality: Chirality = undefined;
    if (options.include_chirality) {
        chirality = try .init(allocator, mol);
        codes.chirality = &chirality;
    }
    defer if (options.include_chirality) chirality.deinit(allocator);
    codes.next = try allocator.alloc(u32, n_atoms);
    @memset(codes.next, 0);

    try sink.ensureUnusedCapacity(allocator, n_atoms);
    for (codes.current, 0..) |code, i| {
        sink.addAssumeCapacity(.{ .code = code, .atom = @intCast(i), .radius = 0 });
    }
    if (options.radius > 0 and n_bonds > 0) {
        if (n_bonds <= tuning.dense_max_bonds) {
            try denseRounds(allocator, mol, options.radius, &codes, sink);
        } else {
            try sparseRounds(allocator, mol, options.radius, &codes, sink, tuning.hash_mask);
        }
    }
}

// What both searches do in a round. Every living atom grows its bond set
// and gets a new code. A set that produced a feature in an earlier round
// kills the atom: it would only repeat it again. Of the atoms that reach
// the same new set in the same round, the one with the smallest code, then
// the smallest index, reports the feature and the others die. (RDKit sorts
// the atoms of a round by set, code and index and takes the first of each
// set; holding the best atom per set while going through them in order
// gives the same without sorting.) A dead atom keeps its set, and from the
// round after its death on its neighbours hash a zero for it.

// The rounds, with the environments as bit sets. This is the fast path for
// molecules of ordinary size.

/// The set of bonds covered by each atom's environment, one fixed-width
/// bit set per atom.
const BondSets = struct {
    words_per_set: usize,
    words: []u64,

    fn init(allocator: Allocator, n_sets: usize, n_bonds: usize) Allocator.Error!BondSets {
        const words_per_set = (n_bonds + 63) / 64;
        const words = try allocator.alloc(u64, n_sets * words_per_set);
        @memset(words, 0);
        return .{ .words_per_set = words_per_set, .words = words };
    }

    fn deinit(self: *BondSets, allocator: Allocator) void {
        allocator.free(self.words);
    }

    fn get(self: BondSets, i: usize) []u64 {
        return self.words[i * self.words_per_set ..][0..self.words_per_set];
    }
};

/// The bit sets that produced a feature: a hash table with linear probing.
const SeenBitSets = struct {
    words_per_set: usize,
    /// The sets, in the order of `claims`.
    words: std.ArrayList(u64) = .empty,
    claims: std.ArrayList(Claim) = .empty,
    /// Index into `claims` plus one, or zero. The length is a power of two
    /// and at least twice the number of claims.
    slots: []u32 = &.{},

    const Claim = struct {
        hash: u64,
        /// The round in which the set appeared.
        depth: u32,
        /// The atom that reports it: the best one so far, during that round.
        atom: AtomIdx,
    };

    fn deinit(self: *SeenBitSets, allocator: Allocator) void {
        self.words.deinit(allocator);
        self.claims.deinit(allocator);
        allocator.free(self.slots);
    }

    fn hashOf(set: []const u64) u64 {
        var hash: u64 = 0;
        for (set) |word| hash = (hash ^ word) *% 0x9e3779b97f4a7c15;
        return hash;
    }

    /// The upper bits, which a multiplication mixes best.
    fn slotOf(self: *const SeenBitSets, hash: u64) usize {
        return @intCast(hash >> @intCast(@as(u32, 64) - @ctz(self.slots.len)));
    }

    /// Makes room for `n` more sets, so that `claimFor` cannot fail.
    fn ensureUnusedCapacity(self: *SeenBitSets, allocator: Allocator, n: usize) Allocator.Error!void {
        const total = self.claims.items.len + n;
        try self.claims.ensureTotalCapacity(allocator, total);
        try self.words.ensureTotalCapacity(allocator, total * self.words_per_set);
        if (2 * total <= self.slots.len) return;

        const slots = try allocator.alloc(u32, @max(16, std.math.ceilPowerOfTwoAssert(usize, 2 * total)));
        allocator.free(self.slots);
        self.slots = slots;
        @memset(slots, 0);
        for (self.claims.items, 1..) |claim, number| {
            var slot = self.slotOf(claim.hash);
            while (slots[slot] != 0) slot = (slot + 1) & (slots.len - 1);
            slots[slot] = @intCast(number);
        }
    }

    /// The claim on `set`, and whether there was one. A new claim has only
    /// its hash filled in.
    fn claimFor(self: *SeenBitSets, set: []const u64) struct { *Claim, bool } {
        const hash = hashOf(set);
        var slot = self.slotOf(hash);
        while (self.slots[slot] != 0) : (slot = (slot + 1) & (self.slots.len - 1)) {
            const index = self.slots[slot] - 1;
            const found = &self.claims.items[index];
            if (found.hash != hash) continue;
            if (std.mem.eql(u64, self.words.items[index * self.words_per_set ..][0..set.len], set)) return .{ found, true };
        }
        self.words.appendSliceAssumeCapacity(set);
        self.claims.appendAssumeCapacity(.{ .hash = hash, .depth = undefined, .atom = undefined });
        self.slots[slot] = @intCast(self.claims.items.len);
        return .{ &self.claims.items[self.claims.items.len - 1], false };
    }
};

fn denseRounds(
    allocator: Allocator,
    mol: *const Mol,
    radius: u32,
    codes: *Codes,
    sink: Sink,
) Allocator.Error!void {
    const n_atoms = mol.numAtoms();

    // Bonds within reach of each atom after the previous round and after
    // this one.
    var reach = try BondSets.init(allocator, n_atoms, mol.numBonds());
    defer reach.deinit(allocator);
    var grown = try BondSets.init(allocator, n_atoms, mol.numBonds());
    defer grown.deinit(allocator);

    var seen: SeenBitSets = .{ .words_per_set = grown.words_per_set };
    defer seen.deinit(allocator);
    const dead = try allocator.alloc(bool, n_atoms);
    defer allocator.free(dead);
    @memset(dead, false);

    // The atoms that were alive at the start of the round.
    var candidates: std.ArrayList(AtomIdx) = .empty;
    defer candidates.deinit(allocator);
    try candidates.ensureTotalCapacity(allocator, n_atoms);
    var n_alive: usize = n_atoms;

    for (0..radius) |layer| {
        const depth: u32 = @intCast(layer + 1);
        try seen.ensureUnusedCapacity(allocator, n_alive);
        candidates.clearRetainingCapacity();
        for (0..n_atoms) |i| {
            if (dead[i]) continue;
            const atom: AtomIdx = @intCast(i);
            if (mol.degree(atom) == 0) {
                dead[i] = true;
                continue;
            }
            const set = grown.get(i);
            for (mol.bondsOf(atom)) |bi| {
                set[bi / 64] |= @as(u64, 1) << @intCast(bi % 64);
                for (set, reach.get(mol.neighbor(atom, bi))) |*w, r| w.* |= r;
            }
            const code = try codes.grow(allocator, mol, atom, layer);
            candidates.appendAssumeCapacity(atom);

            const claim, const claimed = seen.claimFor(set);
            if (!claimed) {
                claim.depth = depth;
                claim.atom = atom;
            } else if (claim.depth != depth or codes.next[claim.atom] <= code) {
                // Seen in an earlier round, or in this one by an atom
                // with a smaller index and a code that is not larger.
                dead[i] = true;
            } else {
                dead[claim.atom] = true;
                claim.atom = atom;
            }
        }
        // Every atom is dead: the remaining rounds would add nothing.
        if (candidates.items.len == 0) break;

        try sink.ensureUnusedCapacity(allocator, candidates.items.len);
        for (candidates.items) |atom| {
            if (dead[atom]) continue;
            sink.addAssumeCapacity(.{ .code = codes.next[atom], .atom = atom, .radius = depth });
        }
        n_alive = candidates.items.len;

        codes.advance();
        @memcpy(reach.words, grown.words);
    }
}

// The rounds again for large molecules, where a bit per bond for every atom
// would take memory quadratic in the size of the molecule.
//
// Write S(a, d) for the bonds atom `a` covers after round d. An atom that
// is still alive takes the bonds its neighbours covered a round earlier:
//
//     S(a, d) = bonds(a) ∪ ⋃ S(n, d - 1) over the neighbours n of a
//
// and a dead atom keeps the set it died with. Only the bonds that are new
// in a round are stored, D(a, d) = S(a, d) \ S(a, d - 1). They follow from
// the lists of the two rounds before:
//
//     D(a, d) = ⋃ D(n, d - 1) \ (D(a, d - 1) ∪ D(a, d - 2))
//
// A bond new to a neighbour n in round d - 1 is not in S(n, d - 2), which
// holds S(a, d - 3); so if `a` has it already, it got it in one of its last
// two rounds.
//
// A set is known by a hash that can be updated with the new bonds (the sum
// of a hash per bond) and by its size. Equal hashes do not prove equal
// sets, so before an atom dies on a set seen before, both sets are built
// again from the rounds in which the atoms around them died (`Walker`) and
// compared bond by bond. Two cases need no such walk: a set that did not
// grow in its round repeats itself, and a set as large as the connected
// component of its atom is that component.
//
// Memory: the lists of three rounds, a reference of 16 bytes (in a hash
// table, so up to 2.5 times that) for every environment reported that is
// not a whole component, and a few words per atom and bond. Time: per round
// the lengths of the neighbours' lists, summed over the living atoms; plus
// two walks over the set of every atom that dies on a set that grew in the
// round and is not its whole component.
//
// A list is as long as the outermost shell of the atom's environment: two
// bonds in a chain, a number that grows with the radius in a sheet and with
// its square in a lattice. Only where the shells themselves are a large
// part of the molecule (a random graph of degree three, a dozen rounds in)
// do the lists take more than the bit sets would.

/// The bond set of `atom` after round `depth`.
const SetRef = struct {
    atom: AtomIdx,
    depth: u32,
};

/// The bonds that became part of each atom's set in one round. They are
/// kept in blocks that are used again when the round has become too old:
/// a list that grew by reallocation would leave copies behind in an arena.
const NewBonds = struct {
    /// The list of each atom; empty for an atom that was dead already.
    lists: [][]const BondIdx,
    blocks: std.ArrayList([]BondIdx) = .empty,
    /// The number of blocks in use, and how much of the last one is taken.
    n_used: usize = 0,
    taken: usize = 0,
    /// The length of a block, unless a single list needs more.
    block_len: usize,

    const BondIdx = mol_mod.BondIdx;

    /// A list that is being written: `len` bonds at the start of `room`.
    const List = struct {
        room: []BondIdx,
        len: usize = 0,
    };

    fn init(allocator: Allocator, mol: *const Mol) Allocator.Error!NewBonds {
        const lists = try allocator.alloc([]const BondIdx, mol.numAtoms());
        @memset(lists, &.{});
        return .{ .lists = lists, .block_len = std.math.clamp(4 * @as(usize, mol.numBonds()), 1 << 10, 1 << 16) };
    }

    fn deinit(self: *NewBonds, allocator: Allocator) void {
        allocator.free(self.lists);
        for (self.blocks.items) |block| allocator.free(block);
        self.blocks.deinit(allocator);
    }

    /// Forgets the lists; `lists` is to be filled in again for every atom.
    fn clear(self: *NewBonds) void {
        self.n_used = 0;
        self.taken = 0;
    }

    fn begin(self: *NewBonds) List {
        if (self.n_used == 0) return .{ .room = &.{} };
        return .{ .room = self.blocks.items[self.n_used - 1][self.taken..] };
    }

    fn append(self: *NewBonds, allocator: Allocator, list: *List, bond: BondIdx) Allocator.Error!void {
        if (list.len == list.room.len) try self.move(allocator, list);
        list.room[list.len] = bond;
        list.len += 1;
    }

    /// Moves a list that has filled its block to the start of the next.
    fn move(self: *NewBonds, allocator: Allocator, list: *List) Allocator.Error!void {
        if (self.n_used == self.blocks.items.len or self.blocks.items[self.n_used].len < 2 * list.len) {
            try self.blocks.ensureUnusedCapacity(allocator, 1);
            const block = try allocator.alloc(BondIdx, @max(self.block_len, 4 * list.len));
            self.blocks.insertAssumeCapacity(self.n_used, block);
        }
        const block = self.blocks.items[self.n_used];
        @memcpy(block[0..list.len], list.room[0..list.len]);
        self.n_used += 1;
        self.taken = 0;
        list.room = block;
    }

    fn end(self: *NewBonds, list: List) []const BondIdx {
        self.taken += list.len;
        return list.room[0..list.len];
    }
};

const alive = std.math.maxInt(u32);

/// Rebuilds bond sets of earlier rounds and compares them.
const Walker = struct {
    mol: *const Mol,
    /// The round in which each atom died, `alive` for the others.
    died: []u32,
    /// Marks on bonds and atoms are valid while they equal the stamp they
    /// were made with; taking a new stamp clears them all.
    stamp: u64 = 0,
    bond_stamp: []u64,
    atom_stamp: []u64,
    /// The largest number of rounds found so far for an atom in a walk.
    atom_rounds: []u32,
    /// Atoms waiting in a walk, by the number of rounds they have left.
    queues: std.ArrayList(std.ArrayList(AtomIdx)) = .empty,
    /// The set whose bonds carry `marked_stamp`, if any.
    marked: ?SetRef = null,
    marked_stamp: u64 = 0,
    marked_size: u32 = 0,

    fn init(allocator: Allocator, mol: *const Mol) Allocator.Error!Walker {
        const n_atoms = mol.numAtoms();
        const died = try allocator.alloc(u32, n_atoms);
        errdefer allocator.free(died);
        const bond_stamp = try allocator.alloc(u64, mol.numBonds());
        errdefer allocator.free(bond_stamp);
        const atom_stamp = try allocator.alloc(u64, n_atoms);
        errdefer allocator.free(atom_stamp);
        const atom_rounds = try allocator.alloc(u32, n_atoms);
        @memset(died, alive);
        @memset(bond_stamp, 0);
        @memset(atom_stamp, 0);
        return .{ .mol = mol, .died = died, .bond_stamp = bond_stamp, .atom_stamp = atom_stamp, .atom_rounds = atom_rounds };
    }

    fn deinit(self: *Walker, allocator: Allocator) void {
        allocator.free(self.died);
        allocator.free(self.bond_stamp);
        allocator.free(self.atom_stamp);
        allocator.free(self.atom_rounds);
        for (self.queues.items) |*queue| queue.deinit(allocator);
        self.queues.deinit(allocator);
    }

    fn newStamp(self: *Walker) u64 {
        self.stamp += 1;
        return self.stamp;
    }

    /// Visits the bonds of a set. Without `within`, marks them with a new
    /// stamp and returns their number. With it, returns null as soon as a
    /// bond does not carry that stamp.
    ///
    /// S(x, r) is the bonds of x and S(n, r - 1) of its neighbours, where
    /// an atom that died in round k stands still at S(x, k). The sets of an
    /// atom only grow, so the largest r an atom is reached with decides,
    /// and atoms are taken in order of decreasing r.
    fn walk(self: *Walker, allocator: Allocator, set: SetRef, within: ?u64) Allocator.Error!?u32 {
        const mol = self.mol;
        const visit = self.newStamp();
        while (self.queues.items.len <= set.depth) try self.queues.append(allocator, .empty);
        const queues = self.queues.items;
        defer for (queues[0 .. set.depth + 1]) |*queue| queue.clearRetainingCapacity();

        self.atom_stamp[set.atom] = visit;
        self.atom_rounds[set.atom] = set.depth;
        try queues[set.depth].append(allocator, set.atom);
        var count: u32 = 0;
        var rounds = set.depth;
        while (rounds >= 1) : (rounds -= 1) {
            var i: usize = 0;
            while (i < queues[rounds].items.len) : (i += 1) {
                const x = queues[rounds].items[i];
                // Reached again with more rounds, and handled there.
                if (self.atom_rounds[x] != rounds) continue;
                const left = @min(rounds, self.died[x]) - 1;
                for (mol.bondsOf(x)) |bi| {
                    if (within) |stamp| {
                        if (self.bond_stamp[bi] != stamp) return null;
                    } else if (self.bond_stamp[bi] != visit) {
                        self.bond_stamp[bi] = visit;
                        count += 1;
                    }
                    if (left == 0) continue;
                    const y = mol.neighbor(x, bi);
                    if (self.atom_stamp[y] == visit and self.atom_rounds[y] >= left) continue;
                    self.atom_stamp[y] = visit;
                    self.atom_rounds[y] = left;
                    try queues[left].append(allocator, y);
                }
            }
        }
        return count;
    }

    /// Whether `candidate`, a set of `size` bonds, is the set `known`.
    fn equal(self: *Walker, allocator: Allocator, known: SetRef, candidate: SetRef, size: u32) Allocator.Error!bool {
        const cached = if (self.marked) |m| m.atom == known.atom and m.depth == known.depth else false;
        if (!cached) {
            self.marked = null;
            self.marked_size = (try self.walk(allocator, known, null)).?;
            self.marked_stamp = self.stamp;
            self.marked = known;
        }
        if (self.marked_size != size) return false;
        // Of the same size and inside the other: the same.
        return (try self.walk(allocator, candidate, self.marked_stamp)) != null;
    }

    /// The set `known` is from now on called `renamed`: the same bonds.
    fn rename(self: *Walker, known: SetRef, renamed: SetRef) void {
        const m = self.marked orelse return;
        if (m.atom == known.atom and m.depth == known.depth) self.marked = renamed;
    }
};

/// The bond sets that produced a feature, by hash, except those that are a
/// whole component.
const SeenSets = struct {
    first: Map = .empty,
    /// Sets whose hash another set in `first` has already: next to never,
    /// outside the tests.
    more: std.ArrayList(Entry) = .empty,

    const Entry = struct { hash: u64, set: SetRef };
    /// The keys are well mixed already.
    const Context = struct {
        pub fn hash(_: Context, key: u64) u64 {
            return key;
        }
        pub fn eql(_: Context, a: u64, b: u64) bool {
            return a == b;
        }
    };
    const Map = std.HashMapUnmanaged(u64, SetRef, Context, std.hash_map.default_max_load_percentage);

    fn deinit(self: *SeenSets, allocator: Allocator) void {
        self.first.deinit(allocator);
        self.more.deinit(allocator);
    }

    /// The entry that is the set `candidate`, which grew in its last round
    /// and has `size` bonds. The pointer is good until the next `add`.
    fn find(self: *SeenSets, allocator: Allocator, walker: *Walker, hash: u64, candidate: SetRef, size: u32) Allocator.Error!?*SetRef {
        const known = self.first.getPtr(hash) orelse return null;
        if (try matches(allocator, walker, known.*, candidate, size)) return known;
        for (self.more.items) |*entry| {
            if (entry.hash == hash and try matches(allocator, walker, entry.set, candidate, size)) return &entry.set;
        }
        return null;
    }

    fn matches(allocator: Allocator, walker: *Walker, known: SetRef, candidate: SetRef, size: u32) Allocator.Error!bool {
        // An earlier set of the same atom is smaller: the atom's set grew.
        if (known.atom == candidate.atom) return false;
        return walker.equal(allocator, known, candidate, size);
    }

    fn add(self: *SeenSets, allocator: Allocator, hash: u64, set: SetRef) Allocator.Error!void {
        const slot = try self.first.getOrPut(allocator, hash);
        if (slot.found_existing) {
            try self.more.append(allocator, .{ .hash = hash, .set = set });
        } else {
            slot.value_ptr.* = set;
        }
    }
};

/// The 64-bit finalizer of SplitMix64 over the bond index.
fn bondHash(bond: mol_mod.BondIdx) u64 {
    var x: u64 = (@as(u64, bond) + 1) *% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

/// The connected components of the molecule, and which of them have been
/// reported as a whole.
const Components = struct {
    /// The component of each atom.
    of: []u32,
    /// The number of bonds of each component.
    bonds: []u32,
    /// The round in which a set first covered each component, zero before
    /// that, and the atom that reports it.
    whole: []SetRef,

    fn init(allocator: Allocator, mol: *const Mol) Allocator.Error!Components {
        const none = std.math.maxInt(u32);
        const of = try allocator.alloc(u32, mol.numAtoms());
        errdefer allocator.free(of);
        @memset(of, none);
        var bonds: std.ArrayList(u32) = .empty;
        defer bonds.deinit(allocator);
        var stack: std.ArrayList(AtomIdx) = .empty;
        defer stack.deinit(allocator);

        for (0..of.len) |start| {
            if (of[start] != none) continue;
            const id: u32 = @intCast(bonds.items.len);
            of[start] = id;
            try stack.append(allocator, @intCast(start));
            var bond_ends: u32 = 0;
            while (stack.pop()) |atom| {
                bond_ends += mol.degree(atom);
                for (mol.bondsOf(atom)) |bi| {
                    const nbr = mol.neighbor(atom, bi);
                    if (of[nbr] != none) continue;
                    of[nbr] = id;
                    try stack.append(allocator, nbr);
                }
            }
            try bonds.append(allocator, bond_ends / 2);
        }
        const whole = try allocator.alloc(SetRef, bonds.items.len);
        errdefer allocator.free(whole);
        @memset(whole, .{ .atom = 0, .depth = 0 });
        return .{ .of = of, .bonds = try bonds.toOwnedSlice(allocator), .whole = whole };
    }

    fn deinit(self: *Components, allocator: Allocator) void {
        allocator.free(self.of);
        allocator.free(self.bonds);
        allocator.free(self.whole);
    }
};

fn sparseRounds(
    allocator: Allocator,
    mol: *const Mol,
    radius: u32,
    codes: *Codes,
    sink: Sink,
    hash_mask: u64,
) Allocator.Error!void {
    const n_atoms = mol.numAtoms();

    var components = try Components.init(allocator, mol);
    defer components.deinit(allocator);

    // Hash and size of each atom's set.
    const hashes = try allocator.alloc(u64, n_atoms);
    defer allocator.free(hashes);
    @memset(hashes, 0);
    const sizes = try allocator.alloc(u32, n_atoms);
    defer allocator.free(sizes);
    @memset(sizes, 0);

    // The new bonds of this round and of the two before, in turns.
    var rounds: [3]NewBonds = undefined;
    var n_rounds: usize = 0;
    defer for (rounds[0..n_rounds]) |*r| r.deinit(allocator);
    while (n_rounds < rounds.len) : (n_rounds += 1) rounds[n_rounds] = try NewBonds.init(allocator, mol);

    var walker = try Walker.init(allocator, mol);
    defer walker.deinit(allocator);
    const died = walker.died;
    var seen: SeenSets = .{};
    defer seen.deinit(allocator);
    // The atoms that were alive at the start of the round.
    var candidates: std.ArrayList(AtomIdx) = .empty;
    defer candidates.deinit(allocator);
    try candidates.ensureTotalCapacity(allocator, n_atoms);

    for (0..radius) |layer| {
        const depth: u32 = @intCast(layer + 1);
        const new = &rounds[layer % 3];
        const last = &rounds[(layer + 2) % 3];
        const before_last = &rounds[(layer + 1) % 3];

        candidates.clearRetainingCapacity();
        new.clear();
        for (0..n_atoms) |i| {
            new.lists[i] = &.{};
            if (died[i] != alive) continue;
            const atom: AtomIdx = @intCast(i);
            if (mol.degree(atom) == 0) {
                // No neighbour ever asks for this set.
                died[i] = 0;
                continue;
            }
            var hash = hashes[i];
            var list = new.begin();
            if (layer == 0) {
                for (mol.bondsOf(atom)) |bi| {
                    try new.append(allocator, &list, bi);
                    hash +%= bondHash(bi) & hash_mask;
                }
            } else {
                const mine = walker.newStamp();
                for (last.lists[i]) |b| walker.bond_stamp[b] = mine;
                for (before_last.lists[i]) |b| walker.bond_stamp[b] = mine;
                for (mol.bondsOf(atom)) |bi| {
                    for (last.lists[mol.neighbor(atom, bi)]) |b| {
                        if (walker.bond_stamp[b] == mine) continue;
                        walker.bond_stamp[b] = mine;
                        try new.append(allocator, &list, b);
                        hash +%= bondHash(b) & hash_mask;
                    }
                }
            }
            new.lists[i] = new.end(list);
            hashes[i] = hash;
            sizes[i] += @intCast(list.len);
            _ = try codes.grow(allocator, mol, atom, layer);
            candidates.appendAssumeCapacity(atom);
        }
        // Every atom is dead: the remaining rounds would add nothing.
        if (candidates.items.len == 0) break;

        // The stamps taken above have overwritten the marks of the walker.
        walker.marked = null;
        for (candidates.items) |atom| {
            const set: SetRef = .{ .atom = atom, .depth = depth };
            const component = components.of[atom];
            var claim: *SetRef = undefined;
            if (sizes[atom] == components.bonds[component]) {
                claim = &components.whole[component];
                if (claim.depth == 0) {
                    claim.* = set;
                    continue;
                }
            } else if (new.lists[atom].len == 0) {
                // The set of the round before, which is in `seen`.
                died[atom] = depth;
                continue;
            } else {
                claim = try seen.find(allocator, &walker, hashes[atom], set, sizes[atom]) orelse {
                    try seen.add(allocator, hashes[atom], set);
                    continue;
                };
            }
            if (claim.depth != depth or codes.next[claim.atom] <= codes.next[atom]) {
                // Seen in an earlier round, or in this one by an atom
                // with a smaller index and a code that is not larger.
                died[atom] = depth;
            } else {
                died[claim.atom] = depth;
                walker.rename(claim.*, set);
                claim.* = set;
            }
        }

        var n_alive: usize = 0;
        for (candidates.items) |atom| n_alive += @intFromBool(died[atom] == alive);
        try sink.ensureUnusedCapacity(allocator, n_alive);
        for (candidates.items) |atom| {
            if (died[atom] != alive) continue;
            sink.addAssumeCapacity(.{ .code = codes.next[atom], .atom = atom, .radius = depth });
        }

        codes.advance();
    }
}

// ---------------------------------------------------------------------------
// Count fingerprints.

/// Sparse count fingerprint: feature codes in increasing order with the
/// number of times each occurs. `Code` is the width of the codes: 32 bits
/// for Morgan and RDKit fingerprints, 64 for atom pairs and torsions.
pub fn Counts(comptime Code: type) type {
    return struct {
        allocator: Allocator,
        items: []Item,

        const Self = @This();

        pub const Item = struct {
            code: Code,
            count: u32,
        };

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.items);
            self.* = undefined;
        }

        /// Counts the codes, which are sorted in place.
        pub fn fromCodes(allocator: Allocator, codes: []Code) Allocator.Error!Self {
            std.mem.sortUnstable(Code, codes, {}, std.sort.asc(Code));
            var items: std.ArrayList(Item) = .empty;
            errdefer items.deinit(allocator);
            for (codes) |code| {
                if (items.items.len > 0 and items.items[items.items.len - 1].code == code) {
                    items.items[items.items.len - 1].count += 1;
                } else {
                    try items.append(allocator, .{ .code = code, .count = 1 });
                }
            }
            return .{ .allocator = allocator, .items = try items.toOwnedSlice(allocator) };
        }

        /// Sum of all counts.
        pub fn total(self: Self) u64 {
            var sum: u64 = 0;
            for (self.items) |item| sum += item.count;
            return sum;
        }

        /// Sum over all codes of the smaller of the two counts.
        pub fn common(a: Self, b: Self) u64 {
            var sum: u64 = 0;
            var i: usize = 0;
            var j: usize = 0;
            while (i < a.items.len and j < b.items.len) {
                const x = a.items[i];
                const y = b.items[j];
                if (x.code < y.code) {
                    i += 1;
                } else if (x.code > y.code) {
                    j += 1;
                } else {
                    sum += @min(x.count, y.count);
                    i += 1;
                    j += 1;
                }
            }
            return sum;
        }

        pub fn tanimoto(a: Self, b: Self) f64 {
            return tanimotoFrom(a.total(), b.total(), a.common(b));
        }

        pub fn dice(a: Self, b: Self) f64 {
            return diceFrom(a.total(), b.total(), a.common(b));
        }

        /// Tversky similarity of the counts (RDKit `TverskySimilarity` of
        /// two `SparseIntVect`s): c / (alpha a + beta b + (1 - alpha - beta)
        /// c), with a and b the sums of the counts and c the sum of the
        /// smaller count of each code. 0 when the denominator is (nearly)
        /// zero, unlike the bit version.
        pub fn tversky(a: Self, b: Self, alpha: f64, beta: f64) f64 {
            const x: f64 = @floatFromInt(a.common(b));
            const denominator = alpha * @as(f64, @floatFromInt(a.total())) + beta * @as(f64, @floatFromInt(b.total())) + (1 - alpha - beta) * x;
            return if (@abs(denominator) < 1e-6) 0 else x / denominator;
        }
    };
}

/// Count fingerprint with 32-bit codes.
pub const CountFingerprint = Counts(u32);
/// Count fingerprint with 64-bit codes.
pub const CountFingerprint64 = Counts(u64);

/// Morgan count fingerprint without folding (RDKit
/// `GetSparseCountFingerprint`).
pub fn morganCounts(allocator: Allocator, mol: *Mol, options: MorganOptions) Allocator.Error!CountFingerprint {
    var codes: std.ArrayList(u32) = .empty;
    defer codes.deinit(allocator);
    try findEnvironments(allocator, mol, options, .{}, .{ .codes = &codes });
    return CountFingerprint.fromCodes(allocator, codes.items);
}

// ---------------------------------------------------------------------------
// Bit fingerprints.

// Both measures are 0 for two empty fingerprints, as in RDKit.

fn tanimotoFrom(a: u64, b: u64, both: u64) f64 {
    const either = a + b - both;
    if (either == 0) return 0;
    return @as(f64, @floatFromInt(both)) / @as(f64, @floatFromInt(either));
}

fn diceFrom(a: u64, b: u64, both: u64) f64 {
    if (a + b == 0) return 0;
    return 2.0 * @as(f64, @floatFromInt(both)) / @as(f64, @floatFromInt(a + b));
}

/// Number of 64-bit words needed for `n_bits`.
pub fn wordCount(n_bits: usize) usize {
    return (n_bits + 63) / 64;
}

pub fn popCount(words: []const u64) u64 {
    var n: u64 = 0;
    for (words) |w| n += @popCount(w);
    return n;
}

/// Number of bits set in both vectors, which must have the same length.
pub fn commonBits(a: []const u64, b: []const u64) u64 {
    std.debug.assert(a.len == b.len);
    var n: u64 = 0;
    for (a, b) |x, y| n += @popCount(x & y);
    return n;
}

pub fn tanimoto(a: []const u64, b: []const u64) f64 {
    return tanimotoFrom(popCount(a), popCount(b), commonBits(a, b));
}

pub fn dice(a: []const u64, b: []const u64) f64 {
    return diceFrom(popCount(a), popCount(b), commonBits(a, b));
}

// The measures below follow RDKit's `DataStructs` (`BitOps.cpp`), including
// what they return for empty vectors.

/// Tversky similarity: c / (alpha a + beta b + (1 - alpha - beta) c), with
/// a and b the bits set in each vector and c those set in both. alpha =
/// beta = 1 is Tanimoto, alpha = beta = 0.5 is Dice; alpha = 1, beta = 0
/// measures how much of `a` is found in `b`. 0 when either vector is empty.
pub fn tversky(a: []const u64, b: []const u64, alpha: f64, beta: f64) f64 {
    const y: f64 = @floatFromInt(popCount(a));
    const z: f64 = @floatFromInt(popCount(b));
    if (y == 0 or z == 0) return 0;
    const x: f64 = @floatFromInt(commonBits(a, b));
    const denominator = alpha * y + beta * z + (1 - alpha - beta) * x;
    return if (denominator == 0) 1 else x / denominator;
}

/// Cosine similarity: c / sqrt(a b).
pub fn cosine(a: []const u64, b: []const u64) f64 {
    const y: f64 = @floatFromInt(popCount(a));
    const z: f64 = @floatFromInt(popCount(b));
    if (y * z == 0) return 0;
    return @as(f64, @floatFromInt(commonBits(a, b))) / @sqrt(y * z);
}

/// Sokal similarity: c / (2a + 2b - 3c).
pub fn sokal(a: []const u64, b: []const u64) f64 {
    const y: f64 = @floatFromInt(popCount(a));
    const z: f64 = @floatFromInt(popCount(b));
    if (y == 0 or z == 0) return 0;
    const x: f64 = @floatFromInt(commonBits(a, b));
    return x / (2 * y + 2 * z - 3 * x);
}

/// Kulczynski similarity: c (a + b) / (2ab).
pub fn kulczynski(a: []const u64, b: []const u64) f64 {
    const y: f64 = @floatFromInt(popCount(a));
    const z: f64 = @floatFromInt(popCount(b));
    if (y * z == 0) return 0;
    const x: f64 = @floatFromInt(commonBits(a, b));
    return x * (y + z) / (2 * y * z);
}

/// McConnaughey similarity: (c (a + b) - ab) / (ab), between -1 and 1.
pub fn mcConnaughey(a: []const u64, b: []const u64) f64 {
    const y: f64 = @floatFromInt(popCount(a));
    const z: f64 = @floatFromInt(popCount(b));
    if (y * z == 0) return 0;
    const x: f64 = @floatFromInt(commonBits(a, b));
    return (x * (y + z) - y * z) / (y * z);
}

/// Braun-Blanquet similarity: c / max(a, b).
pub fn braunBlanquet(a: []const u64, b: []const u64) f64 {
    const most = @max(popCount(a), popCount(b));
    if (most == 0) return 0;
    return @as(f64, @floatFromInt(commonBits(a, b))) / @as(f64, @floatFromInt(most));
}

/// Russel similarity: c / n, with n the length of the vectors in bits.
pub fn russel(a: []const u64, b: []const u64, n_bits: usize) f64 {
    std.debug.assert(a.len == wordCount(n_bits));
    return @as(f64, @floatFromInt(commonBits(a, b))) / @as(f64, @floatFromInt(n_bits));
}

/// The bit-vector similarity measures by name, for callers that let the
/// user choose (Tversky needs its weights and is not among them).
pub const Metric = enum {
    tanimoto,
    dice,
    cosine,
    sokal,
    russel,
    kulczynski,
    mcconnaughey,
    @"braun-blanquet",

    /// The similarity of two vectors of `n_bits` bits.
    pub fn of(self: Metric, a: []const u64, b: []const u64, n_bits: usize) f64 {
        return switch (self) {
            .tanimoto => tanimoto(a, b),
            .dice => dice(a, b),
            .cosine => cosine(a, b),
            .sokal => sokal(a, b),
            .russel => russel(a, b, n_bits),
            .kulczynski => kulczynski(a, b),
            .mcconnaughey => mcConnaughey(a, b),
            .@"braun-blanquet" => braunBlanquet(a, b),
        };
    }
};

/// RDKit's count bounds for count simulation (`countBounds` default).
pub const default_count_bounds = [_]u32{ 1, 2, 4, 8 };

/// The size error of the folded fingerprints: `n_bits` is 0, or count
/// simulation is on and `n_bits` is not larger than the number of count
/// bounds (RDKit raises "Count bounds size is >= fingerprint size"; with
/// the default bounds the smallest size is 5).
pub const SizeError = error{InvalidFingerprintSize};

/// `SizeError` and running out of memory: what the folded fingerprints
/// that take their size from the caller return.
pub const FoldError = Allocator.Error || SizeError;

/// Whether a fingerprint of `n_bits` bits can be folded with
/// `count_bounds` (null: no count simulation).
pub fn validFoldSize(n_bits: usize, count_bounds: ?[]const u32) bool {
    if (n_bits == 0) return false;
    const bounds = count_bounds orelse return true;
    return bounds.len > 0 and bounds.len < n_bits;
}

/// Folds hashed feature codes into `n_bits` bits, as RDKit's fingerprint
/// generators do in `GetFingerprint`. Without `count_bounds` each code sets
/// bit `code % n_bits`. With them (count simulation) the codes are folded
/// into `n_bits / count_bounds.len` slots, and a slot that holds `n` codes
/// sets bit `slot * count_bounds.len + i` for every `i` with
/// `n >= count_bounds[i]`. The codes are reordered; `words` must hold
/// `wordCount(n_bits)` words and is overwritten. `error.InvalidFingerprintSize`
/// unless `validFoldSize(n_bits, count_bounds)`.
pub fn foldCodes(codes: []u32, n_bits: usize, count_bounds: ?[]const u32, words: []u64) SizeError!void {
    if (!validFoldSize(n_bits, count_bounds)) return error.InvalidFingerprintSize;
    std.debug.assert(words.len == wordCount(n_bits));
    @memset(words, 0);
    const bounds = count_bounds orelse {
        for (codes) |code| {
            const bit = code % n_bits;
            words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
        }
        return;
    };
    const slots = n_bits / bounds.len;
    for (codes) |*code| code.* = @intCast(code.* % slots);
    std.mem.sortUnstable(u32, codes, {}, std.sort.asc(u32));
    var i: usize = 0;
    while (i < codes.len) {
        var j = i + 1;
        while (j < codes.len and codes[j] == codes[i]) j += 1;
        for (bounds, 0..) |bound, k| {
            if (j - i < bound) continue;
            const bit = codes[i] * bounds.len + k;
            words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
        }
        i = j;
    }
}

/// Hashed codes counted per bit, as RDKit's `GetCountFingerprint`: the
/// code of each item is the bit, `code % n_bits`. The codes are reordered.
pub fn foldCounts(allocator: Allocator, codes: []u32, n_bits: usize) Allocator.Error!CountFingerprint {
    for (codes) |*code| code.* = @intCast(code.* % n_bits);
    return CountFingerprint.fromCodes(allocator, codes);
}

/// Bit vector of a size fixed at compile time. Plain data without pointers:
/// it can be copied, hashed, compared and stored as is.
///
/// Bit `i` is bit `i % 64` of word `i / 64`. Bits past `n_bits` in the last
/// word are always zero.
pub fn BitVector(comptime n_bits: usize) type {
    return struct {
        words: [word_count]u64 = @splat(0),

        const Self = @This();
        pub const bit_count = n_bits;
        pub const word_count = wordCount(n_bits);

        pub fn set(self: *Self, bit: usize) void {
            std.debug.assert(bit < n_bits);
            self.words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
        }

        pub fn isSet(self: *const Self, bit: usize) bool {
            std.debug.assert(bit < n_bits);
            return (self.words[bit / 64] >> @intCast(bit % 64)) & 1 == 1;
        }

        pub fn popCount(self: *const Self) u64 {
            return fingerprint.popCount(&self.words);
        }

        pub fn tanimoto(self: *const Self, other: *const Self) f64 {
            return fingerprint.tanimoto(&self.words, &other.words);
        }

        pub fn dice(self: *const Self, other: *const Self) f64 {
            return fingerprint.dice(&self.words, &other.words);
        }

        pub fn tversky(self: *const Self, other: *const Self, alpha: f64, beta: f64) f64 {
            return fingerprint.tversky(&self.words, &other.words, alpha, beta);
        }
    };
}

const fingerprint = @This();

/// Folds a Morgan fingerprint into `n_bits` bits (RDKit `GetFingerprint`
/// with `fpSize = n_bits`): each feature sets bit `code % n_bits`.
/// `words` must hold `wordCount(n_bits)` words and is overwritten.
pub fn morganBits(allocator: Allocator, mol: *Mol, options: MorganOptions, n_bits: usize, words: []u64) Allocator.Error!void {
    std.debug.assert(n_bits > 0 and words.len == wordCount(n_bits));
    @memset(words, 0);
    try findEnvironments(allocator, mol, options, .{}, .{ .bits = .{ .words = words, .n_bits = n_bits } });
}

/// Folded Morgan fingerprint of a size fixed at compile time.
pub fn morganBitVector(comptime n_bits: usize, allocator: Allocator, mol: *Mol, options: MorganOptions) Allocator.Error!BitVector(n_bits) {
    var out: BitVector(n_bits) = .{};
    try morganBits(allocator, mol, options, n_bits, &out.words);
    return out;
}

/// Writes a bit vector as lower-case hexadecimal, two digits per byte, with
/// bit 0 the lowest bit of the first byte. This is the byte order of the
/// FPS format (and of RDKit's `BitVectToFPSText`).
pub fn writeHex(writer: *std.Io.Writer, words: []const u64, n_bits: usize) std.Io.Writer.Error!void {
    std.debug.assert(words.len == wordCount(n_bits));
    const digits = "0123456789abcdef";
    for (0..(n_bits + 7) / 8) |i| {
        const byte: u8 = @truncate(words[i / 8] >> @intCast(8 * (i % 8)));
        try writer.writeByte(digits[byte >> 4]);
        try writer.writeByte(digits[byte & 0xf]);
    }
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test {
    // Pull in the tests of the files that are only reachable from here.
    _ = pattern;
    _ = rdkit;
    _ = maccs;
    _ = legacy_cip;
    _ = feature;
    _ = atom_pair;
    _ = torsion;
    _ = layered;
    _ = erg;
    _ = pharm2d;
    _ = mhfp;
    _ = mqn;
    _ = map4;
    _ = e3fp;
    _ = electroshape;
    _ = output;
    _ = morgan_generator;
    _ = @import("fingerprint_mhfp_smiles.zig");
}

fn expectCounts(smiles: []const u8, radius: u32, expected: []const CountFingerprint.Item) !void {
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var fp = try morganCounts(testing.allocator, &m, .{ .radius = radius });
    defer fp.deinit();
    testing.expectEqualSlices(CountFingerprint.Item, expected, fp.items) catch |err| {
        std.debug.print("smiles: {s}\n", .{smiles});
        return err;
    };
}

// Reference values computed with RDKit 2026.09.2:
// rdFingerprintGenerator.GetMorganGenerator(radius, fpSize).

test "count fingerprints agree with RDKit" {
    try expectCounts("CCO", 2, &.{
        .{ .code = 864662311, .count = 1 },  .{ .code = 1535166686, .count = 1 },
        .{ .code = 2245384272, .count = 1 }, .{ .code = 2246728737, .count = 1 },
        .{ .code = 3542456614, .count = 1 }, .{ .code = 4018048386, .count = 1 },
    });
    // All six atoms are equivalent, and at radius 2 every environment
    // already covers the whole ring, so only one of them is reported.
    try expectCounts("c1ccccc1", 2, &.{
        .{ .code = 98513984, .count = 6 },
        .{ .code = 2763854213, .count = 6 },
        .{ .code = 3218693969, .count = 6 },
    });
    try expectCounts("CC(=O)O", 0, &.{
        .{ .code = 864662311, .count = 1 },  .{ .code = 864942730, .count = 1 },
        .{ .code = 2246699815, .count = 1 }, .{ .code = 2246728737, .count = 1 },
    });
    try expectCounts("C[C@H](N)C(=O)O", 3, &.{
        .{ .code = 847957139, .count = 1 },  .{ .code = 864662311, .count = 1 },
        .{ .code = 864942730, .count = 1 },  .{ .code = 1510328189, .count = 1 },
        .{ .code = 1533864325, .count = 1 }, .{ .code = 2245273601, .count = 1 },
        .{ .code = 2246699815, .count = 1 }, .{ .code = 2246728737, .count = 1 },
        .{ .code = 2599973650, .count = 1 }, .{ .code = 2625182169, .count = 1 },
        .{ .code = 2655406212, .count = 1 }, .{ .code = 3537119515, .count = 1 },
        .{ .code = 3855312692, .count = 1 },
    });
    // Isotope and charge enter the atom invariants.
    try expectCounts("[13CH3][NH3+]", 2, &.{
        .{ .code = 847694221, .count = 1 },
        .{ .code = 2246728737, .count = 1 },
        .{ .code = 2567926842, .count = 1 },
    });
    // Atoms without bonds only have their radius-0 feature.
    try expectCounts("[Na+].[Cl-]", 2, &.{
        .{ .code = 3737048253, .count = 1 },
        .{ .code = 3855292234, .count = 1 },
    });
    // Hydrogens kept as atoms count as neighbours and as hydrogens.
    try expectCounts("[2H]O[2H]", 2, &.{
        .{ .code = 864666390, .count = 1 },  .{ .code = 3071830765, .count = 2 },
        .{ .code = 3852459292, .count = 1 }, .{ .code = 4277593707, .count = 2 },
    });
    try expectCounts("", 2, &.{});
}

test "environments record atom and radius" {
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    const envs = try morganEnvironments(testing.allocator, &m, .{ .radius = 2 });
    defer testing.allocator.free(envs);
    // Three atoms at radius 0 and 1. At radius 2 the two ends cover both
    // bonds, which the middle atom already did at radius 1.
    try testing.expectEqual(@as(usize, 6), envs.len);
    var per_radius: [3]u32 = @splat(0);
    for (envs) |env| per_radius[env.radius] += 1;
    try testing.expectEqualSlices(u32, &.{ 3, 3, 0 }, &per_radius);
}

/// The bit sets, the bond lists, and the bond lists with hashes too weak to
/// tell sets apart must all report the same environments.
fn expectSameEnvironments(allocator: Allocator, m: *Mol, radius: u32) !void {
    const dense = try environmentList(allocator, m, .{ .radius = radius }, .{ .dense_max_bonds = std.math.maxInt(usize) });
    defer allocator.free(dense);
    for ([_]u64{ ~@as(u64, 0), 0xff, 1, 0 }) |hash_mask| {
        // With every set under a few hashes, each candidate is compared
        // bond by bond with all sets seen so far.
        if (hash_mask <= 1 and radius > 3) continue;
        const sparse = try environmentList(allocator, m, .{ .radius = radius }, .{ .dense_max_bonds = 0, .hash_mask = hash_mask });
        defer allocator.free(sparse);
        try testing.expectEqualSlices(Environment, dense, sparse);
    }
}

test "bond lists report the same environments as bit sets" {
    const smiles = [_][]const u8{
        "CCO",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "[Na+].[Cl-].CCO.OCC.c1ccccc1.c1ccccc1",
        // Twin branches reach the same partial set in the same round, and
        // the one that dies holds back the atoms behind it.
        "CCC(CCCCCCCC)CC",
        "CCCC(CCCCCCCCCC)CCC",
        "C1CC1CCCCCCCC",
        "CC(C)(C)CCCCC(C)(C)C",
        "CC(C)CC(CC(C)C)CCCCCCC(CC(C)C)CC(C)C",
        "C1CC2CCC1CC2CCCCCC",
        "C12C3C4C1C5C2C3C45",
        "C1C2CC3CC1CC(C2)C3",
        "c1ccc2cc3ccccc3cc2c1",
        "c1ccc(cc1)-c1ccc(cc1)-c1ccccc1",
        "C1CCC2(CC1)CCC1(CC2)CCCCC1",
        "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)CNC(=O)CNC(=O)[C@@H](N)Cc1ccc(O)cc1)C(O)=O",
        "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O",
        "OCC(CO)(CO)COCC(CO)(CO)COCC(CO)(CO)CO",
        "C(c1ccccc1)(c1ccccc1)(c1ccccc1)CCCCC(c1ccccc1)(c1ccccc1)c1ccccc1",
    };
    for (smiles) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        for ([_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 40 }) |radius| {
            expectSameEnvironments(testing.allocator, &m, radius) catch |err| {
                std.debug.print("smiles: {s}, radius {d}\n", .{ smi, radius });
                return err;
            };
        }
    }
}

test "bond lists report the same environments as bit sets on random graphs" {
    var prng: std.Random.DefaultPrng = .init(20261123);
    const random = prng.random();
    // The test above looks for leaks; this one has too many runs for the
    // bookkeeping of the testing allocator.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for (0..300) |round| {
        _ = arena.reset(.retain_capacity);
        var m = Mol.init(testing.allocator);
        defer m.deinit();
        // Trees of few kinds of atoms have many equivalent branches; a few
        // extra bonds close rings, and some atoms start a new fragment.
        const n_atoms = random.intRangeAtMost(u32, 2, 48);
        for (0..n_atoms) |i| {
            const atom = try m.addAtom(.{ .atomic_num = if (random.uintLessThan(u8, 8) == 0) 7 else 6 });
            if (i == 0 or random.uintLessThan(u8, 24) == 0) continue;
            const window = @min(atom, random.intRangeAtMost(u32, 1, 6));
            _ = try m.addBond(atom - 1 - random.uintLessThan(u32, window), atom, .single);
        }
        for (0..random.uintLessThan(u8, 4)) |_| {
            const a = random.uintLessThan(u32, n_atoms);
            const b = random.uintLessThan(u32, n_atoms);
            if (a == b) continue;
            const bonded = for (m.bondsOf(a)) |bi| {
                if (m.neighbor(a, bi) == b) break true;
            } else false;
            if (!bonded) _ = try m.addBond(a, b, .single);
        }
        for ([_]u32{ 1, 2, 3, 4, 6, 9, 50 }) |radius| {
            expectSameEnvironments(arena.allocator(), &m, radius) catch |err| {
                std.debug.print("random graph {d}, radius {d}\n", .{ round, radius });
                return err;
            };
        }
    }
}

fn environmentsOrOutOfMemory(allocator: Allocator, m: *Mol, tuning: Tuning) !void {
    const envs = try environmentList(allocator, m, .{ .radius = 6 }, tuning);
    allocator.free(envs);
}

test "running out of memory leaves nothing behind" {
    var m = try parseSmiles(testing.allocator, "CC(C)CC(CC(C)C)CCCCCCC(CC(C)C)CC(C)C", .{});
    defer m.deinit();
    // Cached in the molecule, by its own allocator.
    _ = try m.ringInfo();
    for ([_]Tuning{ .{}, .{ .dense_max_bonds = 0 }, .{ .dense_max_bonds = 0, .hash_mask = 1 } }) |tuning| {
        try testing.checkAllAllocationFailures(testing.allocator, environmentsOrOutOfMemory, .{ &m, tuning });
    }
}

/// Passes requests on and records the largest number of bytes in use.
const PeakAllocator = struct {
    child: Allocator,
    in_use: usize = 0,
    peak: usize = 0,

    const Alignment = std.mem.Alignment;

    fn allocator(self: *PeakAllocator) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn grew(self: *PeakAllocator, old_len: usize, new_len: usize) void {
        self.in_use = self.in_use - old_len + new_len;
        self.peak = @max(self.peak, self.in_use);
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.grew(0, len);
        return ptr;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.grew(memory.len, new_len);
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.grew(memory.len, new_len);
        return ptr;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
        self.grew(memory.len, 0);
    }
};

/// A chain of carbons that each carry a nitrogen and a side atom.
fn buildPolymer(m: *Mol, n_units: usize) !void {
    for (0..n_units) |unit| {
        const c = try m.addAtom(.{ .atomic_num = 6 });
        const n = try m.addAtom(.{ .atomic_num = 7 });
        const side = try m.addAtom(.{ .atomic_num = if (unit % 7 == 0) 8 else 6 });
        if (unit > 0) _ = try m.addBond(c - 3, c, .single);
        _ = try m.addBond(c, n, .single);
        _ = try m.addBond(c, side, .single);
    }
    // The molecule's own allocator pays for the rings.
    _ = try m.ringInfo();
}

test "memory for a large molecule follows the environments, not the molecule" {
    var small = Mol.init(testing.allocator);
    defer small.deinit();
    try buildPolymer(&small, 40);
    for ([_]u32{ 2, 32, 200 }) |radius| try expectSameEnvironments(testing.allocator, &small, radius);

    // 24,000 atoms and 23,999 bonds: one bit per bond for every atom is
    // 72 MB for each copy of the sets, and with a copy per round 2.4 GB at
    // radius 32.
    const n_units = 8_000;
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    try buildPolymer(&m, n_units);

    for ([_]u32{ 2, 32 }) |radius| {
        var counting: PeakAllocator = .{ .child = testing.allocator };
        const envs = try morganEnvironments(counting.allocator(), &m, .{ .radius = radius });
        defer counting.allocator().free(envs);

        // The carbons of the chain report an environment in every round
        // until they reach an end, the other atoms in the first only.
        try testing.expect(envs.len > 6 * n_units + (radius - 1) * (n_units - radius));
        try testing.expect(envs.len < 6 * n_units + radius * n_units);
        // A few words per atom and bond; and for each environment the
        // environment itself, a reference to its bond set, and what the
        // lists of both leave unused while they grow.
        try testing.expect(counting.peak < 200 * m.numAtoms() + 100 * envs.len);
        try testing.expect(counting.peak < (@as(usize, 32) << 20));
    }
}

fn expectOnBits(comptime n_bits: usize, smiles: []const u8, expected: []const u16) !void {
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const fp = try morganBitVector(n_bits, testing.allocator, &m, .{});
    var n: usize = 0;
    for (0..n_bits) |bit| {
        if (!fp.isSet(bit)) continue;
        try testing.expect(n < expected.len);
        try testing.expectEqual(@as(usize, expected[n]), bit);
        n += 1;
    }
    try testing.expectEqual(expected.len, n);
    try testing.expectEqual(@as(u64, expected.len), fp.popCount());
}

test "bit fingerprints agree with RDKit" {
    try expectOnBits(64, "CCO", &.{ 2, 16, 30, 33, 38, 39 });
    try expectOnBits(64, "c1ccccc1", &.{ 0, 5, 17 });
    try expectOnBits(2048, "CC(=O)Oc1ccccc1C(=O)O", &.{
        389,  456,  650,  695,  807,  909,  1017, 1035, 1047, 1057, 1088, 1199,
        1380, 1410, 1447, 1468, 1616, 1729, 1750, 1775, 1873, 1917, 1970, 1991,
    });
    // A size that is not a multiple of 64.
    try expectOnBits(1000, "CCO", &.{ 272, 311, 386, 614, 686, 737 });
}

test "fingerprint does not depend on atom order" {
    const spellings = [_][]const u8{ "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O", "c1ccc(OC(=O)C)c(c1)C(O)=O" };
    var first = try parseSmiles(testing.allocator, spellings[0], .{});
    defer first.deinit();
    var reference = try morganCounts(testing.allocator, &first, .{ .radius = 3 });
    defer reference.deinit();
    for (spellings[1..]) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        var fp = try morganCounts(testing.allocator, &m, .{ .radius = 3 });
        defer fp.deinit();
        try testing.expectEqualSlices(CountFingerprint.Item, reference.items, fp.items);
    }
}

test "similarity" {
    var aspirin = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer aspirin.deinit();
    var salicylic = try parseSmiles(testing.allocator, "OC(=O)c1ccccc1O", .{});
    defer salicylic.deinit();

    const a = try morganBitVector(2048, testing.allocator, &aspirin, .{});
    const b = try morganBitVector(2048, testing.allocator, &salicylic, .{});
    try testing.expectEqual(@as(u64, 24), a.popCount());
    try testing.expectEqual(@as(u64, 18), b.popCount());
    try testing.expectApproxEqAbs(0.4482758620689655, a.tanimoto(&b), 1e-12);
    try testing.expectApproxEqAbs(0.6190476190476191, a.dice(&b), 1e-12);
    try testing.expectEqual(@as(f64, 1.0), a.tanimoto(&a));

    var ca = try morganCounts(testing.allocator, &aspirin, .{});
    defer ca.deinit();
    var cb = try morganCounts(testing.allocator, &salicylic, .{});
    defer cb.deinit();
    try testing.expectApproxEqAbs(0.5121951219512195, ca.tanimoto(cb), 1e-12);
    try testing.expectApproxEqAbs(0.6774193548387096, ca.dice(cb), 1e-12);
    try testing.expectEqual(@as(f64, 1.0), cb.dice(cb));
}

fn expectMorganCounts(smiles: []const u8, options: MorganOptions, expected: []const CountFingerprint.Item) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var fp = try morganCounts(testing.allocator, &m, options);
    defer fp.deinit();
    try testing.expectEqualSlices(CountFingerprint.Item, expected, fp.items);
}

// GetMorganGenerator(radius=2,
//     atomInvariantsGenerator=GetMorganFeatureAtomInvGen()) of RDKit 2026.09.2.
test "feature Morgan fingerprints agree with RDKit" {
    try expectMorganCounts("CC(=O)O", .{ .features = true }, &.{
        .{ .code = 0, .count = 1 },          .{ .code = 1, .count = 1 },
        .{ .code = 2, .count = 1 },          .{ .code = 32, .count = 1 },
        .{ .code = 605976925, .count = 1 },  .{ .code = 3205495832, .count = 1 },
        .{ .code = 3205495901, .count = 1 }, .{ .code = 3205496734, .count = 1 },
    });
    var patterns = try feature.Patterns.init(testing.allocator);
    defer patterns.deinit();
    try expectMorganCounts("c1ccncc1", .{ .features = true, .feature_patterns = &patterns }, &.{
        .{ .code = 4, .count = 5 },          .{ .code = 6, .count = 1 },
        .{ .code = 1124613164, .count = 1 }, .{ .code = 1230563926, .count = 1 },
        .{ .code = 1230564256, .count = 2 }, .{ .code = 1251070542, .count = 2 },
        .{ .code = 3764335747, .count = 1 }, .{ .code = 3764344801, .count = 3 },
        .{ .code = 3764344823, .count = 2 },
    });
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    const fp = try morganBitVector(2048, testing.allocator, &m, .{ .features = true, .feature_patterns = &patterns });
    const expected = [_]u16{ 0, 1, 2, 4, 32, 33, 321, 535, 598, 626, 809, 1001, 1048, 1083, 1085, 1405, 1502, 1950, 1979, 1990, 2017, 2040 };
    var n: usize = 0;
    for (0..2048) |bit| {
        if (!fp.isSet(bit)) continue;
        try testing.expectEqual(@as(usize, expected[n]), bit);
        n += 1;
    }
    try testing.expectEqual(expected.len, n);
}

// GetMorganGenerator(radius=2, includeChirality=True) of RDKit 2026.09.2.
test "Morgan fingerprints with chirality agree with RDKit" {
    const chiral: MorganOptions = .{ .include_chirality = true };
    // The two enantiomers of alanine differ in the environments of the
    // stereocentre only (R hashes 3, S 2).
    try expectMorganCounts("C[C@H](N)C(=O)O", chiral, &.{
        .{ .code = 101282979, .count = 1 },  .{ .code = 847957139, .count = 1 },
        .{ .code = 864662311, .count = 1 },  .{ .code = 864942730, .count = 1 },
        .{ .code = 1510328189, .count = 1 }, .{ .code = 1533864325, .count = 1 },
        .{ .code = 2245273601, .count = 1 }, .{ .code = 2246699815, .count = 1 },
        .{ .code = 2246728737, .count = 1 }, .{ .code = 2599973650, .count = 1 },
        .{ .code = 3374146648, .count = 1 }, .{ .code = 3537119515, .count = 1 },
        .{ .code = 3855312692, .count = 1 },
    });
    try expectMorganCounts("C[C@@H](N)C(=O)O", chiral, &.{
        .{ .code = 803825710, .count = 1 },  .{ .code = 847957139, .count = 1 },
        .{ .code = 864662311, .count = 1 },  .{ .code = 864942730, .count = 1 },
        .{ .code = 1510328189, .count = 1 }, .{ .code = 1533864325, .count = 1 },
        .{ .code = 2245273601, .count = 1 }, .{ .code = 2246699815, .count = 1 },
        .{ .code = 2246728737, .count = 1 }, .{ .code = 2599973650, .count = 1 },
        .{ .code = 3374146649, .count = 1 }, .{ .code = 3537119515, .count = 1 },
        .{ .code = 3855312692, .count = 1 },
    });
    // Ring stereo: marked centres without a legacy label hash 1.
    try expectMorganCounts("C[C@H]1CC[C@@H](C)CC1", chiral, &.{
        .{ .code = 1228815484, .count = 2 }, .{ .code = 1449965338, .count = 4 },
        .{ .code = 1858577693, .count = 2 }, .{ .code = 2117068077, .count = 4 },
        .{ .code = 2246728737, .count = 2 }, .{ .code = 2968968094, .count = 4 },
        .{ .code = 2976033787, .count = 2 }, .{ .code = 3741881293, .count = 2 },
    });
    // E and Z double bonds hash as bond types of their own.
    try expectMorganCounts("F/C=C/CC", chiral, &.{
        .{ .code = 475375217, .count = 1 },  .{ .code = 530220010, .count = 1 },
        .{ .code = 882399112, .count = 1 },  .{ .code = 1628885716, .count = 1 },
        .{ .code = 2065620398, .count = 1 }, .{ .code = 2245384272, .count = 1 },
        .{ .code = 2246703798, .count = 2 }, .{ .code = 2246728737, .count = 1 },
        .{ .code = 3193785013, .count = 1 }, .{ .code = 3406381569, .count = 1 },
        .{ .code = 3542456614, .count = 1 }, .{ .code = 4142742287, .count = 1 },
    });
    try expectMorganCounts("F/C=C\\CC", chiral, &.{
        .{ .code = 475375217, .count = 1 },  .{ .code = 530219946, .count = 1 },
        .{ .code = 882399112, .count = 1 },  .{ .code = 1628885524, .count = 1 },
        .{ .code = 2065620398, .count = 1 }, .{ .code = 2245384272, .count = 1 },
        .{ .code = 2246703798, .count = 2 }, .{ .code = 2246728737, .count = 1 },
        .{ .code = 3192046045, .count = 1 }, .{ .code = 3406336817, .count = 1 },
        .{ .code = 3542456614, .count = 1 }, .{ .code = 4139864763, .count = 1 },
    });
}

// DataStructs of RDKit 2026.09.2 on the Morgan bits of aspirin and
// salicylic acid.
test "other similarity measures agree with RDKit" {
    var aspirin = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer aspirin.deinit();
    var salicylic = try parseSmiles(testing.allocator, "OC(=O)c1ccccc1O", .{});
    defer salicylic.deinit();
    const a = try morganBitVector(2048, testing.allocator, &aspirin, .{});
    const b = try morganBitVector(2048, testing.allocator, &salicylic, .{});
    try testing.expectApproxEqAbs(0.5416666666666666, a.tversky(&b, 1, 0), 1e-12);
    try testing.expectApproxEqAbs(0.6565656565656566, a.tversky(&b, 0.3, 0.7), 1e-12);
    try testing.expectApproxEqAbs(a.tanimoto(&b), a.tversky(&b, 1, 1), 1e-12);
    try testing.expectApproxEqAbs(a.dice(&b), a.tversky(&b, 0.5, 0.5), 1e-12);
    try testing.expectApproxEqAbs(0.6254627916220946, cosine(&a.words, &b.words), 1e-12);
    try testing.expectApproxEqAbs(0.28888888888888886, sokal(&a.words, &b.words), 1e-12);
    try testing.expectApproxEqAbs(0.6319444444444444, kulczynski(&a.words, &b.words), 1e-12);
    try testing.expectApproxEqAbs(0.2638888888888889, mcConnaughey(&a.words, &b.words), 1e-12);
    try testing.expectApproxEqAbs(0.5416666666666666, braunBlanquet(&a.words, &b.words), 1e-12);
    try testing.expectApproxEqAbs(0.00634765625, russel(&a.words, &b.words, 2048), 1e-12);
    try testing.expectEqual(Metric.sokal.of(&a.words, &b.words, 2048), sokal(&a.words, &b.words));

    var ca = try morganCounts(testing.allocator, &aspirin, .{});
    defer ca.deinit();
    var cb = try morganCounts(testing.allocator, &salicylic, .{});
    defer cb.deinit();
    try testing.expectApproxEqAbs(0.6774193548387096, ca.tversky(cb, 0.5, 0.5), 1e-12);
    try testing.expectApproxEqAbs(ca.tanimoto(cb), ca.tversky(cb, 1, 1), 1e-12);
    // Zero weights: 0 for empty vectors, 1 otherwise.
    const empty: BitVector(2048) = .{};
    try testing.expectEqual(@as(f64, 0), empty.tversky(&empty, 0, 0));
    try testing.expectEqual(@as(f64, 1), a.tversky(&a, 0, 0));
}

test "count simulation" {
    var words: [1]u64 = undefined;
    // Four slots of four bits: slot 1 holds one code, slot 2 three.
    var codes = [_]u32{ 5, 2, 6, 10 };
    try foldCodes(&codes, 16, &default_count_bounds, &words);
    try testing.expectEqual(@as(u64, 0b0000_0011_0001_0000), words[0]);
    var plain = [_]u32{ 5, 2, 6, 10 };
    try foldCodes(&plain, 16, null, &words);
    try testing.expectEqual(@as(u64, (1 << 5) | (1 << 2) | (1 << 6) | (1 << 10)), words[0]);
}

test "count simulation needs more bits than count bounds" {
    var words: [1]u64 = undefined;
    var codes = [_]u32{ 5, 2, 6, 10 };
    for (0..5) |n| {
        try testing.expectError(error.InvalidFingerprintSize, foldCodes(&codes, n, &default_count_bounds, words[0..wordCount(n)]));
    }
    try testing.expectError(error.InvalidFingerprintSize, foldCodes(&codes, 0, null, words[0..0]));
    try testing.expectError(error.InvalidFingerprintSize, foldCodes(&codes, 8, &.{}, &words));
    try foldCodes(&codes, 5, &default_count_bounds, &words);
    try foldCodes(&codes, 1, null, &words);
    try testing.expectEqual(@as(u64, 1), words[0]);
}

test "similarity of empty fingerprints is zero" {
    const empty: BitVector(128) = .{};
    try testing.expectEqual(@as(f64, 0), empty.tanimoto(&empty));
    try testing.expectEqual(@as(f64, 0), empty.dice(&empty));
    const none: CountFingerprint = .{ .allocator = testing.allocator, .items = &.{} };
    try testing.expectEqual(@as(f64, 0), none.tanimoto(none));
    try testing.expectEqual(@as(f64, 0), none.dice(none));
    try testing.expectEqual(@as(f64, 0), none.tversky(none, 0, 0));
    try testing.expectEqual(@as(f64, 0), braunBlanquet(&empty.words, &empty.words));
}

test "bit vector" {
    var v: BitVector(100) = .{};
    try testing.expectEqual(@as(usize, 2), @TypeOf(v).word_count);
    v.set(0);
    v.set(63);
    v.set(64);
    v.set(99);
    try testing.expect(v.isSet(63) and v.isSet(64) and !v.isSet(1));
    try testing.expectEqual(@as(u64, 4), v.popCount());
}

test "hex output starts with bit 0" {
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    const fp = try morganBitVector(64, testing.allocator, &m, .{});
    var buffer: [16]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try writeHex(&writer, &fp.words, 64);
    // RDKit: DataStructs.BitVectToFPSText.
    try testing.expectEqualStrings("04000140c2000000", writer.buffered());

    var odd: BitVector(12) = .{};
    odd.set(0);
    odd.set(11);
    writer = .fixed(&buffer);
    try writeHex(&writer, &odd.words, 12);
    try testing.expectEqualStrings("0108", writer.buffered());
}
