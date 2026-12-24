//! RDKit's legacy CIP labels: the R/S codes on atoms and E/Z codes on
//! double bonds that `MolFromSmiles` leaves behind (`_CIPCode`,
//! `Bond::STEREOE`/`STEREOZ`) while RDKit's legacy stereo perception is the
//! default, which it still is in 2026.09.
//!
//! This is not a CIP implementation: `cip.zig` is (a port of RDKit's new
//! labeler). The legacy algorithm ranks atoms by an iterated, Morgan-like
//! refinement (`Chirality::iterateCIPRanks`) that only approximates the
//! sequence rules, and it labels from those ranks. It is here because
//! RDKit's fingerprints hash these labels when asked to include chirality
//! (`includeChirality` of the Morgan, atom-pair and torsion generators), so
//! reproducing those fingerprints needs the legacy labels, errors included.
//!
//! What is ported, from `Code/GraphMol/Chirality.cpp` of RDKit 2026.09.2:
//! `buildCIPInvariants`, `iterateCIPRanks`, `assignAtomChiralCodes`,
//! `assignBondStereoCodes`, `rerankAtoms` and the loop of
//! `legacyStereoPerception` that alternates them. `assign` labels the marks
//! zchem kept (`stereo.cleanup`, zchem's own rules), so where zchem and RDKit
//! keep different marks the labels can differ too. `cleanupLikeRdkit` is the
//! other use: on a molecule whose marks are still as read, it removes the
//! tetrahedral marks RDKit's `MolFromSmiles` removes, with the rest of
//! RDKit's clean-up ported for that (`cleanupChirality` of sanitization,
//! `isAtomPotentialChiralCenter`, `atomIsCandidateForRingStereochem`,
//! `findChiralAtomSpecialCases` and the `cleanIt` pass of
//! `legacyStereoPerception`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const stereo = @import("stereo.zig");
const rdkit_props = @import("rdkit_props.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const AtomLabel = enum(u2) { none, r, s };
pub const BondLabel = enum(u2) { none, e, z };

pub const Labels = struct {
    allocator: Allocator,
    atoms: []AtomLabel,
    bonds: []BondLabel,
    /// Per labelled bond: the substituent of higher rank on its begin and
    /// on its end atom, which the label refers to (the `stereoAtoms` RDKit
    /// sets with it). Unspecified for bonds without a label.
    bond_refs: [][2]AtomIdx,

    pub fn deinit(self: *Labels) void {
        self.allocator.free(self.atoms);
        self.allocator.free(self.bonds);
        self.allocator.free(self.bond_refs);
        self.* = undefined;
    }
};

/// Double bonds in rings smaller than this get no label
/// (`Chirality::minRingSizeForDoubleBondStereo`).
const min_ring_size_for_bond_stereo = 8;

/// The legacy labels of the marked centres and double bonds of a sanitized
/// molecule. The caller owns the result.
pub fn assign(allocator: Allocator, mol: *Mol) Allocator.Error!Labels {
    var ranks: []u32 = &.{};
    defer allocator.free(ranks);
    return run(allocator, mol, null, &ranks);
}

/// The legacy loop. With `legal`, only atoms it allows get a label (RDKit's
/// `isAtomPotentialChiralCenter`; `assign` leaves that to `stereo.cleanup`).
/// `ranks_out` receives the final ranks (empty when nothing is marked);
/// the caller frees them.
fn run(allocator: Allocator, mol: *Mol, legal: ?[]const bool, ranks_out: *[]u32) Allocator.Error!Labels {
    const n_atoms = mol.numAtoms();
    const atoms = try allocator.alloc(AtomLabel, n_atoms);
    errdefer allocator.free(atoms);
    @memset(atoms, .none);
    const bonds = try allocator.alloc(BondLabel, mol.numBonds());
    errdefer allocator.free(bonds);
    @memset(bonds, .none);
    const bond_refs = try allocator.alloc([2]AtomIdx, mol.numBonds());
    errdefer allocator.free(bond_refs);
    var labels: Labels = .{ .allocator = allocator, .atoms = atoms, .bonds = bonds, .bond_refs = bond_refs };

    var any = false;
    for (mol.atoms.items) |a| any = any or a.chiral_tag != .none;
    for (mol.bonds.items) |b| any = any or b.stereo != .none;
    if (!any) return labels;

    const info = try mol.ringInfo();
    const ranks = try allocator.alloc(u32, n_atoms);
    ranks_out.* = ranks;
    var ranker = try Ranker.init(allocator, mol);
    defer ranker.deinit();
    try ranker.initialRanks(ranks);

    // legacyStereoPerception: label what the ranks allow, refine the ranks
    // with the labels found, and go again while that finds new labels.
    while (true) {
        var changed = false;
        for (mol.atoms.items, 0..) |a, i| {
            if (a.chiral_tag == .none or labels.atoms[i] != .none) continue;
            if (legal) |l| if (!l[i]) continue;
            const label = atomLabel(mol, ranks, @intCast(i)) orelse continue;
            labels.atoms[i] = label;
            changed = true;
        }
        for (mol.bonds.items, 0..) |b, i| {
            if (b.stereo == .none or labels.bonds[i] != .none) continue;
            if (b.order != .double or b.is_aromatic) continue;
            const ring_size = info.minBondRingSize(@intCast(i));
            if (ring_size != 0 and ring_size < min_ring_size_for_bond_stereo) continue;
            const label = bondLabel(mol, ranks, @intCast(i), &labels.bond_refs[i]) orelse continue;
            labels.bonds[i] = label;
            changed = true;
        }
        if (!changed) break;
        try ranker.rerank(ranks, labels);
    }
    return labels;
}

// ---------------------------------------------------------------------------
// RDKit's clean-up of tetrahedral marks.

/// Removes the tetrahedral marks that RDKit's `MolFromSmiles` (legacy
/// stereo perception, the default in 2026.09) removes from the same
/// molecule, and keeps the others, whatever zchem's own rules say. `mol` is
/// sanitized, with its marks as read (not yet through `stereo.cleanup`);
/// bond stereo is read but not changed.
///
/// RDKit first drops marks on atoms it does not call SP3 (`cleanupChirality`
/// during sanitization, with the hybridization perceived while the mark is
/// still there). `legacyStereoPerception` with `cleanIt` then keeps a mark
/// when the atom got a CIP label (a legal centre whose neighbours all have
/// different ranks, in the loop that refines ranks with the labels), or
/// when it is a ring stereo atom paired with another marked candidate of
/// its ring system (`findChiralAtomSpecialCases`). Non-tetrahedral marks
/// and allene axes are not touched here.
pub fn cleanupLikeRdkit(allocator: Allocator, mol: *Mol) Allocator.Error!void {
    const n = mol.numAtoms();
    var any = false;
    for (mol.atoms.items) |a| any = any or a.chiral_tag != .none;
    if (!any) return;

    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);
    // `cleanupChirality`.
    for (mol.atoms.items, 0..) |*a, i| {
        if (a.chiral_tag == .none) continue;
        if (rdkit_props.hybridization(mol, conjugated, @intCast(i)) != .sp3) a.chiral_tag = .none;
    }

    const info = try mol.ringInfo();
    const legal = try allocator.alloc(bool, n);
    defer allocator.free(legal);
    for (legal, 0..) |*l, i| l.* = legalCenter(mol, info, conjugated, @intCast(i));

    var ranks: []u32 = &.{};
    defer allocator.free(ranks);
    var labels = try run(allocator, mol, legal, &ranks);
    defer labels.deinit();
    if (ranks.len == 0) return;

    // `findChiralAtomSpecialCases`: ring stereo atoms found by a walk over
    // ring bonds from each marked, unlabelled candidate.
    const paired = try allocator.alloc(bool, n);
    defer allocator.free(paired);
    @memset(paired, false);
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    const used = try allocator.alloc(bool, n);
    defer allocator.free(used);
    @memset(used, false);
    const bonds_seen = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(bonds_seen);
    @memset(bonds_seen, false);
    const candidate = try allocator.alloc(?bool, n);
    defer allocator.free(candidate);
    @memset(candidate, null);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);

    const isCandidate = struct {
        fn f(m: *const Mol, ri: anytype, rk: []const u32, cache: []?bool, atom: AtomIdx) bool {
            if (cache[atom]) |c| return c;
            const c = ringStereoCandidate(m, ri, rk, atom);
            cache[atom] = c;
            return c;
        }
    }.f;

    for (0..n) |i| {
        const atom: AtomIdx = @intCast(i);
        if (seen[atom]) continue;
        if (mol.atoms.items[atom].chiral_tag == .none or labels.atoms[atom] != .none or
            !info.isAtomInRing(atom) or !isCandidate(mol, info, ranks, candidate, atom)) continue;
        queue.clearRetainingCapacity();
        for (mol.bondsOf(atom)) |bi| {
            if (bonds_seen[bi]) continue;
            bonds_seen[bi] = true;
            if (!info.isBondInRing(bi)) continue;
            const o = mol.neighbor(atom, bi);
            if (!seen[o]) {
                try queue.append(allocator, o);
                used[o] = true;
            }
        }
        var partners: usize = 0;
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const r = queue.items[head];
            seen[r] = true;
            if (mol.atoms.items[r].chiral_tag != .none and labels.atoms[r] == .none and
                isCandidate(mol, info, ranks, candidate, r))
            {
                partners += 1;
                paired[r] = true;
            }
            for (mol.bondsOf(r)) |bi| {
                if (bonds_seen[bi]) continue;
                bonds_seen[bi] = true;
                if (!info.isBondInRing(bi)) continue;
                const o = mol.neighbor(r, bi);
                if (!seen[o] and !used[o]) {
                    try queue.append(allocator, o);
                    used[o] = true;
                }
            }
        }
        if (partners > 0) paired[atom] = true;
        seen[atom] = true;
    }

    for (mol.atoms.items, 0..) |*a, i| {
        if (a.chiral_tag == .none or a.nontet.shape != .none) continue;
        if (labels.atoms[i] == .none and !paired[i]) a.chiral_tag = .none;
    }
}

/// The `legalCenter` half of `isAtomPotentialChiralCenter`.
fn legalCenter(mol: *const Mol, info: anytype, conjugated: []const bool, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    var nz: u32 = 0;
    for (mol.bondsOf(atom)) |bi| nz += @intFromBool(affectsChirality(mol.bonds.items[bi], atom));
    const hs: u32 = @intCast(a.totalHs());
    const tnz = nz + hs;
    if (tnz > 4 or tnz < 3) return false;
    if (nz < 3 and a.atomic_num != 15 and a.atomic_num != 33) return false;
    if (nz != 3) return true;
    if (hs == 1) {
        // Three-coordinate with a hydrogen: not when a neighbour is a
        // hydrogen atom (protium) as well.
        for (mol.bondsOf(atom)) |bi| {
            const nbr = mol.atoms.items[mol.neighbor(atom, bi)];
            if (nbr.atomic_num == 1 and nbr.isotope == 0) return false;
        }
        return true;
    }
    return switch (a.atomic_num) {
        7 => rdkit_props.hybridization(mol, conjugated, atom) == .sp3 and
            !stereo.hasConjugatedBond(mol, conjugated, atom) and
            (info.minAtomRingSize(atom) == 3 or stereo.isBridgehead(mol, info, atom)),
        15, 33 => true,
        16, 34 => a.explicit_valence == 4 or (a.explicit_valence == 3 and a.formal_charge == 1),
        else => false,
    };
}

/// `atomIsCandidateForRingStereochem`.
fn ringStereoCandidate(mol: *const Mol, info: anytype, ranks: []const u32, atom: AtomIdx) bool {
    if (!info.isAtomInRing(atom)) return false;
    const a = mol.atoms.items[atom];
    const total_degree = mol.degree(atom) + @as(u32, @intCast(a.totalHs()));
    if (a.atomic_num == 7 and total_degree == 3 and info.minAtomRingSize(atom) != 3 and
        !stereo.isBridgehead(mol, info, atom)) return false;
    var non_ring: [8]AtomIdx = undefined;
    var n_non_ring: usize = 0;
    var n_ring: usize = 0;
    var ring_ranks: [8]u32 = undefined;
    var n_ring_ranks: usize = 0;
    for (mol.bondsOf(atom)) |bi| {
        const nbr = mol.neighbor(atom, bi);
        if (!info.isBondInRing(bi)) {
            if (n_non_ring < non_ring.len) non_ring[n_non_ring] = nbr;
            n_non_ring += 1;
        } else {
            n_ring += 1;
            const r = ranks[nbr];
            if (std.mem.indexOfScalar(u32, ring_ranks[0..n_ring_ranks], r) == null and n_ring_ranks < ring_ranks.len) {
                ring_ranks[n_ring_ranks] = r;
                n_ring_ranks += 1;
            }
        }
    }
    return switch (n_non_ring) {
        2 => ranks[non_ring[0]] != ranks[non_ring[1]] and n_ring != n_ring_ranks,
        1 => n_ring > n_ring_ranks,
        0 => (n_ring == 4 and n_ring_ranks == 3) or (n_ring == 3 and n_ring_ranks == 2),
        else => false,
    };
}

// ---------------------------------------------------------------------------
// Ranks.

/// `Chirality::iterateCIPRanks` with the state it keeps between calls.
const Ranker = struct {
    allocator: Allocator,
    mol: *const Mol,
    /// The sequence each atom is sorted by.
    entries: []std.ArrayList(i64),
    /// Atoms in sorted order, and the rank of each position.
    order: []AtomIdx,
    position_rank: []u32,
    /// Runs of tied positions, as first and last position.
    ties: std.ArrayList([2]u32) = .empty,
    /// Neighbours of each atom with the number of times their rank is
    /// written: twice the bond order (`computeBondFeatures`).
    neighbors: []std.ArrayList(Neighbor),
    invariants: []i64,

    const Neighbor = struct { count: u8, atom: AtomIdx };

    fn init(allocator: Allocator, mol: *const Mol) Allocator.Error!Ranker {
        const n = mol.numAtoms();
        const entries = try allocator.alloc(std.ArrayList(i64), n);
        @memset(entries, .empty);
        // Not an `errdefer`: `self.deinit` below takes over `entries`.
        const neighbors = allocator.alloc(std.ArrayList(Neighbor), n) catch |err| {
            allocator.free(entries);
            return err;
        };
        @memset(neighbors, .empty);
        var self: Ranker = .{
            .allocator = allocator,
            .mol = mol,
            .entries = entries,
            .order = &.{},
            .position_rank = &.{},
            .neighbors = neighbors,
            .invariants = &.{},
        };
        errdefer self.deinit();
        self.order = try allocator.alloc(AtomIdx, n);
        self.position_rank = try allocator.alloc(u32, n);
        self.invariants = try allocator.alloc(i64, n);

        for (0..n) |i| {
            const atom: AtomIdx = @intCast(i);
            for (mol.bondsOf(atom)) |bi| {
                const b = mol.bonds.items[bi];
                const nbr = b.other(atom);
                // A special case for chiral phosphorus: a double bond to a
                // three- or four-coordinate P counts once.
                const count: u8 = if (b.order == .double and mol.atoms.items[nbr].atomic_num == 15 and
                    (mol.degree(nbr) == 3 or mol.degree(nbr) == 4)) 1 else twiceBondType(b.order);
                try neighbors[i].append(allocator, .{ .count = count, .atom = nbr });
            }
        }
        return self;
    }

    fn deinit(self: *Ranker) void {
        for (self.entries) |*e| e.deinit(self.allocator);
        self.allocator.free(self.entries);
        for (self.neighbors) |*e| e.deinit(self.allocator);
        self.allocator.free(self.neighbors);
        self.allocator.free(self.order);
        self.allocator.free(self.position_rank);
        self.allocator.free(self.invariants);
        self.ties.deinit(self.allocator);
    }

    /// `Bond::getTwiceBondType`.
    fn twiceBondType(order: mol_mod.BondOrder) u8 {
        return switch (order) {
            .zero => 0,
            .single, .dative => 2,
            .double => 4,
            .triple => 6,
            .quadruple => 8,
            .aromatic => 3,
        };
    }

    /// `buildCIPInvariants` followed by `iterateCIPRanks` without seeding.
    fn initialRanks(self: *Ranker, ranks: []u32) Allocator.Error!void {
        for (self.mol.atoms.items, self.invariants) |a, *inv| {
            const n_mass_bits = 10;
            const max_mass = 1 << n_mass_bits;
            var mass: i32 = 0;
            if (a.isotope != 0) {
                mass = @as(i32, a.isotope) - @as(i32, element.get(a.atomic_num).common_isotope);
                if (mass >= 0) mass += 1;
            }
            mass += max_mass / 2;
            mass = if (mass < 0) 0 else @mod(mass, max_mass);
            var invariant: i64 = a.atomic_num % 128;
            invariant = (invariant << n_mass_bits) | mass;
            // The map number plus one, so that a map number of zero counts.
            const map: i64 = if (a.atom_map == 0) 0 else @mod(@as(i64, a.atom_map) + 1, 1024);
            invariant = (invariant << 10) | map;
            inv.* = @intCast(invariant);
        }
        try self.iterate(ranks, false);
    }

    /// `rerankAtoms`: the ranks so far, refined by the labels. The values
    /// are 64-bit: rank times `factor` passes 2^31 from about 21,500 atoms
    /// on (RDKit's `unsigned int` wraps from about 43,000).
    fn rerank(self: *Ranker, ranks: []u32, labels: Labels) Allocator.Error!void {
        const mol = self.mol;
        var factor: u32 = 100;
        while (factor < mol.numAtoms()) factor *= 10;
        for (self.invariants, 0..) |*inv, i| {
            var value: i64 = @as(i64, ranks[i]) * factor;
            value += switch (labels.atoms[i]) {
                .none => 0,
                .s => 10,
                .r => 20,
            };
            for (mol.bondsOf(@intCast(i))) |bi| {
                if (mol.bonds.items[bi].order != .double) continue;
                value += switch (labels.bonds[bi]) {
                    .none => 0,
                    .e => 1,
                    .z => 2,
                };
            }
            inv.* = @intCast(value);
        }
        try self.iterate(ranks, true);
    }

    fn lessThan(self: *const Ranker, a: AtomIdx, b: AtomIdx) bool {
        return std.mem.order(i64, self.entries[a].items, self.entries[b].items) == .lt;
    }

    fn equal(self: *const Ranker, a: AtomIdx, b: AtomIdx) bool {
        return std.mem.eql(i64, self.entries[a].items, self.entries[b].items);
    }

    /// `findSegmentsToResort` and `recomputeRanks`: ranks by position, the
    /// runs of tied positions, and the number of distinct ranks.
    fn segments(self: *Ranker, ranks: []u32) Allocator.Error!u32 {
        self.ties.clearRetainingCapacity();
        var running: u32 = 0;
        var tie_start: ?u32 = null;
        self.position_rank[0] = 0;
        for (1..self.order.len) |k| {
            if (self.equal(self.order[k - 1], self.order[k])) {
                if (tie_start == null) tie_start = @intCast(k - 1);
            } else {
                running += 1;
                if (tie_start) |s| try self.ties.append(self.allocator, .{ s, @intCast(k - 1) });
                tie_start = null;
            }
            self.position_rank[k] = running;
        }
        if (tie_start) |s| try self.ties.append(self.allocator, .{ s, @intCast(self.order.len - 1) });
        for (self.order, self.position_rank) |atom, rank| ranks[atom] = rank;
        return running + 1;
    }

    fn iterate(self: *Ranker, ranks: []u32, seed_with_invariants: bool) Allocator.Error!void {
        const mol = self.mol;
        const n = mol.numAtoms();
        if (n == 0) return;
        const allocator = self.allocator;

        for (self.entries, self.invariants) |*e, inv| {
            e.clearRetainingCapacity();
            try e.append(allocator, inv);
        }
        for (self.order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(AtomIdx, self.order, self, lessThan);
        var n_ranks = try self.segments(ranks);

        // Without seeding, each sequence starts with the atomic number and
        // the rank from the invariants.
        for (self.entries, 0..) |*e, i| {
            if (!seed_with_invariants) {
                e.items[0] = mol.atoms.items[i].atomic_num;
                try e.append(allocator, @intCast(ranks[i]));
            }
        }
        const rank_index: usize = if (seed_with_invariants) 1 else 2;

        const max_iterations = n / 2 + 1;
        var iterations: u32 = 0;
        var last_n_ranks: ?u32 = null;
        while (self.ties.items.len > 0 and iterations < max_iterations and
            (last_n_ranks == null or last_n_ranks.? < n_ranks))
        {
            for (self.entries, self.neighbors, mol.atoms.items) |*e, *nbrs, a| {
                // Neighbours by decreasing rank, each written as many times
                // as its count, then a zero per hydrogen.
                const Ctx = struct {
                    ranks: []const u32,
                    fn greater(c: @This(), x: Neighbor, y: Neighbor) bool {
                        return c.ranks[x.atom] > c.ranks[y.atom];
                    }
                };
                std.mem.sort(Neighbor, nbrs.items, Ctx{ .ranks = ranks }, Ctx.greater);
                for (nbrs.items) |nbr| try e.appendNTimes(allocator, @intCast(ranks[nbr.atom] + 1), nbr.count);
                try e.appendNTimes(allocator, 0, a.totalHs());
            }
            last_n_ranks = n_ranks;
            for (self.ties.items) |tie| std.mem.sort(AtomIdx, self.order[tie[0] .. tie[1] + 1], self, lessThan);
            n_ranks = try self.segments(ranks);

            // Each sequence is cut back to what came before the neighbours
            // and ends in the new rank.
            if (last_n_ranks.? != n_ranks) {
                for (self.entries, 0..) |*e, i| {
                    if (e.items.len < rank_index + 1) {
                        try e.appendNTimes(allocator, 0, rank_index + 1 - e.items.len);
                    } else {
                        e.shrinkRetainingCapacity(rank_index + 1);
                    }
                    e.items[rank_index] = @intCast(ranks[i]);
                }
            }
            iterations += 1;
        }
    }
};

// ---------------------------------------------------------------------------
// Labels.

/// `Chirality::detail::bondAffectsAtomChirality`.
fn affectsChirality(b: mol_mod.Bond, atom: AtomIdx) bool {
    return switch (b.order) {
        .zero => false,
        .dative => b.begin != atom,
        else => true,
    };
}

/// The label `assignAtomChiralCodes` gives a marked atom, or null while two
/// neighbours share a rank. Whether the atom can be a centre at all was
/// decided when the mark was kept (`stereo.cleanup`); only the coordination
/// counts are checked again here.
fn atomLabel(mol: *const Mol, ranks: []const u32, atom: AtomIdx) ?AtomLabel {
    const a = mol.atoms.items[atom];
    const bonds = mol.bondsOf(atom);
    var nonzero_degree: u32 = 0;
    for (bonds) |bi| nonzero_degree += @intFromBool(affectsChirality(mol.bonds.items[bi], atom));
    const total = nonzero_degree + a.totalHs();
    if (total < 3 or total > 4 or bonds.len > 4) return null;

    // Neighbours by rank, ties broken by position (RDKit sorts by rank
    // only, and the ties it could leave are among bonds that do not count).
    var sorted: [4]u8 = undefined;
    for (sorted[0..bonds.len], 0..) |*s, k| s.* = @intCast(k);
    for (bonds, 0..) |bi, k| {
        const b = mol.bonds.items[bi];
        if (!affectsChirality(b, atom)) continue;
        for (bonds[0..k]) |bj| {
            const c = mol.bonds.items[bj];
            if (!affectsChirality(c, atom)) continue;
            if (ranks[b.other(atom)] == ranks[c.other(atom)]) return null;
        }
    }
    const Ctx = struct {
        mol: *const Mol,
        ranks: []const u32,
        atom: AtomIdx,
        bonds: []const BondIdx,
        fn less(c: @This(), x: u8, y: u8) bool {
            const rx = c.ranks[c.mol.neighbor(c.atom, c.bonds[x])];
            const ry = c.ranks[c.mol.neighbor(c.atom, c.bonds[y])];
            return rx < ry;
        }
    };
    std.sort.insertion(u8, sorted[0..bonds.len], Ctx{ .mol = mol, .ranks = ranks, .atom = atom, .bonds = bonds }, Ctx.less);

    // Swaps that take the bond list to the sorted order.
    var swaps: u32 = 0;
    for (0..bonds.len) |i| {
        for (i + 1..bonds.len) |j| swaps += @intFromBool(sorted[i] > sorted[j]);
    }
    if (bonds.len == 3 and a.totalHs() == 1) swaps += 1;
    var tag = a.chiral_tag;
    if (swaps % 2 == 1) tag = tag.flipped();
    return switch (tag) {
        .ccw => .s,
        .cw => .r,
        .none => null,
    };
}

/// The label `assignBondStereoCodes` gives a double bond with stereo, or
/// null while the substituents on one end share a rank. The reference
/// substituent on each end is the one of higher rank.
fn bondLabel(mol: *const Mol, ranks: []const u32, bi: BondIdx, refs: *[2]AtomIdx) ?BondLabel {
    const b = mol.bonds.items[bi];
    const deg_begin = mol.degree(b.begin);
    const deg_end = mol.degree(b.end);
    if (deg_begin < 2 or deg_begin > 3 or deg_end < 2 or deg_end > 3) return null;
    const ends = [2]AtomIdx{ b.begin, b.end };
    var flips: u32 = 0;
    for (ends, 0..) |end, k| {
        var best: ?AtomIdx = null;
        var other: ?AtomIdx = null;
        for (mol.bondsOf(end)) |obi| {
            if (obi == bi) continue;
            const nbr = mol.neighbor(end, obi);
            if (best == null) {
                best = nbr;
            } else {
                other = nbr;
            }
        }
        // With two substituents: equal ranks leave the bond unlabelled, and
        // the first is taken unless the second ranks higher.
        if (other) |o| {
            if (ranks[o] == ranks[best.?]) return null;
            if (ranks[o] > ranks[best.?]) best = o;
        }
        if (best.? != b.stereo_atoms[k]) flips += 1;
        refs[k] = best.?;
    }
    const cis = (b.stereo == .cis) == (flips % 2 == 0);
    return if (cis) .z else .e;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectLabels(smiles: []const u8, atoms: []const AtomLabel, bonds: []const BondLabel) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var labels = try assign(testing.allocator, &m);
    defer labels.deinit();
    try testing.expectEqualSlices(AtomLabel, atoms, labels.atoms);
    try testing.expectEqualSlices(BondLabel, bonds, labels.bonds);
}

// `_CIPCode` and `GetStereo()` after `Chem.MolFromSmiles` in RDKit 2026.09.2.
test "legacy labels agree with RDKit" {
    const n: AtomLabel = .none;
    const b: BondLabel = .none;
    try expectLabels("C[C@H](O)C/C=C/[C@@H](F)Cl", &.{ n, .s, n, n, n, n, .s, n, n }, &.{ b, b, b, b, .e, b, b, b });
    try expectLabels("N[C@@H](C)C(=O)O", &.{ n, .s, n, n, n, n }, &.{ b, b, b, b, b });
    try expectLabels("F/C=C\\Cl", &.{ n, n, n, n }, &.{ b, .z, b });
    // Atom 3 needs the labels to refine the ranks: its two branches differ
    // only by the configuration of their centres.
    try expectLabels("C[C@H](O)[C@@H](O)[C@@H](C)O", &.{ n, .s, n, .r, n, .r, n, n }, &.{ b, b, b, b, b, b, b });
    try expectLabels("OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", &.{ n, n, .r, n, .r, n, .r, n, .r, n, n, n }, &@as([11]BondLabel, @splat(b)));
    // Isotopes, a sulfoxide, a ring.
    try expectLabels("[2H][C@](C)(O)F", &.{ n, .s, n, n, n }, &.{ b, b, b, b });
    try expectLabels("C[S@](=O)c1ccccc1", &.{ n, .r, n, n, n, n, n, n, n }, &@as([9]BondLabel, @splat(b)));
    try expectLabels("C[C@H]1C[C@@H]1C", &.{ n, .s, n, .s, n }, &@as([5]BondLabel, @splat(b)));
    // Ring stereo keeps its marks but gets no labels.
    try expectLabels("O[C@H]1CC[C@@H](O)CC1", &@as([8]AtomLabel, @splat(n)), &@as([8]BondLabel, @splat(b)));
    try expectLabels("CCO", &.{ n, n, n }, &.{ b, b });
}

test "labels free their memory when an allocation fails" {
    var m = try parseSmiles(testing.allocator, "C[C@H](O)C/C=C/[C@@H](F)Cl", .{});
    defer m.deinit();
    _ = try m.ringInfo();
    const Run = struct {
        fn run(allocator: Allocator, mol: *Mol) !void {
            var labels = try assign(allocator, mol);
            labels.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Run.run, .{&m});
}

test "labels of a molecule with more than 21,500 atoms" {
    // Every chain atom differs (isotope, map number), so ranks go up to the
    // number of atoms and rank times the rerank factor passes 2^31.
    const a = testing.allocator;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    try text.appendSlice(a, "F[C@H](Cl)");
    for (0..22_000) |i| try text.print(a, "[{d}CH2:{d}]", .{ i / 1000 + 1, i % 1000 + 1 });
    var m = try parseSmiles(a, text.items, .{});
    defer m.deinit();
    var labels = try assign(a, &m);
    defer labels.deinit();
    try testing.expect(labels.atoms[1] != .none);
}
