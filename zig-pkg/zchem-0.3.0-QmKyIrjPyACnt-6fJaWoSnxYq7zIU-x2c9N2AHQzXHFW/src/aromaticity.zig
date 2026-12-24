//! Aromaticity perception, RDKit's default model.
//!
//! Each ring atom is classified by how many electrons it can give to a pi
//! system. Rings whose atoms are all eligible are grouped into fused systems
//! (rings sharing exactly one bond), and Hueckel's 4n+2 rule is applied to
//! single rings and to connected combinations of up to six fused rings. The
//! outer bonds of every combination that passes become aromatic.
//!
//! Only connected combinations are generated, so the work grows with the
//! number of rings and not with the number of ways to pick six of them. As
//! in RDKit, a fused system of more than 300 rings is only tested one ring
//! at a time and in pairs.
//!
//! A dummy atom (`*`) gives one electron if it has a ring double bond in
//! every Kekule structure, and one or two otherwise; RDKit goes by the
//! Kekule structure it happens to have (see `forcedDummies`).
//!
//! Input must be kekulized with valences computed. Written with reference to
//! RDKit's `Aromaticity.cpp`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const rings_mod = @import("rings.zig");
const kekulize_mod = @import("kekulize.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = rings_mod.RingInfo;

/// Rings larger than this never join a fused system.
const max_fused_ring_size = 24;
/// Largest number of fused rings tested together.
const max_fused_rings = 6;
/// Systems with more rings than this are only tested one ring at a time and
/// in pairs. RDKit stops there because it goes through every combination of
/// rings; the limit is kept so that the results agree.
const max_rings_for_full_search = 300;

const Donor = enum {
    vacant,
    one,
    two,
    /// Dummy atom that can do without a ring double bond: contributes one
    /// or two electrons, whichever fits.
    any,
    none,
};

fn moreElectronegative(a: u8, b: u8) bool {
    const na = element.outerElectrons(a);
    const nb = element.outerElectrons(b);
    return na > nb or (na == nb and a < b);
}

fn contribTwice(mol: *const Mol, atom: AtomIdx, bi: BondIdx) u8 {
    return mol.bonds.items[bi].valenceTwiceFor(atom);
}

fn nonCyclicMultipleBond(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) ?AtomIdx {
    for (mol.bondsOf(atom)) |bi| {
        if (!info.isBondInRing(bi) and contribTwice(mol, atom, bi) >= 4) return mol.neighbor(atom, bi);
    }
    return null;
}

fn cyclicMultipleBond(mol: *const Mol, info: *const RingInfo, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (info.isBondInRing(bi) and contribTwice(mol, atom, bi) >= 4) return true;
    }
    return false;
}

/// Number of bonds that actually contribute to the atom's valence.
fn contributingDegree(mol: *const Mol, atom: AtomIdx) i32 {
    var deg: i32 = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (contribTwice(mol, atom, bi) >= 2) deg += 1;
    }
    return deg;
}

fn hasMultipleBond(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    return @as(i32, a.explicit_valence) != contributingDegree(mol, atom) + a.explicit_hs;
}

/// Electrons the atom can donate to a pi system, or -1 if it cannot take
/// part at all.
pub fn countElectrons(mol: *const Mol, atom: AtomIdx) i32 {
    const a = mol.atoms.items[atom];
    const dv: i32 = element.defaultValence(a.atomic_num);
    // Univalent elements are never aromatic or conjugated.
    if (dv <= 1) return -1;
    var degree = contributingDegree(mol, atom) + a.totalHs();
    // A bond-order query adds nothing to the valence but counts towards the
    // degree (RDKit's `isBondOrderQuery` in `countAtomElec`).
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].query == .order and mol.bonds.items[bi].order == .zero) degree += 1;
    }
    if (degree > 3) return -1;

    var lone: i32 = @as(i32, element.outerElectrons(a.atomic_num)) - dv;
    lone = @max(lone - a.formal_charge, 0);
    var res = (dv - degree) + lone - a.radical_electrons;
    if (res > 1) {
        // A triple bond still only puts one electron into the ring.
        const unsaturations = @as(i32, a.explicit_valence) - @as(i32, @intCast(mol.degree(atom)));
        if (unsaturations > 1) res = 1;
    }
    return res;
}

/// Marks the dummy atoms that have a ring double bond in every Kekule
/// structure of the molecule: without the dummy, some neighbour would be left
/// without the double bond it has now.
///
/// Which Kekule structure the molecule is in must not matter, because that
/// depends on the atom order and on how the input was written (`C1=*C=CC=*1`,
/// `*1=C*=CC=C1` and `*1c*ccc1` are one molecule). So the question is put to
/// the graph of all ring bonds that could hold a double bond, which is the
/// same for all of them: can the atoms that have a ring double bond be paired
/// up without this dummy?
fn forcedDummies(allocator: Allocator, mol: *const Mol, info: *const RingInfo, forced: []bool) Allocator.Error!void {
    @memset(forced, false);
    const atoms = mol.atoms.items;
    const bonds = mol.bonds.items;
    const none = kekulize_mod.Matcher.none;

    var any_dummy = false;
    for (atoms, 0..) |a, i| {
        if (a.atomic_num == 0 and info.isAtomInRing(@intCast(i))) any_dummy = true;
    }
    if (!any_dummy) return;

    // Vertices: dummies, and atoms with one ring double bond. An atom with
    // any other multiple bond is not aromatic and stays as it is written.
    const partner = try allocator.alloc(u32, atoms.len);
    defer allocator.free(partner);
    const vertex = try allocator.alloc(u32, atoms.len);
    defer allocator.free(vertex);
    const usable = try allocator.alloc(bool, atoms.len);
    defer allocator.free(usable);
    for (atoms, 0..) |a, i| {
        const idx: AtomIdx = @intCast(i);
        partner[i] = none;
        usable[i] = false;
        if (!info.isAtomInRing(idx)) continue;
        var ring_doubles: u32 = 0;
        var other: u32 = 0;
        for (mol.bondsOf(idx)) |bi| {
            switch (bonds[bi].order) {
                .double => if (info.isBondInRing(bi)) {
                    ring_doubles += 1;
                    partner[i] = mol.neighbor(idx, bi);
                } else {
                    other += 1;
                },
                .triple, .quadruple => other += 1,
                else => {},
            }
        }
        if (other != 0 or ring_doubles > 1) continue;
        usable[i] = ring_doubles == 1 or a.atomic_num == 0;
    }
    // Numbered with the dummies last, to tell the two kinds apart.
    @memset(vertex, none);
    var n_vertices: u32 = 0;
    var n_required: u32 = 0;
    for ([_]bool{ false, true }) |dummies| {
        for (atoms, 0..) |a, i| {
            if (!usable[i] or (a.atomic_num == 0) != dummies) continue;
            // A double bond to an atom that is left out cannot move either.
            if (partner[i] != none and !usable[partner[i]]) continue;
            vertex[i] = n_vertices;
            n_vertices += 1;
        }
        if (!dummies) n_required = n_vertices;
    }

    const adj_start = try allocator.alloc(u32, n_vertices + 1);
    defer allocator.free(adj_start);
    @memset(adj_start, 0);
    for (bonds, 0..) |b, bi| {
        if ((b.order != .single and b.order != .double) or !info.isBondInRing(@intCast(bi))) continue;
        const u = vertex[b.begin];
        const v = vertex[b.end];
        if (u == none or v == none) continue;
        adj_start[u + 1] += 1;
        adj_start[v + 1] += 1;
    }
    for (1..adj_start.len) |k| adj_start[k] += adj_start[k - 1];
    const adj = try allocator.alloc(u32, adj_start[n_vertices]);
    defer allocator.free(adj);
    const fill = try allocator.dupe(u32, adj_start[0..n_vertices]);
    defer allocator.free(fill);
    for (bonds, 0..) |b, bi| {
        if ((b.order != .single and b.order != .double) or !info.isBondInRing(@intCast(bi))) continue;
        const u = vertex[b.begin];
        const v = vertex[b.end];
        if (u == none or v == none) continue;
        adj[fill[u]] = v;
        fill[u] += 1;
        adj[fill[v]] = u;
        fill[v] += 1;
    }

    var matcher = try kekulize_mod.Matcher.init(allocator, n_vertices, adj_start, adj);
    defer matcher.deinit();
    matcher.first_optional = n_required;
    matcher.release_optional = true;
    for (0..atoms.len) |i| {
        if (vertex[i] != none and partner[i] != none) matcher.match[vertex[i]] = vertex[partner[i]];
    }
    for (atoms, 0..) |a, i| {
        if (a.atomic_num != 0 or vertex[i] == none) continue;
        const d = vertex[i];
        const r = matcher.match[d];
        // Free, or paired with another dummy, which does not need the bond.
        if (r == none or r >= n_required) continue;
        // Take the bond away and look for another partner for the neighbour
        // (which may take that partner from another dummy). If there is
        // one, the next test starts from the new pairing: the answer does
        // not depend on the pairing.
        matcher.match[d] = none;
        matcher.match[r] = none;
        matcher.banned = d;
        if (!matcher.augment(r)) {
            matcher.match[d] = r;
            matcher.match[r] = d;
            forced[i] = true;
        }
        matcher.banned = none;
    }
}

fn donorType(mol: *const Mol, info: *const RingInfo, forced_dummy: []const bool, atom: AtomIdx, steal: bool) Donor {
    const a = mol.atoms.items[atom];
    // Whether a dummy has a double bond after kekulization is an accident of
    // the atom order, unless it has one in every Kekule structure.
    if (a.atomic_num == 0) return if (forced_dummy[atom]) .one else .any;

    var nelec = countElectrons(mol, atom);
    if (nelec < 0) return .none;
    const exo = nonCyclicMultipleBond(mol, info, atom);
    if (nelec == 0) {
        // No electrons to spare, but possibly an empty p orbital.
        if (exo != null) return .vacant;
        if (cyclicMultipleBond(mol, info, atom)) return .one;
        return .none;
    }
    if (nelec == 1) {
        if (exo) |who| {
            // The one electron sits in the exocyclic bond; a more
            // electronegative partner keeps it.
            return if (steal and moreElectronegative(mol.atoms.items[who].atomic_num, a.atomic_num)) .vacant else .one;
        }
        if (hasMultipleBond(mol, atom)) return .one;
        // Tropylium and cyclopropenyl cations.
        if (a.formal_charge == 1) return .vacant;
        return .none;
    }
    if (exo) |who| {
        if (steal and moreElectronegative(mol.atoms.items[who].atomic_num, a.atomic_num)) nelec -= 1;
    }
    return if (@mod(nelec, 2) == 1) .one else .two;
}

fn isCandidate(mol: *const Mol, info: *const RingInfo, atom: AtomIdx, donor: Donor, strict: bool) bool {
    const a = mol.atoms.items[atom];
    // The MDL model: carbon and nitrogen only, one-electron donors only, no
    // exocyclic multiple bond and no triple bond (`isAtomCandForArom` with
    // its restrictive flags).
    if (strict) {
        if (a.atomic_num != 6 and a.atomic_num != 7) return false;
        if (donor != .one) return false;
        for (mol.bondsOf(atom)) |bi| {
            const o = mol.bonds.items[bi].order;
            if ((o == .double or o == .triple) and !info.isBondInRing(bi)) return false;
        }
    }
    // First three rows of the periodic table, plus Se and Te.
    if (a.atomic_num > 18 and a.atomic_num != 34 and a.atomic_num != 52) return false;
    if (donor == .none) return false;

    // Atoms above their default valence are shut out.
    const def_val = element.defaultValence(a.atomic_num);
    if (def_val > 0) {
        const eff = std.math.clamp(@as(i32, a.atomic_num) - a.formal_charge, 0, @as(i32, element.max_atomic_num));
        const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
        const total = @as(i32, a.explicit_valence) + implicit;
        if (total > element.defaultValence(@intCast(eff))) return false;
    }
    // Radicals on heteroatoms or charged carbons disqualify the atom.
    if (a.radical_electrons > 0 and (a.atomic_num != 6 or a.formal_charge != 0)) return false;

    // No atom with two multiple bonds (C1=C=NC=N1). Bonds that add nothing
    // to the valence (dative, zero-order) do not count as neighbours here:
    // a cumulated ring carbon bound to a metal is not aromatic either (its
    // aromatic form would gain a hydrogen and could not be kekulized).
    const unsaturations = @as(i32, a.explicit_valence) - contributingDegree(mol, atom);
    if (unsaturations > 1) {
        var n_mult: u32 = 0;
        for (mol.bondsOf(atom)) |bi| {
            switch (mol.bonds.items[bi].order) {
                .double => n_mult += 1,
                .triple => {
                    if (strict) return false;
                    n_mult += 1;
                },
                else => {},
            }
        }
        if (n_mult > 1) return false;
    }
    return true;
}

/// How the ring search of `perceiveWith` differs between RDKit's models
/// (`Aromaticity.cpp`). The defaults are RDKit's own model.
pub const Rules = struct {
    /// Rings outside this size range are left out; 0 for no limit.
    min_ring_size: u32 = 0,
    max_ring_size: u32 = 0,
    /// Test fused ring systems, not only single rings.
    fused: bool = true,
    /// A fused system or ring needs at least this many atoms in one or two of
    /// its rings (the MDL model's `minRingSize` of `applyHuckel`).
    min_system_atoms: u32 = 0,
    /// The MDL model: only carbon and nitrogen that give one electron, no
    /// exocyclic multiple bonds, and a double bond to a more electronegative
    /// atom does not take the electron away.
    mdl: bool = false,
    /// Atoms that must not become aromatic, whatever the rules say (one
    /// entry per atom).
    barred: ?[]const bool = null,

    /// `AROMATICITY_SIMPLE`: single five- and six-membered rings.
    pub const simple: Rules = .{ .min_ring_size = 5, .max_ring_size = 6, .fused = false };
    /// `AROMATICITY_MDL`.
    pub const mdl_model: Rules = .{ .min_system_atoms = 6, .mdl = true };
};

const Search = struct {
    allocator: Allocator,
    min_atoms: u32 = 0,
    mol: *Mol,
    /// Candidate rings (indices into the ring info).
    atom_rings: []const []const AtomIdx,
    bond_rings: []const []const BondIdx,
    /// Fused-ring adjacency between candidate rings, CSR.
    nbr_start: []const u32,
    nbrs: []const u32,
    donors: []const Donor,
    /// Atom -> number of rings of the combination under test it is in; the
    /// top bit marks an atom already counted. All zero between tests.
    in_system: []u8,
    bond_count: []u8,
    bond_done: []bool,
    n_done: usize = 0,
    /// Number of bonds of the current group that would have to be done for
    /// the search to have nothing left to find.
    goal: usize = 0,
    /// Ring -> in the combination being grown or next to one of its rings.
    reached: []bool,
    /// Rings by which combinations at each depth can still grow.
    frontier: std.ArrayList(u32) = .empty,

    const counted: u8 = 0x80;

    /// Hueckel's rule for the rings in `comb` taken as one system.
    fn huckel(self: *Search, comb: []const u32) bool {
        for (comb) |r| {
            for (self.atom_rings[r]) |a| self.in_system[a] += 1;
        }
        var lower: u32 = 0;
        var upper: u32 = 0;
        var n_unon: u32 = 0;
        for (comb) |r| {
            for (self.atom_rings[r]) |a| {
                const count = self.in_system[a];
                // Atoms shared by three or more rings of the system are
                // interior and do not count (the central atom of
                // acepentalene).
                if (count != 1 and count != 2) continue;
                self.in_system[a] |= counted;
                n_unon += 1;
                switch (self.donors[a]) {
                    .any => {
                        lower += 1;
                        upper += 2;
                    },
                    .one => {
                        lower += 1;
                        upper += 1;
                    },
                    .two => {
                        lower += 2;
                        upper += 2;
                    },
                    .vacant, .none => {},
                }
            }
        }
        for (comb) |r| {
            for (self.atom_rings[r]) |a| self.in_system[a] = 0;
        }
        if (n_unon < self.min_atoms) return false;
        if (upper >= 6) {
            var e = lower;
            while (e <= upper) : (e += 1) {
                if (e >= 2 and (e - 2) % 4 == 0) return true;
            }
            return false;
        }
        return upper == 2;
    }

    fn tryCombination(self: *Search, comb: []const u32) void {
        if (!self.huckel(comb)) return;

        // Only the outer bonds of the system become aromatic: those that
        // appear in exactly one of its rings.
        for (comb) |r| {
            for (self.bond_rings[r]) |b| self.bond_count[b] += 1;
        }
        for (comb) |r| {
            for (self.bond_rings[r]) |bi| {
                if (self.bond_count[bi] != 1) continue;
                const b = &self.mol.bonds.items[bi];
                b.is_aromatic = true;
                if (b.order == .single or b.order == .double) {
                    b.order = .aromatic;
                    self.mol.atoms.items[b.begin].is_aromatic = true;
                    self.mol.atoms.items[b.end].is_aromatic = true;
                }
                if (!self.bond_done[bi]) {
                    self.bond_done[bi] = true;
                    self.n_done += 1;
                }
            }
        }
        for (comb) |r| {
            for (self.bond_rings[r]) |b| self.bond_count[b] = 0;
        }
    }

    fn neighbors(self: *const Search, ring: u32) []const u32 {
        return self.nbrs[self.nbr_start[ring]..self.nbr_start[ring + 1]];
    }

    /// Tests every connected set of `size` rings that consists of
    /// `comb[0..len]` and rings of the frontier `frontier[lo..hi]` or
    /// beyond it. Each set is met once: it is built from its lowest ring
    /// (`comb[0]`), and a frontier ring that has been passed over is not
    /// taken up again further down (Wernicke's ESU enumeration).
    fn grow(self: *Search, comb: *[max_fused_rings]u32, len: u32, size: u32, lo: usize, hi: usize) Allocator.Error!void {
        if (len == size) {
            self.tryCombination(comb[0..len]);
            return;
        }
        for (lo..hi) |i| {
            if (self.n_done >= self.goal) return;
            const ring = self.frontier.items[i];
            // The new frontier: what is left of this one, and the rings
            // that only `ring` brings within reach.
            const base = self.frontier.items.len;
            try self.frontier.ensureUnusedCapacity(self.allocator, hi - i - 1 + self.neighbors(ring).len);
            self.frontier.appendSliceAssumeCapacity(self.frontier.items[i + 1 .. hi]);
            const fresh = self.frontier.items.len;
            for (self.neighbors(ring)) |nbr| {
                if (nbr < comb[0] or self.reached[nbr]) continue;
                self.reached[nbr] = true;
                self.frontier.appendAssumeCapacity(nbr);
            }
            comb[len] = ring;
            const grown = self.grow(comb, len + 1, size, base, self.frontier.items.len);
            for (self.frontier.items[fresh..]) |nbr| self.reached[nbr] = false;
            self.frontier.shrinkRetainingCapacity(base);
            try grown;
        }
    }

    fn processGroup(self: *Search, group: []const u32) Allocator.Error!void {
        // Distinct bonds in the group, to know when everything is aromatic.
        var n_bonds: usize = 0;
        for (group) |r| {
            for (self.bond_rings[r]) |b| {
                if (self.bond_count[b] == 0) n_bonds += 1;
                self.bond_count[b] = 1;
            }
        }
        for (group) |r| {
            for (self.bond_rings[r]) |b| self.bond_count[b] = 0;
        }
        self.goal = self.n_done + n_bonds;

        const max_size: u32 = if (group.len > max_rings_for_full_search) 2 else max_fused_rings;
        var comb: [max_fused_rings]u32 = undefined;
        var size: u32 = 1;
        while (size <= @min(group.len, max_size)) : (size += 1) {
            for (group) |first| {
                if (self.n_done >= self.goal) return;
                self.frontier.clearRetainingCapacity();
                try self.frontier.ensureUnusedCapacity(self.allocator, self.neighbors(first).len);
                self.reached[first] = true;
                for (self.neighbors(first)) |nbr| {
                    if (nbr < first) continue;
                    self.reached[nbr] = true;
                    self.frontier.appendAssumeCapacity(nbr);
                }
                comb[0] = first;
                const n_frontier = self.frontier.items.len;
                const grown = self.grow(&comb, 1, size, 0, n_frontier);
                self.reached[first] = false;
                for (self.frontier.items[0..n_frontier]) |nbr| self.reached[nbr] = false;
                try grown;
            }
        }
    }
};

/// Sets aromatic flags and aromatic bond orders on a kekulized molecule.
/// Returns the number of bonds that became aromatic.
pub fn perceive(allocator: Allocator, mol: *Mol, info: *const RingInfo) Allocator.Error!usize {
    return perceiveWith(allocator, mol, info, .{});
}

/// `perceive` with the rules of one of RDKit's other models (see `Rules`).
pub fn perceiveWith(allocator: Allocator, mol: *Mol, info: *const RingInfo, rules: Rules) Allocator.Error!usize {
    const n_atoms = mol.numAtoms();
    if (info.numRings() == 0) return 0;

    const donors = try allocator.alloc(Donor, n_atoms);
    defer allocator.free(donors);
    const seen = try allocator.alloc(bool, n_atoms);
    defer allocator.free(seen);
    const is_cand = try allocator.alloc(bool, n_atoms);
    defer allocator.free(is_cand);
    const forced = try allocator.alloc(bool, n_atoms);
    defer allocator.free(forced);
    try forcedDummies(allocator, mol, info, forced);
    @memset(donors, .none);
    @memset(seen, false);
    @memset(is_cand, false);

    // Rings made entirely of eligible atoms (and not entirely of dummies).
    var cand_atoms: std.ArrayList([]const AtomIdx) = .empty;
    defer cand_atoms.deinit(allocator);
    var cand_bonds: std.ArrayList([]const BondIdx) = .empty;
    defer cand_bonds.deinit(allocator);
    for (info.atom_rings, info.bond_rings) |ring, bring| {
        if (rules.min_ring_size != 0 and ring.len < rules.min_ring_size) continue;
        if (rules.max_ring_size != 0 and ring.len > rules.max_ring_size) continue;
        var all_ok = true;
        var all_dummy = true;
        // A dative or zero-order bond is not part of a conjugated ring; a
        // query bond can be (`Bond.query`).
        for (bring) |bi| {
            const b = mol.bonds.items[bi];
            switch (b.order) {
                .dative => all_ok = false,
                .zero => if (b.query == .none) {
                    all_ok = false;
                },
                else => {},
            }
        }
        for (ring) |a| {
            if (mol.atoms.items[a].atomic_num != 0) all_dummy = false;
            if (!seen[a]) {
                seen[a] = true;
                donors[a] = donorType(mol, info, forced, a, !rules.mdl);
                // In a large ring an ether oxygen or thioether sulfur does
                // not hold the ring planar enough to share its lone pair.
                // (RDKit applies this to the first ring it meets the atom
                // in; the smallest ring is the order-independent reading.)
                if (donors[a] == .two and info.minAtomRingSize(a) >= 9) {
                    const atom = mol.atoms.items[a];
                    if ((atom.atomic_num == 8 or atom.atomic_num == 16) and
                        mol.degree(a) == 2 and atom.formal_charge == 0)
                    {
                        var multiple = false;
                        for (mol.bondsOf(a)) |bi| {
                            const o = mol.bonds.items[bi].order;
                            if (o == .double or o == .triple) multiple = true;
                        }
                        if (!multiple) donors[a] = .none;
                    }
                }
                is_cand[a] = isCandidate(mol, info, a, donors[a], rules.mdl);
                if (rules.barred) |barred| is_cand[a] = is_cand[a] and !barred[a];
            }
            if (!is_cand[a]) all_ok = false;
        }
        if (all_ok and !all_dummy) {
            try cand_atoms.append(allocator, ring);
            try cand_bonds.append(allocator, bring);
        }
    }
    const n_rings = cand_atoms.items.len;
    if (n_rings == 0) return 0;

    // Two rings are fused when they share exactly one bond.
    var pairs: std.ArrayList([2]u32) = .empty;
    defer pairs.deinit(allocator);
    {
        // Index rings by bond to avoid comparing every pair.
        var by_bond: std.AutoHashMapUnmanaged(BondIdx, std.ArrayList(u32)) = .empty;
        defer {
            var it = by_bond.valueIterator();
            while (it.next()) |list| list.deinit(allocator);
            by_bond.deinit(allocator);
        }
        for (cand_bonds.items, 0..) |bring, r| {
            if (!rules.fused or bring.len > max_fused_ring_size) continue;
            for (bring) |b| {
                const gop = try by_bond.getOrPut(allocator, b);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(allocator, @intCast(r));
            }
        }
        var shared: std.AutoHashMapUnmanaged([2]u32, u32) = .empty;
        defer shared.deinit(allocator);
        var it = by_bond.valueIterator();
        while (it.next()) |list| {
            for (list.items, 0..) |r1, i| {
                for (list.items[i + 1 ..]) |r2| {
                    const key: [2]u32 = if (r1 < r2) .{ r1, r2 } else .{ r2, r1 };
                    const gop = try shared.getOrPut(allocator, key);
                    if (!gop.found_existing) gop.value_ptr.* = 0;
                    gop.value_ptr.* += 1;
                }
            }
        }
        var sit = shared.iterator();
        while (sit.next()) |entry| {
            if (entry.value_ptr.* == 1) try pairs.append(allocator, entry.key_ptr.*);
        }
        // Hash map order is arbitrary; sort so the search order is stable.
        const lessThan = struct {
            fn f(_: void, a: [2]u32, b: [2]u32) bool {
                return if (a[0] != b[0]) a[0] < b[0] else a[1] < b[1];
            }
        }.f;
        std.mem.sort([2]u32, pairs.items, {}, lessThan);
    }
    const nbr_start = try allocator.alloc(u32, n_rings + 1);
    defer allocator.free(nbr_start);
    @memset(nbr_start, 0);
    for (pairs.items) |p| {
        nbr_start[p[0] + 1] += 1;
        nbr_start[p[1] + 1] += 1;
    }
    for (1..nbr_start.len) |k| nbr_start[k] += nbr_start[k - 1];
    const nbrs = try allocator.alloc(u32, pairs.items.len * 2);
    defer allocator.free(nbrs);
    const fill = try allocator.dupe(u32, nbr_start[0..n_rings]);
    defer allocator.free(fill);
    for (pairs.items) |p| {
        nbrs[fill[p[0]]] = p[1];
        fill[p[0]] += 1;
        nbrs[fill[p[1]]] = p[0];
        fill[p[1]] += 1;
    }

    const in_system = try allocator.alloc(u8, n_atoms);
    defer allocator.free(in_system);
    const bond_count = try allocator.alloc(u8, mol.numBonds());
    defer allocator.free(bond_count);
    @memset(bond_count, 0);
    const bond_done = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(bond_done);
    @memset(bond_done, false);
    @memset(in_system, 0);
    const reached = try allocator.alloc(bool, n_rings);
    defer allocator.free(reached);
    @memset(reached, false);

    var search: Search = .{
        .allocator = allocator,
        .min_atoms = rules.min_system_atoms,
        .mol = mol,
        .atom_rings = cand_atoms.items,
        .bond_rings = cand_bonds.items,
        .nbr_start = nbr_start,
        .nbrs = nbrs,
        .donors = donors,
        .in_system = in_system,
        .bond_count = bond_count,
        .bond_done = bond_done,
        .reached = reached,
    };
    defer search.frontier.deinit(allocator);

    // Process each connected group of fused rings.
    const grouped = try allocator.alloc(bool, n_rings);
    defer allocator.free(grouped);
    @memset(grouped, false);
    var group: std.ArrayList(u32) = .empty;
    defer group.deinit(allocator);
    for (0..n_rings) |seed| {
        if (grouped[seed]) continue;
        group.clearRetainingCapacity();
        grouped[seed] = true;
        try group.append(allocator, @intCast(seed));
        var head: usize = 0;
        while (head < group.items.len) : (head += 1) {
            const r = group.items[head];
            for (nbrs[nbr_start[r]..nbr_start[r + 1]]) |nbr| {
                if (grouped[nbr]) continue;
                grouped[nbr] = true;
                try group.append(allocator, nbr);
            }
        }
        std.mem.sort(u32, group.items, {}, std.sort.asc(u32));
        try search.processGroup(group.items);
    }
    return search.n_done;
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;
const valence = @import("valence.zig");

/// Parses, kekulizes and re-perceives; returns the number of aromatic atoms.
fn aromaticAtoms(smiles: []const u8) !u32 {
    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    try valence.update(&m, true, null);
    var info = try rings_mod.find(testing.allocator, &m);
    defer info.deinit();
    try kekulize_mod.kekulize(testing.allocator, &m, &info);
    try valence.update(&m, true, null);
    valence.assignRadicals(&m);
    _ = try perceive(testing.allocator, &m, &info);
    var n: u32 = 0;
    for (m.atoms.items) |a| n += @intFromBool(a.is_aromatic);
    return n;
}

test "simple aromatic rings" {
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=CC=CC=C1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("c1ccccc1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("c1ccncc1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("C1=CNC=C1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("c1ccoc1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("c1ccsc1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("c1cnc[nH]1"));
}

test "non-aromatic rings" {
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("C1CCCCC1"));
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("C1=CC=CC1"));
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("C1=CC=C1"));
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("C1=CC=CC=CC=C1"));
    // Quinone: the exocyclic oxygens take the electrons.
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("O=C1C=CC(=O)C=C1"));
}

test "fused systems" {
    try testing.expectEqual(@as(u32, 10), try aromaticAtoms("C1=CC=C2C=CC=CC2=C1"));
    try testing.expectEqual(@as(u32, 9), try aromaticAtoms("C1=CC=C2NC=CC2=C1"));
    // Azulene is aromatic only as the fused 10-electron system.
    try testing.expectEqual(@as(u32, 10), try aromaticAtoms("C1=CC2=CC=CC=CC2=C1"));
    try testing.expectEqual(@as(u32, 14), try aromaticAtoms("c1ccc2cc3ccccc3cc2c1"));
}

test "heteroaromatic carbonyls and charges" {
    // 2-pyridone and pyrimidinone keep aromaticity in RDKit's model.
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("O=C1C=CC=CN1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("[cH-]1cccc1"));
    try testing.expectEqual(@as(u32, 7), try aromaticAtoms("[cH+]1cccccc1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("c1cc[n+]([O-])cc1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("c1cc[nH+]cc1"));
}

test "a cumulated ring carbon bound to a metal is not aromatic" {
    // The dative bonds do not hide the carbon's two double bonds; as an
    // aromatic ring it would gain a hydrogen and could not be kekulized
    // when read again.
    const root = @import("root.zig");
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "[Ru]7891([CH]2=[CH]7[CH]8=C9=[CH]12)", .{});
    defer m.deinit();
    for (m.atoms.items) |atom| try testing.expect(!atom.is_aromatic);
    const text = try root.writeSmiles(a, &m, .{});
    defer a.free(text);
    var again = try root.parseSmiles(a, text, .{});
    defer again.deinit();
    try testing.expectEqual(m.numAtoms(), again.numAtoms());
}

test "aromaticity survives a kekulize round trip" {
    try testing.expectEqual(@as(u32, 9), try aromaticAtoms("Cn1cnc2c1c(=O)n(C)c(=O)n2C"));
}

test "dummy atoms give one or two electrons, whichever fits" {
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=*C=CC=C1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("C1=CC=C*1"));
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("C1=CC=CC=C*1"));
    // The same ring whichever way its Kekule structure is written: the
    // aromatic form `c1cc**c1` does not say where the double bonds were.
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=CC=C*=*1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=CC=C**1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=*C=*C=C1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("C1=C*C=C*1"));
    try testing.expectEqual(@as(u32, 6), try aromaticAtoms("c1c*c*c1"));
    try testing.expectEqual(@as(u32, 14), try aromaticAtoms("c1ccc2*c3ccccc3*c2c1"));
    // A dummy the ring cannot do without gives one electron: with nine
    // carbons, each with a double bond, it has one in every Kekule structure.
    // The lactam ring next to it would need two from it to be aromatic.
    try testing.expectEqual(@as(u32, 10), try aromaticAtoms("c1cc2cccc3c2*(c1)C(=O)N3"));
    try testing.expectEqual(@as(u32, 10), try aromaticAtoms("C1=CC2=CC=CC3=C2*(=C1)C(=O)N3"));
    // With a second dummy that can take the double bond instead, it is
    // free, wherever the double bond is in the structure at hand.
    try testing.expectEqual(@as(u32, 12), try aromaticAtoms("c1cc2cc*c3c2*(c1)C(=O)N3"));
    try testing.expectEqual(@as(u32, 12), try aromaticAtoms("C1=CC2=CC=*C3=C2*(=C1)C(=O)N3"));
    // Not a ring of dummies alone, and not a dummy with two multiple bonds.
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("*1*****1"));
    try testing.expectEqual(@as(u32, 0), try aromaticAtoms("O=*1(=O)C=CC=C1"));
    try testing.expectEqual(@as(u32, 5), try aromaticAtoms("C=*1C=CC=C1"));
}

test "large fused system with a ring that is never aromatic" {
    // A 12 x 12 graphene flake with a cyclopentadienone fused to one corner
    // (scripts/stress.py, flake_fluorenone). The five-ring keeps the search
    // going until combinations of four rings have made everything else
    // aromatic; going through all combinations of 145 rings takes minutes.
    const smiles =
        "c12c(c3cc4cc5cc6cc7cc8cc9cc%10cc%11cc%12cc%13ccc%14c%15c%13c%13c%12c%12c%11c%11c%10c%10c9c" ++
        "9c8c8c7c7c6c6c5c5c4c4c3c(c1)c1ccc3c%16c1c4c1c5c4c6c5c7c6c8c7c9c8c%10c9c%11c%10c%12c%11c%13" ++
        "c%12c%15c(cc%14)c%13c%14c%12c%12c%11c%11c%10c%10c9c9c8c8c7c7c6c6c5c5c4c4c1c%16c1c%15c3ccc3" ++
        "c%15c%15c%16c1c4c1c5c4c6c5c7c6c8c7c9c8c%10c9c%11c%10c%12c%11c%14c(cc%13)c%12c%13c%11c%11c%" ++
        "10c%10c9c9c8c8c7c7c6c6c5c5c4c4c1c%16c1c%14c%15c%15c3ccc3c%15c%15c%14c%14c%16c1c4c1c5c4c6c5" ++
        "c7c6c8c7c9c8c%10c9c%11c%10c%13c(cc%12)c%11c%12c%10c%10c9c9c8c8c7c7c6c6c5c5c4c4c1c%16c1c%13" ++
        "c%14c%14c%15c%15c3ccc3c%15c%15c%14c%14c%13c%13c%16c1c4c1c5c4c6c5c7c6c8c7c9c8c%10c9c%12c(cc" ++
        "%11)c%10c%11c9c9c8c8c7c7c6c6c5c5c4c4c1c%16c1c%12c%13c%13c%14c%14c%15c%15c3ccc3c%15c%15c%14" ++
        "c%14c%13c%13c%12c%12c%16c1c4c1c5c4c6c5c7c6c8c7c9c8c%11c(cc%10)c9c%10c8c8c7c7c6c6c5c5c4c4c1" ++
        "c%16c(cc%12cc%13cc%14cc%15cc3)cc4cc5cc6cc7cc8cc%10ccc9)cC(=O)c2";
    try testing.expectEqual(@as(u32, 339), try aromaticAtoms(smiles));
}
