//! The potential stereo atoms of RDKit's new stereo perception
//! (`Chirality::findPotentialStereo` in `FindStereo.cpp` with `cleanIt`
//! false and `flagPossible` true, what `FindMolChiralCenters(...,
//! useLegacyImplementation=False)` reports), for the descriptors that are
//! defined on it: RDKit's `SPS`.
//!
//! This is not zchem's stereo perception (`stereo.zig`), which decides
//! which marks are real and never changes because of this module. RDKit's
//! new perception flags more atoms: centres that are stereogenic only
//! together with another atom of a ring (1,4-disubstituted cyclohexanes,
//! the CH and the substituted bridgeheads of an adamantane, the fusion
//! atoms of a decalin), and every unspecified candidate counts as different
//! from all others while the ranks are refined.
//!
//! The port follows `runCleanup`, `initAtomInfo`, `initBondInfo`,
//! `flagRingStereo`, `updateAtoms`, `updateBonds` and
//! `areStereobondControllingAtomsDupes` function by function, on the ring
//! set RDKit uses (`relevant_cycles`). Differences, all so that the result
//! does not depend on the atom order:
//! - The ranks are the classes of a colour refinement (no tie breaking) on
//!   RDKit's invariants (map number of a dummy, degree, isotope, element,
//!   charge, stereo state; bond symbols); only their equality and order
//!   are used, as in RDKit.
//! - A specified centre starts in one state for all ("specified") and gets
//!   its parity relative to the ranks in the first update; RDKit starts it
//!   with its parity relative to the atom indices, which can split two
//!   equivalent centres in the first ranking. Specified double bonds
//!   likewise start with one symbol, not cis/trans by index.
//! - A parity that the ranks cannot settle (two neighbours with one rank
//!   through a ring-stereo bond) leaves the state unchanged.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const relevant_cycles = @import("relevant_cycles.zig");
const stereo = @import("stereo.zig");
const canon = @import("canon.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Set = relevant_cycles.Set;

const no_atom = std.math.maxInt(u32);

/// `AtomCompareState`, plus `specified` for the starting state.
const State = enum(u32) { none, unknown, possible, ccw, cw, stereo, specified };

fn stateCode(s: State, discriminator: u32) u64 {
    return (@as(u64, @backingInt(s)) << 32) | discriminator;
}

const AtomType = enum { tetrahedral, other };

const Perception = struct {
    allocator: Allocator,
    mol: *const Mol,
    set: *const Set,
    conjugated: []const bool,
    /// Ring indices of each atom, ascending (CSR).
    ring_start: []u32,
    ring_list: []u32,
    /// Smallest relevant ring through each bond (0: none).
    bond_min_ring: []u32,

    known_atoms: []bool,
    possible_atoms: []bool,
    fixed_atoms: []bool,
    atom_type: []AtomType,
    state: []u64,

    known_bonds: []bool,
    possible_bonds: []bool,
    fixed_bonds: []bool,
    /// Whether `getStereoInfo(bond)` gives a double-bond or atropisomer item.
    bond_item: []bool,
    labels: []std.ArrayList(u8),

    ring_stereo_atoms: []u32,
    ring_stereo_bonds: []u32,
    ranks: []u32,
    /// Atoms reported in the last round.
    reported: []bool,

    fn atomRings(self: *const Perception, atom: AtomIdx) []const u32 {
        return self.ring_list[self.ring_start[atom]..self.ring_start[atom + 1]];
    }
};

// ---------------------------------------------------------------------------
// Candidates (`detail::isAtomPotentialStereoAtom`, `isBondPotentialStereoBond`)

fn bondAffectsAtomChirality(b: mol_mod.Bond, atom: AtomIdx) bool {
    return !(b.order == .zero or (b.order == .dative and b.begin == atom));
}

fn nonzeroDegree(mol: *const Mol, atom: AtomIdx) u32 {
    var n: u32 = 0;
    for (mol.bondsOf(atom)) |bi| n += @intFromBool(bondAffectsAtomChirality(mol.bonds.items[bi], atom));
    return n;
}

fn hasProtiumNeighbor(mol: *const Mol, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        const a = mol.atoms.items[mol.neighbor(atom, bi)];
        if (a.atomic_num == 1 and a.isotope == 0) return true;
    }
    return false;
}

/// `queryIsAtomBridgehead` on the relevant cycles.
fn isBridgehead(mol: *const Mol, set: *const Set, atom: AtomIdx) bool {
    if (mol.degree(atom) < 3) return false;
    var ring_bonds: [8]BondIdx = undefined;
    var n: usize = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (set.bond_ring_count[bi] == 0) continue;
        if (n == ring_bonds.len) return false;
        ring_bonds[n] = bi;
        n += 1;
    }
    if (n < 3) return false;
    var covered: [8]bool = @splat(false);
    for (set.bond_rings, 0..) |ring_i, i| {
        if (!containsAny(ring_i, ring_bonds[0..n])) continue;
        for (set.bond_rings[i + 1 ..]) |ring_j| {
            if (!containsAny(ring_j, ring_bonds[0..n])) continue;
            var shared: usize = 0;
            for (ring_i) |b| shared += @intFromBool(std.mem.indexOfScalar(BondIdx, ring_j, b) != null);
            if (shared < 2) continue;
            for (ring_bonds[0..n], 0..) |rb, k| {
                if (std.mem.indexOfScalar(BondIdx, ring_i, rb) != null or
                    std.mem.indexOfScalar(BondIdx, ring_j, rb) != null) covered[k] = true;
            }
        }
    }
    for (covered[0..n]) |c| {
        if (!c) return false;
    }
    return true;
}

fn containsAny(ring: []const BondIdx, bonds: []const BondIdx) bool {
    for (bonds) |b| {
        if (std.mem.indexOfScalar(BondIdx, ring, b) != null) return true;
    }
    return false;
}

fn isPotentialTetrahedral(p: *const Perception, atom: AtomIdx) bool {
    const mol = p.mol;
    const a = mol.atoms.items[atom];
    const nz = nonzeroDegree(mol, atom);
    const hs: u32 = a.totalHs();
    if (nz + hs > 4) return false;
    if (nz == 4) return true;
    if (nz <= 1) return false;
    const pnictogen = a.atomic_num == 15 or a.atomic_num == 33;
    if (nz < 3 and !pnictogen) return false;
    if (pnictogen) return true;
    if (nz != 3) return false;
    if (hs == 1) return !hasProtiumNeighbor(mol, atom);
    switch (a.atomic_num) {
        16, 34 => return a.explicit_valence == 4 or (a.explicit_valence == 3 and a.formal_charge == 1),
        7 => return stereo.isSp3(mol, p.conjugated, atom) and
            !stereo.hasConjugatedBond(mol, p.conjugated, atom) and
            (inRingOfSize3(p, atom) or isBridgehead(mol, p.set, atom)),
        else => return false,
    }
}

fn inRingOfSize3(p: *const Perception, atom: AtomIdx) bool {
    for (p.atomRings(atom)) |r| {
        if (p.set.atom_rings[r].len == 3) return true;
    }
    return false;
}

/// `isAtomPotentialNontetrahedralCenter` (RDKit allows non-tetrahedral
/// stereo by default); zchem has no non-tetrahedral marks, so only the
/// unspecified case applies.
fn isPotentialNontetrahedral(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    const tnz = nonzeroDegree(mol, atom) + a.totalHs();
    if (tnz > 6 or tnz < 2 or (a.atomic_num < 12 and a.atomic_num != 4)) return false;
    return a.chiral_tag == .none and tnz >= 4;
}

fn totalDegree(mol: *const Mol, atom: AtomIdx) u32 {
    return mol.degree(atom) + mol.atoms.items[atom].totalHs();
}

fn totalValence(a: mol_mod.Atom) i32 {
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    return @as(i32, a.explicit_valence) + implicit;
}

fn isPotentialStereoBond(p: *const Perception, bi: BondIdx) bool {
    const mol = p.mol;
    const b = mol.bonds.items[bi];
    if (b.order != .double or b.is_aromatic) return false;
    for ([2]AtomIdx{ b.begin, b.end }) |end| {
        const td = totalDegree(mol, end);
        if (td < 2 or td > 3) return false;
        var hs: u32 = mol.atoms.items[end].totalHs();
        for (mol.bondsOf(end)) |nb| hs += @intFromBool(mol.atoms.items[mol.neighbor(end, nb)].atomic_num == 1);
        if (hs >= 2) return false;
    }
    const m = p.bond_min_ring[bi];
    return m == 0 or m >= 8;
}

/// The controlling atoms of a double or atropisomer bond, two per end in
/// bond-list order, padded with `no_atom`; null when `getStereoInfo(bond)`
/// gives no item (a cumulated end, or neither kind of bond).
fn controllingAtoms(mol: *const Mol, bi: BondIdx) ?[4]u32 {
    const b = mol.bonds.items[bi];
    const is_double = b.order == .double and !b.is_aromatic;
    if (!is_double and b.atrop == .none) return null;
    var out: [4]u32 = @splat(no_atom);
    for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, e| {
        const deg = mol.degree(end);
        if (!is_double and (deg < 2 or deg > 3)) return null;
        var k: usize = 0;
        var other_double = false;
        for (mol.bondsOf(end)) |nb| {
            if (nb == bi) continue;
            const o = mol.bonds.items[nb];
            if (o.order == .double and !o.is_aromatic) other_double = true;
            if (k < 2) out[2 * e + k] = mol.neighbor(end, nb);
            k += 1;
        }
        if (is_double and other_double and deg == 2 and totalValence(mol.atoms.items[end]) == 4) return null;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Ranking

const Ranker = struct {
    fn labelLess(labels: []const std.ArrayList(u8), a: u32, b: u32) bool {
        return std.mem.order(u8, labels[a].items, labels[b].items) == .lt;
    }
};

fn baseKey(mol: *const Mol, atom: AtomIdx) [3]u64 {
    const a = mol.atoms.items[atom];
    const map: u64 = if (a.atomic_num == 0) a.atom_map else 0;
    const charge: u64 = @as(u8, @bitCast(a.formal_charge +% @as(i8, -128)));
    return .{ map, mol.degree(atom), (@as(u64, a.isotope) << 40) | (@as(u64, a.atomic_num) << 8) | charge };
}

/// Colour refinement to a stable partition; `ranks[i]` is the class of atom i.
fn updateRanks(p: *Perception) Allocator.Error!void {
    const allocator = p.allocator;
    const mol = p.mol;
    const n = mol.numAtoms();
    const nb = mol.numBonds();

    // Bond labels as ids.
    const bond_order = try allocator.alloc(u32, nb);
    defer allocator.free(bond_order);
    for (bond_order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, bond_order, @as([]const std.ArrayList(u8), p.labels), Ranker.labelLess);
    const label_id = try allocator.alloc(u32, nb);
    defer allocator.free(label_id);
    var next: u32 = 0;
    for (bond_order, 0..) |bi, k| {
        if (k > 0 and !std.mem.eql(u8, p.labels[bi].items, p.labels[bond_order[k - 1]].items)) next += 1;
        label_id[bi] = next;
    }

    const Key = struct { k: [4]u64 };
    const keys = try allocator.alloc(Key, n);
    defer allocator.free(keys);
    for (keys, 0..) |*k, i| {
        const base = baseKey(mol, @intCast(i));
        k.* = .{ .k = .{ base[0], base[1], base[2], p.state[i] } };
    }
    const order = try allocator.alloc(u32, n);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const KeyCtx = struct {
        keys: []const Key,
        fn less(ctx: @This(), a: u32, b: u32) bool {
            return std.mem.order(u64, &ctx.keys[a].k, &ctx.keys[b].k) == .lt;
        }
    };
    std.mem.sort(u32, order, KeyCtx{ .keys = keys }, KeyCtx.less);
    var n_classes: u32 = 0;
    for (order, 0..) |ai, k| {
        if (k > 0 and !std.mem.eql(u64, &keys[ai].k, &keys[order[k - 1]].k)) n_classes += 1;
        p.ranks[ai] = n_classes;
    }
    n_classes += 1;

    // Signatures: own class, then (label, neighbour class) sorted.
    var sig_start = try allocator.alloc(u32, n + 1);
    defer allocator.free(sig_start);
    sig_start[0] = 0;
    for (0..n) |i| sig_start[i + 1] = sig_start[i] + 1 + mol.degree(@intCast(i));
    const sigs = try allocator.alloc(u64, sig_start[n]);
    defer allocator.free(sigs);
    const SigCtx = struct {
        sigs: []const u64,
        start: []const u32,
        fn less(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.sigs[ctx.start[a]..ctx.start[a + 1]];
            const sb = ctx.sigs[ctx.start[b]..ctx.start[b + 1]];
            return std.mem.order(u64, sa, sb) == .lt;
        }
    };
    while (true) {
        for (0..n) |i| {
            const s = sigs[sig_start[i]..sig_start[i + 1]];
            s[0] = p.ranks[i];
            for (mol.bondsOf(@intCast(i)), 1..) |bi, k| {
                s[k] = (@as(u64, label_id[bi]) << 32) | p.ranks[mol.neighbor(@intCast(i), bi)];
            }
            std.mem.sort(u64, s[1..], {}, std.sort.asc(u64));
        }
        const ctx: SigCtx = .{ .sigs = sigs, .start = sig_start };
        std.mem.sort(u32, order, ctx, SigCtx.less);
        var count: u32 = 0;
        for (order, 0..) |ai, k| {
            if (k > 0 and ctx.less(order[k - 1], ai)) count += 1;
            p.ranks[ai] = count;
        }
        count += 1;
        if (count == n_classes) break;
        n_classes = count;
    }
}

// ---------------------------------------------------------------------------
// The cleanup rounds

fn bondSymbol(b: mol_mod.Bond) u8 {
    if (b.is_aromatic) return ':';
    return switch (b.order) {
        .single => '-',
        .double => '=',
        .triple => '#',
        .aromatic => ':',
        else => '?',
    };
}

fn resetLabel(p: *Perception, bi: BondIdx) Allocator.Error!void {
    const l = &p.labels[bi];
    l.clearRetainingCapacity();
    try l.append(p.allocator, bondSymbol(p.mol.bonds.items[bi]));
    // RDKit's symbol does not tell a dative from a zero-order bond; its
    // bond type, compared next, does.
    try l.append(p.allocator, @backingInt(p.mol.bonds.items[bi].order));
}

fn appendLabel(p: *Perception, bi: BondIdx, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
    var buf: [32]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
    try p.labels[bi].appendSlice(p.allocator, text);
}

fn isKnownOrPossibleAtom(p: *const Perception, atom: u32) bool {
    return p.known_atoms[atom] or p.possible_atoms[atom];
}

fn isKnownOrPossibleBond(p: *const Perception, bi: u32) bool {
    return p.known_bonds[bi] or p.possible_bonds[bi];
}

fn flagRingStereo(p: *Perception) Allocator.Error!void {
    const mol = p.mol;
    const in_ring = try p.allocator.alloc(bool, mol.numAtoms());
    defer p.allocator.free(in_ring);
    for (p.set.atom_rings, p.set.bond_rings) |aring, bring| {
        const sz = aring.len;
        const half_size = sz / 2 + sz % 2;
        var n_here: u32 = 0;
        @memset(in_ring, false);
        for (aring, 0..) |aidx, ai| {
            if (!isKnownOrPossibleAtom(p, aidx)) continue;
            for ([_]usize{ 2, 3 }) |divisor| {
                if (sz % divisor != 0) continue;
                const inc = sz / divisor;
                var by_bond: u32 = 0;
                var by_atom: u32 = 0;
                var step = inc;
                while (step < sz) : (step += inc) {
                    const other = aring[(ai + step) % sz];
                    for (mol.bondsOf(other)) |bi| {
                        if (isKnownOrPossibleBond(p, bi) and std.mem.indexOfScalar(BondIdx, bring, bi) == null) {
                            by_bond += 1;
                            break;
                        }
                    }
                    if (by_bond == 0 and isKnownOrPossibleAtom(p, other)) by_atom += 1;
                }
                if (by_bond == divisor - 1 or by_atom == divisor - 1) {
                    n_here += 1 + by_bond;
                    var k: usize = 0;
                    while (k < sz) : (k += inc) in_ring[aring[(ai + k) % sz]] = true;
                }
            }
            if (p.set.atom_ring_count[aidx] > 1) {
                var prev = aidx;
                for (1..half_size + 1) |step| {
                    const other = aring[(ai + step) % sz];
                    const bnd = mol.bondBetween(prev, other) orelse break;
                    if (p.set.bond_ring_count[bnd] < 2) break;
                    if (isKnownOrPossibleAtom(p, other)) {
                        n_here += 2;
                        in_ring[aidx] = true;
                        in_ring[other] = true;
                        break;
                    }
                    prev = other;
                }
            }
        }
        if (n_here > 1) {
            for (aring) |aidx| {
                if (in_ring[aidx]) p.ring_stereo_atoms[aidx] += 1;
            }
            for (bring) |bi| p.ring_stereo_bonds[bi] += 1;
        }
    }
}

fn updateAtoms(p: *Perception) bool {
    const mol = p.mol;
    var again = false;
    for (0..mol.numAtoms()) |i| {
        const aidx: AtomIdx = @intCast(i);
        if (!isKnownOrPossibleAtom(p, aidx)) continue;
        if (p.fixed_atoms[aidx]) {
            p.reported[aidx] = true;
            continue;
        }
        var have_dupe = false;
        if (p.atom_type[aidx] == .tetrahedral) {
            var seen: [8]u32 = undefined;
            var n_seen: usize = 0;
            // RDKit visits the neighbours in index order.
            var nbrs: [8]AtomIdx = undefined;
            var n_nbrs: usize = 0;
            for (mol.bondsOf(aidx)) |bi| {
                if (n_nbrs == nbrs.len) break;
                nbrs[n_nbrs] = mol.neighbor(aidx, bi);
                n_nbrs += 1;
            }
            std.mem.sort(AtomIdx, nbrs[0..n_nbrs], {}, std.sort.asc(AtomIdx));
            for (nbrs[0..n_nbrs]) |nbr| {
                const rnk = p.ranks[nbr];
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], rnk) != null) {
                    if (p.ring_stereo_atoms[aidx] > 0) {
                        const bnd = mol.bondBetween(aidx, nbr);
                        if (bnd == null or p.ring_stereo_bonds[bnd.?] == 0) {
                            have_dupe = true;
                            break;
                        }
                    } else {
                        have_dupe = true;
                        break;
                    }
                } else {
                    seen[n_seen] = rnk;
                    n_seen += 1;
                }
            }
        }
        if (!have_dupe) {
            var acs = p.state[aidx];
            if (!p.possible_atoms[aidx]) {
                if (p.atom_type[aidx] == .tetrahedral) {
                    if (canon.atomParity(mol, p.ranks, aidx)) |parity| {
                        acs = stateCode(if (parity == 1) .ccw else .cw, 0);
                    }
                }
                p.fixed_atoms[aidx] = true;
            }
            if (p.state[aidx] != acs) {
                p.state[aidx] = acs;
                again = true;
            }
            p.reported[aidx] = true;
        } else {
            again = again or p.possible_atoms[aidx];
            p.possible_atoms[aidx] = false;
            p.state[aidx] = stateCode(.none, 0);
            if (p.ring_stereo_atoms[aidx] > 0) {
                p.ring_stereo_atoms[aidx] = 0;
                again = true;
                for (p.set.atom_rings, p.set.bond_rings) |aring, bring| {
                    var n_here: u32 = 0;
                    for (aring) |ra| {
                        p.fixed_atoms[ra] = false;
                        n_here += @intFromBool(p.ring_stereo_atoms[ra] > 0);
                    }
                    if (n_here <= 1) {
                        if (n_here == 1) {
                            for (aring) |ra| {
                                if (p.ring_stereo_atoms[ra] > 0) {
                                    p.ring_stereo_atoms[ra] -= 1;
                                    break;
                                }
                            }
                        }
                        for (bring) |rb| {
                            if (p.ring_stereo_bonds[rb] > 0) p.ring_stereo_bonds[rb] -= 1;
                        }
                    }
                }
            }
        }
    }
    return again;
}

fn controllingAtomsDupes(p: *const Perception, bi: BondIdx, c1: u32, c2: u32) bool {
    if (p.ranks[c1] != p.ranks[c2]) return false;
    const mol = p.mol;
    const b = mol.bonds.items[bi];
    const r1 = p.atomRings(c1);
    const r2 = p.atomRings(c2);
    var x: usize = 0;
    var y: usize = 0;
    while (x < r1.len and y < r2.len) {
        if (r1[x] < r2[y]) {
            x += 1;
            continue;
        } else if (r1[x] > r2[y]) {
            y += 1;
            continue;
        }
        const ring = p.set.atom_rings[r1[x]];
        x += 1;
        y += 1;
        if (ring.len % 2 == 1) continue;
        for ([2]AtomIdx{ b.begin, b.end }) |end| {
            const pos = std.mem.indexOfScalar(AtomIdx, ring, end) orelse continue;
            const opposite = ring[(pos + ring.len / 2) % ring.len];
            if (isKnownOrPossibleAtom(p, opposite)) return false;
            if (mol.degree(opposite) == 3) {
                for (mol.bondsOf(opposite)) |ob| {
                    const out_atom = mol.neighbor(opposite, ob);
                    if (std.mem.indexOfScalar(AtomIdx, ring, out_atom) == null and isKnownOrPossibleBond(p, ob)) return false;
                }
            }
        }
    }
    return true;
}

fn updateBonds(p: *Perception) Allocator.Error!bool {
    const mol = p.mol;
    var again = false;
    for (0..mol.numBonds()) |i| {
        const bi: BondIdx = @intCast(i);
        if (!isKnownOrPossibleBond(p, bi)) continue;
        if (!p.bond_item[bi]) continue;
        const ctrl = controllingAtoms(mol, bi).?;
        if ((ctrl[0] == no_atom and ctrl[1] == no_atom) or (ctrl[2] == no_atom and ctrl[3] == no_atom)) {
            p.fixed_bonds[bi] = true;
        }
        if (p.fixed_bonds[bi]) continue;
        var have_dupe = false;
        if (ctrl[0] != no_atom and ctrl[1] != no_atom and controllingAtomsDupes(p, bi, ctrl[0], ctrl[1])) have_dupe = true;
        if (ctrl[2] != no_atom and ctrl[3] != no_atom and controllingAtomsDupes(p, bi, ctrl[2], ctrl[3])) have_dupe = true;
        const b = mol.bonds.items[bi];
        if (!have_dupe) {
            const before = p.labels[bi].items.len;
            if (p.known_bonds[bi] and b.order == .double and b.stereo != .none) {
                // Specified: cis or trans relative to the higher-ranked
                // neighbour on each end.
                if (canon.bondDescriptor(mol, p.ranks, bi)) |d| {
                    try appendLabel(p, bi, "_{s}", .{if (d == 1) "cis" else "trans"});
                }
            } else if (p.known_bonds[bi] and b.order == .double) {
                try appendLabel(p, bi, "_unk", .{});
            }
            if (p.labels[bi].items.len != before) again = true;
            if (!p.possible_bonds[bi]) p.fixed_bonds[bi] = true;
        } else if (p.possible_bonds[bi]) {
            p.possible_bonds[bi] = false;
            try resetLabel(p, bi);
            again = true;
        }
    }
    return again;
}

/// Marks in `out` the atoms that RDKit's `FindPotentialStereo(mol)` reports
/// as tetrahedral stereo items (specified or not). `set` is the molecule's
/// relevant cycles; `known_bonds` marks double bonds RDKit sees as having
/// a configuration or an unknown one (`STEREOANY`), the others are tried
/// as possible ones. `mol` must be sanitized.
pub fn tetrahedralAtoms(allocator: Allocator, mol: *Mol, set: *const Set, known_bonds: []const bool, out: []bool) Allocator.Error!void {
    return tetrahedralAtomsWith(allocator, mol, set, known_bonds, .{}, out);
}

pub const Options = struct {
    /// RDKit's `getAllowNontetrahedralChirality()`, true by default: an
    /// unmarked atom of the third row or below with four or more
    /// neighbours and hydrogens is a candidate too, which makes the Si of
    /// `C[SiH2]CC` and every `[SiH3]` a "centre". False keeps the
    /// tetrahedral rules only.
    allow_nontetrahedral: bool = true,
};

/// `tetrahedralAtoms` with options.
pub fn tetrahedralAtomsWith(allocator: Allocator, mol: *Mol, set: *const Set, known_bonds: []const bool, options: Options, out: []bool) Allocator.Error!void {
    const n = mol.numAtoms();
    const nb = mol.numBonds();
    @memset(out, false);
    if (n == 0) return;

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const conjugated = try arena.alloc(bool, nb);
    stereo.findConjugatedBonds(mol, conjugated);

    // Ring membership lists.
    const ring_start = try arena.alloc(u32, n + 1);
    @memset(ring_start, 0);
    for (set.atom_rings) |r| {
        for (r) |a| ring_start[a + 1] += 1;
    }
    for (1..n + 1) |i| ring_start[i] += ring_start[i - 1];
    const ring_list = try arena.alloc(u32, ring_start[n]);
    const fill = try arena.dupe(u32, ring_start[0..n]);
    for (set.atom_rings, 0..) |r, ri| {
        for (r) |a| {
            ring_list[fill[a]] = @intCast(ri);
            fill[a] += 1;
        }
    }
    const bond_min_ring = try arena.alloc(u32, nb);
    @memset(bond_min_ring, 0);
    for (set.bond_rings) |r| {
        for (r) |b| {
            if (bond_min_ring[b] == 0 or r.len < bond_min_ring[b]) bond_min_ring[b] = @intCast(r.len);
        }
    }

    var p: Perception = .{
        .allocator = arena,
        .mol = mol,
        .set = set,
        .conjugated = conjugated,
        .ring_start = ring_start,
        .ring_list = ring_list,
        .bond_min_ring = bond_min_ring,
        .known_atoms = try arena.alloc(bool, n),
        .possible_atoms = try arena.alloc(bool, n),
        .fixed_atoms = try arena.alloc(bool, n),
        .atom_type = try arena.alloc(AtomType, n),
        .state = try arena.alloc(u64, n),
        .known_bonds = try arena.alloc(bool, nb),
        .possible_bonds = try arena.alloc(bool, nb),
        .fixed_bonds = try arena.alloc(bool, nb),
        .bond_item = try arena.alloc(bool, nb),
        .labels = try arena.alloc(std.ArrayList(u8), nb),
        .ring_stereo_atoms = try arena.alloc(u32, n),
        .ring_stereo_bonds = try arena.alloc(u32, nb),
        .ranks = try arena.alloc(u32, n),
        .reported = try arena.alloc(bool, n),
    };
    for (p.labels) |*l| l.* = .empty;
    @memset(p.known_atoms, false);
    @memset(p.possible_atoms, false);
    @memset(p.fixed_atoms, false);
    @memset(p.known_bonds, false);
    @memset(p.possible_bonds, false);
    @memset(p.fixed_bonds, false);
    @memset(p.ring_stereo_atoms, 0);
    @memset(p.ring_stereo_bonds, 0);

    // initAtomInfo
    for (0..n) |i| {
        const aidx: AtomIdx = @intCast(i);
        const a = mol.atoms.items[i];
        p.state[i] = stateCode(.none, 0);
        p.atom_type[i] = .tetrahedral;
        const tetrahedral = isPotentialTetrahedral(&p, aidx);
        const nontetrahedral = options.allow_nontetrahedral and isPotentialNontetrahedral(mol, aidx);
        if (!tetrahedral and !nontetrahedral) continue;
        if (a.chiral_tag != .none) {
            p.known_atoms[i] = true;
            p.state[i] = stateCode(.specified, 0);
        } else {
            if (nontetrahedral) {
                const td = totalDegree(mol, aidx);
                if (td == 5 or td == 6) p.atom_type[i] = .other;
            }
            p.possible_atoms[i] = true;
            p.state[i] = stateCode(.possible, aidx);
        }
    }

    // initBondInfo
    for (0..nb) |i| {
        const bi: BondIdx = @intCast(i);
        const b = mol.bonds.items[i];
        try resetLabel(&p, bi);
        p.bond_item[i] = controllingAtoms(mol, bi) != null;
        if (isPotentialStereoBond(&p, bi)) {
            if (known_bonds[i]) {
                p.known_bonds[i] = true;
                if (b.stereo != .none) {
                    try appendLabel(&p, bi, "_stereo", .{});
                } else {
                    try appendLabel(&p, bi, "_{d}", .{bi});
                }
            } else {
                p.possible_bonds[i] = true;
                try appendLabel(&p, bi, "_{d}", .{bi});
            }
        } else if (b.atrop != .none) {
            p.known_bonds[i] = true;
            try appendLabel(&p, bi, "_{s}", .{if (b.atrop == .cw) "atropcw" else "atropccw"});
        }
    }

    const orig_possible_atoms = try arena.dupe(bool, p.possible_atoms);
    const orig_possible_bonds = try arena.dupe(bool, p.possible_bonds);

    try flagRingStereo(&p);

    var again = true;
    while (again) {
        @memset(p.reported, false);
        try updateRanks(&p);
        again = updateAtoms(&p);
        again = (try updateBonds(&p)) or again;
    }

    if (!std.mem.eql(bool, p.possible_atoms, orig_possible_atoms) or
        !std.mem.eql(bool, p.possible_bonds, orig_possible_bonds))
    {
        @memcpy(p.possible_atoms, orig_possible_atoms);
        for (0..n) |i| {
            if (!p.fixed_atoms[i] and p.known_atoms[i]) {
                p.possible_atoms[i] = true;
                p.known_atoms[i] = false;
            }
            if (p.possible_atoms[i]) p.state[i] = stateCode(.possible, @intCast(i));
        }
        @memcpy(p.possible_bonds, orig_possible_bonds);
        for (0..nb) |i| {
            if (!p.fixed_bonds[i] and p.known_bonds[i]) {
                p.possible_bonds[i] = true;
                p.known_bonds[i] = false;
            }
            if (p.possible_bonds[i]) try appendLabel(&p, @intCast(i), "_{d}", .{i});
        }
        try flagRingStereo(&p);
        again = true;
        while (again) {
            @memset(p.reported, false);
            try updateRanks(&p);
            again = updateAtoms(&p);
            again = (try updateBonds(&p)) or again;
        }
    }

    for (out, p.reported, p.atom_type) |*o, r, t| o.* = r and t == .tetrahedral;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectCenters(smiles: []const u8, want: []const AtomIdx) !void {
    var mol = try parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    var set = try relevant_cycles.ofMol(testing.allocator, &mol);
    defer set.deinit();
    const known = try testing.allocator.alloc(bool, mol.numBonds());
    defer testing.allocator.free(known);
    for (known, mol.bonds.items) |*k, b| k.* = b.stereo != .none;
    const out = try testing.allocator.alloc(bool, mol.numAtoms());
    defer testing.allocator.free(out);
    try tetrahedralAtoms(testing.allocator, &mol, &set, known, out);
    var got: std.ArrayList(AtomIdx) = .empty;
    defer got.deinit(testing.allocator);
    for (out, 0..) |o, i| {
        if (o) try got.append(testing.allocator, @intCast(i));
    }
    try testing.expectEqualSlices(AtomIdx, want, got.items);
}

test "potential stereo atoms as RDKit's new perception finds them" {
    // The examples of `FindMolChiralCenters` with useLegacyImplementation=False.
    try expectCenters("C1CC(C)C(C)C(C)C1", &.{ 2, 4, 6 });
    try expectCenters("C1C[C@H](C)[C@H](C)[C@H](C)C1", &.{ 2, 4, 6 });
    try expectCenters("CC(C)C", &.{});
    try expectCenters("C[SiH2]CC", &.{1});
    try expectCenters("CC1CCC(C)CC1", &.{ 1, 4 });
    try expectCenters("C1CC2CCC1CC2", &.{ 2, 5 });
    try expectCenters("CC12CC3CC(CC(C3)C1)C2", &.{ 1, 3, 5, 7 });
    try expectCenters("OC1C2CC3CC1CC(O)(C3)C2", &.{ 1, 2, 4, 6, 8 });
    try expectCenters("CC1CC(C)C1", &.{ 1, 3 });
    try expectCenters("C1CCC2CCCCC2C1", &.{ 3, 8 });
    try expectCenters("C[S](=O)CC", &.{1});
}
