//! Stereoisomer enumeration (RDKit `EnumerateStereoisomers`,
//! `rdkit/Chem/EnumerateStereoisomers.py`).
//!
//! The molecule's potential stereo elements are found first: tetrahedral
//! centres and cis/trans double bonds, unmarked ones only by default. Every
//! combination of configurations of them is then built, cleaned up the way
//! a reader cleans up its input (`stereo.cleanup`: marks that turn out to
//! mean nothing in a combination go) and, by default, kept only if its
//! canonical SMILES has not been seen yet.
//!
//! An element is potential when the atom or bond could carry stereo
//! (`stereo.isPotentialCenter`, a double bond outside rings smaller than
//! eight with one or two substituents on each end) and its neighbours are
//! distinguishable, or tied only through rings (ring stereo such as
//! 1,4-dimethylcyclohexane), or tied through branches that themselves hold
//! stereo (the middle carbon of 2,3,4-trihydroxyglutaric acid, which is a
//! centre in some combinations and not in others). The list is generous on
//! purpose: a candidate that is no stereo element at all only produces
//! duplicates, which the clean-up and the canonical SMILES remove.
//!
//! Bridgeheads of a small cage (`cage_locks.zig`) are one element: setting
//! them one by one would make combinations no cage can have (a cubane
//! carboxamide would give 12 isomers instead of one). Unmarked, the cage is
//! set as a whole, both ways; with a mark on one of its bridgeheads the
//! others follow it.
//!
//! Enhanced stereo groups: with `only_unassigned`, each OR or AND group is
//! one more element whose two settings are the group as drawn and the group
//! inverted (RDKit's `_StereoGroupFlipper`). The isomers have no groups.
//!
//! Unlike RDKit, which yields isomers in an order that depends on the
//! molecule's atom order and, past `max_isomers`, picks a random subset,
//! zchem orders the elements and their settings canonically: the isomers
//! (and the subset kept when there are more than `max_isomers`) do not
//! depend on how the molecule was written. They are returned sorted by
//! canonical SMILES. No 3D embedding check (`tryEmbedding`) is made.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const stereo = @import("stereo.zig");
const canon = @import("canon.zig");
const smiles_writer = @import("smiles_writer.zig");
const cage_locks = @import("cage_locks.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Error = error{
    /// More elements than can be enumerated (over 62) with no limit set.
    TooManyStereoElements,
} || Allocator.Error;

/// Options, with RDKit's defaults.
pub const Options = struct {
    /// Leave the configurations the molecule already has alone, except
    /// those of OR and AND stereo groups (`onlyUnassigned`). When false,
    /// every stereo element is enumerated and groups are ignored.
    only_unassigned: bool = true,
    /// Drop isomers whose canonical SMILES was already produced (`unique`).
    unique: bool = true,
    /// Stop after this many isomers; 0 for no limit (`maxIsomers`).
    max_isomers: u32 = 1024,
};

/// What `enumerate` returns: molecules and their canonical SMILES, sorted by
/// the SMILES.
pub const Result = struct {
    allocator: Allocator,
    mols: []Mol,
    smiles: [][]u8,

    pub fn deinit(self: *Result) void {
        for (self.mols) |*m| m.deinit();
        for (self.smiles) |s| self.allocator.free(s);
        self.allocator.free(self.mols);
        self.allocator.free(self.smiles);
        self.* = undefined;
    }

    pub fn len(self: *const Result) usize {
        return self.mols.len;
    }
};

/// A stereo element whose configuration is enumerated.
const Element = union(enum) {
    atom: AtomIdx,
    bond: BondIdx,
    /// Index into `Mol.stereo_groups`.
    group: usize,
    /// Index into `Found.cages`: locked bridgeheads, set together.
    cage: usize,
};

/// Bridgeheads of a cage that only invert together (`cage_locks.zig`):
/// the setting of `atoms[0]` (the lowest ranked) fixes the others.
const Cage = struct {
    /// Members to set; the first is the lowest ranked.
    atoms: []AtomIdx,
    /// Each member's variable relative to the first.
    offset: []u1,
};

/// An upper bound on the number of stereoisomers: two to the power of the
/// number of elements enumerated (`GetStereoisomerCount`).
pub fn count(allocator: Allocator, mol: *const Mol, options: Options) Allocator.Error!u64 {
    var work = try mol.clone(allocator);
    defer work.deinit();
    var found = try findElements(allocator, &work, options);
    defer found.deinit(allocator);
    if (found.elements.len >= 64) return std.math.maxInt(u64);
    return @as(u64, 1) << @intCast(found.elements.len);
}

/// The stereoisomers of a sanitized molecule; see the module documentation.
/// A molecule without stereo elements gives a copy of itself.
pub fn enumerate(allocator: Allocator, mol: *const Mol, options: Options) Error!Result {
    var work = try mol.clone(allocator);
    defer work.deinit();
    var found = try findElements(allocator, &work, options);
    defer found.deinit(allocator);
    const elements = found.elements;
    const rank = found.rank;

    var mols: std.ArrayList(Mol) = .empty;
    var names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (mols.items) |*m| m.deinit();
        for (names.items) |s| allocator.free(s);
        mols.deinit(allocator);
        names.deinit(allocator);
    }

    if (elements.len == 0) {
        // Room first, so that nothing fails once the lists own the two.
        try mols.ensureUnusedCapacity(allocator, 1);
        try names.ensureUnusedCapacity(allocator, 1);
        {
            var copy = try mol.clone(allocator);
            errdefer copy.deinit();
            const text = try smiles_writer.write(allocator, &copy, .{});
            mols.appendAssumeCapacity(copy);
            names.appendAssumeCapacity(text);
        }
        return finish(allocator, &mols, &names);
    }
    if (elements.len > 62 and options.max_isomers == 0) return error.TooManyStereoElements;
    const n_bits: u6 = @intCast(@min(elements.len, 62));
    const total: u64 = @as(u64, 1) << n_bits;

    // The original marks of the group members, for the group elements.
    const original = try allocator.alloc(mol_mod.ChiralTag, work.numAtoms());
    defer allocator.free(original);
    for (work.atoms.items, original) |a, *o| o.* = a.chiral_tag;

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(allocator);

    // Each setting is made in `scratch`, dropped before the next; an
    // isomer that is kept is copied to `allocator`.
    var scratch_state = std.heap.ArenaAllocator.init(allocator);
    defer scratch_state.deinit();
    var bits: u64 = 0;
    while (bits < total) : (bits += 1) {
        _ = scratch_state.reset(.retain_capacity);
        const scratch = scratch_state.allocator();
        var iso = try work.clone(scratch);
        for (elements, 0..) |e, i| {
            // Elements past the 62nd keep their first setting.
            const flag = i < n_bits and (bits >> @intCast(i)) & 1 == 1;
            switch (e) {
                .atom => |a| {
                    // Parity 1 or 2 relative to the canonically ranked
                    // neighbours, so that a setting means the same whatever
                    // the atom order.
                    const want: u8 = if (flag) 1 else 2;
                    iso.atoms.items[a].chiral_tag = .ccw;
                    if (canon.atomParity(&iso, rank, a) != want) iso.atoms.items[a].chiral_tag = .cw;
                },
                .bond => |bi| {
                    const b = &iso.bonds.items[bi];
                    b.stereo_atoms = .{
                        topSubstituent(&iso, rank, b.begin, bi),
                        topSubstituent(&iso, rank, b.end, bi),
                    };
                    b.stereo = if (flag) .cis else .trans;
                },
                .group => |g| {
                    const members = work.stereo_groups.items[g].atoms;
                    for (members) |a| {
                        iso.atoms.items[a].chiral_tag = if (flag) original[a] else original[a].flipped();
                    }
                    // The atropisomer bonds the group holds (`iso` starts
                    // from the original marks).
                    if (!flag) {
                        for (iso.bonds.items) |*b| {
                            if (b.atrop == .none) continue;
                            if (std.mem.indexOfScalar(AtomIdx, members, b.begin) != null or
                                std.mem.indexOfScalar(AtomIdx, members, b.end) != null) b.atrop = b.atrop.flipped();
                        }
                    }
                },
                .cage => |k| {
                    // The first member as an atom element would be set; the
                    // others follow it.
                    const cage = found.cages[k];
                    const first = cage.atoms[0];
                    const want: u8 = if (flag) 1 else 2;
                    iso.atoms.items[first].chiral_tag = .ccw;
                    if (canon.atomParity(&iso, rank, first) != want) iso.atoms.items[first].chiral_tag = .cw;
                    const value = cage_locks.variable(iso.atoms.items[first].chiral_tag).?;
                    for (cage.atoms, cage.offset) |a, o| {
                        iso.atoms.items[a].chiral_tag = if (value ^ o == 1) .cw else .ccw;
                    }
                },
            }
        }
        iso.clearStereoGroups();
        try stereo.cleanup(scratch, &iso);
        const scratch_text = try smiles_writer.write(scratch, &iso, .{});
        try names.ensureUnusedCapacity(allocator, 1);
        try mols.ensureUnusedCapacity(allocator, 1);
        if (options.unique) {
            try seen.ensureUnusedCapacity(allocator, 1);
            if (seen.contains(scratch_text)) continue;
        }
        const text = try allocator.dupe(u8, scratch_text);
        errdefer allocator.free(text);
        const kept = try iso.clone(allocator);
        // Capacity was reserved above: nothing below fails.
        if (options.unique) seen.putAssumeCapacity(text, {});
        names.appendAssumeCapacity(text);
        mols.appendAssumeCapacity(kept);
        if (options.max_isomers != 0 and mols.items.len >= options.max_isomers) break;
    }
    return finish(allocator, &mols, &names);
}

fn finish(allocator: Allocator, mols: *std.ArrayList(Mol), names: *std.ArrayList([]u8)) Allocator.Error!Result {
    const Pair = struct { mol: Mol, smiles: []u8 };
    const pairs = try allocator.alloc(Pair, mols.items.len);
    defer allocator.free(pairs);
    for (pairs, mols.items, names.items) |*p, m, s| p.* = .{ .mol = m, .smiles = s };
    std.mem.sort(Pair, pairs, {}, struct {
        fn lessThan(_: void, x: Pair, y: Pair) bool {
            return std.mem.order(u8, x.smiles, y.smiles) == .lt;
        }
    }.lessThan);
    for (pairs, mols.items, names.items) |p, *m, *s| {
        m.* = p.mol;
        s.* = p.smiles;
    }
    const out_mols = try mols.toOwnedSlice(allocator);
    // The caller's lists are empty from here on.
    errdefer {
        for (out_mols) |*m| m.deinit();
        allocator.free(out_mols);
    }
    const out_names = try names.toOwnedSlice(allocator);
    return .{ .allocator = allocator, .mols = out_mols, .smiles = out_names };
}

/// The highest-ranked neighbour of `atom` other than across `skip`.
fn topSubstituent(mol: *const Mol, rank: []const u32, atom: AtomIdx, skip: BondIdx) AtomIdx {
    var best: ?AtomIdx = null;
    for (mol.bondsOf(atom)) |bi| {
        if (bi == skip) continue;
        const nbr = mol.neighbor(atom, bi);
        if (best == null or rank[nbr] > rank[best.?]) best = nbr;
    }
    return best.?;
}

const Found = struct {
    elements: []Element,
    /// Canonical ranks (ties broken) of the molecule as given.
    rank: []u32,
    cages: []Cage,

    fn deinit(self: *Found, allocator: Allocator) void {
        for (self.cages) |c| {
            allocator.free(c.atoms);
            allocator.free(c.offset);
        }
        allocator.free(self.cages);
        allocator.free(self.elements);
        allocator.free(self.rank);
    }
};

/// The stereo elements to enumerate, in canonical order: atoms by rank,
/// then double bonds by the ranks of their ends, then stereo groups by the
/// rank of their first member.
fn findElements(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!Found {
    const n_atoms = mol.numAtoms();
    const info = try mol.ringInfo();
    const class = try canon.rankAtoms(allocator, mol, info, .{ .break_ties = false, .aromatic_charges = true });
    defer allocator.free(class);
    const rank = try canon.rankAtoms(allocator, mol, info, .{});
    errdefer allocator.free(rank);
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);

    // Accepted elements, and candidates waiting for stereo in a branch.
    const atom_ok = try allocator.alloc(bool, n_atoms);
    defer allocator.free(atom_ok);
    const atom_waiting = try allocator.alloc(bool, n_atoms);
    defer allocator.free(atom_waiting);
    const bond_ok = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(bond_ok);
    const bond_waiting = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(bond_waiting);
    @memset(atom_ok, false);
    @memset(atom_waiting, false);
    @memset(bond_ok, false);
    @memset(bond_waiting, false);
    // Stereo already present, which a branch can hold.
    const has_stereo = try allocator.alloc(bool, n_atoms);
    defer allocator.free(has_stereo);
    for (mol.atoms.items, has_stereo) |a, *h| h.* = a.chiral_tag != .none;
    for (mol.bonds.items) |b| {
        if (b.stereo == .none) continue;
        has_stereo[b.begin] = true;
        has_stereo[b.end] = true;
    }

    for (mol.atoms.items, 0..) |a, i| {
        const atom: AtomIdx = @intCast(i);
        if (a.chiral_tag != .none) {
            // Marks that survived clean-up are real.
            if (!options.only_unassigned) atom_ok[i] = true;
            continue;
        }
        if (a.is_aromatic or a.totalHs() > 1) continue;
        if (!stereo.isSp3(mol, conjugated, atom) or !stereo.isPotentialCenter(mol, info, conjugated, atom)) continue;
        switch (try stereo.classifyTies(allocator, mol, info, class, atom, null)) {
            .none, .ring => atom_ok[i] = true,
            .symmetric => atom_waiting[i] = true,
        }
    }
    for (mol.bonds.items, 0..) |b, i| {
        const bi: BondIdx = @intCast(i);
        if (b.stereo != .none) {
            if (!options.only_unassigned) bond_ok[i] = true;
            continue;
        }
        if (!isPotentialDoubleBond(mol, info, bi)) continue;
        const ta = try stereo.classifyTies(allocator, mol, info, class, b.begin, bi);
        const tb = try stereo.classifyTies(allocator, mol, info, class, b.end, bi);
        if (ta == .symmetric or tb == .symmetric) {
            bond_waiting[i] = true;
        } else bond_ok[i] = true;
    }

    // A candidate whose equivalent neighbours lead to stereo becomes one
    // too; repeat, as each new one can do the same for others.
    const seen = try allocator.alloc(bool, n_atoms);
    defer allocator.free(seen);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    var changed = true;
    while (changed) {
        changed = false;
        for (0..n_atoms) |i| {
            if (!atom_waiting[i]) continue;
            if (try tiedBranchesHoldStereo(allocator, mol, class, @intCast(i), null, atom_ok, bond_ok, has_stereo, seen, &queue)) {
                atom_waiting[i] = false;
                atom_ok[i] = true;
                changed = true;
            }
        }
        for (mol.bonds.items, 0..) |b, i| {
            if (!bond_waiting[i]) continue;
            const bi: BondIdx = @intCast(i);
            var holds = true;
            for ([2]AtomIdx{ b.begin, b.end }) |end| {
                if (try stereo.classifyTies(allocator, mol, info, class, end, bi) != .symmetric) continue;
                if (!try tiedBranchesHoldStereo(allocator, mol, class, end, bi, atom_ok, bond_ok, has_stereo, seen, &queue)) holds = false;
            }
            if (holds) {
                bond_waiting[i] = false;
                bond_ok[i] = true;
                changed = true;
            }
        }
    }

    var out: std.ArrayList(Element) = .empty;
    errdefer out.deinit(allocator);
    var cages: std.ArrayList(Cage) = .empty;
    errdefer {
        for (cages.items) |c| {
            allocator.free(c.atoms);
            allocator.free(c.offset);
        }
        cages.deinit(allocator);
    }
    try groupCages(allocator, mol, info, conjugated, rank, atom_ok, &out, &cages);
    for (0..n_atoms) |i| {
        if (atom_ok[i]) try out.append(allocator, .{ .atom = @intCast(i) });
    }
    for (0..mol.numBonds()) |i| {
        if (bond_ok[i]) try out.append(allocator, .{ .bond = @intCast(i) });
    }
    if (options.only_unassigned) {
        for (mol.stereo_groups.items, 0..) |g, k| {
            if (g.kind != .absolute) try out.append(allocator, .{ .group = k });
        }
    }
    const Order = struct {
        mol: *const Mol,
        rank: []const u32,
        cages: []const Cage,
        fn key(c: @This(), e: Element) [3]u64 {
            return switch (e) {
                .atom => |a| .{ 0, c.rank[a], 0 },
                .bond => |bi| blk: {
                    const b = c.mol.bonds.items[bi];
                    const x = c.rank[b.begin];
                    const y = c.rank[b.end];
                    break :blk .{ 1, @min(x, y), @max(x, y) };
                },
                .group => |g| blk: {
                    var lo: u64 = std.math.maxInt(u64);
                    for (c.mol.stereo_groups.items[g].atoms) |a| lo = @min(lo, c.rank[a]);
                    break :blk .{ 2, lo, 0 };
                },
                .cage => |k| .{ 0, c.rank[c.cages[k].atoms[0]], 0 },
            };
        }
        fn lessThan(c: @This(), x: Element, y: Element) bool {
            return std.mem.order(u64, &c.key(x), &c.key(y)) == .lt;
        }
    };
    std.mem.sort(Element, out.items, Order{ .mol = mol, .rank = rank, .cages = cages.items }, Order.lessThan);
    const elements = try out.toOwnedSlice(allocator);
    errdefer allocator.free(elements);
    return .{ .elements = elements, .rank = rank, .cages = try cages.toOwnedSlice(allocator) };
}

/// Takes the candidate centres that are locked bridgeheads of one cage
/// (`cage_locks.zig`) out of `atom_ok`. Where the cage already has marks
/// (that agree), its other members are set to match them in `mol`; where it
/// has none, the members become one `.cage` element with two settings, the
/// cage and its mirror image. Setting them one by one would make
/// combinations no cage can have.
fn groupCages(
    allocator: Allocator,
    mol: *Mol,
    info: anytype,
    conjugated: []const bool,
    rank: []const u32,
    atom_ok: []bool,
    out: *std.ArrayList(Element),
    cages: *std.ArrayList(Cage),
) Allocator.Error!void {
    var any = false;
    for (atom_ok, 0..) |ok, i| {
        if (!ok) continue;
        var n: usize = 0;
        for (mol.bondsOf(@intCast(i))) |bi| n += @intFromBool(info.isBondInRing(bi));
        if (n >= 3) any = true;
    }
    if (!any) return;
    var locks = try cage_locks.find(allocator, mol, info, conjugated);
    defer locks.deinit();
    locks.leaveOutGrouped(mol);
    var members: std.ArrayList(AtomIdx) = .empty;
    defer members.deinit(allocator);
    for (locks.members, 0..) |all, c| {
        members.clearRetainingCapacity();
        for (all) |a| {
            if (atom_ok[a]) try members.append(allocator, a);
        }
        if (members.items.len == 0) continue;
        // The marks that stay, those not enumerated.
        var fixed: cage_locks.Value = if (locks.sound[c]) .unmarked else .contradictory;
        for (all) |a| {
            if (atom_ok[a] or fixed == .contradictory) continue;
            const v = cage_locks.variable(mol.atoms.items[a].chiral_tag) orelse continue;
            const root_value = v ^ locks.offset[a];
            switch (fixed) {
                .unmarked => fixed = .{ .value = root_value },
                .value => |x| if (x != root_value) {
                    fixed = .contradictory;
                },
                .contradictory => {},
            }
        }
        switch (fixed) {
            .contradictory => continue,
            .value => |v| {
                // Marks that stay (`only_unassigned`) fix the cage.
                for (members.items) |a| {
                    mol.atoms.items[a].chiral_tag = locks.tagFor(a, v);
                    atom_ok[a] = false;
                }
            },
            .unmarked => {
                if (members.items.len < 2) continue;
                std.mem.sort(AtomIdx, members.items, rank, struct {
                    fn lessThan(r: []const u32, x: AtomIdx, y: AtomIdx) bool {
                        return r[x] < r[y];
                    }
                }.lessThan);
                const atoms = try allocator.dupe(AtomIdx, members.items);
                errdefer allocator.free(atoms);
                const offset = try allocator.alloc(u1, atoms.len);
                errdefer allocator.free(offset);
                for (atoms, offset) |a, *o| o.* = locks.offset[a] ^ locks.offset[atoms[0]];
                try cages.ensureUnusedCapacity(allocator, 1);
                try out.ensureUnusedCapacity(allocator, 1);
                cages.appendAssumeCapacity(.{ .atoms = atoms, .offset = offset });
                out.appendAssumeCapacity(.{ .cage = cages.items.len - 1 });
                for (atoms) |a| atom_ok[a] = false;
            },
        }
    }
}

/// A double bond that could be cis/trans: not aromatic, not in a ring
/// smaller than eight, and one or two neighbours on each end held by single
/// or aromatic bonds (an exocyclic double bond on an aromatic ring atom,
/// `CN=c1sc2ccccc2n1C`, counts).
fn isPotentialDoubleBond(mol: *Mol, info: anytype, bi: BondIdx) bool {
    const b = mol.bonds.items[bi];
    if (b.order != .double or b.is_aromatic) return false;
    const ring_size = info.minBondRingSize(bi);
    if (ring_size != 0 and ring_size < stereo.min_ring_size_for_bond_stereo) return false;
    for ([2]AtomIdx{ b.begin, b.end }) |end| {
        const atom = mol.atoms.items[end];
        if (atom.atomic_num == 0) return false;
        var n: usize = 0;
        for (mol.bondsOf(end)) |obi| {
            if (obi == bi) continue;
            const o = mol.bonds.items[obi];
            if (o.order != .single and o.order != .aromatic) return false;
            n += 1;
        }
        if (n == 0 or n > 2) return false;
        if (n + atom.totalHs() > 2) return false;
    }
    return true;
}

/// Whether, for some pair of equivalent neighbours of `atom` (ignoring the
/// bond `skip`), the branch behind one of them holds stereo: an accepted
/// element or a mark the molecule has.
fn tiedBranchesHoldStereo(
    allocator: Allocator,
    mol: *const Mol,
    class: []const u32,
    atom: AtomIdx,
    skip: ?BondIdx,
    atom_ok: []const bool,
    bond_ok: []const bool,
    has_stereo: []const bool,
    seen: []bool,
    queue: *std.ArrayList(AtomIdx),
) Allocator.Error!bool {
    const bonds = mol.bondsOf(atom);
    for (bonds, 0..) |b1, i| {
        if (skip != null and skip.? == b1) continue;
        const n1 = mol.neighbor(atom, b1);
        for (bonds[i + 1 ..]) |b2| {
            if (skip != null and skip.? == b2) continue;
            if (class[mol.neighbor(atom, b2)] != class[n1]) continue;
            @memset(seen, false);
            seen[atom] = true;
            seen[n1] = true;
            queue.clearRetainingCapacity();
            try queue.append(allocator, n1);
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                if (atom_ok[cur] or has_stereo[cur]) return true;
                for (mol.bondsOf(cur)) |bi| {
                    if (bond_ok[bi]) return true;
                    const nbr = mol.neighbor(cur, bi);
                    if (seen[nbr]) continue;
                    seen[nbr] = true;
                    try queue.append(allocator, nbr);
                }
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectIsomers(smiles: []const u8, options: Options, want: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var result = try enumerate(testing.allocator, &m, options);
    defer result.deinit();
    var expected: std.ArrayList([]u8) = .empty;
    defer {
        for (expected.items) |s| testing.allocator.free(s);
        expected.deinit(testing.allocator);
    }
    for (want) |w| {
        var e = try root.parseSmiles(testing.allocator, w, .{});
        defer e.deinit();
        try expected.append(testing.allocator, try root.writeSmiles(testing.allocator, &e, .{}));
    }
    std.mem.sort([]u8, expected.items, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lessThan);
    errdefer for (result.smiles) |s| std.debug.print("  got {s}\n", .{s});
    try testing.expectEqual(expected.items.len, result.len());
    for (expected.items, result.smiles) |w, g| try testing.expectEqualStrings(w, g);
}

// Expected values: RDKit 2026.09.2 (`EnumerateStereoisomers.py` doctests
// and runs).
test "stereoisomers" {
    try expectIsomers("CCO", .{}, &.{"CCO"});
    try expectIsomers("CC(F)Cl", .{}, &.{ "C[C@H](F)Cl", "C[C@@H](F)Cl" });
    try expectIsomers("BrC=CC1OC(C2)(F)C2(Cl)C1", .{}, &.{
        "F[C@@]12C[C@@]1(Cl)C[C@@H](/C=C/Br)O2", "F[C@@]12C[C@@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@@]12C[C@@]1(Cl)C[C@H](/C=C/Br)O2",  "F[C@@]12C[C@@]1(Cl)C[C@H](/C=C\\Br)O2",
        "F[C@@]12C[C@]1(Cl)C[C@@H](/C=C/Br)O2",  "F[C@@]12C[C@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@@]12C[C@]1(Cl)C[C@H](/C=C/Br)O2",   "F[C@@]12C[C@]1(Cl)C[C@H](/C=C\\Br)O2",
        "F[C@]12C[C@@]1(Cl)C[C@@H](/C=C/Br)O2",  "F[C@]12C[C@@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@]12C[C@@]1(Cl)C[C@H](/C=C/Br)O2",   "F[C@]12C[C@@]1(Cl)C[C@H](/C=C\\Br)O2",
        "F[C@]12C[C@]1(Cl)C[C@@H](/C=C/Br)O2",   "F[C@]12C[C@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@]12C[C@]1(Cl)C[C@H](/C=C/Br)O2",    "F[C@]12C[C@]1(Cl)C[C@H](/C=C\\Br)O2",
    });
    try expectIsomers("FC(Cl)C=CC=CC(F)Cl", .{}, &.{
        "F[C@@H](Cl)/C=C/C=C/[C@@H](F)Cl",   "F[C@@H](Cl)/C=C\\C=C/[C@@H](F)Cl",
        "F[C@@H](Cl)/C=C\\C=C\\[C@@H](F)Cl", "F[C@H](Cl)/C=C/C=C/[C@@H](F)Cl",
        "F[C@H](Cl)/C=C/C=C/[C@H](F)Cl",     "F[C@H](Cl)/C=C/C=C\\[C@@H](F)Cl",
        "F[C@H](Cl)/C=C\\C=C/[C@@H](F)Cl",   "F[C@H](Cl)/C=C\\C=C/[C@H](F)Cl",
        "F[C@H](Cl)/C=C\\C=C\\[C@@H](F)Cl",  "F[C@H](Cl)/C=C\\C=C\\[C@H](F)Cl",
    });
    // Only the unassigned elements by default.
    try expectIsomers("BrC=C[C@H]1OC(C2)(F)C2(Cl)C1", .{}, &.{
        "F[C@@]12C[C@@]1(Cl)C[C@@H](/C=C/Br)O2", "F[C@@]12C[C@@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@@]12C[C@]1(Cl)C[C@@H](/C=C/Br)O2",  "F[C@@]12C[C@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@]12C[C@@]1(Cl)C[C@@H](/C=C/Br)O2",  "F[C@]12C[C@@]1(Cl)C[C@@H](/C=C\\Br)O2",
        "F[C@]12C[C@]1(Cl)C[C@@H](/C=C/Br)O2",   "F[C@]12C[C@]1(Cl)C[C@@H](/C=C\\Br)O2",
    });
    // Ring stereo and a pseudo-asymmetric centre.
    try expectIsomers("CC1CCC(C)CC1", .{}, &.{ "C[C@H]1CC[C@@H](C)CC1", "C[C@H]1CC[C@H](C)CC1" });
    try expectIsomers("CC1CCC1C", .{}, &.{ "C[C@@H]1CC[C@@H]1C", "C[C@@H]1CC[C@H]1C", "C[C@H]1CC[C@@H]1C" });
    try expectIsomers("CC=NC", .{}, &.{ "C/C=N/C", "C/C=N\\C" });
    try expectIsomers("CC=C(C)C", .{}, &.{"CC=C(C)C"});
    // An exocyclic double bond on an aromatic ring atom.
    try expectIsomers("CN=c1sc2ccccc2n1C", .{}, &.{ "C/N=c1/sc2ccccc2n1C", "C/N=c1\\sc2ccccc2n1C" });
    try expectIsomers("CS(=O)CC", .{}, &.{ "CC[S@@](C)=O", "CC[S@](C)=O" });
    // An AND group: the group as drawn and inverted.
    try expectIsomers("C[C@H](O)[C@@H](C)F |&1:1,3|", .{}, &.{ "C[C@H](O)[C@@H](C)F", "C[C@@H](O)[C@H](C)F" });
}

test "stereoisomers: options and order independence" {
    var m = try root.parseSmiles(testing.allocator, "BrC=C[C@H]1OC(C2)(F)C2(Cl)C1", .{});
    defer m.deinit();
    try testing.expectEqual(@as(u64, 8), try count(testing.allocator, &m, .{}));
    try testing.expectEqual(@as(u64, 16), try count(testing.allocator, &m, .{ .only_unassigned = false }));
    var all = try enumerate(testing.allocator, &m, .{ .only_unassigned = false });
    defer all.deinit();
    try testing.expectEqual(@as(usize, 16), all.len());

    // A limit keeps the same subset whatever the atom order.
    var first: ?[]const u8 = null;
    defer if (first) |f| testing.allocator.free(f);
    for ([_][]const u8{ "Br[CH](Cl)[CH](Cl)[CH](Cl)[CH](Cl)[CH](Cl)F", "F[CH](Cl)[CH](Cl)[CH](Cl)[CH](Cl)[CH](Cl)Br", "Cl[CH]([CH](Cl)[CH](Cl)[CH](Cl)[CH](Cl)F)Br" }) |s| {
        var x = try root.parseSmiles(testing.allocator, s, .{});
        defer x.deinit();
        var r = try enumerate(testing.allocator, &x, .{ .max_isomers = 5 });
        defer r.deinit();
        try testing.expectEqual(@as(usize, 5), r.len());
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(testing.allocator);
        for (r.smiles) |t| try joined.appendSlice(testing.allocator, t);
        if (first) |f| {
            try testing.expectEqualStrings(f, joined.items);
        } else first = try testing.allocator.dupe(u8, joined.items);
    }

    // 2,3,4-Trihydroxyglutaric acid: two meso forms, where the middle
    // carbon is a (pseudo-asymmetric) centre, and a pair of enantiomers,
    // where it is not.
    var acid = try root.parseSmiles(testing.allocator, "OC(=O)C(O)C(O)C(O)C(=O)O", .{});
    defer acid.deinit();
    var acids = try enumerate(testing.allocator, &acid, .{});
    defer acids.deinit();
    try testing.expectEqual(@as(usize, 4), acids.len());
    var unmarked_middle: usize = 0;
    for (acids.mols) |*x| {
        var centres: usize = 0;
        for (x.atoms.items) |a| centres += @intFromBool(a.chiral_tag != .none);
        if (centres == 2) unmarked_middle += 1;
    }
    try testing.expectEqual(@as(usize, 2), unmarked_middle);

    var dup = try root.parseSmiles(testing.allocator, "CC1CCC(C)CC1", .{});
    defer dup.deinit();
    var not_unique = try enumerate(testing.allocator, &dup, .{ .unique = false });
    defer not_unique.deinit();
    try testing.expectEqual(@as(usize, 4), not_unique.len());
}

test "stereoisomers: cage bridgeheads are set together" {
    // A cubane carboxamide and a spiro adamantane are each one molecule:
    // their cage atoms have one configuration (and its mirror image, which
    // is the same molecule). Marks set one by one would give 12 and 8.
    try expectIsomers("c1cn(nn1)CCNC(=O)C23C4C5C2C6C5C4C36", .{}, &.{"O=C(NCCn1ccnn1)C12C3C4C5C3C2C5C41"});
    try expectIsomers("C1CC2(CCC1N)C3CC4CC(C3)CC2C4", .{}, &.{"NC1CCC2(CC1)C1CC3CC(C1)CC2C3"});
    try expectIsomers("FC12C3C4C1C5C2C3C45", .{ .only_unassigned = false }, &.{"FC12C3C4C5C3C2C5C41"});
    // Hexaacetylhexaazaisowurtzitane: the two halves of the cage are held
    // together by a bicycle that is no pair of rings of the ring set.
    try expectIsomers("CC(=O)N1C2C3N(C(C)=O)C1C1N(C(C)=O)C(C(N1C(C)=O)N3C(C)=O)N2C(C)=O", .{}, &.{"CC(=O)N1C2C3N(C(C)=O)C4C(N3C(C)=O)N(C(C)=O)C(C1N4C(C)=O)N2C(C)=O"});
    // A 2,6-disubstituted adamantane is a pair of enantiomers, also with
    // its marks enumerated again.
    const pair = [_][]const u8{
        "C[C@@]1(F)[C@H]2C[C@H]3C[C@@H]1C[C@@H](C2)[C@H]3O",
        "C[C@]1(F)[C@H]2C[C@H]3C[C@@H]1C[C@@H](C2)[C@H]3O",
    };
    try expectIsomers("CC1(F)C2CC3CC1CC(C2)C3O", .{}, &pair);
    try expectIsomers(pair[0], .{ .only_unassigned = false }, &pair);
    // 5-Fluoroadamantan-2-ol: two diastereomers.
    try expectIsomers("OC1C2CC3CC1CC(C2)(C3)F", .{}, &.{
        "O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2",
        "O[C@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2",
    });
    // A bridgehead given fixes the others; the 2-position is enumerated.
    try expectIsomers("OC1[C@@H]2CC3CC1CC(F)(C3)C2", .{}, &.{
        "O[C@@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2",
        "O[C@H]1[C@H]2C[C@H]3C[C@@H]1C[C@](F)(C3)C2",
    });
}

fn enumerateOrOutOfMemory(allocator: Allocator, mol: *const Mol) !void {
    var r = enumerate(allocator, mol, .{ .max_isomers = 16 }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
    r.deinit();
}

// A molecule without stereo elements used to be freed twice when the list
// of names could not grow.
test "stereoisomers: running out of memory frees every isomer once" {
    for ([_][]const u8{ "C", "C[C@H](N)C(=O)O", "F/C=C/F" }) |smi| {
        var m = try root.parseSmiles(std.testing.allocator, smi, .{});
        defer m.deinit();
        // Cached in the molecule, by its own allocator.
        _ = try m.ringInfo();
        try std.testing.checkAllAllocationFailures(std.testing.allocator, enumerateOrOutOfMemory, .{&m});
    }
}
