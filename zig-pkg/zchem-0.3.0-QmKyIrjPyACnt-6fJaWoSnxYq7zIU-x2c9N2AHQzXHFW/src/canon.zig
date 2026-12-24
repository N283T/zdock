//! Canonical atom ranking.
//!
//! Atoms start in classes ordered by local invariants (degree, element,
//! isotope, charge, hydrogens, ring membership, ...). Classes are then split
//! by iterative refinement: two atoms stay together only while their
//! neighbourhoods, described by bond types and neighbour classes, agree. The
//! result without tie breaking is the partition into symmetry classes used for
//! stereo perception. For canonical output the remaining ties are broken one
//! at a time, refining after each.
//!
//! Stereo enters as a second stage: a stereocentre whose neighbours are all
//! in different classes gets a parity relative to those classes, which is
//! independent of the input order and is added to the invariants. This
//! repeats until no further centre becomes resolvable.
//!
//! Some stereo cannot be resolved that way: in cis-1,4-dimethylcyclohexane
//! each centre has two equivalent ring neighbours, yet the relative
//! configuration is real. Breaking ties arbitrarily would then write the same
//! molecule in different ways. When such marks are present, every way of
//! breaking the ties is explored and the one giving the smallest stereo
//! certificate wins. The search only branches where a tie leaves a mark
//! undetermined; once every mark is determined the remaining ties are broken
//! along a single path. `stereo.cleanup` uses the same certificate to decide
//! whether a mark means anything. Disconnected fragments are searched one
//! at a time, so the cost of the search adds up over fragments instead of
//! multiplying.
//!
//! Refinement is incremental (see `Ranker`), so its cost is governed by the
//! atoms whose class actually changes: a long chain, a large symmetric tree
//! or thousands of identical fragments rank in close to linear time.
//!
//! Limitations: refinement cannot separate every pair of non-equivalent atoms
//! (it is the 1-dimensional Weisfeiler-Leman test), and breaking a tie
//! between such atoms makes the result depend on atom order. Ring membership
//! in the invariants removes the common cases. The exhaustive search is
//! capped (`Ranker.leafLimit`); a fragment with more undetermined stereo
//! than that is finished along the first choice at every tie, which again
//! depends on atom order.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings_mod = @import("rings.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = rings_mod.RingInfo;

pub const Options = struct {
    /// Use chirality and double-bond stereo to separate classes.
    stereo: bool = true,
    /// Break remaining ties so every atom gets a distinct rank.
    break_ties: bool = true,
    /// Let isotope labels separate atoms. Off for non-isomeric output, which
    /// must not depend on them.
    isotopes: bool = true,
    /// Let enhanced stereo groups separate atoms (with `stereo`): the kind of
    /// group an atom is in and the classes of the other members, but not
    /// the group numbers. Off for plain SMILES, which says nothing about
    /// groups; a molecule without groups ranks the same either way.
    stereo_groups: bool = false,
    /// Treat a formal charge on an atom of an aromatic system as belonging
    /// to the whole system: the atoms of a charged aromatic system lose
    /// their own charge and carry the system's charges instead. In a
    /// triazolium or an imidazolium the charge sits on either of two
    /// nitrogens depending on the Kekule form, so atoms that differ only in
    /// where it was written are equivalent. Used to decide which stereo
    /// marks are real; canonical output keeps the charges where they are.
    aromatic_charges: bool = false,
};

/// What the first partition is made of. Atoms are ordered by these fields
/// in the order listed; `pack` puts them into four integers that compare
/// the same way, which is what gets sorted.
const Invariant = struct {
    degree: u8,
    atomic_num: u8,
    isotope: u16,
    charge: i8,
    /// Charges of the atom's aromatic system with `aromatic_charges`
    /// (see `aromaticChargeKeys`), 0 otherwise.
    system_charge: u16,
    total_hs: u8,
    /// Number of ring bonds at the atom. (Not the number of rings: with
    /// several equally small rings to choose from, as around a cyclodextrin
    /// macrocycle, the perceived ring set depends on atom order.)
    ring_bonds: u8,
    min_ring: u16,
    aromatic: bool,
    radicals: u8,
    atom_map: u32,
    /// Stereo group description (see `groupKeys`), 0 outside any group.
    group: u64,

    const Packed = struct {
        /// degree, atomic_num, isotope, charge, system_charge, total_hs.
        first: u64,
        /// ring_bonds, min_ring, aromatic, radicals.
        second: u64,
        atom_map: u32,
        group: u64,

        fn order(a: Packed, b: Packed) std.math.Order {
            if (a.first != b.first) return std.math.order(a.first, b.first);
            if (a.second != b.second) return std.math.order(a.second, b.second);
            if (a.atom_map != b.atom_map) return std.math.order(a.atom_map, b.atom_map);
            return std.math.order(a.group, b.group);
        }
    };

    fn pack(v: Invariant) Packed {
        // A charge keeps its order as an unsigned number once its sign bit
        // is flipped.
        const charge: u8 = @as(u8, @bitCast(v.charge)) ^ 0x80;
        return .{
            .first = (@as(u64, v.degree) << 56) | (@as(u64, v.atomic_num) << 48) | (@as(u64, v.isotope) << 32) |
                (@as(u64, charge) << 24) | (@as(u64, v.system_charge) << 8) | v.total_hs,
            .second = (@as(u64, v.ring_bonds) << 32) | (@as(u64, v.min_ring) << 16) |
                (@as(u64, @intFromBool(v.aromatic)) << 8) | v.radicals,
            .atom_map = v.atom_map,
            .group = v.group,
        };
    }

    fn order(a: Invariant, b: Invariant) std.math.Order {
        const info = @typeInfo(Invariant).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            const x = @field(a, name);
            const y = @field(b, name);
            if (T == bool) {
                if (x != y) return if (y) .lt else .gt;
            } else {
                if (x != y) return std.math.order(x, y);
            }
        }
        return .eq;
    }
};

test "packed invariants order as their fields" {
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    var last: Invariant = undefined;
    for (0..20000) |round| {
        var v: Invariant = undefined;
        const info = @typeInfo(Invariant).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            // Mostly a few small values, so that later fields get to decide;
            // now and then anything, extremes included.
            @field(v, name) = if (T == bool)
                random.boolean()
            else switch (random.uintLessThan(u8, 16)) {
                0 => random.int(T),
                1 => std.math.maxInt(T),
                2 => std.math.minInt(T),
                else => @intCast(random.uintLessThan(u8, 2)),
            };
        }
        if (round > 0) try std.testing.expectEqual(last.order(v), last.pack().order(v.pack()));
        try std.testing.expectEqual(std.math.Order.eq, v.pack().order(v.pack()));
        last = v;
    }
}

/// Class used for an implicit hydrogen when comparing neighbours: lower than
/// any real atom.
const h_class: i64 = -1;
/// Class used for a lone pair, below the hydrogen.
const lone_pair_class: i64 = -2;

const none = std.math.maxInt(u32);

/// Classes given as one value per molecule atom.
const SliceClasses = struct {
    class: []const u32,

    pub fn of(self: SliceClasses, atom: AtomIdx) u32 {
        return self.class[atom];
    }
};

/// Ordered partition of a set of atoms, refined step by step.
///
/// The cells are kept in order, and the class of a cell is its position:
/// the number of atoms in the cells before it. Each cell keeps its members
/// in a list sorted by atom index. When a cell is split its largest part
/// keeps the cell, so the work is in proportion to the smaller parts.
///
/// Refinement proceeds in rounds. In a round the key of an atom is the
/// sorted list of (neighbour class, bond order) pairs under the partition at
/// the start of the round, and every cell is split by key, the parts taking
/// the order of their keys. Within a cell, keys can only differ for atoms
/// next to an atom that left its cell in the round before, so only those
/// are examined; the other members share one key. The outcome is the same
/// as computing and sorting the keys of all atoms in every round.
const Ranker = struct {
    allocator: Allocator,
    mol: *const Mol,
    /// The atoms being ranked in increasing order: whole connected
    /// fragments. Everything below is indexed by position in this list.
    atoms: []const AtomIdx,
    /// Molecule atom -> position in `atoms`.
    local_of: []const u32,
    n: usize,

    /// Atom -> cell.
    cell: []u32,
    /// Cell -> number of atoms in lower cells: the class of its members.
    start: []u32,
    size: []u32,
    /// Cell -> its member with the lowest index; `next` and `prev` link the
    /// members in index order.
    head: []u32,
    next: []u32,
    prev: []u32,
    /// Class -> cell, meaningful at the classes in use.
    cell_at: []u32,
    n_cells: usize = 0,
    /// Every class below this one has a single member.
    low: u32 = 0,

    /// Per-atom sorted neighbour keys, flattened.
    key_start: []u32,
    keys: []u64,
    /// Sort label of an atom that is split off by something other than its
    /// neighbourhood: a stereo descriptor or a broken tie.
    label: []u32,
    /// Atoms to examine in the current round; they are flagged in `flag`.
    work: std.ArrayList(u32),
    /// Atoms that left their cell, whose neighbours are due next.
    pending: std.ArrayList(u32),
    /// Every atom is due: the state before the first round.
    all_dirty: bool = false,
    /// Cell -> one member that is not in `work`, while splitting.
    rep: []u32,
    scratch: []u32,
    flag: []bool,

    /// Per molecule atom: stereo group description, or null without groups.
    group_key: ?[]const u64 = null,
    /// Per molecule atom: aromatic system charge key (`aromaticChargeKeys`),
    /// or null to use the atoms' own charges.
    charge_key: ?[]const u16 = null,

    /// Marked centres (positions in `atoms`) and marked double bonds.
    stereo_atoms: []u32 = &.{},
    stereo_bonds: []BondIdx = &.{},
    desc: []u8 = &.{},
    mark_done: []bool = &.{},

    u32_buf: []u32,

    fn init(allocator: Allocator, mol: *const Mol, atoms: []const AtomIdx, local_of: []const u32, use_stereo: bool) Allocator.Error!Ranker {
        const n = atoms.len;
        const u32_buf = try allocator.alloc(u32, n * 13 + 1);
        errdefer allocator.free(u32_buf);
        const flag = try allocator.alloc(bool, n);
        errdefer allocator.free(flag);
        @memset(flag, false);

        var self: Ranker = .{
            .allocator = allocator,
            .mol = mol,
            .atoms = atoms,
            .local_of = local_of,
            .n = n,
            .cell = u32_buf[0..n],
            .start = u32_buf[n .. 2 * n],
            .size = u32_buf[2 * n .. 3 * n],
            .head = u32_buf[3 * n .. 4 * n],
            .next = u32_buf[4 * n .. 5 * n],
            .prev = u32_buf[5 * n .. 6 * n],
            .cell_at = u32_buf[6 * n .. 7 * n],
            .label = u32_buf[7 * n .. 8 * n],
            .rep = u32_buf[8 * n .. 9 * n],
            .scratch = u32_buf[9 * n .. 10 * n],
            .work = .initBuffer(u32_buf[10 * n .. 11 * n]),
            .pending = .initBuffer(u32_buf[11 * n .. 12 * n]),
            .key_start = u32_buf[12 * n ..],
            .keys = &.{},
            .flag = flag,
            .u32_buf = u32_buf,
        };
        @memset(self.label, 0);
        self.key_start[0] = 0;
        for (atoms, 0..) |a, i| self.key_start[i + 1] = self.key_start[i] + mol.degree(a);
        self.keys = try allocator.alloc(u64, self.key_start[n]);
        errdefer allocator.free(self.keys);
        if (use_stereo) try self.collectMarks();
        return self;
    }

    fn collectMarks(self: *Ranker) Allocator.Error!void {
        const mol = self.mol;
        const allocator = self.allocator;
        var n_atoms: usize = 0;
        var n_bonds: usize = 0;
        for (self.atoms) |a| {
            if (hasAtomMark(mol.atoms.items[a])) n_atoms += 1;
            for (mol.bondsOf(a)) |bi| {
                const b = mol.bonds.items[bi];
                if (b.begin == a and (b.stereo != .none or b.atrop != .none)) n_bonds += 1;
            }
        }
        if (n_atoms + n_bonds == 0) return;
        const stereo_atoms = try allocator.alloc(u32, n_atoms);
        errdefer allocator.free(stereo_atoms);
        const stereo_bonds = try allocator.alloc(BondIdx, n_bonds);
        errdefer allocator.free(stereo_bonds);
        const desc = try allocator.alloc(u8, self.n);
        errdefer allocator.free(desc);
        const mark_done = try allocator.alloc(bool, n_atoms + n_bonds);
        @memset(desc, 0);
        n_atoms = 0;
        n_bonds = 0;
        for (self.atoms, 0..) |a, i| {
            if (hasAtomMark(mol.atoms.items[a])) {
                stereo_atoms[n_atoms] = @intCast(i);
                n_atoms += 1;
            }
            for (mol.bondsOf(a)) |bi| {
                const b = mol.bonds.items[bi];
                if (b.begin != a or (b.stereo == .none and b.atrop == .none)) continue;
                stereo_bonds[n_bonds] = bi;
                n_bonds += 1;
            }
        }
        // Bonds are visited in index order: where two marked bonds share an
        // atom, the descriptor of the later one is the one that counts.
        std.mem.sort(BondIdx, stereo_bonds, {}, std.sort.asc(BondIdx));
        self.stereo_atoms = stereo_atoms;
        self.stereo_bonds = stereo_bonds;
        self.desc = desc;
        self.mark_done = mark_done;
    }

    fn deinit(self: *Ranker) void {
        self.allocator.free(self.u32_buf);
        self.allocator.free(self.flag);
        self.allocator.free(self.keys);
        self.allocator.free(self.stereo_atoms);
        self.allocator.free(self.stereo_bonds);
        self.allocator.free(self.desc);
        self.allocator.free(self.mark_done);
    }

    /// Class of a molecule atom, which must be one of `atoms`.
    pub fn of(self: *const Ranker, atom: AtomIdx) u32 {
        return self.start[self.cell[self.local_of[atom]]];
    }

    fn classOf(self: *const Ranker, local: usize) u32 {
        return self.start[self.cell[local]];
    }

    fn isDiscrete(self: *const Ranker) bool {
        return self.n_cells == self.n;
    }

    /// Rebuilds the partition from classes numbered 0..n_classes-1.
    fn setPartition(self: *Ranker, dense: []const u32, n_classes: usize) void {
        @memset(self.size[0..n_classes], 0);
        for (dense) |c| self.size[c] += 1;
        var pos: u32 = 0;
        for (0..n_classes) |c| {
            self.start[c] = pos;
            self.cell_at[pos] = @intCast(c);
            self.head[c] = none;
            pos += self.size[c];
        }
        var i = self.n;
        while (i > 0) {
            i -= 1;
            const c = dense[i];
            self.cell[i] = c;
            self.prev[i] = none;
            self.next[i] = self.head[c];
            if (self.head[c] != none) self.prev[self.head[c]] = @intCast(i);
            self.head[c] = @intCast(i);
        }
        self.n_cells = n_classes;
        self.low = 0;
    }

    /// Writes the classes renumbered 0..n_cells-1 in order.
    fn denseClasses(self: *Ranker, out: []u32) void {
        var pos: usize = 0;
        var rank: u32 = 0;
        while (pos < self.n) : (rank += 1) {
            const c = self.cell_at[pos];
            self.scratch[c] = rank;
            pos += self.size[c];
        }
        for (out, self.cell) |*o, c| o.* = self.scratch[c];
    }

    fn keysOf(self: *const Ranker, atom: usize) []u64 {
        return self.keys[self.key_start[atom]..self.key_start[atom + 1]];
    }

    fn computeKey(self: *Ranker, atom: u32) void {
        const a = self.atoms[atom];
        const bonds = self.mol.bonds.items;
        const ks = self.keysOf(atom);
        for (self.mol.bondsOf(a), 0..) |bi, k| {
            ks[k] = (@as(u64, self.of(bonds[bi].other(a))) << 8) | @backingInt(bonds[bi].order);
        }
        if (ks.len <= 8) {
            std.sort.insertion(u64, ks, {}, std.sort.asc(u64));
        } else {
            std.mem.sortUnstable(u64, ks, {}, std.sort.asc(u64));
        }
    }

    /// Order of two atoms of one cell: by label and, in a refinement round,
    /// by key.
    fn compare(self: *const Ranker, by_key: bool, a: u32, b: u32) std.math.Order {
        if (self.label[a] != self.label[b]) return std.math.order(self.label[a], self.label[b]);
        if (!by_key) return .eq;
        return std.mem.order(u64, self.keysOf(a), self.keysOf(b));
    }

    /// Splits the cells of the atoms in `work`. The members of a cell that
    /// are not in `work` stay together; they compare like an atom labelled
    /// `default_label` and, by key, like any one of them.
    fn split(self: *Ranker, by_key: bool, default_label: u32) void {
        const work = self.work.items;
        if (by_key) {
            for (work) |a| self.computeKey(a);
        }
        const SortCtx = struct {
            r: *const Ranker,
            by_key: bool,
            fn lessThan(c: @This(), a: u32, b: u32) bool {
                const ca = c.r.classOf(a);
                const cb = c.r.classOf(b);
                if (ca != cb) return ca < cb;
                return c.r.compare(c.by_key, a, b) == .lt;
            }
        };
        const sort_ctx: SortCtx = .{ .r = self, .by_key = by_key };
        if (work.len <= 12) {
            std.sort.insertion(u32, work, sort_ctx, SortCtx.lessThan);
        } else {
            std.mem.sortUnstable(u32, work, sort_ctx, SortCtx.lessThan);
        }

        // Keys describe the partition as it is now, so those of the
        // representatives are taken before any cell is split.
        var i: usize = 0;
        while (i < work.len) {
            const c = self.cell[work[i]];
            var j = i + 1;
            while (j < work.len and self.cell[work[j]] == c) j += 1;
            self.rep[c] = none;
            if (j - i < self.size[c]) {
                var r = self.head[c];
                while (self.flag[r]) r = self.next[r];
                self.rep[c] = r;
                if (by_key) self.computeKey(r) else self.label[r] = default_label;
            }
            i = j;
        }
        i = 0;
        while (i < work.len) {
            const c = self.cell[work[i]];
            var j = i + 1;
            while (j < work.len and self.cell[work[j]] == c) j += 1;
            const rep = self.rep[c];
            self.splitCell(c, rep, work[i..j], by_key);
            if (rep != none) self.label[rep] = 0;
            i = j;
        }
        for (work) |a| {
            self.flag[a] = false;
            self.label[a] = 0;
        }
        self.work.clearRetainingCapacity();
    }

    /// Splits cell `c` given its members in `work` (`ts`, sorted) and a
    /// representative of the other members, if there are any.
    fn splitCell(self: *Ranker, c: u32, rep: u32, ts: []u32, by_key: bool) void {
        // Groups of equal atoms: runs of `ts`, and the rest of the cell,
        // which takes in the run that compares equal to it.
        var rest_size = self.size[c] - @as(u32, @intCast(ts.len));
        var eq_lo: usize = 0;
        var eq_hi: usize = 0;
        var n_groups: usize = @intFromBool(rep != none);
        var best_lo: usize = 0;
        var best_size: u32 = 0;
        var g: usize = 0;
        while (g < ts.len) {
            var h = g + 1;
            while (h < ts.len and self.compare(by_key, ts[g], ts[h]) == .eq) h += 1;
            const len: u32 = @intCast(h - g);
            if (rep != none and self.compare(by_key, ts[g], rep) == .eq) {
                eq_lo = g;
                eq_hi = h;
                rest_size += len;
            } else {
                n_groups += 1;
                if (len > best_size) {
                    best_size = len;
                    best_lo = g;
                }
            }
            g = h;
        }
        if (n_groups == 1) return;

        // The largest group keeps the cell, the others move to new cells.
        // When that is not the rest, the rest is no larger than `ts` and
        // can be listed.
        const rest_stays = rep != none and rest_size >= best_size;
        for (ts[eq_lo..eq_hi]) |a| self.flag[a] = false;
        if (rep != none and !rest_stays) {
            var m: usize = 0;
            var r = self.head[c];
            while (r != none) : (r = self.next[r]) {
                if (self.flag[r]) continue;
                self.scratch[m] = r;
                m += 1;
            }
            std.debug.assert(m == rest_size);
        }

        var pos = self.start[c];
        var rest_placed = rep == none;
        g = 0;
        while (g < ts.len or !rest_placed) {
            const rest_next = !rest_placed and (g == ts.len or
                (if (eq_hi > eq_lo) g == eq_lo else self.compare(by_key, rep, ts[g]) == .lt));
            if (rest_next) {
                rest_placed = true;
                if (eq_hi > eq_lo) g = eq_hi;
                if (rest_stays) self.place(c, pos, rest_size) else self.moveOut(c, self.scratch[0..rest_size], pos);
                pos += rest_size;
                continue;
            }
            var h = g + 1;
            while (h < ts.len and self.compare(by_key, ts[g], ts[h]) == .eq) h += 1;
            const len: u32 = @intCast(h - g);
            if (!rest_stays and g == best_lo) {
                self.place(c, pos, len);
            } else {
                if (len <= 12) {
                    std.sort.insertion(u32, ts[g..h], {}, std.sort.asc(u32));
                } else {
                    std.mem.sortUnstable(u32, ts[g..h], {}, std.sort.asc(u32));
                }
                self.moveOut(c, ts[g..h], pos);
            }
            pos += len;
            g = h;
        }
    }

    fn place(self: *Ranker, c: u32, pos: u32, len: u32) void {
        self.start[c] = pos;
        self.size[c] = len;
        self.cell_at[pos] = c;
    }

    /// Moves `members` (sorted by index) out of cell `from` into a new cell
    /// at `pos`.
    fn moveOut(self: *Ranker, from: u32, members: []const u32, pos: u32) void {
        const c: u32 = @intCast(self.n_cells);
        self.n_cells += 1;
        self.place(c, pos, @intCast(members.len));
        var last: u32 = none;
        for (members) |a| {
            const p = self.prev[a];
            const nx = self.next[a];
            if (p != none) self.next[p] = nx else self.head[from] = nx;
            if (nx != none) self.prev[nx] = p;
            self.cell[a] = c;
            self.prev[a] = last;
            self.next[a] = none;
            if (last != none) self.next[last] = a else self.head[c] = a;
            last = a;
            self.pending.appendAssumeCapacity(a);
        }
    }

    /// Queues an atom for the next split unless it is alone in its cell.
    fn touch(self: *Ranker, atom: u32) void {
        if (self.flag[atom] or self.size[self.cell[atom]] < 2) return;
        self.flag[atom] = true;
        self.work.appendAssumeCapacity(atom);
    }

    /// Splits classes by neighbourhood until the partition is stable.
    fn refine(self: *Ranker) void {
        while (true) {
            if (self.all_dirty) {
                self.all_dirty = false;
                for (0..self.n) |i| self.touch(@intCast(i));
            } else {
                for (self.pending.items) |p| {
                    const a = self.atoms[p];
                    for (self.mol.bondsOf(a)) |bi| self.touch(self.local_of[self.mol.neighbor(a, bi)]);
                }
            }
            self.pending.clearRetainingCapacity();
            if (self.work.items.len == 0) return;
            self.split(true, 0);
        }
    }

    fn initialClasses(self: *Ranker, info: *const RingInfo, use_isotopes: bool) Allocator.Error!void {
        const invs = try self.allocator.alloc(Invariant.Packed, self.n);
        defer self.allocator.free(invs);
        for (self.atoms, 0..) |idx, i| {
            const a = self.mol.atoms.items[idx];
            invs[i] = Invariant.pack(.{
                .degree = @intCast(@min(self.mol.degree(idx), 255)),
                .atomic_num = a.atomic_num,
                .isotope = if (use_isotopes) a.isotope else 0,
                .charge = if (self.charge_key) |k| (if (k[idx] != 0) 0 else a.formal_charge) else a.formal_charge,
                .system_charge = if (self.charge_key) |k| k[idx] else 0,
                .total_hs = a.totalHs(),
                .ring_bonds = ring_bonds: {
                    var count: u8 = 0;
                    for (self.mol.bondsOf(idx)) |bi| count +|= @intFromBool(info.isBondInRing(bi));
                    break :ring_bonds count;
                },
                .min_ring = @intCast(@min(info.minAtomRingSize(idx), std.math.maxInt(u16))),
                .aromatic = a.is_aromatic,
                .radicals = a.radical_electrons,
                .atom_map = a.atom_map,
                .group = if (self.group_key) |k| k[idx] else 0,
            });
        }
        const order = self.scratch;
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sortUnstable(u32, order, invs, struct {
            fn f(v: []Invariant.Packed, a: u32, b: u32) bool {
                return v[a].order(v[b]) == .lt;
            }
        }.f);
        const dense = self.rep;
        var count: u32 = 0;
        for (order, 0..) |a, i| {
            if (i > 0 and invs[order[i - 1]].order(invs[a]) != .eq) count += 1;
            dense[a] = count;
        }
        self.setPartition(dense, if (self.n == 0) 0 else count + 1);
        self.all_dirty = true;
    }

    /// Adds order-independent stereo descriptors to the classes of centres
    /// that can be resolved, until nothing new resolves.
    fn refineStereo(self: *Ranker) void {
        if (self.mark_done.len == 0) return;
        const mol = self.mol;
        @memset(self.mark_done, false);
        const bond_done = self.mark_done[self.stereo_atoms.len..];
        while (true) {
            var changed = false;
            for (self.stereo_atoms, 0..) |i, k| {
                if (self.mark_done[k]) continue;
                const parity = atomParityIn(mol, self, self.atoms[i]) orelse continue;
                self.desc[i] = parity;
                self.mark_done[k] = true;
                changed = true;
            }
            for (self.stereo_bonds, 0..) |bi, k| {
                if (bond_done[k]) continue;
                const d = bondDescriptorIn(mol, self, bi) orelse continue;
                const b = mol.bonds.items[bi];
                self.desc[self.local_of[b.begin]] = d;
                self.desc[self.local_of[b.end]] = d;
                bond_done[k] = true;
                changed = true;
            }
            if (!changed) return;
            // Within a class, atoms without a new descriptor come first.
            for (self.stereo_atoms) |i| self.touchDescribed(i);
            for (self.stereo_bonds) |bi| {
                const b = mol.bonds.items[bi];
                self.touchDescribed(self.local_of[b.begin]);
                self.touchDescribed(self.local_of[b.end]);
            }
            if (self.work.items.len > 0) self.split(false, 0);
            self.refine();
        }
    }

    fn touchDescribed(self: *Ranker, atom: u32) void {
        const d = self.desc[atom];
        if (d == 0) return;
        self.desc[atom] = 0;
        if (self.size[self.cell[atom]] < 2) return;
        self.label[atom] = d;
        self.touch(atom);
    }

    /// True when some stereo mark is not determined by the current classes.
    fn hasUnresolvedStereo(self: *const Ranker) bool {
        for (self.stereo_atoms) |i| {
            if (atomParityIn(self.mol, self, self.atoms[i]) == null) return true;
        }
        for (self.stereo_bonds) |bi| {
            if (bondDescriptorIn(self.mol, self, bi) == null) return true;
        }
        return false;
    }

    /// Stereo marks expressed relative to a complete ranking, listed in rank
    /// order, followed by a summary of which ranks are bonded to which. Two
    /// rankings of the same molecule related by a symmetry give the same
    /// certificate iff that symmetry preserves the stereo.
    ///
    /// The marks alone are not enough. The ranks of a ring of equivalent
    /// atoms can run around it in different orders depending on the marks,
    /// and the same marks at the same ranks then describe different
    /// stereoisomers.
    fn certificate(self: *const Ranker, out: []u8) void {
        std.debug.assert(out.len == self.n + cert_tail);
        @memset(out, 0);
        for (self.stereo_atoms) |i| {
            out[self.classOf(i)] = atomParityIn(self.mol, self, self.atoms[i]) orelse 0;
        }
        for (self.stereo_bonds) |bi| {
            const d = bondDescriptorIn(self.mol, self, bi) orelse continue;
            const b = self.mol.bonds.items[bi];
            out[self.of(b.begin)] = d + 2;
            out[self.of(b.end)] = d + 2;
        }
        var bonded: u64 = 0;
        for (self.atoms) |a| {
            for (self.mol.bondsOf(a)) |bi| {
                const nbr = self.mol.neighbor(a, bi);
                if (nbr < a) continue;
                bonded +%= rankPairHash(self.of(a), self.of(nbr));
            }
        }
        std.mem.writeInt(u64, out[self.n..][0..cert_tail], bonded, .big);
    }

    /// Splits the cell of `chosen` by moving it below the other members.
    fn individualize(self: *Ranker, chosen: u32) void {
        self.touch(chosen);
        self.split(false, 1);
        self.refine();
    }

    /// Lowest class containing two neighbours of one centre (or two
    /// substituents of one double-bond end) whose tie leaves a stereo mark
    /// undetermined, or null when every mark is determined.
    fn unresolvedClass(self: *const Ranker) ?u32 {
        var best: ?u32 = null;
        const mol = self.mol;
        for (self.stereo_atoms) |i| {
            const a = self.atoms[i];
            if (atomParityIn(mol, self, a) != null) continue;
            if (alleneTiedClass(mol, self, a)) |c| {
                if (best == null or c < best.?) best = c;
                continue;
            }
            if (mol.atoms.items[a].nontet.shape != .none) {
                self.tiedNonTetClass(a, &best);
                continue;
            }
            self.tiedNeighborClass(a, null, &best);
        }
        for (self.stereo_bonds) |bi| {
            if (bondDescriptorIn(mol, self, bi) != null) continue;
            const b = mol.bonds.items[bi];
            self.tiedNeighborClass(b.begin, bi, &best);
            self.tiedNeighborClass(b.end, bi, &best);
        }
        return best;
    }

    /// `tiedNeighborClass` for a non-tetrahedral centre: equal monodentate
    /// ligands leave nothing to decide (`nontetrahedral.descriptorIn`), so
    /// only ties between other neighbours count.
    fn tiedNonTetClass(self: *const Ranker, atom: AtomIdx, best: *?u32) void {
        const bonds = self.mol.bondsOf(atom);
        for (bonds, 0..) |b1, k| {
            if (nontetrahedral.ligandHash(self.mol, atom, b1) != null) continue;
            const c1 = self.of(self.mol.neighbor(atom, b1));
            for (bonds[k + 1 ..]) |b2| {
                if (self.of(self.mol.neighbor(atom, b2)) != c1) continue;
                if (nontetrahedral.ligandHash(self.mol, atom, b2) != null) continue;
                if (best.* == null or c1 < best.*.?) best.* = c1;
            }
        }
    }

    fn tiedNeighborClass(self: *const Ranker, atom: AtomIdx, skip: ?BondIdx, best: *?u32) void {
        const bonds = self.mol.bondsOf(atom);
        for (bonds, 0..) |b1, k| {
            if (skip != null and skip.? == b1) continue;
            const c1 = self.of(self.mol.neighbor(atom, b1));
            for (bonds[k + 1 ..]) |b2| {
                if (skip != null and skip.? == b2) continue;
                if (self.of(self.mol.neighbor(atom, b2)) != c1) continue;
                if (best.* == null or c1 < best.*.?) best.* = c1;
            }
        }
    }

    /// Upper bound on complete rankings examined before falling back to the
    /// first choice at every remaining tie.
    const max_leaves = 4096;
    /// The bound is lowered for large inputs so that rankings times atoms
    /// stays below this.
    const max_leaf_atoms = max_leaves << 11;

    fn leafLimit(self: *const Ranker) usize {
        return std.math.clamp(max_leaf_atoms / @max(self.n, 1), 16, max_leaves);
    }
    /// Upper bound on the memory taken by the partitions saved along one
    /// path of the search. Nodes below that depth take the first choice.
    const max_saved_bytes = 256 << 20;

    /// A node of the search, where a tie is broken in every possible way.
    const Branch = struct {
        /// Members of the tied class in index order.
        members: []u32,
        next: usize = 0,
        /// Partition at the node; empty when only the first member is tried.
        saved: []u32,
        saved_classes: usize,
    };

    /// Breaks ties so that the stereo certificate is minimal. Returns the
    /// number of complete rankings examined, which does not depend on the
    /// order of the atoms.
    fn breakTiesExhaustive(self: *Ranker, cert_out: ?[]u8) Allocator.Error!usize {
        const allocator = self.allocator;
        const max = self.leafLimit();
        const best_class = try allocator.alloc(u32, self.n);
        defer allocator.free(best_class);
        const best_cert = try allocator.alloc(u8, self.n + cert_tail);
        defer allocator.free(best_cert);
        const cert = try allocator.alloc(u8, self.n + cert_tail);
        defer allocator.free(cert);
        var have_best = false;
        var leaves: usize = 0;

        var stack: std.ArrayList(Branch) = .empty;
        defer {
            for (stack.items) |b| {
                allocator.free(b.members);
                allocator.free(b.saved);
            }
            stack.deinit(allocator);
        }

        descend: while (true) {
            // Marks that the last split made determinate are folded into the
            // classes first. Without that, two atoms that differ only in
            // such a mark would still look tied, and breaking that tie
            // blindly would make the result depend on atom order.
            if (!self.isDiscrete()) self.refineStereo();
            if (!self.isDiscrete()) {
                // Once every mark is determined by the classes, further tie
                // breaking cannot change a parity: finish along a single
                // path. Until then, branch only on a class whose members are
                // what keeps a mark undetermined. Unrelated symmetric groups
                // (tert-butyl, phenyl) then cost nothing.
                if (self.unresolvedClass()) |target| {
                    const c = self.cell_at[target];
                    try stack.ensureUnusedCapacity(allocator, 1);
                    const members = try allocator.alloc(u32, self.size[c]);
                    errdefer allocator.free(members);
                    var m: usize = 0;
                    var a = self.head[c];
                    while (a != none) : (a = self.next[a]) {
                        members[m] = a;
                        m += 1;
                    }
                    var saved: []u32 = &.{};
                    if (leaves < max and (stack.items.len + 1) * self.n * @sizeOf(u32) <= max_saved_bytes) {
                        saved = try allocator.alloc(u32, self.n);
                        self.denseClasses(saved);
                    }
                    stack.appendAssumeCapacity(.{ .members = members, .saved = saved, .saved_classes = self.n_cells });
                } else {
                    self.breakTies();
                }
            }
            if (self.isDiscrete()) {
                leaves += 1;
                self.certificate(cert);
                if (!have_best or std.mem.order(u8, cert, best_cert) == .lt) {
                    have_best = true;
                    @memcpy(best_cert, cert);
                    for (best_class, 0..) |*c, i| c.* = self.classOf(i);
                }
            }
            // Next untried choice, deepest node first.
            while (stack.items.len > 0) {
                const top = &stack.items[stack.items.len - 1];
                const first = top.next == 0;
                if (top.next < top.members.len and (first or (top.saved.len != 0 and leaves < max))) {
                    const chosen = top.members[top.next];
                    top.next += 1;
                    if (!first) self.setPartition(top.saved, top.saved_classes);
                    self.individualize(chosen);
                    continue :descend;
                }
                allocator.free(top.members);
                allocator.free(top.saved);
                _ = stack.pop();
            }
            break;
        }
        self.setPartition(best_class, self.n);
        if (cert_out) |out| @memcpy(out, best_cert);
        return leaves;
    }

    /// Breaks the remaining ties one at a time: in the lowest class with
    /// more than one member, the atom with the lowest index is split off
    /// below the rest.
    fn breakTies(self: *Ranker) void {
        while (!self.isDiscrete()) {
            while (self.size[self.cell_at[self.low]] < 2) self.low += 1;
            self.individualize(self.head[self.cell_at[self.low]]);
        }
    }
};

/// Whether an atom carries a stereo mark of its own: tetrahedral (or an
/// allene's) or non-tetrahedral.
fn hasAtomMark(a: mol_mod.Atom) bool {
    return a.chiral_tag != .none or a.nontet.shape != .none;
}

fn atomParityIn(mol: *const Mol, classes: anytype, atom: AtomIdx) ?u8 {
    const a = mol.atoms.items[atom];
    if (a.nontet.shape != .none) return nontetrahedral.descriptorIn(mol, classes, atom);
    const bonds = mol.bondsOf(atom);
    if (bonds.len == 2 and a.chiral_tag != .none and a.totalHs() == 0) {
        if (allene.find(mol, atom)) |axis| return alleneParityIn(classes, axis, a.chiral_tag);
    }
    if (bonds.len > 4 or bonds.len < 2) return null;
    var nbr_class: [5]i64 = undefined;
    var n: usize = 0;
    for (bonds) |bi| {
        nbr_class[n] = classes.of(mol.neighbor(atom, bi));
        n += 1;
    }
    // Implicit positions come after the bonds: a hydrogen, then a lone pair
    // (a phosphine PH has both).
    if (n < 4 and a.totalHs() > 0) {
        nbr_class[n] = h_class;
        n += 1;
    }
    if (n < 4) {
        nbr_class[n] = lone_pair_class;
        n += 1;
    }
    if (n != 4) return null;
    var inversions: usize = 0;
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (nbr_class[i] == nbr_class[j]) return null;
            if (nbr_class[i] > nbr_class[j]) inversions += 1;
        }
    }
    const tag = if (inversions % 2 == 1) a.chiral_tag.flipped() else a.chiral_tag;
    return switch (tag) {
        .none => null,
        .ccw => 1,
        .cw => 2,
    };
}

/// Configuration of an allene relative to the higher-class substituent of
/// each terminal: 1 or 2, or null when a terminal has two substituents in
/// the same class. Swapping the two terminals is an even permutation of the
/// references, so the result does not depend on which terminal is first.
fn alleneParityIn(classes: anytype, axis: allene.Axis, tag: mol_mod.ChiralTag) ?u8 {
    var t = tag;
    for (0..2) |e| {
        const first = axis.refs[2 * e];
        const second = axis.refs[2 * e + 1];
        if (second == allene.implicit) continue;
        const c1 = classes.of(first);
        const c2 = classes.of(second);
        if (c1 == c2) return null;
        if (c1 < c2) t = t.flipped();
    }
    return switch (t) {
        .none => null,
        .ccw => 1,
        .cw => 2,
    };
}

/// For an allene centre, the class of two equivalent substituents on one
/// terminal, the lower one if both terminals have such a pair.
fn alleneTiedClass(mol: *const Mol, classes: anytype, atom: AtomIdx) ?u32 {
    if (mol.degree(atom) != 2) return null;
    const axis = allene.find(mol, atom) orelse return null;
    var best: ?u32 = null;
    for (0..2) |e| {
        const second = axis.refs[2 * e + 1];
        if (second == allene.implicit) continue;
        const c: u32 = classes.of(axis.refs[2 * e]);
        if (classes.of(second) != c) continue;
        if (best == null or c < best.?) best = c;
    }
    return best;
}

/// Parity of a tetrahedral centre relative to its neighbours sorted by class:
/// 1 or 2, or null when two neighbours share a class.
pub fn atomParity(mol: *const Mol, class: []const u32, atom: AtomIdx) ?u8 {
    return atomParityIn(mol, SliceClasses{ .class = class }, atom);
}

/// Highest-class substituent on one end of a double bond, or null when the
/// end has two substituents in the same class (so no stereo is possible).
fn pickSubstituent(mol: *const Mol, classes: anytype, atom: AtomIdx, double_bond: BondIdx) ?AtomIdx {
    var best: ?AtomIdx = null;
    var best_class: u32 = 0;
    var count: usize = 0;
    for (mol.bondsOf(atom)) |bi| {
        if (bi == double_bond) continue;
        const nbr = mol.neighbor(atom, bi);
        const c: u32 = classes.of(nbr);
        count += 1;
        if (best != null) {
            if (c == best_class) return null;
            if (c < best_class) continue;
        }
        best = nbr;
        best_class = c;
    }
    if (count == 0 or count > 2) return null;
    return best;
}

fn bondDescriptorIn(mol: *const Mol, classes: anytype, bond: BondIdx) ?u8 {
    const b = mol.bonds.items[bond];
    if (b.stereo == .none) {
        if (b.atrop != .none) return atropDescriptorIn(mol, classes, bond);
        return null;
    }
    const x = pickSubstituent(mol, classes, b.begin, bond) orelse return null;
    const y = pickSubstituent(mol, classes, b.end, bond) orelse return null;
    var cis = b.stereo == .cis;
    if (x != b.stereo_atoms[0]) cis = !cis;
    if (y != b.stereo_atoms[1]) cis = !cis;
    return if (cis) 1 else 2;
}

/// Atropisomer mark relative to the highest-class substituent on each end:
/// 3 or 4 (apart from the cis/trans values), null when unresolvable. The
/// mark itself does not depend on which end is `begin`, so neither does
/// the descriptor.
fn atropDescriptorIn(mol: *const Mol, classes: anytype, bond: BondIdx) ?u8 {
    const b = mol.bonds.items[bond];
    const e = atrop.ends(mol, bond) orelse return null;
    var mark = b.atrop;
    for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
        const x = pickSubstituent(mol, classes, end, bond) orelse return null;
        if (x != e.ref(k)) mark = mark.flipped();
    }
    return switch (mark) {
        .none => null,
        .cw => 3,
        .ccw => 4,
    };
}

/// Cis/trans of a stereo double bond relative to the highest-class
/// substituent on each end: 1 for cis, 2 for trans, null when unresolvable.
pub fn bondDescriptor(mol: *const Mol, class: []const u32, bond: BondIdx) ?u8 {
    return bondDescriptorIn(mol, SliceClasses{ .class = class }, bond);
}

/// The connected fragments of a molecule: its atoms grouped by fragment, in
/// increasing order within each, and the position of every atom in its
/// group.
const Fragments = struct {
    atoms: []AtomIdx,
    local_of: []u32,
    /// Atom -> fragment. Fragments are numbered by their lowest atom.
    of: []u32,
    /// Fragment -> offset of its group in `atoms`, with a final sentinel.
    offsets: []u32,

    fn find(allocator: Allocator, mol: *const Mol) Allocator.Error!Fragments {
        const n = mol.numAtoms();
        const atoms = try allocator.alloc(AtomIdx, n);
        errdefer allocator.free(atoms);
        const local_of = try allocator.alloc(u32, n);
        errdefer allocator.free(local_of);
        const frag = try allocator.alloc(u32, n);
        errdefer allocator.free(frag);
        @memset(frag, none);

        // `atoms` doubles as the queue of the flood fill.
        var counts: std.ArrayList(u32) = .empty;
        defer counts.deinit(allocator);
        for (0..n) |seed| {
            if (frag[seed] != none) continue;
            const f: u32 = @intCast(counts.items.len);
            frag[seed] = f;
            atoms[0] = @intCast(seed);
            var head: usize = 0;
            var tail: usize = 1;
            while (head < tail) : (head += 1) {
                const a = atoms[head];
                for (mol.bondsOf(a)) |bi| {
                    const nbr = mol.neighbor(a, bi);
                    if (frag[nbr] != none) continue;
                    frag[nbr] = f;
                    atoms[tail] = nbr;
                    tail += 1;
                }
            }
            try counts.append(allocator, @intCast(tail));
        }
        const offsets = try allocator.alloc(u32, counts.items.len + 1);
        errdefer allocator.free(offsets);
        offsets[0] = 0;
        for (counts.items, 0..) |c, f| offsets[f + 1] = offsets[f] + c;
        const filled = counts.items;
        @memset(filled, 0);
        for (0..n) |a| {
            const f = frag[a];
            local_of[a] = filled[f];
            atoms[offsets[f] + filled[f]] = @intCast(a);
            filled[f] += 1;
        }
        return .{ .atoms = atoms, .local_of = local_of, .of = frag, .offsets = offsets };
    }

    fn deinit(self: *Fragments, allocator: Allocator) void {
        allocator.free(self.atoms);
        allocator.free(self.local_of);
        allocator.free(self.of);
        allocator.free(self.offsets);
    }

    fn count(self: *const Fragments) usize {
        return self.offsets.len - 1;
    }
};

/// Bytes a certificate has beyond one per atom.
const cert_tail = 8;

/// Contribution of one bond between two ranks to the certificate. The sum
/// over the bonds does not depend on their order.
fn rankPairHash(a: u32, b: u32) u64 {
    var x = (@as(u64, @min(a, b)) << 32) | @max(a, b);
    x +%= 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Ranks fragment `f` on its own, with the exhaustive search if it has
/// undetermined stereo. Writes its certificate to `cert` and, if asked for,
/// the ranks of its atoms counted from `first_rank`. Returns the number of
/// complete rankings examined.
fn rankFragment(
    allocator: Allocator,
    mol: *const Mol,
    info: *const RingInfo,
    fragments: *const Fragments,
    f: usize,
    use_isotopes: bool,
    group_key: ?[]const u64,
    charge_key: ?[]const u16,
    ranks_out: ?[]u32,
    cert: []u8,
) Allocator.Error!usize {
    const lo = fragments.offsets[f];
    const atoms = fragments.atoms[lo..fragments.offsets[f + 1]];
    var ranker = try Ranker.init(allocator, mol, atoms, fragments.local_of, true);
    defer ranker.deinit();
    ranker.group_key = group_key;
    ranker.charge_key = charge_key;
    try ranker.initialClasses(info, use_isotopes);
    ranker.refine();
    ranker.refineStereo();
    var leaves: usize = 1;
    if (ranker.hasUnresolvedStereo()) {
        leaves = try ranker.breakTiesExhaustive(cert);
    } else {
        ranker.breakTies();
        ranker.certificate(cert);
    }
    if (ranks_out) |out| {
        for (atoms, 0..) |a, i| out[a] = lo + ranker.classOf(i);
    }
    return leaves;
}

/// Ranks every fragment on its own (`rankFragment`) and puts their blocks of
/// ranks in an order that does not depend on atom order: by the sorted
/// classes of their atoms under `whole`, the refinement of the whole
/// molecule, then by their certificates. Fragments equal in both are the
/// same stereoisomer, and which of them comes first changes nothing.
fn rankFragments(
    allocator: Allocator,
    mol: *const Mol,
    info: *const RingInfo,
    fragments: *const Fragments,
    whole: *const Ranker,
    use_isotopes: bool,
    group_key: ?[]const u64,
    charge_key: ?[]const u16,
    out: []u32,
) Allocator.Error!void {
    const n_frags = fragments.count();
    const n = mol.numAtoms();
    // Per fragment: its certificate at `offsets[f] + f * cert_tail`, and
    // the sorted classes of its atoms at `offsets[f]`.
    const certs = try allocator.alloc(u8, n + cert_tail * n_frags);
    defer allocator.free(certs);
    const classes = try allocator.alloc(u32, n);
    defer allocator.free(classes);
    // `whole` may read its atom list from `out`: take its classes before
    // any rank is written there.
    for (0..n_frags) |f| {
        const lo = fragments.offsets[f];
        const hi = fragments.offsets[f + 1];
        for (fragments.atoms[lo..hi], classes[lo..hi]) |a, *c| c.* = whole.of(a);
        std.mem.sort(u32, classes[lo..hi], {}, std.sort.asc(u32));
    }
    for (0..n_frags) |f| {
        const lo = fragments.offsets[f];
        const hi = fragments.offsets[f + 1];
        const cert = certs[lo + f * cert_tail ..][0 .. hi - lo + cert_tail];
        _ = try rankFragment(allocator, mol, info, fragments, f, use_isotopes, group_key, charge_key, out, cert);
    }
    const order = try allocator.alloc(u32, n_frags);
    defer allocator.free(order);
    for (order, 0..) |*o, f| o.* = @intCast(f);
    const Ctx = struct {
        fragments: *const Fragments,
        classes: []const u32,
        certs: []const u8,
        fn lessThan(c: @This(), x: u32, y: u32) bool {
            const ox = c.fragments.offsets;
            const cx = c.classes[ox[x]..ox[x + 1]];
            const cy = c.classes[ox[y]..ox[y + 1]];
            switch (std.mem.order(u32, cx, cy)) {
                .lt => return true,
                .gt => return false,
                .eq => {},
            }
            const kx = c.certs[ox[x] + x * cert_tail ..][0 .. cx.len + cert_tail];
            const ky = c.certs[ox[y] + y * cert_tail ..][0 .. cy.len + cert_tail];
            return switch (std.mem.order(u8, kx, ky)) {
                .lt => true,
                .gt => false,
                .eq => x < y,
            };
        }
    };
    std.mem.sort(u32, order, Ctx{ .fragments = fragments, .classes = classes, .certs = certs }, Ctx.lessThan);
    var next: u32 = 0;
    for (order) |f| {
        const lo = fragments.offsets[f];
        for (fragments.atoms[lo..fragments.offsets[f + 1]]) |a| out[a] = out[a] - lo + next;
        next += fragments.offsets[f + 1] - lo;
    }
}

/// Ranks the atoms of `mol`. Without tie breaking the result labels symmetry
/// classes (equal value = indistinguishable); with tie breaking it is a
/// permutation of 0..n-1. The caller owns the returned slice.
pub fn rankAtoms(allocator: Allocator, mol: *const Mol, info: *const RingInfo, options: Options) Allocator.Error![]u32 {
    if (!options.stereo or !options.stereo_groups or mol.stereo_groups.items.len == 0) {
        return rankAtomsKeyed(allocator, mol, info, options, null);
    }
    const key = try groupKeys(allocator, mol, info, options);
    defer allocator.free(key);
    return rankAtomsKeyed(allocator, mol, info, options, key);
}

/// Describes every atom's stereo group in a way that does not depend on atom
/// order or group numbers: the kind of group, then, refined round by round,
/// the classes of all members of the group. Two groups of the same kind
/// over the same atoms are thus told apart from one group over all of them,
/// and atoms that are symmetric in the graph but play different parts in
/// the groups get different classes. The rounds stop when the number of
/// classes no longer grows.
fn groupKeys(allocator: Allocator, mol: *const Mol, info: *const RingInfo, options: Options) Allocator.Error![]u64 {
    const n = mol.numAtoms();
    const key = try allocator.alloc(u64, n);
    errdefer allocator.free(key);
    @memset(key, 0);
    for (mol.stereo_groups.items) |g| {
        for (g.atoms) |a| key[a] = @as(u64, @backingInt(g.kind)) + 1;
    }
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    var members: std.ArrayList(u32) = .empty;
    defer members.deinit(allocator);
    var unbroken = options;
    unbroken.break_ties = false;
    var n_classes: usize = 0;
    var rounds: usize = 0;
    while (rounds <= n) : (rounds += 1) {
        const class = try rankAtomsKeyed(allocator, mol, info, unbroken, key);
        defer allocator.free(class);
        // Classes are numbered by the atoms below them, so distinct values
        // count the classes.
        @memset(seen, false);
        var count: usize = 0;
        for (class) |c| {
            if (!seen[c]) count += 1;
            seen[c] = true;
        }
        if (rounds > 0 and count <= n_classes) break;
        n_classes = count;
        for (mol.stereo_groups.items) |g| {
            members.clearRetainingCapacity();
            for (g.atoms) |a| try members.append(allocator, class[a]);
            std.mem.sort(u32, members.items, {}, std.sort.asc(u32));
            var h = std.hash.Wyhash.init(@backingInt(g.kind));
            h.update(std.mem.sliceAsBytes(members.items));
            // Never 0, which marks atoms outside any group.
            const value = h.final() | 1;
            for (g.atoms) |a| key[a] = value;
        }
    }
    return key;
}

fn rankAtomsKeyed(allocator: Allocator, mol: *const Mol, info: *const RingInfo, options: Options, group_key: ?[]const u64) Allocator.Error![]u32 {
    const n = mol.numAtoms();
    const out = try allocator.alloc(u32, n);
    errdefer allocator.free(out);
    // Atom list and its inverse for the whole molecule are both the
    // identity; `out` serves until the ranks are written.
    for (out, 0..) |*o, i| o.* = @intCast(i);

    const charge_key = if (options.aromatic_charges) try aromaticChargeKeys(allocator, mol) else null;
    defer if (charge_key) |k| allocator.free(k);

    var ranker = try Ranker.init(allocator, mol, out, out, options.stereo);
    defer ranker.deinit();
    ranker.group_key = group_key;
    ranker.charge_key = charge_key;
    try ranker.initialClasses(info, options.isotopes);
    ranker.refine();
    if (options.stereo) ranker.refineStereo();
    if (options.break_ties) {
        if (options.stereo and ranker.hasUnresolvedStereo()) {
            var fragments = try Fragments.find(allocator, mol);
            defer fragments.deinit(allocator);
            if (fragments.count() > 1) {
                try rankFragments(allocator, mol, info, &fragments, &ranker, options.isotopes, group_key, charge_key, out);
                return out;
            }
            _ = try ranker.breakTiesExhaustive(null);
        } else {
            ranker.breakTies();
        }
    }
    ranker.denseClasses(out);
    return out;
}

/// Per atom, a key for the charges of its aromatic system (atoms joined by
/// aromatic bonds) if that system holds a charged atom: one more than the
/// number of positive charges, times 256, plus the number of negative ones,
/// so that it is never 0. 0 for every other atom. Null if no aromatic atom
/// is charged. The caller owns the returned slice.
///
/// In a charged aromatic ring the charge moves from atom to atom with the
/// Kekule form (the two nitrogens of a 1,2,4-triazolium or an imidazolium,
/// the nitrogens of a tetrazolide), so the atom it was written on says
/// nothing about the molecule.
fn aromaticChargeKeys(allocator: Allocator, mol: *const Mol) Allocator.Error!?[]u16 {
    var any = false;
    for (mol.atoms.items) |a| any = any or (a.is_aromatic and a.formal_charge != 0);
    if (!any) return null;

    const n = mol.numAtoms();
    const unset = std.math.maxInt(u32);
    const system = try allocator.alloc(u32, n);
    defer allocator.free(system);
    @memset(system, unset);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    // Positive and negative charges per system.
    var pos: std.ArrayList(u32) = .empty;
    defer pos.deinit(allocator);
    var neg: std.ArrayList(u32) = .empty;
    defer neg.deinit(allocator);

    for (0..n) |start| {
        if (system[start] != unset or !mol.atoms.items[start].is_aromatic) continue;
        const id: u32 = @intCast(pos.items.len);
        try pos.append(allocator, 0);
        try neg.append(allocator, 0);
        system[start] = id;
        queue.clearRetainingCapacity();
        try queue.append(allocator, @intCast(start));
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const cur = queue.items[head];
            const charge: i32 = mol.atoms.items[cur].formal_charge;
            if (charge > 0) pos.items[id] += @intCast(charge);
            if (charge < 0) neg.items[id] += @intCast(-charge);
            for (mol.bondsOf(cur)) |bi| {
                const b = mol.bonds.items[bi];
                if (!(b.is_aromatic or b.order == .aromatic)) continue;
                const nbr = mol.neighbor(cur, bi);
                if (system[nbr] != unset or !mol.atoms.items[nbr].is_aromatic) continue;
                system[nbr] = id;
                try queue.append(allocator, nbr);
            }
        }
    }

    const key = try allocator.alloc(u16, n);
    for (key, system) |*k, sys| {
        k.* = 0;
        if (sys == unset) continue;
        const p = pos.items[sys];
        const q = neg.items[sys];
        if (p == 0 and q == 0) continue;
        const high: u16 = @min(p, 254) + 1;
        const low: u16 = @min(q, 255);
        k.* = (high << 8) | low;
    }
    return key;
}

/// Stereo certificates of the fragments of one molecule. A certificate is a
/// canonical description of the stereo marks of a fragment: equal for two
/// settings of the marks iff they describe the same stereoisomer. Charges
/// in aromatic systems count as the system's (`Options.aromatic_charges`):
/// two settings that differ only through where a delocalized charge was
/// written are the same stereoisomer.
pub const Certifier = struct {
    mol: *const Mol,
    info: *const RingInfo,
    fragments: Fragments,
    charge_key: ?[]u16,
    /// Working memory of one certificate, reused from call to call.
    scratch: std.heap.ArenaAllocator,

    pub fn init(allocator: Allocator, mol: *const Mol, info: *const RingInfo) Allocator.Error!Certifier {
        const charge_key = try aromaticChargeKeys(allocator, mol);
        errdefer if (charge_key) |k| allocator.free(k);
        return .{
            .mol = mol,
            .info = info,
            .fragments = try Fragments.find(allocator, mol),
            .charge_key = charge_key,
            .scratch = .init(allocator),
        };
    }

    pub fn deinit(self: *Certifier) void {
        const allocator = self.scratch.child_allocator;
        self.scratch.deinit();
        self.fragments.deinit(allocator);
        if (self.charge_key) |k| allocator.free(k);
    }

    pub fn numFragments(self: *const Certifier) usize {
        return self.fragments.count();
    }

    pub fn fragmentOf(self: *const Certifier, atom: AtomIdx) u32 {
        return self.fragments.of[atom];
    }

    /// Length of the certificate of fragment `f`.
    pub fn certificateSize(self: *const Certifier, f: usize) usize {
        return self.fragments.offsets[f + 1] - self.fragments.offsets[f] + cert_tail;
    }

    /// Number of atoms in fragment `f`.
    pub fn fragmentSize(self: *const Certifier, f: usize) usize {
        return self.fragments.offsets[f + 1] - self.fragments.offsets[f];
    }

    /// Writes the certificate of fragment `f` under the marks the molecule
    /// has now. Returns the number of complete rankings that had to be
    /// examined, a measure of the cost that does not depend on atom order.
    pub fn certificate(self: *Certifier, f: usize, out: []u8) Allocator.Error!usize {
        defer _ = self.scratch.reset(.retain_capacity);
        return rankFragment(self.scratch.allocator(), self.mol, self.info, &self.fragments, f, true, null, self.charge_key, null, out);
    }
};

/// Certificates of all fragments of `mol`, one after another: equal for two
/// molecules with the same constitution and atom order iff they are the
/// same stereoisomer. The caller owns the returned slice.
pub fn stereoCertificate(allocator: Allocator, mol: *const Mol, info: *const RingInfo) Allocator.Error![]u8 {
    var certifier = try Certifier.init(allocator, mol, info);
    defer certifier.deinit();
    const cert = try allocator.alloc(u8, mol.numAtoms() + cert_tail * certifier.numFragments());
    errdefer allocator.free(cert);
    var lo: usize = 0;
    for (0..certifier.numFragments()) |f| {
        const size = certifier.certificateSize(f);
        _ = try certifier.certificate(f, cert[lo..][0..size]);
        lo += size;
    }
    return cert;
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;
const valence = @import("valence.zig");

fn classesOf(smiles: []const u8, options: Options) ![]u32 {
    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    try valence.update(&m, false, null);
    const info = try m.ringInfo();
    return rankAtoms(testing.allocator, &m, info, options);
}

fn numClasses(smiles: []const u8) !usize {
    const c = try classesOf(smiles, .{ .break_ties = false });
    defer testing.allocator.free(c);
    var max: usize = 0;
    for (c) |v| max = @max(max, v + 1);
    return max;
}

test "symmetry classes" {
    try testing.expectEqual(@as(usize, 1), try numClasses("C1=CC=CC=C1"));
    try testing.expectEqual(@as(usize, 3), try numClasses("CCO"));
    try testing.expectEqual(@as(usize, 2), try numClasses("CC(C)(C)C"));
    try testing.expectEqual(@as(usize, 4), try numClasses("CCCCCCC"));
    try testing.expectEqual(@as(usize, 1), try numClasses("C12C3C4C1C5C2C3C45"));
    // Toluene: methyl, ipso, ortho, meta, para.
    try testing.expectEqual(@as(usize, 5), try numClasses("Cc1ccccc1"));
}

test "ring membership separates cyclopropane from cyclohexane carbons" {
    try testing.expectEqual(@as(usize, 2), try numClasses("C1CCCCC1.C1CC1.C1CC1"));
}

test "tie breaking gives a permutation" {
    const ranks = try classesOf("CC(C)(C)C1=CC=CC=C1", .{});
    defer testing.allocator.free(ranks);
    var seen: [10]bool = @splat(false);
    for (ranks) |r| {
        try testing.expect(!seen[r]);
        seen[r] = true;
    }
}

test "stereo separates otherwise equivalent atoms" {
    // Meso form: the two centres are mirror images of each other, so they
    // are distinguishable once configuration counts.
    const meso = try classesOf("F[C@H](Cl)C[C@@H](F)Cl", .{ .break_ties = false });
    defer testing.allocator.free(meso);
    try testing.expect(meso[1] != meso[4]);
    // Chiral form: a twofold axis swaps the two centres.
    const chiral = try classesOf("F[C@H](Cl)C[C@H](F)Cl", .{ .break_ties = false });
    defer testing.allocator.free(chiral);
    try testing.expect(chiral[1] == chiral[4]);
    // Without stereo both forms look the same.
    const flat = try classesOf("F[C@H](Cl)C[C@@H](F)Cl", .{ .break_ties = false, .stereo = false });
    defer testing.allocator.free(flat);
    try testing.expect(flat[1] == flat[4]);
}

/// Refinement by definition: in every round every atom is keyed and all
/// atoms are sorted. Quadratic and worse on symmetric input, but plainly
/// right; the incremental `Ranker` has to give the same ranks.
const Reference = struct {
    allocator: Allocator,
    mol: *const Mol,
    n: usize,
    class: []u32,
    n_classes: usize = 0,
    order: []u32,
    key_start: []u32,
    keys: []u64,
    scratch: []u32,

    fn init(allocator: Allocator, mol: *const Mol) !Reference {
        const n = mol.numAtoms();
        const key_start = try allocator.alloc(u32, n + 1);
        key_start[0] = 0;
        for (0..n) |i| key_start[i + 1] = key_start[i] + mol.degree(@intCast(i));
        return .{
            .allocator = allocator,
            .mol = mol,
            .n = n,
            .class = try allocator.alloc(u32, n),
            .order = try allocator.alloc(u32, n),
            .scratch = try allocator.alloc(u32, n),
            .key_start = key_start,
            .keys = try allocator.alloc(u64, key_start[n]),
        };
    }

    fn keysOf(self: *const Reference, atom: usize) []u64 {
        return self.keys[self.key_start[atom]..self.key_start[atom + 1]];
    }

    fn lessThan(self: *Reference, a: u32, b: u32) bool {
        if (self.class[a] != self.class[b]) return self.class[a] < self.class[b];
        return std.mem.order(u64, self.keysOf(a), self.keysOf(b)) == .lt;
    }

    fn refine(self: *Reference) void {
        const bonds = self.mol.bonds.items;
        while (true) {
            for (0..self.n) |i| {
                const ks = self.keysOf(i);
                for (self.mol.bondsOf(@intCast(i)), 0..) |bi, k| {
                    const nbr = bonds[bi].other(@intCast(i));
                    ks[k] = (@as(u64, self.class[nbr]) << 8) | @backingInt(bonds[bi].order);
                }
                std.mem.sort(u64, ks, {}, std.sort.asc(u64));
            }
            for (self.order, 0..) |*o, i| o.* = @intCast(i);
            std.mem.sort(u32, self.order, self, lessThan);
            var count: u32 = 0;
            for (self.order, 0..) |a, i| {
                if (i > 0) {
                    const p = self.order[i - 1];
                    if (self.class[p] != self.class[a] or !std.mem.eql(u64, self.keysOf(p), self.keysOf(a))) count += 1;
                }
                self.scratch[a] = count;
            }
            const new_count: usize = if (self.n == 0) 0 else count + 1;
            @memcpy(self.class, self.scratch);
            const stable = new_count == self.n_classes;
            self.n_classes = new_count;
            if (stable) return;
        }
    }

    fn refineStereo(self: *Reference) !void {
        const desc = try self.allocator.alloc(u8, self.n);
        const atom_done = try self.allocator.alloc(bool, self.n);
        const bond_done = try self.allocator.alloc(bool, self.mol.numBonds());
        @memset(atom_done, false);
        @memset(bond_done, false);
        while (true) {
            var changed = false;
            @memset(desc, 0);
            for (self.mol.atoms.items, 0..) |a, i| {
                if (a.chiral_tag == .none or atom_done[i]) continue;
                desc[i] = atomParity(self.mol, self.class, @intCast(i)) orelse continue;
                atom_done[i] = true;
                changed = true;
            }
            for (self.mol.bonds.items, 0..) |b, i| {
                if (b.stereo == .none or bond_done[i]) continue;
                const d = bondDescriptor(self.mol, self.class, @intCast(i)) orelse continue;
                desc[b.begin] = d;
                desc[b.end] = d;
                bond_done[i] = true;
                changed = true;
            }
            if (!changed) return;
            for (self.class, desc) |*c, d| c.* = c.* * 3 + d;
            self.n_classes = 0;
            self.refine();
        }
    }

    fn certificate(self: *const Reference, out: []u8) void {
        @memset(out, 0);
        for (self.mol.atoms.items, 0..) |a, i| {
            if (a.chiral_tag == .none) continue;
            out[self.class[i]] = atomParity(self.mol, self.class, @intCast(i)) orelse 0;
        }
        for (self.mol.bonds.items, 0..) |b, i| {
            if (b.stereo == .none) continue;
            const d = bondDescriptor(self.mol, self.class, @intCast(i)) orelse continue;
            out[self.class[b.begin]] = d + 2;
            out[self.class[b.end]] = d + 2;
        }
    }

    /// Moves `chosen`, or with null the first member, below the rest of
    /// class `target`.
    fn individualize(self: *Reference, target: u32, chosen: ?usize) void {
        var first = true;
        for (self.class, 0..) |*c, i| {
            const in_target = c.* == target;
            c.* = c.* * 2;
            if (!in_target) continue;
            const pick = if (chosen) |ch| i == ch else first;
            first = false;
            if (!pick) c.* += 1;
        }
        self.n_classes = 0;
        self.refine();
    }

    fn breakTies(self: *Reference) void {
        while (self.n_classes < self.n) {
            @memset(self.scratch, 0);
            for (self.class) |c| self.scratch[c] += 1;
            var target: u32 = 0;
            while (self.scratch[target] < 2) target += 1;
            self.individualize(target, null);
        }
    }

    fn unresolvedClass(self: *const Reference) ?u32 {
        var best: ?u32 = null;
        for (self.mol.atoms.items, 0..) |a, i| {
            if (a.chiral_tag == .none or atomParity(self.mol, self.class, @intCast(i)) != null) continue;
            self.tied(@intCast(i), null, &best);
        }
        for (self.mol.bonds.items, 0..) |b, i| {
            if (b.stereo == .none or bondDescriptor(self.mol, self.class, @intCast(i)) != null) continue;
            self.tied(b.begin, @intCast(i), &best);
            self.tied(b.end, @intCast(i), &best);
        }
        return best;
    }

    fn hasUnresolvedStereo(self: *const Reference) bool {
        for (self.mol.atoms.items, 0..) |a, i| {
            if (a.chiral_tag != .none and atomParity(self.mol, self.class, @intCast(i)) == null) return true;
        }
        for (self.mol.bonds.items, 0..) |b, i| {
            if (b.stereo != .none and bondDescriptor(self.mol, self.class, @intCast(i)) == null) return true;
        }
        return false;
    }

    fn tied(self: *const Reference, atom: AtomIdx, skip: ?BondIdx, best: *?u32) void {
        const bonds = self.mol.bondsOf(atom);
        for (bonds, 0..) |b1, k| {
            if (skip != null and skip.? == b1) continue;
            const c1 = self.class[self.mol.neighbor(atom, b1)];
            for (bonds[k + 1 ..]) |b2| {
                if (skip != null and skip.? == b2) continue;
                if (self.class[self.mol.neighbor(atom, b2)] != c1) continue;
                if (best.* == null or c1 < best.*.?) best.* = c1;
            }
        }
    }

    const Search = struct { best_class: []u32, best_cert: []u8, cert: []u8, have_best: bool = false };

    fn explore(self: *Reference, search: *Search) !void {
        if (self.n_classes < self.n) try self.refineStereo();
        if (self.n_classes == self.n) {
            self.certificate(search.cert);
            if (!search.have_best or std.mem.order(u8, search.cert, search.best_cert) == .lt) {
                search.have_best = true;
                @memcpy(search.best_cert, search.cert);
                @memcpy(search.best_class, self.class);
            }
            return;
        }
        const target = self.unresolvedClass() orelse {
            self.breakTies();
            return self.explore(search);
        };
        const saved = try self.allocator.dupe(u32, self.class);
        const saved_count = self.n_classes;
        for (saved, 0..) |c, i| {
            if (c != target) continue;
            @memcpy(self.class, saved);
            self.n_classes = saved_count;
            self.individualize(target, i);
            try self.explore(search);
        }
    }

    /// Ranks from the initial classes of `ranker`.
    fn rank(arena: Allocator, mol: *const Mol, ranker: *Ranker, options: Options) ![]u32 {
        var self = try Reference.init(arena, mol);
        ranker.denseClasses(self.class);
        self.refine();
        if (options.stereo) try self.refineStereo();
        if (options.break_ties) {
            if (options.stereo and self.hasUnresolvedStereo()) {
                var search: Search = .{
                    .best_class = try arena.alloc(u32, self.n),
                    .best_cert = try arena.alloc(u8, self.n),
                    .cert = try arena.alloc(u8, self.n),
                };
                try self.explore(&search);
                return search.best_class;
            }
            self.breakTies();
        }
        return self.class;
    }
};

fn expectMatchesReference(smiles: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    try valence.update(&m, false, null);
    @import("stereo.zig").assignBondStereoFromDirections(&m);
    const info = try m.ringInfo();
    const identity = try arena.alloc(u32, m.numAtoms());
    for (identity, 0..) |*o, i| o.* = @intCast(i);

    for ([_]Options{
        .{},
        .{ .break_ties = false },
        .{ .stereo = false, .isotopes = false },
        .{ .stereo = false, .break_ties = false },
    }) |options| {
        var ranker = try Ranker.init(arena, &m, identity, identity, options.stereo);
        try ranker.initialClasses(info, options.isotopes);
        const expected = try Reference.rank(arena, &m, &ranker, options);
        const got = try rankAtoms(arena, &m, info, options);
        testing.expectEqualSlices(u32, expected, got) catch |err| {
            std.debug.print("ranks differ for {s} with {any}\n", .{ smiles, options });
            return err;
        };
    }
}

test "incremental refinement gives the ranks of the plain algorithm" {
    const cases = [_][]const u8{
        "",
        "C",
        "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        "C.C.C.C.C.C.CC.CC.CC.CCC.CCC.O.O.CO.OC",
        "CC(C)(C)C(C(C)(C)C)C(C)(C)C",
        "C(C(C)(C)C)(C(C)(C)C)(C(C)(C)C)C(C)(C)C",
        "C(CCCCCC)(CCCCCC)(CCCCCC)CCCCCC",
        "C(CCCCCC)(CCCCCC)(CCCCCN)CCCCCO",
        "C1CCCCCCCCCCC1",
        "C1CC1C1CC1C1CC1C1CC1C1CC1",
        "C12C3C4C1C5C2C3C45",
        "C1C2CC3CC1CC(C2)C3",
        "c1ccc2cc3cc4ccccc4cc3cc2c1",
        "c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccccc1",
        "c12c3c4c5c1c1c6c7c2c2c8c3c3c9c4c4c%10c5c5c1c1c6c6c%11c7c2c2c7c8c3c3c8c9c4c4c9c%10c5c5c1c1c6c6c%11c2c2c7c3c3c8c4c4c9c5c1c1c6c2c3c41",
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)O",
        "N[C@@H](C)C(=O)N[C@H](C)C(=O)N[C@@H](C)C(=O)N[C@H](C)C(=O)O",
        "F[C@H](Cl)C[C@@H](F)Cl",
        "F[C@H](Cl)C[C@H](F)Cl",
        "C/C=C/C=C/C=C/C=C/C",
        "C/C=C\\C=C/C=C\\C=C/C",
        "OC(=O)/C=C/C(=O)O.OC(=O)/C=C\\C(=O)O",
        "C[C@H]1CC[C@@H](C)CC1",
        "C[C@H]1CC[C@H](C)CC1",
        "O[C@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
        "O[C@@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
        "C[C@H]1C[C@@H](C)C[C@H](C)C1",
        "[C@H]1(C)CC[C@]12CC[C@@H]2C",
        "C[C@@H]1CC[C@H](CC1)[C@H]1CC[C@@H](C)CC1",
        "[13CH3]C([13CH3])(C)C",
        "[Na+].[Na+].[O-]C(=O)CC(=O)[O-]",
        "C1CC2CCC1CC2.C1CC2CCC1CC2",
        "N[C@@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CO)C(=O)O",
        "CC1(C)C2CCC1(C)C(=O)C2",
        "[Fe](C)(C)(C)(C)(C)C",
        "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C",
    };
    for (cases) |smiles| try expectMatchesReference(smiles);
}

test "ranking a long chain or many fragments is not quadratic" {
    const allocator = testing.allocator;
    const n = 10000;
    {
        const chain = try allocator.alloc(u8, n);
        defer allocator.free(chain);
        @memset(chain, 'C');
        const ranks = try classesOf(chain, .{});
        defer allocator.free(ranks);
        // The ends rank first, then the atoms next to them, and so on.
        try testing.expectEqual(@as(u32, 0), ranks[0]);
        try testing.expectEqual(@as(u32, 1), ranks[n - 1]);
        try testing.expectEqual(@as(u32, n - 1), ranks[n / 2]);
    }
    {
        const methanes = try allocator.alloc(u8, 2 * n - 1);
        defer allocator.free(methanes);
        for (methanes, 0..) |*c, i| c.* = if (i % 2 == 0) 'C' else '.';
        const ranks = try classesOf(methanes, .{});
        defer allocator.free(ranks);
        for (ranks, 0..) |r, i| try testing.expectEqual(@as(u32, @intCast(i)), r);
    }
}

test "fragments ranked one at a time take ranks that do not depend on their order" {
    // The cyclohexane's marks are not determined by refinement, so each
    // fragment is ranked on its own; the order of their blocks of ranks
    // must not follow the order the fragments were written in.
    const pairs = [_][2][]const u8{
        .{ "C[C@H]1CC[C@H](C)CC1.OCC", "OCC.C[C@H]1CC[C@H](C)CC1" },
        .{ "C[C@H]1CC[C@@H](C)CC1.C[C@H]1CC[C@H](C)CC1", "C[C@H]1CC[C@H](C)CC1.C[C@H]1CC[C@@H](C)CC1" },
    };
    for (pairs) |pair| {
        const a = try classesOf(pair[0], .{});
        defer testing.allocator.free(a);
        const b = try classesOf(pair[1], .{});
        defer testing.allocator.free(b);
        // The second fragment of `a` is the first of `b`.
        const split_a = std.mem.indexOfScalar(u8, pair[0], '.').?;
        var first_len: usize = 0;
        for (pair[0][0..split_a]) |c| first_len += @intFromBool(std.ascii.isAlphabetic(c) and c != 'H');
        const second_len = a.len - first_len;
        try testing.expectEqualSlices(u32, a[0..first_len], b[second_len..]);
        try testing.expectEqualSlices(u32, a[first_len..], b[0..second_len]);
    }
}

test "fragments with undetermined stereo are searched one at a time" {
    // 60 copies each of cis- and trans-1,4-dimethylcyclohexane: searched
    // together, the ways of breaking their ties would multiply.
    const allocator = testing.allocator;
    const unit = "C[C@H]1CC[C@@H](C)CC1.C[C@H]1CC[C@H](C)CC1.";
    const copies = 60;
    const smiles = try allocator.alloc(u8, unit.len * copies - 1);
    defer allocator.free(smiles);
    for (smiles, 0..) |*c, i| c.* = unit[i % unit.len];

    var m = try parseRaw(allocator, smiles, null);
    defer m.deinit();
    try valence.update(&m, false, null);
    const info = try m.ringInfo();
    const ranks = try rankAtoms(allocator, &m, info, .{});
    defer allocator.free(ranks);
    const seen = try allocator.alloc(bool, ranks.len);
    defer allocator.free(seen);
    @memset(seen, false);
    for (ranks) |r| {
        try testing.expect(!seen[r]);
        seen[r] = true;
    }
    // Every copy is ranked like the first one of its kind, in a block of
    // ranks of its own.
    const per_frag = 8;
    const per_unit = 2 * per_frag;
    for (ranks, 0..) |r, i| {
        const base = i - i % per_frag;
        const first = i % per_unit - i % per_frag;
        const low = std.mem.min(u32, ranks[base..][0..per_frag]);
        const first_low = std.mem.min(u32, ranks[first..][0..per_frag]);
        try testing.expectEqual(ranks[first + i % per_frag] - first_low, r - low);
        try testing.expect(r - low < per_frag);
    }
}
