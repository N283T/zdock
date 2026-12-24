//! Resonance structures: a port of RDKit's `ResonanceMolSupplier`
//! (`Code/GraphMol/Resonance.cpp`).
//!
//! The molecule is kekulized and split into conjugated groups (connected
//! sets of conjugated bonds). For each group every arrangement of bond
//! orders is enumerated by RDKit's depth-first walk, which only lets an
//! atom take a bond order it can complete its octet with (allowing for a
//! formal charge where RDKit does); the non-bonded electrons left over are
//! then placed to complete as many octets as possible, and formal charges
//! follow. RDKit's filters decide which structures stay:
//!
//! - charges between -2 and +1; no carbocation on a multiply bonded
//!   carbon; no two charged neighbours left of nitrogen; no cumulated
//!   double bonds on aromatic atoms;
//! - without `allow_incomplete_octets`, only the structures with the
//!   fewest missing electrons, and no incomplete octet right of carbon next
//!   to an anion;
//! - without `allow_charge_separation`, no charge separation when a
//!   structure without one exists; without `unconstrained_cations`, no
//!   cation right of nitrogen when a structure without one exists, and
//!   cations left of nitrogen only in positively charged groups without
//!   nitrogen; without `unconstrained_anions`, anions left of nitrogen only
//!   in negatively charged groups.
//!
//! Structures that put the same valences and lone pairs on every atom count
//! once (RDKit without `KEKULE_ALL`). The structures of the molecule are
//! the combinations of those of its groups, at most `max_structs`.
//!
//! What differs from RDKit (see "Resonance structures" in
//! `docs/rdkit-differences.md`): the structures are returned sorted by
//! RDKit's measures of importance (missing electrons, number of charges,
//! electronegativity-weighted charges, distances between charges) and then
//! by canonical SMILES, not by RDKit's last criteria, which are sums of
//! atom and bond indices; structures that are the same molecule (the two
//! oxygens of a carboxylate) are returned once; `KEKULE_ALL` is not
//! implemented; and when there are more than `max_structs` combinations the
//! first ones in that order are kept rather than RDKit's breadth-first
//! selection.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const stereo = @import("stereo.zig");
const kekulize_mod = @import("kekulize.zig");
const valence = @import("valence.zig");
const sanitize_mod = @import("sanitize.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Error = Allocator.Error;

pub const Options = struct {
    /// Keep structures with less complete octets than the best one.
    allow_incomplete_octets: bool = false,
    /// Keep charge-separated structures even when uncharged ones exist.
    allow_charge_separation: bool = false,
    /// Allow cations right of nitrogen and left of nitrogen with
    /// incomplete octets anywhere (implies the two above).
    unconstrained_cations: bool = false,
    /// Allow anions left of nitrogen anywhere (implies
    /// `allow_charge_separation`).
    unconstrained_anions: bool = false,
    max_structs: usize = 1000,
    /// How many steps the search for the structures of the molecule's
    /// conjugated groups may take (a bond order tried, or a way of placing
    /// the non-bonded electrons). The walk is RDKit's and grows
    /// exponentially with the size of a group that has many charged
    /// atoms; past the limit the structures found so far are returned
    /// and `Result.truncated` is set. RDKit has no such limit.
    max_steps: usize = default_max_steps,
};

/// A few seconds of search. Six molecules of the CCD need more, a fullerene
/// and oligomers of charged aromatic units among them, and for none of
/// them does a limit 60 times as high find another structure.
pub const default_max_steps: usize = 1 << 24;

/// What is left of `Options.max_steps`.
const Budget = struct {
    left: usize,
    spent: bool = false,

    fn step(self: *Budget) bool {
        if (self.left == 0) {
            self.spent = true;
            return false;
        }
        self.left -= 1;
        return true;
    }
};

const Flags = struct {
    incomplete: bool,
    separation: bool,
    cations: bool,
    anions: bool,

    fn from(o: Options) Flags {
        return .{
            .incomplete = o.allow_incomplete_octets or o.unconstrained_cations,
            .separation = o.allow_charge_separation or o.unconstrained_cations or o.unconstrained_anions,
            .cations = o.unconstrained_cations,
            .anions = o.unconstrained_anions,
        };
    }
};

/// The resonance structures of a molecule as molecules and canonical
/// SMILES, most important first.
pub const Result = struct {
    allocator: Allocator,
    mols: []Mol,
    smiles: [][]u8,
    /// The search stopped at `Options.max_steps`: structures may be
    /// missing, and which ones can depend on the order of the atoms.
    truncated: bool = false,

    pub fn deinit(self: *Result) void {
        for (self.mols) |*m| m.deinit();
        for (self.smiles) |s| self.allocator.free(s);
        self.allocator.free(self.mols);
        self.allocator.free(self.smiles);
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// One conjugated group

const AtomFlag = struct {
    const last_bond: u8 = 1 << 0;
    const definitive: u8 = 1 << 1;
    const stacked: u8 = 1 << 2;
    const has_multiple_bond: u8 = 1 << 3;
};

const AtomE = struct {
    nb: u8 = 0,
    tv: u8 = 0,
    fc: i8 = 0,
    flags: u8 = 0,

    fn has(self: AtomE, f: u8) bool {
        return self.flags & f != 0;
    }
};

const BondE = struct {
    bo: u8 = 1,
    definitive: bool = false,
};

const ce_cation_right_of_n: u8 = 1 << 0;
const ce_cation: u8 = 1 << 1;
const ce_anion: u8 = 1 << 2;

const Metrics = struct {
    abs_fc: i32 = 0,
    same_dist: i32 = 0,
    opp_dist: i32 = 0,
    nb_missing: i32 = 0,
    wtd_fc: i32 = 0,
};

/// RDKit's `ConjElectrons`: atoms and bonds of one group, indexed locally
/// in the order of their molecule indices.
const CE = struct {
    atoms: []AtomE,
    bonds: []BondE,
    curr: u32,
    total_fc: i32,
    allowed_chg_left_of_n: i32,
    flags: u8 = 0,
    metrics: Metrics = .{},
    stack: std.ArrayList(u32) = .empty,

    fn clone(self: *const CE, a: Allocator) Error!*CE {
        const out = try a.create(CE);
        out.* = self.*;
        out.atoms = try a.dupe(AtomE, self.atoms);
        out.bonds = try a.dupe(BondE, self.bonds);
        out.stack = .empty;
        try out.stack.appendSlice(a, self.stack.items);
        return out;
    }

    /// Makes `self` a copy of `other`, a structure of the same group, in
    /// the memory `self` already has.
    fn copyFrom(self: *CE, a: Allocator, other: *const CE) Error!void {
        const atoms = self.atoms;
        const bonds = self.bonds;
        var stack = self.stack;
        @memcpy(atoms, other.atoms);
        @memcpy(bonds, other.bonds);
        stack.clearRetainingCapacity();
        try stack.appendSlice(a, other.stack.items);
        self.* = other.*;
        self.atoms = atoms;
        self.bonds = bonds;
        self.stack = stack;
    }

    fn decr(self: *CE, d: u32) void {
        // RDKit throws here; the walk never asks for more than there is.
        self.curr -%= d;
    }

    fn hasCationRightOfN(self: *const CE) bool {
        return self.flags & ce_cation_right_of_n != 0;
    }

    fn hasChargeSeparation(self: *const CE) bool {
        return self.flags & ce_cation != 0 and self.flags & ce_anion != 0;
    }

    /// Atom valences and lone pairs, RDKit's FP_ATOMS fingerprint.
    fn fingerprint(self: *const CE, a: Allocator) Error![]u8 {
        const fp = try a.alloc(u8, self.atoms.len);
        for (self.atoms, fp) |ae, *f| f.* = (ae.tv & 0x0f) | (ae.nb << 4);
        return fp;
    }
};

/// Everything about a group that does not change during the enumeration.
const Group = struct {
    mol: *const Mol,
    /// Molecule atom of each local atom, ascending.
    atoms: []AtomIdx,
    /// Molecule bond of each local bond, ascending.
    bonds: []BondIdx,
    /// Local index of each molecule atom / bond, or none.
    local_atom: []u32,
    local_bond: []u32,
    oe: []u8,
    aromatic: []bool,
    flags: Flags,
    /// Topological distances between the group's atoms.
    dist: []u32,
    /// Total formal charge of the conjugated atoms.
    total_fc: i32,

    const none = std.math.maxInt(u32);

    fn atomOf(self: *const Group, i: u32) AtomIdx {
        return self.atoms[i];
    }

    fn hasOctet(self: *const Group, ae: AtomE) bool {
        _ = self;
        return @as(u32, ae.nb) + @as(u32, ae.tv) * 2 == 8;
    }

    /// RDKit's `neededNbForOctet`, with its unsigned arithmetic.
    fn needed(ae: AtomE) u32 {
        return @as(u32, 8) -% (2 * @as(u32, ae.tv) + ae.nb);
    }

    /// RDKit's `allConjBondsDefinitiveBut`.
    fn allDefinitiveBut(self: *const Group, ce: *CE, i: u32, bi: u32) void {
        const m = self.mol;
        for (m.bondsOf(self.atoms[i])) |gb| {
            const lb = self.local_bond[gb];
            if (lb == none or lb == bi) continue;
            if (!ce.bonds[lb].definitive) return;
        }
        ce.atoms[i].flags |= AtomFlag.last_bond;
    }

    /// RDKit's `isNbrCharged`.
    fn isNbrCharged(self: *const Group, ce: *const CE, i: u32, bo: u32, oe_constraint: u32) bool {
        const m = self.mol;
        const ga = self.atoms[i];
        for (m.bondsOf(ga)) |gb| {
            const lb = self.local_bond[gb];
            if (lb == none) continue;
            const nbr = self.local_atom[m.neighbor(ga, gb)];
            if (nbr == none) continue;
            const be = ce.bonds[lb];
            const ae = ce.atoms[nbr];
            const res = ((be.definitive and !self.hasOctet(ae)) or
                (!be.definitive and ae.has(AtomFlag.definitive) and self.oe[nbr] < 5 - bo)) and
                (oe_constraint == 0 or self.oe[nbr] == oe_constraint);
            if (res) return true;
        }
        return false;
    }

    /// RDKit's `canAddBondWithOrder`: bit 0 can add, bit 1 needs a charge.
    fn canAdd(self: *const Group, ce: *const CE, i: u32, bo: u32) u8 {
        const ae = ce.atoms[i];
        var can: u8 = @intFromBool(!ae.has(AtomFlag.definitive));
        if (can != 0) can = @intFromBool(ae.tv <= 5 - bo);
        if (can != 0 and ae.has(AtomFlag.last_bond)) {
            const oe = self.oe[i];
            const right_of_c: u32 = if (oe > 4) 1 else 0;
            var fc_inc: u32 = 0;
            if (right_of_c != 0) {
                fc_inc = if (!self.isNbrCharged(ce, i, bo, 4)) 1 else 0;
            } else {
                const isnc = self.isNbrCharged(ce, i, bo, 0);
                fc_inc = if ((!isnc and !(ce.allowed_chg_left_of_n == 0 and ce.total_fc != 0)) or
                    (isnc and bo == 3 and oe < 5)) 1 else 0;
            }
            const e: u32 = @as(u32, oe) + ae.tv - 1 + bo;
            can = @intFromBool(e + fc_inc + right_of_c >= 8);
            if (can != 0 and e < 8) {
                if (ce.total_fc != 0 or self.flags.cations or self.flags.anions or right_of_c != 0) {
                    can |= 2;
                } else {
                    can = 0;
                }
            }
        }
        return can;
    }

    fn findAllowedBonds(self: *const Group, ce: *CE, i: u32, bi: u32) u8 {
        self.allDefinitiveBut(ce, i, bi);
        var res: u8 = 0;
        for (0..3) |k| res |= self.canAdd(ce, i, @intCast(k + 1)) << @intCast(k * 2);
        return res;
    }

    /// RDKit's `finalizeAtom`.
    fn finalizeAtom(self: *const Group, ce: *CE, i: u32) void {
        if (self.oe[i] >= 5) return;
        const nb = needed(ce.atoms[i]);
        if (nb == 0) return;
        var fc: i32 = @intCast(nb / 2);
        if (ce.allowed_chg_left_of_n != 0) {
            if (ce.allowed_chg_left_of_n < 0) fc = -fc;
            ce.allowed_chg_left_of_n -= fc;
        }
    }

    fn setOrder(self: *const Group, ce: *CE, bi: u32, bo: u8) void {
        const b = self.mol.bonds.items[self.bonds[bi]];
        ce.atoms[self.local_atom[b.begin]].tv +%= bo - 1;
        ce.atoms[self.local_atom[b.end]].tv +%= bo - 1;
        ce.bonds[bi].definitive = true;
        ce.decr(@as(u32, bo) * 2);
        ce.bonds[bi].bo = bo;
    }

    fn pushStack(ce: *CE, a: Allocator, i: u32) Error!void {
        if (ce.atoms[i].has(AtomFlag.stacked)) return;
        ce.atoms[i].flags |= AtomFlag.stacked;
        try ce.stack.append(a, i);
    }

    fn popStack(ce: *CE) ?u32 {
        while (ce.stack.pop()) |i| {
            ce.atoms[i].flags &= ~AtomFlag.stacked;
            if (!ce.atoms[i].has(AtomFlag.definitive)) return i;
        }
        return null;
    }

    /// RDKit's `checkChargesAndBondOrders`.
    fn checkCharges(self: *const Group, ce: *CE) bool {
        var incomplete_right_of_c = false;
        var nitrogen_group = false;
        var pos_left_of_n = false;
        var neg_left_of_n = false;
        for (ce.atoms, 0..) |ae, i| {
            if (!(ae.fc < 2 and ae.fc > -3)) return false;
            if (ae.fc > 0) ce.flags |= ce_cation else if (ae.fc < 0) ce.flags |= ce_anion;
            const oe = self.oe[i];
            if (oe > 4) {
                if (oe == 5) nitrogen_group = true;
                if (!self.hasOctet(ae)) incomplete_right_of_c = true;
                if (ae.fc > 0 and oe > 5) ce.flags |= ce_cation_right_of_n;
            } else {
                if (ae.fc < 0) neg_left_of_n = true else if (ae.fc > 0) pos_left_of_n = true;
            }
            if (incomplete_right_of_c and neg_left_of_n) return false;
        }
        if (pos_left_of_n and !self.flags.cations) {
            if (!(ce.total_fc > 0 and ce.flags & ce_anion == 0 and !nitrogen_group)) return false;
        }
        if (neg_left_of_n and !self.flags.anions) {
            if (!(ce.total_fc < 0 and ce.flags & ce_cation == 0)) return false;
        }
        if (!self.flags.incomplete) {
            if (incomplete_right_of_c and ce.flags & ce_anion != 0) return false;
        }
        for (ce.bonds, 0..) |be, bi| {
            const b = self.mol.bonds.items[self.bonds[bi]];
            const ends = [2]u32{ self.local_atom[b.begin], self.local_atom[b.end] };
            for (ends) |i| {
                if (be.bo > 1 and self.aromatic[i]) {
                    if (ce.atoms[i].has(AtomFlag.has_multiple_bond)) return false;
                    ce.atoms[i].flags |= AtomFlag.has_multiple_bond;
                }
                if (self.oe[i] < 5) {
                    if (!(be.bo == 1 or (be.bo > 1 and ce.atoms[i].fc < 1))) return false;
                }
            }
            const a0 = ce.atoms[ends[0]];
            const a1 = ce.atoms[ends[1]];
            if (self.oe[ends[0]] < 5 and a0.fc != 0 and self.oe[ends[1]] < 5 and a1.fc != 0) return false;
        }
        return true;
    }

    fn computeMetrics(self: *const Group, ce: *CE) void {
        var m: Metrics = .{};
        for (ce.atoms, 0..) |ae, i| {
            m.abs_fc += @intCast(@abs(ae.fc));
            const z = self.mol.atoms.items[self.atoms[i]].atomic_num;
            const en: i32 = if (z < allen.len) allen[z] else 1000;
            m.wtd_fc += @as(i32, ae.fc) * en;
            m.nb_missing +%= @bitCast(needed(ae));
        }
        const n = ce.atoms.len;
        for (0..n) |i| {
            if (ce.atoms[i].fc == 0) continue;
            for (i + 1..n) |j| {
                if (ce.atoms[j].fc == 0) continue;
                const d: i32 = @intCast(self.dist[i * n + j]);
                if (@as(i32, ce.atoms[i].fc) * ce.atoms[j].fc > 0) m.same_dist += d else m.opp_dist += d;
            }
        }
        ce.metrics = m;
    }
};

/// 1000 times the Allen electronegativity, as in RDKit.
const allen = [_]i32{
    1000, 2300, 4160, 912,  1576, 2051, 2544, 3066, 3610, 4193, 4789, 869,
    1293, 1613, 1916, 2253, 2589, 2869, 3242, 734,  1034, 1190, 1380, 1530,
    1650, 1750, 1800, 1840, 1880, 1850, 1590, 1756, 1994, 2211, 2434, 2685,
    2966, 706,  963,  1120, 1320, 1410, 1470, 1510, 1540, 1560, 1590, 1870,
    1520, 1656, 1824, 1984, 2158, 2359, 2582, 659,  881,  1000, 1000, 1000,
    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1090,
    1160, 1340, 1470, 1600, 1650, 1680, 1720, 1920, 1760, 1789, 1854, 2010,
    2190, 2390, 2600, 670,  890,
};

const Stats = struct {
    init: bool = false,
    no_cations_right_of_n: bool = false,
    no_charge_separation: bool = false,
    min_nb_missing: u32 = 0,
};

/// The structures kept for a group (RDKit's `ceMap`), in the order they
/// were stored.
const Store = struct {
    items: std.ArrayList(*CE) = .empty,
    fps: std.StringHashMapUnmanaged(void) = .empty,

    /// The test of RDKit's `checkMetrics`, against final statistics.
    fn checkMetrics(g: *const Group, ce: *const CE, stats: Stats) bool {
        const missing: u32 = @bitCast(ce.metrics.nb_missing);
        if ((!g.flags.incomplete and missing > stats.min_nb_missing) or
            (!g.flags.cations and ce.hasCationRightOfN() and stats.no_cations_right_of_n) or
            (!g.flags.separation and ce.hasChargeSeparation() and stats.no_charge_separation)) return false;
        return true;
    }

    /// RDKit's `storeFP`: false when the fingerprint is already there.
    fn store(self: *Store, a: Allocator, ce: *CE) Error!bool {
        const fp = try ce.fingerprint(a);
        const gop = try self.fps.getOrPut(a, fp);
        if (gop.found_existing) {
            // The last allocation of an arena: given back.
            a.free(fp);
            return false;
        }
        try self.items.append(a, ce);
        return true;
    }

    /// RDKit's `assignFormalChargesAndStore`.
    fn assignAndStore(self: *Store, a: Allocator, g: *const Group, ce: *CE) Error!bool {
        for (ce.atoms, 0..) |*ae, i| {
            ae.fc = @truncate(@as(i32, g.oe[i]) - (@as(i32, ae.nb) + ae.tv));
        }
        if (!g.checkCharges(ce)) return false;
        g.computeMetrics(ce);
        return self.store(a, ce);
    }

    /// The structures RDKit's `checkMetrics` keeps, judged against every
    /// stored structure. RDKit updates its statistics as structures come
    /// and never takes back that a structure without charge separation
    /// (or without a cation right of N) exists, even when that structure is
    /// later dropped for a less complete octet; so what it keeps depends on
    /// the order of the walk (none of the structures of `[N-]=[N+]=CC(C)=O`
    /// against both of `CC(=O)C=[N+]=[N-]`). Here the statistics come from
    /// all structures first.
    fn kept(self: *Store, a: Allocator, g: *const Group) Error![]*CE {
        var stats: Stats = .{};
        for (self.items.items) |ce| {
            const missing: u32 = @bitCast(ce.metrics.nb_missing);
            if (!stats.init or missing < stats.min_nb_missing) {
                stats.init = true;
                stats.min_nb_missing = missing;
            }
        }
        for (self.items.items) |ce| {
            const missing: u32 = @bitCast(ce.metrics.nb_missing);
            if (g.flags.incomplete or missing <= stats.min_nb_missing) {
                if (!ce.hasCationRightOfN()) stats.no_cations_right_of_n = true;
                if (!ce.hasChargeSeparation()) stats.no_charge_separation = true;
            }
        }
        var out: std.ArrayList(*CE) = .empty;
        for (self.items.items) |ce| {
            if (checkMetrics(g, ce, stats)) try out.append(a, ce);
        }
        return out.items;
    }
};

/// RDKit's `enumerateNonBonded`.
fn enumerateNonBonded(a: Allocator, g: *const Group, ce: *CE, store: *Store, budget: *Budget) Error!void {
    var ai_vec: std.ArrayList(u32) = .empty;
    var nb_total: u32 = 0;
    for (ce.atoms, 0..) |ae, i| {
        const nb = Group.needed(ae);
        if (nb != 0) {
            nb_total +%= nb;
            try ai_vec.append(a, @intCast(i));
        }
    }
    if (nb_total > ce.curr) {
        const missing_e = nb_total - ce.curr;
        const num_cand = (missing_e - 1) / 2 + 1;
        // RDKit's `getNumCombStartV`.
        var num_comb: u64 = 1;
        var v: u64 = 0;
        var k: u64 = 0;
        while (k < num_cand) : (k += 1) {
            if (ai_vec.items.len < k or k >= 64) return;
            num_comb *= ai_vec.items.len - k;
            num_comb /= k + 1;
            v |= @as(u64, 1) << @intCast(k);
        }
        if (num_comb > 1 << 20) return;
        // A structure the store did not keep is reused for the next.
        var spare: ?*CE = null;
        var c: u64 = 0;
        while (c < num_comb) : (c += 1) {
            if (!budget.step()) return;
            const copy = if (spare) |sp| blk: {
                spare = null;
                try sp.copyFrom(a, ce);
                break :blk sp;
            } else try ce.clone(a);
            var vc = v;
            for (ai_vec.items) |i| {
                var e = Group.needed(copy.atoms[i]);
                if (vc & 1 != 0) e -%= 2;
                copy.decr(e);
                copy.atoms[i].nb = @truncate(e);
                vc >>= 1;
            }
            if (!try store.assignAndStore(a, g, copy)) spare = copy;
            // RDKit's `updateV`: next combination with the same bit count.
            const t = (v | (v -% 1)) +% 1;
            v = t | ((((t & (~t +% 1)) / (v & (~v +% 1))) >> 1) -% 1);
        }
    } else if (nb_total == ce.curr) {
        const copy = try ce.clone(a);
        for (copy.atoms) |*ae| {
            const nb = @min(Group.needed(ae.*), copy.curr);
            copy.decr(nb);
            ae.nb = @truncate(nb);
        }
        _ = try store.assignAndStore(a, g, copy);
    }
}

/// RDKit's `buildCEMap` for one group: all kept structures.
fn buildGroup(a: Allocator, g: *const Group, mol: *const Mol, max_structs: usize, budget: *Budget) Error![]*CE {
    var store: Store = .{};
    const na = g.atoms.len;
    const nbonds = g.bonds.len;

    const total_fc = g.total_fc;
    var base: CE = .{
        .atoms = try a.alloc(AtomE, na),
        .bonds = try a.alloc(BondE, nbonds),
        .curr = 0,
        .total_fc = total_fc,
        .allowed_chg_left_of_n = total_fc,
    };
    // Initial valences: connections including hydrogens, without dative
    // bonds; total electrons: bonds plus non-bonded electrons.
    var total: u32 = 0;
    for (g.bonds, 0..) |gb, bi| {
        base.bonds[bi] = .{};
        total +%= 2 * @as(u32, orderOf(mol.bonds.items[gb].order));
    }
    for (g.atoms, 0..) |ga, i| {
        const at = mol.atoms.items[ga];
        var tv: u32 = mol.degree(ga) + at.totalHs();
        for (mol.bondsOf(ga)) |gb| {
            if (tv != 0 and mol.bonds.items[gb].order == .dative) tv -= 1;
        }
        base.atoms[i] = .{ .tv = @truncate(tv) };
        total +%= @bitCast(@as(i32, g.oe[i]) - totalValence(mol, ga) - at.formal_charge);
    }
    base.curr = total;

    // The structure as given.
    {
        const input = try base.clone(a);
        for (g.atoms, 0..) |ga, i| {
            const at = mol.atoms.items[ga];
            const tv = totalValence(mol, ga);
            input.atoms[i].tv = @truncate(@as(u32, @bitCast(tv)));
            input.atoms[i].fc = at.formal_charge;
            input.atoms[i].nb = @truncate(@as(u32, @bitCast(@as(i32, g.oe[i]) - tv - at.formal_charge)));
        }
        for (g.bonds, 0..) |gb, bi| input.bonds[bi].bo = orderOf(mol.bonds.items[gb].order);
        input.curr = 0;
        _ = g.checkCharges(input);
        g.computeMetrics(input);
        _ = try store.store(a, input);
    }

    var seen_tmp: std.StringHashMapUnmanaged(void) = .empty;
    var ce_stack: std.ArrayList(*CE) = .empty;
    // The structure before a bond is set, for the other orders of that
    // bond; one buffer for every step.
    const copy = try base.clone(a);
    const fp = try a.alloc(u8, na);
    // RDKit starts the walk at the group's first atom only, and what it
    // finds can depend on that choice (a diazo ketone has two structures
    // or none depending on the atom order); starting from every atom in
    // turn makes the result independent of the atom order.
    // Structures whose walk is over, reused for new walks.
    var done: std.ArrayList(*CE) = .empty;
    walks: for (0..na) |first| {
        try ce_stack.append(a, try reuse(a, &done, &base));
        try Group.pushStack(ce_stack.items[ce_stack.items.len - 1], a, @intCast(first));
        while (ce_stack.pop()) |start| {
            // Nothing keeps `start` once its walk is over.
            defer done.append(a, start) catch {};
            var ce: ?*CE = start;
            while (ce) |c| {
                if (!budget.step()) break :walks;
                const ai0 = Group.popStack(c) orelse break;
                var ai = [2]u32{ ai0, Group.none };
                var bi: u32 = Group.none;
                const ga = g.atoms[ai0];
                for (mol.bondsOf(ga)) |gb| {
                    const nbr_g = mol.neighbor(ga, gb);
                    const nbr = g.local_atom[nbr_g];
                    if (nbr == Group.none) continue;
                    if (c.atoms[nbr].has(AtomFlag.definitive)) continue;
                    const lb = g.local_bond[gb];
                    if (lb == Group.none or c.bonds[lb].definitive) continue;
                    if (ai[1] == Group.none) {
                        bi = lb;
                        ai[1] = nbr;
                    } else {
                        try Group.pushStack(c, a, nbr);
                    }
                }
                if (bi == Group.none) continue;
                var allowed_per: [2]u8 = undefined;
                for (0..2) |k| {
                    allowed_per[k] = g.findAllowedBonds(c, ai[k], bi);
                    if (c.atoms[ai[k]].has(AtomFlag.last_bond)) {
                        c.atoms[ai[k]].flags |= AtomFlag.definitive;
                    } else {
                        try Group.pushStack(c, a, ai[k]);
                    }
                }
                const allowed = allowed_per[0] & allowed_per[1];
                var any = false;
                var forked = false;
                try copy.copyFrom(a, c);
                const last = [2]bool{ c.atoms[ai[0]].has(AtomFlag.last_bond), c.atoms[ai[1]].has(AtomFlag.last_bond) };
                for (0..3) |k| {
                    const t: u3 = @intCast(k * 2);
                    const bo: u8 = @intCast(k + 1);
                    const order_mask: u8 = @as(u8, 1) << t;
                    const chg_mask: u8 = @as(u8, 1) << (t + 1);
                    if (c.curr >= @as(u32, bo) * 2 and allowed & order_mask != 0 and
                        !(allowed & chg_mask != 0 and (g.oe[ai[0]] < 5 or g.oe[ai[1]] < 5)))
                    {
                        any = true;
                        var target: *CE = c;
                        if (forked) {
                            target = try reuse(a, &done, copy);
                            try ce_stack.append(a, target);
                        }
                        forked = true;
                        g.setOrder(target, bi, bo);
                        for (0..2) |j| {
                            if (last[j]) g.finalizeAtom(target, ai[j]);
                        }
                    }
                }
                if (!any) ce = null;
            }
            const c = ce orelse continue;
            // Arrangements with the same valences count once.
            for (c.atoms, 0..) |ae, i| fp[i] = ae.tv & 0x0f;
            const gop = try seen_tmp.getOrPut(a, fp);
            if (gop.found_existing) continue;
            gop.key_ptr.* = try a.dupe(u8, fp);
            try enumerateNonBonded(a, g, c, &store, budget);
            if (store.items.items.len >= max_structs or budget.spent) break :walks;
        }
    }
    return store.kept(a, g);
}

/// A copy of `ce` in a structure of `done`, or a new one.
fn reuse(a: Allocator, done: *std.ArrayList(*CE), ce: *const CE) Error!*CE {
    const out = done.pop() orelse return ce.clone(a);
    try out.copyFrom(a, ce);
    return out;
}

fn orderOf(order: mol_mod.BondOrder) u8 {
    return switch (order) {
        .single => 1,
        .double => 2,
        .triple => 3,
        else => 1,
    };
}

/// RDKit's `getTotalValence`: bond orders plus hydrogens.
fn totalValence(mol: *const Mol, atom: AtomIdx) i32 {
    const a = mol.atoms.items[atom];
    var v: i32 = a.totalHs();
    for (mol.bondsOf(atom)) |bi| v += @as(i32, mol.bonds.items[bi].valenceTwiceFor(atom)) >> 1;
    return v;
}

// ---------------------------------------------------------------------------

/// Enumerates the resonance structures of a sanitized molecule.
pub fn enumerate(allocator: Allocator, mol: *Mol, options: Options) Error!Result {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const n = mol.numAtoms();

    // Conjugation and aromatic flags of the input, then its Kekule form.
    const conjugated = try a.alloc(bool, mol.numBonds());
    stereo.findConjugatedBonds(mol, conjugated);
    const aromatic = try a.alloc(bool, n);
    for (mol.atoms.items, aromatic) |at, *ar| ar.* = at.is_aromatic;
    var kek = try mol.clone(allocator);
    defer kek.deinit();
    kekulize_mod.kekulize(allocator, &kek, try kek.ringInfo()) catch return single(allocator, mol);
    valence.update(&kek, false, null) catch {};

    // Groups: connected sets of conjugated bonds (RDKit's
    // `assignConjGrpIdx`).
    const bond_group = try a.alloc(i32, kek.numBonds());
    @memset(bond_group, -1);
    var n_groups: i32 = 0;
    var stack: std.ArrayList(BondIdx) = .empty;
    for (0..kek.numBonds()) |start| {
        if (!conjugated[start] or bond_group[start] != -1) continue;
        try stack.append(a, @intCast(start));
        while (stack.pop()) |bi| {
            const b = kek.bonds.items[bi];
            for ([2]AtomIdx{ b.begin, b.end }) |at| {
                for (kek.bondsOf(at)) |nb| {
                    if (conjugated[nb] and bond_group[nb] == -1) {
                        bond_group[nb] = n_groups;
                        try stack.append(a, nb);
                    }
                }
            }
        }
        n_groups += 1;
    }
    const conj_atom = try a.alloc(bool, n);
    @memset(conj_atom, false);
    const atom_group = try a.alloc(i32, n);
    @memset(atom_group, -1);
    for (kek.bonds.items, bond_group) |b, grp| {
        if (grp < 0) continue;
        conj_atom[b.begin] = true;
        conj_atom[b.end] = true;
        atom_group[b.begin] = grp;
        atom_group[b.end] = grp;
    }
    // RDKit's group charge is the sum over all conjugated atoms of the
    // molecule, not only the group's.
    var total_fc: i32 = 0;
    for (kek.atoms.items, conj_atom) |at, c| {
        if (c) total_fc += at.formal_charge;
    }
    const dist = try distances(a, &kek);

    const flags = Flags.from(options);
    const per_group = try a.alloc([]*CE, @intCast(n_groups));
    var budget: Budget = .{ .left = options.max_steps };
    const groups = try a.alloc(Group, @intCast(n_groups));
    for (0..@intCast(n_groups)) |gi| {
        var atoms: std.ArrayList(AtomIdx) = .empty;
        var bonds: std.ArrayList(BondIdx) = .empty;
        for (0..n) |i| {
            if (atom_group[i] == @as(i32, @intCast(gi))) try atoms.append(a, @intCast(i));
        }
        for (bond_group, 0..) |grp, bi| {
            if (grp == @as(i32, @intCast(gi))) try bonds.append(a, @intCast(bi));
        }
        const local_atom = try a.alloc(u32, n);
        @memset(local_atom, Group.none);
        for (atoms.items, 0..) |at, i| local_atom[at] = @intCast(i);
        const local_bond = try a.alloc(u32, kek.numBonds());
        @memset(local_bond, Group.none);
        for (bonds.items, 0..) |b, i| local_bond[b] = @intCast(i);
        const oe = try a.alloc(u8, atoms.items.len);
        const ar = try a.alloc(bool, atoms.items.len);
        const gd = try a.alloc(u32, atoms.items.len * atoms.items.len);
        for (atoms.items, 0..) |at, i| {
            oe[i] = element.outerElectrons(kek.atoms.items[at].atomic_num);
            ar[i] = aromatic[at];
            for (atoms.items, 0..) |bt, j| gd[i * atoms.items.len + j] = dist[at * n + bt];
        }
        groups[gi] = .{
            .mol = &kek,
            .atoms = atoms.items,
            .bonds = bonds.items,
            .local_atom = local_atom,
            .local_bond = local_bond,
            .oe = oe,
            .aromatic = ar,
            .flags = flags,
            .dist = gd,
            .total_fc = total_fc,
        };
        per_group[gi] = try buildGroup(a, &groups[gi], &kek, options.max_structs, &budget);
    }

    // Combinations of the groups' structures.
    var mols: std.ArrayList(Mol) = .empty;
    var texts: std.ArrayList([]u8) = .empty;
    var keys: std.ArrayList(Metrics) = .empty;
    errdefer {
        for (mols.items) |*m| m.deinit();
        for (texts.items) |t| allocator.free(t);
        mols.deinit(allocator);
        texts.deinit(allocator);
    }
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    const pick = try a.alloc(usize, @intCast(n_groups));
    @memset(pick, 0);
    var empty_group = false;
    for (per_group) |lst| empty_group = empty_group or lst.len == 0;
    // One combination's molecule and its perception, dropped before the
    // next; a new structure is copied to `allocator`.
    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    var count: usize = 0;
    if (!empty_group) while (count < options.max_structs) {
        count += 1;
        _ = scratch_arena.reset(.retain_capacity);
        var m = try kek.clone(scratch);
        var ok = true;
        var metrics: Metrics = .{};
        for (groups, per_group, pick) |*g, lst, p| {
            const ce = lst[p];
            for (g.atoms, ce.atoms) |at, ae| m.atoms.items[at].formal_charge = ae.fc;
            for (g.bonds, ce.bonds) |b, be| {
                m.bonds.items[b].order = switch (be.bo) {
                    1 => .single,
                    2 => .double,
                    3 => .triple,
                    else => blk: {
                        ok = false;
                        break :blk .single;
                    },
                };
            }
            metrics.nb_missing +%= ce.metrics.nb_missing;
            metrics.abs_fc += ce.metrics.abs_fc;
            metrics.wtd_fc += ce.metrics.wtd_fc;
            metrics.same_dist += ce.metrics.same_dist;
            metrics.opp_dist += ce.metrics.opp_dist;
        }
        if (ok) ok = try finishForm(scratch, &m, mol);
        if (ok) {
            const text = try smiles_writer.write(scratch, &m, .{});
            const gop = try seen.getOrPut(a, text);
            if (!gop.found_existing) {
                gop.key_ptr.* = try a.dupe(u8, text);
                try mols.ensureUnusedCapacity(allocator, 1);
                try texts.ensureUnusedCapacity(allocator, 1);
                const owned_text = try allocator.dupe(u8, text);
                errdefer allocator.free(owned_text);
                mols.appendAssumeCapacity(try m.clone(allocator));
                texts.appendAssumeCapacity(owned_text);
                try keys.append(a, metrics);
            }
        }
        // Next combination.
        var k: usize = 0;
        while (k < pick.len) : (k += 1) {
            pick[k] += 1;
            if (pick[k] < per_group[k].len) break;
            pick[k] = 0;
        }
        if (k == pick.len) break;
    };
    if (mols.items.len == 0) {
        mols.deinit(allocator);
        texts.deinit(allocator);
        var only = try single(allocator, mol);
        only.truncated = budget.spent;
        return only;
    }

    // Most important first.
    const order = try a.alloc(usize, mols.items.len);
    for (order, 0..) |*o, i| o.* = i;
    const Ctx = struct {
        keys: []const Metrics,
        texts: []const []u8,
        fn less(ctx: @This(), x: usize, y: usize) bool {
            const p = ctx.keys[x];
            const q = ctx.keys[y];
            if (p.nb_missing != q.nb_missing) return p.nb_missing < q.nb_missing;
            if (p.abs_fc != q.abs_fc) return p.abs_fc < q.abs_fc;
            if (p.wtd_fc != q.wtd_fc) return p.wtd_fc < q.wtd_fc;
            if (p.same_dist != q.same_dist) return p.same_dist > q.same_dist;
            if (p.opp_dist != q.opp_dist) return p.opp_dist > q.opp_dist;
            return std.mem.order(u8, ctx.texts[x], ctx.texts[y]) == .lt;
        }
    };
    std.mem.sort(usize, order, Ctx{ .keys = keys.items, .texts = texts.items }, Ctx.less);
    const out_mols = try allocator.alloc(Mol, order.len);
    errdefer allocator.free(out_mols);
    const out_texts = try allocator.alloc([]u8, order.len);
    for (order, 0..) |o, i| {
        out_mols[i] = mols.items[o];
        out_texts[i] = texts.items[o];
    }
    mols.deinit(allocator);
    texts.deinit(allocator);
    return .{ .allocator = allocator, .mols = out_mols, .smiles = out_texts, .truncated = budget.spent };
}

/// The molecule itself as its only structure.
fn single(allocator: Allocator, mol: *Mol) Error!Result {
    const mols = try allocator.alloc(Mol, 1);
    errdefer allocator.free(mols);
    mols[0] = try mol.clone(allocator);
    errdefer mols[0].deinit();
    const texts = try allocator.alloc([]u8, 1);
    errdefer allocator.free(texts);
    texts[0] = try smiles_writer.write(allocator, &mols[0], .{});
    return .{ .allocator = allocator, .mols = mols, .smiles = texts };
}

/// Hydrogen counts fixed as in the input (RDKit's
/// `fixExplicitImplicitHs`), then aromaticity and stereo perceived again.
fn finishForm(allocator: Allocator, m: *Mol, original: *const Mol) Error!bool {
    for (m.atoms.items, original.atoms.items) |*at, orig| {
        at.explicit_hs = orig.totalHs();
        at.no_implicit = true;
        at.is_aromatic = false;
    }
    for (m.bonds.items) |*b| {
        b.is_aromatic = false;
        if (b.order != .double) {
            b.stereo = .none;
            b.dir = .none;
        }
    }
    m.invalidateRings();
    sanitize_mod.sanitizeWith(allocator, m, .{ .clean_up = false, .check_valence = false }, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    try stereo.cleanup(allocator, m);
    return true;
}

/// Topological distances between all atoms (`n * n`, unreachable as a
/// large number).
fn distances(a: Allocator, mol: *const Mol) Error![]u32 {
    const n = mol.numAtoms();
    const d = try a.alloc(u32, @as(usize, n) * n);
    @memset(d, std.math.maxInt(u32) / 4);
    var queue = try a.alloc(AtomIdx, n);
    for (0..n) |s| {
        const row = d[s * n .. (s + 1) * n];
        row[s] = 0;
        queue[0] = @intCast(s);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const u = queue[head];
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (row[v] <= row[u] + 1) continue;
                row[v] = row[u] + 1;
                queue[tail] = v;
                tail += 1;
            }
        }
    }
    return d;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectForms(smiles: []const u8, want: []const []const u8) !void {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, smiles, .{});
    defer m.deinit();
    var res = try enumerate(a, &m, .{});
    defer res.deinit();
    errdefer for (res.smiles) |s| std.debug.print("got {s}\n", .{s});
    try testing.expectEqual(want.len, res.smiles.len);
    for (want) |w| {
        var wm = try root.parseSmiles(a, w, .{});
        defer wm.deinit();
        const t = try smiles_writer.write(a, &wm, .{});
        defer a.free(t);
        var found = false;
        for (res.smiles) |s| found = found or std.mem.eql(u8, s, t);
        errdefer std.debug.print("missing {s}\n", .{w});
        try testing.expect(found);
    }
}

test "the search stops at max_steps" {
    // Half of L0T, a quinoline sulfonate oligoamide: one conjugated group
    // whose walk goes on for hours.
    var m = try root.parseSmiles(testing.allocator, "CC(=O)Nc1cccc2c1nc(cc2S(=O)(=O)[O-])C(=O)Nc3cccc4c3nc(cc4S(=O)(=O)[O-])C(=O)Nc5cccc6c5nc(cc6S(=O)(=O)[O-])C(=O)Nc7cccc8c7nc(cc8S(=O)(=O)[O-])C(=O)O", .{});
    defer m.deinit();
    var cut = try enumerate(testing.allocator, &m, .{ .max_steps = 20_000 });
    defer cut.deinit();
    try testing.expect(cut.truncated);
    try testing.expect(cut.mols.len >= 1);

    var small = try root.parseSmiles(testing.allocator, "c1ccccc1[O-]", .{});
    defer small.deinit();
    var all = try enumerate(testing.allocator, &small, .{});
    defer all.deinit();
    try testing.expect(!all.truncated);
    try testing.expectEqual(@as(usize, 3), all.mols.len);
    // No steps at all: the molecule as given.
    var none = try enumerate(testing.allocator, &small, .{ .max_steps = 0 });
    defer none.deinit();
    try testing.expect(none.truncated);
    try testing.expectEqual(@as(usize, 1), none.mols.len);
}

// RDKit 2026.09.2: ResonanceMolSupplier(mol) with default flags; the
// distinct canonical SMILES of its structures.
test "resonance structures" {
    try expectForms("CC(=O)[O-]", &.{"CC(=O)[O-]"});
    try expectForms("C[N+](=O)[O-]", &.{"C[N+](=O)[O-]"});
    try expectForms("NC(=[NH2+])N", &.{"NC(N)=[NH2+]"});
    try expectForms("C=CC=O", &.{"C=CC=O"});
    try expectForms("CC(=O)[CH2-]", &.{ "C=C(C)[O-]", "[CH2-]C(C)=O" });
    try expectForms("C=C[CH2+]", &.{"C=C[CH2+]"});
    try expectForms("C=C[CH2-]", &.{"C=C[CH2-]"});
    try expectForms("CCO", &.{"CCO"});
    try expectForms("c1ccccc1[O-]", &.{ "O=c1cc[cH-]cc1", "O=c1cccc[cH-]1", "[O-]c1ccccc1" });
    try expectForms("NC(=O)C", &.{"CC(N)=O"});
    try expectForms("O=C([O-])c1ccccc1", &.{"O=C([O-])c1ccccc1"});
}
