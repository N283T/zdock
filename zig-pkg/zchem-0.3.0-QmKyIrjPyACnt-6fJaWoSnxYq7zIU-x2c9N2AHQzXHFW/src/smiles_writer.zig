//! SMILES writer.
//!
//! Each connected fragment is written by a depth-first walk that starts at
//! its lowest-ranked atom and visits neighbours in rank order. With canonical
//! ranks (`canon.rankAtoms`) the output does not depend on the input atom
//! order; fragments are sorted by their text.
//!
//! Stereo is regenerated from the molecule rather than copied from the input:
//! `@`/`@@` from each chiral tag and the order in which neighbours are
//! written (`@SP`, `@TB`, `@OH` numbers likewise, from `Atom.nontet`), `/`
//! and `\` by solving for bond directions that satisfy every cis/trans
//! double bond.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const canon = @import("canon.zig");
const cxsmiles = @import("cxsmiles.zig");
const kekulize = @import("kekulize.zig");
const valence = @import("valence.zig");
const allene = @import("allene.zig");
const nontetrahedral = @import("nontetrahedral.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Options = struct {
    /// Order atoms canonically. When false, atoms are written in index order
    /// (RDKit's `canonical=False`).
    canonical: bool = true,
    /// Include isotopes, chirality and double-bond geometry.
    isomeric: bool = true,
    /// Write the atoms in a pseudo-random order derived from this seed
    /// instead: a random depth-first traversal (random root, random order of
    /// branches), the same for the same seed. This is RDKit's `doRandom`;
    /// every such string reads back as the same molecule.
    shuffle_seed: ?u64 = null,
    /// Append CXSMILES extensions (` |...|`) for what plain SMILES cannot
    /// say; see `cx_fields`. Stereo groups need `isomeric`.
    cx: bool = false,
    cx_fields: cxsmiles.WriteFields = .{},
    /// Write a Kekule structure: no aromatic atoms, alternating single and
    /// double bonds (RDKit's `kekuleSmiles`). With `canonical` the double
    /// bonds are placed in canonical order, so the text stays canonical. A
    /// molecule that cannot be kekulized (only one read with `lenient`) is
    /// written as it is, and `Output.kekule_failed` says so.
    kekule: bool = false,
    /// Write every bond symbol, `-` and `:` included (`allBondsExplicit`).
    all_bonds_explicit: bool = false,
    /// Write every atom in brackets with its hydrogen count
    /// (`allHsExplicit`).
    all_hs_explicit: bool = false,
    /// Start the walk at this atom; its fragment comes first
    /// (`rootedAtAtom`).
    rooted_at_atom: ?AtomIdx = null,
    /// Write only these atoms (RDKit's `MolFragmentToSmiles`): the bonds
    /// among them, or only `bonds` when that is given too. Atoms keep the
    /// hydrogen counts and bracket decisions they have in the whole
    /// molecule, as in RDKit, and a stereocentre with a neighbour left out
    /// loses its mark.
    atoms: ?[]const AtomIdx = null,
    /// With `atoms`: the bonds to write (bonds to atoms outside `atoms` are
    /// ignored).
    bonds: ?[]const BondIdx = null,
};

/// SMILES and the order in which its atoms were written (RDKit's
/// `_smilesAtomOutputOrder`): `atom_order[k]` is the molecule's index of
/// the k-th atom in the string. Hydrogens written out to carry a `/` or `\`
/// mark are not listed.
pub const Output = struct {
    smiles: []u8,
    atom_order: []AtomIdx,
    /// With `Options.kekule`: the molecule has no Kekule structure, so the
    /// text keeps its aromatic atoms.
    kekule_failed: bool = false,

    pub fn deinit(self: *Output, allocator: Allocator) void {
        allocator.free(self.smiles);
        allocator.free(self.atom_order);
        self.* = undefined;
    }
};

/// Up to this many OR and AND groups, canonical CXSMILES tries every way of
/// drawing them (each group as given or inverted) and keeps the smallest
/// text, which makes it canonical. Beyond, groups are settled one at a time
/// in order of the text, which can depend on atom order.
const max_exhaustive_groups = 10;

const none = std.math.maxInt(u32);

fn inOrganicSubset(atomic_num: u8) bool {
    return switch (atomic_num) {
        0, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53 => true,
        else => false,
    };
}

/// Whether the element has an aromatic (lowercase) symbol.
pub fn writesLowercase(atomic_num: u8) bool {
    return switch (atomic_num) {
        5, 6, 7, 8, 14, 15, 16, 33, 34, 52 => true,
        else => false,
    };
}

/// Written direction of a single bond next to a stereo double bond.
const Dir = enum(u2) { unset, up, down };

const Writer = struct {
    /// Scratch allocator, freed in one go.
    arena: Allocator,
    mol: *const Mol,
    options: Options,
    rank: []const u32,
    out: std.ArrayList(u8) = .empty,
    /// Atoms in the order written, per fragment; kept for CXSMILES only.
    atom_order: std.ArrayList(cxsmiles.OutAtom) = .empty,
    /// Bonds in the order a reader completes them (a ring bond at its
    /// closing digit), per fragment; kept for CXSMILES only.
    bond_order: std.ArrayList(cxsmiles.OutBond) = .empty,

    // Spanning forest, filled per fragment by `walk`.
    visited: []bool,
    preorder: []u32,
    parent_bond: []u32,
    /// Atom a bond is written from: the parent for tree bonds, the ring
    /// opening atom for ring closures.
    bond_from: []u32,
    is_closure: []bool,
    children: []std.ArrayList(BondIdx),
    closings: []std.ArrayList(BondIdx),
    openings: []std.ArrayList(BondIdx),
    /// Neighbour bonds of every atom, sorted by neighbour rank.
    sorted_start: []u32,
    sorted: []BondIdx,

    /// Written direction of each bond, followed by one entry per atom for a
    /// hydrogen written out to carry a mark.
    dir: []Dir,
    /// Which direction variables are in use, indexed like `dir`, and their
    /// position among those in use.
    is_var: []bool,
    var_index: []u32,
    info: ?*const @import("rings.zig").RingInfo = null,
    digit_of: []u32,
    digit_used: std.ArrayList(bool) = .empty,
    /// No ring closure number below this one is free.
    first_free_digit: usize = 0,
    /// For fragment output: the atoms and bonds written. Null writes all.
    atom_in: ?[]const bool = null,
    bond_in: ?[]const bool = null,

    fn usesBond(self: *const Writer, bi: BondIdx) bool {
        const used = self.bond_in orelse return true;
        return used[bi];
    }

    /// Whether every bond of `idx` is written.
    fn isComplete(self: *const Writer, idx: AtomIdx) bool {
        if (self.bond_in == null) return true;
        for (self.mol.bondsOf(idx)) |bi| {
            if (!self.usesBond(bi)) return false;
        }
        return true;
    }

    fn init(arena: Allocator, mol: *const Mol, rank: []const u32, options: Options, bond_in: ?[]const bool) Allocator.Error!Writer {
        const n = mol.numAtoms();
        const nb = mol.numBonds();
        var self: Writer = .{
            .arena = arena,
            .mol = mol,
            .options = options,
            .rank = rank,
            .visited = try arena.alloc(bool, n),
            .preorder = try arena.alloc(u32, n),
            .parent_bond = try arena.alloc(u32, n),
            .bond_from = try arena.alloc(u32, nb),
            .is_closure = try arena.alloc(bool, nb),
            .children = try arena.alloc(std.ArrayList(BondIdx), n),
            .closings = try arena.alloc(std.ArrayList(BondIdx), n),
            .openings = try arena.alloc(std.ArrayList(BondIdx), n),
            .sorted_start = try arena.alloc(u32, n + 1),
            .sorted = try arena.alloc(BondIdx, nb * 2),
            .dir = try arena.alloc(Dir, nb + n),
            .is_var = try arena.alloc(bool, nb + n),
            .var_index = try arena.alloc(u32, nb + n),
            .digit_of = try arena.alloc(u32, nb),
            .bond_in = bond_in,
        };
        @memset(self.is_var, false);
        @memset(self.visited, false);
        @memset(self.preorder, none);
        @memset(self.parent_bond, none);
        @memset(self.bond_from, none);
        @memset(self.is_closure, false);
        @memset(self.dir, .unset);
        @memset(self.digit_of, none);
        for (self.children) |*l| l.* = .empty;
        for (self.closings) |*l| l.* = .empty;
        for (self.openings) |*l| l.* = .empty;

        self.sorted_start[0] = 0;
        for (0..n) |i| {
            const bonds = mol.bondsOf(@intCast(i));
            const start = self.sorted_start[i];
            var len: usize = 0;
            for (bonds) |bi| {
                if (!self.usesBond(bi)) continue;
                self.sorted[start + len] = bi;
                len += 1;
            }
            self.sorted_start[i + 1] = start + @as(u32, @intCast(len));
            const dst = self.sorted[start..][0..len];
            const Ctx = struct {
                w: *const Writer,
                atom: AtomIdx,
                fn lessThan(c: @This(), a: BondIdx, b: BondIdx) bool {
                    return c.w.rank[c.w.mol.neighbor(c.atom, a)] < c.w.rank[c.w.mol.neighbor(c.atom, b)];
                }
            };
            std.mem.sort(BondIdx, dst, Ctx{ .w = &self, .atom = @intCast(i) }, Ctx.lessThan);
        }
        return self;
    }

    /// Whether `idx` is a stereocentre with a lone pair that readers
    /// disagree about once it carries a ring-closure digit: zchem and
    /// OpenEye take the lone pair as the last neighbour whatever is written
    /// on the atom, RDKit and mostly CACTVS read the other configuration
    /// when there is exactly one digit. `walk` keeps digits away from these
    /// atoms where it can.
    fn isDigitSensitive(self: *const Writer, idx: AtomIdx) bool {
        const a = self.mol.atoms.items[idx];
        if (!self.options.isomeric or a.chiral_tag == .none or !self.isComplete(idx)) return false;
        const bonds = self.mol.bondsOf(idx);
        if (bonds.len != 3 or a.totalHs() != 0) return false;
        for (bonds) |bi| {
            switch (self.mol.bonds.items[bi].order) {
                .double, .triple, .quadruple, .aromatic => return false,
                else => {},
            }
        }
        return true;
    }

    /// Makes `u` a child of `v` without visiting it yet.
    fn claim(self: *Writer, v: AtomIdx, bi: BondIdx) Allocator.Error!void {
        const u = self.mol.neighbor(v, bi);
        self.visited[u] = true;
        self.parent_bond[u] = bi;
        self.bond_from[bi] = v;
        try self.children[v].append(self.arena, bi);
    }

    /// Depth-first walk from `root`, recording tree bonds and ring closures.
    /// Returns the atoms of the fragment in visiting order.
    ///
    /// A plain depth-first walk closes every ring at the first of its atoms
    /// it reached. To keep ring-closure digits off the atoms described at
    /// `isDigitSensitive`, such an atom is made a child of the first of its
    /// neighbours that is visited and is visited before that neighbour's
    /// other children, and it takes all of its own unvisited neighbours as
    /// children. Its rings then close between two other atoms, as in
    /// `C[S@+](C1)CCC1C` rather than `C[S@+]1CCC(C)C1`. Where two such atoms
    /// share a neighbour or a small ring, one of them can still get a digit.
    fn walk(self: *Writer, root: AtomIdx, counter: *u32) Allocator.Error![]AtomIdx {
        // `claimed` counts the children that were set aside when the atom
        // was entered; `child` runs over them, `next` over all neighbours.
        const Frame = struct { atom: AtomIdx, claimed: u32, child: u32 = 0, next: u32 = 0 };
        var stack: std.ArrayList(Frame) = .empty;
        var atoms: std.ArrayList(AtomIdx) = .empty;

        self.visited[root] = true;
        var entering: ?AtomIdx = root;
        while (true) {
            if (entering) |v| {
                entering = null;
                self.preorder[v] = counter.*;
                counter.* += 1;
                try atoms.append(self.arena, v);
                const nbrs = self.sorted[self.sorted_start[v]..self.sorted_start[v + 1]];
                for (nbrs) |bi| {
                    const u = self.mol.neighbor(v, bi);
                    if (!self.visited[u] and self.isDigitSensitive(u)) try self.claim(v, bi);
                }
                if (self.isDigitSensitive(v)) {
                    for (nbrs) |bi| {
                        if (!self.visited[self.mol.neighbor(v, bi)]) try self.claim(v, bi);
                    }
                }
                try stack.append(self.arena, .{ .atom = v, .claimed = @intCast(self.children[v].items.len) });
            }
            if (stack.items.len == 0) break;
            const top = &stack.items[stack.items.len - 1];
            const v = top.atom;
            if (top.child < top.claimed) {
                entering = self.mol.neighbor(v, self.children[v].items[top.child]);
                top.child += 1;
                continue;
            }
            const nbrs = self.sorted[self.sorted_start[v]..self.sorted_start[v + 1]];
            if (top.next >= nbrs.len) {
                _ = stack.pop();
                continue;
            }
            const bi = nbrs[top.next];
            top.next += 1;
            if (self.bond_from[bi] != none) continue;
            const u = self.mol.neighbor(v, bi);
            if (!self.visited[u]) {
                try self.claim(v, bi);
                entering = u;
            } else if (self.preorder[u] != none) {
                // The ring opens at `u`, which is already written, and
                // closes here.
                self.is_closure[bi] = true;
                self.bond_from[bi] = u;
                try self.openings[u].append(self.arena, bi);
                try self.closings[v].append(self.arena, bi);
            } else {
                // `u` is set aside as a child of another atom and is written
                // later: the ring opens here.
                self.is_closure[bi] = true;
                self.bond_from[bi] = v;
                try self.openings[v].append(self.arena, bi);
                try self.closings[u].append(self.arena, bi);
            }
        }
        return atoms.toOwnedSlice(self.arena);
    }

    /// Position of a bond in the output, for deterministic choices.
    fn bondKey(self: *const Writer, bi: BondIdx) u64 {
        const from = self.bond_from[bi];
        const to = self.mol.bonds.items[bi].other(from);
        const closure: u64 = @intFromBool(self.is_closure[bi]);
        return (@as(u64, self.preorder[from]) << 33) | (closure << 32) | self.preorder[to];
    }

    fn isDirectionCandidate(self: *const Writer, bi: BondIdx) bool {
        const o = self.mol.bonds.items[bi].order;
        return o == .single or o == .aromatic;
    }

    /// A double bond that could be cis or trans but carries no mark. Direction
    /// marks must not end up on both of its ends, or a reader would take it
    /// as specified.
    fn isOpenDoubleBond(self: *const Writer, bi: BondIdx) bool {
        const b = self.mol.bonds.items[bi];
        if (b.order != .double or b.stereo != .none) return false;
        if (self.info) |info| {
            const size = info.minBondRingSize(bi);
            if (size != 0 and size < 8) return false;
        }
        for ([_]AtomIdx{ b.begin, b.end }) |end| {
            const d = self.mol.degree(end);
            if (d < 2 or d > 3) return false;
        }
        return true;
    }

    /// Variable index of the hydrogen written out on `atom` to carry a mark.
    fn hydrogenVar(self: *const Writer, atom: AtomIdx) u32 {
        return self.mol.numBonds() + atom;
    }

    fn isHydrogenVar(self: *const Writer, v: u32) bool {
        return v >= self.mol.numBonds();
    }

    /// Atom a direction variable is written from.
    fn varFrom(self: *const Writer, v: u32) AtomIdx {
        return if (self.isHydrogenVar(v)) v - self.mol.numBonds() else self.bond_from[v];
    }

    /// Position of a direction variable in the output.
    fn varKey(self: *const Writer, v: u32) u64 {
        if (!self.isHydrogenVar(v)) return self.bondKey(v);
        return (@as(u64, self.preorder[v - self.mol.numBonds()]) << 33) | 0x1_FFFF_FFFF;
    }

    const StereoEnd = struct {
        bond: BondIdx,
        atom: AtomIdx,
        /// Direction variable chosen to carry this end's mark.
        carrier: u32 = none,
        /// Carriers found to cause trouble and not to be chosen again.
        banned: [3]u32 = @splat(none),

        fn isBanned(self: StereoEnd, v: u32) bool {
            return std.mem.indexOfScalar(u32, &self.banned, v) != null;
        }

        fn ban(self: *StereoEnd, v: u32) void {
            for (&self.banned) |*slot| {
                if (slot.* == none) {
                    slot.* = v;
                    return;
                }
            }
        }
    };

    const Constraint = struct { a: u32, b: u32, differ: bool };

    fn hasMultipleBond(self: *const Writer, atom: AtomIdx) bool {
        for (self.mol.bondsOf(atom)) |bi| {
            switch (self.mol.bonds.items[bi].order) {
                .double, .triple, .quadruple => return true,
                else => {},
            }
        }
        return false;
    }

    /// Picks the carrier for one end: a bond already carrying a mark for
    /// another double bond (it must be shared), then any other single bond,
    /// then a hydrogen written out for the purpose.
    fn chooseCarrier(self: *const Writer, end: StereoEnd, used: *const std.AutoArrayHashMapUnmanaged(u32, void)) u32 {
        var best: u32 = none;
        var best_score: u8 = 0;
        for (self.mol.bondsOf(end.atom)) |bi| {
            if (bi == end.bond or !self.isDirectionCandidate(bi) or end.isBanned(bi) or !self.usesBond(bi)) continue;
            // A bond leading to another multiple bond is the last choice
            // among the single bonds: it is the one that can clash.
            const score: u8 = if (used.contains(bi))
                3
            else if (!self.hasMultipleBond(self.mol.neighbor(end.atom, bi)))
                2
            else
                1;
            if (score > best_score or (score == best_score and self.bondKey(bi) < self.bondKey(best))) {
                best = bi;
                best_score = score;
            }
        }
        if (best != none) return best;
        const h = self.hydrogenVar(end.atom);
        if (self.mol.atoms.items[end.atom].totalHs() == 1 and !end.isBanned(h)) return h;
        return none;
    }

    /// Moves an end to another carrier: another single bond, or with
    /// `allow_hydrogen` a hydrogen written out for the purpose. Returns
    /// false if there is none.
    fn recarry(self: *const Writer, end: *StereoEnd, allow_hydrogen: bool) bool {
        if (end.carrier == none) return false;
        var trial = end.*;
        trial.ban(end.carrier);
        if (!allow_hydrogen) trial.ban(self.hydrogenVar(end.atom));
        const empty: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
        const next = self.chooseCarrier(trial, &empty);
        if (next == none) return false;
        end.ban(end.carrier);
        end.carrier = next;
        return true;
    }

    /// Repairs a clash by moving the mark of one of the ends carried by `a`
    /// or `b`. Another bond is tried before a hydrogen: other readers move a
    /// hydrogen's mark onto the neighbouring bond, which may be the very bond
    /// being avoided.
    fn moveOneOf(self: *const Writer, ends: []StereoEnd, a: u32, b: u32) bool {
        for ([_]bool{ false, true }) |allow_hydrogen| {
            for (ends) |*end| {
                if (end.carrier != a and end.carrier != b) continue;
                if (self.recarry(end, allow_hydrogen)) return true;
            }
        }
        return false;
    }

    /// Chooses `/` and `\` marks realising every stereo double bond among
    /// `atoms`. Each marked bond is a boolean unknown (its written direction)
    /// and each double bond relates two of them, so this is a system of
    /// parity constraints solved by propagation.
    ///
    /// Two things can go wrong with a first choice of bonds to mark, and both
    /// are repaired by moving a mark elsewhere, in the last resort onto a
    /// hydrogen written out as an atom:
    /// - an unmarked double bond gets marks on both ends and would be read as
    ///   specified;
    /// - the constraints contradict each other, as around a conjugated ring
    ///   with an odd number of trans bonds.
    fn assignDirections(self: *Writer, atoms: []const AtomIdx) Allocator.Error!void {
        const bonds = self.mol.bonds.items;
        var stereo_bonds: std.ArrayList(BondIdx) = .empty;
        var open_bonds: std.ArrayList(BondIdx) = .empty;
        for (atoms) |a| {
            for (self.mol.bondsOf(a)) |bi| {
                if (bonds[bi].begin != a or !self.usesBond(bi)) continue;
                if (bonds[bi].stereo != .none) try stereo_bonds.append(self.arena, bi);
                if (self.isOpenDoubleBond(bi)) try open_bonds.append(self.arena, bi);
            }
        }
        if (stereo_bonds.items.len == 0) return;
        const KeyCtx = struct {
            w: *const Writer,
            fn lessThan(c: @This(), a: u32, b: u32) bool {
                return c.w.varKey(a) < c.w.varKey(b);
            }
        };
        std.mem.sort(BondIdx, stereo_bonds.items, KeyCtx{ .w = self }, KeyCtx.lessThan);

        const ends = try self.arena.alloc(StereoEnd, stereo_bonds.items.len * 2);
        for (stereo_bonds.items, 0..) |db, i| {
            ends[2 * i] = .{ .bond = db, .atom = bonds[db].begin };
            ends[2 * i + 1] = .{ .bond = db, .atom = bonds[db].end };
        }
        {
            var used: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
            for (ends) |*end| {
                end.carrier = self.chooseCarrier(end.*, &used);
                if (end.carrier != none) try used.put(self.arena, end.carrier, {});
            }
        }

        var constraints: std.ArrayList(Constraint) = .empty;
        var vars: std.ArrayList(u32) = .empty;
        var queue: std.ArrayList(u32) = .empty;
        // Constraints of each variable: `by_var[first[v]..first[v + 1]]`,
        // with `v` counted along `vars`.
        var first: std.ArrayList(u32) = .empty;
        var by_var: std.ArrayList(u32) = .empty;
        const var_index = self.var_index;
        var attempts: usize = 0;
        while (true) : (attempts += 1) {
            constraints.clearRetainingCapacity();
            for (vars.items) |v| {
                self.is_var[v] = false;
                self.dir[v] = .unset;
            }
            vars.clearRetainingCapacity();
            for (ends) |end| {
                if (end.carrier != none and !self.is_var[end.carrier]) {
                    self.is_var[end.carrier] = true;
                    try vars.append(self.arena, end.carrier);
                }
            }
            std.mem.sort(u32, vars.items, KeyCtx{ .w = self }, KeyCtx.lessThan);

            // Across each double bond.
            for (stereo_bonds.items, 0..) |db, i| {
                const b = bonds[db];
                const cx = ends[2 * i].carrier;
                const cy = ends[2 * i + 1].carrier;
                if (cx == none or cy == none) continue;
                // Stereo relative to the carriers; a hydrogen is never the
                // stored reference atom, so it counts as "the other one".
                var cis = b.stereo == .cis;
                if (self.isHydrogenVar(cx) or self.mol.neighbor(b.begin, cx) != b.stereo_atoms[0]) cis = !cis;
                if (self.isHydrogenVar(cy) or self.mol.neighbor(b.end, cy) != b.stereo_atoms[1]) cis = !cis;
                // Directions are written from `varFrom`; seen from the double
                // bond atom the sense flips when the bond is written towards it.
                const fx = self.varFrom(cx) != b.begin;
                const fy = self.varFrom(cy) != b.end;
                try constraints.append(self.arena, .{ .a = cx, .b = cy, .differ = (!cis) != (fx != fy) });
            }
            // Two marks on the same atom point to opposite sides.
            for (ends) |end| {
                // The marks at this atom in the order they are written.
                var at_end: [8]u32 = undefined;
                var n_at_end: usize = 0;
                for (self.mol.bondsOf(end.atom)) |bi| {
                    if (bi == end.bond or !self.is_var[bi] or n_at_end == at_end.len) continue;
                    at_end[n_at_end] = bi;
                    n_at_end += 1;
                }
                const h = self.hydrogenVar(end.atom);
                if (self.is_var[h] and n_at_end < at_end.len) {
                    at_end[n_at_end] = h;
                    n_at_end += 1;
                }
                if (n_at_end < 2) continue;
                std.sort.insertion(u32, at_end[0..n_at_end], KeyCtx{ .w = self }, KeyCtx.lessThan);
                const lead = at_end[0];
                const ff = self.varFrom(lead) != end.atom;
                for (at_end[1..n_at_end]) |v| {
                    const fb = self.varFrom(v) != end.atom;
                    try constraints.append(self.arena, .{ .a = lead, .b = v, .differ = !(ff != fb) });
                }
            }

            // Index the constraints by variable, keeping their order.
            for (vars.items, 0..) |v, k| var_index[v] = @intCast(k);
            first.clearRetainingCapacity();
            try first.appendNTimes(self.arena, 0, vars.items.len + 1);
            for (constraints.items) |c| {
                first.items[var_index[c.a] + 1] += 1;
                if (c.b != c.a) first.items[var_index[c.b] + 1] += 1;
            }
            for (1..first.items.len) |k| first.items[k] += first.items[k - 1];
            try by_var.resize(self.arena, first.items[vars.items.len]);
            for (constraints.items, 0..) |c, ci| {
                by_var.items[first.items[var_index[c.a]]] = @intCast(ci);
                first.items[var_index[c.a]] += 1;
                if (c.b == c.a) continue;
                by_var.items[first.items[var_index[c.b]]] = @intCast(ci);
                first.items[var_index[c.b]] += 1;
            }
            // Filling moved every start to the next one; shift them back.
            var k = vars.items.len;
            while (k > 0) : (k -= 1) first.items[k] = first.items[k - 1];
            first.items[0] = 0;

            // Propagate, starting each component from its first written mark.
            var conflict: ?Constraint = null;
            for (vars.items) |seed| {
                if (self.dir[seed] != .unset) continue;
                self.dir[seed] = .up;
                queue.clearRetainingCapacity();
                try queue.append(self.arena, seed);
                var head: usize = 0;
                while (head < queue.items.len) : (head += 1) {
                    const cur = queue.items[head];
                    const cur_index = var_index[cur];
                    for (by_var.items[first.items[cur_index]..first.items[cur_index + 1]]) |ci| {
                        const c = constraints.items[ci];
                        const other = if (c.a == cur) c.b else c.a;
                        const want: Dir = if (c.differ == (self.dir[cur] == .up)) .down else .up;
                        if (self.dir[other] == .unset) {
                            self.dir[other] = want;
                            try queue.append(self.arena, other);
                        } else if (self.dir[other] != want and conflict == null) {
                            conflict = c;
                        }
                    }
                }
            }

            // Bounded: every repair bans one carrier of one end for good.
            if (attempts > ends.len * 3) break;
            var repaired = false;
            if (conflict) |c| {
                repaired = self.moveOneOf(ends, c.a, c.b);
                if (!repaired) {
                    // Any mark in the molecule may be part of the cycle.
                    for ([_]bool{ false, true }) |allow_hydrogen| {
                        for (ends) |*end| {
                            if (self.isHydrogenVar(end.carrier)) continue;
                            if (self.recarry(end, allow_hydrogen)) {
                                repaired = true;
                                break;
                            }
                        }
                        if (repaired) break;
                    }
                }
            } else {
                for (open_bonds.items) |ob| {
                    const marked_a = self.markedAt(bonds[ob].begin, ob);
                    const marked_b = self.markedAt(bonds[ob].end, ob);
                    if (marked_a == none or marked_b == none) continue;
                    if (self.moveOneOf(ends, marked_a, marked_b)) {
                        repaired = true;
                        break;
                    }
                }
            }
            if (!repaired) break;
        }
    }

    /// A marked single bond at `atom` other than `skip`, or `none`.
    fn markedAt(self: *const Writer, atom: AtomIdx, skip: BondIdx) u32 {
        for (self.mol.bondsOf(atom)) |bi| {
            if (bi != skip and self.dir[bi] != .unset) return bi;
        }
        return none;
    }

    fn writtenLowercase(self: *const Writer, idx: AtomIdx) bool {
        const a = self.mol.atoms.items[idx];
        return a.is_aromatic and writesLowercase(a.atomic_num);
    }

    /// Whether a bond symbol states an order (a direction does not).
    fn hasOrderSymbol(symbol: []const u8) bool {
        return symbol.len != 0 and symbol[0] != '/' and symbol[0] != '\\';
    }

    fn bondSymbol(self: *const Writer, bi: BondIdx) []const u8 {
        const b = self.mol.bonds.items[bi];
        const atoms = self.mol.atoms.items;
        // Whether the reader takes the bond for aromatic when it has no
        // symbol: between two aromatic atoms, and between an aromatic atom
        // and a dummy. In the second case a bond outside any ring needs no
        // symbol to be read as single (`*c1ccccc1`).
        const dummy_a = atoms[b.begin].atomic_num == 0;
        const dummy_b = atoms[b.end].atomic_num == 0;
        const both_aromatic = if (dummy_a and dummy_b)
            false
        else if (dummy_a or dummy_b)
            self.writtenLowercase(if (dummy_a) b.end else b.begin) and
                (b.order == .aromatic or self.info.?.isBondInRing(bi))
        else
            atoms[b.begin].is_aromatic and atoms[b.end].is_aromatic;
        switch (self.dir[bi]) {
            .up => return "/",
            .down => return "\\",
            .unset => {},
        }
        const explicit = self.options.all_bonds_explicit;
        return switch (b.order) {
            .single => if (both_aromatic or explicit) "-" else "",
            .double => "=",
            .triple => "#",
            .quadruple => "$",
            .aromatic => if (both_aromatic and !explicit) "" else ":",
            .dative => if (self.bond_from[bi] == b.begin) "->" else "<-",
            // What RDKit writes for a zero-order bond. In SMARTS the symbol
            // means any bond; the SMILES reader takes it as order zero.
            .zero => "~",
        };
    }

    fn needsBracket(self: *const Writer, idx: AtomIdx, chiral: bool) bool {
        return atomNeedsBracket(self.mol, idx, self.options, chiral);
    }

    /// Chirality mark for the neighbour order actually written, or `.none`.
    fn writtenChirality(self: *const Writer, idx: AtomIdx) mol_mod.ChiralTag {
        const a = self.mol.atoms.items[idx];
        if (!self.options.isomeric or a.chiral_tag == .none or !self.isComplete(idx)) return .none;
        const bonds = self.mol.bondsOf(idx);
        const hs = a.totalHs();
        if (bonds.len == 2 and hs == 0) {
            // An allene: the substituents of its terminals in output order.
            const axis = allene.find(self.mol, idx) orelse return .none;
            for (axis.ends) |e| {
                if (!self.isComplete(e)) return .none;
            }
            const OutputOrder = struct {
                w: *const Writer,
                pub fn of(c: @This(), atom: AtomIdx) u64 {
                    return c.w.preorder[atom];
                }
            };
            return if (allene.orderIsOdd(axis, OutputOrder{ .w = self })) a.chiral_tag.flipped() else a.chiral_tag;
        }
        if (hs > 1 or bonds.len + hs < 3 or bonds.len + hs > 4) return .none;

        // Reference positions in the order neighbours appear in the output:
        // preceding atom, implicit hydrogen, ring closures, branches.
        var ref: [5]usize = undefined;
        var n: usize = 0;
        if (self.parent_bond[idx] != none) {
            ref[n] = std.mem.indexOfScalar(BondIdx, bonds, self.parent_bond[idx]).?;
            n += 1;
        }
        // A written hydrogen follows the preceding atom; a lone pair counts
        // as the last neighbour and so needs no entry (see the parser).
        if (hs == 1) {
            ref[n] = bonds.len;
            n += 1;
        }
        const lists = [_][]const BondIdx{ self.closings[idx].items, self.openings[idx].items, self.children[idx].items };
        for (lists) |list| {
            for (list) |bi| {
                ref[n] = std.mem.indexOfScalar(BondIdx, bonds, bi).?;
                n += 1;
            }
        }
        var inversions: usize = 0;
        for (0..n) |i| {
            for (i + 1..n) |j| {
                if (ref[i] > ref[j]) inversions += 1;
            }
        }
        return if (inversions % 2 == 1) a.chiral_tag.flipped() else a.chiral_tag;
    }

    /// Non-tetrahedral mark for the neighbour order actually written:
    /// preceding atom, empty places, ring closures, branches (the empty
    /// places first when no atom precedes), as RDKit writes it
    /// (`insertImplicitNbors`). Of the numbers that differ only by a swap
    /// of empty places or of equal monodentate ligands, the smallest is
    /// written.
    fn writtenNonTet(self: *const Writer, idx: AtomIdx) mol_mod.NonTetStereo {
        const a = self.mol.atoms.items[idx];
        if (!self.options.isomeric or a.nontet.shape == .none or !self.isComplete(idx)) return .none;
        var storage_buf: [6]i64 = undefined;
        const storage = nontetrahedral.storageKeys(self.mol, idx, &storage_buf) orelse return .none;
        const n_empty = storage.len - self.mol.degree(idx);
        var written: [6]i64 = undefined;
        var n: usize = 0;
        if (self.parent_bond[idx] != none) {
            written[n] = self.parent_bond[idx];
            n += 1;
        }
        for (0..n_empty) |_| {
            written[n] = nontetrahedral.empty;
            n += 1;
        }
        const lists = [_][]const BondIdx{ self.closings[idx].items, self.openings[idx].items, self.children[idx].items };
        for (lists) |list| {
            for (list) |bi| {
                written[n] = bi;
                n += 1;
            }
        }
        std.debug.assert(n == storage.len);
        const p = nontetrahedral.reorder(a.nontet.shape, a.nontet.perm, storage, written[0..n]);
        if (p == 0) return .none;
        // Equal monodentate ligands trade places too: canonical ranks
        // order them arbitrarily.
        var ties: [6]i64 = undefined;
        nontetrahedral.interchangeableKeys(self.mol, idx, written[0..n], ties[0..n]);
        return .{ .shape = a.nontet.shape, .perm = @intCast(nontetrahedral.minOverTies(a.nontet.shape, p, ties[0..n])) };
    }

    fn writeAtom(self: *Writer, idx: AtomIdx) Allocator.Error!void {
        const a = self.mol.atoms.items[idx];
        const chirality = self.writtenChirality(idx);
        const nontet = self.writtenNonTet(idx);
        const bracket = self.needsBracket(idx, chirality != .none or nontet.shape != .none);
        const gpa = self.arena;

        if (bracket) try self.out.append(gpa, '[');
        if (a.isotope != 0 and self.options.isomeric) try self.out.print(gpa, "{d}", .{a.isotope});
        const sym = element.symbol(a.atomic_num);
        if (a.is_aromatic and writesLowercase(a.atomic_num)) {
            try self.out.append(gpa, std.ascii.toLower(sym[0]));
            try self.out.appendSlice(gpa, sym[1..]);
        } else {
            try self.out.appendSlice(gpa, sym);
        }
        switch (chirality) {
            .none => {},
            .ccw => try self.out.append(gpa, '@'),
            .cw => try self.out.appendSlice(gpa, "@@"),
        }
        if (nontet.shape != .none) try self.out.print(gpa, "@{s}{d}", .{ nontetrahedral.symbol(nontet.shape), nontet.perm });
        if (bracket) {
            // A hydrogen written out as an atom is not counted again.
            const written: u8 = @intFromBool(self.dir[self.hydrogenVar(idx)] != .unset);
            const hs = a.totalHs() - written;
            if (hs > 0) {
                try self.out.append(gpa, 'H');
                if (hs > 1) try self.out.print(gpa, "{d}", .{hs});
            }
            if (a.formal_charge > 0) {
                try self.out.append(gpa, '+');
                if (a.formal_charge > 1) try self.out.print(gpa, "{d}", .{a.formal_charge});
            } else if (a.formal_charge < 0) {
                try self.out.append(gpa, '-');
                if (a.formal_charge < -1) try self.out.print(gpa, "{d}", .{-@as(i32, a.formal_charge)});
            }
            if (a.atom_map != 0) try self.out.print(gpa, ":{d}", .{a.atom_map});
            try self.out.append(gpa, ']');
        }
    }

    fn writeDigit(self: *Writer, digit: u32) Allocator.Error!void {
        if (digit < 10) {
            try self.out.append(self.arena, '0' + @as(u8, @intCast(digit)));
        } else if (digit < 100) {
            try self.out.print(self.arena, "%{d}", .{digit});
        } else {
            try self.out.print(self.arena, "%({d})", .{digit});
        }
    }

    /// The lowest ring closure number not in use.
    fn allocDigit(self: *Writer) Allocator.Error!u32 {
        const used = self.digit_used.items;
        var i = self.first_free_digit;
        while (i < used.len and used[i]) i += 1;
        self.first_free_digit = i + 1;
        if (i == used.len) {
            try self.digit_used.append(self.arena, true);
        } else {
            used[i] = true;
        }
        return @intCast(i + 1);
    }

    fn freeDigit(self: *Writer, digit: u32) void {
        self.digit_used.items[digit - 1] = false;
        self.first_free_digit = @min(self.first_free_digit, digit - 1);
    }

    /// Writes an atom followed by its ring closure digits.
    fn writeAtomAndRings(self: *Writer, idx: AtomIdx) Allocator.Error!void {
        try self.writeAtom(idx);
        try self.atom_order.append(self.arena, .{ .atom = idx });
        for (self.closings[idx].items) |bi| {
            try self.writeDigit(self.digit_of[bi]);
            const opening_order = hasOrderSymbol(self.bondSymbol(bi));
            try self.bond_order.append(self.arena, .{ .bond = bi, .ring_closure = true, .closing_begins = !opening_order });
        }
        for (self.openings[idx].items) |bi| {
            const digit = try self.allocDigit();
            self.digit_of[bi] = digit;
            try self.out.appendSlice(self.arena, self.bondSymbol(bi));
            try self.writeDigit(digit);
        }
        // Digits closed here become free only after this atom, so the same
        // digit is never closed and reopened on one atom.
        for (self.closings[idx].items) |bi| self.freeDigit(self.digit_of[bi]);
        switch (self.dir[self.hydrogenVar(idx)]) {
            .unset => return,
            .up => try self.out.appendSlice(self.arena, "(/[H])"),
            .down => try self.out.appendSlice(self.arena, "(\\[H])"),
        }
        try self.atom_order.append(self.arena, .{ .atom = idx, .hydrogen = true });
        try self.bond_order.append(self.arena, .{ .bond = idx, .hydrogen = true });
    }

    fn writeFragment(self: *Writer, root: AtomIdx) Allocator.Error!void {
        const Frame = struct { atom: AtomIdx, next: u32, close_paren: bool };
        var stack: std.ArrayList(Frame) = .empty;
        try self.writeAtomAndRings(root);
        try stack.append(self.arena, .{ .atom = root, .next = 0, .close_paren = false });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const kids = self.children[top.atom].items;
            if (top.next >= kids.len) {
                if (top.close_paren) try self.out.append(self.arena, ')');
                _ = stack.pop();
                continue;
            }
            const bi = kids[top.next];
            const last = top.next == kids.len - 1;
            top.next += 1;
            const child = self.mol.neighbor(top.atom, bi);
            if (!last) try self.out.append(self.arena, '(');
            try self.out.appendSlice(self.arena, self.bondSymbol(bi));
            try self.bond_order.append(self.arena, .{ .bond = bi });
            try self.writeAtomAndRings(child);
            try stack.append(self.arena, .{ .atom = child, .next = 0, .close_paren = !last });
        }
    }
};

/// Whether atom `idx` is written in brackets; `chiral` says whether it gets
/// a stereo mark.
pub fn atomNeedsBracket(mol: *const Mol, idx: AtomIdx, options: Options, chiral: bool) bool {
    const a = mol.atoms.items[idx];
    if (options.all_hs_explicit) return true;
    if (!inOrganicSubset(a.atomic_num)) return true;
    if (a.formal_charge != 0) return true;
    if (options.isomeric and (a.isotope != 0 or chiral)) return true;
    if (a.atom_map != 0) return true;
    if (a.radical_electrons != 0) return true;
    if ((a.atomic_num == 7 or a.atomic_num == 15) and a.is_aromatic and a.explicit_hs != 0) return true;
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    const total_valence = @as(i32, a.explicit_valence) + implicit;
    if (total_valence != element.defaultValence(a.atomic_num) and a.totalHs() != 0) return true;
    // An aromatic system without a Kekule structure (kept by a lenient
    // reader) is written as it is, and its atoms have the hydrogens the
    // input gave them, which need not be the ones the valence model
    // supplies: the `[cH]` of `C[cH]1nC(=O)nc1C` read back as `c` would
    // take a double bond in place of its hydrogen.
    if (a.warnings.not_kekulized and a.is_aromatic and
        a.totalHs() != valence.hydrogensWithoutBrackets(mol, idx)) return true;
    for (mol.bondsOf(idx)) |bi| {
        if (element.isMetal(mol.atoms.items[mol.neighbor(idx, bi)].atomic_num)) return true;
    }
    return false;
}

/// Writes `mol` as SMILES. The caller owns the returned string.
///
/// Canonical CXSMILES with OR or AND stereo groups: a group stands for the
/// configuration drawn and the one with all of its marks inverted, so a
/// molecule with k such groups can be drawn in 2^k ways that all mean the
/// same. Each way is written and the smallest text is kept. The ranking
/// behind each text takes the groups into account (`canon.Options.
/// stereo_groups`), so the group annotation is canonical too.
pub fn write(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error![]u8 {
    const out = try writeWithOrder(allocator, mol, options);
    allocator.free(out.atom_order);
    return out.smiles;
}

/// `write`, also returning the order in which the atoms were written. The
/// caller owns both slices (`Output.deinit`).
pub fn writeWithOrder(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!Output {
    if (!options.cx or !options.canonical or !options.isomeric or options.shuffle_seed != null or
        !options.cx_fields.stereo_groups) return writeOnce(allocator, mol, options);
    var groups: std.ArrayList(usize) = .empty;
    defer groups.deinit(allocator);
    for (mol.stereo_groups.items, 0..) |g, k| {
        if (g.kind != .absolute) try groups.append(allocator, k);
    }
    if (groups.items.len == 0) return writeOnce(allocator, mol, options);

    var work = try mol.clone(allocator);
    defer work.deinit();
    var best = try writeOnce(allocator, &work, options);
    errdefer best.deinit(allocator);
    const m = groups.items.len;
    if (m <= max_exhaustive_groups) {
        // Gray code: one group changes from one drawing to the next.
        var mask: usize = 1;
        while (mask < (@as(usize, 1) << @intCast(m))) : (mask += 1) {
            invertGroup(&work, groups.items[@ctz(mask)]);
            _ = try keepSmaller(allocator, &work, options, &best);
        }
    } else {
        for (groups.items) |k| {
            invertGroup(&work, k);
            if (!try keepSmaller(allocator, &work, options, &best)) invertGroup(&work, k);
        }
    }
    return best;
}

fn invertGroup(m: *Mol, group: usize) void {
    m.invertStereoGroup(group);
}

/// Writes `m` and replaces `best` if the text is smaller. Returns whether
/// it did.
fn keepSmaller(allocator: Allocator, m: *Mol, options: Options, best: *Output) Allocator.Error!bool {
    var text = try writeOnce(allocator, m, options);
    if (std.mem.order(u8, text.smiles, best.smiles) == .lt) {
        best.deinit(allocator);
        best.* = text;
        return true;
    }
    text.deinit(allocator);
    return false;
}

/// A copy of `mol` with its aromatic bonds made single and double and no
/// aromatic flags, or null when there is nothing to change or the
/// molecule cannot be kekulized (then `failed` is set). The double bonds
/// are placed on a copy with the atoms in `rank` order, so that with
/// canonical ranks the choice does not depend on the input order.
fn kekuleCopy(arena: Allocator, mol: *const Mol, rank: []const u32, failed: *bool) Allocator.Error!?Mol {
    var any = false;
    for (mol.atoms.items) |a| any = any or a.is_aromatic;
    for (mol.bonds.items) |b| any = any or b.order == .aromatic or b.is_aromatic;
    if (!any) return null;

    const n = mol.numAtoms();
    const by_rank = try arena.alloc(AtomIdx, n);
    for (rank, 0..) |r, i| by_rank[r] = @intCast(i);
    const bond_order = try arena.alloc(BondIdx, mol.numBonds());
    for (bond_order, 0..) |*b, i| b.* = @intCast(i);
    const Ctx = struct {
        mol: *const Mol,
        rank: []const u32,
        fn key(c: @This(), bi: BondIdx) u64 {
            const b = c.mol.bonds.items[bi];
            const lo = @min(c.rank[b.begin], c.rank[b.end]);
            const hi = @max(c.rank[b.begin], c.rank[b.end]);
            return (@as(u64, lo) << 32) | hi;
        }
        fn lessThan(c: @This(), a: BondIdx, b: BondIdx) bool {
            return c.key(a) < c.key(b);
        }
    };
    std.mem.sort(BondIdx, bond_order, Ctx{ .mol = mol, .rank = rank }, Ctx.lessThan);

    var permuted = Mol.init(arena);
    for (by_rank) |old| _ = try permuted.addAtom(mol.atoms.items[old]);
    for (bond_order) |old| {
        const b = mol.bonds.items[old];
        // A dative bond keeps its direction: it counts toward the valence
        // of its end atom only.
        const lo = if (b.order == .dative) rank[b.begin] else @min(rank[b.begin], rank[b.end]);
        const hi = if (b.order == .dative) rank[b.end] else @max(rank[b.begin], rank[b.end]);
        const nb = try permuted.addBond(lo, hi, b.order);
        permuted.bonds.items[nb].is_aromatic = b.is_aromatic;
    }
    const info = try permuted.ringInfo();
    kekulize.kekulize(arena, &permuted, info) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            failed.* = true;
            return null;
        },
    };

    var copy = try mol.clone(arena);
    for (bond_order, 0..) |old, new| {
        copy.bonds.items[old].order = permuted.bonds.items[new].order;
        copy.bonds.items[old].is_aromatic = false;
    }
    for (copy.atoms.items) |*a| a.is_aromatic = false;
    copy.invalidateRings();
    valence.update(&copy, false, null) catch {
        failed.* = true;
        return null;
    };
    return copy;
}

fn writeOnce(allocator: Allocator, original: *Mol, options: Options) Allocator.Error!Output {
    const n = original.numAtoms();
    if (n == 0) return .{ .smiles = try allocator.dupe(u8, ""), .atom_order = try allocator.alloc(AtomIdx, 0) };

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var rank: []u32 = undefined;
    if (options.shuffle_seed) |seed| {
        rank = try arena.alloc(u32, n);
        for (rank, 0..) |*r, i| r.* = @intCast(i);
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().shuffle(u32, rank);
    } else if (options.canonical) {
        const info = try original.ringInfo();
        rank = try canon.rankAtoms(arena, original, info, .{
            .stereo = options.isomeric,
            .isotopes = options.isomeric,
            .stereo_groups = options.cx and options.cx_fields.stereo_groups,
        });
    } else {
        rank = try arena.alloc(u32, n);
        for (rank, 0..) |*r, i| r.* = @intCast(i);
    }

    // Kekule output writes a copy, ranked as the aromatic form.
    var kekule_mol: ?Mol = null;
    var kekule_failed = false;
    if (options.kekule) kekule_mol = try kekuleCopy(arena, original, rank, &kekule_failed);
    const mol: *Mol = if (kekule_mol) |*k| k else original;

    // Fragment output: the atoms and bonds to write.
    var atom_in: ?[]bool = null;
    var bond_in: ?[]bool = null;
    if (options.atoms) |subset| {
        const ai = try arena.alloc(bool, n);
        @memset(ai, false);
        for (subset) |a| {
            if (a < n) ai[a] = true;
        }
        const bi = try arena.alloc(bool, mol.numBonds());
        if (options.bonds) |bonds| {
            @memset(bi, false);
            for (bonds) |b| {
                if (b >= mol.numBonds()) continue;
                const bond = mol.bonds.items[b];
                bi[b] = ai[bond.begin] and ai[bond.end];
            }
        } else {
            for (mol.bonds.items, bi) |bond, *used| used.* = ai[bond.begin] and ai[bond.end];
        }
        atom_in = ai;
        bond_in = bi;
    }

    var writer = try Writer.init(arena, mol, rank, options, bond_in);
    writer.atom_in = atom_in;
    if (options.isomeric) {
        for (mol.bonds.items) |b| {
            if (b.stereo == .none) continue;
            writer.info = try mol.ringInfo();
            break;
        }
    }
    // Ring membership decides how a bond to a dummy atom is written.
    if (writer.info == null) {
        for (mol.atoms.items) |a| {
            if (a.atomic_num != 0) continue;
            writer.info = try mol.ringInfo();
            break;
        }
    }

    // Roots in rank order: each unvisited atom starts a new fragment. A
    // requested root goes first.
    const by_rank = try arena.alloc(AtomIdx, n);
    for (rank, 0..) |r, i| by_rank[r] = @intCast(i);
    var roots: std.ArrayList(AtomIdx) = .empty;
    var rooted = false;
    if (options.rooted_at_atom) |r| {
        if (r < n and (atom_in == null or atom_in.?[r])) {
            try roots.append(arena, r);
            rooted = true;
        }
    }
    try roots.appendSlice(arena, by_rank);

    const Fragment = struct { text: []const u8, atoms: []const cxsmiles.OutAtom, bonds: []const cxsmiles.OutBond };
    var fragments: std.ArrayList(Fragment) = .empty;
    var counter: u32 = 0;
    for (roots.items) |root| {
        if (writer.visited[root]) continue;
        if (atom_in) |ai| {
            if (!ai[root]) continue;
        }
        const atoms = try writer.walk(root, &counter);
        if (options.isomeric) try writer.assignDirections(atoms);
        writer.out = .empty;
        writer.atom_order = .empty;
        writer.bond_order = .empty;
        try writer.writeFragment(root);
        try fragments.append(arena, .{ .text = writer.out.items, .atoms = writer.atom_order.items, .bonds = writer.bond_order.items });
    }
    if (options.canonical and options.shuffle_seed == null) {
        // A requested root keeps its fragment in front.
        const sortable = if (rooted) fragments.items[1..] else fragments.items;
        std.mem.sort(Fragment, sortable, {}, struct {
            fn f(_: void, a: Fragment, b: Fragment) bool {
                return std.mem.order(u8, a.text, b.text) == .lt;
            }
        }.f);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (fragments.items, 0..) |f, i| {
        if (i > 0) try out.append(allocator, '.');
        try out.appendSlice(allocator, f.text);
    }
    var order: std.ArrayList(cxsmiles.OutAtom) = .empty;
    for (fragments.items) |f| try order.appendSlice(arena, f.atoms);
    if (options.cx) {
        var bond_order: std.ArrayList(cxsmiles.OutBond) = .empty;
        for (fragments.items) |f| try bond_order.appendSlice(arena, f.bonds);
        var fields = options.cx_fields;
        fields.stereo_groups = fields.stereo_groups and options.isomeric;
        fields.atropisomers = fields.atropisomers and options.isomeric;
        try cxsmiles.appendBlock(allocator, &out, mol, order.items, bond_order.items, fields);
    }
    var atom_order: std.ArrayList(AtomIdx) = .empty;
    errdefer atom_order.deinit(allocator);
    for (order.items) |o| {
        if (!o.hydrogen) try atom_order.append(allocator, o.atom);
    }
    const smiles = try out.toOwnedSlice(allocator);
    errdefer allocator.free(smiles);
    return .{ .smiles = smiles, .atom_order = try atom_order.toOwnedSlice(allocator), .kekule_failed = kekule_failed };
}

fn expectWritten(smiles: []const u8, options: Options, expected: []const u8) !void {
    const testing = std.testing;
    var m = try @import("root.zig").parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const out = try write(testing.allocator, &m, options);
    defer testing.allocator.free(out);
    testing.expectEqualStrings(expected, out) catch |err| {
        std.debug.print("input: {s}\n", .{smiles});
        return err;
    };
}

test "writer options: Kekule, explicit bonds and hydrogens, root" {
    try expectWritten("c1ccccc1O", .{ .kekule = true }, "OC1=CC=CC=C1");
    try expectWritten("c1cc[nH]c1", .{ .kekule = true }, "C=1C=CNC1");
    try expectWritten("CCO", .{ .all_bonds_explicit = true }, "C-C-O");
    try expectWritten("c1ccccc1C", .{ .all_bonds_explicit = true }, "C-c:1:c:c:c:c:c1");
    try expectWritten("CCO", .{ .all_hs_explicit = true }, "[CH3][CH2][OH]");
    try expectWritten("CCO", .{ .rooted_at_atom = 2 }, "OCC");
    try expectWritten("OCC.N", .{ .rooted_at_atom = 3 }, "N.CCO");
    try expectWritten("OCC", .{ .canonical = false }, "OCC");
}

test "Kekule output does not depend on the atom order" {
    const testing = std.testing;
    const parse = @import("root.zig").parseSmiles;
    const inputs = [_][]const u8{ "c1ccc2ccccc2c1", "c1cc2ccc3cccc4ccc(c1)c2c34", "Cc1n[nH]c2ccccc12" };
    for (inputs) |smiles| {
        var m = try parse(testing.allocator, smiles, .{});
        defer m.deinit();
        const ref = try write(testing.allocator, &m, .{ .kekule = true });
        defer testing.allocator.free(ref);
        for (0..8) |seed| {
            const shuffled = try write(testing.allocator, &m, .{ .shuffle_seed = seed });
            defer testing.allocator.free(shuffled);
            var again = try parse(testing.allocator, shuffled, .{});
            defer again.deinit();
            const out = try write(testing.allocator, &again, .{ .kekule = true });
            defer testing.allocator.free(out);
            try testing.expectEqualStrings(ref, out);
            for (out) |c| try testing.expect(!std.ascii.isLower(c));
        }
    }
}

test "Kekule output with dative bonds in either rank order" {
    const testing = std.testing;
    const parse = @import("root.zig").parseSmiles;
    const inputs = [_][]const u8{ "Cc1ccccc1.CS(C)->O", "Cc1ccccc1.CS(C)<-O", "c1ccccc1->[Fe]", "CS(<-O)(->O)NCCNc1ccccc1*" };
    for (inputs) |smiles| {
        var m = try parse(testing.allocator, smiles, .{});
        defer m.deinit();
        var out = try writeWithOrder(testing.allocator, &m, .{ .kekule = true });
        defer out.deinit(testing.allocator);
        try testing.expect(!out.kekule_failed);
        for (out.smiles) |c| try testing.expect(std.mem.indexOfScalar(u8, "bcnops", c) == null);
        var again = try parse(testing.allocator, out.smiles, .{});
        defer again.deinit();
        const twice = try write(testing.allocator, &again, .{ .kekule = true });
        defer testing.allocator.free(twice);
        try testing.expectEqualStrings(out.smiles, twice);
    }
    // No Kekule structure (read leniently): written aromatic, and said so.
    var m = try parse(testing.allocator, "c1cccc1", .{ .lenient = true });
    defer m.deinit();
    var out = try writeWithOrder(testing.allocator, &m, .{ .kekule = true });
    defer out.deinit(testing.allocator);
    try testing.expect(out.kekule_failed);
}

test "random SMILES read back as the same molecule" {
    const testing = std.testing;
    const parse = @import("root.zig").parseSmiles;
    const inputs = [_][]const u8{ "C[C@H](N)C(=O)O", "F/C=C/C=C\\Cl", "c1ccc2c(c1)[C@@H]1CC[C@H]2C1", "CC.O" };
    for (inputs) |smiles| {
        var m = try parse(testing.allocator, smiles, .{});
        defer m.deinit();
        const ref = try write(testing.allocator, &m, .{});
        defer testing.allocator.free(ref);
        for (0..10) |seed| {
            const random = try write(testing.allocator, &m, .{ .shuffle_seed = seed });
            defer testing.allocator.free(random);
            var again = try parse(testing.allocator, random, .{});
            defer again.deinit();
            const out = try write(testing.allocator, &again, .{});
            defer testing.allocator.free(out);
            try testing.expectEqualStrings(ref, out);
        }
    }
}

fn expectFragment(m: *Mol, atoms: []const AtomIdx, bonds: ?[]const BondIdx, expected: []const u8) !void {
    const testing = std.testing;
    const out = try write(testing.allocator, m, .{ .atoms = atoms, .bonds = bonds });
    defer testing.allocator.free(out);
    try testing.expectEqualStrings(expected, out);
}

test "fragment SMILES and output order" {
    const testing = std.testing;
    var m = try @import("root.zig").parseSmiles(testing.allocator, "OCC(=O)Nc1ccccc1", .{});
    defer m.deinit();
    // The carbons keep their valence: no brackets, as in RDKit.
    try expectFragment(&m, &.{ 1, 2, 3 }, null, "O=CC");
    // Only one of the two bonds.
    try expectFragment(&m, &.{ 1, 2, 3 }, &.{2}, "C.O=C");

    var out = try writeWithOrder(testing.allocator, &m, .{});
    defer out.deinit(testing.allocator);
    try testing.expectEqualStrings("O=C(CO)Nc1ccccc1", out.smiles);
    try testing.expectEqualSlices(AtomIdx, &.{ 3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10 }, out.atom_order);
}

test "lone-pair stereocentres carry no ring-closure digit" {
    const testing = std.testing;
    const parse = @import("root.zig").parseSmiles;
    const cases = [_][2][]const u8{
        // Ring opened at the centre, ring closed at the centre, bridgehead.
        .{ "C[S@+]1CCC(C)C1", "CC1CC[S@+](C)C1" },
        .{ "CC1CC[S@+](C)C1", "CC1CC[S@+](C)C1" },
        .{ "C1CC[S@@+]2C[C@H]([C@H]([C@@H]2C1)O)O", "O[C@@H]1C[S@@+](CCCC2)[C@@H]2[C@@H]1O" },
        // With a hydrogen or a double bond every reader agrees; the digit stays.
        .{ "C[P@H+]1CCC(C)C1", "CC1CC[P@H+](C)C1" },
        .{ "C[P@]1(=O)CCC(C)C1", "CC1CC[P@](C)(=O)C1" },
    };
    for (cases) |case| {
        var m = try parse(testing.allocator, case[0], .{});
        defer m.deinit();
        const out = try write(testing.allocator, &m, .{});
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(case[1], out);
        // The output is read back as the same molecule.
        var again = try parse(testing.allocator, out, .{});
        defer again.deinit();
        const out2 = try write(testing.allocator, &again, .{});
        defer testing.allocator.free(out2);
        try testing.expectEqualStrings(out, out2);
    }
}
