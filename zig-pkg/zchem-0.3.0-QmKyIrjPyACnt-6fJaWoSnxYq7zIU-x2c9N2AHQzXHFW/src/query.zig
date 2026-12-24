//! Query graphs for substructure search.
//!
//! A `Query` is what a SMARTS string parses into: a graph whose atoms and
//! bonds carry boolean expressions over properties of a target molecule
//! instead of fixed values. It is immutable once built and can be matched
//! against any number of molecules (see `substructure.zig`).
//!
//! Expressions are stored as trees in two node pools shared by the top-level
//! pattern and every recursive environment (`$(...)`), so a whole query is a
//! handful of flat slices owned by one arena.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const BondDir = mol_mod.BondDir;
const BondStereo = mol_mod.BondStereo;
const ChiralTag = mol_mod.ChiralTag;

/// Index into `Query.atom_exprs` or `Query.bond_exprs`.
pub const ExprIdx = u32;

/// Numeric atom properties a query can constrain. The definitions follow
/// RDKit; see `substructure.Target` for how each is derived from a `Mol`.
pub const AtomProp = enum(u8) {
    /// `D`: number of explicit connections.
    degree,
    /// `d`: connections to atoms other than ordinary hydrogen.
    heavy_degree,
    /// `X`: connections including implicit hydrogens.
    total_degree,
    /// `v`: total valence (bond orders plus implicit hydrogens).
    valence,
    /// `H`: attached hydrogens, implicit or as atoms.
    h_count,
    /// `h`: hydrogens not represented as atoms.
    implicit_h,
    /// `R`: number of rings the atom is in.
    ring_count,
    /// `r`: size of the smallest ring the atom is in, 0 outside rings.
    min_ring_size,
    /// `x`: number of ring bonds.
    ring_bond_count,
    /// `z`: neighbours that are neither carbon nor hydrogen.
    hetero_neighbors,
    /// `Z`: the same, counting only aliphatic neighbours.
    aliphatic_hetero_neighbors,
    /// `+n` / `-n`: formal charge.
    charge,
    /// `-{a-b}`: negated formal charge, so that ranges read naturally.
    negative_charge,
    isotope,
    radical_electrons,
    /// `^n`: hybridization, numbered as in RDKit (1 = sp ... 5 = sp3d2,
    /// 0 = s).
    hybridization,
    /// 1 when the atom has fewer connections (hydrogens included) than its
    /// valence, else 0: RDKit's `AtomUnsaturated`, the Molfile `UNS`
    /// query. No SMARTS primitive; written as `$(*=,:,#*)`.
    unsaturated,
};

pub const AtomExpr = union(enum) {
    /// `*`
    any,
    /// `#n` and element symbols outside the organic subset: any aromaticity.
    element: u8,
    /// `C`: the element, not aromatic.
    aliphatic_element: u8,
    /// `c`: the element, aromatic.
    aromatic_element: u8,
    /// `a`
    aromatic,
    /// `A`
    aliphatic,
    range: Range,
    /// `k`: the atom is in some ring whose size lies in the interval.
    ring_size: Interval,
    /// Isotope test of a dummy atom used as a query (see `fromMol`): passes
    /// unless both sides carry different non-zero labels.
    dummy_isotope: u16,
    /// `$(...)`: index into `Query.recursive`.
    recursive: u32,
    not: ExprIdx,
    both: [2]ExprIdx,
    either: [2]ExprIdx,

    pub const Interval = struct { min: u32 = 0, max: u32 = std.math.maxInt(u32) };

    pub const Range = struct {
        prop: AtomProp,
        min: i32,
        max: i32,

        pub const unbounded = std.math.maxInt(i32);

        pub fn exactly(prop: AtomProp, value: i32) Range {
            return .{ .prop = prop, .min = value, .max = value };
        }

        pub fn atLeast(prop: AtomProp, value: i32) Range {
            return .{ .prop = prop, .min = value, .max = unbounded };
        }
    };
};

pub const BondExpr = union(enum) {
    /// `~`
    any,
    /// `-`, `=`, `#`, `$`, `:` and dative bonds. A dative primitive also
    /// requires the donor to be matched by the query bond's `begin`.
    order: BondOrder,
    /// An unwritten bond, `/` and `\`.
    single_or_aromatic,
    /// `@`
    in_ring,
    /// `@{a-b}`: number of rings the bond is in.
    ring_count: AtomExpr.Interval,
    not: ExprIdx,
    both: [2]ExprIdx,
    either: [2]ExprIdx,
};

pub const QueryAtom = struct {
    expr: ExprIdx,
    /// Tetrahedral chirality relative to the atom's bond list, with any
    /// unlisted position (implicit hydrogen, lone pair or an unmatched
    /// neighbour of the target) last. Only used when matching with
    /// `use_chirality`.
    chiral_tag: ChiralTag = .none,
    /// The bracket writes one hydrogen, and `chiral_tag` counts it as the
    /// position right after the atom's bonds, before any other unlisted
    /// one. Not used for matching; reactions need it to place the
    /// neighbours a product atom gets beyond those of its template.
    chiral_hydrogen: bool = false,
    /// Atom-map number (`[C:1]`), 0 when absent. Not used for matching.
    atom_map: u32 = 0,
};

pub const QueryBond = struct {
    begin: AtomIdx,
    end: AtomIdx,
    expr: ExprIdx,
    /// Written `/` or `\`, read from `begin` to `end`.
    dir: BondDir = .none,
    /// The bond is written as a plain double bond and can carry cis/trans
    /// information.
    is_double: bool = false,
    stereo: BondStereo = .none,
    /// Reference neighbours for `stereo`, as in `mol.Bond`.
    stereo_atoms: [2]AtomIdx = .{ 0, 0 },

    pub fn other(self: QueryBond, atom: AtomIdx) AtomIdx {
        std.debug.assert(atom == self.begin or atom == self.end);
        return if (atom == self.begin) self.end else self.begin;
    }
};

/// One step of the matching order: which query atom to map next and which
/// bonds to already mapped atoms constrain it.
pub const Step = struct {
    atom: AtomIdx,
    /// The mapped neighbour whose target neighbours are the candidates;
    /// null for the first atom of a connected component.
    parent: ?Link,
    /// Bonds to other mapped atoms (ring closures of the search tree).
    closures: []const Link,

    pub const Link = struct { atom: AtomIdx, bond: BondIdx };
};

/// A query graph: the top level of a SMARTS or one recursive environment.
pub const Pattern = struct {
    atoms: []const QueryAtom,
    bonds: []const QueryBond,
    /// Bonds of atom `i` are `adjacency[offsets[i]..offsets[i + 1]]`, in the
    /// order chirality tags refer to.
    offsets: []const u32,
    adjacency: []const BondIdx,
    /// Matching order covering every atom once.
    plan: []const Step,
    has_chiral_atoms: bool,
    has_stereo_bonds: bool,

    pub fn numAtoms(self: *const Pattern) u32 {
        return @intCast(self.atoms.len);
    }

    pub fn bondsOf(self: *const Pattern, atom: AtomIdx) []const BondIdx {
        return self.adjacency[self.offsets[atom]..self.offsets[atom + 1]];
    }

    pub fn degree(self: *const Pattern, atom: AtomIdx) u32 {
        return self.offsets[atom + 1] - self.offsets[atom];
    }
};

pub const Query = struct {
    arena: *std.heap.ArenaAllocator,
    pattern: Pattern,
    /// Every `$(...)` environment of the query, nested ones included. Each
    /// is anchored at its atom 0.
    recursive: []const Pattern,
    atom_exprs: []const AtomExpr,
    bond_exprs: []const BondExpr,
    /// Some atom tests `^n`, which targets only compute on demand.
    uses_hybridization: bool = false,
    /// Some atom or bond tests ring membership, ring counts or ring sizes
    /// (`R`, `r`, `x`, `k`, `@`). A query that does not can be matched
    /// without ring perception; see `substructure.Target.initWithoutRings`.
    uses_rings: bool = true,
    /// Element sets a target must have an atom of to match at all; see
    /// `ElementScreen`. Code that changes atom tests of a finished query
    /// calls `refreshElementScreen`.
    element_screen: ElementScreen = .{},

    /// Recomputes `element_screen` after the atom tests changed.
    pub fn refreshElementScreen(self: *Query) void {
        self.element_screen = .of(self.pattern.atoms, self.recursive, self.atom_exprs);
    }

    pub fn deinit(self: *Query) void {
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
        self.* = undefined;
    }

    pub fn numAtoms(self: *const Query) u32 {
        return self.pattern.numAtoms();
    }

    pub fn numBonds(self: *const Query) u32 {
        return @intCast(self.pattern.bonds.len);
    }
};

/// Accumulates the parts of a `Query`. Everything is allocated from one
/// arena, which the finished query takes over.
pub const Builder = struct {
    arena: *std.heap.ArenaAllocator,
    allocator: Allocator,
    atom_exprs: std.ArrayList(AtomExpr) = .empty,
    bond_exprs: std.ArrayList(BondExpr) = .empty,
    recursive: std.ArrayList(Pattern) = .empty,

    pub fn init(child: Allocator) Allocator.Error!Builder {
        const arena = try child.create(std.heap.ArenaAllocator);
        arena.* = .init(child);
        return .{ .arena = arena, .allocator = arena.allocator() };
    }

    /// Drops everything built so far; for error paths before `finish`.
    pub fn deinit(self: *Builder) void {
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
        self.* = undefined;
    }

    pub fn atomExpr(self: *Builder, expr: AtomExpr) Allocator.Error!ExprIdx {
        try self.atom_exprs.append(self.allocator, expr);
        return @intCast(self.atom_exprs.items.len - 1);
    }

    pub fn bondExpr(self: *Builder, expr: BondExpr) Allocator.Error!ExprIdx {
        try self.bond_exprs.append(self.allocator, expr);
        return @intCast(self.bond_exprs.items.len - 1);
    }

    /// Conjunction that leaves out operands that are always true.
    pub fn atomBoth(self: *Builder, a: ExprIdx, b: ExprIdx) Allocator.Error!ExprIdx {
        if (self.atom_exprs.items[a] == .any) return b;
        if (self.atom_exprs.items[b] == .any) return a;
        return self.atomExpr(.{ .both = .{ a, b } });
    }

    pub fn addRecursive(self: *Builder, pattern: Pattern) Allocator.Error!u32 {
        try self.recursive.append(self.allocator, pattern);
        return @intCast(self.recursive.items.len - 1);
    }

    pub fn finish(self: *Builder, pattern: Pattern) Query {
        return .{
            .arena = self.arena,
            .pattern = pattern,
            .recursive = self.recursive.items,
            .atom_exprs = self.atom_exprs.items,
            .bond_exprs = self.bond_exprs.items,
            .uses_rings = usesRings(self.atom_exprs.items, self.bond_exprs.items),
            .element_screen = .of(pattern.atoms, self.recursive.items, self.atom_exprs.items),
        };
    }
};

/// One bit per atomic number.
pub const ElementMask = [4]u64;

const all_elements: ElementMask = @splat(std.math.maxInt(u64));

/// A cheap test that rules a target out before any search: every atom of
/// the top-level pattern has to be mapped to a target atom, so for each of
/// them the target needs at least one atom of an element the atom's test
/// can accept. A query for a sulfonamide is never searched for in a
/// molecule without sulfur. Only the distinct sets that leave some element
/// out are kept, and only the first few of them: the screen may let a
/// target through that cannot match, never the other way round.
pub const ElementScreen = struct {
    masks: [max_masks]ElementMask = undefined,
    len: u8 = 0,

    const max_masks = 6;

    pub fn of(atoms: []const QueryAtom, recursive: []const Pattern, atom_exprs: []const AtomExpr) ElementScreen {
        var self: ElementScreen = .{};
        next_atom: for (atoms) |qa| {
            if (self.len == max_masks) break;
            const mask = possibleElements(recursive, atom_exprs, qa.expr);
            if (std.mem.eql(u64, &mask, &all_elements)) continue;
            for (self.masks[0..self.len]) |seen| {
                if (std.mem.eql(u64, &mask, &seen)) continue :next_atom;
            }
            self.masks[self.len] = mask;
            self.len += 1;
        }
        return self;
    }

    /// False when no mapping onto a target with the elements `present`
    /// can exist.
    pub fn passes(self: *const ElementScreen, present: ElementMask) bool {
        for (self.masks[0..self.len]) |m| {
            if ((m[0] & present[0]) | (m[1] & present[1]) | (m[2] & present[2]) | (m[3] & present[3]) == 0) return false;
        }
        return true;
    }
};

/// Atomic numbers the atom expression can accept, erring on the side of
/// accepting.
fn possibleElements(recursive: []const Pattern, atom_exprs: []const AtomExpr, expr: ExprIdx) ElementMask {
    switch (atom_exprs[expr]) {
        .element, .aliphatic_element, .aromatic_element => |z| {
            var mask: ElementMask = @splat(0);
            mask[z / 64] |= @as(u64, 1) << @intCast(z % 64);
            return mask;
        },
        // An environment is anchored at its atom 0.
        .recursive => |r| return possibleElements(recursive, atom_exprs, recursive[r].atoms[0].expr),
        .both => |c| {
            var mask = possibleElements(recursive, atom_exprs, c[0]);
            for (&mask, possibleElements(recursive, atom_exprs, c[1])) |*m, o| m.* &= o;
            return mask;
        },
        .either => |c| {
            var mask = possibleElements(recursive, atom_exprs, c[0]);
            for (&mask, possibleElements(recursive, atom_exprs, c[1])) |*m, o| m.* |= o;
            return mask;
        },
        else => return all_elements,
    }
}

fn usesRings(atom_exprs: []const AtomExpr, bond_exprs: []const BondExpr) bool {
    for (atom_exprs) |expr| {
        switch (expr) {
            .ring_size => return true,
            .range => |r| switch (r.prop) {
                .ring_count, .min_ring_size, .ring_bond_count => return true,
                else => {},
            },
            else => {},
        }
    }
    for (bond_exprs) |expr| {
        switch (expr) {
            .in_ring, .ring_count => return true,
            else => {},
        }
    }
    return false;
}

/// Atoms, bonds and per-atom bond lists of one pattern under construction.
pub const GraphBuilder = struct {
    atoms: std.ArrayList(QueryAtom) = .empty,
    bonds: std.ArrayList(QueryBond) = .empty,
    adjacency: std.ArrayList(std.ArrayList(BondIdx)) = .empty,

    pub fn addAtom(self: *GraphBuilder, b: *Builder, atom: QueryAtom) Allocator.Error!AtomIdx {
        try self.atoms.append(b.allocator, atom);
        try self.adjacency.append(b.allocator, .empty);
        return @intCast(self.atoms.items.len - 1);
    }

    pub fn addBond(self: *GraphBuilder, b: *Builder, bond: QueryBond) Allocator.Error!BondIdx {
        std.debug.assert(bond.begin != bond.end);
        const idx: BondIdx = @intCast(self.bonds.items.len);
        try self.bonds.append(b.allocator, bond);
        try self.adjacency.items[bond.begin].append(b.allocator, idx);
        try self.adjacency.items[bond.end].append(b.allocator, idx);
        return idx;
    }

    pub fn bondsOf(self: *const GraphBuilder, atom: AtomIdx) []const BondIdx {
        return self.adjacency.items[atom].items;
    }

    pub fn bondBetween(self: *const GraphBuilder, a: AtomIdx, c: AtomIdx) ?BondIdx {
        for (self.bondsOf(a)) |bi| {
            if (self.bonds.items[bi].other(a) == c) return bi;
        }
        return null;
    }

    /// Direction of the first `/` or `\` bond at `atom`, read from `atom`
    /// towards the substituent.
    fn directedSubstituent(self: *const GraphBuilder, atom: AtomIdx) ?struct { atom: AtomIdx, dir: BondDir } {
        for (self.bondsOf(atom)) |bi| {
            const bond = self.bonds.items[bi];
            if (bond.dir == .none) continue;
            const dir: BondDir = if (bond.begin == atom) bond.dir else switch (bond.dir) {
                .up => .down,
                .down => .up,
                .none => unreachable,
            };
            return .{ .atom = bond.other(atom), .dir = dir };
        }
        return null;
    }

    /// Turns `/` and `\` around plain double bonds into cis/trans marks, the
    /// way `stereo.assignBondStereoFromDirections` does for molecules.
    pub fn assignBondStereoFromDirections(self: *GraphBuilder) void {
        for (self.bonds.items) |*bond| {
            if (!bond.is_double) continue;
            const x = self.directedSubstituent(bond.begin) orelse continue;
            const y = self.directedSubstituent(bond.end) orelse continue;
            bond.stereo = if (x.dir == y.dir) .cis else .trans;
            bond.stereo_atoms = .{ x.atom, y.atom };
        }
    }

    /// Freezes the graph and computes its matching order. A `rooted`
    /// pattern (a recursive environment) starts at atom 0.
    pub fn finish(self: *GraphBuilder, b: *Builder, rooted: bool) Allocator.Error!Pattern {
        const allocator = b.allocator;
        const n = self.atoms.items.len;
        const offsets = try allocator.alloc(u32, n + 1);
        var total: u32 = 0;
        for (self.adjacency.items, 0..) |list, i| {
            offsets[i] = total;
            total += @intCast(list.items.len);
        }
        offsets[n] = total;
        const adjacency = try allocator.alloc(BondIdx, total);
        for (self.adjacency.items, 0..) |list, i| {
            @memcpy(adjacency[offsets[i]..offsets[i + 1]], list.items);
        }

        var has_chiral_atoms = false;
        for (self.atoms.items) |a| has_chiral_atoms = has_chiral_atoms or a.chiral_tag != .none;
        var has_stereo_bonds = false;
        for (self.bonds.items) |bond| has_stereo_bonds = has_stereo_bonds or bond.stereo != .none;

        return .{
            .atoms = self.atoms.items,
            .bonds = self.bonds.items,
            .offsets = offsets,
            .adjacency = adjacency,
            .plan = try self.makePlan(b, rooted),
            .has_chiral_atoms = has_chiral_atoms,
            .has_stereo_bonds = has_stereo_bonds,
        };
    }

    /// Orders the atoms for backtracking: start each component at its most
    /// specific atom, then always take the atom with the most bonds to
    /// atoms already placed, so that mismatches surface early.
    fn makePlan(self: *const GraphBuilder, b: *Builder, rooted: bool) Allocator.Error![]Step {
        const allocator = b.allocator;
        const n = self.atoms.items.len;
        const plan = try allocator.alloc(Step, n);
        const placed = try allocator.alloc(bool, n);
        @memset(placed, false);
        const score = try allocator.alloc(u32, n);
        for (self.atoms.items, 0..) |a, i| {
            const deg: u32 = @intCast(@min(self.adjacency.items[i].items.len, 7));
            score[i] = selectivity(b.atom_exprs.items, a.expr) * 8 + deg;
        }

        for (plan, 0..) |*step, k| {
            var best: ?usize = null;
            var best_links: usize = 0;
            if (!(rooted and k == 0)) {
                for (0..n) |i| {
                    if (placed[i]) continue;
                    var links: usize = 0;
                    for (self.adjacency.items[i].items) |bi| {
                        links += @intFromBool(placed[self.bonds.items[bi].other(@intCast(i))]);
                    }
                    const better = if (best) |cur|
                        links > best_links or (links == best_links and score[i] > score[cur])
                    else
                        true;
                    if (better) {
                        best = i;
                        best_links = links;
                    }
                }
            }
            const atom: AtomIdx = @intCast(best orelse 0);
            var closures: std.ArrayList(Step.Link) = .empty;
            var parent: ?Step.Link = null;
            for (self.adjacency.items[atom].items) |bi| {
                const nbr = self.bonds.items[bi].other(atom);
                if (!placed[nbr]) continue;
                const link: Step.Link = .{ .atom = nbr, .bond = bi };
                if (parent == null) parent = link else try closures.append(allocator, link);
            }
            placed[atom] = true;
            step.* = .{ .atom = atom, .parent = parent, .closures = closures.items };
        }
        return plan;
    }
};

/// Rough measure of how few target atoms an expression accepts, used only to
/// pick good starting points.
fn selectivity(exprs: []const AtomExpr, idx: ExprIdx) u32 {
    return switch (exprs[idx]) {
        .any, .aromatic, .aliphatic, .dummy_isotope => 0,
        .ring_size => 1,
        .element, .aliphatic_element, .aromatic_element => |z| switch (z) {
            6 => 2,
            7, 8 => 4,
            else => 6,
        },
        .range => |r| switch (r.prop) {
            .charge, .negative_charge => if (r.min <= 0 and r.max >= 0) 1 else 5,
            .isotope, .radical_electrons => if (r.min <= 0) 0 else 6,
            else => 1,
        },
        .recursive => 3,
        .not => 1,
        .both => |c| @max(selectivity(exprs, c[0]), selectivity(exprs, c[1])),
        .either => |c| @min(selectivity(exprs, c[0]), selectivity(exprs, c[1])),
    };
}

/// Builds the query RDKit uses when a molecule read from SMILES is passed as
/// a substructure pattern: an atom must have the same element and, where the
/// pattern atom has a formal charge, isotope label or unpaired electrons, the
/// same value; a bond must have the same order (aromatic counting as an
/// order of its own). Hydrogen counts, degrees and atom aromaticity are not
/// compared. A dummy atom matches only dummy atoms.
///
/// Chirality tags and cis/trans marks are carried over for matching with
/// `use_chirality`.
pub fn fromMol(allocator: Allocator, mol: *const Mol) Allocator.Error!Query {
    var b = try Builder.init(allocator);
    errdefer b.deinit();
    var g: GraphBuilder = .{};

    for (mol.atoms.items) |a| {
        var expr = try b.atomExpr(.{ .element = a.atomic_num });
        if (a.atomic_num == 0) {
            if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .dummy_isotope = a.isotope }));
        } else {
            if (a.formal_charge != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.charge, a.formal_charge) }));
            if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.isotope, a.isotope) }));
            if (a.radical_electrons != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.radical_electrons, a.radical_electrons) }));
        }
        _ = try g.addAtom(&b, .{ .expr = expr, .chiral_tag = a.chiral_tag, .atom_map = a.atom_map });
    }
    for (mol.bonds.items) |bond| {
        try g.bonds.append(b.allocator, .{
            .begin = bond.begin,
            .end = bond.end,
            .expr = try b.bondExpr(.{ .order = bond.order }),
            .is_double = bond.order == .double,
            .stereo = bond.stereo,
            .stereo_atoms = bond.stereo_atoms,
        });
    }
    // Chirality tags refer to the molecule's own bond order, which need not
    // be the order of bond indices.
    for (g.adjacency.items, 0..) |*list, i| {
        try list.appendSlice(b.allocator, mol.bondsOf(@intCast(i)));
    }
    const pattern = try g.finish(&b, false);
    return b.finish(pattern);
}

const testing = std.testing;

test "plan visits every atom once and links back to placed atoms" {
    var b = try Builder.init(testing.allocator);
    defer b.deinit();
    var g: GraphBuilder = .{};
    const any = try b.atomExpr(.any);
    const oxygen = try b.atomExpr(.{ .element = 8 });
    const tilde = try b.bondExpr(.any);
    // A four-membered ring with an oxygen substituent, plus a lone atom.
    for (0..4) |_| _ = try g.addAtom(&b, .{ .expr = any });
    const o = try g.addAtom(&b, .{ .expr = oxygen });
    _ = try g.addAtom(&b, .{ .expr = any });
    _ = try g.addBond(&b, .{ .begin = 0, .end = 1, .expr = tilde });
    _ = try g.addBond(&b, .{ .begin = 1, .end = 2, .expr = tilde });
    _ = try g.addBond(&b, .{ .begin = 2, .end = 3, .expr = tilde });
    _ = try g.addBond(&b, .{ .begin = 3, .end = 0, .expr = tilde });
    _ = try g.addBond(&b, .{ .begin = 2, .end = o, .expr = tilde });
    const p = try g.finish(&b, false);

    try testing.expectEqual(@as(usize, 6), p.plan.len);
    try testing.expectEqual(o, p.plan[0].atom);
    var seen: [6]bool = @splat(false);
    var n_closures: usize = 0;
    var n_roots: usize = 0;
    for (p.plan) |step| {
        try testing.expect(!seen[step.atom]);
        if (step.parent) |link| try testing.expect(seen[link.atom]) else n_roots += 1;
        for (step.closures) |link| try testing.expect(seen[link.atom]);
        n_closures += step.closures.len;
        seen[step.atom] = true;
    }
    try testing.expectEqual(@as(usize, 2), n_roots);
    try testing.expectEqual(@as(usize, 1), n_closures);
    try testing.expectEqual(@as(u32, 3), p.degree(2));
}

test "rooted plan starts at atom 0" {
    var b = try Builder.init(testing.allocator);
    defer b.deinit();
    var g: GraphBuilder = .{};
    _ = try g.addAtom(&b, .{ .expr = try b.atomExpr(.any) });
    _ = try g.addAtom(&b, .{ .expr = try b.atomExpr(.{ .element = 9 }) });
    _ = try g.addBond(&b, .{ .begin = 0, .end = 1, .expr = try b.bondExpr(.any) });
    const p = try g.finish(&b, true);
    try testing.expectEqual(@as(AtomIdx, 0), p.plan[0].atom);
}
