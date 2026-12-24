//! Cahn-Ingold-Prelog stereo descriptors: R/S (and r/s) for tetrahedral
//! centres, E/Z (and seqCis/seqTrans) for double bonds.
//!
//! This is the hierarchical-digraph algorithm of Hanson, Musacchio, Mayfield,
//! Vainio, Yerin and Redkin, "Algorithmic Analysis of Cahn-Ingold-Prelog
//! Rules of Stereochemistry", J. Chem. Inf. Model. 2018, 58, 1755-1765, as
//! implemented in John Mayfield's Centres and ported to C++ in RDKit's
//! `CIPLabeler` (BSD-3-Clause, see THIRD_PARTY_NOTICES.md). The structure of
//! this file follows that port so that the two stay comparable.
//!
//! Sequence rules, applied in this order:
//!
//! - 1a: higher atomic number first; duplicate atoms in mancude rings carry
//!   the averaged atomic number of their neighbours, so that the result does
//!   not depend on the Kekule structure
//! - 1b: a ring-closure duplicate whose original is closer to the root first
//!   (the 2018 proposal, not the wording of the 2013 recommendations)
//! - 2: higher atomic mass first, where an atom without mass number has its
//!   element's atomic weight and a duplicate has mass zero
//! - 3: Z before E
//! - 4a: stereogenic before pseudo-asymmetric before none
//! - 4b: like descriptor pairs before unlike
//! - 4c: r before s
//! - 5: R before S (this is what makes a centre pseudo-asymmetric)
//! - 6: the reference-atom rule for centres with two pairs or four copies
//!   of the same ligand
//!
//! All of them are implemented for tetrahedral centres, double bonds and
//! atropisomer bonds (M and P, which also serve as auxiliary descriptors in
//! rules 4a to 5). Allenes get no descriptor, as in RDKit.
//!
//! Each stereo mark gets its own digraph: the molecule unfolded into a tree
//! from the centre, with a duplicate node wherever a ring closes or a
//! multiple bond is expanded. Rules 1a to 2 only look at the constitution;
//! rules 3 to 5 need the descriptors of the other stereo marks inside the
//! tree ("auxiliary" descriptors), which are computed from the leaves
//! inwards by re-rooting the same digraph.
//!
//! Only atoms with a chirality mark and double bonds with a cis/trans mark
//! are labelled, so the molecule has to have gone through `stereo.cleanup`.
//! Axial chirality and non-tetrahedral centres are not handled.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const kekulize = @import("kekulize.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Label = enum(u8) {
    /// No stereo mark on this atom or bond.
    none,
    /// A stereo mark whose descriptor could not be determined: the ligands
    /// do not rank uniquely, or a limit in `Options` was hit.
    unknown,
    R,
    S,
    /// Pseudo-asymmetric centre, R-like.
    r,
    /// Pseudo-asymmetric centre, S-like.
    s,
    E,
    Z,
    /// Double bond whose ranking on one end depends on the chirality of the
    /// ligands (rule 5), with the higher-ranked ligands on the same side.
    seq_cis,
    /// As `seq_cis`, with the higher-ranked ligands on opposite sides.
    seq_trans,
    /// Atropisomer (`AtropisomerBond`): the higher-ranked ligands of the two
    /// ends turn counter-clockwise (M) or clockwise (P) looking along the
    /// bond; lower case when the ranking depends on chirality.
    M,
    P,
    m,
    p,

    /// The descriptor as RDKit spells it in `_CIPCode`; empty for `none`,
    /// "?" for `unknown`.
    pub fn text(self: Label) []const u8 {
        return switch (self) {
            .none => "",
            .unknown => "?",
            .R => "R",
            .S => "S",
            .r => "r",
            .s => "s",
            .E => "E",
            .Z => "Z",
            .seq_cis => "z",
            .seq_trans => "e",
            .M => "M",
            .P => "P",
            .m => "m",
            .p => "p",
        };
    }
};

pub const Options = struct {
    /// Largest digraph built for one stereo mark. The digraph grows
    /// exponentially with the number of fused rings; beyond this the mark is
    /// reported as `unknown`. Same value as RDKit's `MAX_NODE_COUNT`.
    max_nodes: u32 = 100_000,
    /// Ligand comparisons that the stereo marks of one molecule may use
    /// together, not counting the first `preliminary_comparisons` of each.
    /// They are split evenly among the marks that need them; a mark that
    /// cannot be settled within its share is reported as `unknown`.
    /// Highly symmetric cages need a number that grows exponentially with
    /// their size. The default is about a second of work; of 98,000 CCD
    /// SMILES, 50 need more than 100,000 comparisons and the costliest
    /// organic one 2.9 million. RDKit has no limit unless the caller passes
    /// one.
    max_comparisons: u64 = 10_000_000,
};

/// Comparisons every stereo mark gets of its own, to be settled by the
/// constitutional rules. Marks that need more, or the other rules, share
/// `Options.max_comparisons`. This keeps one hard centre from using up the
/// budget of the easy ones. Same value as RDKit's preliminary pass.
const preliminary_comparisons = 2_000;

pub const Labels = struct {
    allocator: Allocator,
    /// One entry per atom.
    atoms: []Label,
    /// One entry per bond.
    bonds: []Label,
    /// Number of stereo marks abandoned because a limit in `Options` was
    /// hit. They are among the entries reported as `unknown`.
    gave_up: u32 = 0,
    /// Ligand comparisons made, for judging `Options.max_comparisons`.
    comparisons: u64 = 0,

    fn set(self: *Labels, config: Config, label: Label) void {
        switch (config) {
            .tetrahedral => |t| self.atoms[t.atom] = label,
            .double_bond => |d| self.bonds[d.bond] = label,
            .atropisomer => |d| self.bonds[d.bond] = label,
        }
    }

    pub fn deinit(self: *Labels) void {
        self.allocator.free(self.atoms);
        self.allocator.free(self.bonds);
        self.* = undefined;
    }
};

/// Internal descriptor: the public labels plus "not a stereo unit here".
const Desc = enum(u8) {
    none,
    unknown,
    ns,
    R,
    S,
    r,
    s,
    seq_trans,
    seq_cis,
    E,
    Z,
    M,
    P,
    m,
    p,

    fn toLabel(self: Desc) Label {
        return switch (self) {
            .none, .unknown, .ns => .unknown,
            .R => .R,
            .S => .S,
            .r => .r,
            .s => .s,
            .seq_trans => .seq_trans,
            .seq_cis => .seq_cis,
            .E => .E,
            .Z => .Z,
            .M => .M,
            .P => .P,
            .m => .m,
            .p => .p,
        };
    }

    /// R-like, S-like or neither, for descriptor pairing.
    fn ref(self: Desc) Desc {
        return switch (self) {
            .R, .M, .seq_cis => .R,
            .S, .P, .seq_trans => .S,
            else => .none,
        };
    }
};

const Error = error{
    /// The digraph outgrew `Options.max_nodes`.
    TooManyNodes,
    /// The comparison budget is used up, or comparisons nest too deep.
    BudgetExceeded,
    /// An atom has more ligands than `max_edges`.
    TooManyNeighbors,
    /// Two branches that ranked equal turned out to have different shapes.
    Inconsistent,
} || Allocator.Error;

const Frac = struct {
    num: u32,
    den: u32,

    fn order(a: Frac, b: Frac) i32 {
        return cmp(@as(u64, a.num) * b.den, @as(u64, b.num) * a.den);
    }
};

fn cmp(a: anytype, b: @TypeOf(a)) i32 {
    return if (a < b) -1 else if (a == b) 0 else 1;
}

// ---------------------------------------------------------------------------
// Atomic numbers of duplicate atoms in mancude rings

/// Atom environments that take part in a ring of alternating bonds.
const MancudeType = enum {
    /// =C(X)-
    cv4d3,
    /// =N-
    nv3d2,
    /// =[N+]<
    nv4d3_plus,
    /// -[N-]-
    nv2d2_minus,
    /// -[C(X)-]-
    cv3d3_minus,
    /// -[O+]=
    ov3d2_plus,
    /// Not in RDKit's table: any other atom whose double bond was placed by
    /// kekulization (see `fractionalAtomicNumbers`).
    kekule,
    other,
};

/// Atomic number to give the duplicate atoms created at each atom. In a
/// mancude ring system the duplicate at the end of a "double bond" would
/// depend on the Kekule structure chosen, so it gets the mean of the atom's
/// ring-system neighbours instead; an anionic system (cyclopentadienide)
/// spreads its extra bond over all members.
///
/// Deliberate deviation from RDKit, whose table of atom types stops at C, N
/// and O+ environments (and their heavier congeners). An aromatic atom it
/// leaves out and that holds a double bond of the Kekule structure (`[s+]`,
/// `[se+]`, aromatic boron, `*`) keeps a whole ring out of the averaging, and
/// the duplicates then depend on which Kekule structure was picked: on atom
/// order here, on the canonical kekulization in RDKit. Such an atom is
/// typed as well, so its ring is averaged like any other mancude ring. The
/// same goes for a ring of carbon with aromatic Si or Ge, which RDKit skips
/// as if it were carbocyclic.
fn fractionalAtomicNumbers(allocator: Allocator, mol: *const Mol, orders: []const i8, in_ring: []const bool) Allocator.Error![]Frac {
    const n = mol.numAtoms();
    const fracs = try allocator.alloc(Frac, n);
    errdefer allocator.free(fracs);
    for (mol.atoms.items, fracs) |a, *f| f.* = .{ .num = a.atomic_num, .den = 1 };

    const types = try allocator.alloc(MancudeType, n);
    defer allocator.free(types);
    @memset(types, .other);
    var any = false;
    for (mol.atoms.items, 0..) |a, i| {
        const atom: AtomIdx = @intCast(i);
        // Hydrogens and single bonds in the low byte, double bonds in the
        // next, anything else far above.
        var btypes: u32 = a.totalHs();
        var ring = false;
        var kekule_double = false;
        for (mol.bondsOf(atom)) |bi| {
            btypes += switch (orders[bi]) {
                1 => 0x1,
                2 => 0x100,
                else => 0x1000000,
            };
            ring = ring or in_ring[bi];
            if (orders[bi] == 2 and in_ring[bi] and mol.bonds.items[bi].order == .aromatic) kekule_double = true;
        }
        if (!ring) continue;
        const q = a.formal_charge;
        switch (a.atomic_num) {
            6, 14, 32 => {
                if (q == 0 and btypes == 0x0102) {
                    types[i] = .cv4d3;
                    // An aromatic Si or Ge is no carbon for the shortcut
                    // below (RDKit takes it for one).
                    if (a.atomic_num != 6 and kekule_double) any = true;
                } else if (q == -1 and btypes == 0x0003) {
                    types[i] = .cv3d3_minus;
                    any = true;
                }
            },
            7, 15, 33 => {
                if (q == 0 and btypes == 0x0101) {
                    types[i] = .nv3d2;
                    any = true;
                } else if (q == -1 and btypes == 0x0002) {
                    types[i] = .nv2d2_minus;
                    any = true;
                } else if (q == 1 and btypes == 0x0102) {
                    types[i] = .nv4d3_plus;
                    any = true;
                }
            },
            8 => {
                if (q == 1 and btypes == 0x0101) {
                    types[i] = .ov3d2_plus;
                    any = true;
                }
            },
            else => {},
        }
        if (types[i] == .other and kekule_double) {
            types[i] = .kekule;
            any = true;
        }
    }
    // A purely carbocyclic system needs no averaging: every duplicate is a
    // carbon whichever way the bonds are drawn.
    if (!any) return fracs;

    // Drop typed atoms with fewer than two typed ring neighbours, until
    // only closed systems remain.
    const counts = try allocator.alloc(u32, n);
    defer allocator.free(counts);
    @memset(counts, 0);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    for (0..n) |i| {
        if (types[i] == .other) continue;
        const atom: AtomIdx = @intCast(i);
        for (mol.bondsOf(atom)) |bi| {
            if (in_ring[bi] and types[mol.neighbor(atom, bi)] != .other) counts[i] += 1;
        }
        if (counts[i] <= 1) try queue.append(allocator, atom);
    }
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const atom = queue.items[head];
        if (types[atom] == .other) continue;
        types[atom] = .other;
        for (mol.bondsOf(atom)) |bi| {
            if (!in_ring[bi]) continue;
            const nbr = mol.neighbor(atom, bi);
            if (types[nbr] == .other) continue;
            counts[nbr] -= 1;
            if (counts[nbr] == 1) try queue.append(allocator, nbr);
        }
    }

    // Number the systems that remain.
    const parts = try allocator.alloc(u32, n);
    defer allocator.free(parts);
    @memset(parts, 0);
    var n_parts: u32 = 0;
    for (0..n) |i| {
        if (parts[i] != 0 or types[i] == .other) continue;
        n_parts += 1;
        parts[i] = n_parts;
        queue.clearRetainingCapacity();
        try queue.append(allocator, @intCast(i));
        head = 0;
        while (head < queue.items.len) : (head += 1) {
            const atom = queue.items[head];
            for (mol.bondsOf(atom)) |bi| {
                if (!in_ring[bi]) continue;
                const nbr = mol.neighbor(atom, bi);
                if (parts[nbr] != 0 or types[nbr] == .other) continue;
                parts[nbr] = n_parts;
                try queue.append(allocator, nbr);
            }
        }
    }
    if (n_parts == 0) return fracs;

    const resonant = try allocator.alloc(bool, n_parts + 1);
    defer allocator.free(resonant);
    @memset(resonant, false);
    for (0..n) |i| {
        if (parts[i] == 0) continue;
        const atom: AtomIdx = @intCast(i);
        if (types[i] == .cv3d3_minus or types[i] == .nv2d2_minus) {
            resonant[parts[i]] = true;
            resonant[0] = true;
        }
        var num: u32 = 0;
        var den: u32 = 0;
        for (mol.bondsOf(atom)) |bi| {
            const nbr = mol.neighbor(atom, bi);
            if (parts[nbr] != parts[i]) continue;
            num += mol.atoms.items[nbr].atomic_num;
            den += 1;
        }
        if (den > 0) fracs[i] = .{ .num = num, .den = den };
    }
    if (!resonant[0]) return fracs;

    // Anionic systems: the charge moves, so every member sees the same
    // share of the multiple bonds.
    const nums = try allocator.alloc(u32, n_parts + 1);
    defer allocator.free(nums);
    const dens = try allocator.alloc(u32, n_parts + 1);
    defer allocator.free(dens);
    @memset(nums, 0);
    @memset(dens, 0);
    for (0..n) |i| {
        const part = parts[i];
        if (part == 0 or !resonant[part]) continue;
        dens[part] += 1;
        const atom: AtomIdx = @intCast(i);
        for (mol.bondsOf(atom)) |bi| {
            const nbr = mol.neighbor(atom, bi);
            if (orders[bi] > 1 and parts[nbr] == part) {
                nums[part] += @as(u32, @intCast(orders[bi] - 1)) * mol.atoms.items[nbr].atomic_num;
            }
        }
    }
    for (0..n) |i| {
        const part = parts[i];
        if (part != 0 and resonant[part] and dens[part] != 0) fracs[i] = .{ .num = nums[part], .den = dens[part] };
    }
    return fracs;
}

// ---------------------------------------------------------------------------
// Digraph

const no_node = std.math.maxInt(u32);

const flag_expanded: u8 = 0x1;
/// Duplicate of an atom already on the path to the root, at a ring closure.
const flag_ring_duplicate: u8 = 0x2;
/// Duplicate of the atom at the other end of a multiple bond.
const flag_bond_duplicate: u8 = 0x4;
const flag_duplicate: u8 = flag_ring_duplicate | flag_bond_duplicate;
/// Implicit hydrogen; the node has no atom.
const flag_implicit_h: u8 = 0x8;
const flag_duplicate_or_h: u8 = flag_duplicate | flag_implicit_h;

const Node = struct {
    /// Null for an implicit hydrogen.
    atom: ?AtomIdx,
    /// The node this one was created from; fixed, unlike edge directions.
    parent: u32,
    /// Number of nodes on the path from the original root, the root being
    /// 1. A ring duplicate has the distance of the atom it duplicates.
    dist: u32,
    /// Atomic number for rule 1a.
    frac: Frac,
    /// Element, 1 for implicit hydrogen.
    atomic_num: u8,
    /// Mass number; 0 when unspecified and for duplicates.
    mass_num: u16,
    /// Mass for rule 2; 0 for duplicates.
    mass: f64,
    /// Descriptor of the stereo unit at this node, for rules 3 to 5.
    aux: Desc = .none,
    flags: u8,
    edges: std.ArrayList(u32) = .empty,

    fn has(self: *const Node, mask: u8) bool {
        return self.flags & mask != 0;
    }
};

/// Edges point away from the current root.
const Edge = struct {
    beg: u32,
    end: u32,
};

/// Most ligands (neighbours, hydrogens and duplicates) one node may have.
const max_edges = 24;
/// Deepest nesting of ligand comparisons; bounds stack use.
const max_depth = 1000;

const EdgeBuf = struct {
    buf: [max_edges]u32 = undefined,
    len: usize = 0,

    fn slice(self: *EdgeBuf) []u32 {
        return self.buf[0..self.len];
    }
};

const Priority = struct {
    /// All ligands could be told apart.
    unique: bool,
    /// Exactly one of the decisions depended on chirality alone.
    pseudo: bool,
};

const Context = struct {
    gpa: Allocator,
    mol: *const Mol,
    /// Kekule bond orders; 0 for dative and zero-order bonds.
    orders: []const i8,
    fracs: []const Frac,
    options: Options,
};

const Digraph = struct {
    ctx: *const Context,
    /// Owns nodes and edges; released as a whole.
    arena: Allocator,
    nodes: std.ArrayList(Node) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    /// The node the digraph was grown from.
    origin: u32 = 0,
    /// `d_atropisomerMode`: the multiple bonds of the original root are
    /// expanded as everywhere else (the two atoms of an atropisomer bond are
    /// ordinary atoms, not a centre whose `>S=O` must stay three-ligand).
    atropisomer_mode: bool = false,
    root: u32 = 0,
    rule6_ref: ?AtomIdx = null,
    budget: u64,
    depth: u32 = 0,

    fn init(ctx: *const Context, arena: Allocator, atom: AtomIdx, budget: u64) Error!Digraph {
        var g: Digraph = .{ .ctx = ctx, .arena = arena, .budget = budget };
        const a = ctx.mol.atoms.items[atom];
        _ = try g.addNode(.{
            .atom = atom,
            .parent = no_node,
            .dist = 1,
            .frac = .{ .num = a.atomic_num, .den = 1 },
            .atomic_num = a.atomic_num,
            .mass_num = a.isotope,
            .mass = atomMass(a.atomic_num, a.isotope),
            .flags = 0,
        });
        return g;
    }

    fn addNode(self: *Digraph, node: Node) Error!u32 {
        if (self.nodes.items.len >= self.ctx.options.max_nodes) return error.TooManyNodes;
        try self.nodes.append(self.arena, node);
        return @intCast(self.nodes.items.len - 1);
    }

    fn addEdge(self: *Digraph, beg: u32, end: u32) Error!void {
        const e: u32 = @intCast(self.edges.items.len);
        try self.edges.append(self.arena, .{ .beg = beg, .end = end });
        try self.nodes.items[beg].edges.append(self.arena, e);
        try self.nodes.items[end].edges.append(self.arena, e);
    }

    /// Distance of `atom` on the path from the original root down to
    /// `node`, or 0 when the path does not pass through it.
    fn visited(self: *const Digraph, node: u32, atom: AtomIdx) u32 {
        var n = node;
        while (n != no_node) : (n = self.nodes.items[n].parent) {
            const cur = self.nodes.items[n];
            if (cur.atom == atom) return cur.dist;
        }
        return 0;
    }

    fn newChild(self: *Digraph, beg: u32, atom: AtomIdx) Error!void {
        const a = self.ctx.mol.atoms.items[atom];
        const end = try self.addNode(.{
            .atom = atom,
            .parent = beg,
            .dist = self.nodes.items[beg].dist + 1,
            .frac = .{ .num = a.atomic_num, .den = 1 },
            .atomic_num = a.atomic_num,
            .mass_num = a.isotope,
            .mass = atomMass(a.atomic_num, a.isotope),
            .flags = 0,
        });
        try self.addEdge(beg, end);
    }

    fn newDuplicate(self: *Digraph, beg: u32, atom: AtomIdx, flag: u8) Error!void {
        const a = self.ctx.mol.atoms.items[atom];
        var frac: Frac = .{ .num = a.atomic_num, .den = 1 };
        if (flag == flag_bond_duplicate) {
            const own = self.ctx.fracs[self.nodes.items[beg].atom.?];
            if (own.den > 1) frac = own;
        }
        const end = try self.addNode(.{
            .atom = atom,
            .parent = beg,
            .dist = self.visited(beg, atom),
            .frac = frac,
            .atomic_num = a.atomic_num,
            .mass_num = 0,
            .mass = 0,
            .flags = flag | flag_expanded,
        });
        try self.addEdge(beg, end);
    }

    fn newImplicitHydrogen(self: *Digraph, beg: u32) Error!void {
        const end = try self.addNode(.{
            .atom = null,
            .parent = beg,
            .dist = self.nodes.items[beg].dist + 1,
            .frac = .{ .num = 1, .den = 1 },
            .atomic_num = 1,
            .mass_num = 0,
            .mass = element.atomicWeight(1),
            .flags = flag_implicit_h | flag_expanded,
        });
        try self.addEdge(beg, end);
    }

    /// Duplicates for the extra bonds of the bond from `beg` to `nbr`: one
    /// per bond order above one, or exactly one in an anionic mancude
    /// system, where the bond orders are not meaningful.
    fn addBondDuplicates(self: *Digraph, beg: u32, nbr: AtomIdx, bond_order: i8) Error!void {
        const atom = self.nodes.items[beg].atom.?;
        if (self.ctx.mol.atoms.items[atom].formal_charge < 0 and self.ctx.fracs[atom].den > 1) {
            try self.newDuplicate(beg, nbr, flag_bond_duplicate);
            return;
        }
        var i: i8 = 1;
        while (i < bond_order) : (i += 1) try self.newDuplicate(beg, nbr, flag_bond_duplicate);
    }

    fn expand(self: *Digraph, beg: u32) Error!void {
        const mol = self.ctx.mol;
        const atom = self.nodes.items[beg].atom.?;
        // The node the path came from; null at the original root.
        const came_from: ?AtomIdx = blk: {
            const own = self.nodes.items[beg].edges.items;
            if (own.len == 0) break :blk null;
            const first = self.edges.items[own[0]];
            if (first.beg == beg) break :blk null;
            break :blk self.nodes.items[first.beg].atom;
        };
        const origin_atom = self.nodes.items[self.origin].atom.?;

        for (mol.bondsOf(atom)) |bi| {
            const nbr = mol.neighbor(atom, bi);
            const bond_order = self.ctx.orders[bi];
            if (self.visited(beg, nbr) == 0) {
                try self.newChild(beg, nbr);
                // The multiple bonds of the centre itself are not expanded
                // (>S=O is a three-ligand centre).
                if (self.origin != beg or self.atropisomer_mode) try self.addBondDuplicates(beg, nbr, bond_order);
            } else if (came_from != null and came_from.? == nbr) {
                // Multiple bond back towards the root.
                if (origin_atom != nbr or self.atropisomer_mode) {
                    var i: i8 = 1;
                    while (i < bond_order) : (i += 1) try self.newDuplicate(beg, nbr, flag_bond_duplicate);
                }
            } else {
                try self.newDuplicate(beg, nbr, flag_ring_duplicate);
                try self.addBondDuplicates(beg, nbr, bond_order);
            }
        }
        var h: u8 = 0;
        while (h < mol.atoms.items[atom].totalHs()) : (h += 1) try self.newImplicitHydrogen(beg);
    }

    /// Edges of a node, in and out, growing the digraph on first use. The
    /// slice stays valid: a node's edge list is final once it is expanded.
    fn edgesOf(self: *Digraph, node: u32) Error![]const u32 {
        if (!self.nodes.items[node].has(flag_expanded)) {
            self.nodes.items[node].flags |= flag_expanded;
            try self.expand(node);
        }
        return self.nodes.items[node].edges.items;
    }

    fn copyEdges(self: *Digraph, node: u32) Error!EdgeBuf {
        const src = try self.edgesOf(node);
        if (src.len > max_edges) return error.TooManyNeighbors;
        var out: EdgeBuf = .{};
        @memcpy(out.buf[0..src.len], src);
        out.len = src.len;
        return out;
    }

    /// A node without ligands of its own. Depends on whether the node has
    /// been expanded yet, as in the reference implementation.
    fn isTerminal(self: *const Digraph, node: u32) bool {
        const n = self.nodes.items[node];
        return n.has(flag_duplicate_or_h) or (n.has(flag_expanded) and n.edges.items.len == 1);
    }

    /// Makes `new_root` the root by reversing the edges on its path to the
    /// current root.
    fn changeRoot(self: *Digraph, new_root: u32) Error!void {
        var node = new_root;
        var flipped: ?u32 = null;
        while (true) {
            var up: ?u32 = null;
            for (try self.edgesOf(node)) |e| {
                if (e != flipped and self.edges.items[e].end == node) up = e;
            }
            const e = up orelse break;
            const edge = &self.edges.items[e];
            node = edge.beg;
            std.mem.swap(u32, &edge.beg, &edge.end);
            flipped = e;
        }
        self.root = new_root;
    }

    /// All nodes of `atom` below the current root, nearest first. Expands
    /// the whole digraph.
    fn nodesOf(self: *Digraph, atom: AtomIdx, out: *std.ArrayList(u32)) Error!void {
        const gpa = self.ctx.gpa;
        var queue: std.ArrayList(u32) = .empty;
        defer queue.deinit(gpa);
        try queue.append(gpa, self.root);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const node = queue.items[head];
            if (self.nodes.items[node].atom == atom) try out.append(gpa, node);
            for (try self.edgesOf(node)) |e| {
                const edge = self.edges.items[e];
                if (edge.beg == node) try queue.append(gpa, edge.end);
            }
        }
    }

    fn seenAtom(self: *const Digraph, atom: AtomIdx) bool {
        for (self.nodes.items) |n| {
            if (n.atom == atom) return true;
        }
        return false;
    }

    fn endOf(self: *const Digraph, edge: u32) *const Node {
        return &self.nodes.items[self.edges.items[edge].end];
    }
};

fn atomMass(atomic_num: u8, isotope: u16) f64 {
    if (isotope == 0) return element.atomicWeight(atomic_num);
    if (element.isotopeMass(atomic_num, isotope)) |m| return m;
    return if (atomic_num != 0) @floatFromInt(isotope) else 0;
}

// ---------------------------------------------------------------------------
// Sequence rules

const RuleKind = enum(u8) { r1a, r1b, r2, r3, r4a, r4b, r4c, r5, r6 };

const Rule = struct {
    kind: RuleKind,
    /// For the stand-in of rule 4b or 5 used while collecting descriptor
    /// pairs: ligands like this reference descriptor come first.
    ref: Desc = .none,
    stand_in: bool = false,
};

const all_rules = [_]Rule{
    .{ .kind = .r1a }, .{ .kind = .r1b }, .{ .kind = .r2 },
    .{ .kind = .r3 },  .{ .kind = .r4a }, .{ .kind = .r4b },
    .{ .kind = .r4c }, .{ .kind = .r5 },  .{ .kind = .r6 },
};
/// Rules that look at the constitution only.
const constitutional_rules = all_rules[0..3];

/// The rules used to order the ligands below the pair being compared under
/// `rule`: every rule up to and including it. For a stand-in that is the
/// reference sorter it belongs to (see `RefSorter`).
fn sorterOf(rule: *const Rule) []const Rule {
    std.debug.assert(!rule.stand_in);
    return all_rules[0 .. @backingInt(rule.kind) + 1];
}

/// Rules 1a to just before `kind`, followed by a stand-in for `kind` that
/// prefers descriptors like `ref`.
const RefSorter = struct {
    buf: [all_rules.len]Rule = undefined,
    len: usize = 0,

    fn init(kind: RuleKind, ref: Desc) RefSorter {
        var out: RefSorter = .{};
        const n = @backingInt(kind);
        @memcpy(out.buf[0..n], all_rules[0..n]);
        out.buf[n] = .{ .kind = kind, .ref = ref, .stand_in = true };
        out.len = n + 1;
        return out;
    }

    fn rules(self: *const RefSorter) []const Rule {
        return self.buf[0..self.len];
    }
};

/// Descriptors met while walking a branch, reduced to like/unlike the first.
const PairList = struct {
    items: std.ArrayList(Desc) = .empty,

    fn add(self: *PairList, allocator: Allocator, d: Desc) Allocator.Error!void {
        const r = d.ref();
        if (r != .none) try self.items.append(allocator, r);
    }

    fn compareTo(self: *const PairList, that: *const PairList) Error!i32 {
        const a = self.items.items;
        const b = that.items.items;
        if (a.len != b.len) return error.Inconsistent;
        if (a.len == 0) return 0;
        for (a[1..], b[1..]) |x, y| {
            if (a[0] == x and b[0] != y) return 1;
            if (a[0] != x and b[0] == y) return -1;
        }
        return 0;
    }
};

const Rules = struct {
    g: *Digraph,

    /// Compares the two ligands by their own nodes only. Positive when `a`
    /// ranks higher. Rules 5 and 6 answer with magnitude 2, which marks the
    /// decision as one that makes the centre pseudo-asymmetric.
    fn compare(self: Rules, rule: *const Rule, a: u32, b: u32) Error!i32 {
        const g = self.g;
        const an = g.endOf(a);
        const bn = g.endOf(b);
        switch (rule.kind) {
            .r1a => return Frac.order(an.frac, bn.frac),
            .r1b => {
                const ar = an.has(flag_ring_duplicate);
                const br = bn.has(flag_ring_duplicate);
                if (ar and br) return -cmp(an.dist, bn.dist);
                if (ar) return 1;
                if (br) return -1;
                return 0;
            },
            .r2 => {
                if (an.atomic_num == 0 and bn.atomic_num == 0) return 0;
                if (an.atomic_num == 0 or bn.atomic_num == 0) return cmp(an.atomic_num, bn.atomic_num);
                if (an.mass_num == 0 and bn.mass_num == 0) return 0;
                return cmp(an.mass, bn.mass);
            },
            .r3 => return cmp(rule3Rank(an.aux), rule3Rank(bn.aux)),
            .r4a => return cmp(rule4aRank(an.aux), rule4aRank(bn.aux)),
            .r4c => return cmp(rule4cRank(an.aux), rule4cRank(bn.aux)),
            .r4b, .r5 => {
                const at_root = g.edges.items[a].beg == g.root and g.edges.items[b].beg == g.root;
                if (!at_root) {
                    if (rule.ref == .none) return 0;
                    if (isPairable(an.aux) and isPairable(bn.aux)) {
                        const a_like = rule.ref == an.aux.ref();
                        const b_like = rule.ref == bn.aux.ref();
                        if (a_like and !b_like) return 1;
                        if (b_like and !a_like) return -1;
                    }
                    return 0;
                }
                // The pair lists live only for this comparison.
                var scratch = std.heap.ArenaAllocator.init(g.ctx.gpa);
                defer scratch.deinit();
                const end_a = g.edges.items[a].end;
                const end_b = g.edges.items[b].end;
                return if (rule.kind == .r4b)
                    self.compareLikeUnlike(scratch.allocator(), end_a, end_b)
                else
                    self.compareRS(scratch.allocator(), end_a, end_b);
            },
            .r6 => {
                const ref = g.rule6_ref orelse return 0;
                const a_is = an.atom == ref;
                const b_is = bn.atom == ref;
                if (a_is and !b_is) return 2;
                if (b_is and !a_is) return -2;
                return 0;
            },
        }
    }

    /// Compares two ligands under one rule through the whole of their
    /// branches: sphere by sphere, each node's ligands ordered first.
    fn recursiveCompare(self: Rules, rule: *const Rule, a_edge: u32, b_edge: u32) Error!i32 {
        const g = self.g;
        if (g.budget == 0 or g.depth >= max_depth) return error.BudgetExceeded;
        g.budget -= 1;

        const first = try self.compare(rule, a_edge, b_edge);
        if (first != 0) return first;

        g.depth += 1;
        defer g.depth -= 1;
        const gpa = g.ctx.gpa;
        // Deliberate deviation from RDKit, where the stand-in of rule 4b or 5
        // orders the ligands below the pair by itself alone (its sorter is
        // never replaced by the reference sorter). Like/unlike says nothing
        // about a ligand without a descriptor, so that is no ordering: the
        // ligands stay as the bond list has them, the positions compared
        // below pair unrelated ligands, and the descriptor of a cage atom
        // comes out as R, r or S depending on the atom order.
        var ref_sorter: RefSorter = undefined;
        const sorter = if (rule.stand_in) blk: {
            ref_sorter = .init(rule.kind, rule.ref);
            break :blk ref_sorter.rules();
        } else sorterOf(rule);
        var a_queue: std.ArrayList(u32) = .empty;
        defer a_queue.deinit(gpa);
        var b_queue: std.ArrayList(u32) = .empty;
        defer b_queue.deinit(gpa);
        try a_queue.append(gpa, a_edge);
        try b_queue.append(gpa, b_edge);

        var pos: usize = 0;
        while (pos < a_queue.items.len and pos < b_queue.items.len) : (pos += 1) {
            const a_node = g.edges.items[a_queue.items[pos]].end;
            const b_node = g.edges.items[b_queue.items[pos]].end;
            var as = try g.copyEdges(a_node);
            var bs = try g.copyEdges(b_node);

            // First the sets of ligands as they are, then, if those do not
            // differ, their branches in order.
            _ = try self.prioritize(sorter, a_node, as.slice(), false);
            _ = try self.prioritize(sorter, b_node, bs.slice(), false);
            const shared = @min(as.len, bs.len);
            for (as.buf[0..shared], bs.buf[0..shared]) |ae, be| {
                if (try self.isUpEdge(a_node, b_node, ae, be)) continue;
                const c = try self.compare(rule, ae, be);
                if (c != 0) return c;
            }
            if (as.len != bs.len) return cmp(as.len, bs.len);

            _ = try self.prioritize(sorter, a_node, as.slice(), true);
            _ = try self.prioritize(sorter, b_node, bs.slice(), true);
            for (as.slice(), bs.slice()) |ae, be| {
                if (try self.isUpEdge(a_node, b_node, ae, be)) continue;
                const c = try self.compare(rule, ae, be);
                if (c != 0) return c;
                try a_queue.append(gpa, ae);
                try b_queue.append(gpa, be);
            }
        }
        return 0;
    }

    /// Edges leading back towards the root are stepped over; they sort to
    /// the same position on both sides.
    fn isUpEdge(self: Rules, a_node: u32, b_node: u32, ae: u32, be: u32) Error!bool {
        const edges = self.g.edges.items;
        if (edges[ae].end != a_node) return false;
        if (edges[be].end != b_node) return error.Inconsistent;
        return true;
    }

    fn compareLigands(self: Rules, rules: []const Rule, node: u32, a: u32, b: u32, deep: bool) Error!i32 {
        const edges = self.g.edges.items;
        const a_out = edges[a].beg == node;
        const b_out = edges[b].beg == node;
        if (!a_out and b_out) return 1;
        if (a_out and !b_out) return -1;
        for (rules) |*rule| {
            const c = if (deep) try self.recursiveCompare(rule, a, b) else try self.compare(rule, a, b);
            if (c != 0) return c;
        }
        return 0;
    }

    /// Sorts the ligands of `node`, highest first.
    fn prioritize(self: Rules, rules: []const Rule, node: u32, edges: []u32, deep: bool) Error!Priority {
        var unique = true;
        var n_pseudo: u32 = 0;
        for (0..edges.len) |i| {
            var j = i;
            while (j > 0) : (j -= 1) {
                const c = try self.compareLigands(rules, node, edges[j - 1], edges[j], deep);
                if (c < -1 or c > 1) n_pseudo += 1;
                if (c < 0) {
                    std.mem.swap(u32, &edges[j], &edges[j - 1]);
                } else {
                    if (c == 0) unique = false;
                    break;
                }
            }
        }
        return .{ .unique = unique, .pseudo = n_pseudo == 1 };
    }

    /// Splits sorted ligands into runs of equal rank; `starts` receives the
    /// first index of each run.
    fn groups(self: Rules, rules: []const Rule, sorted: []const u32, starts: *[max_edges]u8) Error!usize {
        var n: usize = 0;
        for (sorted, 0..) |e, i| {
            if (i == 0 or try self.compareLigands(rules, self.g.edges.items[sorted[i - 1]].beg, sorted[i - 1], e, true) != 0) {
                starts[n] = @intCast(i);
                n += 1;
            }
        }
        return n;
    }

    // -- Rule 4b ------------------------------------------------------------

    /// The descriptors that occur most in the first sphere of the branch
    /// that has any: R, S, or both when they tie.
    fn referenceDescriptors(self: Rules, scratch: Allocator, node: u32, out: *[2]Desc) Error!usize {
        const g = self.g;
        const sorter = sorterOf(&all_rules[@backingInt(RuleKind.r4b)]);
        // Sets of equivalent nodes, sphere by sphere.
        var level: std.ArrayList([]const u32) = .empty;
        try level.append(scratch, try scratch.dupe(u32, &.{node}));
        while (level.items.len > 0) {
            for (level.items) |set| {
                var right: u32 = 0;
                var left: u32 = 0;
                for (set) |n| switch (g.nodes.items[n].aux) {
                    .R, .M, .seq_cis => right += 1,
                    .S, .P, .seq_trans => left += 1,
                    else => {},
                };
                if (right + left == 0) continue;
                if (right > left) {
                    out[0] = .R;
                    return 1;
                }
                if (right < left) {
                    out[0] = .S;
                    return 1;
                }
                out.* = .{ .R, .S };
                return 2;
            }

            var next: std.ArrayList([]const u32) = .empty;
            for (level.items) |set| {
                // For every node of the set, its ligands grouped by rank;
                // groups of the same rank across the set form a new set.
                var per_node: std.ArrayList(struct { edges: EdgeBuf, starts: [max_edges]u8, n: usize }) = .empty;
                for (set) |n| {
                    var buf: EdgeBuf = .{};
                    for (try g.edgesOf(n)) |e| {
                        const edge = g.edges.items[e];
                        if (edge.beg != n or g.isTerminal(edge.end)) continue;
                        if (buf.len == max_edges) return error.TooManyNeighbors;
                        buf.buf[buf.len] = e;
                        buf.len += 1;
                    }
                    _ = try self.prioritize(sorter, n, buf.slice(), true);
                    var starts: [max_edges]u8 = undefined;
                    const n_groups = try self.groups(sorter, buf.slice(), &starts);
                    try per_node.append(scratch, .{ .edges = buf, .starts = starts, .n = n_groups });
                }
                if (per_node.items.len == 0) continue;
                const n_groups = per_node.items[0].n;
                for (per_node.items) |p| {
                    if (p.n != n_groups) return error.Inconsistent;
                }
                for (0..n_groups) |gi| {
                    var eq: std.ArrayList(u32) = .empty;
                    for (per_node.items) |*p| {
                        const lo = p.starts[gi];
                        const hi = if (gi + 1 < p.n) p.starts[gi + 1] else p.edges.len;
                        for (p.edges.buf[lo..hi]) |e| try eq.append(scratch, g.edges.items[e].end);
                    }
                    if (eq.items.len > 0) try next.append(scratch, eq.items);
                }
            }
            level = next;
        }
        return 0;
    }

    /// Collects the descriptors of a branch in rank order, where ligands
    /// that tie are ordered by being like the list's reference.
    fn fillPairs(self: Rules, scratch: Allocator, kind: RuleKind, beg: u32, list: *PairList) Error!void {
        const g = self.g;
        const sorter = RefSorter.init(kind, list.items.items[0]);
        var queue: std.ArrayList(u32) = .empty;
        try queue.append(scratch, beg);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const node = queue.items[head];
            try list.add(scratch, g.nodes.items[node].aux);
            var edges = try g.copyEdges(node);
            _ = try self.prioritize(sorter.rules(), node, edges.slice(), true);
            for (edges.slice()) |e| {
                const edge = g.edges.items[e];
                if (edge.beg == node and !g.isTerminal(edge.end)) try queue.append(scratch, edge.end);
            }
        }
    }

    fn newPairList(scratch: Allocator, ref: Desc) Allocator.Error!PairList {
        var list: PairList = .{};
        try list.items.append(scratch, ref);
        return list;
    }

    /// Rule 4b at the root: like pairs before unlike pairs.
    fn compareLikeUnlike(self: Rules, scratch: Allocator, a: u32, b: u32) Error!i32 {
        var refs_a: [2]Desc = undefined;
        var refs_b: [2]Desc = undefined;
        const na = try self.referenceDescriptors(scratch, a, &refs_a);
        const nb = try self.referenceDescriptors(scratch, b, &refs_b);
        if ((na == 0) != (nb == 0)) return error.Inconsistent;
        if (na == 0) return 0;
        if (na == 1) return self.comparePairs(scratch, a, b, refs_a[0], refs_b[0]);
        if (nb != 2) return error.Inconsistent;

        var lists_a: [2]PairList = undefined;
        var lists_b: [2]PairList = undefined;
        for (0..2) |i| {
            lists_a[i] = try newPairList(scratch, refs_a[i]);
            try self.fillPairs(scratch, .r4b, a, &lists_a[i]);
            lists_b[i] = try newPairList(scratch, refs_b[i]);
            try self.fillPairs(scratch, .r4b, b, &lists_b[i]);
        }
        // Higher list first on each side.
        if (try lists_a[0].compareTo(&lists_a[1]) == -1) std.mem.swap(PairList, &lists_a[0], &lists_a[1]);
        if (try lists_b[0].compareTo(&lists_b[1]) == -1) std.mem.swap(PairList, &lists_b[0], &lists_b[1]);
        for (0..2) |i| {
            const c = try lists_a[i].compareTo(&lists_b[i]);
            if (c != 0) return c;
        }
        return 0;
    }

    /// Walks both branches in step; the first position where one descriptor
    /// is like its reference and the other is not decides.
    fn comparePairs(self: Rules, scratch: Allocator, a: u32, b: u32, ref_a: Desc, ref_b: Desc) Error!i32 {
        const g = self.g;
        const sorter_a = RefSorter.init(.r4b, ref_a);
        const sorter_b = RefSorter.init(.r4b, ref_b);
        var a_queue: std.ArrayList(u32) = .empty;
        var b_queue: std.ArrayList(u32) = .empty;
        try a_queue.append(scratch, a);
        try b_queue.append(scratch, b);
        var pos: usize = 0;
        while (pos < a_queue.items.len and pos < b_queue.items.len) : (pos += 1) {
            const a_node = a_queue.items[pos];
            const b_node = b_queue.items[pos];
            const des_a = g.nodes.items[a_node].aux.ref();
            const des_b = g.nodes.items[b_node].aux.ref();
            if (des_a == ref_a and des_b != ref_b) return 1;
            if (des_a != ref_a and des_b == ref_b) return -1;

            var edges = try g.copyEdges(a_node);
            _ = try self.prioritize(sorter_a.rules(), a_node, edges.slice(), true);
            for (edges.slice()) |e| {
                const edge = g.edges.items[e];
                if (edge.beg == a_node and !g.isTerminal(edge.end)) try a_queue.append(scratch, edge.end);
            }
            edges = try g.copyEdges(b_node);
            _ = try self.prioritize(sorter_b.rules(), b_node, edges.slice(), true);
            for (edges.slice()) |e| {
                const edge = g.edges.items[e];
                if (edge.beg == b_node and !g.isTerminal(edge.end)) try b_queue.append(scratch, edge.end);
            }
        }
        return 0;
    }

    // -- Rule 5 -------------------------------------------------------------

    /// Rule 5 at the root: the branch that is R-like where the other is
    /// S-like comes first. When the answer flips with the reference
    /// descriptor, it depends on chirality alone and gets magnitude 2.
    fn compareRS(self: Rules, scratch: Allocator, a: u32, b: u32) Error!i32 {
        var list_ra = try newPairList(scratch, .R);
        var list_rb = try newPairList(scratch, .R);
        var list_sa = try newPairList(scratch, .S);
        var list_sb = try newPairList(scratch, .S);
        try self.fillPairs(scratch, .r5, a, &list_ra);
        try self.fillPairs(scratch, .r5, a, &list_sa);
        try self.fillPairs(scratch, .r5, b, &list_rb);
        try self.fillPairs(scratch, .r5, b, &list_sb);
        const cmp_r = try list_ra.compareTo(&list_rb);
        const cmp_s = try list_sa.compareTo(&list_sb);
        if (cmp_r < 0) return if (cmp_s < 0) -1 else -2;
        if (cmp_r > 0) return if (cmp_s > 0) 1 else 2;
        return 0;
    }
};

fn rule3Rank(d: Desc) u8 {
    return switch (d) {
        .E => 1,
        .Z => 2,
        else => 0,
    };
}

fn rule4aRank(d: Desc) u8 {
    return switch (d) {
        .none, .unknown, .ns => 0,
        .r, .s, .E, .Z, .m, .p => 1,
        .R, .S, .seq_trans, .seq_cis, .M, .P => 2,
    };
}

fn rule4cRank(d: Desc) u8 {
    return switch (d) {
        .r, .m => 2,
        .s, .p => 1,
        else => 0,
    };
}

fn isPairable(d: Desc) bool {
    return d != .none and d != .ns;
}

// ---------------------------------------------------------------------------
// Stereo units

/// Stand-ins for ligands that are not atoms, in a centre's ligand list.
const ligand_h = std.math.maxInt(u32) - 1;
const ligand_lone_pair = std.math.maxInt(u32);

const Config = union(enum) {
    tetrahedral: struct {
        atom: AtomIdx,
        /// Ligands in the order the chirality mark refers to.
        ligands: [4]u32,
        ccw: bool,
    },
    double_bond: struct {
        bond: BondIdx,
        foci: [2]AtomIdx,
        /// The ligand on each end that the cis/trans mark refers to.
        carriers: [2]AtomIdx,
        cis: bool,
    },
    /// RDKit's `AtropisomerBond`.
    atropisomer: struct {
        bond: BondIdx,
        foci: [2]AtomIdx,
        /// The ligand on each end the mark refers to (`atrop.Ends.ref`).
        carriers: [2]AtomIdx,
        cw: bool,
    },

    fn focus(self: Config) AtomIdx {
        return switch (self) {
            .tetrahedral => |t| t.atom,
            .double_bond => |d| d.foci[0],
            .atropisomer => |d| d.foci[0],
        };
    }

    /// Descriptor of this unit seen from `node`, a node of one of its atoms.
    fn label(self: Config, g: *Digraph, node: u32, rules: []const Rule) Error!Desc {
        return switch (self) {
            .tetrahedral => |t| blk: {
                try g.changeRoot(node);
                break :blk labelTetrahedral(g, t.ligands, t.ccw, node, rules);
            },
            .double_bond => |d| labelDoubleBond(g, d.foci, d.carriers, d.cis, node, rules),
            .atropisomer => |d| labelAtropisomer(g, d.foci, d.carriers, d.cw, node, rules),
        };
    }
};

/// Whether `a` is an odd permutation of `b`; null when they are not
/// permutations of each other.
fn isOddPermutation(a: [4]u32, b: [4]u32) ?bool {
    var perm: [4]usize = undefined;
    var used: [4]bool = @splat(false);
    for (a, 0..) |x, i| {
        const j = for (b, 0..) |y, k| {
            if (x == y and !used[k]) break k;
        } else return null;
        used[j] = true;
        perm[i] = j;
    }
    var inversions: usize = 0;
    for (0..4) |i| {
        for (i + 1..4) |j| inversions += @intFromBool(perm[i] > perm[j]);
    }
    return inversions % 2 == 1;
}

fn labelTetrahedral(g: *Digraph, ligands: [4]u32, ccw_mark: bool, node: u32, rules: []const Rule) Error!Desc {
    const r: Rules = .{ .g = g };
    var edges = try g.copyEdges(node);
    if (edges.len < 3) return .ns;

    var priority = try r.prioritize(rules, node, edges.slice(), true);
    if (!priority.unique and edges.len == 4) {
        if (rules.len == constitutional_rules.len) return .unknown;
        // Rule 6: with two pairs of equal ligands (a spiro centre) one
        // ligand is made the reference; with four equal ligands the result
        // must not depend on which.
        defer g.rule6_ref = null;
        var starts: [max_edges]u8 = undefined;
        const n_groups = try r.groups(rules, edges.slice(), &starts);
        if (n_groups == 2) {
            g.rule6_ref = g.endOf(edges.buf[1]).atom;
            priority = try r.prioritize(rules, node, edges.slice(), true);
        } else if (n_groups == 1) {
            g.rule6_ref = g.endOf(edges.buf[0]).atom;
            _ = try r.prioritize(rules, node, edges.slice(), true);
            const first = edges.buf[0..4].*;
            g.rule6_ref = g.endOf(edges.buf[1]).atom;
            priority = try r.prioritize(rules, node, edges.slice(), true);
            if (isOddPermutation(first, edges.buf[0..4].*) orelse false) return .unknown;
        }
        if (!priority.unique) return .unknown;
    } else if (!priority.unique) {
        return .unknown;
    }

    var ordered: [4]u32 = undefined;
    var n: usize = 0;
    for (edges.slice()) |e| {
        const end = g.endOf(e);
        if (end.has(flag_bond_duplicate)) continue;
        if (n == 4) return error.Inconsistent;
        ordered[n] = if (end.has(flag_implicit_h)) ligand_h else end.atom.?;
        n += 1;
    }
    while (n < 4) : (n += 1) ordered[n] = ligand_lone_pair;

    const odd = isOddPermutation(ordered, ligands) orelse return error.Inconsistent;
    const ccw = ccw_mark != odd;
    if (ccw) return if (priority.pseudo) .s else .S;
    return if (priority.pseudo) .r else .R;
}

fn labelDoubleBond(g: *Digraph, foci: [2]AtomIdx, carriers_in: [2]AtomIdx, cis_mark: bool, root1: u32, rules: []const Rule) Error!Desc {
    const r: Rules = .{ .g = g };
    const constitutional = rules.len == constitutional_rules.len;

    // The node of the other end, across a real (non-duplicate) edge.
    const root2: u32 = for (try g.edgesOf(root1)) |e| {
        const edge = g.edges.items[e];
        const beg = g.nodes.items[edge.beg];
        const end = g.nodes.items[edge.end];
        if (beg.has(flag_duplicate) or end.has(flag_duplicate)) continue;
        if (isBetween(beg, end, foci)) break if (edge.beg == root1) edge.end else edge.beg;
    } else return .unknown;

    var edges1: EdgeBuf = .{};
    var edges2: EdgeBuf = .{};
    inline for (.{ root1, root2 }, .{ &edges1, &edges2 }) |root, out| {
        const all = try g.copyEdges(root);
        for (all.buf[0..all.len]) |e| {
            const edge = g.edges.items[e];
            if (isBetween(g.nodes.items[edge.beg], g.nodes.items[edge.end], foci)) continue;
            out.buf[out.len] = e;
            out.len += 1;
        }
    }
    if (edges1.len == 0 or edges2.len == 0) return .ns;

    var carriers = carriers_in;
    if (g.nodes.items[root1].atom.? == foci[1]) std.mem.swap(AtomIdx, &carriers[0], &carriers[1]);
    var cis = cis_mark;

    try g.changeRoot(root1);
    const p1 = try r.prioritize(rules, root1, edges1.slice(), true);
    if (!p1.unique and !constitutional) return .unknown;
    if (edges1.len > 1 and g.endOf(edges1.buf[0]).atom != carriers[0]) cis = !cis;

    try g.changeRoot(root2);
    const p2 = try r.prioritize(rules, root2, edges2.slice(), true);
    if (!p1.unique or !p2.unique) return .unknown;
    if (edges2.len > 1 and g.endOf(edges2.buf[0]).atom != carriers[1]) cis = !cis;

    const chirality_dependent = p1.pseudo != p2.pseudo;
    if (cis) return if (chirality_dependent) .seq_cis else .Z;
    return if (chirality_dependent) .seq_trans else .E;
}

/// `AtropisomerBond::label`: as `labelDoubleBond`, with duplicate nodes and
/// hydrogens left out of each end's ligands (`removeDuplicatesAndHs`), and M
/// or P for a counter-clockwise or clockwise turn between the higher-ranked
/// ligands.
fn labelAtropisomer(g: *Digraph, foci: [2]AtomIdx, carriers_in: [2]AtomIdx, cw_mark: bool, root1: u32, rules: []const Rule) Error!Desc {
    const r: Rules = .{ .g = g };
    const constitutional = rules.len == constitutional_rules.len;

    const root2: u32 = for (try g.edgesOf(root1)) |e| {
        const edge = g.edges.items[e];
        const beg = g.nodes.items[edge.beg];
        const end = g.nodes.items[edge.end];
        if (beg.has(flag_duplicate) or end.has(flag_duplicate)) continue;
        if (isBetween(beg, end, foci)) break if (edge.beg == root1) edge.end else edge.beg;
    } else return .unknown;

    var edges1: EdgeBuf = .{};
    var edges2: EdgeBuf = .{};
    inline for (.{ root1, root2 }, .{ &edges1, &edges2 }) |root, out| {
        const all = try g.copyEdges(root);
        for (all.buf[0..all.len]) |e| {
            const edge = g.edges.items[e];
            if (isBetween(g.nodes.items[edge.beg], g.nodes.items[edge.end], foci)) continue;
            const end = g.endOf(e);
            if (end.has(flag_duplicate) or end.atom == null) continue;
            if (g.ctx.mol.atoms.items[end.atom.?].atomic_num == 1) continue;
            out.buf[out.len] = e;
            out.len += 1;
        }
    }
    if (edges1.len == 0 or edges2.len == 0) return .ns;

    var carriers = carriers_in;
    if (g.nodes.items[root1].atom.? == foci[1]) std.mem.swap(AtomIdx, &carriers[0], &carriers[1]);
    var cw = cw_mark;

    try g.changeRoot(root1);
    const p1 = try r.prioritize(rules, root1, edges1.slice(), true);
    if (!p1.unique and !constitutional) return .unknown;
    if (edges1.len > 1 and g.endOf(edges1.buf[1]).atom == carriers[0]) cw = !cw;

    try g.changeRoot(root2);
    const p2 = try r.prioritize(rules, root2, edges2.slice(), true);
    if (!p1.unique or !p2.unique) return .unknown;
    if (edges2.len > 1 and g.endOf(edges2.buf[1]).atom == carriers[1]) cw = !cw;

    const chirality_dependent = p1.pseudo != p2.pseudo;
    if (cw) return if (chirality_dependent) .p else .P;
    return if (chirality_dependent) .m else .M;
}

fn isBetween(beg: Node, end: Node, foci: [2]AtomIdx) bool {
    return (beg.atom == foci[0] and end.atom == foci[1]) or (beg.atom == foci[1] and end.atom == foci[0]);
}

fn findConfigs(allocator: Allocator, mol: *const Mol) Allocator.Error![]Config {
    var configs: std.ArrayList(Config) = .empty;
    errdefer configs.deinit(allocator);

    for (mol.atoms.items, 0..) |a, i| {
        if (a.chiral_tag == .none) continue;
        const atom: AtomIdx = @intCast(i);
        const bonds = mol.bondsOf(atom);
        if (bonds.len < 2 or bonds.len > 4) continue;
        // Deliberately not RDKit: an allene centre carries a tag here, while
        // RDKit's readers drop the mark, so its labeler, which has no rule
        // for allenes, never sees one. It gets no label, as in RDKit.
        if (bonds.len == 2 and allene.find(mol, atom) != null) continue;
        var ligands: [4]u32 = undefined;
        var n: usize = 0;
        for (bonds) |bi| {
            ligands[n] = mol.neighbor(atom, bi);
            n += 1;
        }
        if (n < 4 and a.totalHs() > 0) {
            ligands[n] = ligand_h;
            n += 1;
        }
        while (n < 4) : (n += 1) ligands[n] = ligand_lone_pair;
        try configs.append(allocator, .{ .tetrahedral = .{
            .atom = atom,
            .ligands = ligands,
            .ccw = a.chiral_tag == .ccw,
        } });
    }

    for (mol.bonds.items, 0..) |b, i| {
        if (b.atrop == .none) continue;
        const e = atrop.ends(mol, @intCast(i)) orelse continue;
        try configs.append(allocator, .{ .atropisomer = .{
            .bond = @intCast(i),
            .foci = .{ b.begin, b.end },
            .carriers = .{ e.ref(0), e.ref(1) },
            .cw = b.atrop == .cw,
        } });
    }

    for (mol.bonds.items, 0..) |b, i| {
        if (b.stereo == .none or b.order != .double) continue;
        const ca = b.stereo_atoms[0];
        const cb = b.stereo_atoms[1];
        if (ca == cb or ca == b.end or cb == b.begin) continue;
        if (mol.bondBetween(b.begin, ca) == null or mol.bondBetween(b.end, cb) == null) continue;
        try configs.append(allocator, .{ .double_bond = .{
            .bond = @intCast(i),
            .foci = .{ b.begin, b.end },
            .carriers = .{ ca, cb },
            .cis = b.stereo == .cis,
        } });
    }
    return configs.toOwnedSlice(allocator);
}

/// Gives every other stereo unit that occurs in the digraph of `center` its
/// descriptor as seen from the centre, working inwards from the farthest so
/// that each can use the ones beyond it.
fn labelAuxiliary(g: *Digraph, configs: []const Config, center: usize) Error!void {
    const gpa = g.ctx.gpa;
    const Entry = struct { node: u32, config: usize, dist: u32 };
    var aux: std.ArrayList(Entry) = .empty;
    defer aux.deinit(gpa);
    var found: std.ArrayList(u32) = .empty;
    defer found.deinit(gpa);

    for (configs, 0..) |config, ci| {
        if (ci == center) continue;
        switch (config) {
            .tetrahedral => |t| if (!g.seenAtom(t.atom)) continue,
            .double_bond => |d| if (!g.seenAtom(d.foci[0]) and !g.seenAtom(d.foci[1])) continue,
            .atropisomer => |d| if (!g.seenAtom(d.foci[0]) and !g.seenAtom(d.foci[1])) continue,
        }
        found.clearRetainingCapacity();
        try g.nodesOf(config.focus(), &found);
        for (found.items) |node| {
            if (g.nodes.items[node].has(flag_duplicate)) continue;
            // A double bond or an atropisomer bond is labelled at whichever
            // of its two nodes is nearer the root.
            var low = node;
            const second_focus: ?AtomIdx = switch (config) {
                .tetrahedral => null,
                .double_bond => |d| d.foci[1],
                .atropisomer => |d| d.foci[1],
            };
            if (second_focus) |other_focus| {
                for (try g.edgesOf(node)) |e| {
                    const edge = g.edges.items[e];
                    if (g.nodes.items[edge.end].has(flag_duplicate)) continue;
                    if (g.nodes.items[edge.beg].atom != other_focus and g.nodes.items[edge.end].atom != other_focus) continue;
                    const other = if (edge.beg == node) edge.end else edge.beg;
                    if (g.nodes.items[other].dist < g.nodes.items[node].dist) low = other;
                }
            }
            if (g.nodes.items[low].has(flag_duplicate)) continue;
            try aux.append(gpa, .{ .node = low, .config = ci, .dist = g.nodes.items[low].dist });
        }
    }

    std.mem.sort(Entry, aux.items, {}, struct {
        fn farther(_: void, a: Entry, b: Entry) bool {
            return a.dist > b.dist;
        }
    }.farther);

    // Descriptors of one sphere are computed before any of them is stored,
    // so they do not see each other.
    const Pending = struct { node: u32, desc: Desc };
    var pending: std.ArrayList(Pending) = .empty;
    defer pending.deinit(gpa);
    var prev: u32 = std.math.maxInt(u32);
    for (aux.items) |entry| {
        if (entry.dist < prev) {
            for (pending.items) |p| g.nodes.items[p.node].aux = p.desc;
            pending.clearRetainingCapacity();
            prev = entry.dist;
        }
        const desc = try configs[entry.config].label(g, entry.node, &all_rules);
        for (pending.items) |*p| {
            if (p.node == entry.node) {
                p.desc = desc;
                break;
            }
        } else try pending.append(gpa, .{ .node = entry.node, .desc = desc });
    }
    for (pending.items) |p| g.nodes.items[p.node].aux = p.desc;
}

const Stage = enum { constitutional, full };

/// Labels one stereo unit in a digraph of its own. `budget` is the number of
/// comparisons allowed and is left at what remains.
fn labelConfig(ctx: *const Context, arena: Allocator, configs: []const Config, center: usize, stage: Stage, budget: *u64) Error!Desc {
    const config = configs[center];
    var g = try Digraph.init(ctx, arena, config.focus(), budget.*);
    g.atropisomer_mode = config == .atropisomer;
    defer budget.* = g.budget;
    const constitutional = try config.label(&g, g.origin, constitutional_rules);
    if (constitutional != .unknown or stage == .constitutional) return constitutional;
    try labelAuxiliary(&g, configs, center);
    return config.label(&g, g.origin, &all_rules);
}

fn bondOrderNumber(order: mol_mod.BondOrder) i8 {
    return switch (order) {
        .zero, .dative => 0,
        .single, .aromatic => 1,
        .double => 2,
        .triple => 3,
        .quadruple => 4,
    };
}

/// CIP descriptors of every stereo mark in a sanitized molecule. The
/// molecule is left as it is (ring information may be computed and cached).
pub fn assign(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!Labels {
    const atoms = try allocator.alloc(Label, mol.numAtoms());
    errdefer allocator.free(atoms);
    const bonds = try allocator.alloc(Label, mol.numBonds());
    errdefer allocator.free(bonds);
    @memset(atoms, .none);
    @memset(bonds, .none);
    var out: Labels = .{ .allocator = allocator, .atoms = atoms, .bonds = bonds };

    const configs = try findConfigs(allocator, mol);
    defer allocator.free(configs);
    if (configs.len == 0) return out;

    const info = try mol.ringInfo();
    const in_ring = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(in_ring);
    for (in_ring, 0..) |*r, i| r.* = info.isBondInRing(@intCast(i));

    // Multiple bonds are expanded from a Kekule structure.
    const orders = try allocator.alloc(i8, mol.numBonds());
    defer allocator.free(orders);
    {
        var kekule = try mol.clone(allocator);
        defer kekule.deinit();
        const kekule_info = try kekule.ringInfo();
        kekulize.kekulize(allocator, &kekule, kekule_info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // Aromatic bonds that cannot be localized count as single.
            else => {},
        };
        for (kekule.bonds.items, orders) |b, *o| o.* = bondOrderNumber(b.order);
    }

    const fracs = try fractionalAtomicNumbers(allocator, mol, orders, in_ring);
    defer allocator.free(fracs);

    const ctx: Context = .{ .gpa = allocator, .mol = mol, .orders = orders, .fracs = fracs, .options = options };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // First what the constitutional rules settle quickly, then the rest.
    const pending = try allocator.alloc(bool, configs.len);
    defer allocator.free(pending);
    for (configs, pending, 0..) |config, *wait, ci| {
        _ = arena.reset(.retain_capacity);
        var budget: u64 = preliminary_comparisons;
        const result = labelConfig(&ctx, arena.allocator(), configs, ci, .constitutional, &budget);
        out.comparisons += preliminary_comparisons - budget;
        const desc = result catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => Desc.unknown,
        };
        wait.* = desc == .unknown;
        if (!wait.*) out.set(config, desc.toLabel());
    }

    // The rest shares `max_comparisons`. Handing the whole budget to the
    // marks one after the other would let the first hopeless one (a centre
    // of a symmetric cage) use it all up and leave the marks behind it
    // without a descriptor: which ones would depend on the atom order.
    // Instead every pending mark gets the same share, and the marks that
    // needed more are tried again with what the others left over, as long
    // as that at least doubles their share. (RDKit has one budget for the
    // molecule and labels nothing when it runs out.)
    var n_pending: u64 = 0;
    for (pending) |wait| n_pending += @intFromBool(wait);
    var remaining = options.max_comparisons;
    var share: u64 = 0;
    while (n_pending > 0) {
        const next = remaining / n_pending;
        if (next == 0 or next < 2 * share) break;
        share = next;
        for (configs, pending, 0..) |config, *wait, ci| {
            if (!wait.*) continue;
            _ = arena.reset(.retain_capacity);
            var budget = share;
            const result = labelConfig(&ctx, arena.allocator(), configs, ci, .full, &budget);
            out.comparisons += share - budget;
            remaining -= share - budget;
            const label: Label = if (result) |desc|
                desc.toLabel()
            else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.BudgetExceeded => continue,
                // A larger share would not help.
                error.TooManyNodes, error.TooManyNeighbors => blk: {
                    out.gave_up += 1;
                    break :blk .unknown;
                },
                error.Inconsistent => .unknown,
            };
            out.set(config, label);
            wait.* = false;
            n_pending -= 1;
        }
    }
    for (configs, pending) |config, wait| {
        if (!wait) continue;
        out.gave_up += 1;
        out.set(config, .unknown);
    }
    return out;
}

const testing = std.testing;

fn expectLabels(smiles: []const u8, expected: []const u8) !void {
    const parseSmiles = @import("root.zig").parseSmiles;
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var labels = try assign(testing.allocator, &m, .{});
    defer labels.deinit();

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (labels.atoms, 0..) |l, i| {
        if (l != .none) try w.print("{d}:{s} ", .{ i, l.text() });
    }
    for (labels.bonds, m.bonds.items) |l, b| {
        if (l != .none) try w.print("{d}-{d}:{s} ", .{ b.begin, b.end, l.text() });
    }
    const got = std.mem.trimEnd(u8, w.buffered(), " ");
    testing.expectEqualStrings(expected, got) catch |err| {
        std.debug.print("smiles: {s}\n", .{smiles});
        return err;
    };
}

// Expected descriptors are those of RDKit 2026.09.2 (`rdCIPLabeler`) unless a
// comment says otherwise.

test "constitutional rules" {
    try expectLabels("C[C@H](F)Cl", "1:R");
    try expectLabels("C[C@@H](F)Cl", "1:S");
    try expectLabels("Br[C@H](Cl)F", "1:S");
    try expectLabels("N[C@@H](C)C(=O)O", "1:S");
    try expectLabels("N[C@@H](CS)C(=O)O", "1:R");
    try expectLabels("F/C=C/Cl", "1-2:E");
    try expectLabels("F/C=C\\Cl", "1-2:Z");
    try expectLabels("C/C=C(C)/N", "1-2:E");
    try expectLabels("CC\\C(\\C(\\C)=N\\O)=N\\O", "3-5:E 2-7:Z");
    try expectLabels("C[C@H](O)[C@H](C)O", "1:S 3:S");
    try expectLabels("C1C[C@H](C)C(=O)C[C@H]1O", "2:S 7:S");
    // Unmarked centres and bonds get no label.
    try expectLabels("C(C)(F)Cl", "");
    try expectLabels("FC=CCl", "");
}

test "the multiple bonds of the centre are not expanded" {
    // Lone pair as the fourth ligand; =O ranks as an oxygen without
    // substituents, below OH.
    try expectLabels("C[S@](=O)c1ccccc1", "1:S");
    try expectLabels("C[P@](=O)(O)c1ccccc1", "1:S");
    try expectLabels("CCO[P@H](=O)O", "3:R");
    // =O and O- cannot be told apart.
    try expectLabels("CCOCC[P@H](=O)[O-]", "5:?");
}

test "atropisomers expand the multiple bonds of both foci" {
    // RDKit's atropisomer test files (RP-6306, ZM374979): the two
    // substituents of one end differ only through the duplicate node of
    // the aromatic bond back to the focus, which an atropisomer's digraph
    // has and a centre's does not (`d_atropisomerMode`).
    try expectLabels("Cc1ccc(O)c(C)c1-n1c(N)c(C(N)=O)c2cc(C)c(C)nc21 |wU:9.10|", "8-9:P");
    try expectLabels("CCc1c(C#N)cc2ccccc2c1C(=O)N(C)C[C@H](CCN1CCC(CC1)c1ccccc1S(C)=O)c1ccc(Cl)c(Cl)c1 |wU:13.13|", "19:R 13-14:M");
}

test "isotopes" {
    try expectLabels("[2H][C@H](C)O", "1:R");
    try expectLabels("C[C@H]([13CH3])O", "1:R");
    // Hydrogen of natural abundance outranks protium.
    try expectLabels("[2H]/C(=C(/[1H])\\[H])/[H]", "1-2:Z");
    // The same ranking at a tetrahedral centre. RDKit gives R: it ranks the
    // hydrogens this way too, but then counts the implicit one as lowest.
    try expectLabels("[1H][C@H](F)Cl", "1:S");
}

test "ring duplicates" {
    try expectLabels("*C1C[C@H](CCC)[C@@H](C)[C@H](C)C1", "3:R 7:S 9:R");
    try expectLabels(
        "CC1(OC2=C(C=3NC[C@@]4(C3C=C2)C([C@@H]5C[C@@]67C(N([C@]5(C4)CN6CC[C@@]7(C)O)C)=O)(C)C)OC=C1)C",
        "8:R 13:S 15:R 18:S 24:R",
    );
}

test "stereo-dependent rules" {
    // Rule 3, Z before E, makes the outer centres rankable; rule 5 makes
    // the middle one pseudo-asymmetric.
    try expectLabels(
        "C\\C=C/[C@@H](\\C=C\\C)[C@H](C)[C@H](\\C=C/C)\\C=C\\C",
        "3:R 7:r 9:S 1-2:Z 4-5:E 10-11:Z 13-14:E",
    );
    // Rule 4b, like before unlike.
    try expectLabels("CC[C@H](C)CCCCC[C@H]1CC[C@@H](C)CC1", "2:S 9:s 12:S");
    try expectLabels("OC(=O)[C@H]1CC[C@@H](CC1)O[C@@H](F)Cl", "3:S 6:r 10:S");
    try expectLabels("OC(=O)[C@H]1CC[C@@H](CC1)O[CH](Cl)Cl", "3:r 6:r");
    // Rule 5, R before S.
    try expectLabels("O[C@H](C)[C@@H](O)[C@H](C)O", "1:R 3:s 5:S");
    try expectLabels(
        "C1/C(=C2\\C[C@H]3CCCC[C@H]3C2)C[C@H]2CCCC[C@@H]12",
        "4:R 9:S 12:R 17:S 1-2:E",
    );
}

test "limits give up on a mark instead of running away" {
    const parseSmiles = @import("root.zig").parseSmiles;
    {
        var m = try parseSmiles(testing.allocator, "C[C@H](F)Cl", .{});
        defer m.deinit();
        var labels = try assign(testing.allocator, &m, .{ .max_nodes = 3 });
        defer labels.deinit();
        try testing.expectEqual(@as(u32, 1), labels.gave_up);
        try testing.expectEqual(Label.unknown, labels.atoms[1]);
    }
    {
        // The outer centres are settled by the constitutional rules and do
        // not draw on the shared budget; the middle one needs rule 5.
        var m = try parseSmiles(testing.allocator, "O[C@H](C)[C@@H](O)[C@H](C)O", .{});
        defer m.deinit();
        var labels = try assign(testing.allocator, &m, .{ .max_comparisons = 1 });
        defer labels.deinit();
        try testing.expectEqual(@as(u32, 1), labels.gave_up);
        try testing.expectEqual(Label.R, labels.atoms[1]);
        try testing.expectEqual(Label.unknown, labels.atoms[3]);
        try testing.expectEqual(Label.S, labels.atoms[5]);
    }
    {
        // A pseudo-asymmetric centre carrying a C60 cage: its auxiliary
        // descriptors need the whole digraph, which has far too many paths.
        const cage = "C12C3C4C5C1C1C6C7C2C2C8C3C3C9C4C4C%10C5C5C1C1C6C6C%11C7C2C2C7C8C3C3C8C9C4" ++
            "C4C9C%10C5C5C1C1C6C6C%11C2C2C7C3C3C8C4C4C9C5C1C1C6C2C3C41";
        var m = try parseSmiles(testing.allocator, "O[C@H](C)[C@@H](" ++ cage ++ ")[C@H](C)O", .{});
        defer m.deinit();
        var labels = try assign(testing.allocator, &m, .{ .max_nodes = 5_000 });
        defer labels.deinit();
        try testing.expectEqual(@as(u32, 1), labels.gave_up);
        try testing.expectEqual(Label.R, labels.atoms[1]);
        try testing.expectEqual(Label.unknown, labels.atoms[3]);
        try testing.expectEqual(Label.S, labels.atoms[64]);
    }
}

/// Writes the molecule in other atom orders and expects every atom and bond
/// to keep its descriptor. Atom-map numbers say which atom is which.
fn expectOrderIndependent(smiles: []const u8, options: Options) !void {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var expected = try assign(testing.allocator, &m, options);
    defer expected.deinit();
    for (m.atoms.items, 1..) |*a, number| a.atom_map = @intCast(number);

    var seed: u64 = 1;
    while (seed <= 6) : (seed += 1) {
        const shuffled = try root.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
        defer testing.allocator.free(shuffled);
        errdefer std.debug.print("smiles: {s}\nshuffled: {s}\n", .{ smiles, shuffled });
        var other = try root.parseSmiles(testing.allocator, shuffled, .{});
        defer other.deinit();
        var got = try assign(testing.allocator, &other, options);
        defer got.deinit();
        try testing.expectEqual(expected.gave_up, got.gave_up);
        for (other.atoms.items, got.atoms) |a, label| {
            try testing.expectEqual(expected.atoms[a.atom_map - 1], label);
        }
        for (other.bonds.items, got.bonds) |b, label| {
            const begin: AtomIdx = @intCast(other.atoms.items[b.begin].atom_map - 1);
            const end: AtomIdx = @intCast(other.atoms.items[b.end].atom_map - 1);
            try testing.expectEqual(expected.bonds[m.bondBetween(begin, end).?], label);
        }
    }
}

test "descriptors do not depend on the Kekule structure" {
    // Aromatic atoms outside RDKit's table of mancude atom types. The
    // duplicate at the ring atom next to the centre is the dummy (below
    // hydrogen) in one Kekule structure and a carbon (above it) in the
    // other, which decides between the ring and a CH2 group. Averaged it
    // is 3, and the ring comes first.
    try expectLabels("Cc1cccc(*1)[C@@H]2C[C@H]2N", "7:S 9:R");
    try expectLabels("c1ccc(*c1C)[C@@H]1C[C@H]1N", "7:S 9:R");
    try expectLabels("CC[C@H](C)c1*cc(O)cc1", "2:S");
    try expectLabels("[C@H](C)(CC)c1ccc(O)c*1", "0:S");
    const cases = [_][]const u8{
        "Cc1cccc(*1)[C@@H]2C[C@H]2N",
        "CC[C@H](C)c1*cc(O)cc1",
        "CC(C)[C@@H](c1ccc(Br)cb1)C2=C(O)c3ccccc3OC2=O",
        "COC(=O)[C@H]1COCC[C@H]1c2cccc(OC)b2",
        "C[C@H](c1cccc[s+]1)c1[s+]cccc1C",
        "C[C@H](c1ccc[se+]c1)c1c[o+]ccc1",
        "C[C@H](c1cccc[siH]1)c1[siH]cccc1C",
        "C/C=C/[C@H]1C[C@@H](C)C1",
        "O[C@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
    };
    for (cases) |smi| try expectOrderIndependent(smi, .{});
}

test "descriptors of cage atoms do not depend on the atom order" {
    // The two cage neighbours of the centre with N and S have the same
    // constitution, descriptors R and S, and the same sequence of like and
    // unlike pairs behind them, which leaves the decision to rule 5. To see
    // that, rule 4b has to walk the two rings below each of them in the
    // same order. RDKit gives R or S depending on how the SMILES is
    // written: R for the first two, S for the third.
    try expectLabels("N[C@]1(S)[C@@H]2[C@@H]3C[C@@H]2[C@@H]31", "1:r 3:R 4:S 6:R 7:S");
    try expectLabels("C1[C@@H]2[C@@H]3[C@](S)(N)[C@@H]2[C@H]13", "1:R 2:S 3:r 6:R 7:S");
    try expectLabels("C1[C@H]2[C@H]3[C@]([C@H]2[C@@H]13)(N)S", "1:S 2:R 3:r 4:S 5:R");
}

test "an expensive mark does not use up the budget of the others" {
    // The two ring centres need about 800 comparisons each, the middle
    // centre of the pentanetriol fewer than 350. Handing out the budget in
    // atom order would leave nothing for the triol.
    const smiles = "OC(=O)[C@H]1CC[C@@H](CC1)O[CH](Cl)Cl.O[C@H](C)[C@@H](O)[C@H](C)O";
    const options: Options = .{ .max_comparisons = 1_500 };
    {
        const parseSmiles = @import("root.zig").parseSmiles;
        var m = try parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        var labels = try assign(testing.allocator, &m, options);
        defer labels.deinit();
        try testing.expectEqual(@as(u32, 2), labels.gave_up);
        try testing.expectEqual(Label.unknown, labels.atoms[3]);
        try testing.expectEqual(Label.unknown, labels.atoms[6]);
        try testing.expectEqual(Label.R, labels.atoms[14]);
        try testing.expectEqual(Label.s, labels.atoms[16]);
        try testing.expectEqual(Label.S, labels.atoms[18]);
    }
    try expectOrderIndependent(smiles, options);
}

test "mancude ring systems average the atomic number of duplicates" {
    const parseSmiles = @import("root.zig").parseSmiles;
    const cases = [_]struct { smi: []const u8, num: u32, den: u32 }{
        .{ .smi = "[CH-]1C=CC=C1", .num = 24, .den = 5 },
        .{ .smi = "[CH-]1C=C1", .num = 12, .den = 3 },
        // No heteroatom: nothing to average.
        .{ .smi = "c1ccccc1", .num = 6, .den = 1 },
    };
    for (cases) |c| {
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        var kekule = try m.clone(testing.allocator);
        defer kekule.deinit();
        try kekulize.kekulize(testing.allocator, &kekule, try kekule.ringInfo());
        const orders = try testing.allocator.alloc(i8, m.numBonds());
        defer testing.allocator.free(orders);
        const in_ring = try testing.allocator.alloc(bool, m.numBonds());
        defer testing.allocator.free(in_ring);
        for (kekule.bonds.items, orders, in_ring) |b, *o, *r| {
            o.* = bondOrderNumber(b.order);
            r.* = true;
        }
        const fracs = try fractionalAtomicNumbers(testing.allocator, &m, orders, in_ring);
        defer testing.allocator.free(fracs);
        for (fracs) |f| {
            try testing.expectEqual(c.num, f.num);
            try testing.expectEqual(c.den, f.den);
        }
    }
}
