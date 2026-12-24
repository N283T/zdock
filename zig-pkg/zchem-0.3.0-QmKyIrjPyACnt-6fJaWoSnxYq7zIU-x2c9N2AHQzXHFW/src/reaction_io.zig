//! Reactions as text: reaction SMARTS and reaction SMILES, read and written,
//! with the templates kept as RDKit keeps them (`ChemicalReaction`), agents
//! included. MDL RXN and RD files are in `reaction_mdl.zig`.
//!
//! A `ChemicalReaction` is the reaction as a set of template molecules:
//! reactants, agents and products. Each template is a `Mol` with the
//! properties RDKit gives the template's atoms and bonds, plus for every
//! atom and bond the query it carries, as SMARTS, and how RDKit classifies
//! that query (which decides how it is written to a Molfile, whether a
//! reacting atom has changed, and which fingerprint bits it sets). Reading a
//! reaction SMARTS keeps each atom's and bond's SMARTS as written.
//!
//! `ChemicalReaction.compile` turns the templates into a `reaction.Reaction`
//! that can be run. A reaction read from SMARTS compiles from the text it
//! was read from, so it behaves exactly as `Reaction.parse` would. Reactions
//! read from SMILES or RXN files compile from SMARTS written for the
//! purpose: their template atoms match as RDKit matches a plain atom
//! (element, and charge, isotope where the template has one), and their
//! product atoms set what RDKit's runner sets for such templates (see
//! "Reaction files" in `docs/rdkit-differences.md`).
//!
//! The writers follow RDKit's `ReactionToSmarts` and `ReactionToSmiles`:
//! each template is written on its own, in parentheses when it has several
//! fragments, and the templates of each role are sorted. The SMARTS of a
//! template is not RDKit's text (the atoms and bonds keep their own SMARTS,
//! and the atom order is a depth-first walk from atom 0), but it reads back
//! into the same query.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const smiles_parser = @import("smiles_parser.zig");
const smiles_writer = @import("smiles_writer.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const reaction = @import("reaction.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const BondDir = mol_mod.BondDir;
const ChiralTag = mol_mod.ChiralTag;
const Query = query_mod.Query;
const AtomExpr = query_mod.AtomExpr;
const BondExpr = query_mod.BondExpr;
const ExprIdx = query_mod.ExprIdx;

pub const ParseError = error{
    /// The text is not a reaction; see `Diagnostic`.
    InvalidReaction,
} || Allocator.Error;

pub const Diagnostic = struct {
    pos: usize = 0,
    message: []const u8 = "",
};

/// What the templates were read from. RDKit treats them differently when
/// the reaction is run: SMARTS and SMILES templates let a product atom keep
/// the charge, hydrogen count and isotope of its reactant atom unless the
/// template writes one ("implicit properties"); RXN templates do not.
pub const Origin = enum { smarts, smiles, mdl };

pub const Role = enum { reactant, agent, product };

/// RDKit's description of the root of an atom query.
pub const AtomKind = enum {
    /// Not a query: an atom of a SMILES template.
    plain,
    /// `AtomAtomicNum`: `[#6]`, `[Na]`, and the atoms of RXN templates.
    atomic_num,
    /// `AtomType`: `C`, `c` (element and aromaticity).
    atom_type,
    /// `AtomNull`: `*`, and `R#` in a Molfile.
    null_query,
    /// An `AtomAnd`, `AtomOr` or any other query.
    other,
};

pub const AtomInfo = struct {
    /// The atom's query as SMARTS, without brackets and map number; null
    /// for an atom that is matched as RDKit matches a plain atom.
    query: ?[]const u8 = null,
    kind: AtomKind = .plain,
    /// RDKit's `isComplexQuery`.
    complex: bool = false,
    /// RDKit's `isAtomListQuery`; `list` holds the elements.
    is_list: bool = false,
    list: []const u8 = &.{},
    list_negated: bool = false,
    /// The Molfile writer's `hasComplexQuery`: the query is written as a
    /// `V` line.
    mdl_complex: bool = false,
    /// The query is written as a SMARTSQ data S-group (RDKit's
    /// `createSMARTSQSubstanceGroups`).
    smartsq: bool = false,
    /// The pattern fingerprint leaves the atom out (`AtomNull` or complex).
    pattern_query: bool = false,
    /// Molfile generic atom symbol (`A`, `Q`, ...), when the atom is one.
    mdl_symbol: ?[]const u8 = null,
    /// R-group label (`R#` with `M  RGP`), 0 for none.
    rlabel: u32 = 0,
    /// Molfile atom value (`V` line).
    value: ?[]const u8 = null,
    /// Molfile inversion/retention flag (1 inverted, 2 retained).
    inversion: u8 = 0,
    exact_change: bool = false,
    /// Molfile query properties as written, kept for `molfile_query` (the
    /// reaction code does not use them): ring bond count (`M  RBC`,
    /// `RBCNT`), substitution count (`M  SUB`, `SUBST`), unsaturation
    /// (`M  UNS`, `UNSAT`), a hydrogen count of zero (V2000 `1`, V3000
    /// `HCOUNT=-1`), and whether the block was V3000 (the counts differ
    /// in meaning at the top of their range).
    mdl_rbc: i8 = 0,
    mdl_subst: i8 = 0,
    mdl_unsat: bool = false,
    mdl_h0: bool = false,
    mdl_v3000: bool = false,
    /// ChemDraw query properties that a Molfile has no word for
    /// (`cdxml.parseQueries`): at most this many substituents
    /// (`SubstituentsUpTo`), up to this many more than drawn
    /// (`FreeSites`), no unsaturation (`UnsaturatedBonds="MustBeAbsent"`),
    /// and as many ring bonds as drawn (`RingBondCount="AsDrawn"`), which
    /// RDKit adds after the other properties. -1 for none.
    cdx_subst_max: i8 = -1,
    cdx_free_sites: i8 = -1,
    cdx_saturated: bool = false,
    cdx_rbc_as_drawn: bool = false,
    /// Generic-group label of a dummy atom (`ARY`, `ALK`, ...): an atom
    /// symbol of the file or the label of a superatom S-group.
    label: ?[]const u8 = null,
};

/// RDKit's description of the root of a bond query.
pub const BondKind = enum {
    /// Not a query bond.
    plain,
    /// `BondOrder`: `-`, `=`, `#`, `:`, `$`.
    order,
    /// An unwritten SMARTS bond (or `/`, `\`): single or aromatic.
    single_or_aromatic,
    single_or_double,
    double_or_aromatic,
    /// `BondNull`: `~`.
    any,
    /// `BondOr`.
    bond_or,
    /// `BondAnd`, ring queries and anything else.
    other,
};

pub const BondInfo = struct {
    /// The bond's query as SMARTS, directions read from `begin` to `end`;
    /// null for a plain bond.
    query: ?[]const u8 = null,
    kind: BondKind = .plain,
    negated: bool = false,
    /// For `BondOr`: both children are `BondOrder` queries with these
    /// orders (else null).
    or_orders: ?[2]BondOrder = null,
    /// Molfile bond type written for the query (5 to 8), 0 for an order.
    mdl_type: u8 = 0,
    /// Molfile topology: 0 either, 1 ring, 2 chain.
    topology: u8 = 0,
    /// Molfile reacting-centre status.
    rxn_center: i8 = 0,
    /// A double bond drawn crossed in a Molfile: configuration unknown.
    crossed: bool = false,
    /// RDKit's `hasComplexBondTypeQuery`: the query constrains the bond
    /// order in more than one plain way (an unwritten SMARTS bond, `-,=`,
    /// `!-`). Such bonds add nothing to the valence of their atoms.
    complex_type: bool = false,
};

pub const Template = struct {
    mol: Mol,
    atoms: []AtomInfo,
    bonds: []BondInfo,
    /// The SMARTS this template was read from.
    source: ?[]const u8 = null,
    /// Header line of the Molfile it came from.
    name: []const u8 = "",
    /// 2D coordinates of a Molfile template.
    has_coords: bool = false,
    /// Writing: draw double bonds that could have a configuration but have
    /// none crossed (RDKit's `shouldBeACrossedBond`). Off when the
    /// coordinates are the ones read and so already say what the file did;
    /// `BondInfo.crossed` still applies.
    cross_unspecified: bool = true,

    pub fn numAtoms(self: *const Template) usize {
        return self.atoms.len;
    }

    /// Atoms heavier than hydrogen (RDKit's `getNumHeavyAtoms`): query
    /// atoms that name no element (`*`, `[C,N]`) do not count.
    pub fn numHeavyAtoms(self: *const Template) usize {
        var n: usize = 0;
        for (self.mol.atoms.items) |a| {
            if (a.atomic_num > 1) n += 1;
        }
        return n;
    }

    /// Number of distinct non-zero atom-map numbers.
    pub fn numMappedAtoms(self: *const Template, scratch: Allocator) Allocator.Error!usize {
        var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer seen.deinit(scratch);
        for (self.mol.atoms.items) |a| {
            if (a.atom_map != 0) try seen.put(scratch, a.atom_map, {});
        }
        return seen.count();
    }

    /// A copy allocated from `a`.
    pub fn clone(self: *const Template, a: Allocator) Allocator.Error!Template {
        var out = self.*;
        out.mol = try self.mol.clone(a);
        out.atoms = try a.dupe(AtomInfo, self.atoms);
        out.bonds = try a.dupe(BondInfo, self.bonds);
        return out;
    }
};

pub const ChemicalReaction = struct {
    arena: *std.heap.ArenaAllocator,
    reactants: std.ArrayList(Template) = .empty,
    agents: std.ArrayList(Template) = .empty,
    products: std.ArrayList(Template) = .empty,
    origin: Origin,
    /// Name of the reaction (RXN header), if any.
    name: []const u8 = "",

    pub fn init(gpa: Allocator, origin: Origin) Allocator.Error!ChemicalReaction {
        const arena = try gpa.create(std.heap.ArenaAllocator);
        arena.* = .init(gpa);
        return .{ .arena = arena, .origin = origin };
    }

    pub fn deinit(self: *ChemicalReaction) void {
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
        self.* = undefined;
    }

    /// The allocator that owns the templates.
    pub fn allocator(self: *const ChemicalReaction) Allocator {
        return self.arena.allocator();
    }

    pub fn templates(self: *ChemicalReaction, role: Role) *std.ArrayList(Template) {
        return switch (role) {
            .reactant => &self.reactants,
            .agent => &self.agents,
            .product => &self.products,
        };
    }

    pub fn templatesConst(self: *const ChemicalReaction, role: Role) []const Template {
        return switch (role) {
            .reactant => self.reactants.items,
            .agent => self.agents.items,
            .product => self.products.items,
        };
    }

    /// A deep copy owned by `gpa`.
    pub fn clone(self: *const ChemicalReaction, gpa: Allocator) Allocator.Error!ChemicalReaction {
        var out = try ChemicalReaction.init(gpa, self.origin);
        errdefer out.deinit();
        const a = out.allocator();
        out.name = try a.dupe(u8, self.name);
        inline for (.{ Role.reactant, Role.agent, Role.product }) |role| {
            for (self.templatesConst(role)) |*t| try out.templates(role).append(a, try t.clone(a));
        }
        return out;
    }

    /// The reaction SMARTS the reaction runs from: the text it was read
    /// from for SMARTS templates, SMARTS with the matching semantics of
    /// RDKit's plain atoms for the others.
    pub fn engineSmarts(self: *const ChemicalReaction, gpa: Allocator) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        inline for (.{ Role.reactant, Role.agent, Role.product }, 0..) |role, k| {
            if (k > 0) try out.append(gpa, '>');
            for (self.templatesConst(role), 0..) |*t, i| {
                if (i > 0) try out.append(gpa, '.');
                try appendTemplate(gpa, &out, t, if (role == .agent) .smarts else .engine, self.origin, role);
            }
        }
        return out.toOwnedSlice(gpa);
    }

    /// The reaction in a form that can be run.
    pub fn compile(self: *const ChemicalReaction, gpa: Allocator, diag: ?*reaction.Diagnostic) reaction.ParseError!reaction.Reaction {
        const text = try self.engineSmarts(gpa);
        defer gpa.free(text);
        return reaction.Reaction.parse(gpa, text, diag);
    }
};

// ---------------------------------------------------------------------------
// Reading reaction SMARTS and SMILES

fn fail(diag: ?*Diagnostic, pos: usize, message: []const u8) ParseError {
    if (diag) |d| d.* = .{ .pos = pos, .message = message };
    return error.InvalidReaction;
}

const Sections = struct { reactants: []const u8, agents: []const u8, products: []const u8 };

/// RDKit's `parseReaction` up to the split into reactants, agents and
/// products: blanks around `>` and `.` go, and the text ends at the next
/// blank (a name follows). A `>` after `-` is a dative bond.
fn splitSections(a: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Sections {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    var buf: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < trimmed.len) : (i += 1) {
        const c = trimmed[i];
        if (c == ' ' or c == '\t') {
            var j = i;
            while (j < trimmed.len and (trimmed[j] == ' ' or trimmed[j] == '\t')) j += 1;
            const before: u8 = if (buf.items.len > 0) buf.items[buf.items.len - 1] else 0;
            const after: u8 = if (j < trimmed.len) trimmed[j] else 0;
            const before_arrow = before == '>' and !(buf.items.len >= 2 and buf.items[buf.items.len - 2] == '-');
            if (before == '.' or before_arrow or after == '.' or after == '>') {
                i = j - 1;
                continue;
            }
            break;
        }
        try buf.append(a, c);
    }
    const clean = buf.items;
    var arrows: [2]usize = undefined;
    var n: usize = 0;
    for (clean, 0..) |c, k| {
        if (c != '>' or (k > 0 and clean[k - 1] == '-')) continue;
        if (n == 2) return fail(diag, k, "multi-step reactions are not supported");
        arrows[n] = k;
        n += 1;
    }
    if (n < 2) return fail(diag, clean.len, "a reaction requires two '>' characters");
    return .{
        .reactants = clean[0..arrows[0]],
        .agents = clean[arrows[0] + 1 .. arrows[1]],
        .products = clean[arrows[1] + 1 ..],
    };
}

/// RDKit's `splitSmartsIntoComponents`.
fn splitComponents(a: Allocator, text: []const u8) Allocator.Error![]const []const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var start: usize = 0;
    var level: usize = 0;
    var in_block: u2 = 0;
    for (text, 0..) |c, pos| {
        if (c == '(') {
            if (pos == start) in_block = 1;
            level += 1;
        } else if (c == ')') {
            if (level == 1 and in_block != 0) in_block = 2;
            level -|= 1;
        } else if (level == 0 and c == '.') {
            try parts.append(a, componentText(text, start, pos, in_block == 2));
            start = pos + 1;
            in_block = 0;
        }
    }
    if (start < text.len) try parts.append(a, componentText(text, start, text.len, in_block == 2));
    return parts.items;
}

fn componentText(text: []const u8, start: usize, end: usize, grouped: bool) []const u8 {
    if (grouped and end - start >= 2) return text[start + 1 .. end - 1];
    return text[start..end];
}

/// Reads a reaction SMARTS (RDKit: `ReactionFromSmarts`).
pub fn parseSmarts(gpa: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!ChemicalReaction {
    return parseText(gpa, text, .smarts, diag);
}

/// Reads a reaction SMILES: the templates are molecules, not queries
/// (RDKit: `ReactionFromSmarts(text, useSmiles=True)`).
pub fn parseSmiles(gpa: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!ChemicalReaction {
    return parseText(gpa, text, .smiles, diag);
}

fn parseText(gpa: Allocator, text: []const u8, origin: Origin, diag: ?*Diagnostic) ParseError!ChemicalReaction {
    var rxn = try ChemicalReaction.init(gpa, origin);
    errdefer rxn.deinit();
    const a = rxn.allocator();
    const sections = try splitSections(a, text, diag);
    for (try splitComponents(a, sections.reactants)) |part| {
        try rxn.reactants.append(a, try parseTemplate(gpa, a, part, origin, diag));
    }
    for (try splitComponents(a, sections.products)) |part| {
        try rxn.products.append(a, try parseTemplate(gpa, a, part, origin, diag));
    }
    // The agents are read as one molecule and split into fragments.
    if (sections.agents.len > 0) {
        const whole = try parseTemplate(gpa, a, sections.agents, origin, diag);
        try splitFragments(a, &whole, &rxn.agents);
    }
    return rxn;
}

fn parseTemplate(gpa: Allocator, a: Allocator, text: []const u8, origin: Origin, diag: ?*Diagnostic) ParseError!Template {
    if (text.len == 0) return fail(diag, 0, "empty template");
    return switch (origin) {
        .smarts => templateFromSmarts(gpa, a, text, diag),
        .smiles => templateFromSmiles(a, text, diag),
        .mdl => unreachable,
    };
}

/// One template per connected fragment of `t`, atoms in their order.
pub fn splitFragments(a: Allocator, t: *const Template, out: *std.ArrayList(Template)) Allocator.Error!void {
    const n = t.atoms.len;
    const frag = try a.alloc(u32, n);
    @memset(frag, std.math.maxInt(u32));
    var n_frags: u32 = 0;
    var stack: std.ArrayList(AtomIdx) = .empty;
    for (0..n) |start| {
        if (frag[start] != std.math.maxInt(u32)) continue;
        frag[start] = n_frags;
        try stack.append(a, @intCast(start));
        while (stack.pop()) |at| {
            for (t.mol.bondsOf(at)) |bi| {
                const o = t.mol.bonds.items[bi].other(at);
                if (frag[o] == std.math.maxInt(u32)) {
                    frag[o] = n_frags;
                    try stack.append(a, o);
                }
            }
        }
        n_frags += 1;
    }
    if (n_frags <= 1) {
        try out.append(a, t.*);
        return;
    }
    for (0..n_frags) |f| {
        const keep = try a.alloc(bool, n);
        for (keep, frag) |*k, fr| k.* = fr == f;
        var sub = try subTemplate(a, t, keep);
        sub.source = null;
        try out.append(a, sub);
    }
}

/// The template restricted to the atoms in `keep`, in their order.
pub fn subTemplate(a: Allocator, t: *const Template, keep: []const bool) Allocator.Error!Template {
    const n = t.atoms.len;
    const new_index = try a.alloc(u32, n);
    var mol = Mol.init(a);
    var atoms: std.ArrayList(AtomInfo) = .empty;
    var bonds: std.ArrayList(BondInfo) = .empty;
    var coords: std.ArrayList(mol_mod.Coord) = .empty;
    for (0..n) |i| {
        if (!keep[i]) {
            new_index[i] = std.math.maxInt(u32);
            continue;
        }
        new_index[i] = try mol.addAtom(t.mol.atoms.items[i]);
        try atoms.append(a, t.atoms[i]);
        if (t.mol.coords) |c| try coords.append(a, c[i]);
    }
    for (t.mol.bonds.items, 0..) |b, bi| {
        if (!keep[b.begin] or !keep[b.end]) continue;
        const nb = try mol.addBond(new_index[b.begin], new_index[b.end], b.order);
        var copy = b;
        copy.begin = new_index[b.begin];
        copy.end = new_index[b.end];
        if (b.stereo != .none) {
            // A reference atom that is left out (a merged hydrogen) is
            // replaced by another kept neighbour of its end, which inverts
            // the label; with none left the configuration goes.
            const ends = [2]AtomIdx{ b.begin, b.end };
            for (0..2) |k| {
                const s = b.stereo_atoms[k];
                if (keep[s]) {
                    copy.stereo_atoms[k] = new_index[s];
                    continue;
                }
                var other: ?AtomIdx = null;
                for (t.mol.bondsOf(ends[k])) |obi| {
                    const o = t.mol.bonds.items[obi].other(ends[k]);
                    if (o != ends[1 - k] and o != s and keep[o]) {
                        other = o;
                        break;
                    }
                }
                if (other) |o| {
                    copy.stereo_atoms[k] = new_index[o];
                    copy.stereo = if (copy.stereo == .cis) .trans else if (copy.stereo == .trans) .cis else copy.stereo;
                } else {
                    copy.stereo = .none;
                    copy.stereo_atoms = .{ 0, 0 };
                    break;
                }
            }
        }
        mol.bonds.items[nb] = copy;
        try bonds.append(a, t.bonds[bi]);
    }
    atrop.carryMarks(&t.mol, &mol, new_index, &.{});
    nontetrahedral.carryMarks(&t.mol, &mol, new_index, &.{});
    // Chirality tags refer to the order of an atom's bonds; keep it when
    // every bond survives, drop the mark otherwise.
    for (0..n) |i| {
        if (!keep[i]) continue;
        const ni = new_index[i];
        const atom = &mol.atoms.items[ni];
        if (atom.chiral_tag == .none) continue;
        if (mol.degree(ni) != t.mol.degree(@intCast(i))) {
            atom.chiral_tag = .none;
            continue;
        }
        // Bonds are added in index order on both sides, so the relative
        // order of an atom's bonds is unchanged when bondsOf is ordered by
        // bond index; otherwise recompute the parity.
        var old_order: std.ArrayList(u32) = .empty;
        for (t.mol.bondsOf(@intCast(i))) |bi| try old_order.append(a, new_index[t.mol.bonds.items[bi].other(@intCast(i))]);
        var new_order: std.ArrayList(u32) = .empty;
        for (mol.bondsOf(ni)) |bi| try new_order.append(a, mol.bonds.items[bi].other(ni));
        if (permutationOdd(old_order.items, new_order.items)) atom.chiral_tag = atom.chiral_tag.flipped();
    }
    if (t.mol.coords != null) try mol.setCoords(coords.items, t.mol.coords_3d);
    return .{
        .mol = mol,
        .atoms = atoms.items,
        .bonds = bonds.items,
        .source = null,
        .name = t.name,
        .has_coords = t.has_coords,
    };
}

/// Whether `b` is an odd permutation of `a` (same elements, no repeats).
pub fn permutationOdd(a_items: []const u32, b_items: []const u32) bool {
    std.debug.assert(a_items.len == b_items.len);
    var buf: [64]u32 = undefined;
    if (a_items.len > buf.len) return false;
    const pos = buf[0..a_items.len];
    for (b_items, 0..) |x, i| {
        const k = std.mem.indexOfScalar(u32, a_items, x) orelse return false;
        pos[i] = @intCast(k);
    }
    var swaps: usize = 0;
    for (0..pos.len) |i| {
        for (i + 1..pos.len) |j| {
            if (pos[i] > pos[j]) swaps += 1;
        }
    }
    return swaps % 2 == 1;
}

// --- SMILES templates ------------------------------------------------------

fn templateFromSmiles(a: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Template {
    var sdiag: smiles_parser.Diagnostic = .{};
    const mol = smiles_parser.parseRaw(a, text, &sdiag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(diag, sdiag.pos, if (sdiag.message.len > 0) sdiag.message else "invalid SMILES template"),
    };
    var m = mol;
    if (m.numAtoms() == 0) return fail(diag, 0, "empty template");
    stereo.assignBondStereoFromDirections(&m);
    valence.update(&m, false, null) catch {};
    const atoms = try a.alloc(AtomInfo, m.numAtoms());
    @memset(atoms, .{});
    const bonds = try a.alloc(BondInfo, m.numBonds());
    @memset(bonds, .{});
    return .{ .mol = m, .atoms = atoms, .bonds = bonds, .source = try a.dupe(u8, text) };
}

// --- SMARTS templates ------------------------------------------------------

const ScanAtom = struct { text: []const u8, map: u32 };
const ScanBond = struct { a: u32, b: u32, text: []const u8 };
const Scan = struct { atoms: []ScanAtom, bonds: []ScanBond };

fn isOrganicStart(c: u8) bool {
    return switch (c) {
        'B', 'C', 'N', 'O', 'P', 'S', 'F', 'I', 'b', 'c', 'n', 'o', 'p', 's', '*', 'A', 'a' => true,
        else => false,
    };
}

fn isBondChar(c: u8) bool {
    return switch (c) {
        '-', '=', '#', '$', ':', '~', '@', '/', '\\', '!', '&', ',', ';', '<', '>' => true,
        else => false,
    };
}

/// Splits a SMARTS into the text of each atom and bond, in the order the
/// SMARTS parser numbers them.
fn scanSmarts(a: Allocator, text: []const u8) ?Scan {
    return scanSmartsImpl(a, text) catch null;
}

fn scanSmartsImpl(a: Allocator, text: []const u8) !Scan {
    var atoms: std.ArrayList(ScanAtom) = .empty;
    var bonds: std.ArrayList(ScanBond) = .empty;
    var stack: std.ArrayList(?u32) = .empty;
    var prev: ?u32 = null;
    var bond_start: usize = 0;
    var bond_len: usize = 0;
    const RingOpen = struct { atom: u32, text: []const u8 };
    var rings: std.AutoHashMapUnmanaged(u32, RingOpen) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c == '[') {
            var depth: usize = 0;
            var j = i;
            while (j < text.len) : (j += 1) {
                if (text[j] == '[') depth += 1;
                if (text[j] == ']') {
                    depth -= 1;
                    if (depth == 0) break;
                }
            }
            if (j >= text.len) return error.Invalid;
            const content = text[i + 1 .. j];
            try addScanAtom(a, &atoms, &bonds, &prev, splitMap(content), text[bond_start .. bond_start + bond_len]);
            bond_len = 0;
            i = j + 1;
        } else if (isOrganicStart(c)) {
            var len: usize = 1;
            if (i + 1 < text.len and ((c == 'C' and text[i + 1] == 'l') or (c == 'B' and text[i + 1] == 'r'))) len = 2;
            try addScanAtom(a, &atoms, &bonds, &prev, .{ .text = text[i .. i + len], .map = 0 }, text[bond_start .. bond_start + bond_len]);
            bond_len = 0;
            i += len;
        } else if (c == '(') {
            try stack.append(a, prev);
            i += 1;
        } else if (c == ')') {
            prev = stack.pop() orelse return error.Invalid;
            i += 1;
        } else if (c == '.') {
            prev = null;
            bond_len = 0;
            i += 1;
        } else if (std.ascii.isDigit(c) or c == '%') {
            var num: u32 = 0;
            if (c == '%') {
                if (i + 1 < text.len and text[i + 1] == '(') {
                    const close = std.mem.indexOfScalarPos(u8, text, i, ')') orelse return error.Invalid;
                    num = try std.fmt.parseInt(u32, text[i + 2 .. close], 10);
                    i = close + 1;
                } else {
                    if (i + 2 >= text.len) return error.Invalid;
                    num = try std.fmt.parseInt(u32, text[i + 1 .. i + 3], 10);
                    i += 3;
                }
            } else {
                num = c - '0';
                i += 1;
            }
            const here = prev orelse return error.Invalid;
            const btext = text[bond_start .. bond_start + bond_len];
            bond_len = 0;
            if (rings.fetchRemove(num)) |kv| {
                const t = if (btext.len > 0) btext else kv.value.text;
                // Directions read from the closing atom; flip to opening.
                try bonds.append(a, .{ .a = kv.value.atom, .b = here, .text = if (btext.len > 0) try flipDirs(a, t) else t });
            } else {
                try rings.put(a, num, .{ .atom = here, .text = btext });
            }
        } else if (isBondChar(c)) {
            if (bond_len == 0) bond_start = i;
            i += 1;
            if (i < text.len and text[i] == '{') {
                const close = std.mem.indexOfScalarPos(u8, text, i, '}') orelse return error.Invalid;
                i = close + 1;
            }
            bond_len = i - bond_start;
        } else {
            return error.Invalid;
        }
    }
    return .{ .atoms = atoms.items, .bonds = bonds.items };
}

fn addScanAtom(a: Allocator, atoms: *std.ArrayList(ScanAtom), bonds: *std.ArrayList(ScanBond), prev: *?u32, atom: ScanAtom, btext: []const u8) !void {
    const idx: u32 = @intCast(atoms.items.len);
    try atoms.append(a, atom);
    if (prev.*) |p| try bonds.append(a, .{ .a = p, .b = idx, .text = btext });
    prev.* = idx;
}

/// Bracket contents without a trailing `:map`.
fn splitMap(content: []const u8) ScanAtom {
    var depth: usize = 0;
    var colon: ?usize = null;
    for (content, 0..) |c, k| {
        switch (c) {
            '(', '[' => depth += 1,
            ')', ']' => depth -|= 1,
            ':' => if (depth == 0) {
                colon = k;
            },
            else => {},
        }
    }
    if (colon) |k| {
        const digits = content[k + 1 ..];
        if (digits.len > 0) {
            for (digits) |d| {
                if (!std.ascii.isDigit(d)) return .{ .text = content, .map = 0 };
            }
            const map = std.fmt.parseInt(u32, digits, 10) catch return .{ .text = content, .map = 0 };
            return .{ .text = content[0..k], .map = map };
        }
    }
    return .{ .text = content, .map = 0 };
}

/// `/` and `\` swapped: the same bond read the other way.
pub fn flipDirs(a: Allocator, text: []const u8) Allocator.Error![]const u8 {
    if (std.mem.indexOfAny(u8, text, "/\\") == null) return text;
    const out = try a.dupe(u8, text);
    for (out) |*c| {
        if (c.* == '/') {
            c.* = '\\';
        } else if (c.* == '\\') c.* = '/';
    }
    return out;
}

fn templateFromSmarts(gpa: Allocator, a: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Template {
    var sdiag: smarts.Diagnostic = .{};
    var q = smarts.parse(gpa, text, &sdiag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidSmarts => return fail(diag, sdiag.pos, sdiag.message),
    };
    defer q.deinit();
    if (q.numAtoms() == 0) return fail(diag, 0, "empty template");
    const scan = scanSmarts(a, text);
    const pattern = &q.pattern;
    const n = pattern.atoms.len;
    var aligned = scan != null and scan.?.atoms.len == n and scan.?.bonds.len == pattern.bonds.len;
    if (aligned) {
        for (scan.?.atoms, pattern.atoms) |sa, qa| {
            if (sa.map != qa.atom_map) aligned = false;
        }
    }

    var mol = Mol.init(a);
    const atoms = try a.alloc(AtomInfo, n);
    for (pattern.atoms, 0..) |qa, i| {
        const atom_text: []const u8 = if (aligned) scan.?.atoms[i].text else try exprSmarts(a, &q, qa.expr);
        const props = evalAtomText(atom_text);
        _ = try mol.addAtom(.{
            .atomic_num = props.atomic_num,
            .is_aromatic = props.aromatic,
            .formal_charge = props.charge,
            .isotope = props.isotope,
            .explicit_hs = props.hs,
            .no_implicit = props.no_implicit,
            .atom_map = qa.atom_map,
        });
        atoms[i] = try classifyAtom(a, &q, qa.expr, props.atomic_num);
        atoms[i].query = try a.dupe(u8, atom_text);
    }
    const bonds = try a.alloc(BondInfo, pattern.bonds.len);
    for (pattern.bonds, 0..) |qb, bi| {
        var order = leadingOrder(q.bond_exprs, qb.expr) orelse .zero;
        // RDKit's SMARTS parser makes an unwritten bond between two
        // aromatic atoms an aromatic bond (its query stays single or
        // aromatic).
        if (q.bond_exprs[qb.expr] == .single_or_aromatic and qb.dir == .none and
            mol.atoms.items[qb.begin].is_aromatic and mol.atoms.items[qb.end].is_aromatic) order = .aromatic;
        const nb = try mol.addBond(qb.begin, qb.end, order);
        const bond = &mol.bonds.items[nb];
        bond.is_aromatic = order == .aromatic;
        bond.dir = qb.dir;
        bonds[bi] = classifyBond(&q, qb.expr);
        var btext: []const u8 = "";
        if (aligned) {
            for (scan.?.bonds) |sb| {
                if (sb.a == qb.begin and sb.b == qb.end) {
                    btext = sb.text;
                    break;
                }
                if (sb.a == qb.end and sb.b == qb.begin) {
                    btext = try flipDirs(a, sb.text);
                    break;
                }
            }
        } else {
            btext = try bondExprSmarts(a, &q, qb.expr, qb.dir);
        }
        bonds[bi].query = btext;
    }
    // Chirality: relative to the pattern's bond order, then the written
    // hydrogen; the molecule lists the same bonds in index order.
    for (pattern.atoms, 0..) |qa, i| {
        if (qa.chiral_tag == .none) continue;
        var tag = qa.chiral_tag;
        const pat = pattern.bondsOf(@intCast(i));
        const own = mol.bondsOf(@intCast(i));
        var p_list: [32]u32 = undefined;
        var m_list: [32]u32 = undefined;
        if (pat.len <= 32 and pat.len == own.len) {
            for (pat, 0..) |bi, k| p_list[k] = bi;
            for (own, 0..) |bi, k| m_list[k] = bi;
            if (permutationOdd(p_list[0..pat.len], m_list[0..own.len])) tag = tag.flipped();
        }
        mol.atoms.items[i].chiral_tag = tag;
    }
    stereo.assignBondStereoFromDirections(&mol);
    computeTemplateValence(&mol);
    return .{ .mol = mol, .atoms = atoms, .bonds = bonds, .source = try a.dupe(u8, text) };
}

/// Explicit valence as RDKit computes it on a template without
/// sanitizing: bond orders (aromatic 1.5, unspecified 0) plus the written
/// hydrogen count, rounded down; no implicit hydrogens on query atoms.
pub fn computeTemplateValence(mol: *Mol) void {
    for (mol.atoms.items, 0..) |*atom, i| {
        var twice: u32 = 0;
        for (mol.bondsOf(@intCast(i))) |bi| twice += mol.bonds.items[bi].valenceTwiceFor(@intCast(i));
        const v: i32 = @intCast(twice / 2 + atom.explicit_hs);
        atom.explicit_valence = @intCast(@min(v, 127));
        atom.implicit_hs = 0;
    }
}

// --- RDKit's query-atom properties ------------------------------------------

/// The atom properties RDKit's SMARTS parser leaves on a query atom
/// (`smarts.yy`): the element and aromaticity of the leading primitive, an
/// isotope written with it, and hydrogen count and charge written as
/// primitives at the top level. An OR or a `;` clears them.
pub const AtomProps = struct {
    atomic_num: u8 = 0,
    aromatic: bool = false,
    isotope: u16 = 0,
    charge: i8 = 0,
    hs: u8 = 0,
    no_implicit: bool = false,
    h_flag: bool = false,
    charge_flag: bool = false,
};

const PropParser = struct {
    text: []const u8,
    pos: usize = 0,

    fn peek(self: *PropParser) u8 {
        return if (self.pos < self.text.len) self.text[self.pos] else 0;
    }

    fn semi(self: *PropParser) AtomProps {
        var e = self.orExpr();
        while (self.peek() == ';') {
            self.pos += 1;
            _ = self.orExpr();
            clearChem(&e);
        }
        return e;
    }

    fn orExpr(self: *PropParser) AtomProps {
        var e = self.andExpr();
        while (self.peek() == ',') {
            self.pos += 1;
            _ = self.andExpr();
            clearChem(&e);
            e.atomic_num = 0;
        }
        return e;
    }

    fn andExpr(self: *PropParser) AtomProps {
        var e = self.point();
        while (true) {
            const c = self.peek();
            if (c == '&') {
                self.pos += 1;
            } else if (c == 0 or c == ',' or c == ';') break;
            const p = self.point();
            mergePoint(&e, p);
        }
        return e;
    }

    fn point(self: *PropParser) AtomProps {
        const c = self.peek();
        if (c == '!') {
            self.pos += 1;
            var p = self.point();
            p.atomic_num = 0;
            p.isotope = 0;
            p.charge = 0;
            p.hs = 0;
            return p;
        }
        if (c == '$') {
            // Recursive SMARTS: skip the balanced parentheses.
            self.pos += 1;
            var depth: usize = 0;
            while (self.pos < self.text.len) : (self.pos += 1) {
                if (self.text[self.pos] == '(') depth += 1;
                if (self.text[self.pos] == ')') {
                    depth -= 1;
                    if (depth == 0) {
                        self.pos += 1;
                        break;
                    }
                }
            }
            if (self.peek() == '_') {
                self.pos += 1;
                self.skipDigits();
            }
            return .{};
        }
        return self.primitive();
    }

    fn skipDigits(self: *PropParser) void {
        while (std.ascii.isDigit(self.peek())) self.pos += 1;
    }

    fn number(self: *PropParser) ?u32 {
        const start = self.pos;
        self.skipDigits();
        if (self.pos == start) return null;
        return std.fmt.parseInt(u32, self.text[start..self.pos], 10) catch null;
    }

    fn skipRange(self: *PropParser) void {
        if (self.peek() == '{') {
            while (self.pos < self.text.len and self.text[self.pos] != '}') self.pos += 1;
            if (self.pos < self.text.len) self.pos += 1;
        }
    }

    fn primitive(self: *PropParser) AtomProps {
        var p: AtomProps = .{};
        const iso = self.number();
        const c = self.peek();
        if (iso) |v| p.isotope = @intCast(@min(v, std.math.maxInt(u16)));
        if (c == '#') {
            self.pos += 1;
            p.atomic_num = @intCast(@min(self.number() orelse 0, 255));
            return p;
        }
        if (c == '*') {
            self.pos += 1;
            return p;
        }
        if (std.ascii.isUpper(c)) {
            // Two-letter element symbols win over a letter and a primitive.
            if (self.pos + 1 < self.text.len and std.ascii.isLower(self.text[self.pos + 1])) {
                if (element.fromSymbol(self.text[self.pos .. self.pos + 2])) |z| {
                    self.pos += 2;
                    p.atomic_num = z;
                    return p;
                }
            }
            switch (c) {
                'H' => {
                    self.pos += 1;
                    const n = self.number() orelse 1;
                    if (iso != null) {
                        // `[2H]`-like forms handled by `hydrogenAtom`.
                    }
                    p.hs = @intCast(@min(n, 255));
                    p.no_implicit = true;
                    p.h_flag = true;
                    return p;
                },
                'D', 'X', 'R', 'A' => {
                    self.pos += 1;
                    self.skipDigits();
                    self.skipRange();
                    if (c == 'A') return p;
                    return .{ .isotope = p.isotope };
                },
                else => {},
            }
            if (element.fromSymbol(self.text[self.pos .. self.pos + 1])) |z| {
                self.pos += 1;
                p.atomic_num = z;
                return p;
            }
            self.pos += 1;
            return p;
        }
        if (std.ascii.isLower(c)) {
            const two = if (self.pos + 1 < self.text.len) self.text[self.pos .. self.pos + 2] else "";
            if (std.mem.eql(u8, two, "se") or std.mem.eql(u8, two, "as") or std.mem.eql(u8, two, "te")) {
                var buf: [2]u8 = .{ std.ascii.toUpper(two[0]), two[1] };
                p.atomic_num = element.fromSymbol(&buf) orelse 0;
                p.aromatic = true;
                self.pos += 2;
                return p;
            }
            switch (c) {
                'a' => {
                    // Any aromatic atom: RDKit flags the query atom aromatic.
                    self.pos += 1;
                    p.aromatic = true;
                    return p;
                },
                'c', 'n', 'o', 's', 'p', 'b' => {
                    var buf: [1]u8 = .{std.ascii.toUpper(c)};
                    p.atomic_num = element.fromSymbol(&buf) orelse 0;
                    p.aromatic = true;
                    self.pos += 1;
                    return p;
                },
                else => {
                    self.pos += 1;
                    self.skipDigits();
                    self.skipRange();
                    return .{};
                },
            }
        }
        if (c == '+' or c == '-') {
            const sign: i32 = if (c == '+') 1 else -1;
            self.pos += 1;
            var mag: i32 = 1;
            if (self.number()) |v| {
                mag = @intCast(@min(v, 100));
            } else {
                while (self.peek() == c) {
                    self.pos += 1;
                    mag += 1;
                }
            }
            // `+{1-}`: a range, which sets no charge.
            if (self.peek() == '{') {
                self.skipRange();
                return .{};
            }
            p.charge = @intCast(sign * mag);
            p.charge_flag = true;
            return p;
        }
        if (c == '@') {
            self.pos += 1;
            if (self.peek() == '@') self.pos += 1;
            // `@TH1`, `@SP2` and the like; a plain `H` after `@` is a
            // hydrogen count.
            const classes = [_][]const u8{ "TH", "AL", "SP", "TB", "OH" };
            for (classes) |cls| {
                if (std.mem.startsWith(u8, self.text[self.pos..], cls)) {
                    self.pos += 2;
                    self.skipDigits();
                    break;
                }
            }
            return .{};
        }
        if (c == '^') {
            self.pos += 1;
            self.skipDigits();
            return .{};
        }
        if (iso != null) return .{};
        // Unknown character: skip it.
        if (c != 0) self.pos += 1;
        return .{};
    }
};

fn clearChem(p: *AtomProps) void {
    p.isotope = 0;
    p.charge = 0;
    p.hs = 0;
}

/// RDKit's `atom_expr_and_point_query`.
fn mergePoint(e: *AtomProps, p: AtomProps) void {
    if (p.h_flag) {
        if (!e.h_flag) {
            e.hs = p.hs;
            e.no_implicit = true;
            e.h_flag = true;
        } else if (e.hs != p.hs) {
            e.hs = 0;
            e.no_implicit = true;
        }
    }
    if (p.charge_flag) {
        if (!e.charge_flag) {
            e.charge = p.charge;
            e.charge_flag = true;
        } else if (e.charge != p.charge) {
            e.charge = 0;
        }
    }
}

/// `[H]`, `[2H]`, `[H+]` and the like are hydrogen atoms, not hydrogen
/// counts.
fn hydrogenAtom(text: []const u8) ?AtomProps {
    var i: usize = 0;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    const iso: u16 = if (i > 0) std.fmt.parseInt(u16, text[0..i], 10) catch 0 else 0;
    if (i >= text.len or text[i] != 'H') return null;
    i += 1;
    var charge: i8 = 0;
    var charge_flag = false;
    if (i < text.len) {
        const c = text[i];
        if (c != '+' and c != '-') return null;
        var pp: PropParser = .{ .text = text, .pos = i };
        const p = pp.primitive();
        if (pp.pos != text.len) return null;
        charge = p.charge;
        charge_flag = true;
    }
    return .{ .atomic_num = 1, .isotope = iso, .charge = charge, .charge_flag = charge_flag };
}

pub fn evalAtomText(text: []const u8) AtomProps {
    if (hydrogenAtom(text)) |h| return h;
    var p: PropParser = .{ .text = text };
    return p.semi();
}

// --- RDKit's query classification -------------------------------------------

const Desc = enum { atomic_num, atom_type, null_query, isotope, charge, and_, or_, other };

const Node = struct { desc: Desc, negated: bool, expr: ExprIdx, children: [2]ExprIdx = .{ 0, 0 } };

/// The RDKit query node an expression stands for, with negation folded
/// into a flag. `13C` is one primitive in zchem (isotope, element) and an
/// AND of the element and the isotope in RDKit.
fn node(q: *const Query, e: ExprIdx) Node {
    var negated = false;
    var i = e;
    while (q.atom_exprs[i] == .not) {
        negated = !negated;
        i = q.atom_exprs[i].not;
    }
    return switch (q.atom_exprs[i]) {
        .any => .{ .desc = .null_query, .negated = negated, .expr = i },
        .element => .{ .desc = .atomic_num, .negated = negated, .expr = i },
        .aliphatic_element, .aromatic_element => .{ .desc = .atom_type, .negated = negated, .expr = i },
        .range => |r| .{
            .desc = if (r.min == r.max and r.prop == .isotope) .isotope else if (r.min == r.max and r.prop == .charge) .charge else .other,
            .negated = negated,
            .expr = i,
        },
        .both => |c| blk: {
            if (isExactIsotope(q, c[0]) and !isExactIsotope(q, c[1])) {
                break :blk .{ .desc = .and_, .negated = negated, .expr = i, .children = .{ c[1], c[0] } };
            }
            break :blk .{ .desc = .and_, .negated = negated, .expr = i, .children = c };
        },
        .either => |c| .{ .desc = .or_, .negated = negated, .expr = i, .children = c },
        else => .{ .desc = .other, .negated = negated, .expr = i },
    };
}

fn isExactIsotope(q: *const Query, e: ExprIdx) bool {
    return switch (q.atom_exprs[e]) {
        .range => |r| r.prop == .isotope and r.min == r.max,
        else => false,
    };
}

fn complexHelper(q: *const Query, e: ExprIdx, has_at_num: *bool) bool {
    const n = node(q, e);
    if (n.negated) return true;
    switch (n.desc) {
        .atomic_num, .atom_type => {
            has_at_num.* = true;
            return false;
        },
        .or_ => return true,
        .and_ => {
            for (n.children) |c| {
                if (complexHelper(q, c, has_at_num)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// RDKit's `isComplexQuery`.
fn isComplex(q: *const Query, e: ExprIdx) bool {
    const n = node(q, e);
    if (n.negated) return true;
    switch (n.desc) {
        .null_query, .atomic_num, .atom_type => return false,
        .or_ => return true,
        .and_ => {
            var has = false;
            if (complexHelper(q, e, &has)) return true;
            return !has;
        },
        else => return true,
    }
}

fn listHelper(q: *const Query, e: ExprIdx, ignore_negation: bool) bool {
    const n = node(q, e);
    if (!ignore_negation and n.negated) return false;
    switch (n.desc) {
        .atomic_num, .atom_type => return true,
        .or_ => {
            for (n.children) |c| {
                if (!listHelper(q, c, ignore_negation)) return false;
            }
            return true;
        },
        else => return false,
    }
}

/// RDKit's `isAtomListQuery`.
fn isList(q: *const Query, e: ExprIdx) bool {
    const n = node(q, e);
    if (n.desc == .or_ and !n.negated) {
        for (n.children) |c| {
            if (!listHelper(q, c, false)) return false;
        }
        return true;
    }
    return n.negated and listHelper(q, e, true);
}

fn listValues(a: Allocator, q: *const Query, e: ExprIdx, out: *std.ArrayList(u8)) Allocator.Error!void {
    const n = node(q, e);
    switch (n.desc) {
        .or_ => for (n.children) |c| try listValues(a, q, c, out),
        .atomic_num => try out.append(a, q.atom_exprs[n.expr].element),
        .atom_type => try out.append(a, switch (q.atom_exprs[n.expr]) {
            .aliphatic_element, .aromatic_element => |z| z,
            else => 0,
        }),
        else => {},
    }
}

fn classifyAtom(a: Allocator, q: *const Query, e: ExprIdx, atomic_num: u8) Allocator.Error!AtomInfo {
    const n = node(q, e);
    var info: AtomInfo = .{};
    info.kind = switch (n.desc) {
        .atomic_num => .atomic_num,
        .atom_type => .atom_type,
        .null_query => .null_query,
        else => .other,
    };
    if (n.negated and info.kind != .other) {
        // A negated simple query keeps its description in RDKit.
    }
    info.complex = isComplex(q, e);
    info.is_list = isList(q, e);
    if (info.is_list) {
        var vals: std.ArrayList(u8) = .empty;
        try listValues(a, q, e, &vals);
        info.list = vals.items;
        info.list_negated = n.negated;
    }
    // MolFileWriter's hasComplexQuery.
    info.mdl_complex = blk: {
        if (n.desc == .atomic_num and q.atom_exprs[n.expr].element == atomic_num) break :blk false;
        if (n.desc == .and_ and node(q, n.children[0]).desc == .atomic_num) break :blk false;
        break :blk true;
    };
    // createSMARTSQSubstanceGroups.
    info.smartsq = blk: {
        if (info.is_list) break :blk false;
        switch (n.desc) {
            .null_query, .atom_type, .atomic_num => break :blk false,
            else => {},
        }
        if (n.desc == .and_ and !n.negated) {
            const c0 = node(q, n.children[0]);
            const c1 = node(q, n.children[1]);
            if (c0.desc == .atomic_num and !c0.negated and !c1.negated and (c1.desc == .isotope or c1.desc == .charge)) break :blk false;
        }
        break :blk true;
    };
    info.pattern_query = n.desc == .null_query and !n.negated or info.complex;
    // The Molfile symbol of an atom without an element.
    if (atomic_num == 0 and n.negated and n.desc == .atomic_num and q.atom_exprs[n.expr].element == 1) info.mdl_symbol = "A";
    return info;
}

fn leadingOrder(exprs: []const BondExpr, root: ExprIdx) ?BondOrder {
    var i = root;
    while (true) {
        switch (exprs[i]) {
            .order => |o| return o,
            .single_or_aromatic => return .single,
            .any, .in_ring, .ring_count => return null,
            .not => |c| i = c,
            .both, .either => |c| i = c[0],
        }
    }
}

const BondNode = struct { expr: ExprIdx, negated: bool };

fn bondNode(q: *const Query, e: ExprIdx) BondNode {
    var negated = false;
    var i = e;
    while (q.bond_exprs[i] == .not) {
        negated = !negated;
        i = q.bond_exprs[i].not;
    }
    return .{ .expr = i, .negated = negated };
}

fn classifyBond(q: *const Query, e: ExprIdx) BondInfo {
    const n = bondNode(q, e);
    var info: BondInfo = .{ .negated = n.negated, .complex_type = complexBondType(q, e, false) };
    info.kind = switch (q.bond_exprs[n.expr]) {
        .order => .order,
        .single_or_aromatic => .single_or_aromatic,
        .any => .any,
        .either => .bond_or,
        else => .other,
    };
    if (q.bond_exprs[n.expr] == .either) {
        const c = q.bond_exprs[n.expr].either;
        const c0 = bondNode(q, c[0]);
        const c1 = bondNode(q, c[1]);
        if (!c0.negated and !c1.negated and q.bond_exprs[c0.expr] == .order and q.bond_exprs[c1.expr] == .order) {
            info.or_orders = .{ q.bond_exprs[c0.expr].order, q.bond_exprs[c1.expr].order };
        }
    }
    // MolFileWriter's getQueryBondTopology and getQueryBondSymbol.
    var core = n;
    if (!n.negated and q.bond_exprs[n.expr] == .both) {
        const c = q.bond_exprs[n.expr].both;
        const r0 = isRingQuery(q, c[0]);
        const r1 = isRingQuery(q, c[1]);
        if (r0 != r1) {
            const ring = if (r0) c[0] else c[1];
            info.topology = if (bondNode(q, ring).negated) 2 else 1;
            core = bondNode(q, if (r0) c[1] else c[0]);
        }
    } else if (isRingQuery(q, e)) {
        info.topology = if (n.negated) 2 else 1;
    }
    if (info.topology == 0 and !n.negated and q.bond_exprs[n.expr] == .order) {
        info.mdl_type = 0;
    } else if (info.topology != 0 and core.expr == n.expr) {
        info.mdl_type = 0;
    } else {
        info.mdl_type = 8;
        if (!core.negated) switch (q.bond_exprs[core.expr]) {
            .either => |c| {
                const c0 = bondNode(q, c[0]);
                const c1 = bondNode(q, c[1]);
                if (!c0.negated and !c1.negated and q.bond_exprs[c0.expr] == .order and q.bond_exprs[c1.expr] == .order) {
                    var t1 = rdBondType(q.bond_exprs[c0.expr].order);
                    var t2 = rdBondType(q.bond_exprs[c1.expr].order);
                    if (t1 > t2) std.mem.swap(u32, &t1, &t2);
                    if (t1 == 1 and t2 == 2) info.mdl_type = 5;
                    if (t1 == 1 and t2 == 12) info.mdl_type = 6;
                    if (t1 == 2 and t2 == 12) info.mdl_type = 7;
                }
            },
            .single_or_aromatic => info.mdl_type = 6,
            .order => info.mdl_type = 0,
            else => {},
        };
    }
    return info;
}

/// RDKit's `hasComplexBondTypeQueryHelper`.
fn complexBondType(q: *const Query, e: ExprIdx, seen_order: bool) bool {
    const n = bondNode(q, e);
    const expr = q.bond_exprs[n.expr];
    const is_order = expr == .order;
    if (is_order or expr == .single_or_aromatic) {
        if (seen_order or !is_order or n.negated) return true;
    }
    var seen = seen_order;
    switch (expr) {
        .both, .either => |c| for (c) |child| {
            if (complexBondType(q, child, seen or is_order)) return true;
            if (q.bond_exprs[bondNode(q, child).expr] == .order) seen = true;
        },
        else => {},
    }
    return false;
}

fn isRingQuery(q: *const Query, e: ExprIdx) bool {
    return q.bond_exprs[bondNode(q, e).expr] == .in_ring;
}

/// RDKit's `Bond::BondType` numbering.
pub fn rdBondType(order: BondOrder) u32 {
    return switch (order) {
        .zero => 0,
        .single => 1,
        .double => 2,
        .triple => 3,
        .quadruple => 4,
        .aromatic => 12,
        .dative => 17,
    };
}

// --- SMARTS from expression trees (fallback) ---------------------------------

/// SMARTS for an atom expression, used when the text of an atom cannot be
/// recovered from the input.
fn exprSmarts(a: Allocator, q: *const Query, e: ExprIdx) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try writeAtomExpr(a, &out, q, e, 0);
    return out.items;
}

fn writeAtomExpr(a: Allocator, out: *std.ArrayList(u8), q: *const Query, e: ExprIdx, level: u8) Allocator.Error!void {
    switch (q.atom_exprs[e]) {
        .any => try out.append(a, '*'),
        .element => |z| try out.print(a, "#{d}", .{z}),
        .aliphatic_element => |z| try out.appendSlice(a, element.symbol(z)),
        .aromatic_element => |z| {
            const s = element.symbol(z);
            try out.append(a, std.ascii.toLower(s[0]));
            try out.appendSlice(a, s[1..]);
        },
        .aromatic => try out.append(a, 'a'),
        .aliphatic => try out.append(a, 'A'),
        .range => |r| {
            const letter: []const u8 = switch (r.prop) {
                .degree => "D",
                .heavy_degree => "d",
                .total_degree => "X",
                .valence => "v",
                .h_count => "H",
                .implicit_h => "h",
                .ring_count => "R",
                .min_ring_size => "r",
                .ring_bond_count => "x",
                .hetero_neighbors => "z",
                .aliphatic_hetero_neighbors => "Z",
                .charge => "",
                .negative_charge => "",
                .isotope => "",
                .radical_electrons => "",
                .hybridization => "^",
                // Not produced by reaction templates.
                .unsaturated => "",
            };
            if (r.prop == .charge and r.min == r.max) {
                try out.print(a, "{s}{d}", .{ if (r.min >= 0) "+" else "-", @abs(r.min) });
            } else if (r.prop == .isotope and r.min == r.max) {
                try out.print(a, "{d}*", .{r.min});
            } else if (r.min == r.max) {
                try out.print(a, "{s}{d}", .{ letter, r.min });
            } else if (r.max == AtomExpr.Range.unbounded) {
                try out.print(a, "{s}{{{d}-}}", .{ letter, r.min });
            } else {
                try out.print(a, "{s}{{{d}-{d}}}", .{ letter, r.min, r.max });
            }
        },
        .ring_size => |iv| try out.print(a, "r{d}", .{iv.min}),
        .dummy_isotope => |iso| try out.print(a, "{d}*", .{iso}),
        .recursive => |r| {
            try out.appendSlice(a, "$(");
            _ = r;
            try out.append(a, '*');
            try out.append(a, ')');
        },
        .not => |c| {
            try out.append(a, '!');
            try writeAtomExpr(a, out, q, c, 3);
        },
        .both => |c| {
            try writeAtomExpr(a, out, q, c[0], 2);
            try out.append(a, if (level >= 2) '&' else ';');
            try writeAtomExpr(a, out, q, c[1], 2);
        },
        .either => |c| {
            if (level >= 2) {
                // Cannot be expressed without parentheses; fall back.
                try writeAtomExpr(a, out, q, c[0], 1);
                try out.append(a, ',');
                try writeAtomExpr(a, out, q, c[1], 1);
            } else {
                try writeAtomExpr(a, out, q, c[0], 1);
                try out.append(a, ',');
                try writeAtomExpr(a, out, q, c[1], 1);
            }
        },
    }
}

fn bondExprSmarts(a: Allocator, q: *const Query, e: ExprIdx, dir: BondDir) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try writeBondExpr(a, &out, q, e, dir);
    return out.items;
}

fn writeBondExpr(a: Allocator, out: *std.ArrayList(u8), q: *const Query, e: ExprIdx, dir: BondDir) Allocator.Error!void {
    switch (q.bond_exprs[e]) {
        .any => try out.append(a, '~'),
        .order => |o| try out.appendSlice(a, orderSymbol(o)),
        .single_or_aromatic => switch (dir) {
            .up => try out.append(a, '/'),
            .down => try out.append(a, '\\'),
            .none => {},
        },
        .in_ring => try out.append(a, '@'),
        .ring_count => try out.append(a, '@'),
        .not => |c| {
            try out.append(a, '!');
            try writeBondExpr(a, out, q, c, .none);
        },
        .both => |c| {
            try writeBondExpr(a, out, q, c[0], .none);
            try out.append(a, ';');
            try writeBondExpr(a, out, q, c[1], .none);
        },
        .either => |c| {
            try writeBondExpr(a, out, q, c[0], .none);
            try out.append(a, ',');
            try writeBondExpr(a, out, q, c[1], .none);
        },
    }
}

fn orderSymbol(o: BondOrder) []const u8 {
    return switch (o) {
        .zero => "~",
        .single => "-",
        .double => "=",
        .triple => "#",
        .quadruple => "$",
        .aromatic => ":",
        .dative => "->",
    };
}

// ---------------------------------------------------------------------------
// Writing

pub const WriteMode = enum {
    /// RDKit's `MolToSmarts` conventions: plain atoms as `[#6]`, plain
    /// bonds always written.
    smarts,
    /// SMARTS that zchem's reaction engine reads with the meaning RDKit
    /// gives the template.
    engine,
};

const Writer = struct {
    a: Allocator,
    out: *std.ArrayList(u8),
    t: *const Template,
    mode: WriteMode,
    origin: Origin,
    role: Role,
    visited: []bool,
    parent: []u32,
    parent_bond: []u32,
    children: []std.ArrayList(u32),
    /// Ring-closure bonds at each atom, in the order they are written.
    ring_bonds: []std.ArrayList(u32),
    digit_of: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    /// Ring-closure numbers in use; index 0 is never used. Grows past 99
    /// for atoms with that many open closures (written `%(n)`).
    used_digits: std.ArrayList(bool) = .empty,

    const none: u32 = std.math.maxInt(u32);

    fn dfs(self: *Writer, start: u32) Allocator.Error!void {
        // Iterative DFS keeping the order of `bondsOf`.
        const Frame = struct { atom: u32, next: usize };
        var stack: std.ArrayList(Frame) = .empty;
        self.visited[start] = true;
        try stack.append(self.a, .{ .atom = start, .next = 0 });
        var classified: std.AutoHashMapUnmanaged(u32, void) = .empty;
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const u = top.atom;
            const bl = self.t.mol.bondsOf(u);
            if (top.next >= bl.len) {
                _ = stack.pop();
                continue;
            }
            const bi = bl[top.next];
            top.next += 1;
            if (bi == self.parent_bond[u]) continue;
            if (classified.contains(bi)) continue;
            const v = self.t.mol.bonds.items[bi].other(u);
            try classified.put(self.a, bi, {});
            if (!self.visited[v]) {
                self.visited[v] = true;
                self.parent[v] = u;
                self.parent_bond[v] = bi;
                try self.children[u].append(self.a, v);
                try stack.append(self.a, .{ .atom = v, .next = 0 });
            } else {
                // A ring closure: opened at the ancestor v, closed at u.
                try self.ring_bonds[v].append(self.a, bi);
                try self.ring_bonds[u].append(self.a, bi);
            }
        }
    }

    fn emit(self: *Writer, u: u32) Allocator.Error!void {
        // Neighbour order as written, for the chirality mark.
        var written: std.ArrayList(u32) = .empty;
        if (self.parent[u] != none) try written.append(self.a, self.parent[u]);
        const writes_h = self.writesChiralH(u);
        if (writes_h) try written.append(self.a, h_marker);
        for (self.ring_bonds[u].items) |bi| try written.append(self.a, self.t.mol.bonds.items[bi].other(u));
        for (self.children[u].items) |c| try written.append(self.a, c);
        var tag = self.t.mol.atoms.items[u].chiral_tag;
        if (tag != .none) {
            var ref: std.ArrayList(u32) = .empty;
            for (self.t.mol.bondsOf(u)) |bi| try ref.append(self.a, self.t.mol.bonds.items[bi].other(u));
            if (writes_h) try ref.append(self.a, h_marker);
            if (ref.items.len == written.items.len and permutationOdd(ref.items, written.items)) tag = tag.flipped();
        }
        try self.atomText(u, tag);
        for (self.ring_bonds[u].items) |bi| {
            const v = self.t.mol.bonds.items[bi].other(u);
            if (self.digit_of.get(bi)) |d| {
                // Closing: the bond is written here, read from u.
                try self.bondText(bi, u);
                try writeDigit(self.a, self.out, d);
                self.used_digits.items[d] = false;
                _ = self.digit_of.remove(bi);
            } else {
                _ = v;
                var d: u32 = 1;
                while (d < self.used_digits.items.len and self.used_digits.items[d]) d += 1;
                while (self.used_digits.items.len <= d) try self.used_digits.append(self.a, false);
                self.used_digits.items[d] = true;
                try self.digit_of.put(self.a, bi, d);
                try writeDigit(self.a, self.out, d);
            }
        }
        const kids = self.children[u].items;
        for (kids, 0..) |c, k| {
            const last = k + 1 == kids.len;
            if (!last) try self.out.append(self.a, '(');
            try self.bondText(self.parent_bond[c], u);
            try self.emit(c);
            if (!last) try self.out.append(self.a, ')');
        }
    }

    const h_marker: u32 = std.math.maxInt(u32) - 1;

    /// Whether the hydrogen of a chiral atom is written in its bracket, and
    /// so takes the position after the preceding atom.
    fn writesChiralH(self: *Writer, u: u32) bool {
        const atom = self.t.mol.atoms.items[u];
        if (atom.chiral_tag == .none) return false;
        const info = self.t.atoms[u];
        if (info.query) |text| return queryWritesH(text);
        if (self.mode == .engine and (self.role != .product or self.origin != .smiles or atom.atom_map == 0)) {
            // Engine text of a plain atom: the hydrogen is written only for
            // created product atoms.
            return self.role == .product and atom.atom_map == 0 and atom.explicit_hs == 1;
        }
        return self.chiralHs(atom) == 1;
    }

    /// The hydrogens a plain chiral atom's bracket counts: RDKit writes it
    /// as SMILES, with every hydrogen; the plain atoms of RXN and MRV
    /// agents have theirs implied.
    fn chiralHs(self: *Writer, atom: Atom) u8 {
        return if (self.origin == .mdl and self.role == .agent) atom.totalHs() else atom.explicit_hs;
    }

    fn atomText(self: *Writer, u: u32, tag: ChiralTag) Allocator.Error!void {
        const a = self.a;
        const atom = self.t.mol.atoms.items[u];
        const info = self.t.atoms[u];
        if (info.query) |text| {
            const adjusted = try setChirality(a, text, tag);
            if (atom.atom_map == 0 and isBareSymbol(adjusted)) {
                try self.out.appendSlice(a, adjusted);
                return;
            }
            try self.out.append(a, '[');
            try self.out.appendSlice(a, adjusted);
            if (atom.atom_map != 0) try self.out.print(a, ":{d}", .{atom.atom_map});
            try self.out.append(a, ']');
            return;
        }
        const chir: []const u8 = switch (tag) {
            .none => "",
            .cw => "@@",
            .ccw => "@",
        };
        switch (self.mode) {
            .smarts => {
                try self.out.append(a, '[');
                if (atom.isotope != 0) try self.out.print(a, "{d}", .{atom.isotope});
                try writeElementHash(a, self.out, atom.atomic_num);
                try self.out.appendSlice(a, chir);
                if (chir.len > 0 and self.chiralHs(atom) == 1) try self.out.append(a, 'H');
                try writeCharge(a, self.out, atom.formal_charge);
            },
            .engine => {
                try self.out.append(a, '[');
                const product = self.role == .product;
                const created = product and atom.atom_map == 0;
                if (!product) {
                    // RDKit's `QueryAtom(Atom)`: element, isotope, charge.
                    if (atom.isotope != 0) try self.out.print(a, "{d}", .{atom.isotope});
                    if (atom.atomic_num == 0) try self.out.append(a, '*') else try self.out.print(a, "#{d}", .{atom.atomic_num});
                    try self.out.appendSlice(a, chir);
                    try writeCharge(a, self.out, atom.formal_charge);
                } else if (self.origin == .smiles and !created) {
                    try writeElementAromatic(a, self.out, atom);
                    try self.out.appendSlice(a, chir);
                } else {
                    // Created atoms, and RXN products: everything set.
                    if (self.origin == .mdl and !created) {
                        try self.out.print(a, "{d}", .{atom.isotope});
                    } else if (atom.isotope != 0) {
                        try self.out.print(a, "{d}", .{atom.isotope});
                    }
                    try writeElementAromatic(a, self.out, atom);
                    try self.out.appendSlice(a, chir);
                    if (created and (atom.no_implicit or atom.explicit_hs > 0)) try self.out.print(a, "H{d}", .{atom.explicit_hs});
                    if (self.origin == .mdl or atom.formal_charge != 0) {
                        try self.out.print(a, "{s}{d}", .{ if (atom.formal_charge >= 0) "+" else "-", @abs(atom.formal_charge) });
                    }
                }
            },
        }
        if (atom.atom_map != 0) try self.out.print(a, ":{d}", .{atom.atom_map});
        try self.out.append(a, ']');
    }

    /// The bond `bi` written after atom `from`.
    fn bondText(self: *Writer, bi: u32, from: u32) Allocator.Error!void {
        const a = self.a;
        const bond = self.t.mol.bonds.items[bi];
        const info = self.t.bonds[bi];
        // RDKit gives a product bond whose RXN query names no single order
        // (types 5 to 8) the reactant's order: `~` in the engine.
        if (self.mode == .engine and self.origin == .mdl and self.role == .product and info.topology == 0 and
            (info.kind == .single_or_double or info.kind == .single_or_aromatic or info.kind == .double_or_aromatic or info.kind == .any))
        {
            try self.out.append(a, '~');
            return;
        }
        if (info.query) |text| {
            try self.out.appendSlice(a, if (bond.begin == from) text else try flipDirs(a, text));
            return;
        }
        var dir = bond.dir;
        if (bond.begin != from) dir = switch (dir) {
            .up => .down,
            .down => .up,
            .none => .none,
        };
        if (bond.is_aromatic or bond.order == .aromatic) {
            try self.out.append(a, ':');
            return;
        }
        switch (bond.order) {
            .single => try self.out.appendSlice(a, switch (dir) {
                .up => "/",
                .down => "\\",
                .none => "-",
            }),
            .dative => try self.out.appendSlice(a, if (bond.begin == from) "->" else "<-"),
            else => try self.out.appendSlice(a, orderSymbol(bond.order)),
        }
    }
};

fn writeDigit(a: Allocator, out: *std.ArrayList(u8), d: u32) Allocator.Error!void {
    if (d < 10) {
        try out.print(a, "{d}", .{d});
    } else if (d < 100) {
        try out.print(a, "%{d}", .{d});
    } else {
        try out.print(a, "%({d})", .{d});
    }
}

fn writeElementHash(a: Allocator, out: *std.ArrayList(u8), z: u8) Allocator.Error!void {
    switch (z) {
        0 => try out.append(a, '*'),
        5, 6, 7, 8, 9, 15, 16, 17, 35, 53 => try out.print(a, "#{d}", .{z}),
        else => try out.appendSlice(a, element.symbol(z)),
    }
}

/// The element with its aromaticity, as SMARTS reads it: `c`, `C`, `[se]`.
fn writeElementAromatic(a: Allocator, out: *std.ArrayList(u8), atom: Atom) Allocator.Error!void {
    if (atom.atomic_num == 0) return out.append(a, '*');
    const s = element.symbol(atom.atomic_num);
    if (atom.is_aromatic) {
        try out.append(a, std.ascii.toLower(s[0]));
        try out.appendSlice(a, s[1..]);
        return;
    }
    switch (atom.atomic_num) {
        5, 6, 7, 8, 15, 16 => try out.appendSlice(a, s),
        else => try out.print(a, "#{d}&A", .{atom.atomic_num}),
    }
}

fn writeCharge(a: Allocator, out: *std.ArrayList(u8), charge: i8) Allocator.Error!void {
    if (charge == 0) return;
    if (charge == 1) return out.append(a, '+');
    if (charge == -1) return out.append(a, '-');
    if (charge < 0) return out.print(a, "{d}", .{charge});
    return out.print(a, "+{d}", .{charge});
}

fn isBareSymbol(text: []const u8) bool {
    const bare = [_][]const u8{ "B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I", "b", "c", "n", "o", "p", "s", "*" };
    for (bare) |b| {
        if (std.mem.eql(u8, text, b)) return true;
    }
    return false;
}

/// Whether an atom's SMARTS writes a hydrogen count at the top level (the
/// `H` of `[C@H]`).
fn queryWritesH(text: []const u8) bool {
    var depth: usize = 0;
    for (text, 0..) |c, i| {
        switch (c) {
            '(' => depth += 1,
            ')' => depth -|= 1,
            'H' => if (depth == 0) {
                const next: u8 = if (i + 1 < text.len) text[i + 1] else 0;
                if (!std.ascii.isLower(next)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// The atom's SMARTS with its `@` or `@@` replaced by the mark for `tag`.
fn setChirality(a: Allocator, text: []const u8, tag: ChiralTag) Allocator.Error![]const u8 {
    var depth: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        switch (text[i]) {
            '(' => depth += 1,
            ')' => depth -|= 1,
            '@' => if (depth == 0) {
                var j = i + 1;
                if (j < text.len and text[j] == '@') j += 1;
                // `@TH1`, `@SP2` and the like are left alone.
                if (j < text.len and std.ascii.isUpper(text[j])) return text;
                const mark: []const u8 = switch (tag) {
                    .none => return text,
                    .cw => "@@",
                    .ccw => "@",
                };
                if (std.mem.eql(u8, text[i..j], mark)) return text;
                var out: std.ArrayList(u8) = .empty;
                try out.appendSlice(a, text[0..i]);
                try out.appendSlice(a, mark);
                try out.appendSlice(a, text[j..]);
                return out.items;
            },
            else => {},
        }
    }
    return text;
}

/// Writes one template as SMARTS: fragments separated by dots, each a
/// depth-first walk from its lowest-numbered atom.
pub fn writeTemplateSmarts(a: Allocator, out: *std.ArrayList(u8), t: *const Template, mode: WriteMode, origin: Origin, role: Role) Allocator.Error!void {
    const n = t.atoms.len;
    var w: Writer = .{
        .a = a,
        .out = out,
        .t = t,
        .mode = mode,
        .origin = origin,
        .role = role,
        .visited = try a.alloc(bool, n),
        .parent = try a.alloc(u32, n),
        .parent_bond = try a.alloc(u32, n),
        .children = try a.alloc(std.ArrayList(u32), n),
        .ring_bonds = try a.alloc(std.ArrayList(u32), n),
    };
    @memset(w.visited, false);
    @memset(w.parent, Writer.none);
    @memset(w.parent_bond, Writer.none);
    @memset(w.children, .empty);
    @memset(w.ring_bonds, .empty);
    var first = true;
    for (0..n) |start| {
        if (w.visited[start]) continue;
        try w.dfs(@intCast(start));
        if (!first) try out.append(a, '.');
        first = false;
        try w.emit(@intCast(start));
    }
}

fn numFragments(t: *const Template) usize {
    const n = t.atoms.len;
    var parent: [512]u32 = undefined;
    if (n > parent.len) return 1;
    for (0..n) |i| parent[i] = @intCast(i);
    const find = struct {
        fn f(p: []u32, x: u32) u32 {
            var y = x;
            while (p[y] != y) y = p[y];
            return y;
        }
    }.f;
    var count = n;
    for (t.mol.bonds.items) |b| {
        const ra = find(parent[0..n], b.begin);
        const rb = find(parent[0..n], b.end);
        if (ra != rb) {
            parent[ra] = rb;
            count -= 1;
        }
    }
    return count;
}

fn appendTemplate(gpa: Allocator, out: *std.ArrayList(u8), t: *const Template, mode: WriteMode, origin: Origin, role: Role) Allocator.Error!void {
    if (mode == .engine and origin == .smarts) {
        if (t.source) |src| {
            const grouped = numFragments(t) > 1;
            if (grouped) try out.append(gpa, '(');
            try out.appendSlice(gpa, src);
            if (grouped) try out.append(gpa, ')');
            return;
        }
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var text: std.ArrayList(u8) = .empty;
    try writeTemplateSmarts(arena.allocator(), &text, t, mode, origin, role);
    const grouped = numFragments(t) > 1;
    if (grouped) try out.append(gpa, '(');
    try out.appendSlice(gpa, text.items);
    if (grouped) try out.append(gpa, ')');
}

pub const TextOptions = struct {
    /// Sort the templates of each role, and write SMILES templates as
    /// canonical SMILES. Null follows RDKit's defaults: `ReactionToSmiles`
    /// sorts, `ReactionToSmarts` keeps the order.
    canonical: ?bool = null,
};

/// The reaction as reaction SMARTS (RDKit: `ReactionToSmarts`).
pub fn writeSmarts(gpa: Allocator, rxn: *const ChemicalReaction, options: TextOptions) Allocator.Error![]u8 {
    return writeText(gpa, rxn, options, false);
}

/// The reaction as reaction SMILES (RDKit: `ReactionToSmiles`): every
/// template written as a SMILES of its atoms (canonical unless
/// `canonical` is false), with atom-map numbers.
pub fn writeSmiles(gpa: Allocator, rxn: *const ChemicalReaction, options: TextOptions) Allocator.Error![]u8 {
    return writeText(gpa, rxn, options, true);
}

fn writeText(gpa: Allocator, rxn: *const ChemicalReaction, options: TextOptions, as_smiles: bool) Allocator.Error![]u8 {
    const canonical = options.canonical orelse as_smiles;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    inline for (.{ Role.reactant, Role.agent, Role.product }, 0..) |role, k| {
        if (k > 0) try out.append(gpa, '>');
        var parts: std.ArrayList([]const u8) = .empty;
        for (rxn.templatesConst(role)) |*t| {
            var text: std.ArrayList(u8) = .empty;
            if (as_smiles) {
                try templateSmiles(a, &text, t, canonical);
            } else {
                try writeTemplateSmarts(a, &text, t, .smarts, rxn.origin, role);
            }
            // RDKit reads the agents as one molecule split into fragments:
            // no parentheses there (RDKit writes them, and cannot read
            // them back).
            if (role != .agent and numFragments(t) > 1) {
                var wrapped: std.ArrayList(u8) = .empty;
                try wrapped.append(a, '(');
                try wrapped.appendSlice(a, text.items);
                try wrapped.append(a, ')');
                try parts.append(a, wrapped.items);
            } else {
                try parts.append(a, text.items);
            }
        }
        if (canonical) std.mem.sort([]const u8, parts.items, {}, lessThanStr);
        for (parts.items, 0..) |p, i| {
            if (i > 0) try out.append(gpa, '.');
            try out.appendSlice(gpa, p);
        }
    }
    return out.toOwnedSlice(gpa);
}

fn lessThanStr(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.lessThan(u8, x, y);
}

/// A template written as SMILES.
pub fn templateSmiles(a: Allocator, out: *std.ArrayList(u8), t: *const Template, canonical: bool) Allocator.Error!void {
    var m = try t.mol.clone(a);
    for (m.atoms.items) |*atom| {
        // Hydrogens RDKit would not compute on a query atom: written ones
        // only.
        if (atom.implicit_hs < 0) atom.implicit_hs = 0;
    }
    for (m.bonds.items) |*b| {
        if (b.order == .aromatic) b.is_aromatic = true;
    }
    const text = try smiles_writer.write(a, &m, .{ .canonical = canonical });
    try out.appendSlice(a, text);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

test "reaction SMARTS keeps templates, agents and atom texts" {
    var rxn = try parseSmarts(testing.allocator, "[C:1](=[O:2])[OH].[N;!H0:3]>[Pd].CCO>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    try testing.expectEqual(@as(usize, 2), rxn.reactants.items.len);
    try testing.expectEqual(@as(usize, 2), rxn.agents.items.len);
    try testing.expectEqual(@as(usize, 1), rxn.products.items.len);
    try testing.expectEqualStrings("N;!H0", rxn.reactants.items[1].atoms[0].query.?);
    try testing.expectEqual(@as(u32, 3), rxn.reactants.items[1].mol.atoms.items[0].atom_map);
    // `[OH]` carries one hydrogen, as RDKit's parser records it.
    try testing.expectEqual(@as(u8, 1), rxn.reactants.items[0].mol.atoms.items[2].explicit_hs);
    // `N;!H0`: the `;` clears the hydrogen count.
    try testing.expectEqual(@as(u8, 0), rxn.reactants.items[1].mol.atoms.items[0].explicit_hs);
    const text = try writeSmarts(testing.allocator, &rxn, .{});
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("[C:1](=[O:2])[OH].[N;!H0:3]>[Pd].CCO>[C:1](=[O:2])[N:3]", text);
}

test "written SMARTS reads back to the same reaction" {
    const inputs = [_][]const u8{
        "[C:1]1[C:2][C:3][C:4][C:5][C:6]1>>[C:1]1[C:2][C:3][C:4][C:5]=[C:6]1",
        "[C@@H:1]([F:2])([Cl:3])[Br:4]>>[C@H:1]([F:2])([Cl:3])[Br:4]",
        "[c:1]1ccccc1[Br:2].[B:3]([OH])[OH]>>[c:1]1ccccc1[B:3]",
        "F/[C:1]=[C:2]/F>>F/[C:1]=[C:2]\\F",
    };
    for (inputs) |input| {
        var rxn = try parseSmarts(testing.allocator, input, null);
        defer rxn.deinit();
        const text = try writeSmarts(testing.allocator, &rxn, .{ .canonical = false });
        defer testing.allocator.free(text);
        var again = try parseSmarts(testing.allocator, text, null);
        defer again.deinit();
        const text2 = try writeSmarts(testing.allocator, &again, .{ .canonical = false });
        defer testing.allocator.free(text2);
        try testing.expectEqualStrings(text, text2);
    }
}

test "more than 99 ring closures open at once" {
    // Atom 0 is bonded to every atom of a chain: the walk opens one
    // closure per chain atom at atom 0.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    try text.appendSlice(testing.allocator, "[C:1]");
    for (2..106) |k| try text.print(testing.allocator, "%({d})", .{k});
    try text.append(testing.allocator, 'C');
    for (2..106) |k| try text.print(testing.allocator, "C%({d})", .{k});
    try text.appendSlice(testing.allocator, ">>[C:1]");
    var rxn = try parseSmarts(testing.allocator, text.items, null);
    defer rxn.deinit();
    const out = try writeSmarts(testing.allocator, &rxn, .{ .canonical = false });
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "%(100)") != null);
    var again = try parseSmarts(testing.allocator, out, null);
    defer again.deinit();
    try testing.expectEqual(rxn.reactants.items[0].mol.numBonds(), again.reactants.items[0].mol.numBonds());
    try testing.expectEqual(@as(usize, 105), again.reactants.items[0].mol.degree(0));
}

test "chirality survives a change of the written atom order" {
    // Atom 0 is chiral and has a ring closure: the writer starts the walk
    // elsewhere only if forced, so build the template by hand.
    var rxn = try parseSmarts(testing.allocator, "[C@:1]1([F:2])[C:3][C:4]1>>[C@:1]1([F:2])[C:3][C:4]1", null);
    defer rxn.deinit();
    const text = try writeSmarts(testing.allocator, &rxn, .{ .canonical = false });
    defer testing.allocator.free(text);
    var a = try reaction.Reaction.parse(testing.allocator, "[C@:1]1([F:2])[C:3][C:4]1>>[C@:1]1([F:2])[C:3][C:4]1", null);
    defer a.deinit();
    var b = try reaction.Reaction.parse(testing.allocator, text, null);
    defer b.deinit();
    try testing.expectEqual(a.products[0].atoms[0].chiral_tag, b.products[0].atoms[0].chiral_tag);
}

test "reaction SMILES" {
    var rxn = try parseSmiles(testing.allocator, "[CH3:1][OH:2].OC(=O)c1ccccc1>CCO>[CH3:1][O:2]C(=O)c1ccccc1", null);
    defer rxn.deinit();
    try testing.expectEqual(Origin.smiles, rxn.origin);
    const smarts_text = try writeSmarts(testing.allocator, &rxn, .{});
    defer testing.allocator.free(smarts_text);
    try testing.expectEqualStrings("[#6:1]-[#8:2].[#8]-[#6](=[#8])-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1>[#6]-[#6]-[#8]>[#6:1]-[#8:2]-[#6](=[#8])-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1", smarts_text);
    var compiled = try rxn.compile(testing.allocator, null);
    defer compiled.deinit();
    try testing.expectEqual(@as(u32, 0), compiled.validation.errors);
}
