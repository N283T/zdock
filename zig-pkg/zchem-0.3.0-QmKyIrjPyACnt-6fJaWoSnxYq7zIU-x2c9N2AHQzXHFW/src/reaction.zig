//! Chemical reactions: reaction SMARTS and their application to molecules.
//!
//! A port of the core of RDKit's `ChemicalReaction`
//! (`Code/GraphMol/ChemReactions`: `DaylightParser.cpp`, `Reaction.cpp`,
//! `ReactionUtils.cpp`, `ReactionRunner.cpp`). `Reaction.parse` reads
//! `reactants>>products` or `reactants>agents>products`; `runReactants`
//! matches every reactant template against its molecule and builds one set
//! of products per combination of matches.
//!
//! Reactant templates are SMARTS queries. A product template says what to
//! build:
//!
//! - A product atom whose map number occurs in the reactants stands for the
//!   matched reactant atom. What it keeps and what the template overrides
//!   follows RDKit: the element and the aromatic flag are the template's
//!   unless the template atom names no single element (`[*:1]`, `[C,N:1]`,
//!   `[!C:1]`), the charge and the isotope are the reactant's unless the
//!   template writes one, and the hydrogen count is the reactant's unless
//!   the template writes one or the atom has a different number of bonds
//!   in the two templates, in which case the hydrogens are left to the
//!   valence model. Nothing is inherited when the element changes.
//! - A bond between two product atoms is the template's. `~` keeps the
//!   reactant's bond; an unwritten bond is single, or aromatic between two
//!   aromatic template atoms.
//! - Reactant atoms that were not matched are carried over, with their
//!   bonds, when they are connected to a mapped atom without passing through
//!   a matched atom that is absent from the product. Matched atoms without a
//!   map number, or whose number is not in the product, are deleted, and
//!   whatever only they held on to goes with them.
//! - Unmapped product atoms are created.
//! - A bond between two mapped atoms that the reactant template does not
//!   mention is kept; one that the reactant template mentions and the
//!   product template leaves out is broken.
//!
//! Stereochemistry follows RDKit's rules where those give one answer:
//!
//! - Tetrahedral centres outside the match keep their configuration. A
//!   mapped centre keeps it when neither template marks the atom; marks on
//!   both sides mean retention or inversion (compared after allowing for
//!   the neighbour order of the two templates), a mark only on the reactant
//!   side destroys the centre and a mark only on the product side creates
//!   one. A centre that changes two or more neighbours at once, or ends up
//!   with fewer than three, loses its configuration.
//! - A double bond takes its cis/trans configuration from `/` and `\` in the
//!   product template when both ends have one. Otherwise it keeps the
//!   reactant's when both ends come from the same reactant double bond and
//!   a neighbour survives on each end, except that a product template
//!   double bond with substituents written on both ends and no directions
//!   is made unspecified.
//!
//! Where RDKit's result depends on the order in which the reactant's atoms
//! or the templates are written, zchem takes the reading that does not (see
//! "Reactions" in `docs/rdkit-differences.md`):
//!
//! - A centre that loses a neighbour gets its hydrogen where the neighbour
//!   was, and one that gains a neighbour gets it where the hydrogen was.
//! - A centre the template creates gets a configuration only when the
//!   template determines it: at most one neighbour beyond those the
//!   template lists. A hydrogen written in the template (`[C@H:1]`) counts
//!   as listed, at its place in the SMARTS.
//! - A double bond keeps its configuration when either of the two
//!   substituents on an end survives, not only when the one that happened
//!   to be the reference does.
//! - The "made unspecified" rule above applies to every reactant, not just
//!   to the first.
//! - An atropisomer mark of a reactant bond is expressed again relative to
//!   the product's bond lists (RDKit copies it as it is, relative to atom
//!   numbers the product does not share).
//!
//! Not covered: coordinates (products have none), enhanced stereo groups,
//! non-tetrahedral stereo, reaction SMILES and RXN files,
//! CXSMILES extensions, protected atoms, and RDKit's in-place
//! `RunReactantInPlace`.
//!
//! Products come back as RDKit returns them: not sanitized. Their valences
//! are filled in without checks, aromatic flags are whatever the reactants
//! and templates said. `sanitizeProduct` runs the pipeline every reader ends
//! in on one of them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const valence = @import("valence.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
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

const none = std.math.maxInt(u32);

pub const ParseError = error{
    /// The text is not a reaction SMARTS; see `Diagnostic`.
    InvalidReaction,
} || Allocator.Error;

pub const RunError = error{
    /// The reaction failed validation (`Reaction.validation.errors`).
    InvalidReaction,
    /// The number of molecules differs from the number of reactant templates.
    ReactantCountMismatch,
} || Allocator.Error;

/// Optional detail about a parse failure.
pub const Diagnostic = struct {
    /// Byte offset into the reaction text (after surrounding whitespace is
    /// removed).
    pos: usize = 0,
    message: []const u8 = "",
};

/// What a product atom does to the tetrahedral configuration of the reactant
/// atom it stands for (RDKit's `molInversionFlag`).
pub const StereoChange = enum {
    /// Neither template marks the atom: the reactant's configuration is
    /// kept where the neighbours allow it.
    unspecified,
    invert,
    retain,
    destroy,
    /// The configuration is the product template's.
    create,
};

pub const TemplateAtom = struct {
    /// 0 when the template atom names no single element; a mapped atom then
    /// takes element and aromaticity from the reactant.
    atomic_num: u8,
    is_aromatic: bool,
    atom_map: u32,
    /// Values written in the template; null means inherit.
    charge: ?i8,
    hydrogens: ?u8,
    isotope: ?u16,
    /// As written, relative to the template atom's bonds, then the
    /// hydrogen if `chiral_hydrogen`, then whatever else the atom gets.
    chiral_tag: ChiralTag,
    chiral_hydrogen: bool,
    /// Number of bonds in the template.
    degree: u32,
    stereo: StereoChange,
    /// The atom has a different number of bonds in the reactant template.
    degree_changed: bool,
};

pub const TemplateBond = struct {
    begin: AtomIdx,
    end: AtomIdx,
    /// `.zero` for a bond expression that names no order (`@`).
    order: BondOrder,
    /// `~`: take order and aromaticity from the reactant's bond.
    from_reactant: bool,
    dir: BondDir,
    /// A double bond with neighbours on both ends but no `/` or `\` on at
    /// least one of them: its configuration is made unspecified.
    unknown_stereo: bool,
};

pub const ProductTemplate = struct {
    atoms: []const TemplateAtom,
    bonds: []const TemplateBond,
};

/// Result of the checks RDKit's `ChemicalReaction::validate` makes. A
/// reaction with errors cannot be run.
pub const Validation = struct {
    /// No reactants, no products, or a map number used twice among the
    /// reactant atoms.
    errors: u32 = 0,
    /// Templates without mapped atoms, map numbers used twice among the
    /// product atoms or missing from the reactants, conflicting charge,
    /// hydrogen or isotope specifications on a product atom, and reactant
    /// map numbers that no product has (counted once).
    warnings: u32 = 0,
};

pub const RunOptions = struct {
    /// Upper limit on the matches of one reactant and on the number of
    /// product sets (RDKit's `maxProducts`); 0 for none.
    max_products: usize = 1000,
    /// When set, receives one list per product molecule (in the order of
    /// `ProductSets.mols`, allocated with the run's allocator) saying where
    /// each of its atoms came from: RDKit's `react_idx` and
    /// `react_atom_idx` atom properties.
    origins: ?*std.ArrayList([]Origin) = null,

    fn matchLimit(self: RunOptions) usize {
        return if (self.max_products == 0) std.math.maxInt(usize) else self.max_products;
    }
};

/// The reactant atom a product atom stands for, or `Origin.none` for an
/// atom the product template creates.
pub const Origin = struct {
    /// Index of the reactant (template) the atom comes from.
    reactant: u32,
    /// Atom of that reactant molecule.
    atom: AtomIdx,

    pub const none: Origin = .{ .reactant = std.math.maxInt(u32), .atom = std.math.maxInt(AtomIdx) };

    pub fn isNone(self: Origin) bool {
        return self.reactant == std.math.maxInt(u32);
    }
};

/// Product molecules, `width` per set: one for each product template.
pub const ProductSets = struct {
    allocator: Allocator,
    mols: []Mol,
    width: usize,

    pub fn deinit(self: *ProductSets) void {
        for (self.mols) |*m| m.deinit();
        self.allocator.free(self.mols);
        self.* = undefined;
    }

    pub fn len(self: *const ProductSets) usize {
        return if (self.width == 0) 0 else self.mols.len / self.width;
    }

    pub fn get(self: *const ProductSets, i: usize) []Mol {
        return self.mols[i * self.width ..][0..self.width];
    }
};

pub const Reaction = struct {
    arena: *std.heap.ArenaAllocator,
    /// One query per reactant template; atom maps are on the query atoms.
    reactants: []Query,
    products: []const ProductTemplate,
    num_agents: usize,
    validation: Validation,

    /// Parses a reaction SMARTS into a reaction owned by `allocator`. Text
    /// after the first whitespace is ignored, as RDKit ignores a name. A
    /// template in parentheses, `(C.C)`, is one template with several
    /// fragments: all of them have to match in the same molecule.
    pub fn parse(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Reaction {
        const arena = try allocator.create(std.heap.ArenaAllocator);
        arena.* = .init(allocator);
        errdefer {
            arena.deinit();
            allocator.destroy(arena);
        }
        const a = arena.allocator();

        const clean = try cleanText(a, text);
        var arrows: [2]usize = undefined;
        var n_arrows: usize = 0;
        for (clean, 0..) |c, i| {
            if (c != '>' or (i > 0 and clean[i - 1] == '-')) continue;
            if (n_arrows == 2) return fail(diag, i, "multi-step reactions are not supported");
            arrows[n_arrows] = i;
            n_arrows += 1;
        }
        if (n_arrows < 2) return fail(diag, clean.len, "a reaction requires two '>' characters");

        const reactant_parts = try splitComponents(a, clean[0..arrows[0]], 0);
        const agent_parts = try splitComponents(a, clean[arrows[0] + 1 .. arrows[1]], arrows[0] + 1);
        const product_parts = try splitComponents(a, clean[arrows[1] + 1 ..], arrows[1] + 1);

        var reactants: std.ArrayList(Query) = .empty;
        errdefer for (reactants.items) |*q| q.deinit();
        for (reactant_parts) |part| {
            try reactants.ensureUnusedCapacity(a, 1);
            reactants.appendAssumeCapacity(try parseTemplate(allocator, part, diag));
        }
        for (agent_parts) |part| {
            var q = try parseTemplate(allocator, part, diag);
            q.deinit();
        }

        const products = try a.alloc(ProductTemplate, product_parts.len);
        var validation: Validation = .{};
        {
            var queries: std.ArrayList(Query) = .empty;
            defer for (queries.items) |*q| q.deinit();
            for (product_parts) |part| {
                try queries.ensureUnusedCapacity(a, 1);
                queries.appendAssumeCapacity(try parseTemplate(allocator, part, diag));
            }
            const drafts = try a.alloc(Draft, product_parts.len);
            for (queries.items, drafts) |*q, *d| d.* = try extractTemplate(a, q, &validation);
            try assignStereoChanges(a, reactants.items, queries.items, drafts);
            try validate(a, reactants.items, queries.items, drafts, &validation);
            for (drafts, products) |d, *p| p.* = .{ .atoms = d.atoms, .bonds = d.bonds };
        }

        return .{
            .arena = arena,
            .reactants = reactants.items,
            .products = products,
            .num_agents = agent_parts.len,
            .validation = validation,
        };
    }

    pub fn deinit(self: *Reaction) void {
        for (self.reactants) |*q| q.deinit();
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
        self.* = undefined;
    }

    pub fn numReactants(self: *const Reaction) usize {
        return self.reactants.len;
    }

    pub fn numProducts(self: *const Reaction) usize {
        return self.products.len;
    }

    /// Runs the reaction on one molecule per reactant template (RDKit:
    /// `rxn.RunReactants`). Every mapping of a template onto its molecule
    /// counts, symmetric ones included, and each combination of mappings
    /// gives one product set; the first reactant varies slowest. The result
    /// is empty when some template does not match.
    ///
    /// The molecules must be sanitized. They are only read, but ring
    /// perception is cached on them.
    pub fn runReactants(self: *const Reaction, allocator: Allocator, mols: []const *Mol, options: RunOptions) RunError!ProductSets {
        if (mols.len != self.reactants.len) return error.ReactantCountMismatch;
        if (self.validation.errors > 0) return error.InvalidReaction;

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        const lists = try scratch.alloc(substructure.MatchList, mols.len);
        var total: usize = 1;
        for (mols, self.reactants, lists) |m, *q, *list| {
            list.* = try substructure.allMatches(scratch, m, q, .{ .uniquify = false, .max_matches = options.matchLimit() });
            if (list.len() == 0) total = 0;
            total = std.math.mul(usize, total, list.len()) catch std.math.maxInt(usize);
        }
        if (self.products.len == 0) total = 0;
        if (options.max_products != 0) total = @min(total, options.max_products);

        var out: std.ArrayList(Mol) = .empty;
        errdefer {
            for (out.items) |*m| m.deinit();
            out.deinit(allocator);
        }
        // Without a limit the number of sets can exceed what memory holds
        // (the product of the match counts, saturated above).
        try out.ensureTotalCapacityPrecise(allocator, std.math.mul(usize, total, self.products.len) catch return error.OutOfMemory);

        const pick = try scratch.alloc(usize, mols.len);
        @memset(pick, 0);
        const chosen = try scratch.alloc([]const AtomIdx, mols.len);
        var set_arena = std.heap.ArenaAllocator.init(allocator);
        defer set_arena.deinit();
        for (0..total) |_| {
            for (lists, pick, chosen) |*list, p, *c| c.* = list.get(p);
            for (self.products) |*tmpl| {
                _ = set_arena.reset(.retain_capacity);
                var product = try self.buildProduct(allocator, set_arena.allocator(), tmpl, mols, chosen, options.origins);
                errdefer product.deinit();
                out.appendAssumeCapacity(product);
            }
            // The last reactant varies fastest.
            var level = mols.len;
            while (level > 0) {
                level -= 1;
                pick[level] += 1;
                if (pick[level] < lists[level].len()) break;
                pick[level] = 0;
            }
        }
        return .{ .allocator = allocator, .mols = try out.toOwnedSlice(allocator), .width = self.products.len };
    }

    /// Runs the reaction on a single molecule in the role of reactant
    /// `reactant_idx`, as if the other reactants were present but
    /// contributed nothing (RDKit: `rxn.RunReactant`). One product set per
    /// match; product atoms mapped to the other reactants stay as the
    /// template has them.
    pub fn runReactant(self: *const Reaction, allocator: Allocator, m: *Mol, reactant_idx: usize, options: RunOptions) RunError!ProductSets {
        if (reactant_idx >= self.reactants.len) return error.ReactantCountMismatch;
        if (self.validation.errors > 0) return error.InvalidReaction;

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        var empty = Mol.init(scratch);
        const mols = try scratch.alloc(*Mol, self.reactants.len);
        for (mols) |*slot| slot.* = &empty;
        mols[reactant_idx] = m;
        const chosen = try scratch.alloc([]const AtomIdx, self.reactants.len);
        for (chosen) |*c| c.* = &.{};

        const list = try substructure.allMatches(scratch, m, &self.reactants[reactant_idx], .{ .uniquify = false, .max_matches = options.matchLimit() });
        const total = if (self.products.len == 0) 0 else list.len();

        var out: std.ArrayList(Mol) = .empty;
        errdefer {
            for (out.items) |*p| p.deinit();
            out.deinit(allocator);
        }
        try out.ensureTotalCapacityPrecise(allocator, total * self.products.len);
        var set_arena = std.heap.ArenaAllocator.init(allocator);
        defer set_arena.deinit();
        for (0..total) |i| {
            chosen[reactant_idx] = list.get(i);
            for (self.products) |*tmpl| {
                _ = set_arena.reset(.retain_capacity);
                var product = try self.buildProduct(allocator, set_arena.allocator(), tmpl, mols, chosen, options.origins);
                errdefer product.deinit();
                out.appendAssumeCapacity(product);
            }
        }
        return .{ .allocator = allocator, .mols = try out.toOwnedSlice(allocator), .width = self.products.len };
    }

    /// One product of one combination of matches (RDKit:
    /// `generateOneProductSet`, the body of its loop over product
    /// templates). An empty match stands for a reactant that is not there.
    fn buildProduct(
        self: *const Reaction,
        allocator: Allocator,
        scratch: Allocator,
        tmpl: *const ProductTemplate,
        mols: []const *Mol,
        matches: []const []const AtomIdx,
        origins: ?*std.ArrayList([]Origin),
    ) Allocator.Error!Mol {
        var product = Mol.init(allocator);
        errdefer product.deinit();

        // The template itself (RDKit: `convertTemplateToMol`).
        for (tmpl.atoms) |t| {
            _ = try product.addAtom(.{
                .atomic_num = t.atomic_num,
                .is_aromatic = t.is_aromatic,
                .formal_charge = t.charge orelse 0,
                .explicit_hs = t.hydrogens orelse 0,
                .no_implicit = t.hydrogens != null,
                .isotope = t.isotope orelse 0,
                .chiral_tag = if (t.stereo == .create) t.chiral_tag else .none,
            });
        }
        for (tmpl.bonds) |t| {
            const bi = try addBond(&product, t.begin, t.end, t.order);
            product.bonds.items[bi].dir = t.dir;
        }

        var b: ProductBuilder = .{ .scratch = scratch, .product = &product, .tmpl = tmpl };
        var origin: std.ArrayList(Origin) = .empty;

        for (self.reactants, mols, matches, 0..) |*q, m, match, k| {
            if (match.len == 0) continue;
            try b.addReactant(m, &q.pattern, match);
            if (origins != null) try b.recordOrigins(&origin, @intCast(k));
        }
        if (origins) |list| {
            try origin.appendNTimes(scratch, Origin.none, product.numAtoms() -| origin.items.len);
            try list.append(allocator, try allocator.dupe(Origin, origin.items));
        }

        // The directions have been turned into cis/trans marks.
        for (product.bonds.items) |*bond| bond.dir = .none;

        // A centre the template creates: its mark covers the template's
        // neighbours, a written hydrogen and one more position. Reactant
        // neighbours that were carried over come after the template's.
        for (tmpl.atoms, 0..) |t, p| {
            if (t.stereo != .create or t.chiral_tag == .none) continue;
            const atom = &product.atoms.items[p];
            const carried = product.degree(@intCast(p)) - t.degree;
            if (carried >= 2) {
                // Deliberately not RDKit: with two neighbours the template
                // does not mention, their order in the reactant would
                // decide the configuration.
                atom.chiral_tag = .none;
            } else if (carried == 1 and t.chiral_hydrogen) {
                // The mark has the hydrogen before the unlisted neighbour;
                // on the atom it comes after all bonds.
                atom.chiral_tag = atom.chiral_tag.flipped();
            }
        }
        valence.update(&product, false, null) catch {};
        return product;
    }
};

/// Adds a bond the way RDKit's `RWMol::addBond` does: an aromatic bond
/// makes both of its atoms aromatic.
fn addBond(product: *Mol, begin: AtomIdx, end: AtomIdx, order: BondOrder) Allocator.Error!BondIdx {
    const bi = try product.addBond(begin, end, order);
    if (order == .aromatic) {
        product.atoms.items[begin].is_aromatic = true;
        product.atoms.items[end].is_aromatic = true;
    }
    return bi;
}

/// Brings a product to the state a reader leaves a molecule in: ordinary
/// hydrogen atoms folded into counts, sanitized, stereo marks that do not
/// describe stereoisomerism removed. Fails where the product is not a
/// molecule zchem accepts (valence, no Kekule structure); the molecule is
/// then left in an unspecified but valid state.
pub fn sanitizeProduct(allocator: Allocator, m: *Mol) sanitize_mod.SanitizeError!void {
    try hydrogens.removeHs(m);
    try sanitize_mod.sanitize(allocator, m, null);
    try stereo.cleanup(allocator, m);
    try hydrogens.removeHs(m);
}

/// Sanitizes every product of every set. `ok[i]` says whether
/// `sets.mols[i]` came through; returns the number that did not.
pub fn sanitizeProducts(allocator: Allocator, sets: *ProductSets, ok: []bool) Allocator.Error!usize {
    std.debug.assert(ok.len == sets.mols.len);
    var failures: usize = 0;
    for (sets.mols, ok) |*m, *flag| {
        flag.* = true;
        sanitizeProduct(allocator, m) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                flag.* = false;
                failures += 1;
            },
        };
    }
    return failures;
}

// ---------------------------------------------------------------------------
// Parsing

fn fail(diag: ?*Diagnostic, pos: usize, message: []const u8) ParseError {
    if (diag) |d| d.* = .{ .pos = pos, .message = message };
    return error.InvalidReaction;
}

/// Removes surrounding whitespace, blanks around `>` and `.`, and anything
/// after the first whitespace that remains (RDKit: `parseReaction`).
pub fn cleanText(allocator: Allocator, text: []const u8) Allocator.Error![]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    var out: std.ArrayList(u8) = .empty;
    try out.ensureTotalCapacity(allocator, trimmed.len);
    var i: usize = 0;
    while (i < trimmed.len) : (i += 1) {
        const c = trimmed[i];
        if (c == ' ' or c == '\t') {
            // Blanks before a separator go, and so do blanks after one.
            var j = i;
            while (j < trimmed.len and (trimmed[j] == ' ' or trimmed[j] == '\t')) j += 1;
            const before = if (out.items.len > 0) out.items[out.items.len - 1] else 0;
            const after = if (j < trimmed.len) trimmed[j] else 0;
            if (isSeparator(before, out.items) or after == '.' or after == '>') {
                i = j - 1;
                continue;
            }
            break;
        }
        out.appendAssumeCapacity(c);
    }
    return out.items;
}

fn isSeparator(c: u8, before: []const u8) bool {
    if (c == '.') return true;
    // `->` is a dative bond, not a reaction arrow.
    return c == '>' and !(before.len >= 2 and before[before.len - 2] == '-');
}

pub const Part = struct { text: []const u8, offset: usize };

/// Splits at dots outside parentheses; a component that is one
/// parenthesized group loses the parentheses (RDKit:
/// `splitSmartsIntoComponents`).
pub fn splitComponents(allocator: Allocator, text: []const u8, offset: usize) Allocator.Error![]Part {
    var parts: std.ArrayList(Part) = .empty;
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
            try parts.append(allocator, component(text, start, pos, in_block == 2, offset));
            start = pos + 1;
            in_block = 0;
        }
    }
    if (start < text.len) try parts.append(allocator, component(text, start, text.len, in_block == 2, offset));
    return parts.items;
}

fn component(text: []const u8, start: usize, end: usize, grouped: bool, offset: usize) Part {
    if (grouped and end - start >= 2) return .{ .text = text[start + 1 .. end - 1], .offset = offset + start + 1 };
    return .{ .text = text[start..end], .offset = offset + start };
}

fn parseTemplate(allocator: Allocator, part: Part, diag: ?*Diagnostic) ParseError!Query {
    var sdiag: smarts.Diagnostic = .{};
    if (part.text.len == 0) return fail(diag, part.offset, "empty template");
    const q = smarts.parse(allocator, part.text, &sdiag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidSmarts => return fail(diag, part.offset + sdiag.pos, sdiag.message),
    };
    if (q.numAtoms() == 0) {
        var copy = q;
        copy.deinit();
        return fail(diag, part.offset, "empty template");
    }
    return q;
}

fn isExact(expr: AtomExpr, prop: query_mod.AtomProp) bool {
    return switch (expr) {
        .range => |r| r.prop == prop and r.min == r.max,
        else => false,
    };
}

/// Element and aromatic flag RDKit's SMARTS parser leaves on a query atom:
/// those of the first primitive in the bracket when that is an element, and
/// none when the bracket starts with anything else, with a negation, or
/// with an alternative (`[C,N]`).
fn leadingElement(exprs: []const AtomExpr, root: ExprIdx) struct { z: u8, aromatic: bool } {
    var i = root;
    while (true) {
        switch (exprs[i]) {
            .element, .aliphatic_element => |z| return .{ .z = z, .aromatic = false },
            .aromatic_element => |z| return .{ .z = z, .aromatic = true },
            // `13C` is one primitive: an isotope and an element.
            .both => |c| i = if (isExact(exprs[c[0]], .isotope)) c[1] else c[0],
            else => return .{ .z = 0, .aromatic = false },
        }
    }
}

/// Bond order RDKit's SMARTS parser leaves on a query bond: that of the
/// first primitive, whatever follows it.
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

/// The charge, hydrogen count and isotope a product atom's expression
/// writes, wherever in the expression (RDKit collects them in `validate`,
/// breadth first, and ignores negation).
const Written = struct { charge: ?i8 = null, hydrogens: ?u8 = null, isotope: ?u16 = null };

fn writtenProps(scratch: Allocator, exprs: []const AtomExpr, root: ExprIdx, warnings: *u32) Allocator.Error!Written {
    var out: Written = .{};
    var queue: std.ArrayList(ExprIdx) = .empty;
    defer queue.deinit(scratch);
    try queue.append(scratch, root);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        switch (exprs[queue.items[head]]) {
            .range => |r| {
                if (r.min != r.max) continue;
                switch (r.prop) {
                    .charge => {
                        const v = std.math.cast(i8, r.min) orelse continue;
                        if (out.charge) |have| {
                            if (have != v) warnings.* += 1;
                        } else out.charge = v;
                    },
                    .h_count => {
                        const v = std.math.cast(u8, r.min) orelse continue;
                        if (out.hydrogens) |have| {
                            if (have != v) warnings.* += 1;
                        } else out.hydrogens = v;
                    },
                    .isotope => {
                        const v = std.math.cast(u16, r.min) orelse continue;
                        if (out.isotope) |have| {
                            if (have != v) warnings.* += 1;
                        } else out.isotope = v;
                    },
                    else => {},
                }
            },
            .not => |c| try queue.append(scratch, c),
            .both, .either => |c| try queue.appendSlice(scratch, &c),
            else => {},
        }
    }
    return out;
}

fn hasDirectedBond(pattern: *const query_mod.Pattern, atom: AtomIdx) bool {
    for (pattern.bondsOf(atom)) |bi| {
        const qb = pattern.bonds[bi];
        if (!qb.is_double and qb.dir != .none) return true;
    }
    return false;
}

/// A product template while it is being worked out.
const Draft = struct { atoms: []TemplateAtom, bonds: []TemplateBond };

fn extractTemplate(a: Allocator, q: *const Query, validation: *Validation) Allocator.Error!Draft {
    const pattern = &q.pattern;
    const atoms = try a.alloc(TemplateAtom, pattern.atoms.len);
    for (pattern.atoms, atoms) |qa, *t| {
        const lead = leadingElement(q.atom_exprs, qa.expr);
        const written = try writtenProps(a, q.atom_exprs, qa.expr, &validation.warnings);
        t.* = .{
            .atomic_num = lead.z,
            .is_aromatic = lead.aromatic,
            .atom_map = qa.atom_map,
            .charge = written.charge,
            .hydrogens = written.hydrogens,
            .isotope = written.isotope,
            .chiral_tag = qa.chiral_tag,
            .chiral_hydrogen = qa.chiral_hydrogen,
            .degree = 0,
            .stereo = .unspecified,
            .degree_changed = false,
        };
    }
    const bonds = try a.alloc(TemplateBond, pattern.bonds.len);
    for (pattern.bonds, bonds) |qb, *t| {
        const root = q.bond_exprs[qb.expr];
        var order = leadingOrder(q.bond_exprs, qb.expr);
        // An unwritten bond between aromatic atoms is aromatic.
        if (root == .single_or_aromatic and atoms[qb.begin].is_aromatic and atoms[qb.end].is_aromatic) order = .aromatic;
        var unknown = false;
        if (order == .double) {
            unknown = pattern.degree(qb.begin) > 1 and pattern.degree(qb.end) > 1 and
                (!hasDirectedBond(pattern, qb.begin) or !hasDirectedBond(pattern, qb.end));
        }
        t.* = .{
            .begin = qb.begin,
            .end = qb.end,
            .order = order orelse .zero,
            .from_reactant = root == .any,
            .dir = qb.dir,
            .unknown_stereo = unknown,
        };
    }
    for (atoms, 0..) |*t, i| t.degree = pattern.degree(@intCast(i));
    return .{ .atoms = atoms, .bonds = bonds };
}

const TemplateRef = struct { query: *const Query, atom: AtomIdx };

/// The last reactant template atom carrying each map number.
fn reactantAtomsByMap(a: Allocator, reactants: []const Query, first: bool) Allocator.Error!std.AutoHashMapUnmanaged(u32, TemplateRef) {
    var map: std.AutoHashMapUnmanaged(u32, TemplateRef) = .empty;
    for (reactants) |*q| {
        for (q.pattern.atoms, 0..) |qa, i| {
            if (qa.atom_map == 0) continue;
            const entry = try map.getOrPut(a, qa.atom_map);
            if (!entry.found_existing or !first) entry.value_ptr.* = .{ .query = q, .atom = @intCast(i) };
        }
    }
    return map;
}

/// Map numbers of an atom's neighbours in bond order, -1 for unmapped ones,
/// with one more -1 when the atom has fewer bonds than its counterpart
/// (RDKit: `getNbrOrder`).
fn neighborOrder(a: Allocator, pattern: *const query_mod.Pattern, atom: AtomIdx, other_degree: u32, unmapped: *u32) Allocator.Error!std.ArrayList(i64) {
    var order: std.ArrayList(i64) = .empty;
    unmapped.* = 0;
    for (pattern.bondsOf(atom)) |bi| {
        const map = pattern.atoms[pattern.bonds[bi].other(atom)].atom_map;
        if (map > 0) {
            try order.append(a, map);
        } else {
            try order.append(a, -1);
            unmapped.* += 1;
        }
    }
    if (pattern.degree(atom) < other_degree) {
        try order.append(a, -1);
        unmapped.* += 1;
    }
    return order;
}

/// RDKit: `checkOrderOverlap`.
fn orderCovers(order: []i64, unmapped: u32, ref: []const i64) bool {
    for (ref) |elem| {
        if (elem < 0) continue;
        if (std.mem.indexOfScalar(i64, order, elem) != null) continue;
        if (unmapped == 0) return false;
        const slot = std.mem.indexOfScalar(i64, order, -1) orelse return false;
        order[slot] = elem;
    }
    return true;
}

/// Number of exchanges that turn `probe` into `ref`, or null when they are
/// not arrangements of the same elements (RDKit:
/// `countSwapsToInterconvert`).
fn countSwaps(ref: []const i64, probe: []i64) ?usize {
    if (ref.len != probe.len) return null;
    var swaps: usize = 0;
    for (ref, 0..) |want, i| {
        if (probe[i] == want) continue;
        const j = std.mem.indexOfScalarPos(i64, probe, i, want) orelse return null;
        std.mem.swap(i64, &probe[i], &probe[j]);
        swaps += 1;
    }
    return swaps;
}

/// Parity of the difference in neighbour order between a reactant template
/// atom and its product template atom, null when the two cannot be related
/// (RDKit: `countSwapsBetweenReactantAndProduct`).
fn templateSwaps(a: Allocator, rp: *const query_mod.Pattern, ra: AtomIdx, pp: *const query_mod.Pattern, pa: AtomIdx) Allocator.Error!?usize {
    const rd = rp.degree(ra);
    const pd = pp.degree(pa);
    if (rd < 3 or pd < 3 or @max(rd, pd) - @min(rd, pd) > 1) return null;
    var r_unmapped: u32 = 0;
    const r_order = try neighborOrder(a, rp, ra, pd, &r_unmapped);
    if (r_unmapped > 1) return null;
    var p_unmapped: u32 = 0;
    const p_order = try neighborOrder(a, pp, pa, rd, &p_unmapped);
    if (p_unmapped > 1) return null;
    if (!orderCovers(r_order.items, r_unmapped, p_order.items)) return null;
    if (!orderCovers(p_order.items, p_unmapped, r_order.items)) return null;
    return countSwaps(r_order.items, p_order.items);
}

/// RDKit: `updateProductsStereochem`.
fn assignStereoChanges(a: Allocator, reactants: []const Query, product_queries: []const Query, products: []const Draft) Allocator.Error!void {
    const by_map = try reactantAtomsByMap(a, reactants, false);
    for (product_queries, products) |*pq, tmpl| {
        for (tmpl.atoms, 0..) |*t, i| {
            if (t.atom_map == 0) {
                t.stereo = .create;
                continue;
            }
            const ref = by_map.get(t.atom_map) orelse {
                t.stereo = .create;
                continue;
            };
            const r_tag = ref.query.pattern.atoms[ref.atom].chiral_tag;
            if (t.chiral_tag != .none) {
                if (r_tag == .none) {
                    t.stereo = .create;
                    continue;
                }
                var same = r_tag == t.chiral_tag;
                if (try templateSwaps(a, &ref.query.pattern, ref.atom, &pq.pattern, @intCast(i))) |swaps| {
                    if (swaps % 2 == 1) same = !same;
                }
                t.stereo = if (same) .retain else .invert;
            } else if (r_tag != .none) {
                t.stereo = .destroy;
            }
        }
    }
}

/// RDKit: `ChemicalReaction::validate`, which also notes which product
/// atoms change their number of bonds.
fn validate(a: Allocator, reactants: []const Query, product_queries: []const Query, products: []const Draft, v: *Validation) Allocator.Error!void {
    if (reactants.len == 0) v.errors += 1;
    if (products.len == 0) v.errors += 1;

    var unused: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
    const first_by_map = try reactantAtomsByMap(a, reactants, true);
    for (reactants) |*q| {
        var mapped = false;
        for (q.pattern.atoms) |qa| {
            if (qa.atom_map == 0) continue;
            mapped = true;
            const entry = try unused.getOrPut(a, qa.atom_map);
            if (entry.found_existing) v.errors += 1;
        }
        if (!mapped) v.warnings += 1;
    }

    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    for (product_queries, products) |*pq, tmpl| {
        var mapped = false;
        for (tmpl.atoms, 0..) |*t, i| {
            if (t.atom_map == 0) continue;
            mapped = true;
            const seen_already = (try seen.fetchPut(a, t.atom_map, {})) != null;
            if (seen_already) v.warnings += 1;
            const in_reactants = first_by_map.get(t.atom_map);
            if (in_reactants) |ref| {
                _ = unused.swapRemove(t.atom_map);
                t.degree_changed = ref.query.pattern.degree(ref.atom) != pq.pattern.degree(@intCast(i));
            } else if (!seen_already) v.warnings += 1;
        }
        if (!mapped) v.warnings += 1;
    }
    if (unused.count() > 0) v.warnings += 1;
}

// ---------------------------------------------------------------------------
// Building products

/// Where the atoms of one reactant are in the product under construction
/// (RDKit: `ReactantProductAtomMapping`).
const Mapping = struct {
    /// Matched and present in this product.
    mapped: []bool,
    /// Matched and absent from this product.
    skipped: []bool,
    /// Product atoms of each reactant atom: more than one when the product
    /// template repeats a map number.
    react_prod: []std.ArrayList(AtomIdx),
    /// Reactant atom of each product atom, `none` when it is not from this
    /// reactant.
    prod_react: std.ArrayList(AtomIdx) = .empty,

    fn reactantOf(self: *const Mapping, p: AtomIdx) ?AtomIdx {
        if (p >= self.prod_react.items.len) return null;
        const r = self.prod_react.items[p];
        return if (r == none) null else r;
    }

    fn link(self: *Mapping, a: Allocator, r: AtomIdx, p: AtomIdx) Allocator.Error!void {
        try self.react_prod[r].append(a, p);
        if (p >= self.prod_react.items.len) try self.prod_react.appendNTimes(a, none, p + 1 - self.prod_react.items.len);
        self.prod_react.items[p] = r;
    }
};

const ProductBuilder = struct {
    scratch: Allocator,
    product: *Mol,
    tmpl: *const ProductTemplate,
    /// The atom correspondence of the last reactant added.
    last_mapping: ?Mapping = null,

    fn stereoChange(self: *const ProductBuilder, p: AtomIdx) StereoChange {
        return if (p < self.tmpl.atoms.len) self.tmpl.atoms[p].stereo else .unspecified;
    }

    /// Records where the product atoms of the last reactant added came
    /// from.
    fn recordOrigins(self: *ProductBuilder, origin: *std.ArrayList(Origin), reactant_index: u32) Allocator.Error!void {
        const mapping = self.last_mapping orelse return;
        try origin.appendNTimes(self.scratch, Origin.none, self.product.numAtoms() -| origin.items.len);
        for (mapping.react_prod, 0..) |list, r| {
            for (list.items) |p| origin.items[p] = .{ .reactant = reactant_index, .atom = @intCast(r) };
        }
    }

    /// RDKit: `addReactantAtomsAndBonds`.
    fn addReactant(self: *ProductBuilder, reactant: *const Mol, rt: *const query_mod.Pattern, match: []const AtomIdx) Allocator.Error!void {
        const a = self.scratch;
        const n = reactant.numAtoms();
        var mapping: Mapping = .{
            .mapped = try a.alloc(bool, n),
            .skipped = try a.alloc(bool, n),
            .react_prod = try a.alloc(std.ArrayList(AtomIdx), n),
        };
        @memset(mapping.mapped, false);
        @memset(mapping.skipped, false);
        for (mapping.react_prod) |*list| list.* = .empty;

        for (match, rt.atoms) |r, qa| {
            var found = false;
            if (qa.atom_map != 0) {
                for (self.tmpl.atoms, 0..) |t, p| {
                    if (t.atom_map != qa.atom_map) continue;
                    found = true;
                    try mapping.link(a, r, @intCast(p));
                }
            }
            if (found) mapping.mapped[r] = true else mapping.skipped[r] = true;
        }

        // Template bonds that only say "a bond" take the reactant's (RDKit:
        // `setReactantBondPropertiesToProduct`).
        for (self.tmpl.bonds, 0..) |t, bi| {
            if (!t.from_reactant) continue;
            const rb = mapping.reactantOf(t.begin) orelse continue;
            const re = mapping.reactantOf(t.end) orelse continue;
            const r_bond = reactant.bonds.items[reactant.bondBetween(rb, re) orelse continue];
            const p_bond = &self.product.bonds.items[bi];
            p_bond.order = r_bond.order;
            p_bond.is_aromatic = r_bond.is_aromatic;
            self.product.invalidateRings();
        }

        const visited = try a.alloc(bool, n);
        @memset(visited, false);
        var chiral_to_check: std.ArrayList(AtomIdx) = .empty;
        for (match) |r| {
            if (!mapping.mapped[r]) continue;
            for (mapping.react_prod[r].items) |p| self.inheritAtom(reactant, r, p);
            try self.addNeighbors(reactant, rt, &mapping, r, visited, &chiral_to_check);
            try self.fixMatchedCenter(reactant, &mapping, r);
        }
        self.fixCarriedCenters(reactant, &mapping, chiral_to_check.items);
        self.fixAllenes(reactant, &mapping);
        self.fixAtropisomers(reactant, &mapping);
        self.updateStereoBonds(reactant, &mapping);
        try self.copyStereoGroups(reactant, &mapping);
        self.last_mapping = mapping;
    }

    /// RDKit: `copyEnhancedStereoGroups`. An enhanced stereo group of the
    /// reactant goes to the product with those of its atoms that are there
    /// (centres, and ends of atropisomer bonds)
    /// and keep the reactant's configuration: not those that lost their
    /// mark, nor those whose configuration the template sets.
    fn copyStereoGroups(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping) Allocator.Error!void {
        var members: std.ArrayList(AtomIdx) = .empty;
        for (reactant.stereo_groups.items) |g| {
            members.clearRetainingCapacity();
            for (g.atoms) |r| {
                for (mapping.react_prod[r].items) |p| {
                    if (!self.product.hasGroupStereo(p) or self.stereoChange(p) == .create) continue;
                    try members.append(self.scratch, p);
                }
            }
            if (members.items.len > 0) try self.product.addStereoGroup(g.kind, g.id, members.items);
        }
    }

    /// RDKit: `setReactantAtomPropertiesToProduct` with
    /// `updateImplicitAtomProperties` and `checkProductChirality`.
    fn inheritAtom(self: *ProductBuilder, reactant: *const Mol, r: AtomIdx, p: AtomIdx) void {
        const src = reactant.atoms.items[r];
        const dst = &self.product.atoms.items[p];
        const t = self.tmpl.atoms[p];
        if (dst.atomic_num == 0) {
            dst.atomic_num = src.atomic_num;
            dst.is_aromatic = src.is_aromatic;
        }
        // Nothing is inherited across a change of element.
        if (dst.atomic_num == src.atomic_num) {
            if (t.charge == null) dst.formal_charge = src.formal_charge;
            if (t.isotope == null) dst.isotope = src.isotope;
            if (!t.degree_changed and t.hydrogens == null) {
                dst.explicit_hs = src.explicit_hs;
                dst.no_implicit = src.no_implicit;
            }
        }
        if (src.chiral_tag == .none) return;
        switch (t.stereo) {
            .unspecified, .create => {},
            .invert => dst.chiral_tag = src.chiral_tag.flipped(),
            .retain => dst.chiral_tag = src.chiral_tag,
            .destroy => dst.chiral_tag = .none,
        }
    }

    fn addBondLike(self: *ProductBuilder, orig: mol_mod.Bond, begin: AtomIdx, end: AtomIdx) Allocator.Error!void {
        _ = try addBond(self.product, begin, end, orig.order);
    }

    /// A bond of the reactant between atoms that are both in the product,
    /// once per copy (RDKit: `addMissingProductBonds`).
    fn addMissingBonds(self: *ProductBuilder, mapping: *const Mapping, orig: mol_mod.Bond) Allocator.Error!void {
        const begins = mapping.react_prod[orig.begin].items;
        const ends = mapping.react_prod[orig.end].items;
        for (0..@min(begins.len, ends.len)) |i| {
            if (begins[i] == ends[i] or self.product.bondBetween(begins[i], ends[i]) != null) continue;
            try self.addBondLike(orig, begins[i], ends[i]);
        }
    }

    fn templateBonded(rt: *const query_mod.Pattern, map_a: u32, map_b: u32) bool {
        for (rt.bonds) |qb| {
            const x = rt.atoms[qb.begin].atom_map;
            const y = rt.atoms[qb.end].atom_map;
            if ((x == map_a and y == map_b) or (x == map_b and y == map_a)) return true;
        }
        return false;
    }

    /// Carries over everything that hangs on a mapped atom (RDKit:
    /// `addReactantNeighborsToProduct`).
    fn addNeighbors(
        self: *ProductBuilder,
        reactant: *const Mol,
        rt: *const query_mod.Pattern,
        mapping: *Mapping,
        start: AtomIdx,
        visited: []bool,
        chiral_to_check: *std.ArrayList(AtomIdx),
    ) Allocator.Error!void {
        const a = self.scratch;
        var queue: std.ArrayList(AtomIdx) = .empty;
        try queue.append(a, start);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const cur = queue.items[head];
            visited[cur] = true;
            for (reactant.bondsOf(cur)) |rbi| {
                const orig = reactant.bonds.items[rbi];
                const nbr = orig.other(cur);
                if (visited[nbr] or mapping.skipped[nbr]) continue;
                if (mapping.mapped[nbr]) {
                    if (!mapping.mapped[cur]) {
                        try self.addMissingBonds(mapping, orig);
                        continue;
                    }
                    // Two matched atoms bonded in the reactant: the bond
                    // stays unless the reactant template mentions it, in
                    // which case leaving it out of the product breaks it.
                    const pb = mapping.react_prod[cur].items[0];
                    const pe = mapping.react_prod[nbr].items[0];
                    if (self.product.bondBetween(pb, pe) != null) continue;
                    if (!templateBonded(rt, self.tmpl.atoms[pb].atom_map, self.tmpl.atoms[pe].atom_map)) {
                        try self.addMissingBonds(mapping, orig);
                    }
                } else if (mapping.react_prod[nbr].items.len > 0) {
                    try self.addMissingBonds(mapping, orig);
                } else {
                    // The copies of `cur` each get their own copy of `nbr`.
                    const copies = try a.dupe(AtomIdx, mapping.react_prod[cur].items);
                    for (copies) |p_cur| {
                        var copy = reactant.atoms.items[nbr];
                        // Its bond list is rebuilt in another order.
                        copy.nontet = .none;
                        const p_new = try self.product.addAtom(copy);
                        try mapping.link(a, nbr, p_new);
                        if (orig.begin == cur) {
                            try self.addBondLike(orig, p_cur, p_new);
                        } else {
                            try self.addBondLike(orig, p_new, p_cur);
                        }
                    }
                    try queue.append(a, nbr);
                    if (reactant.atoms.items[nbr].chiral_tag != .none) try chiral_to_check.append(a, nbr);
                }
            }
        }
    }

    /// Stands for the position of an implicit hydrogen or lone pair.
    const vacant: i64 = -2;

    /// A matched centre whose configuration the reaction keeps or inverts:
    /// express it relative to the product atom's bonds (RDKit:
    /// `checkAndCorrectChiralityOfMatchingAtomsInProduct`).
    fn fixMatchedCenter(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping, r: AtomIdx) Allocator.Error!void {
        const a = self.scratch;
        const src = reactant.atoms.items[r];
        if (src.chiral_tag == .none) return;
        const r_bonds = reactant.bondsOf(r);
        for (mapping.react_prod[r].items) |p| {
            const change = self.stereoChange(p);
            if (change == .destroy or change == .create) continue;
            const p_bonds = self.product.bondsOf(p);
            const rd = r_bonds.len;
            const pd = p_bonds.len;
            if (rd < 3 or pd < 3 or @max(rd, pd) - @min(rd, pd) > 1) continue;

            var r_order: std.ArrayList(i64) = .empty;
            for (r_bonds) |bi| try r_order.append(a, bi);
            var p_order: std.ArrayList(i64) = .empty;
            var unknown: usize = 0;
            for (p_bonds) |bi| {
                const p_nbr = self.product.neighbor(p, bi);
                const r_bond: ?BondIdx = if (mapping.reactantOf(p_nbr)) |r_nbr| reactant.bondBetween(r, r_nbr) else null;
                if (r_bond) |rb| {
                    try p_order.append(a, rb);
                } else {
                    unknown += 1;
                    // Two bonds that correspond to nothing in the reactant:
                    // no way to tell.
                    if (unknown > 1) break;
                    try p_order.append(a, -1);
                }
            }
            if (unknown == 1) {
                const slot = std.mem.indexOfScalar(i64, p_order.items, -1).?;
                if (rd == pd) {
                    // The new bond takes the place of the one that went.
                    for (r_order.items) |rb| {
                        if (std.mem.indexOfScalar(i64, p_order.items, rb) == null) {
                            p_order.items[slot] = rb;
                            break;
                        }
                    }
                    unknown = 0;
                } else if (pd > rd) {
                    // The new bond takes the place of the hydrogen (or lone
                    // pair), which comes after the reactant atom's bonds.
                    // RDKit drops the new bond from the comparison instead,
                    // so that its result depends on where the product
                    // template mentions the new neighbour.
                    p_order.items[slot] = vacant;
                    try r_order.append(a, vacant);
                    unknown = 0;
                }
            }
            if (unknown != 0) continue;
            if (rd > pd) {
                // A bond went and nothing came: a hydrogen takes its place,
                // after the product atom's bonds. RDKit drops the lost bond
                // from the comparison, so that its result depends on where
                // that bond was in the reactant atom's list.
                for (r_order.items) |*rb| {
                    if (std.mem.indexOfScalar(i64, p_order.items, rb.*) == null) rb.* = vacant;
                }
                try p_order.append(a, vacant);
            }
            const dst = &self.product.atoms.items[p];
            dst.chiral_tag = src.chiral_tag;
            var invert = if (countSwaps(r_order.items, p_order.items)) |swaps| swaps % 2 == 1 else false;
            if (change == .invert) invert = !invert;
            if (invert) dst.chiral_tag = dst.chiral_tag.flipped();
        }
    }

    /// Centres that were carried over: their bonds may be in a different
    /// order now (RDKit: `checkAndCorrectChiralityOfProduct`).
    fn fixCarriedCenters(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping, atoms: []const AtomIdx) void {
        for (atoms) |r| {
            const r_bonds = reactant.bondsOf(r);
            for (mapping.react_prod[r].items, 0..) |p, copy| {
                const dst = &self.product.atoms.items[p];
                const p_bonds = self.product.bondsOf(p);
                if (r_bonds.len != p_bonds.len or r_bonds.len > 8) {
                    dst.chiral_tag = .none;
                    continue;
                }
                // Product bonds in the reactant's order.
                var want: [8]i64 = undefined;
                var have: [8]i64 = undefined;
                var ok = true;
                for (r_bonds, 0..) |rbi, k| {
                    const copies = mapping.react_prod[reactant.neighbor(r, rbi)].items;
                    const pb = if (copy < copies.len) self.product.bondBetween(p, copies[copy]) else null;
                    if (pb) |bi| want[k] = bi else ok = false;
                    have[k] = p_bonds[k];
                }
                const swaps = if (ok) countSwaps(want[0..r_bonds.len], have[0..r_bonds.len]) else null;
                if (swaps) |s| {
                    if (s % 2 == 1) dst.chiral_tag = dst.chiral_tag.flipped();
                } else dst.chiral_tag = .none;
            }
        }
    }

    /// Deliberately not RDKit, which has no allene stereo: the mark of an
    /// allene refers to the bond lists of its terminals, which the product
    /// may hold in another order. It is expressed again relative to the
    /// product's (`allene.carriedTag`). A substituent of a terminal that the
    /// template replaces (or a hydrogen it replaces) leaves its place to the
    /// new one, as for a tetrahedral centre; the mark is dropped when the
    /// terminal keeps neither of the reactant's substituents.
    fn fixAllenes(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping) void {
        for (reactant.atoms.items, 0..) |ra, ri| {
            const r: AtomIdx = @intCast(ri);
            if (ra.chiral_tag == .none or reactant.degree(r) != 2) continue;
            const rx = allene.find(reactant, r) orelse continue;
            for (mapping.react_prod[r].items, 0..) |p, copy| {
                const change = self.stereoChange(p);
                if (change == .create) continue;
                const dst = &self.product.atoms.items[p];
                dst.chiral_tag = .none;
                if (change == .destroy) continue;
                var tag = self.carriedAlleneTag(mapping, rx, ra.chiral_tag, p, copy) orelse continue;
                if (change == .invert) tag = tag.flipped();
                dst.chiral_tag = tag;
            }
        }
    }

    fn carriedAlleneTag(self: *const ProductBuilder, mapping: *const Mapping, rx: allene.Axis, tag: ChiralTag, p: AtomIdx, copy: usize) ?ChiralTag {
        const Map = struct {
            mapping: *const Mapping,
            copy: usize,
            pub fn of(m: @This(), x: AtomIdx) ?AtomIdx {
                if (x == allene.implicit) return allene.implicit;
                const copies = m.mapping.react_prod[x].items;
                if (m.copy < copies.len) return copies[m.copy];
                return if (copies.len == 1) copies[0] else null;
            }
        };
        const map: Map = .{ .mapping = mapping, .copy = copy };
        return allene.carriedTag(rx, tag, self.product, p, map, true);
    }

    /// Deliberately not RDKit, which copies the mark of a reactant bond as
    /// it is although it refers to the lowest-numbered neighbours, which
    /// the product numbers differently: the mark of an atropisomer bond
    /// whose two atoms are in the product is expressed again relative to
    /// the product's bond lists (`atrop.carriedMark`). A substituent the
    /// template replaces leaves its place to the new one; the mark is
    /// dropped when an end keeps neither of the reactant's substituents.
    fn fixAtropisomers(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping) void {
        if (!atrop.hasAny(reactant)) return;
        const Map = struct {
            mapping: *const Mapping,
            copy: usize,
            pub fn of(m: @This(), x: AtomIdx) ?AtomIdx {
                const copies = m.mapping.react_prod[x].items;
                if (m.copy < copies.len) return copies[m.copy];
                return if (copies.len == 1) copies[0] else null;
            }
        };
        for (reactant.bonds.items, 0..) |rb, rbi| {
            if (rb.atrop == .none) continue;
            const n_copies = @max(mapping.react_prod[rb.begin].items.len, mapping.react_prod[rb.end].items.len);
            for (0..n_copies) |copy| {
                const map: Map = .{ .mapping = mapping, .copy = copy };
                const pb = map.of(rb.begin) orelse continue;
                const pe = map.of(rb.end) orelse continue;
                const bi = self.product.bondBetween(pb, pe) orelse continue;
                const mark = atrop.carriedMark(reactant, @intCast(rbi), rb.atrop, self.product, map) orelse .none;
                self.product.bonds.items[bi].atrop = mark;
            }
        }
    }

    /// RDKit: `Chirality::getNeighboringDirectedBond`.
    fn directedBond(self: *const ProductBuilder, atom: AtomIdx) ?BondIdx {
        for (self.product.bondsOf(atom)) |bi| {
            const b = self.product.bonds.items[bi];
            if (b.order != .double and b.dir != .none) return bi;
        }
        return null;
    }

    /// RDKit: `updateStereoBonds`.
    fn updateStereoBonds(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping) void {
        const product = self.product;
        for (product.bonds.items, 0..) |*pb, bi| {
            if (pb.order != .double) continue;
            // Deliberately not RDKit, which only does this while it adds
            // the first reactant: a bond that comes from a later one keeps
            // the reactant's configuration there, so that the outcome
            // depends on the order of the reactant templates.
            if (bi < self.tmpl.bonds.len and self.tmpl.bonds[bi].unknown_stereo) {
                pb.stereo = .none;
                continue;
            }
            const start_dir = self.directedBond(pb.begin);
            const end_dir = self.directedBond(pb.end);
            if (start_dir != null and end_dir != null) {
                // RDKit: `translateProductStereoBondDirections`.
                const s = product.bonds.items[start_dir.?];
                const e = product.bonds.items[end_dir.?];
                var same = s.dir == e.dir;
                if (s.begin == pb.begin) same = !same;
                if (e.begin != pb.end) same = !same;
                pb.stereo = if (same) .trans else .cis;
                pb.stereo_atoms = .{ s.other(pb.begin), e.other(pb.end) };
                continue;
            }
            const rb_begin = mapping.reactantOf(pb.begin) orelse continue;
            const rb_end = mapping.reactantOf(pb.end) orelse continue;
            const r_bond = reactant.bonds.items[reactant.bondBetween(rb_begin, rb_end) orelse continue];
            if (r_bond.order != .double or r_bond.stereo == .none) continue;
            self.forwardBondStereo(reactant, mapping, pb, r_bond, rb_begin);
        }
    }

    const Anchor = struct { atom: AtomIdx, swapped: bool };

    /// The copy of a reactant atom that is a substituent of `p_end`. A
    /// neighbour that the reaction has double-bonded to it (a cumulene now)
    /// is on the axis, not on a side.
    fn bondedCopy(self: *const ProductBuilder, mapping: *const Mapping, p_end: AtomIdx, r_atom: AtomIdx) ?AtomIdx {
        for (mapping.react_prod[r_atom].items) |c| {
            const bi = self.product.bondBetween(p_end, c) orelse continue;
            switch (self.product.bonds.items[bi].order) {
                .single, .aromatic => return c,
                else => {},
            }
        }
        return null;
    }

    /// The product atom that serves as the reference neighbour on one end
    /// of a double bond: the reactant's reference if it is still attached,
    /// else the other substituent on that end, which is on the opposite
    /// side (RDKit: `StereoBondEndCap`).
    ///
    /// Deliberately not RDKit, which gives up when the reference is in the
    /// product but no longer attached, even if the other substituent is:
    /// whether stereo survives then depends on which of the two happened
    /// to be the reference.
    fn anchorFor(self: *const ProductBuilder, reactant: *const Mol, mapping: *const Mapping, p_end: AtomIdx, r_end: AtomIdx, r_other_end: AtomIdx, ref: AtomIdx) ?Anchor {
        if (self.bondedCopy(mapping, p_end, ref)) |c| return .{ .atom = c, .swapped = false };
        for (reactant.bondsOf(r_end)) |bi| {
            const nbr = reactant.neighbor(r_end, bi);
            if (nbr == r_other_end or nbr == ref) continue;
            if (self.bondedCopy(mapping, p_end, nbr)) |c| return .{ .atom = c, .swapped = true };
        }
        return null;
    }

    /// RDKit: `forwardReactantBondStereo`.
    fn forwardBondStereo(self: *ProductBuilder, reactant: *const Mol, mapping: *const Mapping, pb: *mol_mod.Bond, r_bond: mol_mod.Bond, rb_begin: AtomIdx) void {
        // The product bond may run the other way.
        const forward = rb_begin == r_bond.begin;
        const r_start = if (forward) r_bond.begin else r_bond.end;
        const r_end = if (forward) r_bond.end else r_bond.begin;
        const ref_start = r_bond.stereo_atoms[if (forward) 0 else 1];
        const ref_end = r_bond.stereo_atoms[if (forward) 1 else 0];
        const start = self.anchorFor(reactant, mapping, pb.begin, r_start, r_end, ref_start) orelse return;
        const end = self.anchorFor(reactant, mapping, pb.end, r_end, r_start, ref_end) orelse return;
        pb.stereo_atoms = .{ start.atom, end.atom };
        const flip = start.swapped != end.swapped;
        pb.stereo = if ((r_bond.stereo == .cis) != flip) .cis else .trans;
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const zchem_root = @import("root.zig");
const smiles_writer = @import("smiles_writer.zig");

fn lessThanString(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.lessThan(u8, lhs, rhs);
}

/// Runs a reaction on reactant SMILES and returns the sanitized product
/// sets as sorted lines, the products of a set joined by " + "; a product
/// that fails sanitization is written `!`.
fn runSmiles(arena: Allocator, rxn_text: []const u8, reactant_smiles: []const []const u8) ![]const []const u8 {
    var rxn = try Reaction.parse(testing.allocator, rxn_text, null);
    defer rxn.deinit();
    const mols = try arena.alloc(Mol, reactant_smiles.len);
    const ptrs = try arena.alloc(*Mol, reactant_smiles.len);
    for (reactant_smiles, mols, ptrs) |s, *m, *p| {
        m.* = try zchem_root.parseSmiles(arena, s, .{});
        p.* = m;
    }
    var sets = try rxn.runReactants(testing.allocator, ptrs, .{});
    defer sets.deinit();
    const lines = try arena.alloc([]const u8, sets.len());
    for (lines, 0..) |*line, i| {
        var text: std.ArrayList(u8) = .empty;
        for (sets.get(i), 0..) |*m, k| {
            if (k > 0) try text.appendSlice(arena, " + ");
            if (sanitizeProduct(arena, m)) |_| {
                try text.appendSlice(arena, try smiles_writer.write(arena, m, .{}));
            } else |err| switch (err) {
                error.OutOfMemory => return err,
                else => try text.append(arena, '!'),
            }
        }
        line.* = text.items;
    }
    std.mem.sort([]const u8, lines, {}, lessThanString);
    return lines;
}

/// Canonical form of expected products, written like the output of
/// `runSmiles`.
fn canonicalLines(arena: Allocator, expected: []const []const u8) ![]const []const u8 {
    const lines = try arena.alloc([]const u8, expected.len);
    for (expected, lines) |text, *line| {
        var out: std.ArrayList(u8) = .empty;
        var it = std.mem.splitSequence(u8, text, " + ");
        var first = true;
        while (it.next()) |smi| {
            if (!first) try out.appendSlice(arena, " + ");
            first = false;
            if (std.mem.eql(u8, smi, "!")) {
                try out.append(arena, '!');
                continue;
            }
            var m = try zchem_root.parseSmiles(arena, smi, .{});
            try out.appendSlice(arena, try smiles_writer.write(arena, &m, .{}));
        }
        line.* = out.items;
    }
    std.mem.sort([]const u8, lines, {}, lessThanString);
    return lines;
}

fn expectProducts(rxn_text: []const u8, reactants: []const []const u8, expected: []const []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try runSmiles(a, rxn_text, reactants);
    const want = try canonicalLines(a, expected);
    errdefer {
        std.debug.print("reaction {s}\n", .{rxn_text});
        for (got) |line| std.debug.print("  got  {s}\n", .{line});
        for (want) |line| std.debug.print("  want {s}\n", .{line});
    }
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

fn expectInvalid(text: []const u8) !void {
    try testing.expectError(error.InvalidReaction, Reaction.parse(testing.allocator, text, null));
}

test "allene marks follow the terminals' new bond order" {
    // The terminal next to the acid gets its bonds in another order in the
    // product; the configuration stays.
    try expectProducts("[C:1](=O)[OH]>>[C:1](=O)OC", &.{"C[C@H](O)C=[C@]=CC(=O)O"}, &.{"C[C@H](O)C=[C@]=CC(=O)OC"});
    try expectProducts("[C:1](=O)[OH]>>[C:1](=O)OC", &.{"OC(=O)C(C)=[C@]=CC"}, &.{"COC(=O)C(C)=[C@]=CC"});
    // A substituent of a terminal replaced by the template: the new one
    // takes its place (BRICS and RECAP cut this way).
    try expectProducts("[CX3:1][OH]>>[C:1]N", &.{"OC(C)=[C@]=CC"}, &.{"NC(C)=[C@]=CC"});
    try expectProducts("[CX3:1][OH]>>[C:1]N", &.{"OC(C)=[C@@]=CC"}, &.{"NC(C)=[C@@]=CC"});
    try expectProducts("[CX3:1][OH]>>[C:1]", &.{"CC(O)=[C@]=CC"}, &.{"CC=[C@]=CC"});
    try expectProducts("[CX3:1][OH]>>[C:1]", &.{"OC(C)=[C@]=CC"}, &.{"CC=[C@@]=CC"});
}

test "parse: reactants, agents and products" {
    var rxn = try Reaction.parse(testing.allocator, "[C:1](=[O:2])O.[N:3]>CN.[Pt]>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    try testing.expectEqual(@as(usize, 2), rxn.numReactants());
    try testing.expectEqual(@as(usize, 1), rxn.numProducts());
    try testing.expectEqual(@as(usize, 2), rxn.num_agents);
    try testing.expectEqual(@as(u32, 0), rxn.validation.errors);
    try testing.expectEqual(@as(u32, 0), rxn.validation.warnings);
    const atoms = rxn.products[0].atoms;
    try testing.expectEqual(@as(u8, 6), atoms[0].atomic_num);
    try testing.expectEqual(@as(u32, 3), atoms[2].atom_map);
    // The acid carbon and the nitrogen change their number of bonds.
    try testing.expect(!atoms[0].degree_changed);
    try testing.expect(atoms[2].degree_changed);
    try testing.expectEqual(BondOrder.double, rxn.products[0].bonds[0].order);
}

test "parse: whitespace, names and grouped components" {
    var rxn = try Reaction.parse(testing.allocator, "  ([C:1]=[C:2]. [C:3]=[C:4]) >> [C:1]1[C:2][C:3][C:4]1 metathesis", null);
    defer rxn.deinit();
    try testing.expectEqual(@as(usize, 1), rxn.numReactants());
    try testing.expectEqual(@as(u32, 4), rxn.reactants[0].numAtoms());
    try testing.expectEqual(@as(usize, 1), rxn.numProducts());

    // A dative bond is not a reaction arrow.
    var dative = try Reaction.parse(testing.allocator, "[N:1]->[Cu:2]>>[N:1].[Cu:2]", null);
    defer dative.deinit();
    try testing.expectEqual(@as(usize, 2), dative.numProducts());
}

test "parse: errors" {
    try expectInvalid("CC");
    try expectInvalid("CC>CC");
    try expectInvalid("C>>C>>C");
    try expectInvalid("[C:1]>>[Qq:1]");
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidReaction, Reaction.parse(testing.allocator, "[C:1]>>[C:1](", &diag));
    try testing.expect(diag.pos >= 7);
}

test "validation: errors and warnings" {
    // A map number twice among the reactants cannot be run.
    var dup = try Reaction.parse(testing.allocator, "[C:1][C:1]>>[C:1]", null);
    defer dup.deinit();
    try testing.expectEqual(@as(u32, 1), dup.validation.errors);
    var m = try zchem_root.parseSmiles(testing.allocator, "CC", .{});
    defer m.deinit();
    try testing.expectError(error.InvalidReaction, dup.runReactants(testing.allocator, &.{&m}, .{}));

    var none_left = try Reaction.parse(testing.allocator, ">>[C:1]", null);
    defer none_left.deinit();
    try testing.expectEqual(@as(u32, 1), none_left.validation.errors);

    // Unmapped reactant, product number missing from the reactants, a
    // reactant number missing from the products.
    var warn = try Reaction.parse(testing.allocator, "[C:1][O:2].N>>[C:1][N:3]", null);
    defer warn.deinit();
    try testing.expectEqual(@as(u32, 0), warn.validation.errors);
    try testing.expectEqual(@as(u32, 3), warn.validation.warnings);

    var conflict = try Reaction.parse(testing.allocator, "[N:1]>>[N+,N-:1]", null);
    defer conflict.deinit();
    try testing.expectEqual(@as(u32, 1), conflict.validation.warnings);

    var wrong = try Reaction.parse(testing.allocator, "[C:1].[N:2]>>[C:1][N:2]", null);
    defer wrong.deinit();
    try testing.expectError(error.ReactantCountMismatch, wrong.runReactants(testing.allocator, &.{&m}, .{}));
}

test "product atom fields follow the first primitive" {
    var rxn = try Reaction.parse(testing.allocator, "[*:1][*:2][*:3][*:4][*:5][*:6][*:7]>>[C,N:1][!C:2][#6:3][c:4][13CH2+:5][D2C:6][N;!H0:7]", null);
    defer rxn.deinit();
    const atoms = rxn.products[0].atoms;
    try testing.expectEqual(@as(u8, 0), atoms[0].atomic_num);
    try testing.expectEqual(@as(u8, 0), atoms[1].atomic_num);
    try testing.expectEqual(@as(u8, 6), atoms[2].atomic_num);
    try testing.expect(!atoms[2].is_aromatic);
    try testing.expect(atoms[3].is_aromatic);
    try testing.expectEqual(@as(u8, 6), atoms[4].atomic_num);
    try testing.expectEqual(@as(?u16, 13), atoms[4].isotope);
    try testing.expectEqual(@as(?u8, 2), atoms[4].hydrogens);
    try testing.expectEqual(@as(?i8, 1), atoms[4].charge);
    try testing.expectEqual(@as(u8, 0), atoms[5].atomic_num);
    // Negation is ignored when the written values are collected.
    try testing.expectEqual(@as(?u8, 0), atoms[6].hydrogens);
}

test "a mapped atom keeps charge, isotope, hydrogens and radicals unless the template says otherwise" {
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"CCO"}, &.{"CCF"});
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C[13CH2]O"}, &.{"C[13CH2]F"});
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C[CH-]O"}, &.{"C[CH-]F"});
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C[CH]O"}, &.{"C[CH]F"});
    // Written in the template: charge, hydrogen count, isotope.
    try expectProducts("[C:1][OH:2]>>[C:1][O-:2]", &.{"CCO"}, &.{"CC[O-]"});
    try expectProducts("[NH3+:1]>>[NH2+0:1]", &.{"C[NH3+]"}, &.{"CN"});
    try expectProducts("[C:1]=[O:2]>>[CH2:1][OH:2]", &.{"CC=O"}, &.{"CCO"});
    try expectProducts("[CH3:1]>>[13CH3:1]", &.{"CCO"}, &.{"[13CH3]CO"});
    try expectProducts("[13C:1]>>[0C:1]", &.{"[13CH3]CO"}, &.{"CCO"});
    try expectProducts("[13C:1]>>[C:1]", &.{"[13CH3]CO"}, &.{"[13CH3]CO"});
    // The hydrogen count of the reactant is kept while the number of bonds
    // in the two templates is the same: the neutral nitrogen keeps three
    // hydrogens and the carbon its one, and neither product is a molecule.
    try expectProducts("[N+:1]>>[N+0:1]", &.{"C[NH3+]"}, &.{"!"});
    try expectProducts("[C@:1][OH:2]>>[C:1]=[O:2]", &.{"C[C@H](O)CC"}, &.{"!"});
    // With a different number of bonds the valence model decides.
    try expectProducts("[C:1][C:2][OH]>>[C:1]=[C:2]", &.{"CCO"}, &.{"C=C"});
    try expectProducts("[nH:1]>>[n:1]C", &.{"c1cc[nH]c1"}, &.{"Cn1cccc1"});
}

test "element and aromaticity come from the template unless it names no single element" {
    try expectProducts("[O:1]=[C:2]>>[S:1]=[C:2]", &.{"CC(C)=O"}, &.{"CC(C)=S"});
    // Nothing is inherited across a change of element.
    try expectProducts("[C:1][O-:2]>>[C:1][S:2]", &.{"CC[O-]"}, &.{"CCS"});
    try expectProducts("[C,N:1][OH]>>[*:1]F", &.{"CCO"}, &.{"CCF"});
    try expectProducts("[C,N:1][OH]>>[*:1]F", &.{"CNO"}, &.{"CNF"});
    try expectProducts("[*:1][Cl:2]>>[*:1][Br:2]", &.{"c1ccccc1Cl"}, &.{"Brc1ccccc1"});
    // `[#6]` is not aromatic, but the ring bonds that are carried over
    // make the atom aromatic again.
    try expectProducts("[#6:1][OH]>>[#6:1]F", &.{"Oc1ccccc1"}, &.{"Fc1ccccc1"});
    try expectProducts("[n:1]>>[n+:1][O-]", &.{"c1ccncc1"}, &.{"[O-][n+]1ccccc1"});
}

test "unmapped product atoms are created" {
    try expectProducts("[C:1][OH]>>[C:1]Cl.O", &.{"CCO"}, &.{"CCCl + O"});
    try expectProducts("[C:1]=[O:2]>>[C:1]([H])[O:2][H]", &.{"CC=O"}, &.{"CCO"});
    try expectProducts("CC(=O)O.OCC>>CC(=O)OCC.O", &.{ "CC(=O)O", "CCO" }, &.{"CCOC(C)=O + O"});
}

test "bonds between mapped atoms are the template's" {
    try expectProducts("[C:1]~[C:2][OH]>>[C:1]~[C:2]F", &.{"C=CO"}, &.{"C=CF"});
    try expectProducts("[C:1]~[C:2][OH]>>[C:1]~[C:2]F", &.{"CCO"}, &.{"CCF"});
    try expectProducts("[C:1]=[C:2][C:3]=[O:4]>>[C:1][C:2]=[C:3][O:4]", &.{"C=CC=O"}, &.{"CC=CO"});
    // Unwritten between aromatic template atoms: aromatic, here a ring
    // bond that cannot be, so it ends up single either way.
    try expectProducts("[c:1][Cl,Br,I].[c:2][B](O)O>>[c:1][c:2]", &.{ "Brc1ccccc1", "OB(O)c1ccncc1" }, &.{ "c1ccc(cc1)-c1ccncc1", "c1ccc(cc1)-c1ccncc1" });
    try expectProducts("[c:1][Cl,Br,I].[c:2][B](O)O>>[c:1]-[c:2]", &.{ "Brc1ccccc1", "OB(O)c1ccncc1" }, &.{ "c1ccc(cc1)-c1ccncc1", "c1ccc(cc1)-c1ccncc1" });
    try expectProducts("[N:1]->[*:2]>>[N:1].[*:2]", &.{"N->[Cu]"}, &.{"N + [Cu]"});
    try expectProducts("[C:1]#[CH:2].[N:3]=[N+:4]=[N-:5]>>[C:1]1=[CH:2][N:3][N+0:4]=[N+0:5]1", &.{ "CC#C", "CN=[N+]=[N-]" }, &.{"Cc1cn(C)nn1"});
}

test "a bond between matched atoms stays unless the reactant template mentions it" {
    // Both atoms matched, the bond between them not part of the template.
    try expectProducts("([C:1].[C:2])>>([C:1].[C:2])", &.{"CC"}, &.{ "CC", "CC" });
    try expectProducts("([C:1].[O:2])>>([C:1].[O:2])", &.{"C1CO1"}, &.{ "C1CO1", "C1CO1" });
    // Mentioned and left out of the product: broken.
    try expectProducts("[C:1][C:2]>>([C:1].[C:2])", &.{"CC"}, &.{ "C.C", "C.C" });
    try expectProducts("[C:1][O:2]>>([C:1].[O:2])", &.{"C1CO1"}, &.{ "CCO", "CCO" });
    // An atom is only carried into the products its neighbours are in.
    try expectProducts("[C:1][C:2]>>[C:1].[C:2]", &.{"CC"}, &.{ "C + C", "C + C" });
}

test "matched atoms that are not in the product are deleted" {
    try expectProducts("[C:1](=[O:2])O[CH3]>>[C:1](=[O:2])[OH]", &.{"CC(=O)OC"}, &.{"CC(=O)O"});
    try expectProducts("[C:1]C(=O)[OH]>>[C:1]", &.{"CCC(=O)O"}, &.{"CC"});
    // Six mappings of the tert-butyl group, one product.
    try expectProducts("[N:1]C(=O)OC(C)(C)C>>[N:1]", &.{"CC(C)(C)OC(=O)NCC"}, &.{ "CCN", "CCN", "CCN", "CCN", "CCN", "CCN" });
    // What hangs only on a deleted atom goes with it; what is also
    // attached elsewhere stays.
    try expectProducts("[C:1][O:2]>>[C:1]", &.{"CCOCC(C)C"}, &.{ "CC", "CC(C)C" });
    try expectProducts("[C:1][O:2]>>[C:1]", &.{"CC1CO1"}, &.{ "CCC", "CCC" });
}

test "rings are closed and opened" {
    try expectProducts("([C:1](=[O:2])[OH].[OH:3][C:4])>>[C:1](=[O:2])[O:3][C:4]", &.{"OCCCC(=O)O"}, &.{"O=C1CCCO1"});
    try expectProducts("[C;R:1](=[O:2])[O;R:3][C:4]>>([C:1](=[O:2])O.[O:3][C:4])", &.{"O=C1CCCO1"}, &.{"O=C(O)CCCO"});
    try expectProducts("[C:1]=[C:2]>>[C:1]1[C:2]O1", &.{"CC=C"}, &.{ "CC1CO1", "CC1CO1" });
    try expectProducts("[C:1]1[C:2][O:3]1>>[C:1](O)[C:2][O:3]", &.{"CC1CO1"}, &.{ "CC(O)CO", "CC(O)CO" });
    try expectProducts(
        "[C:1]=[C:2].[C:3]=[C:4][C:5]=[C:6]>>[C:1]1[C:2][C:3][C:4]=[C:5][C:6]1",
        &.{ "ClC=C", "BrC=CC=C" },
        &.{ "ClC1CC=CC(Br)C1", "ClC1CC=CC(Br)C1", "ClC1CCC=CC1Br", "ClC1CCC=CC1Br" },
    );
    try expectProducts("[C:1]1[C:2][C:3][C:4]=[C:5][C:6]1>>[C:1]=[C:2].[C:3]=[C:4][C:5]=[C:6]", &.{"C1CC=CCC1"}, &.{ "C=C + C=CC=C", "C=C + C=CC=C" });
}

test "every combination of matches gives a product set" {
    try expectProducts(
        "[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]",
        &.{ "OC(=O)CC(=O)O", "NCCN" },
        &.{ "NCCNC(=O)CC(=O)O", "NCCNC(=O)CC(=O)O", "NCCNC(=O)CC(=O)O", "NCCNC(=O)CC(=O)O" },
    );
    try expectProducts("[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]", &.{ "CC(=O)O", "NCC(C)N" }, &.{ "CC(=O)NC(C)CN", "CC(=O)NCC(C)N" });
    try expectProducts("[C:1]=O.[N;H2:2].[C-:3]#[N+:4]>>[C:1]([N:2])[C:3]=[N:4]", &.{ "CC=O", "NC", "[C-]#[N+]C" }, &.{"CNC(C)[C-]=[N+]C"});
    // A reactant that does not match: nothing.
    try expectProducts("[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]", &.{ "CC(=O)O", "CN(C)C" }, &.{});
    // A map number used twice in the products copies the atom and
    // everything that hangs on it.
    try expectProducts("[C:1][OH:2]>>[C:1][O:2].[C:1]F", &.{"CCO"}, &.{"CCO + CCF"});
    try expectProducts("[C:1][Cl:2]>>[C:1][O][C:1]", &.{"CCCl"}, &.{"CCOCC"});
}

test "the first reactant varies slowest" {
    const a = testing.allocator;
    var rxn = try Reaction.parse(a, "[C:1][OH].[N:2][F,Cl:3]>>[C:1][N:2].[*:3]", null);
    defer rxn.deinit();
    var diol = try zchem_root.parseSmiles(a, "OCCCCO", .{});
    defer diol.deinit();
    var amine = try zchem_root.parseSmiles(a, "FNCCNCl", .{});
    defer amine.deinit();
    var sets = try rxn.runReactants(a, &.{ &diol, &amine }, .{});
    defer sets.deinit();
    try testing.expectEqual(@as(usize, 4), sets.len());
    try testing.expectEqual(@as(usize, 2), sets.width);
    // The halide tells which match of the second reactant a set is from:
    // it alternates while the first reactant's match stays.
    var halides: [4]u8 = undefined;
    for (&halides, 0..) |*h, i| h.* = sets.get(i)[1].atoms.items[0].atomic_num;
    try testing.expectEqualSlices(u8, &.{ 9, 17, 9, 17 }, &halides);

    var limited = try rxn.runReactants(a, &.{ &diol, &amine }, .{ .max_products = 3 });
    defer limited.deinit();
    try testing.expectEqual(@as(usize, 3), limited.len());
}

test "products are not sanitized, and say so" {
    const a = testing.allocator;
    var rxn = try Reaction.parse(a, "[c:1][OH]>>[c:1]F", null);
    defer rxn.deinit();
    var phenol = try zchem_root.parseSmiles(a, "Oc1ccccc1[C@H](C)N", .{});
    defer phenol.deinit();
    var sets = try rxn.runReactants(a, &.{&phenol}, .{});
    defer sets.deinit();
    const product = &sets.get(0)[0];
    // Template atoms first, then what was carried over.
    try testing.expectEqual(@as(u8, 6), product.atoms.items[0].atomic_num);
    try testing.expectEqual(@as(u8, 9), product.atoms.items[1].atomic_num);
    try testing.expect(product.atoms.items[0].is_aromatic);
    try testing.expectEqual(@as(u32, 10), product.numAtoms());
    var n_aromatic_bonds: usize = 0;
    for (product.bonds.items) |bond| n_aromatic_bonds += @intFromBool(bond.order == .aromatic);
    try testing.expectEqual(@as(usize, 6), n_aromatic_bonds);

    var ok: [1]bool = undefined;
    try testing.expectEqual(@as(usize, 0), try sanitizeProducts(a, &sets, &ok));
    try testing.expect(ok[0]);
    const smiles = try smiles_writer.write(a, product, .{});
    defer a.free(smiles);
    try testing.expectEqualStrings("C[C@H](N)c1ccccc1F", smiles);
}

test "runReactant uses one reactant and leaves the others as the template has them" {
    const a = testing.allocator;
    var rxn = try Reaction.parse(a, "[C:1](=[O:2])[OH].[N:3]>>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    var acid = try zchem_root.parseSmiles(a, "CC(=O)O", .{});
    defer acid.deinit();
    var sets = try rxn.runReactant(a, &acid, 0, .{});
    defer sets.deinit();
    try testing.expectEqual(@as(usize, 1), sets.len());
    const product = &sets.get(0)[0];
    try sanitizeProduct(a, product);
    const smiles = try smiles_writer.write(a, product, .{});
    defer a.free(smiles);
    try testing.expectEqualStrings("CC(N)=O", smiles);
    try testing.expectError(error.ReactantCountMismatch, rxn.runReactant(a, &acid, 2, .{}));
}

test "tetrahedral centres: untouched, inverted, retained, destroyed" {
    // Outside the match, and matched without a mark in either template.
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"N[C@@H](CO)C(=O)O"}, &.{ "N[C@@H](CF)C(=O)O", "N[C@@H](CO)C(=O)F" });
    try expectProducts("[C:1][OH:2]>>[C:1][O:2]C(C)=O", &.{"C[C@H](O)CC"}, &.{"CC[C@H](C)OC(C)=O"});
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C[C@H](O)CC"}, &.{"CC[C@H](C)F"});
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C[C@@H](CC)O"}, &.{"CC[C@H](C)F"});
    // Marks on both sides.
    try expectProducts("[C@:1][Br]>>[C@@:1]O", &.{"C[C@H](Br)CC"}, &.{"CC[C@@H](C)O"});
    try expectProducts("[C@:1][Br]>>[C@@:1]O", &.{"C[C@@H](Br)CC"}, &.{"CC[C@H](C)O"});
    try expectProducts("[C@:1][Br]>>[C@@:1]O", &.{"CC(Br)CC"}, &.{"CCC(C)O"});
    try expectProducts("[C@:1][Br]>>[C@:1]O", &.{"C[C@H](Br)CC"}, &.{"CC[C@H](C)O"});
    // The same inversion written with the neighbours in another order:
    // the mark changes with them.
    try expectProducts(
        "[C@:1]([*:5])([*:6])[Br].[OH:2][C:3]>>[C@@:1]([*:5])([*:6])[O:2][C:3]",
        &.{ "C[C@H](Br)CC", "OC" },
        &.{ "CC[C@@H](C)OC", "CC[C@@H](C)OC" },
    );
    try expectProducts(
        "[C@:1]([*:5])([*:6])[Br].[OH:2][C:3]>>[C@:1]([*:6])([*:5])[O:2][C:3]",
        &.{ "C[C@H](Br)CC", "OC" },
        &.{ "CC[C@@H](C)OC", "CC[C@@H](C)OC" },
    );
    // A mark on the reactant side only.
    try expectProducts("[C@:1][OH:2]>>[C:1][O:2]C", &.{"C[C@H](O)CC"}, &.{"CCC(C)OC"});
    try expectProducts("([C@:1]([Cl])[*:2].[OH:3])>>[C@:1]([*:2])[O:3]", &.{"C[C@H](Cl)CCCO"}, &.{ "C[C@H]1CCCO1", "C[C@H]1CCCO1" });
    try expectProducts("[S:1]>>[S:1]=O", &.{"C[S@@](=O)CC"}, &.{"CCS(C)(=O)=O"});
}

test "tetrahedral centres created by the template" {
    try expectProducts(
        "[C:1](=[O:2])([#6:3])[#6:4]>>[C@:1]([OH:2])([#6:3])([#6:4])C#N",
        &.{"CC(=O)CC"},
        &.{ "CC[C@@](C)(O)C#N", "CC[C@](C)(O)C#N" },
    );
    // One neighbour the template does not mention: it comes after the
    // template's, and the hydrogen after it.
    try expectProducts("[C:1]=[O:2]>>[C@:1]([OH:2])C#N", &.{"CC=O"}, &.{"C[C@H](O)C#N"});
    // With the hydrogen written the mark reads as in SMILES, wherever the
    // atom stands in the template. (RDKit ignores the position of the
    // hydrogen on an atom with two template neighbours and gives the same
    // product for both.)
    try expectProducts("[C:1]=[O:2]>>[C@H:1]([OH:2])C#N", &.{"CC=O"}, &.{"C[C@@H](O)C#N"});
    try expectProducts("[C:1]=[O:2]>>N#C[C@H:1][OH:2]", &.{"CC=O"}, &.{"C[C@@H](O)C#N"});
    try expectProducts("[C:1]=[O:2]>>N#C[C@@H:1][OH:2]", &.{"CC=O"}, &.{"C[C@H](O)C#N"});
    // Two neighbours the template does not mention: their order in the
    // reactant would decide, so there is no configuration. (RDKit lets it
    // decide.)
    try expectProducts("[C:1]=[O:2]>>[C@:1]([OH:2])C#N", &.{"CC(=O)CC"}, &.{"CCC(C)(O)C#N"});
}

test "a centre that loses or gains a neighbour keeps its geometry" {
    // The hydrogen takes the place of the bromine, however the reactant
    // is written. (RDKit's result changes with the atom order.)
    try expectProducts("[C:1][Br]>>[C:1]", &.{"F[C@](Cl)(Br)I"}, &.{"F[C@@H](Cl)I"});
    try expectProducts("[C:1][Br]>>[C:1]", &.{"F[C@@](Br)(Cl)I"}, &.{"F[C@@H](Cl)I"});
    try expectProducts("[C:1][Br]>>[C:1]", &.{"Br[C@](F)(Cl)I"}, &.{"F[C@@H](Cl)I"});
    try expectProducts("[C:1][Br]>>[C:1]", &.{"I[C@@](Br)(F)Cl"}, &.{"F[C@@H](Cl)I"});
    try expectProducts("[C:1][Br:2]>>[C:1].[Br:2]", &.{"Br[C@](F)(Cl)I"}, &.{"F[C@@H](Cl)I + Br"});
    // The new neighbour takes the place of the hydrogen, however the
    // template is written. (RDKit's result changes with the order of the
    // product template's atoms.)
    try expectProducts("[C:1][O:2]>>[C:1](N)[O:2]", &.{"F[C@H](Cl)O"}, &.{"N[C@@](O)(F)Cl"});
    try expectProducts("[C:1][O:2]>>[C:1]([O:2])N", &.{"F[C@H](Cl)O"}, &.{"N[C@@](O)(F)Cl"});
    try expectProducts("[C:1][O:2]>>N[C:1][O:2]", &.{"F[C@H](Cl)O"}, &.{"N[C@@](O)(F)Cl"});
    try expectProducts("[C:1][O:2].[N:3]>>[C:1]([N:3])[O:2]", &.{ "F[C@H](Cl)O", "NC" }, &.{"CN[C@@](O)(F)Cl"});
}

test "double bond stereo" {
    // Untouched, and carried through a change at one end.
    try expectProducts("[C:1][OH]>>[C:1]F", &.{"C/C=C/CO"}, &.{"C/C=C/CF"});
    try expectProducts("[C:1]=[C:2]>>[Si:1]=[C:2]", &.{"C/C=C/Br"}, &.{ "C/C=[SiH]/Br", "C/[SiH]=C/Br" });
    // The reference neighbours leave: the others, which are across from
    // them, take over.
    try expectProducts("[Cl:4][C:1]=[C:2][Br:3]>>[C:1]=[C:2].[Br:3].[Cl:4]", &.{"Cl/C(C)=C(/Br)F"}, &.{"C/C=C/F + Br + Cl"});
    try expectProducts("[Cl:4][C:1]=[C:2][Br:3]>>[C:1]=[C:2].[Br:3]", &.{"Cl/C(C)=C(/Br)F"}, &.{"C/C=C/F + Br"});
    // Directions in the product template set the configuration.
    try expectProducts("[C:1]/[C:2]=[C:3]/[C:4]>>[C:1]/[C:2]=[C:3]\\[C:4]", &.{"C/C=C/CO"}, &.{ "C/C=C\\CO", "C/C=C\\CO" });
    try expectProducts("[C:1]#[C:2]>>[C:1]/[C:2]=C/Cl", &.{"CC#C"}, &.{ "CC(C)=CCl", "CC/C=C/Cl" });
    // Substituents written on both ends without directions: unspecified.
    try expectProducts("[C:1][C:2]=[C:3][C:4]>>[C:1][C:2]=[C:3][C:4]", &.{"C/C=C/CO"}, &.{ "CC=CCO", "CC=CCO" });
    // Whichever reactant the bond comes from. (RDKit keeps the
    // configuration when it is not the first.)
    try expectProducts(
        "[C:1][OH:2].[C:5][C:3]=[C:4][C:6]>>[C:1][O:2].[C:5][C:3]=[C:4][C:6]",
        &.{ "CO", "C/C=C/C" },
        &.{ "CO + CC=CC", "CO + CC=CC" },
    );
    try expectProducts(
        "[C:5][C:3]=[C:4][C:6].[C:1][OH:2]>>[C:1][O:2].[C:5][C:3]=[C:4][C:6]",
        &.{ "C/C=C/C", "CO" },
        &.{ "CO + CC=CC", "CO + CC=CC" },
    );
    try expectProducts("[C:1]=[C:2]>>[C:1][C:2]", &.{"C/C=C/CO"}, &.{ "CCCCO", "CCCCO" });
    // The amine that leaves was the reference; the phenyl group across
    // from it is still there. (RDKit drops the configuration because the
    // nitrogen is in the product, only no longer attached.)
    try expectProducts("[C:2]-[N:1]>>([N:1].[C:2])", &.{"[H]/N=C(/c1ccccc1)N"}, &.{"N.[H]/N=C/c1ccccc1"});
    // A neighbour that becomes part of a cumulene is no reference, and the
    // hydrogen atom that was one is a count again.
    try expectProducts("[N:1]=[C:2][C:3]>>[N:1]=[C:2]=[C:3]", &.{"[H]/N=C/CC"}, &.{"CC=C=N"});
}

test "an unlimited run whose product sets do not fit fails" {
    // 7,000^5 combinations of matches times two products used to overflow
    // computing the capacity.
    const a = testing.allocator;
    const text = try a.alloc(u8, 7000);
    defer a.free(text);
    @memset(text, 'C');
    var m = try zchem_root.parseSmiles(a, text, .{});
    defer m.deinit();
    var rxn = try Reaction.parse(a, "[*:1].[*:2].[*:3].[*:4].[*:5]>>[*:1][*:2].[*:3][*:4][*:5]", null);
    defer rxn.deinit();
    try testing.expectError(error.OutOfMemory, rxn.runReactants(a, &.{ &m, &m, &m, &m, &m }, .{ .max_products = 0 }));
}

fn runOrOutOfMemory(allocator: Allocator, rxn_text: []const u8, m: *Mol) !void {
    var rxn = Reaction.parse(allocator, rxn_text, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidReaction => unreachable,
    };
    defer rxn.deinit();
    var sets = rxn.runReactants(allocator, &.{m}, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
    defer sets.deinit();
    const ok = try allocator.alloc(bool, sets.mols.len);
    defer allocator.free(ok);
    _ = try sanitizeProducts(allocator, &sets, ok);
}

test "running out of memory leaves nothing behind" {
    var m = try zchem_root.parseSmiles(testing.allocator, "C[C@H](N)C(=O)OC/C=C/C", .{});
    defer m.deinit();
    // Cached in the molecule, by its own allocator.
    _ = try m.ringInfo();
    try testing.checkAllAllocationFailures(
        testing.allocator,
        runOrOutOfMemory,
        .{ "[C:1](=[O:2])[O:3][C:4]>[Na+].[OH-]>[C:1](=[O:2])O.[O:3][C:4]", &m },
    );
}

/// The products of one reactant as canonical CXSMILES, sorted.
fn runCx(arena: Allocator, rxn_text: []const u8, reactant: []const u8) ![]const []const u8 {
    var rxn = try Reaction.parse(testing.allocator, rxn_text, null);
    defer rxn.deinit();
    var m = try zchem_root.parseSmiles(arena, reactant, .{});
    var ptrs = [_]*Mol{&m};
    var sets = try rxn.runReactants(testing.allocator, &ptrs, .{});
    defer sets.deinit();
    const lines = try arena.alloc([]const u8, sets.len());
    for (lines, 0..) |*line, i| {
        const p = &sets.get(i)[0];
        try sanitizeProduct(arena, p);
        line.* = try smiles_writer.write(arena, p, .{ .cx = true });
    }
    std.mem.sort([]const u8, lines, {}, lessThanString);
    return lines;
}

fn expectCxProduct(rxn_text: []const u8, reactant: []const u8, expected: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try zchem_root.parseSmiles(a, expected, .{});
    const want = try smiles_writer.write(a, &w, .{ .cx = true });
    try testing.expect(std.mem.indexOf(u8, want, "|w") != null);
    // The reactant as written, and in other atom orders.
    var r = try zchem_root.parseSmiles(a, reactant, .{});
    for (0..4) |seed| {
        const text = if (seed == 0) reactant else try smiles_writer.write(a, &r, .{ .cx = true, .canonical = false, .shuffle_seed = seed });
        const got = try runCx(a, rxn_text, text);
        errdefer std.debug.print("reactant {s}\nwant {s}\ngot  {s}\n", .{ text, want, got[0] });
        try testing.expectEqual(@as(usize, 1), got.len);
        try testing.expectEqualStrings(want, got[0]);
    }
}

test "atropisomer marks follow the ends' new bond order" {
    // The product numbers the atoms differently; the configuration stays.
    try expectCxProduct("[C:1](=O)[OH]>>[C:1](=O)OC", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)O |wU:7.7|", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)OC |wU:7.7|");
    try expectCxProduct("[C:1](=O)[OH]>>[C:1](=O)OC", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)O |wD:7.7|", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)OC |wD:7.7|");
    // In an enhanced stereo group, which goes with the bond.
    try expectCxProduct("[C:1](=O)[OH]>>[C:1](=O)OC", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)O |wU:7.7,&1:7|", "Cc1cccc(Cl)c1-c1c(Br)cccc1C(=O)OC |wU:7.7,&1:8|");
    // The axis in the template, a substituent of an end replaced: the new
    // one takes its place.
    try expectCxProduct("[N:1]([CH2][CH3])[c:2]>>[N:1](O)[c:2]", "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", "CC(=O)N(O)c1c(C)cccc1Cl |wU:5.5|");
    try expectCxProduct("[N:1]([CH2][CH3])[c:2]>>[N:1](O)[c:2]", "CC(=O)N(CC)c1c(C)cccc1Cl |wD:6.6|", "CC(=O)N(O)c1c(C)cccc1Cl |wD:5.5|");
}
