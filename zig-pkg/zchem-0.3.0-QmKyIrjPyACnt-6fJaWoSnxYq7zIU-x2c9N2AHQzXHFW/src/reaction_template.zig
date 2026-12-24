//! Reaction templates from atom-mapped reactions, after rdchiral
//! (Connor Coley's `rdchiral`, MIT licence): `Extractor.extract` is a port
//! of `template_extractor.py` (`extract_from_reaction` and the functions it
//! calls), function by function; each function names its counterpart.
//!
//! The template is the retro template rdchiral writes: the atoms whose
//! properties or bonds change, their neighbours (radius 1, with whole
//! "special groups" such as carbonyls and leaving groups), every unmapped
//! reactant atom of a reactant that takes part, written as SMARTS with
//! rdchiral's generalization rules, the fragments sorted and the map
//! numbers renumbered from left to right, products first:
//! `products>>reactants`.
//!
//! The text depends on how RDKit writes a fragment with given atom symbols
//! (`MolFragmentToSmiles`), so the fragments are written by the port of
//! RDKit's canonical ranking and traversal in `fingerprint_mhfp_smiles.zig`
//! (`writeFragment`), not by zchem's own SMILES writer. Atom texts are
//! RDKit's `Atom.GetSmarts()` of an atom read from SMILES (`atomSmarts`).
//!
//! Deliberately not rdchiral: rdchiral fixes the tetrahedral marks of a
//! fragment by flipping marks at random until RDKit's substructure match of
//! the fragment against the molecule succeeds; zchem computes the mark that
//! matches and flips the first wrong one (lowest map number) per round.
//! Where several sets of marks are consistent the two can differ. See
//! "rdchiral" in `docs/other-tools-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const smiles_parser = @import("smiles_parser.zig");
const smiles_writer = @import("smiles_writer.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const query_mod = @import("query.zig");
const reaction = @import("reaction.zig");
const frag_smiles = @import("fingerprint_mhfp_smiles.zig");
const legacy_cip = @import("legacy_cip.zig");
const root = @import("root.zig");
const rdkit_props = @import("rdkit_props.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const ChiralTag = mol_mod.ChiralTag;

/// rdchiral's `MAXIMUM_NUMBER_UNMAPPED_PRODUCT_ATOMS`.
const max_unmapped_product_atoms = 5;

/// A template as rdchiral's `extract_from_reaction` returns it.
pub const Template = struct {
    /// `products>>reactants` (retro direction), canonical.
    reaction_smarts: []const u8,
    /// The two sides of `reaction_smarts`.
    products: []const u8,
    reactants: []const u8,
    /// Only one reactant molecule takes part.
    intra_only: bool,
    /// Two identical reactant molecules take part.
    dimer_only: bool,
    /// Unmapped product atoms, written with generic bonds (`~`), sorted and
    /// joined by `.`; empty when there are none.
    necessary_reagent: []const u8,
};

/// Why `extract` gives no template.
pub const Failure = enum {
    /// A molecule could not be read or sanitized.
    unreadable,
    /// A product has more than five unmapped atoms (rdchiral returns
    /// nothing).
    too_many_unmapped,
    /// No mapped atom changes.
    no_change,
    /// The tetrahedral marks of a fragment could not be made consistent
    /// with the molecule.
    inconsistent_stereo,
    /// The template does not read back as a valid reaction.
    invalid,
};

pub const Outcome = union(enum) {
    template: Template,
    failure: Failure,
};

/// rdchiral's special groups (`get_special_groups`): when one of the atoms
/// listed in `add_if` is in the template, the whole match is.
const group_templates = [_]struct { add_if: []const u8, smarts: []const u8 }{
    .{ .add_if = &.{ 0, 1, 2 }, .smarts = "[OH0,SH0]=C[O,Cl,I,Br,F]" },
    .{ .add_if = &.{ 0, 1, 2 }, .smarts = "[OH0,SH0]=CN" },
    .{ .add_if = &.{ 0, 1, 2, 3 }, .smarts = "S(O)(O)[Cl]" },
    .{ .add_if = &.{ 0, 1, 2 }, .smarts = "B(O)O" },
    .{ .add_if = &.{0}, .smarts = "[Si](C)(C)C" },
    .{ .add_if = &.{0}, .smarts = "[Si](OC)(OC)(OC)" },
    .{ .add_if = &.{ 0, 1, 2 }, .smarts = "[N;H0;$(N-[#6]);D2]-,=[N;D2]-,=[N;D1]" },
    .{ .add_if = &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, .smarts = "O=C1N([Br,I,F,Cl])C(=O)CC1" },
    .{ .add_if = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, .smarts = "Cc1ccc(S(=O)(=O)O)cc1" },
    .{ .add_if = &.{7}, .smarts = "CC(C)(C)OC(=O)[N]" },
    .{ .add_if = &.{4}, .smarts = "[CH3][CH0]([CH3])([CH3])O" },
    .{ .add_if = &.{ 0, 1 }, .smarts = "[C,N]=[C,N]" },
    .{ .add_if = &.{ 0, 1 }, .smarts = "[C,N]#[C,N]" },
    .{ .add_if = &.{2}, .smarts = "C=C-[*]" },
    .{ .add_if = &.{2}, .smarts = "C#C-[*]" },
    .{ .add_if = &.{2}, .smarts = "O=C-[*]" },
    .{ .add_if = &.{3}, .smarts = "O=C([CH3])-[*]" },
    .{ .add_if = &.{3}, .smarts = "O=C([O,N])-[*]" },
    .{ .add_if = &.{ 0, 1, 2, 3 }, .smarts = "ClS(Cl)=O" },
    .{ .add_if = &.{ 0, 1 }, .smarts = "[Mg,Li,Zn,Sn][Br,Cl,I,F]" },
    .{ .add_if = &.{ 0, 1, 2 }, .smarts = "S(O)(O)" },
    .{ .add_if = &.{ 0, 1 }, .smarts = "N~N" },
    .{ .add_if = &.{1}, .smarts = "[!#6;R]@[#6;R]" },
    .{ .add_if = &.{2}, .smarts = "[a!c]:a:a" },
    .{ .add_if = &.{0}, .smarts = "[B,C](F)(F)F" },
    .{ .add_if = &.{ 1, 2 }, .smarts = "[*]/[CH]=[CH]/[*]" },
    .{ .add_if = &.{ 1, 2 }, .smarts = "[*]/[CH]=[CH]\\[*]" },
    .{ .add_if = &.{ 1, 2 }, .smarts = "[*]/[CH]=[CH0]([*])\\[*]" },
    .{ .add_if = &.{ 1, 2 }, .smarts = "[*]/[D3;H1]=[!D1]" },
};

/// A group found in a molecule: the atoms that trigger it and the match.
const Group = struct {
    add_if: []const AtomIdx,
    match: []const AtomIdx,
};

/// The compiled special-group patterns; build once, use for many
/// reactions. Read-only after `init`, so one extractor can serve several
/// threads.
pub const Extractor = struct {
    allocator: Allocator,
    patterns: []query_mod.Query,

    pub fn init(allocator: Allocator) !Extractor {
        const patterns = try allocator.alloc(query_mod.Query, group_templates.len);
        var n: usize = 0;
        errdefer {
            for (patterns[0..n]) |*q| q.deinit();
            allocator.free(patterns);
        }
        for (group_templates, patterns) |g, *q| {
            q.* = try smarts.parse(allocator, g.smarts, null);
            n += 1;
        }
        return .{ .allocator = allocator, .patterns = patterns };
    }

    pub fn deinit(self: *Extractor) void {
        for (self.patterns) |*q| q.deinit();
        self.allocator.free(self.patterns);
        self.* = undefined;
    }

    /// Template of a mapped reaction SMILES `reactants>agents>products` (or
    /// `reactants>>products`; agents are ignored), as rdchiral's
    /// `extract_from_reaction` gives it. Everything is allocated in
    /// `arena`.
    pub fn extractReactionSmiles(self: *const Extractor, arena: Allocator, text: []const u8) (Allocator.Error || error{NotAReaction})!Outcome {
        const line = std.mem.trim(u8, text, " \t\r\n");
        const end = std.mem.indexOfAny(u8, line, " \t") orelse line.len;
        const rxn = line[0..end];
        const first = arrowFrom(rxn, 0) orelse return error.NotAReaction;
        const second = arrowFrom(rxn, first + 1) orelse return error.NotAReaction;
        return self.extract(arena, rxn[0..first], rxn[second + 1 ..]);
    }

    /// The first `>` at or after `start` that is not the end of a dative
    /// bond (`->`).
    fn arrowFrom(text: []const u8, start: usize) ?usize {
        var i = start;
        while (std.mem.indexOfScalarPos(u8, text, i, '>')) |k| {
            if (k == 0 or text[k - 1] != '-') return k;
            i = k + 1;
        }
        return null;
    }

    /// `extract_from_reaction` on the reactant and product SMILES.
    pub fn extract(self: *const Extractor, arena: Allocator, reactant_smiles: []const u8, product_smiles: []const u8) Allocator.Error!Outcome {
        const reactant_list = (try molsFromSmilesList(arena, reactant_smiles)) orelse return .{ .failure = .unreadable };
        const product_list = (try molsFromSmilesList(arena, product_smiles)) orelse return .{ .failure = .unreadable };
        const reactants = reactant_list.mols;
        const products = product_list.mols;

        // Unmapped product atoms become the "necessary reagent".
        var reagent_parts: std.ArrayList([]const u8) = .empty;
        var any_unmapped = false;
        for (products) |*p| {
            for (p.atoms.items) |a| any_unmapped = any_unmapped or a.atom_map == 0;
        }
        if (any_unmapped) {
            for (products) |*p| {
                var unmapped: std.ArrayList(AtomIdx) = .empty;
                for (p.atoms.items, 0..) |a, i| {
                    if (a.atom_map == 0) try unmapped.append(arena, @intCast(i));
                }
                if (unmapped.items.len > max_unmapped_product_atoms) return .{ .failure = .too_many_unmapped };
                if (unmapped.items.len == 0) continue;
                const symbols = try arena.alloc([]const u8, p.numAtoms());
                for (p.atoms.items, symbols) |a, *s| s.* = try std.fmt.allocPrint(arena, "[{s}]", .{element.symbol(a.atomic_num)});
                var out: std.ArrayList(u8) = .empty;
                try writeFragment(arena, p, unmapped.items, symbols, "~", &out);
                var it = std.mem.splitScalar(u8, out.items, '.');
                while (it.next()) |piece| try reagent_parts.append(arena, piece);
            }
            // `'.'.join(sorted(set(...)))`
            std.mem.sort([]const u8, reagent_parts.items, {}, lessString);
            var unique: std.ArrayList([]const u8) = .empty;
            for (reagent_parts.items) |s| {
                if (unique.items.len == 0 or !std.mem.eql(u8, unique.items[unique.items.len - 1], s)) try unique.append(arena, s);
            }
            reagent_parts = unique;
        }
        const necessary_reagent = try std.mem.join(arena, ".", reagent_parts.items);

        const changed = try getChangedAtoms(arena, reactants, products);
        if (changed.items.len == 0) return .{ .failure = .no_change };

        // `get_changed_atoms` leaves every isotope cleared.
        for (reactants) |*m| for (m.atoms.items) |*a| {
            a.isotope = 0;
        };
        for (products) |*m| for (m.atoms.items) |*a| {
            a.isotope = 0;
        };

        const reactant_side = (try self.getFragmentsForChangedAtoms(arena, reactants, reactant_list.bond_orders, changed.items, 1, .reactants, &.{})) orelse
            return .{ .failure = .inconsistent_stereo };
        const expansion = try expandChangedAtomTags(arena, changed.items, reactant_side.fragments);
        const product_side = (try self.getFragmentsForChangedAtoms(arena, products, product_list.bond_orders, changed.items, 0, .products, expansion)) orelse
            return .{ .failure = .inconsistent_stereo };

        const rxn_string = try std.fmt.allocPrint(arena, "{s}>>{s}", .{ reactant_side.fragments, product_side.fragments });
        const canonical = try canonicalizeTransform(arena, rxn_string);
        const split = std.mem.indexOf(u8, canonical, ">>").?;
        const reactants_string = try intramolecular(arena, canonical[0..split]);
        const products_string = try intramolecular(arena, canonical[split + 2 ..]);
        const retro = try std.fmt.allocPrint(arena, "{s}>>{s}", .{ products_string, reactants_string });

        var rxn = reaction.Reaction.parse(arena, retro, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return .{ .failure = .invalid },
        };
        defer rxn.deinit();
        if (rxn.validation.errors != 0) return .{ .failure = .invalid };

        return .{ .template = .{
            .reaction_smarts = retro,
            .products = products_string,
            .reactants = reactants_string,
            .intra_only = reactant_side.intra_only,
            .dimer_only = reactant_side.dimer_only,
            .necessary_reagent = necessary_reagent,
        } };
    }

    const Category = enum { reactants, products };

    const Fragments = struct {
        fragments: []const u8,
        intra_only: bool,
        dimer_only: bool,
    };

    /// `get_fragments_for_changed_atoms`. Null where rdchiral raises
    /// (tetrahedral marks it cannot make consistent).
    fn getFragmentsForChangedAtoms(
        self: *const Extractor,
        arena: Allocator,
        mols: []Mol,
        bond_orders: []const []const u32,
        changed: []const u32,
        radius: usize,
        category: Category,
        expansion: []const u32,
    ) Allocator.Error!?Fragments {
        var fragments: std.ArrayList(u8) = .empty;
        var mols_changed: std.ArrayList([]const u8) = .empty;
        for (mols, bond_orders) |*m, bond_rank| {
            const n = m.numAtoms();
            const atom_smarts = try arena.alloc([]const u8, n);
            for (atom_smarts, 0..) |*s, i| s.* = try atomSmarts(arena, m, @intCast(i), bond_rank);

            var replacements: std.ArrayList(Replacement) = .empty;
            const groups: []const Group = if (category == .reactants) try self.getSpecialGroups(arena, m) else &.{};

            var atoms_to_use: std.ArrayList(AtomIdx) = .empty;
            for (m.atoms.items, 0..) |a, i| {
                if (a.atom_map == 0 or !contains(changed, a.atom_map)) continue;
                try atoms_to_use.append(arena, @intCast(i));
                const symbol = try getStrictSmartsForAtom(arena, m, @intCast(i), atom_smarts[i]);
                if (!std.mem.eql(u8, symbol, atom_smarts[i])) try replacements.append(arena, .{ .atom = @intCast(i), .symbol = symbol });
            }

            // INCLUDE_ALL_UNMAPPED_REACTANT_ATOMS
            if (atoms_to_use.items.len > 0 and category == .reactants) {
                for (m.atoms.items, 0..) |a, i| {
                    if (a.atom_map == 0) try atoms_to_use.append(arena, @intCast(i));
                }
            }

            for (0..radius) |_| {
                atoms_to_use = try expandAtomsToUse(arena, m, atoms_to_use.items, groups, &replacements, atom_smarts);
            }

            if (category == .products) {
                if (expansion.len > 0) {
                    for (m.atoms.items, 0..) |a, i| {
                        if (a.atom_map == 0) continue;
                        if (contains(expansion, a.atom_map) and !contains(changed, a.atom_map)) {
                            try atoms_to_use.append(arena, @intCast(i));
                            try replacements.append(arena, .{ .atom = @intCast(i), .symbol = try convertAtomToWildcard(arena, m, @intCast(i), atom_smarts[i]) });
                        }
                    }
                }
                for (m.atoms.items, 0..) |a, i| {
                    if (a.atom_map != 0) continue;
                    try atoms_to_use.append(arena, @intCast(i));
                    try replacements.append(arena, .{ .atom = @intCast(i), .symbol = try getStrictSmartsForAtom(arena, m, @intCast(i), atom_smarts[i]) });
                }
            }

            const symbols = try arena.dupe([]const u8, atom_smarts);
            for (replacements.items) |r| symbols[r.atom] = r.symbol;

            if (atoms_to_use.items.len == 0) continue;

            const text = (try consistentFragment(arena, m, atoms_to_use.items, symbols)) orelse return null;
            try fragments.append(arena, '(');
            try fragments.appendSlice(arena, text);
            try fragments.appendSlice(arena, ").");
            try mols_changed.append(arena, try canonicalWithoutMaps(arena, m));
        }
        if (fragments.items.len > 0) fragments.items.len -= 1;

        const intra_only = mols_changed.items.len == 1;
        var dimer_only = false;
        if (mols_changed.items.len == 2) dimer_only = std.mem.eql(u8, mols_changed.items[0], mols_changed.items[1]);
        return .{ .fragments = fragments.items, .intra_only = intra_only, .dimer_only = dimer_only };
    }

    /// `get_special_groups`: every match of every group pattern (unique
    /// atom sets, RDKit's `GetSubstructMatches` with `useChirality`).
    fn getSpecialGroups(self: *const Extractor, arena: Allocator, m: *Mol) Allocator.Error![]const Group {
        var groups: std.ArrayList(Group) = .empty;
        for (group_templates, self.patterns) |g, *q| {
            var list = try substructure.allMatches(arena, m, q, .{ .uniquify = true, .use_chirality = true });
            for (0..list.len()) |k| {
                const match = try arena.dupe(AtomIdx, list.get(k));
                var add_if: std.ArrayList(AtomIdx) = .empty;
                for (match, 0..) |atom, pattern_idx| {
                    if (std.mem.indexOfScalar(u8, g.add_if, @intCast(pattern_idx)) != null) try add_if.append(arena, atom);
                }
                try groups.append(arena, .{ .add_if = add_if.items, .match = match });
            }
        }
        return groups.items;
    }
};

const Replacement = struct { atom: AtomIdx, symbol: []const u8 };

fn contains(list: []const u32, value: u32) bool {
    return std.mem.indexOfScalar(u32, list, value) != null;
}

fn lessString(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

const MolList = struct {
    mols: []Mol,
    /// Per molecule, the index RDKit gives each bond
    /// (`ParseOptions.rdkit_bond_order`), which RDKit's chirality tags
    /// and rdchiral's loops follow.
    bond_orders: []const []const u32,
};

/// `mols_from_smiles_list` after `replace_deuterated`, then `RemoveHs` and
/// sanitization: one molecule per `.`-separated piece. Null when a piece
/// cannot be read.
fn molsFromSmilesList(arena: Allocator, text: []const u8) Allocator.Error!?MolList {
    const replaced = try std.mem.replaceOwned(u8, arena, text, "[2H]", "[H]");
    var mols: std.ArrayList(Mol) = .empty;
    var orders: std.ArrayList([]const u32) = .empty;
    var it = std.mem.splitScalar(u8, replaced, '.');
    while (it.next()) |piece| {
        if (piece.len == 0) continue;
        var order: std.ArrayList(u32) = .empty;
        const m = root.parseSmiles(arena, piece, .{ .smiles_dialect = .rdkit, .cx_extensions = false, .rdkit_bond_order = &order }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        try mols.append(arena, m);
        try orders.append(arena, order.items);
    }
    return .{ .mols = mols.items, .bond_orders = orders.items };
}

/// The bond directions (`/`, `\`) written in `smiles` for the bonds of
/// `m`, the molecule zchem read from it (RDKit keeps them on the bonds it
/// reads; zchem turns them into cis/trans marks). Hydrogen atoms of the
/// SMILES that `m` folded into counts are skipped.
pub fn writtenDirections(arena: Allocator, smiles: []const u8, m: *const Mol) Allocator.Error![]mol_mod.BondDir {
    const dirs = try arena.alloc(mol_mod.BondDir, m.numBonds());
    @memset(dirs, .none);
    const raw = root.parseSmiles(arena, smiles, .{ .smiles_dialect = .rdkit, .cx_extensions = false, .sanitize = false, .remove_hs = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return dirs,
    };
    if (raw.numAtoms() < m.numAtoms()) return dirs;
    // Raw atoms in order onto the molecule's; hydrogens that went are
    // skipped.
    const to = try arena.alloc(?AtomIdx, raw.numAtoms());
    var removable = raw.numAtoms() - m.numAtoms();
    var j: AtomIdx = 0;
    for (raw.atoms.items, to) |a, *t| {
        const skip = a.atomic_num == 1 and removable > 0 and
            (j >= m.numAtoms() or m.atoms.items[j].atomic_num != 1);
        if (skip) {
            t.* = null;
            removable -= 1;
            continue;
        }
        if (j >= m.numAtoms() or m.atoms.items[j].atomic_num != a.atomic_num) return dirs;
        t.* = j;
        j += 1;
    }
    if (j != m.numAtoms()) return dirs;
    for (raw.bonds.items) |rb| {
        if (rb.dir == .none) continue;
        const x = to[rb.begin] orelse continue;
        const y = to[rb.end] orelse continue;
        const bi = m.bondBetween(x, y) orelse continue;
        const b = m.bonds.items[bi];
        dirs[bi] = if (b.begin == x) rb.dir else switch (rb.dir) {
            .up => .down,
            .down => .up,
            .none => .none,
        };
    }
    return dirs;
}

/// A mapped atom of one of the molecules.
const Tagged = struct { mol: *Mol, atom: AtomIdx, tag: u32 };

/// `get_tagged_atoms_from_mols`.
fn taggedAtoms(arena: Allocator, mols: []Mol) Allocator.Error![]Tagged {
    var out: std.ArrayList(Tagged) = .empty;
    for (mols) |*m| {
        for (m.atoms.items, 0..) |a, i| {
            if (a.atom_map != 0) try out.append(arena, .{ .mol = m, .atom = @intCast(i), .tag = a.atom_map });
        }
    }
    return out.items;
}

/// `bond_to_label`: the two atoms' element and map number as text, sorted
/// as text, around the bond's SMARTS.
fn bondLabel(arena: Allocator, m: *const Mol, bi: BondIdx) Allocator.Error![]const u8 {
    const b = m.bonds.items[bi];
    var labels: [2][]const u8 = undefined;
    for ([2]AtomIdx{ b.begin, b.end }, &labels) |idx, *l| {
        const a = m.atoms.items[idx];
        l.* = if (a.atom_map != 0)
            try std.fmt.allocPrint(arena, "{d}{d}", .{ a.atomic_num, a.atom_map })
        else
            try std.fmt.allocPrint(arena, "{d}", .{a.atomic_num});
    }
    if (lessString({}, labels[1], labels[0])) std.mem.swap([]const u8, &labels[0], &labels[1]);
    return std.fmt.allocPrint(arena, "{s}{s}{s}", .{ labels[0], bondSmarts(m, bi), labels[1] });
}

/// RDKit's `Bond.GetSmarts()` of a bond read from SMILES
/// (`GetBondSmiles` without isomeric marks).
fn bondSmarts(m: *const Mol, bi: BondIdx) []const u8 {
    const b = m.bonds.items[bi];
    const a1 = m.atoms.items[b.begin];
    const a2 = m.atoms.items[b.end];
    const aromatic_atoms = a1.is_aromatic and a2.is_aromatic and (a1.atomic_num != 0 or a2.atomic_num != 0);
    const bond_aromatic = b.is_aromatic or b.order == .aromatic;
    if (bond_aromatic) return if (aromatic_atoms) "" else ":";
    return switch (b.order) {
        .single => if (aromatic_atoms) "-" else "",
        .double => "=",
        .triple => "#",
        .quadruple => "$",
        .dative => "->",
        else => "~",
    };
}

/// `atoms_are_different` of `template_extractor.py`.
fn atomsAreDifferent(arena: Allocator, m1: *const Mol, x1: AtomIdx, m2: *const Mol, x2: AtomIdx) Allocator.Error!bool {
    const a1 = m1.atoms.items[x1];
    const a2 = m2.atoms.items[x2];
    if (a1.atomic_num != a2.atomic_num) return true;
    if (a1.totalHs() != a2.totalHs()) return true;
    if (a1.formal_charge != a2.formal_charge) return true;
    if (m1.degree(x1) != m2.degree(x2)) return true;
    if (a1.radical_electrons != a2.radical_electrons) return true;
    if (a1.is_aromatic != a2.is_aromatic) return true;
    const l1 = try arena.alloc([]const u8, m1.degree(x1));
    for (m1.bondsOf(x1), l1) |bi, *l| l.* = try bondLabel(arena, m1, bi);
    const l2 = try arena.alloc([]const u8, m2.degree(x2));
    for (m2.bondsOf(x2), l2) |bi, *l| l.* = try bondLabel(arena, m2, bi);
    std.mem.sort([]const u8, l1, {}, lessString);
    std.mem.sort([]const u8, l2, {}, lessString);
    for (l1, l2) |x, y| {
        if (!std.mem.eql(u8, x, y)) return true;
    }
    return false;
}

/// `get_changed_atoms`: the map numbers of the reactant atoms that change,
/// in rdchiral's order.
fn getChangedAtoms(arena: Allocator, reactants: []Mol, products: []Mol) Allocator.Error!std.ArrayList(u32) {
    const prod = try taggedAtoms(arena, products);
    const reac = try taggedAtoms(arena, reactants);
    var changed: std.ArrayList(u32) = .empty;

    for (prod) |p| {
        for (reac) |r| {
            if (r.tag != p.tag) continue;
            if (!contains(changed.items, r.tag)) {
                if (try atomsAreDifferent(arena, p.mol, p.atom, r.mol, r.atom)) {
                    try changed.append(arena, r.tag);
                    break;
                }
                var count: usize = 0;
                for (prod) |q| count += @intFromBool(q.tag == r.tag);
                if (count > 1) {
                    try changed.append(arena, r.tag);
                    break;
                }
            }
        }
    }
    for (reac) |r| {
        if (contains(changed.items, r.tag)) continue;
        var in_products = false;
        for (prod) |p| in_products = in_products or p.tag == r.tag;
        if (!in_products) try changed.append(arena, r.tag);
    }

    // `get_tetrahedral_atoms`, then the chirality checks.
    for (reac) |r| {
        for (products) |*pm| {
            const ip = for (pm.atoms.items, 0..) |a, i| {
                if (a.atom_map == r.tag) break @as(AtomIdx, @intCast(i));
            } else continue;
            const ar = r.mol.atoms.items[r.atom];
            const ap = pm.atoms.items[ip];
            if (ar.chiral_tag == .none and ap.chiral_tag == .none) continue;
            if (contains(changed.items, r.tag)) continue;
            const unchanged = ar.chiral_tag != .none and ap.chiral_tag != .none and
                tetrahedralNeighborhoodsMatch(r.mol, r.atom, pm, ip);
            if (unchanged) continue;
            // Only next to the reaction centre.
            const adjacent = for (pm.bondsOf(ip)) |bi| {
                const nb = pm.atoms.items[pm.neighbor(ip, bi)];
                if (nb.atom_map != 0 and contains(changed.items, nb.atom_map)) break true;
            } else false;
            if (adjacent) try changed.append(arena, r.tag);
        }
    }
    return changed;
}

/// `check_tetrahedral_centers_equivalent`. rdchiral writes the centre and
/// its neighbours with atom symbols (isotope = map number, or `[#n]` for
/// unmapped atoms), which carry no chirality, and looks for the result in
/// the product: so this compares the neighbourhood, not the configuration.
fn tetrahedralNeighborhoodsMatch(rm: *const Mol, ri: AtomIdx, pm: *const Mol, pi: AtomIdx) bool {
    const map = struct {
        /// The product atom a reactant atom of the neighbourhood must be,
        /// or null for an unmapped atom (matched by element).
        fn find(m: *const Mol, tag: u32) ?AtomIdx {
            for (m.atoms.items, 0..) |a, i| {
                if (a.atom_map == tag) return @intCast(i);
            }
            return null;
        }
    };
    if (rm.degree(ri) > pm.degree(pi)) return false;
    var nbrs: [16]AtomIdx = undefined;
    var targets: [16]?AtomIdx = undefined;
    var k: usize = 0;
    for (rm.bondsOf(ri)) |bi| {
        if (k == nbrs.len) return true;
        const nb = rm.neighbor(ri, bi);
        const a = rm.atoms.items[nb];
        nbrs[k] = nb;
        if (a.atom_map != 0) {
            const t = map.find(pm, a.atom_map) orelse return false;
            const pb = pm.bondBetween(pi, t) orelse return false;
            if (!sameBond(rm, bi, pm, pb)) return false;
            targets[k] = t;
        } else {
            // Some unmapped neighbour of the same element.
            const found = for (pm.bondsOf(pi)) |pb| {
                const t = pm.neighbor(pi, pb);
                const ta = pm.atoms.items[t];
                if (ta.atom_map == 0 and ta.atomic_num == a.atomic_num and sameBond(rm, bi, pm, pb)) break true;
            } else false;
            if (!found) return false;
            targets[k] = null;
        }
        k += 1;
    }
    // Bonds between mapped neighbours are part of the fragment too.
    for (0..k) |x| for (x + 1..k) |y| {
        const rb = rm.bondBetween(nbrs[x], nbrs[y]) orelse continue;
        const tx = targets[x] orelse continue;
        const ty = targets[y] orelse continue;
        const pb = pm.bondBetween(tx, ty) orelse return false;
        if (!sameBond(rm, rb, pm, pb)) return false;
    };
    return true;
}

fn sameBond(m1: *const Mol, b1: BondIdx, m2: *const Mol, b2: BondIdx) bool {
    const x = m1.bonds.items[b1];
    const y = m2.bonds.items[b2];
    const ax = x.is_aromatic or x.order == .aromatic;
    const ay = y.is_aromatic or y.order == .aromatic;
    if (ax or ay) return ax == ay;
    return x.order == y.order;
}

/// The chiral tag RDKit stores for an atom: relative to its bonds in
/// RDKit's order (`ParseOptions.rdkit_bond_order`) rather than zchem's.
fn rdkitChiralTag(m: *const Mol, idx: AtomIdx, bond_rank: ?[]const u32) ChiralTag {
    const rank = bond_rank orelse return m.atoms.items[idx].chiral_tag;
    return rdkit_props.relativeTo(m, idx, rank);
}

/// RDKit's `Atom.GetSmarts()` of an atom read from SMILES: its SMILES with
/// isomeric information (`SmilesWrite::GetAtomSmiles`); the mark is the
/// stored tag, relative to RDKit's bond order (`bond_rank`, see
/// `ParseOptions.rdkit_bond_order`; null for zchem's own).
pub fn atomSmarts(arena: Allocator, m: *const Mol, idx: AtomIdx, bond_rank: ?[]const u32) Allocator.Error![]const u8 {
    const a = m.atoms.items[idx];
    const z = a.atomic_num;
    const total_hs = a.totalHs();
    const chiral: []const u8 = switch (rdkitChiralTag(m, idx, bond_rank)) {
        .cw => "@@",
        .ccw => "@",
        else => "",
    };
    const needs_bracket = blk: {
        switch (z) {
            0, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53 => {},
            else => break :blk true,
        }
        if (a.formal_charge != 0) break :blk true;
        if (a.isotope != 0 or chiral.len != 0) break :blk true;
        if (a.atom_map != 0) break :blk true;
        const total_valence: i32 = @as(i32, @max(a.explicit_valence, 0)) + @max(a.implicit_hs, 0);
        const non_standard = if (a.radical_electrons != 0)
            true
        else if ((z == 7 or z == 15) and a.is_aromatic and a.explicit_hs != 0)
            true
        else
            total_valence != element.valences(z)[0] and total_hs != 0;
        if (non_standard) break :blk true;
        for (m.bondsOf(idx)) |bi| {
            if (element.isMetal(m.atoms.items[m.neighbor(idx, bi)].atomic_num)) break :blk true;
        }
        break :blk false;
    };
    var out: std.ArrayList(u8) = .empty;
    if (needs_bracket) try out.append(arena, '[');
    if (a.isotope != 0) try out.print(arena, "{d}", .{a.isotope});
    const symbol = element.symbol(z);
    const lower = a.is_aromatic and switch (z) {
        5, 6, 7, 8, 14, 15, 16, 33, 34, 52 => true,
        else => false,
    };
    if (lower) {
        try out.append(arena, std.ascii.toLower(symbol[0]));
        try out.appendSlice(arena, symbol[1..]);
    } else try out.appendSlice(arena, symbol);
    try out.appendSlice(arena, chiral);
    if (needs_bracket) {
        if (total_hs > 0) {
            try out.append(arena, 'H');
            if (total_hs > 1) try out.print(arena, "{d}", .{total_hs});
        }
        const fc = a.formal_charge;
        if (fc > 0) {
            try out.append(arena, '+');
            if (fc > 1) try out.print(arena, "{d}", .{fc});
        } else if (fc < 0) {
            if (fc < -1) try out.print(arena, "{d}", .{fc}) else try out.append(arena, '-');
        }
        if (a.atom_map != 0) try out.print(arena, ":{d}", .{a.atom_map});
        try out.append(arena, ']');
    }
    return out.items;
}

/// Python's `str.replace(old, new)`: every occurrence.
fn replaceAll(arena: Allocator, text: []const u8, old: []const u8, new: []const u8) Allocator.Error![]const u8 {
    return std.mem.replaceOwned(u8, arena, text, old, new);
}

/// Inserts `piece` before the map label (`:`) if there is one, else before
/// `]` (rdchiral's `symbol.replace(':', ...)` / `symbol.replace(']', ...)`).
fn insertBeforeLabel(arena: Allocator, symbol: []const u8, piece: []const u8) Allocator.Error![]const u8 {
    if (std.mem.indexOfScalar(u8, symbol, ':') != null) {
        return replaceAll(arena, symbol, ":", try std.fmt.allocPrint(arena, "{s}:", .{piece}));
    }
    return replaceAll(arena, symbol, "]", try std.fmt.allocPrint(arena, "{s}]", .{piece}));
}

/// `get_strict_smarts_for_atom`.
fn getStrictSmartsForAtom(arena: Allocator, m: *const Mol, idx: AtomIdx, atom_smarts: []const u8) Allocator.Error![]const u8 {
    const a = m.atoms.items[idx];
    var symbol = atom_smarts;
    if (a.atomic_num == 1) symbol = "[#1]";
    if (std.mem.indexOfScalar(u8, symbol, '[') == null) symbol = try std.fmt.allocPrint(arena, "[{s}]", .{symbol});

    if (a.chiral_tag == .cw or a.chiral_tag == .ccw) {
        // Not reached for atoms read from SMILES: their text has the mark.
        if (std.mem.indexOfScalar(u8, symbol, '@') == null) {
            const tag: []const u8 = if (a.chiral_tag == .ccw) "@" else "@@";
            symbol = try insertBeforeLabel(arena, symbol, try std.fmt.allocPrint(arena, ";{s}", .{tag}));
        }
    }
    if (std.mem.indexOfScalar(u8, symbol, 'H') == null) {
        symbol = try insertBeforeLabel(arena, symbol, try std.fmt.allocPrint(arena, ";H{d}", .{a.totalHs()}));
    }
    symbol = try insertBeforeLabel(arena, symbol, try std.fmt.allocPrint(arena, ";D{d}", .{m.degree(idx)}));
    if (std.mem.indexOfAny(u8, symbol, "+-") == null) {
        const charge = a.formal_charge;
        const sign: u8 = if (charge >= 0) '+' else '-';
        symbol = try insertBeforeLabel(arena, symbol, try std.fmt.allocPrint(arena, ";{c}{d}", .{ sign, @abs(charge) }));
    }
    return symbol;
}

/// rdchiral's `re.search('([-+]+[1-9]?)', atom.GetSmarts())`.
fn chargeText(atom_smarts: []const u8) ?[]const u8 {
    const start = std.mem.indexOfAny(u8, atom_smarts, "+-") orelse return null;
    var end = start;
    while (end < atom_smarts.len and (atom_smarts[end] == '+' or atom_smarts[end] == '-')) end += 1;
    if (end < atom_smarts.len and atom_smarts[end] >= '1' and atom_smarts[end] <= '9') end += 1;
    return atom_smarts[start..end];
}

/// rdchiral's `re.search('\:[0-9]+\]', atom.GetSmarts())`.
fn labelText(atom_smarts: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (std.mem.indexOfScalarPos(u8, atom_smarts, i, ':')) |colon| {
        var end = colon + 1;
        while (end < atom_smarts.len and std.ascii.isDigit(atom_smarts[end])) end += 1;
        if (end > colon + 1 and end < atom_smarts.len and atom_smarts[end] == ']') return atom_smarts[colon .. end + 1];
        i = colon + 1;
    }
    return null;
}

/// `convert_atom_to_wildcard`.
fn convertAtomToWildcard(arena: Allocator, m: *const Mol, idx: AtomIdx, atom_smarts: []const u8) Allocator.Error![]const u8 {
    const a = m.atoms.items[idx];
    var symbol: []const u8 = undefined;
    if (m.degree(idx) == 1) {
        symbol = try std.fmt.allocPrint(arena, "[{s};D1;H{d}", .{ element.symbol(a.atomic_num), a.totalHs() });
        if (a.formal_charge != 0) {
            // rdchiral calls `.group()` on the search result; an atom with a
            // charge always has one in its SMILES.
            const charges = chargeText(atom_smarts) orelse "";
            symbol = try replaceAll(arena, symbol, ";D1", try std.fmt.allocPrint(arena, ";{s};D1", .{charges}));
        }
    } else {
        var s: std.ArrayList(u8) = .empty;
        try s.append(arena, '[');
        if (a.atomic_num != 6) {
            try s.print(arena, "#{d};", .{a.atomic_num});
            if (a.is_aromatic) try s.appendSlice(arena, "a;");
        } else if (a.is_aromatic) {
            try s.appendSlice(arena, "c;");
        } else try s.appendSlice(arena, "C;");
        if (a.formal_charge != 0) {
            if (chargeText(atom_smarts)) |c| {
                try s.appendSlice(arena, c);
                try s.append(arena, ';');
            }
        }
        if (s.items[s.items.len - 1] == ';') s.items.len -= 1;
        symbol = s.items;
    }
    if (labelText(atom_smarts)) |label| {
        return std.fmt.allocPrint(arena, "{s}{s}", .{ symbol, label });
    }
    return std.fmt.allocPrint(arena, "{s}]", .{symbol});
}

fn containsAtom(list: []const AtomIdx, atom: AtomIdx) bool {
    return std.mem.indexOfScalar(AtomIdx, list, atom) != null;
}

/// `expand_atoms_to_use`: one step of the radius.
fn expandAtomsToUse(
    arena: Allocator,
    m: *const Mol,
    atoms_to_use: []const AtomIdx,
    groups: []const Group,
    replacements: *std.ArrayList(Replacement),
    atom_smarts: []const []const u8,
) Allocator.Error!std.ArrayList(AtomIdx) {
    var new: std.ArrayList(AtomIdx) = .empty;
    try new.appendSlice(arena, atoms_to_use);
    for (0..m.numAtoms()) |i| {
        const idx: AtomIdx = @intCast(i);
        if (!containsAtom(atoms_to_use, idx)) continue;
        for (groups) |g| {
            if (!containsAtom(g.add_if, idx)) continue;
            for (g.match) |x| {
                if (containsAtom(atoms_to_use, x)) continue;
                try new.append(arena, x);
                try replacements.append(arena, .{ .atom = x, .symbol = try convertAtomToWildcard(arena, m, x, atom_smarts[x]) });
            }
        }
        for (m.bondsOf(idx)) |bi| {
            try expandAtomsToUseAtom(arena, m, &new, m.neighbor(idx, bi), groups, replacements, atom_smarts);
        }
    }
    return new;
}

/// `expand_atoms_to_use_atom`.
fn expandAtomsToUseAtom(
    arena: Allocator,
    m: *const Mol,
    atoms_to_use: *std.ArrayList(AtomIdx),
    idx: AtomIdx,
    groups: []const Group,
    replacements: *std.ArrayList(Replacement),
    atom_smarts: []const []const u8,
) Allocator.Error!void {
    var found_in_group = false;
    for (groups) |g| {
        if (!containsAtom(g.add_if, idx)) continue;
        for (g.match) |x| {
            if (containsAtom(atoms_to_use.items, x)) continue;
            try atoms_to_use.append(arena, x);
            try replacements.append(arena, .{ .atom = x, .symbol = try convertAtomToWildcard(arena, m, x, atom_smarts[x]) });
        }
        found_in_group = true;
    }
    if (found_in_group) return;
    if (containsAtom(atoms_to_use.items, idx)) return;
    try atoms_to_use.append(arena, idx);
    try replacements.append(arena, .{ .atom = idx, .symbol = try convertAtomToWildcard(arena, m, idx, atom_smarts[idx]) });
}

/// `expand_changed_atom_tags`: map numbers in the reactant fragments that
/// are not changed atoms.
fn expandChangedAtomTags(arena: Allocator, changed: []const u32, reactant_fragments: []const u8) Allocator.Error![]const u32 {
    var out: std.ArrayList(u32) = .empty;
    var it = LabelIterator{ .text = reactant_fragments };
    while (it.next()) |l| {
        const tag = std.fmt.parseInt(u32, reactant_fragments[l.start..l.end], 10) catch continue;
        if (!contains(changed, tag)) try out.append(arena, tag);
    }
    return out.items;
}

/// Matches of `\:([0-9]+)\]` in a template, left to right: `start..end`
/// is the number.
const LabelIterator = struct {
    text: []const u8,
    pos: usize = 0,

    const Label = struct { start: usize, end: usize };

    fn next(self: *LabelIterator) ?Label {
        while (std.mem.indexOfScalarPos(u8, self.text, self.pos, ':')) |colon| {
            var end = colon + 1;
            while (end < self.text.len and std.ascii.isDigit(self.text[end])) end += 1;
            if (end > colon + 1 and end < self.text.len and self.text[end] == ']') {
                self.pos = end + 1;
                return .{ .start = colon + 1, .end = end };
            }
            self.pos = colon + 1;
        }
        return null;
    }
};

/// The canonical isomeric SMILES of a molecule without its map numbers
/// (rdchiral's `mols_changed` entries, compared for `dimer_only`).
fn canonicalWithoutMaps(arena: Allocator, m: *const Mol) Allocator.Error![]const u8 {
    var copy = try m.clone(arena);
    for (copy.atoms.items) |*a| a.atom_map = 0;
    return smiles_writer.write(arena, &copy, .{});
}

/// The molecule's atoms `atoms` and the bonds between them, in the
/// molecule's order (RDKit's atoms and bonds "in play"), with what
/// `MolFragmentToSmiles` ranks by.
const FragmentMol = struct {
    frag: Mol,
    /// Fragment index of each molecule atom, or null.
    map: []?AtomIdx,
    /// Molecule index of each fragment atom.
    parent: []AtomIdx,
    options: frag_smiles.FragmentOptions,
};

fn buildFragment(arena: Allocator, m: *Mol, atoms: []const AtomIdx, symbols: []const []const u8, bond_symbol: ?[]const u8) Allocator.Error!FragmentMol {
    const n = m.numAtoms();
    const in_play = try arena.alloc(bool, n);
    @memset(in_play, false);
    for (atoms) |a| in_play[a] = true;
    const map = try arena.alloc(?AtomIdx, n);
    @memset(map, null);
    var parent: std.ArrayList(AtomIdx) = .empty;
    var frag = Mol.init(arena);
    var frag_symbols: std.ArrayList([]const u8) = .empty;
    for (m.atoms.items, 0..) |a, i| {
        if (!in_play[i]) continue;
        var copy = a;
        copy.atom_map = 0;
        copy.explicit_valence = -1;
        copy.implicit_hs = -1;
        // The atom keeps its hydrogens: its neighbours outside the fragment
        // are counted separately.
        copy.explicit_hs = a.totalHs();
        copy.no_implicit = true;
        map[i] = try frag.addAtom(copy);
        try parent.append(arena, @intCast(i));
        try frag_symbols.append(arena, symbols[i]);
    }
    const bond_parent = try arena.alloc(BondIdx, m.numBonds());
    var bond_in_frag = try arena.alloc(?BondIdx, m.numBonds());
    @memset(bond_in_frag, null);
    for (m.bonds.items, 0..) |b, i| {
        if (!in_play[b.begin] or !in_play[b.end]) continue;
        const bi = try frag.addBond(map[b.begin].?, map[b.end].?, b.order);
        frag.bonds.items[bi].is_aromatic = b.is_aromatic;
        bond_parent[bi] = @intCast(i);
        bond_in_frag[i] = bi;
    }
    // Double-bond marks as RDKit has them after reading the SMILES: the
    // legacy E/Z labels and their reference atoms, the substituents of
    // higher legacy CIP rank. Then adjusted the way `MolFragmentToSmiles`
    // adjusts them: a reference atom outside the fragment is replaced by
    // the first neighbour in it (which can be the other atom of the double
    // bond), or the mark is dropped.
    const stereo = try arena.alloc(frag_smiles.ParentBondStereo, m.numBonds());
    const refs = try arena.alloc([2]AtomIdx, m.numBonds());
    @memset(stereo, .none);
    var any_stereo = false;
    for (m.bonds.items) |b| any_stereo = any_stereo or (b.order == .double and b.stereo != .none);
    if (any_stereo) {
        var unmapped = try m.clone(arena);
        for (unmapped.atoms.items) |*a| a.atom_map = 0;
        const labels = try legacy_cip.assign(arena, &unmapped);
        for (labels.bonds, labels.bond_refs, stereo, refs) |l, r, *st, *rf| {
            st.* = switch (l) {
                .none => .none,
                .e => .e,
                .z => .z,
            };
            rf.* = r;
        }
    }
    for (m.bonds.items, 0..) |b, i| {
        if (stereo[i] == .none or bond_in_frag[i] == null) continue;
        for ([2]AtomIdx{ b.begin, b.end }, 0..) |end_atom, k| {
            if (in_play[refs[i][k]]) continue;
            if (m.degree(end_atom) <= 2) {
                stereo[i] = .none;
                break;
            }
            const replacement = for (m.bondsOf(end_atom)) |nbi| {
                const nb = m.neighbor(end_atom, nbi);
                if (nb != refs[i][k] and in_play[nb]) break nb;
            } else null;
            if (replacement) |r| {
                refs[i][k] = r;
                stereo[i] = switch (stereo[i]) {
                    .z, .cis => .trans,
                    else => .cis,
                };
            } else {
                stereo[i] = .none;
                break;
            }
        }
    }
    const parent_bond_slice = try arena.dupe(BondIdx, bond_parent[0..frag.numBonds()]);
    const ps = try arena.create(frag_smiles.ParentStereo);
    ps.* = .{
        .mol = m,
        .parent_atom = parent.items,
        .parent_bond = parent_bond_slice,
        .frag_bond = bond_in_frag,
        .stereo = stereo,
        .refs = refs,
    };

    const fn_atoms = frag.numAtoms();
    const extra_hs = try arena.alloc(u32, fn_atoms);
    for (parent.items, extra_hs, 0..) |p, *e, fi| e.* = m.degree(p) - frag.degree(@intCast(fi));

    // Ring membership is the molecule's: RDKit 2026.09's working copy
    // keeps the molecule's rings, also those that leave the fragment.
    const ring_count = try arena.alloc(u16, fn_atoms);
    const bond_in_ring = try arena.alloc(bool, frag.numBonds());
    const info = try m.ringInfo();
    for (parent.items, ring_count) |p, *c| c.* = info.atom_ring_count[p];
    for (bond_in_ring, 0..) |*r, fb| r.* = info.bond_ring_count[bond_parent[fb]] > 0;
    return .{
        .frag = frag,
        .map = map,
        .parent = parent.items,
        .options = .{
            .symbols = frag_symbols.items,
            .bond_symbol = bond_symbol,
            .extra_hs = extra_hs,
            .ring_count = ring_count,
            .bond_in_ring = bond_in_ring,
            .parent_stereo = ps,
        },
    };
}

/// `MolFragmentToSmiles(mol, atoms, atomSymbols=symbols, allBondsExplicit=True,
/// isomericSmiles=True)` (with `bondSymbols` all `bond_symbol` when given).
fn writeFragment(arena: Allocator, m: *Mol, atoms: []const AtomIdx, symbols: []const []const u8, bond_symbol: ?[]const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
    var f = try buildFragment(arena, m, atoms, symbols, bond_symbol);
    _ = try frag_smiles.writeFragment(arena, &f.frag, f.options, out);
}

/// The fragment text with tetrahedral marks that agree with the molecule:
/// the loop of `get_fragments_for_changed_atoms` that flips marks until
/// RDKit finds the fragment in the molecule with chirality. Null where
/// rdchiral raises (no consistent marks after 100 flips).
fn consistentFragment(arena: Allocator, m: *Mol, atoms: []const AtomIdx, symbols_in: []const []const u8) Allocator.Error!?[]const u8 {
    const symbols = try arena.dupe([]const u8, symbols_in);
    var flips: usize = 0;
    while (true) {
        var f = try buildFragment(arena, m, atoms, symbols, null);
        var out: std.ArrayList(u8) = .empty;
        const stack = try frag_smiles.writeFragment(arena, &f.frag, f.options, &out);
        // rdchiral skips the check for fragments of more than six pieces.
        if (std.mem.count(u8, out.items, ".") > 5) return out.items;
        const matched = (try matchedAtoms(arena, m, out.items)) orelse return null;
        const orders = try writtenNeighbors(arena, &f.frag, stack);
        // rdchiral flips one mark per round, of an atom the matches miss,
        // picked at random; zchem takes one whose mark is wrong if there is
        // one, else the lowest map number.
        var wrong: ?AtomIdx = null;
        var wrong_key: u64 = std.math.maxInt(u64);
        for (f.parent, 0..) |p, fi| {
            const sym = symbols[p];
            if (std.mem.indexOfScalar(u8, sym, '@') == null or labelText(sym) == null) continue;
            if (matched[p]) continue;
            const written: ChiralTag = if (std.mem.indexOf(u8, sym, "@@") != null) .cw else .ccw;
            const known_wrong = if (expectedMark(m, p, f.parent, orders[fi])) |c| c != written else false;
            const key = (@as(u64, @intFromBool(!known_wrong)) << 32) | m.atoms.items[p].atom_map;
            if (key < wrong_key) {
                wrong = p;
                wrong_key = key;
            }
        }
        const p = wrong orelse return out.items;
        if (flips == 100) return null;
        const sym = symbols[p];
        symbols[p] = if (std.mem.indexOf(u8, sym, "@@") != null)
            try replaceAll(arena, sym, "@@", "@")
        else
            try replaceAll(arena, sym, "@", "@@");
        flips += 1;
    }
}

/// Which atoms of `m` some match of the fragment `text`, read as SMARTS,
/// covers when chirality is checked (rdchiral's `GetSubstructMatches(...,
/// useChirality=True)` and the union of the matches). Null when the text
/// does not read as SMARTS.
fn matchedAtoms(arena: Allocator, m: *Mol, text: []const u8) Allocator.Error!?[]bool {
    var q = smarts.parse(arena, text, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer q.deinit();
    const covered = try arena.alloc(bool, m.numAtoms());
    @memset(covered, false);
    var list = try substructure.allMatches(arena, m, &q, .{ .uniquify = true, .use_chirality = true });
    for (0..list.len()) |k| {
        for (list.get(k)) |a| covered[a] = true;
    }
    return covered;
}

/// One fragment atom's neighbours in the written order that SMILES
/// chirality refers to: the atom it was reached from, a hydrogen in its
/// bracket, ring-closure partners, then branches and the next atom.
/// `has_from` says whether the first entry is the atom it came from.
const Written = struct {
    nbrs: []const AtomIdx,
    has_from: bool,
};

fn writtenNeighbors(arena: Allocator, frag: *const Mol, stack: []const frag_smiles.StackElem) Allocator.Error![]Written {
    const n = frag.numAtoms();
    const lists = try arena.alloc(std.ArrayList(AtomIdx), n);
    @memset(lists, .empty);
    const has_from = try arena.alloc(bool, n);
    @memset(has_from, false);
    var current: ?AtomIdx = null;
    for (stack, 0..) |elem, k| switch (elem) {
        .atom => |a| {
            const prev_bond = k > 0 and stack[k - 1] == .bond;
            if (prev_bond) {
                const left = stack[k - 1].bond.left;
                try lists[a].append(arena, left);
                has_from[a] = true;
                try lists[left].append(arena, a);
            }
            current = a;
        },
        .ring => |r| {
            const cur = current.?;
            try lists[cur].append(arena, frag.neighbor(cur, r.bond));
        },
        else => {},
    };
    const out = try arena.alloc(Written, n);
    for (out, lists, has_from) |*o, l, h| o.* = .{ .nbrs = l.items, .has_from = h };
    return out;
}

/// RDKit's `countSwapsToInterconvert`, modulo 2.
fn oddSwaps(ref: []const i64, probe_in: []const i64) bool {
    var buf: [16]i64 = undefined;
    const probe = buf[0..probe_in.len];
    @memcpy(probe, probe_in);
    var swaps: usize = 0;
    for (ref, 0..) |r, k| {
        if (probe[k] == r) continue;
        const at = std.mem.indexOfScalarPos(i64, probe, k, r) orelse return false;
        std.mem.swap(i64, &probe[k], &probe[at]);
        swaps += 1;
    }
    return swaps % 2 == 1;
}

/// The mark (`@` = ccw, `@@` = cw) a fragment atom written with neighbour
/// order `w` needs for RDKit's chiral substructure match to accept it at
/// molecule atom `p` (`SubstructMatch.cpp`, the chirality check of the
/// final match functor). Null when the match ignores the mark (fewer than
/// three neighbours in the fragment) or the atom has no configuration.
fn expectedMark(m: *const Mol, p: AtomIdx, parent: []const AtomIdx, w: Written) ?ChiralTag {
    const a = m.atoms.items[p];
    if (a.chiral_tag != .cw and a.chiral_tag != .ccw) return null;
    const heavy = w.nbrs.len;
    if (heavy < 3 or heavy > 8 or m.degree(p) > 8) return null;
    // The molecule's order: its bonds, then the hydrogen.
    var mol_order: [8]i64 = undefined;
    for (m.bondsOf(p), 0..) |bi, k| mol_order[k] = m.neighbor(p, bi);
    const deg = m.degree(p);
    // The fragment's order mapped onto the molecule, neighbours it leaves
    // out at the end.
    var target: [8]i64 = undefined;
    for (w.nbrs, 0..) |x, k| target[k] = parent[x];
    var t = heavy;
    for (mol_order[0..deg]) |x| {
        if (std.mem.indexOfScalar(i64, target[0..heavy], x) == null) {
            target[t] = x;
            t += 1;
        }
    }
    if (t != deg) return null;
    var tag = a.chiral_tag;
    if (oddSwaps(mol_order[0..deg], target[0..deg])) tag = tag.flipped();
    // A hydrogen written in the bracket sits after the atom the centre was
    // reached from (first if none); the order above has it last.
    if (a.totalHs() > 0) {
        const pos: usize = if (w.has_from) 1 else 0;
        if ((heavy - pos) % 2 == 1) tag = tag.flipped();
    }
    return tag;
}

/// `canonicalize_transform`: each side sorted (`canonicalize_template`),
/// then the map numbers renumbered (`reassign_atom_mapping`).
fn canonicalizeTransform(arena: Allocator, transform: []const u8) Allocator.Error![]const u8 {
    const split = std.mem.indexOf(u8, transform, ">>").?;
    const reordered = try std.fmt.allocPrint(arena, "{s}>>{s}", .{
        try canonicalizeTemplate(arena, transform[0..split]),
        try canonicalizeTemplate(arena, transform[split + 2 ..]),
    });
    return reassignAtomMapping(arena, reordered);
}

/// `re.sub('\:[0-9]+\]', ']', text)`.
fn stripLabels(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var it = LabelIterator{ .text = text };
    var last: usize = 0;
    while (it.next()) |l| {
        try out.appendSlice(arena, text[last .. l.start - 1]);
        last = l.end;
    }
    try out.appendSlice(arena, text[last..]);
    return out.items;
}

const Keyed = struct { key: []const u8, value: []const u8 };

fn lessKeyed(_: void, a: Keyed, b: Keyed) bool {
    return std.mem.order(u8, a.key, b.key) == .lt;
}

/// `canonicalize_template`: the fragments of each molecule, then the
/// molecules, sorted by their text without map numbers (stable).
fn canonicalizeTemplate(arena: Allocator, template: []const u8) Allocator.Error![]const u8 {
    const nolabels = try stripLabels(arena, template);
    const inner = if (template.len >= 2) template[1 .. template.len - 1] else template;
    const inner_nolabels = if (nolabels.len >= 2) nolabels[1 .. nolabels.len - 1] else nolabels;
    var mols: std.ArrayList(Keyed) = .empty;
    var it = std.mem.splitSequence(u8, inner, ").(");
    var it_nl = std.mem.splitSequence(u8, inner_nolabels, ").(");
    while (it.next()) |mol_text| {
        const mol_nl = it_nl.next().?;
        var frags: std.ArrayList(Keyed) = .empty;
        var fi = std.mem.splitScalar(u8, mol_text, '.');
        var fi_nl = std.mem.splitScalar(u8, mol_nl, '.');
        while (fi.next()) |f| try frags.append(arena, .{ .key = fi_nl.next().?, .value = f });
        std.mem.sort(Keyed, frags.items, {}, lessKeyed);
        var value: std.ArrayList(u8) = .empty;
        var key: std.ArrayList(u8) = .empty;
        for (frags.items, 0..) |f, k| {
            if (k > 0) {
                try value.append(arena, '.');
                try key.append(arena, '.');
            }
            try value.appendSlice(arena, f.value);
            try key.appendSlice(arena, f.key);
        }
        try mols.append(arena, .{ .key = key.items, .value = value.items });
    }
    std.mem.sort(Keyed, mols.items, {}, lessKeyed);
    var out: std.ArrayList(u8) = .empty;
    try out.append(arena, '(');
    for (mols.items, 0..) |m, k| {
        if (k > 0) try out.appendSlice(arena, ").(");
        try out.appendSlice(arena, m.value);
    }
    try out.append(arena, ')');
    return out.items;
}

/// `reassign_atom_mapping`: map numbers renumbered 1, 2, ... in order of
/// first appearance.
fn reassignAtomMapping(arena: Allocator, transform: []const u8) Allocator.Error![]const u8 {
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    var counter: u32 = 1;
    var out: std.ArrayList(u8) = .empty;
    var it = LabelIterator{ .text = transform };
    var last: usize = 0;
    while (it.next()) |l| {
        const label = transform[l.start..l.end];
        const gop = try seen.getOrPut(arena, label);
        if (!gop.found_existing) {
            gop.value_ptr.* = counter;
            counter += 1;
        }
        try out.appendSlice(arena, transform[last..l.start]);
        try out.print(arena, "{d}", .{gop.value_ptr.*});
        last = l.end;
    }
    try out.appendSlice(arena, transform[last..]);
    return out.items;
}

/// `rxn_canonical_split[0][1:-1].replace(').(', '.')`.
fn intramolecular(arena: Allocator, side: []const u8) Allocator.Error![]const u8 {
    const inner = if (side.len >= 2) side[1 .. side.len - 1] else side;
    return replaceAll(arena, inner, ").(", ".");
}

// ---------------------------------------------------------------------------

const testing = std.testing;

fn expectTemplate(rxn: []const u8, expected: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ex = try Extractor.init(testing.allocator);
    defer ex.deinit();
    const outcome = try ex.extractReactionSmiles(arena, rxn);
    switch (outcome) {
        .template => |t| try testing.expectEqualStrings(expected, t.reaction_smarts),
        .failure => |f| {
            std.debug.print("failure: {s}\n", .{@tagName(f)});
            return error.TestUnexpectedResult;
        },
    }
}

// Templates written by rdchiral's `extract_from_reaction` (RDKit 2026.09.2).
test "rdchiral templates" {
    try expectTemplate(
        "[CH3:1][C:2](=[O:3])[OH:4].[NH2:5][CH3:6]>>[CH3:1][C:2](=[O:3])[NH:5][CH3:6]",
        "[C;D1;H3:1]-[C;H0;D3;+0:2](=[O;D1;H0:3])-[NH;D2;+0:6]-[C;D1;H3:5]>>[C;D1;H3:1]-[C;H0;D3;+0:2](=[O;D1;H0:3])-[OH;D1;+0:4].[C;D1;H3:5]-[NH2;D1;+0:6]",
    );
}

test "a dative bond in the reaction SMILES is not an arrow" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    var ex = try Extractor.init(testing.allocator);
    defer ex.deinit();
    const outcome = try ex.extractReactionSmiles(arena_state.allocator(), "[CH3:1][Cl:2].[NH3:3]->[Cu:4]>>[CH3:1][NH2:3]->[Cu:4]");
    try testing.expect(outcome == .template);
}

test "chirality of an atom whose ring closures close out of number order" {
    // Atom 2 opens rings 2 and 1; ring 2 closes first. RDKit numbers the
    // ring-1 bond first all the same, and the `@` in the template is
    // relative to that order (rdchiral 1.1 with RDKit 2026.09.2 gives this
    // template; zchem gave `@@` when it ordered closures as they close).
    try expectTemplate(
        "[Cl:11][S:12](=[O:13])[Cl:14].[OH:1][C@@:2]21[CH2:3][CH2:4][CH2:5][CH2:6][C@@H:7]2[CH2:8][CH2:9][CH2:10]1>>[Cl:11][C@@:2]21[CH2:3][CH2:4][CH2:5][CH2:6][C@@H:7]2[CH2:8][CH2:9][CH2:10]1",
        "[C:1]-[C@;H0;D4;+0:2](-[Cl;H0;D1;+0:6])(-[C:4])-[C:5]>>[C:1]-[C@;H0;D4;+0:2](-[OH;D1;+0:3])(-[C:4])-[C:5].[Cl;H0;D1;+0:6]-[S;H0;D3;+0:7](-[Cl;H0;D1;+0:8])=[O;H0;D1;+0:9]",
    );
}
