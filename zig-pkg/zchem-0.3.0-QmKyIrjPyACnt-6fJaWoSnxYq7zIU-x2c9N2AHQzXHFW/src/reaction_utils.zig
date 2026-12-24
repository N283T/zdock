//! Reaction utilities after RDKit's `ReactionUtils.cpp`, `Reaction.cpp`,
//! `ReactionRunner.cpp` (`reduceProductToSideChains`) and `SanitizeRxn.cpp`:
//! moving unmapped templates to the agents, finding the atoms a reaction
//! changes, testing which templates a molecule matches, substructure search
//! between reactions, side chains of a product, and the clean-up RDKit runs
//! on reactions read from files.
//!
//! The functions work on `reaction_io.ChemicalReaction`. Template queries
//! are matched as RDKit matches them: SMARTS templates as written, SMILES
//! and RXN templates as RDKit matches a plain atom (element, charge,
//! isotope).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const aromaticity = @import("aromaticity.zig");
const valence = @import("valence.zig");
const reaction = @import("reaction.zig");
const rio = @import("reaction_io.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Query = query_mod.Query;
const ChemicalReaction = rio.ChemicalReaction;
const Template = rio.Template;
const Role = rio.Role;

/// RDKit's `isReactionTemplateMoleculeAgent`: fewer than `threshold` of the
/// heavy atoms carry (distinct) map numbers.
pub fn isTemplateAgent(scratch: Allocator, t: *const Template, threshold: f64) Allocator.Error!bool {
    const mapped = try t.numMappedAtoms(scratch);
    const heavy = t.numHeavyAtoms();
    return !(heavy > 0 and @as(f64, @floatFromInt(mapped)) / @as(f64, @floatFromInt(heavy)) >= threshold);
}

/// RDKit's `RemoveUnmappedReactantTemplates` (default threshold 0.2):
/// reactant templates that are agents by `isTemplateAgent` leave the
/// reactants; they join the agents when `move_to_agents` is set.
pub fn removeUnmappedReactantTemplates(rxn: *ChemicalReaction, threshold: f64, move_to_agents: bool) Allocator.Error!void {
    return removeUnmapped(rxn, .reactant, threshold, move_to_agents);
}

/// The same for products (`RemoveUnmappedProductTemplates`).
pub fn removeUnmappedProductTemplates(rxn: *ChemicalReaction, threshold: f64, move_to_agents: bool) Allocator.Error!void {
    return removeUnmapped(rxn, .product, threshold, move_to_agents);
}

fn removeUnmapped(rxn: *ChemicalReaction, role: Role, threshold: f64, move_to_agents: bool) Allocator.Error!void {
    const a = rxn.allocator();
    const list = rxn.templates(role);
    var kept: std.ArrayList(Template) = .empty;
    for (list.items) |t| {
        if (try isTemplateAgent(a, &t, threshold)) {
            if (move_to_agents) try rxn.agents.append(a, t);
        } else {
            try kept.append(a, t);
        }
    }
    list.* = kept;
}

/// RDKit's `RemoveAgentTemplates`.
pub fn removeAgentTemplates(rxn: *ChemicalReaction) void {
    rxn.agents = .empty;
}

// ---------------------------------------------------------------------------
// Reacting atoms

const TemplateAtomRef = struct { t: *const Template, atom: AtomIdx };

fn mappedAtom(list: []const Template, map: u32) ?TemplateAtomRef {
    var found: ?TemplateAtomRef = null;
    for (list) |*t| {
        for (t.mol.atoms.items, 0..) |a, i| {
            // Later atoms win, as RDKit's map overwrites.
            if (a.atom_map == map) found = .{ .t = t, .atom = @intCast(i) };
        }
    }
    return found;
}

/// RDKit's `isChangedAtom`.
fn isChangedAtom(rt: *const Template, r: AtomIdx, pt: *const Template, p: AtomIdx) bool {
    const r_atom = rt.mol.atoms.items[r];
    const p_atom = pt.mol.atoms.items[p];
    if (r_atom.atomic_num != p_atom.atomic_num and p_atom.atomic_num > 0) return true;
    if (rt.mol.degree(r) != pt.mol.degree(p)) return true;
    if (p_atom.atomic_num > 0 and rt.atoms[r].complex) return true;

    // Bond layout: every reactant neighbour mapped, every product
    // neighbour's bond present and unchanged.
    for (rt.mol.bondsOf(r)) |bi| {
        if (rt.mol.atoms.items[rt.mol.bonds.items[bi].other(r)].atom_map == 0) return true;
    }
    for (pt.mol.bondsOf(p)) |pbi| {
        const nbr = pt.mol.bonds.items[pbi].other(p);
        const map = pt.mol.atoms.items[nbr].atom_map;
        if (map == 0) continue;
        var rbi: ?u32 = null;
        for (rt.mol.bondsOf(r)) |bi| {
            const o = rt.mol.bonds.items[bi].other(r);
            if (rt.mol.atoms.items[o].atom_map == map) rbi = bi;
        }
        const rb_idx = rbi orelse return true;
        const rb = rt.mol.bonds.items[rb_idx];
        const pb = pt.mol.bonds.items[pbi];
        const r_info = rt.bonds[rb_idx];
        const p_info = pt.bonds[pbi];
        const r_query = r_info.kind != .plain;
        const p_query = p_info.kind != .plain;
        if (r_query) {
            if (!p_query) return true;
            if (p_info.kind == .any) continue;
            if (rb.order == .single and pb.order == .single and
                ((r_info.kind == .bond_or and p_info.kind == .bond_or) or
                    (r_info.kind == .single_or_aromatic and p_info.kind == .single_or_aromatic))) continue;
            if (rb.order == pb.order and r_info.kind == .order and p_info.kind == .order) continue;
            return true;
        } else if (p_query) {
            if (p_info.kind != .any) return true;
        } else if (rdType(rb) != rdType(pb)) return true;
    }
    return false;
}

fn rdType(b: mol_mod.Bond) mol_mod.BondOrder {
    return if (b.is_aromatic) .aromatic else b.order;
}

/// RDKit's `getReactingAtoms`: for each reactant template, the atoms the
/// reaction changes. Unmapped atoms count unless `mapped_only`; mapped
/// atoms count when the product atom differs in element, degree or
/// bonds, or the reactant atom is a complex query. The caller owns the
/// result (free each list, then the outer slice).
pub fn getReactingAtoms(gpa: Allocator, rxn: *const ChemicalReaction, mapped_only: bool) Allocator.Error![][]AtomIdx {
    const out = try gpa.alloc([]AtomIdx, rxn.reactants.items.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |l| gpa.free(l);
        gpa.free(out);
    }
    for (rxn.reactants.items, out) |*t, *slot| {
        var list: std.ArrayList(AtomIdx) = .empty;
        errdefer list.deinit(gpa);
        for (t.mol.atoms.items, 0..) |a, i| {
            if (a.atom_map == 0) {
                if (!mapped_only) try list.append(gpa, @intCast(i));
                continue;
            }
            const p = mappedAtom(rxn.products.items, a.atom_map) orelse continue;
            if (isChangedAtom(t, @intCast(i), p.t, p.atom)) try list.append(gpa, @intCast(i));
        }
        slot.* = try list.toOwnedSlice(gpa);
        done += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Matching templates

/// The query RDKit matches a template with: SMARTS templates as read, the
/// others as RDKit's query atoms made from plain atoms.
pub fn templateQuery(gpa: Allocator, rxn: *const ChemicalReaction, t: *const Template) (Allocator.Error || error{InvalidSmarts})!Query {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var text: std.ArrayList(u8) = .empty;
    if (rxn.origin == .smarts and t.source != null) {
        try text.appendSlice(a, t.source.?);
    } else {
        try rio.writeTemplateSmarts(a, &text, t, .engine, rxn.origin, .reactant);
    }
    return smarts.parse(gpa, text.items, null);
}

/// Indices of the templates of `role` that match the (sanitized) molecule
/// (RDKit: `IsMoleculeReactantOfReaction`, `IsMoleculeProductOfReaction`,
/// with all matches). The caller owns the result.
pub fn matchingTemplates(gpa: Allocator, rxn: *const ChemicalReaction, role: Role, mol: *Mol) (Allocator.Error || error{InvalidSmarts})![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    for (rxn.templatesConst(role), 0..) |*t, i| {
        var q = try templateQuery(gpa, rxn, t);
        defer q.deinit();
        if (try substructure.hasMatch(gpa, mol, &q, .{})) try out.append(gpa, @intCast(i));
    }
    return out.toOwnedSlice(gpa);
}

/// Whether the molecule matches some reactant template.
pub fn isMoleculeReactantOfReaction(gpa: Allocator, rxn: *const ChemicalReaction, mol: *Mol) (Allocator.Error || error{InvalidSmarts})!bool {
    const which = try matchingTemplates(gpa, rxn, .reactant, mol);
    defer gpa.free(which);
    return which.len > 0;
}

/// Whether the molecule matches some product template.
pub fn isMoleculeProductOfReaction(gpa: Allocator, rxn: *const ChemicalReaction, mol: *Mol) (Allocator.Error || error{InvalidSmarts})!bool {
    const which = try matchingTemplates(gpa, rxn, .product, mol);
    defer gpa.free(which);
    return which.len > 0;
}

/// Whether some template of `role` in `query_rxn` matches some template of
/// the same role in `rxn` (the template taken as a molecule).
fn roleMatch(gpa: Allocator, rxn: *const ChemicalReaction, query_rxn: *const ChemicalReaction, role: Role) (Allocator.Error || error{InvalidSmarts})!bool {
    const targets = rxn.templatesConst(role);
    const queries = query_rxn.templatesConst(role);
    if (targets.len < queries.len) return false;
    if (queries.len == 0) return true;
    for (targets) |*t| {
        var target = try t.mol.clone(gpa);
        defer target.deinit();
        for (queries) |*qt| {
            var q = try templateQuery(gpa, query_rxn, qt);
            defer q.deinit();
            if (try substructure.hasMatch(gpa, &target, &q, .{})) return true;
        }
    }
    return false;
}

/// RDKit's `HasReactionSubstructMatch`: the reactant (and product, and with
/// `include_agents` agent) templates of `query_rxn` are found in those of
/// `rxn`.
pub fn hasReactionSubstructMatch(gpa: Allocator, rxn: *const ChemicalReaction, query_rxn: *const ChemicalReaction, include_agents: bool) (Allocator.Error || error{InvalidSmarts})!bool {
    if (!try roleMatch(gpa, rxn, query_rxn, .reactant)) return false;
    if (!try roleMatch(gpa, rxn, query_rxn, .product)) return false;
    if (include_agents and !try roleMatch(gpa, rxn, query_rxn, .agent)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Side chains

/// RDKit's `ReduceProductToSideChains`: the atoms of a product (as
/// `reaction.Reaction.runReactants` returns it, unsanitized) that did not
/// come from the product template, with a dummy atom (carrying the map
/// number of the template atom) wherever a template atom held on to them
/// when `add_dummy_atoms` is set. `template` is the product template the
/// product was made from.
pub fn reduceProductToSideChains(gpa: Allocator, product: *const Mol, template: *const reaction.ProductTemplate, add_dummy_atoms: bool) Allocator.Error!Mol {
    const n_template = template.atoms.len;
    const n = product.numAtoms();
    var out = Mol.init(gpa);
    errdefer out.deinit();
    const new_index = try gpa.alloc(u32, n);
    defer gpa.free(new_index);
    for (0..n) |i| {
        if (i < n_template) {
            new_index[i] = std.math.maxInt(u32);
            continue;
        }
        var atom = product.atoms.items[i];
        atom.atom_map = 0;
        new_index[i] = try out.addAtom(atom);
    }
    for (product.bonds.items) |b| {
        if (b.begin < n_template or b.end < n_template) continue;
        const bi = try out.addBond(new_index[b.begin], new_index[b.end], b.order);
        var copy = b;
        copy.begin = new_index[b.begin];
        copy.end = new_index[b.end];
        out.bonds.items[bi] = copy;
    }
    const dummy_of = try gpa.alloc(u32, n_template);
    defer gpa.free(dummy_of);
    @memset(dummy_of, std.math.maxInt(u32));
    if (add_dummy_atoms) {
        // RDKit walks the template atoms from the last to the first, adding
        // one dummy for each that holds side chains.
        var i: usize = n_template;
        while (i > 0) {
            i -= 1;
            for (product.bondsOf(@intCast(i))) |bi| {
                const b = product.bonds.items[bi];
                const nbr = b.other(@intCast(i));
                if (nbr < n_template) continue;
                if (dummy_of[i] == std.math.maxInt(u32)) {
                    dummy_of[i] = try out.addAtom(.{ .atomic_num = 0, .atom_map = template.atoms[i].atom_map, .no_implicit = true });
                }
                _ = try out.addBond(dummy_of[i], new_index[nbr], b.order);
            }
        }
    }
    // Cis/trans marks: a dummy stands for the template atom it replaced.
    for (product.bonds.items) |b| {
        if (b.stereo == .none or b.begin < n_template or b.end < n_template) continue;
        const nb = out.bondBetween(new_index[b.begin], new_index[b.end]).?;
        const bond = &out.bonds.items[nb];
        var ok = true;
        for (b.stereo_atoms, 0..) |s_atom, k| {
            const mapped = if (s_atom < n_template) dummy_of[s_atom] else new_index[s_atom];
            if (mapped == std.math.maxInt(u32)) ok = false else bond.stereo_atoms[k] = mapped;
        }
        if (!ok) bond.stereo = .none;
    }
    // Chirality tags refer to the order of bonds; a dummy takes the place
    // of the template atom it stands for.
    for (n_template..n) |i| {
        const ni = new_index[i];
        const atom = &out.atoms.items[ni];
        if (atom.chiral_tag == .none) continue;
        const ob = product.bondsOf(@intCast(i));
        const nb = out.bondsOf(ni);
        if (ob.len != nb.len or ob.len > 8) {
            atom.chiral_tag = .none;
            continue;
        }
        var old_order: [8]u32 = undefined;
        var new_order: [8]u32 = undefined;
        for (ob, 0..) |bi, k| {
            const o = product.bonds.items[bi].other(@intCast(i));
            old_order[k] = if (o < n_template) dummy_of[o] else new_index[o];
        }
        for (nb, 0..) |bi, k| new_order[k] = out.bonds.items[bi].other(ni);
        if (rio.permutationOdd(old_order[0..ob.len], new_order[0..nb.len])) atom.chiral_tag = atom.chiral_tag.flipped();
    }
    // Atropisomer marks likewise, a dummy in its template atom's place.
    if (atrop.hasAny(product)) {
        const image = try gpa.alloc(AtomIdx, n);
        defer gpa.free(image);
        for (image, 0..) |*m, i| m.* = if (i < n_template) dummy_of[i] else new_index[i];
        atrop.carryMarks(product, &out, image, &.{});
        nontetrahedral.carryMarks(product, &out, image, &.{});
    }
    valence.update(&out, false, null) catch {};
    return out;
}

// ---------------------------------------------------------------------------
// SanitizeRxn

pub const SanitizeOps = struct {
    rgroup_names: bool = true,
    atom_maps: bool = true,
    adjust_reactants: bool = true,
    merge_hs: bool = true,
    adjust_products: bool = true,
};

pub const SanitizeError = error{
    /// An R group label is used twice among the reactants, or a product
    /// R group is mapped differently from the reactant one.
    InvalidRGroups,
} || Allocator.Error;

/// RDKit's `SanitizeRxn` with its default operations and its default
/// adjustment parameters (`DefaultRxnAdjustParams`: aromaticity only):
///
/// - R-group names: unlabelled dummy atoms of reactants and products are
///   paired by their best guess at a label (isotope, map number) and get
///   R-group labels, and map numbers when they had none;
/// - atom maps: R groups of reactants without a map number get one, and
///   the product R groups with the same label get the same one;
/// - reactant and product templates are aromatized where their plain
///   atoms and bonds form aromatic rings;
/// - hydrogens: unmapped hydrogen atoms of the reactant templates are
///   merged into their neighbours as `!H0` queries (mapped hydrogens lose
///   their map number unless a product heavy atom has it).
pub fn sanitizeRxn(rxn: *ChemicalReaction, ops: SanitizeOps) SanitizeError!void {
    if (ops.rgroup_names) try fixRGroups(rxn);
    if (ops.atom_maps) try fixAtomMaps(rxn);
    if (ops.adjust_reactants) {
        for (rxn.reactants.items) |*t| try aromatize(rxn.allocator(), t);
    }
    if (ops.adjust_products) {
        for (rxn.products.items) |*t| try aromatize(rxn.allocator(), t);
    }
    if (ops.merge_hs) try fixHs(rxn);
}

fn maxRLabel(rxn: *const ChemicalReaction) u32 {
    var m: u32 = 0;
    inline for (.{ Role.reactant, Role.agent, Role.product }) |role| {
        for (rxn.templatesConst(role)) |*t| {
            for (t.atoms) |info| m = @max(m, info.rlabel);
        }
    }
    return m;
}

fn maxAtomMap(rxn: *const ChemicalReaction) u32 {
    var m: u32 = 0;
    inline for (.{ Role.reactant, Role.agent, Role.product }) |role| {
        for (rxn.templatesConst(role)) |*t| {
            for (t.mol.atoms.items) |a| m = @max(m, a.atom_map);
        }
    }
    return m;
}

const RAtom = struct { t: *Template, atom: u32, used: bool = false };

fn bestGuess(t: *const Template, i: u32) u32 {
    const info = t.atoms[i];
    const atom = t.mol.atoms.items[i];
    if (info.rlabel != 0) return info.rlabel;
    if (atom.isotope != 0) return atom.isotope;
    if (atom.atom_map != 0) return atom.atom_map;
    return 0;
}

fn setRLabel(t: *Template, i: u32, label: u32) void {
    const info = &t.atoms[i];
    info.rlabel = label;
    info.query = "*";
    info.kind = .null_query;
    info.complex = false;
    info.is_list = false;
    info.mdl_complex = true;
    info.smartsq = false;
    info.pattern_query = true;
    info.mdl_symbol = null;
    if (label > 0 and label < 999) t.mol.atoms.items[i].isotope = @intCast(label);
}

fn fixRGroups(rxn: *ChemicalReaction) SanitizeError!void {
    const a = rxn.allocator();
    var reactant_atoms: std.ArrayList(RAtom) = .empty;
    var product_atoms: std.ArrayList(RAtom) = .empty;
    for (rxn.reactants.items) |*t| {
        for (t.mol.atoms.items, 0..) |atom, i| {
            if (atom.atomic_num == 0 and t.atoms[i].rlabel == 0) try reactant_atoms.append(a, .{ .t = t, .atom = @intCast(i) });
        }
    }
    for (rxn.products.items) |*t| {
        for (t.mol.atoms.items, 0..) |atom, i| {
            if (atom.atomic_num == 0 and t.atoms[i].rlabel == 0) try product_atoms.append(a, .{ .t = t, .atom = @intCast(i) });
        }
    }
    if (reactant_atoms.items.len == 0 and product_atoms.items.len == 0) return;
    const max_rlabel = maxRLabel(rxn);
    const max_map = maxAtomMap(rxn);
    for (reactant_atoms.items) |r| {
        const guess = bestGuess(r.t, r.atom);
        if (guess == 0) continue;
        const r_map = r.t.mol.atoms.items[r.atom].atom_map;
        for (product_atoms.items) |*p| {
            if (p.used) continue;
            if (bestGuess(p.t, p.atom) != guess) continue;
            if (p.t.mol.atoms.items[p.atom].atom_map != r_map) continue;
            setRLabel(r.t, r.atom, max_rlabel + guess);
            setRLabel(p.t, p.atom, max_rlabel + guess);
            if (r_map == 0) {
                r.t.mol.atoms.items[r.atom].atom_map = max_map + guess;
                p.t.mol.atoms.items[p.atom].atom_map = max_map + guess;
            }
            p.used = true;
            break;
        }
    }
}

fn fixAtomMaps(rxn: *ChemicalReaction) SanitizeError!void {
    const a = rxn.allocator();
    const max_map = maxAtomMap(rxn);
    var maps: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    for (rxn.reactants.items) |*t| {
        for (t.atoms, 0..) |info, i| {
            if (info.rlabel == 0 or t.mol.atoms.items[i].atom_map != 0) continue;
            const entry = try maps.getOrPut(a, info.rlabel);
            if (entry.found_existing) return error.InvalidRGroups;
            entry.value_ptr.* = info.rlabel + max_map;
            t.mol.atoms.items[i].atom_map = entry.value_ptr.*;
        }
    }
    if (maps.count() == 0) return;
    for (rxn.products.items) |*t| {
        for (t.atoms, 0..) |info, i| {
            if (info.rlabel == 0) continue;
            const want = maps.get(info.rlabel) orelse 0;
            const atom = &t.mol.atoms.items[i];
            if (atom.atom_map == 0) {
                atom.atom_map = want;
            } else if (atom.atom_map != want) return error.InvalidRGroups;
        }
    }
}

/// Aromaticity on the plain part of a template (RDKit's
/// `adjustQueryProperties` with `aromatizeIfPossible`).
fn aromatize(a: Allocator, t: *Template) Allocator.Error!void {
    var any_plain = false;
    for (t.bonds) |b| any_plain = any_plain or b.kind == .plain;
    if (!any_plain or t.mol.numBonds() == 0) return;
    var m = try t.mol.clone(a);
    for (m.atoms.items) |*atom| atom.is_aromatic = false;
    var kekule = true;
    for (m.bonds.items) |*b| {
        if (b.order == .aromatic or b.is_aromatic) kekule = false;
        b.is_aromatic = false;
    }
    if (!kekule) return;
    valence.update(&m, false, null) catch return;
    m.invalidateRings();
    const info = try m.ringInfo();
    _ = try aromaticity.perceive(a, &m, info);
    for (m.bonds.items, 0..) |b, bi| {
        if (t.bonds[bi].kind != .plain) continue;
        const own = &t.mol.bonds.items[bi];
        if (b.is_aromatic or b.order == .aromatic) {
            own.order = .aromatic;
            own.is_aromatic = true;
        }
    }
    for (m.atoms.items, 0..) |atom, i| {
        if (atom.is_aromatic) t.mol.atoms.items[i].is_aromatic = true;
    }
    t.mol.invalidateRings();
}

fn fixHs(rxn: *ChemicalReaction) Allocator.Error!void {
    const a = rxn.allocator();
    // Mapped hydrogens keep their numbers only when a product heavy atom
    // has the same number.
    var heavy_maps: std.AutoHashMapUnmanaged(u32, void) = .empty;
    for (rxn.products.items) |*t| {
        for (t.mol.atoms.items) |atom| {
            if (atom.atomic_num != 1 and atom.atom_map != 0) try heavy_maps.put(a, atom.atom_map, {});
        }
    }
    for (rxn.reactants.items) |*t| {
        for (t.mol.atoms.items) |*atom| {
            if (atom.atomic_num == 1 and atom.atom_map != 0 and !heavy_maps.contains(atom.atom_map)) atom.atom_map = 0;
        }
    }
    for (rxn.reactants.items) |*t| try mergeQueryHs(a, t);
}

/// RDKit's `isQueryH`: a hydrogen atom, or a query for one that is not
/// negated or part of an OR (`[H+]` counts), with at most one bond.
fn isQueryH(t: *const Template, i: usize) bool {
    const atom = t.mol.atoms.items[i];
    if (atom.atomic_num != 1) return false;
    const info = t.atoms[i];
    if (info.query) |q| {
        if (std.mem.eql(u8, q, "#1") or std.mem.eql(u8, q, "H")) return true;
        if (t.mol.degree(@intCast(i)) > 1) return false;
        if (q.len > 0 and q[0] == '!') return false;
        return std.mem.indexOfScalar(u8, q, ',') == null;
    }
    return true;
}

/// RDKit's `mergeQueryHs` with `mergeUnmappedOnly`.
fn mergeQueryHs(a: Allocator, t: *Template) Allocator.Error!void {
    const n = t.atoms.len;
    const is_h = try a.alloc(bool, n);
    for (is_h, 0..) |*h, i| h.* = isQueryH(t, i);
    const remove = try a.alloc(bool, n);
    @memset(remove, false);
    var any = false;
    for (0..n) |i| {
        if (is_h[i]) continue;
        var count: u32 = 0;
        for (t.mol.bondsOf(@intCast(i))) |bi| {
            const o = t.mol.bonds.items[bi].other(@intCast(i));
            if (!is_h[o]) continue;
            const h = t.mol.atoms.items[o];
            if (h.atom_map != 0 or h.isotope != 0) continue;
            remove[o] = true;
            count += 1;
        }
        if (count == 0) continue;
        any = true;
        var text: std.ArrayList(u8) = .empty;
        const atom = t.mol.atoms.items[i];
        if (t.atoms[i].query) |q| {
            try text.appendSlice(a, q);
        } else {
            try text.print(a, "#{d}", .{atom.atomic_num});
            t.atoms[i].kind = .atomic_num;
        }
        for (0..count) |k| try text.print(a, ";!H{d}", .{k});
        t.atoms[i].query = text.items;
        t.atoms[i].kind = .other;
        t.atoms[i].complex = true;
        t.atoms[i].mdl_complex = true;
        t.atoms[i].smartsq = true;
        t.atoms[i].pattern_query = true;
    }
    if (!any) return;
    const keep = try a.alloc(bool, n);
    for (keep, remove) |*k, r| k.* = !r;
    t.* = try rio.subTemplate(a, t, keep);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

test "unmapped reactants move to the agents" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1](=[O:2])O.[N:3].CCCCO>>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    try removeUnmappedReactantTemplates(&rxn, 0.2, true);
    try testing.expectEqual(@as(usize, 2), rxn.reactants.items.len);
    try testing.expectEqual(@as(usize, 1), rxn.agents.items.len);
    removeAgentTemplates(&rxn);
    try testing.expectEqual(@as(usize, 0), rxn.agents.items.len);
}

test "reacting atoms" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1](=[O:2])O.[N:3][C:4]>>[C:1](=[O:2])[N:3][C:4]", null);
    defer rxn.deinit();
    const atoms = try getReactingAtoms(testing.allocator, &rxn, false);
    defer {
        for (atoms) |l| testing.allocator.free(l);
        testing.allocator.free(atoms);
    }
    try testing.expectEqualSlices(AtomIdx, &.{ 0, 2 }, atoms[0]);
    try testing.expectEqualSlices(AtomIdx, &.{0}, atoms[1]);
}

test "molecule roles and reaction substructure" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1](=[O:2])[OH].[N;!H0:3]>>[C:1](=[O:2])[N:3]", null);
    defer rxn.deinit();
    const root = @import("root.zig");
    var acid = try root.parseSmiles(testing.allocator, "CC(=O)O", .{});
    defer acid.deinit();
    var amide = try root.parseSmiles(testing.allocator, "CC(=O)NC", .{});
    defer amide.deinit();
    try testing.expect(try isMoleculeReactantOfReaction(testing.allocator, &rxn, &acid));
    try testing.expect(!try isMoleculeProductOfReaction(testing.allocator, &rxn, &acid));
    try testing.expect(try isMoleculeProductOfReaction(testing.allocator, &rxn, &amide));
    var sub = try rio.parseSmarts(testing.allocator, "[C:1]=[O:2]>>[C:1][N:3]", null);
    defer sub.deinit();
    try testing.expect(try hasReactionSubstructMatch(testing.allocator, &rxn, &sub, false));
}

test "side chains of a product" {
    var rxn = try reaction.Reaction.parse(testing.allocator, "[c:1][Br].[B:2]>>[c:1][B:2]", null);
    defer rxn.deinit();
    const root = @import("root.zig");
    var a1 = try root.parseSmiles(testing.allocator, "Brc1ccc(C)cc1", .{});
    defer a1.deinit();
    var a2 = try root.parseSmiles(testing.allocator, "BCC", .{});
    defer a2.deinit();
    var sets = try rxn.runReactants(testing.allocator, &.{ &a1, &a2 }, .{});
    defer sets.deinit();
    var side = try reduceProductToSideChains(testing.allocator, &sets.get(0)[0], &rxn.products[0], true);
    defer side.deinit();
    const text = try root.writeSmiles(testing.allocator, &side, .{});
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("Cc1cc[*:1]cc1.[*:2]CC", text);
}

test "sanitize: hydrogens merged, R groups mapped" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1]([H])([H])>>[C:1]=O", null);
    defer rxn.deinit();
    try sanitizeRxn(&rxn, .{});
    try testing.expectEqual(@as(usize, 1), rxn.reactants.items[0].atoms.len);
    try testing.expectEqualStrings("C;!H0;!H1", rxn.reactants.items[0].atoms[0].query.?);
}

test "sanitize: a merged hydrogen that was a cis/trans reference" {
    // The hydrogen is the reference atom of the double bond on C1: with no
    // other neighbour the configuration goes, with one (Cl) that neighbour
    // takes its place and the label inverts.
    var rxn = try rio.parseSmarts(testing.allocator, "[H]/[C:1]=[C:2]/[F:3].[H]/[C:4]([Cl:5])=[C:6]/[F:7]>>[C:1][C:2][F:3].[C:4]([Cl:5])[C:6][F:7]", null);
    defer rxn.deinit();
    try sanitizeRxn(&rxn, .{});
    for (rxn.reactants.items) |*t| {
        for (t.mol.bonds.items) |b| {
            if (b.stereo == .none) continue;
            for (b.stereo_atoms) |s| try testing.expect(s < t.mol.numAtoms());
        }
    }
    const t0 = &rxn.reactants.items[0];
    try testing.expectEqual(mol_mod.BondStereo.none, t0.mol.bonds.items[t0.mol.bondBetween(0, 1).?].stereo);
    const t1 = &rxn.reactants.items[1];
    const db = t1.mol.bonds.items[t1.mol.bondBetween(0, 2).?];
    try testing.expectEqual(mol_mod.BondStereo.cis, db.stereo);
    try testing.expectEqual(@as(AtomIdx, 1), db.stereo_atoms[0]);
}
