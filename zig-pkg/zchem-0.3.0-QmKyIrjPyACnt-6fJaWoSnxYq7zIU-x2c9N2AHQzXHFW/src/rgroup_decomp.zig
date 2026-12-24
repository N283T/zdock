//! R-group decomposition for one core, after RDKit's `RGroupDecompose`
//! (`Code/GraphMol/RGroupDecomposition`) with its default parameters:
//! labels detected automatically, the `GreedyChunks` strategy (chunks of
//! five molecules) and the `Match` score.
//!
//! A core is a molecule (`Core.fromMol`) or a SMARTS pattern
//! (`Core.fromSmarts`). Terminal dummy atoms of the core are labelled
//! attachment points (user R groups): by atom map number (`[*:1]`) if any
//! core atom has one, else by isotope (`[1*]`, molecule cores only), else
//! numbered 1, 2, ... in core order. Every other core atom can carry
//! substituents too (unless `only_match_at_rgroups`); those get the labels
//! after the user's.
//!
//! For each molecule every core match is decomposed: the atoms outside the
//! core fall into fragments, each attached at one or more core atoms. A
//! fragment at a user attachment point gets that label, others the label of
//! the core atom they are bonded to; all fragments at one label form its R
//! group (`C[*:2].C[*:2]` for two methyls on one atom), a fragment bonded at
//! several labels (a linker, or a ring fused to the core) appears under each
//! of them, and a core atom with nothing but hydrogens has `[H][*:n]`.
//! Matches are kept only if they need the fewest new labels (substituents at
//! unlabelled core atoms). Among the remaining matches the decomposition
//! chooses, chunk by chunk, the combination that scores best: substituents
//! that agree across molecules at the same label score high, as in RDKit's
//! `RGroupScorer::matchScore`, ties going to the combination that puts
//! heavy substituents at user labels, then at as few new labels as possible,
//! then at the earlier labels. Labels that are hydrogen in every molecule
//! are dropped, and the remaining new labels are numbered after the user's
//! in RDKit's order.
//!
//! What differs from RDKit (see "R-group decomposition" in
//! `docs/rdkit-differences.md`):
//!
//! - The last tie break: RDKit prefers the combination that comes last in
//!   the order its substructure search returned the matches, which depends
//!   on the atom order of the molecules. Here the combination whose R groups
//!   (as canonical SMILES, label by label) sort first wins, so the result
//!   does not depend on the atom order.
//! - The fragments of one R group are scored in the order of their SMILES,
//!   not in the order they were found.
//! - Molecules are matched without explicit hydrogens, so SMARTS cores that
//!   count connections (`D`) see heavy atoms only, and an attachment point
//!   on a core atom with several hydrogens has one way to take a hydrogen.
//! - A substituent bonded twice to the same core atom keeps one label (RDKit
//!   adds labels for the extra bonds), dummy atoms of the core that are not
//!   terminal are ordinary query atoms, atom maps on core atoms other than
//!   terminal dummies are ignored, and the bond between an attachment point
//!   and its core atom is not checked.
//! - Multiple cores, tautomer cores, the other strategies and scores
//!   (`Exhaustive`, `GA`, fingerprint variance), core alignment by MCS and
//!   enumeration are not implemented.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const smiles_writer = @import("smiles_writer.zig");
const rgroup = @import("rgroup.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;
const removed_atom = mol_mod.removed_atom;

pub const Error = Allocator.Error;

/// Attachment point mapped to a hydrogen of its core atom.
const hydrogen_token: AtomIdx = removed_atom - 1;
/// Attachment point with nothing to map to.
const missing: AtomIdx = removed_atom;

/// RDKit's `MAX_PERMUTATIONS`: a chunk is processed early once its
/// combinations would exceed this.
const max_permutations: usize = 100000;
/// RDKit's tolerance for equal scores.
const score_epsilon = 1e-6;

pub const Options = struct {
    /// Only the user's attachment points may carry substituents: a match
    /// with a substituent anywhere else is rejected.
    only_match_at_rgroups: bool = false,
    /// Drop labels that are hydrogen in every molecule (RDKit's
    /// `removeAllHydrogenRGroups`), user labels included.
    remove_all_hydrogen_rgroups: bool = true,
    /// Molecules per chunk of the greedy optimization.
    chunk_size: usize = 5,
    /// Core matches considered per molecule.
    max_matches: usize = 1000,
    /// Match the core's stereo marks and keep those of the core atoms in
    /// the output (on by default, as in RDKit's decomposition).
    use_chirality: bool = true,
};

/// A core prepared for decomposition.
pub const Core = struct {
    allocator: Allocator,
    full: Query,
    /// The core without its terminal user attachment points.
    matching: Query,
    /// Core atom of each atom of `matching`.
    to_core: []AtomIdx,
    /// Per core atom: a dummy atom.
    dummy: []bool,
    /// Per core atom: the label of a terminal user attachment point, else 0.
    user_label: []u32,
    /// Per core atom: the neighbour of a terminal user attachment point.
    parent: []AtomIdx,
    num_user: u32,

    /// A core from a molecule (read from SMILES or a Molfile): atoms match
    /// by element, charge and isotope, bonds by order, as RDKit treats a
    /// molecule used as a pattern.
    pub fn fromMol(allocator: Allocator, core: *const Mol) Error!Core {
        var full = try query_mod.fromMol(allocator, core);
        errdefer full.deinit();
        const n = core.numAtoms();
        const info = try allocator.alloc(AtomInfo, n);
        defer allocator.free(info);
        for (core.atoms.items, info, 0..) |a, *x, i| x.* = .{
            .dummy = a.atomic_num == 0,
            .map = a.atom_map,
            .isotope = a.isotope,
            .degree = core.degree(@intCast(i)),
        };
        return init(allocator, full, info);
    }

    /// A core from SMARTS; attachment points are `[*:n]`.
    pub fn fromSmarts(allocator: Allocator, text: []const u8, diag: ?*smarts.Diagnostic) smarts.ParseError!Core {
        var full = try smarts.parse(allocator, text, diag);
        errdefer full.deinit();
        const n = full.numAtoms();
        const info = try allocator.alloc(AtomInfo, n);
        defer allocator.free(info);
        for (info, 0..) |*x, i| x.* = .{
            .dummy = rgroup.isDummyQueryAtom(&full, @intCast(i)),
            .map = full.pattern.atoms[i].atom_map,
            .isotope = 0,
            .degree = full.pattern.degree(@intCast(i)),
        };
        return init(allocator, full, info);
    }

    const AtomInfo = struct { dummy: bool, map: u32, isotope: u16, degree: u32 };

    fn init(allocator: Allocator, full: Query, info: []const AtomInfo) Error!Core {
        const n = info.len;
        const dummy = try allocator.alloc(bool, n);
        errdefer allocator.free(dummy);
        const user_label = try allocator.alloc(u32, n);
        errdefer allocator.free(user_label);
        const parent = try allocator.alloc(AtomIdx, n);
        errdefer allocator.free(parent);
        @memset(user_label, 0);
        @memset(parent, removed_atom);
        var any_map = false;
        var any_isotope = false;
        for (info) |x| {
            any_map = any_map or x.map != 0;
            any_isotope = any_isotope or x.isotope != 0;
        }
        for (info, dummy) |x, *d| d.* = x.dummy;
        // Labels given in the core.
        var used: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer used.deinit(allocator);
        for (info, 0..) |x, i| {
            if (!x.dummy or x.degree != 1) continue;
            const label: u32 = if (any_map) x.map else if (any_isotope) x.isotope else 0;
            if (label == 0 or used.contains(label)) continue;
            try used.put(allocator, label, {});
            user_label[i] = label;
        }
        // Other terminal dummies: the next free labels.
        var next: u32 = 1;
        for (info, 0..) |x, i| {
            if (!x.dummy or x.degree != 1 or user_label[i] != 0) continue;
            while (used.contains(next)) next += 1;
            try used.put(allocator, next, {});
            user_label[i] = next;
        }
        const keep = try allocator.alloc(bool, n);
        defer allocator.free(keep);
        var num_user: u32 = 0;
        for (0..n) |i| {
            keep[i] = user_label[i] == 0;
            if (user_label[i] != 0) {
                num_user += 1;
                const bi = full.pattern.bondsOf(@intCast(i))[0];
                parent[i] = full.pattern.bonds[bi].other(@intCast(i));
                // Two attachment points bonded to each other: keep one as a
                // query atom.
                if (user_label[parent[i]] != 0) {
                    user_label[i] = 0;
                    keep[i] = true;
                    num_user -= 1;
                    parent[i] = removed_atom;
                }
            }
        }
        var to_core: std.ArrayList(AtomIdx) = .empty;
        errdefer to_core.deinit(allocator);
        for (0..n) |i| {
            if (keep[i]) try to_core.append(allocator, @intCast(i));
        }
        var matching = try subQuery(allocator, &full, keep);
        errdefer matching.deinit();
        return .{
            .allocator = allocator,
            .full = full,
            .matching = matching,
            .to_core = try to_core.toOwnedSlice(allocator),
            .dummy = dummy,
            .user_label = user_label,
            .parent = parent,
            .num_user = num_user,
        };
    }

    pub fn deinit(self: *Core) void {
        // `matching` borrows the recursive patterns of `full`.
        self.matching.deinit();
        self.full.deinit();
        self.allocator.free(self.to_core);
        self.allocator.free(self.dummy);
        self.allocator.free(self.user_label);
        self.allocator.free(self.parent);
        self.* = undefined;
    }

    fn numAtoms(self: *const Core) usize {
        return self.dummy.len;
    }

    /// Whether core atom `i` is a terminal user attachment point.
    fn isAttachment(self: *const Core, i: usize) bool {
        return self.user_label[i] != 0;
    }
};

/// The query of the atoms flagged in `keep`, sharing the expressions of
/// `q`. Recursive environments are borrowed from `q`, which must outlive
/// the result.
fn subQuery(allocator: Allocator, q: *const Query, keep: []const bool) Error!Query {
    var b = try query_mod.Builder.init(allocator);
    errdefer b.deinit();
    try b.atom_exprs.appendSlice(b.allocator, q.atom_exprs);
    try b.bond_exprs.appendSlice(b.allocator, q.bond_exprs);
    try b.recursive.appendSlice(b.allocator, q.recursive);
    var g: query_mod.GraphBuilder = .{};
    const n = q.numAtoms();
    const map = try allocator.alloc(AtomIdx, n);
    defer allocator.free(map);
    for (0..n) |i| {
        map[i] = if (keep[i]) try g.addAtom(&b, q.pattern.atoms[i]) else removed_atom;
    }
    const new_bond = try allocator.alloc(?BondIdx, q.pattern.bonds.len);
    defer allocator.free(new_bond);
    for (q.pattern.bonds, new_bond) |bond, *nb| {
        nb.* = null;
        if (!keep[bond.begin] or !keep[bond.end]) continue;
        var copy = bond;
        copy.begin = map[bond.begin];
        copy.end = map[bond.end];
        if (copy.stereo != .none) {
            if (!keep[bond.stereo_atoms[0]] or !keep[bond.stereo_atoms[1]]) {
                copy.stereo = .none;
            } else {
                copy.stereo_atoms = .{ map[bond.stereo_atoms[0]], map[bond.stereo_atoms[1]] };
            }
        }
        nb.* = @intCast(g.bonds.items.len);
        try g.bonds.append(b.allocator, copy);
    }
    for (0..n) |i| {
        if (!keep[i]) continue;
        for (q.pattern.bondsOf(@intCast(i))) |bi| {
            if (new_bond[bi]) |nb| try g.adjacency.items[map[i]].append(b.allocator, nb);
        }
    }
    const pattern = try g.finish(&b, false);
    var out = b.finish(pattern);
    out.uses_hybridization = q.uses_hybridization;
    return out;
}

/// Internal label of a core atom without a user label (RDKit's index
/// labels).
fn indexLabel(core_atom: usize) i32 {
    return -1 - @as(i32, @intCast(core_atom));
}

// ---------------------------------------------------------------------------
// Decomposition of one match

/// A fragment of the molecule outside the core and where it is attached.
const Fragment = struct {
    /// Molecule atoms; a hydrogen group has none.
    atoms: []AtomIdx,
    /// Bonds to the core, with the label of each.
    attachments: []Attachment,
    hydrogen: bool,

    const Attachment = struct { bond: BondIdx, atom: AtomIdx, label: i32 };
};

/// The R group at one label.
const Group = struct {
    label: i32,
    fragments: []u32,
    hydrogen: bool,
};

const Split = struct {
    fragments: []Fragment,
    /// Sorted by label.
    groups: []Group,
};

/// Splits the molecule at the core as matched by `assign` (molecule atom of
/// each core atom; for attachment points also `hydrogen_token` or
/// `missing`). Allocates from `arena`.
fn split(arena: Allocator, core: *const Core, mol: *const Mol, assign: []const AtomIdx) Error!Split {
    const n = mol.numAtoms();
    const nc = core.numAtoms();
    // Core atom of each molecule atom that belongs to the core proper.
    const core_of = try arena.alloc(i32, n);
    @memset(core_of, -1);
    // Attachment point (core atom index) mapped to each molecule atom.
    const point_of = try arena.alloc(i32, n);
    @memset(point_of, -1);
    for (0..nc) |c| {
        const t = assign[c];
        if (core.isAttachment(c)) {
            if (t < n) point_of[t] = @intCast(c);
        } else if (!core.dummy[c]) {
            core_of[t] = @intCast(c);
        }
    }

    var fragments: std.ArrayList(Fragment) = .empty;
    const frag_of = try arena.alloc(i32, n);
    @memset(frag_of, -1);
    var stack: std.ArrayList(AtomIdx) = .empty;
    var atoms: std.ArrayList(AtomIdx) = .empty;
    var atts: std.ArrayList(Fragment.Attachment) = .empty;
    for (0..n) |start| {
        if (core_of[start] >= 0 or frag_of[start] >= 0) continue;
        const f: i32 = @intCast(fragments.items.len);
        atoms.clearRetainingCapacity();
        atts.clearRetainingCapacity();
        frag_of[start] = f;
        try stack.append(arena, @intCast(start));
        while (stack.pop()) |a| {
            try atoms.append(arena, a);
            for (mol.bondsOf(a)) |bi| {
                const b = mol.neighbor(a, bi);
                if (core_of[b] >= 0) {
                    const c: usize = @intCast(core_of[b]);
                    var label = indexLabel(c);
                    if (point_of[a] >= 0) {
                        const p: usize = @intCast(point_of[a]);
                        if (core.parent[p] == c) label = @intCast(core.user_label[p]);
                    }
                    try atts.append(arena, .{ .bond = bi, .atom = a, .label = label });
                    continue;
                }
                if (frag_of[b] >= 0) continue;
                frag_of[b] = f;
                try stack.append(arena, b);
            }
        }
        // Not attached to the core (another component): ignored.
        if (atts.items.len == 0) continue;
        std.mem.sort(AtomIdx, atoms.items, {}, std.sort.asc(AtomIdx));
        var hydrogen = true;
        for (atoms.items) |a| hydrogen = hydrogen and mol.atoms.items[a].atomic_num == 1;
        try fragments.append(arena, .{
            .atoms = try arena.dupe(AtomIdx, atoms.items),
            .attachments = try arena.dupe(Fragment.Attachment, atts.items),
            .hydrogen = hydrogen,
        });
    }

    // Hydrogens: on attachment points mapped to one, and on core atoms.
    const h_used = try arena.alloc(u32, nc);
    @memset(h_used, 0);
    for (0..nc) |p| {
        if (!core.isAttachment(p) or assign[p] != hydrogen_token) continue;
        h_used[core.parent[p]] += 1;
        try fragments.append(arena, try hydrogenFragment(arena, @intCast(core.user_label[p])));
    }
    for (0..nc) |c| {
        if (core.isAttachment(c) or core.dummy[c]) continue;
        const total = mol.atoms.items[assign[c]].totalHs();
        if (total > h_used[c]) try fragments.append(arena, try hydrogenFragment(arena, indexLabel(c)));
    }

    // Groups: every heavy fragment under each of its labels; a hydrogen
    // only where there is nothing else.
    var labels: std.ArrayList(i32) = .empty;
    for (fragments.items) |fr| {
        for (fr.attachments) |att| {
            if (std.mem.indexOfScalar(i32, labels.items, att.label) == null) try labels.append(arena, att.label);
        }
    }
    std.mem.sort(i32, labels.items, {}, std.sort.asc(i32));
    const groups = try arena.alloc(Group, labels.items.len);
    var members: std.ArrayList(u32) = .empty;
    for (labels.items, groups) |label, *g| {
        members.clearRetainingCapacity();
        var heavy = false;
        for (fragments.items, 0..) |fr, k| {
            if (fr.hydrogen) continue;
            for (fr.attachments) |att| {
                if (att.label == label) {
                    try members.append(arena, @intCast(k));
                    heavy = true;
                    break;
                }
            }
        }
        if (!heavy) {
            for (fragments.items, 0..) |fr, k| {
                if (fr.hydrogen and fr.attachments[0].label == label) {
                    try members.append(arena, @intCast(k));
                    break;
                }
            }
        }
        g.* = .{ .label = label, .fragments = try arena.dupe(u32, members.items), .hydrogen = !heavy };
    }
    return .{ .fragments = fragments.items, .groups = groups };
}

fn hydrogenFragment(arena: Allocator, label: i32) Error!Fragment {
    const atts = try arena.alloc(Fragment.Attachment, 1);
    atts[0] = .{ .bond = 0, .atom = 0, .label = label };
    return .{ .atoms = &.{}, .attachments = atts, .hydrogen = true };
}

/// SMILES of a fragment with a dummy at each attachment, carrying the atom
/// map `labelOf(label)` (0 for none).
fn fragmentSmiles(allocator: Allocator, mol: *const Mol, fr: Fragment, ctx: anytype, comptime labelOf: fn (@TypeOf(ctx), i32) u32) Error![]u8 {
    if (fr.atoms.len == 0) {
        var h = Mol.init(allocator);
        defer h.deinit();
        const a = try h.addAtom(.{ .atomic_num = 1 });
        const d = try h.addAtom(.{ .atomic_num = 0, .atom_map = labelOf(ctx, fr.attachments[0].label) });
        _ = try h.addBond(a, d, .single);
        try rgroup.finish(allocator, &h);
        return smiles_writer.write(allocator, &h, .{});
    }
    const keep = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(keep);
    @memset(keep, false);
    for (fr.atoms) |a| keep[a] = true;
    const cuts = try allocator.alloc(rgroup.Cut, fr.attachments.len);
    defer allocator.free(cuts);
    for (fr.attachments, cuts) |att, *c| c.* = .{
        .bond = att.bond,
        .atom = att.atom,
        .dummy = .{ .atomic_num = 0, .atom_map = labelOf(ctx, att.label) },
    };
    var edited = try rgroup.extract(allocator, mol, keep, null, cuts);
    defer edited.deinit();
    // A bond to the core that carried cis/trans cannot keep it.
    try rgroup.finish(allocator, &edited.mol);
    return smiles_writer.write(allocator, &edited.mol, .{});
}

fn noLabel(_: void, _: i32) u32 {
    return 0;
}

/// Atom map standing for an internal label in keys: user labels as they
/// are, index labels above them.
fn keyLabel(_: void, label: i32) u32 {
    return if (label > 0) @intCast(label) else @as(u32, 100000) + @as(u32, @intCast(-label));
}

// ---------------------------------------------------------------------------
// Candidates

/// One way of decomposing a molecule.
const Candidate = struct {
    /// Molecule atom of each core atom (see `split`).
    assign: []AtomIdx,
    groups: []ScoredGroup,
    /// Canonical description, for deduplication and the last tie break.
    key: []const u8,
    /// Matches RDKit would list that give this decomposition.
    multiplicity: usize = 1,

    fn group(self: *const Candidate, label: i32) ?*const ScoredGroup {
        for (self.groups) |*g| {
            if (g.label == label) return g;
        }
        return null;
    }
};

const ScoredGroup = struct {
    label: i32,
    /// Interned SMILES of each fragment, labels erased, in text order.
    smiles: []u32,
    hydrogen: bool,
    linker: bool,
    /// Interned sorted label set.
    attachments: u32,
    num_attachments: usize,
};

/// Interned strings; id 0 is RDKit's empty R group.
const Interner = struct {
    map: std.StringHashMapUnmanaged(u32) = .empty,
    texts: std.ArrayList([]const u8) = .empty,

    fn id(self: *Interner, arena: Allocator, text: []const u8) Error!u32 {
        if (self.texts.items.len == 0) try self.texts.append(arena, "");
        if (self.map.get(text)) |v| return v;
        const copy = try arena.dupe(u8, text);
        const v: u32 = @intCast(self.texts.items.len);
        try self.texts.append(arena, copy);
        try self.map.put(arena, copy, v);
        return v;
    }
};

const MoleculeCandidates = struct {
    candidates: []Candidate,
    /// Number of matches RDKit would have kept (before merging identical
    /// decompositions), which decides when a chunk is processed early.
    raw: usize,
};

/// Decompositions of one molecule, or null when the core does not match.
fn candidatesFor(
    arena: Allocator,
    scratch: Allocator,
    core: *const Core,
    mol: *Mol,
    options: Options,
    interner: *Interner,
) Error!?MoleculeCandidates {
    var matches = try substructure.allMatches(scratch, mol, &core.matching, .{
        .uniquify = false,
        .use_chirality = options.use_chirality,
        .max_matches = options.max_matches,
    });
    defer matches.deinit();
    if (matches.len() == 0) return null;

    const nc = core.numAtoms();
    const n = mol.numAtoms();

    var expansions: std.ArrayList(Expansion) = .empty;
    defer {
        for (expansions.items) |e| scratch.free(e.assign);
        expansions.deinit(scratch);
    }
    const mapped = try scratch.alloc(bool, n);
    defer scratch.free(mapped);
    for (0..matches.len()) |k| {
        const m = matches.get(k);
        const base = try scratch.alloc(AtomIdx, nc);
        defer scratch.free(base);
        @memset(base, missing);
        @memset(mapped, false);
        for (m, 0..) |t, qi| {
            base[core.to_core[qi]] = t;
            mapped[t] = true;
        }
        try expand(scratch, core, mol, base, mapped, &expansions);
    }

    // Keep the expansions that need the fewest new labels.
    var best_heavy: usize = std.math.maxInt(usize);
    for (expansions.items) |*e| {
        e.heavy = heavyNeighbours(core, mol, e.assign);
        if (options.only_match_at_rgroups and e.heavy > 0) continue;
        best_heavy = @min(best_heavy, e.heavy);
    }
    if (best_heavy == std.math.maxInt(usize)) return null;

    var out: std.ArrayList(Candidate) = .empty;
    var by_key: std.StringHashMapUnmanaged(usize) = .empty;
    defer by_key.deinit(scratch);
    var raw: usize = 0;
    var key: std.ArrayList(u8) = .empty;
    defer key.deinit(scratch);
    for (expansions.items) |e| {
        if (e.heavy != best_heavy) continue;
        if (options.only_match_at_rgroups and e.heavy > 0) continue;
        raw += e.multiplicity;
        var sa = std.heap.ArenaAllocator.init(scratch);
        defer sa.deinit();
        const sp = try split(sa.allocator(), core, mol, e.assign);
        if (sp.groups.len == 0) continue;
        key.clearRetainingCapacity();
        const groups = try arena.alloc(ScoredGroup, sp.groups.len);
        for (sp.groups, groups) |g, *sg| {
            const texts = try sa.allocator().alloc([]u8, g.fragments.len);
            const labelled = try sa.allocator().alloc([]u8, g.fragments.len);
            var att_labels: std.ArrayList(i32) = .empty;
            for (g.fragments, texts, labelled) |fi, *t, *l| {
                const fr = sp.fragments[fi];
                t.* = try fragmentSmiles(sa.allocator(), mol, fr, {}, noLabel);
                l.* = try fragmentSmiles(sa.allocator(), mol, fr, {}, keyLabel);
                for (fr.attachments) |att| {
                    if (std.mem.indexOfScalar(i32, att_labels.items, att.label) == null) try att_labels.append(sa.allocator(), att.label);
                }
            }
            std.mem.sort([]u8, texts, {}, lessText);
            std.mem.sort([]u8, labelled, {}, lessText);
            std.mem.sort(i32, att_labels.items, {}, std.sort.asc(i32));
            const ids = try arena.alloc(u32, texts.len);
            for (texts, ids) |t, *id| id.* = try interner.id(arena, t);
            var att_text: std.ArrayList(u8) = .empty;
            for (att_labels.items) |l| try att_text.print(sa.allocator(), "{d},", .{l});
            sg.* = .{
                .label = g.label,
                .smiles = ids,
                .hydrogen = g.hydrogen,
                .linker = g.fragments.len == 1 and att_labels.items.len > 1,
                .attachments = try interner.id(arena, att_text.items),
                .num_attachments = att_labels.items.len,
            };
            try key.print(scratch, "{d}=", .{g.label});
            for (labelled, 0..) |l, i| {
                if (i > 0) try key.append(scratch, '.');
                try key.appendSlice(scratch, l);
            }
            try key.append(scratch, '|');
        }
        if (by_key.get(key.items)) |k| {
            out.items[k].multiplicity += e.multiplicity;
            continue;
        }
        const key_copy = try arena.dupe(u8, key.items);
        try by_key.put(scratch, key_copy, out.items.len);
        try out.append(arena, .{
            .assign = try arena.dupe(AtomIdx, e.assign),
            .groups = groups,
            .key = key_copy,
            .multiplicity = e.multiplicity,
        });
    }
    if (out.items.len == 0) return null;
    // A fixed order, so that nothing below depends on the search order.
    std.mem.sort(Candidate, out.items, {}, struct {
        fn less(_: void, a: Candidate, b: Candidate) bool {
            return std.mem.order(u8, a.key, b.key) == .lt;
        }
    }.less);
    return .{ .candidates = out.items, .raw = raw };
}

fn lessText(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

const Expansion = struct {
    assign: []AtomIdx,
    /// Matches RDKit would list for it (hydrogens are separate atoms there).
    multiplicity: usize,
    heavy: usize = 0,
};

/// Adds the ways of mapping the user attachment points of a base match
/// (RDKit's `matchTerminalUserRGroups`): each point takes a different
/// neighbour of its core atom outside the match, or a hydrogen; when there
/// are not enough, the points with the higher labels stay unmapped.
fn expand(scratch: Allocator, core: *const Core, mol: *const Mol, base: []const AtomIdx, mapped: []const bool, out: *std.ArrayList(Expansion)) Error!void {
    const nc = core.numAtoms();
    // Per core atom with attachment points: the points (by label) and the
    // options.
    const Site = struct { points: []AtomIdx, heavy: []AtomIdx, hs: u32 };
    var sites: std.ArrayList(Site) = .empty;
    defer {
        for (sites.items) |s| {
            scratch.free(s.points);
            scratch.free(s.heavy);
        }
        sites.deinit(scratch);
    }
    for (0..nc) |p| {
        if (core.isAttachment(p) or core.dummy[p]) continue;
        var points: std.ArrayList(AtomIdx) = .empty;
        errdefer points.deinit(scratch);
        for (0..nc) |d| {
            if (core.isAttachment(d) and core.parent[d] == p) try points.append(scratch, @intCast(d));
        }
        if (points.items.len == 0) {
            points.deinit(scratch);
            continue;
        }
        std.mem.sort(AtomIdx, points.items, core.user_label, struct {
            fn less(labels: []const u32, a: AtomIdx, b: AtomIdx) bool {
                return labels[a] < labels[b];
            }
        }.less);
        var heavy: std.ArrayList(AtomIdx) = .empty;
        errdefer heavy.deinit(scratch);
        const t = base[p];
        for (mol.bondsOf(t)) |bi| {
            const nbr = mol.neighbor(t, bi);
            if (!mapped[nbr]) try heavy.append(scratch, nbr);
        }
        try sites.ensureUnusedCapacity(scratch, 1);
        const point_slice = try points.toOwnedSlice(scratch);
        errdefer scratch.free(point_slice);
        const heavy_slice = try heavy.toOwnedSlice(scratch);
        sites.appendAssumeCapacity(.{
            .points = point_slice,
            .heavy = heavy_slice,
            .hs = mol.atoms.items[t].totalHs(),
        });
    }

    const assign = try scratch.alloc(AtomIdx, nc);
    defer scratch.free(assign);
    @memcpy(assign, base);
    const used = try scratch.alloc(bool, mol.numAtoms());
    defer scratch.free(used);
    @memset(used, false);

    const Rec = struct {
        fn site(s: []const Site, k: usize, a: []AtomIdx, u: []bool, mult: usize, alloc: Allocator, o: *std.ArrayList(Expansion)) Error!void {
            if (k == s.len) {
                try o.ensureUnusedCapacity(alloc, 1);
                o.appendAssumeCapacity(.{ .assign = try alloc.dupe(AtomIdx, a), .multiplicity = mult });
                return;
            }
            const st = s[k];
            // With only hydrogens to choose from, RDKit gives each point its
            // own hydrogen; otherwise every hydrogen is a separate option.
            const h_options: u32 = if (st.heavy.len == 0) @min(st.hs, @as(u32, @intCast(st.points.len))) else st.hs;
            const total = st.heavy.len + h_options;
            const n_mapped = @min(st.points.len, total);
            for (st.points[n_mapped..]) |p| a[p] = missing;
            try point(s, k, 0, n_mapped, 0, a, u, mult, alloc, o, st.heavy.len == 0);
        }

        fn point(s: []const Site, k: usize, i: usize, n_mapped: usize, h_taken: u32, a: []AtomIdx, u: []bool, mult: usize, alloc: Allocator, o: *std.ArrayList(Expansion), only_h: bool) Error!void {
            const st = s[k];
            if (i == n_mapped) return site(s, k + 1, a, u, mult, alloc, o);
            const p = st.points[i];
            for (st.heavy) |h| {
                if (u[h]) continue;
                u[h] = true;
                a[p] = h;
                try point(s, k, i + 1, n_mapped, h_taken, a, u, mult, alloc, o, only_h);
                u[h] = false;
            }
            if (h_taken < st.hs) {
                a[p] = hydrogen_token;
                // Hydrogens are interchangeable here; RDKit enumerates each.
                const ways: usize = if (only_h) 1 else st.hs - h_taken;
                try point(s, k, i + 1, n_mapped, h_taken + 1, a, u, mult * ways, alloc, o, only_h);
            }
        }
    };
    try Rec.site(sites.items, 0, assign, used, 1, scratch, out);
}

/// Substituents at core atoms without an attachment point mapped to them:
/// the new labels a match needs (RDKit's `tmatches_heavy_nbrs`).
fn heavyNeighbours(core: *const Core, mol: *const Mol, assign: []const AtomIdx) usize {
    var count: usize = 0;
    for (0..core.numAtoms()) |c| {
        if (core.isAttachment(c) or core.dummy[c]) continue;
        const t = assign[c];
        for (mol.bondsOf(t)) |bi| {
            const nbr = mol.neighbor(t, bi);
            if (mol.atoms.items[nbr].atomic_num == 1) continue;
            if (std.mem.indexOfScalar(AtomIdx, assign, nbr) != null) continue;
            count += 1;
        }
    }
    return count;
}

// ---------------------------------------------------------------------------
// Scoring: a port of RDKit's RGroupScorer (Match score) and the chunked
// processing of RGroupDecompData::process.

const Entry = struct { key: u32, count: u32 };
const LinkerEntry = struct { attachments: u32, size: usize, count: usize };

/// The R groups seen at one attachment of a label: how often each interned
/// SMILES occurs. RDKit's score sorts the counts descending and sums
/// (count / place)^2; kept here as a sum that follows each new occurrence,
/// so that scoring a choice does not walk over everything seen so far.
const MatchSet = struct {
    counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    /// `greater[c]`: the number of groups that occur more than `c` times,
    /// which is the place (from 0) of the first group with `c` occurrences
    /// in descending order. Zero beyond the end.
    greater: std.ArrayList(u32) = .empty,
    /// Sum over the counts in descending order of (count / place)^2,
    /// places from 1.
    sum: f64 = 0,

    fn countOf(self: *const MatchSet, key: u32) u32 {
        return self.counts.get(key) orelse 0;
    }

    fn greaterThan(self: *const MatchSet, c: u32) u32 {
        return if (c < self.greater.items.len) self.greater.items[c] else 0;
    }

    /// What the sum gains when a group at `place` (from 0), the first of
    /// those with `c` occurrences, gets one more: it keeps its place.
    fn gain(c: u32, place: u32) f64 {
        const p: f64 = @floatFromInt(@as(u64, place) + 1);
        return @as(f64, @floatFromInt(2 * @as(u64, c) + 1)) / (p * p);
    }

    fn increment(self: *MatchSet, a: Allocator, key: u32) Error!void {
        const c = self.countOf(key);
        self.sum += gain(c, self.greaterThan(c));
        try self.set(a, key, c + 1);
    }

    /// Sets the count of `key` (not zero); `sum` is the caller's.
    fn set(self: *MatchSet, a: Allocator, key: u32, value: u32) Error!void {
        std.debug.assert(value != 0);
        const old = self.countOf(key);
        if (value > self.greater.items.len) try self.greater.appendNTimes(a, 0, value - self.greater.items.len);
        if (value > old) {
            for (self.greater.items[old..value]) |*g| g.* += 1;
        } else {
            for (self.greater.items[value..old]) |*g| g.* -= 1;
        }
        try self.counts.put(a, key, value);
    }

    /// The sum from the counts alone.
    fn exactSum(self: *const MatchSet) f64 {
        var s: f64 = 0;
        var c: u32 = @intCast(self.greater.items.len);
        while (c > 0) : (c -= 1) {
            const value: f64 = @floatFromInt(c);
            for (self.greaterThan(c)..self.greater.items[c - 1]) |place| {
                const r = value / @as(f64, @floatFromInt(place + 1));
                s += r * r;
            }
        }
        return s;
    }
};

const LabelData = struct {
    num_rgroups: i32 = 0,
    match_sets: std.ArrayList(MatchSet) = .empty,
    linkers: std.ArrayList(LinkerEntry) = .empty,
};

const LabelCount = struct { label: i32, count: i32 };

const State = struct {
    n: i32 = 0,
    num_added: i32 = 0,
    num_matched_user: i32 = 0,
    /// RDKit's `heavyCountPerLabel` (a map, so sorted by label).
    heavy_counts: std.ArrayList(LabelCount) = .empty,
    /// Per label, sorted by label.
    labels: std.ArrayList(i32) = .empty,
    data: std.ArrayList(LabelData) = .empty,

    fn find(self: *const State, label: i32) ?*const LabelData {
        for (self.labels.items, self.data.items) |l, *d| {
            if (l == label) return d;
        }
        return null;
    }

    fn labelData(self: *State, a: Allocator, label: i32) Error!*LabelData {
        var lo: usize = 0;
        while (lo < self.labels.items.len and self.labels.items[lo] < label) lo += 1;
        if (lo < self.labels.items.len and self.labels.items[lo] == label) return &self.data.items[lo];
        try self.labels.insert(a, lo, label);
        try self.data.insert(a, lo, .{});
        return &self.data.items[lo];
    }
};

/// One molecule waiting in the current chunk, or fixed.
const Slot = struct {
    candidates: []Candidate,
    raw: usize,
    chosen: ?usize = null,
};

const Decomposer = struct {
    arena: Allocator,
    scratch: Allocator,
    slots: std.ArrayList(Slot) = .empty,
    /// RDKit's `labels`: every label any candidate uses, ascending.
    labels: std.ArrayList(i32) = .empty,
    previous: usize = 0,
    saved: State = .{},
    /// Chunks settled so far.
    commits: usize = 0,

    fn addLabels(self: *Decomposer, mc: MoleculeCandidates) Error!void {
        for (mc.candidates) |c| {
            for (c.groups) |g| {
                var i: usize = 0;
                while (i < self.labels.items.len and self.labels.items[i] < g.label) i += 1;
                if (i < self.labels.items.len and self.labels.items[i] == g.label) continue;
                try self.labels.insert(self.arena, i, g.label);
            }
        }
    }

    fn add(self: *Decomposer, mc: MoleculeCandidates, chunk_size: usize) Error!void {
        try self.addLabels(mc);
        var product: usize = 1;
        for (self.slots.items[self.previous..]) |s| product = product *| s.raw;
        if (product *| mc.raw > max_permutations) try self.process();
        try self.slots.append(self.arena, .{ .candidates = mc.candidates, .raw = mc.raw });
        if (self.slots.items.len % chunk_size == 0) try self.process();
    }

    /// RDKit's `n` after the chunk: the largest number of R groups at any
    /// label in one chunk so far.
    fn largestCount(self: *const Decomposer, chunk: []const Slot, perm: []const usize) i32 {
        var n = self.saved.n;
        for (self.labels.items) |l| {
            var count: i32 = 0;
            for (chunk, perm) |s, p| {
                if (s.candidates[p].group(l) != null) count += 1;
            }
            // RDKit's running maximum over its label map gives the same.
            n = @max(n, count);
        }
        return n;
    }

    /// The score of the choice `perm` for the molecules of the chunk on
    /// top of the saved state, which it leaves alone (RDKit's
    /// `RGroupScorer::matchScore`). `a` is scratch.
    fn evaluate(self: *const Decomposer, chunk: []const Slot, perm: []const usize, a: Allocator) Error!f64 {
        const base = &self.saved;
        const total: f64 = @floatFromInt(self.slots.items.len);
        const n = self.largestCount(chunk, perm);
        const groups = try a.alloc(*const ScoredGroup, chunk.len);
        // What the chunk adds to one set: occurrences per group, and per
        // count the groups that moved above it.
        const keys = try a.alloc(u32, chunk.len);
        const extra = try a.alloc(u32, chunk.len);
        const levels = try a.alloc(u32, chunk.len);
        const moved = try a.alloc(u32, chunk.len);
        var linkers: std.ArrayList(LinkerEntry) = .empty;
        var result: f64 = 0;
        for (self.labels.items) |l| {
            var n_groups: usize = 0;
            for (chunk, perm) |s, p| {
                const g = s.candidates[p].group(l) orelse continue;
                groups[n_groups] = g;
                n_groups += 1;
            }
            const here = groups[0..n_groups];
            const ld = base.find(l);
            const sets: []const MatchSet = if (ld) |d| d.match_sets.items else &.{};
            const num_rgroups = (if (ld) |d| d.num_rgroups else 0) + @as(i32, @intCast(n_groups));
            var n_sets = sets.len;
            for (here) |g| n_sets = @max(n_sets, g.smiles.len);
            // Molecules without a group at the label count as one more
            // group (key 0) while there are fewer groups than `n`.
            const pad = n - num_rgroups;

            var temp: f64 = 0;
            for (0..n_sets) |i| {
                const set: ?*const MatchSet = if (i < sets.len) &sets[i] else null;
                if (pad > 0) {
                    temp += try paddedSum(a, set, here, i, @intCast(pad), total);
                } else {
                    var sum: f64 = if (set) |s| s.sum else 0;
                    var n_keys: usize = 0;
                    var n_levels: usize = 0;
                    for (here) |g| {
                        if (i >= g.smiles.len) continue;
                        const key = g.smiles[i];
                        const k = std.mem.indexOfScalar(u32, keys[0..n_keys], key) orelse blk: {
                            keys[n_keys] = key;
                            extra[n_keys] = 0;
                            n_keys += 1;
                            break :blk n_keys - 1;
                        };
                        const c = (if (set) |s| s.countOf(key) else 0) + extra[k];
                        const v = std.mem.indexOfScalar(u32, levels[0..n_levels], c) orelse blk: {
                            levels[n_levels] = c;
                            moved[n_levels] = 0;
                            n_levels += 1;
                            break :blk n_levels - 1;
                        };
                        const place = (if (set) |s| s.greaterThan(c) else 0) + moved[v];
                        sum += MatchSet.gain(c, place);
                        extra[k] += 1;
                        moved[v] += 1;
                    }
                    temp += sum / (total * total);
                }
                temp /= @floatFromInt(n_sets);
            }

            linkers.clearRetainingCapacity();
            if (ld) |d| try linkers.appendSlice(a, d.linkers.items);
            for (here) |g| {
                if (g.linker) try addLinker(a, &linkers, g);
            }
            result += labelScore(temp, linkers.items, total);
        }
        return result;
    }

    /// Adds the choice `perm` for the molecules of the chunk to the saved
    /// state (RDKit's `d_saved` after `setBestPermutation`).
    fn commit(self: *Decomposer, chunk: []const Slot, perm: []const usize) Error!void {
        const a = self.arena;
        const st = &self.saved;
        st.n = self.largestCount(chunk, perm);
        self.commits += 1;
        // The sums follow every occurrence; now and then they are taken
        // from the counts again, so that rounding does not add up.
        const resum = self.commits % 256 == 0;
        for (self.labels.items) |l| {
            const ld = try st.labelData(a, l);
            for (chunk, perm) |s, p| {
                const g = s.candidates[p].group(l) orelse continue;
                ld.num_rgroups += 1;
                if (g.linker) try addLinker(a, &ld.linkers, g);
                for (g.smiles, 0..) |id, i| {
                    if (i == ld.match_sets.items.len) try ld.match_sets.append(a, .{});
                    try ld.match_sets.items[i].increment(a, id);
                }
            }
            const pad = st.n - ld.num_rgroups;
            for (ld.match_sets.items) |*set| {
                if (pad > 0) try set.set(a, 0, @intCast(pad));
                if (pad > 0 or resum) set.sum = set.exactSum();
            }
        }
    }

    fn process(self: *Decomposer) Error!void {
        const chunk = self.slots.items[self.previous..];
        self.previous = self.slots.items.len;
        if (chunk.len == 0) return;

        var tie_arena = std.heap.ArenaAllocator.init(self.scratch);
        defer tie_arena.deinit();
        const ta = tie_arena.allocator();
        var eval_arena = std.heap.ArenaAllocator.init(self.scratch);
        defer eval_arena.deinit();

        const perm = try ta.alloc(usize, chunk.len);
        @memset(perm, 0);
        var best_score: f64 = -std.math.floatMax(f64);
        var ties: std.ArrayList([]usize) = .empty;
        var best_perm = try ta.dupe(usize, perm);
        while (true) {
            _ = eval_arena.reset(.retain_capacity);
            const s = try self.evaluate(chunk, perm, eval_arena.allocator());
            if (@abs(s - best_score) < score_epsilon) {
                try ties.append(ta, try ta.dupe(usize, perm));
            } else if (s > best_score) {
                best_score = s;
                best_perm = try ta.dupe(usize, perm);
                ties.clearRetainingCapacity();
                try ties.append(ta, try ta.dupe(usize, perm));
            }
            // Next combination, the first molecule fastest.
            var k: usize = 0;
            while (k < chunk.len) : (k += 1) {
                perm[k] += 1;
                if (perm[k] < chunk[k].candidates.len) break;
                perm[k] = 0;
            }
            if (k == chunk.len) break;
        }

        var chosen = best_perm;
        // RDKit lists a decomposition once per match that gives it, so a
        // single best decomposition is a tie there when it comes from
        // several matches.
        var tied: usize = 0;
        for (ties.items) |t| {
            var ways: usize = 1;
            for (chunk, t) |s, p| ways *|= s.candidates[p].multiplicity;
            tied +|= ways;
        }
        if (tied > 1) {
            chosen = try self.breakTies(chunk, ties.items, best_perm);
        }
        try self.commit(chunk, chosen);
        for (chunk, chosen) |*s, p| s.chosen = p;
    }

    /// RDKit's `RGroupScorer::breakTies`, except that its last criterion
    /// (the position of the combination in the search order) is replaced
    /// by the order of the candidates' canonical keys.
    /// Also sets the counters of the saved state that only this function
    /// reads; the caller adds the returned combination to it.
    fn breakTies(self: *Decomposer, chunk: []const Slot, ties: []const []usize, best_perm: []usize) Error![]usize {
        const a = self.arena;
        const saved = &self.saved;
        // Ordered labels: user labels ascending, then new labels from the
        // first core atom on.
        var ordered: std.ArrayList(i32) = .empty;
        for (self.labels.items) |l| {
            if (l >= 0) try ordered.append(a, l);
        }
        var i = self.labels.items.len;
        while (i > 0) {
            i -= 1;
            if (self.labels.items[i] < 0) try ordered.append(a, self.labels.items[i]);
        }
        // `d_current` starts as the saved best with numAddedRGroups set to
        // the number of labels.
        var cur_added: i32 = @intCast(self.labels.items.len);
        var cur_user: i32 = saved.num_matched_user;
        const initial_added = saved.num_added;
        const initial_user = saved.num_matched_user;
        // Heavy counts read from the saved map in its own (label) order,
        // as RDKit does.
        const largest = try a.alloc(i32, ordered.items.len);
        {
            var it: usize = 0;
            for (ordered.items, largest) |label, *c| {
                c.* = 0;
                if (it < saved.heavy_counts.items.len) {
                    const e = saved.heavy_counts.items[it];
                    if ((e.label > 0) == (label > 0)) c.* = e.count;
                    it += 1;
                }
            }
        }
        const initial_counts = try a.dupe(i32, largest);
        const counts = try a.alloc(i32, ordered.items.len);
        var chosen: ?[]usize = null;
        var chosen_added: i32 = cur_added;
        var chosen_user: i32 = cur_user;
        for (ties) |perm| {
            @memcpy(counts, initial_counts);
            var added = initial_added;
            var user = initial_user;
            for (ordered.items, 0..) |label, k| {
                for (chunk, perm) |s, p| {
                    const g = s.candidates[p].group(label) orelse continue;
                    if (g.hydrogen) continue;
                    if (label < 0 and counts[k] == 0) {
                        added += 1;
                    } else if (label > 0) {
                        user += 1;
                    }
                    counts[k] += 1;
                }
            }
            var take = false;
            if (user > cur_user) {
                take = true;
            } else if (user == cur_user) {
                if (added < cur_added) {
                    take = true;
                } else if (added == cur_added) {
                    const o = std.mem.order(i32, counts, largest);
                    if (o == .gt) {
                        take = true;
                    } else if (o == .eq) {
                        take = if (chosen) |c| keyLess(chunk, perm, c) else true;
                    }
                }
            }
            if (take) {
                chosen = perm;
                cur_user = user;
                cur_added = added;
                chosen_added = added;
                chosen_user = user;
                @memcpy(largest, counts);
            }
        }
        const result = chosen orelse best_perm;
        if (chosen != null) {
            saved.num_added = chosen_added;
            saved.num_matched_user = chosen_user;
        } else {
            saved.num_added = @intCast(self.labels.items.len);
        }
        saved.heavy_counts.clearRetainingCapacity();
        for (ordered.items, largest) |label, c| {
            var j: usize = 0;
            while (j < saved.heavy_counts.items.len and saved.heavy_counts.items[j].label < label) j += 1;
            try saved.heavy_counts.insert(a, j, .{ .label = label, .count = c });
        }
        return result;
    }
};

fn keyLess(chunk: []const Slot, a: []const usize, b: []const usize) bool {
    for (chunk, a, b) |s, x, y| {
        const o = std.mem.order(u8, s.candidates[x].key, s.candidates[y].key);
        if (o != .eq) return o == .lt;
    }
    return false;
}

fn addLinker(a: Allocator, linkers: *std.ArrayList(LinkerEntry), g: *const ScoredGroup) Error!void {
    var found = false;
    for (linkers.items) |*e| {
        if (e.attachments == g.attachments) {
            e.count += 1;
            found = true;
        }
    }
    if (!found) try linkers.append(a, .{ .attachments = g.attachments, .size = g.num_attachments, .count = 1 });
}

/// What one label adds to the score: `temp` from its sets, unless it has
/// linkers.
fn labelScore(temp: f64, linkers: []const LinkerEntry, total: f64) f64 {
    var max_linker: usize = 0;
    for (linkers) |e| {
        if (e.size > 1 or e.count > 1) {
            if (e.size > max_linker) max_linker = @max(e.size, e.count);
        }
    }
    var increment: f64 = 1.0;
    var linker_increment: f64 = 1.0;
    if (max_linker != 0) {
        linker_increment = @as(f64, @floatFromInt(max_linker)) / total;
    } else {
        increment = temp;
    }
    return increment * linker_increment;
}

/// The sum of (count / (place * total))^2 for set `i` of a label with the
/// groups of the chunk added and `pad` molecules without a group, the way
/// RDKit writes it: all counts, sorted. Only labels with fewer groups than
/// a chunk has molecules come here, so the set is small.
fn paddedSum(a: Allocator, set: ?*const MatchSet, groups: []const *const ScoredGroup, i: usize, pad: u32, total: f64) Error!f64 {
    var entries: std.ArrayList(Entry) = .empty;
    if (set) |s| {
        var it = s.counts.iterator();
        while (it.next()) |e| try entries.append(a, .{ .key = e.key_ptr.*, .count = e.value_ptr.* });
    }
    for (groups) |g| {
        if (i >= g.smiles.len) continue;
        for (entries.items) |*e| {
            if (e.key == g.smiles[i]) {
                e.count += 1;
                break;
            }
        } else try entries.append(a, .{ .key = g.smiles[i], .count = 1 });
    }
    for (entries.items) |*e| {
        if (e.key == 0) {
            e.count = pad;
            break;
        }
    } else try entries.append(a, .{ .key = 0, .count = pad });
    const counts = try a.alloc(u32, entries.items.len);
    for (entries.items, counts) |e, *c| c.* = e.count;
    std.mem.sort(u32, counts, {}, std.sort.desc(u32));
    var sum: f64 = 0;
    for (counts, 0..) |c, place| {
        const ls = @as(f64, @floatFromInt(c)) / (@as(f64, @floatFromInt(place + 1)) * total);
        sum += ls * ls;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Result

/// One decomposed molecule.
pub const Row = struct {
    /// Index of the molecule in the input.
    index: usize,
    /// The core as found in the molecule, with `[*:n]` at its labels.
    core: []const u8,
    /// R group SMILES per column of `Result.labels`, null where the
    /// molecule has none at that label.
    groups: []?[]const u8,
};

pub const Result = struct {
    arena: std.heap.ArenaAllocator,
    /// The R labels, ascending: column `i` of every row is `R<labels[i]>`.
    labels: []u32,
    rows: []Row,
    /// Input indices of the molecules the core does not match.
    unmatched: []usize,

    pub fn deinit(self: *Result) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Decomposes `mols` around `core`. The molecules must be sanitized.
pub fn decompose(allocator: Allocator, core: *const Core, mols: []const *Mol, options: Options) Error!Result {
    var result_arena = std.heap.ArenaAllocator.init(allocator);
    errdefer result_arena.deinit();
    const ra = result_arena.allocator();
    var work_arena = std.heap.ArenaAllocator.init(allocator);
    defer work_arena.deinit();
    const wa = work_arena.allocator();

    var interner: Interner = .{};
    var dec: Decomposer = .{ .arena = wa, .scratch = allocator };
    var matched: std.ArrayList(usize) = .empty;
    var unmatched: std.ArrayList(usize) = .empty;
    const chunk_size = @max(options.chunk_size, 1);
    for (mols, 0..) |m, i| {
        const mc = (try candidatesFor(wa, allocator, core, m, options, &interner)) orelse {
            try unmatched.append(ra, i);
            continue;
        };
        try matched.append(wa, i);
        try dec.add(mc, chunk_size);
    }
    try dec.process();

    // Labels that are hydrogen everywhere go.
    var kept: std.ArrayList(i32) = .empty;
    for (dec.labels.items) |l| {
        var all_h = true;
        for (dec.slots.items) |s| {
            const g = s.candidates[s.chosen.?].group(l) orelse continue;
            if (!g.hydrogen) all_h = false;
        }
        if (all_h and (l < 0 or options.remove_all_hydrogen_rgroups)) continue;
        try kept.append(wa, l);
    }
    // Final numbers: user labels keep theirs (all of the core's are
    // reserved), new labels take the smallest free numbers in RDKit's
    // order (the most negative internal label first).
    var used: std.AutoHashMapUnmanaged(u32, void) = .empty;
    for (core.user_label) |l| {
        if (l != 0) try used.put(wa, l, {});
    }
    var final: std.AutoHashMapUnmanaged(i32, u32) = .empty;
    for (kept.items) |l| {
        if (l > 0) try final.put(wa, l, @intCast(l));
    }
    for (kept.items) |l| {
        if (l > 0) continue;
        var next: u32 = 1;
        while (used.contains(next)) next += 1;
        try used.put(wa, next, {});
        try final.put(wa, l, next);
    }
    var columns: std.ArrayList(u32) = .empty;
    var it = final.valueIterator();
    while (it.next()) |v| try columns.append(ra, v.*);
    std.mem.sort(u32, columns.items, {}, std.sort.asc(u32));

    const rows = try ra.alloc(Row, matched.items.len);
    var row_arena = std.heap.ArenaAllocator.init(allocator);
    defer row_arena.deinit();
    for (dec.slots.items, matched.items, rows) |s, mi, *row| {
        _ = row_arena.reset(.retain_capacity);
        const cand = &s.candidates[s.chosen.?];
        row.* = try outputRow(ra, row_arena.allocator(), core, mols[mi], cand, &final, columns.items, options.use_chirality);
        row.index = mi;
    }
    return .{
        .arena = result_arena,
        .labels = columns.items,
        .rows = rows,
        .unmatched = unmatched.items,
    };
}

const FinalLabels = std.AutoHashMapUnmanaged(i32, u32);

fn finalLabel(final: *const FinalLabels, label: i32) u32 {
    return final.get(label) orelse 0;
}

fn outputRow(ra: Allocator, wa: Allocator, core: *const Core, mol: *Mol, cand: *const Candidate, final: *const FinalLabels, columns: []const u32, use_chirality: bool) Error!Row {
    const sp = try split(wa, core, mol, cand.assign);
    const groups = try ra.alloc(?[]const u8, columns.len);
    @memset(groups, null);
    for (sp.groups) |g| {
        const f = final.get(g.label) orelse continue;
        var texts: std.ArrayList([]u8) = .empty;
        for (g.fragments) |fi| try texts.append(wa, try fragmentSmiles(wa, mol, sp.fragments[fi], final, finalLabel));
        std.mem.sort([]u8, texts.items, {}, lessText);
        var joined: std.ArrayList(u8) = .empty;
        for (texts.items, 0..) |t, i| {
            if (i > 0) try joined.append(ra, '.');
            try joined.appendSlice(ra, t);
        }
        const col = std.mem.indexOfScalar(u32, columns, f).?;
        groups[col] = joined.items;
    }
    return .{ .index = 0, .core = try coreSmiles(ra, wa, core, mol, cand, sp, final, use_chirality), .groups = groups };
}

/// The core atoms of the molecule with a dummy for each label the molecule
/// has a group at.
fn coreSmiles(ra: Allocator, wa: Allocator, core: *const Core, mol: *Mol, cand: *const Candidate, sp: Split, final: *const FinalLabels, use_chirality: bool) Error![]const u8 {
    const nc = core.numAtoms();
    var out = Mol.init(wa);
    const map = try wa.alloc(AtomIdx, nc);
    @memset(map, removed_atom);
    const hs = try wa.alloc(i32, nc);
    for (0..nc) |c| {
        if (core.isAttachment(c) or core.dummy[c]) continue;
        const t = mol.atoms.items[cand.assign[c]];
        hs[c] = t.totalHs();
        map[c] = try out.addAtom(.{
            .atomic_num = t.atomic_num,
            .formal_charge = t.formal_charge,
            .isotope = t.isotope,
            .is_aromatic = t.is_aromatic,
            .radical_electrons = t.radical_electrons,
            .no_implicit = true,
        });
    }
    // Core atom of each molecule atom in the core.
    const core_atom_of = try wa.alloc(i32, mol.numAtoms());
    @memset(core_atom_of, -1);
    for (0..nc) |c| {
        if (map[c] != removed_atom) core_atom_of[cand.assign[c]] = @intCast(c);
    }
    var stereo_bonds: std.ArrayList(struct { mol: BondIdx, out: BondIdx }) = .empty;
    for (core.full.pattern.bonds) |qb| {
        if (map[qb.begin] == removed_atom or map[qb.end] == removed_atom) continue;
        const bi = mol.bondBetween(cand.assign[qb.begin], cand.assign[qb.end]) orelse continue;
        const b = mol.bonds.items[bi];
        const nb = try out.addBond(map[qb.begin], map[qb.end], b.order);
        out.bonds.items[nb].is_aromatic = b.is_aromatic;
        if (b.stereo != .none) try stereo_bonds.append(wa, .{ .mol = bi, .out = nb });
    }
    // Dummy of each (core atom, label).
    var dummy_at: std.ArrayList(struct { core_atom: usize, label: i32, atom: AtomIdx }) = .empty;
    for (sp.groups) |g| {
        const f = final.get(g.label) orelse continue;
        // The core atom the label sits on.
        const c: usize = if (g.label > 0) blk: {
            for (0..nc) |p| {
                if (core.user_label[p] == @as(u32, @intCast(g.label))) break :blk core.parent[p];
            }
            unreachable;
        } else @intCast(-1 - g.label);
        const d = try out.addAtom(.{ .atomic_num = 0, .atom_map = f });
        _ = try out.addBond(map[c], d, .single);
        try dummy_at.append(wa, .{ .core_atom = c, .label = g.label, .atom = d });
        if (g.hydrogen) hs[c] -= 1;
    }
    for (0..nc) |c| {
        if (map[c] != removed_atom) out.atoms.items[map[c]].explicit_hs = @intCast(@max(hs[c], 0));
    }
    // Cis/trans marks of core double bonds, relative to core atoms or to
    // the dummies that stand for the substituents.
    for (stereo_bonds.items) |sb| {
        const b = mol.bonds.items[sb.mol];
        var mark = b.stereo;
        var refs: [2]AtomIdx = undefined;
        for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
            const c: usize = @intCast(core_atom_of[end]);
            // The mark stays relative to a neighbour in the core, or to the
            // atom a user attachment point took (its dummy stands for it);
            // a substituent at a new label is cut off with its geometry.
            // RDKit keeps the mark only when its own reference atom is such
            // a neighbour, which depends on how the SMILES was written; any
            // such neighbour will do here, the mark inverted for the other
            // one.
            var found: ?AtomIdx = null;
            var flipped = false;
            for (mol.bondsOf(end)) |obi| {
                const nbr = mol.neighbor(end, obi);
                if (nbr == b.other(end)) continue;
                var r: ?AtomIdx = null;
                if (core_atom_of[nbr] >= 0) {
                    r = map[@intCast(core_atom_of[nbr])];
                } else {
                    for (0..nc) |p| {
                        if (core.isAttachment(p) and core.parent[p] == c and cand.assign[p] == nbr) {
                            r = refAtom(core_atom_of, map, sp, dummy_at.items, c, nbr);
                        }
                    }
                }
                const atom = r orelse continue;
                if (found == null or nbr == b.stereo_atoms[k]) {
                    found = atom;
                    flipped = nbr != b.stereo_atoms[k];
                }
            }
            if (found) |r| {
                refs[k] = r;
                if (flipped) mark = if (mark == .cis) .trans else .cis;
            } else {
                mark = .none;
                break;
            }
        }
        const ob = &out.bonds.items[sb.out];
        ob.stereo = mark;
        if (mark != .none) ob.stereo_atoms = if (ob.begin == map[@intCast(core_atom_of[b.begin])]) refs else .{ refs[1], refs[0] };
    }
    if (use_chirality) {
        // RDKit keeps the chirality of a core atom unless a substituent at
        // a new label hangs on it (whose bond the core does not describe).
        const hydrogen_id: AtomIdx = removed_atom;
        var seq_mol: std.ArrayList(AtomIdx) = .empty;
        var seq_out: std.ArrayList(AtomIdx) = .empty;
        atoms: for (0..nc) |c| {
            if (map[c] == removed_atom) continue;
            const t = cand.assign[c];
            const tag = mol.atoms.items[t].chiral_tag;
            if (tag == .none) continue;
            seq_mol.clearRetainingCapacity();
            seq_out.clearRetainingCapacity();
            for (mol.bondsOf(t)) |bi| try seq_mol.append(wa, mol.neighbor(t, bi));
            if (mol.atoms.items[t].totalHs() > 0) try seq_mol.append(wa, hydrogen_id);
            const oa = map[c];
            for (out.bondsOf(oa)) |bi| {
                const o = out.neighbor(oa, bi);
                if (out.atoms.items[o].atomic_num != 0 or out.atoms.items[o].atom_map == 0) {
                    // A core atom.
                    for (0..nc) |c2| {
                        if (map[c2] == o) try seq_out.append(wa, cand.assign[c2]);
                    }
                    continue;
                }
                for (dummy_at.items) |d| {
                    if (d.atom != o) continue;
                    const g = groupOf(sp, d.label);
                    if (g.hydrogen) {
                        try seq_out.append(wa, hydrogen_id);
                    } else if (d.label > 0) {
                        // The molecule atom the attachment point took.
                        for (0..nc) |p| {
                            if (core.user_label[p] == @as(u32, @intCast(d.label))) try seq_out.append(wa, cand.assign[p]);
                        }
                    } else continue :atoms;
                }
            }
            if (hs[c] > 0) try seq_out.append(wa, hydrogen_id);
            const parity = permutationParity(wa, seq_mol.items, seq_out.items) catch continue :atoms;
            out.atoms.items[oa].chiral_tag = if (parity) tag.flipped() else tag;
        }
    }
    try rgroup.finish(wa, &out);
    return ra.dupe(u8, try smiles_writer.write(wa, &out, .{}));
}

fn groupOf(sp: Split, label: i32) Group {
    for (sp.groups) |g| {
        if (g.label == label) return g;
    }
    unreachable;
}

/// Whether `b` is an odd permutation of `a`; an error when they are not
/// permutations of each other.
fn permutationParity(scratch: Allocator, a: []const AtomIdx, b: []const AtomIdx) error{ NotAPermutation, OutOfMemory }!bool {
    if (a.len != b.len) return error.NotAPermutation;
    const work = try scratch.dupe(AtomIdx, b);
    var odd = false;
    for (a, 0..) |x, i| {
        const j = std.mem.indexOfScalarPos(AtomIdx, work, i, x) orelse return error.NotAPermutation;
        if (j != i) {
            std.mem.swap(AtomIdx, &work[i], &work[j]);
            odd = !odd;
        }
    }
    return odd;
}

/// The atom of the core output that stands for molecule atom `nbr`, a
/// neighbour of core atom `c`: the core atom itself,
/// or the dummy of the label the substituent starting at `nbr` has.
fn refAtom(core_atom_of: []const i32, map: []const AtomIdx, sp: Split, dummies: anytype, c: usize, nbr: AtomIdx) ?AtomIdx {
    if (core_atom_of[nbr] >= 0) return map[@intCast(core_atom_of[nbr])];
    for (sp.fragments) |fr| {
        if (fr.atoms.len == 0) continue;
        for (fr.attachments) |att| {
            if (att.atom != nbr) continue;

            for (dummies) |d| {
                if (d.core_atom == c and d.label == att.label) return d.atom;
            }
        }
    }
    return null;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectRows(core_text: []const u8, smiles: []const []const u8, want: []const []const u8) !void {
    const a = testing.allocator;
    var cm = try root.parseSmiles(a, core_text, .{});
    defer cm.deinit();
    var core = try Core.fromMol(a, &cm);
    defer core.deinit();
    var mols: std.ArrayList(*Mol) = .empty;
    defer {
        for (mols.items) |m| {
            m.deinit();
            a.destroy(m);
        }
        mols.deinit(a);
    }
    for (smiles) |s| {
        const m = try a.create(Mol);
        m.* = try root.parseSmiles(a, s, .{});
        try mols.append(a, m);
    }
    var res = try decompose(a, &core, mols.items, .{});
    defer res.deinit();
    try testing.expectEqual(want.len, res.rows.len);
    for (res.rows, want) |row, w| {
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(a);
        try line.appendSlice(a, row.core);
        for (res.labels, row.groups) |l, g| {
            if (g) |text| try line.print(a, " R{d}={s}", .{ l, text });
        }
        // Compare in zchem's canonical form of the expected text.
        var parts = std.mem.splitScalar(u8, w, ' ');
        var expected: std.ArrayList(u8) = .empty;
        defer expected.deinit(a);
        var first = true;
        while (parts.next()) |p| {
            const eq = std.mem.indexOfScalar(u8, p, '=');
            const smi = if (eq) |e| p[e + 1 ..] else p;
            var m = try root.parseSmiles(a, smi, .{ .sanitize = false });
            defer m.deinit();
            try rgroup.finish(a, &m);
            const t = try smiles_writer.write(a, &m, .{});
            defer a.free(t);
            if (!first) try expected.append(a, ' ');
            first = false;
            if (eq) |e| try expected.appendSlice(a, p[0 .. e + 1]);
            try expected.appendSlice(a, t);
        }
        errdefer std.debug.print("got  {s}\nwant {s}\n", .{ line.items, expected.items });
        try testing.expectEqualStrings(expected.items, line.items);
    }
}

// Expected rows: RDKit 2026.09.2, RGroupDecompose([core], mols,
// asSmiles=True).
test "decomposition on a symmetric core" {
    try expectRows("c1ccccc1", &.{
        "Cc1ccccc1",
        "Cc1ccc(Cl)cc1",
        "Clc1ccccc1",
        "OC(C)(C)c1ccc(Br)cc1C",
        "c1ccccc1",
    }, &.{
        "c1c([*:2])c([*:1])cc([*:4])c1[*:3] R1=[H][*:1] R2=[H][*:2] R3=[H][*:3] R4=C[*:4]",
        "c1c([*:2])c([*:1])cc([*:4])c1[*:3] R1=[H][*:1] R2=Cl[*:2] R3=[H][*:3] R4=C[*:4]",
        "c1c([*:2])c([*:1])cc([*:4])c1[*:3] R1=[H][*:1] R2=[H][*:2] R3=[H][*:3] R4=Cl[*:4]",
        "c1c([*:2])c([*:1])cc([*:4])c1[*:3] R1=Br[*:1] R2=[H][*:2] R3=CC(C)(O)[*:3] R4=C[*:4]",
        "c1c([*:2])c([*:1])cc([*:4])c1[*:3] R1=[H][*:1] R2=[H][*:2] R3=[H][*:3] R4=[H][*:4]",
    });
}

test "decomposition with two groups on one atom and a linker" {
    // RDKit puts O at R1 and N at R2 for OC1CCC(N)C1 but the other way
    // round for NC1CCC(O)C1: both score the same and its last tie break is
    // the match order. zchem takes the decomposition whose R groups sort
    // first, whatever the atom order.
    for ([_][]const u8{ "OC1CCC(N)C1", "NC1CCC(O)C1", "C1C(N)CCC1O" }) |second| {
        try expectRows("C1CCCC1", &.{ "CC1(C)CCCC1", second, "C1CC2CCC1C2" }, &.{
            "C1CC([*:2])CC1[*:1] R1=[H][*:1] R2=C[*:2].C[*:2]",
            "C1CC([*:2])CC1[*:1] R1=N[*:1] R2=O[*:2]",
            "C1CC([*:2])CC1[*:1] R1=C(C[*:2])[*:1] R2=C(C[*:2])[*:1]",
        });
    }
}

test "decomposition with labelled attachment points" {
    try expectRows("c1ccc([*:1])cc1[*:2]", &.{ "Cc1ccccc1N", "Cc1ccc(Cl)cc1", "Clc1ccc(F)cc1O" }, &.{
        "c1c([*:1])c([*:3])cc([*:4])c1[*:2] R1=C[*:1] R2=[H][*:2] R3=N[*:3] R4=[H][*:4]",
        "c1c([*:1])c([*:3])cc([*:4])c1[*:2] R1=C[*:1] R2=[H][*:2] R3=[H][*:3] R4=Cl[*:4]",
        "c1c([*:1])c([*:3])cc([*:4])c1[*:2] R1=F[*:1] R2=O[*:2] R3=[H][*:3] R4=Cl[*:4]",
    });
}

test "MatchSet keeps the sum of the sorted counts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set: MatchSet = .{};
    var counts: [40]u32 = @splat(0);
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    for (0..2000) |step| {
        // Few keys early on, so that some counts get large.
        const key = random.uintLessThan(u32, if (step < 1000) 6 else 40);
        if (step % 97 == 0) {
            // What the padding does: a count set outright.
            const value = 1 + random.uintLessThan(u32, 5);
            try set.set(a, key, value);
            counts[key] = value;
            set.sum = set.exactSum();
        } else {
            try set.increment(a, key);
            counts[key] += 1;
        }
        var sorted = counts;
        std.mem.sort(u32, &sorted, {}, std.sort.desc(u32));
        var expected: f64 = 0;
        for (sorted, 0..) |c, place| {
            const r = @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(place + 1));
            expected += r * r;
        }
        try testing.expectApproxEqRel(expected, set.exactSum(), 1e-14);
        try testing.expectApproxEqRel(expected, set.sum, 1e-12);
    }
}

fn decomposeOnce(a: Allocator, core_mol: *const Mol, mols: []const *Mol) !void {
    var core = try Core.fromMol(a, core_mol);
    defer core.deinit();
    var res = try decompose(a, &core, mols, .{});
    defer res.deinit();
}

test "decomposition frees everything when an allocation fails" {
    const a = testing.allocator;
    var cm = try root.parseSmiles(a, "c1ccc([*:1])cc1[*:2]", .{});
    defer cm.deinit();
    var m1 = try root.parseSmiles(a, "Cc1ccccc1N", .{});
    defer m1.deinit();
    var m2 = try root.parseSmiles(a, "Clc1ccc(F)cc1O", .{});
    defer m2.deinit();
    const mols = [_]*Mol{ &m1, &m2 };
    try testing.checkAllAllocationFailures(a, decomposeOnce, .{ &cm, @as([]const *Mol, &mols) });
}
