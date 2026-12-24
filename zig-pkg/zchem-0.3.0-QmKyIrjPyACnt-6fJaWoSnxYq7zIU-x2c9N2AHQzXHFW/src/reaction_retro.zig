//! Applying a (retro) reaction template with rdchiral's stereo rules: a
//! port of `rdchiralRun` (`rdchiral/main.py`) and what it calls in
//! `initialization.py`, `chiral.py`, `bonds.py` and `clean.py`, function
//! by function; each function names its counterpart.
//!
//! The reaction runs on the reactant with its stereo removed
//! (`reaction.zig`'s runner, which reports where each product atom came
//! from), and rdchiral's rules decide the stereo of each outcome: an outcome
//! is dropped when a tetrahedral centre or a double bond of the reactant
//! that the template could have specified does not match it; tetrahedral
//! centres are copied from the reactant or the product template, or
//! inverted, by comparing neighbour map numbers; double-bond directions are
//! restored from the reactant; bonds the template does not touch but the
//! product lost (ring openings split across products) are put back.
//! Enantiomeric outcomes are merged into the racemate as rdchiral does, on
//! the SMILES text.
//!
//! Outcomes are zchem's canonical SMILES; rdchiral's are RDKit's, so the
//! text differs while the molecules agree. Where rdchiral's result depends
//! on the text of RDKit's SMILES (merging enantiomers) zchem works on its
//! own text. See "rdchiral" in `docs/other-tools-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const reaction = @import("reaction.zig");
const smarts = @import("smarts.zig");
const query_mod = @import("query.zig");
const smiles_writer = @import("smiles_writer.zig");
const stereo = @import("stereo.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
const root = @import("root.zig");
const reaction_template = @import("reaction_template.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondDir = mol_mod.BondDir;
const ChiralTag = mol_mod.ChiralTag;

const unset = std.math.maxInt(u32);

pub const Error = Allocator.Error || error{
    /// The template does not read as a valid reaction, or changes an
    /// element (rdchiral raises).
    InvalidTemplate,
    /// The reactant SMILES does not read.
    InvalidReactant,
    /// The template has more than one reactant template (RDKit's
    /// `RunReactants` with one molecule raises).
    ReactantCountMismatch,
};

fn opposite(dir: BondDir) BondDir {
    return switch (dir) {
        .none => .none,
        .up => .down,
        .down => .up,
    };
}

/// A template atom as `rdchiralRun` reads it.
const TAtom = struct {
    /// Map number after `initialize_rxn_from_smarts` (700 and up for
    /// atoms the products do not have).
    map: u32,
    chiral: ChiralTag,
    /// Neighbours (indices into the same side), in bond order.
    nbrs: []const u32,
    /// `'H' in atom.GetSmarts()`.
    smarts_h: bool,
};

const TBond = struct { begin: u32, end: u32, is_double: bool, dir: BondDir };

/// All templates of one side combined (`get_template_frags_from_rxn`).
const Side = struct {
    atoms: []TAtom,
    bonds: []TBond,
    /// Bonds of each atom, in bond order.
    bonds_of: [][]u32,
    by_map: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    fn degree(self: *const Side, a: u32) usize {
        return self.atoms[a].nbrs.len;
    }

    fn hasBond(self: *const Side, a: u32, b: u32) bool {
        return std.mem.indexOfScalar(u32, self.atoms[a].nbrs, b) != null;
    }

    fn other(self: *const Side, bi: u32, a: u32) u32 {
        const b = self.bonds[bi];
        return if (b.begin == a) b.end else b.begin;
    }
};

/// The texts of a SMARTS template's atoms, in atom order (for rdchiral's
/// `'H' in atom.GetSmarts()`).
fn atomTexts(arena: Allocator, text: []const u8) Allocator.Error![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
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
            try out.append(arena, text[i..@min(j + 1, text.len)]);
            i = j + 1;
            continue;
        }
        if (c == '%') {
            i += 1;
            if (i < text.len and text[i] == '(') {
                while (i < text.len and text[i] != ')') i += 1;
                i += 1;
            } else i += 2;
            continue;
        }
        if (std.ascii.isAlphabetic(c) or c == '*') {
            if (i + 1 < text.len and ((c == 'C' and text[i + 1] == 'l') or (c == 'B' and text[i + 1] == 'r'))) {
                try out.append(arena, text[i .. i + 2]);
                i += 2;
            } else {
                try out.append(arena, text[i .. i + 1]);
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    return out.items;
}

fn buildSide(arena: Allocator, queries: []const query_mod.Query, texts: []const []const u8) Allocator.Error!Side {
    var atoms: std.ArrayList(TAtom) = .empty;
    var bonds: std.ArrayList(TBond) = .empty;
    var bonds_of: std.ArrayList([]u32) = .empty;
    for (queries, texts) |*q, text| {
        const p = &q.pattern;
        const offset: u32 = @intCast(atoms.items.len);
        const boffset: u32 = @intCast(bonds.items.len);
        const atom_text = try atomTexts(arena, text);
        for (p.atoms, 0..) |qa, i| {
            const nbrs = try arena.alloc(u32, p.degree(@intCast(i)));
            const bl = try arena.alloc(u32, nbrs.len);
            for (p.bondsOf(@intCast(i)), nbrs, bl) |bi, *n, *b| {
                n.* = offset + p.bonds[bi].other(@intCast(i));
                b.* = boffset + bi;
            }
            const t = if (i < atom_text.len) atom_text[i] else "";
            try atoms.append(arena, .{
                .map = qa.atom_map,
                .chiral = qa.chiral_tag,
                .nbrs = nbrs,
                .smarts_h = std.mem.indexOfScalar(u8, t, 'H') != null,
            });
            try bonds_of.append(arena, bl);
        }
        for (p.bonds) |qb| try bonds.append(arena, .{
            .begin = offset + qb.begin,
            .end = offset + qb.end,
            .is_double = qb.is_double,
            .dir = qb.dir,
        });
    }
    return .{ .atoms = atoms.items, .bonds = bonds.items, .bonds_of = bonds_of.items };
}

/// `template_atom_could_have_been_tetra`.
fn couldHaveBeenTetra(side: *const Side, a: u32) bool {
    const d = side.degree(a);
    return !(d < 3 or (d == 3 and !side.atoms[a].smarts_h));
}

const Quad = [4]u32;
const DirPair = [2]BondDir;

/// A prepared template (`rdchiralReaction`).
pub const Template = struct {
    rxn: reaction.Reaction,
    rt: Side,
    pt: Side,
    required_rt_bond_defs: std.AutoHashMapUnmanaged(Quad, DirPair) = .empty,
    required_bond_defs_coreatoms: std.AutoHashMapUnmanaged([2]u32, void) = .empty,

    /// `rdchiralReaction.__init__` (`initialize_rxn_from_smarts` and the
    /// rest). Everything is allocated in `arena`.
    pub fn init(arena: Allocator, text: []const u8) Error!Template {
        var rxn = reaction.Reaction.parse(arena, text, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidTemplate,
        };
        if (rxn.validation.errors != 0) return error.InvalidTemplate;

        const clean = try reaction.cleanText(arena, text);
        // The two reaction arrows; `->` is a dative bond.
        const first = arrowFrom(clean, 0) orelse return error.InvalidTemplate;
        const second = arrowFrom(clean, first + 1) orelse return error.InvalidTemplate;
        const r_parts = try reaction.splitComponents(arena, clean[0..first], 0);
        const p_parts = try reaction.splitComponents(arena, clean[second + 1 ..], 0);
        const r_texts = try arena.alloc([]const u8, r_parts.len);
        for (r_parts, r_texts) |p, *t| t.* = p.text;
        const p_texts = try arena.alloc([]const u8, p_parts.len);
        const p_queries = try arena.alloc(query_mod.Query, p_parts.len);
        for (p_parts, p_texts, p_queries) |p, *t, *q| {
            t.* = p.text;
            q.* = smarts.parse(arena, p.text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidTemplate,
            };
        }
        var self: Template = .{
            .rxn = rxn,
            .rt = try buildSide(arena, rxn.reactants, r_texts),
            .pt = try buildSide(arena, p_queries, p_texts),
        };
        _ = &rxn;

        // Unmapped reactant atoms, and those whose number the products do
        // not have, get numbers from 700.
        var prd_maps: std.AutoHashMapUnmanaged(u32, void) = .empty;
        for (self.pt.atoms) |a| {
            if (a.map != 0) try prd_maps.put(arena, a.map, {});
        }
        var unmapped: u32 = 700;
        for (self.rt.atoms) |*a| {
            if (a.map == 0 or !prd_maps.contains(a.map)) {
                a.map = unmapped;
                unmapped += 1;
            }
        }
        if (unmapped > 800) return error.InvalidTemplate;
        for (self.rt.atoms, 0..) |a, i| try self.rt.by_map.put(arena, a.map, @intCast(i));
        for (self.pt.atoms, 0..) |a, i| {
            if (a.map != 0) try self.pt.by_map.put(arena, a.map, @intCast(i));
        }
        try self.enumeratePossibleCistransDefs(arena);
        return self;
    }

    /// `enumerate_possible_cistrans_defs` on the reactant templates, atoms
    /// labelled by map number.
    fn enumeratePossibleCistransDefs(self: *Template, arena: Allocator) Allocator.Error!void {
        const side = &self.rt;
        for (side.bonds) |b| {
            if (!b.is_double) continue;
            const ba = b.begin;
            const bb = b.end;
            if (side.degree(ba) == 1 or side.degree(bb) == 1) continue;
            const ba_label = side.atoms[ba].map;
            const bb_label = side.atoms[bb].map;
            try self.required_bond_defs_coreatoms.put(arena, .{ ba_label, bb_label }, {});
            try self.required_bond_defs_coreatoms.put(arena, .{ bb_label, ba_label }, {});

            const ba_nbrs = try labelsWithout(arena, side, ba, bb_label);
            const bb_nbrs = try labelsWithout(arena, side, bb, ba_label);
            const ba_max = std.mem.max(u32, ba_nbrs);
            const bb_max = std.mem.max(u32, bb_nbrs);

            var front_spec: ?BondDir = null;
            for (side.bonds_of[ba]) |bi| {
                const x = side.bonds[bi];
                if (x.dir == .none) continue;
                if (side.atoms[x.begin].map == ba_label) {
                    front_spec = if (side.atoms[x.end].map != ba_max) x.dir else opposite(x.dir);
                    break;
                }
                front_spec = if (side.atoms[x.begin].map != ba_max) opposite(x.dir) else x.dir;
                break;
            }
            var back_spec: ?BondDir = null;
            if (front_spec != null) {
                for (side.bonds_of[bb]) |bi| {
                    const x = side.bonds[bi];
                    if (x.dir == .none) continue;
                    if (side.atoms[x.end].map == bb_label) {
                        back_spec = if (side.atoms[x.begin].map != bb_max) x.dir else opposite(x.dir);
                        break;
                    }
                    back_spec = if (side.atoms[x.end].map != bb_max) opposite(x.dir) else x.dir;
                    break;
                }
            }
            if (front_spec == null or back_spec == null) {
                for (ba_nbrs) |s| for (bb_nbrs) |e| {
                    const nn: DirPair = .{ .none, .none };
                    for ([_]Quad{
                        .{ s, ba_label, bb_label, e }, .{ ba_label, s, bb_label, e },
                        .{ s, ba_label, e, bb_label }, .{ ba_label, s, e, bb_label },
                        .{ bb_label, e, s, ba_label }, .{ e, bb_label, s, ba_label },
                        .{ bb_label, e, ba_label, s }, .{ e, bb_label, ba_label, s },
                    }) |k| try self.required_rt_bond_defs.put(arena, k, nn);
                };
                continue;
            }
            const locally_cis = front_spec.? != back_spec.?;
            for (ba_nbrs) |s| for (bb_nbrs) |e| {
                const needs_inversion = (s != ba_max) != (e != bb_max);
                for ([_]BondDir{ .up, .down }) |sd| {
                    const ed = if (locally_cis != needs_inversion) opposite(sd) else sd;
                    const entries = [_]struct { Quad, DirPair }{
                        .{ .{ s, ba_label, bb_label, e }, .{ sd, ed } },
                        .{ .{ ba_label, s, bb_label, e }, .{ opposite(sd), ed } },
                        .{ .{ s, ba_label, e, bb_label }, .{ sd, opposite(ed) } },
                        .{ .{ ba_label, s, e, bb_label }, .{ opposite(sd), opposite(ed) } },
                        .{ .{ bb_label, e, s, ba_label }, .{ ed, sd } },
                        .{ .{ bb_label, e, ba_label, s }, .{ ed, opposite(sd) } },
                        .{ .{ e, bb_label, s, ba_label }, .{ opposite(ed), sd } },
                        .{ .{ e, bb_label, ba_label, s }, .{ opposite(ed), opposite(sd) } },
                    };
                    for (entries) |entry| try self.required_rt_bond_defs.put(arena, entry[0], entry[1]);
                }
            };
        }
    }
};

/// The first `>` at or after `start` that is not the end of a dative bond
/// (`->`), as `reaction.cleanText` tells them apart.
fn arrowFrom(text: []const u8, start: usize) ?usize {
    var i = start;
    while (std.mem.indexOfScalarPos(u8, text, i, '>')) |k| {
        if (k == 0 or text[k - 1] != '-') return k;
        i = k + 1;
    }
    return null;
}

/// Map numbers of an atom's neighbours with the first `skip` removed.
fn labelsWithout(arena: Allocator, side: *const Side, a: u32, skip: u32) Allocator.Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    var removed = false;
    for (side.atoms[a].nbrs) |n| {
        const l = side.atoms[n].map;
        if (!removed and l == skip) {
            removed = true;
            continue;
        }
        try out.append(arena, l);
    }
    if (out.items.len == 0) try out.append(arena, 0);
    return out.items;
}

/// A double bond of the reactant as `get_atoms_across_double_bonds`
/// describes it.
const AcrossDouble = struct {
    atoms: [4]u32,
    dirs: [2]?BondDir,
    implicit: bool,
};

/// A prepared reactant (`rdchiralReactants`): every atom mapped with its
/// index plus one.
pub const Reactants = struct {
    mol: Mol,
    achiral: Mol,
    /// Bond directions as written in the SMILES (RDKit keeps them on the
    /// bonds it reads).
    dirs: []BondDir,
    /// `_ChiralityPossible`.
    possible: []bool,
    /// `bond_dirs_by_mapnum` in insertion order, and its lookup.
    dir_entries: []const DirEntry,
    dir_lookup: std.AutoHashMapUnmanaged([2]u32, BondDir) = .empty,
    across: []const AcrossDouble,

    const DirEntry = struct { key: [2]u32, dir: BondDir };

    /// `rdchiralReactants.__init__`.
    pub fn init(arena: Allocator, smiles: []const u8) Error!Reactants {
        var rank_list: std.ArrayList(u32) = .empty;
        var m = root.parseSmiles(arena, smiles, .{ .smiles_dialect = .rdkit, .cx_extensions = false, .rdkit_bond_order = &rank_list }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidReactant,
        };
        for (m.atoms.items, 0..) |*a, i| a.atom_map = @intCast(i + 1);
        const dirs = try reaction_template.writtenDirections(arena, smiles, &m);
        const possible = try arena.alloc(bool, m.numAtoms());
        try stereo.unspecifiedCenters(arena, &m, possible);
        for (m.atoms.items, possible) |a, *p| p.* = p.* or a.chiral_tag != .none;

        var achiral = try m.clone(arena);
        for (achiral.atoms.items) |*a| {
            a.chiral_tag = .none;
            a.nontet = .none;
        }
        for (achiral.bonds.items) |*b| {
            b.stereo = .none;
            b.dir = .none;
        }
        achiral.stereo_groups.clearRetainingCapacity();

        var self: Reactants = .{ .mol = m, .achiral = achiral, .dirs = dirs, .possible = possible, .dir_entries = &.{}, .across = &.{} };
        // RDKit's bond order (ring closures last, by ring number), which
        // rdchiral's loops follow.
        const rank = rank_list.items;
        const order = try arena.alloc(BondIdx, m.numBonds());
        for (rank, 0..) |rk, bi| order[rk] = @intCast(bi);
        var entries: std.ArrayList(DirEntry) = .empty;
        for (order) |obi| {
            const b = m.bonds.items[obi];
            const d = dirs[obi];
            if (d == .none) continue;
            const i = b.begin + 1;
            const j = b.end + 1;
            try entries.append(arena, .{ .key = .{ i, j }, .dir = d });
            try entries.append(arena, .{ .key = .{ j, i }, .dir = opposite(d) });
            try self.dir_lookup.put(arena, .{ i, j }, d);
            try self.dir_lookup.put(arena, .{ j, i }, opposite(d));
        }
        self.dir_entries = entries.items;
        self.across = try getAtomsAcrossDoubleBonds(arena, &self.mol, dirs, order, rank);
        return self;
    }
};

/// `get_atoms_across_double_bonds`, atoms labelled by map number.
fn getAtomsAcrossDoubleBonds(arena: Allocator, m: *Mol, dirs: []const BondDir, order: []const BondIdx, rank: []const u32) Allocator.Error![]const AcrossDouble {
    var out: std.ArrayList(AcrossDouble) = .empty;
    const info = try m.ringInfo();
    for (order) |bi| {
        const b = m.bonds.items[bi];
        if (b.order != .double or b.is_aromatic) continue;
        const ba = b.begin;
        const bb = b.end;
        if (m.degree(ba) == 1 or m.degree(bb) == 1) continue;
        const label = struct {
            fn f(x: AtomIdx) u32 {
                return x + 1;
            }
        }.f;
        var front: ?[2]u32 = null;
        var back: ?[2]u32 = null;
        var front_dir: ?BondDir = null;
        var back_dir: ?BondDir = null;
        var implicit = false;
        var bab: ?BondIdx = null;
        var bbb: ?BondIdx = null;
        for (try bondsInRdkitOrder(arena, m, ba, rank)) |x| {
            if (m.bonds.items[x].order == .double and !m.bonds.items[x].is_aromatic) continue;
            bab = x;
            if (dirs[x] != .none) {
                front = .{ label(m.bonds.items[x].begin), label(m.bonds.items[x].end) };
                front_dir = dirs[x];
                break;
            }
        }
        for (try bondsInRdkitOrder(arena, m, bb, rank)) |x| {
            if (m.bonds.items[x].order == .double and !m.bonds.items[x].is_aromatic) continue;
            bbb = x;
            if (dirs[x] != .none) {
                back = .{ label(m.bonds.items[x].begin), label(m.bonds.items[x].end) };
                back_dir = dirs[x];
                break;
            }
        }
        const xa = bab orelse continue;
        const xb = bbb orelse continue;
        if (front_dir == null or back_dir == null) {
            if (info.bond_ring_count[bi] > 0) {
                for (info.atom_rings) |ring| {
                    const has = struct {
                        fn f(r: []const AtomIdx, a: AtomIdx) bool {
                            return std.mem.indexOfScalar(AtomIdx, r, a) != null;
                        }
                    }.f;
                    if (!has(ring, ba) or !has(ring, bb)) continue;
                    const oa = m.neighbor(ba, xa);
                    const ob = m.neighbor(bb, xb);
                    front = .{ label(oa), label(ba) };
                    back = .{ label(bb), label(ob) };
                    if (has(ring, oa) != has(ring, ob)) {
                        front_dir = .up;
                        back_dir = .up;
                    } else {
                        front_dir = .up;
                        back_dir = .down;
                    }
                    implicit = true;
                    break;
                }
            } else {
                front = .{ label(m.bonds.items[xa].begin), label(m.bonds.items[xa].end) };
                front_dir = .none;
                back = .{ label(m.bonds.items[xb].begin), label(m.bonds.items[xb].end) };
                back_dir = .none;
            }
        }
        const f = front orelse continue;
        const k = back orelse continue;
        try out.append(arena, .{ .atoms = .{ f[0], f[1], k[0], k[1] }, .dirs = .{ front_dir, back_dir }, .implicit = implicit });
    }
    return out.items;
}

fn bondsInRdkitOrder(arena: Allocator, m: *const Mol, atom: AtomIdx, rank: []const u32) Allocator.Error![]BondIdx {
    const out = try arena.dupe(BondIdx, m.bondsOf(atom));
    const lt = struct {
        fn f(r: []const u32, x: BondIdx, y: BondIdx) bool {
            return r[x] < r[y];
        }
    }.f;
    std.mem.sort(BondIdx, out, rank, lt);
    return out;
}

/// `parity4`: the parity of the permutation sorting four values.
fn parity4(data: []const i64) u1 {
    var inversions: u32 = 0;
    for (0..4) |i| for (i + 1..4) |j| {
        if (data[i] > data[j]) inversions += 1;
    };
    return @intCast(inversions % 2);
}

/// What `atom_chirality_matches` reads from an atom: its tag, the map
/// numbers of its neighbours in bond order, and the two flags.
const ChiralView = struct {
    tag: ChiralTag,
    nbrs: []const i64,
    /// `_ChiralityPossible` (molecule atoms).
    possible: bool = false,
    /// `template_atom_could_have_been_tetra` (template atoms).
    tetra_possible: bool = false,
};

/// `atom_chirality_matches`: 1 match, -1 inverted, 0 no match, 2
/// ambiguous.
fn atomChiralityMatches(tmp: ChiralView, mol: ChiralView) i32 {
    if (mol.tag == .none) {
        if (tmp.tag == .none) return 2;
        if (!mol.possible) return 2;
        return 0;
    }
    if (tmp.tag == .none) {
        if (tmp.tetra_possible) return 0;
        return 2;
    }
    if (tmp.nbrs.len < 3 or mol.nbrs.len < 3) return 2;
    var t: [8]i64 = undefined;
    var mo: [8]i64 = undefined;
    const tn = @min(tmp.nbrs.len, 7);
    const mn = @min(mol.nbrs.len, 7);
    @memcpy(t[0..tn], tmp.nbrs[0..tn]);
    @memcpy(mo[0..mn], mol.nbrs[0..mn]);
    var tl = tn;
    var ml = mn;
    if (tl < 4) {
        t[tl] = -1;
        tl += 1;
    }
    if (ml < 4) {
        mo[ml] = -1;
        ml += 1;
    }
    var only_src: [8]i64 = undefined;
    var n_src: usize = 0;
    for (t[0..tl]) |x| {
        if (std.mem.indexOfScalar(i64, mo[0..ml], x) == null) {
            only_src[n_src] = x;
            n_src += 1;
        }
    }
    var n_mol: usize = 0;
    for (mo[0..ml]) |x| {
        if (std.mem.indexOfScalar(i64, t[0..tl], x) == null) n_mol += 1;
    }
    if (n_src > 1 or n_mol > 1) return 2;
    const tmp_parity = parity4(t[0..tl]);
    var mapped: [8]i64 = undefined;
    for (mo[0..ml], 0..) |x, k| {
        mapped[k] = if (std.mem.indexOfScalar(i64, t[0..tl], x) != null) x else blk: {
            n_src -= 1;
            break :blk only_src[n_src];
        };
    }
    const mol_parity = parity4(mapped[0..ml]);
    const parity_matches = tmp_parity == mol_parity;
    const tag_matches = tmp.tag == mol.tag;
    return if (parity_matches == tag_matches) 1 else -1;
}

/// The outcome of one product set while rdchiral works on it.
const Outcome = struct {
    mol: Mol,
    /// Per atom: map number, `old_mapno` (0 if none), and whether it has
    /// `react_atom_idx`.
    mapnum: std.ArrayList(u32),
    old_mapno: std.ArrayList(u32),
    from_reactant: std.ArrayList(bool),
    /// Bond directions set by rdchiral, per bond.
    dirs: std.ArrayList(BondDir),
};

fn outcomeView(arena: Allocator, o: *const Outcome, a: AtomIdx) Allocator.Error!ChiralView {
    const nbrs = try arena.alloc(i64, o.mol.degree(a));
    for (o.mol.bondsOf(a), nbrs) |bi, *n| n.* = o.mapnum.items[o.mol.neighbor(a, bi)];
    return .{ .tag = o.mol.atoms.items[a].chiral_tag, .nbrs = nbrs };
}

fn templateView(arena: Allocator, side: *const Side, cur_map: []const u32, a: u32) Allocator.Error!ChiralView {
    const nbrs = try arena.alloc(i64, side.atoms[a].nbrs.len);
    for (side.atoms[a].nbrs, nbrs) |n, *x| x.* = cur_map[n];
    return .{ .tag = side.atoms[a].chiral, .nbrs = nbrs, .tetra_possible = couldHaveBeenTetra(side, a) };
}

fn reactantView(arena: Allocator, r: *const Reactants, a: AtomIdx) Allocator.Error!ChiralView {
    const nbrs = try arena.alloc(i64, r.mol.degree(a));
    for (r.mol.bondsOf(a), nbrs) |bi, *n| n.* = r.mol.neighbor(a, bi) + 1;
    return .{ .tag = r.mol.atoms.items[a].chiral_tag, .nbrs = nbrs, .possible = r.possible[a] };
}

/// `copy_chirality` from `src` to outcome atom `a`.
fn copyChirality(arena: Allocator, o: *Outcome, src: ChiralView, a: AtomIdx) Allocator.Error!void {
    const d = o.mol.degree(a);
    if (d < 3) return;
    if (d == 3) {
        for (o.mol.bondsOf(a)) |bi| {
            const b = o.mol.bonds.items[bi];
            if (b.order != .single or b.is_aromatic) return;
        }
    }
    o.mol.atoms.items[a].chiral_tag = src.tag;
    if (atomChiralityMatches(src, try outcomeView(arena, o, a)) == -1) {
        o.mol.atoms.items[a].chiral_tag = o.mol.atoms.items[a].chiral_tag.flipped();
    }
}

/// `restore_bond_stereo_to_sp2_atom`.
fn restoreBondStereoToSp2Atom(o: *Outcome, a: AtomIdx, r: *const Reactants) bool {
    const m = &o.mol;
    const map = o.mapnum.items;
    for (m.bondsOf(a)) |bi| {
        const b = m.bonds.items[bi];
        if (r.dir_lookup.contains(.{ map[b.other(a)], map[a] })) {
            if (r.dir_lookup.get(.{ map[b.begin], map[b.end] })) |d| o.dirs.items[bi] = d;
            return true;
        }
    }
    const deg = m.degree(a);
    if (deg == 2 or deg == 3) {
        for (m.bondsOf(a)) |bi| {
            const b = m.bonds.items[bi];
            if (b.order == .double and !b.is_aromatic) continue;
            const other = b.other(a);
            const needs_inversion = if (deg == 2)
                o.old_mapno.items[other] != 0
            else
                o.old_mapno.items[other] != 0 or o.from_reactant.items[other];
            for (r.dir_entries) |e| {
                if (e.dir == .none) continue;
                if (e.key[0] == map[b.begin]) {
                    o.dirs.items[bi] = if (needs_inversion) opposite(e.dir) else e.dir;
                    return true;
                }
            }
        }
    }
    return false;
}

/// `rdchiralRun` with its defaults (`combine_enantiomers=True`, map
/// numbers removed): the distinct outcomes as SMILES, each component
/// canonical, components sorted.
pub fn run(arena: Allocator, tmpl: *const Template, r: *const Reactants) Error![][]const u8 {
    if (tmpl.rxn.numReactants() != 1) return error.ReactantCountMismatch;
    var origins: std.ArrayList([]reaction.Origin) = .empty;
    var achiral = r.achiral;
    const mols = [_]*Mol{&achiral};
    var sets = tmpl.rxn.runReactants(arena, &mols, .{ .origins = &origins }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return &.{},
    };
    _ = &sets;

    var final: std.ArrayList([]const u8) = .empty;
    const cur_map_rt = try arena.alloc(u32, tmpl.rt.atoms.len);
    const cur_map_pt = try arena.alloc(u32, tmpl.pt.atoms.len);

    for (0..sets.len()) |k| {
        const set = sets.get(k);
        const set_origins = origins.items[k * sets.width ..][0..sets.width];
        if (try runOutcome(arena, tmpl, r, set, set_origins, cur_map_rt, cur_map_pt)) |smiles| {
            var known = false;
            for (final.items) |s| known = known or std.mem.eql(u8, s, smiles);
            if (!known) try final.append(arena, smiles);
        }
    }
    return combineEnantiomersIntoRacemic(arena, final.items);
}

/// The body of `rdchiralRun`'s loop over outcomes; null for an outcome it
/// skips.
fn runOutcome(
    arena: Allocator,
    tmpl: *const Template,
    r: *const Reactants,
    set: []Mol,
    set_origins: [][]reaction.Origin,
    cur_map_rt: []u32,
    cur_map_pt: []u32,
) Error!?[]const u8 {
    // Map numbers: reactant atoms keep theirs, new atoms get 900 and up.
    var unmapped: u32 = 900;
    const mapnums = try arena.alloc([]u32, set.len);
    const olds = try arena.alloc([]u32, set.len);
    for (set, set_origins, mapnums, olds, 0..) |*m, orig, *mn, *old, t| {
        mn.* = try arena.alloc(u32, m.numAtoms());
        old.* = try arena.alloc(u32, m.numAtoms());
        const ptmpl = tmpl.rxn.products[t];
        for (mn.*, old.*, 0..) |*x, *o, i| {
            o.* = 0;
            if (!orig[i].isNone()) {
                x.* = orig[i].atom + 1;
                if (i < ptmpl.atoms.len and ptmpl.atoms[i].atom_map != 0) o.* = ptmpl.atoms[i].atom_map;
            } else {
                x.* = unmapped;
                unmapped += 1;
            }
        }
    }

    // atoms_rt: outcome map number -> reactant template atom.
    for (tmpl.rt.atoms, cur_map_rt) |a, *c| c.* = a.map;
    var atoms_rt: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
    for (mapnums, olds) |mn, old| {
        for (mn, old) |x, o| {
            if (o == 0) continue;
            const t = tmpl.rt.by_map.get(o) orelse continue;
            try atoms_rt.put(arena, x, t);
        }
    }
    for (atoms_rt.keys(), atoms_rt.values()) |x, t| cur_map_rt[t] = x;

    // Chirality of the matched atoms.
    var prev: ?i32 = null;
    for (atoms_rt.keys(), atoms_rt.values()) |x, t| {
        const match = atomChiralityMatches(try templateView(arena, &tmpl.rt, cur_map_rt, t), try reactantView(arena, r, x - 1));
        if (match == 0) return null;
        if (match == 2) continue;
        if (prev) |p| {
            if (p != match) return null;
        } else prev = match;
    }

    // Double bonds of the reactant the template could have specified.
    for (r.across) |ad| {
        var all = true;
        for (ad.atoms) |x| all = all and atoms_rt.contains(x);
        if (!all) continue;
        var key: Quad = undefined;
        for (ad.atoms, &key) |x, *kk| kk.* = tmpl.rt.atoms[atoms_rt.get(x).?].map;
        const tdirs = tmpl.required_rt_bond_defs.get(key) orelse continue;
        const d0 = ad.dirs[0] orelse continue;
        const d1 = ad.dirs[1] orelse continue;
        const same = d0 == tdirs[0] and d1 == tdirs[1];
        const flipped_same = opposite(d0) == tdirs[0] and opposite(d1) == tdirs[1];
        const implicit_ok = tdirs[0] == .none and tdirs[1] == .none and ad.implicit;
        if (!same and !flipped_same and !implicit_ok) return null;
    }

    // One molecule; stitched where products share reactant atoms.
    var o: Outcome = .{ .mol = Mol.init(arena), .mapnum = .empty, .old_mapno = .empty, .from_reactant = .empty, .dirs = .empty };
    var by_map: std.AutoHashMapUnmanaged(u32, AtomIdx) = .empty;
    var duplicates = false;
    {
        var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
        for (mapnums) |mn| for (mn) |x| {
            if ((try seen.getOrPut(arena, x)).found_existing) duplicates = true;
        };
    }
    for (set, mapnums, olds, set_origins, 0..) |*m, mn, old, orig, t| {
        const local = try arena.alloc(AtomIdx, m.numAtoms());
        for (m.atoms.items, 0..) |a, i| {
            if (duplicates and t > 0) {
                if (by_map.get(mn[i])) |existing| {
                    local[i] = existing;
                    continue;
                }
            }
            local[i] = try o.mol.addAtom(a);
            try o.mapnum.append(arena, mn[i]);
            try o.old_mapno.append(arena, old[i]);
            try o.from_reactant.append(arena, !orig[i].isNone());
            if (!by_map.contains(mn[i])) try by_map.put(arena, mn[i], local[i]);
        }
        for (m.bonds.items) |b| {
            const x = local[b.begin];
            const y = local[b.end];
            if (o.mol.bondBetween(x, y) != null) continue;
            const bi = try o.mol.addBond(x, y, b.order);
            o.mol.bonds.items[bi].is_aromatic = b.is_aromatic;
            o.mol.bonds.items[bi].stereo = b.stereo;
            o.mol.bonds.items[bi].stereo_atoms = .{ local[b.stereo_atoms[0]], local[b.stereo_atoms[1]] };
        }
    }
    try o.dirs.appendNTimes(arena, .none, o.mol.numBonds());

    // atoms_pt and atoms_p.
    for (tmpl.pt.atoms, cur_map_pt) |a, *c| c.* = a.map;
    var atoms_pt: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    for (o.mapnum.items, o.old_mapno.items) |x, old| {
        if (old == 0) continue;
        const t = tmpl.pt.by_map.get(old) orelse continue;
        try atoms_pt.put(arena, x, t);
        cur_map_pt[t] = x;
    }
    var atoms_p: std.AutoHashMapUnmanaged(u32, AtomIdx) = .empty;
    for (o.mapnum.items, 0..) |x, i| {
        if (x != 0) try atoms_p.put(arena, x, @intCast(i));
    }

    // Bonds of the reactant the product lost without the template saying so.
    for (r.mol.bonds.items, 0..) |b, rbi| {
        const i = b.begin + 1;
        const j = b.end + 1;
        const pi = atoms_p.get(i) orelse continue;
        const pj = atoms_p.get(j) orelse continue;
        if (o.mol.bondBetween(pi, pj) != null) continue;
        const ti = atoms_rt.get(i);
        const tj = atoms_rt.get(j);
        if (ti != null and tj != null and tmpl.rt.hasBond(ti.?, tj.?)) continue;
        const bi = try o.mol.addBond(pi, pj, b.order);
        o.mol.bonds.items[bi].is_aromatic = b.is_aromatic;
        try o.dirs.append(arena, r.dirs[rbi]);
    }

    // SanitizeMol.
    {
        const table = try arena.alloc(AtomIdx, o.mol.numAtoms());
        for (table, 0..) |*x, i| x.* = @intCast(i);
        const bond_count = o.mol.numBonds();
        const removed = hydrogens.removeHsTracked(&o.mol, table) catch return null;
        if (removed) {
            const n = o.mol.numAtoms();
            for (0..n) |i| {
                o.mapnum.items[i] = o.mapnum.items[table[i]];
                o.old_mapno.items[i] = o.old_mapno.items[table[i]];
                o.from_reactant.items[i] = o.from_reactant.items[table[i]];
            }
            o.mapnum.items.len = n;
            o.old_mapno.items.len = n;
            o.from_reactant.items.len = n;
            // Directions are only kept on unchanged bond lists.
            if (o.mol.numBonds() != bond_count) @memset(o.dirs.items, .none);
            o.dirs.items.len = o.mol.numBonds();
            atoms_p.clearRetainingCapacity();
            for (o.mapnum.items, 0..) |x, i| try atoms_p.put(arena, x, @intCast(i));
        }
        sanitize_mod.sanitize(arena, &o.mol, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
    }

    // Tetrahedral centres.
    var copied: std.ArrayList(AtomIdx) = .empty;
    for (0..o.mol.numAtoms()) |ii| {
        const a: AtomIdx = @intCast(ii);
        const x = o.mapnum.items[a];
        if (o.old_mapno.items[a] == 0) {
            if (!o.from_reactant.items[a]) continue;
            try copyChirality(arena, &o, try reactantView(arena, r, x - 1), a);
            if (o.mol.atoms.items[a].chiral_tag != .none) try copied.append(arena, a);
            continue;
        }
        const t_r = atoms_rt.get(x) orelse continue;
        const t_p = atoms_pt.get(x) orelse continue;
        if (couldHaveBeenTetra(&tmpl.rt, t_r)) {
            if (couldHaveBeenTetra(&tmpl.pt, t_p)) {
                if (tmpl.pt.atoms[t_p].chiral == .none) {
                    o.mol.atoms.items[a].chiral_tag = .none;
                } else if (tmpl.rt.atoms[t_r].chiral == .none) {
                    try copyChirality(arena, &o, try templateView(arena, &tmpl.pt, cur_map_pt, t_p), a);
                } else {
                    try copyChirality(arena, &o, try reactantView(arena, r, x - 1), a);
                    const pv = try templateView(arena, &tmpl.pt, cur_map_pt, t_p);
                    const rv = try templateView(arena, &tmpl.rt, cur_map_rt, t_r);
                    if (atomChiralityMatches(pv, rv) == -1) {
                        o.mol.atoms.items[a].chiral_tag = o.mol.atoms.items[a].chiral_tag.flipped();
                    }
                }
            }
        } else if (!couldHaveBeenTetra(&tmpl.pt, t_p)) {
            try copyChirality(arena, &o, try reactantView(arena, r, x - 1), a);
            if (o.mol.atoms.items[a].chiral_tag != .none) try copied.append(arena, a);
        } else {
            try copyChirality(arena, &o, try templateView(arena, &tmpl.pt, cur_map_pt, t_p), a);
        }
    }

    // Double bonds.
    const info = try o.mol.ringInfo();
    for (o.mol.bonds.items, 0..) |b, bi| {
        if (b.order != .double or b.is_aromatic) continue;
        if (info.bond_ring_count[bi] > 0) continue;
        const ba = b.begin;
        const bb = b.end;
        if (o.mol.degree(ba) == 1 or o.mol.degree(bb) == 1) continue;
        const oa = o.old_mapno.items[ba];
        const ob = o.old_mapno.items[bb];
        if (oa != 0 and ob != 0) {
            if (tmpl.required_bond_defs_coreatoms.contains(.{ oa, ob })) continue;
        } else if (!o.from_reactant.items[ba] and !o.from_reactant.items[bb]) continue;
        if (!restoreBondStereoToSp2Atom(&o, ba, r)) continue;
        _ = restoreBondStereoToSp2Atom(&o, bb, r);
    }
    var any_dir = false;
    for (o.dirs.items) |d| any_dir = any_dir or d != .none;
    if (any_dir) {
        for (o.mol.bonds.items, o.dirs.items) |*b, d| b.dir = d;
        stereo.assignBondStereoFromDirections(&o.mol);
    }

    // Centres copied from the reactant that are not centres here.
    for (o.mol.atoms.items) |*a| a.atom_map = 0;
    stereo.cleanup(arena, &o.mol) catch return null;
    for (copied.items) |a| {
        if (o.mol.atoms.items[a].chiral_tag == .none) return null;
    }

    const smiles = try smiles_writer.write(arena, &o.mol, .{});
    return canonicalizeOutcomeSmiles(arena, smiles);
}

/// `canonicalize_outcome_smiles`: read again and written, components
/// sorted.
fn canonicalizeOutcomeSmiles(arena: Allocator, smiles: []const u8) Allocator.Error!?[]const u8 {
    var m = root.parseSmiles(arena, smiles, .{ .cx_extensions = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const text = try smiles_writer.write(arena, &m, .{});
    return try sortedComponents(arena, text);
}

fn lessString(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn sortedComponents(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |p| try parts.append(arena, p);
    std.mem.sort([]const u8, parts.items, {}, lessString);
    return std.mem.join(arena, ".", parts.items);
}

const OutcomeSet = struct {
    items: std.ArrayList([]const u8) = .empty,

    fn contains(self: *const OutcomeSet, s: []const u8) bool {
        return self.index(s) != null;
    }

    fn index(self: *const OutcomeSet, s: []const u8) ?usize {
        for (self.items.items, 0..) |x, i| {
            if (std.mem.eql(u8, x, s)) return i;
        }
        return null;
    }

    fn remove(self: *OutcomeSet, s: []const u8) bool {
        const i = self.index(s) orelse return false;
        _ = self.items.orderedRemove(i);
        return true;
    }

    fn add(self: *OutcomeSet, arena: Allocator, s: []const u8) Allocator.Error!void {
        if (!self.contains(s)) try self.items.append(arena, s);
    }
};

/// Read and written again, components sorted (rdchiral's re-parse after
/// merging); null when it does not read.
fn reparse(arena: Allocator, smiles: []const u8) Allocator.Error!?[]const u8 {
    return canonicalizeOutcomeSmiles(arena, smiles);
}

/// Matches of `(/)([^=./\\]+=[^=./\\]+)(/)` (or with `\`), as
/// `re.finditer` finds them.
const TransMatch = struct { start: usize, end: usize, mid_start: usize, mid_end: usize };

fn findTrans(arena: Allocator, s: []const u8, mark: u8) Allocator.Error![]TransMatch {
    var out: std.ArrayList(TransMatch) = .empty;
    const stop = "=./\\";
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] != mark) {
            i += 1;
            continue;
        }
        var j = i + 1;
        while (j < s.len and std.mem.indexOfScalar(u8, stop, s[j]) == null) j += 1;
        if (j == i + 1 or j >= s.len or s[j] != '=') {
            i += 1;
            continue;
        }
        var k = j + 1;
        while (k < s.len and std.mem.indexOfScalar(u8, stop, s[k]) == null) k += 1;
        if (k == j + 1 or k >= s.len or s[k] != mark) {
            i += 1;
            continue;
        }
        try out.append(arena, .{ .start = i, .end = k + 1, .mid_start = i + 1, .mid_end = k });
        i = k + 1;
    }
    return out.items;
}

/// `combine_enantiomers_into_racemic`, on zchem's SMILES text.
fn combineEnantiomersIntoRacemic(arena: Allocator, outcomes: []const []const u8) Error![][]const u8 {
    var set: OutcomeSet = .{};
    for (outcomes) |s| try set.add(arena, s);
    const snapshot = try arena.dupe([]const u8, set.items.items);
    for (snapshot) |original| {
        var smiles = original;
        // `@@` centres whose inversion is another outcome.
        var positions: std.ArrayList(usize) = .empty;
        var p: usize = 0;
        while (std.mem.indexOfPos(u8, original, p, "@@")) |at| {
            try positions.append(arena, at);
            p = at + 2;
        }
        for (positions.items) |at| {
            if (at + 2 > smiles.len) continue;
            const inv = try std.mem.concat(arena, u8, &.{ smiles[0..at], "@", smiles[at + 2 ..] });
            if (!set.contains(inv)) continue;
            _ = set.remove(smiles);
            _ = set.remove(inv);
            const racemic = try std.mem.concat(arena, u8, &.{ smiles[0..at], smiles[at + 2 ..] });
            smiles = (try reparse(arena, racemic)) orelse return error.InvalidReactant;
            try set.add(arena, smiles);
        }
        // Trans double bonds whose cis form is another outcome.
        var matches: std.ArrayList(TransMatch) = .empty;
        try matches.appendSlice(arena, try findTrans(arena, smiles, '/'));
        try matches.appendSlice(arena, try findTrans(arena, smiles, '\\'));
        const base = smiles;
        for (matches.items) |mt| {
            if (mt.end > smiles.len) continue;
            const g1 = base[mt.start .. mt.start + 1];
            const g2 = base[mt.mid_start..mt.mid_end];
            const g3 = base[mt.end - 1 .. mt.end];
            const opp = struct {
                fn f(g: []const u8) []const u8 {
                    return if (g[0] == '/') "\\" else "/";
                }
            }.f;
            const pre = smiles[0..mt.start];
            const post = smiles[mt.end..];
            const cis1 = try std.mem.concat(arena, u8, &.{ pre, g1, g2, opp(g3), post });
            const cis2 = try std.mem.concat(arena, u8, &.{ pre, opp(g1), g2, g3, post });
            const trans2 = try std.mem.concat(arena, u8, &.{ pre, opp(g1), g2, opp(g3), post });
            var remove = false;
            if (set.remove(cis1)) remove = true;
            if (set.remove(cis2)) remove = true;
            if (set.contains(trans2) and set.contains(smiles)) _ = set.remove(trans2);
            if (remove) {
                _ = set.remove(smiles);
                const plain = try std.mem.concat(arena, u8, &.{ pre, g2, post });
                smiles = (try reparse(arena, plain)) orelse return error.InvalidReactant;
                try set.add(arena, smiles);
            }
        }
    }
    return set.items.items;
}

/// `rdchiralRunText`.
pub fn runText(arena: Allocator, template: []const u8, reactant_smiles: []const u8) Error![][]const u8 {
    const tmpl = try Template.init(arena, template);
    const r = try Reactants.init(arena, reactant_smiles);
    return run(arena, &tmpl, &r);
}

// ---------------------------------------------------------------------------

const testing = std.testing;

fn expectOutcomes(template: []const u8, smiles: []const u8, expected: []const []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const got = try runText(arena, template, smiles);
    // Compare as zchem canonical SMILES of the expected outcomes.
    var want: std.ArrayList([]const u8) = .empty;
    for (expected) |e| try want.append(arena, (try canonicalizeOutcomeSmiles(arena, e)).?);
    std.mem.sort([]const u8, want.items, {}, lessString);
    const have = try arena.dupe([]const u8, got);
    std.mem.sort([]const u8, have, {}, lessString);
    errdefer for (have) |h| std.debug.print("got {s}\n", .{h});
    try testing.expectEqual(want.items.len, have.len);
    for (want.items, have) |w, h| try testing.expectEqualStrings(w, h);
}

// Cases of rdchiral's test suite (`test_rdchiral_cases.json`).
test "rdchiral test cases" {
    try expectOutcomes("[C:1](=[O:3])[OH:2]>>[C:1](=[O:3])[O:2]CC", "OC(=O)CCCCCC", &.{"CCCCCCC(=O)OCC"});
    try expectOutcomes("[C:1](=[O:3])[OH:2]>>[C:1](=[O:3])[O:2]CC", "OC(=O)CC[C@H](F)Cl", &.{"CCOC(=O)CC[C@H](F)Cl"});
    try expectOutcomes("[C:1][C@:2]([F:3])([Cl:4])[O:5]>>[C:1][C@@:2]([F:3])([Cl:4])[O:5]", "CC[C@](F)(Cl)O", &.{"CC[C@@](O)(F)Cl"});
}

test "a dative bond in the template is not a reaction arrow" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const tmpl = try Template.init(arena_state.allocator(), "[N:1]->[Cu:2]>>[N:1].[Cu:2]");
    try testing.expectEqual(@as(usize, 2), tmpl.rt.atoms.len);
    try testing.expectEqual(@as(usize, 2), tmpl.pt.atoms.len);
}
