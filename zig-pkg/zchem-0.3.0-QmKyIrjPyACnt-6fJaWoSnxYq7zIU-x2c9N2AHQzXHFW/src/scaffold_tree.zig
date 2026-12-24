//! Scaffold trees: the hierarchy of Schuffenhauer et al., J. Chem. Inf.
//! Model. 2007, 47, 47-58, from the Murcko scaffold of a molecule down to a
//! single ring by removing one ring at a time.
//!
//! The implementation follows ScaffoldGraph's (UCLCheminformatics, MIT;
//! `scaffoldgraph/tree.py`, `core/fragment.py`
//! `MurckoRingFragmenter(use_scheme_4=True)` and
//! `prioritization/original_rules.py`) step by step: every ring is removed in
//! turn (with the linkers that join it to the rest and, for fusion atoms,
//! only what belongs to it alone), the pieces are sanitized without clean-up
//! (a piece that does not kekulize is dropped), those with exactly one ring
//! less are the candidate parents, and the 13 rules filter them one after
//! the other (a rule that would leave nothing is skipped) until one is left.
//! Rule 13 breaks ties on the canonical SMILES, zchem's, so the choice can
//! differ from ScaffoldGraph's (RDKit's SMILES order) there; see
//! `docs/other-tools-differences.md`.
//!
//! Rule 7 (a fully aromatic ring system must not be dissected so that it
//! stops being aromatic) is not a filter in ScaffoldGraph; by default it is
//! not one here either (dissections that lose kekulizability are dropped,
//! as there). `Options.rule7` turns on the paper's rule: prefer candidates
//! whose ring system that held the removed ring stays fully aromatic when it
//! was.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const scaffold = @import("scaffold.zig");
const sanitize_mod = @import("sanitize.zig");
const standardize = @import("standardize.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Error = scaffold.Error || sanitize_mod.SanitizeError;

/// The rule that left a single candidate (ScaffoldGraph's names).
pub const Rule = enum(u8) {
    /// The first scaffold, nothing was removed to get it.
    none,
    /// Only one candidate existed.
    last_remaining,
    rule01,
    rule02,
    rule03,
    rule04,
    rule05,
    rule06,
    rule07,
    rule08,
    rule09a,
    rule09b,
    rule09c,
    rule10,
    rule11,
    rule12,
    rule13,

    /// ScaffoldGraph's name for the rule (`original rule 01`).
    pub fn name(self: Rule) []const u8 {
        return switch (self) {
            .none => "none",
            .last_remaining => "last remaining",
            .rule01 => "original rule 01",
            .rule02 => "original rule 02",
            .rule03 => "original rule 03",
            .rule04 => "original rule 04",
            .rule05 => "original rule 05",
            .rule06 => "original rule 06",
            .rule07 => "original rule 07",
            .rule08 => "original rule 08",
            .rule09a => "original rule 09a",
            .rule09b => "original rule 09b",
            .rule09c => "original rule 09c",
            .rule10 => "original rule 10",
            .rule11 => "original rule 11",
            .rule12 => "original rule 12",
            .rule13 => "original rule 13",
        };
    }
};

pub const Options = struct {
    /// Apply the paper's rule 7 as a filter (ScaffoldGraph leaves it out).
    rule7: bool = false,
};

/// One level of a scaffold tree.
pub const Scaffold = struct {
    mol: Mol,
    /// Canonical SMILES of `mol`.
    smiles: []u8,
    n_rings: u32,
    /// The rule that chose this scaffold as the parent of the one before
    /// it; `.none` for the first (the molecule's own scaffold).
    rule: Rule,

    pub fn deinit(self: *Scaffold, allocator: Allocator) void {
        self.mol.deinit();
        allocator.free(self.smiles);
        self.* = undefined;
    }
};

pub fn freeScaffolds(allocator: Allocator, items: []Scaffold) void {
    for (items) |*s| s.deinit(allocator);
    allocator.free(items);
}

// ---------------------------------------------------------------------------
// Fragmentation (MurckoRingFragmenter with scheme 4)

fn isHetero(z: u8) bool {
    return z != 1 and z != 6;
}

/// `correct_atom_props`: an atom that loses a neighbour gets hydrogens
/// instead of what was fixed for it.
fn correctAtomProps(mol: *Mol, idx: AtomIdx) void {
    const a = &mol.atoms.items[idx];
    if (a.is_aromatic and a.atomic_num != 6) {
        a.explicit_hs = 1;
    } else if (a.no_implicit or a.chiral_tag != .none) {
        a.no_implicit = false;
        a.explicit_hs = 0;
        a.chiral_tag = .none;
        a.nontet = .none;
    }
}

const LinkerWalk = struct {
    mol: *Mol,
    info: *const @import("rings.zig").RingInfo,
    remove: []bool,
    visited: []bool,
    /// Ring atoms the walk ended at.
    attachments: *std.ArrayList(AtomIdx),
    allocator: Allocator,

    /// `collect_linker_atoms`' inner `collect`.
    fn collect(self: *LinkerWalk, origin: AtomIdx) Allocator.Error!void {
        const m = self.mol;
        for (m.bondsOf(origin)) |bi| {
            if (self.visited[bi] or self.info.isBondInRing(bi)) continue;
            const other = m.neighbor(origin, bi);
            const deg = m.degree(other);
            if (deg == 1) {
                self.remove[origin] = true;
                self.remove[other] = true;
                correctAtomProps(m, origin);
                self.visited[bi] = true;
            } else if (deg == 2) {
                self.remove[origin] = true;
                self.visited[bi] = true;
                try self.collect(other);
            } else {
                var non_terminal: u32 = 0;
                for (m.bondsOf(other)) |obi| {
                    if (m.degree(m.neighbor(other, obi)) != 1) non_terminal += 1;
                }
                if (non_terminal < 3) {
                    self.remove[origin] = true;
                    self.visited[bi] = true;
                    try self.collect(other);
                } else {
                    if (m.bonds.items[bi].order != .double) {
                        self.remove[origin] = true;
                        correctAtomProps(m, other);
                        self.visited[bi] = true;
                    }
                    if (self.info.isAtomInRing(other)) try self.attachments.append(self.allocator, other);
                }
            }
        }
    }
};

/// `collect_linker_atoms`: marks the linker atoms starting at `origin`
/// (an atom of a ring being removed) in `remove` and appends the ring atoms
/// at the ends of the linkers, and `origin` itself when it is in a ring, to
/// `attachments`.
fn collectLinkerAtoms(
    allocator: Allocator,
    mol: *Mol,
    info: *const @import("rings.zig").RingInfo,
    origin: AtomIdx,
    remove: []bool,
    include_origin: bool,
    attachments: *std.ArrayList(AtomIdx),
) Allocator.Error!void {
    const visited = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(visited);
    @memset(visited, false);
    var walk: LinkerWalk = .{
        .mol = mol,
        .info = info,
        .remove = remove,
        .visited = visited,
        .attachments = attachments,
        .allocator = allocator,
    };
    try walk.collect(origin);
    if (!include_origin) remove[origin] = false;
    if (info.isAtomInRing(origin)) try attachments.append(allocator, origin);
}

/// A copy of `mol` without the flagged atoms and bonds.
fn rebuild(allocator: Allocator, mol: *const Mol, remove_atom: []const bool, remove_bond: []const bool) Allocator.Error!Mol {
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(AtomIdx, mol.numAtoms());
    defer allocator.free(map);
    for (mol.atoms.items, 0..) |a, i| {
        if (!remove_atom[i]) map[i] = try out.addAtom(a);
    }
    for (mol.bonds.items, 0..) |b, bi| {
        if (remove_atom[b.begin] or remove_atom[b.end] or remove_bond[bi]) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        out.bonds.items[nb].is_aromatic = b.is_aromatic;
    }
    return out;
}

const Candidate = struct {
    mol: Mol,
    removed_ring: u32,
};

/// Sanitization without clean-up, radicals and stereo clean-up, as
/// ScaffoldGraph's `partial_sanitization`: null when it fails.
fn partialSanitize(allocator: Allocator, mol: *Mol) bool {
    sanitize_mod.sanitizeWith(allocator, mol, .{ .clean_up = false }, null) catch return false;
    return true;
}

/// The connected pieces of `mol`.
fn splitComponents(allocator: Allocator, mol: *const Mol) Allocator.Error![]Mol {
    const n = mol.numAtoms();
    const comp = try allocator.alloc(u32, n);
    defer allocator.free(comp);
    @memset(comp, std.math.maxInt(u32));
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);
    var out: std.ArrayList(Mol) = .empty;
    errdefer {
        for (out.items) |*m| m.deinit();
        out.deinit(allocator);
    }
    var n_comp: u32 = 0;
    for (0..n) |s| {
        if (comp[s] != std.math.maxInt(u32)) continue;
        queue.clearRetainingCapacity();
        comp[s] = n_comp;
        try queue.append(allocator, @intCast(s));
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const u = queue.items[head];
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (comp[v] != std.math.maxInt(u32)) continue;
                comp[v] = n_comp;
                try queue.append(allocator, v);
            }
        }
        n_comp += 1;
    }
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    for (0..n_comp) |c| {
        for (remove, comp) |*r, x| r.* = x != c;
        try out.append(allocator, try scaffold.withoutAtoms(allocator, mol, remove));
    }
    return out.toOwnedSlice(allocator);
}

/// `MurckoRingFragmenter(use_scheme_4=True).fragment`: the scaffolds with one
/// ring less that follow from removing each ring of `child`.
fn fragment(allocator: Allocator, child: *Mol, out: *std.ArrayList(Candidate)) Error!void {
    const info = try child.ringInfo();
    const n_rings = info.numRings();
    const n_atoms = child.numAtoms();
    const n_bonds = child.numBonds();

    const remove_atom = try allocator.alloc(bool, n_atoms);
    defer allocator.free(remove_atom);
    const remove_bond = try allocator.alloc(bool, n_bonds);
    defer allocator.free(remove_bond);
    var ignore: std.ArrayList(AtomIdx) = .empty;
    defer ignore.deinit(allocator);

    for (0..n_rings) |rix| {
        var edit = try child.clone(allocator);
        defer edit.deinit();
        @memset(remove_atom, false);
        @memset(remove_bond, false);
        const ring_atoms = info.atom_rings[rix];
        for (ring_atoms) |idx| {
            if (info.atom_ring_count[idx] == 1) {
                if (child.degree(idx) > 2) {
                    ignore.clearRetainingCapacity();
                    try collectLinkerAtoms(allocator, &edit, info, idx, remove_atom, true, &ignore);
                } else {
                    remove_atom[idx] = true;
                }
            } else {
                correctAtomProps(&edit, idx);
            }
        }
        // Bonds only this ring has, between two atoms that stay.
        for (info.bond_rings[rix]) |bi| {
            if (info.bond_ring_count[bi] != 1) continue;
            const b = child.bonds.items[bi];
            if (!remove_atom[b.begin] and !remove_atom[b.end]) {
                remove_bond[bi] = true;
                correctAtomProps(&edit, b.begin);
                correctAtomProps(&edit, b.end);
            }
        }
        // Scheme 4: the fusion bond of a three-membered ring with one
        // hetero atom becomes a double bond.
        if (ring_atoms.len == 3) {
            var n_het: u32 = 0;
            for (ring_atoms) |idx| n_het += @intFromBool(isHetero(child.atoms.items[idx].atomic_num));
            if (n_het == 1) {
                var shared: ?BondIdx = null;
                var n_shared: u32 = 0;
                for (info.bond_rings[rix]) |bi| {
                    if (info.bond_ring_count[bi] > 1) {
                        shared = bi;
                        n_shared += 1;
                    }
                }
                if (n_shared == 1) edit.bonds.items[shared.?].order = .double;
            }
        }

        var piece = try rebuild(allocator, &edit, remove_atom, remove_bond);
        defer piece.deinit();
        if (!partialSanitize(allocator, &piece)) continue;
        const parts = try splitComponents(allocator, &piece);
        defer allocator.free(parts);
        for (parts) |*p| {
            const count = (try p.ringInfo()).numRings();
            if (count == n_rings - 1) {
                try out.append(allocator, .{ .mol = p.*, .removed_ring = @intCast(rix) });
            } else {
                p.deinit();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rules

const Context = struct {
    allocator: Allocator,
    child: *Mol,
    cands: []Candidate,
    /// Indices into `cands` still in the race.
    alive: std.ArrayList(u32),
    options: Options,

    /// Keeps the candidates for which `value` is the minimum (or maximum),
    /// or all of them when none would remain.
    fn filterBy(self: *Context, comptime mode: enum { min, max }, values: []const i64) void {
        var best = values[self.alive.items[0]];
        for (self.alive.items) |c| {
            best = if (mode == .min) @min(best, values[c]) else @max(best, values[c]);
        }
        var n: usize = 0;
        for (self.alive.items) |c| {
            if (values[c] == best) {
                self.alive.items[n] = c;
                n += 1;
            }
        }
        self.alive.shrinkRetainingCapacity(n);
    }

    fn filterBool(self: *Context, keep: []const bool) void {
        var n_keep: usize = 0;
        for (self.alive.items) |c| n_keep += @intFromBool(keep[c]);
        if (n_keep == 0) return;
        var n: usize = 0;
        for (self.alive.items) |c| {
            if (keep[c]) {
                self.alive.items[n] = c;
                n += 1;
            }
        }
        self.alive.shrinkRetainingCapacity(n);
    }
};

fn countElement(mol: *const Mol, atoms: []const AtomIdx, z: u8) i64 {
    var n: i64 = 0;
    for (atoms) |a| n += @intFromBool(mol.atoms.items[a].atomic_num == z);
    return n;
}

fn countHetero(mol: *const Mol, atoms: []const AtomIdx) i64 {
    var n: i64 = 0;
    for (atoms) |a| n += @intFromBool(isHetero(mol.atoms.items[a].atomic_num));
    return n;
}

/// Rule 3's property: acyclic bonds that are neither double nor triple
/// (the SMARTS `*!@!=!#*`).
fn acyclicLinkerBonds(mol: *Mol) !i64 {
    const info = try mol.ringInfo();
    var n: i64 = 0;
    for (mol.bonds.items, 0..) |b, bi| {
        if (info.isBondInRing(@intCast(bi))) continue;
        if (b.order == .double or b.order == .triple) continue;
        n += 1;
    }
    return n;
}

/// Rule 4's number: |number of bonds shared between rings - (rings - 1)|,
/// signed.
fn bridgeDelta(mol: *Mol) !i64 {
    const info = try mol.ringInfo();
    var shared: i64 = 0;
    for (info.bond_ring_count) |c| {
        if (c > 1) shared += c - 1;
    }
    return shared - (@as(i64, @intCast(info.numRings())) - 1);
}

/// Atoms of the ring system of `child` that holds ring `rix`.
fn ringSystemAtoms(allocator: Allocator, child: *Mol, rix: u32) ![]bool {
    const info = try child.ringInfo();
    const in_sys = try allocator.alloc(bool, child.numAtoms());
    @memset(in_sys, false);
    for (info.atom_rings[rix]) |a| in_sys[a] = true;
    var changed = true;
    while (changed) {
        changed = false;
        for (info.atom_rings) |r| {
            var touches = false;
            for (r) |a| touches = touches or in_sys[a];
            if (!touches) continue;
            for (r) |a| {
                if (!in_sys[a]) {
                    in_sys[a] = true;
                    changed = true;
                }
            }
        }
    }
    return in_sys;
}

/// Whether every bond of every ring in the system is aromatic.
fn systemAromatic(mol: *Mol, in_sys: []const bool) !bool {
    const info = try mol.ringInfo();
    for (mol.bonds.items, 0..) |b, bi| {
        if (!info.isBondInRing(@intCast(bi))) continue;
        if (!(in_sys[b.begin] and in_sys[b.end])) continue;
        if (b.order != .aromatic) return false;
    }
    return true;
}

fn countAromaticBonds(mol: *const Mol) usize {
    var n: usize = 0;
    for (mol.bonds.items) |b| n += @intFromBool(b.order == .aromatic);
    return n;
}

/// Picks the parent of `child` among `cands`; returns the index and the rule.
fn prioritize(ctx: *Context) Error!struct { idx: u32, rule: Rule } {
    const allocator = ctx.allocator;
    const cands = ctx.cands;
    const child = ctx.child;
    const n = cands.len;
    if (n == 1) return .{ .idx = 0, .rule = .last_remaining };

    const info = try child.ringInfo();
    ctx.alive = .empty;
    defer ctx.alive.deinit(allocator);
    for (0..n) |i| try ctx.alive.append(allocator, @intCast(i));

    const values = try allocator.alloc(i64, n);
    defer allocator.free(values);
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);

    const order = [_]Rule{
        .rule01,  .rule02,  .rule03,  .rule04, .rule05, .rule06, .rule07, .rule08,
        .rule09a, .rule09b, .rule09c, .rule10, .rule11, .rule12, .rule13,
    };
    for (order) |rule| {
        switch (rule) {
            .rule01 => {
                for (cands, keep) |c, *k| {
                    const r = info.atom_rings[c.removed_ring];
                    k.* = r.len == 3 and countHetero(child, r) == 1;
                }
                ctx.filterBool(keep);
            },
            .rule02 => {
                for (cands, keep) |c, *k| k.* = info.atom_rings[c.removed_ring].len < 12;
                ctx.filterBool(keep);
            },
            .rule03 => {
                for (cands, values) |*c, *v| v.* = try acyclicLinkerBonds(&c.mol);
                ctx.filterBy(.min, values);
            },
            .rule04 => {
                for (cands, values) |*c, *v| v.* = @intCast(@abs(try bridgeDelta(&c.mol)));
                ctx.filterBy(.max, values);
            },
            .rule05 => {
                for (cands, keep) |*c, *k| k.* = (try bridgeDelta(&c.mol)) >= 1;
                ctx.filterBool(keep);
            },
            .rule06 => {
                for (cands, keep) |c, *k| {
                    const s = info.atom_rings[c.removed_ring].len;
                    k.* = s == 3 or s == 5 or s == 6;
                }
                ctx.filterBool(keep);
            },
            .rule07 => {
                if (ctx.options.rule7) {
                    for (cands, keep) |*c, *k| {
                        // If the ring system that held the removed ring is
                        // fully aromatic, the parent must have lost only
                        // the bonds that belonged to the removed ring
                        // alone: no aromatic bond may turn non-aromatic.
                        k.* = true;
                        const sys = try ringSystemAtoms(allocator, child, c.removed_ring);
                        defer allocator.free(sys);
                        if (!try systemAromatic(child, sys)) continue;
                        var exclusive: usize = 0;
                        for (info.bond_rings[c.removed_ring]) |bi| {
                            if (info.bond_ring_count[bi] == 1) exclusive += 1;
                        }
                        k.* = countAromaticBonds(&c.mol) + exclusive == countAromaticBonds(child);
                    }
                    ctx.filterBool(keep);
                }
            },
            .rule08 => {
                for (cands, values) |c, *v| v.* = countHetero(child, info.atom_rings[c.removed_ring]);
                ctx.filterBy(.min, values);
            },
            .rule09a => {
                for (cands, values) |c, *v| v.* = countElement(child, info.atom_rings[c.removed_ring], 7);
                ctx.filterBy(.min, values);
            },
            .rule09b => {
                for (cands, values) |c, *v| v.* = countElement(child, info.atom_rings[c.removed_ring], 8);
                ctx.filterBy(.min, values);
            },
            .rule09c => {
                for (cands, values) |c, *v| v.* = countElement(child, info.atom_rings[c.removed_ring], 16);
                ctx.filterBy(.min, values);
            },
            .rule10 => {
                for (cands, values) |c, *v| v.* = @intCast(info.atom_rings[c.removed_ring].len);
                ctx.filterBy(.min, values);
            },
            .rule11 => {
                for (cands, keep) |c, *k| {
                    k.* = true;
                    for (info.bond_rings[c.removed_ring]) |bi| {
                        if (child.bonds.items[bi].order != .aromatic) k.* = false;
                    }
                }
                ctx.filterBool(keep);
            },
            .rule12 => {
                for (cands, keep) |c, *k| k.* = try rule12Holds(allocator, child, info, c.removed_ring);
                ctx.filterBool(keep);
            },
            .rule13 => {
                var best: u32 = ctx.alive.items[0];
                var best_text: ?[]u8 = null;
                defer if (best_text) |t| allocator.free(t);
                for (ctx.alive.items) |ci| {
                    const text = try smiles_writer.write(allocator, &cands[ci].mol, .{});
                    if (best_text == null or std.mem.order(u8, text, best_text.?) == .lt) {
                        if (best_text) |t| allocator.free(t);
                        best_text = text;
                        best = ci;
                    } else {
                        allocator.free(text);
                    }
                }
                ctx.alive.items[0] = best;
                ctx.alive.shrinkRetainingCapacity(1);
            },
            else => unreachable,
        }
        if (ctx.alive.items.len == 1) return .{ .idx = ctx.alive.items[0], .rule = rule };
    }
    unreachable;
}

/// Rule 12's condition: a ring atom (or the atom at the far end) of a linker
/// attached to the removed ring is a hetero atom.
fn rule12Holds(allocator: Allocator, child: *Mol, info: *const @import("rings.zig").RingInfo, rix: u32) !bool {
    var scratch = try child.clone(allocator);
    defer scratch.deinit();
    const remove = try allocator.alloc(bool, child.numAtoms());
    defer allocator.free(remove);
    @memset(remove, false);
    var ends: std.ArrayList(AtomIdx) = .empty;
    defer ends.deinit(allocator);
    for (info.atom_rings[rix]) |a| {
        var has_non_ring = false;
        for (child.bondsOf(a)) |bi| {
            if (!info.isBondInRing(bi)) has_non_ring = true;
        }
        if (!((info.atom_ring_count[a] == 1 or has_non_ring) and child.degree(a) > 2)) continue;
        // Exocyclic double bond to a terminal atom: not an attachment.
        var exo = false;
        for (child.bondsOf(a)) |bi| {
            if (info.bond_ring_count[bi] != 0) continue;
            if (child.bonds.items[bi].order == .double and child.degree(child.neighbor(a, bi)) == 1) exo = true;
        }
        if (exo) continue;
        try collectLinkerAtoms(allocator, &scratch, info, a, remove, false, &ends);
    }
    for (ends.items) |a| {
        if (isHetero(child.atoms.items[a].atomic_num)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Public API

/// The scaffold tree of the molecule as a chain: the Murcko scaffold with
/// stereo removed, then the parent chosen at each step, down to a single
/// ring. Empty for a molecule without rings. `mol` must be sanitized. The
/// caller frees the result with `freeScaffolds`.
pub fn tree(allocator: Allocator, mol: *Mol) Error![]Scaffold {
    return treeWith(allocator, mol, .{});
}

pub fn treeWith(allocator: Allocator, mol: *Mol, options: Options) Error![]Scaffold {
    var chain: std.ArrayList(Scaffold) = .empty;
    errdefer {
        for (chain.items) |*s| s.deinit(allocator);
        chain.deinit(allocator);
    }
    var first = try scaffold.murckoScaffold(allocator, mol);
    // Until the chain owns it; a failure further down frees the chain.
    var first_is_ours = true;
    errdefer if (first_is_ours) first.deinit();
    if (first.numAtoms() == 0) {
        first.deinit();
        first_is_ours = false;
        return chain.toOwnedSlice(allocator);
    }
    try standardize.removeStereo(&first);
    const first_rings: u32 = @intCast((try first.ringInfo()).numRings());
    {
        const text = try smiles_writer.write(allocator, &first, .{});
        errdefer allocator.free(text);
        try chain.append(allocator, .{ .mol = first, .smiles = text, .n_rings = first_rings, .rule = .none });
        first_is_ours = false;
    }

    while (chain.items[chain.items.len - 1].n_rings > 1) {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const child = &chain.items[chain.items.len - 1];
        var cands: std.ArrayList(Candidate) = .empty;
        try fragment(a, &child.mol, &cands);
        if (cands.items.len == 0) break;
        var ctx: Context = .{
            .allocator = a,
            .child = &child.mol,
            .cands = cands.items,
            .alive = .empty,
            .options = options,
        };
        const pick = try prioritize(&ctx);
        var winner = try cands.items[pick.idx].mol.clone(allocator);
        errdefer winner.deinit();
        const text = try smiles_writer.write(allocator, &winner, .{});
        errdefer allocator.free(text);
        const nr: u32 = @intCast((try winner.ringInfo()).numRings());
        try chain.append(allocator, .{ .mol = winner, .smiles = text, .n_rings = nr, .rule = pick.rule });
    }
    return chain.toOwnedSlice(allocator);
}

/// A scaffold tree over many molecules: every scaffold met is a node (keyed
/// by canonical SMILES) with the node it was derived from, the rule that
/// chose it, the number of molecules whose chain passes through it and the
/// number whose own scaffold it is.
pub const ScaffoldTree = struct {
    allocator: Allocator,
    options: Options = .{},
    nodes: std.ArrayList(Node) = .empty,
    index: std.StringHashMapUnmanaged(u32) = .empty,
    /// Molecules that were added and had no ring.
    n_acyclic: u32 = 0,

    pub const Node = struct {
        smiles: []u8,
        n_rings: u32,
        /// The node one ring down (this node's parent); null for a
        /// single-ring scaffold, the root of its branch.
        parent: ?u32,
        /// The rule that picked the parent; `.none` for a root.
        rule: Rule,
        /// Molecules whose chain contains the node.
        n_molecules: u32 = 0,
        /// Molecules whose scaffold the node is.
        n_direct: u32 = 0,
    };

    pub fn init(allocator: Allocator, options: Options) ScaffoldTree {
        return .{ .allocator = allocator, .options = options };
    }

    pub fn deinit(self: *ScaffoldTree) void {
        for (self.nodes.items) |n| self.allocator.free(n.smiles);
        self.nodes.deinit(self.allocator);
        self.index.deinit(self.allocator);
        self.* = undefined;
    }

    /// Adds the chain of `mol`. Returns the node of its scaffold, or null
    /// for a molecule without rings.
    pub fn add(self: *ScaffoldTree, mol: *Mol) Error!?u32 {
        const chain = try treeWith(self.allocator, mol, self.options);
        defer freeScaffolds(self.allocator, chain);
        return self.addChain(chain);
    }

    /// Adds a chain computed by `treeWith` with the tree's options (for
    /// instance on another thread); the tree copies what it keeps.
    pub fn addChain(self: *ScaffoldTree, chain: []const Scaffold) Allocator.Error!?u32 {
        if (chain.len == 0) {
            self.n_acyclic += 1;
            return null;
        }
        // The chain runs from the molecule's scaffold to the root ring; walk
        // it back to front so a parent exists before its child.
        var prev_parent: ?u32 = null;
        var i = chain.len;
        var first: ?u32 = null;
        while (i > 0) {
            i -= 1;
            const s = chain[i];
            const gop = try self.index.getOrPut(self.allocator, s.smiles);
            if (!gop.found_existing) {
                const owned = try self.allocator.dupe(u8, s.smiles);
                errdefer self.allocator.free(owned);
                gop.key_ptr.* = owned;
                gop.value_ptr.* = @intCast(self.nodes.items.len);
                try self.nodes.append(self.allocator, .{
                    .smiles = owned,
                    .n_rings = s.n_rings,
                    .parent = prev_parent,
                    .rule = if (i + 1 < chain.len) chain[i + 1].rule else .none,
                });
            }
            const idx = gop.value_ptr.*;
            self.nodes.items[idx].n_molecules += 1;
            prev_parent = idx;
            first = idx;
        }
        // `first` is now the node of chain[0]; the loop ran root to leaf.
        self.nodes.items[first.?].n_direct += 1;
        return first;
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectChain(smiles: []const u8, expected: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const chain = try tree(testing.allocator, &m);
    defer freeScaffolds(testing.allocator, chain);
    try testing.expectEqual(expected.len, chain.len);
    for (expected, chain) |want_smiles, got| {
        var want = try root.parseSmiles(testing.allocator, want_smiles, .{});
        defer want.deinit();
        const want_text = try root.writeSmiles(testing.allocator, &want, .{});
        defer testing.allocator.free(want_text);
        try testing.expectEqualStrings(want_text, got.smiles);
    }
}

// Expected chains: ScaffoldGraph 1.1.2 (`tree_frags_from_mol`) on RDKit
// 2025.09.1.
test "scaffold tree of the paper's linked rings" {
    try expectChain("Cc1[nH]cnc1Cn1cccc(-c2ccccc2O)c1=O", &.{
        "O=c1c(-c2ccccc2)cccn1Cc1c[nH]cn1",
        "O=c1[nH]cccc1-c1ccccc1",
        "O=c1cccc[nH]1",
    });
}

test "scheme 4, spiro, bridged and fused systems" {
    // The epoxide goes first and its fusion bond becomes a double bond.
    try expectChain("C1CC2OC2CC1c1ccccc1", &.{ "c1ccc(C2CCC3OC3C2)cc1", "C1=CCC(c2ccccc2)CC1", "C1=CCCCC1" });
    try expectChain("c1ccc2c(c1)CCC21CCCC1", &.{ "c1ccc2c(c1)CCC21CCCC1", "C1=CC2(CC1)CCCC2", "C1=CCCC1" });
    try expectChain("O=C(c1ccccc1)C1CC2CCC1C2", &.{ "O=C(c1ccccc1)C1CC2CCC1C2", "C1CC2CCC1C2", "C1CCCC1" });
    try expectChain("C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O", &.{
        "c1ccc2c(c1)CCC1C2CCC2CCCC21", "c1ccc2c(c1)CCC1CCCCC21", "C1=CC2CCCCC2CC1", "C1=CCCCC1",
    });
    try expectChain("c1ccc(cc1)C1=NCC(=O)Nc2ccc(Cl)cc12", &.{ "O=C1CN=C(c2ccccc2)c2ccccc2N1", "O=C1CN=Cc2ccccc2N1", "O=C1CN=CC=CN1" });
}

test "the rule that chose each step is reported" {
    var m = try root.parseSmiles(testing.allocator, "C1CC2OC2CC1c1ccccc1", .{});
    defer m.deinit();
    const chain = try tree(testing.allocator, &m);
    defer freeScaffolds(testing.allocator, chain);
    try testing.expectEqual(@as(usize, 3), chain.len);
    try testing.expectEqual(Rule.none, chain[0].rule);
    try testing.expectEqual(Rule.rule01, chain[1].rule);
    try testing.expectEqual(Rule.rule11, chain[2].rule);
    // Two equal rings: the tie goes to rule 13.
    var b = try root.parseSmiles(testing.allocator, "c1ccccc1-c1ccccc1", .{});
    defer b.deinit();
    const bc = try tree(testing.allocator, &b);
    defer freeScaffolds(testing.allocator, bc);
    try testing.expectEqual(Rule.rule13, bc[1].rule);
}

fn treeOrOutOfMemory(allocator: Allocator, mol: *Mol) !void {
    const chain = tree(allocator, mol) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
    freeScaffolds(allocator, chain);
}

// The first scaffold used to be freed twice, by the chain and on its own,
// when anything after it failed.
test "running out of memory frees every scaffold once" {
    var m = try root.parseSmiles(testing.allocator, "C1CC2OC2CC1c1ccccc1", .{});
    defer m.deinit();
    // Cached in the molecule, by its own allocator.
    _ = try m.ringInfo();
    try testing.checkAllAllocationFailures(testing.allocator, treeOrOutOfMemory, .{&m});
}

test "no ring, no tree" {
    try expectChain("CCO", &.{});
}

test "one ring" {
    try expectChain("Cc1ccccc1", &.{"c1ccccc1"});
}

test "scaffold tree over several molecules shares nodes" {
    var t = ScaffoldTree.init(testing.allocator, .{});
    defer t.deinit();
    for ([_][]const u8{ "c1ccccc1CCc1ccncc1", "c1ccccc1CCc1ccccc1", "CCO", "Cc1ccccc1" }) |s| {
        var m = try root.parseSmiles(testing.allocator, s, .{});
        defer m.deinit();
        _ = try t.add(&m);
    }
    try testing.expectEqual(@as(u32, 1), t.n_acyclic);
    // Two two-ring scaffolds, benzene and pyridine (the ring with more
    // hetero atoms stays).
    try testing.expectEqual(@as(usize, 4), t.nodes.items.len);
    const benzene = t.index.get("c1ccccc1").?;
    try testing.expectEqual(@as(u32, 2), t.nodes.items[benzene].n_molecules);
    try testing.expectEqual(@as(u32, 1), t.nodes.items[benzene].n_direct);
}
