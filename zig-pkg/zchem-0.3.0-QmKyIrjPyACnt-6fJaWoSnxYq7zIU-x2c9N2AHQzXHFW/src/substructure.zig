//! Substructure search: matching a `query.Query` against a molecule.
//!
//! The molecule must be sanitized (valences, rings and aromaticity
//! perceived), because the query primitives are defined on those results.
//! `Target` gathers them once per molecule; it can then be searched with any
//! number of queries.
//!
//! Matching is a backtracking search in the style of VF2: query atoms are
//! mapped one at a time in the order planned when the query was built, each
//! new atom being taken from the neighbours of an atom already mapped and
//! checked against every query bond that leads back into the mapped part. A
//! match is a monomorphism: target atoms may have further neighbours and
//! further bonds among themselves.
//!
//! Recursive environments (`$(...)`) are evaluated on demand, once per
//! target atom, by an anchored search of their own.
//!
//! Stereo is only compared with `Options.use_chirality`: tetrahedral
//! centres with three or four query neighbours and cis/trans double bonds.
//! A query atom carrying a mark then needs a marked target atom even when it
//! has too few neighbours to define a parity. Enhanced stereo groups,
//! non-tetrahedral centres, allene axes and atropisomer marks are not
//! compared.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const stereo = @import("stereo.zig");
const relevant_cycles = @import("relevant_cycles.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;
const Pattern = query_mod.Pattern;
const AtomExpr = query_mod.AtomExpr;
const BondExpr = query_mod.BondExpr;
const AtomProp = query_mod.AtomProp;
const ExprIdx = query_mod.ExprIdx;
const Step = query_mod.Step;

pub const Options = struct {
    /// Report each set of target atoms once, however many ways the query
    /// maps onto it (RDKit's `uniquify`).
    uniquify: bool = true,
    /// Require tetrahedral and cis/trans stereo written in the query to be
    /// present, and the same, in the target.
    use_chirality: bool = false,
    /// Stop after this many matches.
    max_matches: usize = 1000,
    /// A way to abandon a search that takes too long; see `Interrupt`.
    interrupt: ?*Interrupt = null,
    /// A last test of each complete mapping, before it is counted or
    /// deduplicated (RDKit's final match checks, `extraFinalCheck`); see
    /// `Filter`. Generic groups use it (`generic_groups.matches`).
    filter: ?*const Filter = null,
};

/// A test of a complete mapping of the top-level pattern: `accept` gets
/// the target atom of each query atom and returns whether the mapping
/// counts as a match. Recursive environments are not filtered.
pub const Filter = struct {
    context: *anyopaque,
    accept: *const fn (context: *anyopaque, map: []const AtomIdx) Allocator.Error!bool,
};

/// Lets the caller stop a search from outside: a signal handler's flag, a
/// deadline, a cancel button. Substructure search is exponential in the
/// worst case (`C.C.C.C.C.C.C.C` against a few hundred atoms), so anything
/// that runs patterns it did not write should set one.
///
/// `requested` is polled every few thousand steps. Once it returns true the
/// search ends as if there were no further matches and `interrupted` is
/// set: whatever was returned is then incomplete and must not be used.
pub const Interrupt = struct {
    requested: *const fn () bool,
    interrupted: bool = false,
};

/// Per-atom values of the query primitives. Definitions follow RDKit.
const AtomProps = struct {
    atomic_num: u8,
    is_aromatic: bool,
    has_chiral_tag: bool,
    charge: i8,
    isotope: u16,
    degree: u8,
    heavy_degree: u8,
    /// Hydrogens not present as atoms.
    implicit_h: u8,
    /// `implicit_h` plus neighbouring hydrogen atoms.
    total_h: u8,
    valence: u8,
    ring_count: u16,
    min_ring_size: u16,
    ring_bond_count: u8,
    hetero_neighbors: u8,
    aliphatic_hetero_neighbors: u8,
    radical_electrons: u8,
};

/// A molecule prepared for matching. Borrows the molecule, which must stay
/// unchanged while the target is in use.
pub const Target = struct {
    allocator: Allocator,
    mol: *const Mol,
    props: []AtomProps,
    bond_in_ring: []const bool,
    bond_ring_count: []const u16,
    /// Sizes of the rings through atom `i`:
    /// `ring_sizes[ring_offsets[i]..ring_offsets[i + 1]]`.
    ring_offsets: []u32,
    ring_sizes: []u32,
    /// The atomic numbers that occur, for `Query.element_screen`.
    elements: query_mod.ElementMask,
    /// RDKit's hybridization numbering shifted to SMARTS `^n` (-1 when
    /// unspecified); computed on first use.
    hybridization: ?[]i8 = null,
    /// The ring fields above and the ring entries of `props` are filled in.
    rings_ready: bool = false,

    /// Ring counts (`R<n>`, `@{n}`) and ring sizes (`r<n>`, `k<n>`) refer to
    /// zchem's relevant cycles. That is the set RDKit's symmetrized SSSR
    /// approximates, and unlike an SSSR it does not depend on atom order:
    /// every cubane atom is in three rings, not two or three.
    pub fn init(allocator: Allocator, mol: *Mol) Allocator.Error!Target {
        var self = try initWithoutRings(allocator, mol);
        errdefer self.deinit();
        try self.ensureRings();
        return self;
    }

    /// A target whose ring primitives are filled in only when a query that
    /// uses them is run (`Query.uses_rings`). Ring perception is the larger
    /// part of preparing a molecule, and a query such as a molecule used as
    /// a pattern never asks for it.
    pub fn initWithoutRings(allocator: Allocator, mol: *Mol) Allocator.Error!Target {
        const n = mol.numAtoms();
        const props = try allocator.alloc(AtomProps, n);
        errdefer allocator.free(props);
        var elements: query_mod.ElementMask = @splat(0);

        for (mol.atoms.items, props, 0..) |a, *p, i| {
            elements[a.atomic_num / 64] |= @as(u64, 1) << @intCast(a.atomic_num % 64);
            const idx: AtomIdx = @intCast(i);
            const bonds = mol.bondsOf(idx);
            const implicit_h = a.totalHs();
            const explicit_valence: u8 = if (a.explicit_valence > 0) @intCast(a.explicit_valence) else 0;
            const implicit_valence: u8 = if (a.implicit_hs > 0) @intCast(a.implicit_hs) else 0;
            p.* = .{
                .atomic_num = a.atomic_num,
                .is_aromatic = a.is_aromatic,
                .has_chiral_tag = a.chiral_tag != .none,
                .charge = a.formal_charge,
                .isotope = a.isotope,
                .degree = @intCast(@min(bonds.len, 255)),
                .heavy_degree = 0,
                .implicit_h = implicit_h,
                .total_h = implicit_h,
                .valence = explicit_valence + implicit_valence,
                .ring_count = 0,
                .min_ring_size = 0,
                .ring_bond_count = 0,
                .hetero_neighbors = 0,
                .aliphatic_hetero_neighbors = 0,
                .radical_electrons = a.radical_electrons,
            };
            // Counts saturate, as `degree` does: lenient reading accepts
            // atoms with any number of bonds.
            for (bonds) |bi| {
                const nbr = mol.atoms.items[mol.neighbor(idx, bi)];
                if (nbr.atomic_num == 1) p.total_h +|= 1;
                // Deuterium and tritium count as heavy neighbours.
                if (nbr.atomic_num != 1 or nbr.isotope > 1) p.heavy_degree +|= 1;
                if (nbr.atomic_num != 6 and nbr.atomic_num != 1) {
                    p.hetero_neighbors +|= 1;
                    if (!nbr.is_aromatic) p.aliphatic_hetero_neighbors +|= 1;
                }
            }
        }

        return .{
            .allocator = allocator,
            .mol = mol,
            .props = props,
            .bond_in_ring = &.{},
            .bond_ring_count = &.{},
            .ring_offsets = &.{},
            .ring_sizes = &.{},
            .elements = elements,
        };
    }

    /// Fills in what ring perception gives: ring counts and sizes per atom,
    /// ring membership per bond.
    pub fn ensureRings(self: *Target) Allocator.Error!void {
        if (self.rings_ready) return;
        // The target was made from a `*Mol`; the ring cache is the one
        // thing of the molecule it fills in.
        const info = try @constCast(self.mol).ringInfo();
        try self.fillRings(info.atom_ring_count, info.atom_rings, info.bond_ring_count, info.bond_in_ring);
    }

    /// A target whose ring primitives count every relevant cycle
    /// (`relevant_cycles`, RDKit's ring set) instead of `rings.find`'s.
    /// RDKit's descriptors that are SMARTS patterns (`fr_bicyclic`,
    /// `[R2][R2]`) use it.
    pub fn initWithRingSet(allocator: Allocator, mol: *Mol, set: *const relevant_cycles.Set) Allocator.Error!Target {
        var self = try initWithoutRings(allocator, mol);
        errdefer self.deinit();
        const info = try mol.ringInfo();
        try self.fillRings(set.atom_ring_count, set.atom_rings, set.bond_ring_count, info.bond_in_ring);
        return self;
    }

    fn fillRings(
        self: *Target,
        atom_ring_count: []const u16,
        atom_rings: []const []AtomIdx,
        bond_ring_count: []const u16,
        bond_in_ring: []const bool,
    ) Allocator.Error!void {
        const allocator = self.allocator;
        const mol = self.mol;
        const props = self.props;
        const n = mol.numAtoms();
        const ring_offsets = try allocator.alloc(u32, n + 1);
        errdefer allocator.free(ring_offsets);
        var total: u32 = 0;
        for (atom_ring_count, 0..) |c, i| {
            ring_offsets[i] = total;
            total += c;
        }
        ring_offsets[n] = total;
        const ring_sizes = try allocator.alloc(u32, total);
        errdefer allocator.free(ring_sizes);
        const fill = try allocator.alloc(u32, n);
        defer allocator.free(fill);
        @memcpy(fill, ring_offsets[0..n]);

        for (props, 0..) |*p, i| {
            p.ring_count = atom_ring_count[i];
            p.ring_bond_count = 0;
            for (mol.bondsOf(@intCast(i))) |bi| {
                if (bond_in_ring[bi]) p.ring_bond_count +|= 1;
            }
        }
        for (atom_rings) |ring| {
            const size: u32 = @intCast(ring.len);
            for (ring) |atom| {
                ring_sizes[fill[atom]] = size;
                fill[atom] += 1;
                const p = &props[atom];
                if (p.min_ring_size == 0 or size < p.min_ring_size) p.min_ring_size = @intCast(@min(size, std.math.maxInt(u16)));
            }
        }

        self.bond_in_ring = bond_in_ring;
        self.bond_ring_count = bond_ring_count;
        self.ring_offsets = ring_offsets;
        self.ring_sizes = ring_sizes;
        self.rings_ready = true;
    }

    pub fn deinit(self: *Target) void {
        self.allocator.free(self.props);
        self.allocator.free(self.ring_offsets);
        self.allocator.free(self.ring_sizes);
        if (self.hybridization) |h| self.allocator.free(h);
        self.* = undefined;
    }

    fn ensureHybridization(self: *Target) Allocator.Error!void {
        if (self.hybridization != null) return;
        const mol = self.mol;
        const conjugated = try self.allocator.alloc(bool, mol.numBonds());
        defer self.allocator.free(conjugated);
        stereo.findConjugatedBonds(mol, conjugated);
        const out = try self.allocator.alloc(i8, mol.numAtoms());
        for (mol.atoms.items, out, 0..) |a, *h, i| {
            const idx: AtomIdx = @intCast(i);
            const p = self.props[i];
            const total_degree: i32 = @as(i32, p.degree) + p.implicit_h;
            if (a.atomic_num == 0) {
                h.* = -1;
            } else if (a.chiral_tag != .none and total_degree == 4) {
                h.* = 3;
            } else {
                // Orbitals in use: sigma bonds and lone pairs, except for
                // the actinides and beyond, where only the bonds count.
                const norbs = if (a.atomic_num < 89) stereo.stericNumber(mol, idx) else total_degree;
                h.* = switch (norbs) {
                    0, 1 => 0,
                    2 => 1,
                    3 => 2,
                    // A lone pair next to a pi system is delocalized.
                    4 => if (total_degree > 3 or !stereo.hasConjugatedBond(mol, conjugated, idx)) 3 else 2,
                    5 => 4,
                    6 => 5,
                    else => -1,
                };
            }
        }
        self.hybridization = out;
    }

    fn propValue(self: *const Target, atom: AtomIdx, prop: AtomProp) i32 {
        const p = &self.props[atom];
        return switch (prop) {
            .degree => p.degree,
            .heavy_degree => p.heavy_degree,
            .total_degree => @as(i32, p.degree) + p.implicit_h,
            .valence => p.valence,
            .h_count => p.total_h,
            .implicit_h => p.implicit_h,
            .ring_count => p.ring_count,
            .min_ring_size => p.min_ring_size,
            .ring_bond_count => p.ring_bond_count,
            .hetero_neighbors => p.hetero_neighbors,
            .aliphatic_hetero_neighbors => p.aliphatic_hetero_neighbors,
            .charge => p.charge,
            .negative_charge => -@as(i32, p.charge),
            .isotope => p.isotope,
            .radical_electrons => p.radical_electrons,
            .hybridization => self.hybridization.?[atom],
            .unsaturated => @intFromBool(@as(i32, p.degree) + p.implicit_h < p.valence),
        };
    }

    /// Whether the query occurs in the molecule.
    pub fn hasMatch(self: *Target, query: *const Query, options: Options) Allocator.Error!bool {
        var opts = options;
        opts.max_matches = 1;
        // Any mapping will do, so there is nothing to deduplicate.
        opts.uniquify = false;
        return try self.countMatches(query, opts) != 0;
    }

    /// Number of matches, at most `options.max_matches`.
    pub fn countMatches(self: *Target, query: *const Query, options: Options) Allocator.Error!usize {
        var sink: Sink = .{ .options = options };
        try self.run(query, options, &sink);
        return sink.count;
    }

    /// Target atoms of one match, indexed by query atom, or null. The
    /// caller owns the slice.
    pub fn firstMatch(self: *Target, allocator: Allocator, query: *const Query, options: Options) Allocator.Error!?[]AtomIdx {
        var opts = options;
        opts.max_matches = 1;
        opts.uniquify = false;
        var matches = try self.allMatches(allocator, query, opts);
        if (matches.len() == 0) {
            matches.deinit();
            return null;
        }
        return matches.atoms;
    }

    /// All matches, at most `options.max_matches`.
    pub fn allMatches(self: *Target, allocator: Allocator, query: *const Query, options: Options) Allocator.Error!MatchList {
        var out: std.ArrayList(AtomIdx) = .empty;
        errdefer out.deinit(allocator);
        var sink: Sink = .{ .options = options, .out = &out, .out_allocator = allocator };
        try self.run(query, options, &sink);
        return .{ .allocator = allocator, .atoms = try out.toOwnedSlice(allocator), .width = query.numAtoms() };
    }

    fn run(self: *Target, query: *const Query, options: Options, sink: *Sink) Allocator.Error!void {
        const n_query = query.numAtoms();
        if (n_query == 0 or n_query > self.mol.numAtoms() or options.max_matches == 0) return;
        if (!query.element_screen.passes(self.elements)) return;
        if (query.uses_hybridization) try self.ensureHybridization();
        if (query.uses_rings) try self.ensureRings();

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        sink.scratch = scratch;
        sink.sorted = try scratch.alloc(AtomIdx, n_query);
        var matcher: Matcher = .{
            .scratch = scratch,
            .target = self,
            .query = query,
            .use_chirality = options.use_chirality,
            .recursive_results = try scratch.alloc(?[]Tristate, query.recursive.len),
            .recursive_state = try scratch.alloc(?SearchState, query.recursive.len),
            .interrupt = options.interrupt,
        };
        @memset(matcher.recursive_results, null);
        @memset(matcher.recursive_state, null);
        var state = try SearchState.init(scratch, &query.pattern, self.mol.numAtoms());
        _ = try matcher.search(&query.pattern, &state, null, sink);
    }
};

/// Matches as rows of target atom indices, one column per query atom.
pub const MatchList = struct {
    allocator: Allocator,
    atoms: []AtomIdx,
    width: usize,

    pub fn deinit(self: *MatchList) void {
        self.allocator.free(self.atoms);
        self.* = undefined;
    }

    pub fn len(self: *const MatchList) usize {
        return if (self.width == 0) 0 else self.atoms.len / self.width;
    }

    pub fn get(self: *const MatchList, i: usize) []const AtomIdx {
        return self.atoms[i * self.width ..][0..self.width];
    }
};

/// Receives complete mappings of the top-level pattern.
const Sink = struct {
    options: Options,
    count: usize = 0,
    out: ?*std.ArrayList(AtomIdx) = null,
    out_allocator: Allocator = undefined,
    scratch: Allocator = undefined,
    sorted: []AtomIdx = &.{},
    /// Atom sets already reported, keyed by their sorted indices.
    seen: std.StringHashMapUnmanaged(void) = .empty,

    /// Returns true when the search should stop.
    fn accept(self: *Sink, map: []const AtomIdx) Allocator.Error!bool {
        if (self.options.filter) |f| {
            if (!try f.accept(f.context, map)) return false;
        }
        if (self.options.uniquify) {
            @memcpy(self.sorted, map);
            std.mem.sort(AtomIdx, self.sorted, {}, std.sort.asc(AtomIdx));
            const gop = try self.seen.getOrPut(self.scratch, std.mem.sliceAsBytes(self.sorted));
            if (gop.found_existing) return false;
            gop.key_ptr.* = try self.scratch.dupe(u8, std.mem.sliceAsBytes(self.sorted));
        }
        if (self.out) |out| try out.appendSlice(self.out_allocator, map);
        self.count += 1;
        return self.count >= self.options.max_matches;
    }
};

/// Stops an anchored search at its first hit.
const FoundSink = struct {
    found: bool = false,

    fn accept(self: *FoundSink, _: []const AtomIdx) Allocator.Error!bool {
        self.found = true;
        return true;
    }
};

const Tristate = enum(u8) { unknown, no, yes };

/// Working memory of one pattern's search.
const SearchState = struct {
    /// Target atom of each query atom mapped so far.
    map: []AtomIdx,
    /// Target atoms currently in `map`.
    used: []bool,

    fn init(allocator: Allocator, pattern: *const Pattern, n_target: usize) Allocator.Error!SearchState {
        const used = try allocator.alloc(bool, n_target);
        @memset(used, false);
        return .{ .map = try allocator.alloc(AtomIdx, pattern.atoms.len), .used = used };
    }
};

const Matcher = struct {
    scratch: Allocator,
    target: *const Target,
    query: *const Query,
    use_chirality: bool,
    /// Per recursive environment, whether it matches at each target atom.
    recursive_results: []?[]Tristate,
    /// A recursive environment cannot contain itself, so one search state
    /// per environment is enough however deeply they nest.
    recursive_state: []?SearchState,
    interrupt: ?*Interrupt = null,
    steps: u32 = 0,

    /// Whether the caller wants the search to end.
    fn stopped(self: *Matcher) bool {
        const interrupt = self.interrupt orelse return false;
        self.steps +%= 1;
        if (self.steps & 0xfff == 0 and interrupt.requested()) interrupt.interrupted = true;
        return interrupt.interrupted;
    }

    fn atomMatches(self: *Matcher, expr: ExprIdx, atom: AtomIdx) Allocator.Error!bool {
        const p = &self.target.props[atom];
        return switch (self.query.atom_exprs[expr]) {
            .any => true,
            .element => |z| p.atomic_num == z,
            .aliphatic_element => |z| p.atomic_num == z and !p.is_aromatic,
            .aromatic_element => |z| p.atomic_num == z and p.is_aromatic,
            .aromatic => p.is_aromatic,
            .aliphatic => !p.is_aromatic,
            .range => |r| blk: {
                const v = self.target.propValue(atom, r.prop);
                break :blk v >= r.min and v <= r.max;
            },
            .ring_size => |r| blk: {
                const t = self.target;
                for (t.ring_sizes[t.ring_offsets[atom]..t.ring_offsets[atom + 1]]) |size| {
                    if (size >= r.min and size <= r.max) break :blk true;
                }
                break :blk false;
            },
            .dummy_isotope => |iso| p.isotope == 0 or p.isotope == iso,
            .recursive => |r| try self.recursiveMatches(r, atom),
            .not => |e| !(try self.atomMatches(e, atom)),
            .both => |c| (try self.atomMatches(c[0], atom)) and (try self.atomMatches(c[1], atom)),
            .either => |c| (try self.atomMatches(c[0], atom)) or (try self.atomMatches(c[1], atom)),
        };
    }

    /// `aligned`: the query bond's begin atom is mapped to the target
    /// bond's begin atom.
    fn bondMatches(self: *const Matcher, expr: ExprIdx, bond: BondIdx, aligned: bool) bool {
        const order = self.target.mol.bonds.items[bond].order;
        return switch (self.query.bond_exprs[expr]) {
            .any => true,
            .order => |o| order == o and (o != .dative or aligned),
            .single_or_aromatic => order == .single or order == .aromatic,
            .in_ring => self.target.bond_in_ring[bond],
            .ring_count => |r| blk: {
                const c = self.target.bond_ring_count[bond];
                break :blk c >= r.min and c <= r.max;
            },
            .not => |e| !self.bondMatches(e, bond, aligned),
            .both => |c| self.bondMatches(c[0], bond, aligned) and self.bondMatches(c[1], bond, aligned),
            .either => |c| self.bondMatches(c[0], bond, aligned) or self.bondMatches(c[1], bond, aligned),
        };
    }

    fn recursiveMatches(self: *Matcher, index: u32, atom: AtomIdx) Allocator.Error!bool {
        const n_target = self.target.mol.numAtoms();
        if (self.recursive_results[index] == null) {
            const results = try self.scratch.alloc(Tristate, n_target);
            @memset(results, .unknown);
            self.recursive_results[index] = results;
        }
        const results = self.recursive_results[index].?;
        if (results[atom] != .unknown) return results[atom] == .yes;

        const pattern = &self.query.recursive[index];
        if (self.recursive_state[index] == null) {
            self.recursive_state[index] = try SearchState.init(self.scratch, pattern, n_target);
        }
        var sink: FoundSink = .{};
        _ = try self.search(pattern, &self.recursive_state[index].?, atom, &sink);
        results[atom] = if (sink.found) .yes else .no;
        return sink.found;
    }

    /// Enumerates the mappings of `pattern`, optionally with its first
    /// planned atom fixed to `anchor`, until the sink asks to stop.
    fn search(self: *Matcher, pattern: *const Pattern, state: *SearchState, anchor: ?AtomIdx, sink: anytype) Allocator.Error!bool {
        return self.extend(pattern, state, anchor, 0, sink);
    }

    fn extend(self: *Matcher, pattern: *const Pattern, state: *SearchState, anchor: ?AtomIdx, depth: usize, sink: anytype) Allocator.Error!bool {
        if (depth == pattern.plan.len) {
            if (self.use_chirality and !self.stereoMatches(pattern, state.map)) return false;
            return sink.accept(state.map);
        }
        const mol = self.target.mol;
        const step = &pattern.plan[depth];
        if (step.parent) |link| {
            const from = state.map[link.atom];
            const qbond = &pattern.bonds[link.bond];
            for (mol.bondsOf(from)) |tb| {
                const tbond = mol.bonds.items[tb];
                const candidate = tbond.other(from);
                if (state.used[candidate]) continue;
                const aligned = (qbond.begin == link.atom) == (tbond.begin == from);
                if (!self.bondMatches(qbond.expr, tb, aligned)) continue;
                if (self.use_chirality and !stereoBondPossible(qbond, tbond)) continue;
                if (try self.tryAtom(pattern, state, anchor, depth, candidate, sink)) return true;
            }
        } else if (depth == 0 and anchor != null) {
            return self.tryAtom(pattern, state, anchor, depth, anchor.?, sink);
        } else {
            for (0..mol.numAtoms()) |i| {
                const candidate: AtomIdx = @intCast(i);
                if (state.used[candidate]) continue;
                if (try self.tryAtom(pattern, state, anchor, depth, candidate, sink)) return true;
            }
        }
        return false;
    }

    fn tryAtom(self: *Matcher, pattern: *const Pattern, state: *SearchState, anchor: ?AtomIdx, depth: usize, candidate: AtomIdx, sink: anytype) Allocator.Error!bool {
        const mol = self.target.mol;
        const step = &pattern.plan[depth];
        const qatom = &pattern.atoms[step.atom];
        const props = &self.target.props[candidate];
        // True ends the whole search, as a sink that has enough does.
        if (self.stopped()) return true;
        if (props.degree < pattern.degree(step.atom)) return false;
        if (self.use_chirality and qatom.chiral_tag != .none and !props.has_chiral_tag) return false;
        if (!try self.atomMatches(qatom.expr, candidate)) return false;
        for (step.closures) |link| {
            const other = state.map[link.atom];
            const tb = mol.bondBetween(candidate, other) orelse return false;
            const qbond = &pattern.bonds[link.bond];
            const tbond = mol.bonds.items[tb];
            const aligned = (qbond.begin == link.atom) == (tbond.begin == other);
            if (!self.bondMatches(qbond.expr, tb, aligned)) return false;
            if (self.use_chirality and !stereoBondPossible(qbond, tbond)) return false;
        }
        state.map[step.atom] = candidate;
        state.used[candidate] = true;
        defer state.used[candidate] = false;
        return self.extend(pattern, state, anchor, depth + 1, sink);
    }

    /// A query double bond with cis/trans information cannot match a double
    /// bond without any.
    fn stereoBondPossible(qbond: *const query_mod.QueryBond, tbond: mol_mod.Bond) bool {
        return qbond.stereo == .none or tbond.order != .double or tbond.stereo != .none;
    }

    /// Final check of a complete mapping against the query's stereo.
    fn stereoMatches(self: *const Matcher, pattern: *const Pattern, map: []const AtomIdx) bool {
        const mol = self.target.mol;
        if (pattern.has_chiral_atoms) {
            for (pattern.atoms, 0..) |qatom, qi| {
                if (qatom.chiral_tag == .none) continue;
                const q: AtomIdx = @intCast(qi);
                const qbonds = pattern.bondsOf(q);
                // Fewer than three neighbours leave the parity open; the
                // target only has to be a stereocentre (checked earlier).
                if (qbonds.len < 3 or qbonds.len > 4) continue;
                const t = map[q];
                const tbonds = mol.bondsOf(t);
                if (tbonds.len > 4) continue;

                // Position, in the target's neighbour order, of each query
                // neighbour. An unlisted query position takes whatever the
                // query leaves free: the target's fourth neighbour or its
                // implicit position, which sorts last.
                var position: [4]usize = undefined;
                var taken: [5]bool = @splat(false);
                for (qbonds, 0..) |qb, i| {
                    const nbr = map[pattern.bonds[qb].other(q)];
                    const tb = mol.bondBetween(t, nbr).?;
                    position[i] = std.mem.indexOfScalar(BondIdx, tbonds, tb).?;
                    taken[position[i]] = true;
                }
                if (qbonds.len == 3) {
                    position[3] = 0;
                    while (taken[position[3]]) position[3] += 1;
                }
                var inversions: usize = 0;
                for (0..4) |i| {
                    for (i + 1..4) |j| {
                        if (position[i] > position[j]) inversions += 1;
                    }
                }
                const same_order = inversions % 2 == 0;
                const same_tag = qatom.chiral_tag == mol.atoms.items[t].chiral_tag;
                if (same_order != same_tag) return false;
            }
        }
        if (pattern.has_stereo_bonds) {
            for (pattern.bonds) |qbond| {
                if (qbond.stereo == .none) continue;
                const begin = map[qbond.begin];
                const end = map[qbond.end];
                const tbond = mol.bonds.items[mol.bondBetween(begin, end).?];
                if (tbond.order != .double) continue;
                if (tbond.stereo == .none) return false;
                // Both describe the bond through one neighbour per end; a
                // different reference on one end swaps cis and trans.
                const flipped = tbond.begin != begin;
                const ref_begin = tbond.stereo_atoms[if (flipped) 1 else 0];
                const ref_end = tbond.stereo_atoms[if (flipped) 0 else 1];
                var same = qbond.stereo == tbond.stereo;
                if (map[qbond.stereo_atoms[0]] != ref_begin) same = !same;
                if (map[qbond.stereo_atoms[1]] != ref_end) same = !same;
                if (!same) return false;
            }
        }
        return true;
    }
};

/// Tests the atoms of one target against the first atom of a query, one
/// atom at a time. Meant for queries of a single atom, typically one whose
/// environment is spelled out recursively (`[$(CO)]`): classification
/// schemes ask "is this atom the first atom of a match" for many patterns
/// and stop at the first that says yes.
///
/// Results of recursive environments are cached, so asking about every atom
/// costs no more than one substructure search. All memory comes from
/// `scratch` and is never freed individually; pass an arena that goes away
/// with the target.
pub const AtomTest = struct {
    matcher: Matcher,
    expr: ExprIdx,

    pub fn init(scratch: Allocator, target: *Target, query: *const Query) Allocator.Error!AtomTest {
        std.debug.assert(query.numAtoms() > 0);
        if (query.uses_hybridization) try target.ensureHybridization();
        if (query.uses_rings) try target.ensureRings();
        const matcher: Matcher = .{
            .scratch = scratch,
            .target = target,
            .query = query,
            .use_chirality = false,
            .recursive_results = try scratch.alloc(?[]Tristate, query.recursive.len),
            .recursive_state = try scratch.alloc(?SearchState, query.recursive.len),
        };
        @memset(matcher.recursive_results, null);
        @memset(matcher.recursive_state, null);
        return .{ .matcher = matcher, .expr = query.pattern.atoms[0].expr };
    }

    /// Whether `atom` satisfies the expression of the query's first atom.
    /// Bonds of the top-level pattern are not looked at.
    pub fn matches(self: *AtomTest, atom: AtomIdx) Allocator.Error!bool {
        return self.matcher.atomMatches(self.expr, atom);
    }
};

/// Whether `query` occurs in the sanitized molecule `mol`.
pub fn hasMatch(allocator: Allocator, mol: *Mol, query: *const Query, options: Options) Allocator.Error!bool {
    var target = try Target.initWithoutRings(allocator, mol);
    defer target.deinit();
    return target.hasMatch(query, options);
}

/// Target atoms of one match, indexed by query atom, or null when there is
/// none. The caller owns the slice.
pub fn firstMatch(allocator: Allocator, mol: *Mol, query: *const Query, options: Options) Allocator.Error!?[]AtomIdx {
    var target = try Target.initWithoutRings(allocator, mol);
    defer target.deinit();
    return target.firstMatch(allocator, query, options);
}

/// All matches of `query`, at most `options.max_matches`.
pub fn allMatches(allocator: Allocator, mol: *Mol, query: *const Query, options: Options) Allocator.Error!MatchList {
    var target = try Target.initWithoutRings(allocator, mol);
    defer target.deinit();
    return target.allMatches(allocator, query, options);
}

/// Number of matches of `query`, at most `options.max_matches`.
pub fn countMatches(allocator: Allocator, mol: *Mol, query: *const Query, options: Options) Allocator.Error!usize {
    var target = try Target.initWithoutRings(allocator, mol);
    defer target.deinit();
    return target.countMatches(query, options);
}

const testing = std.testing;
const root = @import("root.zig");

const QueryKind = enum { smarts, smiles };

fn countWith(smiles: []const u8, pattern: []const u8, kind: QueryKind, options: Options) !usize {
    var mol = try root.parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    var q = switch (kind) {
        .smarts => try root.parseSmarts(testing.allocator, pattern, .{}),
        .smiles => blk: {
            var qmol = try root.parseSmiles(testing.allocator, pattern, .{});
            defer qmol.deinit();
            break :blk try query_mod.fromMol(testing.allocator, &qmol);
        },
    };
    defer q.deinit();
    const n = try countMatches(testing.allocator, &mol, &q, options);
    try testing.expectEqual(n != 0, try hasMatch(testing.allocator, &mol, &q, options));
    return n;
}

const Case = struct { []const u8, usize };

fn expectCounts(smiles: []const u8, kind: QueryKind, options: Options, cases: []const Case) !void {
    for (cases) |case| {
        const got = try countWith(smiles, case[0], kind, options);
        testing.expectEqual(case[1], got) catch |err| {
            std.debug.print("target {s}, pattern {s}\n", .{ smiles, case[0] });
            return err;
        };
    }
}

test "element screen" {
    const cases = [_]struct { []const u8, u8 }{
        .{ "CS(=O)(=O)N", 4 },     .{ "*~*", 0 },           .{ "[C,N]O", 2 },
        .{ "[!#6]C", 1 },          .{ "[$(S=O)]", 1 },      .{ "[#6;R]", 1 },
        .{ "[$(S=O),$(P=O)]", 1 }, .{ "[C&!$(C=O)]Cl", 2 }, .{ "cccc", 1 },
    };
    for (cases) |case| {
        var q = try root.parseSmarts(testing.allocator, case[0], .{});
        defer q.deinit();
        try testing.expectEqual(case[1], q.element_screen.len);
    }
    // A target without one of the elements is ruled out, others are searched.
    try expectCounts("CC(=O)Nc1ccccc1", .smarts, .{}, &.{
        .{ "CS(=O)(=O)N", 0 }, .{ "[$(S=O),$(P=O)]", 0 }, .{ "[C,S]=O", 1 },
        .{ "[!#6]C", 1 },      .{ "[#1]", 0 },            .{ "[C&!$(C=O)]N", 0 },
    });
    try expectCounts("CS(=O)(=O)N", .smarts, .{}, &.{ .{ "CS(=O)(=O)N", 1 }, .{ "[$(S=O),$(P=O)]", 1 } });
    // A molecule used as a pattern: its dummy atoms match dummy atoms only.
    try expectCounts("CC(=O)Nc1ccccc1", .smiles, .{}, &.{ .{ "CC(=O)N", 1 }, .{ "*C(=O)N", 0 }, .{ "CS", 0 } });
    try expectCounts("*C(=O)Nc1ccccc1", .smiles, .{}, &.{.{ "*C(=O)N", 1 }});
}

test "elements, aromaticity and bond orders" {
    try expectCounts("c1ccc2ccccc2c1", .smarts, .{}, &.{
        .{ "c", 10 },       .{ "C", 0 },   .{ "[#6]", 10 }, .{ "a", 10 },  .{ "A", 0 },
        .{ "c:c", 11 },     .{ "cc", 11 }, .{ "c-c", 0 },   .{ "c=c", 0 }, .{ "[#6]~[#6]", 11 },
        .{ "c1ccccc1", 2 }, .{ "*", 10 },  .{ "[!#6]", 0 },
    });
    try expectCounts("CC(=O)Oc1ccccc1C(=O)O", .smarts, .{}, &.{
        .{ "C(=O)O", 2 },      .{ "C(=O)[OH]", 1 },     .{ "[CX3](=O)[OX2H1]", 1 },
        .{ "c-C", 1 },         .{ "cC", 1 },            .{ "c:C", 0 },
        .{ "C=O", 2 },         .{ "C#N", 0 },           .{ "[O;H1,-]", 1 },
        .{ "[#6]-,=[#8]", 5 }, .{ "[C,c;!$(C=O)]", 7 }, .{ "C.C", 3 },
    });
}

test "hydrogen, degree and valence primitives" {
    // Deuterium stays an atom; the ordinary hydrogens become counts.
    try expectCounts("[H]C([H])([H])O[2H]", .smarts, .{}, &.{
        .{ "[H]", 1 },    .{ "[#1]", 1 },  .{ "[H]C", 0 },  .{ "[CH3]", 1 }, .{ "[CH2]", 0 },
        .{ "[C;h3]", 1 }, .{ "[CD1]", 1 }, .{ "[CD4]", 0 }, .{ "[CX4]", 1 }, .{ "[OD2]", 1 },
        .{ "[OH1]", 1 },  .{ "[OH0]", 0 }, .{ "[Oh1]", 0 }, .{ "[Oh0]", 1 }, .{ "[2H]", 1 },
        .{ "[OX2]", 1 },  .{ "[Od1]", 0 }, .{ "[Od2]", 1 }, .{ "[Cv4]", 1 }, .{ "[Ov2]", 1 },
        .{ "[z1]", 2 },   .{ "[Z1]", 2 },  .{ "[h]", 1 },   .{ "[!h]", 2 },
    });
    try expectCounts("C[N+](C)(C)CC(=O)[O-]", .smarts, .{}, &.{
        .{ "[+]", 1 },     .{ "[-]", 1 },     .{ "[+0]", 6 },  .{ "[+{1-}]", 1 }, .{ "[-{1-}]", 1 },
        .{ "[N+;X4]", 1 }, .{ "[O-,S-]", 1 }, .{ "[!+0]", 2 }, .{ "[NX4+]", 1 },  .{ "[^3]", 5 },
        .{ "[^2]", 3 },
    });
}

test "ring primitives" {
    try expectCounts("c1ccc2ccccc2c1", .smarts, .{}, &.{
        .{ "[R]", 10 }, .{ "[R1]", 8 }, .{ "[R2]", 2 },   .{ "[r6]", 10 },   .{ "[x2]", 8 },
        .{ "[x3]", 2 }, .{ "[R0]", 0 }, .{ "[r]", 10 },   .{ "[k6]", 10 },   .{ "[k5]", 0 },
        .{ "*@*", 11 }, .{ "*!@*", 0 }, .{ "*@{2}*", 1 }, .{ "*@{1}*", 10 }, .{ "[c;a;r6;R1;x2;D2;X3;v4;H1;h1;+0]", 8 },
    });
    // Every cubane atom is in three of the six faces.
    try expectCounts("C12C3C4C1C5C2C3C45", .smarts, .{}, &.{
        .{ "[R3]", 8 }, .{ "[R2]", 0 },    .{ "[r4]", 8 }, .{ "[x3]", 8 }, .{ "[R{2-3}]", 8 },
        .{ "*@*", 12 }, .{ "*@{2}*", 12 },
    });
    try expectCounts("C1CC1CC2CCCC2", .smarts, .{}, &.{
        .{ "[r3]", 3 },     .{ "[r5]", 5 },   .{ "[r{3-4}]", 3 }, .{ "[R0]", 1 },    .{ "[!R]", 1 },
        .{ "[R]!@[R]", 0 }, .{ "[R]!@*", 2 }, .{ "[k{4-}]", 5 },  .{ "[k{-4}]", 3 },
    });
}

test "recursive environments" {
    try expectCounts("CC(=O)NCC(=O)O", .smarts, .{}, &.{
        .{ "[$(C=O)]", 2 },          .{ "[$(C(=O)N)]", 1 },               .{ "[C;!$(C=O)]", 2 },
        .{ "[$(C=O),$(CN)]", 3 },    .{ "[$(C=O);$(CN)]", 1 },            .{ "[$([$(C=O)]N)]", 1 },
        .{ "[$(CC(=O)[$(N)])]", 1 }, .{ "[N;$(NC=O);!$(N(C=O)C=O)]", 1 }, .{ "[$(C.O)]", 4 },
        .{ "[!$(*=O)&!$(*-O)]", 6 }, .{ "[$(O=C)][$(C)]", 0 },            .{ "[$(O=C)]=[$(CN)]", 1 },
    });
}

test "ring perception is skipped unless the query asks about rings" {
    const a = testing.allocator;
    var mol = try root.parseSmiles(a, "OC1CCCCC1c1ccccc1", .{});
    defer mol.deinit();

    var plain = try root.parseSmarts(a, "c[CH]C[OH]", .{});
    defer plain.deinit();
    var pattern = try root.parseSmiles(a, "OC1CCCCC1", .{});
    defer pattern.deinit();
    var from_mol = try root.queryFromMol(a, &pattern);
    defer from_mol.deinit();
    try testing.expect(!plain.uses_rings and !from_mol.uses_rings);
    // As for a molecule read from its stored form, which has no ring cache.
    mol.invalidateRings();
    try testing.expect(try hasMatch(a, &mol, &plain, .{}));
    try testing.expect(try hasMatch(a, &mol, &from_mol, .{}));
    try testing.expect(mol.ring_cache == null);

    // Every ring primitive, also inside an environment and under a negation.
    for ([_][]const u8{ "[R]", "[r6]", "[x2]", "C@C", "[$([!R0])]", "[k6]", "C@{1-}C", "[!$(*@*)]O" }) |text| {
        var query = try root.parseSmarts(a, text, .{});
        defer query.deinit();
        try testing.expect(query.uses_rings);
        var eager = try Target.init(a, &mol);
        defer eager.deinit();
        var lazy = try Target.initWithoutRings(a, &mol);
        defer lazy.deinit();
        try testing.expectEqual(try eager.countMatches(&query, .{}), try lazy.countMatches(&query, .{}));
        try testing.expect(lazy.rings_ready);
    }
}

test "a search can be interrupted" {
    const Flag = struct {
        var polls: u32 = 0;
        fn afterThree() bool {
            polls += 1;
            return polls > 3;
        }
        fn never() bool {
            return false;
        }
    };
    var mol = try root.parseSmiles(testing.allocator, repeat("C.", 60) ++ "C", .{});
    defer mol.deinit();
    var query = try root.parseSmarts(testing.allocator, "C.C.C.C.C.C", .{});
    defer query.deinit();

    // 61 choose 6 atom sets: without the interrupt this would not end soon.
    var interrupt: Interrupt = .{ .requested = Flag.afterThree };
    _ = try countMatches(testing.allocator, &mol, &query, .{ .max_matches = std.math.maxInt(usize), .interrupt = &interrupt });
    try testing.expect(interrupt.interrupted);

    var quiet: Interrupt = .{ .requested = Flag.never };
    try testing.expectEqual(@as(usize, 1000), try countMatches(testing.allocator, &mol, &query, .{ .interrupt = &quiet }));
    try testing.expect(!quiet.interrupted);
}

test "uniquify and max_matches" {
    try testing.expectEqual(@as(usize, 1), try countWith("c1ccccc1", "c1ccccc1", .smarts, .{}));
    try testing.expectEqual(@as(usize, 12), try countWith("c1ccccc1", "c1ccccc1", .smarts, .{ .uniquify = false }));
    try testing.expectEqual(@as(usize, 5), try countWith("c1ccccc1", "c1ccccc1", .smarts, .{ .uniquify = false, .max_matches = 5 }));
    try testing.expectEqual(@as(usize, 15), try countWith("c1ccccc1", "c.c", .smarts, .{}));
    try testing.expectEqual(@as(usize, 30), try countWith("c1ccccc1", "c.c", .smarts, .{ .uniquify = false }));
    try testing.expectEqual(@as(usize, 4), try countWith("c1ccccc1", "c.c", .smarts, .{ .max_matches = 4 }));
    try testing.expectEqual(@as(usize, 0), try countWith("CC", "CCC", .smarts, .{}));
}

test "match lists map query atoms to target atoms" {
    var mol = try root.parseSmiles(testing.allocator, "CC(=O)O", .{});
    defer mol.deinit();
    var q = try root.parseSmarts(testing.allocator, "O=C[OH]", .{});
    defer q.deinit();
    var matches = try allMatches(testing.allocator, &mol, &q, .{});
    defer matches.deinit();
    try testing.expectEqual(@as(usize, 1), matches.len());
    try testing.expectEqualSlices(AtomIdx, &.{ 2, 1, 3 }, matches.get(0));

    const first = (try firstMatch(testing.allocator, &mol, &q, .{})).?;
    defer testing.allocator.free(first);
    try testing.expectEqualSlices(AtomIdx, &.{ 2, 1, 3 }, first);

    var none = try root.parseSmarts(testing.allocator, "N", .{});
    defer none.deinit();
    try testing.expectEqual(@as(?[]AtomIdx, null), try firstMatch(testing.allocator, &mol, &none, .{}));
}

test "dative bonds match with their direction" {
    try expectCounts("[NH3]->[Cu]", .smarts, .{}, &.{
        .{ "N->[Cu]", 1 }, .{ "[Cu]<-N", 1 }, .{ "N<-[Cu]", 0 }, .{ "[Cu]->N", 0 },
        .{ "N-[Cu]", 0 },  .{ "N~[Cu]", 1 },  .{ "N[Cu]", 0 },   .{ "N!-[Cu]", 1 },
    });
    try expectCounts("[NH3]->[Cu]", .smiles, .{}, &.{
        .{ "N->[Cu]", 1 }, .{ "[Cu]<-N", 1 }, .{ "N<-[Cu]", 0 }, .{ "N[Cu]", 0 },
    });
}

test "tetrahedral chirality" {
    const chiral: Options = .{ .use_chirality = true };
    try expectCounts("F[C@H](Cl)Br", .smarts, chiral, &.{
        .{ "F[C@H](Cl)Br", 1 },    .{ "F[C@@H](Cl)Br", 0 },     .{ "[C@H](F)(Cl)Br", 0 },
        .{ "[C@@H](F)(Cl)Br", 1 }, .{ "[C@](F)(Cl)Br", 1 },     .{ "F[C@](Cl)Br", 1 },
        .{ "F[C@;H1](Cl)Br", 1 },  .{ "[C@;H1](F)(Cl)Br", 1 },  .{ "[C@&H1](F)(Cl)Br", 0 },
        .{ "[H1C@](F)(Cl)Br", 0 }, .{ "[C@H1,N](F)(Cl)Br", 1 }, .{ "F[C@]", 1 },
        .{ "[C@]", 1 },            .{ "[C@@]", 1 },             .{ "F[C@](Cl)(Br)*", 0 },
        .{ "FC(Cl)Br", 1 },
    });
    // The same reading inside a recursive environment, where RDKit takes
    // the mark relative to the written neighbours without the hydrogen.
    try expectCounts("F[C@H](Cl)Br", .smarts, chiral, &.{
        .{ "[$([C@H](F)(Cl)Br)]", 0 }, .{ "[$([C@@H](F)(Cl)Br)]", 1 }, .{ "[$(F[C@H](Cl)Br)]", 1 },
    });
    try expectCounts("F[C@](C)(Cl)Br", .smarts, chiral, &.{
        .{ "[C@](F)(Cl)Br", 1 },  .{ "F[C@](Cl)Br", 1 },    .{ "F[C@@](Cl)Br", 0 },
        .{ "F[C@](Cl)(Br)*", 1 }, .{ "F[C@](*)(Cl)Br", 1 }, .{ "F[C@@](*)(Cl)Br", 0 },
        .{ "F[C@H](Cl)Br", 0 },
    });
    try expectCounts("FC(Cl)Br", .smarts, chiral, &.{ .{ "F[C@H](Cl)Br", 0 }, .{ "[C@]", 0 }, .{ "FC(Cl)Br", 1 } });
    // Without the option the marks are ignored.
    try expectCounts("FC(Cl)Br", .smarts, .{}, &.{ .{ "F[C@H](Cl)Br", 1 }, .{ "F[C@@H](Cl)Br", 1 } });
    try expectCounts("C[C@H]1CCCO1", .smarts, chiral, &.{
        .{ "C[C@H]1CCCO1", 1 }, .{ "C[C@@H]1CCCO1", 0 }, .{ "[C@H]1(C)CCCO1", 1 }, .{ "[C@]1CCCO1", 1 },
    });

    // Leaving the hydrogen out of a pattern does not change its meaning,
    // ring-closure digit or not. RDKit reads these four the other way round.
    try expectCounts("C[C@H]1CCCO1", .smarts, chiral, &.{
        .{ "C[C@]1CCCO1", 1 }, .{ "C[C@@]1CCCO1", 0 }, .{ "[C@@]1(C)CCCO1", 1 }, .{ "[C@]1(C)CCCO1", 0 },
    });

    try expectCounts("F[C@H](Cl)Br", .smiles, chiral, &.{
        .{ "F[C@H](Cl)Br", 1 }, .{ "F[C@@H](Cl)Br", 0 }, .{ "[C@H](F)(Cl)Br", 0 }, .{ "FC(Cl)Br", 1 },
    });
    try expectCounts("F[C@](C)(Cl)Br", .smiles, chiral, &.{
        .{ "F[C@H](Cl)Br", 1 }, .{ "F[C@@H](Cl)Br", 0 }, .{ "FC(Cl)Br", 1 },
    });
}

test "cis/trans double bonds" {
    const chiral: Options = .{ .use_chirality = true };
    try expectCounts("C/C=C/C", .smarts, chiral, &.{
        .{ "C/C=C/C", 1 },   .{ "C/C=C\\C", 0 },      .{ "C\\C=C\\C", 1 }, .{ "CC=C/C", 1 },
        .{ "C/C=C", 2 },     .{ "C/[#6]=[#6]/C", 1 }, .{ "C/C=,#C/C", 1 }, .{ "C/C!#C/C", 1 },
        .{ "C(/C)=C/C", 0 }, .{ "C/C=C(/C)", 1 },     .{ "*/C=C/*", 1 },   .{ "C/,\\C=C/C", 1 },
    });
    try expectCounts("C/C=C\\C", .smarts, chiral, &.{
        .{ "C/C=C/C", 0 }, .{ "C/C=C\\C", 1 }, .{ "C(/C)=C/C", 1 }, .{ "CC=C/C", 1 }, .{ "C/C!#C/C", 1 },
    });
    try expectCounts("CC=CC", .smarts, chiral, &.{ .{ "C/C=C/C", 0 }, .{ "C/C=C\\C", 0 }, .{ "CC=CC", 1 }, .{ "CC=C/C", 1 } });
    try expectCounts("CC=CC", .smarts, .{}, &.{.{ "C/C=C/C", 1 }});
    try expectCounts("F/C(Cl)=C/C", .smarts, chiral, &.{ .{ "*/C=C/*", 1 }, .{ "*/C(*)=C/*", 1 }, .{ "Cl/C=C/C", 0 }, .{ "Cl/C=C\\C", 1 } });
    try expectCounts("C/C=C/c1ccccc1", .smarts, chiral, &.{ .{ "C/C=C/c", 1 }, .{ "C/C=C\\c", 0 } });

    try expectCounts("C/C=C/C", .smiles, chiral, &.{ .{ "C/C=C/C", 1 }, .{ "C/C=C\\C", 0 }, .{ "CC=CC", 1 } });
    try expectCounts("CC=CC", .smiles, chiral, &.{ .{ "C/C=C/C", 0 }, .{ "CC=CC", 1 } });
}

test "a molecule as query compares element, charge and bond order only" {
    try expectCounts("c1ccccc1O", .smiles, .{}, &.{
        .{ "C1=CC=CC=C1", 1 }, .{ "C", 6 }, .{ "CO", 1 },       .{ "[Na]", 0 }, .{ "*O", 0 },
        .{ "[O-]", 0 },        .{ "O", 1 }, .{ "c1ccccc1", 1 }, .{ "CCO", 0 },
    });
    try expectCounts("CC(=O)[O-].[13CH4].[CH3]", .smiles, .{}, &.{
        .{ "C[O-]", 1 }, .{ "O", 2 },     .{ "[13CH4]", 1 }, .{ "C", 4 }, .{ "[CH3]", 1 }, .{ "CC=O", 1 }, .{ "CCO", 1 },
        // A bare bracket atom is a radical and only matches one.
        .{ "[O-]", 0 },  .{ "[13C]", 0 },
    });
    try expectCounts("*c1ccccc1.[2*]C", .smiles, .{}, &.{ .{ "*", 2 }, .{ "[2*]", 2 }, .{ "[3*]", 1 }, .{ "*C", 2 } });
}

test "an atom with more than 255 neighbours" {
    // Lenient reading keeps the over-valent atom; its counts saturate.
    const text = "[*]" ++ repeat("(C)", 300) ++ "C";
    var mol = try root.parseSmiles(testing.allocator, text, .{ .lenient = true });
    defer mol.deinit();
    var q = try root.parseSmarts(testing.allocator, "[d{255-};x0;z0]", .{});
    defer q.deinit();
    try testing.expectEqual(@as(usize, 1), try countMatches(testing.allocator, &mol, &q, .{}));
}

test "AtomTest classifies atoms by recursive environments" {
    var mol = try root.parseSmiles(testing.allocator, "CC(=O)OCc1ccccc1", .{});
    defer mol.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var target = try Target.init(arena.allocator(), &mol);

    const cases = [_]struct { pattern: []const u8, atoms: []const AtomIdx }{
        .{ .pattern = "[$(C=O)]", .atoms = &.{1} },
        .{ .pattern = "[$([CH2]c)]", .atoms = &.{4} },
        .{ .pattern = "[$(O(C)C)]", .atoms = &.{3} },
        // The environment is anchored at its first atom: the carbon next to
        // an aromatic atom, not that atom's aromatic neighbours.
        .{ .pattern = "[$(*a);!c]", .atoms = &.{4} },
        .{ .pattern = "[$(c(:a):a);$(cC)]", .atoms = &.{5} },
    };
    for (cases) |c| {
        errdefer std.debug.print("pattern: {s}\n", .{c.pattern});
        var q = try root.parseSmarts(testing.allocator, c.pattern, .{});
        defer q.deinit();
        var atom_test = try AtomTest.init(arena.allocator(), &target, &q);
        var found: std.ArrayList(AtomIdx) = .empty;
        defer found.deinit(testing.allocator);
        for (0..mol.numAtoms()) |i| {
            if (try atom_test.matches(@intCast(i))) try found.append(testing.allocator, @intCast(i));
        }
        try testing.expectEqualSlices(AtomIdx, c.atoms, found.items);
    }
}

/// `text` written `n` times (the `**` operator before Zig 0.17).
fn repeat(comptime text: []const u8, comptime n: usize) *const [text.len * n]u8 {
    const repeated = comptime blk: {
        var out: [text.len * n]u8 = undefined;
        for (0..n) |i| @memcpy(out[i * text.len ..][0..text.len], text);
        break :blk out;
    };
    return &repeated;
}
