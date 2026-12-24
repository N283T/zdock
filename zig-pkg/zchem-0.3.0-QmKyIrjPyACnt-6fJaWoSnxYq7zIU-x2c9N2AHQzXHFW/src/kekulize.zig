//! Kekulization: replacing aromatic bonds by alternating single and double
//! bonds.
//!
//! Which atoms need a double bond follows RDKit's rules (`markDbondCands` in
//! `Kekulize.cpp`), so both toolkits accept and reject the same aromatic
//! SMILES (dummy atoms aside). The assignment itself is solved exactly as a
//! matching problem with Edmonds' blossom algorithm instead of RDKit's
//! backtracking search: an aromatic system is kekulizable iff the graph of
//! candidate atoms joined by aromatic bonds has a matching that covers every
//! candidate.
//!
//! Dummy atoms (`*`) may take a double bond on an aromatic bond, but need
//! not. A matching that covers every atom that needs one is found in two
//! steps: first among those atoms alone, then with the dummies for the atoms
//! still left over, so that a dummy only gets a double bond when the atoms
//! cannot be paired up among themselves. Which Kekule structure comes out is
//! still a matter of atom order where there are several, so aromaticity
//! perception must not look at which dummy has a double bond (see
//! `forcedDummies` in `aromaticity.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const rings_mod = @import("rings.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const KekulizeError = error{
    /// No alternating single/double assignment satisfies every aromatic atom.
    CannotKekulize,
    /// An atom or bond outside any ring is marked aromatic.
    AromaticOutsideRing,
} || Allocator.Error;

const Candidacy = enum { no, required, optional };

/// Decides whether an aromatic atom must receive a double bond.
fn candidacy(mol: *const Mol, idx: AtomIdx) Candidacy {
    const atom = mol.atoms.items[idx];

    // Bond order sum with aromatic bonds counted as single, and the number of
    // zero-order bonds, which do not use up a coordination site.
    var sbo: i32 = 0;
    var n_ignored: i32 = 0;
    for (mol.bondsOf(idx)) |bi| {
        const b = mol.bonds.items[bi];
        if (b.order == .aromatic) {
            sbo += 1;
        } else {
            const contrib: i32 = b.valenceTwiceFor(idx) / 2;
            sbo += contrib;
            if (contrib == 0) n_ignored += 1;
        }
    }

    // A dummy can take a double bond on any of its aromatic bonds. (RDKit
    // also looks at single bonds to aromatic neighbours and decides by the
    // rings the dummy is in; here the reader has made those bonds aromatic.)
    // Not on top of a multiple bond it already has, though: with two of them
    // it could not be aromatic, and whether it got the second one would
    // depend on the atom order.
    if (atom.atomic_num == 0) {
        for (mol.bondsOf(idx)) |bi| {
            switch (mol.bonds.items[bi].order) {
                .double, .triple, .quadruple => return .no,
                else => {},
            }
        }
        return .optional;
    }

    const total_hs: i32 = atom.totalHs();
    sbo += total_hs;

    var chg: i32 = atom.formal_charge;
    // Early elements and carbocations lose a valence with positive charge.
    if (element.isEarly(atom.atomic_num)) chg = -chg;
    if (atom.atomic_num == 6 and chg > 0) chg = -chg;

    var dv: i32 = @as(i32, element.defaultValence(atom.atomic_num)) + chg;
    const implicit: i32 = if (atom.implicit_hs > 0) atom.implicit_hs else 0;
    const tbo: i32 = @as(i32, atom.explicit_valence) + implicit;
    const radicals: i32 = atom.radical_electrons;
    const total_degree: i32 = @as(i32, @intCast(mol.degree(idx))) + implicit - n_ignored;

    // Move up to a higher valence state if the bonding demands it.
    const valences = element.valences(atom.atomic_num);
    var vi: usize = 1;
    while (tbo > dv and vi < valences.len and valences[vi] > 0) : (vi += 1) {
        dv = @as(i32, valences[vi]) + chg;
    }

    // Aromatic N-oxides written with a pentavalent nitrogen: O=n1ccccc1.
    if (tbo == 5 and sbo == 4 and dv == 3 and total_degree == 3 and radicals == 0 and chg == 0 and total_hs == 0) {
        switch (atom.atomic_num) {
            7, 15, 33 => dv = 5,
            else => {},
        }
    }

    if (total_degree + radicals >= dv) return .no;
    if (dv == sbo + 1 + radicals) return .required;
    // A bracket atom one hydrogen short can still take the double bond and
    // ends up as a radical.
    if (radicals == 0 and atom.no_implicit and dv == sbo + 2) return .required;
    return .no;
}

/// Maximum matching in a general graph (Edmonds' blossom algorithm, O(V^3)).
/// The graph is given as CSR adjacency lists; `match` may be filled in before
/// the first search.
pub const Matcher = struct {
    allocator: Allocator,
    n: usize,
    adj_start: []const u32,
    adj: []const u32,
    match: []u32,
    parent: []u32,
    base: []u32,
    queue: []u32,
    used: []bool,
    blossom: []bool,
    lca_mark: []bool,
    /// Vertices whose `used`, `parent` or `base` entry the current search
    /// has changed, flagged in `is_touched`. A search only looks at part of
    /// the graph, and only that part is reset before the next one.
    touched: std.ArrayList(u32),
    is_touched: []bool,
    /// Scratch list of vertices: blossom flags set, vertices joining a
    /// blossom.
    marked: std.ArrayList(u32),
    /// Vertices from here on are optional (dummy atoms).
    first_optional: u32 = std.math.maxInt(u32),
    /// When set, the search stays among the required vertices.
    required_only: bool = false,
    /// When set, a search may also end at a matched optional vertex and
    /// take its partner away: an optional vertex need not stay matched.
    /// The root of a search must not be optional then.
    release_optional: bool = false,
    /// A vertex the search must not touch.
    banned: u32 = none,

    pub const none = std.math.maxInt(u32);

    pub fn init(allocator: Allocator, n: usize, adj_start: []const u32, adj: []const u32) Allocator.Error!Matcher {
        var self: Matcher = .{
            .allocator = allocator,
            .n = n,
            .adj_start = adj_start,
            .adj = adj,
            .match = &.{},
            .parent = &.{},
            .base = &.{},
            .queue = &.{},
            .used = &.{},
            .blossom = &.{},
            .lca_mark = &.{},
            .touched = .empty,
            .is_touched = &.{},
            .marked = .empty,
        };
        errdefer self.deinit();
        self.match = try allocator.alloc(u32, n);
        @memset(self.match, none);
        self.parent = try allocator.alloc(u32, n);
        self.base = try allocator.alloc(u32, n);
        self.queue = try allocator.alloc(u32, n);
        self.used = try allocator.alloc(bool, n);
        self.blossom = try allocator.alloc(bool, n);
        self.lca_mark = try allocator.alloc(bool, n);
        self.is_touched = try allocator.alloc(bool, n);
        self.touched = try .initCapacity(allocator, n);
        self.marked = try .initCapacity(allocator, 2 * n);
        @memset(self.parent, none);
        for (self.base, 0..) |*b, i| b.* = @intCast(i);
        @memset(self.used, false);
        @memset(self.blossom, false);
        @memset(self.lca_mark, false);
        @memset(self.is_touched, false);
        return self;
    }

    pub fn deinit(self: *Matcher) void {
        self.allocator.free(self.match);
        self.allocator.free(self.parent);
        self.allocator.free(self.base);
        self.allocator.free(self.queue);
        self.allocator.free(self.used);
        self.allocator.free(self.blossom);
        self.allocator.free(self.lca_mark);
        self.allocator.free(self.is_touched);
        self.touched.deinit(self.allocator);
        self.marked.deinit(self.allocator);
    }

    fn touch(self: *Matcher, v: u32) void {
        if (self.is_touched[v]) return;
        self.is_touched[v] = true;
        self.touched.appendAssumeCapacity(v);
    }

    fn lca(self: *Matcher, a_in: u32, b_in: u32) u32 {
        var a = a_in;
        while (true) {
            a = self.base[a];
            self.lca_mark[a] = true;
            if (self.match[a] == none) break;
            a = self.parent[self.match[a]];
        }
        var b = b_in;
        const found = while (true) {
            b = self.base[b];
            if (self.lca_mark[b]) break b;
            b = self.parent[self.match[b]];
        };
        a = a_in;
        while (true) {
            a = self.base[a];
            self.lca_mark[a] = false;
            if (self.match[a] == none) break;
            a = self.parent[self.match[a]];
        }
        return found;
    }

    fn markBlossom(self: *Matcher, v: u32) void {
        if (self.blossom[v]) return;
        self.blossom[v] = true;
        self.marked.appendAssumeCapacity(v);
    }

    fn markPath(self: *Matcher, v_in: u32, b: u32, child_in: u32) void {
        var v = v_in;
        var child = child_in;
        while (self.base[v] != b) {
            self.markBlossom(self.base[v]);
            self.markBlossom(self.base[self.match[v]]);
            self.touch(v);
            self.parent[v] = child;
            child = self.match[v];
            v = self.parent[self.match[v]];
        }
    }

    /// Breadth-first search for an augmenting path from `root`; returns its
    /// far end, the vertex `augment` starts re-pairing from.
    fn findPath(self: *Matcher, root: u32) ?u32 {
        for (self.touched.items) |v| {
            self.used[v] = false;
            self.parent[v] = none;
            self.base[v] = v;
            self.is_touched[v] = false;
        }
        self.touched.clearRetainingCapacity();
        self.touch(root);
        self.used[root] = true;
        var head: usize = 0;
        var tail: usize = 0;
        self.queue[tail] = root;
        tail += 1;
        while (head < tail) : (head += 1) {
            const v = self.queue[head];
            if (self.release_optional and v >= self.first_optional and v != root) {
                // An alternating path of even length ends here: its last
                // bond can go to the atom before, and so on back to the
                // root. The rest of the path is laid out like one to a free
                // vertex hanging off this one.
                const mate = self.match[v];
                self.match[v] = none;
                return mate;
            }
            for (self.adj[self.adj_start[v]..self.adj_start[v + 1]]) |to| {
                if (to == self.banned or (self.required_only and to >= self.first_optional)) continue;
                if (self.base[v] == self.base[to] or self.match[v] == to) continue;
                if (to == root or (self.match[to] != none and self.parent[self.match[to]] != none)) {
                    // Odd cycle: contract the blossom.
                    const cur_base = self.lca(v, to);
                    self.markPath(v, cur_base, to);
                    self.markPath(to, cur_base, v);
                    const n_flags = self.marked.items.len;
                    // Everything in the blossom has been touched. Its
                    // vertices join the queue in index order.
                    for (self.touched.items) |i| {
                        if (!self.blossom[self.base[i]]) continue;
                        self.base[i] = cur_base;
                        if (!self.used[i]) self.marked.appendAssumeCapacity(i);
                    }
                    for (self.marked.items[0..n_flags]) |i| self.blossom[i] = false;
                    const joining = self.marked.items[n_flags..];
                    std.mem.sort(u32, joining, {}, std.sort.asc(u32));
                    for (joining) |i| {
                        self.used[i] = true;
                        self.queue[tail] = i;
                        tail += 1;
                    }
                    self.marked.clearRetainingCapacity();
                } else if (self.parent[to] == none) {
                    self.touch(to);
                    self.parent[to] = v;
                    if (self.match[to] == none) return to;
                    const m = self.match[to];
                    self.touch(m);
                    self.used[m] = true;
                    self.queue[tail] = m;
                    tail += 1;
                }
            }
        }
        return null;
    }

    /// Tries to extend the matching so that it covers `root`. Vertices that
    /// are already matched stay matched.
    pub fn augment(self: *Matcher, root: u32) bool {
        if (self.match[root] != none) return true;
        var v = self.findPath(root) orelse return false;
        while (v != none) {
            const pv = self.parent[v];
            const next = self.match[pv];
            self.match[v] = pv;
            self.match[pv] = v;
            v = next;
        }
        return true;
    }
};

/// Converts every aromatic bond into a single or double bond and clears the
/// aromatic flags. Valences must be up to date (`valence.update`).
pub fn kekulize(allocator: Allocator, mol: *Mol, ring_info: *const rings_mod.RingInfo) KekulizeError!void {
    const n_atoms = mol.numAtoms();

    var any_aromatic = false;
    for (mol.bonds.items, 0..) |*b, i| {
        if (b.order != .aromatic) continue;
        if (ring_info.isBondInRing(@intCast(i))) {
            any_aromatic = true;
        } else {
            // Two aromatic rings joined without a bond symbol (c1ccccc1c1ccccc1):
            // the link is a single bond.
            b.order = .single;
            b.is_aromatic = false;
        }
    }
    for (mol.atoms.items, 0..) |a, i| {
        if (!a.is_aromatic) continue;
        if (!ring_info.isAtomInRing(@intCast(i))) return error.AromaticOutsideRing;
        // An aromatic atom still has to be checked even when all its bonds
        // are written out (`C1=sCCCC1` must fail).
        any_aromatic = true;
    }
    if (!any_aromatic) {
        for (mol.atoms.items) |*a| a.is_aromatic = false;
        for (mol.bonds.items) |*b| b.is_aromatic = false;
        return;
    }

    // Total valence of every atom in the aromatic form, to verify afterwards
    // that kekulization did not change it.
    const before = try allocator.alloc(i16, n_atoms);
    defer allocator.free(before);
    for (mol.atoms.items, before) |a, *v| v.* = @as(i16, a.explicit_valence) + @max(a.implicit_hs, 0);

    // Vertices: the atoms that need a double bond first, then the dummies.
    const none = std.math.maxInt(u32);
    const vertex = try allocator.alloc(u32, n_atoms);
    defer allocator.free(vertex);
    @memset(vertex, none);
    var n_required: u32 = 0;
    var optional: std.ArrayList(AtomIdx) = .empty;
    defer optional.deinit(allocator);
    for (0..n_atoms) |i| {
        const idx: AtomIdx = @intCast(i);
        if (!ring_info.isAtomInRing(idx) or !mol.isAromaticAtom(idx)) continue;
        switch (candidacy(mol, idx)) {
            .no => {},
            .required => {
                vertex[i] = n_required;
                n_required += 1;
            },
            .optional => try optional.append(allocator, idx),
        }
    }
    var n_vertices = n_required;
    for (optional.items) |idx| {
        vertex[idx] = n_vertices;
        n_vertices += 1;
    }

    // CSR adjacency over aromatic bonds between candidates.
    const adj_start = try allocator.alloc(u32, n_vertices + 1);
    defer allocator.free(adj_start);
    @memset(adj_start, 0);
    for (mol.bonds.items) |b| {
        if (b.order != .aromatic) continue;
        const u = vertex[b.begin];
        const v = vertex[b.end];
        if (u == none or v == none) continue;
        adj_start[u + 1] += 1;
        adj_start[v + 1] += 1;
    }
    for (1..adj_start.len) |k| adj_start[k] += adj_start[k - 1];
    const adj = try allocator.alloc(u32, adj_start[n_vertices]);
    defer allocator.free(adj);
    const fill = try allocator.dupe(u32, adj_start[0..n_vertices]);
    defer allocator.free(fill);
    for (mol.bonds.items) |b| {
        if (b.order != .aromatic) continue;
        const u = vertex[b.begin];
        const v = vertex[b.end];
        if (u == none or v == none) continue;
        adj[fill[u]] = v;
        fill[u] += 1;
        adj[fill[v]] = u;
        fill[v] += 1;
    }

    var matcher = try Matcher.init(allocator, n_vertices, adj_start, adj);
    defer matcher.deinit();
    matcher.first_optional = n_required;
    // A maximum matching among the required atoms, then the dummies for
    // whatever is left. A search in the second step never uncovers a
    // required atom, but may take a double bond away from a dummy again.
    if (optional.items.len != 0) {
        matcher.required_only = true;
        for (0..n_required) |v| _ = matcher.augment(@intCast(v));
        matcher.required_only = false;
        matcher.release_optional = true;
    }
    for (0..n_required) |v| {
        if (!matcher.augment(@intCast(v))) return error.CannotKekulize;
    }

    for (mol.bonds.items) |*b| {
        b.is_aromatic = false;
        if (b.order != .aromatic) continue;
        const u = vertex[b.begin];
        const v = vertex[b.end];
        b.order = if (u != none and v != none and matcher.match[u] == v) .double else .single;
    }
    for (mol.atoms.items) |*a| {
        if (!a.is_aromatic) continue;
        a.is_aromatic = false;
        // `[nH]` only needs its explicit hydrogen while aromatic; afterwards
        // the valence model supplies it.
        if ((a.atomic_num == 7 or a.atomic_num == 15) and a.formal_charge == 0 and a.explicit_hs == 1) {
            a.no_implicit = false;
            a.explicit_hs = 0;
        }
    }

    // An aromatic atom is allowed a looser valence than the Kekule form it
    // stands for. If the valence changed, the input did not describe a real
    // Kekule structure (`C1=sCCCC1`: the sulfur would need three bonds).
    for (before, 0..) |v, i| {
        const idx: AtomIdx = @intCast(i);
        // Dummy atoms have no valence model and may gain a double bond.
        if (mol.atoms.items[i].atomic_num == 0) continue;
        const ev = valence.calcExplicit(mol, idx, false) catch return error.CannotKekulize;
        const ih = valence.calcImplicit(mol, idx, ev, false) catch return error.CannotKekulize;
        if (@as(i16, ev) + ih != v) return error.CannotKekulize;
    }
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

fn countDoubles(smiles: []const u8) !u32 {
    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    try valence.update(&m, true, null);
    var info = try rings_mod.find(testing.allocator, &m);
    defer info.deinit();
    try kekulize(testing.allocator, &m, &info);
    // The result must be a valid Kekule structure.
    try valence.update(&m, true, null);
    var n: u32 = 0;
    for (m.bonds.items) |b| {
        try testing.expect(b.order != .aromatic);
        try testing.expect(!b.is_aromatic);
        if (b.order == .double) n += 1;
    }
    for (m.atoms.items) |a| try testing.expect(!a.is_aromatic);
    return n;
}

test "benzene and friends" {
    try testing.expectEqual(@as(u32, 3), try countDoubles("c1ccccc1"));
    try testing.expectEqual(@as(u32, 5), try countDoubles("c1ccc2ccccc2c1"));
    try testing.expectEqual(@as(u32, 3), try countDoubles("c1ccncc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("c1cc[nH]c1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("c1ccoc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("c1ccsc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("Cn1cccc1"));
    try testing.expectEqual(@as(u32, 4), try countDoubles("c1ccc2[nH]ccc2c1"));
    try testing.expectEqual(@as(u32, 5), try countDoubles("O=c1ccc2ccccc2o1"));
    try testing.expectEqual(@as(u32, 3), try countDoubles("c1cc[n+]([O-])cc1"));
    try testing.expectEqual(@as(u32, 5), try countDoubles("[cH-]1cccc1.c1ccccc1"));
}

test "azulene needs the blossom step" {
    try testing.expectEqual(@as(u32, 5), try countDoubles("c1ccc2cccc2cc1"));
}

test "unkekulizable input" {
    try testing.expectError(error.CannotKekulize, countDoubles("c1cccc1"));
    try testing.expectError(error.CannotKekulize, countDoubles("c1ccnc1"));
    try testing.expectError(error.AromaticOutsideRing, countDoubles("cc"));
    // Rejected before kekulization: the sulfur has three bonds' worth of
    // valence in any Kekule form.
    try testing.expectError(error.InvalidValence, countDoubles("C1=sCCCC1"));
}

test "aromatic dummies are optional" {
    try testing.expectEqual(@as(u32, 3), try countDoubles("*1ccccc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("*1cccc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("c1cc*c1"));
}

test "a dummy gets a double bond only when a neighbour needs it" {
    // The benzene rings can be matched on their own.
    try testing.expectEqual(@as(u32, 6), try countDoubles("c1ccc2c(c1)**c1ccccc12"));
    try testing.expectEqual(@as(u32, 6), try countDoubles("c1ccc2*c3ccccc3*c2c1"));
    try testing.expectEqual(@as(u32, 6), try countDoubles("c1ccc2c(c1)*c1ccccc1*2"));
    // The carbon between the dummies has one hydrogen, as between any two
    // aromatic atoms, and needs one of them.
    try testing.expectEqual(@as(u32, 3), try countDoubles("*1c*ccc1"));
    try testing.expectEqual(@as(u32, 2), try countDoubles("*1c*c1"));
    // Explicit single bonds stay single, and leave the carbon two hydrogens.
    try testing.expectEqual(@as(u32, 2), try countDoubles("*1-c-*ccc1"));
    // Outside a ring the bond to a dummy is single.
    try testing.expectEqual(@as(u32, 3), try countDoubles("*c1ccccc1"));
    try testing.expectEqual(@as(u32, 3), try countDoubles("*c1ccccc1*"));
}

test "a dummy with a multiple bond takes no second one" {
    try testing.expectEqual(@as(u32, 3), try countDoubles("C=*1cccc1"));
    try testing.expectEqual(@as(u32, 3), try countDoubles("C=*1c*cc1"));
    try testing.expectError(error.CannotKekulize, countDoubles("C=*1ccccc1"));
}

test "dummies do not block a required atom" {
    // Same molecule in two atom orders; the second used to fail.
    try testing.expectEqual(@as(u32, 5), try countDoubles("c1ccc2*cccc2c1"));
    try testing.expectEqual(@as(u32, 5), try countDoubles("c1c*c2c(cccc2)c1"));
}

test "kekule input is left alone" {
    try testing.expectEqual(@as(u32, 3), try countDoubles("C1=CC=CC=C1"));
}

// The tests below check `Matcher` against a brute-force reference on small
// graphs. What a search has to decide is stated without paths
// (`augPath_iff_cover` and `release_iff_cover` in
// `formal/ZchemFormal/Graph`): a search from a free root succeeds exactly
// when some matching covers the root together with every vertex that is
// covered now (with `release_optional`: every required vertex covered now).

/// For every set of vertices of a graph with at most 16 vertices, whether
/// the graph induced on the set has a perfect matching.
const MatchingReference = struct {
    n: usize,
    nbr: [16]u16,
    perfect: []bool,

    fn init(allocator: Allocator, n: usize, nbr: [16]u16) !MatchingReference {
        const perfect = try allocator.alloc(bool, @as(usize, 1) << @intCast(n));
        perfect[0] = true;
        for (1..perfect.len) |mask| {
            const v: u4 = @intCast(@ctz(mask));
            const rest: u16 = @intCast(mask & (mask - 1));
            var candidates = nbr[v] & rest;
            perfect[mask] = while (candidates != 0) : (candidates &= candidates - 1) {
                if (perfect[rest & ~(@as(u16, 1) << @intCast(@ctz(candidates)))]) break true;
            } else false;
        }
        return .{ .n = n, .nbr = nbr, .perfect = perfect };
    }

    /// Whether some matching among the vertices of `allowed` covers every
    /// vertex of `must`.
    fn coverable(self: *const MatchingReference, must: u16, allowed: u16) bool {
        const extra = allowed & ~must;
        var sub = extra;
        while (true) {
            if (self.perfect[must | sub]) return true;
            if (sub == 0) return false;
            sub = (sub - 1) & extra;
        }
    }

    /// The size of a maximum matching among the vertices of `allowed`.
    fn maximum(self: *const MatchingReference, allowed: u16) usize {
        var best: usize = 0;
        for (self.perfect, 0..) |p, mask| {
            if (p and mask & ~@as(usize, allowed) == 0) best = @max(best, @popCount(mask) / 2);
        }
        return best;
    }
};

/// The covered vertices of a `match` array, after checking that it is a
/// matching of the graph.
fn coveredSet(nbr: *const [16]u16, match: []const u32) !u16 {
    var covered: u16 = 0;
    for (match, 0..) |m, v| {
        if (m == Matcher.none) continue;
        try testing.expect(match[m] == v);
        try testing.expect(nbr[v] >> @intCast(m) & 1 == 1);
        covered |= @as(u16, 1) << @intCast(v);
    }
    return covered;
}

/// Runs the two loops of `kekulize` on a graph given as neighbour masks
/// (vertices from `first_optional` on are optional) and compares every
/// search with the reference. With `random`, the adjacency lists are
/// shuffled; otherwise they are ascending.
fn checkMatcher(n: usize, nbr: [16]u16, first_optional: usize, random: ?std.Random) !void {
    var buffer: [1 << 17]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&buffer);
    const allocator = fixed.allocator();
    const reference = try MatchingReference.init(allocator, n, nbr);

    var adj_start: [17]u32 = undefined;
    var adj: [16 * 15]u32 = undefined;
    var n_adj: u32 = 0;
    for (0..n) |v| {
        adj_start[v] = n_adj;
        for (0..n) |w| {
            if (nbr[v] >> @intCast(w) & 1 == 0) continue;
            try testing.expect(v != w and nbr[w] >> @intCast(v) & 1 == 1);
            adj[n_adj] = @intCast(w);
            n_adj += 1;
        }
        if (random) |r| r.shuffle(u32, adj[adj_start[v]..n_adj]);
    }
    adj_start[n] = n_adj;

    const all: u16 = @intCast((@as(u32, 1) << @intCast(n)) - 1);
    const required: u16 = @intCast((@as(u32, 1) << @intCast(first_optional)) - 1);
    var matcher = try Matcher.init(allocator, n, adj_start[0 .. n + 1], adj[0..n_adj]);
    matcher.first_optional = @intCast(first_optional);
    var before: [16]u32 = undefined;

    const Phase = enum { plain, required_only, release };
    const phases: []const Phase = if (first_optional == n) &.{.plain} else &.{ .required_only, .release };
    for (phases) |phase| {
        matcher.required_only = phase == .required_only;
        matcher.release_optional = phase == .release;
        const roots = if (phase == .plain) n else first_optional;
        for (0..roots) |root| {
            @memcpy(before[0..n], matcher.match);
            const covered = try coveredSet(&nbr, matcher.match);
            const bit = @as(u16, 1) << @intCast(root);
            const expected = switch (phase) {
                .plain => reference.coverable(covered | bit, all),
                .required_only => reference.coverable(covered | bit, required),
                .release => reference.coverable(covered & required | bit, all),
            };

            // The same search by a matcher that has never searched before:
            // what a search leaves behind must not matter to the next one.
            const mark = fixed.end_index;
            var fresh = try Matcher.init(allocator, n, adj_start[0 .. n + 1], adj[0..n_adj]);
            fresh.first_optional = matcher.first_optional;
            fresh.required_only = matcher.required_only;
            fresh.release_optional = matcher.release_optional;
            @memcpy(fresh.match, before[0..n]);
            const fresh_found = fresh.augment(@intCast(root));

            const found = matcher.augment(@intCast(root));
            try testing.expectEqual(expected, found);
            try testing.expectEqual(fresh_found, found);
            try testing.expectEqualSlices(u32, fresh.match, matcher.match);
            fixed.end_index = mark;

            const after = try coveredSet(&nbr, matcher.match);
            if (found) {
                const kept = if (phase == .release) covered & required else covered;
                try testing.expect(after & (kept | bit) == kept | bit);
                if (phase == .required_only) try testing.expect(after & ~required == 0);
            } else {
                try testing.expectEqualSlices(u32, before[0..n], matcher.match);
                // `kekulize` stops here: no matching covers every required
                // vertex.
                if (phase != .required_only) {
                    try testing.expect(!reference.coverable(required, all));
                    return;
                }
            }
        }
        const covered = try coveredSet(&nbr, matcher.match);
        switch (phase) {
            .plain => try testing.expectEqual(reference.maximum(all), @popCount(covered) / 2),
            // "A maximum matching among the required atoms".
            .required_only => try testing.expectEqual(reference.maximum(required), @popCount(covered) / 2),
            .release => {
                try testing.expect(covered & required == required);
                try testing.expect(reference.coverable(required, all));
            },
        }
    }
}

/// Every graph on `n` labelled vertices, with every number of optional
/// vertices.
fn checkAllGraphs(n: usize) !void {
    const n_pairs = n * (n - 1) / 2;
    for (0..@as(usize, 1) << @intCast(n_pairs)) |edges| {
        var nbr: [16]u16 = @splat(0);
        var pair: usize = 0;
        for (0..n) |v| {
            for (v + 1..n) |w| {
                if (edges >> @intCast(pair) & 1 == 1) {
                    nbr[v] |= @as(u16, 1) << @intCast(w);
                    nbr[w] |= @as(u16, 1) << @intCast(v);
                }
                pair += 1;
            }
        }
        for (0..n + 1) |n_optional| try checkMatcher(n, nbr, n - n_optional, null);
    }
}

test "Matcher against brute force on every graph of up to six vertices" {
    for (1..7) |n| try checkAllGraphs(n);
}

test "a banned vertex is as good as removed" {
    // `forcedDummies` in `aromaticity.zig` searches with one optional
    // vertex banned: the same searches on the graph without that vertex's
    // edges must give the same pairs.
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    var buffer: [1 << 16]u8 = undefined;
    for (0..2000) |round| {
        var fixed = std.heap.FixedBufferAllocator.init(&buffer);
        const allocator = fixed.allocator();
        const n: usize = 4 + round % 9;
        const first_optional = n - 1 - random.uintLessThan(usize, n / 2);
        const banned: u32 = @intCast(first_optional + random.uintLessThan(usize, n - first_optional));
        var starts: [2][14]u32 = undefined;
        var lists: [2][13 * 13]u32 = undefined;
        var lens: [2]u32 = .{ 0, 0 };
        var nbr: [13]u16 = @splat(0);
        for (0..n) |v| {
            for (v + 1..n) |w| {
                if (random.uintLessThan(u32, 100) >= 35) continue;
                nbr[v] |= @as(u16, 1) << @intCast(w);
                nbr[w] |= @as(u16, 1) << @intCast(v);
            }
        }
        for (0..n) |v| {
            for (&starts, &lens) |*s, len| s[v] = len;
            for (0..n) |w| {
                if (nbr[v] >> @intCast(w) & 1 == 0) continue;
                lists[0][lens[0]] = @intCast(w);
                lens[0] += 1;
                if (v == banned or w == banned) continue;
                lists[1][lens[1]] = @intCast(w);
                lens[1] += 1;
            }
        }
        for (&starts, &lens) |*s, len| s[n] = len;
        var with_ban = try Matcher.init(allocator, n, starts[0][0 .. n + 1], lists[0][0..lens[0]]);
        var removed = try Matcher.init(allocator, n, starts[1][0 .. n + 1], lists[1][0..lens[1]]);
        with_ban.banned = banned;
        for ([_]*Matcher{ &with_ban, &removed }) |m| {
            m.first_optional = @intCast(first_optional);
            m.release_optional = true;
        }
        for (0..first_optional) |root| {
            try testing.expectEqual(removed.augment(@intCast(root)), with_ban.augment(@intCast(root)));
            try testing.expectEqualSlices(u32, removed.match, with_ban.match);
        }
    }
}

test "Matcher against brute force on random graphs of up to fourteen vertices" {
    var prng = std.Random.DefaultPrng.init(20261209);
    const random = prng.random();
    for (0..1500) |round| {
        const n: usize = 7 + round % 8;
        // Sparse graphs (ring systems have degree two or three) and denser
        // ones, where blossoms nest.
        const percent: u32 = switch (round % 5) {
            0 => 12,
            1 => 20,
            2 => 30,
            3 => 45,
            else => 70,
        };
        var nbr: [16]u16 = @splat(0);
        for (0..n) |v| {
            for (v + 1..n) |w| {
                if (random.uintLessThan(u32, 100) >= percent) continue;
                nbr[v] |= @as(u16, 1) << @intCast(w);
                nbr[w] |= @as(u16, 1) << @intCast(v);
            }
        }
        const n_optional = if (round % 3 == 0) 0 else random.uintAtMost(usize, n / 2);
        try checkMatcher(n, nbr, n - n_optional, random);
    }
}
