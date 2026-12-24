//! Every relevant cycle of a molecule: RDKit's default ring set.
//!
//! Since release 2024.03 RDKit's `symmetrizeSSSR` (the ring set of every
//! sanitized molecule, `CalcNumRings`, `GetSymmSSSR`, the ring counts of the
//! `Lipinski` module, `FindPotentialStereo`) is the set of relevant cycles
//! that the RingDecomposerLib enumerates: every cycle that is not a sum of
//! strictly shorter cycles, all members of every relevant cycle family
//! included. `rings.find` reports the relevant cycles reachable from
//! Horton's candidates, one shortest path per candidate, which is the same
//! set except where a family has many members of one size (the 64 equally
//! long macrocycles of a beta-cyclodextrin, the cages of some cyclic
//! peptides). This module completes that set; it is used only where a
//! count or a test follows RDKit's ring set (`descriptors.relevantRingCount`,
//! `descriptors.ringKinds`, `potential_stereo`), never for canonical
//! ranking, aromaticity or SMARTS ring primitives, which read `rings.find`.
//!
//! Method: a relevant cycle C is isometric (two vertices of C are as far
//! apart in the graph as along C; otherwise C is the sum of two shorter
//! cycles), so with r the lowest-numbered vertex of C, the two arcs of C
//! from r to the edge or vertex opposite it are shortest paths in the
//! subgraph of the vertices numbered r or higher. For every r all such
//! pairs of shortest paths that meet only at r are built (each cycle comes
//! from its lowest vertex only, so once), up to the length of the longest
//! ring `rings.find` reports (the longest relevant cycle: every relevant
//! cycle belongs to some minimum cycle basis, and all of those have the
//! same lengths). The candidates are then tested by length: a candidate is
//! relevant when it is independent, over GF(2), of every candidate shorter
//! than itself. The result does not depend on the atom order as a set.
//!
//! Limit: a ring system whose enumeration would build more than
//! `max_candidates` cycles or take more than `max_work` steps, or that
//! `rings.find` truncated, keeps the rings of `rings.find`
//! (`Set.complete` is false).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings = @import("rings.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = rings.RingInfo;

/// Cycles built per ring system before the enumeration gives up.
pub const max_candidates: usize = 200_000;
/// Path steps and path pairs tried per ring system before it gives up.
pub const max_work: usize = 50_000_000;

pub const Set = struct {
    allocator: Allocator,
    /// Atoms of each ring in walk order.
    atom_rings: [][]AtomIdx,
    /// Bonds of each ring; `bond_rings[r][i]` joins `atom_rings[r][i]` and
    /// the next atom of the ring.
    bond_rings: [][]BondIdx,
    /// Number of rings each atom / bond is part of.
    atom_ring_count: []u16,
    bond_ring_count: []u16,
    /// False when some ring system kept the rings of `rings.find`.
    complete: bool,

    pub fn deinit(self: *Set) void {
        for (self.atom_rings) |r| self.allocator.free(r);
        for (self.bond_rings) |r| self.allocator.free(r);
        self.allocator.free(self.atom_rings);
        self.allocator.free(self.bond_rings);
        self.allocator.free(self.atom_ring_count);
        self.allocator.free(self.bond_ring_count);
        self.* = undefined;
    }

    pub fn numRings(self: *const Set) usize {
        return self.atom_rings.len;
    }

    /// Indices of the rings containing `atom`, ascending.
    pub fn ringsOfAtom(self: *const Set, allocator: Allocator, atom: AtomIdx) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        for (self.atom_rings, 0..) |r, i| {
            if (std.mem.indexOfScalar(AtomIdx, r, atom) != null) try out.append(allocator, @intCast(i));
        }
        return out.toOwnedSlice(allocator);
    }
};

const Ring = struct { atoms: []AtomIdx, bonds: []BondIdx };

/// One connected ring system in local numbering.
const System = struct {
    /// Local vertex -> atom, ascending.
    atoms: []const AtomIdx,
    /// Local edge -> bond.
    edges: []const BondIdx,
    /// Per local vertex: (neighbour, edge) pairs.
    adj: []const []const [2]u32,
    words: usize,
};

/// A cycle under test: its bits (local edges) and its walk.
const Candidate = struct {
    len: u32,
    bits: []u64,
    atoms: []AtomIdx,
    bonds: []BondIdx,

    fn lessThan(_: void, a: Candidate, b: Candidate) bool {
        if (a.len != b.len) return a.len < b.len;
        return std.mem.order(u64, a.bits, b.bits) == .lt;
    }
};

const Overflow = error{TooManyCycles};

const Enumerator = struct {
    allocator: Allocator,
    arena: Allocator,
    sys: *const System,
    max_len: u32,
    dist: []u32,
    queue: []u32,
    used: []bool,
    out: *std.ArrayList(Candidate),
    work: usize = 0,

    fn spend(self: *Enumerator, n: usize) Overflow!void {
        self.work += n;
        if (self.work > max_work) return error.TooManyCycles;
    }

    const unreached = std.math.maxInt(u32);

    /// Every shortest path from `r` to `v` in the subgraph of vertices `>= r`,
    /// as vertex lists starting at `r`.
    fn paths(self: *Enumerator, r: u32, v: u32, list: *std.ArrayList([]u32)) (Allocator.Error || Overflow)!void {
        const k = self.dist[v];
        var stack: std.ArrayList(u32) = .empty;
        defer stack.deinit(self.allocator);
        try stack.resize(self.allocator, k + 1);
        try self.walkBack(r, v, k, stack.items, list);
    }

    fn walkBack(self: *Enumerator, r: u32, v: u32, pos: u32, buf: []u32, list: *std.ArrayList([]u32)) (Allocator.Error || Overflow)!void {
        try self.spend(1);
        buf[pos] = v;
        if (pos == 0) {
            if (list.items.len >= max_candidates) return error.TooManyCycles;
            try list.append(self.allocator, try self.arena.dupe(u32, buf));
            return;
        }
        for (self.sys.adj[v]) |ne| {
            const u = ne[0];
            if (u < r or self.dist[u] != pos - 1) continue;
            try self.walkBack(r, u, pos - 1, buf, list);
        }
    }

    fn edgeBetween(self: *const Enumerator, a: u32, b: u32) u32 {
        for (self.sys.adj[a]) |ne| {
            if (ne[0] == b) return ne[1];
        }
        unreachable;
    }

    /// Adds the cycle `p_path`, then `middle` (if any), then `q_path` reversed.
    fn emit(self: *Enumerator, p_path: []const u32, middle: ?u32, q_path: []const u32) (Allocator.Error || Overflow)!void {
        if (self.out.items.len >= max_candidates) return error.TooManyCycles;
        const n: usize = p_path.len + q_path.len - 1 + @intFromBool(middle != null);
        const walk = try self.arena.alloc(u32, n);
        @memcpy(walk[0..p_path.len], p_path);
        var w = p_path.len;
        if (middle) |x| {
            walk[w] = x;
            w += 1;
        }
        var i = q_path.len - 1;
        while (i >= 1) : (i -= 1) {
            walk[w] = q_path[i];
            w += 1;
        }
        const bits = try self.arena.alloc(u64, self.sys.words);
        @memset(bits, 0);
        const atoms = try self.arena.alloc(AtomIdx, n);
        const bonds = try self.arena.alloc(BondIdx, n);
        for (walk, 0..) |v, j| {
            const e = self.edgeBetween(v, walk[(j + 1) % n]);
            bits[e / 64] |= @as(u64, 1) << @intCast(e % 64);
            atoms[j] = self.sys.atoms[v];
            bonds[j] = self.sys.edges[e];
        }
        try self.out.append(self.allocator, .{ .len = @intCast(n), .bits = bits, .atoms = atoms, .bonds = bonds });
    }

    /// Pairs of paths from the two lists that share only their first vertex.
    fn combine(self: *Enumerator, ps: []const []u32, middle: ?u32, qs: []const []u32) (Allocator.Error || Overflow)!void {
        for (ps) |p| {
            for (p[1..]) |v| self.used[v] = true;
            defer for (p[1..]) |v| {
                self.used[v] = false;
            };
            try self.spend(qs.len);
            next_q: for (qs) |q| {
                for (q[1..]) |v| {
                    if (self.used[v]) continue :next_q;
                }
                try self.emit(p, middle, q);
            }
        }
    }

    fn fromRoot(self: *Enumerator, r: u32) (Allocator.Error || Overflow)!void {
        const nv = self.sys.atoms.len;
        @memset(self.dist, unreached);
        self.dist[r] = 0;
        self.queue[0] = r;
        var head: usize = 0;
        var tail: usize = 1;
        const max_depth = self.max_len / 2;
        while (head < tail) : (head += 1) {
            const v = self.queue[head];
            if (self.dist[v] >= max_depth) continue;
            for (self.sys.adj[v]) |ne| {
                const u = ne[0];
                if (u < r or self.dist[u] != unreached) continue;
                self.dist[u] = self.dist[v] + 1;
                self.queue[tail] = u;
                tail += 1;
            }
        }

        var ps: std.ArrayList([]u32) = .empty;
        defer ps.deinit(self.allocator);
        var qs: std.ArrayList([]u32) = .empty;
        defer qs.deinit(self.allocator);

        for (r..nv) |vi| {
            const v: u32 = @intCast(vi);
            const k = self.dist[v];
            if (k == unreached or k == 0) continue;
            for (self.sys.adj[v]) |ne| {
                const u = ne[0];
                // Odd cycles: the edge (v, u) opposite r, v < u.
                if (u > v and self.dist[u] == k and 2 * k + 1 <= self.max_len) {
                    ps.clearRetainingCapacity();
                    qs.clearRetainingCapacity();
                    try self.paths(r, v, &ps);
                    try self.paths(r, u, &qs);
                    try self.combine(ps.items, null, qs.items);
                }
            }
            // Even cycles: v opposite r, reached from two of its neighbours.
            if (2 * k > self.max_len) continue;
            const adj = self.sys.adj[v];
            for (adj, 0..) |pa, i| {
                const p = pa[0];
                if (p < r or self.dist[p] != k - 1 or k - 1 == 0) continue;
                for (adj[i + 1 ..]) |qa| {
                    const q = qa[0];
                    if (q < r or self.dist[q] != k - 1) continue;
                    ps.clearRetainingCapacity();
                    qs.clearRetainingCapacity();
                    try self.paths(r, p, &ps);
                    try self.paths(r, q, &qs);
                    try self.combine(ps.items, v, qs.items);
                }
            }
        }
    }
};

/// Relevant cycles of one system, appended to `out` (allocated with `allocator`).
fn processSystem(allocator: Allocator, sys: *const System, max_len: u32, out: *std.ArrayList(Ring)) (Allocator.Error || Overflow)!void {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const nv = sys.atoms.len;

    var candidates: std.ArrayList(Candidate) = .empty;
    defer candidates.deinit(allocator);
    var en: Enumerator = .{
        .allocator = allocator,
        .arena = arena,
        .sys = sys,
        .max_len = max_len,
        .dist = try arena.alloc(u32, nv),
        .queue = try arena.alloc(u32, nv),
        .used = try arena.alloc(bool, nv),
        .out = &candidates,
    };
    @memset(en.used, false);
    for (0..nv) |r| try en.fromRoot(@intCast(r));

    std.mem.sort(Candidate, candidates.items, {}, Candidate.lessThan);

    // Gaussian elimination by length; rows have distinct pivots and are
    // reduced against all earlier rows, so one pass in order reduces.
    var rows: std.ArrayList([]u64) = .empty;
    defer rows.deinit(allocator);
    var pivots: std.ArrayList(u32) = .empty;
    defer pivots.deinit(allocator);
    const residue = try arena.alloc(u64, sys.words);
    const relevant = try arena.alloc(bool, candidates.items.len);
    var start: usize = 0;
    while (start < candidates.items.len) {
        const len = candidates.items[start].len;
        var end = start;
        while (end < candidates.items.len and candidates.items[end].len == len) : (end += 1) {}
        const n_rows_before = rows.items.len;
        // Test against the shorter cycles only; drop duplicates.
        for (start..end) |ci| {
            const c = candidates.items[ci];
            if (ci > start and std.mem.eql(u64, c.bits, candidates.items[ci - 1].bits)) {
                relevant[ci] = false;
                continue;
            }
            @memcpy(residue, c.bits);
            reduce(residue, rows.items[0..n_rows_before], pivots.items[0..n_rows_before]);
            relevant[ci] = !isZero(residue);
        }
        // Then add this length to the span.
        for (start..end) |ci| {
            if (!relevant[ci]) continue;
            const row = try arena.dupe(u64, candidates.items[ci].bits);
            reduce(row, rows.items, pivots.items);
            const pivot = lowestBit(row) orelse continue;
            try rows.append(allocator, row);
            try pivots.append(allocator, pivot);
        }
        start = end;
    }

    for (candidates.items, relevant) |c, keep| {
        if (!keep) continue;
        const atoms = try allocator.dupe(AtomIdx, c.atoms);
        errdefer allocator.free(atoms);
        const bonds = try allocator.dupe(BondIdx, c.bonds);
        errdefer allocator.free(bonds);
        try out.append(allocator, .{ .atoms = atoms, .bonds = bonds });
    }
}

fn reduce(v: []u64, rows: []const []u64, pivots: []const u32) void {
    for (rows, pivots) |row, p| {
        if (v[p / 64] & (@as(u64, 1) << @intCast(p % 64)) == 0) continue;
        for (v, row) |*a, b| a.* ^= b;
    }
}

fn isZero(v: []const u64) bool {
    for (v) |w| {
        if (w != 0) return false;
    }
    return true;
}

fn lowestBit(v: []const u64) ?u32 {
    for (v, 0..) |w, i| {
        if (w != 0) return @intCast(i * 64 + @ctz(w));
    }
    return null;
}

/// The relevant cycles of `mol`; `info` is its `rings.find` result.
pub fn find(allocator: Allocator, mol: *const Mol, info: *const RingInfo) Allocator.Error!Set {
    const n_atoms = mol.numAtoms();
    var out: std.ArrayList(Ring) = .empty;
    defer out.deinit(allocator);
    errdefer for (out.items) |r| {
        allocator.free(r.atoms);
        allocator.free(r.bonds);
    };
    var complete = !info.truncated;
    // Whether to enumerate at all; a system that gives up must not stop the
    // others, or the result would depend on which system comes first.
    const enumerate = !info.truncated;

    const system_of = try allocator.alloc(u32, n_atoms);
    defer allocator.free(system_of);
    const none = std.math.maxInt(u32);
    @memset(system_of, none);
    const local = try allocator.alloc(u32, n_atoms);
    defer allocator.free(local);

    var members: std.ArrayList(AtomIdx) = .empty;
    defer members.deinit(allocator);
    var edges: std.ArrayList(BondIdx) = .empty;
    defer edges.deinit(allocator);
    var n_systems: u32 = 0;

    for (0..n_atoms) |seed| {
        if (system_of[seed] != none) continue;
        var has_ring_bond = false;
        for (mol.bondsOf(@intCast(seed))) |bi| has_ring_bond = has_ring_bond or info.bond_in_ring[bi];
        if (!has_ring_bond) continue;
        const sys_id = n_systems;
        n_systems += 1;

        members.clearRetainingCapacity();
        edges.clearRetainingCapacity();
        system_of[seed] = sys_id;
        try members.append(allocator, @intCast(seed));
        var head: usize = 0;
        while (head < members.items.len) : (head += 1) {
            const a = members.items[head];
            for (mol.bondsOf(a)) |bi| {
                if (!info.bond_in_ring[bi]) continue;
                const nbr = mol.neighbor(a, bi);
                if (system_of[nbr] == none) {
                    system_of[nbr] = sys_id;
                    try members.append(allocator, nbr);
                }
            }
        }
        std.mem.sort(AtomIdx, members.items, {}, std.sort.asc(AtomIdx));
        for (members.items, 0..) |a, li| local[a] = @intCast(li);

        // The rings `rings.find` gives this system, and the longest of them.
        var max_len: u32 = 0;
        for (info.atom_rings) |r| {
            if (system_of[r[0]] != sys_id) continue;
            max_len = @max(max_len, @as(u32, @intCast(r.len)));
        }

        var adj_lists = try allocator.alloc(std.ArrayList([2]u32), members.items.len);
        defer {
            for (adj_lists) |*l| l.deinit(allocator);
            allocator.free(adj_lists);
        }
        for (adj_lists) |*l| l.* = .empty;
        for (members.items) |a| {
            for (mol.bondsOf(a)) |bi| {
                if (!info.bond_in_ring[bi] or mol.bonds.items[bi].begin != a) continue;
                const e: u32 = @intCast(edges.items.len);
                try edges.append(allocator, bi);
                const la = local[a];
                const lb = local[mol.neighbor(a, bi)];
                try adj_lists[la].append(allocator, .{ lb, e });
                try adj_lists[lb].append(allocator, .{ la, e });
            }
        }
        const cyclomatic = edges.items.len + 1 - members.items.len;

        var done = false;
        if (cyclomatic > 1 and enumerate) {
            const adj = try allocator.alloc([]const [2]u32, members.items.len);
            defer allocator.free(adj);
            for (adj, adj_lists) |*d, l| d.* = l.items;
            const sys: System = .{
                .atoms = members.items,
                .edges = edges.items,
                .adj = adj,
                .words = (edges.items.len + 63) / 64,
            };
            const before = out.items.len;
            if (processSystem(allocator, &sys, max_len, &out)) |_| {
                done = true;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.TooManyCycles => {
                    for (out.items[before..]) |r| {
                        allocator.free(r.atoms);
                        allocator.free(r.bonds);
                    }
                    out.shrinkRetainingCapacity(before);
                    complete = false;
                },
            }
        }
        if (!done) {
            // One ring, or a system too large to enumerate: `rings.find`'s.
            for (info.atom_rings, info.bond_rings) |ar, br| {
                if (system_of[ar[0]] != sys_id) continue;
                const atoms = try allocator.dupe(AtomIdx, ar);
                errdefer allocator.free(atoms);
                const bonds = try allocator.dupe(BondIdx, br);
                errdefer allocator.free(bonds);
                try out.append(allocator, .{ .atoms = atoms, .bonds = bonds });
            }
        }
    }

    const atom_ring_count = try allocator.alloc(u16, n_atoms);
    errdefer allocator.free(atom_ring_count);
    @memset(atom_ring_count, 0);
    const bond_ring_count = try allocator.alloc(u16, mol.numBonds());
    errdefer allocator.free(bond_ring_count);
    @memset(bond_ring_count, 0);
    const atom_rings = try allocator.alloc([]AtomIdx, out.items.len);
    errdefer allocator.free(atom_rings);
    const bond_rings = try allocator.alloc([]BondIdx, out.items.len);
    errdefer allocator.free(bond_rings);
    for (out.items, atom_rings, bond_rings) |r, *ar, *br| {
        ar.* = r.atoms;
        br.* = r.bonds;
        for (r.atoms) |a| atom_ring_count[a] +|= 1;
        for (r.bonds) |b| bond_ring_count[b] +|= 1;
    }
    out.clearRetainingCapacity();
    return .{
        .allocator = allocator,
        .atom_rings = atom_rings,
        .bond_rings = bond_rings,
        .atom_ring_count = atom_ring_count,
        .bond_ring_count = bond_ring_count,
        .complete = complete,
    };
}

/// `find` on the molecule's cached ring information.
pub fn ofMol(allocator: Allocator, mol: *Mol) Allocator.Error!Set {
    return find(allocator, mol, try mol.ringInfo());
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn countRings(smiles: []const u8) !usize {
    var mol = try parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    var set = try ofMol(testing.allocator, &mol);
    defer set.deinit();
    try testing.expect(set.complete);
    return set.numRings();
}

test "relevant cycles as RDKit counts them" {
    try testing.expectEqual(@as(usize, 0), try countRings("CCO"));
    try testing.expectEqual(@as(usize, 1), try countRings("c1ccccc1"));
    try testing.expectEqual(@as(usize, 2), try countRings("c1ccc2ccccc2c1"));
    // Cubane: six faces; adamantane: four chairs; norbornane: two five-rings
    // and no six-ring (the sum of the two); bicyclo[2.1.1]hexane: both
    // five-rings, each the sum of the other and the four-ring.
    try testing.expectEqual(@as(usize, 6), try countRings("C12C3C4C1C5C2C3C45"));
    try testing.expectEqual(@as(usize, 4), try countRings("C1C2CC3CC1CC(C2)C3"));
    try testing.expectEqual(@as(usize, 2), try countRings("C1CC2CCC1C2"));
    try testing.expectEqual(@as(usize, 3), try countRings("C1CC2CC1C2"));
    // Bicyclo[2.2.2]octane: three six-rings, one family each.
    try testing.expectEqual(@as(usize, 3), try countRings("C1CC2CCC1CC2"));
    // Two paths of the same length around each of two rings: four
    // macrocycles of equal size, all relevant (RDKit: 6 rings).
    try testing.expectEqual(@as(usize, 6), try countRings("C1CC2CCC1CCCCC1CCC(CC1)CCCC2"));
}

test "the set does not depend on the atom order" {
    const a = try countRings("C1CC2CCC1CCCCC1CCC(CC1)CCCC2");
    const b = try countRings("C1CC(CCCC2)CCC1CCCCC1CCC2CC1");
    try testing.expectEqual(a, b);
}

/// A macrocycle of `m` diamonds (two paths of two bonds side by side):
/// `m` four-rings and 2^m equally long macrocycles, all relevant.
fn diamonds(allocator: Allocator, m: usize) ![]u8 {
    var s: std.ArrayList(u8) = .empty;
    errdefer s.deinit(allocator);
    try s.appendSlice(allocator, "C891");
    var cur: u8 = '1';
    var nxt: u8 = '2';
    for (1..m - 1) |_| {
        try s.print(allocator, "CC{c}(C{c})", .{ nxt, cur });
        std.mem.swap(u8, &cur, &nxt);
    }
    try s.print(allocator, "CC(C{c})(C8)C9", .{cur});
    return s.toOwnedSlice(allocator);
}

test "a ring system too large to enumerate leaves the others alone" {
    const a = testing.allocator;
    const small = try diamonds(a, 4);
    defer a.free(small);
    const large = try diamonds(a, 18);
    defer a.free(large);
    try testing.expectEqual(@as(usize, 20), try countRings(small));
    var counts: [2]usize = undefined;
    for ([_][2][]const u8{ .{ small, large }, .{ large, small } }, &counts) |pair, *count| {
        const smiles = try std.mem.concat(a, u8, &.{ pair[0], ".", pair[1] });
        defer a.free(smiles);
        var mol = try parseSmiles(a, smiles, .{});
        defer mol.deinit();
        var set = try ofMol(a, &mol);
        defer set.deinit();
        try testing.expect(!set.complete);
        count.* = set.numRings();
    }
    try testing.expectEqual(counts[0], counts[1]);
}
