//! Ring perception.
//!
//! `find` returns the *relevant cycles* reachable from Horton's candidate set:
//! every ring that is not a sum of strictly smaller rings. This is a superset
//! of a smallest set of smallest rings (SSSR) that does not depend on atom
//! order, which is what RDKit's "symmetrized SSSR" approximates: cubane has
//! six rings here, not five. A subset forming an SSSR is flagged in
//! `RingInfo.in_sssr`.
//!
//! Method: ring bonds are found as non-bridge edges, then each connected ring
//! system is handled on its own. Candidates come from breadth-first trees
//! (Horton 1987) and are filtered by Gaussian elimination over GF(2).
//!
//! The number of candidates grows with atoms times rings and each is a set
//! of bonds, so for a large fused system (a nanotube, a graphene flake, a
//! long ladder) keeping them all is out of the question. Such systems go
//! through `processLargeSystem`, which produces the candidates one ring size
//! at a time from depth-limited searches, stops as soon as the cycle space
//! is spanned, and eliminates on sparse rows. Once the rings found leave
//! only a few dimensions of the cycle space open (the rings around a tube
//! or a belt, after its small rings), candidates inside their span are
//! recognised in constant time and never built. Both paths give the same
//! rings in the same order.
//!
//! Limit: a ring system that would need more than `max_system_work` steps or
//! `max_system_entries` stored numbers is cut off at a ring size: all
//! relevant rings below that size are reported, none from that size on
//! (`RingInfo.truncated`). Ring membership of atoms and bonds is found
//! separately and stays complete.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const RingInfo = struct {
    allocator: Allocator,
    /// Atoms of each ring in walk order.
    atom_rings: [][]AtomIdx = &.{},
    /// Bonds of each ring; `bond_rings[r][i]` joins `atom_rings[r][i]` and the
    /// next atom of the ring.
    bond_rings: [][]BondIdx = &.{},
    /// Whether each ring belongs to the chosen SSSR.
    in_sssr: []bool = &.{},
    /// Number of rings each atom / bond is part of.
    atom_ring_count: []u16 = &.{},
    bond_ring_count: []u16 = &.{},
    /// Topological ring membership of each bond (true for every non-bridge).
    bond_in_ring: []bool = &.{},
    /// Size of the smallest ring through each atom / bond, 0 for none.
    atom_min_ring: []u32 = &.{},
    bond_min_ring: []u32 = &.{},
    /// Some ring system was too large to finish: its largest rings are
    /// missing (see the module documentation).
    truncated: bool = false,

    pub fn deinit(self: *RingInfo) void {
        for (self.atom_rings) |r| self.allocator.free(r);
        for (self.bond_rings) |r| self.allocator.free(r);
        self.allocator.free(self.atom_rings);
        self.allocator.free(self.bond_rings);
        self.allocator.free(self.in_sssr);
        self.allocator.free(self.atom_ring_count);
        self.allocator.free(self.bond_ring_count);
        self.allocator.free(self.bond_in_ring);
        self.allocator.free(self.atom_min_ring);
        self.allocator.free(self.bond_min_ring);
        self.* = undefined;
    }

    pub fn numRings(self: *const RingInfo) usize {
        return self.atom_rings.len;
    }

    pub fn numSssr(self: *const RingInfo) usize {
        var n: usize = 0;
        for (self.in_sssr) |b| n += @intFromBool(b);
        return n;
    }

    pub fn isAtomInRing(self: *const RingInfo, atom: AtomIdx) bool {
        return self.atom_ring_count[atom] > 0;
    }

    pub fn isBondInRing(self: *const RingInfo, bond: BondIdx) bool {
        return self.bond_in_ring[bond];
    }

    /// Size of the smallest ring containing `atom`, or 0 when acyclic.
    pub fn minAtomRingSize(self: *const RingInfo, atom: AtomIdx) usize {
        return self.atom_min_ring[atom];
    }

    /// Size of the smallest ring containing `bond`, or 0 when acyclic.
    pub fn minBondRingSize(self: *const RingInfo, bond: BondIdx) usize {
        return self.bond_min_ring[bond];
    }
};

/// Dative and zero-order bonds do not take part in ring perception: the
/// chelate ring of a metal complex is not a ring. This follows RDKit, so that
/// ring-based properties (SMARTS `R`, rotatable bonds, fingerprints) agree
/// with it for coordination compounds. A query bond of a query molecule
/// (`Bond.query`) has order zero but closes rings: in RDKit it is a bond of
/// unspecified type.
fn closesRings(bond: mol_mod.Bond) bool {
    return bond.order != .dative and (bond.order != .zero or bond.query != .none);
}

/// Marks bonds that lie on a cycle (non-bridges) with an iterative DFS.
fn findRingBonds(allocator: Allocator, mol: *const Mol, in_ring: []bool) Allocator.Error!void {
    const n = mol.numAtoms();
    @memset(in_ring, false);
    if (n == 0) return;

    const unvisited = std.math.maxInt(u32);
    const disc = try allocator.alloc(u32, n);
    defer allocator.free(disc);
    const low = try allocator.alloc(u32, n);
    defer allocator.free(low);
    @memset(disc, unvisited);

    const Frame = struct { atom: AtomIdx, parent_bond: BondIdx, next: u32 };
    const no_bond = std.math.maxInt(BondIdx);
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);

    var counter: u32 = 0;
    for (0..n) |root| {
        if (disc[root] != unvisited) continue;
        disc[root] = counter;
        low[root] = counter;
        counter += 1;
        try stack.append(allocator, .{ .atom = @intCast(root), .parent_bond = no_bond, .next = 0 });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const bonds = mol.bondsOf(top.atom);
            if (top.next < bonds.len) {
                const bi = bonds[top.next];
                top.next += 1;
                if (bi == top.parent_bond or !closesRings(mol.bonds.items[bi])) continue;
                const nbr = mol.neighbor(top.atom, bi);
                if (disc[nbr] == unvisited) {
                    disc[nbr] = counter;
                    low[nbr] = counter;
                    counter += 1;
                    try stack.append(allocator, .{ .atom = nbr, .parent_bond = bi, .next = 0 });
                } else {
                    low[top.atom] = @min(low[top.atom], disc[nbr]);
                }
            } else {
                const done = stack.pop().?;
                if (stack.items.len > 0) {
                    const parent = stack.items[stack.items.len - 1].atom;
                    low[parent] = @min(low[parent], low[done.atom]);
                    // The tree edge to `done` is a bridge unless something
                    // at or below `done` reaches back to the parent or above.
                    if (low[done.atom] <= disc[parent]) in_ring[done.parent_bond] = true;
                }
            }
        }
    }
    // Non-tree edges close a cycle by definition. In an undirected DFS they
    // always join a vertex to one of its ancestors, so the same test holds
    // for them with the deeper endpoint in the role of the child.
    for (mol.bonds.items, 0..) |b, i| {
        if (in_ring[i] or !closesRings(b)) continue;
        const child: AtomIdx = if (disc[b.begin] > disc[b.end]) b.begin else b.end;
        const parent = b.other(child);
        if (low[child] <= disc[parent]) in_ring[i] = true;
    }
}

/// Scratch state for one connected ring system.
const System = struct {
    allocator: Allocator,
    /// Local index -> molecule atom.
    atoms: []AtomIdx,
    /// Local edge index -> molecule bond, and its local endpoints.
    edges: []BondIdx,
    ends: [][2]u32,
    /// Local adjacency in CSR form: (neighbour, edge) pairs.
    adj_start: []u32,
    adj: [][2]u32,
    words: usize,

    fn deinit(self: *System) void {
        self.allocator.free(self.atoms);
        self.allocator.free(self.edges);
        self.allocator.free(self.ends);
        self.allocator.free(self.adj_start);
        self.allocator.free(self.adj);
    }
};

const Candidate = struct {
    size: u32,
    /// Offset of this candidate's bitset in the shared word pool.
    offset: usize,
};

fn lowestBit(words: []const u64) ?usize {
    for (words, 0..) |w, i| {
        if (w != 0) return i * 64 + @ctz(w);
    }
    return null;
}

fn testBit(words: []const u64, bit: usize) bool {
    return (words[bit / 64] >> @intCast(bit % 64)) & 1 == 1;
}

fn xorInto(dst: []u64, src: []const u64) void {
    for (dst, src) |*d, s| d.* ^= s;
}

const BitsetContext = struct {
    pool: *const std.ArrayList(u64),
    words: usize,

    pub fn hash(self: BitsetContext, offset: usize) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(self.pool.items[offset..][0..self.words]));
    }

    pub fn eql(self: BitsetContext, a: usize, b: usize) bool {
        return std.mem.eql(u64, self.pool.items[a..][0..self.words], self.pool.items[b..][0..self.words]);
    }
};

const Output = struct {
    atom_rings: std.ArrayList([]AtomIdx) = .empty,
    bond_rings: std.ArrayList([]BondIdx) = .empty,
    in_sssr: std.ArrayList(bool) = .empty,

    fn deinit(self: *Output, allocator: Allocator) void {
        for (self.atom_rings.items) |r| allocator.free(r);
        for (self.bond_rings.items) |r| allocator.free(r);
        self.atom_rings.deinit(allocator);
        self.bond_rings.deinit(allocator);
        self.in_sssr.deinit(allocator);
    }
};

/// Turns an edge bitset describing a simple cycle into ordered atom and bond
/// lists and appends it to `out`. `first_edge` is its lowest edge.
fn emitRing(allocator: Allocator, sys: *const System, bits: []const u64, first_edge: usize, size: u32, sssr: bool, out: *Output) Allocator.Error!void {
    const atoms = try allocator.alloc(AtomIdx, size);
    errdefer allocator.free(atoms);
    const bonds = try allocator.alloc(BondIdx, size);
    errdefer allocator.free(bonds);

    const start = sys.ends[first_edge][0];
    var cur = start;
    var prev_edge: usize = std.math.maxInt(usize);
    for (0..size) |i| {
        atoms[i] = sys.atoms[cur];
        // Follow the cycle edge at `cur` that we did not arrive by.
        var next_edge: usize = undefined;
        var next_atom: u32 = undefined;
        var found = false;
        for (sys.adj[sys.adj_start[cur]..sys.adj_start[cur + 1]]) |pair| {
            const e = pair[1];
            if (e == prev_edge or !testBit(bits, e)) continue;
            next_edge = e;
            next_atom = pair[0];
            found = true;
            break;
        }
        std.debug.assert(found);
        bonds[i] = sys.edges[next_edge];
        prev_edge = next_edge;
        cur = next_atom;
    }
    std.debug.assert(cur == start);

    try out.atom_rings.ensureUnusedCapacity(allocator, 1);
    try out.bond_rings.ensureUnusedCapacity(allocator, 1);
    try out.in_sssr.ensureUnusedCapacity(allocator, 1);
    out.atom_rings.appendAssumeCapacity(atoms);
    out.bond_rings.appendAssumeCapacity(bonds);
    out.in_sssr.appendAssumeCapacity(sssr);
}

fn processSystem(allocator: Allocator, sys: *const System, out: *Output) Allocator.Error!void {
    const nv = sys.atoms.len;
    const ne = sys.edges.len;
    const words = sys.words;
    const rank_target = ne - nv + 1;

    var pool: std.ArrayList(u64) = .empty;
    defer pool.deinit(allocator);
    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(allocator);
    var seen: std.HashMapUnmanaged(usize, void, BitsetContext, std.hash_map.default_max_load_percentage) = .empty;
    defer seen.deinit(allocator);
    const ctx: BitsetContext = .{ .pool = &pool, .words = words };

    // Horton candidates: one breadth-first tree per vertex, one cycle per
    // non-tree edge whose endpoints hang off different children of the root.
    const none = std.math.maxInt(u32);
    const dist = try allocator.alloc(u32, nv);
    defer allocator.free(dist);
    const parent_edge = try allocator.alloc(u32, nv);
    defer allocator.free(parent_edge);
    const parent = try allocator.alloc(u32, nv);
    defer allocator.free(parent);
    const branch = try allocator.alloc(u32, nv);
    defer allocator.free(branch);
    const queue = try allocator.alloc(u32, nv);
    defer allocator.free(queue);

    for (0..nv) |root_usize| {
        const root: u32 = @intCast(root_usize);
        @memset(dist, none);
        dist[root] = 0;
        parent_edge[root] = none;
        parent[root] = none;
        branch[root] = none;
        var head: usize = 0;
        var tail: usize = 0;
        queue[tail] = root;
        tail += 1;
        while (head < tail) : (head += 1) {
            const v = queue[head];
            for (sys.adj[sys.adj_start[v]..sys.adj_start[v + 1]]) |pair| {
                const w = pair[0];
                if (dist[w] != none) continue;
                dist[w] = dist[v] + 1;
                parent[w] = v;
                parent_edge[w] = pair[1];
                branch[w] = if (v == root) w else branch[v];
                queue[tail] = w;
                tail += 1;
            }
        }
        for (sys.ends, 0..) |ends, e| {
            const x = ends[0];
            const y = ends[1];
            if (x == root or y == root) continue;
            if (parent_edge[x] == e or parent_edge[y] == e) continue;
            if (branch[x] == branch[y]) continue;

            const offset = pool.items.len;
            try pool.appendNTimes(allocator, 0, words);
            const bits = pool.items[offset..][0..words];
            bits[e / 64] |= @as(u64, 1) << @intCast(e % 64);
            for ([_]u32{ x, y }) |leaf| {
                var v = leaf;
                while (v != root) : (v = parent[v]) {
                    const pe = parent_edge[v];
                    bits[pe / 64] |= @as(u64, 1) << @intCast(pe % 64);
                }
            }
            const gop = try seen.getOrPutContext(allocator, offset, ctx);
            if (gop.found_existing) {
                pool.shrinkRetainingCapacity(offset);
            } else {
                try cands.append(allocator, .{ .size = dist[x] + dist[y] + 1, .offset = offset });
            }
        }
    }

    // Smallest first; ties broken by bit pattern so the result does not
    // depend on hash map or traversal order.
    const SortCtx = struct {
        pool: []const u64,
        words: usize,
        fn lessThan(c: @This(), a: Candidate, b: Candidate) bool {
            if (a.size != b.size) return a.size < b.size;
            return std.mem.order(u64, c.pool[a.offset..][0..c.words], c.pool[b.offset..][0..c.words]) == .lt;
        }
    };
    std.mem.sort(Candidate, cands.items, SortCtx{ .pool = pool.items, .words = words }, SortCtx.lessThan);

    // Gaussian elimination. Basis rows are stored in insertion order and each
    // is reduced against all earlier rows, so reducing against a prefix of the
    // rows is the same as eliminating against only those rows.
    var basis: std.ArrayList(u64) = .empty;
    defer basis.deinit(allocator);
    var pivots: std.ArrayList(usize) = .empty;
    defer pivots.deinit(allocator);
    const scratch = try allocator.alloc(u64, words);
    defer allocator.free(scratch);

    var i: usize = 0;
    while (i < cands.items.len) {
        // Rows from strictly smaller rings are final for this size class.
        const rows_smaller = pivots.items.len;
        if (rows_smaller == rank_target) break;
        const size = cands.items[i].size;
        while (i < cands.items.len and cands.items[i].size == size) : (i += 1) {
            const bits = pool.items[cands.items[i].offset..][0..words];
            @memcpy(scratch, bits);
            for (0..rows_smaller) |r| {
                if (testBit(scratch, pivots.items[r])) xorInto(scratch, basis.items[r * words ..][0..words]);
            }
            // Dependent on strictly smaller rings: not relevant.
            if (lowestBit(scratch) == null) continue;
            for (rows_smaller..pivots.items.len) |r| {
                if (testBit(scratch, pivots.items[r])) xorInto(scratch, basis.items[r * words ..][0..words]);
            }
            const pivot = lowestBit(scratch);
            if (pivot) |p| {
                try basis.appendSlice(allocator, scratch);
                try pivots.append(allocator, p);
            }
            try emitRing(allocator, sys, bits, lowestBit(bits).?, size, pivot != null, out);
        }
    }
    std.debug.assert(pivots.items.len == rank_target);
}

/// A ring system small enough to keep every candidate as a bitset goes
/// through `processSystem`: up to this many words of candidates.
const max_dense_words = 1 << 14;

/// Upper bound on the steps spent on one large ring system (a few seconds),
/// and on the numbers kept for it: candidate records, candidate edges,
/// basis entries and the atoms and bonds of the rings reported.
const max_system_work: u64 = 1 << 30;
const max_system_entries: usize = 1 << 25;

const Limits = struct {
    work: u64 = max_system_work,
    entries: usize = max_system_entries,
};

/// Order of two cycles given as ascending edge lists: that of their
/// bitsets compared word by word, as `processSystem` sorts them.
fn patternLessThan(a: []const u32, b: []const u32) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len or j < b.len) {
        const far = std.math.maxInt(u32);
        const word = @min(if (i < a.len) a[i] / 64 else far, if (j < b.len) b[j] / 64 else far);
        var wa: u64 = 0;
        while (i < a.len and a[i] / 64 == word) : (i += 1) wa |= @as(u64, 1) << @intCast(a[i] % 64);
        var wb: u64 = 0;
        while (j < b.len and b[j] / 64 == word) : (j += 1) wb |= @as(u64, 1) << @intCast(b[j] % 64);
        if (wa != wb) return wa < wb;
    }
    return false;
}

const EdgeListContext = struct {
    pool: *const std.ArrayList(u32),
    len: usize,

    pub fn hash(self: EdgeListContext, offset: u32) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(self.pool.items[offset..][0..self.len]));
    }

    pub fn eql(self: EdgeListContext, a: u32, b: u32) bool {
        return std.mem.eql(u32, self.pool.items[a..][0..self.len], self.pool.items[b..][0..self.len]);
    }
};

/// The candidate that `edge` closes in the breadth-first tree of `root`.
const Closure = struct {
    size: u32,
    root: u32,
    edge: u32,

    fn lessThan(_: void, a: Closure, b: Closure) bool {
        if (a.size != b.size) return a.size < b.size;
        if (a.root != b.root) return a.root < b.root;
        return a.edge < b.edge;
    }
};

/// Ring perception for one large ring system; see the module documentation.
const LargeSystem = struct {
    allocator: Allocator,
    sys: *const System,
    out: *Output,
    limits: Limits,
    work: u64 = 0,
    /// Atoms and bonds in the rings reported so far.
    reported: usize = 0,

    // Breadth-first tree of the current root. Entries are valid for the
    // atoms in `queue[0..n_visited]`; `dist` is `none` everywhere else.
    dist: []u32,
    parent: []u32,
    parent_edge: []u32,
    branch: []u32,
    queue: []u32,
    n_visited: usize = 0,
    /// Atom -> sum of `edge_tag` / `witness` over its path to the root.
    tag_to_root: []Tag,
    witness_to_root: []u64,

    /// A fixed pseudo-random number per edge. The sum over the edges of a
    /// cycle identifies it, so that a cycle met from each of its atoms is
    /// only built once. (Two cycles sharing a sum would be taken for one;
    /// with 128 bits that does not happen.)
    edge_tag: []Tag,
    /// Up to 64 edge sets, one per bit, that every row of the basis meets
    /// in an even number of edges and that between them tell apart
    /// everything outside the span of the rows: a cycle is in the span iff
    /// it meets all of them evenly. Only kept while `filtering`.
    witness: []u64,
    filtering: bool = false,

    /// Basis of the cycles found so far in echelon form: each row is an
    /// ascending edge list whose first edge is the pivot of no other row.
    row_start: std.ArrayList(u32) = .empty,
    row_edges: std.ArrayList(u32) = .empty,
    /// Edge -> row it is the pivot of.
    pivot_row: []u32,
    /// The vector being reduced. Zero outside `lo_word..hi_word`, and all
    /// zero between candidates.
    vector: []u64,
    lo_word: usize = 0,
    hi_word: usize = 0,
    /// Edges of the ring being written out; all zero in between.
    ring_bits: []u64,

    const none = std.math.maxInt(u32);
    const Tag = [2]u64;

    fn kept(self: *const LargeSystem) usize {
        return self.row_edges.items.len + self.reported;
    }

    fn rank(self: *const LargeSystem) usize {
        return self.row_start.items.len;
    }

    /// Breadth-first search from `root` down to `depth`.
    fn search(self: *LargeSystem, root: u32, depth: u32) void {
        const sys = self.sys;
        self.dist[root] = 0;
        self.parent[root] = none;
        self.parent_edge[root] = none;
        self.branch[root] = none;
        self.tag_to_root[root] = .{ 0, 0 };
        self.witness_to_root[root] = 0;
        self.queue[0] = root;
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const v = self.queue[head];
            if (self.dist[v] == depth) break;
            for (sys.adj[sys.adj_start[v]..sys.adj_start[v + 1]]) |pair| {
                const w = pair[0];
                if (self.dist[w] != none) continue;
                self.dist[w] = self.dist[v] + 1;
                self.parent[w] = v;
                self.parent_edge[w] = pair[1];
                self.branch[w] = if (v == root) w else self.branch[v];
                const tag = self.edge_tag[pair[1]];
                self.tag_to_root[w] = .{ self.tag_to_root[v][0] ^ tag[0], self.tag_to_root[v][1] ^ tag[1] };
                self.witness_to_root[w] = self.witness_to_root[v] ^ self.witness[pair[1]];
                self.queue[tail] = w;
                tail += 1;
            }
        }
        self.n_visited = tail;
        self.work += tail;
    }

    fn forget(self: *LargeSystem) void {
        for (self.queue[0..self.n_visited]) |v| self.dist[v] = none;
        self.n_visited = 0;
    }

    /// Size of the candidate closed by edge `e` in the current tree, or
    /// null if `e` closes none.
    fn candidateSize(self: *const LargeSystem, root: u32, e: u32) ?u32 {
        const x = self.sys.ends[e][0];
        const y = self.sys.ends[e][1];
        if (self.dist[x] == none or self.dist[y] == none) return null;
        if (x == root or y == root) return null;
        if (self.parent_edge[x] == e or self.parent_edge[y] == e) return null;
        if (self.branch[x] == self.branch[y]) return null;
        return self.dist[x] + self.dist[y] + 1;
    }

    /// Whether the candidate closed by `e` is a sum of the rows the
    /// witnesses were made for. Only meaningful while `filtering`.
    fn inSpan(self: *const LargeSystem, e: u32) bool {
        const ends = self.sys.ends[e];
        return self.witness_to_root[ends[0]] ^ self.witness_to_root[ends[1]] ^ self.witness[e] == 0;
    }

    fn cycleTag(self: *const LargeSystem, e: u32) u128 {
        const ends = self.sys.ends[e];
        const x = self.tag_to_root[ends[0]];
        const y = self.tag_to_root[ends[1]];
        const t = self.edge_tag[e];
        return (@as(u128, x[0] ^ y[0] ^ t[0]) << 64) | (x[1] ^ y[1] ^ t[1]);
    }

    /// Makes the witnesses for the current rows, if few enough will do.
    fn updateWitnesses(self: *LargeSystem, rank_target: usize) void {
        const sys = self.sys;
        const ne = sys.edges.len;
        self.filtering = false;
        @memset(self.witness, 0);
        const open = rank_target - self.rank();
        if (self.rank() == 0 or open > 64) return;

        // Without the pivot edges the system is still connected (each can
        // be replaced by the rest of its row, which lies above it). Take a
        // spanning tree there; `open` edges are left over, one per witness.
        const in_tree = self.ring_bits;
        self.dist[0] = 0;
        self.queue[0] = 0;
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const v = self.queue[head];
            for (sys.adj[sys.adj_start[v]..sys.adj_start[v + 1]]) |pair| {
                if (self.dist[pair[0]] != none or self.pivot_row[pair[1]] != none) continue;
                self.dist[pair[0]] = 0;
                in_tree[pair[1] / 64] |= @as(u64, 1) << @intCast(pair[1] % 64);
                self.queue[tail] = pair[0];
                tail += 1;
            }
        }
        std.debug.assert(tail == sys.atoms.len);
        self.n_visited = tail;
        self.forget();
        var n_free: u6 = 0;
        for (0..ne) |e| {
            if (self.pivot_row[e] != none or testBit(in_tree, e)) continue;
            self.witness[e] = @as(u64, 1) << n_free;
            n_free +%= 1;
        }
        @memset(in_tree, 0);
        // A row has to meet every witness evenly, which settles the pivot
        // edge once the edges above it are settled.
        var e = ne;
        while (e > 0) {
            e -= 1;
            const r = self.pivot_row[e];
            if (r == none) continue;
            var sum: u64 = 0;
            for (self.row(r)[1..]) |other| sum ^= self.witness[other];
            self.witness[e] = sum;
        }
        self.work += 2 * ne + self.row_edges.items.len;
        self.filtering = true;
    }

    fn lowest(self: *LargeSystem) ?u32 {
        while (self.lo_word <= self.hi_word) : (self.lo_word += 1) {
            const w = self.vector[self.lo_word];
            if (w != 0) return @intCast(self.lo_word * 64 + @ctz(w));
            self.work += 1;
        }
        return null;
    }

    fn addEdges(self: *LargeSystem, edges: []const u32) void {
        for (edges) |e| self.vector[e / 64] ^= @as(u64, 1) << @intCast(e % 64);
        self.hi_word = @max(self.hi_word, edges[edges.len - 1] / 64);
        self.work += edges.len;
    }

    fn row(self: *const LargeSystem, r: usize) []const u32 {
        const starts = self.row_start.items;
        const end = if (r + 1 < starts.len) starts[r + 1] else self.row_edges.items.len;
        return self.row_edges.items[starts[r]..end];
    }

    const Verdict = struct {
        /// Not a sum of smaller rings.
        relevant: bool,
        /// Not a sum of the rings before it either: part of the SSSR.
        independent: bool,
    };

    /// Tests a candidate against the basis, whose first `n_smaller` rows
    /// come from smaller rings. An independent candidate joins the basis.
    fn reduce(self: *LargeSystem, edges: []const u32, n_smaller: usize) Allocator.Error!Verdict {
        self.lo_word = edges[0] / 64;
        self.hi_word = self.lo_word;
        self.addEdges(edges);
        // In an echelon basis a vector is reduced from its lowest edge up,
        // and it is outside the span once that edge is nobody's pivot.
        while (true) {
            const q = self.lowest() orelse return .{ .relevant = false, .independent = false };
            const r = self.pivot_row[q];
            if (r == none or r >= n_smaller) break;
            self.addEdges(self.row(r));
        }
        while (true) {
            const q = self.lowest() orelse return .{ .relevant = true, .independent = false };
            const r = self.pivot_row[q];
            if (r == none) break;
            self.addEdges(self.row(r));
        }
        // What is left becomes a row; the vector is cleared on the way.
        const start: u32 = @intCast(self.row_edges.items.len);
        errdefer {
            self.row_edges.shrinkRetainingCapacity(start);
            @memset(self.vector[self.lo_word .. self.hi_word + 1], 0);
        }
        try self.row_start.ensureUnusedCapacity(self.allocator, 1);
        for (self.lo_word..self.hi_word + 1) |wi| {
            var w = self.vector[wi];
            while (w != 0) : (w &= w - 1) {
                try self.row_edges.append(self.allocator, @intCast(wi * 64 + @ctz(w)));
            }
            self.vector[wi] = 0;
        }
        self.work += self.hi_word + 1 - self.lo_word;
        self.pivot_row[self.row_edges.items[start]] = @intCast(self.row_start.items.len);
        self.row_start.appendAssumeCapacity(start);
        return .{ .relevant = true, .independent = true };
    }

    /// Drops the rings reported from index `n_rings` on.
    fn discardRings(self: *LargeSystem, n_rings: usize) void {
        const out = self.out;
        for (out.atom_rings.items[n_rings..]) |r| self.allocator.free(r);
        for (out.bond_rings.items[n_rings..]) |r| self.allocator.free(r);
        out.atom_rings.shrinkRetainingCapacity(n_rings);
        out.bond_rings.shrinkRetainingCapacity(n_rings);
        out.in_sssr.shrinkRetainingCapacity(n_rings);
    }

    /// Returns false when the system was cut off.
    fn run(self: *LargeSystem) Allocator.Error!bool {
        const allocator = self.allocator;
        const sys = self.sys;
        const nv: u32 = @intCast(sys.atoms.len);
        const rank_target = sys.edges.len - sys.atoms.len + 1;

        var found: std.ArrayList(Closure) = .empty;
        defer found.deinit(allocator);
        var lists: std.ArrayList(u32) = .empty;
        defer lists.deinit(allocator);
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(allocator);
        var seen: std.HashMapUnmanaged(u32, void, EdgeListContext, std.hash_map.default_max_load_percentage) = .empty;
        defer seen.deinit(allocator);
        var seen_tags: std.AutoHashMapUnmanaged(u128, void) = .empty;
        defer seen_tags.deinit(allocator);

        // Ring sizes are taken in growing ranges; the search depth, and
        // with it the cost, follows the upper end of the range.
        var done: u32 = 2;
        var limit: u32 = 8;
        while (self.rank() < rank_target and done < nv) {
            limit = @min(limit, nv);
            found.clearRetainingCapacity();
            seen_tags.clearRetainingCapacity();
            self.updateWitnesses(rank_target);
            for (0..nv) |root_usize| {
                const root: u32 = @intCast(root_usize);
                self.search(root, limit / 2);
                for (self.queue[0..self.n_visited]) |v| {
                    for (sys.adj[sys.adj_start[v]..sys.adj_start[v + 1]]) |pair| {
                        const e = pair[1];
                        if (sys.ends[e][0] != v) continue;
                        const size = self.candidateSize(root, e) orelse continue;
                        if (size <= done or size > limit) continue;
                        if (self.filtering and self.inSpan(e)) continue;
                        const gop = try seen_tags.getOrPut(allocator, self.cycleTag(e));
                        if (gop.found_existing) continue;
                        try found.append(allocator, .{ .size = size, .root = root, .edge = e });
                    }
                    self.work += sys.adj_start[v + 1] - sys.adj_start[v];
                }
                self.forget();
                if (self.work > self.limits.work or found.items.len * 3 + self.kept() > self.limits.entries) return false;
            }
            std.mem.sortUnstable(Closure, found.items, {}, Closure.lessThan);

            var i: usize = 0;
            while (i < found.items.len) {
                const n_smaller = self.rank();
                if (n_smaller == rank_target) return true;
                const size = found.items[i].size;
                const n_rings_before = self.out.atom_rings.items.len;

                // Edge lists of the candidates of this size, each once.
                lists.clearRetainingCapacity();
                seen.clearRetainingCapacity();
                const ctx: EdgeListContext = .{ .pool = &lists, .len = size };
                while (i < found.items.len and found.items[i].size == size) {
                    const root = found.items[i].root;
                    self.search(root, size / 2);
                    while (i < found.items.len and found.items[i].size == size and found.items[i].root == root) : (i += 1) {
                        const e = found.items[i].edge;
                        const offset: u32 = @intCast(lists.items.len);
                        try lists.ensureUnusedCapacity(allocator, size);
                        lists.appendAssumeCapacity(e);
                        for (sys.ends[e]) |leaf| {
                            var v = leaf;
                            while (v != root) : (v = self.parent[v]) lists.appendAssumeCapacity(self.parent_edge[v]);
                        }
                        std.mem.sortUnstable(u32, lists.items[offset..], {}, std.sort.asc(u32));
                        self.work += size;
                        const gop = try seen.getOrPutContext(allocator, offset, ctx);
                        if (gop.found_existing) lists.shrinkRetainingCapacity(offset);
                    }
                    self.forget();
                    if (self.work > self.limits.work or lists.items.len + self.kept() > self.limits.entries) return false;
                }

                order.clearRetainingCapacity();
                const n_cands = lists.items.len / size;
                try order.ensureTotalCapacity(allocator, n_cands);
                for (0..n_cands) |k| order.appendAssumeCapacity(@intCast(k * size));
                const SortCtx = struct {
                    pool: []const u32,
                    len: usize,
                    fn lessThan(c: @This(), a: u32, b: u32) bool {
                        return patternLessThan(c.pool[a..][0..c.len], c.pool[b..][0..c.len]);
                    }
                };
                std.mem.sortUnstable(u32, order.items, SortCtx{ .pool = lists.items, .len = size }, SortCtx.lessThan);

                for (order.items) |offset| {
                    const edges = lists.items[offset..][0..size];
                    const verdict = try self.reduce(edges, n_smaller);
                    if (self.work > self.limits.work or lists.items.len + self.kept() > self.limits.entries) {
                        // A size is reported in full or not at all.
                        self.discardRings(n_rings_before);
                        return false;
                    }
                    if (!verdict.relevant) continue;
                    self.reported += 2 * size;
                    for (edges) |e| self.ring_bits[e / 64] |= @as(u64, 1) << @intCast(e % 64);
                    const emitted = emitRing(allocator, sys, self.ring_bits, edges[0], size, verdict.independent, self.out);
                    for (edges) |e| self.ring_bits[e / 64] = 0;
                    try emitted;
                }
            }
            done = limit;
            // A wide range makes many candidates that are never looked at
            // if the search ends early; with the filter on they are cheap.
            limit = if (self.filtering) limit * 2 else @max(limit + 2, limit + limit / 4);
        }
        std.debug.assert(self.rank() == rank_target);
        return true;
    }
};

/// Returns false when the system was cut off.
fn processLargeSystem(allocator: Allocator, sys: *const System, limits: Limits, out: *Output) Allocator.Error!bool {
    const nv = sys.atoms.len;
    const ne = sys.edges.len;
    const u32_buf = try allocator.alloc(u32, 5 * nv + ne);
    defer allocator.free(u32_buf);
    const u64_buf = try allocator.alloc(u64, 2 * sys.words + nv + ne);
    defer allocator.free(u64_buf);
    @memset(u64_buf, 0);
    const tags = try allocator.alloc(LargeSystem.Tag, nv + ne);
    defer allocator.free(tags);
    var prng = std.Random.SplitMix64.init(0x7a63_6865_6d21);
    for (tags[nv..]) |*t| t.* = .{ prng.next(), prng.next() };
    var large: LargeSystem = .{
        .allocator = allocator,
        .sys = sys,
        .out = out,
        .limits = limits,
        .dist = u32_buf[0..nv],
        .parent = u32_buf[nv .. 2 * nv],
        .parent_edge = u32_buf[2 * nv .. 3 * nv],
        .branch = u32_buf[3 * nv .. 4 * nv],
        .queue = u32_buf[4 * nv .. 5 * nv],
        .pivot_row = u32_buf[5 * nv ..],
        .vector = u64_buf[0..sys.words],
        .ring_bits = u64_buf[sys.words .. 2 * sys.words],
        .witness_to_root = u64_buf[2 * sys.words ..][0..nv],
        .witness = u64_buf[2 * sys.words + nv ..],
        .tag_to_root = tags[0..nv],
        .edge_tag = tags[nv..],
    };
    defer large.row_start.deinit(allocator);
    defer large.row_edges.deinit(allocator);
    @memset(large.dist, LargeSystem.none);
    @memset(large.pivot_row, LargeSystem.none);
    return large.run();
}

/// A ring system with one ring more than a tree is that ring.
fn processSingleRing(allocator: Allocator, sys: *const System, out: *Output) Allocator.Error!void {
    const bits = try allocator.alloc(u64, sys.words);
    defer allocator.free(bits);
    @memset(bits, std.math.maxInt(u64));
    try emitRing(allocator, sys, bits, 0, @intCast(sys.edges.len), true, out);
}

/// Perceives rings in `mol`.
pub fn find(allocator: Allocator, mol: *const Mol) Allocator.Error!RingInfo {
    return findWith(allocator, mol, .by_size, .{});
}

/// Which of the two equivalent methods handles a ring system.
const Method = enum { by_size, dense, large };

fn findWith(allocator: Allocator, mol: *const Mol, method: Method, limits: Limits) Allocator.Error!RingInfo {
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();

    const bond_in_ring = try allocator.alloc(bool, n_bonds);
    errdefer allocator.free(bond_in_ring);
    try findRingBonds(allocator, mol, bond_in_ring);

    var out: Output = .{};
    errdefer out.deinit(allocator);
    var truncated = false;

    // Label connected ring systems.
    const none = std.math.maxInt(u32);
    const local = try allocator.alloc(u32, n_atoms);
    defer allocator.free(local);
    @memset(local, none);
    const visited = try allocator.alloc(bool, n_atoms);
    defer allocator.free(visited);
    @memset(visited, false);
    const edge_local = try allocator.alloc(u32, n_bonds);
    defer allocator.free(edge_local);

    var members: std.ArrayList(AtomIdx) = .empty;
    defer members.deinit(allocator);
    var edges: std.ArrayList(BondIdx) = .empty;
    defer edges.deinit(allocator);

    for (0..n_atoms) |seed| {
        if (visited[seed]) continue;
        var has_ring_bond = false;
        for (mol.bondsOf(@intCast(seed))) |bi| has_ring_bond = has_ring_bond or bond_in_ring[bi];
        if (!has_ring_bond) continue;

        // Flood fill over ring bonds.
        members.clearRetainingCapacity();
        edges.clearRetainingCapacity();
        visited[seed] = true;
        try members.append(allocator, @intCast(seed));
        var head: usize = 0;
        while (head < members.items.len) : (head += 1) {
            const a = members.items[head];
            for (mol.bondsOf(a)) |bi| {
                if (!bond_in_ring[bi]) continue;
                const nbr = mol.neighbor(a, bi);
                // Record each bond once, from its lower-visited end.
                if (!visited[nbr]) {
                    visited[nbr] = true;
                    try members.append(allocator, nbr);
                }
            }
        }
        // Sort for determinism independent of traversal order.
        std.mem.sort(AtomIdx, members.items, {}, std.sort.asc(AtomIdx));
        for (members.items, 0..) |a, li| local[a] = @intCast(li);
        for (members.items) |a| {
            for (mol.bondsOf(a)) |bi| {
                if (!bond_in_ring[bi]) continue;
                if (mol.bonds.items[bi].begin == a) try edges.append(allocator, bi);
            }
        }
        std.mem.sort(BondIdx, edges.items, {}, std.sort.asc(BondIdx));

        var sys: System = .{
            .allocator = allocator,
            .atoms = try allocator.dupe(AtomIdx, members.items),
            .edges = &.{},
            .ends = &.{},
            .adj_start = &.{},
            .adj = &.{},
            .words = (edges.items.len + 63) / 64,
        };
        defer sys.deinit();
        sys.edges = try allocator.dupe(BondIdx, edges.items);
        sys.ends = try allocator.alloc([2]u32, edges.items.len);
        sys.adj_start = try allocator.alloc(u32, members.items.len + 1);
        sys.adj = try allocator.alloc([2]u32, edges.items.len * 2);

        @memset(sys.adj_start, 0);
        for (sys.edges, 0..) |bi, e| {
            const b = mol.bonds.items[bi];
            sys.ends[e] = .{ local[b.begin], local[b.end] };
            edge_local[bi] = @intCast(e);
            sys.adj_start[local[b.begin] + 1] += 1;
            sys.adj_start[local[b.end] + 1] += 1;
        }
        for (1..sys.adj_start.len) |k| sys.adj_start[k] += sys.adj_start[k - 1];
        const fill = try allocator.dupe(u32, sys.adj_start[0..members.items.len]);
        defer allocator.free(fill);
        for (sys.ends, 0..) |ends, e| {
            sys.adj[fill[ends[0]]] = .{ ends[1], @intCast(e) };
            fill[ends[0]] += 1;
            sys.adj[fill[ends[1]]] = .{ ends[0], @intCast(e) };
            fill[ends[1]] += 1;
        }

        const rank_target = sys.edges.len - sys.atoms.len + 1;
        const dense = switch (method) {
            .by_size => sys.atoms.len * rank_target * sys.words <= max_dense_words,
            .dense => true,
            .large => false,
        };
        if (rank_target == 1 and method == .by_size) {
            try processSingleRing(allocator, &sys, &out);
        } else if (dense) {
            try processSystem(allocator, &sys, &out);
        } else if (!try processLargeSystem(allocator, &sys, limits, &out)) {
            truncated = true;
        }
    }

    const atom_ring_count = try allocator.alloc(u16, n_atoms);
    errdefer allocator.free(atom_ring_count);
    const bond_ring_count = try allocator.alloc(u16, n_bonds);
    errdefer allocator.free(bond_ring_count);
    @memset(atom_ring_count, 0);
    @memset(bond_ring_count, 0);
    const atom_min_ring = try allocator.alloc(u32, n_atoms);
    errdefer allocator.free(atom_min_ring);
    const bond_min_ring = try allocator.alloc(u32, n_bonds);
    errdefer allocator.free(bond_min_ring);
    @memset(atom_min_ring, 0);
    @memset(bond_min_ring, 0);
    for (out.atom_rings.items) |ring| {
        const size: u32 = @intCast(ring.len);
        for (ring) |a| {
            atom_ring_count[a] +|= 1;
            if (atom_min_ring[a] == 0 or size < atom_min_ring[a]) atom_min_ring[a] = size;
        }
    }
    for (out.bond_rings.items) |ring| {
        const size: u32 = @intCast(ring.len);
        for (ring) |b| {
            bond_ring_count[b] +|= 1;
            if (bond_min_ring[b] == 0 or size < bond_min_ring[b]) bond_min_ring[b] = size;
        }
    }

    // Copy the three lists before giving any of them up: until the last
    // copy has succeeded the rings stay covered by `out.deinit`.
    const atom_rings = try allocator.dupe([]AtomIdx, out.atom_rings.items);
    errdefer allocator.free(atom_rings);
    const bond_rings = try allocator.dupe([]BondIdx, out.bond_rings.items);
    errdefer allocator.free(bond_rings);
    const in_sssr = try allocator.dupe(bool, out.in_sssr.items);
    out.atom_rings.clearAndFree(allocator);
    out.bond_rings.clearAndFree(allocator);
    out.in_sssr.clearAndFree(allocator);

    return .{
        .allocator = allocator,
        .atom_rings = atom_rings,
        .bond_rings = bond_rings,
        .in_sssr = in_sssr,
        .atom_ring_count = atom_ring_count,
        .bond_ring_count = bond_ring_count,
        .bond_in_ring = bond_in_ring,
        .atom_min_ring = atom_min_ring,
        .bond_min_ring = bond_min_ring,
        .truncated = truncated,
    };
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

fn expectRings(smiles: []const u8, n_rings: usize, n_sssr: usize, sizes: []const usize) !void {
    var m = try parseRaw(testing.allocator, smiles, null);
    defer m.deinit();
    var info = try find(testing.allocator, &m);
    defer info.deinit();
    try testing.expectEqual(n_rings, info.numRings());
    try testing.expectEqual(n_sssr, info.numSssr());
    var got: [64]usize = undefined;
    for (info.atom_rings, 0..) |r, i| got[i] = r.len;
    std.mem.sort(usize, got[0..info.numRings()], {}, std.sort.asc(usize));
    try testing.expectEqualSlices(usize, sizes, got[0..info.numRings()]);

    // Every ring must be a closed walk over existing bonds.
    for (info.atom_rings, info.bond_rings) |atoms, bonds| {
        for (atoms, bonds, 0..) |a, bi, i| {
            const next = atoms[(i + 1) % atoms.len];
            try testing.expectEqual(@as(?BondIdx, bi), m.bondBetween(a, next));
        }
    }
}

test "acyclic" {
    try expectRings("CCCC", 0, 0, &.{});
    try expectRings("", 0, 0, &.{});
}

test "simple and fused rings" {
    try expectRings("C1CCCCC1", 1, 1, &.{6});
    try expectRings("c1ccc2ccccc2c1", 2, 2, &.{ 6, 6 });
    try expectRings("C1CC1CC1CCCC1", 2, 2, &.{ 3, 5 });
    try expectRings("C1CCC2(CC1)CCCC2", 2, 2, &.{ 5, 6 });
}

test "bridged systems" {
    // Norbornane: the six-ring envelope is the sum of the two five-rings.
    try expectRings("C1CC2CCC1C2", 2, 2, &.{ 5, 5 });
    // Bicyclo[2.2.2]octane: three equivalent six-rings, any two form an SSSR.
    try expectRings("C1CC2CCC1CC2", 3, 2, &.{ 6, 6, 6 });
    // Adamantane: four six-rings, three in an SSSR.
    try expectRings("C1C2CC3CC1CC(C2)C3", 4, 3, &.{ 6, 6, 6, 6 });
}

test "cubane has six relevant rings" {
    try expectRings("C12C3C4C1C5C2C3C45", 6, 5, &.{ 4, 4, 4, 4, 4, 4 });
}

test "dative bonds do not close rings" {
    // Ethylenediamine chelate: five-membered ring only through the metal.
    try expectRings("C1C[NH2]->[Cu]<-[NH2]1", 0, 0, &.{});
    try expectRings("C1CC1[NH2]->[Cu]", 1, 1, &.{3});
}

test "ring membership" {
    var m = try parseRaw(testing.allocator, "CC1CC1C=C", null);
    defer m.deinit();
    var info = try find(testing.allocator, &m);
    defer info.deinit();
    try testing.expect(!info.isAtomInRing(0));
    try testing.expect(info.isAtomInRing(1));
    try testing.expect(!info.isBondInRing(0));
    try testing.expect(info.isBondInRing(1));
    try testing.expect(!info.isBondInRing(m.bondBetween(4, 5).?));
    try testing.expectEqual(@as(usize, 3), info.minAtomRingSize(2));
    try testing.expectEqual(@as(usize, 0), info.minAtomRingSize(0));
}

test "large macrocycle" {
    try expectRings("C1CCCCCCCCCCCCCCCCCCC1", 1, 1, &.{20});
}

/// Brick-wall drawing of a hexagonal lattice with `width` atoms per row,
/// rolled into a tube when `wrap` is set.
fn hexagonalLattice(allocator: Allocator, width: u32, height: u32, wrap: bool) !Mol {
    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (0..width * height) |_| _ = try m.addAtom(.{ .atomic_num = 6 });
    for (0..height) |j_usize| {
        const j: u32 = @intCast(j_usize);
        for (0..width) |i_usize| {
            const i: u32 = @intCast(i_usize);
            const a = j * width + i;
            if (i + 1 < width) {
                _ = try m.addBond(a, a + 1, .single);
            } else if (wrap) {
                _ = try m.addBond(a, j * width, .single);
            }
            if (j + 1 < height and (i + j) % 2 == 0) _ = try m.addBond(a, a + width, .single);
        }
    }
    return m;
}

fn expectSameRings(a: *const RingInfo, b: *const RingInfo) !void {
    try testing.expectEqual(a.numRings(), b.numRings());
    for (a.atom_rings, b.atom_rings) |x, y| try testing.expectEqualSlices(AtomIdx, x, y);
    for (a.bond_rings, b.bond_rings) |x, y| try testing.expectEqualSlices(BondIdx, x, y);
    try testing.expectEqualSlices(bool, a.in_sssr, b.in_sssr);
    try testing.expect(!a.truncated and !b.truncated);
}

fn expectMethodsAgree(m: *const Mol) !void {
    var dense = try findWith(testing.allocator, m, .dense, .{});
    defer dense.deinit();
    var large = try findWith(testing.allocator, m, .large, .{});
    defer large.deinit();
    var chosen = try find(testing.allocator, m);
    defer chosen.deinit();
    try expectSameRings(&dense, &large);
    try expectSameRings(&dense, &chosen);
}

test "both methods report the same rings" {
    const cases = [_][]const u8{
        "C1CC1",
        "C1CCCCCCCCCCCCCCCCCCC1",
        "c1ccc2ccccc2c1",
        "C1CC2CCC1C2",
        "C1CC2CCC1CC2",
        "C1C2CC3CC1CC(C2)C3",
        "C12C3C4C1C5C2C3C45",
        "C12C3C1C23",
        "C1CC12CC21CC12CC2",
        "c1ccc2cc3cc4cc5ccccc5cc4cc3cc2c1",
        "c1-9ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc-9cc1",
        "C1CC2CCC3CCC4CCC1C1C2C3C41",
        "C1C2C3C4C1C1C2C3C41",
        "C1CCC2(CC1)CCC1(CC2)CCCCC1",
        "C1CC2CCCC3CCCC(C1)C23.C1CC2CC1CC2.C1CCCCC1",
        "c12c3c4c5c1c1c6c7c2c2c8c3c3c9c4c4c%10c5c5c1c1c6c6c%11c7c2c2c7c8c3c3c8c9c4c4c9c%10c5c5c1c1c6c6c%11c2c2c7c3c3c8c4c4c9c5c1c1c6c2c3c41",
        "O1C2COC3COC4COC(C1)C1OCC(O2)C(O3)C(O4)O1",
    };
    for (cases) |smiles| {
        var m = try parseRaw(testing.allocator, smiles, null);
        defer m.deinit();
        try expectMethodsAgree(&m);
    }
    const lattices = [_]struct { u32, u32, bool }{
        .{ 6, 4, false }, .{ 9, 5, false }, .{ 6, 5, true }, .{ 10, 7, true }, .{ 16, 3, true }, .{ 4, 9, true },
    };
    for (lattices) |l| {
        var m = try hexagonalLattice(testing.allocator, l[0], l[1], l[2]);
        defer m.deinit();
        try expectMethodsAgree(&m);
    }
}

test "large fused systems take memory in proportion to their rings" {
    // A 24 x 60 tube: 1440 atoms, 708 hexagons and the rings around it.
    // Kept as bitsets, the candidates alone would take 280 MB.
    var tube = try hexagonalLattice(testing.allocator, 24, 60, true);
    defer tube.deinit();
    var info = try find(testing.allocator, &tube);
    defer info.deinit();
    try testing.expect(!info.truncated);
    try testing.expectEqual(@as(usize, 709), info.numSssr());
    var hexagons: usize = 0;
    for (info.atom_rings) |ring| hexagons += @intFromBool(ring.len == 6);
    try testing.expectEqual(@as(usize, 708), hexagons);
    for (0..tube.numAtoms()) |a| try testing.expectEqual(@as(usize, 6), info.minAtomRingSize(@intCast(a)));
}

test "a ring system over the limit is cut off at a ring size" {
    // A 300-gonal prism: 300 four-rings and the two 300-rings. Looking for
    // the latter means searching the whole system from every atom.
    const n = 300;
    var prism = Mol.init(testing.allocator);
    defer prism.deinit();
    for (0..2 * n) |_| _ = try prism.addAtom(.{ .atomic_num = 6 });
    for (0..n) |i_usize| {
        const i: u32 = @intCast(i_usize);
        _ = try prism.addBond(i, (i + 1) % n, .single);
        _ = try prism.addBond(n + i, n + (i + 1) % n, .single);
        _ = try prism.addBond(i, n + i, .single);
    }
    var full = try find(testing.allocator, &prism);
    defer full.deinit();
    try testing.expect(!full.truncated);
    try testing.expectEqual(@as(usize, n + 2), full.numRings());
    try testing.expectEqual(@as(usize, n + 1), full.numSssr());

    var cut = try findWith(testing.allocator, &prism, .by_size, .{ .work = 100_000 });
    defer cut.deinit();
    try testing.expect(cut.truncated);
    try testing.expectEqual(@as(usize, n), cut.numRings());
    for (cut.atom_rings) |ring| try testing.expectEqual(@as(usize, 4), ring.len);
    // Membership does not depend on the rings listed.
    for (0..prism.numBonds()) |b| try testing.expect(cut.isBondInRing(@intCast(b)));
}
