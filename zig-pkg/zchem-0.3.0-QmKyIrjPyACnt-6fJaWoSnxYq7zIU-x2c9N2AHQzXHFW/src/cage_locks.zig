//! Bridgehead configurations that small rings lock together.
//!
//! The two bridgeheads of a small bicycle cannot be inverted one at a time:
//! in bicyclo[2.2.1]heptane, adamantane or cubane each bridgehead points
//! out of the cage, and the configuration of one fixes that of the other.
//! Only two settings of all the bridgeheads of such a cage exist, the cage
//! and its mirror image. Stereo marks set one by one cannot express that:
//! of the 2^6 ways of marking the six CH atoms of a cubane carboxamide only
//! two describe a cube, and the other 62 are no molecule at all, yet each
//! looks like a distinct stereoisomer to a test that only flips marks.
//!
//! `find` collects these constraints from pairs of rings that share one
//! path of bonds (a bicycle, its three bridges being the shared path and
//! the rest of each ring), and from each ring with the shortest path
//! between two of its atoms outside it (`lockEars`: bicycles whose larger
//! rings are in no ring set). Its bridgeheads X and Y are locked when the
//! bicycle is small: every ring of it has at most eight atoms (in/out
//! isomers need larger rings, from bicyclo[4.4.4]tetradecane on), or, for
//! two rings fused at a bond, both have at most four atoms (trans-fused
//! bicyclo[3.2.0]heptane and bicyclo[4.1.0]heptane exist, so larger fused
//! rings are left alone). Locked bridgeheads point out of the bicycle, so
//! that, looking from the fourth neighbour of each, the three bridges run
//! the opposite way round at X from the way they run at Y (for two fused
//! rings this is the cis fusion).
//!
//! Each atom that can be a tetrahedral centre (four positions) has a
//! variable: 1 when its configuration would be `cw` in its own neighbour
//! order. A constraint fixes the sum of two variables modulo 2; atoms joined
//! by constraints form a component whose variables are all fixed relative
//! to one of them. Constraints are facts of geometry, not of the atom
//! order, so the components and the offsets mean the same for any order.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const rings_mod = @import("rings.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const RingInfo = rings_mod.RingInfo;

pub const none = std.math.maxInt(u32);

/// Rings larger than this play no part in a lock.
const max_ring = 8;

/// Components of locked bridgeheads; see the module documentation.
pub const Locks = struct {
    allocator: Allocator,
    /// Component of each atom, `none` when it is in none.
    component: []u32,
    /// Each atom's variable relative to the first member of its component.
    offset: []u1,
    /// Members of each component, in atom order.
    members: [][]AtomIdx,
    /// Whether the constraints of each component agree with one another.
    /// They do for any real molecule; a component where they do not is
    /// left alone.
    sound: []bool,

    pub fn deinit(self: *Locks) void {
        for (self.members) |m| self.allocator.free(m);
        self.allocator.free(self.members);
        self.allocator.free(self.component);
        self.allocator.free(self.offset);
        self.allocator.free(self.sound);
        self.* = undefined;
    }

    pub fn numComponents(self: *const Locks) usize {
        return self.members.len;
    }

    /// The value of component `c` that the marks of its members give, or
    /// `.unmarked` when none has a mark, or `.contradictory` when the marks
    /// disagree (no cage could have them all) or the component is not sound.
    pub fn markedValue(self: *const Locks, mol: *const Mol, c: u32) Value {
        if (!self.sound[c]) return .contradictory;
        var value: ?u1 = null;
        for (self.members[c]) |a| {
            const v = variable(mol.atoms.items[a].chiral_tag) orelse continue;
            const root_value = v ^ self.offset[a];
            if (value) |x| {
                if (x != root_value) return .contradictory;
            } else value = root_value;
        }
        return if (value) |x| .{ .value = x } else .unmarked;
    }

    /// Leaves out every component when the molecule has an OR or AND stereo
    /// group; its marks are then judged one by one, as without cages.
    /// Such a group stands for two settings of its members, and the
    /// canonical CXSMILES writer may write either. The test of a cage sees
    /// only the setting written: with a member of the group in the cage,
    /// inverting the group inverts some of the cage's bridgeheads and not
    /// the others, which no cage can do; with the group elsewhere (the
    /// imide hydrogens next to a norbornene cage), the cage can say nothing
    /// in one setting and something in the other. Either way the result
    /// would depend on the setting written, and so on the atom order.
    pub fn leaveOutGrouped(self: *Locks, mol: *const Mol) void {
        for (mol.stereo_groups.items) |g| {
            if (g.kind == .absolute) continue;
            @memset(self.sound, false);
            return;
        }
    }

    /// The tag atom `a` of component `c` has when the component's first
    /// member has variable `root_value`.
    pub fn tagFor(self: *const Locks, a: AtomIdx, root_value: u1) mol_mod.ChiralTag {
        return if (root_value ^ self.offset[a] == 1) .cw else .ccw;
    }
};

pub const Value = union(enum) {
    unmarked,
    contradictory,
    value: u1,
};

/// The variable of a mark: 1 for `cw`, 0 for `ccw`.
pub fn variable(tag: mol_mod.ChiralTag) ?u1 {
    return switch (tag) {
        .none => null,
        .ccw => 0,
        .cw => 1,
    };
}

const h_slot: i64 = -1;
const lone_pair_slot: i64 = -2;

/// The four positions of `atom` in the order its chirality tag refers to:
/// neighbours in bond order, then a hydrogen, then a lone pair. Null
/// unless there are exactly four.
fn slots(mol: *const Mol, atom: AtomIdx) ?[4]i64 {
    const a = mol.atoms.items[atom];
    const bonds = mol.bondsOf(atom);
    if (bonds.len > 4 or a.totalHs() > 1) return null;
    var out: [4]i64 = undefined;
    var n: usize = 0;
    for (bonds) |bi| {
        out[n] = mol.neighbor(atom, bi);
        n += 1;
    }
    if (n < 4 and a.totalHs() > 0) {
        out[n] = h_slot;
        n += 1;
    }
    if (n < 4) {
        out[n] = lone_pair_slot;
        n += 1;
    }
    if (n != 4) return null;
    return out;
}

/// Parity of the permutation that takes `atom`'s own position order to
/// (fourth position, p, q, r), where p, q and r are neighbours.
fn bridgeParity(mol: *const Mol, atom: AtomIdx, p: AtomIdx, q: AtomIdx, r: AtomIdx) ?u1 {
    const s = slots(mol, atom) orelse return null;
    var pos: [4]usize = undefined;
    var found: usize = 0;
    for (s, 0..) |slot, k| {
        if (slot == p) {
            pos[1] = k;
        } else if (slot == q) {
            pos[2] = k;
        } else if (slot == r) {
            pos[3] = k;
        } else {
            pos[0] = k;
            continue;
        }
        found += 1;
    }
    if (found != 3) return null;
    var inversions: usize = 0;
    for (0..4) |i| {
        for (i + 1..4) |j| {
            if (pos[i] > pos[j]) inversions += 1;
        }
    }
    return @intCast(inversions % 2);
}

/// Whether a bicycle with bridges of `lens` bonds locks its bridgeheads.
fn locks(lens: [3]usize) bool {
    var l = lens;
    std.mem.sort(usize, &l, {}, std.sort.asc(usize));
    // Two rings fused at a bond: both of at most four atoms.
    if (l[0] == 1) return l[2] <= 3;
    return l[1] + l[2] <= max_ring;
}

/// Weighted union-find over atoms.
const Forest = struct {
    parent: []AtomIdx,
    /// Variable of the atom plus that of its parent, modulo 2.
    parity: []u1,
    bad: []bool,

    fn find(self: *Forest, a: AtomIdx) struct { root: AtomIdx, parity: u1 } {
        var p: u1 = 0;
        var cur = a;
        while (self.parent[cur] != cur) {
            p ^= self.parity[cur];
            cur = self.parent[cur];
        }
        const root = cur;
        // Path compression.
        cur = a;
        var acc = p;
        while (self.parent[cur] != root and self.parent[cur] != cur) {
            const next = self.parent[cur];
            const step = self.parity[cur];
            self.parent[cur] = root;
            self.parity[cur] = acc;
            acc ^= step;
            cur = next;
        }
        return .{ .root = root, .parity = p };
    }

    /// Records variable(x) + variable(y) = sum (mod 2).
    fn join(self: *Forest, x: AtomIdx, y: AtomIdx, sum: u1) void {
        const fx = self.find(x);
        const fy = self.find(y);
        if (fx.root == fy.root) {
            if (fx.parity ^ fy.parity != sum) self.bad[fx.root] = true;
            return;
        }
        self.parent[fy.root] = fx.root;
        self.parity[fy.root] = fx.parity ^ fy.parity ^ sum;
        self.bad[fx.root] = self.bad[fx.root] or self.bad[fy.root];
    }
};

/// Finds the locked bridgeheads of `mol`. `conjugated` holds the
/// conjugation flags of the bonds (`stereo.findConjugatedBonds`).
pub fn find(allocator: Allocator, mol: *const Mol, info: *const RingInfo, conjugated: []const bool) Allocator.Error!Locks {
    const n_atoms = mol.numAtoms();
    // One at a time: each is freed when a later one cannot be had.
    const forest_parent = try allocator.alloc(AtomIdx, n_atoms);
    defer allocator.free(forest_parent);
    const forest_parity = try allocator.alloc(u1, n_atoms);
    defer allocator.free(forest_parity);
    const forest_bad = try allocator.alloc(bool, n_atoms);
    defer allocator.free(forest_bad);
    var forest: Forest = .{ .parent = forest_parent, .parity = forest_parity, .bad = forest_bad };
    for (forest.parent, 0..) |*p, i| p.* = @intCast(i);
    @memset(forest.parity, 0);
    @memset(forest.bad, false);
    const linked = try allocator.alloc(bool, n_atoms);
    defer allocator.free(linked);
    @memset(linked, false);

    // Small rings through each bond.
    const n_bonds = mol.numBonds();
    const start = try allocator.alloc(u32, n_bonds + 1);
    defer allocator.free(start);
    @memset(start, 0);
    const usable = try allocator.alloc(bool, info.numRings());
    defer allocator.free(usable);
    for (info.bond_rings, usable) |ring, *u| {
        u.* = ring.len <= max_ring;
        for (ring) |bi| switch (mol.bonds.items[bi].order) {
            .zero, .dative => u.* = false,
            else => {},
        };
        if (!u.*) continue;
        for (ring) |bi| start[bi + 1] += 1;
    }
    for (1..start.len) |i| start[i] += start[i - 1];
    const ring_of = try allocator.alloc(u32, start[n_bonds]);
    defer allocator.free(ring_of);
    const fill = try allocator.dupe(u32, start[0..n_bonds]);
    defer allocator.free(fill);
    for (info.bond_rings, 0..) |ring, r| {
        if (!usable[r]) continue;
        for (ring) |bi| {
            ring_of[fill[bi]] = @intCast(r);
            fill[bi] += 1;
        }
    }

    for (info.bond_rings, info.atom_rings, 0..) |ring1, atoms1, r1| {
        if (!usable[r1]) continue;
        const n1 = ring1.len;
        for (ring1, 0..) |bi, k| {
            for (ring_of[start[bi]..start[bi + 1]]) |r2| {
                if (r2 <= r1) continue;
                const ring2 = info.bond_rings[r2];
                // Each pair once: from the first shared bond of ring1.
                var first_shared = true;
                for (ring1[0..k]) |earlier| {
                    if (std.mem.indexOfScalar(BondIdx, ring2, earlier) != null) {
                        first_shared = false;
                        break;
                    }
                }
                if (!first_shared) continue;
                lockPair(mol, conjugated, info, &forest, linked, ring1, atoms1, ring2, info.atom_rings[r2], n1);
            }
        }
    }
    try lockEars(allocator, mol, conjugated, info, usable, &forest, linked);

    // Components with two or more atoms, in atom order.
    const component = try allocator.alloc(u32, n_atoms);
    errdefer allocator.free(component);
    const offset = try allocator.alloc(u1, n_atoms);
    errdefer allocator.free(offset);
    var out: Locks = .{
        .allocator = allocator,
        .component = component,
        .offset = offset,
        .members = &.{},
        .sound = &.{},
    };
    @memset(out.component, none);
    @memset(out.offset, 0);
    const root_component = try allocator.alloc(u32, n_atoms);
    defer allocator.free(root_component);
    @memset(root_component, none);
    var members: std.ArrayList(std.ArrayList(AtomIdx)) = .empty;
    defer {
        for (members.items) |*m| m.deinit(allocator);
        members.deinit(allocator);
    }
    var sound: std.ArrayList(bool) = .empty;
    defer sound.deinit(allocator);
    for (0..n_atoms) |i| {
        if (!linked[i]) continue;
        const f = forest.find(@intCast(i));
        if (root_component[f.root] == none) {
            root_component[f.root] = @intCast(members.items.len);
            try members.append(allocator, .empty);
            try sound.append(allocator, !forest.bad[f.root]);
        }
        const c = root_component[f.root];
        out.component[i] = c;
        out.offset[i] = f.parity;
        try members.items[c].append(allocator, @intCast(i));
    }
    // Offsets relative to the first member rather than the forest's root.
    for (members.items) |m| {
        const base = out.offset[m.items[0]];
        for (m.items) |a| out.offset[a] ^= base;
    }
    out.sound = try sound.toOwnedSlice(allocator);
    errdefer allocator.free(out.sound);
    const list = try allocator.alloc([]AtomIdx, members.items.len);
    var done: usize = 0;
    errdefer {
        for (list[0..done]) |m| allocator.free(m);
        allocator.free(list);
    }
    for (members.items, list) |*m, *dst| {
        dst.* = try m.toOwnedSlice(allocator);
        done += 1;
    }
    out.members = list;
    return out;
}

/// Whether `atom` can be a tetrahedral centre whose configuration a cage
/// fixes.
fn isVariable(mol: *const Mol, info: *const RingInfo, conjugated: []const bool, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    if (a.is_aromatic or a.atomic_num == 0) return false;
    if (slots(mol, atom) == null) return false;
    return stereo.isSp3(mol, conjugated, atom) and stereo.isPotentialCenter(mol, info, conjugated, atom);
}

/// Adds the constraint of the bicycle formed by two rings, if they share a
/// single path of bonds and are small enough.
fn lockPair(
    mol: *const Mol,
    conjugated: []const bool,
    info: *const RingInfo,
    forest: *Forest,
    linked: []bool,
    ring1: []const BondIdx,
    atoms1: []const AtomIdx,
    ring2: []const BondIdx,
    atoms2: []const AtomIdx,
    n1: usize,
) void {
    // The shared bonds must form one run in ring1's cyclic order.
    var shared: usize = 0;
    var run_start: ?usize = null;
    var runs: usize = 0;
    for (ring1, 0..) |bi, k| {
        const here = std.mem.indexOfScalar(BondIdx, ring2, bi) != null;
        if (!here) continue;
        shared += 1;
        const prev = ring1[(k + n1 - 1) % n1];
        if (std.mem.indexOfScalar(BondIdx, ring2, prev) == null) {
            runs += 1;
            run_start = k;
        }
    }
    if (runs != 1 or shared >= n1 or shared >= ring2.len) return;
    // And the rings must meet nowhere else.
    var common_atoms: usize = 0;
    for (atoms1) |a| {
        if (std.mem.indexOfScalar(AtomIdx, atoms2, a) != null) common_atoms += 1;
    }
    if (common_atoms != shared + 1) return;
    if (!locks(.{ shared, n1 - shared, ring2.len - shared })) return;

    const i = run_start.?;
    const x = atoms1[i];
    const y = atoms1[(i + shared) % n1];
    if (!isVariable(mol, info, conjugated, x) or !isVariable(mol, info, conjugated, y)) return;
    // First atoms of the three bridges, from each end: along the shared
    // path, along the rest of ring1, along the rest of ring2.
    const px = atoms1[(i + 1) % n1];
    const qx = atoms1[(i + n1 - 1) % n1];
    const py = atoms1[(i + shared + n1 - 1) % n1];
    const qy = atoms1[(i + shared + 1) % n1];
    const rx = otherRingNeighbor(atoms2, x, px) orelse return;
    const ry = otherRingNeighbor(atoms2, y, py) orelse return;
    const parity_x = bridgeParity(mol, x, px, qx, rx) orelse return;
    const parity_y = bridgeParity(mol, y, py, qy, ry) orelse return;
    // Opposite turns at the two ends.
    forest.join(x, y, 1 ^ parity_x ^ parity_y);
    linked[x] = true;
    linked[y] = true;
}

/// Adds the constraints of bicycles made of a ring of the ring set and an
/// ear: the shortest path between two of its atoms that runs outside it.
/// Not every small bicycle is a pair of rings of the ring set. In
/// hexaazaisowurtzitane the bridgeheads C3 and C9 are joined by a six-membered
/// ring and a path of five bonds outside it, a bicycle with two rings of
/// eight atoms that no ring set holds (the 8-rings are sums of smaller ones);
/// without it the two halves of the cage invert apart. The ear is the
/// shortest such path, which locks whenever a longer one would.
fn lockEars(
    allocator: Allocator,
    mol: *const Mol,
    conjugated: []const bool,
    info: *const RingInfo,
    usable: []const bool,
    forest: *Forest,
    linked: []bool,
) Allocator.Error!void {
    const n_atoms = mol.numAtoms();
    // 0 unknown, 1 variable, 2 not.
    const kind = try allocator.alloc(u2, n_atoms);
    defer allocator.free(kind);
    @memset(kind, 0);
    const in_ring = try allocator.alloc(bool, n_atoms);
    defer allocator.free(in_ring);
    @memset(in_ring, false);
    const dist = try allocator.alloc(u8, n_atoms);
    defer allocator.free(dist);
    @memset(dist, 0xff);
    // First atom of the path from the source to each atom.
    const first = try allocator.alloc(AtomIdx, n_atoms);
    defer allocator.free(first);
    var queue: std.ArrayList(AtomIdx) = .empty;
    defer queue.deinit(allocator);

    for (info.atom_rings, 0..) |ring, r| {
        if (!usable[r]) continue;
        const n = ring.len;
        for (ring) |a| in_ring[a] = true;
        defer for (ring) |a| {
            in_ring[a] = false;
        };
        for (0..n) |i| {
            const x = ring[i];
            if (!isVariableCached(mol, info, conjugated, kind, x)) continue;
            for (i + 1..n) |j| {
                const y = ring[j];
                if (!isVariableCached(mol, info, conjugated, kind, y)) continue;
                const a = j - i;
                const b = n - a;
                // The longest ear that could still lock.
                var max_ear: usize = 0;
                for (2..max_ring + 1) |e| {
                    if (locks(.{ a, b, e })) max_ear = e;
                }
                if (max_ear < 2) continue;
                const ear = try shortestEar(allocator, mol, in_ring, dist, first, &queue, x, y, max_ear) orelse continue;
                const px = ring[i + 1];
                const qx = ring[(i + n - 1) % n];
                const py = ring[j - 1];
                const qy = ring[(j + 1) % n];
                const parity_x = bridgeParity(mol, x, px, qx, ear.rx) orelse continue;
                const parity_y = bridgeParity(mol, y, py, qy, ear.ry) orelse continue;
                forest.join(x, y, 1 ^ parity_x ^ parity_y);
                linked[x] = true;
                linked[y] = true;
            }
        }
    }
}

fn isVariableCached(mol: *const Mol, info: *const RingInfo, conjugated: []const bool, kind: []u2, atom: AtomIdx) bool {
    if (kind[atom] == 0) kind[atom] = if (isVariable(mol, info, conjugated, atom)) 1 else 2;
    return kind[atom] == 1;
}

/// Breadth-first search from `x` to `y` through atoms outside the ring
/// (`in_ring`), at most `max_len` bonds, over bonds a ring may use. Gives
/// the first and the last atom inside the path; null without one of two or
/// more bonds (a single bond between `x` and `y` is a fused ring pair, which
/// `lockPair` sees).
fn shortestEar(
    allocator: Allocator,
    mol: *const Mol,
    in_ring: []const bool,
    dist: []u8,
    first: []AtomIdx,
    queue: *std.ArrayList(AtomIdx),
    x: AtomIdx,
    y: AtomIdx,
    max_len: usize,
) Allocator.Error!?struct { rx: AtomIdx, ry: AtomIdx } {
    queue.clearRetainingCapacity();
    defer for (queue.items) |a| {
        dist[a] = 0xff;
    };
    try queue.append(allocator, x);
    dist[x] = 0;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        const d = dist[cur];
        if (d + 1 > max_len) break;
        for (mol.bondsOf(cur)) |bi| {
            switch (mol.bonds.items[bi].order) {
                .zero, .dative => continue,
                else => {},
            }
            const nb = mol.neighbor(cur, bi);
            if (nb == y) {
                if (cur == x) continue;
                return .{ .rx = first[cur], .ry = cur };
            }
            if (in_ring[nb] or dist[nb] != 0xff) continue;
            dist[nb] = d + 1;
            first[nb] = if (cur == x) nb else first[cur];
            try queue.append(allocator, nb);
        }
    }
    return null;
}

/// The neighbour of `atom` in a ring (atoms in walk order) other than `not`.
fn otherRingNeighbor(ring: []const AtomIdx, atom: AtomIdx, not: AtomIdx) ?AtomIdx {
    const k = std.mem.indexOfScalar(AtomIdx, ring, atom) orelse return null;
    const n = ring.len;
    const before = ring[(k + n - 1) % n];
    const after = ring[(k + 1) % n];
    if (before == not) return after;
    if (after == not) return before;
    return null;
}

const testing = std.testing;

test "bicycle sizes that lock" {
    try testing.expect(locks(.{ 2, 2, 2 })); // bicyclo[1.1.1]pentane
    try testing.expect(locks(.{ 2, 3, 3 })); // norbornane
    try testing.expect(locks(.{ 2, 4, 4 })); // bicyclo[3.3.1]nonane
    try testing.expect(locks(.{ 4, 4, 4 })); // bicyclo[3.3.3]undecane
    try testing.expect(!locks(.{ 5, 5, 5 })); // bicyclo[4.4.4]tetradecane
    try testing.expect(locks(.{ 1, 3, 3 })); // bicyclo[2.2.0]hexane
    try testing.expect(!locks(.{ 1, 3, 4 })); // bicyclo[3.2.0]heptane
    try testing.expect(!locks(.{ 1, 4, 4 })); // bicyclo[3.3.0]octane
}

fn findOrOutOfMemory(allocator: Allocator, mol: *const Mol, info: *const RingInfo, conjugated: []const bool) !void {
    var found = try find(allocator, mol, info, conjugated);
    found.deinit();
}

test "running out of memory leaves nothing behind" {
    var mol = try @import("root.zig").parseSmiles(testing.allocator, "C[C@]12CC[C@](C)(CC1)C2", .{ .sanitize = false });
    defer mol.deinit();
    const info = try mol.ringInfo();
    const conjugated = try testing.allocator.alloc(bool, mol.numBonds());
    defer testing.allocator.free(conjugated);
    @memset(conjugated, false);
    try testing.checkAllAllocationFailures(testing.allocator, findOrOutOfMemory, .{ &mol, info, conjugated });
}
