//! Bonds from 3D coordinates, after RDKit's `rdDetermineBonds`.
//!
//! Two steps, usable apart:
//!
//! - `determineConnectivity` joins atoms that are close enough. The default
//!   rule is RDKit's `ConnectTheDots` (what `DetermineConnectivity` uses
//!   unless asked for `useVdw`): a bond where the distance is at most the
//!   sum of the covalent radii plus 0.45 A, and a hydrogen left with several
//!   bonds keeps only the one to its nearest neighbour. Unlike RDKit, the
//!   diagonal of a small ring and bonds beyond what an atom's valences allow
//!   are dropped again (`pruneDiagonals`, `pruneCrowded`). The other rule is
//!   RDKit's `useVdw` variant, a factor on the sum of the radii.
//! - `determineBondOrders` turns a graph with every hydrogen as an atom into
//!   bond orders and formal charges for a given net charge. It solves the
//!   problem of xyz2mol (Kim and Kim, Bull. Korean Chem. Soc. 2015; Jensen
//!   group's implementation, which RDKit ports): give every atom a valence
//!   state, and the bonds orders that add up to those valences.
//!
//! The search differs from xyz2mol and RDKit, which walk the Cartesian
//! product of valence lists in atom order, fill in double bonds by repeated
//! maximum matchings and take the first combination that works. Here each
//! atom has states (valence, charge, radicals) with a cost: neutral states
//! cost nothing beyond a small preference for the lower valence, a charge
//! costs 10 (a little more on an unusual atom, such as a negative carbon or
//! a positive oxygen), a charge with no opposite charge next to it 3 more,
//! and an unpaired electron 30. The assignment of least total cost wins,
//! found by iterative deepening over the cost with every atom's choice made
//! in canonical atom order; whether the states of one conjugated system can
//! be satisfied is an exact b-matching problem, solved with the blossom
//! matcher of `kekulize.zig` on a graph with one vertex per missing bond
//! order. A second pass looks at every assignment that costs at most 30
//! more and takes the one with the fewest multiple bonds leaving small rings
//! (10 each), which stands in for aromaticity: valences alone prefer a
//! neutral quinoid form to an aromatic zwitterion. Because the search runs
//! on canonical ranks, the result does not depend on the order of the atoms
//! in the input (up to symmetry). The search is capped (`max_steps`) and
//! fails with `error.SearchLimit` rather than running long; the second pass,
//! if it runs out, leaves the first result.
//!
//! Valences are those of zchem's valence model, for the element or, with a
//! charge of +1 or -1, for the isoelectronic element, so every result passes
//! sanitization. Metals have no states.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const canon = @import("canon.zig");
const kekulize = @import("kekulize.zig");
const stereo_mod = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

/// A bond as the two atoms it joins, the lower index first.
pub const Pair = [2]AtomIdx;

pub const ConnectMethod = enum {
    /// RDKit's `ConnectTheDots`: bonded when 0.4 A <= d <= r1 + r2 + 0.45 A
    /// (covalent radii); a hydrogen with several bonds keeps the one to its
    /// nearest heavy atom (or nearest hydrogen if it has no heavy neighbour).
    proximity,
    /// RDKit's `useVdw` rule: bonded when d <= `cov_factor` * (r1 + r2).
    covalent_factor,
};

pub const ConnectOptions = struct {
    method: ConnectMethod = .proximity,
    cov_factor: f64 = 1.3,
};

const proximity_extra = 0.45;
const proximity_min2 = 0.16;

fn dist2(a: Coord, b: Coord) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

fn radius(z: u8) f64 {
    if (z > element.max_atomic_num) return 0;
    return element.get(z).rcov;
}

/// Pairs of atoms close enough to be bonded, sorted. The caller owns the
/// slice.
pub fn connect(allocator: Allocator, atomic_nums: []const u8, coords: []const Coord, options: ConnectOptions) Allocator.Error![]Pair {
    std.debug.assert(atomic_nums.len == coords.len);
    const n = atomic_nums.len;
    var pairs: std.ArrayList(Pair) = .empty;
    errdefer pairs.deinit(allocator);
    if (n < 2) return pairs.toOwnedSlice(allocator);

    // Sweep along x: atoms further apart in x than the longest possible
    // bond are not compared.
    const order = try allocator.alloc(u32, n);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, order, coords, struct {
        fn f(c: []const Coord, a: u32, b: u32) bool {
            return c[a][0] < c[b][0];
        }
    }.f);
    var max_r: f64 = 0;
    for (atomic_nums) |z| max_r = @max(max_r, radius(z));
    const reach = switch (options.method) {
        .proximity => 2 * max_r + proximity_extra,
        .covalent_factor => options.cov_factor * 2 * max_r,
    };
    for (order, 0..) |a, p| {
        for (order[p + 1 ..]) |b| {
            if (coords[b][0] - coords[a][0] > reach) break;
            const d2 = dist2(coords[a], coords[b]);
            const ra = radius(atomic_nums[a]);
            const rb = radius(atomic_nums[b]);
            const bonded = switch (options.method) {
                .proximity => d2 >= proximity_min2 and d2 <= (ra + rb + proximity_extra) * (ra + rb + proximity_extra),
                .covalent_factor => d2 <= options.cov_factor * options.cov_factor * (ra + rb) * (ra + rb),
            };
            if (bonded) try pairs.append(allocator, .{ @min(a, b), @max(a, b) });
        }
    }

    if (options.method == .proximity) {
        // A hydrogen keeps one bond: to its nearest heavy neighbour, else to
        // its nearest hydrogen. Decided for all hydrogens at once, so that
        // the result does not depend on the order they are looked at.
        const degree = try allocator.alloc(u32, n);
        defer allocator.free(degree);
        @memset(degree, 0);
        for (pairs.items) |pr| {
            degree[pr[0]] += 1;
            degree[pr[1]] += 1;
        }
        const keep = try allocator.alloc(u32, n);
        defer allocator.free(keep);

        @memset(keep, none);
        const Best = struct { heavy: bool = false, d2: f64 = std.math.inf(f64), atom: u32 = none };
        const best = try allocator.alloc(Best, n);
        defer allocator.free(best);
        @memset(best, .{});
        for (pairs.items) |pr| {
            for (0..2) |k| {
                const h = pr[k];
                const other = pr[1 - k];
                if (atomic_nums[h] != 1 or degree[h] < 2) continue;
                const cand: Best = .{ .heavy = atomic_nums[other] != 1, .d2 = dist2(coords[h], coords[other]), .atom = other };
                const cur = best[h];
                const better = if (cand.heavy != cur.heavy) cand.heavy else if (cand.d2 != cur.d2) cand.d2 < cur.d2 else cand.atom < cur.atom;
                if (better) best[h] = cand;
            }
        }
        for (best, 0..) |b, i| keep[i] = b.atom;
        var w: usize = 0;
        for (pairs.items) |pr| {
            const ok0 = keep[pr[0]] == none or keep[pr[0]] == pr[1];
            const ok1 = keep[pr[1]] == none or keep[pr[1]] == pr[0];
            if (ok0 and ok1) {
                pairs.items[w] = pr;
                w += 1;
            }
        }
        pairs.shrinkRetainingCapacity(w);
        try pruneDiagonals(allocator, n, coords, &pairs);
        try pruneCrowded(allocator, atomic_nums, coords, &pairs);
    }
    std.mem.sort(Pair, pairs.items, {}, struct {
        fn f(_: void, a: Pair, b: Pair) bool {
            return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]);
        }
    }.f);
    return pairs.toOwnedSlice(allocator);
}

/// Largest angle (degrees) at the third atom of a three-membered ring.
/// Real ones have about 60; the diagonal of a flat four-membered ring
/// (squaric acid, a cyclobutenedione) that the distance rule takes for a
/// bond makes 90, the bridgeheads of a bicyclo[1.1.1]pentane about 74.
const max_triangle_angle = 80.0;

/// Removes bonds that close a triangle with an angle above
/// `max_triangle_angle` at the third atom, all at once.
fn pruneDiagonals(allocator: Allocator, n: usize, coords: []const Coord, pairs: *std.ArrayList(Pair)) Allocator.Error!void {
    const adj = try allocator.alloc(std.ArrayList(u32), n);
    defer {
        for (adj) |*l| l.deinit(allocator);
        allocator.free(adj);
    }
    @memset(adj, .empty);
    for (pairs.items) |pr| {
        try adj[pr[0]].append(allocator, pr[1]);
        try adj[pr[1]].append(allocator, pr[0]);
    }
    const cos_max = libm.cos(max_triangle_angle * std.math.pi / 180.0);
    var w: usize = 0;
    for (pairs.items) |pr| {
        const a = pr[0];
        const b = pr[1];
        const diagonal = for (adj[a].items) |c| {
            if (c == b or std.mem.indexOfScalar(u32, adj[b].items, c) == null) continue;
            const u: Coord = .{ coords[a][0] - coords[c][0], coords[a][1] - coords[c][1], coords[a][2] - coords[c][2] };
            const v: Coord = .{ coords[b][0] - coords[c][0], coords[b][1] - coords[c][1], coords[b][2] - coords[c][2] };
            const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            const norm = @sqrt((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
            if (norm > 0 and dot / norm < cos_max) break true;
        } else false;
        if (diagonal) continue;
        pairs.items[w] = pr;
        w += 1;
    }
    pairs.shrinkRetainingCapacity(w);
}

/// Most neighbours an atom of element `z` can have in any of its states.
fn maxDegree(z: u8) u32 {
    if (!hasRules(z)) return std.math.maxInt(u32);
    var buf: [8]u8 = undefined;
    var m: u32 = 0;
    for ([_]i8{ 0, -1, 1 }) |q| {
        for (stateValences(z, q, &buf)) |v| m = @max(m, v);
    }
    return m;
}

/// Removes bonds from atoms with more neighbours than they can have, the
/// longest bond (relative to the sum of the radii) of all such atoms first,
/// until none is left. Atoms across a small ring (the sulfur and the far
/// carbon of a thietane dioxide) come within the distance rule; RDKit
/// keeps such bonds.
fn pruneCrowded(allocator: Allocator, atomic_nums: []const u8, coords: []const Coord, pairs: *std.ArrayList(Pair)) Allocator.Error!void {
    const n = atomic_nums.len;
    const degree = try allocator.alloc(u32, n);
    defer allocator.free(degree);
    while (true) {
        @memset(degree, 0);
        for (pairs.items) |pr| {
            degree[pr[0]] += 1;
            degree[pr[1]] += 1;
        }
        var worst: ?usize = null;
        var worst_ratio: f64 = 0;
        for (pairs.items, 0..) |pr, k| {
            if (degree[pr[0]] <= maxDegree(atomic_nums[pr[0]]) and degree[pr[1]] <= maxDegree(atomic_nums[pr[1]])) continue;
            const r = radius(atomic_nums[pr[0]]) + radius(atomic_nums[pr[1]]);
            const ratio = @sqrt(dist2(coords[pr[0]], coords[pr[1]])) / @max(r, 0.1);
            if (worst == null or ratio > worst_ratio) {
                worst = k;
                worst_ratio = ratio;
            }
        }
        const k = worst orelse return;
        _ = pairs.orderedRemove(k);
    }
}

// ---------------------------------------------------------------------------
// Bond orders

pub const default_max_steps: usize = 2_000_000;

pub const OrderError = error{
    /// An atom whose element has no valence states here (a metal or a
    /// dummy atom).
    UnsupportedElement,
    /// An atom has more bonds, or bonds of higher order, than any of its
    /// states allows.
    NoValenceState,
    /// No bond orders and charges give every atom a valid state with the
    /// requested net charge.
    NoBondOrders,
    /// The search did not finish within `max_steps`.
    SearchLimit,
    /// A bond names an atom outside the problem.
    InvalidAtomIndex,
    /// A bond joins an atom to itself.
    SelfBond,
    /// Two bonds join the same pair of atoms.
    DuplicateBond,
} || Allocator.Error;

pub const Diagnostic = struct {
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

pub const Problem = struct {
    atomic_nums: []const u8,
    bonds: []const Pair,
    /// Order (1 to 3) of each bond that is known, null where the solver
    /// chooses. Without the slice it chooses every order.
    fixed_orders: ?[]const ?u8 = null,
    /// Highest order the solver may give each bond it chooses (2 for a
    /// bond known to be aromatic); 3 without the slice.
    max_orders: ?[]const u8 = null,
    /// Formal charge of each atom that is known, null where the solver
    /// chooses.
    charges: ?[]const ?i8 = null,
    /// Net charge of the molecule. Null: whatever the cheapest assignment
    /// has, so as few charges as the bonds allow.
    total_charge: ?i32 = 0,
    max_steps: usize = default_max_steps,
    diagnostic: ?*Diagnostic = null,
};

pub const Assignment = struct {
    /// Order of each bond of the problem, 1 to 3.
    orders: []u8,
    charges: []i8,
    radicals: []u8,

    pub fn deinit(self: *Assignment, allocator: Allocator) void {
        allocator.free(self.orders);
        allocator.free(self.charges);
        allocator.free(self.radicals);
        self.* = undefined;
    }
};

const State = struct {
    valence: u8,
    charge: i8,
    radicals: u8,
    cost: u16,
    /// Bond orders still to be placed on bonds the solver chooses.
    need: u8 = 0,
};

/// Valences of an atom of element `z` with charge `q`: those of the
/// isoelectronic element (`z - q`), as zchem's valence model has them.
/// Empty where that element accepts any valence.
fn stateValences(z: u8, q: i8, buf: *[8]u8) []const u8 {
    if (z == 1) {
        buf[0] = if (q == 0) 1 else 0;
        return if (q >= -1 and q <= 1) buf[0..1] else buf[0..0];
    }
    const zz: i32 = @as(i32, z) - q;
    if (zz < 1 or zz > element.max_atomic_num) return buf[0..0];
    var n: usize = 0;
    for (element.valences(@intCast(zz))) |v| {
        if (v < 0) return buf[0..0];
        if (n < buf.len) {
            buf[n] = @intCast(v);
            n += 1;
        }
    }
    return buf[0..n];
}

/// Extra cost of a charge on an element, beyond the 10 every charge costs:
/// negative charges belong on oxygen, sulfur and halogens, positive ones on
/// nitrogen.
fn chargePenalty(z: u8, q: i8) u16 {
    if (q < 0) return switch (z) {
        5, 8, 9, 16, 17, 34, 35, 53 => 0,
        7, 15 => 1,
        6 => 3,
        else => 2,
    };
    return switch (z) {
        7 => 0,
        1, 15, 16, 34 => 1,
        8 => 6,
        else => 3,
    };
}

fn hasRules(z: u8) bool {
    return z >= 1 and z <= element.max_atomic_num and !element.isMetal(z);
}

/// States of an element, cheapest first. A fixed charge leaves only the
/// states with that charge.
fn appendStates(list: *std.ArrayList(State), allocator: Allocator, z: u8, fixed: ?i8) Allocator.Error!void {
    const start = list.items.len;
    var buf: [8]u8 = undefined;
    const charges = [_]i8{ 0, -1, 1 };
    for (charges) |q| {
        if (fixed) |f| if (f != q) continue;
        for (stateValences(z, q, &buf), 0..) |v, idx| {
            const base: u16 = if (q == 0) 0 else 10 + chargePenalty(z, q);
            try list.append(allocator, .{ .valence = v, .charge = q, .radicals = 0, .cost = base + @as(u16, @intCast(idx)) });
        }
    }
    if (fixed) |f| {
        if (f != 0 and f != 1 and f != -1) {
            for (stateValences(z, f, &buf), 0..) |v, idx| {
                try list.append(allocator, .{ .valence = v, .charge = f, .radicals = 0, .cost = @intCast(idx) });
            }
        }
    }
    // One unpaired electron, last resort.
    const q: i8 = fixed orelse 0;
    const vals = stateValences(z, q, &buf);
    if (vals.len > 0 and vals[0] > 0) {
        try list.append(allocator, .{ .valence = vals[0] - 1, .charge = q, .radicals = 1, .cost = 30 });
    }
    std.mem.sort(State, list.items[start..], {}, struct {
        fn f(_: void, a: State, b: State) bool {
            return a.cost < b.cost;
        }
    }.f);
}

const none = std.math.maxInt(u32);

/// Extra cost of a charge without an opposite charge next to it.
const isolated_charge_cost = 3;
/// Cost of a double or triple bond from an atom of a ring of up to seven
/// atoms to an atom outside that ring.
const exocyclic_cost = 10;
/// How much more than the cheapest choice of states a choice may cost and
/// still win on exocyclic bonds: three such bonds, against two charges.
const exocyclic_window = 3 * exocyclic_cost;
/// Cost of each unit of net charge when the net charge is not given.
const net_charge_cost = 15;

const Solver = struct {
    arena: Allocator,
    problem: Problem,
    n: usize,
    /// Bonds of each atom (indices into `problem.bonds`).
    atom_bonds: []const std.ArrayList(u32),
    bond_in_ring: []const bool,
    /// Atoms in a ring of at most seven atoms.
    small_ring: []const bool,
    /// Scratch: extra order of each bond at a leaf of the search.
    leaf_extra: []u8,
    /// Second phase of the search; see `search`.
    collect: bool = false,
    best_score: u32 = std.math.maxInt(u32),
    best_choice: []u8 = &.{},
    /// States of atom i: states[state_start[i]..state_start[i+1]].
    states: []State,
    state_start: []u32,
    /// Chosen state of each atom, relative to its first.
    choice: []u8,
    /// Free bonds (chosen by the solver): their atoms and highest order.
    free: []const u32,
    /// Atoms in canonical order.
    canonical: []u32,
    component: []u32,
    /// Atoms of each component, in canonical order.
    comp_atoms: [][]u32,
    /// Free bonds inside each component.
    comp_bonds: [][]u32,
    /// Variable atoms in search order, and for each the component that is
    /// complete once it has been chosen (none otherwise).
    vars: []u32,
    completes: []u32,
    suffix_min: []i32,
    suffix_max: []i32,
    memo: std.StringHashMapUnmanaged(?u32) = .empty,
    key: std.ArrayList(u8) = .empty,
    steps: usize = 0,
    bound: u32 = 0,
    next_bound: u32 = std.math.maxInt(u32),
    target: ?i32,

    fn maxOrder(self: *const Solver, bond: u32) u8 {
        return if (self.problem.max_orders) |m| m[bond] else 3;
    }

    fn state(self: *const Solver, atom: u32) State {
        return self.states[self.state_start[atom] + self.choice[atom]];
    }

    fn statesOf(self: *const Solver, atom: u32) []State {
        return self.states[self.state_start[atom]..self.state_start[atom + 1]];
    }

    /// Solves the b-matching of component `c` for the chosen states.
    /// Writes the extra order of each free bond of the component into
    /// `extra` when it is given.
    fn feasible(self: *Solver, c: u32, extra: ?[]u8) Allocator.Error!bool {
        const atoms = self.comp_atoms[c];
        var total: u32 = 0;
        for (atoms) |a| total += self.state(a).need;
        if (total % 2 != 0) return false;
        if (total == 0) {
            if (extra) |x| for (self.comp_bonds[c]) |b| {
                x[b] = 0;
            };
            return true;
        }

        var scratch = std.heap.ArenaAllocator.init(self.arena);
        defer scratch.deinit();
        const s = scratch.allocator();
        // One vertex per missing order of each atom.
        const base = try s.alloc(u32, atoms.len);
        var nv: u32 = 0;
        for (atoms, 0..) |a, k| {
            base[k] = nv;
            nv += self.state(a).need;
        }
        const local = try s.alloc(u32, self.n);
        for (atoms, 0..) |a, k| local[a] = @intCast(k);
        const deg = try s.alloc(u32, nv + 1);
        @memset(deg, 0);
        const bonds = self.problem.bonds;
        for (self.comp_bonds[c]) |b| {
            const ka = local[bonds[b][0]];
            const kb = local[bonds[b][1]];
            const na = self.state(bonds[b][0]).need;
            const nb = self.state(bonds[b][1]).need;
            for (0..na) |i| deg[base[ka] + i + 1] += nb;
            for (0..nb) |i| deg[base[kb] + i + 1] += na;
        }
        for (1..deg.len) |k| deg[k] += deg[k - 1];
        const adj = try s.alloc(u32, deg[nv]);
        const fill = try s.dupe(u32, deg[0..nv]);
        for (self.comp_bonds[c]) |b| {
            const ka = local[bonds[b][0]];
            const kb = local[bonds[b][1]];
            const na = self.state(bonds[b][0]).need;
            const nb = self.state(bonds[b][1]).need;
            for (0..na) |i| for (0..nb) |j| {
                const u = base[ka] + @as(u32, @intCast(i));
                const v = base[kb] + @as(u32, @intCast(j));
                adj[fill[u]] = v;
                fill[u] += 1;
                adj[fill[v]] = u;
                fill[v] += 1;
            };
        }
        for (0..nv) |v| std.mem.sort(u32, adj[deg[v]..deg[v + 1]], {}, std.sort.asc(u32));
        var matcher = try kekulize.Matcher.init(s, nv, deg, adj);
        for (0..nv) |v| {
            if (!matcher.augment(@intCast(v))) return false;
        }
        // Count the matched vertex pairs on each bond.
        const owner = try s.alloc(u32, nv);
        for (atoms, 0..) |a, k| {
            for (0..self.state(a).need) |i| owner[base[k] + i] = a;
        }
        for (self.comp_bonds[c]) |b| {
            var count: u8 = 0;
            const a0 = bonds[b][0];
            const a1 = bonds[b][1];
            const k0 = local[a0];
            for (0..self.state(a0).need) |i| {
                const v = base[k0] + @as(u32, @intCast(i));
                if (owner[matcher.match[v]] == a1) count += 1;
            }
            if (count + 1 > self.maxOrder(b)) return false;
            if (extra) |x| x[b] = count;
        }
        return true;
    }

    /// Whether component `c` can be satisfied with the chosen states, and
    /// if so the cost of its exocyclic multiple bonds; remembered per
    /// choice of states.
    fn componentCost(self: *Solver, c: u32) Allocator.Error!?u32 {
        self.key.clearRetainingCapacity();
        try self.key.appendSlice(self.arena, std.mem.asBytes(&c));
        for (self.comp_atoms[c]) |a| try self.key.append(self.arena, self.choice[a]);
        if (self.memo.get(self.key.items)) |v| return v;
        const cost: ?u32 = if (try self.feasible(c, self.leaf_extra)) self.exocyclicPenalty(self.comp_bonds[c]) else null;
        try self.memo.put(self.arena, try self.arena.dupe(u8, self.key.items), cost);
        return cost;
    }

    /// Cost of the charges that have no opposite charge next to them: of two
    /// assignments with the same charges, the one that keeps them in pairs
    /// (nitro, azide, ylides) wins over one that spreads them out, which
    /// usually means breaking up an aromatic ring.
    fn isolationPenalty(self: *const Solver) u32 {
        var penalty: u32 = 0;
        for (0..self.n) |i| {
            const q = self.state(@intCast(i)).charge;
            if (q == 0) continue;
            const paired = for (self.atom_bonds[i].items) |b| {
                const pair = self.problem.bonds[b];
                const other = if (pair[0] == i) pair[1] else pair[0];
                const qo = self.state(other).charge;
                if ((q > 0 and qo < 0) or (q < 0 and qo > 0)) break true;
            } else false;
            if (!paired) penalty += isolated_charge_cost;
        }
        return penalty;
    }

    /// Cost of the double and triple bonds that leave a small ring: a
    /// stand-in for aromaticity, which the valences alone do not see. A
    /// neutral quinoid form (an amidine conjugated through two rings to a
    /// phenol oxygen) would otherwise win over the aromatic zwitterion.
    /// `bonds` with their orders in `leaf_extra` (free bonds) or fixed.
    fn exocyclicPenalty(self: *const Solver, bonds: []const u32) u32 {
        var penalty: u32 = 0;
        for (bonds) |b| {
            const pr = self.problem.bonds[b];
            if (self.bond_in_ring[b]) continue;
            if (!self.small_ring[pr[0]] and !self.small_ring[pr[1]]) continue;
            const fixed: ?u8 = if (self.problem.fixed_orders) |f| f[b] else null;
            const order = fixed orelse 1 + self.leaf_extra[b];
            if (order >= 2) penalty += exocyclic_cost;
        }
        return penalty;
    }

    /// Cost of a complete choice of states, without the exocyclic bonds.
    fn leafCost(self: *const Solver, extra: u32, charge: i32) u32 {
        var total = extra + self.isolationPenalty();
        // Without a net charge to meet, ions cost extra: a neutral form
        // wins unless the hydrogens rule it out.
        if (self.target == null) total += net_charge_cost * @abs(charge);
        return total;
    }

    /// Depth-first search over the states of the variable atoms in
    /// canonical order, pruned by the cost bound. In the first phase it
    /// stops at the first choice whose cost is exactly the bound; in the
    /// second (`collect`) it visits every choice within the bound and keeps
    /// the one with the lowest cost including the exocyclic bonds.
    fn search(self: *Solver, pos: usize, extra: u32, charge: i32, exo: u32) OrderError!bool {
        self.steps += 1;
        if (self.steps > self.problem.max_steps) return error.SearchLimit;
        if (self.target) |t| {
            if (charge + self.suffix_min[pos] > t or charge + self.suffix_max[pos] < t) return false;
        }
        if (pos == self.vars.len) {
            const total = self.leafCost(extra, charge);
            if (self.collect) {
                if (total <= self.bound and total + exo < self.best_score) {
                    self.best_score = total + exo;
                    @memcpy(self.best_choice, self.choice);
                }
                return false;
            }
            if (total > self.bound) self.next_bound = @min(self.next_bound, total);
            return total == self.bound;
        }
        const atom = self.vars[pos];
        const sts = self.statesOf(atom);
        const min_cost = sts[0].cost;
        for (sts, 0..) |st, k| {
            const e = extra + st.cost - min_cost;
            if (e > self.bound) {
                self.next_bound = @min(self.next_bound, e);
                break;
            }
            self.choice[atom] = @intCast(k);
            var x = exo;
            if (self.completes[pos] != none) x += try self.componentCost(self.completes[pos]) orelse continue;
            if (try self.search(pos + 1, e, charge + st.charge, x)) return true;
        }
        self.choice[atom] = 0;
        return false;
    }
};

/// Chooses bond orders and formal charges for a graph whose hydrogens are
/// all atoms. The caller owns the result.
pub fn assignOrders(allocator: Allocator, problem: Problem) OrderError!Assignment {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const n = problem.atomic_nums.len;
    const bonds = problem.bonds;
    const diag = problem.diagnostic;

    // The graph must be simple: ring perception below assumes it.
    {
        var seen: std.AutoHashMapUnmanaged(Pair, void) = .empty;
        for (bonds) |b| {
            const problem_: ?struct { OrderError, []const u8 } =
                if (b[0] >= n or b[1] >= n)
                    .{ error.InvalidAtomIndex, "bond names an atom outside the atom table" }
                else if (b[0] == b[1])
                    .{ error.SelfBond, "bond joins an atom to itself" }
                else if ((try seen.getOrPut(arena, .{ @min(b[0], b[1]), @max(b[0], b[1]) })).found_existing)
                    .{ error.DuplicateBond, "two bonds join the same atoms" }
                else
                    null;
            if (problem_) |p| {
                if (diag) |d| d.* = .{ .atom = if (b[0] < n) b[0] else null, .message = p[1] };
                return p[0];
            }
        }
    }

    // Bonds per atom.
    var fixed_sum = try arena.alloc(u32, n);
    @memset(fixed_sum, 0);
    var n_free = try arena.alloc(u32, n);
    @memset(n_free, 0);
    var free_list: std.ArrayList(u32) = .empty;
    const atom_bonds = try arena.alloc(std.ArrayList(u32), n);
    @memset(atom_bonds, .empty);
    for (bonds, 0..) |b, i| {
        const fixed: ?u8 = if (problem.fixed_orders) |f| f[i] else null;
        for (b) |a| {
            if (fixed) |o| fixed_sum[a] += o else n_free[a] += 1;
            try atom_bonds[a].append(arena, @intCast(i));
        }
        if (fixed == null) try free_list.append(arena, @intCast(i));
    }
    const is_free = try arena.alloc(bool, bonds.len);
    @memset(is_free, false);
    for (free_list.items) |b| is_free[b] = true;

    // States that fit the bonds the atom has.
    var all_states: std.ArrayList(State) = .empty;
    var state_lists = try arena.alloc(std.ArrayList(State), n);
    for (0..n) |i| {
        const z = problem.atomic_nums[i];
        if (!hasRules(z)) {
            if (diag) |d| d.* = .{ .atom = @intCast(i), .message = "no valence rules for this element" };
            return error.UnsupportedElement;
        }
        state_lists[i] = .empty;
        const fixed: ?i8 = if (problem.charges) |c| c[i] else null;
        var tmp: std.ArrayList(State) = .empty;
        try appendStates(&tmp, arena, z, fixed);
        const used = fixed_sum[i] + n_free[i];
        for (tmp.items) |st| {
            if (st.valence < used) continue;
            const need = st.valence - used;
            if (need > 2) continue;
            var s = st;
            s.need = @intCast(need);
            try state_lists[i].append(arena, s);
        }
    }
    // Drop states that need more orders than the neighbours can take, until
    // nothing changes.
    const max_need = try arena.alloc(u8, n);
    var changed = true;
    while (changed) {
        changed = false;
        for (0..n) |i| {
            var m: u8 = 0;
            for (state_lists[i].items) |s| m = @max(m, s.need);
            max_need[i] = m;
        }
        for (0..n) |i| {
            var cap: u32 = 0;
            for (atom_bonds[i].items) |b| {
                if (!is_free[b]) continue;
                const other = if (bonds[b][0] == i) bonds[b][1] else bonds[b][0];
                if (max_need[other] == 0) continue;
                const mo: u32 = if (problem.max_orders) |mo| mo[b] else 3;
                cap += @min(mo - 1, max_need[other]);
            }
            var w: usize = 0;
            for (state_lists[i].items) |s| {
                if (s.need > cap) continue;
                state_lists[i].items[w] = s;
                w += 1;
            }
            if (w != state_lists[i].items.len) changed = true;
            state_lists[i].shrinkRetainingCapacity(w);
            if (w == 0) {
                if (diag) |d| d.* = .{ .atom = @intCast(i), .message = "no valence state fits the bonds of this atom" };
                return error.NoValenceState;
            }
        }
    }
    const state_start = try arena.alloc(u32, n + 1);
    for (0..n) |i| {
        state_start[i] = @intCast(all_states.items.len);
        try all_states.appendSlice(arena, state_lists[i].items);
    }
    state_start[n] = @intCast(all_states.items.len);

    // Canonical order of the atoms.
    var tmp_mol = Mol.init(arena);
    for (0..n) |i| {
        const q: i8 = if (problem.charges) |c| c[i] orelse 0 else 0;
        _ = try tmp_mol.addAtom(.{ .atomic_num = problem.atomic_nums[i], .formal_charge = q, .no_implicit = true });
    }
    for (bonds, 0..) |b, i| {
        const fixed: ?u8 = if (problem.fixed_orders) |f| f[i] else null;
        const order: mol_mod.BondOrder = switch (fixed orelse 1) {
            2 => .double,
            3 => .triple,
            else => .single,
        };
        _ = try tmp_mol.addBond(b[0], b[1], order);
    }
    const ring_info = try tmp_mol.ringInfo();
    const ranks = try canon.rankAtoms(arena, &tmp_mol, ring_info, .{ .stereo = false });
    const bond_in_ring = try arena.alloc(bool, bonds.len);
    for (bond_in_ring, 0..) |*r, b| r.* = ring_info.isBondInRing(@intCast(b));
    const small_ring = try arena.alloc(bool, n);
    for (small_ring, 0..) |*r, i| {
        const size = ring_info.minAtomRingSize(@intCast(i));
        r.* = size > 0 and size <= 7;
    }
    const canonical = try arena.alloc(u32, n);
    for (ranks, 0..) |r, i| canonical[r] = @intCast(i);

    // Components: atoms that may need orders, joined by free bonds.
    const comp = try arena.alloc(u32, n);
    @memset(comp, none);
    var comp_atoms: std.ArrayList([]u32) = .empty;
    var stack: std.ArrayList(u32) = .empty;
    var members: std.ArrayList(u32) = .empty;
    for (canonical) |seed| {
        if (comp[seed] != none) continue;
        const n_states = state_start[seed + 1] - state_start[seed];
        if (max_need[seed] == 0 and n_states == 1) continue;
        const c: u32 = @intCast(comp_atoms.items.len);
        members.clearRetainingCapacity();
        stack.clearRetainingCapacity();
        try stack.append(arena, seed);
        comp[seed] = c;
        while (stack.pop()) |a| {
            try members.append(arena, a);
            if (max_need[a] == 0) continue;
            for (atom_bonds[a].items) |b| {
                if (!is_free[b]) continue;
                const other = if (bonds[b][0] == a) bonds[b][1] else bonds[b][0];
                if (max_need[other] == 0 or comp[other] != none) continue;
                comp[other] = c;
                try stack.append(arena, other);
            }
        }
        std.mem.sort(u32, members.items, ranks, struct {
            fn f(r: []const u32, a: u32, b: u32) bool {
                return r[a] < r[b];
            }
        }.f);
        try comp_atoms.append(arena, try arena.dupe(u32, members.items));
    }
    const n_comp = comp_atoms.items.len;
    const comp_bonds = try arena.alloc([]u32, n_comp);
    {
        const lists = try arena.alloc(std.ArrayList(u32), n_comp);
        @memset(lists, .empty);
        for (free_list.items) |b| {
            const c0 = comp[bonds[b][0]];
            if (c0 == none or c0 != comp[bonds[b][1]]) continue;
            if (max_need[bonds[b][0]] == 0 or max_need[bonds[b][1]] == 0) continue;
            try lists[c0].append(arena, b);
        }
        for (lists, 0..) |l, c| comp_bonds[c] = l.items;
    }

    var solver: Solver = .{
        .arena = arena,
        .problem = problem,
        .n = n,
        .atom_bonds = atom_bonds,
        .bond_in_ring = bond_in_ring,
        .small_ring = small_ring,
        .leaf_extra = try arena.alloc(u8, bonds.len),
        .states = all_states.items,
        .state_start = state_start,
        .choice = try arena.alloc(u8, n),
        .free = free_list.items,
        .canonical = canonical,
        .component = comp,
        .comp_atoms = comp_atoms.items,
        .comp_bonds = comp_bonds,
        .vars = &.{},
        .completes = &.{},
        .suffix_min = &.{},
        .suffix_max = &.{},
        .target = problem.total_charge,
    };
    @memset(solver.choice, 0);

    // Variables in component order, canonical within; the charge of the
    // atoms that have a single state is fixed.
    var vars: std.ArrayList(u32) = .empty;
    var completes: std.ArrayList(u32) = .empty;
    var fixed_charge: i32 = 0;
    for (0..n) |i| {
        if (state_start[i + 1] - state_start[i] == 1) fixed_charge += all_states.items[state_start[i]].charge;
    }
    for (comp_atoms.items, 0..) |atoms, c| {
        var last: ?usize = null;
        for (atoms) |a| {
            if (state_start[a + 1] - state_start[a] > 1) {
                try vars.append(arena, a);
                try completes.append(arena, none);
                last = completes.items.len - 1;
            }
        }
        if (last) |l| {
            completes.items[l] = @intCast(c);
        } else if (!try solver.feasible(@intCast(c), null)) {
            if (diag) |d| d.* = .{ .atom = atoms[0], .message = "bond orders cannot satisfy the valences" };
            return error.NoBondOrders;
        }
    }
    solver.vars = vars.items;
    solver.completes = completes.items;
    solver.suffix_min = try arena.alloc(i32, vars.items.len + 1);
    solver.suffix_max = try arena.alloc(i32, vars.items.len + 1);
    solver.suffix_min[vars.items.len] = 0;
    solver.suffix_max[vars.items.len] = 0;
    var k = vars.items.len;
    while (k > 0) {
        k -= 1;
        var lo: i32 = std.math.maxInt(i32);
        var hi: i32 = std.math.minInt(i32);
        for (solver.statesOf(vars.items[k])) |s| {
            lo = @min(lo, s.charge);
            hi = @max(hi, s.charge);
        }
        solver.suffix_min[k] = solver.suffix_min[k + 1] + lo;
        solver.suffix_max[k] = solver.suffix_max[k + 1] + hi;
    }

    // Iterative deepening on the cost.
    while (true) {
        solver.next_bound = std.math.maxInt(u32);
        if (solver.search(0, 0, fixed_charge, 0) catch |err| {
            if (err == error.SearchLimit) {
                if (diag) |d| d.* = .{ .message = "bond order search gave up" };
            }
            return err;
        }) break;
        if (solver.next_bound == std.math.maxInt(u32)) {
            if (diag) |d| d.* = .{ .message = "no bond orders give the requested charge" };
            return error.NoBondOrders;
        }
        solver.bound = solver.next_bound;
    }
    // Second phase: among the choices that cost at most `exocyclic_window`
    // more, the one with the fewest double bonds leaving small rings. If
    // that search runs out of steps, the first choice stands.
    const first = try arena.dupe(u8, solver.choice);
    solver.best_choice = try arena.dupe(u8, solver.choice);
    solver.collect = true;
    solver.bound += exocyclic_window;
    solver.steps = 0;
    @memset(solver.choice, 0);
    if (solver.search(0, 0, fixed_charge, 0)) |_| {
        @memcpy(solver.choice, solver.best_choice);
    } else |err| switch (err) {
        error.SearchLimit => @memcpy(solver.choice, first),
        else => return err,
    }

    const extra = try arena.alloc(u8, bonds.len);
    @memset(extra, 0);
    for (0..n_comp) |c| {
        const ok = try solver.feasible(@intCast(c), extra);
        std.debug.assert(ok);
    }
    var result: Assignment = .{
        .orders = try allocator.alloc(u8, bonds.len),
        .charges = &.{},
        .radicals = &.{},
    };
    errdefer allocator.free(result.orders);
    result.charges = try allocator.alloc(i8, n);
    errdefer allocator.free(result.charges);
    result.radicals = try allocator.alloc(u8, n);
    for (bonds, 0..) |_, i| {
        const fixed: ?u8 = if (problem.fixed_orders) |f| f[i] else null;
        result.orders[i] = fixed orelse 1 + extra[i];
    }
    for (0..n) |i| {
        const s = solver.state(@intCast(i));
        result.charges[i] = s.charge;
        result.radicals[i] = s.radicals;
    }
    return result;
}

/// Symmetry classes of a bare graph (elements and bonds, every bond
/// single, no charges): what the coordinates fix before any bond order is
/// chosen. One class per atom, equal for atoms the graph cannot tell
/// apart. The caller owns the slice.
pub fn connectivityClasses(allocator: Allocator, atomic_nums: []const u8, bonds: []const Pair) Allocator.Error![]u32 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var m = Mol.init(arena);
    for (atomic_nums) |z| _ = try m.addAtom(.{ .atomic_num = z, .no_implicit = true });
    for (bonds) |b| _ = try m.addBond(b[0], b[1], .single);
    const classes = try canon.rankAtoms(arena, &m, try m.ringInfo(), .{ .stereo = false, .break_ties = false });
    return allocator.dupe(u32, classes);
}

/// Removes the chirality and cis/trans marks of a molecule whose bond
/// orders were chosen here that depend on a choice between equivalent
/// resonance forms: the mark sits on an atom with two neighbours the bare
/// graph cannot tell apart (`classes`, by the row of each atom in that
/// graph; `rows` maps the atoms of `m` to those rows) but the chosen bond
/// orders and charges can. The phosphorus of a phosphate with one oxygen
/// written `=O` and the other `[O-]`, or a carbon next to both nitrogens of
/// an imidazolium, would otherwise be a stereocentre whose label depends on
/// which oxygen or nitrogen took the charge, that is, on the atom order.
/// Returns whether anything was removed.
pub fn clearResonanceStereo(allocator: Allocator, m: *Mol, classes: []const u32, rows: []const AtomIdx) Allocator.Error!bool {
    var any_stereo = false;
    for (m.atoms.items) |a| any_stereo = any_stereo or a.chiral_tag != .none;
    for (m.bonds.items) |b| any_stereo = any_stereo or b.stereo != .none;
    if (!any_stereo) return false;
    const final = try canon.rankAtoms(allocator, m, try m.ringInfo(), .{ .stereo = false, .break_ties = false });
    defer allocator.free(final);
    const Check = struct {
        fn ambiguous(mol: *const Mol, cls: []const u32, rw: []const AtomIdx, fin: []const u32, atom: AtomIdx) bool {
            const nb = mol.bondsOf(atom);
            for (nb, 0..) |bi, i| {
                const x = mol.neighbor(atom, bi);
                for (nb[i + 1 ..]) |bj| {
                    const y = mol.neighbor(atom, bj);
                    if (cls[rw[x]] == cls[rw[y]] and fin[x] != fin[y]) return true;
                }
            }
            return false;
        }
    };
    var changed = false;
    for (m.atoms.items, 0..) |*a, i| {
        if (a.chiral_tag == .none) continue;
        if (Check.ambiguous(m, classes, rows, final, @intCast(i))) {
            a.chiral_tag = .none;
            changed = true;
        }
    }
    for (m.bonds.items) |*b| {
        if (b.stereo == .none) continue;
        if (Check.ambiguous(m, classes, rows, final, b.begin) or Check.ambiguous(m, classes, rows, final, b.end)) {
            b.stereo = .none;
            changed = true;
        }
    }
    if (changed) try stereo_mod.cleanup(allocator, m);
    return changed;
}

// ---------------------------------------------------------------------------
// On molecules

pub const Options = struct {
    connect: ConnectOptions = .{},
    /// Net charge of the molecule; null for as few charges as possible.
    charge: ?i32 = 0,
    max_steps: usize = default_max_steps,
    diagnostic: ?*Diagnostic = null,
};

pub const Error = OrderError || error{
    /// The molecule has no 3D coordinates.
    NoCoordinates,
};

/// Replaces the bonds of `m` by single bonds between the atoms that its
/// coordinates place close enough, and makes every atom take no implicit
/// hydrogens. The molecule is left bare, for `builder.perceive`.
pub fn determineConnectivity(allocator: Allocator, m: *Mol, options: ConnectOptions) Error!void {
    const coords = m.coords orelse return error.NoCoordinates;
    const z = try allocator.alloc(u8, m.numAtoms());
    defer allocator.free(z);
    for (m.atoms.items, 0..) |a, i| z[i] = a.atomic_num;
    const pairs = try connect(allocator, z, coords, options);
    defer allocator.free(pairs);

    var out = Mol.init(m.allocator);
    errdefer out.deinit();
    for (m.atoms.items) |a| {
        var atom = a;
        atom.no_implicit = true;
        atom.explicit_hs = 0;
        atom.chiral_tag = .none;
        atom.nontet = .none;
        atom.explicit_valence = -1;
        atom.implicit_hs = -1;
        _ = try out.addAtom(atom);
    }
    for (pairs) |p| _ = try out.addBond(p[0], p[1], .single);
    try out.setCoords(coords, m.coords_3d);
    m.deinit();
    m.* = out;
}

/// Sets the order of every bond of `m` and the formal charge and radicals
/// of every atom, for the net charge in `options`. Existing orders and
/// charges are ignored; every hydrogen must be an atom.
pub fn determineBondOrders(allocator: Allocator, m: *Mol, options: Options) Error!void {
    const n = m.numAtoms();
    const z = try allocator.alloc(u8, n);
    defer allocator.free(z);
    for (m.atoms.items, 0..) |a, i| z[i] = a.atomic_num;
    const pairs = try allocator.alloc(Pair, m.numBonds());
    defer allocator.free(pairs);
    for (m.bonds.items, 0..) |b, i| pairs[i] = .{ b.begin, b.end };
    var result = try assignOrders(allocator, .{
        .atomic_nums = z,
        .bonds = pairs,
        .total_charge = options.charge,
        .max_steps = options.max_steps,
        .diagnostic = options.diagnostic,
    });
    defer result.deinit(allocator);
    for (m.bonds.items, 0..) |*b, i| {
        b.order = switch (result.orders[i]) {
            2 => .double,
            3 => .triple,
            else => .single,
        };
        b.is_aromatic = false;
        b.stereo = .none;
        b.dir = .none;
    }
    for (m.atoms.items, 0..) |*a, i| {
        a.formal_charge = result.charges[i];
        a.radical_electrons = result.radicals[i];
        a.no_implicit = true;
        a.is_aromatic = false;
        a.explicit_valence = -1;
        a.implicit_hs = -1;
    }
    m.invalidateRings();
}

/// `determineConnectivity` followed by `determineBondOrders`.
pub fn determineBonds(allocator: Allocator, m: *Mol, options: Options) Error!void {
    try determineConnectivity(allocator, m, options.connect);
    if (m.numAtoms() <= 1) return;
    try determineBondOrders(allocator, m, options);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const builder = @import("builder.zig");
const smiles_writer = @import("smiles_writer.zig");

fn expectFromXyz(expected: []const u8, z: []const u8, coords: []const Coord, charge: ?i32) !void {
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    for (z) |e| _ = try m.addAtom(.{ .atomic_num = e });
    try m.setCoords(coords, true);
    try determineBonds(testing.allocator, &m, .{ .charge = charge });
    try builder.perceive(testing.allocator, &m, .{});
    const smiles = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings(expected, smiles);

    // Any other atom order gives the same molecule.
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const perm = try testing.allocator.alloc(u32, z.len);
    defer testing.allocator.free(perm);
    for (perm, 0..) |*p, i| p.* = @intCast(i);
    for (0..5) |_| {
        rnd.shuffle(u32, perm);
        var s = Mol.init(testing.allocator);
        defer s.deinit();
        const c2 = try testing.allocator.alloc(Coord, z.len);
        defer testing.allocator.free(c2);
        for (perm, 0..) |p, i| {
            _ = try s.addAtom(.{ .atomic_num = z[p] });
            c2[i] = coords[p];
        }
        try s.setCoords(c2, true);
        try determineBonds(testing.allocator, &s, .{ .charge = charge });
        try builder.perceive(testing.allocator, &s, .{});
        const again = try smiles_writer.write(testing.allocator, &s, .{});
        defer testing.allocator.free(again);
        try testing.expectEqualStrings(expected, again);
    }
}

test "bond orders and charges from 3D coordinates" {
    try expectFromXyz("C[N+]([O-])=O", &.{ 6, 7, 8, 8, 1, 1, 1 }, &.{
        .{ -0.646, -0.113, 0.026 }, .{ 0.818, 0.019, -0.031 },   .{ 1.546, -0.968, -0.187 }, .{ 1.332, 1.309, 0.100 },
        .{ -1.040, 0.271, 0.997 },  .{ -0.973, -1.133, -0.188 }, .{ -1.037, 0.615, -0.718 },
    }, 0);
    const glycine = [_]Coord{
        .{ -1.104, 0.227, -0.176 }, .{ 0.074, -0.453, 0.369 },  .{ 1.299, 0.192, -0.158 },   .{ 1.269, 1.181, -0.958 },
        .{ 2.516, -0.336, 0.265 },  .{ -0.932, 1.244, -0.295 }, .{ -1.320, -0.240, -1.094 }, .{ -1.880, 0.020, 0.494 },
        .{ 0.092, -0.326, 1.478 },  .{ -0.013, -1.509, 0.075 },
    };
    const glycine_z = [_]u8{ 7, 6, 6, 8, 8, 1, 1, 1, 1, 1 };
    try expectFromXyz("[NH3+]CC([O-])=O", &glycine_z, &glycine, 0);
    try expectFromXyz("[NH3+]CC([O-])=O", &glycine_z, &glycine, null);
    try expectFromXyz("Cc1ccncc1", &.{ 6, 6, 6, 6, 7, 6, 6, 1, 1, 1, 1, 1, 1, 1 }, &.{
        .{ -1.951, -0.128, -0.084 }, .{ -0.469, -0.022, -0.016 }, .{ 0.283, -1.178, -0.012 },  .{ 1.658, -1.094, 0.051 },
        .{ 2.257, 0.124, 0.108 },    .{ 1.517, 1.266, 0.105 },    .{ 0.139, 1.219, 0.043 },    .{ -2.393, 0.905, -0.117 },
        .{ -2.367, -0.717, 0.757 },  .{ -2.274, -0.644, -1.024 }, .{ -0.236, -2.137, -0.059 }, .{ 2.283, -1.982, 0.056 },
        .{ 2.011, 2.248, 0.152 },    .{ -0.459, 2.140, 0.040 },
    }, 0);
}

test "stereo comes from the coordinates" {
    const alanine = [_]Coord{
        .{ -1.167, -0.685, -0.507 }, .{ -0.207, 0.130, 0.360 },  .{ -0.655, 1.507, 0.238 },  .{ 1.198, -0.044, -0.095 },
        .{ 1.834, 0.959, -0.518 },   .{ 1.801, -1.312, -0.049 }, .{ -1.604, 0.008, -1.240 }, .{ -0.632, -1.535, -0.938 },
        .{ -1.920, -1.116, 0.204 },  .{ -0.244, -0.224, 1.410 }, .{ 0.173, 2.095, 0.484 },   .{ -1.343, 1.657, 1.009 },
        .{ 2.765, -1.439, -0.359 },
    };
    try expectFromXyz("C[C@H](N)C(=O)O", &.{ 6, 6, 7, 6, 8, 8, 1, 1, 1, 1, 1, 1, 1 }, &alanine, 0);
    try expectFromXyz("C/C=C/C#N", &.{ 6, 6, 6, 6, 7, 1, 1, 1, 1, 1 }, &.{
        .{ -1.537, -0.008, -0.005 }, .{ -0.099, -0.395, -0.083 }, .{ 0.884, 0.455, 0.093 },   .{ 2.250, 0.015, 0.003 },
        .{ 3.354, -0.327, -0.085 },  .{ -1.666, 1.065, 0.277 },   .{ -2.001, -0.634, 0.786 }, .{ -1.962, -0.229, -0.995 },
        .{ 0.123, -1.431, -0.297 },  .{ 0.654, 1.490, 0.306 },
    }, 0);
}

test "the net charge decides" {
    // Acetate.
    const z = [_]u8{ 6, 6, 8, 8, 1, 1, 1 };
    const coords = [_]Coord{
        .{ -0.677, -0.031, -0.019 }, .{ 0.804, -0.014, 0.013 }, .{ 1.362, 1.108, 0.098 },    .{ 1.589, -1.130, -0.044 },
        .{ -0.944, 0.802, -0.711 },  .{ -1.051, 0.256, 1.007 }, .{ -1.083, -0.992, -0.345 },
    };
    try expectFromXyz("CC([O-])=O", &z, &coords, -1);
    try expectFromXyz("CC([O-])=O", &z, &coords, null);
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    for (z) |e| _ = try m.addAtom(.{ .atomic_num = e });
    try m.setCoords(&coords, true);
    var diag: Diagnostic = .{};
    try testing.expectError(error.NoBondOrders, determineBonds(testing.allocator, &m, .{ .charge = 3, .diagnostic = &diag }));
}

test "connectivity rules" {
    // Two hydrogens 0.75 A apart, each 1.0 A from its own carbon: the H-H
    // contact is dropped.
    const z = [_]u8{ 6, 1, 1, 6 };
    const coords = [_]Coord{ .{ 0, 0, 0 }, .{ 1.0, 0, 0 }, .{ 1.75, 0, 0 }, .{ 2.75, 0, 0 } };
    const pairs = try connect(testing.allocator, &z, &coords, .{});
    defer testing.allocator.free(pairs);
    try testing.expectEqualSlices(Pair, &.{ .{ 0, 1 }, .{ 2, 3 } }, pairs);
    const loose = try connect(testing.allocator, &z, &coords, .{ .method = .covalent_factor, .cov_factor = 1.3 });
    defer testing.allocator.free(loose);
    try testing.expectEqualSlices(Pair, &.{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 } }, loose);

    // A flat four-membered ring with 1.38 A sides: the diagonals (1.95 A)
    // pass the distance rule but are not bonds.
    const square = [_]Coord{ .{ 0, 0, 0 }, .{ 1.38, 0, 0 }, .{ 1.38, 1.38, 0 }, .{ 0, 1.38, 0 } };
    const ring = try connect(testing.allocator, &.{ 6, 6, 6, 6 }, &square, .{});
    defer testing.allocator.free(ring);
    try testing.expectEqualSlices(Pair, &.{ .{ 0, 1 }, .{ 0, 3 }, .{ 1, 2 }, .{ 2, 3 } }, ring);
}

test "assignOrders refuses a graph that is not simple" {
    const z = [_]u8{ 6, 6 };
    var diag: Diagnostic = .{};
    try testing.expectError(error.DuplicateBond, assignOrders(testing.allocator, .{ .atomic_nums = &z, .bonds = &.{ .{ 0, 1 }, .{ 1, 0 } }, .diagnostic = &diag }));
    try testing.expectError(error.SelfBond, assignOrders(testing.allocator, .{ .atomic_nums = &z, .bonds = &.{.{ 1, 1 }} }));
    try testing.expectError(error.InvalidAtomIndex, assignOrders(testing.allocator, .{ .atomic_nums = &z, .bonds = &.{.{ 0, 2 }} }));
}
