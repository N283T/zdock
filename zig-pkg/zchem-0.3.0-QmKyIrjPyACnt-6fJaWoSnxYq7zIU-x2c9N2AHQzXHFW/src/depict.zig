//! 2D coordinate generation (depiction layout).
//!
//! The layout follows the classic recipe, in the spirit of RDKit's depictor
//! without reproducing its coordinates:
//!
//! 1. Ring systems (atoms joined by non-bridge bonds) are laid out on their
//!    own: the first ring as a regular polygon, every further ring as an arc
//!    of new atoms between the atoms it shares with what is already there.
//!    That covers fused rings (the arc completes a regular polygon), bridged
//!    rings and, with a special case, spiro rings. Cages and other systems
//!    the ring-by-ring assembly leaves with overlaps are compared against a
//!    stress-majorization layout on graph distances, and the better of the
//!    two is kept. The adamantane skeleton has a drawing of its own.
//! 2. Each fragment is assembled breadth-first from its largest ring system
//!    (or from the end of its longest chain): chains as a 120 degree zigzag,
//!    substituents evenly in the largest free angle, ring systems attached
//!    as rigid bodies. Cis/trans double bonds decide the side a substituent
//!    goes to; a trans double bond in a large ring is made by folding one of
//!    its atoms into the ring.
//! 3. Collisions are reduced by flipping or slightly rotating the part of
//!    the molecule behind an acyclic bond, and atoms still on top of each
//!    other are pushed apart.
//! 4. Fragments are turned so that their long axis is horizontal and set
//!    side by side.
//!
//! The same molecule always gives the same drawing; no hash-map iteration
//! or address enters the result. To keep the drawing independent of the
//! order of the atoms as well, choices are made by a graph invariant
//! (`Layout.prio`) and by rules that do not care which way round the
//! drawing so far happens to be; atom indices decide only between atoms the
//! invariant cannot tell apart, and in the clean-up pass.
//!
//! Every loop is bounded: the stress iteration and the clean-up passes run
//! for a fixed number of rounds and stop after a fixed amount of work, so a
//! molecule that cannot be drawn without overlap (a large dendrimer) gets a
//! crowded drawing instead of a long wait.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;

pub const Options = struct {
    /// Length of a bond in the drawing.
    bond_length: f64 = 1.5,
    /// Resolve collisions by flipping and rotating substituents.
    cleanup: bool = true,
    /// Atoms that must end up at the given coordinates (in the units of
    /// `bond_length`); the rest of their fragment is laid out around them.
    /// Used to draw a molecule on top of a reference depiction (see
    /// `depict_align`). Atoms in other fragments than the first one listed
    /// are ignored. A ring system with some atoms fixed is a rigid body
    /// fitted to them, so the fit is exact only when the reference has the
    /// ring system's shape.
    fixed: []const FixedAtom = &.{},
};

pub const FixedAtom = struct { atom: AtomIdx, x: f64, y: f64 };

pub const Report = struct {
    /// Stereo double bonds whose drawn geometry does not show their
    /// configuration. Tetrahedral centres are not counted here: whether one
    /// can be drawn is known only when wedges are chosen
    /// (`coord_stereo.wedgesFromChiralTags`).
    undrawn_double_bonds: usize = 0,
};

const Vec = [2]f64;
const none = std.math.maxInt(u32);
const pi = std.math.pi;
const tau = 2.0 * std.math.pi;

fn vadd(a: Vec, b: Vec) Vec {
    return .{ a[0] + b[0], a[1] + b[1] };
}

fn vsub(a: Vec, b: Vec) Vec {
    return .{ a[0] - b[0], a[1] - b[1] };
}

fn vscale(a: Vec, s: f64) Vec {
    return .{ a[0] * s, a[1] * s };
}

fn vdot(a: Vec, b: Vec) f64 {
    return a[0] * b[0] + a[1] * b[1];
}

fn vcross(a: Vec, b: Vec) f64 {
    return a[0] * b[1] - a[1] * b[0];
}

fn vlen(a: Vec) f64 {
    return @sqrt(vdot(a, a));
}

fn dist(a: Vec, b: Vec) f64 {
    return vlen(vsub(a, b));
}

fn unit(angle: f64) Vec {
    return .{ libm.cos(angle), libm.sin(angle) };
}

fn angleOf(v: Vec) f64 {
    return std.math.atan2(v[1], v[0]);
}

fn rotated(v: Vec, angle: f64) Vec {
    const c = libm.cos(angle);
    const s = libm.sin(angle);
    return .{ v[0] * c - v[1] * s, v[0] * s + v[1] * c };
}

/// Mirror image of `p` in the line through `a` and `b`.
fn reflected(p: Vec, a: Vec, b: Vec) Vec {
    const axis = vsub(b, a);
    const len_sq = vdot(axis, axis);
    if (len_sq < 1e-18) return p;
    const rel = vsub(p, a);
    const along = vscale(axis, vdot(rel, axis) / len_sq);
    return vadd(a, vsub(vscale(along, 2), rel));
}

/// Distance from `p` to the segment `a`-`b`, or null when the foot of the
/// perpendicular lies outside the segment.
fn distToSegment(p: Vec, a: Vec, b: Vec) ?f64 {
    const axis = vsub(b, a);
    const len_sq = vdot(axis, axis);
    if (len_sq < 1e-18) return null;
    const t = vdot(vsub(p, a), axis) / len_sq;
    if (t <= 0 or t >= 1) return null;
    return @abs(vcross(axis, vsub(p, a))) / @sqrt(len_sq);
}

fn mix(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// A ring used for the layout: atoms in walk order.
/// A rotation, optionally preceded by a mirror image (y -> -y), and a
/// translation: `p -> R * m(p - from_centre) + to_centre`.
pub const Fit = struct {
    mirror: bool,
    cos: f64,
    sin: f64,
    from_centre: Vec,
    to_centre: Vec,
    rms: f64,

    pub fn apply(self: Fit, p: Vec) Vec {
        var d = vsub(p, self.from_centre);
        if (self.mirror) d[1] = -d[1];
        return vadd(self.to_centre, .{ self.cos * d[0] - self.sin * d[1], self.sin * d[0] + self.cos * d[1] });
    }
};

/// Least-squares fit of `from` onto `to` with a rotation and translation,
/// or with a mirror image as well when that fits better by more than
/// rounding. Equal-length slices of at least one point.
pub fn fitSimilarity(from: []const Vec, to: []const Vec) Fit {
    return fitWith(from, to, true);
}

pub fn fitRigid(from: []const Vec, to: []const Vec, allow_mirror: bool) Fit {
    return fitWith(from, to, allow_mirror);
}

fn fitWith(from: []const Vec, to: []const Vec, allow_mirror: bool) Fit {
    const n: f64 = @floatFromInt(from.len);
    var cf: Vec = .{ 0, 0 };
    var ct: Vec = .{ 0, 0 };
    for (from, to) |p, q| {
        cf = vadd(cf, p);
        ct = vadd(ct, q);
    }
    cf = vscale(cf, 1 / n);
    ct = vscale(ct, 1 / n);
    var best: Fit = undefined;
    var have = false;
    const modes: []const bool = if (allow_mirror) &.{ false, true } else &.{false};
    for (modes) |mirror| {
        var dot_sum: f64 = 0;
        var cross_sum: f64 = 0;
        for (from, to) |p, q| {
            var a = vsub(p, cf);
            if (mirror) a[1] = -a[1];
            const b = vsub(q, ct);
            dot_sum += a[0] * b[0] + a[1] * b[1];
            cross_sum += a[0] * b[1] - a[1] * b[0];
        }
        const norm = @sqrt(dot_sum * dot_sum + cross_sum * cross_sum);
        var fit: Fit = .{
            .mirror = mirror,
            .cos = if (norm < 1e-12) 1 else dot_sum / norm,
            .sin = if (norm < 1e-12) 0 else cross_sum / norm,
            .from_centre = cf,
            .to_centre = ct,
            .rms = 0,
        };
        var sq: f64 = 0;
        for (from, to) |p, q| {
            const d = vsub(fit.apply(p), q);
            sq += d[0] * d[0] + d[1] * d[1];
        }
        fit.rms = @sqrt(sq / n);
        if (!have or fit.rms < best.rms - 1e-9) best = fit;
        have = true;
    }
    return best;
}

const Ring = struct {
    atoms: []AtomIdx,
    /// Order-independent key for choosing between rings.
    key: u64,
    done: bool = false,
};

const System = struct {
    /// Atoms of the ring system, ordered by priority.
    atoms: []AtomIdx,
    /// Indices into `Layout.rings`.
    rings: []u32,
};

/// A drawn neighbour of an atom and the direction it lies in.
const Drawn = struct {
    angle: f64,
    atom: AtomIdx,
};

const Clash = struct {
    a: AtomIdx,
    b: AtomIdx,
    penalty: f64,
};

const Layout = struct {
    arena: Allocator,
    mol: *const Mol,
    n: usize,
    /// Positions in units of one bond length.
    pos: []Vec,
    /// Atom has its final position within its fragment.
    placed: []bool,
    /// Atom has a position in the frame of its ring system.
    local: []bool,
    /// Graph invariant; ties are broken by atom index.
    prio: []u64,
    ring_bond: []bool,
    /// The atom from which each atom was placed during assembly, or `none`.
    placed_by: []u32,
    sys_of: []u32,
    frag_of: []u32,
    /// Atoms with positions that clean-up must not move (`Options.fixed`).
    frozen: []bool,
    rings: []Ring,
    systems: []System,
    queue: std.ArrayList(AtomIdx) = .empty,
    /// Steps spent in the clean-up of the current fragment, and the number
    /// at which it gives up. Keeps crowded giants (a dendrimer drawn onto
    /// itself) from taking quadratic time over and over.
    work: usize = 0,
    work_limit: usize = 0,
    // Scratch space.
    stamp: []u32,
    stamp_now: u32 = 0,
    parent: []u32,
    drawn: std.ArrayList(Drawn) = .empty,
    todo: std.ArrayList(AtomIdx) = .empty,
    dirs: std.ArrayList(f64) = .empty,
    points: std.ArrayList(Vec) = .empty,
    best_points: std.ArrayList(Vec) = .empty,
    sorted: std.ArrayList(AtomIdx) = .empty,
    clashes: std.ArrayList(Clash) = .empty,
    side: std.ArrayList(AtomIdx) = .empty,
    saved: std.ArrayList(Vec) = .empty,

    fn before(self: *const Layout, a: AtomIdx, b: AtomIdx) bool {
        if (self.prio[a] != self.prio[b]) return self.prio[a] < self.prio[b];
        return a < b;
    }

    fn sortByPriority(self: *const Layout, atoms: []AtomIdx) void {
        std.mem.sort(AtomIdx, atoms, self, struct {
            fn less(ctx: *const Layout, a: AtomIdx, b: AtomIdx) bool {
                return ctx.before(a, b);
            }
        }.less);
    }

    fn nextStamp(self: *Layout) u32 {
        self.stamp_now += 1;
        return self.stamp_now;
    }

    // -----------------------------------------------------------------
    // Graph analysis

    /// An invariant per atom that does not depend on atom order: element,
    /// charge and connectivity, refined over neighbours a few times.
    fn computePriorities(self: *Layout) Allocator.Error!void {
        const mol = self.mol;
        var cur = self.prio;
        var next = try self.arena.alloc(u64, self.n);
        for (mol.atoms.items, 0..) |a, i| {
            const charge: u64 = @intCast(@as(i64, a.formal_charge) + 128);
            cur[i] = mix(@as(u64, a.atomic_num) | (@as(u64, mol.degree(@intCast(i))) << 8) |
                (charge << 24) | (@as(u64, a.isotope) << 32) | (@as(u64, a.totalHs()) << 48));
        }
        const rounds = @min(self.n, 12);
        for (0..rounds) |_| {
            for (0..self.n) |i| {
                var sum = mix(cur[i] ^ 0x5bd1e995);
                for (mol.bondsOf(@intCast(i))) |bi| {
                    const b = mol.bonds.items[bi];
                    // Which bonds of an aromatic ring are the double ones
                    // is an accident of atom order.
                    const order: u64 = if (b.is_aromatic) @backingInt(mol_mod.BondOrder.aromatic) else @backingInt(b.order);
                    sum +%= mix(cur[b.other(@intCast(i))] +% order *% 0x2545f4914f6cdd1d);
                }
                next[i] = sum;
            }
            std.mem.swap([]u64, &cur, &next);
        }
        self.prio = cur;
    }

    /// Marks every bond that lies on a cycle of the full graph, dative and
    /// zero-order bonds included.
    fn findRingBonds(self: *Layout) Allocator.Error!void {
        const mol = self.mol;
        const Frame = struct { atom: u32, parent_bond: u32, next: u32 };
        const disc = try self.arena.alloc(u32, self.n);
        const low = try self.arena.alloc(u32, self.n);
        @memset(disc, 0);
        @memset(self.ring_bond, true);
        var stack: std.ArrayList(Frame) = .empty;
        var counter: u32 = 0;
        for (0..self.n) |root| {
            if (disc[root] != 0) continue;
            counter += 1;
            disc[root] = counter;
            low[root] = counter;
            try stack.append(self.arena, .{ .atom = @intCast(root), .parent_bond = none, .next = 0 });
            while (stack.items.len > 0) {
                const top = &stack.items[stack.items.len - 1];
                const atom = top.atom;
                const bonds = mol.bondsOf(atom);
                if (top.next < bonds.len) {
                    const bi = bonds[top.next];
                    top.next += 1;
                    if (bi == top.parent_bond) continue;
                    const v = mol.neighbor(atom, bi);
                    if (disc[v] != 0) {
                        low[atom] = @min(low[atom], disc[v]);
                    } else {
                        counter += 1;
                        disc[v] = counter;
                        low[v] = counter;
                        try stack.append(self.arena, .{ .atom = v, .parent_bond = bi, .next = 0 });
                    }
                } else {
                    const frame = stack.pop().?;
                    if (stack.items.len > 0) {
                        const up = stack.items[stack.items.len - 1].atom;
                        low[up] = @min(low[up], low[frame.atom]);
                        if (low[frame.atom] > disc[up]) self.ring_bond[frame.parent_bond] = false;
                    }
                }
            }
        }
    }

    /// Connected components of the whole graph.
    fn findFragments(self: *Layout) Allocator.Error!u32 {
        @memset(self.frag_of, none);
        var count: u32 = 0;
        for (0..self.n) |root| {
            if (self.frag_of[root] != none) continue;
            self.queue.clearRetainingCapacity();
            try self.queue.append(self.arena, @intCast(root));
            self.frag_of[root] = count;
            var head: usize = 0;
            while (head < self.queue.items.len) : (head += 1) {
                const a = self.queue.items[head];
                for (self.mol.bondsOf(a)) |bi| {
                    const nb = self.mol.neighbor(a, bi);
                    if (self.frag_of[nb] != none) continue;
                    self.frag_of[nb] = count;
                    try self.queue.append(self.arena, nb);
                }
            }
            count += 1;
        }
        return count;
    }

    /// Groups ring atoms into ring systems and collects the rings to lay
    /// out: the perceived rings, plus a shortest cycle through every ring
    /// bond none of them covers (cycles closed by dative bonds, macrocycles
    /// of which ring perception reports only some).
    fn findSystems(self: *Layout, info: *const @import("rings.zig").RingInfo) Allocator.Error!void {
        const mol = self.mol;
        @memset(self.sys_of, none);
        var sys_atoms: std.ArrayList(std.ArrayList(AtomIdx)) = .empty;
        for (mol.bonds.items, 0..) |b, bi| {
            if (!self.ring_bond[bi] or self.sys_of[b.begin] != none) continue;
            const id: u32 = @intCast(sys_atoms.items.len);
            var members: std.ArrayList(AtomIdx) = .empty;
            try members.append(self.arena, b.begin);
            self.sys_of[b.begin] = id;
            var head: usize = 0;
            while (head < members.items.len) : (head += 1) {
                const a = members.items[head];
                for (mol.bondsOf(a)) |bj| {
                    if (!self.ring_bond[bj]) continue;
                    const nb = mol.neighbor(a, bj);
                    if (self.sys_of[nb] != none) continue;
                    self.sys_of[nb] = id;
                    try members.append(self.arena, nb);
                }
            }
            try sys_atoms.append(self.arena, members);
        }

        var ring_list: std.ArrayList(Ring) = .empty;
        const covered = try self.arena.alloc(bool, mol.numBonds());
        @memset(covered, false);
        for (info.atom_rings, info.bond_rings) |atoms, bonds| {
            if (atoms.len < 3) continue;
            for (bonds) |bi| covered[bi] = true;
            try ring_list.append(self.arena, .{ .atoms = try self.arena.dupe(AtomIdx, atoms), .key = 0 });
        }
        const via = try self.arena.alloc(u32, self.n);
        for (mol.bonds.items, 0..) |b, bi| {
            if (!self.ring_bond[bi] or covered[bi]) continue;
            // Breadth-first search from one end to the other without the
            // bond itself.
            const mark = self.nextStamp();
            self.queue.clearRetainingCapacity();
            try self.queue.append(self.arena, b.begin);
            self.stamp[b.begin] = mark;
            self.parent[b.begin] = none;
            var head: usize = 0;
            var found = false;
            search: while (head < self.queue.items.len) : (head += 1) {
                const a = self.queue.items[head];
                for (mol.bondsOf(a)) |bj| {
                    if (bj == bi or !self.ring_bond[bj]) continue;
                    const nb = mol.neighbor(a, bj);
                    if (self.stamp[nb] == mark) continue;
                    self.stamp[nb] = mark;
                    self.parent[nb] = a;
                    via[nb] = bj;
                    if (nb == b.end) {
                        found = true;
                        break :search;
                    }
                    try self.queue.append(self.arena, nb);
                }
            }
            if (!found) continue;
            var atoms: std.ArrayList(AtomIdx) = .empty;
            var cur = b.end;
            while (cur != none) : (cur = self.parent[cur]) {
                try atoms.append(self.arena, cur);
                if (self.parent[cur] != none) covered[via[cur]] = true;
            }
            covered[bi] = true;
            try ring_list.append(self.arena, .{ .atoms = atoms.items, .key = 0 });
        }
        for (ring_list.items) |*r| {
            var key: u64 = r.atoms.len;
            for (r.atoms) |a| key +%= mix(self.prio[a]);
            r.key = key;
        }
        std.mem.sort(Ring, ring_list.items, {}, struct {
            fn less(_: void, a: Ring, b: Ring) bool {
                if (a.atoms.len != b.atoms.len) return a.atoms.len < b.atoms.len;
                return a.key < b.key;
            }
        }.less);
        self.rings = ring_list.items;

        const ring_lists = try self.arena.alloc(std.ArrayList(u32), sys_atoms.items.len);
        for (ring_lists) |*l| l.* = .empty;
        for (self.rings, 0..) |r, ri| {
            try ring_lists[self.sys_of[r.atoms[0]]].append(self.arena, @intCast(ri));
        }
        self.systems = try self.arena.alloc(System, sys_atoms.items.len);
        for (self.systems, sys_atoms.items, ring_lists) |*s, *members, rl| {
            self.sortByPriority(members.items);
            s.* = .{ .atoms = members.items, .rings = rl.items };
        }
    }

    // -----------------------------------------------------------------
    // Ring systems

    fn placePolygon(self: *Layout, ring: []const AtomIdx, center: Vec, start: f64) void {
        const count: f64 = @floatFromInt(ring.len);
        const radius = 0.5 / libm.sin(pi / count);
        for (ring, 0..) |a, i| {
            if (self.local[a]) continue;
            const angle = start + tau * @as(f64, @floatFromInt(i)) / count;
            self.pos[a] = vadd(center, vscale(unit(angle), radius));
            self.local[a] = true;
        }
    }

    /// `k` points between `a` and `b` on a circular arc with `k + 1` equal
    /// steps of length `step`, bulging to the left of a->b for `side` = 1 and
    /// to the right for -1. On a straight line when the chord is too long.
    fn arcPoints(a: Vec, b: Vec, k: usize, side: f64, step: f64, out: []Vec) void {
        const chord = vsub(b, a);
        const d = vlen(chord);
        const segments: f64 = @floatFromInt(k + 1);
        if (d >= segments * step * 0.9999) {
            for (out, 1..) |*p, i| p.* = vadd(a, vscale(chord, @as(f64, @floatFromInt(i)) / segments));
            return;
        }
        if (d < 1e-6) {
            // The ends coincide: a closed polygon through that point.
            if (k == 1) {
                out[0] = vadd(a, .{ step * side, 0 });
                return;
            }
            const radius = 0.5 * step / libm.sin(pi / segments);
            const center = vadd(a, .{ 0, radius * side });
            const start = angleOf(vsub(a, center));
            for (out, 1..) |*p, i| {
                p.* = vadd(center, vscale(unit(start + tau * @as(f64, @floatFromInt(i)) / segments), radius));
            }
            return;
        }
        // The chord of `segments` steps on a circle of radius 1/u grows as u
        // falls; find the u that gives `d` by bisection.
        var lo: f64 = 0;
        var hi: f64 = 2.0 * libm.sin(pi / segments) / step;
        for (0..60) |_| {
            const u = 0.5 * (lo + hi);
            const half = segments * std.math.asin(@min(1.0, 0.5 * step * u));
            const c = 2.0 * libm.sin(half) / u;
            if (c > d) lo = u else hi = u;
        }
        const radius = 2.0 / (lo + hi);
        const step_angle = 2.0 * std.math.asin(@min(1.0, 0.5 * step / radius));
        const half = 0.5 * segments * step_angle;
        const normal = vscale(Vec{ -chord[1], chord[0] }, side / d);
        const mid = vscale(vadd(a, b), 0.5);
        const center = vsub(mid, vscale(normal, radius * libm.cos(half)));
        const start = angleOf(vsub(a, center));
        for (out, 1..) |*p, i| {
            p.* = vadd(center, vscale(unit(start - side * step_angle * @as(f64, @floatFromInt(i))), radius));
        }
    }

    fn localCentroid(self: *const Layout, atoms: []const AtomIdx) Vec {
        var sum: Vec = .{ 0, 0 };
        var count: f64 = 0;
        for (atoms) |a| {
            if (!self.local[a]) continue;
            sum = vadd(sum, self.pos[a]);
            count += 1;
        }
        return if (count == 0) sum else vscale(sum, 1.0 / count);
    }

    /// How well `points` serve as positions for the atoms of `run`, which
    /// continue the ring from `a` and end at `b`: distance kept from the
    /// atoms and bonds already drawn, less a penalty for bonds that are not
    /// of unit length.
    fn runScore(self: *const Layout, sys: *const System, a: AtomIdx, b: AtomIdx, run: []const AtomIdx, points: []const Vec) f64 {
        const mol = self.mol;
        const id = self.sys_of[a];
        var atom_clear: f64 = 0.8;
        var bond_clear: f64 = 0.4;
        for (sys.atoms) |q| {
            if (!self.local[q]) continue;
            const pq = self.pos[q];
            if (q != a and q != b) {
                for (points) |p| atom_clear = @min(atom_clear, dist(p, pq));
                // Drawn atoms against the new bonds.
                var prev = self.pos[a];
                for (points) |p| {
                    if (distToSegment(pq, prev, p)) |dd| bond_clear = @min(bond_clear, dd);
                    prev = p;
                }
                if (distToSegment(pq, prev, self.pos[b])) |dd| bond_clear = @min(bond_clear, dd);
            }
            // New atoms against the drawn bonds.
            for (mol.bondsOf(q)) |bi| {
                const nb = mol.neighbor(q, bi);
                if (nb < q or self.sys_of[nb] != id or !self.local[nb]) continue;
                for (points) |p| {
                    if (distToSegment(p, pq, self.pos[nb])) |dd| bond_clear = @min(bond_clear, dd);
                }
            }
        }
        var deviation: f64 = 0;
        var prev = self.pos[a];
        for (run, points) |atom, p| {
            deviation = @max(deviation, @abs(dist(prev, p) - 1));
            prev = p;
            for (mol.bondsOf(atom)) |bi| {
                const nb = mol.neighbor(atom, bi);
                if (self.sys_of[nb] != id or !self.local[nb]) continue;
                deviation = @max(deviation, @abs(dist(p, self.pos[nb]) - 1));
            }
        }
        deviation = @max(deviation, @abs(dist(prev, self.pos[b]) - 1));
        return atom_clear + 0.5 * bond_clear - 0.6 * deviation;
    }

    /// Places the run of unplaced atoms `run` of a ring between its placed
    /// ring neighbours `a` and `b`: on an arc to either side, of unit steps
    /// or, where that collides with what is drawn (a bridge across a ring),
    /// of shorter or longer ones.
    fn placeRun(self: *Layout, sys: *const System, a: AtomIdx, b: AtomIdx, run: []const AtomIdx) Allocator.Error!void {
        const mol = self.mol;
        const k = run.len;
        try self.points.resize(self.arena, k);
        try self.best_points.resize(self.arena, k);
        const points = self.points.items;
        var best_score: f64 = -std.math.inf(f64);

        if (k == 1) {
            // An atom held by three or more placed neighbours (a metal in a
            // macrocycle) may sit at their centre.
            var sum: Vec = .{ 0, 0 };
            var count: usize = 0;
            for (mol.bondsOf(run[0])) |bi| {
                const nb = mol.neighbor(run[0], bi);
                if (self.sys_of[nb] != self.sys_of[run[0]] or !self.local[nb]) continue;
                sum = vadd(sum, self.pos[nb]);
                count += 1;
            }
            if (count >= 3) {
                points[0] = vscale(sum, 1.0 / @as(f64, @floatFromInt(count)));
                best_score = self.runScore(sys, a, b, run, points);
                @memcpy(self.best_points.items, points);
            }
        }
        const pa = self.pos[a];
        const pb = self.pos[b];
        const chord = vsub(pb, pa);
        // Try the side away from the rest of the system first.
        const center = self.localCentroid(sys.atoms);
        const first_side: f64 = if (vcross(chord, vsub(center, pa)) > 0) -1 else 1;
        // Scoring is linear in the size of the system; in a system of
        // thousands of atoms the first choice has to do.
        const steps: []const f64 = if (sys.atoms.len > 3000) &.{} else &.{ 1.0, 0.8, 1.25, 0.65, 1.5 };
        if (steps.len == 0 and best_score == -std.math.inf(f64)) {
            arcPoints(pa, pb, k, first_side, 1.0, self.best_points.items);
        }
        for (steps) |step| {
            for ([2]f64{ first_side, -first_side }) |side| {
                arcPoints(pa, pb, k, side, step, points);
                const score = self.runScore(sys, a, b, run, points);
                if (score > best_score + 1e-9) {
                    best_score = score;
                    @memcpy(self.best_points.items, points);
                }
            }
        }
        for (run, self.best_points.items) |atom, p| {
            self.pos[atom] = p;
            self.local[atom] = true;
        }
    }

    /// Directions for `m` new neighbours of `atom`: spread evenly over the
    /// widest angle its drawn neighbours leave free. With `within` set to a
    /// ring system, only the neighbours in that system count as drawn
    /// (positions in its own frame); otherwise those that are `placed`.
    ///
    /// The slots are listed starting next to the one of the two neighbours
    /// bounding the free angle that has the lower priority, so that which
    /// substituent goes where does not depend on whether the drawing so far
    /// happens to be this way round or its mirror image. Between equivalent
    /// neighbours, and with a single one, they run counter-clockwise.
    fn freeSlots(self: *Layout, atom: AtomIdx, within: u32, m: usize) Allocator.Error![]f64 {
        self.drawn.clearRetainingCapacity();
        for (self.mol.bondsOf(atom)) |bi| {
            const nb = self.mol.neighbor(atom, bi);
            const drawn = if (within == none) self.placed[nb] else self.sys_of[nb] == within and self.local[nb];
            if (!drawn) continue;
            var angle = angleOf(vsub(self.pos[nb], self.pos[atom]));
            if (angle < 0) angle += tau;
            try self.drawn.append(self.arena, .{ .angle = angle, .atom = nb });
        }
        try self.dirs.resize(self.arena, m);
        const out = self.dirs.items;
        const drawn = self.drawn.items;
        if (drawn.len == 0) {
            for (out, 0..) |*o, i| o.* = tau * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(m));
            return out;
        }
        std.mem.sort(Drawn, drawn, {}, struct {
            fn less(_: void, x: Drawn, y: Drawn) bool {
                if (x.angle != y.angle) return x.angle < y.angle;
                return x.atom < y.atom;
            }
        }.less);
        // Widest gap; among equally wide ones the gap next to the neighbour
        // of lowest priority.
        var best: usize = 0;
        var best_gap: f64 = -1;
        for (drawn, 0..) |lo, i| {
            const hi = drawn[(i + 1) % drawn.len];
            var gap = hi.angle - lo.angle;
            if (i + 1 == drawn.len) gap += tau;
            const first = @min(self.prio[lo.atom], self.prio[hi.atom]);
            const best_first = @min(self.prio[drawn[best].atom], self.prio[drawn[(best + 1) % drawn.len].atom]);
            if (gap > best_gap + 1e-9 or (gap > best_gap - 1e-9 and first < best_first)) {
                best = i;
                best_gap = gap;
            }
        }
        const lo = drawn[best];
        const hi = drawn[(best + 1) % drawn.len];
        const descending = self.prio[hi.atom] < self.prio[lo.atom];
        for (out, 1..) |*o, i| {
            const k = if (descending) m + 1 - i else i;
            o.* = lo.angle + best_gap * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(m + 1));
        }
        return out;
    }

    /// Number of neighbours of `atom` outside its ring system.
    fn substituents(self: *const Layout, atom: AtomIdx) usize {
        var count: usize = 0;
        for (self.mol.bondsOf(atom)) |bi| {
            count += @intFromBool(self.sys_of[self.mol.neighbor(atom, bi)] != self.sys_of[atom]);
        }
        return count;
    }

    /// Draws a ring system with the graph of adamantane (four bridgeheads,
    /// each pair joined through one atom) the way it is usually seen from
    /// above: three bridgeheads and the atoms between them as a hexagon, the
    /// fourth bridgehead in the middle. Ring-by-ring assembly cannot find
    /// this drawing because its outline is not one of the rings. Returns
    /// false for any other system.
    fn layoutAdamantane(self: *Layout, sys: *const System) bool {
        const mol = self.mol;
        if (sys.atoms.len != 10) return false;
        const id = self.sys_of[sys.atoms[0]];
        var heads: [4]AtomIdx = undefined;
        var n_heads: usize = 0;
        for (sys.atoms) |a| {
            const ring_degree = mol.degree(a) - self.substituents(a);
            if (ring_degree == 3) {
                if (n_heads == 4) return false;
                heads[n_heads] = a;
                n_heads += 1;
            } else if (ring_degree != 2) return false;
        }
        if (n_heads != 4) return false;
        // between[i][j]: the atom that joins bridgeheads i and j.
        var between: [4][4]AtomIdx = @splat(@splat(none));
        for (sys.atoms) |a| {
            if (std.mem.indexOfScalar(AtomIdx, &heads, a) != null) continue;
            var ends: [2]usize = undefined;
            var n_ends: usize = 0;
            for (mol.bondsOf(a)) |bi| {
                const nb = mol.neighbor(a, bi);
                if (self.sys_of[nb] != id) continue;
                ends[n_ends] = std.mem.indexOfScalar(AtomIdx, &heads, nb) orelse return false;
                n_ends += 1;
            }
            if (ends[0] == ends[1] or between[ends[0]][ends[1]] != none) return false;
            between[ends[0]][ends[1]] = a;
            between[ends[1]][ends[0]] = a;
        }
        // The middle is the most crowded place: put there the bridgehead
        // that, with its three neighbours, carries the fewest substituents.
        var middle: usize = 0;
        var middle_load: usize = std.math.maxInt(usize);
        for (heads, 0..) |h, i| {
            var load = 4 * self.substituents(h);
            for (0..4) |j| {
                if (j != i) load += self.substituents(between[i][j]);
            }
            if (load < middle_load) {
                middle = i;
                middle_load = load;
            }
        }
        const radius = 1.15;
        self.pos[heads[middle]] = .{ 0, 0 };
        var corner: usize = 0;
        var corners: [3]usize = undefined;
        for (0..4) |i| {
            if (i == middle) continue;
            corners[corner] = i;
            const angle = pi / 2.0 + tau * @as(f64, @floatFromInt(corner)) / 3.0;
            self.pos[heads[i]] = vscale(unit(angle), radius);
            self.pos[between[i][middle]] = vscale(unit(angle), 0.5 * radius);
            corner += 1;
        }
        for (0..3) |c| {
            const angle = pi / 2.0 + tau * (@as(f64, @floatFromInt(c)) + 0.5) / 3.0;
            self.pos[between[corners[c]][corners[(c + 1) % 3]]] = vscale(unit(angle), radius);
        }
        for (sys.atoms) |a| self.local[a] = true;
        return true;
    }

    /// Mirrors the drawing of a ring system if needed so that it does not
    /// depend on the direction in which its rings happened to be walked.
    /// Which of the two mirror images is kept is decided by a sum over the
    /// bonds that changes sign on reflection and is built from priorities
    /// only; it is zero for a system that is its own mirror image.
    fn fixHandedness(self: *Layout, sys: *const System) void {
        const mol = self.mol;
        const id = self.sys_of[sys.atoms[0]];
        const center = self.localCentroid(sys.atoms);
        var twist: f64 = 0;
        for (sys.atoms) |a| {
            for (mol.bondsOf(a)) |bi| {
                const nb = mol.neighbor(a, bi);
                if (self.sys_of[nb] != id or self.prio[a] >= self.prio[nb]) continue;
                const weight: f64 = @floatFromInt(mix(self.prio[a] ^ std.math.rotl(u64, self.prio[nb], 17)) >> 40);
                twist += weight * vcross(vsub(self.pos[a], center), vsub(self.pos[nb], center));
            }
        }
        if (twist >= -1.0) return;
        for (sys.atoms) |a| self.pos[a][0] = -self.pos[a][0];
    }

    fn layoutSystem(self: *Layout, sys: *const System) Allocator.Error!void {
        try self.layoutRings(sys);
        self.fixHandedness(sys);
    }

    fn layoutRings(self: *Layout, sys: *const System) Allocator.Error!void {
        if (self.layoutAdamantane(sys)) return;
        if (sys.rings.len == 0) {
            // Cannot happen for a system of ring bonds, but a circle is a
            // valid drawing of anything.
            self.placeOnCircle(sys.atoms);
            return;
        }
        // Start with the ring that shares the most with others; among
        // equals the largest, so a macrocycle becomes a regular polygon.
        const count = try self.arena.alloc(u16, sys.atoms.len);
        defer self.arena.free(count);
        for (sys.atoms, 0..) |a, i| self.parent[a] = @intCast(i);
        @memset(count, 0);
        for (sys.rings) |ri| {
            for (self.rings[ri].atoms) |a| count[self.parent[a]] +|= 1;
        }
        var first: u32 = sys.rings[0];
        var first_shared: usize = 0;
        for (sys.rings, 0..) |ri, i| {
            var shared: usize = 0;
            for (self.rings[ri].atoms) |a| shared += count[self.parent[a]] - 1;
            // Rings are sorted by size, so on a tie the later one wins.
            if (i == 0 or shared >= first_shared) {
                first = ri;
                first_shared = shared;
            }
        }
        self.placePolygon(self.rings[first].atoms, .{ 0, 0 }, 0);
        self.rings[first].done = true;

        var run: std.ArrayList(AtomIdx) = .empty;
        for (1..sys.rings.len) |_| {
            // Next: the ring with the most atoms in place.
            var next: u32 = none;
            var next_have: usize = 0;
            var next_missing: usize = 0;
            for (sys.rings) |ri| {
                const ring = &self.rings[ri];
                if (ring.done) continue;
                var have: usize = 0;
                for (ring.atoms) |a| have += @intFromBool(self.local[a]);
                if (have == ring.atoms.len) {
                    ring.done = true;
                    continue;
                }
                if (have == 0) continue;
                const missing = ring.atoms.len - have;
                if (next == none or have > next_have or (have == next_have and missing < next_missing)) {
                    next = ri;
                    next_have = have;
                    next_missing = missing;
                }
            }
            if (next == none) break;
            const ring = self.rings[next].atoms;
            self.rings[next].done = true;
            if (next_have == 1) {
                // Spiro: a polygon on the far side of the shared atom.
                var at: usize = 0;
                for (ring, 0..) |a, i| {
                    if (self.local[a]) at = i;
                }
                const s = ring[at];
                const slot = (try self.freeSlots(s, self.sys_of[s], 1))[0];
                const size: f64 = @floatFromInt(ring.len);
                const radius = 0.5 / libm.sin(pi / size);
                const center = vadd(self.pos[s], vscale(unit(slot), radius));
                const start = slot + pi - tau * @as(f64, @floatFromInt(at)) / size;
                self.placePolygon(ring, center, start);
                continue;
            }
            // Walk the ring from a placed atom and fill each gap.
            var origin: usize = 0;
            while (!self.local[ring[origin]]) origin += 1;
            var i: usize = 1;
            while (i <= ring.len) {
                const atom = ring[(origin + i) % ring.len];
                if (self.local[atom]) {
                    i += 1;
                    continue;
                }
                const a = ring[(origin + i - 1) % ring.len];
                run.clearRetainingCapacity();
                while (!self.local[ring[(origin + i) % ring.len]]) : (i += 1) {
                    try run.append(self.arena, ring[(origin + i) % ring.len]);
                }
                const b = ring[(origin + i) % ring.len];
                try self.placeRun(sys, a, b, run.items);
            }
        }
        // Rings are connected through shared atoms, so nothing should be
        // left; if something is, it still needs a position.
        var missing = false;
        for (sys.atoms) |a| missing = missing or !self.local[a];
        if (missing) self.placeOnCircle(sys.atoms);

        try self.improveSystem(sys);
        self.fixRingDoubleBonds(sys);
    }

    fn placeOnCircle(self: *Layout, atoms: []const AtomIdx) void {
        const count: f64 = @floatFromInt(atoms.len);
        const radius = @max(1.0, count / tau);
        for (atoms, 0..) |a, i| {
            self.pos[a] = vscale(unit(tau * @as(f64, @floatFromInt(i)) / count), radius);
            self.local[a] = true;
        }
    }

    /// Number of defects in the drawing of a ring system: atoms too close
    /// to each other or to a bond, and bonds far from unit length.
    fn systemBadness(self: *const Layout, sys: *const System) usize {
        const mol = self.mol;
        var bad: usize = 0;
        for (sys.atoms, 0..) |a, i| {
            for (sys.atoms[i + 1 ..]) |b| {
                if (dist(self.pos[a], self.pos[b]) < 0.4) bad += 3;
            }
            for (mol.bondsOf(a)) |bi| {
                const nb = mol.neighbor(a, bi);
                if (nb < a or self.sys_of[nb] != self.sys_of[a]) continue;
                const len = dist(self.pos[a], self.pos[nb]);
                if (len < 0.6 or len > 1.7) bad += 1;
                for (sys.atoms) |c| {
                    if (c == a or c == nb) continue;
                    if (distToSegment(self.pos[c], self.pos[a], self.pos[nb])) |dd| {
                        if (dd < 0.2) bad += 1;
                    }
                }
            }
        }
        return bad;
    }

    /// Replaces the ring-by-ring drawing of a system by a stress-majorized
    /// one when that has fewer defects. This is what cages end up with.
    fn improveSystem(self: *Layout, sys: *const System) Allocator.Error!void {
        const m = sys.atoms.len;
        if (m < 4 or m > 1200) return;
        const before_bad = self.systemBadness(sys);
        if (before_bad == 0) return;
        const mol = self.mol;
        const id = self.sys_of[sys.atoms[0]];

        // Graph distances between all pairs, by breadth-first search.
        const index = self.parent;
        for (sys.atoms, 0..) |a, i| index[a] = @intCast(i);
        const graph = try self.arena.alloc(u16, m * m);
        defer self.arena.free(graph);
        @memset(graph, 0);
        for (sys.atoms, 0..) |root, r| {
            const row = graph[r * m ..][0..m];
            const mark = self.nextStamp();
            self.queue.clearRetainingCapacity();
            try self.queue.append(self.arena, root);
            self.stamp[root] = mark;
            var head: usize = 0;
            while (head < self.queue.items.len) : (head += 1) {
                const a = self.queue.items[head];
                for (mol.bondsOf(a)) |bi| {
                    const nb = mol.neighbor(a, bi);
                    if (self.sys_of[nb] != id or self.stamp[nb] == mark) continue;
                    self.stamp[nb] = mark;
                    row[index[nb]] = row[index[a]] +| 1;
                    try self.queue.append(self.arena, nb);
                }
            }
        }

        const x = try self.arena.alloc(Vec, m);
        defer self.arena.free(x);
        const original = try self.arena.alloc(Vec, m);
        defer self.arena.free(original);
        for (sys.atoms, original, x) |a, *o, *p| {
            o.* = self.pos[a];
            p.* = self.pos[a];
        }
        // Atoms drawn on top of each other give the iteration no direction
        // to separate them in; spread those a little, deterministically.
        for (x, 0..) |*p, i| {
            const phase: f64 = @floatFromInt(i);
            p.* = vadd(p.*, vscale(unit(phase * 2.399963), 0.05));
        }
        const iterations = std.math.clamp(30_000_000 / (m * m), 20, 300);
        for (0..iterations) |_| {
            for (0..m) |i| {
                var num: Vec = .{ 0, 0 };
                var den: f64 = 0;
                for (0..m) |j| {
                    if (i == j) continue;
                    const target: f64 = @floatFromInt(graph[i * m + j]);
                    if (target == 0) continue;
                    const w = 1.0 / (target * target);
                    const delta = vsub(x[i], x[j]);
                    const len = vlen(delta);
                    var want = x[j];
                    if (len > 1e-9) want = vadd(want, vscale(delta, target / len));
                    num = vadd(num, vscale(want, w));
                    den += w;
                }
                if (den > 0) x[i] = vscale(num, 1.0 / den);
            }
        }
        // Scale to an average bond length of one.
        var total: f64 = 0;
        var bonds: f64 = 0;
        for (0..m) |i| {
            for (i + 1..m) |j| {
                if (graph[i * m + j] != 1) continue;
                total += dist(x[i], x[j]);
                bonds += 1;
            }
        }
        if (bonds == 0 or total < 1e-9) return;
        const factor = bonds / total;
        for (sys.atoms, x) |a, p| self.pos[a] = vscale(p, factor);
        if (self.systemBadness(sys) >= before_bad) {
            for (sys.atoms, original) |a, p| self.pos[a] = p;
        }
    }

    const StereoState = enum { ok, wrong, unknown };

    /// Whether the positions show the configuration of a stereo double
    /// bond. `have` says which atoms have positions.
    fn bondState(self: *const Layout, bi: BondIdx, have: []const bool) StereoState {
        const b = self.mol.bonds.items[bi];
        const x = b.stereo_atoms[0];
        const y = b.stereo_atoms[1];
        if (!have[b.begin] or !have[b.end] or !have[x] or !have[y]) return .unknown;
        const axis = vsub(self.pos[b.end], self.pos[b.begin]);
        const sx = vcross(axis, vsub(self.pos[x], self.pos[b.begin]));
        const sy = vcross(axis, vsub(self.pos[y], self.pos[b.begin]));
        if (@abs(sx) < 1e-3 or @abs(sy) < 1e-3) return .wrong;
        const cis = sx * sy > 0;
        return if (cis == (b.stereo == .cis)) .ok else .wrong;
    }

    /// The neighbour of `atom` inside its ring system that stands in for the
    /// stereo reference `ref` of double bond `bi`, and whether it lies on
    /// the opposite side of the bond from `ref`.
    fn ringReference(self: *const Layout, bi: BondIdx, atom: AtomIdx, ref: AtomIdx) ?struct { atom: AtomIdx, opposite: bool } {
        const id = self.sys_of[atom];
        if (self.sys_of[ref] == id and self.ring_bond[self.mol.bondBetween(atom, ref) orelse return null]) {
            return .{ .atom = ref, .opposite = false };
        }
        for (self.mol.bondsOf(atom)) |bj| {
            if (bj == bi or !self.ring_bond[bj]) continue;
            return .{ .atom = self.mol.neighbor(atom, bj), .opposite = true };
        }
        return null;
    }

    /// Whether ring double bond `bi` is drawn with the configuration its
    /// mark asks for, judged by its neighbours inside the ring system.
    fn ringBondState(self: *const Layout, bi: BondIdx) StereoState {
        const b = self.mol.bonds.items[bi];
        const rx = self.ringReference(bi, b.begin, b.stereo_atoms[0]) orelse return .unknown;
        const ry = self.ringReference(bi, b.end, b.stereo_atoms[1]) orelse return .unknown;
        const axis = vsub(self.pos[b.end], self.pos[b.begin]);
        const sx = vcross(axis, vsub(self.pos[rx.atom], self.pos[b.begin]));
        const sy = vcross(axis, vsub(self.pos[ry.atom], self.pos[b.begin]));
        if (@abs(sx) < 1e-3 or @abs(sy) < 1e-3) return .wrong;
        var cis = sx * sy > 0;
        if (rx.opposite != ry.opposite) cis = !cis;
        return if (cis == (b.stereo == .cis)) .ok else .wrong;
    }

    fn countWrongRingBonds(self: *const Layout, sys: *const System) usize {
        var wrong: usize = 0;
        for (sys.atoms) |a| {
            for (self.mol.bondsOf(a)) |bi| {
                const b = self.mol.bonds.items[bi];
                if (b.begin != a or !self.ring_bond[bi] or b.order != .double or b.stereo == .none) continue;
                if (self.ringBondState(bi) == .wrong) wrong += 1;
            }
        }
        return wrong;
    }

    /// A ring drawn as a polygon has all its double bonds cis. For a trans
    /// one, fold one of its atoms into the ring: mirrored in the line
    /// through its two ring neighbours, which keeps the bond lengths.
    fn fixRingDoubleBonds(self: *Layout, sys: *const System) void {
        const mol = self.mol;
        var wrong = self.countWrongRingBonds(sys);
        if (wrong == 0) return;
        for (sys.atoms) |a| {
            for (mol.bondsOf(a)) |bi| {
                const b = mol.bonds.items[bi];
                if (b.begin != a or !self.ring_bond[bi] or b.order != .double or b.stereo == .none) continue;
                if (self.ringBondState(bi) != .wrong) continue;
                for ([2]AtomIdx{ b.begin, b.end }) |atom| {
                    var ring_nbrs: [2]AtomIdx = undefined;
                    var count: usize = 0;
                    for (mol.bondsOf(atom)) |bj| {
                        if (!self.ring_bond[bj]) continue;
                        if (count < 2) ring_nbrs[count] = mol.neighbor(atom, bj);
                        count += 1;
                    }
                    if (count != 2) continue;
                    const old = self.pos[atom];
                    const new = reflected(old, self.pos[ring_nbrs[0]], self.pos[ring_nbrs[1]]);
                    var free = true;
                    for (sys.atoms) |q| {
                        if (q != atom and dist(new, self.pos[q]) < 0.45) free = false;
                    }
                    if (!free) continue;
                    self.pos[atom] = new;
                    const now = self.countWrongRingBonds(sys);
                    if (now < wrong) {
                        wrong = now;
                        break;
                    }
                    self.pos[atom] = old;
                }
                if (wrong == 0) return;
            }
        }
    }

    // -----------------------------------------------------------------
    // Fragment assembly

    /// An atom drawn with its two neighbours in a straight line.
    fn isLinear(self: *const Layout, atom: AtomIdx) bool {
        const bonds = self.mol.bondsOf(atom);
        if (bonds.len != 2) return false;
        const o1 = self.mol.bonds.items[bonds[0]].order;
        const o2 = self.mol.bonds.items[bonds[1]].order;
        return o1 == .triple or o2 == .triple or (o1 == .double and o2 == .double);
    }

    /// For the stereo double bond between `a` and its placed neighbour `p`:
    /// the reference atom on `a` and the side of the line p->a it has to go
    /// to (+1 left, -1 right). Null when the bond says nothing yet.
    fn stereoDemand(self: *const Layout, a: AtomIdx, p: AtomIdx) ?struct { atom: AtomIdx, side: f64 } {
        const bi = self.mol.bondBetween(a, p) orelse return null;
        const b = self.mol.bonds.items[bi];
        if (b.order != .double or b.stereo == .none) return null;
        const mine = if (b.begin == a) b.stereo_atoms[0] else b.stereo_atoms[1];
        const theirs = if (b.begin == a) b.stereo_atoms[1] else b.stereo_atoms[0];
        if (!self.placed[theirs] or theirs == a) return null;
        const axis = vsub(self.pos[a], self.pos[p]);
        const s = vcross(axis, vsub(self.pos[theirs], self.pos[p]));
        if (@abs(s) < 1e-6) return null;
        const same: f64 = if (b.stereo == .cis) 1 else -1;
        return .{ .atom = mine, .side = same * std.math.sign(s) };
    }

    /// Number of atoms behind `u` as seen from its neighbour `from`, counted
    /// up to `cap`: how much the branch starting at `u` carries.
    fn branchSize(self: *Layout, u: AtomIdx, from: AtomIdx, cap: usize) Allocator.Error!usize {
        const mark = self.nextStamp();
        self.side.clearRetainingCapacity();
        try self.side.append(self.arena, u);
        self.stamp[u] = mark;
        self.stamp[from] = mark;
        var head: usize = 0;
        while (head < self.side.items.len and self.side.items.len < cap) : (head += 1) {
            for (self.mol.bondsOf(self.side.items[head])) |bi| {
                const nb = self.mol.neighbor(self.side.items[head], bi);
                if (self.stamp[nb] == mark) continue;
                self.stamp[nb] = mark;
                try self.side.append(self.arena, nb);
            }
        }
        return @min(self.side.items.len, cap);
    }

    /// The side on which a chain coming through `p` continues at `a` as a
    /// zigzag: +1 for a slot at +120 degrees from the bond a->p, -1 for the
    /// other one. Opposite the atom the chain came from or, at the start of
    /// a chain, opposite what `p` carries besides `a`.
    fn zigzagSide(self: *const Layout, a: AtomIdx, p: AtomIdx) f64 {
        var sum: Vec = .{ 0, 0 };
        const from = self.placed_by[p];
        if (from != none and from != a) {
            sum = vsub(self.pos[from], self.pos[p]);
        } else {
            for (self.mol.bondsOf(p)) |bi| {
                const g = self.mol.neighbor(p, bi);
                if (g != a and self.placed[g]) sum = vadd(sum, vsub(self.pos[g], self.pos[p]));
            }
        }
        const axis = vsub(self.pos[a], self.pos[p]);
        const side = vcross(axis, sum);
        if (@abs(side) > 1e-6) return std.math.sign(side);
        // Symmetric surroundings (a substituent on a ring atom): turn away
        // from the neighbour of lowest priority, which is the same choice
        // in a drawing and in its mirror image. Where the neighbours on the
        // two sides are equivalent, always turn the same way round; then
        // several such choices in one molecule agree with each other.
        var lowest: u64 = std.math.maxInt(u64);
        var votes: f64 = 0;
        for (self.mol.bondsOf(p)) |bi| {
            const g = self.mol.neighbor(p, bi);
            if (g == a or !self.placed[g]) continue;
            const cross = vcross(axis, vsub(self.pos[g], self.pos[p]));
            if (@abs(cross) <= 1e-6) continue;
            if (self.prio[g] < lowest) {
                lowest = self.prio[g];
                votes = 0;
            }
            if (self.prio[g] == lowest) votes += std.math.sign(cross);
        }
        return if (votes < 0) -1 else 1;
    }

    /// Places the neighbours of `a` that have no position yet.
    fn processAtom(self: *Layout, a: AtomIdx) Allocator.Error!void {
        const mol = self.mol;
        self.todo.clearRetainingCapacity();
        var n_placed: usize = 0;
        var p: AtomIdx = none;
        for (mol.bondsOf(a)) |bi| {
            const nb = mol.neighbor(a, bi);
            if (self.placed[nb]) {
                n_placed += 1;
                p = nb;
            } else {
                try self.todo.append(self.arena, nb);
            }
        }
        const m = self.todo.items.len;
        if (m == 0) return;
        self.sortByPriority(self.todo.items);
        // `todo` is reused by nested calls; keep this atom's list.
        const todo = try self.arena.dupe(AtomIdx, self.todo.items);
        defer self.arena.free(todo);
        const dirs = try self.arena.alloc(f64, m);
        defer self.arena.free(dirs);
        if (m >= 2) {
            // Heaviest branch first; equal ones stay in priority order.
            const Branch = struct { atom: AtomIdx, size: usize };
            const branches = try self.arena.alloc(Branch, m);
            defer self.arena.free(branches);
            for (todo, branches) |u, *b| b.* = .{ .atom = u, .size = try self.branchSize(u, a, 48) };
            std.mem.sort(Branch, branches, {}, struct {
                fn less(_: void, x: Branch, y: Branch) bool {
                    return x.size > y.size;
                }
            }.less);
            for (todo, branches) |*u, b| u.* = b.atom;
        }

        if (n_placed == 0) {
            if (m == 2 and !self.isLinear(a)) {
                dirs[0] = 0;
                dirs[1] = tau / 3.0;
            } else {
                @memcpy(dirs, try self.freeSlots(a, none, m));
            }
        } else if (n_placed == 1 and m == 1) {
            const theta = angleOf(vsub(self.pos[p], self.pos[a]));
            if (self.isLinear(a)) {
                dirs[0] = theta + pi;
            } else {
                // A slot at theta + s * 120 degrees lies on side -s of the
                // line from p to a.
                const s = if (self.stereoDemand(a, p)) |demand| -demand.side else self.zigzagSide(a, p);
                dirs[0] = theta + s * tau / 3.0;
            }
        } else {
            @memcpy(dirs, try self.freeSlots(a, none, m));
            if (n_placed == 1 and m == 2) {
                // Slots at +120 and -120 degrees from the bond to p: the
                // stereo reference where the double bond wants it, otherwise
                // the heavier branch where the zigzag continues.
                if (self.stereoDemand(a, p)) |demand| {
                    const want: usize = if (demand.side < 0) 0 else 1;
                    if (todo[1 - want] == demand.atom) std.mem.swap(AtomIdx, &todo[0], &todo[1]);
                } else if (self.zigzagSide(a, p) < 0) {
                    std.mem.swap(AtomIdx, &todo[0], &todo[1]);
                }
            } else if (m >= 3) {
                // The middle of the free angle goes to the heaviest
                // branches, so that a chain runs on straight instead of
                // curling up.
                if (n_placed == 1 and self.zigzagSide(a, p) < 0) std.mem.reverse(f64, dirs);
                std.mem.sort(f64, dirs, 0.5 * (dirs[0] + dirs[m - 1]), struct {
                    fn less(mid: f64, x: f64, y: f64) bool {
                        return @abs(x - mid) < @abs(y - mid) - 1e-9;
                    }
                }.less);
            }
        }

        // Around an atom with more neighbours than fit at one bond length,
        // every second or third bond is drawn longer.
        var lowest = dirs[0];
        var spacing: f64 = tau;
        for (dirs) |d| lowest = @min(lowest, d);
        for (dirs) |d| {
            if (d - lowest > 1e-9) spacing = @min(spacing, d - lowest);
        }
        const chord = 2.0 * libm.sin(0.5 * spacing);
        const levels: usize = if (m < 2 or chord >= 0.6) 1 else if (chord >= 0.3) 2 else 3;
        for (todo, dirs) |u, angle| {
            const rank: usize = @intFromFloat(@round((angle - lowest) / spacing));
            const length = 1.0 + 0.45 * @as(f64, @floatFromInt(rank % levels));
            try self.placeNeighbour(a, u, angle, length);
        }
    }

    fn placeNeighbour(self: *Layout, a: AtomIdx, u: AtomIdx, angle: f64, length: f64) Allocator.Error!void {
        const target = vadd(self.pos[a], vscale(unit(angle), length));
        const id = self.sys_of[u];
        if (id == none) {
            self.pos[u] = target;
            self.placed[u] = true;
            self.placed_by[u] = a;
            try self.queue.append(self.arena, u);
            return;
        }
        self.placed_by[u] = a;
        const sys = &self.systems[id];
        const mol = self.mol;

        // The direction in which the system expects its substituent at `u`.
        var outside: usize = 0;
        for (mol.bondsOf(u)) |bi| outside += @intFromBool(self.sys_of[mol.neighbor(u, bi)] != id);
        const exit = (try self.freeSlots(u, id, outside))[0];
        const turn = angle + pi - exit;
        const origin = self.pos[u];
        const axis_end = vadd(origin, unit(exit));

        const plain = try self.arena.alloc(Vec, sys.atoms.len);
        defer self.arena.free(plain);
        const mirrored = try self.arena.alloc(Vec, sys.atoms.len);
        defer self.arena.free(mirrored);
        for (sys.atoms, plain, mirrored) |s, *q, *r| {
            q.* = vadd(target, rotated(vsub(self.pos[s], origin), turn));
            r.* = vadd(target, rotated(vsub(reflected(self.pos[s], origin, axis_end), origin), turn));
        }

        var use_mirror = false;
        var tied = false;
        const bond = mol.bonds.items[mol.bondBetween(a, u).?];
        if (bond.order == .double and bond.stereo != .none) {
            for (sys.atoms, plain) |s, q| {
                self.pos[s] = q;
                self.placed[s] = true;
            }
            use_mirror = self.bondState(mol.bondBetween(a, u).?, self.placed) == .wrong;
        } else if (sys.atoms.len * self.queue.items.len <= 4_000_000) {
            // Everything placed so far is in the queue.
            var plain_score: f64 = 0;
            var mirror_score: f64 = 0;
            for (self.queue.items) |q| {
                for (plain, mirrored) |v, w| {
                    plain_score += crowding(dist(v, self.pos[q]));
                    mirror_score += crowding(dist(w, self.pos[q]));
                }
            }
            use_mirror = mirror_score < plain_score - 1e-6;
            tied = @abs(mirror_score - plain_score) <= 1e-6;
        }
        if (tied) {
            // Nothing to choose between the two: put the ring neighbour of
            // lowest priority to the left of the bond from `a`.
            var lowest: u64 = std.math.maxInt(u64);
            var votes: f64 = 0;
            for (sys.atoms, plain) |nb, at| {
                if (mol.bondBetween(u, nb) == null) continue;
                if (self.prio[nb] < lowest) {
                    lowest = self.prio[nb];
                    votes = 0;
                }
                if (self.prio[nb] == lowest) votes += std.math.sign(vcross(vsub(target, self.pos[a]), vsub(at, target)));
            }
            use_mirror = votes < 0;
        }
        for (sys.atoms, plain, mirrored) |s, q, r| {
            self.pos[s] = if (use_mirror) r else q;
            self.placed[s] = true;
        }
        try self.queue.appendSlice(self.arena, sys.atoms);
    }

    fn crowding(d: f64) f64 {
        return if (d < 2.5) 1.0 / (d * d + 0.01) else 0;
    }

    /// Lays out one fragment around the origin. `atoms` is ordered by
    /// priority.
    fn layoutFragment(self: *Layout, atoms: []const AtomIdx) Allocator.Error!void {
        self.queue.clearRetainingCapacity();
        // Largest ring system, if any.
        var start_sys: u32 = none;
        for (atoms) |a| {
            const id = self.sys_of[a];
            if (id == none) continue;
            if (start_sys == none or self.systems[id].atoms.len > self.systems[start_sys].atoms.len) start_sys = id;
        }
        if (start_sys != none) {
            for (self.systems[start_sys].atoms) |a| self.placed[a] = true;
            try self.queue.appendSlice(self.arena, self.systems[start_sys].atoms);
        } else {
            // One end of a longest chain: the atom furthest from an
            // arbitrary one.
            const start = try self.farthestFrom(atoms[0]);
            self.pos[start] = .{ 0, 0 };
            self.placed[start] = true;
            try self.queue.append(self.arena, start);
        }
        var head: usize = 0;
        while (head < self.queue.items.len) : (head += 1) {
            try self.processAtom(self.queue.items[head]);
        }
    }

    /// Lays out a fragment around atoms with given positions: ring systems
    /// that contain some are fitted to them as rigid bodies, the others
    /// are placed outwards from there like in `layoutFragment`.
    fn layoutFixed(self: *Layout, targets: []const ?Vec) Allocator.Error!void {
        self.queue.clearRetainingCapacity();
        for (self.systems) |sys| {
            var n_fixed: usize = 0;
            for (sys.atoms) |a| n_fixed += @intFromBool(targets[a] != null);
            if (n_fixed == 0) continue;
            const from = try self.arena.alloc(Vec, n_fixed);
            const to = try self.arena.alloc(Vec, n_fixed);
            var k: usize = 0;
            for (sys.atoms) |a| {
                if (targets[a]) |t| {
                    from[k] = self.pos[a];
                    to[k] = t;
                    k += 1;
                }
            }
            const fit = fitSimilarity(from, to);
            for (sys.atoms) |a| {
                self.pos[a] = if (targets[a]) |t| t else fit.apply(self.pos[a]);
                self.placed[a] = true;
                self.frozen[a] = true;
            }
            try self.queue.appendSlice(self.arena, sys.atoms);
        }
        for (targets, 0..) |t, i| {
            if (t == null or self.placed[i]) continue;
            self.pos[i] = t.?;
            self.placed[i] = true;
            self.frozen[i] = true;
            try self.queue.append(self.arena, @intCast(i));
        }
        var head: usize = 0;
        while (head < self.queue.items.len) : (head += 1) {
            try self.processAtom(self.queue.items[head]);
        }
    }

    fn farthestFrom(self: *Layout, root: AtomIdx) Allocator.Error!AtomIdx {
        const mark = self.nextStamp();
        self.side.clearRetainingCapacity();
        try self.side.append(self.arena, root);
        self.stamp[root] = mark;
        self.parent[root] = 0;
        var best = root;
        var head: usize = 0;
        while (head < self.side.items.len) : (head += 1) {
            const a = self.side.items[head];
            const depth = self.parent[a];
            if (depth > self.parent[best] or (depth == self.parent[best] and self.before(a, best))) best = a;
            for (self.mol.bondsOf(a)) |bi| {
                const nb = self.mol.neighbor(a, bi);
                if (self.stamp[nb] == mark) continue;
                self.stamp[nb] = mark;
                self.parent[nb] = depth + 1;
                try self.side.append(self.arena, nb);
            }
        }
        return best;
    }

    // -----------------------------------------------------------------
    // Clean-up

    const clash_dist = 0.55;
    const bond_clash_dist = 0.25;

    /// Sum of penalties for atoms drawn too close to each other or to a
    /// bond. With `collect` the offending pairs are left in `self.clashes`.
    fn clashScore(self: *Layout, atoms: []const AtomIdx, collect: bool) Allocator.Error!f64 {
        const mol = self.mol;
        try self.sorted.resize(self.arena, atoms.len);
        const sorted = self.sorted.items;
        @memcpy(sorted, atoms);
        std.mem.sort(AtomIdx, sorted, self, struct {
            fn less(ctx: *Layout, a: AtomIdx, b: AtomIdx) bool {
                if (ctx.pos[a][0] != ctx.pos[b][0]) return ctx.pos[a][0] < ctx.pos[b][0];
                return a < b;
            }
        }.less);
        if (collect) self.clashes.clearRetainingCapacity();
        var score: f64 = 0;
        self.work += 8 * sorted.len;
        for (sorted, 0..) |a, i| {
            if (self.work > self.work_limit) return score;
            const pa = self.pos[a];
            for (sorted[i + 1 ..]) |b| {
                self.work += 1;
                const pb = self.pos[b];
                if (pb[0] - pa[0] >= clash_dist) break;
                if (@abs(pb[1] - pa[1]) >= clash_dist) continue;
                const d = dist(pa, pb);
                if (d >= clash_dist or mol.bondBetween(a, b) != null) continue;
                const penalty = 2.0 - d / clash_dist;
                score += penalty;
                if (collect) try self.clashes.append(self.arena, .{ .a = a, .b = b, .penalty = penalty });
            }
        }
        // Atoms on top of a bond: scan, for each atom, the atoms to its
        // left and right that could be the nearer end of such a bond.
        for (sorted, 0..) |a, i| {
            if (self.work > self.work_limit) return score;
            const pa = self.pos[a];
            for (mol.bondsOf(a)) |bi| {
                const b = mol.neighbor(a, bi);
                if (b < a) continue;
                const pb = self.pos[b];
                const lo = @min(pa[0], pb[0]) - bond_clash_dist;
                const hi = @max(pa[0], pb[0]) + bond_clash_dist;
                var j = i;
                while (j > 0 and self.pos[sorted[j - 1]][0] >= lo) j -= 1;
                while (j < sorted.len and self.pos[sorted[j]][0] <= hi) : (j += 1) {
                    self.work += 1;
                    const c = sorted[j];
                    if (c == a or c == b) continue;
                    const dd = distToSegment(self.pos[c], pa, pb) orelse continue;
                    if (dd >= bond_clash_dist) continue;
                    if (mol.bondBetween(c, a) != null or mol.bondBetween(c, b) != null) continue;
                    const penalty = 2.0 - dd / bond_clash_dist;
                    score += penalty;
                    if (collect) try self.clashes.append(self.arena, .{ .a = c, .b = a, .penalty = penalty });
                }
            }
        }
        return score;
    }

    /// Collects in `self.side` the atoms reachable from `from` without
    /// crossing the bond to `blocked`.
    fn collectSide(self: *Layout, from: AtomIdx, blocked: AtomIdx) Allocator.Error!void {
        const mark = self.nextStamp();
        self.side.clearRetainingCapacity();
        try self.side.append(self.arena, from);
        self.stamp[from] = mark;
        self.stamp[blocked] = mark;
        var head: usize = 0;
        while (head < self.side.items.len) : (head += 1) {
            self.work += 4;
            const a = self.side.items[head];
            for (self.mol.bondsOf(a)) |bi| {
                const nb = self.mol.neighbor(a, bi);
                if (self.stamp[nb] == mark) continue;
                self.stamp[nb] = mark;
                try self.side.append(self.arena, nb);
            }
        }
    }

    fn sideHasFrozen(self: *const Layout) bool {
        for (self.side.items) |s| {
            if (self.frozen[s]) return true;
        }
        return false;
    }

    /// Number of stereo double bonds at either atom whose configuration the
    /// drawing does not show.
    fn wrongStereoAt(self: *const Layout, a: AtomIdx, b: AtomIdx) usize {
        var wrong: usize = 0;
        for ([2]AtomIdx{ a, b }) |atom| {
            for (self.mol.bondsOf(atom)) |bi| {
                const bond = self.mol.bonds.items[bi];
                if (bond.order != .double or bond.stereo == .none) continue;
                if (self.bondState(bi, self.placed) != .ok) wrong += 1;
            }
        }
        return wrong;
    }

    const Move = struct {
        /// Pivot atom and the atom behind which everything moves.
        pivot: AtomIdx = 0,
        moving: AtomIdx = 0,
        /// Rotation about the pivot; a flip about the bond when zero.
        angle: f64 = 0,
    };

    fn applyMove(self: *Layout, move: Move) void {
        const p = self.pos[move.pivot];
        const q = self.pos[move.moving];
        for (self.side.items) |s| {
            self.pos[s] = if (move.angle == 0)
                reflected(self.pos[s], p, q)
            else
                vadd(p, rotated(vsub(self.pos[s], p), move.angle));
        }
    }

    /// Reduces collisions in a fragment by flipping, or failing that
    /// slightly rotating, the part of the molecule behind an acyclic bond on
    /// the path between two colliding atoms.
    fn resolveClashes(self: *Layout, atoms: []const AtomIdx) Allocator.Error!void {
        const mol = self.mol;
        if (atoms.len < 4) return;
        var budget: usize = 600;
        self.work = 0;
        self.work_limit = 20_000_000;
        var score = try self.clashScore(atoms, true);
        var path: std.ArrayList(AtomIdx) = .empty;
        var worst: std.ArrayList(Clash) = .empty;
        const rotations = [_]f64{ 0, pi / 6.0, -pi / 6.0 };
        for (0..40) |_| {
            if (score < 1e-9 or budget == 0 or self.work > self.work_limit) break;
            worst.clearRetainingCapacity();
            try worst.appendSlice(self.arena, self.clashes.items);
            std.mem.sort(Clash, worst.items, {}, struct {
                fn less(_: void, x: Clash, y: Clash) bool {
                    if (x.penalty != y.penalty) return x.penalty > y.penalty;
                    if (x.a != y.a) return x.a < y.a;
                    return x.b < y.b;
                }
            }.less);
            var best: ?Move = null;
            var best_score = score - 1e-6;
            for (worst.items[0..@min(worst.items.len, 4)]) |clash| {
                // Shortest path between the two atoms.
                const mark = self.nextStamp();
                self.queue.clearRetainingCapacity();
                try self.queue.append(self.arena, clash.a);
                self.stamp[clash.a] = mark;
                self.parent[clash.a] = none;
                var head: usize = 0;
                search: while (head < self.queue.items.len) : (head += 1) {
                    self.work += 4;
                    const a = self.queue.items[head];
                    for (mol.bondsOf(a)) |bi| {
                        const nb = mol.neighbor(a, bi);
                        if (self.stamp[nb] == mark) continue;
                        self.stamp[nb] = mark;
                        self.parent[nb] = a;
                        if (nb == clash.b) break :search;
                        try self.queue.append(self.arena, nb);
                    }
                }
                if (self.stamp[clash.b] != mark) continue;
                path.clearRetainingCapacity();
                var cur = clash.b;
                while (cur != none) : (cur = self.parent[cur]) try path.append(self.arena, cur);

                for (rotations) |angle| {
                    // `path` runs from clash.b back to clash.a; the part up
                    // to path[i] moves, pivoting on path[i + 1].
                    for (path.items[0 .. path.items.len - 1], path.items[1..]) |moving, pivot| {
                        if (budget == 0 or self.work > self.work_limit) break;
                        const bi = mol.bondBetween(moving, pivot).?;
                        const b = mol.bonds.items[bi];
                        if (self.ring_bond[bi]) continue;
                        if (b.order == .double and b.stereo != .none and angle == 0) continue;
                        if (mol.degree(moving) < 2 and angle == 0) continue;
                        budget -= 1;
                        try self.collectSide(moving, pivot);
                        if (self.sideHasFrozen()) continue;
                        const move: Move = .{ .pivot = pivot, .moving = moving, .angle = angle };
                        try self.saved.resize(self.arena, self.side.items.len);
                        for (self.side.items, self.saved.items) |s, *keep| keep.* = self.pos[s];
                        const stereo_before = self.wrongStereoAt(moving, pivot);
                        self.applyMove(move);
                        const trial = try self.clashScore(atoms, false);
                        // A score cut short by the work limit means nothing.
                        const complete = self.work <= self.work_limit;
                        if (complete and trial < best_score and self.wrongStereoAt(moving, pivot) <= stereo_before) {
                            best_score = trial;
                            best = move;
                        }
                        for (self.side.items, self.saved.items) |s, keep| self.pos[s] = keep;
                    }
                    // Rotations are a last resort: only when no flip helps.
                    if (best != null) break;
                }
            }
            const move = best orelse break;
            try self.collectSide(move.moving, move.pivot);
            self.applyMove(move);
            score = try self.clashScore(atoms, true);
        }
    }

    /// Moves apart atoms that are still nearly on top of each other, so that
    /// the drawing is at least valid. No atom ends up further than
    /// `max_shift` from where it was, so bonds stay recognizable even where
    /// a molecule is hopelessly crowded (a dendrimer, forty ligands on one
    /// atom), and the pass gives up after a fixed amount of work.
    fn separate(self: *Layout, atoms: []const AtomIdx) Allocator.Error!void {
        const mol = self.mol;
        const min_dist = 0.32;
        const max_shift = 0.6;
        try self.sorted.resize(self.arena, atoms.len);
        const sorted = self.sorted.items;
        var original: ?[]Vec = null;
        var steps: usize = 0;
        for (0..20) |_| {
            if (steps > 50_000_000) break;
            steps += 8 * atoms.len;
            @memcpy(sorted, atoms);
            std.mem.sort(AtomIdx, sorted, self, struct {
                fn less(ctx: *Layout, a: AtomIdx, b: AtomIdx) bool {
                    if (ctx.pos[a][0] != ctx.pos[b][0]) return ctx.pos[a][0] < ctx.pos[b][0];
                    return a < b;
                }
            }.less);
            var moved = false;
            for (sorted, 0..) |a, i| {
                for (sorted[i + 1 ..]) |b| {
                    steps += 1;
                    if (self.pos[b][0] - self.pos[a][0] >= min_dist) break;
                    const d = dist(self.pos[a], self.pos[b]);
                    if (d >= min_dist) continue;
                    // Move the atom with fewer bonds; it distorts less.
                    var mover = b;
                    var keeper = a;
                    if (mol.degree(a) < mol.degree(b) or (mol.degree(a) == mol.degree(b) and a > b)) {
                        mover = a;
                        keeper = b;
                    }
                    if (self.frozen[mover]) {
                        if (self.frozen[keeper]) continue;
                        std.mem.swap(AtomIdx, &mover, &keeper);
                    }
                    var dir = vsub(self.pos[mover], self.pos[keeper]);
                    if (d < 1e-6) {
                        dir = unit(@as(f64, @floatFromInt(mover % 7)) * 0.9 + 0.3);
                    } else {
                        dir = vscale(dir, 1.0 / d);
                    }
                    if (original == null) {
                        original = try self.arena.alloc(Vec, self.n);
                        for (atoms) |x| original.?[x] = self.pos[x];
                    }
                    const target = vadd(self.pos[keeper], vscale(dir, min_dist + 0.1));
                    if (dist(target, original.?[mover]) > max_shift) continue;
                    self.pos[mover] = target;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }

    /// Turns the fragment so that its long axis is horizontal, and moves
    /// its centre to the origin.
    fn orient(self: *Layout, atoms: []const AtomIdx) void {
        var center: Vec = .{ 0, 0 };
        for (atoms) |a| center = vadd(center, self.pos[a]);
        center = vscale(center, 1.0 / @as(f64, @floatFromInt(atoms.len)));
        var sxx: f64 = 0;
        var syy: f64 = 0;
        var sxy: f64 = 0;
        for (atoms) |a| {
            const d = vsub(self.pos[a], center);
            sxx += d[0] * d[0];
            syy += d[1] * d[1];
            sxy += d[0] * d[1];
        }
        var angle: f64 = 0;
        // Leave shapes without a long axis (a single ring) as they are.
        const spread = @sqrt((sxx - syy) * (sxx - syy) + 4 * sxy * sxy);
        if (spread > 0.05 * (sxx + syy)) angle = 0.5 * std.math.atan2(2 * sxy, sxx - syy);
        for (atoms) |a| self.pos[a] = rotated(vsub(self.pos[a], center), -angle);
    }
};

/// Generates a 2D depiction: sets `mol.coords` (with `coords_3d` false),
/// replacing any coordinates the molecule had. Stereo marks are not changed;
/// the drawing shows cis/trans double bonds by its geometry, and a writer
/// adds wedges for tetrahedral centres (`coord_stereo.wedgesFromChiralTags`).
///
/// Works on any molecule, sanitized or not. Macrocycles and cages get a
/// valid drawing rather than a pretty one.
pub fn compute2DCoords(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!Report {
    const n = mol.numAtoms();
    var report: Report = .{};
    const coords = try allocator.alloc(Coord, n);
    defer allocator.free(coords);
    if (n == 0) {
        try mol.setCoords(coords, false);
        return report;
    }
    const info = try mol.ringInfo();

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var layout: Layout = .{
        .arena = arena,
        .mol = mol,
        .n = n,
        .pos = try arena.alloc(Vec, n),
        .placed = try arena.alloc(bool, n),
        .local = try arena.alloc(bool, n),
        .prio = try arena.alloc(u64, n),
        .ring_bond = try arena.alloc(bool, mol.numBonds()),
        .placed_by = try arena.alloc(u32, n),
        .sys_of = try arena.alloc(u32, n),
        .frag_of = try arena.alloc(u32, n),
        .frozen = try arena.alloc(bool, n),
        .rings = &.{},
        .systems = &.{},
        .stamp = try arena.alloc(u32, n),
        .parent = try arena.alloc(u32, n),
    };
    @memset(layout.pos, .{ 0, 0 });
    @memset(layout.placed, false);
    @memset(layout.local, false);
    @memset(layout.frozen, false);
    @memset(layout.stamp, 0);
    @memset(layout.placed_by, none);

    try layout.computePriorities();
    try layout.findRingBonds();
    const n_frags = try layout.findFragments();
    try layout.findSystems(info);
    for (layout.systems) |*sys| try layout.layoutSystem(sys);

    // Fixed atoms: only those in the fragment of the first one count.
    var fixed_frag: u32 = none;
    var targets: []?Vec = &.{};
    if (options.fixed.len > 0 and options.fixed[0].atom < n) {
        fixed_frag = layout.frag_of[options.fixed[0].atom];
        targets = try arena.alloc(?Vec, n);
        @memset(targets, null);
        for (options.fixed) |f| {
            if (f.atom < n and layout.frag_of[f.atom] == fixed_frag) {
                targets[f.atom] = .{ f.x / options.bond_length, f.y / options.bond_length };
            }
        }
    }

    // Atoms of each fragment, by priority.
    const frag_atoms = try arena.alloc(std.ArrayList(AtomIdx), n_frags);
    for (frag_atoms) |*f| f.* = .empty;
    for (0..n) |i| try frag_atoms[layout.frag_of[i]].append(arena, @intCast(i));

    const Box = struct { frag: u32, size: usize, key: u64, min: Vec, max: Vec };
    const boxes = try arena.alloc(Box, n_frags);
    for (frag_atoms, boxes, 0..) |*f, *box, fi| {
        const atoms = f.items;
        layout.sortByPriority(atoms);
        if (fi == fixed_frag) {
            try layout.layoutFixed(targets);
        } else {
            try layout.layoutFragment(atoms);
        }
        if (options.cleanup) try layout.resolveClashes(atoms);
        try layout.separate(atoms);
        if (fi != fixed_frag) layout.orient(atoms);
        var min: Vec = layout.pos[atoms[0]];
        var max: Vec = min;
        var key: u64 = 0;
        for (atoms) |a| {
            const p = layout.pos[a];
            min = .{ @min(min[0], p[0]), @min(min[1], p[1]) };
            max = .{ @max(max[0], p[0]), @max(max[1], p[1]) };
            key +%= mix(layout.prio[a]);
        }
        box.* = .{ .frag = @intCast(fi), .size = atoms.len, .key = key, .min = min, .max = max };
    }

    // Fragments side by side, largest first. Many fragments are wrapped
    // into rows, of a width that makes the whole drawing roughly square.
    std.mem.sort(Box, boxes, {}, struct {
        fn less(_: void, a: Box, b: Box) bool {
            if (a.size != b.size) return a.size > b.size;
            if (a.key != b.key) return a.key < b.key;
            return a.frag < b.frag;
        }
    }.less);
    const gap = 1.5;
    var area: f64 = 0;
    var widest: f64 = 0;
    for (boxes) |box| {
        const w = box.max[0] - box.min[0] + gap;
        const h = box.max[1] - box.min[1] + gap;
        area += w * h;
        widest = @max(widest, w);
    }
    const max_in_one_row = 8;
    const row_width = if (boxes.len <= max_in_one_row) std.math.inf(f64) else @max(widest, 1.5 * @sqrt(area));
    var cursor: Vec = .{ 0, 0 };
    var row_height: f64 = 0;
    for (boxes) |box| {
        const w = box.max[0] - box.min[0] + gap;
        const h = box.max[1] - box.min[1] + gap;
        if (cursor[0] > 0 and cursor[0] + w > row_width + 1e-9) {
            cursor = .{ 0, cursor[1] - row_height };
            row_height = 0;
        }
        // Rows are aligned on their top edge.
        const shift: Vec = .{ cursor[0] - box.min[0], cursor[1] - box.max[1] };
        for (frag_atoms[box.frag].items) |a| layout.pos[a] = vadd(layout.pos[a], shift);
        cursor[0] += w;
        row_height = @max(row_height, h);
    }

    if (fixed_frag != none) {
        // Fragments were moved as boxes; move everything back so that the
        // fixed atoms are where they were asked to be.
        for (targets, 0..) |t, i| {
            if (t) |want| {
                const d = vsub(want, layout.pos[i]);
                for (layout.pos) |*p| p.* = vadd(p.*, d);
                break;
            }
        }
        for (targets, 0..) |t, i| {
            if (t) |want| layout.pos[i] = want;
        }
    }

    @memset(layout.placed, true);
    for (mol.bonds.items, 0..) |b, bi| {
        if (b.order != .double or b.stereo == .none) continue;
        if (layout.bondState(@intCast(bi), layout.placed) != .ok) report.undrawn_double_bonds += 1;
    }
    for (coords, layout.pos) |*c, p| {
        c.* = .{ p[0] * options.bond_length, p[1] * options.bond_length, 0 };
    }
    try mol.setCoords(coords, false);
    return report;
}

const testing = std.testing;

fn fromSmiles(smiles: []const u8) !Mol {
    const smiles_parser = @import("smiles_parser.zig");
    const stereo = @import("stereo.zig");
    var m = try smiles_parser.parseRaw(testing.allocator, smiles, null);
    errdefer m.deinit();
    stereo.assignBondStereoFromDirections(&m);
    try @import("hydrogens.zig").removeHs(&m);
    try @import("sanitize.zig").sanitize(testing.allocator, &m, null);
    try stereo.cleanup(testing.allocator, &m);
    return m;
}

fn distance(m: *const Mol, a: usize, b: usize) f64 {
    const c = m.coords.?;
    return dist(.{ c[a][0], c[a][1] }, .{ c[b][0], c[b][1] });
}

fn minAtomDistance(m: *const Mol) f64 {
    var best = std.math.inf(f64);
    for (0..m.numAtoms()) |i| {
        for (i + 1..m.numAtoms()) |j| best = @min(best, distance(m, i, j));
    }
    return best;
}

fn expectBondLengths(m: *const Mol, expected: f64, tolerance: f64) !void {
    for (m.bonds.items) |b| try testing.expectApproxEqAbs(expected, distance(m, b.begin, b.end), tolerance);
}

test "empty molecule and single atom" {
    var empty = Mol.init(testing.allocator);
    defer empty.deinit();
    _ = try compute2DCoords(testing.allocator, &empty, .{});
    try testing.expectEqual(@as(usize, 0), empty.coords.?.len);

    var methane = try fromSmiles("C");
    defer methane.deinit();
    _ = try compute2DCoords(testing.allocator, &methane, .{});
    try testing.expectEqual(Coord{ 0, 0, 0 }, methane.coords.?[0]);
    try testing.expect(!methane.coords_3d);
}

test "chains are drawn as a zigzag" {
    var m = try fromSmiles("CCCCCC");
    defer m.deinit();
    _ = try compute2DCoords(testing.allocator, &m, .{});
    try expectBondLengths(&m, 1.5, 1e-9);
    // 120 degrees at every atom: next-nearest neighbours are sqrt(3) bond
    // lengths apart, and the chain keeps going in one direction.
    for (0..4) |i| try testing.expectApproxEqAbs(1.5 * @sqrt(3.0), distance(&m, i, i + 2), 1e-9);
    try testing.expectApproxEqAbs(1.5 * @sqrt(3.0) * 2.0, distance(&m, 0, 4), 1e-9);
    // The long axis is horizontal.
    const c = m.coords.?;
    try testing.expect(@abs(c[5][0] - c[0][0]) > 4 * @abs(c[5][1] - c[0][1]));

    var short = try fromSmiles("CC");
    defer short.deinit();
    _ = try compute2DCoords(testing.allocator, &short, .{ .bond_length = 1.0 });
    try testing.expectApproxEqAbs(1.0, distance(&short, 0, 1), 1e-9);

    // Atoms with a triple bond or two double bonds are linear.
    var nitrile = try fromSmiles("CC#N");
    defer nitrile.deinit();
    _ = try compute2DCoords(testing.allocator, &nitrile, .{});
    try testing.expectApproxEqAbs(3.0, distance(&nitrile, 0, 2), 1e-9);
}

test "rings are regular polygons and fused rings share an edge" {
    var benzene = try fromSmiles("c1ccccc1");
    defer benzene.deinit();
    _ = try compute2DCoords(testing.allocator, &benzene, .{});
    try expectBondLengths(&benzene, 1.5, 1e-9);
    for (0..3) |i| try testing.expectApproxEqAbs(3.0, distance(&benzene, i, i + 3), 1e-9);

    const fused = [_][]const u8{
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
        "C1CCC2C(C1)CCC1C2CCC2CCCC12",
        "c1cc2cccc3ccc4cccc1c4c32",
        "C1CCC2(CC1)CCCC2",
        "c1ccc(cc1)-c1ccccc1",
    };
    for (fused) |smi| {
        var m = try fromSmiles(smi);
        defer m.deinit();
        _ = try compute2DCoords(testing.allocator, &m, .{});
        errdefer std.debug.print("drawing of {s}\n", .{smi});
        try expectBondLengths(&m, 1.5, 1e-6);
        try testing.expect(minAtomDistance(&m) > 1.4);
    }
}

test "substituents go into the free angle" {
    var m = try fromSmiles("Cc1ccccc1");
    defer m.deinit();
    _ = try compute2DCoords(testing.allocator, &m, .{});
    try expectBondLengths(&m, 1.5, 1e-9);
    // The methyl carbon is equally far from both ortho carbons.
    try testing.expectApproxEqAbs(distance(&m, 0, 2), distance(&m, 0, 6), 1e-9);
    try testing.expectApproxEqAbs(1.5 * @sqrt(3.0), distance(&m, 0, 2), 1e-9);

    // Four substituents on a chain atom form a cross.
    var neo = try fromSmiles("CC(C)(C)C");
    defer neo.deinit();
    _ = try compute2DCoords(testing.allocator, &neo, .{});
    try expectBondLengths(&neo, 1.5, 1e-9);
    for ([_]usize{ 0, 2, 3, 4 }) |i| {
        var opposite: usize = 0;
        for ([_]usize{ 0, 2, 3, 4 }) |j| {
            if (i == j) continue;
            const d = distance(&neo, i, j);
            if (@abs(d - 3.0) < 1e-9) opposite += 1 else try testing.expectApproxEqAbs(1.5 * @sqrt(2.0), d, 1e-9);
        }
        try testing.expectEqual(@as(usize, 1), opposite);
    }
}

/// Whether the drawing shows the molecule's stereo double bonds as marked,
/// judged by the reader in `coord_stereo`.
fn expectDrawnBondStereo(smiles: []const u8) !void {
    const coord_stereo = @import("coord_stereo.zig");
    var m = try fromSmiles(smiles);
    defer m.deinit();
    const report = try compute2DCoords(testing.allocator, &m, .{});
    try testing.expectEqual(@as(usize, 0), report.undrawn_double_bonds);
    var read = try m.clone(testing.allocator);
    defer read.deinit();
    coord_stereo.assignBondStereoFromCoords(&read, null);
    var n_stereo: usize = 0;
    for (m.bonds.items, read.bonds.items) |want, got| {
        if (want.stereo == .none) continue;
        n_stereo += 1;
        try testing.expect(got.stereo != .none);
        // The reader may have picked other reference atoms; each swap of a
        // reference for the other substituent turns cis into trans.
        var same = want.stereo == got.stereo;
        if (want.stereo_atoms[0] != got.stereo_atoms[0]) same = !same;
        if (want.stereo_atoms[1] != got.stereo_atoms[1]) same = !same;
        try testing.expect(same);
    }
    try testing.expect(n_stereo > 0);
}

test "double bond stereo is drawn" {
    const cases = [_][]const u8{
        "F/C=C/F",
        "F/C=C\\F",
        "C/C=C/C=C\\C(=O)O",
        "C/C(F)=C(/Cl)Br",
        "CC/C=C1/CCCC(C)C1",
        "C/C=C1\\CCCC(=O)C1",
        "O/N=C/c1ccccc1",
        "C/N=C(/C)c1ccccc1Cl",
        // Trans double bonds in rings.
        "C1C/C=C/CCCC1",
        "C1CC/C=C/C=C/CCCCC1",
        "C1CC/C=C\\CCCCC1",
    };
    for (cases) |smi| {
        expectDrawnBondStereo(smi) catch |err| {
            std.debug.print("double bond stereo of {s}\n", .{smi});
            return err;
        };
    }
}

test "bridged rings, cages and crowded atoms give valid drawings" {
    const cases = [_][]const u8{
        "C1CC2CCC1C2",
        "C1CC2CCC1CC2",
        "C1C2CC3CC1CC(C2)C3",
        "NC12CC3CC(CC(C3)C1)C2",
        "C12C3C4C1C5C2C3C45",
        "C1CC2CCC1C=C2",
        "CC1(C)C2CCC1(C)C(=O)C2",
        "F[U](F)(F)(F)(F)F",
        "C1CCCCCCCCCCCCCCCCCCC1",
        "c1ccc2c(c1)C1(c3ccccc3-2)c2ccccc2-c2ccccc12",
        "[Fe]12345(C6=C1C2C3=C46)C1=CC=CC15",
    };
    for (cases) |smi| {
        var m = try fromSmiles(smi);
        defer m.deinit();
        _ = try compute2DCoords(testing.allocator, &m, .{});
        errdefer std.debug.print("drawing of {s}\n", .{smi});
        try testing.expect(minAtomDistance(&m) > 0.3 * 1.5);
        for (m.bonds.items) |b| {
            const len = distance(&m, b.begin, b.end);
            try testing.expect(len > 0.5 * 1.5 - 1e-9 and len < 2.0 * 1.5 + 1e-9);
        }
    }
}

test "an atom with twelve neighbours" {
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    const metal = try m.addAtom(.{ .atomic_num = 40, .no_implicit = true });
    for (0..12) |_| {
        const o = try m.addAtom(.{ .atomic_num = 8 });
        _ = try m.addBond(o, metal, .dative);
        const c = try m.addAtom(.{ .atomic_num = 6 });
        _ = try m.addBond(o, c, .single);
    }
    _ = try compute2DCoords(testing.allocator, &m, .{});
    // Every second bond at the metal is drawn longer to make room.
    var longer: usize = 0;
    for (m.bonds.items) |b| {
        const len = distance(&m, b.begin, b.end);
        try testing.expect(len > 0.5 * 1.5 and len < 2.0 * 1.5);
        if (b.order == .dative and len > 1.4 * 1.5) longer += 1;
    }
    try testing.expect(longer >= 5);
    try testing.expect(minAtomDistance(&m) > 0.3 * 1.5);
}

test "fragments are set side by side" {
    var m = try fromSmiles("c1ccccc1.CCO.[Na+].[Cl-].O");
    defer m.deinit();
    _ = try compute2DCoords(testing.allocator, &m, .{});
    try testing.expect(minAtomDistance(&m) > 1.4);
    // Largest first, left to right: benzene, ethanol, then the single atoms.
    const c = m.coords.?;
    var ring_max: f64 = -std.math.inf(f64);
    for (c[0..6]) |p| ring_max = @max(ring_max, p[0]);
    for (c[6..]) |p| try testing.expect(p[0] > ring_max + 1.0);
}

test "the drawing is reproducible" {
    const smi = "CC(C)C[C@H](NC(=O)[C@@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O";
    var a = try fromSmiles(smi);
    defer a.deinit();
    var b = try fromSmiles(smi);
    defer b.deinit();
    _ = try compute2DCoords(testing.allocator, &a, .{});
    _ = try compute2DCoords(testing.allocator, &b, .{});
    _ = try compute2DCoords(testing.allocator, &b, .{});
    try testing.expectEqualSlices(Coord, a.coords.?, b.coords.?);
}

test "long chains and many fragments stay cheap" {
    var chain = Mol.init(testing.allocator);
    defer chain.deinit();
    var prev = try chain.addAtom(.{ .atomic_num = 6 });
    for (0..1500) |_| {
        const next = try chain.addAtom(.{ .atomic_num = 6 });
        _ = try chain.addBond(prev, next, .single);
        prev = next;
    }
    _ = try compute2DCoords(testing.allocator, &chain, .{});
    try expectBondLengths(&chain, 1.5, 1e-6);
    try testing.expectApproxEqAbs(1500.0 * 1.5 * @sqrt(3.0) / 2.0, distance(&chain, 0, 1500), 1e-3);

    var salt = Mol.init(testing.allocator);
    defer salt.deinit();
    for (0..500) |_| _ = try salt.addAtom(.{ .atomic_num = 11, .formal_charge = 1 });
    _ = try compute2DCoords(testing.allocator, &salt, .{});
    const c = salt.coords.?;
    try testing.expect(@abs(c[0][0] - c[1][0]) + @abs(c[0][1] - c[1][1]) > 1.0);
}
