//! Open3DAlign: alignment of two molecules without a common substructure, a
//! port of RDKit's `Code/GraphMol/MolAlign/O3AAlignMolecules.cpp` (Paolo
//! Tosco; Tosco, Balle and Shiri, J. Comput.-Aided Mol. Des. 2011, 25, 777).
//!
//! The algorithm, as RDKit runs it:
//!
//! 1. Each heavy atom gets a histogram of its distances (in whole
//!    angstroms, up to 20) to every atom of its molecule.
//! 2. A linear assignment problem pairs heavy atoms of the reference (rows)
//!    with heavy atoms of the probe (columns): the cost of a pair is the
//!    chi-square difference of their histograms plus a property term (MMFF
//!    partial charges and the MMFF type similarity table, or Crippen logP
//!    contributions), solved with the shortest augmenting path method of
//!    Jonker and Volgenant (`Lap`).
//! 3. The assigned pairs are sorted by how many of their distances to the
//!    other pairs disagree between the molecules (`Sdm.fillFromLap`); the
//!    first 3, 4, ... pairs each give a starting superposition.
//! 4. From each start, pairs of atoms closer than a threshold (0.7, 1.0
//!    and 1.3 A) are collected, nearest first and each atom once
//!    (`Sdm.fillFromDist`), and the superposition on them is repeated while
//!    it gains pairs or lowers the RMSD; the best by score (a Gaussian of
//!    the distance times a property similarity, summed over the pairs) is
//!    kept.
//! 5. All of it is repeated for six weightings of the property term (and,
//!    with MMFF, with and without the type similarity), and the alignment
//!    with the best score is returned.
//!
//! Superpositions are weighted (`align.zig`, RDKit's `AlignPoints`). The
//! probe is moved only by `Result.apply`.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const alignment = @import("align.zig");
const mmff = @import("forcefield/mmff.zig");
const crippen = @import("crippen.zig");
const data = @import("o3a_data.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

// RDKit's constants (`O3AAlignMolecules.h`).
const dummy_cost: i32 = 100000;
const large_negative_weight: i32 = -1_000_000_000;
pub const default_constraint_weight = 100.0;
const max_h_bins = 20;
const max_sdm_iterations = 100;
const max_sdm_threshold_iter = 3;
const threshold_diff_distance = 0.1;
const sdm_threshold_start = 0.7;
const sdm_threshold_step = 0.3;
const charge_weight = 10.0;
const rmsd_threshold = 1.0e-4;
const score_threshold = 0.01;
const scoring_alpha = 5.0;
const scoring_beta = 0.5;
const charge_coeff = 5.0;
const crippen_coeff = 1.0;
const max_weight_coeff = 5;

/// The atom properties that guide the alignment.
pub const Properties = union(enum) {
    /// MMFF94 atom types (1 to 99) and partial charges, one per atom.
    mmff: struct { types: []const u8, charges: []const f64 },
    /// Crippen logP contributions, one per atom.
    crippen: []const f64,
};

/// A pair of atoms the alignment must keep together.
pub const Constraint = struct {
    probe: AtomIdx,
    ref: AtomIdx,
    weight: f64 = default_constraint_weight,
};

pub const Options = struct {
    /// Allow the probe's mirror image.
    reflect: bool = false,
    /// RDKit's `options & 3`: 0 (default) tries every threshold and
    /// weighting, 1 only the largest threshold, 2 also leaves out the MMFF
    /// type similarity, 3 also tries one weighting only.
    accuracy: u2 = 0,
    /// Start from the pairs that are already close instead of the
    /// assignment (`O3_LOCAL_ONLY`): refines an existing superposition.
    local_only: bool = false,
    /// Heavy-atom pairs to keep matched.
    constraints: []const Constraint = &.{},
};

pub const Error = Allocator.Error || error{
    NoCoordinates,
    /// No MMFF94 type for some atom (RDKit: "missing MMFF94 parameters").
    MissingAtomTypes,
    /// A constrained atom is a hydrogen or out of range.
    BadConstraint,
};

/// What the alignment found. The probe is not moved: `apply` does that.
pub const Result = struct {
    allocator: Allocator,
    /// Matched heavy atoms, probe and reference.
    matches: []alignment.AtomPair,
    /// Weight of each match in the superposition.
    weights: []f64,
    /// The O3A score: higher is better.
    score: f64,
    reflect: bool,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.matches);
        self.allocator.free(self.weights);
        self.* = undefined;
    }

    /// Moves the probe's coordinates onto the reference by the weighted
    /// superposition of the matches and returns the RMSD of the matched
    /// atoms (RDKit's `O3A.Align`). With fewer than three matches nothing
    /// moves and the distance between the heavy-atom centroids is returned.
    pub fn apply(self: *const Result, probe: *Mol, ref: *const Mol) Error!f64 {
        const pc = probe.coords orelse return error.NoCoordinates;
        const rc = ref.coords orelse return error.NoCoordinates;
        if (self.matches.len < 3) return centroidDistance(probe, ref);
        const s = try superposeMatches(self.allocator, pc, rc, self.matches, self.weights, self.reflect);
        s.transform.applyAll(pc);
        return matchRmsd(pc, rc, self.matches);
    }

    /// The transform `apply` would apply and the RMSD it would give
    /// (RDKit's `O3A.Trans`), without moving anything.
    pub fn transform(self: *const Result, probe: *const Mol, ref: *const Mol) Error!struct { transform: alignment.Transform, rmsd: f64 } {
        const pc = probe.coords orelse return error.NoCoordinates;
        const rc = ref.coords orelse return error.NoCoordinates;
        if (self.matches.len < 3) return .{ .transform = .{}, .rmsd = matchRmsd(pc, rc, self.matches) };
        const s = try superposeMatches(self.allocator, pc, rc, self.matches, self.weights, self.reflect);
        const moved = try self.allocator.dupe(Coord, pc);
        defer self.allocator.free(moved);
        s.transform.applyAll(moved);
        return .{ .transform = s.transform, .rmsd = matchRmsd(moved, rc, self.matches) };
    }
};

fn matchRmsd(pc: []const Coord, rc: []const Coord, matches: []const alignment.AtomPair) f64 {
    if (matches.len == 0) return 0;
    var sum: f64 = 0;
    for (matches) |m| sum += sqDist(pc[m.probe], rc[m.ref]);
    return @sqrt(sum / @as(f64, @floatFromInt(matches.len)));
}

fn centroidDistance(probe: *const Mol, ref: *const Mol) f64 {
    const c = [2]Coord{ heavyCentroid(ref), heavyCentroid(probe) };
    return @sqrt(sqDist(c[0], c[1]));
}

fn heavyCentroid(mol: *const Mol) Coord {
    var c: Coord = .{ 0, 0, 0 };
    var n: f64 = 0;
    for (mol.atoms.items, mol.coords.?) |a, p| {
        if (a.atomic_num == 1) continue;
        for (0..3) |x| c[x] += p[x];
        n += 1;
    }
    for (&c) |*x| x.* /= n;
    return c;
}

fn sqDist(a: Coord, b: Coord) f64 {
    const d = [3]f64{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
}

/// The weighted superposition of the probe points of `matches` onto the
/// reference points (RDKit's `getAlignmentTransform`).
fn superposeMatches(allocator: Allocator, pc: []const Coord, rc: []const Coord, matches: []const alignment.AtomPair, weights: []const f64, reflect: bool) Allocator.Error!alignment.Superposition {
    const p = try allocator.alloc(Coord, matches.len);
    defer allocator.free(p);
    const r = try allocator.alloc(Coord, matches.len);
    defer allocator.free(r);
    for (matches, p, r) |m, *pp, *rr| {
        pp.* = pc[m.probe];
        rr.* = rc[m.ref];
    }
    return alignment.alignPoints(r, p, .{ .weights = weights, .reflect = reflect });
}

/// Distance histograms of the heavy atoms (`MolHistogram`): row y is the
/// y-th heavy atom, bin k counts the atoms (hydrogens included, the atom
/// itself in bin 0) between k and k + 1 A away.
const Histogram = struct {
    rows: [][max_h_bins]i32,

    fn init(arena: Allocator, mol: *const Mol, coords: []const Coord) Allocator.Error!Histogram {
        var rows: std.ArrayList([max_h_bins]i32) = .empty;
        for (mol.atoms.items, 0..) |a, i| {
            if (a.atomic_num == 1) continue;
            var h: [max_h_bins]i32 = @splat(0);
            for (coords) |c| {
                // RDKit's `get3DDistanceMat` and `floor`.
                const d = @floor(@sqrt(sqDist(coords[i], c)));
                if (d < max_h_bins) h[@intFromFloat(d)] += 1;
            }
            try rows.append(arena, h);
        }
        return .{ .rows = rows.items };
    }
};

/// Everything the cost, weight and scoring functions read (RDKit's
/// `O3AFuncData`).
const FuncData = struct {
    prb: Properties,
    ref: Properties,
    /// The probe's working coordinates, moved as the alignment proceeds.
    prb_pos: []const Coord,
    ref_pos: []const Coord,
    coeff: i32 = 0,
    weight: i32 = 0,
    use_mmff_sim: bool = false,

    fn sim(self: *const FuncData, prb: AtomIdx, ref: AtomIdx) u8 {
        return data.mmff_sim[self.ref.mmff.types[ref] - 1][self.prb.mmff.types[prb] - 1];
    }

    fn values(self: *const FuncData, prb: AtomIdx, ref: AtomIdx) [2]f64 {
        return switch (self.prb) {
            .mmff => |p| .{ p.charges[prb], self.ref.mmff.charges[ref] },
            .crippen => |p| .{ p[prb], self.ref.crippen[ref] },
        };
    }

    /// `o3aMMFFCostFunc` / `o3aCrippenCostFunc`.
    fn cost(self: *const FuncData, prb: AtomIdx, ref: AtomIdx, h_sum: f64) i32 {
        const v = self.values(prb, ref);
        const coeff: f64 = @floatFromInt(self.coeff);
        var x = coeff * charge_weight * @abs(v[1] - v[0]);
        if (self.prb == .mmff and self.use_mmff_sim) {
            x += @as(f64, @floatFromInt(max_weight_coeff - self.coeff)) * @as(f64, @floatFromInt(self.sim(prb, ref)));
        }
        // `std::lround`: halves away from zero, as `@round`.
        return @intFromFloat(@round((x + h_sum) * 1.0e3));
    }

    /// `o3aMMFFWeightFunc` / `o3aCrippenWeightFunc`.
    fn weightOf(self: *const FuncData, prb: AtomIdx, ref: AtomIdx) f64 {
        const v = self.values(prb, ref);
        switch (self.prb) {
            .mmff => {
                const w: f64 = @floatFromInt(self.weight);
                return @as(f64, @floatFromInt(max_weight_coeff - self.weight)) *
                    ((1.0 + charge_coeff * @abs(v[1] + v[0])) / (1.0 + @abs(v[1] - v[0]))) +
                    w / @as(f64, @floatFromInt(self.sim(prb, ref)));
            },
            .crippen => return 0.01 + @abs(v[1] + v[0]) / (1.0 + @abs(v[1] - v[0])),
        }
    }

    /// `o3aMMFFScoringFunc` / `o3aCrippenScoringFunc`.
    fn scoreOf(self: *const FuncData, prb: AtomIdx, ref: AtomIdx) f64 {
        const v = self.values(prb, ref);
        const d2 = sqDist(self.ref_pos[ref], self.prb_pos[prb]);
        const coeff: f64 = if (self.prb == .mmff) charge_coeff else crippen_coeff;
        return (scoring_alpha + (1.0 + coeff * @abs(v[1] + v[0])) / (1.0 + @abs(v[1] - v[0]))) * libm.exp(-scoring_beta * d2);
    }
};

/// RDKit's `LAP`: the cost matrix and the Jonker-Volgenant solver.
const Lap = struct {
    dim: usize,
    cost: []i32,
    row_sol: []i32,
    col_sol: []i32,
    free: []i32,
    col_list: []i32,
    matches: []i32,
    d: []i32,
    v: []i32,
    pred: []i32,

    fn init(arena: Allocator, dim: usize) Allocator.Error!Lap {
        return .{
            .dim = dim,
            .cost = try arena.alloc(i32, dim * dim),
            .row_sol = try arena.alloc(i32, dim),
            .col_sol = try arena.alloc(i32, dim),
            .free = try arena.alloc(i32, dim),
            .col_list = try arena.alloc(i32, dim),
            .matches = try arena.alloc(i32, dim),
            .d = try arena.alloc(i32, dim),
            .v = try arena.alloc(i32, dim),
            .pred = try arena.alloc(i32, dim),
        };
    }

    fn c(self: *const Lap, i: anytype, j: anytype) i32 {
        return self.cost[@as(usize, @intCast(i)) * self.dim + @as(usize, @intCast(j))];
    }

    /// `computeCostMatrix`: reference heavy atoms on rows, probe heavy atoms
    /// on columns, padding at `dummy_cost`.
    fn computeCostMatrix(self: *Lap, prb: *const Mol, prb_hist: *const Histogram, ref: *const Mol, ref_hist: *const Histogram, constraints: []const Constraint, fd: *const FuncData) void {
        @memset(self.cost, dummy_cost);
        var map_idx: usize = 0;
        var y: usize = 0;
        for (ref.atoms.items, 0..) |ra, i| {
            if (ra.atomic_num == 1) continue;
            var x: usize = 0;
            for (prb.atoms.items, 0..) |pa, j| {
                if (pa.atomic_num == 1) continue;
                if (map_idx < constraints.len and j == constraints[map_idx].probe and i == constraints[map_idx].ref) {
                    self.cost[y * self.dim + x] = large_negative_weight;
                    map_idx += 1;
                } else {
                    var h_sum: f64 = 0;
                    for (0..max_h_bins) |k| {
                        const r = ref_hist.rows[y][k];
                        const p = prb_hist.rows[x][k];
                        if (r == 0 and p == 0) continue;
                        const diff: f64 = @floatFromInt(r - p);
                        h_sum += diff * diff / @as(f64, @floatFromInt(r + p));
                    }
                    self.cost[y * self.dim + x] = fd.cost(@intCast(j), @intCast(i), h_sum);
                }
                x += 1;
            }
            y += 1;
        }
    }

    /// `computeMinCostPath`: Jonker, R.; Volgenant, A. Computing 1987, 38,
    /// 325, as RDKit transcribes it.
    fn solve(self: *Lap) void {
        const dim: i32 = @intCast(self.dim);
        var num_free: i32 = 0;
        @memset(self.matches, 0);
        // Column reduction, in reverse order.
        var j: i32 = dim - 1;
        while (j >= 0) : (j -= 1) {
            var min = self.c(0, j);
            var imin: i32 = 0;
            var i: i32 = 1;
            while (i < dim) : (i += 1) {
                if (self.c(i, j) < min) {
                    min = self.c(i, j);
                    imin = i;
                }
            }
            self.v[@intCast(j)] = min;
            self.matches[@intCast(imin)] += 1;
            if (self.matches[@intCast(imin)] == 1) {
                self.row_sol[@intCast(imin)] = j;
                self.col_sol[@intCast(j)] = imin;
            } else {
                self.col_sol[@intCast(j)] = -1;
            }
        }
        // Reduction transfer.
        var i: i32 = 0;
        while (i < dim) : (i += 1) {
            const ui: usize = @intCast(i);
            if (self.matches[ui] == 0) {
                self.free[@intCast(num_free)] = i;
                num_free += 1;
            } else if (self.matches[ui] == 1) {
                const j1 = self.row_sol[ui];
                var min: i32 = dummy_cost;
                j = 0;
                while (j < dim) : (j += 1) {
                    if (j != j1 and self.c(i, j) - self.v[@intCast(j)] < min) min = self.c(i, j) - self.v[@intCast(j)];
                }
                self.v[@intCast(j1)] -= min;
            }
        }
        // Augmenting row reduction, twice.
        for (0..2) |_| {
            var k: i32 = 0;
            const prv_num_free = num_free;
            num_free = 0;
            while (k < prv_num_free) {
                i = self.free[@intCast(k)];
                k += 1;
                var u_min = self.c(i, 0) - self.v[0];
                var j1: i32 = 0;
                var j2: i32 = 0;
                var u_sub_min: i32 = dummy_cost;
                j = 1;
                while (j < dim) : (j += 1) {
                    const h = self.c(i, j) - self.v[@intCast(j)];
                    if (h < u_sub_min) {
                        if (h >= u_min) {
                            u_sub_min = h;
                            j2 = j;
                        } else {
                            u_sub_min = u_min;
                            u_min = h;
                            j2 = j1;
                            j1 = j;
                        }
                    }
                }
                var row0 = self.col_sol[@intCast(j1)];
                if (u_min < u_sub_min) {
                    self.v[@intCast(j1)] -= u_sub_min - u_min;
                } else if (row0 >= 0) {
                    j1 = j2;
                    row0 = self.col_sol[@intCast(j2)];
                }
                self.row_sol[@intCast(i)] = j1;
                self.col_sol[@intCast(j1)] = i;
                if (row0 >= 0) {
                    if (u_min < u_sub_min) {
                        k -= 1;
                        self.free[@intCast(k)] = row0;
                    } else {
                        self.free[@intCast(num_free)] = row0;
                        num_free += 1;
                    }
                }
            }
        }
        // Augment the solution for each free row.
        var f: i32 = 0;
        while (f < num_free) : (f += 1) {
            const free_row = self.free[@intCast(f)];
            j = 0;
            while (j < dim) : (j += 1) {
                const uj: usize = @intCast(j);
                self.d[uj] = self.c(free_row, j) - self.v[uj];
                self.pred[uj] = free_row;
                self.col_list[uj] = j;
            }
            var low: i32 = 0;
            var up: i32 = 0;
            var last: i32 = 0;
            var min: i32 = 0;
            var end_of_path: i32 = 0;
            var found = false;
            while (!found) {
                if (up == low) {
                    last = low - 1;
                    min = self.d[@intCast(self.col_list[@intCast(up)])];
                    up += 1;
                    var k: i32 = up;
                    while (k < dim) : (k += 1) {
                        j = self.col_list[@intCast(k)];
                        const h = self.d[@intCast(j)];
                        if (h <= min) {
                            if (h < min) {
                                up = low;
                                min = h;
                            }
                            self.col_list[@intCast(k)] = self.col_list[@intCast(up)];
                            self.col_list[@intCast(up)] = j;
                            up += 1;
                        }
                    }
                    k = low;
                    while (k < up) : (k += 1) {
                        if (self.col_sol[@intCast(self.col_list[@intCast(k)])] < 0) {
                            end_of_path = self.col_list[@intCast(k)];
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    const j1 = self.col_list[@intCast(low)];
                    low += 1;
                    i = self.col_sol[@intCast(j1)];
                    const h = self.c(i, j1) - self.v[@intCast(j1)] - min;
                    var k: i32 = up;
                    while (k < dim) : (k += 1) {
                        j = self.col_list[@intCast(k)];
                        const v2 = self.c(i, j) - self.v[@intCast(j)] - h;
                        if (v2 < self.d[@intCast(j)]) {
                            self.pred[@intCast(j)] = i;
                            if (v2 == min) {
                                if (self.col_sol[@intCast(j)] < 0) {
                                    end_of_path = j;
                                    found = true;
                                    break;
                                }
                                self.col_list[@intCast(k)] = self.col_list[@intCast(up)];
                                self.col_list[@intCast(up)] = j;
                                up += 1;
                            }
                            self.d[@intCast(j)] = v2;
                        }
                    }
                }
            }
            // Update the column prices.
            var k: i32 = 0;
            while (k <= last) : (k += 1) {
                const j1 = self.col_list[@intCast(k)];
                self.v[@intCast(j1)] += self.d[@intCast(j1)] - min;
            }
            // Reset the assignments along the alternating path.
            while (true) {
                i = self.pred[@intCast(end_of_path)];
                self.col_sol[@intCast(end_of_path)] = i;
                const j1 = end_of_path;
                end_of_path = self.row_sol[@intCast(i)];
                self.row_sol[@intCast(i)] = j1;
                if (i == free_row) break;
            }
        }
    }
};

/// A pair of the SDM matrix: reference and probe atom.
const Element = struct {
    ref: AtomIdx,
    prb: AtomIdx,
    score: i32 = 0,
    cost: i32 = 0,
    sq_dist: f64 = 0,
    /// Weight of the constraint on this pair, or null.
    constraint: ?f64 = null,

    fn byScore(_: void, a: Element, b: Element) bool {
        if (a.score != b.score) return a.score < b.score;
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.ref != b.ref) return a.ref < b.ref;
        return a.prb < b.prb;
    }

    fn byDist(_: void, a: Element, b: Element) bool {
        const aw = a.constraint orelse 0.0;
        const bw = b.constraint orelse 0.0;
        if (aw != bw) return aw > bw;
        if (a.sq_dist != b.sq_dist) return a.sq_dist < b.sq_dist;
        if (a.ref != b.ref) return a.ref < b.ref;
        return a.prb < b.prb;
    }
};

/// Everything one alignment needs.
const Context = struct {
    arena: Allocator,
    prb: *const Mol,
    ref: *const Mol,
    prb_heavy: []AtomIdx,
    ref_heavy: []AtomIdx,
    /// The probe's working coordinates.
    work: []Coord,
    ref_pos: []const Coord,
    constraints: []const Constraint,
    fd: FuncData,
    reflect: bool,
    accuracy: u2,
    local_only: bool,

    /// `SDM::fillFromLAP`.
    fn fillFromLap(self: *Context, lap: *const Lap) Allocator.Error![]Element {
        var list: std.ArrayList(Element) = .empty;
        for (0..self.ref_heavy.len) |i| {
            const col = lap.row_sol[i];
            const cost = lap.c(i, col);
            if (cost >= dummy_cost) continue;
            try list.append(self.arena, .{ .ref = self.ref_heavy[i], .prb = self.prb_heavy[@intCast(col)], .cost = cost });
        }
        const e = list.items;
        for (e) |*x| {
            if (x.cost < 0) {
                for (self.constraints) |cn| {
                    if (cn.probe == x.prb and cn.ref == x.ref) {
                        x.constraint = cn.weight;
                        break;
                    }
                }
            }
        }
        for (e) |*x| {
            x.score = 0;
            if (x.cost < 0) continue;
            for (e) |y| {
                if (x.ref == y.ref and x.prb == y.prb) continue;
                const d = @abs(@sqrt(sqDist(self.ref_pos[x.ref], self.ref_pos[y.ref])) - @sqrt(sqDist(self.work[x.prb], self.work[y.prb])));
                if (d > threshold_diff_distance) x.score += 1;
            }
        }
        std.mem.sort(Element, e, {}, Element.byScore);
        return e;
    }

    /// `SDM::fillFromDist`: heavy-atom pairs closer than `threshold`
    /// (constrained pairs always), nearest first, up to the first one that
    /// repeats an atom.
    fn fillFromDist(self: *Context, threshold: f64) Allocator.Error![]Element {
        var list: std.ArrayList(Element) = .empty;
        const sq_threshold = threshold * threshold;
        var map_idx: usize = 0;
        for (self.ref_heavy) |i| {
            for (self.prb_heavy) |j| {
                const d2 = sqDist(self.ref_pos[i], self.work[j]);
                const cs = self.constraints;
                const is_constraint = map_idx < cs.len and j == cs[map_idx].probe and i == cs[map_idx].ref;
                if (!(d2 < sq_threshold) and !is_constraint) continue;
                var el: Element = .{ .ref = i, .prb = j, .sq_dist = d2 };
                if (is_constraint) {
                    el.constraint = cs[map_idx].weight;
                    // Duplicates of a pair: the one with the highest weight,
                    // which sorts first.
                    while (map_idx < cs.len and j == cs[map_idx].probe and i == cs[map_idx].ref) map_idx += 1;
                }
                try list.append(self.arena, el);
            }
        }
        const e = list.items;
        std.mem.sort(Element, e, {}, Element.byDist);
        const ref_used = try self.arena.alloc(bool, self.ref.numAtoms());
        @memset(ref_used, false);
        const prb_used = try self.arena.alloc(bool, self.prb.numAtoms());
        @memset(prb_used, false);
        var pairs: usize = 0;
        for (e) |x| {
            if (ref_used[x.ref] or prb_used[x.prb]) break;
            ref_used[x.ref] = true;
            prb_used[x.prb] = true;
            pairs += 1;
        }
        return e[0..pairs];
    }

    /// `SDM::prepareMatchWeightsVect` on the first `n` pairs.
    fn matchesAndWeights(self: *Context, sdm: []const Element) Allocator.Error!struct { matches: []alignment.AtomPair, weights: []f64 } {
        const matches = try self.arena.alloc(alignment.AtomPair, sdm.len);
        const weights = try self.arena.alloc(f64, sdm.len);
        var min: f64 = std.math.floatMax(f64);
        for (sdm, matches, weights, 0..) |el, *m, *w, i| {
            m.* = .{ .probe = el.prb, .ref = el.ref };
            w.* = self.fd.weightOf(el.prb, el.ref);
            if (el.constraint) |cw| w.* += cw;
            if (i == 0 or w.* < min) min = w.*;
        }
        for (weights) |*w| w.* /= min;
        return .{ .matches = matches, .weights = weights };
    }

    /// `SDM::scoreAlignment` at the current working coordinates.
    fn score(self: *const Context, sdm: []const Element) f64 {
        var s: f64 = 0;
        for (sdm) |el| s += self.fd.scoreOf(el.prb, el.ref);
        return s;
    }

    /// The weighted superposition of the pairs: transform and RMSD (RDKit's
    /// `getAlignmentTransform`, `sqrt(weighted ssr / n)`).
    fn transformOf(self: *Context, sdm: []const Element) Allocator.Error!struct { transform: alignment.Transform, rmsd: f64 } {
        const mw = try self.matchesAndWeights(sdm);
        const s = try superposeMatches(self.arena, self.work, self.ref_pos, mw.matches, mw.weights, self.reflect);
        return .{ .transform = s.transform, .rmsd = @sqrt(s.ssr / @as(f64, @floatFromInt(sdm.len))) };
    }

    const Outcome = struct { matches: []alignment.AtomPair, weights: []f64, score: f64 };

    /// One alignment with the current weighting (the inner `O3A`
    /// constructor): the matches, their weights under this weighting, and
    /// the score.
    fn run(self: *Context, lap: ?*Lap, prb_hist: ?*const Histogram, ref_hist: ?*const Histogram) Allocator.Error!Outcome {
        var start: []Element = undefined;
        if (self.local_only) {
            start = try self.fillFromDist(sdm_threshold_start);
        } else {
            lap.?.computeCostMatrix(self.prb, prb_hist.?, self.ref, ref_hist.?, self.constraints, &self.fd);
            lap.?.solve();
            start = try self.fillFromLap(lap.?);
        }
        var best: [3]?[]Element = .{ null, null, null };
        var pairs = [4]usize{ 0, 0, 0, 0 };
        var scores = [3]f64{ 0, 0, 0 };
        var rmsd = [2]f64{ 0, 0 };
        var i: usize = 3;
        while (i < start.len) : (i += 1) {
            const t = try self.transformOf(start[0..i]);
            t.transform.applyAll(self.work);
            var it: usize = if (self.accuracy < 1) 0 else max_sdm_threshold_iter - 1;
            pairs[1] = 0;
            scores[1] = 0;
            while (it < max_sdm_threshold_iter) : (it += 1) {
                pairs[2] = 0;
                var flag = true;
                var iter: usize = 0;
                const threshold = sdm_threshold_start + @as(f64, @floatFromInt(it)) * sdm_threshold_step;
                while (flag and iter < max_sdm_iterations) {
                    const progress = try self.fillFromDist(threshold);
                    pairs[3] = progress.len;
                    if (pairs[3] < 3) break;
                    const tr = try self.transformOf(progress);
                    rmsd[1] = tr.rmsd;
                    flag = pairs[3] > pairs[2] or (pairs[3] == pairs[2] and (iter == 0 or rmsd[0] - rmsd[1] > rmsd_threshold));
                    if (flag) {
                        pairs[2] = pairs[3];
                        rmsd[0] = rmsd[1];
                        best[2] = progress;
                        tr.transform.applyAll(self.work);
                    }
                    iter += 1;
                }
                scores[2] = if (pairs[2] >= 3) self.score(best[2].?) else 0.0;
                if (scores[2] - scores[1] > score_threshold) {
                    pairs[1] = pairs[2];
                    scores[1] = scores[2];
                    best[1] = best[2];
                }
            }
            if (scores[1] - scores[0] > score_threshold) {
                pairs[0] = pairs[1];
                scores[0] = scores[1];
                best[0] = best[1];
            }
        }
        if (pairs[0] < 3 and start.len >= 3) {
            pairs[0] = start.len;
            best[0] = start;
            scores[0] = self.score(start);
        }
        if (pairs[0] < 3) return .{ .matches = &.{}, .weights = &.{}, .score = 0 };
        const mw = try self.matchesAndWeights(best[0].?);
        return .{ .matches = mw.matches, .weights = mw.weights, .score = scores[0] };
    }
};

/// Open3DAlign of `probe` onto `ref` with the given atom properties (one
/// entry per atom of each molecule, hydrogens included). Neither molecule is
/// moved; see `Result.apply`.
pub fn compute(allocator: Allocator, probe: *const Mol, ref: *const Mol, prb_props: Properties, ref_props: Properties, options: Options) Error!Result {
    const pc = probe.coords orelse return error.NoCoordinates;
    const rc = ref.coords orelse return error.NoCoordinates;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var prb_heavy: std.ArrayList(AtomIdx) = .empty;
    for (probe.atoms.items, 0..) |a, i| if (a.atomic_num != 1) try prb_heavy.append(arena, @intCast(i));
    var ref_heavy: std.ArrayList(AtomIdx) = .empty;
    for (ref.atoms.items, 0..) |a, i| if (a.atomic_num != 1) try ref_heavy.append(arena, @intCast(i));

    // RDKit's `O3AConstraintVect`: sorted by probe atom, reference atom,
    // decreasing weight, then order of addition.
    const constraints = try arena.dupe(Constraint, options.constraints);
    for (constraints) |cn| {
        if (cn.probe >= probe.numAtoms() or cn.ref >= ref.numAtoms()) return error.BadConstraint;
        if (probe.atoms.items[cn.probe].atomic_num == 1 or ref.atoms.items[cn.ref].atomic_num == 1) return error.BadConstraint;
    }
    std.sort.insertion(Constraint, constraints, {}, struct {
        fn less(_: void, a: Constraint, b: Constraint) bool {
            if (a.probe != b.probe) return a.probe < b.probe;
            if (a.ref != b.ref) return a.ref < b.ref;
            return a.weight > b.weight;
        }
    }.less);

    const work = try arena.dupe(Coord, pc);
    var ctx: Context = .{
        .arena = arena,
        .prb = probe,
        .ref = ref,
        .prb_heavy = prb_heavy.items,
        .ref_heavy = ref_heavy.items,
        .work = work,
        .ref_pos = rc,
        .constraints = constraints,
        .fd = .{ .prb = prb_props, .ref = ref_props, .prb_pos = work, .ref_pos = rc },
        .reflect = options.reflect,
        .accuracy = options.accuracy,
        .local_only = options.local_only,
    };
    var lap: ?Lap = null;
    var prb_hist: ?Histogram = null;
    var ref_hist: ?Histogram = null;
    if (!options.local_only) {
        ref_hist = try Histogram.init(arena, ref, rc);
        prb_hist = try Histogram.init(arena, probe, pc);
        lap = try Lap.init(arena, @max(ref_heavy.items.len, prb_heavy.items.len));
    }

    var best: Context.Outcome = .{ .matches = &.{}, .weights = &.{}, .score = 0 };
    const mmff_sim_loops: u32 = if (options.accuracy < 2 and prb_props == .mmff) 1 else 0;
    var l: u32 = 0;
    while (l <= mmff_sim_loops) : (l += 1) {
        ctx.fd.use_mmff_sim = l == 1;
        var cc: i32 = 0;
        while (cc <= max_weight_coeff) : (cc += if (options.accuracy < 3) 1 else max_weight_coeff + 1) {
            ctx.fd.weight = if (l == 1) cc else 0;
            ctx.fd.coeff = cc;
            const r = try ctx.run(if (lap) |*x| x else null, if (prb_hist) |*h| h else null, if (ref_hist) |*h| h else null);
            if (r.score - best.score > score_threshold or @abs(best.score) < 1.0e-10) best = r;
        }
    }
    const matches = try allocator.dupe(alignment.AtomPair, best.matches);
    errdefer allocator.free(matches);
    const weights = try allocator.dupe(f64, best.weights);
    return .{ .allocator = allocator, .matches = matches, .weights = weights, .score = best.score, .reflect = options.reflect };
}

/// `GetO3A`: Open3DAlign with MMFF94 atom types and partial charges. Both
/// molecules need their hydrogens as atoms for the charges to be MMFF's.
pub fn computeMmff(allocator: Allocator, probe: *Mol, ref: *Mol, options: Options) Error!Result {
    var pp = mmff.Properties.init(allocator, probe) catch |err| return mmffError(err);
    defer pp.deinit();
    var rp = mmff.Properties.init(allocator, ref) catch |err| return mmffError(err);
    defer rp.deinit();
    if (!pp.valid or !rp.valid) return error.MissingAtomTypes;
    return compute(allocator, probe, ref, .{ .mmff = .{ .types = pp.types, .charges = pp.partial_charges } }, .{ .mmff = .{ .types = rp.types, .charges = rp.partial_charges } }, options);
}

fn mmffError(err: mmff.Error) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.MissingAtomTypes,
    };
}

/// `GetCrippenO3A`: Open3DAlign with Crippen logP contributions.
pub fn computeCrippen(allocator: Allocator, probe: *Mol, ref: *Mol, options: Options) Error!Result {
    var model = try crippen.Model.init(allocator);
    defer model.deinit();
    return computeCrippenWith(allocator, &model, probe, ref, options);
}

/// `computeCrippen` with compiled Crippen patterns.
pub fn computeCrippenWith(allocator: Allocator, model: *const crippen.Model, probe: *Mol, ref: *Mol, options: Options) Error!Result {
    const pl = try allocator.alloc(f64, probe.numAtoms());
    defer allocator.free(pl);
    const pm = try allocator.alloc(f64, probe.numAtoms());
    defer allocator.free(pm);
    const rl = try allocator.alloc(f64, ref.numAtoms());
    defer allocator.free(rl);
    const rm = try allocator.alloc(f64, ref.numAtoms());
    defer allocator.free(rm);
    try model.atomContribs(allocator, probe, pl, pm);
    try model.atomContribs(allocator, ref, rl, rm);
    return compute(allocator, probe, ref, .{ .crippen = pl }, .{ .crippen = rl }, options);
}

const testing = std.testing;
const root = @import("root.zig");
const embed = @import("embed.zig");

test "a rotated copy of a molecule aligns back onto it" {
    const allocator = testing.allocator;
    var m = try root.parseSmiles(allocator, "CC(=O)Nc1ccc(O)cc1", .{});
    defer m.deinit();
    var ref = try embed.embed(allocator, &m, .{ .seed = 3 });
    defer ref.deinit();
    var probe = try ref.clone(allocator);
    defer probe.deinit();
    const rot: alignment.Transform = .{
        .rotation = .{ .{ 0.36, 0.48, -0.8 }, .{ -0.8, 0.6, 0.0 }, .{ 0.48, 0.64, 0.6 } },
        .translation = .{ 3.0, -2.0, 1.5 },
    };
    rot.applyAll(probe.coords.?);
    var heavy: usize = 0;
    for (m.atoms.items) |a| heavy += @intFromBool(a.atomic_num != 1);
    inline for (.{ true, false }) |use_mmff| {
        var r = if (use_mmff) try computeMmff(allocator, &probe, &ref, .{}) else try computeCrippen(allocator, &probe, &ref, .{});
        defer r.deinit();
        try testing.expectEqual(heavy, r.matches.len);
        try testing.expect(r.score > 0);
        var moved = try probe.clone(allocator);
        defer moved.deinit();
        const rmsd = try r.apply(&moved, &ref);
        try testing.expect(rmsd < 1e-6);
        for (r.matches) |p| try testing.expectEqual(p.ref, p.probe);
    }
}

test "the assignment solver finds the cheapest permutation" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    var lap = try Lap.init(arena_state.allocator(), 4);
    const cost = [16]i32{ 9, 2, 7, 8, 6, 4, 3, 7, 5, 8, 1, 8, 7, 6, 9, 4 };
    @memcpy(lap.cost, &cost);
    lap.solve();
    // Rows to columns 1, 0, 2, 3: 2 + 6 + 1 + 4 = 13, the optimum.
    try testing.expectEqualSlices(i32, &.{ 1, 0, 2, 3 }, lap.row_sol);
}
