//! 3D pharmacophores (RDKit's `rdkit.Chem.Pharm3D`: `Pharmacophore.py` and
//! the matching half of `EmbedLib.py`).
//!
//! A `Pharmacophore` is a list of features (family, type and position) with
//! a matrix of bounds on the distances between them: an upper bound for
//! each pair (i, j) with i < j and a lower bound for the pair in the other
//! triangle, as RDKit stores them, plus bounds on the topological (bond
//! count) distance. `matchPharmacophoreToMol` lists, for each feature of the
//! pharmacophore, the features of the molecule of the same family;
//! `getAllPharmacophoreMatches` combines them in RDKit's order (the first
//! feature varies slowest), dropping combinations in which two features
//! share an atom (`ChemicalFeatures.GetAtomMatch`) or whose distances fall
//! outside the bounds.
//!
//! Where RDKit checks a combination against the distance-geometry bounds
//! matrix of the molecule (`CoarseScreenPharmacophore`, then triangle
//! smoothing), this module checks the distances between the feature
//! positions of the molecule as it is placed (its coordinates), which is the
//! test for a given conformer. `coarseScreen` is the port of the screen over
//! a bounds matrix for callers that have one.
//!
//! `embedPharmacophore` (`EmbedPharmacophore`) embeds a molecule onto a
//! pharmacophore: `pharmacophoreBounds` writes the pharmacophore into the
//! molecule's bounds matrix (`UpdatePharmacophoreBounds`, a feature of
//! several atoms as an extra point at their centre), and `embed.embed`
//! embeds with it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const features_mod = @import("features.zig");
const embed_mod = @import("embed.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

pub const Error = error{
    /// A feature index is outside the pharmacophore.
    IndexOutOfBounds,
    /// A distance check was asked for but a molecule feature has no
    /// position (the molecule has no coordinates).
    NoCoordinates,
} || Allocator.Error;

/// A free chemical feature: no atoms, only a family, a type and a place.
pub const Feature = struct {
    family: []const u8,
    kind: []const u8 = "",
    pos: Coord,
};

pub const Pharmacophore = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    features: []Feature,
    /// Row-major n by n. Upper bounds at `[i * n + j]` for i < j, lower
    /// bounds at `[j * n + i]` (`_boundsMat`).
    bounds: []f64,
    /// The same layout for topological distances (`_boundsMat2D`).
    bounds_2d: []i64,

    /// `Pharmacophore(feats)`: the bounds start as the distances between
    /// the given positions (upper and lower alike), the 2D bounds as 0 to
    /// 1000.
    pub fn init(allocator: Allocator, feats: []const Feature) Allocator.Error!Pharmacophore {
        var self = try initOpen(allocator, feats, 0.0, 0.0);
        const n = feats.len;
        for (0..n) |i| {
            for (i + 1..n) |j| {
                const d = distance(feats[i].pos, feats[j].pos);
                self.bounds[i * n + j] = d;
                self.bounds[j * n + i] = d;
            }
        }
        return self;
    }

    /// Without constraints: lower bounds 0, upper bounds infinite (positions
    /// are only stored).
    pub fn initUnbounded(allocator: Allocator, feats: []const Feature) Allocator.Error!Pharmacophore {
        return initOpen(allocator, feats, 0.0, std.math.inf(f64));
    }

    fn initOpen(allocator: Allocator, feats: []const Feature, lower: f64, upper: f64) Allocator.Error!Pharmacophore {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n = feats.len;
        const copy = try a.alloc(Feature, n);
        for (feats, copy) |f, *c| c.* = .{ .family = try a.dupe(u8, f.family), .kind = try a.dupe(u8, f.kind), .pos = f.pos };
        const bounds = try a.alloc(f64, n * n);
        const bounds_2d = try a.alloc(i64, n * n);
        @memset(bounds, 0.0);
        @memset(bounds_2d, 0);
        for (0..n) |i| {
            for (i + 1..n) |j| {
                bounds[i * n + j] = upper;
                bounds[j * n + i] = lower;
                bounds_2d[i * n + j] = 1000;
            }
        }
        return .{ .allocator = allocator, .arena = arena, .features = copy, .bounds = bounds, .bounds_2d = bounds_2d };
    }

    /// A pharmacophore of the features of a placed molecule, like
    /// `Pharmacophore(molFeatures)`. Features without a position give
    /// `error.NoCoordinates`.
    pub fn fromMolFeatures(allocator: Allocator, mol_features: []const features_mod.Feature) Error!Pharmacophore {
        var tmp = std.heap.ArenaAllocator.init(allocator);
        defer tmp.deinit();
        const feats = try tmp.allocator().alloc(Feature, mol_features.len);
        for (mol_features, feats) |f, *o| {
            o.* = .{ .family = f.family, .kind = f.name, .pos = f.position orelse return error.NoCoordinates };
        }
        return init(allocator, feats);
    }

    pub fn deinit(self: *Pharmacophore) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn len(self: *const Pharmacophore) usize {
        return self.features.len;
    }

    fn check(self: *const Pharmacophore, i: usize, j: usize) Error!void {
        if (i >= self.len() or j >= self.len()) return error.IndexOutOfBounds;
    }

    pub fn getUpperBound(self: *const Pharmacophore, i: usize, j: usize) Error!f64 {
        try self.check(i, j);
        return self.bounds[@min(i, j) * self.len() + @max(i, j)];
    }

    pub fn getLowerBound(self: *const Pharmacophore, i: usize, j: usize) Error!f64 {
        try self.check(i, j);
        return self.bounds[@max(i, j) * self.len() + @min(i, j)];
    }

    pub fn setUpperBound(self: *Pharmacophore, i: usize, j: usize, value: f64) Error!void {
        try self.check(i, j);
        self.bounds[@min(i, j) * self.len() + @max(i, j)] = value;
    }

    pub fn setLowerBound(self: *Pharmacophore, i: usize, j: usize, value: f64) Error!void {
        try self.check(i, j);
        self.bounds[@max(i, j) * self.len() + @min(i, j)] = value;
    }

    pub fn getUpperBound2D(self: *const Pharmacophore, i: usize, j: usize) Error!i64 {
        try self.check(i, j);
        return self.bounds_2d[@min(i, j) * self.len() + @max(i, j)];
    }

    pub fn getLowerBound2D(self: *const Pharmacophore, i: usize, j: usize) Error!i64 {
        try self.check(i, j);
        return self.bounds_2d[@max(i, j) * self.len() + @min(i, j)];
    }

    pub fn setUpperBound2D(self: *Pharmacophore, i: usize, j: usize, value: i64) Error!void {
        try self.check(i, j);
        self.bounds_2d[@min(i, j) * self.len() + @max(i, j)] = value;
    }

    pub fn setLowerBound2D(self: *Pharmacophore, i: usize, j: usize, value: i64) Error!void {
        try self.check(i, j);
        self.bounds_2d[@max(i, j) * self.len() + @min(i, j)] = value;
    }

    /// Writes the bounds as RDKit's `__str__` does: lower bounds below the
    /// diagonal, upper bounds above.
    pub fn write(self: *const Pharmacophore, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const n = self.len();
        try w.splatByteAll(' ', 14);
        for (self.features) |f| try w.print("{s: >13} ", .{f.family});
        try w.writeByte('\n');
        for (self.features, 0..) |f, i| {
            try w.print("{s: >13} ", .{f.family});
            for (0..n) |j| {
                if (j < i) {
                    try w.print("{d: >13.3} ", .{self.bounds[i * n + j]});
                } else if (j > i) {
                    try w.print("{d: >13.3} ", .{self.bounds[i * n + j]});
                } else try w.print("{d: >13.3} ", .{@as(f64, 0.0)});
            }
            try w.writeByte('\n');
        }
    }
};

fn distance(a: Coord, b: Coord) f64 {
    var s: f64 = 0;
    for (0..3) |k| {
        const d = a[k] - b[k];
        s += d * d;
    }
    return @sqrt(s);
}

/// The molecule features of each feature of a pharmacophore.
pub const Candidates = struct {
    arena: std.heap.ArenaAllocator,
    /// For each pharmacophore feature the indices (into the molecule's
    /// feature list) of the features of its family, in list order.
    lists: []const []const usize,

    pub fn deinit(self: *Candidates) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// `MatchPharmacophoreToMol` / `MatchFeatsToMol`: null when some feature of
/// the pharmacophore has no feature of its family in the molecule.
pub fn matchPharmacophoreToMol(allocator: Allocator, mol_features: []const features_mod.Feature, p: *const Pharmacophore) Allocator.Error!?Candidates {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const lists = try a.alloc([]const usize, p.len());
    for (p.features, lists) |pf, *out| {
        var l: std.ArrayList(usize) = .empty;
        for (mol_features, 0..) |mf, k| {
            if (std.mem.eql(u8, mf.family, pf.family)) try l.append(a, k);
        }
        if (l.items.len == 0) {
            arena.deinit();
            return null;
        }
        out.* = l.items;
    }
    return .{ .arena = arena, .lists = lists };
}

pub const MatchOptions = struct {
    /// Require the distances between the positions of the molecule's
    /// features to lie within the bounds. Needs coordinates.
    check_3d: bool = true,
    /// Require the topological distances to lie within the 2D bounds.
    use_2d_limits: bool = false,
    /// Stop after this many matches (0: all).
    limit: usize = 0,
};

/// The matches found: each is, for every pharmacophore feature in order,
/// the index of the molecule feature assigned to it.
pub const Matches = struct {
    arena: std.heap.ArenaAllocator,
    items: []const []const usize,

    pub fn deinit(self: *Matches) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const Search = struct {
    scratch: Allocator,
    out: Allocator,
    mol_features: []const features_mod.Feature,
    p: *const Pharmacophore,
    lists: []const []const usize,
    options: MatchOptions,
    dm: []const f64,
    n_atoms: usize,
    current: []usize,
    found: std.ArrayList([]const usize) = .empty,
    done: bool = false,

    fn compatible(self: *const Search, level: usize, cand: usize) bool {
        const f = self.mol_features[cand];
        for (0..level) |prev| {
            const g = self.mol_features[self.current[prev]];
            // GetAtomMatch: no atom in two features.
            for (f.atoms) |x| {
                if (std.mem.indexOfScalar(AtomIdx, g.atoms, x) != null) return false;
            }
        }
        if (self.options.use_2d_limits) {
            for (0..level) |prev| {
                const g = self.mol_features[self.current[prev]];
                const lower: f64 = @floatFromInt(self.p.getLowerBound2D(prev, level) catch unreachable);
                const upper: f64 = @floatFromInt(self.p.getUpperBound2D(prev, level) catch unreachable);
                var dij: f64 = 10000;
                for (g.atoms) |x| {
                    for (f.atoms) |y| dij = @min(dij, self.dm[x * self.n_atoms + y]);
                }
                if (dij < lower or dij > upper) return false;
            }
        }
        if (self.options.check_3d) {
            const pf = f.position.?;
            for (0..level) |prev| {
                const pg = self.mol_features[self.current[prev]].position.?;
                const d = distance(pf, pg);
                const lower = self.p.getLowerBound(prev, level) catch unreachable;
                const upper = self.p.getUpperBound(prev, level) catch unreachable;
                if (d < lower or d > upper) return false;
            }
        }
        return true;
    }

    fn walk(self: *Search, level: usize) Allocator.Error!void {
        if (level == self.lists.len) {
            try self.found.append(self.out, try self.out.dupe(usize, self.current));
            if (self.options.limit != 0 and self.found.items.len >= self.options.limit) self.done = true;
            return;
        }
        for (self.lists[level]) |cand| {
            if (!self.compatible(level, cand)) continue;
            self.current[level] = cand;
            try self.walk(level + 1);
            if (self.done) return;
        }
    }
};

/// `GetAllPharmacophoreMatches` (with `MatchPharmacophore`'s `limit`): every
/// assignment of molecule features to the pharmacophore's features, in
/// RDKit's order, that passes the checks of `options`. `mol` is only used
/// for the 2D check. An empty result when `mol_features` lacks a family.
pub fn getAllPharmacophoreMatches(allocator: Allocator, mol: *const Mol, mol_features: []const features_mod.Feature, p: *const Pharmacophore, options: MatchOptions) Error!Matches {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const empty: Matches = .{ .arena = arena, .items = &.{} };
    if (options.check_3d) {
        for (mol_features) |f| if (f.position == null) return error.NoCoordinates;
    }
    var cands = (try matchPharmacophoreToMol(allocator, mol_features, p)) orelse return empty;
    defer cands.deinit();

    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const n_atoms: usize = mol.numAtoms();
    const dm = if (options.use_2d_limits) try distanceMatrix(scratch.allocator(), mol) else &[_]f64{};
    var search: Search = .{
        .scratch = scratch.allocator(),
        .out = arena.allocator(),
        .mol_features = mol_features,
        .p = p,
        .lists = cands.lists,
        .options = options,
        .dm = dm,
        .n_atoms = n_atoms,
        .current = try scratch.allocator().alloc(usize, p.len()),
    };
    try search.walk(0);
    return .{ .arena = arena, .items = search.found.items };
}

/// `MatchPharmacophore`: the first assignment that passes, if any.
pub fn matchPharmacophore(allocator: Allocator, mol: *const Mol, mol_features: []const features_mod.Feature, p: *const Pharmacophore, options: MatchOptions) Error!?[]usize {
    var o = options;
    o.limit = 1;
    var all = try getAllPharmacophoreMatches(allocator, mol, mol_features, p, o);
    defer all.deinit();
    if (all.items.len == 0) return null;
    return try allocator.dupe(usize, all.items[0]);
}

/// `CoarseScreenPharmacophore`: whether the bounds matrix `bounds` (n by n,
/// row-major; the upper bound of atoms a < b at `[a][b]`, the lower bound at
/// `[b][a]`) leaves room for the pharmacophore's bounds, for the assignment
/// `atom_match` of one atom per feature. Features with several atoms are
/// skipped, as in RDKit.
pub fn coarseScreen(atom_match: []const []const AtomIdx, bounds: []const f64, n: usize, p: *const Pharmacophore) Error!bool {
    for (atom_match, 0..) |mk, k| {
        if (mk.len != 1) continue;
        for (k + 1..atom_match.len) |l| {
            if (atom_match[l].len != 1) continue;
            const a = mk[0];
            const b = atom_match[l][0];
            const idx0 = @min(a, b);
            const idx1 = @max(a, b);
            if (bounds[idx1 * n + idx0] >= try p.getUpperBound(k, l) or bounds[idx0 * n + idx1] <= try p.getLowerBound(k, l)) return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Embedding (`EmbedLib.UpdatePharmacophoreBounds`, `EmbedPharmacophore`).

pub const EmbedError = Error || embed_mod.Error || error{
    /// `atom_match` does not have one non-empty list of distinct atoms of
    /// the molecule per feature.
    InvalidMatch,
    /// The molecule's bounds with the pharmacophore's contradict each other
    /// (RDKit: "could not smooth bounds matrix").
    CannotSmooth,
};

/// The bounds matrix of `mol` (`embed.boundsMatrix`, hydrogens as atoms
/// after the input's atoms) with the pharmacophore written in, smoothed:
/// `UpdatePharmacophoreBounds`. A feature of several atoms becomes an extra
/// point at their centre (`BoundsMatrix.addCentroid`, RDKit's
/// `ReplaceGroup` with `slop`); the bounds between the points of two
/// features are the pharmacophore's. Unlike RDKit, which overwrites the
/// molecule's bounds with the pharmacophore's, the two ranges are
/// intersected (a wider pharmacophore range must not loosen the bond
/// lengths of two atoms it happens to name), and a pair the pharmacophore
/// leaves open (lower bound 0, upper bound infinite) is left alone.
pub fn pharmacophoreBounds(allocator: Allocator, mol: *const Mol, atom_match: []const []const AtomIdx, p: *const Pharmacophore, slop: f64) EmbedError!embed_mod.BoundsMatrix {
    if (atom_match.len != p.len()) return error.InvalidMatch;
    const n_atoms = mol.numAtoms();
    for (atom_match) |atoms| {
        if (atoms.len == 0) return error.InvalidMatch;
        for (atoms, 0..) |a, x| {
            if (a >= n_atoms) return error.InvalidMatch;
            if (std.mem.indexOfScalar(AtomIdx, atoms[0..x], a) != null) return error.InvalidMatch;
        }
    }
    var bm = try embed_mod.boundsMatrix(allocator, mol, .{});
    errdefer bm.deinit();
    const points = try allocator.alloc(usize, atom_match.len);
    defer allocator.free(points);
    for (atom_match, points) |atoms, *pt| {
        pt.* = if (atoms.len > 1) try bm.addCentroid(atoms, slop) else atoms[0];
    }
    for (0..points.len) |i| {
        for (i + 1..points.len) |j| {
            const lo_p = p.getLowerBound(i, j) catch unreachable;
            const hi_p = p.getUpperBound(i, j) catch unreachable;
            if (!(lo_p > 0.0) and !std.math.isFinite(hi_p)) continue;
            const a = points[i];
            const b = points[j];
            if (a == b) return error.InvalidMatch;
            const lo = @max(lo_p, bm.lower(a, b));
            const hi = @min(hi_p, bm.upper(a, b));
            if (!(lo <= hi)) return error.CannotSmooth;
            bm.restrain(a, b, lo, hi);
        }
    }
    if (!bm.smooth(0.0)) return error.CannotSmooth;
    return bm;
}

pub const EmbedOptions = struct {
    /// Embedding attempts (RDKit's `count`). Attempt i calls the embedder
    /// with the seed `seed + 10 * i`, as RDKit does.
    count: u32 = 10,
    /// Stop after this many conformers (RDKit's `targetNumber`); 0 means
    /// `count`.
    target: u32 = 0,
    seed: u64 = 1,
    /// Optimize each conformer with UFF, the pharmacophore's distances held
    /// as restraints. RDKit's `EmbedPharmacophore` returns the
    /// distance-geometry coordinates.
    optimize: bool = true,
    /// `ReplaceGroup`'s slop for features of several atoms.
    slop: f64 = 0.01,
    /// Attempts of the embedder per conformer (`embed.Options.max_attempts`).
    max_attempts: u32 = 0,
};

pub const Embedding = struct {
    /// The molecule with its hydrogens as atoms (after the input's atoms)
    /// and 3D coordinates.
    mol: Mol,
    /// The attempt it came from (seed `seed + 10 * attempt`).
    attempt: u32,
    /// How far (Angstrom) the distance between two features (the centroids
    /// of their atoms) lies outside the pharmacophore's bounds, at most.
    max_violation: f64,
};

pub const Embeddings = struct {
    allocator: Allocator,
    items: []Embedding,
    /// Attempts that gave no conformer.
    failed: u32,

    pub fn deinit(self: *Embeddings) void {
        for (self.items) |*e| e.mol.deinit();
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

/// `EmbedPharmacophore`: conformers of `mol` whose features `atom_match`
/// (for each feature of `p`, its atoms in `mol`) keep the distances of the
/// pharmacophore. Each conformer has the stereo of the input (RDKit drops
/// the ones whose chiral volumes have the wrong sign; the embedder never
/// returns them). `error.CannotSmooth` when the bounds contradict each
/// other.
pub fn embedPharmacophore(allocator: Allocator, mol: *const Mol, atom_match: []const []const AtomIdx, p: *const Pharmacophore, options: EmbedOptions) EmbedError!Embeddings {
    var bm = try pharmacophoreBounds(allocator, mol, atom_match, p, options.slop);
    defer bm.deinit();
    var list: std.ArrayList(Embedding) = .empty;
    errdefer {
        for (list.items) |*e| e.mol.deinit();
        list.deinit(allocator);
    }
    const target = if (options.target == 0) options.count else options.target;
    var failed: u32 = 0;
    for (0..options.count) |i| {
        const attempt: u32 = @intCast(i);
        var conf = embed_mod.embed(allocator, mol, .{
            .seed = options.seed +% 10 *% @as(u64, attempt),
            .optimize = options.optimize,
            .max_attempts = options.max_attempts,
            .bounds = &bm,
        }) catch |err| switch (err) {
            error.EmbedFailed => {
                failed += 1;
                continue;
            },
            else => |e| return e,
        };
        errdefer conf.deinit();
        const violation = maxViolation(conf.coords.?, atom_match, p);
        try list.append(allocator, .{ .mol = conf, .attempt = attempt, .max_violation = violation });
        if (list.items.len >= target) break;
    }
    return .{ .allocator = allocator, .items = try list.toOwnedSlice(allocator), .failed = failed };
}

/// How far the distances between the centroids of the features'
/// atoms lie outside the pharmacophore's bounds, at most (0 when all are
/// inside).
pub fn maxViolation(coords: []const Coord, atom_match: []const []const AtomIdx, p: *const Pharmacophore) f64 {
    var worst: f64 = 0.0;
    for (0..atom_match.len) |i| {
        const ci = centroidOf(coords, atom_match[i]);
        for (i + 1..atom_match.len) |j| {
            const d = distance(ci, centroidOf(coords, atom_match[j]));
            const lo = p.getLowerBound(i, j) catch unreachable;
            const hi = p.getUpperBound(i, j) catch unreachable;
            worst = @max(worst, @max(lo - d, d - hi));
        }
    }
    return worst;
}

fn centroidOf(coords: []const Coord, atoms: []const AtomIdx) Coord {
    var c: Coord = .{ 0, 0, 0 };
    for (atoms) |a| {
        for (0..3) |x| c[x] += coords[a][x];
    }
    const k: f64 = @floatFromInt(atoms.len);
    return .{ c[0] / k, c[1] / k, c[2] / k };
}

/// Topological distances; 1e8 between atoms of different fragments, as
/// RDKit's `GetDistanceMatrix`.
fn distanceMatrix(arena: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n = mol.numAtoms();
    const d = try arena.alloc(f64, @as(usize, n) * n);
    @memset(d, 1e8);
    const queue = try arena.alloc(AtomIdx, n);
    const depth = try arena.alloc(u32, n);
    for (0..n) |s| {
        @memset(depth, std.math.maxInt(u32));
        depth[s] = 0;
        queue[0] = @intCast(s);
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const a = queue[head];
            d[s * n + a] = @floatFromInt(depth[a]);
            for (mol.bondsOf(a)) |bi| {
                const o = mol.neighbor(a, bi);
                if (depth[o] != std.math.maxInt(u32)) continue;
                depth[o] = depth[a] + 1;
                queue[tail] = o;
                tail += 1;
            }
        }
    }
    return d;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "bounds accessors" {
    const feats = [_]Feature{
        .{ .family = "HBondAcceptor", .pos = .{ 0, 0, 0 } },
        .{ .family = "HBondDonor", .pos = .{ 2.65, 0, 0 } },
        .{ .family = "Aromatic", .pos = .{ 5.12, 0.908, 0 } },
    };
    var p = try Pharmacophore.init(testing.allocator, &feats);
    defer p.deinit();
    try testing.expectApproxEqAbs(2.65, try p.getUpperBound(0, 1), 1e-12);
    try testing.expectApproxEqAbs(2.65, try p.getLowerBound(1, 0), 1e-12);
    try p.setLowerBound(1, 0, 1.1);
    try p.setUpperBound(1, 0, 1.9);
    try testing.expectEqual(@as(f64, 1.1), try p.getLowerBound(0, 1));
    try testing.expectEqual(@as(f64, 1.9), try p.getUpperBound(0, 1));
    try testing.expectEqual(@as(i64, 1000), try p.getUpperBound2D(2, 0));
    try testing.expectEqual(@as(i64, 0), try p.getLowerBound2D(0, 2));
    try testing.expectError(error.IndexOutOfBounds, p.getUpperBound(0, 3));
}

test "coarse screen as RDKit's doctest" {
    const feats = [_]Feature{
        .{ .family = "HBondAcceptor", .pos = .{ 0, 0, 0 } },
        .{ .family = "HBondDonor", .pos = .{ 2.65, 0, 0 } },
        .{ .family = "Aromatic", .pos = .{ 5.12, 0.908, 0 } },
    };
    var p = try Pharmacophore.init(testing.allocator, &feats);
    defer p.deinit();
    try p.setLowerBound(0, 1, 1.1);
    try p.setUpperBound(0, 1, 1.9);
    try p.setLowerBound(0, 2, 2.1);
    try p.setUpperBound(0, 2, 2.9);
    try p.setLowerBound(1, 2, 2.1);
    try p.setUpperBound(1, 2, 3.9);
    const bounds = [_]f64{ 0, 2, 3, 1, 0, 4, 2, 3, 0 };
    const m01 = [_][]const AtomIdx{ &.{0}, &.{1} };
    const m02 = [_][]const AtomIdx{ &.{0}, &.{2} };
    const m12 = [_][]const AtomIdx{ &.{1}, &.{2} };
    const m012 = [_][]const AtomIdx{ &.{0}, &.{1}, &.{2} };
    const m102 = [_][]const AtomIdx{ &.{1}, &.{0}, &.{2} };
    try testing.expect(try coarseScreen(&m01, &bounds, 3, &p));
    try testing.expect(!try coarseScreen(&m02, &bounds, 3, &p));
    try testing.expect(!try coarseScreen(&m12, &bounds, 3, &p));
    try testing.expect(try coarseScreen(&m012, &bounds, 3, &p));
    try testing.expect(!try coarseScreen(&m102, &bounds, 3, &p));
}

const parseSmiles = @import("root.zig").parseSmiles;

fn placed(allocator: Allocator, smiles: []const u8, coords: []const Coord) !Mol {
    var m = try parseSmiles(allocator, smiles, .{});
    errdefer m.deinit();
    try m.setCoords(coords, true);
    return m;
}

test "matching a placed molecule" {
    // FCCN laid out along x: F 0, C 1.4, C 2.9, N 4.3.
    var m = try placed(testing.allocator, "FCCN", &.{ .{ 0, 0, 0 }, .{ 1.4, 0, 0 }, .{ 2.9, 0, 0 }, .{ 4.3, 0, 0 } });
    defer m.deinit();
    var factory = try features_mod.Factory.initBase(testing.allocator);
    defer factory.deinit();
    var list = try factory.features(testing.allocator, &m, .{});
    defer list.deinit();

    const feats = [_]Feature{
        .{ .family = "Acceptor", .pos = .{ 0, 0, 0 } },
        .{ .family = "Donor", .pos = .{ 0, 0, 0 } },
    };
    var p = try Pharmacophore.initUnbounded(testing.allocator, &feats);
    defer p.deinit();
    var cands = (try matchPharmacophoreToMol(testing.allocator, list.items, &p)).?;
    defer cands.deinit();
    try testing.expectEqual(@as(usize, 1), cands.lists[0].len);
    try testing.expectEqual(@as(usize, 1), cands.lists[1].len);

    // The acceptor is F, the donor N.
    var all = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{});
    defer all.deinit();
    try testing.expectEqual(@as(usize, 1), all.items.len);
    try testing.expectEqual(@as(AtomIdx, 0), list.items[all.items[0][0]].atoms[0]);

    try p.setLowerBound(0, 1, 4.0);
    try p.setUpperBound(0, 1, 4.5);
    var in = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{});
    defer in.deinit();
    try testing.expectEqual(@as(usize, 1), in.items.len);
    try p.setUpperBound(0, 1, 4.2);
    var out = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{});
    defer out.deinit();
    try testing.expectEqual(@as(usize, 0), out.items.len);
    try testing.expect((try matchPharmacophore(testing.allocator, &m, list.items, &p, .{})) == null);

    // Topological distance F to N is 3.
    try p.setUpperBound(0, 1, 100);
    try p.setUpperBound2D(0, 1, 2);
    var far = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{ .use_2d_limits = true });
    defer far.deinit();
    try testing.expectEqual(@as(usize, 0), far.items.len);
    try p.setUpperBound2D(0, 1, 3);
    var near = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{ .use_2d_limits = true });
    defer near.deinit();
    try testing.expectEqual(@as(usize, 1), near.items.len);
}

test "no coordinates" {
    var m = try parseSmiles(testing.allocator, "FCCN", .{});
    defer m.deinit();
    var factory = try features_mod.Factory.initBase(testing.allocator);
    defer factory.deinit();
    var list = try factory.features(testing.allocator, &m, .{});
    defer list.deinit();
    const feats = [_]Feature{.{ .family = "Donor", .pos = .{ 0, 0, 0 } }};
    var p = try Pharmacophore.initUnbounded(testing.allocator, &feats);
    defer p.deinit();
    try testing.expectError(error.NoCoordinates, getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{}));
    var topo = try getAllPharmacophoreMatches(testing.allocator, &m, list.items, &p, .{ .check_3d = false });
    defer topo.deinit();
    try testing.expectEqual(@as(usize, 1), topo.items.len);
}

test "embedding onto a pharmacophore" {
    const allocator = testing.allocator;
    // RDKit's doctest: OCCN, acceptor O to donor N within 2.5-3.5.
    var m = try parseSmiles(allocator, "OCCN", .{});
    defer m.deinit();
    const feats = [_]Feature{
        .{ .family = "HBondAcceptor", .pos = .{ 0, 0, 0 } },
        .{ .family = "HBondDonor", .pos = .{ 2.65, 0, 0 } },
    };
    var p = try Pharmacophore.init(allocator, &feats);
    defer p.deinit();
    try p.setLowerBound(0, 1, 2.5);
    try p.setUpperBound(0, 1, 3.5);
    const match = [_][]const AtomIdx{ &.{0}, &.{3} };
    var res = try embedPharmacophore(allocator, &m, &match, &p, .{ .seed = 23 });
    defer res.deinit();
    try testing.expectEqual(@as(usize, 10), res.items.len);
    try testing.expectEqual(@as(u32, 0), res.failed);
    for (res.items) |e| try testing.expect(e.max_violation < 0.05);
    // A case that cannot succeed.
    try p.setLowerBound(0, 1, 2.0);
    try p.setUpperBound(0, 1, 2.1);
    try testing.expectError(error.CannotSmooth, embedPharmacophore(allocator, &m, &match, &p, .{}));
    const bad = [_][]const AtomIdx{ &.{0}, &.{9} };
    try testing.expectError(error.InvalidMatch, embedPharmacophore(allocator, &m, &bad, &p, .{}));
}

test "a ring centroid held near a chain end" {
    const allocator = testing.allocator;
    // The ring centre to the hydroxyl oxygen within 3.9-4.6: closer than
    // the stretched-out chain (5.1), so the chain has to turn gauche.
    var m = try parseSmiles(allocator, "c1ccccc1CCCCO", .{});
    defer m.deinit();
    const feats = [_]Feature{
        .{ .family = "Aromatic", .pos = .{ 0, 0, 0 } },
        .{ .family = "Acceptor", .pos = .{ 4.2, 0, 0 } },
    };
    var p = try Pharmacophore.init(allocator, &feats);
    defer p.deinit();
    try p.setLowerBound(0, 1, 3.9);
    try p.setUpperBound(0, 1, 4.6);
    const match = [_][]const AtomIdx{ &.{ 0, 1, 2, 3, 4, 5 }, &.{10} };
    for ([_]bool{ true, false }) |optimize| {
        var res = try embedPharmacophore(allocator, &m, &match, &p, .{ .count = 5, .optimize = optimize });
        defer res.deinit();
        try testing.expectEqual(@as(usize, 5), res.items.len);
        // Distance geometry leaves a few hundredths; the optimization
        // holds the range as a restraint.
        for (res.items) |e| try testing.expect(e.max_violation < @as(f64, if (optimize) 0.02 else 0.1));
    }
}
