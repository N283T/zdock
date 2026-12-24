//! 2D pharmacophore fingerprints (RDKit `rdkit.Chem.Pharm2D`: `SigFactory`,
//! `Generate.Gen2DFingerprint`, `Gobbi_Pharm2D`).
//!
//! A pharmacophore is two or three chemical features (`features.zig`)
//! with the topological distances between them, each distance put in one
//! of a list of bins. The bit for a pharmacophore is numbered as RDKit
//! numbers it: pharmacophores of two points first, then those of three;
//! within each, the families in increasing order (a combination with
//! repetition of the sorted family names) and, within a combination, the
//! bins of the distances (the "scaffold"). With `triangle_prune`, the
//! scaffolds whose bins cannot form a triangle are left out of the
//! numbering.
//!
//! The distance between two features is the shortest distance between
//! their atoms. A pharmacophore counts when every distance falls in a bin
//! and no two features share an atom (distance zero) or have the same
//! atoms. Each set of features counts once.
//!
//! `gobbi` builds the definition of Gobbi and Poppinger (Biotech. Bioeng.
//! 61, 47, 1998) as RDKit's `Gobbi_Pharm2D.factory`; `SigFactory.init`
//! takes any feature definitions, such as RDKit's `BaseFeatures.fdef`
//! (`features.base_fdef`).
//!
//! Deliberate difference: with features of more than one atom, the
//! shortest distances between three features need not satisfy the triangle
//! inequality, and the scaffold of their bins may have been pruned. RDKit
//! then raises an `IndexError` for the whole molecule; here that one
//! pharmacophore is left out. Only the shortest-path variant exists in
//! RDKit's generator, and only that is implemented. With
//! `include_bond_order` the distances are those of RDKit's
//! `GetDistanceMatrix(mol, useBO=True)` (a bond is `1 / bond order` long,
//! an aromatic one 2/3), cut to an integer like the 3D ones. The cut makes
//! the last bit count (three aromatic bonds sum to 2 or to just under it),
//! so the matrix is computed with RDKit's Floyd-Warshall, in its order.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const features_mod = @import("features.zig");
const fingerprint = @import("fingerprint.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// Distances `min` (included) to `max` (excluded), in bonds.
pub const Bin = struct { min: u32, max: u32 };

/// The feature definitions of `Gobbi_Pharm2D.py`.
pub const gobbi_fdef =
    \\DefineFeature Hydrophobic [$([C;H2,H1](!=*)[C;H2,H1][C;H2,H1][$([C;H1,H2,H3]);!$(C=*)]),$(C([C;H2,H3])([C;H2,H3])[C;H2,H3])]
    \\  Family LH
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature Donor [$([N;!H0;v3]),$([N;!H0;+1;v4]),$([O,S;H1;+0]),$([n;H1;+0])]
    \\  Family HD
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature Acceptor [$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N&v3;H1,H2]-[!$(*=[O,N,P,S])]),$([N;v3;H0]),$([n,o,s;+0]),F]
    \\  Family HA
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature AromaticAttachment [$([a;D3](@*)(@*)*)]
    \\  Family AR
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature AliphaticAttachment [$([A;D3](@*)(@*)*)]
    \\  Family RR
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature UnusualAtom [!#1;!#6;!#7;!#8;!#9;!#16;!#17;!#35;!#53]
    \\  Family X
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature BasicGroup [$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))]),$([N,n;X2;+0])]
    \\  Family BG
    \\  Weights 1.0
    \\EndFeature
    \\DefineFeature AcidicGroup [$([C,S](=[O,S,P])-[O;H1])]
    \\  Family AG
    \\  Weights 1.0
    \\EndFeature
    \\
;

/// `Gobbi_Pharm2D.defaultBins`.
pub const gobbi_bins = [_]Bin{
    .{ .min = 2, .max = 3 }, .{ .min = 3, .max = 4 }, .{ .min = 4, .max = 5 },   .{ .min = 5, .max = 6 },
    .{ .min = 6, .max = 7 }, .{ .min = 7, .max = 8 }, .{ .min = 8, .max = 100 },
};

/// The bins of the example in the RDKit Book, used with
/// `features.base_fdef`.
pub const base_bins = [_]Bin{ .{ .min = 0, .max = 2 }, .{ .min = 2, .max = 5 }, .{ .min = 5, .max = 8 } };

pub const Options = struct {
    /// Pharmacophores of `min_points` to `max_points` features; RDKit
    /// supports 2 and 3 only.
    min_points: u32 = 2,
    max_points: u32 = 3,
    /// Sorted, contiguous distance bins.
    bins: []const Bin,
    /// Families left out (RDKit `skipFeats`).
    skip_families: []const []const u8 = &.{},
    /// Leave scaffolds whose bins cannot form a triangle out of the
    /// numbering (RDKit `trianglePruneBins`).
    triangle_prune: bool = true,
    /// Distances in sums of `1 / bond order` instead of bonds (RDKit
    /// `includeBondOrder`).
    include_bond_order: bool = false,
};

/// The signature factory: feature definitions, bins and the numbering of
/// the bits. Immutable once built.
pub const SigFactory = struct {
    arena: std.heap.ArenaAllocator,
    features: features_mod.Factory,
    /// The families in use, sorted.
    families: []const []const u8,
    bins: []const Bin,
    min_points: u32,
    max_points: u32,
    /// Scaffolds of three distances, in RDKit's order.
    triangles: []const [3]u8,
    /// First bit of the pharmacophores of 2 and 3 points.
    starts: [4]u64,
    /// Number of bits.
    size: u64,
    /// `Options.include_bond_order`; it does not change the numbering, so
    /// it may be set after `init` (as on `gobbi` and `base`).
    include_bond_order: bool,

    /// Takes ownership of `features`, also when it fails.
    pub fn init(allocator: Allocator, features: features_mod.Factory, options: Options) Allocator.Error!SigFactory {
        std.debug.assert(2 <= options.min_points and options.min_points <= options.max_points and options.max_points <= 3);
        std.debug.assert(options.bins.len > 0 and options.bins.len < 256);
        var self: SigFactory = undefined;
        self.features = features;
        errdefer self.features.deinit();
        self.arena = std.heap.ArenaAllocator.init(allocator);
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();

        var families: std.ArrayList([]const u8) = .empty;
        for (features.definitions) |def| {
            const seen = for (families.items) |f| {
                if (std.mem.eql(u8, f, def.family)) break true;
            } else false;
            const skipped = for (options.skip_families) |f| {
                if (std.mem.eql(u8, f, def.family)) break true;
            } else false;
            if (!seen and !skipped) try families.append(arena, def.family);
        }
        std.mem.sort([]const u8, families.items, {}, lessThanString);
        self.families = families.items;
        self.bins = try arena.dupe(Bin, options.bins);
        self.min_points = options.min_points;
        self.include_bond_order = options.include_bond_order;
        self.max_points = options.max_points;

        const n_bins = options.bins.len;
        var triangles: std.ArrayList([3]u8) = .empty;
        for (0..n_bins) |a| for (0..n_bins) |b| for (0..n_bins) |c| {
            const t: [3]u8 = .{ @intCast(a), @intCast(b), @intCast(c) };
            if (!options.triangle_prune or self.binsFormTriangle(t)) try triangles.append(arena, t);
        };
        self.triangles = triangles.items;

        const n_families: u64 = self.families.len;
        var accum: u64 = 0;
        self.starts = @splat(0);
        for (self.min_points..self.max_points + 1) |points| {
            self.starts[points] = accum;
            accum += numCombinations(n_families, points) * self.scaffoldCount(@intCast(points));
        }
        self.size = accum;
        return self;
    }

    pub fn deinit(self: *SigFactory) void {
        self.features.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    fn lessThanString(_: void, a: []const u8, b: []const u8) bool {
        return std.mem.order(u8, a, b) == .lt;
    }

    /// `Utils.BinsTriangleInequality`: the binned distances can be the
    /// sides of a triangle (upper bounds of two at least the lower bound of
    /// the third).
    fn binsFormTriangle(self: *const SigFactory, t: [3]u8) bool {
        const d1 = self.bins[t[0]];
        const d2 = self.bins[t[1]];
        const d3 = self.bins[t[2]];
        return d1.max + d2.max >= d3.min and d2.max + d3.max >= d1.min and d3.max + d1.max >= d2.min;
    }

    fn scaffoldCount(self: *const SigFactory, points: u32) u64 {
        return if (points == 2) self.bins.len else self.triangles.len;
    }

    fn binOf(self: *const SigFactory, distance: u32) ?u8 {
        for (self.bins, 0..) |bin, i| {
            if (distance >= bin.min and distance < bin.max) return @intCast(i);
        }
        return null;
    }

    /// RDKit's `GetBitIdx` for sorted family indices and distances in the
    /// order (0,1), (0,2), (1,2); null when the scaffold is not numbered.
    pub fn bitIndex(self: *const SigFactory, families: []const u32, distances: []const u32) ?u64 {
        const points: u32 = @intCast(families.len);
        std.debug.assert(points >= self.min_points and points <= self.max_points);
        var dists: [3]u32 = undefined;
        @memcpy(dists[0..distances.len], distances);
        if (points == 3) orderTriangle(families, &dists);
        const offset = countUpTo(self.families.len, families) * self.scaffoldCount(points);
        var scaffold: u64 = undefined;
        if (points == 2) {
            scaffold = self.binOf(dists[0]) orelse return null;
        } else {
            var key: [3]u8 = undefined;
            for (&key, dists) |*k, d| k.* = self.binOf(d) orelse return null;
            scaffold = for (self.triangles, 0..) |t, i| {
                if (std.mem.eql(u8, &t, &key)) break i;
            } else return null;
        }
        return self.starts[points] + offset + scaffold;
    }

    /// The fingerprint of a sanitized molecule as bit ids with the number
    /// of pharmacophores that set each (RDKit `Gen2DFingerprint` with
    /// `useCounts`; without it the bits are the ids).
    pub fn counts(self: *const SigFactory, allocator: Allocator, mol: *Mol) Allocator.Error!fingerprint.CountFingerprint64 {
        return self.countsWith(allocator, mol, false) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.NoCoordinates => unreachable,
        };
    }

    /// The same with the distances between the atoms taken from the
    /// coordinates of the molecule (RDKit `Gen2DFingerprint` with
    /// `dMat=Chem.Get3DDistanceMatrix(mol)`): the shortest distance between
    /// the atoms of two features, in angstroms, cut to an integer before it
    /// is put in a bin. Bins are then bins of angstroms.
    pub fn counts3d(self: *const SigFactory, allocator: Allocator, mol: *Mol) error{ OutOfMemory, NoCoordinates }!fingerprint.CountFingerprint64 {
        return self.countsWith(allocator, mol, true);
    }

    fn countsWith(self: *const SigFactory, allocator: Allocator, mol: *Mol, use_coords: bool) error{ OutOfMemory, NoCoordinates }!fingerprint.CountFingerprint64 {
        const coords: ?[]const mol_mod.Coord = if (use_coords) (mol.coords orelse return error.NoCoordinates) else null;
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        // The features of each family, as atom lists.
        var found = try self.features.features(arena, mol, .{});
        defer found.deinit();
        const per_family = try arena.alloc(std.ArrayList([]const AtomIdx), self.families.len);
        @memset(per_family, .empty);
        for (found.items) |f| {
            for (self.families, 0..) |name, i| {
                if (std.mem.eql(u8, name, f.family)) try per_family[i].append(arena, f.atoms);
            }
        }

        var distances: Distances = try .init(arena, mol, coords);
        if (!use_coords and self.include_bond_order) {
            distances.bond_order = try bondOrderDistances(arena, mol);
        }
        var codes: std.ArrayList(u64) = .empty;
        defer codes.deinit(allocator);
        var generator: Generator = .{
            .sig = self,
            .per_family = per_family,
            .distances = &distances,
            .codes = &codes,
            .allocator = allocator,
        };
        for (self.min_points..self.max_points + 1) |points| {
            var combo: [3]u32 = undefined;
            try generator.familyCombinations(combo[0..points], 0, 0);
        }
        return fingerprint.CountFingerprint64.fromCodes(allocator, codes.items);
    }
};

/// RDKit's `getDistanceMat(mol, useBO=true)`: bond lengths `1 / bond
/// order` (2/3 for aromatic bonds), then `FloydWarshall` with its loop
/// order and comparison, so that every sum is RDKit's to the bit.
/// Unconnected atoms are 1e8 apart.
fn bondOrderDistances(arena: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n: usize = mol.numAtoms();
    const d = try arena.alloc(f64, n * n);
    @memset(d, 1e8);
    for (0..n) |i| d[i * n + i] = 0;
    for (mol.bonds.items) |b| {
        const len: f64 = if (b.is_aromatic or b.order == .aromatic) 2.0 / 3.0 else switch (b.order) {
            .single, .dative => 1.0,
            .double => 1.0 / 2.0,
            .triple => 1.0 / 3.0,
            .quadruple => 1.0 / 4.0,
            .zero => std.math.inf(f64),
            .aromatic => unreachable,
        };
        d[@as(usize, b.begin) * n + b.end] = len;
        d[@as(usize, b.end) * n + b.begin] = len;
    }
    // In place: row and column k do not change while k is the pivot, so
    // this gives the values of RDKit's two alternating buffers.
    for (0..n) |k| {
        for (0..n) |i| {
            const dik = d[i * n + k];
            for (0..n) |j| {
                const v2 = dik + d[k * n + j];
                if (!(d[i * n + j] <= v2)) d[i * n + j] = v2;
            }
        }
    }
    return d;
}

/// Topological distances from the atoms asked for, computed on demand.
const Distances = struct {
    arena: Allocator,
    mol: *const Mol,
    rows: []?[]u32,
    queue: []AtomIdx,
    /// Set for distances in space instead of bonds.
    coords: ?[]const mol_mod.Coord,
    /// Set for distances weighted by bond order (the whole matrix).
    bond_order: ?[]const f64 = null,

    const unreached = std.math.maxInt(u32);

    fn init(arena: Allocator, mol: *const Mol, coords: ?[]const mol_mod.Coord) Allocator.Error!Distances {
        const rows = try arena.alloc(?[]u32, mol.numAtoms());
        @memset(rows, null);
        return .{ .arena = arena, .mol = mol, .rows = rows, .queue = try arena.alloc(AtomIdx, mol.numAtoms()), .coords = coords };
    }

    /// The distance between two atoms: bonds on the shortest path, or
    /// angstroms. Unreachable atoms are infinitely far.
    fn get(self: *Distances, a: AtomIdx, b: AtomIdx) Allocator.Error!f64 {
        if (self.coords) |c| {
            const dx = c[a][0] - c[b][0];
            const dy = c[a][1] - c[b][1];
            const dz = c[a][2] - c[b][2];
            return @sqrt(dx * dx + dy * dy + dz * dz);
        }
        if (self.bond_order) |m| return m[@as(usize, a) * self.mol.numAtoms() + b];
        const nh = try self.hops(a, b);
        return if (nh == unreached) std.math.inf(f64) else @floatFromInt(nh);
    }

    fn hops(self: *Distances, a: AtomIdx, b: AtomIdx) Allocator.Error!u32 {
        if (self.rows[a]) |row| return row[b];
        const row = try self.arena.alloc(u32, self.mol.numAtoms());
        @memset(row, unreached);
        row[a] = 0;
        self.queue[0] = a;
        var head: usize = 0;
        var tail: usize = 1;
        while (head < tail) : (head += 1) {
            const v = self.queue[head];
            for (self.mol.bondsOf(v)) |bi| {
                const w = self.mol.neighbor(v, bi);
                if (row[w] != unreached) continue;
                row[w] = row[v] + 1;
                self.queue[tail] = w;
                tail += 1;
            }
        }
        self.rows[a] = row;
        return row[b];
    }
};

const Generator = struct {
    sig: *const SigFactory,
    per_family: []std.ArrayList([]const AtomIdx),
    distances: *Distances,
    codes: *std.ArrayList(u64),
    allocator: Allocator,

    /// Every non-decreasing sequence of family indices (`GetIndexCombinations`).
    fn familyCombinations(self: *Generator, combo: []u32, slot: usize, first: u32) Allocator.Error!void {
        if (slot == combo.len) {
            var chosen: [3]u32 = undefined;
            return self.featureCombinations(combo, chosen[0..combo.len], 0);
        }
        var f = first;
        while (f < self.sig.families.len) : (f += 1) {
            combo[slot] = f;
            try self.familyCombinations(combo, slot + 1, f);
        }
    }

    /// Every set of features for the families of `combo`: for a family
    /// that appears more than once, distinct features in increasing order.
    fn featureCombinations(self: *Generator, combo: []const u32, chosen: []u32, slot: usize) Allocator.Error!void {
        if (slot == combo.len) return self.pharmacophore(combo, chosen);
        const list = self.per_family[combo[slot]].items;
        const repeated = slot > 0 and combo[slot] == combo[slot - 1];
        var i: u32 = if (repeated) chosen[slot - 1] + 1 else 0;
        while (i < list.len) : (i += 1) {
            chosen[slot] = i;
            try self.featureCombinations(combo, chosen, slot + 1);
        }
    }

    /// `_ShortestPathsMatch`.
    fn pharmacophore(self: *Generator, combo: []const u32, chosen: []const u32) Allocator.Error!void {
        var atoms: [3][]const AtomIdx = undefined;
        for (combo, chosen, 0..) |f, i, k| atoms[k] = self.per_family[f].items[i];
        // Two features with the same atoms do not make a pharmacophore.
        for (0..combo.len) |a| for (a + 1..combo.len) |b| {
            if (std.mem.eql(AtomIdx, atoms[a], atoms[b])) return;
        };
        const pairs = [_][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } };
        const n_pairs: usize = if (combo.len == 2) 1 else 3;
        const bins = self.sig.bins;
        const min_d: f64 = @floatFromInt(bins[0].min);
        const max_d: f64 = @floatFromInt(bins[bins.len - 1].max);
        var dists: [3]u32 = undefined;
        for (pairs[0..n_pairs], 0..) |p, k| {
            var shortest = max_d;
            for (atoms[p[0]]) |x| for (atoms[p[1]]) |y| {
                shortest = @min(shortest, try self.distances.get(x, y));
                if (shortest == 0 or shortest < min_d) return;
            };
            // RDKit cuts the distance to an integer: 2.9 is in the bin of 2.
            const d: u32 = @intFromFloat(shortest);
            if (d == 0 or d < bins[0].min or shortest >= max_d) return;
            dists[k] = d;
        }
        const bit = self.sig.bitIndex(combo, dists[0..n_pairs]) orelse return;
        try self.codes.append(self.allocator, bit);
    }
};

/// Number of ways to put `n` items in `slots` slots with repetition,
/// order not counting (`Utils.NumCombinations`).
fn numCombinations(n: u64, slots: u64) u64 {
    if (n == 0) return 0;
    return binomial(n + slots - 1, slots);
}

fn binomial(n: u64, k: u64) u64 {
    if (k > n) return 0;
    var r: u64 = 1;
    for (0..k) |i| r = r * (n - i) / (i + 1);
    return r;
}

/// Position of the non-decreasing sequence `values` among all such
/// sequences of its length over `n` items (`Utils.CountUpTo`).
fn countUpTo(n: u64, values: []const u32) u64 {
    var accum: u64 = 0;
    var start: u64 = 0;
    for (values, 0..) |v, idx| {
        if (idx == values.len - 1) {
            accum += v - start;
        } else {
            var i = start;
            while (i < v) : (i += 1) accum += numCombinations(n - i, values.len - idx - 1);
        }
        start = v;
    }
    return accum;
}

/// `Utils.OrderTriangle`: the canonical order of the distances of three
/// features (0-1, 0-2, 1-2) when some of the features are the same. The
/// family indices are sorted and stay as they are.
fn orderTriangle(families: []const u32, dists: *[3]u32) void {
    const f = families;
    if (f[0] != f[1] and f[1] != f[2] and f[0] != f[2]) return;
    const d = dists.*;
    const sums = [3]u32{ d[0] + d[1], d[0] + d[2], d[1] + d[2] };
    const max = @max(sums[0], @max(sums[1], sums[2]));
    var reorder: [3]u8 = undefined;
    if (f[0] == f[1] and f[1] == f[2]) {
        if (sums[0] == max) {
            reorder = if (d[0] > d[1]) .{ 0, 1, 2 } else .{ 1, 0, 2 };
        } else if (sums[1] == max) {
            reorder = if (d[0] > d[2]) .{ 0, 2, 1 } else .{ 2, 0, 1 };
        } else {
            reorder = if (d[1] > d[2]) .{ 1, 2, 0 } else .{ 2, 1, 0 };
        }
    } else if (f[0] == f[1]) {
        reorder = if (d[1] > d[2]) .{ 0, 1, 2 } else .{ 0, 2, 1 };
    } else if (f[0] == f[2]) {
        reorder = if (d[0] > d[2]) .{ 0, 1, 2 } else .{ 2, 1, 0 };
    } else {
        reorder = if (d[0] > d[1]) .{ 0, 1, 2 } else .{ 1, 0, 2 };
    }
    for (dists, reorder) |*x, r| x.* = d[r];
}

/// The signature factory of `Gobbi_Pharm2D.factory`.
pub fn gobbi(allocator: Allocator) Allocator.Error!SigFactory {
    const features = features_mod.Factory.init(allocator, gobbi_fdef, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidDefinition => unreachable,
    };
    return SigFactory.init(allocator, features, .{ .bins = &gobbi_bins });
}

/// A signature factory over `features.base_fdef` with `base_bins`, as in
/// the RDKit Book, but without triangle pruning: its aromatic and lumped
/// hydrophobe features span several atoms, and with pruning RDKit raises
/// on molecules as ordinary as dopamine (see the module documentation).
pub fn base(allocator: Allocator) Allocator.Error!SigFactory {
    return SigFactory.init(allocator, try features_mod.Factory.initBase(allocator), .{
        .bins = &base_bins,
        .triangle_prune = false,
    });
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectCounts(sig: *const SigFactory, smiles: []const u8, expected: []const [2]u64) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var fp = try sig.counts(testing.allocator, &m);
    defer fp.deinit();
    try testing.expectEqual(expected.len, fp.items.len);
    for (expected, fp.items) |want, got| {
        try testing.expectEqual(want[0], got.code);
        try testing.expectEqual(want[1], got.count);
    }
}

test "numbering follows RDKit" {
    var sig = try gobbi(testing.allocator);
    defer sig.deinit();
    try testing.expectEqual(@as(u64, 39972), sig.size);
    const names = [_][]const u8{ "AG", "AR", "BG", "HA", "HD", "LH", "RR", "X" };
    try testing.expectEqual(names.len, sig.families.len);
    for (names, sig.families) |a, b| try testing.expectEqualStrings(a, b);
    // SigFactory.GetBitIdx of RDKit 2026.09.2.
    try testing.expectEqual(@as(?u64, 70), sig.bitIndex(&.{ 1, 3 }, &.{2}));
    try testing.expectEqual(@as(?u64, 16815), sig.bitIndex(&.{ 1, 3, 4 }, &.{ 2, 4, 4 }));
    try testing.expectEqual(@as(?u64, 30042), sig.bitIndex(&.{ 3, 4, 4 }, &.{ 2, 2, 2 }));
    try testing.expectEqual(@as(?u64, 0), sig.bitIndex(&.{ 0, 0 }, &.{2}));

    var b = try base(testing.allocator);
    defer b.deinit();
    try testing.expectEqual(@as(u64, 108 + 120 * 27), b.size);
    var pruned = try SigFactory.init(testing.allocator, try features_mod.Factory.initBase(testing.allocator), .{ .bins = &base_bins });
    defer pruned.deinit();
    try testing.expectEqual(@as(u64, 2988), pruned.size);
    // A scaffold pruned away has no bit.
    try testing.expectEqual(@as(?u64, null), pruned.bitIndex(&.{ 0, 1, 3 }, &.{ 1, 5, 1 }));
}

// Generate.Gen2DFingerprint of RDKit 2026.09.2, with useCounts.
test "fingerprints agree with RDKit" {
    var sig = try gobbi(testing.allocator);
    defer sig.deinit();
    try expectCounts(&sig, "OCC(=O)c1ccccc1N", &.{ .{ 63, 1 }, .{ 70, 2 }, .{ 71, 2 }, .{ 72, 1 }, .{ 77, 1 }, .{ 78, 1 }, .{ 79, 1 }, .{ 114, 1 }, .{ 115, 1 }, .{ 122, 1 }, .{ 148, 1 }, .{ 149, 1 }, .{ 150, 1 }, .{ 155, 1 }, .{ 156, 1 }, .{ 157, 2 }, .{ 185, 1 }, .{ 14818, 1 }, .{ 14824, 1 }, .{ 15155, 1 }, .{ 16473, 1 }, .{ 16515, 1 }, .{ 16517, 1 }, .{ 16569, 1 }, .{ 16804, 1 }, .{ 16808, 1 }, .{ 16810, 1 }, .{ 16848, 1 }, .{ 16859, 1 }, .{ 18172, 1 }, .{ 23576, 1 }, .{ 23865, 1 }, .{ 28541, 1 }, .{ 28783, 1 }, .{ 28830, 1 }, .{ 30142, 1 } });
    try expectCounts(&sig, "NCCc1ccc(O)c(O)c1", &.{ .{ 56, 1 }, .{ 57, 1 }, .{ 64, 1 }, .{ 66, 1 }, .{ 67, 1 }, .{ 70, 2 }, .{ 71, 2 }, .{ 72, 1 }, .{ 73, 1 }, .{ 74, 1 }, .{ 77, 2 }, .{ 78, 2 }, .{ 79, 1 }, .{ 80, 1 }, .{ 81, 1 }, .{ 116, 1 }, .{ 117, 1 }, .{ 123, 1 }, .{ 124, 1 }, .{ 148, 1 }, .{ 151, 1 }, .{ 152, 1 }, .{ 155, 2 }, .{ 158, 2 }, .{ 159, 2 }, .{ 183, 1 }, .{ 186, 1 }, .{ 187, 1 }, .{ 12518, 1 }, .{ 12570, 1 }, .{ 12841, 1 }, .{ 12849, 1 }, .{ 12879, 1 }, .{ 12901, 1 }, .{ 13172, 1 }, .{ 13180, 1 }, .{ 13210, 1 }, .{ 13232, 1 }, .{ 14869, 1 }, .{ 14877, 1 }, .{ 14960, 1 }, .{ 15008, 1 }, .{ 15200, 1 }, .{ 15208, 1 }, .{ 15291, 1 }, .{ 15339, 1 }, .{ 16524, 1 }, .{ 16569, 1 }, .{ 16573, 1 }, .{ 16615, 1 }, .{ 16663, 1 }, .{ 16825, 1 }, .{ 16831, 1 }, .{ 16855, 2 }, .{ 16859, 1 }, .{ 16863, 1 }, .{ 16900, 1 }, .{ 16904, 1 }, .{ 16946, 1 }, .{ 16994, 1 }, .{ 18179, 1 }, .{ 18224, 1 }, .{ 18228, 1 }, .{ 18270, 1 }, .{ 18318, 1 }, .{ 23687, 1 }, .{ 23977, 1 }, .{ 24018, 1 }, .{ 25342, 1 }, .{ 28652, 1 }, .{ 28799, 1 }, .{ 28942, 1 }, .{ 28983, 1 }, .{ 30242, 1 }, .{ 30289, 1 }, .{ 30307, 1 }, .{ 33617, 1 } });
    try expectCounts(&sig, "CCO", &.{});
    try expectCounts(&sig, "", &.{});

    // BaseFeatures.fdef, bins (0,2), (2,5), (5,8), trianglePruneBins=False.
    var b = try base(testing.allocator);
    defer b.deinit();
    try expectCounts(&b, "OCC(=O)c1ccccc1N", &.{ .{ 1, 1 }, .{ 4, 2 }, .{ 7, 2 }, .{ 8, 1 }, .{ 10, 2 }, .{ 13, 2 }, .{ 27, 1 }, .{ 28, 1 }, .{ 47, 1 }, .{ 49, 2 }, .{ 51, 1 }, .{ 52, 1 }, .{ 148, 1 }, .{ 178, 1 }, .{ 202, 1 }, .{ 229, 1 }, .{ 363, 1 }, .{ 364, 1 }, .{ 366, 1 }, .{ 527, 1 }, .{ 553, 2 }, .{ 562, 1 }, .{ 579, 1 }, .{ 580, 1 }, .{ 588, 1 }, .{ 1280, 1 }, .{ 1885, 1 }, .{ 1911, 1 } });
}

// Gen2DFingerprint of RDKit 2026.09.2 with the Gobbi definitions and
// includeBondOrder=True, useCounts. The first has three aromatic bonds
// between features (2/3 each), whose sum must come out as RDKit's.
test "bond-order distances agree with RDKit" {
    var sig = try gobbi(testing.allocator);
    defer sig.deinit();
    sig.include_bond_order = true;
    try expectCounts(&sig, "OC(=O)C=CC=Cc1ccc(N)cc1", &.{ .{ 9, 1 }, .{ 11, 1 }, .{ 19, 1 }, .{ 26, 1 }, .{ 33, 1 }, .{ 56, 1 }, .{ 63, 1 }, .{ 70, 1 }, .{ 72, 1 }, .{ 74, 1 }, .{ 77, 1 }, .{ 80, 1 }, .{ 82, 1 }, .{ 117, 1 }, .{ 125, 1 }, .{ 152, 1 }, .{ 159, 1 }, .{ 160, 1 }, .{ 188, 1 }, .{ 3102, 1 }, .{ 3356, 1 }, .{ 3687, 1 }, .{ 4018, 1 }, .{ 12857, 1 }, .{ 13195, 1 }, .{ 14832, 1 }, .{ 15171, 1 }, .{ 16566, 1 }, .{ 16826, 1 }, .{ 16897, 1 }, .{ 18271, 1 } });
    try expectCounts(&sig, "NC#CCC(=O)O", &.{ .{ 15, 1 }, .{ 22, 1 }, .{ 29, 1 }, .{ 113, 1 }, .{ 121, 1 }, .{ 148, 1 }, .{ 155, 1 }, .{ 156, 1 }, .{ 184, 1 } });
}

// Gen2DFingerprint(mol, factory, dMat=Chem.Get3DDistanceMatrix(mol)) of
// RDKit 2026.09.2 on the first conformer of `testdata/conformers_3d.sdf`
// (hydrogens kept), useCounts.
test "3D fingerprints agree with RDKit" {
    var input = std.Io.Reader.fixed(@embedFile("testdata/conformers_3d.sdf"));
    var reader = @import("sdf.zig").Reader.init(testing.allocator, &input, .{ .remove_hs = false });
    defer reader.deinit();
    var record = (try reader.next()).?;
    defer record.deinit();
    var sig = try gobbi(testing.allocator);
    defer sig.deinit();
    var fp = try sig.counts3d(testing.allocator, &record.mol);
    defer fp.deinit();
    const expected = [_][2]u64{ .{ 14, 1 }, .{ 21, 1 }, .{ 28, 1 }, .{ 112, 1 }, .{ 113, 1 }, .{ 119, 1 }, .{ 147, 2 }, .{ 148, 1 }, .{ 154, 3 }, .{ 155, 1 }, .{ 182, 1 }, .{ 23465, 1 }, .{ 23796, 1 }, .{ 28430, 1 }, .{ 28723, 1 }, .{ 28761, 1 }, .{ 30085, 1 } };
    try testing.expectEqual(expected.len, fp.items.len);
    for (expected, fp.items) |want, got| {
        try testing.expectEqual(want[0], got.code);
        try testing.expectEqual(want[1], got.count);
    }
}

test "3D fingerprints need coordinates" {
    var sig = try gobbi(testing.allocator);
    defer sig.deinit();
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.NoCoordinates, sig.counts3d(testing.allocator, &m));
}

test "orderTriangle follows RDKit" {
    const cases = [_]struct { f: [3]u32, d: [3]u32, want: [3]u32 }{
        .{ .f = .{ 0, 2, 4 }, .d = .{ 1, 2, 3 }, .want = .{ 1, 2, 3 } },
        .{ .f = .{ 0, 0, 0 }, .d = .{ 1, 2, 3 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 0 }, .d = .{ 2, 1, 3 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 0 }, .d = .{ 1, 3, 2 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 0 }, .d = .{ 3, 1, 2 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 0 }, .d = .{ 3, 2, 1 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 1 }, .d = .{ 3, 2, 1 }, .want = .{ 3, 2, 1 } },
        .{ .f = .{ 0, 0, 1 }, .d = .{ 1, 3, 2 }, .want = .{ 1, 3, 2 } },
        .{ .f = .{ 0, 0, 1 }, .d = .{ 1, 2, 3 }, .want = .{ 1, 3, 2 } },
    };
    for (cases) |c| {
        var d = c.d;
        orderTriangle(&c.f, &d);
        try testing.expectEqualSlices(u32, &c.want, &d);
    }
}
