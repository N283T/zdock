//! Ultrafast shape recognition, USR (Ballester and Richards, Proc. R. Soc.
//! A 2007, 463, 1307) and its pharmacophore extension USRCAT (Schreyer and
//! Blundell, J. Cheminformatics 2012, 4, 27), after RDKit's
//! `Code/GraphMol/Descriptors/USRDescriptor.cpp` (`rdMolDescriptors.GetUSR`,
//! `GetUSRCAT`, `GetUSRScore`).
//!
//! USR describes a conformer by the distributions of the distances of all
//! atoms from four points: the centroid (ctd), the atom closest to it
//! (cst), the atom farthest from it (fct) and the atom farthest from fct
//! (ftf). Each distribution is summarized by its mean, standard deviation
//! and the cube root of its skewness, 12 numbers in all. USRCAT repeats the
//! same four points, taken from all atoms, for the atoms of each of four
//! feature classes (hydrophobic, aromatic, acceptor, donor): 60 numbers.
//!
//! Every atom of the molecule takes part, hydrogens included when they are
//! atoms; implicit hydrogens have no position. A molecule needs at least
//! three atoms and coordinates.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;
const Query = query_mod.Query;

pub const Error = error{ NoCoordinates, TooFewAtoms, BadWeights, BadAtomIndex } || Allocator.Error;

/// Number of values per point set in a descriptor: three moments of each of
/// the four distance distributions.
pub const block_len = 12;

/// RDKit's default atom-type SMARTS for USRCAT (`smartsPatterns`, after
/// the `usrcat` package of Schreyer and Blundell): hydrophobic, aromatic,
/// H-bond acceptor, H-bond donor.
pub const feature_smarts = [4][]const u8{
    "[#6+0!$(*~[#7,#8,F]),SH0+0v2,s+0,S^3,Cl+0,Br+0,I+0]",
    "[a]",
    "[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N&v3;H1,H2]-[!$(*=[O,N,P,S])]),$([N;v3;H0]),$([n,o,s;+0]),F]",
    "[N!H0v3,N!H0+v4,OH+0,SH+0,nH+0]",
};

/// The four reference points and the distances of the atoms from each.
pub const Distributions = struct {
    /// Centroid, closest atom to it, farthest atom from it, farthest atom
    /// from the latter.
    points: [4]Coord,
    /// `dist[k][i]` is the distance of coordinate i from `points[k]`.
    dist: [4][]f64,

    pub fn deinit(self: *Distributions, allocator: Allocator) void {
        for (self.dist) |d| allocator.free(d);
        self.* = undefined;
    }
};

fn distancesFrom(allocator: Allocator, coords: []const Coord, point: Coord) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, coords.len);
    for (coords, out) |c, *d| {
        const dx = c[0] - point[0];
        const dy = c[1] - point[1];
        const dz = c[2] - point[2];
        d.* = @sqrt(dx * dx + dy * dy + dz * dz);
    }
    return out;
}

/// Index of the first largest value.
fn largestId(v: []const f64) usize {
    var best = v[0];
    var id: usize = 0;
    for (v[1..], 1..) |x, i| {
        if (x > best) {
            best = x;
            id = i;
        }
    }
    return id;
}

/// Index of the first smallest value.
fn smallestId(v: []const f64) usize {
    var best = v[0];
    var id: usize = 0;
    for (v[1..], 1..) |x, i| {
        if (x < best) {
            best = x;
            id = i;
        }
    }
    return id;
}

/// `calcUSRDistributions`: the four points of a set of coordinates and
/// the distance distributions. The caller frees with `deinit`.
pub fn calcDistributions(allocator: Allocator, coords: []const Coord) Error!Distributions {
    if (coords.len == 0) return error.TooFewAtoms;
    var sum: Coord = .{ 0, 0, 0 };
    for (coords) |c| for (0..3) |a| {
        sum[a] += c[a];
    };
    const n: f64 = @floatFromInt(coords.len);
    var out: Distributions = undefined;
    out.points[0] = .{ sum[0] / n, sum[1] / n, sum[2] / n };
    var made: usize = 0;
    errdefer for (out.dist[0..made]) |d| allocator.free(d);
    out.dist[0] = try distancesFrom(allocator, coords, out.points[0]);
    made = 1;
    out.points[1] = coords[smallestId(out.dist[0])];
    out.dist[1] = try distancesFrom(allocator, coords, out.points[1]);
    made = 2;
    out.points[2] = coords[largestId(out.dist[0])];
    out.dist[2] = try distancesFrom(allocator, coords, out.points[2]);
    made = 3;
    out.points[3] = coords[largestId(out.dist[2])];
    out.dist[3] = try distancesFrom(allocator, coords, out.points[3]);
    return out;
}

/// `calcUSRDistributionsFromPoints`: distances of `coords` from each of
/// `points`. The caller frees each slice.
pub fn calcDistributionsFromPoints(allocator: Allocator, coords: []const Coord, points: []const Coord) Allocator.Error![][]f64 {
    const out = try allocator.alloc([]f64, points.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |d| allocator.free(d);
        allocator.free(out);
    }
    for (points, out) |p, *d| {
        d.* = try distancesFrom(allocator, coords, p);
        made += 1;
    }
    return out;
}

/// Mean, standard deviation and cube root of the skewness of `dist`, into
/// `out[0..3]` (all zero for an empty set).
fn moments(dist: []const f64, out: *[3]f64) void {
    out.* = .{ 0, 0, 0 };
    const n = dist.len;
    if (n == 0) return;
    const nf: f64 = @floatFromInt(n);
    for (dist) |d| out[0] += d;
    out[0] /= nf;
    for (dist) |d| {
        const diff = d - out[0];
        out[1] += diff * diff;
        out[2] += diff * diff * diff;
    }
    out[1] = @sqrt(out[1] / nf);
    out[2] /= nf;
    if (out[1] == 0) {
        out[2] = 0;
    } else {
        out[2] = std.math.cbrt(out[2] / (out[1] * out[1] * out[1]));
    }
}

/// `calcUSRFromDistributions`: three moments of each distribution, so the
/// result has `3 * dist.len` values. The caller frees it.
pub fn fromDistributions(allocator: Allocator, dist: []const []const f64) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, 3 * dist.len);
    for (dist, 0..) |d, i| moments(d, out[3 * i ..][0..3]);
    return out;
}

fn fromDistributions4(dist: [4][]const f64) [block_len]f64 {
    var out: [block_len]f64 = undefined;
    for (dist, 0..) |d, i| moments(d, out[3 * i ..][0..3]);
    return out;
}

/// USR descriptor of a set of coordinates.
pub fn usrFromCoords(allocator: Allocator, coords: []const Coord) Error![block_len]f64 {
    if (coords.len < 3) return error.TooFewAtoms;
    var d = try calcDistributions(allocator, coords);
    defer d.deinit(allocator);
    return fromDistributions4(.{ d.dist[0], d.dist[1], d.dist[2], d.dist[3] });
}

/// `GetUSR`: the 12 values for the molecule's coordinates.
pub fn usr(allocator: Allocator, mol: *const Mol) Error![block_len]f64 {
    return usrFromCoords(allocator, mol.coords orelse return error.NoCoordinates);
}

/// The compiled feature patterns of USRCAT. Build once, use for many
/// molecules.
pub const Model = struct {
    queries: [4]Query,

    pub fn init(allocator: Allocator) smarts.ParseError!Model {
        var m: Model = .{ .queries = undefined };
        var made: usize = 0;
        errdefer for (m.queries[0..made]) |*q| q.deinit();
        for (&m.queries, feature_smarts) |*q, text| {
            q.* = try smarts.parse(allocator, text, null);
            made += 1;
        }
        return m;
    }

    pub fn deinit(self: *Model) void {
        for (&self.queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// The atoms of each class, in index order. The caller frees every
    /// slice and the outer one with `freeAtomIds`.
    pub fn atomIds(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error![][]u32 {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        var target = try substructure.Target.init(scratch, mol);
        const out = try allocator.alloc([]u32, self.queries.len);
        var made: usize = 0;
        errdefer {
            for (out[0..made]) |s| allocator.free(s);
            allocator.free(out);
        }
        for (&self.queries, out) |*q, *slot| {
            var matches = try target.allMatches(scratch, q, .{ .max_matches = std.math.maxInt(usize) });
            const ids = try allocator.alloc(u32, matches.len());
            for (ids, 0..) |*id, k| id.* = matches.get(k)[0];
            std.mem.sort(u32, ids, {}, std.sort.asc(u32));
            slot.* = ids;
            made += 1;
        }
        return out;
    }
};

pub fn freeAtomIds(allocator: Allocator, ids: [][]u32) void {
    for (ids) |s| allocator.free(s);
    allocator.free(ids);
}

/// `GetUSRCAT`: the USR values followed by 12 values for each atom
/// selection: the default classes of `model` when `atom_ids` is null, else
/// the given lists of atom indices. The caller frees the result.
pub fn usrcat(allocator: Allocator, model: *const Model, mol: *Mol, atom_ids: ?[]const []const u32) Error![]f64 {
    const coords = mol.coords orelse return error.NoCoordinates;
    if (coords.len < 3) return error.TooFewAtoms;
    var default_ids: ?[][]u32 = null;
    defer if (default_ids) |d| freeAtomIds(allocator, d);
    var selections: []const []const u32 = undefined;
    if (atom_ids) |a| {
        selections = a;
    } else {
        default_ids = try model.atomIds(allocator, mol);
        selections = @ptrCast(default_ids.?);
    }
    return usrcatFromCoords(allocator, coords, selections);
}

/// USRCAT of coordinates and explicit atom selections (an empty `atom_ids`
/// gives the plain USR block alone).
pub fn usrcatFromCoords(allocator: Allocator, coords: []const Coord, atom_ids: []const []const u32) Error![]f64 {
    if (coords.len < 3) return error.TooFewAtoms;
    var d = try calcDistributions(allocator, coords);
    defer d.deinit(allocator);
    const out = try allocator.alloc(f64, block_len * (atom_ids.len + 1));
    errdefer allocator.free(out);
    const base = fromDistributions4(.{ d.dist[0], d.dist[1], d.dist[2], d.dist[3] });
    @memcpy(out[0..block_len], &base);

    var reduced: std.ArrayList(Coord) = .empty;
    defer reduced.deinit(allocator);
    for (atom_ids, 0..) |ids, k| {
        reduced.clearRetainingCapacity();
        for (ids) |id| {
            if (id >= coords.len) return error.BadAtomIndex;
            try reduced.append(allocator, coords[id]);
        }
        const dist = try calcDistributionsFromPoints(allocator, reduced.items, &d.points);
        defer {
            for (dist) |x| allocator.free(x);
            allocator.free(dist);
        }
        const block = fromDistributions4(.{ dist[0], dist[1], dist[2], dist[3] });
        @memcpy(out[block_len * (k + 1) ..][0..block_len], &block);
    }
    return out;
}

/// `GetUSRScore`: similarity in (0, 1] of two descriptors of the same
/// length (a multiple of 12). `weights` has one entry per block of 12;
/// null weighs every block 1.
pub fn score(d1: []const f64, d2: []const f64, weights: ?[]const f64) Error!f64 {
    if (d1.len != d2.len or d1.len % block_len != 0) return error.BadWeights;
    const blocks = d1.len / block_len;
    if (weights) |w| {
        if (w.len != blocks) return error.BadWeights;
    }
    var result: f64 = 1.0;
    for (0..blocks) |w| {
        var tmp: f64 = 0;
        const off = block_len * w;
        for (0..block_len) |i| tmp += @abs(d1[i + off] - d2[i + off]);
        tmp /= block_len;
        result += (if (weights) |ws| ws[w] else 1.0) * tmp;
    }
    return 1.0 / result;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "USR of points on a line" {
    // Five equally spaced points on x: centroid 0, distances 2 1 0 1 2.
    const pts = [_]Coord{ .{ -2, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 2, 0, 0 } };
    const v = try usrFromCoords(testing.allocator, &pts);
    // ctd: mean 1.2, sd sqrt(0.56), symmetric about the mean? skewness of
    // (2 1 0 1 2) is negative.
    try testing.expectApproxEqAbs(@as(f64, 1.2), v[0], 1e-12);
    try testing.expectApproxEqAbs(@sqrt(@as(f64, 0.56)), v[1], 1e-12);
    try testing.expect(v[2] < 0);
    // cst is the middle atom (distance 0): the same distribution.
    try testing.expectApproxEqAbs(v[0], v[3], 1e-12);
    // fct is the first atom, ftf the last: both distributions 0 1 2 3 4.
    try testing.expectApproxEqAbs(@as(f64, 2.0), v[6], 1e-12);
    try testing.expectApproxEqAbs(v[6], v[9], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), v[8], 1e-12);
}

test "USRCAT classes and score" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "Cc1ccccc1O", .{});
    defer m.deinit();
    try m.setCoords(&.{
        .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 2.2, 1.2, 0 }, .{ 3.6, 1.2, 0.1 }, .{ 4.3, 0, 0 }, .{ 3.6, -1.2, 0 }, .{ 2.2, -1.2, 0.2 }, .{ 1.5, -2.4, 0 },
    }, true);
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    const ids = try model.atomIds(testing.allocator, &m);
    defer freeAtomIds(testing.allocator, ids);
    try testing.expectEqual(@as(usize, 6), ids[1].len); // aromatic carbons
    try testing.expectEqual(@as(usize, 1), ids[3].len); // the hydroxyl donor
    const v = try usrcat(testing.allocator, &model, &m, null);
    defer testing.allocator.free(v);
    try testing.expectEqual(@as(usize, 60), v.len);
    try testing.expectEqual(@as(f64, 1.0), try score(v, v, null));
    const base = try usr(testing.allocator, &m);
    try testing.expectEqualSlices(f64, &base, v[0..12]);
}
