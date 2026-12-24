//! Superposition of coordinate sets and RMSD, after RDKit's
//! `Numerics/Alignment/AlignPoints.cpp` and `GraphMol/MolAlign`.
//!
//! `alignPoints` is the least-squares superposition of two point sets
//! (Kabsch's problem) solved with quaternions as RDKit does: the optimal
//! rotation is the eigenvector of the smallest eigenvalue of a 4 x 4
//! symmetric matrix built from the covariance of the points, and the sum
//! of squared residuals follows from that eigenvalue without moving a point.
//! The eigenvalue problem is solved by `small_eigen.zig` (Jacobi rotations)
//! rather than RDKit's copy of the `quatfit` routine; results agree to
//! rounding.
//!
//! On molecules: `alignMol` moves one molecule's coordinates onto
//! another's through an atom map (given, the identity, or the first
//! substructure match). `findMatches` lists the ways one molecule maps onto
//! another (all of them, for a molecule onto itself: its symmetries), and
//! `bestAlignment` / `bestRms` take the smallest RMSD over those maps, which
//! is RDKit's `GetBestRMS`. As there, terminal O and N atoms of conjugated
//! groups (carboxylates, nitro groups, amidines) count as equivalent
//! whatever their bond orders and charges say
//! (`symmetrizeConjugatedTerminalGroups`).

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const hydrogens = @import("hydrogens.zig");
const query_mod = @import("query.zig");
const substructure = @import("substructure.zig");
const small_eigen = @import("small_eigen.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

/// A rigid motion: `rotation * p + translation`. With `reflect` the
/// "rotation" includes an inversion.
pub const Transform = struct {
    rotation: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
    translation: [3]f64 = .{ 0, 0, 0 },

    pub fn apply(self: Transform, p: Coord) Coord {
        var out: Coord = undefined;
        for (0..3) |i| {
            out[i] = self.rotation[i][0] * p[0] + self.rotation[i][1] * p[1] + self.rotation[i][2] * p[2] + self.translation[i];
        }
        return out;
    }

    pub fn applyAll(self: Transform, coords: []Coord) void {
        for (coords) |*c| c.* = self.apply(c.*);
    }
};

pub const PointOptions = struct {
    /// One positive weight per point; null weighs every point 1.
    weights: ?[]const f64 = null,
    /// Allow an improper rotation (a mirror image of the probe).
    reflect: bool = false,
};

/// The superposition of a probe onto a reference.
pub const Superposition = struct {
    /// Weighted sum of squared distances after the superposition.
    ssr: f64,
    /// Moves probe points onto the reference.
    transform: Transform,
};

/// Index lists that pick the points of a superposition out of two
/// coordinate arrays: pair i is `probe[probe_idx[i]]` and `ref[ref_idx[i]]`.
/// A null list means the points in order.
const Picked = struct {
    coords: []const Coord,
    idx: ?[]const AtomIdx = null,

    fn at(self: Picked, i: usize) Coord {
        return self.coords[if (self.idx) |x| x[i] else i];
    }
};

fn superpose(ref: Picked, probe: Picked, npt: usize, options: PointOptions) Superposition {
    if (options.weights) |w| std.debug.assert(w.len == npt);
    var wts_sum: f64 = 0;
    var r_sum: [3]f64 = .{ 0, 0, 0 };
    var p_sum: [3]f64 = .{ 0, 0, 0 };
    var r_len_sq: f64 = 0;
    var p_len_sq: f64 = 0;
    var cov: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..npt) |i| {
        const w: f64 = if (options.weights) |ws| ws[i] else 1.0;
        const r = ref.at(i);
        const p = probe.at(i);
        wts_sum += w;
        for (0..3) |a| {
            r_sum[a] += w * r[a];
            p_sum[a] += w * p[a];
            for (0..3) |b| cov[a][b] += w * p[a] * r[b];
        }
        r_len_sq += w * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        p_len_sq += w * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    if (npt == 0 or !(wts_sum > 0)) return .{ .ssr = 0, .transform = .{} };
    if (options.reflect) {
        for (0..3) |a| {
            r_sum[a] = -r_sum[a];
            for (0..3) |b| cov[a][b] = -cov[a][b];
        }
    }

    // Covariance of the centred points, as the 4 x 4 matrix whose smallest
    // eigenvalue's eigenvector is the optimal rotation quaternion.
    var c: [3][3]f64 = undefined;
    for (0..3) |a| {
        const t = p_sum[a] / wts_sum;
        for (0..3) |b| c[a][b] = cov[a][b] - t * r_sum[b];
    }
    const xx = c[0][0];
    const xy = c[0][1];
    const xz = c[0][2];
    const yx = c[1][0];
    const yy = c[1][1];
    const yz = c[1][2];
    const zx = c[2][0];
    const zy = c[2][1];
    const zz = c[2][2];
    var quad: [4][4]f64 = undefined;
    quad[0][0] = -2.0 * (xx + yy + zz);
    quad[1][1] = -2.0 * (xx - yy - zz);
    quad[2][2] = -2.0 * (yy - zz - xx);
    quad[3][3] = -2.0 * (zz - xx - yy);
    quad[0][1] = 2.0 * (yz - zy);
    quad[0][2] = 2.0 * (zx - xz);
    quad[0][3] = 2.0 * (xy - yx);
    quad[1][2] = -2.0 * (xy + yx);
    quad[1][3] = -2.0 * (zx + xz);
    quad[2][3] = -2.0 * (yz + zy);
    for (0..4) |i| {
        for (0..i) |j| quad[i][j] = quad[j][i];
    }
    const eig = small_eigen.symmetric(4, quad);
    const q = [4]f64{ eig.vectors[0][0], eig.vectors[1][0], eig.vectors[2][0], eig.vectors[3][0] };

    var tr: Transform = .{};
    const q00 = q[0] * q[0];
    const q11 = q[1] * q[1];
    const q22 = q[2] * q[2];
    const q33 = q[3] * q[3];
    const sum_sq = q00 + q11 + q22 + q33;
    const q01 = 2 * q[0] * q[1];
    const q02 = 2 * q[0] * q[2];
    const q03 = 2 * q[0] * q[3];
    const q12 = 2 * q[1] * q[2];
    const q13 = 2 * q[1] * q[3];
    const q23 = 2 * q[2] * q[3];
    tr.rotation = .{
        .{ (q00 + q11 - q22 - q33) / sum_sq, (q12 + q03) / sum_sq, (q13 - q02) / sum_sq },
        .{ (q12 - q03) / sum_sq, (q00 - q11 + q22 - q33) / sum_sq, (q23 + q01) / sum_sq },
        .{ (q13 + q02) / sum_sq, (q23 - q01) / sum_sq, (q00 - q11 - q22 + q33) / sum_sq },
    };
    if (options.reflect) {
        for (&tr.rotation) |*row| {
            for (row) |*v| v.* = -v.*;
        }
    }
    var ssr = eig.values[0] - (dot(p_sum, p_sum) + dot(r_sum, r_sum)) / wts_sum + r_len_sq + p_len_sq;
    // Rounding can leave a perfect fit slightly negative.
    if (ssr < 0) ssr = 0;
    if (options.reflect) {
        for (&r_sum) |*v| v.* = -v.*;
    }
    const moved = tr.apply(p_sum);
    for (0..3) |a| tr.translation[a] = (r_sum[a] - moved[a]) / wts_sum;
    return .{ .ssr = ssr, .transform = tr };
}

fn dot(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// Superimposes `probe` onto `ref`, point i onto point i (RDKit's
/// `AlignPoints`).
pub fn alignPoints(ref: []const Coord, probe: []const Coord, options: PointOptions) Superposition {
    std.debug.assert(ref.len == probe.len);
    return superpose(.{ .coords = ref }, .{ .coords = probe }, ref.len, options);
}

/// Root-mean-square deviation of `probe` from `ref`, point i from point
/// i, after the best superposition.
pub fn alignedRms(ref: []const Coord, probe: []const Coord) f64 {
    if (ref.len == 0) return 0;
    const s = alignPoints(ref, probe, .{});
    return @sqrt(s.ssr / @as(f64, @floatFromInt(ref.len)));
}

/// RMSD between `probe` and `ref` as they are, point i against point i.
pub fn rmsInPlace(ref: []const Coord, probe: []const Coord) f64 {
    std.debug.assert(ref.len == probe.len);
    if (ref.len == 0) return 0;
    var ssr: f64 = 0;
    for (ref, probe) |r, p| {
        const d = [3]f64{ p[0] - r[0], p[1] - r[1], p[2] - r[2] };
        ssr += dot(d, d);
    }
    return @sqrt(ssr / @as(f64, @floatFromInt(ref.len)));
}

/// An atom of the probe and the reference atom it stands for.
pub const AtomPair = struct { probe: AtomIdx, ref: AtomIdx };

/// How `alignMol` pairs atoms.
pub const AtomMap = union(enum) {
    /// Atom i onto atom i; the molecules must have as many atoms.
    identity,
    /// The first match of the probe, as a substructure, in the reference
    /// (RDKit's `AlignMol` without an atom map).
    substructure,
    pairs: []const AtomPair,
};

pub const Error = Allocator.Error || error{
    /// A molecule has no coordinates.
    NoCoordinates,
    /// The probe does not occur in the reference.
    NoMatch,
    /// Identity map between molecules with different numbers of atoms, or
    /// weights that do not fit the map.
    SizeMismatch,
};

/// Moves the coordinates of `probe` onto those of `ref` and returns the
/// RMSD of the paired atoms afterwards (RDKit's `AlignMol`). `weights`, if
/// given, has one entry per pair.
pub fn alignMol(allocator: Allocator, probe: *Mol, ref: *const Mol, map: AtomMap, options: PointOptions) Error!f64 {
    const pc = probe.coords orelse return error.NoCoordinates;
    const rc = ref.coords orelse return error.NoCoordinates;
    var probe_idx: []AtomIdx = &.{};
    var ref_idx: []AtomIdx = &.{};
    defer allocator.free(probe_idx);
    defer allocator.free(ref_idx);
    var found: ?Matches = null;
    defer if (found) |*f| f.deinit();
    switch (map) {
        .identity => {
            if (pc.len != rc.len) return error.SizeMismatch;
            probe_idx = try allocator.alloc(AtomIdx, pc.len);
            ref_idx = try allocator.alloc(AtomIdx, pc.len);
            for (probe_idx, ref_idx, 0..) |*p, *r, i| {
                p.* = @intCast(i);
                r.* = @intCast(i);
            }
        },
        .substructure => {
            found = try findMatches(allocator, probe, ref, .{ .max_matches = 1, .symmetrize_terminal_groups = false });
            if (found.?.len() == 0) return error.NoMatch;
            probe_idx = try allocator.dupe(AtomIdx, found.?.probe_atoms);
            ref_idx = try allocator.dupe(AtomIdx, found.?.get(0));
        },
        .pairs => |pairs| {
            probe_idx = try allocator.alloc(AtomIdx, pairs.len);
            ref_idx = try allocator.alloc(AtomIdx, pairs.len);
            for (pairs, probe_idx, ref_idx) |pair, *p, *r| {
                if (pair.probe >= pc.len or pair.ref >= rc.len) return error.SizeMismatch;
                p.* = pair.probe;
                r.* = pair.ref;
            }
        },
    }
    if (options.weights) |w| if (w.len != probe_idx.len) return error.SizeMismatch;
    if (probe_idx.len == 0) return 0;
    const s = superpose(.{ .coords = rc, .idx = ref_idx }, .{ .coords = pc, .idx = probe_idx }, probe_idx.len, options);
    s.transform.applyAll(pc);
    return @sqrt(s.ssr / @as(f64, @floatFromInt(probe_idx.len)));
}

pub const MatchOptions = struct {
    /// At most this many maps (RDKit's `maxMatches`).
    max_matches: usize = 1_000_000,
    /// Terminal O and N atoms on the same conjugated centre are
    /// interchangeable (RDKit's `symmetrizeConjugatedTerminalGroups`).
    symmetrize_terminal_groups: bool = true,
    /// Leave hydrogens out of the maps: the molecules are matched without
    /// them, as RDKit's `GetBestRMS` on molecules after `RemoveHs`.
    /// Hydrogens `removeHs` keeps (isotopes, stereo references of a double
    /// bond) stay in.
    heavy_atoms_only: bool = false,
};

/// The ways a probe maps onto a reference: row k pairs `probe_atoms[i]`
/// with `get(k)[i]`.
pub const Matches = struct {
    allocator: Allocator,
    probe_atoms: []AtomIdx,
    ref_atoms: []AtomIdx,

    pub fn deinit(self: *Matches) void {
        self.allocator.free(self.probe_atoms);
        self.allocator.free(self.ref_atoms);
        self.* = undefined;
    }

    pub fn len(self: *const Matches) usize {
        return if (self.probe_atoms.len == 0) 0 else self.ref_atoms.len / self.probe_atoms.len;
    }

    pub fn get(self: *const Matches, k: usize) []const AtomIdx {
        const w = self.probe_atoms.len;
        return self.ref_atoms[k * w ..][0..w];
    }
};

/// Terminal O or N atoms bonded to a centre that carries another terminal O
/// or N, one by a single and the other by a double bond: the
/// `[O,N;D1]-[*]=[O,N;D1]` groups of RDKit's `symmetrizeTerminalAtoms`.
/// Their bonds become single, which a probe and a reference treated alike
/// read as RDKit's "single or double" query bond; on the probe the charge
/// goes as well.
fn symmetrizeTerminalAtoms(allocator: Allocator, mol: *Mol, drop_charges: bool) Allocator.Error!void {
    const n = mol.numAtoms();
    const hit = try allocator.alloc(bool, n);
    defer allocator.free(hit);
    @memset(hit, false);
    for (0..n) |ti| {
        const t: AtomIdx = @intCast(ti);
        if (!isTerminalON(mol, t)) continue;
        const b = mol.bondsOf(t)[0];
        const order = mol.bonds.items[b].order;
        const want: mol_mod.BondOrder = switch (order) {
            .single => .double,
            .double => .single,
            else => continue,
        };
        const centre = mol.bonds.items[b].other(t);
        for (mol.bondsOf(centre)) |cb| {
            if (cb == b or mol.bonds.items[cb].order != want) continue;
            if (isTerminalON(mol, mol.bonds.items[cb].other(centre))) {
                hit[ti] = true;
                break;
            }
        }
    }
    for (0..n) |ti| {
        if (!hit[ti]) continue;
        const b = mol.bondsOf(@intCast(ti))[0];
        mol.bonds.items[b].order = .single;
        mol.bonds.items[b].is_aromatic = false;
        if (drop_charges) mol.atoms.items[ti].formal_charge = 0;
    }
}

fn isTerminalON(mol: *const Mol, a: AtomIdx) bool {
    const z = mol.atoms.items[a].atomic_num;
    return (z == 7 or z == 8) and mol.degree(a) == 1;
}

/// Prepares a copy for matching: hydrogens removed if asked (with
/// `origin` mapping the remaining atoms back), terminal groups made
/// symmetric.
fn matchCopy(allocator: Allocator, mol: *const Mol, options: MatchOptions, is_probe: bool, origin: []AtomIdx) Allocator.Error!Mol {
    var copy = try mol.clone(allocator);
    errdefer copy.deinit();
    copy.clearCoords();
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    if (options.heavy_atoms_only) _ = try hydrogens.removeHsTracked(&copy, origin);
    if (options.symmetrize_terminal_groups) try symmetrizeTerminalAtoms(allocator, &copy, is_probe);
    return copy;
}

/// Every map of `probe`, as a substructure, onto `ref`, atom order not
/// reduced (`uniquify` off), stereo ignored: for a molecule onto itself,
/// its symmetries. Indices are those of the molecules as given.
pub fn findMatches(allocator: Allocator, probe: *const Mol, ref: *const Mol, options: MatchOptions) Allocator.Error!Matches {
    const probe_origin = try allocator.alloc(AtomIdx, probe.numAtoms());
    defer allocator.free(probe_origin);
    const ref_origin = try allocator.alloc(AtomIdx, ref.numAtoms());
    defer allocator.free(ref_origin);
    var p = try matchCopy(allocator, probe, options, true, probe_origin);
    defer p.deinit();
    var r = try matchCopy(allocator, ref, options, false, ref_origin);
    defer r.deinit();

    var query = try query_mod.fromMol(allocator, &p);
    defer query.deinit();
    var list = try substructure.allMatches(allocator, &r, &query, .{ .uniquify = false, .max_matches = options.max_matches });
    defer list.deinit();

    const width = p.numAtoms();
    const probe_atoms = try allocator.dupe(AtomIdx, probe_origin[0..width]);
    errdefer allocator.free(probe_atoms);
    const ref_atoms = try allocator.alloc(AtomIdx, list.len() * width);
    for (0..list.len()) |k| {
        for (list.get(k), 0..) |a, i| ref_atoms[k * width + i] = ref_origin[a];
    }
    return .{ .allocator = allocator, .probe_atoms = probe_atoms, .ref_atoms = ref_atoms };
}

/// The best of several maps.
pub const Best = struct {
    rmsd: f64,
    /// Row of the `Matches` that gave it.
    match: usize,
    /// Moves the probe onto the reference under that map.
    transform: Transform,
};

/// The smallest RMSD after superposition over all `matches`, with the
/// superposition that gives it (RDKit's `GetBestRMS`). Null when there are
/// no matches. `weights`, if given, has one entry per matched probe atom.
pub fn bestAlignment(probe_coords: []const Coord, ref_coords: []const Coord, matches: *const Matches, weights: ?[]const f64) ?Best {
    const n = matches.probe_atoms.len;
    var best: ?Best = null;
    var best_msd: f64 = std.math.inf(f64);
    for (0..matches.len()) |k| {
        const s = superpose(.{ .coords = ref_coords, .idx = matches.get(k) }, .{ .coords = probe_coords, .idx = matches.probe_atoms }, n, .{ .weights = weights });
        const msd = if (n == 0) 0 else s.ssr / @as(f64, @floatFromInt(n));
        if (best == null or msd < best_msd) {
            best_msd = msd;
            best = .{ .rmsd = @sqrt(msd), .match = k, .transform = s.transform };
        }
    }
    return best;
}

/// The smallest RMSD over all `matches` without moving anything (RDKit's
/// `CalcRMS`): for coordinates already in one frame. Null when there are
/// no matches.
pub fn bestRmsInPlace(probe_coords: []const Coord, ref_coords: []const Coord, matches: *const Matches) ?f64 {
    var best: ?f64 = null;
    for (0..matches.len()) |k| {
        var ssr: f64 = 0;
        for (matches.probe_atoms, matches.get(k)) |pa, ra| {
            const p = probe_coords[pa];
            const r = ref_coords[ra];
            const d = [3]f64{ p[0] - r[0], p[1] - r[1], p[2] - r[2] };
            ssr += dot(d, d);
        }
        const n = matches.probe_atoms.len;
        const msd = if (n == 0) 0 else ssr / @as(f64, @floatFromInt(n));
        if (best == null or msd < best.?) best = msd;
    }
    return if (best) |b| @sqrt(b) else null;
}

/// RDKit's `GetBestRMS`: the smallest RMSD between the coordinates of
/// `probe` and of `ref` over every map of the probe onto the reference,
/// each after superposition. The probe's coordinates are left superimposed
/// under the best map.
pub fn bestRms(allocator: Allocator, probe: *Mol, ref: *const Mol, options: MatchOptions) Error!f64 {
    const pc = probe.coords orelse return error.NoCoordinates;
    const rc = ref.coords orelse return error.NoCoordinates;
    var matches = try findMatches(allocator, probe, ref, options);
    defer matches.deinit();
    const best = bestAlignment(pc, rc, &matches, null) orelse return error.NoMatch;
    best.transform.applyAll(pc);
    return best.rmsd;
}

const testing = std.testing;
const root = @import("root.zig");

fn rotateZ(p: Coord, angle: f64) Coord {
    const c = libm.cos(angle);
    const s = libm.sin(angle);
    return .{ c * p[0] - s * p[1], s * p[0] + c * p[1], p[2] };
}

test "superposition undoes a rotation and a translation" {
    const ref = [_]Coord{ .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 1.5, 1.2, 0.3 }, .{ -0.7, 0.4, 1.1 }, .{ 0.2, -1.3, 0.8 } };
    var probe: [ref.len]Coord = undefined;
    for (ref, &probe) |r, *p| {
        const q = rotateZ(r, 0.7);
        p.* = .{ q[0] + 3, q[1] - 2, q[2] + 0.5 };
    }
    const s = alignPoints(&ref, &probe, .{});
    try testing.expectApproxEqAbs(@as(f64, 0), s.ssr, 1e-10);
    for (ref, probe) |r, p| {
        const m = s.transform.apply(p);
        for (0..3) |a| try testing.expectApproxEqAbs(r[a], m[a], 1e-9);
    }
    try testing.expectApproxEqAbs(@as(f64, 0), alignedRms(&ref, &probe), 1e-6);
}

test "the residual of the eigenvalue equals the residual of the moved points" {
    const ref = [_]Coord{ .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 1.5, 1.2, 0.3 }, .{ -0.7, 0.4, 1.1 } };
    const probe = [_]Coord{ .{ 0.1, 0.2, 0 }, .{ 1.4, -0.1, 0.2 }, .{ 1.7, 1.0, 0.1 }, .{ -0.5, 0.6, 1.3 } };
    const s = alignPoints(&ref, &probe, .{});
    var moved: [probe.len]Coord = probe;
    s.transform.applyAll(&moved);
    var ssr: f64 = 0;
    for (ref, moved) |r, m| {
        for (0..3) |a| ssr += (r[a] - m[a]) * (r[a] - m[a]);
    }
    try testing.expectApproxEqAbs(ssr, s.ssr, 1e-10);
    // Better than leaving the probe where it is.
    const before = rmsInPlace(&ref, &probe);
    try testing.expect(s.ssr <= before * before * @as(f64, @floatFromInt(ref.len)));
}

test "a mirror image fits only with reflection" {
    const ref = [_]Coord{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    const probe = [_]Coord{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, -1 } };
    try testing.expect(alignPoints(&ref, &probe, .{}).ssr > 0.1);
    try testing.expectApproxEqAbs(@as(f64, 0), alignPoints(&ref, &probe, .{ .reflect = true }).ssr, 1e-10);
}

test "symmetry-aware RMSD sees through swapped equivalent atoms" {
    // Propane-2-ol oxygen and acetate: the methyl carbons of isopropyl and
    // the two carboxylate oxygens are interchangeable.
    var ref = try root.parseSmiles(testing.allocator, "CC(C)C(=O)[O-]", .{});
    defer ref.deinit();
    const coords = [_]Coord{ .{ -1.2, 0.8, 0 }, .{ 0, 0, 0 }, .{ 1.0, 0.6, 0.9 }, .{ 0, -1.5, 0 }, .{ 1.1, -2.1, 0 }, .{ -0.9, -2.0, -0.8 } };
    try ref.setCoords(&coords, true);
    var probe = try ref.clone(testing.allocator);
    defer probe.deinit();
    // Swap the methyls and the oxygens, then move the molecule.
    var swapped = coords;
    std.mem.swap(Coord, &swapped[0], &swapped[2]);
    std.mem.swap(Coord, &swapped[4], &swapped[5]);
    for (&swapped) |*c| c.* = rotateZ(c.*, 1.1);
    try probe.setCoords(&swapped, true);

    const plain = try alignMol(testing.allocator, &probe, &ref, .identity, .{});
    try testing.expect(plain > 0.1);
    try probe.setCoords(&swapped, true);
    const best = try bestRms(testing.allocator, &probe, &ref, .{});
    try testing.expectApproxEqAbs(@as(f64, 0), best, 1e-6);
    // Without symmetrization the oxygens are distinct (C=O against C-O-).
    var matches = try findMatches(testing.allocator, &probe, &ref, .{ .symmetrize_terminal_groups = false });
    defer matches.deinit();
    try testing.expectEqual(@as(usize, 2), matches.len());
    var sym = try findMatches(testing.allocator, &probe, &ref, .{});
    defer sym.deinit();
    try testing.expectEqual(@as(usize, 4), sym.len());
}

test "heavy-atom matches skip hydrogens and keep original indices" {
    var m = try root.parseSmiles(testing.allocator, "CC(C)O", .{});
    defer m.deinit();
    try hydrogens.addHs(&m);
    var matches = try findMatches(testing.allocator, &m, &m, .{ .heavy_atoms_only = true });
    defer matches.deinit();
    try testing.expectEqualSlices(AtomIdx, &.{ 0, 1, 2, 3 }, matches.probe_atoms);
    try testing.expectEqual(@as(usize, 2), matches.len());
}

test "alignMol through a substructure match" {
    var ref = try root.parseSmiles(testing.allocator, "OCCN", .{});
    defer ref.deinit();
    try ref.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.4, 0, 0 }, .{ 2, 1.3, 0 }, .{ 3.4, 1.3, 0.2 } }, true);
    var probe = try root.parseSmiles(testing.allocator, "NCC", .{});
    defer probe.deinit();
    try probe.setCoords(&.{ .{ 10, 0, 0 }, .{ 10, 1.4, 0 }, .{ 11.3, 2, 0 } }, true);
    const rms = try alignMol(testing.allocator, &probe, &ref, .substructure, .{});
    try testing.expect(rms < 0.2);
    try testing.expect(@abs(probe.coords.?[0][0] - 3.4) < 0.3);
    var no = try root.parseSmiles(testing.allocator, "CS", .{});
    defer no.deinit();
    try no.setCoords(&.{ .{ 0, 0, 0 }, .{ 1, 0, 0 } }, true);
    try testing.expectError(error.NoMatch, alignMol(testing.allocator, &no, &ref, .substructure, .{}));
}
