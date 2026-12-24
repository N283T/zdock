//! Shape descriptors of a 3D geometry, RDKit's `Descriptors3D`
//! (`Code/GraphMol/Descriptors/PMI.cpp`, `PBF.cpp`).
//!
//! Every atom of the molecule takes part, hydrogens included when they are
//! atoms (RDKit computes these on a molecule with explicit hydrogens);
//! implicit hydrogens have no position and do not count.
//!
//! - Principal moments of inertia PMI1 <= PMI2 <= PMI3: eigenvalues of the
//!   inertia tensor about the centre of mass (atomic masses, or 1 per atom).
//! - NPR1 = PMI1/PMI3, NPR2 = PMI2/PMI3 (Sauer and Schwarz, 2003).
//! - Inertial shape factor PMI2/(PMI1 PMI3); eccentricity
//!   sqrt(PMI3^2 - PMI1^2)/PMI3.
//! - Radius of gyration, asphericity and spherocity index from the
//!   eigenvalues of the gyration tensor (covariance of the positions,
//!   divided by the total weight). The spherocity index always uses unit
//!   weights.
//! - PBF, the plane of best fit (Firth, Brown and Blagg, J. Chem. Inf.
//!   Model. 2012, 52, 2516): mean distance of the atoms from the plane
//!   through the centroid normal to the smallest principal axis of the
//!   unweighted gyration tensor.
//!
//! The thresholds below which RDKit returns 0 (planar or degenerate
//! geometries) are RDKit's.

const std = @import("std");
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");
const small_eigen = @import("small_eigen.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;

pub const Options = struct {
    /// Weigh atoms by their mass (RDKit's `useAtomicMasses`, on by
    /// default there too); off gives every atom weight 1.
    use_atomic_masses: bool = true,
};

pub const Descriptors = struct {
    pmi1: f64,
    pmi2: f64,
    pmi3: f64,
    npr1: f64,
    npr2: f64,
    radius_of_gyration: f64,
    inertial_shape_factor: f64,
    eccentricity: f64,
    asphericity: f64,
    spherocity_index: f64,
    pbf: f64,

    /// Names in RDKit's `CalcMolDescriptors3D` and in the order of the
    /// fields.
    pub const names = [_][]const u8{ "PMI1", "PMI2", "PMI3", "NPR1", "NPR2", "RadiusOfGyration", "InertialShapeFactor", "Eccentricity", "Asphericity", "SpherocityIndex", "PBF" };

    pub fn values(self: Descriptors) [names.len]f64 {
        return .{ self.pmi1, self.pmi2, self.pmi3, self.npr1, self.npr2, self.radius_of_gyration, self.inertial_shape_factor, self.eccentricity, self.asphericity, self.spherocity_index, self.pbf };
    }
};

pub const Error = error{NoCoordinates};

/// Ascending eigenvalues of the inertia tensor about the weighted centroid.
pub fn principalMoments(mol: *const Mol, coords: []const Coord, use_atomic_masses: bool) [3]f64 {
    const c = centroid(mol, coords, use_atomic_masses);
    var t: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (coords, 0..) |p, i| {
        const w = weight(mol, i, use_atomic_masses);
        const x = p[0] - c[0];
        const y = p[1] - c[1];
        const z = p[2] - c[2];
        t[0][0] += w * (y * y + z * z);
        t[1][1] += w * (x * x + z * z);
        t[2][2] += w * (y * y + x * x);
        t[0][1] -= w * x * y;
        t[0][2] -= w * x * z;
        t[1][2] -= w * z * y;
    }
    t[1][0] = t[0][1];
    t[2][0] = t[0][2];
    t[2][1] = t[1][2];
    return small_eigen.symmetric(3, t).values;
}

/// Eigen decomposition of the gyration tensor: the covariance of the
/// positions about the weighted centroid, divided by the total weight.
pub fn gyration(mol: *const Mol, coords: []const Coord, use_atomic_masses: bool) small_eigen.Result(3) {
    const c = centroid(mol, coords, use_atomic_masses);
    var t: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    var w_sum: f64 = 0;
    for (coords, 0..) |p, i| {
        const w = weight(mol, i, use_atomic_masses);
        const d = [3]f64{ p[0] - c[0], p[1] - c[1], p[2] - c[2] };
        w_sum += w;
        for (0..3) |a| {
            for (a..3) |b| t[a][b] += w * d[a] * d[b];
        }
    }
    for (0..3) |a| {
        for (a..3) |b| {
            if (w_sum > 0) t[a][b] /= w_sum;
            t[b][a] = t[a][b];
        }
    }
    return small_eigen.symmetric(3, t);
}

fn weight(mol: *const Mol, i: usize, use_atomic_masses: bool) f64 {
    return if (use_atomic_masses) descriptors.atomMass(mol.atoms.items[i]) else 1.0;
}

fn centroid(mol: *const Mol, coords: []const Coord, use_atomic_masses: bool) [3]f64 {
    var c: [3]f64 = .{ 0, 0, 0 };
    var w_sum: f64 = 0;
    for (coords, 0..) |p, i| {
        const w = weight(mol, i, use_atomic_masses);
        w_sum += w;
        for (0..3) |a| c[a] += w * p[a];
    }
    if (w_sum > 0) {
        for (&c) |*v| v.* /= w_sum;
    }
    return c;
}

/// Plane of best fit: mean distance of the atoms from the plane through
/// their centroid normal to the smallest axis of the unweighted gyration
/// tensor. 0 with fewer than four atoms.
pub fn pbf(mol: *const Mol, coords: []const Coord) f64 {
    const n = coords.len;
    if (n < 4) return 0;
    const g = gyration(mol, coords, false);
    const normal = [3]f64{ g.vectors[0][0], g.vectors[1][0], g.vectors[2][0] };
    const c = centroid(mol, coords, false);
    const d = -(normal[0] * c[0] + normal[1] * c[1] + normal[2] * c[2]);
    const denom = @sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    var sum: f64 = 0;
    for (coords) |p| sum += @abs(p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2] + d) / denom;
    return sum / @as(f64, @floatFromInt(n));
}

/// All descriptors from the given coordinates (one per atom).
pub fn computeAt(mol: *const Mol, coords: []const Coord, is_3d: bool, options: Options) Descriptors {
    std.debug.assert(coords.len == mol.numAtoms());
    const pm = principalMoments(mol, coords, options.use_atomic_masses);
    const gm = gyration(mol, coords, options.use_atomic_masses).values;
    const gu = gyration(mol, coords, false).values;
    const pm1 = pm[0];
    const pm2 = pm[1];
    const pm3 = pm[2];
    const g_sum = gm[0] + gm[1] + gm[2];
    return .{
        .pmi1 = pm1,
        .pmi2 = pm2,
        .pmi3 = pm3,
        .npr1 = if (pm3 < 1e-8) 0 else pm1 / pm3,
        .npr2 = if (pm3 < 1e-8) 0 else pm2 / pm3,
        .radius_of_gyration = @sqrt(g_sum),
        .inertial_shape_factor = if (pm1 < 1e-4 or pm3 < 1e-4) 0 else pm2 / (pm1 * pm3),
        .eccentricity = if (pm3 < 1e-4 or pm3 * pm3 - pm1 * pm1 < 1e-4) 0 else @sqrt(pm3 * pm3 - pm1 * pm1) / pm3,
        .asphericity = if (gm[2] < 1e-4) 0 else 0.5 * (sq(gm[0] - gm[1]) + sq(gm[0] - gm[2]) + sq(gm[1] - gm[2])) / (g_sum * g_sum),
        .spherocity_index = if (gu[2] < 1e-4) 0 else 3.0 * gu[0] / (gu[0] + gu[1] + gu[2]),
        .pbf = if (!is_3d) 0 else pbf(mol, coords),
    };
}

/// All descriptors of the molecule's own coordinates.
pub fn compute(mol: *const Mol, options: Options) Error!Descriptors {
    const coords = mol.coords orelse return error.NoCoordinates;
    return computeAt(mol, coords, mol.coords_3d, options);
}

fn sq(x: f64) f64 {
    return x * x;
}

const testing = std.testing;
const root = @import("root.zig");

test "moments of a linear and a planar molecule" {
    // Carbon dioxide along x: no moment about x, equal ones about y and z.
    var co2 = try root.parseSmiles(testing.allocator, "O=C=O", .{});
    defer co2.deinit();
    try co2.setCoords(&.{ .{ -1.16, 0, 0 }, .{ 0, 0, 0 }, .{ 1.16, 0, 0 } }, true);
    const d = try compute(&co2, .{});
    const m_o = descriptors.atomMass(co2.atoms.items[0]);
    try testing.expectApproxEqAbs(@as(f64, 0), d.pmi1, 1e-12);
    try testing.expectApproxEqAbs(2 * m_o * 1.16 * 1.16, d.pmi2, 1e-9);
    try testing.expectApproxEqAbs(d.pmi2, d.pmi3, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 1), d.npr2, 1e-12);
    try testing.expectEqual(@as(f64, 0), d.inertial_shape_factor);
    try testing.expectEqual(@as(f64, 1), d.eccentricity);
    try testing.expectEqual(@as(f64, 0), d.pbf);

    // A square of four identical atoms in the xy plane: PMI3 = PMI1 + PMI2
    // and PBF 0.
    var sq4 = try root.parseSmiles(testing.allocator, "C1CCC1", .{});
    defer sq4.deinit();
    try sq4.setCoords(&.{ .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ -1, -1, 0 }, .{ 1, -1, 0 } }, true);
    const s = try compute(&sq4, .{ .use_atomic_masses = false });
    try testing.expectApproxEqAbs(@as(f64, 4), s.pmi1, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 4), s.pmi2, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 8), s.pmi3, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), s.npr1, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, @sqrt(2.0)), s.radius_of_gyration, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), s.pbf, 1e-12);
    try testing.expectEqual(@as(f64, 0), s.spherocity_index);
}

test "a tetrahedron is spherical" {
    var m = try root.parseSmiles(testing.allocator, "C(C)(C)(C)C", .{});
    defer m.deinit();
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } }, true);
    const d = try compute(&m, .{ .use_atomic_masses = false });
    try testing.expectApproxEqAbs(@as(f64, 1), d.npr1, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), d.asphericity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1), d.spherocity_index, 1e-12);
    // Every atom is off any plane through the centre except the centre one.
    try testing.expect(d.pbf > 0.5);
}
