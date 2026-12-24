//! BCUT2D descriptors (`Code/GraphMol/Descriptors/BCUT.cpp`, after Burden
//! and Pearlman and Smith): the highest and lowest eigenvalue of a Burden
//! matrix whose diagonal holds an atomic property.
//!
//! The matrix has 0.001 off the diagonal for atoms that are not bonded and
//! 1/sqrt(bond order) for bonded ones (aromatic: 1/sqrt(1.5)). The four
//! properties are the atomic mass, the Gasteiger charge and Crippen's logP
//! and molar refractivity contributions. RDKit raises for bonds that are
//! not single, double, triple or aromatic; so does this (`UnsupportedBond`).
//!
//! The result is in RDKit's order: mass high and low, charge high and low,
//! logP high and low, molar refractivity high and low.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const crippen = @import("crippen.zig");
const gasteiger = @import("gasteiger.zig");
const descriptors = @import("descriptors.zig");
const hydrogens = @import("hydrogens.zig");
const eigen = @import("mordred/eigen.zig");

const Mol = mol_mod.Mol;

pub const Error = Allocator.Error || error{ UnsupportedBond, NoConvergence };

/// `BCUT2D` names, in the order of the values `calc` returns.
pub const names = [8][]const u8{
    "BCUT2D_MWHI",   "BCUT2D_MWLOW",
    "BCUT2D_CHGHI",  "BCUT2D_CHGLO",
    "BCUT2D_LOGPHI", "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI",   "BCUT2D_MRLOW",
};

fn bondScore(order: mol_mod.BondOrder) Error!f64 {
    return switch (order) {
        .aromatic => 0.8164965809277261, // 1/sqrt(1.5)
        .single => 1.0,
        .double => 0.7071067811865475, // 1/sqrt(2.0)
        .triple => 0.5773502691896258, // 1/sqrt(3)
        else => error.UnsupportedBond,
    };
}

/// Highest and lowest eigenvalue of the Burden matrix with `diagonal` as its
/// diagonal; `matrix` holds the off-diagonal part and is used as scratch.
fn extremeEigenvalues(allocator: Allocator, burden: []const f64, diagonal: []const f64, matrix: []f64, w: []f64) Error![2]f64 {
    const n = diagonal.len;
    @memcpy(matrix, burden);
    for (diagonal, 0..) |d, i| matrix[i * n + i] = d;
    try eigen.symmetric(allocator, matrix, n, w, false);
    return .{ w[n - 1], w[0] };
}

/// The eight BCUT2D values of a sanitized molecule. Hydrogen atoms in the
/// graph are removed first, as RDKit does. NaN if an atom has no Gasteiger
/// parameters (metals, noble gases, dummy atoms), as in RDKit.
pub fn calc(allocator: Allocator, crippen_model: *const crippen.Model, input: *Mol) Error![8]f64 {
    var has_h = false;
    for (input.atoms.items) |a| has_h = has_h or a.atomic_num == 1;
    if (!has_h) return calcHeavy(allocator, crippen_model, input);
    // `removeAllHs`: also the hydrogens `removeHs` keeps for what they say
    // about the molecule (isotope, charge, map number, the geometry of a
    // double bond). None of that matters for the Burden matrix.
    var copy = try input.clone(allocator);
    defer copy.deinit();
    for (copy.atoms.items) |*a| {
        if (a.atomic_num != 1) continue;
        a.isotope = 0;
        a.formal_charge = 0;
        a.atom_map = 0;
    }
    for (copy.bonds.items) |*b| b.stereo = .none;
    try hydrogens.removeHs(&copy);
    // What it still keeps (H2, a lone hydrogen atom, bridging hydrogens) goes
    // too.
    var heavy = try withoutHydrogenAtoms(allocator, &copy);
    defer heavy.deinit();
    return calcHeavy(allocator, crippen_model, &heavy);
}

/// A copy of `mol` without its hydrogen atoms; their bonds go with them.
fn withoutHydrogenAtoms(allocator: Allocator, mol: *const Mol) Allocator.Error!Mol {
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(mol_mod.AtomIdx, mol.numAtoms());
    defer allocator.free(map);
    for (mol.atoms.items, map) |a, *m| m.* = if (a.atomic_num == 1) mol_mod.removed_atom else try out.addAtom(a);
    for (mol.bonds.items) |b| {
        if (map[b.begin] == mol_mod.removed_atom or map[b.end] == mol_mod.removed_atom) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        var kept = b;
        kept.begin = map[b.begin];
        kept.end = map[b.end];
        out.bonds.items[nb] = kept;
    }
    return out;
}

fn calcHeavy(allocator: Allocator, crippen_model: *const crippen.Model, mol: *Mol) Error![8]f64 {
    const n: usize = mol.numAtoms();
    if (n == 0) return @as([8]f64, @splat(0));
    // RDKit computes the charges with `throwOnParamFailure`: an atom without
    // Gasteiger parameters makes every value NaN (`CalcMolDescriptors`
    // catches the exception), also a lone atom, whose charge needs none.
    if (!try gasteiger.hasAllParams(allocator, mol)) return @as([8]f64, @splat(std.math.nan(f64)));

    const burden = try allocator.alloc(f64, n * n);
    defer allocator.free(burden);
    @memset(burden, 0.001);
    for (mol.bonds.items) |b| {
        const score = try bondScore(b.order);
        burden[b.begin * n + b.end] = score;
        burden[b.end * n + b.begin] = score;
    }

    const props = try allocator.alloc(f64, 4 * n);
    defer allocator.free(props);
    const mass = props[0..n];
    const logp = props[n .. 2 * n];
    const mr = props[2 * n .. 3 * n];
    for (mol.atoms.items, mass) |a, *m| m.* = descriptors.atomMass(a);
    try crippen_model.atomContribs(allocator, mol, logp, mr);
    const charges = try gasteiger.charges(allocator, mol);
    defer allocator.free(charges);

    const matrix = try allocator.alloc(f64, n * n);
    defer allocator.free(matrix);
    const w = try allocator.alloc(f64, n);
    defer allocator.free(w);

    var out: [8]f64 = undefined;
    const diagonals = [4][]const f64{ mass, charges, logp, mr };
    for (diagonals, 0..) |d, k| {
        const hi_lo = try extremeEigenvalues(allocator, burden, d, matrix, w);
        out[2 * k] = hi_lo[0];
        out[2 * k + 1] = hi_lo[1];
    }
    return out;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "BCUT2D of ethanol is ordered" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    var m = try parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    const v = try calc(testing.allocator, &model, &m);
    for (0..4) |k| try testing.expect(v[2 * k] >= v[2 * k + 1]);
}

test "BCUT2D is NaN when an atom has no Gasteiger parameters" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    // RDKit 2026.09.2 `CalcMolDescriptors`: NaN for these, numbers for the
    // others ([H][H] has no atom left: zeros).
    for ([_][]const u8{ "[Fe]", "C[Fe]", "[He]", "[Na+].[Cl-]", "*", "[U+6]" }) |smiles| {
        var m = try parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        const v = try calc(testing.allocator, &model, &m);
        for (v) |x| try testing.expect(std.math.isNan(x));
    }
    var h2 = try parseSmiles(testing.allocator, "[H][H]", .{});
    defer h2.deinit();
    for (try calc(testing.allocator, &model, &h2)) |x| try testing.expectEqual(@as(f64, 0), x);
    var methane = try parseSmiles(testing.allocator, "C", .{});
    defer methane.deinit();
    const v = try calc(testing.allocator, &model, &methane);
    try testing.expectApproxEqAbs(12.011, v[0], 1e-9);
    try testing.expectApproxEqAbs(-0.07755789119307553, v[2], 1e-12);
}
