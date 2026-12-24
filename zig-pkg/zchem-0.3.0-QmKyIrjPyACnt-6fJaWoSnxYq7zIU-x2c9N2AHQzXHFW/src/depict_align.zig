//! Depictions that follow a reference: the 2D counterpart of RDKit's
//! `GenerateDepictionMatching2DStructure`, `AlignDepict` and
//! `StraightenDepiction`.
//!
//! - `generateMatching` lays a molecule out so that the atoms paired with
//!   the atoms of a reference depiction sit exactly at the reference
//!   coordinates and the rest is drawn around them (`depict.Options.fixed`).
//! - `alignDepiction` moves a finished depiction onto a reference with a
//!   rotation and translation (and a mirror image where that fits better).
//! - `straighten` rotates a depiction so that most bonds lie on multiples
//!   of 30 degrees.
//!
//! A series of molecules that share a scaffold is drawn in a consistent
//! orientation by giving every member the scaffold's depiction as the
//! reference (`matchStructure` finds the pairs).

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const depict = @import("depict.zig");
const query_mod = @import("query.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

/// An atom of the molecule being drawn and the reference atom it follows.
pub const Pair = struct { atom: AtomIdx, ref: AtomIdx };

pub const Error = Allocator.Error || error{
    /// The reference has no 2D coordinates.
    NoCoordinates,
    /// A pair names an atom the molecule or the reference does not have.
    BadPair,
};

pub const Options = struct {
    /// Bond length of the result, in the units of the coordinates. Null
    /// takes the mean length of the reference bonds between paired atoms.
    bond_length: ?f64 = null,
    /// Resolve collisions by flipping and rotating substituents.
    cleanup: bool = true,
};

fn reference(ref: *const Mol) Error![]const Coord {
    const coords = ref.coords orelse return error.NoCoordinates;
    if (ref.coords_3d) return error.NoCoordinates;
    return coords;
}

/// Mean length of the reference bonds with both ends paired; of all of its
/// bonds when there is none; 1.5 for a reference without bonds.
fn referenceBondLength(ref: *const Mol, coords: []const Coord, paired: []const bool) f64 {
    var total: f64 = 0;
    var n: f64 = 0;
    var total_all: f64 = 0;
    for (ref.bonds.items) |b| {
        const dx = coords[b.begin][0] - coords[b.end][0];
        const dy = coords[b.begin][1] - coords[b.end][1];
        const d = @sqrt(dx * dx + dy * dy);
        total_all += d;
        if (paired[b.begin] and paired[b.end]) {
            total += d;
            n += 1;
        }
    }
    if (n > 0 and total > 0) return total / n;
    if (ref.numBonds() > 0 and total_all > 0) return total_all / @as(f64, @floatFromInt(ref.numBonds()));
    return 1.5;
}

/// Sets the coordinates of `mol` so that every paired atom lies at the
/// coordinates of its reference atom and the rest of the molecule is laid out
/// around them (RDKit's `GenerateDepictionMatching2DStructure` with an
/// atom map). Fragments that contain no paired atom are placed beside the
/// drawing. Stereo marks are not changed.
pub fn generateMatching(allocator: Allocator, mol: *Mol, ref: *const Mol, pairs: []const Pair, options: Options) Error!depict.Report {
    const coords = try reference(ref);
    const paired = try allocator.alloc(bool, ref.numAtoms());
    defer allocator.free(paired);
    @memset(paired, false);
    const fixed = try allocator.alloc(depict.FixedAtom, pairs.len);
    defer allocator.free(fixed);
    for (pairs, fixed) |pair, *f| {
        if (pair.atom >= mol.numAtoms() or pair.ref >= ref.numAtoms()) return error.BadPair;
        paired[pair.ref] = true;
        f.* = .{ .atom = pair.atom, .x = coords[pair.ref][0], .y = coords[pair.ref][1] };
    }
    return depict.compute2DCoords(allocator, mol, .{
        .bond_length = options.bond_length orelse referenceBondLength(ref, coords, paired),
        .cleanup = options.cleanup,
        .fixed = fixed,
    });
}

/// Pairs the atoms of `ref` with those of the first place it occurs in
/// `mol` as a substructure (the reference read as a pattern, without
/// chirality). The slice is owned by the caller; null when `ref` does not
/// occur.
pub fn matchStructure(allocator: Allocator, mol: *Mol, ref: *const Mol) Allocator.Error!?[]Pair {
    var query = try query_mod.fromMol(allocator, ref);
    defer query.deinit();
    return matchQuery(allocator, mol, &query);
}

/// As `matchStructure` for a pattern: query atom `i` is paired with the
/// reference atom `i`.
pub fn matchQuery(allocator: Allocator, mol: *Mol, query: *const query_mod.Query) Allocator.Error!?[]Pair {
    const found = try substructure.firstMatch(allocator, mol, query, .{}) orelse return null;
    defer allocator.free(found);
    const pairs = try allocator.alloc(Pair, found.len);
    for (found, pairs, 0..) |atom, *p, i| p.* = .{ .atom = atom, .ref = @intCast(i) };
    return pairs;
}

/// Draws `mol` with the depiction of `ref` for the part they share; false,
/// with the molecule unchanged, when `ref` is not a substructure of it.
pub fn generateMatchingStructure(allocator: Allocator, mol: *Mol, ref: *const Mol, options: Options) Error!bool {
    const pairs = try matchStructure(allocator, mol, ref) orelse return false;
    defer allocator.free(pairs);
    _ = try generateMatching(allocator, mol, ref, pairs, options);
    return true;
}

pub const AlignOptions = struct {
    /// Allow a mirror image of the depiction. Stereo is read from the
    /// geometry together with the wedges drawn from it, so mirroring a
    /// depiction does not change the molecule.
    allow_mirror: bool = true,
};

/// Moves the coordinates of `mol` (a finished depiction) onto the paired
/// atoms of `ref` with a rotation, a translation and, where that fits
/// better, a mirror image. Returns the RMS distance of the pairs afterwards,
/// in coordinate units (RDKit's `AlignDepict`).
pub fn alignDepiction(allocator: Allocator, mol: *Mol, ref: *const Mol, pairs: []const Pair, options: AlignOptions) Error!f64 {
    const rc = try reference(ref);
    const pc = mol.coords orelse return error.NoCoordinates;
    if (pairs.len == 0) return 0;
    const from = try allocator.alloc([2]f64, pairs.len);
    defer allocator.free(from);
    const to = try allocator.alloc([2]f64, pairs.len);
    defer allocator.free(to);
    for (pairs, from, to) |pair, *f, *t| {
        if (pair.atom >= pc.len or pair.ref >= rc.len) return error.BadPair;
        f.* = .{ pc[pair.atom][0], pc[pair.atom][1] };
        t.* = .{ rc[pair.ref][0], rc[pair.ref][1] };
    }
    const fit = depict.fitRigid(from, to, options.allow_mirror);
    for (pc) |*c| {
        const q = fit.apply(.{ c[0], c[1] });
        c.* = .{ q[0], q[1], 0 };
    }
    mol.coords_3d = false;
    return fit.rms;
}

/// Rotates a 2D depiction about its centre so that the bonds lie as close as
/// possible to multiples of 30 degrees from the x axis, by the smallest
/// rotation that does it (RDKit's `StraightenDepiction`). Returns the angle
/// turned through, in radians; zero for a molecule without bonds or
/// coordinates.
pub fn straighten(mol: *Mol) f64 {
    const coords = mol.coords orelse return 0;
    if (mol.coords_3d or mol.numBonds() == 0) return 0;
    // Bond directions are modulo 180 degrees and the target repeats every
    // 30: average e^(i 12 theta).
    var sx: f64 = 0;
    var sy: f64 = 0;
    for (mol.bonds.items) |b| {
        const dx = coords[b.end][0] - coords[b.begin][0];
        const dy = coords[b.end][1] - coords[b.begin][1];
        if (dx * dx + dy * dy < 1e-12) continue;
        const theta = std.math.atan2(dy, dx);
        sx += libm.cos(12 * theta);
        sy += libm.sin(12 * theta);
    }
    if (sx * sx + sy * sy < 1e-9) return 0;
    // Rotating by `a` adds 12a to the phase; bring it to zero.
    var angle = -std.math.atan2(sy, sx) / 12.0;
    const period: f64 = std.math.pi / 6.0;
    angle = @mod(angle + period / 2, period) - period / 2;
    var cx: f64 = 0;
    var cy: f64 = 0;
    for (coords) |c| {
        cx += c[0];
        cy += c[1];
    }
    const n: f64 = @floatFromInt(coords.len);
    cx /= n;
    cy /= n;
    const cs = libm.cos(angle);
    const sn = libm.sin(angle);
    for (coords) |*c| {
        const x = c[0] - cx;
        const y = c[1] - cy;
        c.* = .{ cx + cs * x - sn * y, cy + sn * x + cs * y, c[2] };
    }
    return angle;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn parse(smiles: []const u8) !Mol {
    return root.parseSmiles(testing.allocator, smiles, .{});
}

fn checkPairs(mol: *const Mol, ref: *const Mol, pairs: []const Pair) !void {
    for (pairs) |p| {
        try testing.expectApproxEqAbs(ref.coords.?[p.ref][0], mol.coords.?[p.atom][0], 1e-9);
        try testing.expectApproxEqAbs(ref.coords.?[p.ref][1], mol.coords.?[p.atom][1], 1e-9);
    }
}

/// Sets every position to `(a x - b y + dx, b x + a y... )`: a matrix with
/// rows `(a, -b)`... written out in `transform`.
fn transform(m: *Mol, a: f64, b: f64, dx: f64, dy: f64) void {
    for (m.coords.?) |*c| {
        const x = c[0];
        const y = c[1];
        // For `a` negative the map is a mirror image: rows (a, b) and (b, -a)
        // would be a reflection; the sign of `a` selects it.
        if (a >= 0) {
            c.* = .{ a * x - b * y + dx, b * x + a * y + dy, 0 };
        } else {
            c.* = .{ a * x + b * y + dx, b * x - a * y + dy, 0 };
        }
    }
}

/// Mean distance of bond directions from the 30 degree grid, in radians.
fn gridError(m: *const Mol) f64 {
    const c = m.coords.?;
    var total: f64 = 0;
    for (m.bonds.items) |b| {
        const theta = std.math.atan2(c[b.end][1] - c[b.begin][1], c[b.end][0] - c[b.begin][0]);
        const k = theta / (std.math.pi / 6.0);
        total += @abs(k - @round(k));
    }
    return total / @as(f64, @floatFromInt(m.numBonds()));
}

fn minDistance(m: *const Mol) f64 {
    var best: f64 = std.math.inf(f64);
    const c = m.coords.?;
    for (0..c.len) |i| {
        for (i + 1..c.len) |j| {
            best = @min(best, @sqrt((c[i][0] - c[j][0]) * (c[i][0] - c[j][0]) + (c[i][1] - c[j][1]) * (c[i][1] - c[j][1])));
        }
    }
    return best;
}

test "a molecule drawn on a scaffold keeps the scaffold's coordinates" {
    var ref = try parse("c1ccc2ccccc2c1");
    defer ref.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &ref, .{});
    // Rotate the reference so that nothing is at the default orientation.
    transform(&ref, 0.6, 0.8, 3, -2);

    const smiles = [_][]const u8{
        "Cc1ccc2ccccc2c1",
        "CC(C)(C)c1cccc2ccccc12",
        "O=C(O)c1ccc2ccccc2c1C[C@H](N)C(=O)O",
        "Nc1ccc2cc(OC)ccc2c1.[Na+].[Cl-]",
        "c1ccc2c(c1)CCC2c1ccc2ccccc2c1",
    };
    for (smiles) |smi| {
        var m = try parse(smi);
        defer m.deinit();
        const pairs = try matchStructure(testing.allocator, &m, &ref) orelse return error.TestUnexpectedResult;
        defer testing.allocator.free(pairs);
        const report = try generateMatching(testing.allocator, &m, &ref, pairs, .{});
        try testing.expectEqual(@as(usize, 0), report.undrawn_double_bonds);
        try checkPairs(&m, &ref, pairs);
        try testing.expect(minDistance(&m) > 0.4 * 1.4);
    }
}

test "a ring system partly in the scaffold is fitted to it" {
    var ref = try parse("c1ccccc1");
    defer ref.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &ref, .{});
    var m = try parse("c1ccc2ccccc2c1");
    defer m.deinit();
    try testing.expect(try generateMatchingStructure(testing.allocator, &m, &ref, .{}));
    var other = try parse("CCO");
    defer other.deinit();
    try testing.expect(!try generateMatchingStructure(testing.allocator, &other, &ref, .{}));
}

test "alignment of a finished depiction onto a reference" {
    var ref = try parse("CC(=O)Nc1ccccc1");
    defer ref.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &ref, .{});
    var m = try parse("CC(=O)Nc1ccccc1");
    defer m.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &m, .{});
    // Turn and mirror the probe.
    transform(&m, -0.5, 0.8660254037844386, 4, 0); // a turn and a mirror image
    var pairs: [10]Pair = undefined;
    for (&pairs, 0..) |*p, i| p.* = .{ .atom = @intCast(i), .ref = @intCast(i) };
    const rms = try alignDepiction(testing.allocator, &m, &ref, &pairs, .{});
    try testing.expectApproxEqAbs(@as(f64, 0), rms, 1e-9);
    try checkPairs(&m, &ref, &pairs);
    // Without mirroring the fit cannot be exact.
    transform(&m, -1, 0, 0, 0);
    const rigid = try alignDepiction(testing.allocator, &m, &ref, &pairs, .{ .allow_mirror = false });
    try testing.expect(rigid > 0.1);
}

test "straightening puts bonds on multiples of 30 degrees" {
    var m = try parse("CCCCc1ccccc1O");
    defer m.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &m, .{});
    const before = gridError(&m);
    const turned = straighten(&m);
    try testing.expect(@abs(turned) <= std.math.pi / 12.0 + 1e-9);
    try testing.expect(gridError(&m) <= before + 1e-9);
    // Straight already: nothing to do.
    try testing.expectApproxEqAbs(@as(f64, 0), straighten(&m), 1e-9);

    var ring = try parse("c1ccccc1");
    defer ring.deinit();
    _ = try depict.compute2DCoords(testing.allocator, &ring, .{});
    transform(&ring, 0.9659258262890683, 0.25881904510252074, 1, 1); // turned by 15 degrees
    _ = straighten(&ring);
    try testing.expect(gridError(&ring) < 1e-3);
}
