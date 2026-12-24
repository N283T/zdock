//! Building a molecule from atom and bond tables.
//!
//! This is the entry point for data that is already a graph: a chemical
//! component dictionary, the output of another program, a database row.
//! `build` checks the tables, and then runs the same perception as the file
//! readers: stereo from the 3D geometry when there is one, hydrogen removal,
//! sanitization and stereo clean-up.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");
const coord_stereo = @import("coord_stereo.zig");
const allene = @import("allene.zig");
const element = @import("element.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;
const Wedge = coord_stereo.Wedge;

pub const AtomSpec = struct {
    /// 0 for a dummy atom.
    atomic_num: u8,
    formal_charge: i8 = 0,
    /// Mass number, 0 when unspecified.
    isotope: u16 = 0,
    /// Hydrogens attached to this atom that are not rows of the atom table.
    hydrogens: u8 = 0,
};

pub const BondSpec = struct {
    begin: AtomIdx,
    end: AtomIdx,
    /// `.aromatic` is accepted and kekulized; `.dative` points from `begin`
    /// (donor) to `end` (acceptor).
    order: mol_mod.BondOrder = .single,
};

/// Where the hydrogens of the input are.
pub const HydrogenModel = enum {
    /// Hydrogens missing from normal valences are implied, as in SMILES
    /// outside brackets and in Molfiles.
    implicit,
    /// The tables list every hydrogen, as atoms or as `AtomSpec.hydrogens`.
    /// An atom short of its normal valence is a radical, not a place for
    /// more hydrogens. This is how the wwPDB Chemical Component Dictionary
    /// describes its components.
    complete,
};

pub const Diagnostic = struct {
    /// Offending row of the atom table.
    atom: ?AtomIdx = null,
    /// Offending row of the bond table for errors in the tables.
    bond: ?usize = null,
    message: []const u8 = "",
};

pub const Options = struct {
    /// One 3D position per atom. Tetrahedral and double-bond stereo are read
    /// from them; without coordinates the molecule has no stereo.
    coords: ?[]const Coord = null,
    /// The coordinates are a 2D drawing (z = 0): cis/trans is read from
    /// them, chirality is not.
    coords_2d: bool = false,
    /// Which atoms have a real position, when not all do. No stereo is read
    /// at an atom or double bond that would need an unknown position, and
    /// the molecule keeps no coordinates.
    coords_known: ?[]const bool = null,
    hydrogens: HydrogenModel = .implicit,
    /// Check valences and perceive aromaticity and stereo. Without it the
    /// molecule is the bare graph, with coordinates but without any stereo.
    sanitize: bool = true,
    /// Fold ordinary hydrogen atoms into hydrogen counts.
    remove_hs: bool = true,
    /// See `sanitize.Options.lenient`.
    lenient: bool = false,
    /// Receives, for each atom of the molecule, its row in the atom table.
    /// The rows of hydrogens that were folded away are absent. The caller
    /// owns the slice, allocated with the allocator given to `build`.
    rows: ?*[]AtomIdx = null,
    diagnostic: ?*Diagnostic = null,
};

pub const TableError = error{
    /// A bond names an atom that is not in the atom table.
    InvalidAtomIndex,
    /// A bond joins an atom to itself.
    SelfBond,
    /// Two rows of the bond table join the same pair of atoms.
    DuplicateBond,
    /// `Options.coords` or `Options.coords_known` does not have one entry
    /// per atom, or a position is not finite.
    InvalidCoordinates,
    /// An atomic number beyond the periodic table.
    UnknownElement,
};

pub const Error = TableError || sanitize_mod.SanitizeError;

pub fn sanitizeMessage(err: sanitize_mod.SanitizeError) []const u8 {
    return switch (err) {
        error.InvalidValence => "atom has more bonds than its valence allows",
        error.CannotKekulize => "aromatic system cannot be kekulized",
        error.AromaticOutsideRing => "aromatic atom or bond outside a ring",
        error.OutOfMemory => "out of memory",
    };
}

pub const PerceiveOptions = struct {
    remove_hs: bool = true,
    /// See `sanitize.Options.lenient`: nothing but memory can then fail.
    lenient: bool = false,
    /// Stereo marks of a drawing, one per bond: chirality is read from them
    /// when the coordinates are 2D, and wavy bonds switch stereo off.
    wedges: ?[]const Wedge = null,
    /// Which atoms have a real position; null when all do.
    coords_known: ?[]const bool = null,
    /// One entry per atom, kept in step when hydrogens are removed; see
    /// `hydrogens.removeHsTracked`.
    origin: ?[]AtomIdx = null,
    /// Hydrogen atoms that stay atoms, by index on entry; needs `origin`.
    keep_hs: ?[]const bool = null,
    /// Receives the offending atom, numbered as the molecule is at that
    /// point, and a message.
    atom: ?*?AtomIdx = null,
    message: ?*[]const u8 = null,
};

/// Runs perception on a bare graph: stereo from the drawing or the 3D
/// geometry, hydrogen removal, sanitization and stereo clean-up. Every reader
/// of a format with coordinates ends here.
pub fn perceive(allocator: Allocator, m: *Mol, options: PerceiveOptions) sanitize_mod.SanitizeError!void {
    // Stereo has to be read while the explicit hydrogens and the bonds drawn
    // to them are still there: a wedge often sits on the bond to a hydrogen,
    // and in 3D the hydrogen is the fourth corner of the tetrahedron.
    if (m.numAtoms() > 0 and m.coords != null) {
        // Not strict: this cannot fail.
        valence.update(m, false, null) catch unreachable;
        if (m.coords_3d) {
            coord_stereo.assignChiralTagsFrom3D(m, options.wedges);
        } else if (options.wedges) |w| {
            try coord_stereo.assignChiralTagsFromWedges(allocator, m, w);
        }
        if (options.wedges) |w| coord_stereo.assignAtropisomers(m, w);
        coord_stereo.assignBondStereoFromCoords(m, options.wedges);
        if (options.coords_known) |known| dropStereoAtUnknownPositions(m, known);
    }

    if (options.remove_hs) _ = try hydrogens.removeHsKeeping(m, options.origin, options.keep_hs);
    var sdiag: sanitize_mod.Diagnostic = .{};
    sanitize_mod.sanitizeWith(allocator, m, .{ .lenient = options.lenient }, &sdiag) catch |err| {
        if (options.atom) |a| a.* = sdiag.atom;
        if (options.message) |msg| msg.* = sanitizeMessage(err);
        return err;
    };
    try stereo.cleanup(allocator, m);
    // A hydrogen kept to carry a cis/trans mark that clean-up then removed.
    if (options.remove_hs) _ = try hydrogens.removeHsKeeping(m, options.origin, options.keep_hs);
}

fn knowsNeighbors(m: *const Mol, known: []const bool, atom: AtomIdx) bool {
    if (!known[atom]) return false;
    for (m.bondsOf(atom)) |bi| {
        if (!known[m.neighbor(atom, bi)]) return false;
    }
    return true;
}

/// Removes the stereo that was read from positions that are placeholders,
/// and then the coordinates themselves.
fn dropStereoAtUnknownPositions(m: *Mol, known: []const bool) void {
    for (m.atoms.items, 0..) |*a, i| {
        const atom: AtomIdx = @intCast(i);
        if (!knowsNeighbors(m, known, atom)) {
            a.chiral_tag = .none;
            a.nontet = .none;
        } else if (a.chiral_tag != .none) {
            // The mark of an allene centre is read from the substituents
            // of its terminals.
            if (allene.find(m, atom)) |axis| {
                if (!knowsNeighbors(m, known, axis.ends[0]) or !knowsNeighbors(m, known, axis.ends[1])) a.chiral_tag = .none;
            }
        }
    }
    for (m.bonds.items) |*b| {
        if (b.stereo == .none and b.atrop == .none) continue;
        if (!knowsNeighbors(m, known, b.begin) or !knowsNeighbors(m, known, b.end)) {
            b.stereo = .none;
            b.atrop = .none;
        }
    }
    m.clearCoords();
}

/// Builds a molecule owned by `allocator` from an atom and a bond table.
/// Atoms keep their table order unless hydrogens are removed, which closes
/// the gaps.
pub fn build(allocator: Allocator, atoms: []const AtomSpec, bonds: []const BondSpec, options: Options) Error!Mol {
    var m = Mol.init(allocator);
    errdefer m.deinit();

    for (atoms, 0..) |spec, i| {
        if (spec.atomic_num > element.max_atomic_num) {
            if (options.diagnostic) |d| d.* = .{ .atom = @intCast(i), .message = "atomic number beyond the periodic table" };
            return error.UnknownElement;
        }
        _ = try m.addAtom(.{
            .atomic_num = spec.atomic_num,
            .formal_charge = spec.formal_charge,
            .isotope = spec.isotope,
            .explicit_hs = spec.hydrogens,
            .no_implicit = options.hydrogens == .complete,
        });
    }
    for (bonds, 0..) |spec, i| {
        const problem: ?struct { TableError, []const u8 } =
            if (spec.begin >= atoms.len or spec.end >= atoms.len)
                .{ error.InvalidAtomIndex, "bond names an atom outside the atom table" }
            else if (spec.begin == spec.end)
                .{ error.SelfBond, "bond joins an atom to itself" }
            else if (m.bondBetween(spec.begin, spec.end) != null)
                .{ error.DuplicateBond, "two bonds join the same atoms" }
            else
                null;
        if (problem) |p| {
            if (options.diagnostic) |d| d.* = .{ .bond = i, .message = p[1] };
            return p[0];
        }
        _ = try m.addBond(spec.begin, spec.end, spec.order);
        if (spec.order == .aromatic) {
            m.atoms.items[spec.begin].is_aromatic = true;
            m.atoms.items[spec.end].is_aromatic = true;
        }
    }
    if (options.coords_known) |known| {
        if (known.len != atoms.len or options.coords == null) {
            if (options.diagnostic) |d| d.* = .{ .message = "coords_known needs coords and one entry per atom" };
            return error.InvalidCoordinates;
        }
    }
    var partial = false;
    if (options.coords_known) |known| {
        for (known) |k| partial = partial or !k;
    }
    if (options.coords) |coords| {
        var valid = coords.len == atoms.len;
        if (valid) {
            for (coords) |c| {
                for (c) |x| valid = valid and std.math.isFinite(x);
            }
        }
        if (!valid) {
            if (options.diagnostic) |d| d.* = .{ .message = "coordinates need one finite position per atom" };
            return error.InvalidCoordinates;
        }
        // Placeholder positions are of no use without the perception that
        // knows which they are.
        if (options.sanitize or !partial) try m.setCoords(coords, !options.coords_2d);
    }

    const origin = try allocator.alloc(AtomIdx, atoms.len);
    var origin_owned = true;
    defer if (origin_owned) allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);

    if (options.sanitize) {
        var atom: ?AtomIdx = null;
        var message: []const u8 = "";
        perceive(allocator, &m, .{
            .remove_hs = options.remove_hs,
            .lenient = options.lenient,
            .coords_known = if (partial) options.coords_known else null,
            .origin = origin,
            .atom = &atom,
            .message = &message,
        }) catch |err| {
            if (options.diagnostic) |d| d.* = .{ .atom = if (atom) |a| origin[a] else null, .message = message };
            return err;
        };
    }
    if (options.rows) |rows| {
        rows.* = try allocator.realloc(origin, m.numAtoms());
        origin_owned = false;
    }
    return m;
}

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

fn expectSmiles(expected: []const u8, atoms: []const AtomSpec, bonds: []const BondSpec, options: Options) !void {
    var m = try build(testing.allocator, atoms, bonds, options);
    defer m.deinit();
    const smiles = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings(expected, smiles);
}

test "implicit and complete hydrogens" {
    const atoms = [_]AtomSpec{ .{ .atomic_num = 6 }, .{ .atomic_num = 8 } };
    const bonds = [_]BondSpec{.{ .begin = 0, .end = 1 }};
    try expectSmiles("CO", &atoms, &bonds, .{});
    try expectSmiles("[C][O]", &atoms, &bonds, .{ .hydrogens = .complete });

    const with_counts = [_]AtomSpec{ .{ .atomic_num = 6, .hydrogens = 3 }, .{ .atomic_num = 8, .hydrogens = 1 } };
    try expectSmiles("CO", &with_counts, &bonds, .{ .hydrogens = .complete });
}

test "aromatic bond orders are kekulized and perceived again" {
    var atoms: [6]AtomSpec = undefined;
    var bonds: [6]BondSpec = undefined;
    for (0..6) |i| {
        atoms[i] = .{ .atomic_num = 6 };
        bonds[i] = .{ .begin = @intCast(i), .end = @intCast((i + 1) % 6), .order = .aromatic };
    }
    try expectSmiles("c1ccccc1", &atoms, &bonds, .{});
}

test "chirality from 3D coordinates with explicit hydrogens" {
    // L-alanine with all hydrogens, as a component dictionary lists it.
    const atoms = [_]AtomSpec{
        .{ .atomic_num = 7 }, .{ .atomic_num = 6 }, .{ .atomic_num = 6 }, .{ .atomic_num = 8 },
        .{ .atomic_num = 6 }, .{ .atomic_num = 8 }, .{ .atomic_num = 1 }, .{ .atomic_num = 1 },
        .{ .atomic_num = 1 }, .{ .atomic_num = 1 }, .{ .atomic_num = 1 }, .{ .atomic_num = 1 },
        .{ .atomic_num = 1 },
    };
    const bonds = [_]BondSpec{
        .{ .begin = 0, .end = 1 },                   .{ .begin = 0, .end = 6 },  .{ .begin = 0, .end = 7 },
        .{ .begin = 1, .end = 2 },                   .{ .begin = 1, .end = 4 },  .{ .begin = 1, .end = 8 },
        .{ .begin = 2, .end = 3, .order = .double }, .{ .begin = 2, .end = 5 },  .{ .begin = 4, .end = 9 },
        .{ .begin = 4, .end = 10 },                  .{ .begin = 4, .end = 11 }, .{ .begin = 5, .end = 12 },
    };
    // Ideal coordinates of ALA from the CCD.
    const coords = [_]Coord{
        .{ -0.966, 0.493, 1.500 },   .{ 0.257, 0.418, 0.692 },  .{ -0.094, 0.017, -0.716 },
        .{ -1.056, -0.682, -0.923 }, .{ 1.204, -0.620, 1.296 }, .{ 0.661, 0.439, -1.742 },
        .{ -1.383, -0.425, 1.482 },  .{ -0.676, 0.661, 2.452 }, .{ 0.746, 1.392, 0.682 },
        .{ 1.459, -0.330, 2.316 },   .{ 0.715, -1.594, 1.307 }, .{ 2.113, -0.676, 0.697 },
        .{ 0.435, 0.182, -2.647 },
    };
    try expectSmiles("C[C@H](N)C(=O)O", &atoms, &bonds, .{ .coords = &coords, .hydrogens = .complete });

    var mirrored = coords;
    for (&mirrored) |*c| c[0] = -c[0];
    try expectSmiles("C[C@@H](N)C(=O)O", &atoms, &bonds, .{ .coords = &mirrored, .hydrogens = .complete });
    try expectSmiles("CC(N)C(=O)O", &atoms, &bonds, .{ .hydrogens = .complete });

    // Without the position of the alpha hydrogen the centre cannot be read;
    // a hydrogen elsewhere does not matter.
    var known: [atoms.len]bool = @splat(true);
    known[12] = false;
    try expectSmiles("C[C@H](N)C(=O)O", &atoms, &bonds, .{ .coords = &coords, .coords_known = &known, .hydrogens = .complete });
    known[8] = false;
    try expectSmiles("CC(N)C(=O)O", &atoms, &bonds, .{ .coords = &coords, .coords_known = &known, .hydrogens = .complete });
}

test "ring atoms coordinating a metal carry no chirality" {
    // A cyclopentadienyl ring over a metal, every carbon bonded to it, with
    // one methyl group so that the ring atoms differ.
    var atoms: [7]AtomSpec = @splat(.{ .atomic_num = 6 });
    atoms[5] = .{ .atomic_num = 26, .formal_charge = 1 };
    atoms[0].formal_charge = -1;
    const h: [5]u8 = .{ 0, 1, 1, 1, 1 };
    for (h, 0..) |n, i| atoms[i].hydrogens = n;
    atoms[6].hydrogens = 3;
    const bonds = [_]BondSpec{
        .{ .begin = 0, .end = 1 }, .{ .begin = 1, .end = 2, .order = .double },
        .{ .begin = 2, .end = 3 }, .{ .begin = 3, .end = 4, .order = .double },
        .{ .begin = 4, .end = 0 }, .{ .begin = 0, .end = 6 },
        .{ .begin = 0, .end = 5 }, .{ .begin = 1, .end = 5 },
        .{ .begin = 2, .end = 5 }, .{ .begin = 3, .end = 5 },
        .{ .begin = 4, .end = 5 },
    };
    var coords: [7]Coord = undefined;
    for (0..5) |i| {
        const angle = @as(f64, @floatFromInt(i)) * 2.0 * std.math.pi / 5.0;
        coords[i] = .{ 1.2 * libm.cos(angle), 1.2 * libm.sin(angle), 0 };
    }
    coords[5] = .{ 0, 0, 1.7 };
    coords[6] = .{ 2.7, 0, 0 };
    var m = try build(testing.allocator, &atoms, &bonds, .{ .coords = &coords, .hydrogens = .complete });
    defer m.deinit();
    for (m.atoms.items[0..5]) |a| {
        try testing.expect(a.is_aromatic);
        try testing.expectEqual(mol_mod.ChiralTag.none, a.chiral_tag);
    }
}

test "errors in the tables" {
    const atoms = [_]AtomSpec{ .{ .atomic_num = 6 }, .{ .atomic_num = 6 } };
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidAtomIndex, build(testing.allocator, &atoms, &.{.{ .begin = 0, .end = 2 }}, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?usize, 0), diag.bond);
    try testing.expectError(error.SelfBond, build(testing.allocator, &atoms, &.{.{ .begin = 1, .end = 1 }}, .{}));
    try testing.expectError(error.DuplicateBond, build(testing.allocator, &atoms, &.{ .{ .begin = 0, .end = 1 }, .{ .begin = 1, .end = 0 } }, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?usize, 1), diag.bond);
    try testing.expectError(error.InvalidCoordinates, build(testing.allocator, &atoms, &.{}, .{ .coords = &.{.{ 0, 0, 0 }} }));

    const carbon = [_]AtomSpec{.{ .atomic_num = 6, .hydrogens = 5 }};
    try testing.expectError(error.InvalidValence, build(testing.allocator, &carbon, &.{}, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?AtomIdx, 0), diag.atom);

    try testing.expectError(error.UnknownElement, build(testing.allocator, &.{.{ .atomic_num = 200 }}, &.{}, .{}));
    try testing.expectError(error.InvalidCoordinates, build(testing.allocator, &atoms, &.{}, .{ .coords_known = &.{ true, true } }));

    // The offending atom is reported by its row, whatever was removed
    // before it: here two hydrogens precede the overvalent carbon.
    const late = [_]AtomSpec{ .{ .atomic_num = 1 }, .{ .atomic_num = 1 }, .{ .atomic_num = 8 }, .{ .atomic_num = 6, .hydrogens = 5 } };
    const late_bonds = [_]BondSpec{ .{ .begin = 0, .end = 2 }, .{ .begin = 1, .end = 2 } };
    try testing.expectError(error.InvalidValence, build(testing.allocator, &late, &late_bonds, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?AtomIdx, 3), diag.atom);
}

test "rows of the atoms that remain" {
    const atoms = [_]AtomSpec{ .{ .atomic_num = 1 }, .{ .atomic_num = 6 }, .{ .atomic_num = 1 }, .{ .atomic_num = 8 }, .{ .atomic_num = 1, .isotope = 2 } };
    const bonds = [_]BondSpec{ .{ .begin = 0, .end = 1 }, .{ .begin = 1, .end = 2 }, .{ .begin = 1, .end = 3 }, .{ .begin = 3, .end = 4 } };
    var rows: []AtomIdx = &.{};
    var m = try build(testing.allocator, &atoms, &bonds, .{ .rows = &rows });
    defer m.deinit();
    defer testing.allocator.free(rows);
    try testing.expectEqualSlices(AtomIdx, &.{ 1, 3, 4 }, rows);
}

test "no stereo is read from positions that are placeholders" {
    // cis-platin, square planar, with one chlorine at a placeholder
    // position: no square planar mark.
    const atoms = [_]AtomSpec{ .{ .atomic_num = 78 }, .{ .atomic_num = 17 }, .{ .atomic_num = 17 }, .{ .atomic_num = 7, .hydrogens = 3 }, .{ .atomic_num = 7, .hydrogens = 3 } };
    const bonds = [_]BondSpec{ .{ .begin = 0, .end = 1 }, .{ .begin = 0, .end = 2 }, .{ .begin = 0, .end = 3 }, .{ .begin = 0, .end = 4 } };
    const coords = [_]Coord{ .{ 0, 0, 0 }, .{ 2.3, 0, 0 }, .{ 0, 2.3, 0 }, .{ -2, 0, 0 }, .{ 0, -2, 0 } };
    var known: [5]bool = @splat(true);
    var m = try build(testing.allocator, &atoms, &bonds, .{ .coords = &coords, .coords_known = &known });
    defer m.deinit();
    try testing.expect(m.atoms.items[0].nontet.isSet());
    known[2] = false;
    var m2 = try build(testing.allocator, &atoms, &bonds, .{ .coords = &coords, .coords_known = &known });
    defer m2.deinit();
    try testing.expect(!m2.atoms.items[0].nontet.isSet());

    // An allene whose bromine has no real position.
    const a2 = [_]AtomSpec{ .{ .atomic_num = 9 }, .{ .atomic_num = 6 }, .{ .atomic_num = 17 }, .{ .atomic_num = 6 }, .{ .atomic_num = 6 }, .{ .atomic_num = 35 }, .{ .atomic_num = 53 } };
    const b2 = [_]BondSpec{ .{ .begin = 0, .end = 1 }, .{ .begin = 1, .end = 2 }, .{ .begin = 1, .end = 3, .order = .double }, .{ .begin = 3, .end = 4, .order = .double }, .{ .begin = 4, .end = 5 }, .{ .begin = 4, .end = 6 } };
    const c2 = [_]Coord{ .{ 1, 0, -2 }, .{ 0, 0, -1.3 }, .{ -1, 0, -2 }, .{ 0, 0, 0 }, .{ 0, 0, 1.3 }, .{ 0, 1, 2 }, .{ 0, -1, 2 } };
    try expectSmiles("FC(Cl)=[C@]=C(Br)I", &a2, &b2, .{ .coords = &c2 });
    var k2: [7]bool = @splat(true);
    k2[5] = false;
    try expectSmiles("FC(Cl)=C=C(Br)I", &a2, &b2, .{ .coords = &c2, .coords_known = &k2 });
}
