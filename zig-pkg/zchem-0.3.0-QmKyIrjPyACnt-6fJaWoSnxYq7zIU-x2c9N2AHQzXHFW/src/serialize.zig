//! Compact binary form of a molecule.
//!
//! `write` stores everything a `Mol` holds, including what perception
//! derived (aromaticity, valences, stereo), so `read` gives back a molecule
//! that is ready to use without parsing or sanitizing again. It is meant for
//! storage and transport between programs that both use zchem: a database
//! column, a cache, a message.
//!
//! `read` checks that the bytes describe a well-formed graph (every index in
//! range, no self or duplicate bonds, consistent neighbour lists) and
//! rejects anything else, so corrupted data cannot cause out-of-bounds
//! access. It does not check the chemistry: bytes that were not produced by
//! `write` from a sanitized molecule can describe a molecule that the rest
//! of the library does not expect. Do not feed it untrusted input; exchange
//! SMILES or Molfiles with other parties instead.
//!
//! Layout (little-endian), version 1:
//!
//! ```text
//! "ZM"  magic
//! u8    version (1)
//! u8    flags: 1 coordinates, 2 coordinates are 3D, 4 atom maps,
//!              8 neighbour lists, 16 indices are u32 (else u16),
//!              32 stereo groups, 64 atropisomers, 128 non-tetrahedral
//!              stereo
//! u32   number of atoms
//! u32   number of bonds
//! atoms, 9 bytes each:
//!   u8 atomic number, i8 formal charge, u16 isotope, u8 explicit hydrogens,
//!   u8 bits (1 no implicit, 2 aromatic, 4|8 chiral tag, 16|32|64
//!   warnings: over valence, not kekulized, aromatic outside a ring), u8
//!   radical electrons, i8 explicit valence, i8 implicit hydrogens
//! bonds:
//!   idx begin, idx end,
//!   u16 bits (0-3 order, 4 aromatic, 5-6 direction, 7-8 stereo),
//!   idx idx stereo reference atoms, only when stereo is set
//! u32 per atom: atom map numbers, when flagged
//! per atom: idx degree, idx per bond, when flagged; otherwise each atom's
//!   bonds are in increasing index order
//! 3 f64 per atom: coordinates, when flagged
//! stereo groups, when flagged:
//!   idx number of groups, then per group: u8 kind (0 absolute, 1 or,
//!   2 and), u32 id, idx number of atoms, idx per atom
//! atropisomer marks, when flagged:
//!   idx number of marked bonds, then per bond: idx bond, u8 mark (1 cw,
//!   2 ccw; `Bond.atrop`)
//! non-tetrahedral marks, when flagged:
//!   idx number of marked atoms, then per atom: idx atom, u8 shape (1
//!   square planar, 2 trigonal bipyramidal, 3 octahedral), u8 permutation
//!   number (`Atom.nontet`)
//! ```
//!
//! Flag 32 was added after the first release of version 1. A molecule
//! without stereo groups is written exactly as before, and bytes with the
//! flag are rejected by older readers (an unknown flag) instead of being
//! misread. Flag 64 (atropisomers) was added the same way: molecules
//! without atropisomer marks serialize to the same bytes as before, and so
//! was flag 128 (non-tetrahedral stereo). The warning bits of an atom
//! (`mol.AtomWarnings`, from lenient sanitization) came later still: they
//! are 0 for a molecule a strict sanitization accepts.

const std = @import("std");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const mol_mod = @import("mol.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const Bond = mol_mod.Bond;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const magic = "ZM";
pub const version: u8 = 1;

const Flags = packed struct(u8) {
    coords: bool = false,
    coords_3d: bool = false,
    atom_maps: bool = false,
    adjacency: bool = false,
    wide: bool = false,
    stereo_groups: bool = false,
    atropisomers: bool = false,
    nontetrahedral: bool = false,
};

const AtomBits = packed struct(u8) {
    no_implicit: bool,
    is_aromatic: bool,
    chiral_tag: u2,
    over_valence: bool = false,
    not_kekulized: bool = false,
    aromatic_outside_ring: bool = false,
    _reserved: u1 = 0,
};

const BondBits = packed struct(u16) {
    order: u4,
    is_aromatic: bool,
    dir: u2,
    stereo: u2,
    _reserved: u7 = 0,
};

const header_len = 12;
/// More hydrogens (or unpaired electrons) on one atom than a molecule has;
/// small enough that explicit and implicit hydrogens add up in a `u8`.
const max_hydrogens = 127;
const atom_len = 9;

pub const ReadError = error{
    /// Not a serialized molecule, or one written by a newer version.
    InvalidFormat,
    /// The header is fine but the content is truncated or inconsistent.
    Corrupt,
} || Allocator.Error;

/// Whether the bytes start like a serialized molecule of a known version.
pub fn isSerialized(bytes: []const u8) bool {
    return bytes.len >= header_len and std.mem.eql(u8, bytes[0..2], magic) and bytes[2] == version;
}

/// Serializes the molecule. The caller owns the returned bytes.
pub fn write(allocator: Allocator, mol: *const Mol) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try writeTo(allocator, &out, mol);
    return out.toOwnedSlice(allocator);
}

/// Appends the serialized molecule to `out`.
pub fn writeTo(allocator: Allocator, out: *std.ArrayList(u8), mol: *const Mol) Allocator.Error!void {
    const atoms = mol.atoms.items;
    const bonds = mol.bonds.items;

    var flags: Flags = .{};
    flags.wide = atoms.len > std.math.maxInt(u16) or bonds.len > std.math.maxInt(u16);
    flags.coords = mol.coords != null;
    flags.coords_3d = mol.coords != null and mol.coords_3d;
    flags.stereo_groups = mol.stereo_groups.items.len != 0;
    var n_atrop: usize = 0;
    for (bonds) |b| n_atrop += @intFromBool(b.atrop != .none);
    flags.atropisomers = n_atrop != 0;
    var n_nontet: usize = 0;
    for (atoms) |a| n_nontet += @intFromBool(a.nontet.shape != .none);
    flags.nontetrahedral = n_nontet != 0;
    for (atoms) |a| {
        if (a.atom_map != 0) flags.atom_maps = true;
    }
    for (mol.adjacency.items) |list| {
        if (!std.sort.isSorted(BondIdx, list.items, {}, std.sort.asc(BondIdx))) flags.adjacency = true;
    }

    const idx_len: usize = if (flags.wide) 4 else 2;
    var size: usize = header_len + atoms.len * atom_len + bonds.len * (2 * idx_len + 2);
    for (bonds) |b| {
        if (b.stereo != .none) size += 2 * idx_len;
    }
    if (flags.atom_maps) size += atoms.len * 4;
    if (flags.adjacency) size += (atoms.len + 2 * bonds.len) * idx_len;
    if (flags.coords) size += atoms.len * 24;
    if (flags.stereo_groups) {
        size += idx_len;
        for (mol.stereo_groups.items) |g| size += 5 + idx_len * (1 + g.atoms.len);
    }
    if (flags.atropisomers) size += idx_len + n_atrop * (idx_len + 1);
    if (flags.nontetrahedral) size += idx_len + n_nontet * (idx_len + 2);
    try out.ensureUnusedCapacity(allocator, size);

    var w: Writer = .{ .out = out, .wide = flags.wide };
    out.appendSliceAssumeCapacity(magic);
    w.byte(version);
    w.byte(@bitCast(flags));
    w.int(u32, @intCast(atoms.len));
    w.int(u32, @intCast(bonds.len));

    for (atoms) |a| {
        w.byte(a.atomic_num);
        w.byte(@bitCast(a.formal_charge));
        w.int(u16, a.isotope);
        w.byte(a.explicit_hs);
        w.byte(@bitCast(AtomBits{
            .no_implicit = a.no_implicit,
            .is_aromatic = a.is_aromatic,
            .chiral_tag = @backingInt(a.chiral_tag),
            .over_valence = a.warnings.over_valence,
            .not_kekulized = a.warnings.not_kekulized,
            .aromatic_outside_ring = a.warnings.aromatic_outside_ring,
        }));
        w.byte(a.radical_electrons);
        w.byte(@bitCast(a.explicit_valence));
        w.byte(@bitCast(a.implicit_hs));
    }
    for (bonds) |b| {
        w.idx(b.begin);
        w.idx(b.end);
        w.int(u16, @bitCast(BondBits{
            .order = @backingInt(b.order),
            .is_aromatic = b.is_aromatic,
            .dir = @backingInt(b.dir),
            .stereo = @backingInt(b.stereo),
        }));
        if (b.stereo != .none) {
            w.idx(b.stereo_atoms[0]);
            w.idx(b.stereo_atoms[1]);
        }
    }
    if (flags.atom_maps) {
        for (atoms) |a| w.int(u32, a.atom_map);
    }
    if (flags.adjacency) {
        for (mol.adjacency.items) |list| {
            w.idx(@intCast(list.items.len));
            for (list.items) |bi| w.idx(bi);
        }
    }
    if (mol.coords) |coords| {
        for (coords) |c| {
            for (c) |x| w.int(u64, @bitCast(x));
        }
    }
    if (flags.stereo_groups) {
        w.idx(@intCast(mol.stereo_groups.items.len));
        for (mol.stereo_groups.items) |g| {
            w.byte(@backingInt(g.kind));
            w.int(u32, g.id);
            w.idx(@intCast(g.atoms.len));
            for (g.atoms) |a| w.idx(a);
        }
    }
    if (flags.atropisomers) {
        w.idx(@intCast(n_atrop));
        for (bonds, 0..) |b, i| {
            if (b.atrop == .none) continue;
            w.idx(@intCast(i));
            w.byte(@backingInt(b.atrop));
        }
    }
    if (flags.nontetrahedral) {
        w.idx(@intCast(n_nontet));
        for (atoms, 0..) |a, i| {
            if (a.nontet.shape == .none) continue;
            w.idx(@intCast(i));
            w.byte(@backingInt(a.nontet.shape));
            w.byte(a.nontet.perm);
        }
    }
}

const Writer = struct {
    out: *std.ArrayList(u8),
    wide: bool,

    fn byte(self: *Writer, value: u8) void {
        self.out.appendAssumeCapacity(value);
    }

    fn int(self: *Writer, comptime T: type, value: T) void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, value, .little);
        self.out.appendSliceAssumeCapacity(&buf);
    }

    fn idx(self: *Writer, value: u32) void {
        if (self.wide) self.int(u32, value) else self.int(u16, @intCast(value));
    }
};

const Reader = struct {
    bytes: []const u8,
    pos: usize = 0,
    wide: bool = false,

    fn take(self: *Reader, n: usize) error{Corrupt}![]const u8 {
        if (self.bytes.len - self.pos < n) return error.Corrupt;
        defer self.pos += n;
        return self.bytes[self.pos..][0..n];
    }

    fn byte(self: *Reader) error{Corrupt}!u8 {
        return (try self.take(1))[0];
    }

    fn int(self: *Reader, comptime T: type) error{Corrupt}!T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn idx(self: *Reader) error{Corrupt}!u32 {
        if (self.wide) return self.int(u32);
        return try self.int(u16);
    }
};

fn enumFromInt(comptime E: type, value: anytype) error{Corrupt}!E {
    return std.enums.fromInt(E, value) orelse error.Corrupt;
}

/// Reads a molecule written by `write`. The molecule is owned by
/// `allocator`.
pub fn read(allocator: Allocator, bytes: []const u8) ReadError!Mol {
    if (!isSerialized(bytes)) return error.InvalidFormat;
    const flags: Flags = @bitCast(bytes[3]);
    var r: Reader = .{ .bytes = bytes, .pos = 4, .wide = flags.wide };
    const n_atoms = try r.int(u32);
    const n_bonds = try r.int(u32);
    const idx_len: usize = if (flags.wide) 4 else 2;
    // Before allocating anything: the counts must fit in what is there.
    const least = @as(u64, n_atoms) * atom_len + @as(u64, n_bonds) * (2 * idx_len + 2);
    if (least > bytes.len - r.pos) return error.Corrupt;

    var mol = Mol.init(allocator);
    errdefer mol.deinit();
    try mol.atoms.ensureTotalCapacity(allocator, n_atoms);
    try mol.bonds.ensureTotalCapacity(allocator, n_bonds);
    try mol.adjacency.ensureTotalCapacity(allocator, n_atoms);

    for (0..n_atoms) |_| {
        const raw = try r.take(atom_len);
        const bits: AtomBits = @bitCast(raw[5]);
        if (bits._reserved != 0) return error.Corrupt;
        // Values no molecule has, and that code indexing tables by element
        // or adding up hydrogens does not expect.
        const explicit_valence: i8 = @bitCast(raw[7]);
        const implicit_hs: i8 = @bitCast(raw[8]);
        if (raw[0] > element.max_atomic_num or raw[4] > max_hydrogens or raw[6] > max_hydrogens) return error.Corrupt;
        if (explicit_valence < -1 or implicit_hs < -1 or implicit_hs > max_hydrogens) return error.Corrupt;
        mol.atoms.appendAssumeCapacity(.{
            .atomic_num = raw[0],
            .formal_charge = @bitCast(raw[1]),
            .isotope = std.mem.readInt(u16, raw[2..4], .little),
            .explicit_hs = raw[4],
            .no_implicit = bits.no_implicit,
            .is_aromatic = bits.is_aromatic,
            .chiral_tag = try enumFromInt(mol_mod.ChiralTag, bits.chiral_tag),
            .radical_electrons = raw[6],
            .explicit_valence = @bitCast(raw[7]),
            .implicit_hs = @bitCast(raw[8]),
            .warnings = .{
                .over_valence = bits.over_valence,
                .not_kekulized = bits.not_kekulized,
                .aromatic_outside_ring = bits.aromatic_outside_ring,
            },
        });
        mol.adjacency.appendAssumeCapacity(.empty);
    }

    // Degrees first, so each neighbour list is allocated once.
    const degrees = try allocator.alloc(u32, n_atoms);
    defer allocator.free(degrees);
    @memset(degrees, 0);
    for (0..n_bonds) |_| {
        const begin = try r.idx();
        const end = try r.idx();
        const bits: BondBits = @bitCast(try r.int(u16));
        if (begin >= n_atoms or end >= n_atoms or begin == end or bits._reserved != 0) return error.Corrupt;
        var bond: Bond = .{
            .begin = begin,
            .end = end,
            .order = try enumFromInt(mol_mod.BondOrder, bits.order),
            .is_aromatic = bits.is_aromatic,
            .dir = try enumFromInt(mol_mod.BondDir, bits.dir),
            .stereo = try enumFromInt(mol_mod.BondStereo, bits.stereo),
        };
        if (bond.stereo != .none) {
            bond.stereo_atoms = .{ try r.idx(), try r.idx() };
            if (bond.stereo_atoms[0] >= n_atoms or bond.stereo_atoms[1] >= n_atoms) return error.Corrupt;
        }
        mol.bonds.appendAssumeCapacity(bond);
        degrees[begin] += 1;
        degrees[end] += 1;
    }

    if (flags.atom_maps) {
        for (mol.atoms.items) |*a| a.atom_map = try r.int(u32);
    }

    for (mol.adjacency.items, degrees) |*list, d| try list.ensureTotalCapacity(allocator, d);
    if (flags.adjacency) {
        // Each bond must be listed once at each of its two atoms.
        const seen = try allocator.alloc(u2, n_bonds);
        defer allocator.free(seen);
        @memset(seen, 0);
        for (mol.adjacency.items, degrees, 0..) |*list, d, atom| {
            if (try r.idx() != d) return error.Corrupt;
            for (0..d) |_| {
                const bi = try r.idx();
                if (bi >= n_bonds) return error.Corrupt;
                const bond = mol.bonds.items[bi];
                const side: u2 = if (bond.begin == atom) 1 else if (bond.end == atom) 2 else return error.Corrupt;
                if (seen[bi] & side != 0) return error.Corrupt;
                seen[bi] |= side;
                list.appendAssumeCapacity(bi);
            }
        }
    } else {
        for (mol.bonds.items, 0..) |bond, bi| {
            mol.adjacency.items[bond.begin].appendAssumeCapacity(@intCast(bi));
            mol.adjacency.items[bond.end].appendAssumeCapacity(@intCast(bi));
        }
    }

    // Two bonds between the same atoms, and stereo references that are not
    // neighbours, would break later code.
    for (mol.bonds.items, 0..) |bond, bi| {
        const at_smaller = if (degrees[bond.begin] <= degrees[bond.end]) bond.begin else bond.end;
        for (mol.bondsOf(at_smaller)) |other| {
            if (other >= bi) continue;
            const o = mol.bonds.items[other];
            if ((o.begin == bond.begin and o.end == bond.end) or (o.begin == bond.end and o.end == bond.begin)) {
                return error.Corrupt;
            }
        }
        if (bond.stereo != .none) {
            const a = bond.stereo_atoms[0];
            const b = bond.stereo_atoms[1];
            if (a == bond.end or b == bond.begin) return error.Corrupt;
            if (mol.bondBetween(bond.begin, a) == null or mol.bondBetween(bond.end, b) == null) return error.Corrupt;
        }
    }

    if (flags.coords) {
        const coords = try allocator.alloc(mol_mod.Coord, n_atoms);
        errdefer allocator.free(coords);
        for (coords) |*c| {
            for (c) |*x| x.* = @bitCast(try r.int(u64));
        }
        mol.coords = coords;
        mol.coords_3d = flags.coords_3d;
    } else if (flags.coords_3d) return error.Corrupt;

    if (flags.stereo_groups) {
        // An atom is in one group at most, and no group is empty.
        const in_group = try allocator.alloc(bool, n_atoms);
        defer allocator.free(in_group);
        @memset(in_group, false);
        const n_groups = try r.idx();
        if (n_groups == 0) return error.Corrupt;
        var members: std.ArrayList(AtomIdx) = .empty;
        defer members.deinit(allocator);
        for (0..n_groups) |_| {
            const kind = try enumFromInt(mol_mod.StereoGroupKind, try r.byte());
            const id = try r.int(u32);
            const count = try r.idx();
            if (count == 0 or count > n_atoms) return error.Corrupt;
            members.clearRetainingCapacity();
            for (0..count) |_| {
                const a = try r.idx();
                if (a >= n_atoms or in_group[a]) return error.Corrupt;
                in_group[a] = true;
                try members.append(allocator, a);
            }
            try mol.addStereoGroup(kind, id, members.items);
        }
    }

    if (flags.atropisomers) {
        const count = try r.idx();
        if (count == 0 or count > mol.numBonds()) return error.Corrupt;
        for (0..count) |_| {
            const bi = try r.idx();
            if (bi >= mol.numBonds()) return error.Corrupt;
            const b = &mol.bonds.items[bi];
            if (b.atrop != .none) return error.Corrupt;
            const mark = try r.byte();
            if (mark != 1 and mark != 2) return error.Corrupt;
            b.atrop = @fromBackingInt(@intCast(mark));
        }
    }

    if (flags.nontetrahedral) {
        const count = try r.idx();
        if (count == 0 or count > n_atoms) return error.Corrupt;
        for (0..count) |_| {
            const ai = try r.idx();
            if (ai >= n_atoms) return error.Corrupt;
            const a = &mol.atoms.items[ai];
            if (a.nontet.shape != .none or a.chiral_tag != .none) return error.Corrupt;
            const shape = try enumFromInt(mol_mod.NonTetShape, try r.byte());
            const perm = try r.byte();
            if (shape == .none or perm == 0 or perm > nontetrahedral.maxPermutation(shape)) return error.Corrupt;
            if (mol.degree(ai) > nontetrahedral.maxNeighbors(shape)) return error.Corrupt;
            a.nontet = .{ .shape = shape, .perm = @intCast(perm) };
        }
    }

    if (r.pos != bytes.len) return error.Corrupt;
    return mol;
}

const testing = std.testing;
const root = @import("root.zig");

fn expectRoundTrip(smiles: []const u8) !void {
    var mol = try root.parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);
    var back = try read(testing.allocator, bytes);
    defer back.deinit();

    try testing.expectEqualSlices(Atom, mol.atoms.items, back.atoms.items);
    try testing.expectEqualSlices(Bond, mol.bonds.items, back.bonds.items);
    for (mol.adjacency.items, back.adjacency.items) |a, b| try testing.expectEqualSlices(BondIdx, a.items, b.items);

    const expected = try root.writeSmiles(testing.allocator, &mol, .{});
    defer testing.allocator.free(expected);
    const actual = try root.writeSmiles(testing.allocator, &back, .{});
    defer testing.allocator.free(actual);
    try testing.expectEqualStrings(expected, actual);
}

test "round trip keeps every field" {
    try expectRoundTrip("");
    try expectRoundTrip("C");
    try expectRoundTrip("c1ccccc1O");
    try expectRoundTrip("C[C@H](N)C(=O)O");
    try expectRoundTrip("F/C=C/C=C\\Cl");
    try expectRoundTrip("[13CH3:7][N+](C)(C)[O-].[Na+].[CH2]C");
    try expectRoundTrip("N[Pt](N)(Cl)Cl");
    try expectRoundTrip("C[C@@H]1CC[C@H](C)CC1");
    try expectRoundTrip("[NH3]->[Cu]");
}

test "round trip keeps coordinates" {
    var mol = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer mol.deinit();
    try mol.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 2.1, 1.2, -0.3 } }, true);
    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);
    var back = try read(testing.allocator, bytes);
    defer back.deinit();
    try testing.expect(back.coords_3d);
    try testing.expectEqualSlices(mol_mod.Coord, mol.coords.?, back.coords.?);
}

test "the version 1 layout does not change" {
    // Bytes written before stereo groups existed: they must still be read,
    // and a molecule without groups must still be written exactly so.
    const cases = [_]struct { smiles: []const u8, coords: bool, bytes: []const u8 }{
        .{
            .smiles = "F/C=C/Cl",
            .coords = false,
            .bytes = "\x5a\x4d\x01\x00\x04\x00\x00\x00\x03\x00\x00\x00\x09\x00\x00\x00\x00\x00\x00\x01\x00\x06\x00\x00\x00\x00\x00\x00\x03\x01\x06\x00\x00\x00\x00\x00\x00\x03\x01\x11\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x01\x00\x01\x00\x01\x00\x02\x00\x02\x01\x00\x00\x03\x00\x02\x00\x03\x00\x01\x00",
        },
        .{
            .smiles = "C[C@H](N)O",
            .coords = true,
            .bytes = "\x5a\x4d\x01\x03\x04\x00\x00\x00\x03\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x01\x03\x06\x00\x00\x00\x01\x05\x00\x04\x00\x07\x00\x00\x00\x00\x00\x00\x01\x02\x08\x00\x00\x00\x00\x00\x00\x01\x01\x00\x00\x01\x00\x01\x00\x01\x00\x02\x00\x01\x00\x01\x00\x03\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf8\x3f\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x40\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x40\x00\x00\x00\x00\x00\x00\xf0\xbf\x00\x00\x00\x00\x00\x00\xe0\x3f",
        },
    };
    for (cases) |case| {
        var mol = try root.parseSmiles(testing.allocator, case.smiles, .{});
        defer mol.deinit();
        if (case.coords) try mol.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 2, 1, 0 }, .{ 2, -1, 0.5 } }, true);
        const bytes = try write(testing.allocator, &mol);
        defer testing.allocator.free(bytes);
        try testing.expectEqualSlices(u8, case.bytes, bytes);

        var back = try read(testing.allocator, case.bytes);
        defer back.deinit();
        try testing.expectEqualSlices(Atom, mol.atoms.items, back.atoms.items);
        try testing.expectEqualSlices(Bond, mol.bonds.items, back.bonds.items);
        try testing.expectEqual(@as(usize, 0), back.stereo_groups.items.len);
    }
}

test "stereo groups round trip behind their own flag" {
    var mol = try root.parseSmiles(testing.allocator, "C[C@H](O)[C@@H](C)[C@H](F)Cl |a:5,o3:1,&2:3|", .{});
    defer mol.deinit();
    try testing.expectEqual(@as(usize, 3), mol.stereo_groups.items.len);
    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);
    const flags: Flags = @bitCast(bytes[3]);
    try testing.expect(flags.stereo_groups);
    var back = try read(testing.allocator, bytes);
    defer back.deinit();
    try testing.expectEqual(mol.stereo_groups.items.len, back.stereo_groups.items.len);
    for (mol.stereo_groups.items, back.stereo_groups.items) |a, b| {
        try testing.expectEqual(a.kind, b.kind);
        try testing.expectEqual(a.id, b.id);
        try testing.expectEqualSlices(AtomIdx, a.atoms, b.atoms);
    }
    const expected = try root.writeSmiles(testing.allocator, &mol, .{ .cx = true });
    defer testing.allocator.free(expected);
    const actual = try root.writeSmiles(testing.allocator, &back, .{ .cx = true });
    defer testing.allocator.free(actual);
    try testing.expectEqualStrings(expected, actual);

    // Every truncation fails cleanly, and so does an atom in two groups.
    for (header_len..bytes.len) |n| try testing.expectError(error.Corrupt, read(testing.allocator, bytes[0..n]));
    const copy = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(copy);
    // The last group's only atom becomes that of the group before it.
    copy[copy.len - 2] = @intCast(mol.stereo_groups.items[1].atoms[0]);
    try testing.expectError(error.Corrupt, read(testing.allocator, copy));
}

test "non-tetrahedral marks round trip behind their own flag" {
    try expectRoundTrip("Cl[Pt@SP3](Cl)([NH3])[NH3]");
    try expectRoundTrip("C[Co@OH12](F)(Cl)(Br)(I)N.F[P@TB7](Cl)(Br)(I)C");
    var mol = try root.parseSmiles(testing.allocator, "F[Pt@SP2](Cl)(Br)I", .{});
    defer mol.deinit();
    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);
    const flags: Flags = @bitCast(bytes[3]);
    try testing.expect(flags.nontetrahedral);
    for (header_len..bytes.len) |n| try testing.expectError(error.Corrupt, read(testing.allocator, bytes[0..n]));
    const copy = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(copy);
    // A permutation number beyond the shape's.
    copy[copy.len - 1] = 4;
    try testing.expectError(error.Corrupt, read(testing.allocator, copy));
}

test "neighbour order that is not the bond order survives" {
    var mol = Mol.init(testing.allocator);
    defer mol.deinit();
    for (0..4) |_| _ = try mol.addAtom(.{ .atomic_num = 6 });
    _ = try mol.addBond(0, 1, .single);
    _ = try mol.addBond(0, 2, .single);
    _ = try mol.addBond(0, 3, .single);
    std.mem.swap(BondIdx, &mol.adjacency.items[0].items[0], &mol.adjacency.items[0].items[2]);

    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);
    var back = try read(testing.allocator, bytes);
    defer back.deinit();
    try testing.expectEqualSlices(BondIdx, &.{ 2, 1, 0 }, back.bondsOf(0));
}

test "damaged input is rejected, not trusted" {
    var mol = try root.parseSmiles(testing.allocator, "F/C=C/C(=O)[C@H](N)c1ccccc1", .{});
    defer mol.deinit();
    const bytes = try write(testing.allocator, &mol);
    defer testing.allocator.free(bytes);

    try testing.expectError(error.InvalidFormat, read(testing.allocator, "CCO"));
    try testing.expectError(error.InvalidFormat, read(testing.allocator, ""));
    for (0..bytes.len) |n| {
        if (n < header_len) {
            try testing.expectError(error.InvalidFormat, read(testing.allocator, bytes[0..n]));
        } else {
            try testing.expectError(error.Corrupt, read(testing.allocator, bytes[0..n]));
        }
    }

    // Any single damaged byte either fails cleanly or gives a molecule whose
    // graph is still consistent.
    const copy = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(copy);
    for (copy, 0..) |*b, i| {
        for ([_]u8{ 0x01, 0x80, 0xff }) |mask| {
            b.* = bytes[i] ^ mask;
            if (read(testing.allocator, copy)) |*m| {
                var damaged = m.*;
                defer damaged.deinit();
                for (damaged.bonds.items, 0..) |bond, bi| {
                    try testing.expect(bond.begin < damaged.numAtoms() and bond.end < damaged.numAtoms());
                    try testing.expect(std.mem.indexOfScalar(BondIdx, damaged.bondsOf(bond.begin), @intCast(bi)) != null);
                    try testing.expect(std.mem.indexOfScalar(BondIdx, damaged.bondsOf(bond.end), @intCast(bi)) != null);
                }
            } else |err| try testing.expect(err == error.Corrupt or err == error.InvalidFormat);
        }
        b.* = bytes[i];
    }
}
