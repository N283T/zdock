//! Molecular graph: atoms, bonds and adjacency.
//!
//! Atoms and bonds are addressed by dense `u32` indices. Each atom keeps the
//! list of its bonds in insertion order; that order is significant because
//! tetrahedral chirality tags are defined relative to it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const rings = @import("rings.zig");

pub const AtomIdx = u32;
pub const BondIdx = u32;
/// Entry of an atom renumbering map for an atom that was removed.
pub const removed_atom: AtomIdx = std.math.maxInt(AtomIdx);
/// Cartesian position (x, y, z) in angstroms.
pub const Coord = [3]f64;

/// Tetrahedral chirality relative to the atom's bond order.
///
/// Looking from the first neighbour towards the atom, the remaining
/// neighbours run counter-clockwise (`ccw`, SMILES `@`) or clockwise (`cw`,
/// SMILES `@@`). The neighbour order is the atom's bond list, followed by an
/// implicit hydrogen if the atom has one, followed by a lone pair if that
/// still leaves fewer than four positions. On the middle atom of an allene
/// the neighbours are the substituents of its two terminals instead; see
/// `allene.zig`.
pub const ChiralTag = enum(u2) {
    none,
    ccw,
    cw,

    pub fn flipped(self: ChiralTag) ChiralTag {
        return switch (self) {
            .none => .none,
            .ccw => .cw,
            .cw => .ccw,
        };
    }
};

/// Shape of a non-tetrahedral stereocentre: OpenSMILES `@SP`, `@TB`, `@OH`
/// (RDKit's `CHI_SQUAREPLANAR`, `CHI_TRIGONALBIPYRAMIDAL`,
/// `CHI_OCTAHEDRAL`).
pub const NonTetShape = enum(u2) {
    none,
    square_planar,
    trigonal_bipyramidal,
    octahedral,
};

/// Non-tetrahedral stereo of an atom: a shape and the permutation number of
/// OpenSMILES (1 to 3, 20 or 30; RDKit's `_chiralPermutation`), relative to
/// the atom's bond list followed by as many empty places as the shape has
/// positions left (4, 5 or 6 in all). An implicit hydrogen takes one of the
/// empty places; as in RDKit, they are interchangeable. Kept apart from
/// `ChiralTag`, which is tetrahedral only: an atom has one or the other.
/// Code that removes an atom's bonds keeps the number in step
/// (`nontetrahedral.dropPositions`) or clears it. See `nontetrahedral.zig`.
pub const NonTetStereo = packed struct(u8) {
    shape: NonTetShape = .none,
    perm: u6 = 0,

    pub const none: NonTetStereo = .{};

    pub fn isSet(self: NonTetStereo) bool {
        return self.shape != .none;
    }
};

pub const BondOrder = enum(u4) {
    zero,
    single,
    double,
    triple,
    quadruple,
    aromatic,
    /// Dative bond from `begin` (donor) to `end` (acceptor).
    dative,

    /// Contribution to the valence of an atom, in half-bond units, so that
    /// aromatic bonds (1.5) stay exact.
    pub fn valenceTwice(self: BondOrder) u8 {
        return valence_twice[@backingInt(self)];
    }

    /// A table, not a switch: valences are summed over bond lists of mixed
    /// orders, where a branch per order is mispredicted again and again.
    const valence_twice: [16]u8 = table: {
        var table: [16]u8 = @splat(0);
        for (std.enums.values(BondOrder)) |order| {
            table[@backingInt(order)] = switch (order) {
                .zero, .dative => 0,
                .single => 2,
                .double => 4,
                .triple => 6,
                .quadruple => 8,
                .aromatic => 3,
            };
        }
        break :table table;
    };
};

/// Direction of a single bond next to a stereo double bond, read from
/// `begin` to `end`: `up` is SMILES `/`, `down` is SMILES `\`.
pub const BondDir = enum(u2) { none, up, down };

/// Double-bond stereo, relative to `Bond.stereo_atoms`.
pub const BondStereo = enum(u2) { none, cis, trans };

/// Atropisomer stereo of a single bond (hindered rotation, as in RDKit's
/// `STEREOATROPCW` / `STEREOATROPCCW`), relative to a reference neighbour on
/// each end: the first neighbour in that end's bond list, the bond itself
/// left out. Looking along the bond from `begin` to `end`, `cw` means the
/// reference of `end` is reached from the reference of `begin` by a
/// clockwise turn of less than 180 degrees (a positive dihedral angle). It
/// does not depend on which end is `begin`. See `atrop.zig`.
pub const AtropStereo = enum(u2) {
    none,
    cw,
    ccw,

    pub fn flipped(self: AtropStereo) AtropStereo {
        return switch (self) {
            .none => .none,
            .cw => .ccw,
            .ccw => .cw,
        };
    }
};

/// What lenient sanitization (`sanitize.Options.lenient`) accepted at an
/// atom instead of rejecting the molecule. Every sanitization starts by
/// clearing them, so they describe the last one, and a strict one leaves
/// none. They are derived, like the valences: they take no part in
/// canonical ranking or comparison.
pub const AtomWarnings = packed struct(u8) {
    /// More bonds than any valence of the element allows; kept as written,
    /// without implicit hydrogens.
    over_valence: bool = false,
    /// Aromatic, in an aromatic system that has no Kekule structure; kept
    /// aromatic as written, its radical count not assigned.
    not_kekulized: bool = false,
    /// Written aromatic where it can be in no aromatic system: outside
    /// every ring, or without an aromatic or multiple bond (a `c` in a
    /// ring of aliphatic atoms); read as aliphatic.
    aromatic_outside_ring: bool = false,
    _reserved: u5 = 0,

    pub fn any(self: AtomWarnings) bool {
        return @as(u8, @bitCast(self)) != 0;
    }

    pub fn merge(self: AtomWarnings, other: AtomWarnings) AtomWarnings {
        return @bitCast(@as(u8, @bitCast(self)) | @as(u8, @bitCast(other)));
    }
};

pub const Atom = struct {
    atomic_num: u8 = 0,
    formal_charge: i8 = 0,
    /// Mass number, 0 when unspecified.
    isotope: u16 = 0,
    /// Hydrogens given explicitly in the input (bracket atom H count), not
    /// represented as graph atoms.
    explicit_hs: u8 = 0,
    /// When set, no hydrogens are added beyond `explicit_hs`.
    no_implicit: bool = false,
    is_aromatic: bool = false,
    chiral_tag: ChiralTag = .none,
    /// Square planar, trigonal bipyramidal or octahedral stereo.
    nontet: NonTetStereo = .none,
    radical_electrons: u8 = 0,
    /// Atom-map number (`[C:1]`), 0 when absent.
    atom_map: u32 = 0,

    // Derived by `valence.update`.
    /// Sum of bond orders plus `explicit_hs`; -1 until computed.
    explicit_valence: i8 = -1,
    /// Hydrogens implied by the valence model; -1 until computed.
    implicit_hs: i8 = -1,
    /// Set by lenient sanitization; see `AtomWarnings`.
    warnings: AtomWarnings = .{},

    pub fn totalHs(self: Atom) u8 {
        const implicit: u8 = if (self.implicit_hs > 0) @intCast(self.implicit_hs) else 0;
        return self.explicit_hs + implicit;
    }

    pub fn symbol(self: Atom) []const u8 {
        return element.symbol(self.atomic_num);
    }
};

/// A zero-order bond that stands for a query bond (Molfile types 5 to 8;
/// RDKit's `QueryBond` of type `UNSPECIFIED`). Unlike other zero-order
/// bonds, such a bond closes rings and can lie in an aromatic ring; it adds
/// nothing to the valence of its atoms. A bond-order query takes the
/// implicit hydrogens of its atoms away and counts towards their degree
/// when electrons are counted for aromaticity.
pub const QueryBondKind = enum(u2) {
    none,
    /// Tests the bond order (types 5 to 7: RDKit's `isBondOrderQuery`).
    order,
    /// Any other query (type 8, any bond).
    other,
};

pub const Bond = struct {
    begin: AtomIdx,
    end: AtomIdx,
    order: BondOrder = .single,
    is_aromatic: bool = false,
    dir: BondDir = .none,
    stereo: BondStereo = .none,
    /// Reference neighbours for `stereo`: one attached to `begin`, one to `end`.
    stereo_atoms: [2]AtomIdx = .{ 0, 0 },
    /// Atropisomer mark of a single bond. Code that removes atoms or bonds
    /// or reorders bond lists keeps it in step (`atrop.zig`) or clears it.
    atrop: AtropStereo = .none,
    /// Set on a zero-order bond of a query molecule that stands for a
    /// Molfile query bond (`molfile_query`); none everywhere else.
    query: QueryBondKind = .none,

    pub fn other(self: Bond, atom: AtomIdx) AtomIdx {
        std.debug.assert(atom == self.begin or atom == self.end);
        return if (atom == self.begin) self.end else self.begin;
    }

    /// Valence contribution for `atom`, in half-bond units.
    pub fn valenceTwiceFor(self: Bond, atom: AtomIdx) u8 {
        if (self.order == .dative) return if (atom == self.end) 2 else 0;
        return self.order.valenceTwice();
    }
};

/// Kind of an enhanced stereo group (MDL/ChemAxon "enhanced stereochemistry").
pub const StereoGroupKind = enum(u2) {
    /// The marks are the absolute configuration (CXSMILES `a`, V3000
    /// `STEABS`). Means the same as marks outside any group, but says so.
    absolute,
    /// One of the two: the configuration as drawn or the one with every mark
    /// of the group inverted, not known which (`o`, `STEREL`).
    @"or",
    /// A mixture of the configuration as drawn and the one with every mark of
    /// the group inverted (`&`, `STERAC`).
    @"and",
};

/// A set of stereocentres whose marks are read together, as in RDKit's
/// `StereoGroup`. Only tetrahedral centres are members.
pub const StereoGroup = struct {
    kind: StereoGroupKind,
    /// The number the group was read with (`o2`, `&1`, `STERAC3`), 0 when it
    /// had none. It names the group in its input only: writers renumber, and
    /// two molecules that differ only here are the same molecule.
    id: u32 = 0,
    /// Member atoms, owned by the molecule's allocator. An atom at either
    /// end of a marked atropisomer bond (`Bond.atrop`) puts that bond in
    /// the group, as RDKit reads such atoms (`cleanupAtropisomerStereoGroups`);
    /// `stereo.cleanup` lists both ends.
    atoms: []AtomIdx,
};

pub const Mol = struct {
    allocator: Allocator,
    atoms: std.ArrayList(Atom) = .empty,
    bonds: std.ArrayList(Bond) = .empty,
    /// Per-atom bond indices in insertion order.
    adjacency: std.ArrayList(std.ArrayList(BondIdx)) = .empty,
    /// Ring perception cache; see `ringInfo`. Dropped when atoms or bonds are
    /// added. Code that turns a bond into a dative or zero-order bond (or
    /// back) must call `invalidateRings` itself, since such bonds do not
    /// close rings. Filled on first use, also by functions that take a
    /// `*const Mol` and cast it away (`substructure.Target`, `svg`), so a
    /// molecule must not be read by two threads at once unless
    /// `ringInfo` has been called first; `parallel` gives each molecule to
    /// one worker.
    ring_cache: ?rings.RingInfo = null,
    /// One position per atom, or null when the molecule has none. A single
    /// set of coordinates, not a conformer list. Adding an atom drops them,
    /// since a partial set would describe a different molecule.
    coords: ?[]Coord = null,
    /// Whether `coords` is a 3D geometry rather than a 2D depiction (z = 0).
    coords_3d: bool = false,
    /// Enhanced stereo groups. An atom is in at most one group, and every
    /// member has a chiral tag once the molecule has been through
    /// `stereo.cleanup` (see `pruneStereoGroups`). Code that removes or
    /// renumbers atoms keeps them in step with `remapStereoGroups`.
    stereo_groups: std.ArrayList(StereoGroup) = .empty,
    /// Text labels of atoms (CXSMILES `$...$`, RDKit's `atomLabel`), such as
    /// the name of a group a dummy atom stands for (`abbreviations`). Code
    /// that removes or renumbers atoms keeps them in step with
    /// `remapAtomLabels`.
    atom_labels: std.ArrayList(AtomLabel) = .empty,

    pub const AtomLabel = struct {
        atom: AtomIdx,
        /// Owned by the molecule's allocator.
        text: []u8,
    };

    pub fn init(allocator: Allocator) Mol {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Mol) void {
        self.invalidateRings();
        self.clearCoords();
        self.clearStereoGroups();
        self.stereo_groups.deinit(self.allocator);
        for (self.atom_labels.items) |l| self.allocator.free(l.text);
        self.atom_labels.deinit(self.allocator);
        for (self.adjacency.items) |*list| list.deinit(self.allocator);
        self.adjacency.deinit(self.allocator);
        self.bonds.deinit(self.allocator);
        self.atoms.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn clone(self: *const Mol, allocator: Allocator) Allocator.Error!Mol {
        var out = Mol.init(allocator);
        errdefer out.deinit();
        try out.atoms.appendSlice(allocator, self.atoms.items);
        try out.bonds.appendSlice(allocator, self.bonds.items);
        try out.adjacency.ensureTotalCapacity(allocator, self.adjacency.items.len);
        for (self.adjacency.items) |list| {
            var copy: std.ArrayList(BondIdx) = .empty;
            errdefer copy.deinit(allocator);
            try copy.appendSlice(allocator, list.items);
            out.adjacency.appendAssumeCapacity(copy);
        }
        if (self.coords) |c| {
            out.coords = try allocator.dupe(Coord, c);
            out.coords_3d = self.coords_3d;
        }
        for (self.stereo_groups.items) |g| try out.addStereoGroup(g.kind, g.id, g.atoms);
        for (self.atom_labels.items) |l| try out.setAtomLabel(l.atom, l.text);
        return out;
    }

    /// Sets the label of `atom` to a copy of `text`; an empty text removes
    /// it.
    pub fn setAtomLabel(self: *Mol, atom: AtomIdx, text: []const u8) Allocator.Error!void {
        for (self.atom_labels.items, 0..) |*l, k| {
            if (l.atom != atom) continue;
            if (text.len == 0) {
                self.allocator.free(l.text);
                _ = self.atom_labels.orderedRemove(k);
                return;
            }
            const copy = try self.allocator.dupe(u8, text);
            self.allocator.free(l.text);
            l.text = copy;
            return;
        }
        if (text.len == 0) return;
        try self.atom_labels.ensureUnusedCapacity(self.allocator, 1);
        const copy = try self.allocator.dupe(u8, text);
        self.atom_labels.appendAssumeCapacity(.{ .atom = atom, .text = copy });
    }

    /// The label of `atom`, if it has one.
    pub fn atomLabel(self: *const Mol, atom: AtomIdx) ?[]const u8 {
        for (self.atom_labels.items) |l| {
            if (l.atom == atom) return l.text;
        }
        return null;
    }

    /// Renumbers labelled atoms by `map` (old index -> new index, or
    /// `removed_atom`), dropping the labels of removed atoms.
    pub fn remapAtomLabels(self: *Mol, map: []const AtomIdx) void {
        var k: usize = 0;
        while (k < self.atom_labels.items.len) {
            const l = &self.atom_labels.items[k];
            const new = map[l.atom];
            if (new == removed_atom) {
                self.allocator.free(l.text);
                _ = self.atom_labels.orderedRemove(k);
                continue;
            }
            l.atom = new;
            k += 1;
        }
    }

    /// Adds a stereo group with a copy of `atoms`.
    pub fn addStereoGroup(self: *Mol, kind: StereoGroupKind, id: u32, atoms: []const AtomIdx) Allocator.Error!void {
        try self.stereo_groups.ensureUnusedCapacity(self.allocator, 1);
        const copy = try self.allocator.dupe(AtomIdx, atoms);
        self.stereo_groups.appendAssumeCapacity(.{ .kind = kind, .id = id, .atoms = copy });
    }

    pub fn clearStereoGroups(self: *Mol) void {
        for (self.stereo_groups.items) |g| self.allocator.free(g.atoms);
        self.stereo_groups.clearRetainingCapacity();
    }

    /// The group `atom` is in, if any.
    pub fn stereoGroupOf(self: *const Mol, atom: AtomIdx) ?usize {
        for (self.stereo_groups.items, 0..) |g, k| {
            if (std.mem.indexOfScalar(AtomIdx, g.atoms, atom) != null) return k;
        }
        return null;
    }

    /// Renumbers the members of every stereo group by `map` (old index ->
    /// new index, or `removed_atom` for an atom that is gone). Groups left
    /// empty are dropped.
    pub fn remapStereoGroups(self: *Mol, map: []const AtomIdx) Allocator.Error!void {
        return self.filterStereoGroups(map, false);
    }

    /// Whether `atom` has a mark a stereo group can hold: a chiral tag, or
    /// a marked atropisomer bond.
    pub fn hasGroupStereo(self: *const Mol, atom: AtomIdx) bool {
        if (self.atoms.items[atom].chiral_tag != .none) return true;
        for (self.bondsOf(atom)) |bi| {
            if (self.bonds.items[bi].atrop != .none) return true;
        }
        return false;
    }

    /// Inverts every mark of stereo group `k`: the chiral tags of its atoms
    /// and the atropisomer bonds it holds (each once).
    pub fn invertStereoGroup(self: *Mol, k: usize) void {
        const members = self.stereo_groups.items[k].atoms;
        for (members) |a| {
            const atom = &self.atoms.items[a];
            atom.chiral_tag = atom.chiral_tag.flipped();
            for (self.bondsOf(a)) |bi| {
                const b = &self.bonds.items[bi];
                if (b.atrop == .none) continue;
                const other = b.other(a);
                if (other < a and std.mem.indexOfScalar(AtomIdx, members, other) != null) continue;
                b.atrop = b.atrop.flipped();
            }
        }
    }

    /// Adds to each stereo group the other end of every atropisomer bond
    /// it holds, unless that atom is in a group already, so that a group
    /// lists a bond the same way whichever end it was read with.
    pub fn completeAtropStereoGroups(self: *Mol) Allocator.Error!void {
        var list: std.ArrayList(AtomIdx) = .empty;
        defer list.deinit(self.allocator);
        for (self.stereo_groups.items) |*g| {
            list.clearRetainingCapacity();
            try list.appendSlice(self.allocator, g.atoms);
            for (g.atoms) |a| {
                for (self.bondsOf(a)) |bi| {
                    const b = self.bonds.items[bi];
                    if (b.atrop == .none) continue;
                    const other = b.other(a);
                    if (self.stereoGroupOf(other) != null) continue;
                    if (std.mem.indexOfScalar(AtomIdx, list.items, other) != null) continue;
                    try list.append(self.allocator, other);
                }
            }
            if (list.items.len == g.atoms.len) continue;
            std.mem.sort(AtomIdx, list.items, {}, std.sort.asc(AtomIdx));
            const copy = try self.allocator.dupe(AtomIdx, list.items);
            self.allocator.free(g.atoms);
            g.atoms = copy;
        }
    }

    /// Removes atoms without a chiral tag (or atropisomer bond) from the
    /// stereo groups and drops groups left empty, as RDKit's
    /// `cleanupStereoGroups` does.
    pub fn pruneStereoGroups(self: *Mol) Allocator.Error!void {
        return self.filterStereoGroups(null, true);
    }

    fn filterStereoGroups(self: *Mol, map: ?[]const AtomIdx, chiral_only: bool) Allocator.Error!void {
        var k: usize = 0;
        while (k < self.stereo_groups.items.len) {
            const g = &self.stereo_groups.items[k];
            var n: usize = 0;
            for (g.atoms) |a| {
                const new = if (map) |m| m[a] else a;
                if (new == removed_atom) continue;
                if (chiral_only and !self.hasGroupStereo(new)) continue;
                g.atoms[n] = new;
                n += 1;
            }
            if (n == 0) {
                self.allocator.free(g.atoms);
                _ = self.stereo_groups.orderedRemove(k);
                continue;
            }
            if (n != g.atoms.len) g.atoms = try self.allocator.realloc(g.atoms, n);
            k += 1;
        }
    }

    /// Stores a copy of `coords`, one position per atom.
    pub fn setCoords(self: *Mol, coords: []const Coord, is_3d: bool) Allocator.Error!void {
        std.debug.assert(coords.len == self.atoms.items.len);
        const copy = try self.allocator.dupe(Coord, coords);
        self.clearCoords();
        self.coords = copy;
        self.coords_3d = is_3d;
    }

    pub fn clearCoords(self: *Mol) void {
        if (self.coords) |c| self.allocator.free(c);
        self.coords = null;
        self.coords_3d = false;
    }

    /// Ring information, computed on first use and cached until the graph
    /// changes.
    pub fn ringInfo(self: *Mol) Allocator.Error!*const rings.RingInfo {
        if (self.ring_cache == null) self.ring_cache = try rings.find(self.allocator, self);
        return &self.ring_cache.?;
    }

    pub fn invalidateRings(self: *Mol) void {
        if (self.ring_cache) |*info| info.deinit();
        self.ring_cache = null;
    }

    pub fn numAtoms(self: *const Mol) u32 {
        return @intCast(self.atoms.items.len);
    }

    pub fn numBonds(self: *const Mol) u32 {
        return @intCast(self.bonds.items.len);
    }

    /// The warnings of every atom together: what lenient sanitization
    /// accepted anywhere in the molecule (see `AtomWarnings`).
    pub fn warnings(self: *const Mol) AtomWarnings {
        var all: AtomWarnings = .{};
        for (self.atoms.items) |a| all = all.merge(a.warnings);
        return all;
    }

    pub fn addAtom(self: *Mol, atom: Atom) Allocator.Error!AtomIdx {
        try self.adjacency.ensureUnusedCapacity(self.allocator, 1);
        try self.atoms.append(self.allocator, atom);
        self.invalidateRings();
        self.clearCoords();
        self.adjacency.appendAssumeCapacity(.empty);
        return @intCast(self.atoms.items.len - 1);
    }

    pub fn addBond(self: *Mol, begin: AtomIdx, end: AtomIdx, order: BondOrder) Allocator.Error!BondIdx {
        std.debug.assert(begin != end);
        std.debug.assert(begin < self.numAtoms() and end < self.numAtoms());
        const idx: BondIdx = @intCast(self.bonds.items.len);
        try self.adjacency.items[begin].ensureUnusedCapacity(self.allocator, 1);
        try self.adjacency.items[end].ensureUnusedCapacity(self.allocator, 1);
        try self.bonds.append(self.allocator, .{
            .begin = begin,
            .end = end,
            .order = order,
            .is_aromatic = order == .aromatic,
        });
        self.adjacency.items[begin].appendAssumeCapacity(idx);
        self.adjacency.items[end].appendAssumeCapacity(idx);
        self.invalidateRings();
        return idx;
    }

    /// Bond indices of `atom`, in insertion order.
    pub fn bondsOf(self: *const Mol, atom: AtomIdx) []const BondIdx {
        return self.adjacency.items[atom].items;
    }

    pub fn degree(self: *const Mol, atom: AtomIdx) u32 {
        return @intCast(self.adjacency.items[atom].items.len);
    }

    pub fn bondBetween(self: *const Mol, a: AtomIdx, b: AtomIdx) ?BondIdx {
        for (self.bondsOf(a)) |bi| {
            if (self.bonds.items[bi].other(a) == b) return bi;
        }
        return null;
    }

    pub fn neighbor(self: *const Mol, atom: AtomIdx, bond: BondIdx) AtomIdx {
        return self.bonds.items[bond].other(atom);
    }

    /// True when the atom is flagged aromatic or has an aromatic bond.
    pub fn isAromaticAtom(self: *const Mol, atom: AtomIdx) bool {
        if (self.atoms.items[atom].is_aromatic) return true;
        for (self.bondsOf(atom)) |bi| {
            const b = self.bonds.items[bi];
            if (b.is_aromatic or b.order == .aromatic) return true;
        }
        return false;
    }
};

test "build ethanol" {
    var m = Mol.init(std.testing.allocator);
    defer m.deinit();
    const c1 = try m.addAtom(.{ .atomic_num = 6 });
    const c2 = try m.addAtom(.{ .atomic_num = 6 });
    const o = try m.addAtom(.{ .atomic_num = 8 });
    _ = try m.addBond(c1, c2, .single);
    const b = try m.addBond(c2, o, .single);
    try std.testing.expectEqual(@as(u32, 3), m.numAtoms());
    try std.testing.expectEqual(@as(u32, 2), m.degree(c2));
    try std.testing.expectEqual(@as(?BondIdx, b), m.bondBetween(o, c2));
    try std.testing.expectEqual(@as(?BondIdx, null), m.bondBetween(o, c1));

    var copy = try m.clone(std.testing.allocator);
    defer copy.deinit();
    try std.testing.expectEqual(@as(u32, 2), copy.numBonds());
}

test "coordinates are copied and dropped with the atoms they describe" {
    var m = Mol.init(std.testing.allocator);
    defer m.deinit();
    _ = try m.addAtom(.{ .atomic_num = 6 });
    _ = try m.addAtom(.{ .atomic_num = 8 });
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.2, 0, 0.5 } }, true);

    var copy = try m.clone(std.testing.allocator);
    defer copy.deinit();
    try std.testing.expect(copy.coords_3d);
    try std.testing.expectEqual(@as(f64, 1.2), copy.coords.?[1][0]);
    try std.testing.expect(copy.coords.?.ptr != m.coords.?.ptr);

    _ = try m.addAtom(.{ .atomic_num = 7 });
    try std.testing.expectEqual(@as(?[]Coord, null), m.coords);
}

test "stereo groups are copied, renumbered and pruned" {
    var m = Mol.init(std.testing.allocator);
    defer m.deinit();
    for (0..5) |_| _ = try m.addAtom(.{ .atomic_num = 6, .chiral_tag = .ccw });
    try m.addStereoGroup(.@"and", 3, &.{ 1, 3 });
    try m.addStereoGroup(.@"or", 1, &.{4});
    try std.testing.expectEqual(@as(?usize, 0), m.stereoGroupOf(3));
    try std.testing.expectEqual(@as(?usize, null), m.stereoGroupOf(0));

    var copy = try m.clone(std.testing.allocator);
    defer copy.deinit();
    try std.testing.expectEqualSlices(AtomIdx, &.{ 1, 3 }, copy.stereo_groups.items[0].atoms);
    try std.testing.expect(copy.stereo_groups.items[0].atoms.ptr != m.stereo_groups.items[0].atoms.ptr);

    // Atom 1 removed, the others moved down; the OR group's atom goes too.
    try m.remapStereoGroups(&.{ 0, removed_atom, 1, 2, removed_atom });
    try std.testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
    try std.testing.expectEqualSlices(AtomIdx, &.{2}, m.stereo_groups.items[0].atoms);
    try std.testing.expectEqual(@as(u32, 3), m.stereo_groups.items[0].id);

    copy.atoms.items[3].chiral_tag = .none;
    try copy.pruneStereoGroups();
    try std.testing.expectEqualSlices(AtomIdx, &.{1}, copy.stereo_groups.items[0].atoms);
    copy.atoms.items[1].chiral_tag = .none;
    try copy.pruneStereoGroups();
    try std.testing.expectEqual(@as(usize, 1), copy.stereo_groups.items.len);
    try std.testing.expectEqual(StereoGroupKind.@"or", copy.stereo_groups.items[0].kind);
}
