//! MMFF94 and MMFF94s (Halgren, J. Comput. Chem. 1996, 17, 490-641; 1999,
//! 20, 720-729) as RDKit implements them: the aromaticity model, atom typing
//! and charges of `Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`
//! (and `setMMFFAromaticity` in `Aromaticity.cpp`), the terms that
//! `Builder.cpp` sets up, and the energy expressions and gradients of
//! `Code/ForceField/MMFF`. The functions follow RDKit's one by one, so on the
//! same molecule and coordinates the energy agrees with
//! `MMFFGetMoleculeForceField(mol, MMFFGetMoleculeProperties(mol)).CalcEnergy()`.
//!
//! The molecule has to be sanitized, with its hydrogens as atoms
//! (`hydrogens.addHs`, or a Molfile read with `remove_hs = false`) and one
//! 3D position per atom. Unlike UFF, MMFF has no partial field: a molecule
//! with an atom MMFF has no type for gets no field at all
//! (`error.MissingAtomTypes`), as in RDKit.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("../mol.zig");
const stereo = @import("../stereo.zig");
const topological = @import("../topological.zig");
const kekulize_mod = @import("../kekulize.zig");
const params = @import("mmff_params.zig");
const bfgs = @import("bfgs.zig");
const constraints_mod = @import("constraints.zig");
/// Platform-independent sin, cos, exp and log: see `detmath.zig`.
const dm = @import("detmath.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const Coord = mol_mod.Coord;

pub const Error = Allocator.Error || error{
    /// The molecule has no 3D coordinates.
    NoCoordinates,
    /// Some atom has no MMFF type: MMFF cannot describe the molecule.
    MissingAtomTypes,
    /// The aromatic system could not be written as alternating single and
    /// double bonds (only for molecules that were never sanitized).
    CannotKekulize,
};

pub const Variant = enum {
    mmff94,
    /// MMFF94s: other torsion and out-of-plane parameters, for structures
    /// with planar delocalized nitrogens (time-averaged geometries).
    mmff94s,
};

pub const DielectricModel = enum {
    /// Coulomb's law with the dielectric constant.
    constant,
    /// A dielectric that grows with the distance (1/r^2 electrostatics).
    distance,

    fn number(self: DielectricModel) f64 {
        return switch (self) {
            .constant => 1.0,
            .distance => 2.0,
        };
    }
};

/// Which kinds of term the field has; all by default.
pub const TermSet = struct {
    bond: bool = true,
    angle: bool = true,
    stretch_bend: bool = true,
    oop: bool = true,
    torsion: bool = true,
    vdw: bool = true,
    electrostatic: bool = true,
};

/// The settings of RDKit's `MMFFMolProperties` and of
/// `MMFFGetMoleculeForceField`.
pub const Options = struct {
    variant: Variant = .mmff94,
    dielectric_model: DielectricModel = .constant,
    dielectric_constant: f64 = 1.0,
    /// Pairs further apart than this (Angstrom) when the field is built get
    /// no van der Waals or electrostatic term.
    nonbonded_threshold: f64 = 100.0,
    /// No non-bonded terms between atoms of different fragments.
    ignore_interfragment: bool = true,
    terms: TermSet = .{},
};

/// Energy by kind of term, in kcal/mol.
pub const Terms = struct {
    bond: f64 = 0,
    angle: f64 = 0,
    stretch_bend: f64 = 0,
    oop: f64 = 0,
    torsion: f64 = 0,
    vdw: f64 = 0,
    electrostatic: f64 = 0,
    /// The constraints added to the field.
    constraint: f64 = 0,

    pub fn total(self: Terms) f64 {
        return self.bond + self.angle + self.stretch_bend + self.oop + self.torsion + self.vdw + self.electrostatic + self.constraint;
    }
};

const mdyne_a_to_kcal_mol = 143.9325;
const deg2rad = std.math.pi / 180.0;
const rad2deg = 180.0 / std.math.pi;
const ln10 = 2.302585092994045684017991454684364208;

inline fn isDoubleZero(x: f64) bool {
    return x < 1.0e-10 and x > -1.0e-10;
}

// ---------------------------------------------------------------------------
// Parameter tables.

/// The record of `table` with `key`, or null (RDKit's `std::equal_range`).
fn lookup(comptime T: type, table: []const T, key: u64) ?*const T {
    var lo: usize = 0;
    var hi: usize = table.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (table[mid].key < key) lo = mid + 1 else hi = mid;
    }
    if (lo < table.len and table[lo].key == key) return &table[lo];
    return null;
}

fn pack(fields: anytype) u64 {
    var key: u64 = 0;
    inline for (fields) |f| key = key * 256 + @as(u64, f);
    return key;
}

fn propOf(atom_type: u8) ?*const params.Prop {
    return lookup(params.Prop, &params.prop, atom_type);
}

/// `MMFFDefCollection`: indexed by type - 1, as RDKit does.
fn defOf(atom_type: u8) ?*const [4]u8 {
    if (atom_type == 0 or atom_type > params.def.len) return null;
    return &params.def[atom_type - 1];
}

fn pbciOf(atom_type: u8) ?*const params.Pbci {
    if (atom_type == 0 or atom_type > params.pbci.len) return null;
    return &params.pbci[atom_type - 1];
}

fn isAromaticType(atom_type: u8) bool {
    return std.mem.indexOfScalar(u8, &params.aromatic_types, atom_type) != null;
}

/// RDKit's `getPeriodicTableRow`: 0 for hydrogen and helium.
fn periodicTableRow(z: u8) u8 {
    return switch (z) {
        3...10 => 1,
        11...18 => 2,
        19...36 => 3,
        37...54 => 4,
        else => 0,
    };
}

/// `getPeriodicTableRowHL`: rows for the Herschbach-Laurie table.
fn periodicTableRowHL(z: u8) u8 {
    var row: u8 = switch (z) {
        2 => 1,
        3...10 => 2,
        11...18 => 3,
        19...36 => 4,
        37...54 => 5,
        else => 0,
    };
    if ((z >= 21 and z <= 30) or (z >= 39 and z <= 48)) row *= 10;
    return row;
}

// ---------------------------------------------------------------------------
// The molecule as MMFF sees it.

/// A copy of the molecule with MMFF's aromaticity (Kekule structure, then
/// `setMMFFAromaticity`), with what RDKit reads from the sanitized molecule
/// beside it: hybridization, total degree and total valence are those of
/// the molecule as sanitized, before its bonds were rewritten.
const Typed = struct {
    mol: Mol,
    hyb: []i8,
    total_degree: []u8,
    total_valence: []i32,
    /// Rings in the order ring perception gives them, each with whether all
    /// its bonds (but the closing one, as RDKit checks) are aromatic.
    rings: []const []const AtomIdx,
    ring_aromatic: []bool,
    ring_count: []const u16,
    types: []u8,
    formal_charges: []f64,
    partial_charges: []f64,
    valid: bool,
    /// Scratch space of `formalChargeOf`.
    scratch: []bool,

    /// Everything is allocated in `arena`.
    fn init(arena: Allocator, source: *Mol) Error!Typed {
        var self = try initAromatic(arena, source);
        const n = source.numAtoms();
        @memset(self.types, 0);
        @memset(self.formal_charges, 0);
        @memset(self.partial_charges, 0);
        for (0..n) |i| {
            const idx: AtomIdx = @intCast(i);
            if (self.z(idx) != 1) {
                self.types[i] = self.heavyAtomType(idx);
                if (self.types[i] == 0) self.valid = false;
            }
        }
        for (0..n) |i| {
            const idx: AtomIdx = @intCast(i);
            if (self.z(idx) == 1) {
                self.types[i] = self.hydrogenType(idx);
                if (self.types[i] == 0) self.valid = false;
            }
        }
        if (self.valid) self.computeCharges();
        return self;
    }

    /// The first half of `init`: the molecule with MMFF's aromaticity, no
    /// atom types yet.
    fn initAromatic(arena: Allocator, source: *Mol) Error!Typed {
        const n = source.numAtoms();
        const conjugated = try arena.alloc(bool, source.numBonds());
        stereo.findConjugatedBonds(source, conjugated);
        const hyb = try arena.alloc(i8, n);
        const total_degree = try arena.alloc(u8, n);
        const total_valence = try arena.alloc(i32, n);
        for (source.atoms.items, 0..) |a, i| {
            const idx: AtomIdx = @intCast(i);
            hyb[i] = topological.hybridization(source, conjugated, idx);
            total_degree[i] = @intCast(@min(255, source.degree(idx) + a.totalHs()));
            const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
            total_valence[i] = @as(i32, a.explicit_valence) + implicit;
        }

        var mol = try source.clone(arena);
        const info = try mol.ringInfo();
        var any_aromatic = false;
        for (mol.atoms.items) |a| any_aromatic = any_aromatic or a.is_aromatic;
        if (any_aromatic) {
            kekulize_mod.kekulize(arena, &mol, info) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CannotKekulize,
            };
        }
        for (mol.atoms.items) |*a| a.is_aromatic = false;
        for (mol.bonds.items) |*b| {
            if (b.order == .aromatic) b.order = .single;
            b.is_aromatic = false;
        }

        var self: Typed = .{
            .mol = mol,
            .hyb = hyb,
            .total_degree = total_degree,
            .total_valence = total_valence,
            .rings = undefined,
            .ring_aromatic = undefined,
            .ring_count = undefined,
            .types = try arena.alloc(u8, n),
            .formal_charges = try arena.alloc(f64, n),
            .partial_charges = try arena.alloc(f64, n),
            .valid = true,
            .scratch = try arena.alloc(bool, n),
        };
        const ring_info = try self.mol.ringInfo();
        const rings = try arena.alloc([]const AtomIdx, ring_info.atom_rings.len);
        for (ring_info.atom_rings, 0..) |r, i| rings[i] = r;
        self.rings = rings;
        self.ring_count = ring_info.atom_ring_count;
        try self.setAromaticity(arena);
        self.ring_aromatic = try arena.alloc(bool, rings.len);
        for (rings, 0..) |r, i| self.ring_aromatic[i] = self.isRingAromatic(r);
        return self;
    }

    fn z(self: *const Typed, a: AtomIdx) u8 {
        return self.mol.atoms.items[a].atomic_num;
    }

    fn isAromatic(self: *const Typed, a: AtomIdx) bool {
        return self.mol.atoms.items[a].is_aromatic;
    }

    fn bondsOf(self: *const Typed, a: AtomIdx) []const BondIdx {
        return self.mol.bondsOf(a);
    }

    fn other(self: *const Typed, a: AtomIdx, b: BondIdx) AtomIdx {
        return self.mol.neighbor(a, b);
    }

    fn order(self: *const Typed, b: BondIdx) BondOrder {
        return self.mol.bonds.items[b].order;
    }

    fn degree(self: *const Typed, a: AtomIdx) u32 {
        return self.mol.degree(a);
    }

    fn bondBetween(self: *const Typed, a: AtomIdx, b: AtomIdx) ?BondIdx {
        return self.mol.bondBetween(a, b);
    }

    fn orderBetween(self: *const Typed, a: AtomIdx, b: AtomIdx) BondOrder {
        return self.order(self.bondBetween(a, b).?);
    }

    fn ringContains(ring: []const AtomIdx, a: AtomIdx) bool {
        return std.mem.indexOfScalar(AtomIdx, ring, a) != null;
    }

    /// `isRingAromatic`: every bond along the ring is aromatic (the bond
    /// that closes it is not looked at).
    fn isRingAromatic(self: *const Typed, ring: []const AtomIdx) bool {
        for (0..ring.len - 1) |i| {
            if (self.orderBetween(ring[i], ring[i + 1]) != .aromatic) return false;
        }
        return true;
    }

    /// `RingInfo::isAtomInRingOfSize`.
    fn inRingOfSize(self: *const Typed, a: AtomIdx, size: usize) bool {
        for (self.rings) |r| {
            if (r.len == size and ringContains(r, a)) return true;
        }
        return false;
    }

    /// `RingMembershipSize::isAtomInAromaticRingOfSize`.
    fn inAromaticRingOfSize(self: *const Typed, a: AtomIdx, size: usize) bool {
        for (self.rings, self.ring_aromatic) |r, arom| {
            if (arom and r.len == size and ringContains(r, a)) return true;
        }
        return false;
    }

    /// `RingMembershipSize::areAtomsInSameRingOfSize` for two atoms.
    fn sameRingOfSize(self: *const Typed, size: usize, a: AtomIdx, b: AtomIdx) bool {
        for (self.rings) |r| {
            if (r.len == size and ringContains(r, a) and ringContains(r, b)) return true;
        }
        return false;
    }

    /// `isAtomNOxide`.
    fn isNOxide(self: *const Typed, a: AtomIdx) bool {
        if (self.z(a) != 7 or self.total_degree[a] < 3) return false;
        for (self.bondsOf(a)) |b| {
            const nb = self.other(a, b);
            if (self.z(nb) == 8 and self.total_degree[nb] == 1) return true;
        }
        return false;
    }

    fn explicitHs(self: *const Typed, a: AtomIdx) u32 {
        return self.mol.atoms.items[a].explicit_hs;
    }

    fn implicitHs(self: *const Typed, a: AtomIdx) u32 {
        const h = self.mol.atoms.items[a].implicit_hs;
        return if (h > 0) @intCast(h) else 0;
    }

    fn formalCharge(self: *const Typed, a: AtomIdx) i8 {
        return self.mol.atoms.items[a].formal_charge;
    }

    /// `setMMFFAromaticity`: rings with 4n+2 pi electrons counted from the
    /// Kekule structure, with exocyclic double bonds to atoms of rings found
    /// aromatic before counting one electron, repeated until nothing changes.
    /// Only the flags and bond orders are set: the explicit hydrogen counts
    /// RDKit adjusts afterwards matter only for implicit hydrogens.
    fn setAromaticity(self: *Typed, arena: Allocator) Allocator.Error!void {
        const rings = self.rings;
        const n = self.mol.numAtoms();
        const arom_atom = try arena.alloc(bool, n);
        @memset(arom_atom, false);
        const arom_ring = try arena.alloc(bool, rings.len);
        @memset(arom_ring, false);
        var all_set = false;
        var n_set: i64 = 0;
        var old_n_set: i64 = -1;
        while (!all_set and rings.len > 0 and n_set > old_n_set) {
            ring_loop: for (rings, 0..) |ring, ri| {
                var pi_e: u32 = 0;
                var nos_in_ring = false;
                var exo_double = false;
                for (ring, 0..) |a, j| {
                    const za = self.z(a);
                    if (za == 7 or za == 8 or (za == 16 and self.degree(a) == 2)) nos_in_ring = true;
                    const next = if (j == ring.len - 1) ring[0] else ring[j + 1];
                    if (self.orderBetween(a, next) == .double) {
                        pi_e += 2;
                        continue;
                    }
                    if (za != 6 and !(za == 7 and self.total_valence[a] == 4)) continue;
                    for (self.bondsOf(a)) |b| {
                        const nb = self.other(a, b);
                        if (ringContains(ring, nb)) continue;
                        if (self.order(b) == .single) continue;
                        if (self.ring_count[nb] > 0 and !arom_atom[nb]) continue :ring_loop;
                        if (self.order(b) == .double) {
                            if (self.isAromatic(nb)) pi_e += 1 else exo_double = true;
                        }
                    }
                }
                var can_be_aromatic = true;
                for (ring) |a| {
                    arom_atom[a] = true;
                    const za = self.z(a);
                    if ((za == 6 or za == 7) and self.hyb[a] != 2) can_be_aromatic = false;
                }
                if (!can_be_aromatic) continue;
                if (nos_in_ring and !exo_double and ring.len % 2 == 1) pi_e += 2;
                if (pi_e > 2 and (pi_e - 2) % 4 == 0) {
                    arom_ring[ri] = true;
                    for (ring) |a| self.mol.atoms.items[a].is_aromatic = true;
                }
            }
            old_n_set = n_set;
            n_set = 0;
            all_set = true;
            for (rings) |ring| {
                for (ring) |a| {
                    if (arom_atom[a]) n_set += 1 else all_set = false;
                }
            }
        }
        for (rings, arom_ring) |ring, arom| {
            if (!arom) continue;
            for (ring, 0..) |a, j| {
                const next = if (j == ring.len - 1) ring[0] else ring[j + 1];
                const b = self.bondBetween(a, next).?;
                self.mol.bonds.items[b].order = .aromatic;
                self.mol.bonds.items[b].is_aromatic = true;
            }
        }
    }

    const AtomList = struct {
        items: [64]AtomIdx = undefined,
        len: usize = 0,

        fn append(self: *AtomList, a: AtomIdx) void {
            if (self.len < self.items.len) {
                self.items[self.len] = a;
                self.len += 1;
            }
        }

        fn slice(self: *const AtomList) []const AtomIdx {
            return self.items[0..self.len];
        }
    };

    /// Oxygen, sulfur or three-coordinate nitrogen that is not an N-oxide:
    /// the heteroatoms that decide the types in five-membered aromatic rings.
    fn isRingHetero(self: *const Typed, a: AtomIdx) bool {
        const za = self.z(a);
        return za == 8 or za == 16 or (za == 7 and self.total_degree[a] == 3 and !self.isNOxide(a));
    }

    /// The type of an atom in an aromatic ring (`setMMFFHeavyAtomType`, first
    /// part), or 0.
    fn aromaticType(self: *const Typed, a: AtomIdx) u8 {
        const za = self.z(a);
        if (self.inAromaticRingOfSize(a, 5)) {
            var alpha: AtomList = .{};
            var beta: AtomList = .{};
            var alpha_or_beta_in_same_ring = false;
            var is_alpha_os = false;
            var is_beta_os = false;
            if (za == 6 or za == 7) {
                for (self.bondsOf(a)) |b| {
                    const nb = self.other(a, b);
                    if (!self.inAromaticRingOfSize(nb, 5)) continue;
                    if (self.sameRingOfSize(5, a, nb) and self.isRingHetero(nb)) alpha.append(nb);
                    for (self.bondsOf(nb)) |b2| {
                        const nb2 = self.other(nb, b2);
                        if (nb2 == a) continue;
                        if (!self.inAromaticRingOfSize(nb2, 5)) continue;
                        if (self.sameRingOfSize(5, a, nb2) and self.isRingHetero(nb2)) beta.append(nb2);
                    }
                }
                for (alpha.slice()) |x| is_alpha_os = is_alpha_os or self.z(x) == 8 or self.z(x) == 16;
                for (beta.slice()) |x| is_beta_os = is_beta_os or self.z(x) == 8 or self.z(x) == 16;
                if (alpha.len > 0 and beta.len > 0) {
                    outer: for (alpha.slice()) |x| {
                        for (beta.slice()) |y| {
                            if (self.sameRingOfSize(5, x, y)) {
                                alpha_or_beta_in_same_ring = true;
                                break :outer;
                            }
                        }
                    }
                }
            }
            switch (za) {
                6 => carbon: {
                    if (beta.len == 0) {
                        // CIM+: carbon between the nitrogens of imidazolium.
                        var n_n: u32 = 0;
                        var n_charged: u32 = 0;
                        var n_in_5: u32 = 0;
                        var n_in_6: u32 = 0;
                        for (self.bondsOf(a)) |b| {
                            const nb = self.other(a, b);
                            if (self.z(nb) == 7 and self.total_degree[nb] == 3) {
                                n_n += 1;
                                if (self.formalCharge(nb) > 0 and !self.isNOxide(nb)) n_charged += 1;
                                if (self.inAromaticRingOfSize(nb, 5)) n_in_5 += 1;
                                if (self.inAromaticRingOfSize(nb, 6)) n_in_6 += 1;
                            }
                        }
                        if (((n_n == 2 and n_in_5 > 0) or (n_n == 3 and n_in_5 == 2)) and n_charged > 0 and n_in_6 == 0) return 80;
                    }
                    if (alpha.len == beta.len) {
                        var surrounded_by_benzene_c = true;
                        var surrounded_by_arom = true;
                        for (self.bondsOf(a)) |b| {
                            const nb = self.other(a, b);
                            if (self.z(nb) != 6 or !self.inRingOfSize(nb, 6)) surrounded_by_benzene_c = false;
                            if (self.sameRingOfSize(5, a, nb) and !self.isAromatic(nb)) surrounded_by_arom = false;
                        }
                        if ((alpha.len == 0 and beta.len == 0 and !surrounded_by_benzene_c and surrounded_by_arom) or
                            (alpha.len > 0 and beta.len > 0 and (!alpha_or_beta_in_same_ring or (!is_alpha_os and !is_beta_os))))
                        {
                            return 78; // C5
                        }
                    }
                    if (alpha.len > 0 and (beta.len == 0 or is_alpha_os)) return 63; // C5A
                    if (beta.len > 0 and (alpha.len == 0 or is_beta_os)) return 64; // C5B
                    break :carbon;
                },
                7 => nitrogen: {
                    if (self.isNOxide(a)) return 82; // N5AX, N5BX, N5OX
                    if (alpha.len == 0 and beta.len == 0) {
                        // NPYL, or N5M in an aromatic anion.
                        return if (self.total_degree[a] == 3) 39 else 76;
                    }
                    if (self.total_degree[a] == 3 and alpha.len != beta.len) return 81; // NIM+, N5A+, N5B+, N5+
                    if (alpha.len > 0 and (beta.len == 0 or is_alpha_os)) return 65; // N5A
                    if (beta.len > 0 and (alpha.len == 0 or is_beta_os)) return 66; // N5B
                    if (alpha.len > 0 and beta.len > 0) return 79; // N5
                    break :nitrogen;
                },
                8 => return 59, // OFUR
                16 => return 44, // STHI
                else => {},
            }
        }
        if (self.inAromaticRingOfSize(a, 6)) {
            switch (za) {
                6 => return 37, // CB
                7 => {
                    if (self.isNOxide(a)) return 69; // NPOX
                    if (self.total_degree[a] == 3) return 58; // NPD+
                    return 38; // NPYD
                },
                else => {},
            }
        }
        return 0;
    }

    /// `setMMFFHeavyAtomType`.
    fn heavyAtomType(self: *const Typed, a: AtomIdx) u8 {
        if (self.isAromatic(a)) {
            const t = self.aromaticType(a);
            if (t != 0) return t;
        }
        const td = self.total_degree[a];
        const valence = self.total_valence[a];
        return switch (self.z(a)) {
            3 => if (self.degree(a) == 0) 92 else 0, // LI+
            6 => self.carbonType(a, td),
            7 => self.nitrogenType(a, td, valence),
            8 => self.oxygenType(a, td, valence),
            9 => switch (self.degree(a)) {
                1 => 11, // F
                0 => 89, // F-
                else => 0,
            },
            11 => if (self.degree(a) == 0) 93 else 0, // NA+
            12 => if (self.degree(a) == 0) 99 else 0, // MG+2
            14 => 19, // SI
            15 => switch (td) {
                4 => 25, // PO4, PO3, PO2, PO, PTET
                3 => 26, // P
                2 => 75, // -P=C
                else => 0,
            },
            16 => self.sulfurType(a, td),
            17 => blk: {
                if (td == 4) {
                    var n_o: u32 = 0;
                    for (self.bondsOf(a)) |b| {
                        if (self.z(self.other(a, b)) == 8) n_o += 1;
                    }
                    if (n_o == 4) break :blk 77; // CLO4
                }
                if (td == 1) break :blk 12; // CL
                if (self.degree(a) == 0) break :blk 90; // CL-
                break :blk 0;
            },
            19 => if (self.degree(a) == 0) 94 else 0, // K+
            20 => if (self.degree(a) == 0) 96 else 0, // CA+2
            26 => if (self.degree(a) == 0) switch (self.formalCharge(a)) {
                2 => 87, // FE+2
                3 => 88, // FE+3
                else => 0,
            } else 0,
            29 => if (self.degree(a) == 0) switch (self.formalCharge(a)) {
                1 => 97, // CU+1
                2 => 98, // CU+2
                else => 0,
            } else 0,
            30 => if (self.degree(a) == 0) 95 else 0, // ZN+2
            35 => switch (self.degree(a)) {
                1 => 13, // BR
                0 => 91, // BR-
                else => 0,
            },
            53 => if (self.degree(a) == 1) 14 else 0, // I
            else => 0,
        };
    }

    fn carbonType(self: *const Typed, a: AtomIdx, td: u8) u8 {
        switch (td) {
            4 => {
                if (self.inRingOfSize(a, 3)) return 22; // CR3R
                if (self.inRingOfSize(a, 4)) return 20; // CR4R
                return 1; // CR
            },
            3 => {
                var n_n2: u32 = 0;
                var n_n3: u32 = 0;
                var n_o: u32 = 0;
                var n_s: u32 = 0;
                var double_bonded: u8 = 0;
                for (self.bondsOf(a)) |b| {
                    const nb = self.other(a, b);
                    if (self.order(b) == .double) double_bonded = self.z(nb);
                    if (self.total_degree[nb] == 1) {
                        if (self.z(nb) == 8) {
                            n_o += 1;
                        } else if (self.z(nb) == 16) {
                            n_s += 1;
                        }
                    } else if (self.z(nb) == 7) {
                        if (self.total_degree[nb] == 3) {
                            n_n3 += 1;
                        } else if (self.total_degree[nb] == 2 and self.order(b) == .double) {
                            n_n2 += 1;
                        }
                    }
                }
                if (n_n3 >= 2 and n_n2 == 0 and double_bonded == 7) return 57; // CNN+, CGD+
                if (n_o == 2 or n_s == 2) return 41; // CO2M, CS2M
                if (self.inRingOfSize(a, 4) and double_bonded == 6) return 30; // CR4E
                if (double_bonded == 7 or double_bonded == 8 or double_bonded == 15 or double_bonded == 16) return 3; // C=O and friends
                return 2; // C=C, CSP2
            },
            2 => return 4, // CSP, =C=
            1 => return 60, // C%-
            else => return 0,
        }
    }

    fn countTerminalO(self: *const Typed, a: AtomIdx) u32 {
        var n: u32 = 0;
        for (self.bondsOf(a)) |b| {
            const nb = self.other(a, b);
            if (self.z(nb) == 8 and self.total_degree[nb] == 1) n += 1;
        }
        return n;
    }

    fn nitrogenType(self: *const Typed, a: AtomIdx, td: u8, valence: i32) u8 {
        var n_term_o: u32 = 0;
        var is_nso2_nso3_ncn = false;
        for (self.bondsOf(a)) |b| {
            const nb = self.other(a, b);
            if (self.z(nb) == 8 and self.total_degree[nb] == 1) n_term_o += 1;
            if (valence >= 3 and (self.z(nb) == 15 or self.z(nb) == 16)) {
                const n_o = self.countTerminalO(nb);
                if (!is_nso2_nso3_ncn) is_nso2_nso3_ncn = n_o >= 2;
            }
        }
        if (td == 4) {
            if (self.isNOxide(a)) return 68; // N3OX
            return 34; // NR+
        }
        if (td == 3) {
            if (valence >= 4) {
                var double_bonded_cn = false;
                for (self.bondsOf(a)) |b| {
                    const nb = self.other(a, b);
                    if (self.order(b) != .double) continue;
                    double_bonded_cn = self.z(nb) == 7 or self.z(nb) == 6;
                    if (self.z(nb) == 6) {
                        for (self.bondsOf(nb)) |b2| {
                            if (!double_bonded_cn) break;
                            const nb2 = self.other(nb, b2);
                            if (nb2 == a) continue;
                            double_bonded_cn = !(self.z(nb2) == 7 and self.total_degree[nb2] == 3);
                        }
                    }
                }
                if (n_term_o == 1) return 67; // N2OX
                if (n_term_o >= 2) return 45; // NO2, NO3
                if (double_bonded_cn) return 54; // N+=C, N+=N
            }
            if (valence >= 3) {
                var is_nco_or_ncs = false;
                var is_ncn_plus = false;
                var is_ngd_plus = false;
                var is_nnn_or_nnc = false;
                var is_nbr_c = false;
                var is_nbr_benzene_c = false;
                var element_double_bonded_to_c: u8 = 0;
                var element_triple_bonded_to_c: u8 = 0;
                var n_n2_to_c: u32 = 0;
                var n_n3_to_c: u32 = 0;
                var n_o_to_c: u32 = 0;
                var n_s_to_c: u32 = 0;
                for (self.bondsOf(a)) |b| {
                    const nb = self.other(a, b);
                    if (self.z(nb) == 6) {
                        is_nbr_c = true;
                        if (self.isAromatic(nb) and self.inRingOfSize(nb, 6)) is_nbr_benzene_c = true;
                        n_n2_to_c = 0;
                        n_n3_to_c = 0;
                        n_o_to_c = 0;
                        n_s_to_c = 0;
                        var n_charged: u32 = 0;
                        var n_in_6: u32 = 0;
                        for (self.bondsOf(nb)) |b2| {
                            const nb2 = self.other(nb, b2);
                            const o2 = self.order(b2);
                            const z2 = self.z(nb2);
                            if (o2 == .double and (z2 == 8 or z2 == 16)) is_nco_or_ncs = true;
                            if (o2 == .double or (o2 == .aromatic and (z2 == 6 or (z2 == 7 and self.ring_count[nb2] == 1)))) {
                                element_double_bonded_to_c = z2;
                            }
                            if (o2 == .triple) element_triple_bonded_to_c = z2;
                            if (z2 == 7 and self.total_degree[nb2] == 3) {
                                if (self.formalCharge(nb2) == 1) n_charged += 1;
                                if (self.inAromaticRingOfSize(nb, 6)) n_in_6 += 1;
                                var n_o_to_n3: u32 = 0;
                                for (self.bondsOf(nb2)) |b3| {
                                    if (self.z(self.other(nb2, b3)) == 8) n_o_to_n3 += 1;
                                }
                                if (n_o_to_n3 < 2) n_n3_to_c += 1;
                            }
                            if (z2 == 7 and self.total_degree[nb2] == 2 and (o2 == .double or o2 == .aromatic)) n_n2_to_c += 1;
                            if (self.isAromatic(nb2)) {
                                if (z2 == 8) n_o_to_c += 1;
                                if (z2 == 16) n_s_to_c += 1;
                            }
                        }
                        if (element_double_bonded_to_c == 7) {
                            if (n_n3_to_c == 2 and n_n2_to_c == 0 and n_charged > 0 and n_in_6 == 0 and self.total_degree[nb] < 4) {
                                is_ncn_plus = true;
                            }
                            if (n_n3_to_c == 3) is_ngd_plus = true;
                        }
                    }
                    if (self.z(nb) == 7) {
                        var n_n_to_n: u32 = 0;
                        var n_o_to_n: u32 = 0;
                        var n_s_to_n: u32 = 0;
                        for (self.bondsOf(nb)) |b2| {
                            const nb2 = self.other(nb, b2);
                            if (self.order(b2) != .double) continue;
                            if (self.z(nb2) == 6) {
                                for (self.bondsOf(nb2)) |b3| {
                                    const nb3 = self.other(nb2, b3);
                                    if (nb3 == nb) continue;
                                    switch (self.z(nb3)) {
                                        7 => n_n_to_n += 1,
                                        8 => n_o_to_n += 1,
                                        16 => n_s_to_n += 1,
                                        else => {},
                                    }
                                }
                                if (n_o_to_n == 0 and n_s_to_n == 0 and n_n_to_n == 0 and !is_nbr_benzene_c) is_nnn_or_nnc = true;
                            }
                            if (self.z(nb2) == 7 and !is_nbr_benzene_c) is_nnn_or_nnc = true;
                        }
                    }
                }
                if (is_nbr_c) {
                    if (element_triple_bonded_to_c == 7) is_nso2_nso3_ncn = true;
                    if (is_ncn_plus) return 55; // NCN+
                    if (is_ngd_plus) return 56; // NGD+
                    if (!is_nco_or_ncs and !is_nso2_nso3_ncn and
                        ((n_o_to_c == 0 and n_s_to_c == 0 and is_nbr_benzene_c) or
                            element_double_bonded_to_c == 6 or element_double_bonded_to_c == 7 or
                            element_double_bonded_to_c == 15 or element_triple_bonded_to_c == 6))
                    {
                        return 40; // NC=C, NC=N, NC=P, NC%C
                    }
                }
                if (!is_nso2_nso3_ncn and (is_nco_or_ncs or is_nnn_or_nnc)) return 10; // NC=O, NC=S, NN=C, NN=N
            }
        }
        if (td == 2) {
            if (valence == 4) {
                for (self.bondsOf(a)) |b| {
                    if (self.order(b) == .triple) return 61; // NR%
                }
                return 53; // =N=
            }
            if (valence == 3) {
                var is_nitroso = false;
                var is_imine_or_azo = false;
                for (self.bondsOf(a)) |b| {
                    const nb = self.other(a, b);
                    if (self.order(b) == .double) {
                        is_nitroso = self.z(nb) == 8 and n_term_o == 1;
                        is_imine_or_azo = self.z(nb) == 6 or self.z(nb) == 7;
                    }
                }
                if (is_nitroso and !is_imine_or_azo) return 46; // N=O
                if (is_imine_or_azo) return 9; // N=C, N=N
            }
            if (valence >= 2) {
                var is_nso = false;
                for (self.bondsOf(a)) |b| {
                    if (is_nso) break;
                    const nb = self.other(a, b);
                    if (self.z(nb) == 16) is_nso = self.countTerminalO(nb) == 1;
                }
                if (is_nso) return 48; // NSO
                if (!is_nso2_nso3_ncn) return 62; // NM
            }
        }
        if (is_nso2_nso3_ncn) return 43; // NSO2, NSO3, NC%N
        if (td == 1) {
            var is_nsp = false;
            var is_nazt = false;
            for (self.bondsOf(a)) |b| {
                if (is_nsp or is_nazt) break;
                const nb = self.other(a, b);
                is_nsp = self.order(b) == .triple;
                if (self.z(nb) == 7 and self.total_degree[nb] == 2) {
                    for (self.bondsOf(nb)) |b2| {
                        if (is_nazt) break;
                        const nb2 = self.other(nb, b2);
                        is_nazt = (self.z(nb2) == 7 and self.total_degree[nb2] == 2) or
                            (self.z(nb2) == 6 and self.total_degree[nb2] == 3);
                    }
                }
            }
            if (is_nsp) return 42; // NSP
            if (is_nazt) return 47; // NAZT
        }
        return 8; // NR
    }

    fn oxygenType(self: *const Typed, a: AtomIdx, td: u8, valence: i32) u8 {
        if (td == 3) return 49; // O+
        if (td == 2) {
            if (valence == 3) return 51; // O=+
            var n_h: u32 = 0;
            for (self.bondsOf(a)) |b| {
                if (self.z(self.other(a, b)) == 1) n_h += 1;
            }
            if (n_h + self.implicitHs(a) == 2) return 70; // OH2
            return 6; // OR, OC=O, OC=C, ...
        }
        if (self.degree(a) > 1) return 0;
        var n_n: u32 = 0;
        var n_o: u32 = 0;
        var n_s: u32 = 0;
        var oxide_h = self.explicitHs(a) + self.implicitHs(a) > 0;
        var carboxylate = false;
        var carbonyl = false;
        var oxide_c = false;
        var nitroso = false;
        var oxide_n = false;
        var n_oxide = false;
        var nitro = false;
        var thiosulfinate = false;
        var sulfate = false;
        var sulfoxide = false;
        var phosphate_or_perchlorate = false;
        for (self.bondsOf(a)) |b| {
            if (oxide_c or oxide_n or oxide_h or carboxylate or nitro or n_oxide or thiosulfinate or
                sulfate or phosphate_or_perchlorate or carbonyl or nitroso or sulfoxide) break;
            const nb = self.other(a, b);
            const zn = self.z(nb);
            const o = self.order(b);
            if (zn == 6 or zn == 7 or zn == 16) {
                for (self.bondsOf(nb)) |b2| {
                    const nb2 = self.other(nb, b2);
                    if (self.z(nb2) == 7 and self.total_degree[nb2] == 2) n_n += 1;
                    if (self.z(nb2) == 8 and self.total_degree[nb2] == 1) n_o += 1;
                    if (self.z(nb2) == 16 and self.total_degree[nb2] == 1) n_s += 1;
                }
            }
            oxide_h = zn == 1;
            if (zn == 6) {
                carboxylate = n_o == 2;
                carbonyl = o == .double;
                oxide_c = o == .single and n_o == 1;
            }
            if (zn == 7) {
                nitroso = o == .double;
                if (o == .single and n_o == 1) {
                    oxide_n = self.total_degree[nb] == 2 or self.total_valence[nb] == 3;
                    n_oxide = self.total_valence[nb] == 4;
                }
                nitro = n_o >= 2;
            }
            if (zn == 16) {
                thiosulfinate = n_s == 1;
                sulfate = o == .single or (o == .double and n_o + n_n > 1);
                sulfoxide = o == .double and n_o + n_n == 1;
            }
            phosphate_or_perchlorate = zn == 15 or zn == 17;
        }
        if (oxide_c or oxide_n or oxide_h) return 35; // OM, OM2
        if (carboxylate or nitro or n_oxide or thiosulfinate or sulfate or phosphate_or_perchlorate) return 32; // O2CM, ONX, O2N, ...
        if (carbonyl or nitroso or sulfoxide) return 7; // O=C, O=N, O=S
        return 0;
    }

    fn sulfurType(self: *const Typed, a: AtomIdx, td: u8) u8 {
        if (td == 3 or td == 4) {
            var n_o_or_n: u32 = 0;
            var n_s: u32 = 0;
            var c_double = false;
            for (self.bondsOf(a)) |b| {
                const nb = self.other(a, b);
                if (self.z(nb) == 6 and self.order(b) == .double) c_double = true;
                if ((self.degree(nb) == 1 and self.z(nb) == 8) or (self.total_degree[nb] == 2 and self.z(nb) == 7)) n_o_or_n += 1;
                if (self.degree(nb) == 1 and self.z(nb) == 16) n_s += 1;
            }
            if ((td == 3 and n_o_or_n == 2 and c_double) or td == 4) return 18; // =SO2, SO2, ...
            if ((n_o_or_n > 0 and n_s > 0) or (n_o_or_n == 2 and !c_double)) return 73; // SSOM, SO2M
            return 17; // S=O, >S=N
        }
        if (td == 2) {
            for (self.bondsOf(a)) |b| {
                if (self.z(self.other(a, b)) == 8 and self.order(b) == .double) return 74; // =S=O
            }
            return 15; // S
        }
        if (self.degree(a) == 1) {
            var n_term_s: u32 = 0;
            var c_double = false;
            for (self.bondsOf(a)) |b| {
                const nb = self.other(a, b);
                for (self.bondsOf(nb)) |b2| {
                    const nb2 = self.other(nb, b2);
                    if (self.z(nb2) == 16 and self.total_degree[nb2] == 1) n_term_s += 1;
                }
                if (self.z(nb) == 6 and self.order(b) == .double) c_double = true;
            }
            if (c_double and n_term_s != 2) return 16; // S=C
            return 72; // S-P, SM, SSMO
        }
        return 0;
    }

    /// `setMMFFHydrogenType`.
    fn hydrogenType(self: *const Typed, a: AtomIdx) u8 {
        var atom_type: u8 = 0;
        for (self.bondsOf(a)) |b| {
            const nb = self.other(a, b);
            switch (self.z(nb)) {
                6, 14 => atom_type = 5, // HC, HSI
                7 => atom_type = switch (self.types[nb]) {
                    8, 39, 62, 67, 68 => 23, // HNR, HPYL, HNOX
                    34, 54, 55, 56, 58, 81 => 36, // HNR+, HNN+, HGD+, HIM+
                    9 => 27, // HN=N, HN=C
                    else => 28, // HNCC, HNCO, HNSO, ...
                },
                8 => atom_type = switch (self.types[nb]) {
                    49 => 50, // HO+
                    51 => 52, // HO=+
                    70 => 31, // HOH
                    6 => blk: {
                        var hocc_or_hocn = false;
                        var hoco = false;
                        var hop = false;
                        var hos = false;
                        for (self.bondsOf(nb)) |b2| {
                            const nb2 = self.other(nb, b2);
                            if (self.z(nb2) == 6) {
                                for (self.bondsOf(nb2)) |b3| {
                                    const nb3 = self.other(nb2, b3);
                                    if (nb3 == nb) continue;
                                    const o3 = self.order(b3);
                                    const z3 = self.z(nb3);
                                    if ((z3 == 6 or z3 == 7) and (o3 == .double or o3 == .aromatic)) hocc_or_hocn = true;
                                    if (z3 == 8 and o3 == .double) hoco = true;
                                }
                            }
                            if (self.z(nb2) == 15) hop = true;
                            if (self.z(nb2) == 16) hos = true;
                        }
                        if (hoco or hop) break :blk 24; // HOCO, HOP
                        if (hocc_or_hocn) break :blk 29; // HOCC, HOCN
                        if (hos) break :blk 33; // HOS
                        break :blk 21; // HO, HOR
                    },
                    else => 21,
                },
                15, 16 => atom_type = 71, // HP, HS, HS=N
                else => {},
            }
        }
        return atom_type;
    }

    /// `computeMMFFCharges`: formal charges by type, then partial charges
    /// from bond charge increments.
    fn computeCharges(self: *Typed) void {
        const n = self.mol.numAtoms();
        for (0..n) |i| {
            const idx: AtomIdx = @intCast(i);
            self.formal_charges[i] = self.formalChargeOf(idx);
        }
        for (0..n) |i| {
            const idx: AtomIdx = @intCast(i);
            const t = self.types[i];
            var q0 = self.formal_charges[i];
            const m: f64 = @floatFromInt(propOf(t).?.crd);
            const v = pbciOf(t).?.fcadj;
            var sum_formal: f64 = 0;
            var sum_partial: f64 = 0;
            if (isDoubleZero(v)) {
                for (self.bondsOf(idx)) |b| {
                    const nb = self.other(idx, b);
                    const fc = self.formal_charges[nb];
                    if (fc < 0.0) q0 += fc / (2.0 * @as(f64, @floatFromInt(self.degree(nb))));
                }
            }
            if (t == 62) {
                for (self.bondsOf(idx)) |b| {
                    const fc = self.formal_charges[self.other(idx, b)];
                    if (fc > 0.0) q0 -= fc / 2.0;
                }
            }
            for (self.bondsOf(idx)) |b| {
                const nb = self.other(idx, b);
                const nt = self.types[nb];
                const bt = self.bondType(b);
                const chg = chgParams(bt, t, nt);
                sum_partial += if (chg.params) |c|
                    @as(f64, @floatFromInt(chg.sign)) * c.bci
                else
                    pbciOf(t).?.pbci - pbciOf(nt).?.pbci;
                sum_formal += self.formal_charges[nb];
            }
            self.partial_charges[i] = (1.0 - m * v) * q0 + v * sum_formal + sum_partial;
        }
    }

    fn formalChargeOf(self: *Typed, idx: AtomIdx) f64 {
        switch (self.types[idx]) {
            32, 72 => {
                for (self.bondsOf(idx)) |b| {
                    const nb = self.other(idx, b);
                    const nt = self.types[nb];
                    var n_sec_n: i32 = 0;
                    var n_term_os: i32 = 0;
                    for (self.bondsOf(nb)) |b2| {
                        const nb2 = self.other(nb, b2);
                        if (self.z(nb2) == 7 and self.degree(nb2) == 2 and !self.isAromatic(nb2)) n_sec_n += 1;
                        if ((self.z(nb2) == 8 or self.z(nb2) == 16) and self.degree(nb2) == 1) n_term_os += 1;
                    }
                    if (self.z(nb) == 16 and n_term_os == 2 and n_sec_n == 1) n_sec_n = 0;
                    const os: f64 = @floatFromInt(n_term_os);
                    if (self.z(nb) == 6 and n_term_os > 0) {
                        return if (n_term_os == 1) -1.0 else -((os - 1.0) / os);
                    }
                    if (nt == 45 and n_term_os == 3) return -1.0 / 3.0;
                    if (nt == 25 and n_term_os > 0) {
                        return if (n_term_os == 1) 0.0 else -((os - 1.0) / os);
                    }
                    if (nt == 18 and n_term_os > 0) {
                        const sum = n_sec_n + n_term_os;
                        return if (sum == 2) 0.0 else -(@as(f64, @floatFromInt(sum - 2)) / os);
                    }
                    if (nt == 73 and n_term_os > 0) {
                        return if (n_term_os == 1) 0.0 else -((os - 1.0) / os);
                    }
                    if (nt == 77 and n_term_os > 0) return -(1.0 / os);
                }
                return 0.0;
            },
            76 => {
                // N5M: the charge is shared by the N5M nitrogens of the
                // first ring through the atom.
                for (self.rings) |ring| {
                    if (!ringContains(ring, idx)) continue;
                    var count: u32 = 0;
                    for (ring) |x| {
                        if (self.types[x] == 76) count += 1;
                    }
                    return if (count > 0) -(1.0 / @as(f64, @floatFromInt(count))) else 0.0;
                }
                return 0.0;
            },
            55, 56, 81 => {
                // The formal charge of the conjugated system of NCN+, NGD+
                // and NIM+ nitrogens (joined through CNN+ or CIM+ carbons),
                // shared among them.
                const n = self.mol.numAtoms();
                const conj = self.scratch;
                @memset(conj, false);
                conj[idx] = true;
                var charge: f64 = @floatFromInt(self.formalCharge(idx));
                var n_conj: u32 = 1;
                var old_n_conj: u32 = 0;
                while (n_conj > old_n_conj) {
                    old_n_conj = n_conj;
                    for (0..n) |ii| {
                        if (!conj[ii]) continue;
                        const ia: AtomIdx = @intCast(ii);
                        for (self.bondsOf(ia)) |b| {
                            const nb = self.other(ia, b);
                            const nt = self.types[nb];
                            if (nt != 57 and nt != 80) continue;
                            for (self.bondsOf(nb)) |b2| {
                                const nb2 = self.other(nb, b2);
                                const t2 = self.types[nb2];
                                if (t2 != 55 and t2 != 56 and t2 != 81) continue;
                                if (!conj[nb2]) {
                                    conj[nb2] = true;
                                    charge += @floatFromInt(self.formalCharge(nb2));
                                    n_conj += 1;
                                }
                            }
                        }
                    }
                }
                return charge / @as(f64, @floatFromInt(n_conj));
            },
            61 => {
                var charge: f64 = 0.0;
                for (self.bondsOf(idx)) |b| {
                    if (self.types[self.other(idx, b)] == 42) charge = 1.0;
                }
                return charge;
            },
            34, 49, 51, 54, 58, 92, 93, 94, 97 => return 1.0,
            87, 95, 96, 98, 99 => return 2.0,
            88 => return 3.0,
            35, 62, 89, 90, 91 => return -1.0,
            else => return 0.0,
        }
    }

    /// `getMMFFBondType`: 1 for a single bond between two atoms that may
    /// form multiple bonds or are aromatic.
    fn bondType(self: *const Typed, b: BondIdx) u8 {
        const bond = self.mol.bonds.items[b];
        if (bond.order != .single) return 0;
        const p1 = propOf(self.types[bond.begin]).?;
        const p2 = propOf(self.types[bond.end]).?;
        return @intFromBool((p1.sbmb != 0 and p2.sbmb != 0) or (p1.arom != 0 and p2.arom != 0));
    }

    fn bondTypeBetween(self: *const Typed, a: AtomIdx, b: AtomIdx) u8 {
        return self.bondType(self.bondBetween(a, b).?);
    }

    /// `isAngleInRingOfSize3or4`.
    fn angleRingSize(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx) u8 {
        if (self.bondBetween(i, j) == null or self.bondBetween(j, k) == null) return 0;
        if (self.bondBetween(k, i) != null) return 3;
        for (self.bondsOf(i)) |b1| {
            const x = self.other(i, b1);
            if (x == j) continue;
            for (self.bondsOf(k)) |b2| {
                if (self.other(k, b2) == x) return 4;
            }
        }
        return 0;
    }

    /// `isTorsionInRingOfSize4or5`.
    fn torsionRingSize(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) u8 {
        if (self.bondBetween(i, j) == null or self.bondBetween(j, k) == null or self.bondBetween(k, l) == null) return 0;
        if (self.bondBetween(l, i) != null) return 4;
        for (self.bondsOf(i)) |b1| {
            const x = self.other(i, b1);
            if (x == j) continue;
            for (self.bondsOf(l)) |b2| {
                const y = self.other(l, b2);
                if (y == k) continue;
                if (x == y) return 5;
            }
        }
        return 0;
    }

    /// `getMMFFAngleType`.
    fn angleType(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx) u8 {
        const sum = self.bondTypeBetween(i, j) + self.bondTypeBetween(j, k);
        var at = sum;
        const size = self.angleRingSize(i, j, k);
        if (size != 0) {
            at = size;
            if (sum != 0) at += sum + size - 2;
        }
        return at;
    }

    const TorsionType = struct { first: u8, second: u8 };

    /// `getMMFFTorsionType`.
    fn torsionType(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) TorsionType {
        const bond_jk = self.bondBetween(j, k).?;
        const bt_ij = self.bondTypeBetween(i, j);
        const bt_jk = self.bondType(bond_jk);
        const bt_kl = self.bondTypeBetween(k, l);
        var first = bt_jk;
        var second: u8 = 0;
        if (bt_jk == 0 and self.order(bond_jk) == .single and (bt_ij == 1 or bt_kl == 1)) first = 2;
        const size = self.torsionRingSize(i, j, k, l);
        if (size == 4 and !(self.bondBetween(i, k) != null or self.bondBetween(j, l) != null)) {
            second = first;
            first = 4;
        } else if (size == 5 and (self.types[i] == 1 or self.types[j] == 1 or self.types[k] == 1 or self.types[l] == 1)) {
            second = first;
            first = 5;
        }
        return .{ .first = first, .second = second };
    }

    const BondParams = struct { kb: f64, r0: f64 };

    /// `getMMFFBondStretchParams`, with the empirical rule as fallback.
    fn bondParams(self: *const Typed, b: BondIdx) ?BondParams {
        const bond = self.mol.bonds.items[b];
        const bt = self.bondType(b);
        var ti = self.types[bond.begin];
        var tj = self.types[bond.end];
        if (ti > tj) std.mem.swap(u8, &ti, &tj);
        if (lookup(params.Bond, &params.bond, pack(.{ ti, tj, bt }))) |p| return .{ .kb = p.kb, .r0 = p.r0 };
        return self.bondEmpiricalParams(bond.begin, bond.end);
    }

    /// `getMMFFBondStretchEmpiricalRuleParams`.
    fn bondEmpiricalParams(self: *const Typed, a1: AtomIdx, a2: AtomIdx) ?BondParams {
        const z1 = self.z(a1);
        const z2 = self.z(a2);
        const cov1 = lookup(params.CovRadPauEle, &params.cov_rad_pau_ele, z1) orelse return null;
        const cov2 = lookup(params.CovRadPauEle, &params.cov_rad_pau_ele, z2) orelse return null;
        const c: f64 = if (z1 == 1 or z2 == 1) 0.050 else 0.085;
        const dchi = @abs(cov1.chi - cov2.chi);
        // pow(|chi_i - chi_j|, 1.4)
        const pow_term = if (dchi == 0.0) 0.0 else dm.exp(1.4 * dm.log(dchi));
        const r0 = cov1.r0 + cov2.r0 - c * pow_term;
        const lo = @min(z1, z2);
        const hi = @max(z1, z2);
        if (lookup(params.Bndk, &params.bndk, pack(.{ lo, hi }))) |bndk| {
            const coeff = bndk.r0 / r0;
            const coeff2 = coeff * coeff;
            return .{ .r0 = r0, .kb = bndk.kb * coeff2 * coeff2 * coeff2 };
        }
        const r1 = periodicTableRowHL(z1);
        const r2 = periodicTableRowHL(z2);
        const hl = lookup(params.HerschbachLaurie, &params.herschbach_laurie, pack(.{ @min(r1, r2), @max(r1, r2) })) orelse return null;
        return .{ .r0 = r0, .kb = dm.exp(-(r0 - hl.a_ij) / hl.d_ij * ln10) };
    }

    const AngleParams = struct { ka: f64, theta0: f64 };

    /// `getMMFFAngleBendParams`.
    fn angleParams(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx) ?AngleParams {
        const at = self.angleType(i, j, k);
        const ti = self.types[i];
        const tj = self.types[j];
        const tk = self.types[k];
        var found: ?*const params.Angle = null;
        for (0..4) |iter| {
            var ci = defOf(ti).?[iter];
            var ck = defOf(tk).?[iter];
            if (ci > ck) std.mem.swap(u8, &ci, &ck);
            if (lookup(params.Angle, &params.angle, pack(.{ tj, ci, ck, at }))) |p| {
                found = p;
                break;
            }
        }
        if (found) |p| {
            if (!isDoubleZero(p.ka)) return .{ .ka = p.ka, .theta0 = p.theta0 };
        }
        const b1 = self.bondParams(self.bondBetween(i, j).?) orelse return if (found) |p| .{ .ka = p.ka, .theta0 = p.theta0 } else null;
        const b2 = self.bondParams(self.bondBetween(j, k).?) orelse return if (found) |p| .{ .ka = p.ka, .theta0 = p.theta0 } else null;
        return self.angleEmpiricalParams(found, propOf(tj).?, b1, b2, i, j, k);
    }

    /// `getMMFFAngleBendEmpiricalRuleParams`.
    fn angleEmpiricalParams(
        self: *const Typed,
        old: ?*const params.Angle,
        central: *const params.Prop,
        b1: BondParams,
        b2: BondParams,
        i: AtomIdx,
        j: AtomIdx,
        k: AtomIdx,
    ) AngleParams {
        const zs = [3]u8{ self.z(i), self.z(j), self.z(k) };
        const ring_size = self.angleRingSize(i, j, k);
        var theta0: f64 = undefined;
        if (old) |p| {
            theta0 = p.theta0;
        } else {
            theta0 = 120.0;
            switch (central.crd) {
                4 => theta0 = 109.45,
                2 => {
                    if (zs[1] == 8) {
                        theta0 = 105.0;
                    } else if (central.linh == 1) {
                        theta0 = 180.0;
                    }
                },
                3 => {
                    if (central.val == 3 and central.mltb == 0) {
                        theta0 = if (zs[1] == 7) 107.0 else 92.0;
                    }
                },
                else => {},
            }
            if (ring_size == 3) {
                theta0 = 60.0;
            } else if (ring_size == 4) {
                theta0 = 90.0;
            }
        }
        var zf = [3]f64{ 0, 0, 0 };
        var cf = [3]f64{ 0, 0, 0 };
        for (zs, 0..) |za, x| {
            switch (za) {
                1 => zf[x] = 1.395,
                6 => {
                    zf[x] = 2.494;
                    cf[x] = 1.016;
                },
                7 => {
                    zf[x] = 2.711;
                    cf[x] = 1.113;
                },
                8 => {
                    zf[x] = 3.045;
                    cf[x] = 1.337;
                },
                9 => zf[x] = 2.847,
                14 => {
                    zf[x] = 2.350;
                    cf[x] = 0.811;
                },
                15 => {
                    zf[x] = 2.350;
                    cf[x] = 1.068;
                },
                16 => {
                    zf[x] = 2.980;
                    cf[x] = 1.249;
                },
                17 => {
                    zf[x] = 2.909;
                    cf[x] = 1.078;
                },
                35 => zf[x] = 3.017,
                53 => zf[x] = 3.086,
                else => {},
            }
        }
        const r0_ij = b1.r0;
        const r0_jk = b2.r0;
        const d = (r0_ij - r0_jk) * (r0_ij - r0_jk) / ((r0_ij + r0_jk) * (r0_ij + r0_jk));
        const theta0_rad = deg2rad * theta0;
        var beta: f64 = 1.75;
        if (ring_size == 4) {
            beta *= 0.85;
        } else if (ring_size == 3) {
            beta *= 0.05;
        }
        const ka = beta * zf[0] * cf[1] * zf[2] / ((r0_ij + r0_jk) * theta0_rad * theta0_rad * dm.exp(2.0 * d));
        return .{ .ka = ka, .theta0 = theta0 };
    }

    const StbnParams = struct { kba_ijk: f64, kba_kji: f64 };

    /// `getMMFFStretchBendParams`: null when the term is left out.
    fn stretchBendParams(self: *const Typed, i: AtomIdx, j: AtomIdx, k: AtomIdx, b: *[2]BondParams, ang: *AngleParams) ?StbnParams {
        if (propOf(self.types[j]).?.linh != 0) return null;
        const t = [3]u8{ self.types[i], self.types[j], self.types[k] };
        const bij = self.bondBetween(i, j).?;
        const bjk = self.bondBetween(j, k).?;
        const bt = [2]u8{ self.bondType(bij), self.bondType(bjk) };
        b[0] = self.bondParams(bij) orelse return null;
        b[1] = self.bondParams(bjk) orelse return null;
        ang.* = self.angleParams(i, j, k) orelse return null;
        const at = self.angleType(i, j, k);
        const sbt = stretchBendType(at, if (t[0] <= t[2]) bt[0] else bt[1], if (t[0] < t[2]) bt[1] else bt[0]);
        var swap = false;
        var ci = t[0];
        var ck = t[2];
        if (t[0] > t[2]) {
            ci = t[2];
            ck = t[0];
            swap = true;
        } else if (t[0] == t[2]) {
            swap = bt[0] < bt[1];
        }
        var kba_ijk: f64 = undefined;
        var kba_kji: f64 = undefined;
        if (lookup(params.Stbn, &params.stbn, pack(.{ t[1], ci, ck, sbt }))) |p| {
            kba_ijk = p.kba_ijk;
            kba_kji = p.kba_kji;
        } else {
            const r = [3]u8{ periodicTableRow(self.z(i)), periodicTableRow(self.z(j)), periodicTableRow(self.z(k)) };
            swap = false;
            var r1 = r[0];
            var r3 = r[2];
            if (r1 > r3) {
                std.mem.swap(u8, &r1, &r3);
                swap = true;
            }
            const p = lookup(params.Stbn, &params.dfsb, pack(.{ r1, r[1], r3 })) orelse return null;
            kba_ijk = p.kba_ijk;
            kba_kji = p.kba_kji;
        }
        if (isDoubleZero(kba_ijk) and isDoubleZero(kba_kji)) return null;
        return if (swap) .{ .kba_ijk = kba_kji, .kba_kji = kba_ijk } else .{ .kba_ijk = kba_ijk, .kba_kji = kba_kji };
    }

    const TorParams = struct { v1: f64, v2: f64, v3: f64 };

    /// `MMFFTorCollection::getMMFFTorParams`, with its retry on the
    /// secondary torsion type.
    fn torsionTableParams(table: []const params.Tor, tt: TorsionType, ti: u8, tj: u8, tk: u8, tl: u8) ?*const params.Tor {
        var found: ?*const params.Tor = null;
        var iter: usize = 0;
        var max_iter: usize = 5;
        var can_tt = tt.first;
        while ((iter < max_iter and (found == null or max_iter == 4)) or (iter == 4 and tt.first == 5 and tt.second != 0)) {
            if (max_iter == 5 and iter == 4) {
                max_iter = 4;
                iter = 0;
                can_tt = tt.second;
            }
            // RDKit would read past the equivalence levels here.
            if (iter > 3) break;
            var i_wild = iter;
            var l_wild = iter;
            if (iter == 1) {
                i_wild = 1;
                l_wild = 3;
            } else if (iter == 2) {
                i_wild = 3;
                l_wild = 1;
            }
            var ci = defOf(ti).?[i_wild];
            var cj = tj;
            var ck = tk;
            var cl = defOf(tl).?[l_wild];
            if (cj > ck) {
                std.mem.swap(u8, &cj, &ck);
                std.mem.swap(u8, &ci, &cl);
            } else if (cj == ck and ci > cl) {
                std.mem.swap(u8, &ci, &cl);
            }
            if (lookup(params.Tor, table, pack(.{ cj, ck, ci, cl, can_tt }))) |p| {
                found = p;
                if (max_iter == 4) break;
            }
            iter += 1;
        }
        return found;
    }

    /// `getMMFFTorsionParams`: null when the term is left out.
    fn torsionParams(self: *const Typed, variant: Variant, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) ?TorParams {
        const table: []const params.Tor = switch (variant) {
            .mmff94 => &params.tor,
            .mmff94s => &params.tor_s,
        };
        const tt = self.torsionType(i, j, k, l);
        const p: TorParams = if (torsionTableParams(table, tt, self.types[i], self.types[j], self.types[k], self.types[l])) |found|
            .{ .v1 = found.v1, .v2 = found.v2, .v3 = found.v3 }
        else
            self.torsionEmpiricalParams(j, k);
        if (isDoubleZero(p.v1) and isDoubleZero(p.v2) and isDoubleZero(p.v3)) return null;
        return p;
    }

    /// `getMMFFTorsionEmpiricalRuleParams`.
    fn torsionEmpiricalParams(self: *const Typed, j: AtomIdx, k: AtomIdx) TorParams {
        var res: TorParams = .{ .v1 = 0, .v2 = 0, .v3 = 0 };
        const tj = self.types[j];
        const tk = self.types[k];
        const pj = propOf(tj).?;
        const pk = propOf(tk).?;
        const bond = self.bondBetween(j, k).?;
        const bond_order = self.order(bond);
        var u = [2]f64{ 0, 0 };
        var v = [2]f64{ 0, 0 };
        var w = [2]f64{ 0, 0 };
        const n_jk: f64 = @floatFromInt((@as(i32, pj.crd) - 1) * (@as(i32, pk.crd) - 1));
        const zs = [2]u8{ self.z(j), self.z(k) };
        for (zs, 0..) |za, x| {
            switch (za) {
                6 => {
                    u[x] = 2.0;
                    v[x] = 2.12;
                },
                7 => {
                    u[x] = 2.0;
                    v[x] = 1.5;
                },
                8 => {
                    u[x] = 2.0;
                    v[x] = 0.2;
                    w[x] = 2.0;
                },
                14 => {
                    u[x] = 1.25;
                    v[x] = 1.22;
                },
                15 => {
                    u[x] = 1.25;
                    v[x] = 2.40;
                },
                16 => {
                    u[x] = 1.25;
                    v[x] = 0.49;
                    w[x] = 8.0;
                },
                else => {},
            }
        }
        if (pj.linh != 0 or pk.linh != 0) {
            // rule (a)
        } else if (isAromaticType(tj) and isAromaticType(tk) and self.mol.bonds.items[bond].is_aromatic) {
            // rule (b)
            const beta: f64 = if ((pj.val == 3 and pk.val == 4) or (pj.val == 4 and pk.val == 3)) 3.0 else 6.0;
            const pi_jk: f64 = if (pj.pilp == 0 and pk.pilp == 0) 0.5 else 0.3;
            res.v2 = beta * pi_jk * @sqrt(u[0] * u[1]);
        } else if (bond_order == .double) {
            // rule (c)
            const pi_jk: f64 = if (pj.mltb == 2 and pk.mltb == 2) 1.0 else 0.4;
            res.v2 = 6.0 * pi_jk * @sqrt(u[0] * u[1]);
        } else if (pj.crd == 4 and pk.crd == 4) {
            // rule (d)
            res.v3 = @sqrt(v[0] * v[1]) / n_jk;
        } else if (pj.crd == 4 and pk.crd != 4) {
            // rule (e)
            if (!((pk.crd == 3 and (pk.val == 4 or pk.val == 34 or pk.mltb != 0)) or
                (pk.crd == 2 and (pk.val == 3 or pk.mltb != 0))))
            {
                res.v3 = @sqrt(v[0] * v[1]) / n_jk;
            }
        } else if (pk.crd == 4 and pj.crd != 4) {
            // rule (f)
            if (!((pj.crd == 3 and (pj.val == 4 or pj.val == 34 or pj.mltb != 0)) or
                (pj.crd == 2 and (pj.val == 3 or pj.mltb != 0))))
            {
                res.v3 = @sqrt(v[0] * v[1]) / n_jk;
            }
        } else if ((bond_order == .single and pj.mltb != 0 and pk.mltb != 0) or
            (pj.mltb != 0 and pk.pilp != 0) or (pj.pilp != 0 and pk.mltb != 0))
        {
            // rule (g)
            const rj = periodicTableRow(zs[0]);
            const rk = periodicTableRow(zs[1]);
            if (pj.pilp != 0 and pk.pilp != 0) {
                // case (1)
            } else if (pj.pilp != 0 and pk.mltb != 0) {
                var pi_jk: f64 = 0.0;
                if (pj.mltb == 1) {
                    pi_jk = 0.5;
                } else if (rj == 2 and rk == 2) {
                    pi_jk = 0.3;
                } else if (rj != 2 or rk != 2) {
                    pi_jk = 0.15;
                }
                res.v2 = 6.0 * pi_jk * @sqrt(u[0] * u[1]);
            } else if (pk.pilp != 0 and pj.mltb != 0) {
                var pi_jk: f64 = 0.0;
                if (pk.mltb == 1) {
                    pi_jk = 0.5;
                } else if (rj == 2 and rk == 2) {
                    pi_jk = 0.3;
                } else if (rj != 2 or rk != 2) {
                    pi_jk = 0.15;
                }
                res.v2 = 6.0 * pi_jk * @sqrt(u[0] * u[1]);
            } else if ((pj.mltb == 1 or pk.mltb == 1) and (zs[0] != 6 or zs[1] != 6)) {
                res.v2 = 6.0 * 0.4 * @sqrt(u[0] * u[1]);
            } else {
                res.v2 = 6.0 * 0.15 * @sqrt(u[0] * u[1]);
            }
        } else {
            // rule (h)
            if ((zs[0] == 8 or zs[0] == 16) and (zs[1] == 8 or zs[1] == 16)) {
                res.v2 = -@sqrt(w[0] * w[1]);
            } else {
                res.v3 = @sqrt(v[0] * v[1]) / n_jk;
            }
        }
        return res;
    }

    /// `getMMFFOopBendParams`.
    fn oopParams(self: *const Typed, variant: Variant, i: AtomIdx, j: AtomIdx, k: AtomIdx, l: AtomIdx) ?f64 {
        const table: []const params.Oop = switch (variant) {
            .mmff94 => &params.oop,
            .mmff94s => &params.oop_s,
        };
        const tj = self.types[j];
        for (0..4) |iter| {
            var c = [3]u8{ defOf(self.types[i]).?[iter], defOf(self.types[k]).?[iter], defOf(self.types[l]).?[iter] };
            std.mem.sort(u8, &c, {}, std.sort.asc(u8));
            if (lookup(params.Oop, table, pack(.{ tj, c[0], c[1], c[2] }))) |p| return p.koop;
        }
        return null;
    }

    const VdwParams = struct { r_star: f64, epsilon: f64 };

    /// `getMMFFVdWParams`.
    fn vdwParams(self: *const Typed, i: AtomIdx, j: AtomIdx) ?VdwParams {
        const pi = lookup(params.Vdw, &params.vdw, self.types[i]) orelse return null;
        const pj = lookup(params.Vdw, &params.vdw, self.types[j]) orelse return null;
        const ri = vdwRStar(pi);
        const rj = vdwRStar(pj);
        const gamma = (ri - rj) / (ri + rj);
        const factor: f64 = if (pi.da == 'D' or pj.da == 'D') 0.0 else params.vdw_b * (1.0 - dm.exp(-params.vdw_beta * gamma * gamma));
        var r_star = 0.5 * (ri + rj) * (1.0 + factor);
        const r2 = r_star * r_star;
        var eps = 181.16 * pi.g_i * pj.g_i * pi.alpha_i * pj.alpha_i /
            ((@sqrt(pi.alpha_i / pi.n_i) + @sqrt(pj.alpha_i / pj.n_i)) * r2 * r2 * r2);
        if ((pi.da == 'D' and pj.da == 'A') or (pi.da == 'A' and pj.da == 'D')) {
            r_star *= params.vdw_darad;
            eps *= params.vdw_daeps;
        }
        return .{ .r_star = r_star, .epsilon = eps };
    }
};

/// `A_i * alpha_i^0.25` (the power in the table header is 0.25).
fn vdwRStar(p: *const params.Vdw) f64 {
    comptime std.debug.assert(params.vdw_power == 0.25);
    return p.a_i * @sqrt(@sqrt(p.alpha_i));
}

/// `getMMFFStretchBendType`.
fn stretchBendType(angle_type: u8, bt1: u8, bt2: u8) u8 {
    return switch (angle_type) {
        1 => if (bt1 != 0 or bt1 == bt2) 1 else 2,
        2 => 3,
        4 => 4,
        3 => 5,
        5 => if (bt1 != 0 or bt1 == bt2) 6 else 7,
        6 => 8,
        7 => if (bt1 != 0 or bt1 == bt2) 9 else 10,
        8 => 11,
        else => 0,
    };
}

const ChgResult = struct { sign: i8, params: ?*const params.Chg };

/// `MMFFChgCollection::getMMFFChgParams`: the increment is tabulated for
/// the pair in increasing type order and changes sign the other way round.
fn chgParams(bond_type: u8, ti: u8, tj: u8) ChgResult {
    var sign: i8 = -1;
    var a = ti;
    var b = tj;
    if (ti > tj) {
        a = tj;
        b = ti;
        sign = 1;
    }
    return .{ .sign = sign, .params = lookup(params.Chg, &params.chg, pack(.{ a, b, bond_type })) };
}

// ---------------------------------------------------------------------------
// Atom types and charges.

/// MMFF atom types, formal and partial charges of a molecule
/// (`MMFFMolProperties`).
pub const Properties = struct {
    allocator: Allocator,
    /// MMFF numeric atom type of each atom, 0 where there is none.
    types: []u8,
    formal_charges: []f64,
    /// Partial charges; all zero unless every atom has a type.
    partial_charges: []f64,
    /// Whether every atom has a type (RDKit's `isValid`).
    valid: bool,

    pub fn init(allocator: Allocator, mol: *Mol) Error!Properties {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const typed = try Typed.init(arena_state.allocator(), mol);
        const types = try allocator.dupe(u8, typed.types);
        errdefer allocator.free(types);
        const formal = try allocator.dupe(f64, typed.formal_charges);
        errdefer allocator.free(formal);
        const partial = try allocator.dupe(f64, typed.partial_charges);
        return .{ .allocator = allocator, .types = types, .formal_charges = formal, .partial_charges = partial, .valid = typed.valid };
    }

    pub fn deinit(self: *Properties) void {
        self.allocator.free(self.types);
        self.allocator.free(self.formal_charges);
        self.allocator.free(self.partial_charges);
        self.* = undefined;
    }
};

/// Whether MMFF has a type for every atom (`MMFFHasAllMoleculeParams`).
/// MMFF94's aromaticity (`setMMFFAromaticity`, RDKit's
/// `AROMATICITY_MMFF94`): a copy of the sanitized molecule `source` in a
/// Kekule structure with the atoms and bonds of MMFF's aromatic rings marked
/// aromatic. Hydrogen counts are those of the input.
pub fn aromaticCopy(allocator: Allocator, source: *Mol) Error!Mol {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const typed = try Typed.initAromatic(arena.allocator(), source);
    return typed.mol.clone(allocator);
}

pub fn hasAllParams(allocator: Allocator, mol: *Mol) Error!bool {
    var props = try Properties.init(allocator, mol);
    defer props.deinit();
    return props.valid;
}

/// MMFF atom types (0 for none). The caller owns the result.
pub fn atomTypes(allocator: Allocator, mol: *Mol) Error![]u8 {
    const props = try Properties.init(allocator, mol);
    defer {
        allocator.free(props.formal_charges);
        allocator.free(props.partial_charges);
    }
    return props.types;
}

/// MMFF partial charges, or `error.MissingAtomTypes`. The caller owns the
/// result.
pub fn partialCharges(allocator: Allocator, mol: *Mol) Error![]f64 {
    var props = try Properties.init(allocator, mol);
    if (!props.valid) {
        props.deinit();
        return error.MissingAtomTypes;
    }
    allocator.free(props.types);
    allocator.free(props.formal_charges);
    return props.partial_charges;
}

// ---------------------------------------------------------------------------
// Terms.

const BondTerm = struct { i: u32, j: u32, r0: f64, kb: f64 };
const AngleTerm = struct { i: u32, j: u32, k: u32, theta0: f64, ka: f64, linear: bool };
const StretchBendTerm = struct { i: u32, j: u32, k: u32, r0_ij: f64, r0_kj: f64, theta0: f64, kba_ijk: f64, kba_kji: f64 };
const OopTerm = struct { i: u32, j: u32, k: u32, l: u32, koop: f64 };
const TorsionTerm = struct { i: u32, j: u32, k: u32, l: u32, v1: f64, v2: f64, v3: f64 };
const NonbondedTerm = struct {
    i: u32,
    j: u32,
    vdw: bool,
    r_star: f64,
    epsilon: f64,
    ele: bool,
    /// q_i q_j / dielectric constant.
    charge_term: f64,
    /// 1, or 2 for the distance-dependent dielectric.
    diel_model: f64,
    is_1_4: bool,
};

const V3 = [3]f64;

inline fn pointAt(pos: []const f64, i: u32) V3 {
    return pos[3 * i ..][0..3].*;
}
inline fn sub(a: V3, b: V3) V3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
inline fn dot(a: V3, b: V3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
inline fn scale(a: V3, s: f64) V3 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}
inline fn norm(a: V3) f64 {
    return @sqrt(dot(a, a));
}
inline fn addTo(grad: []f64, i: u32, v: V3) void {
    grad[3 * i] += v[0];
    grad[3 * i + 1] += v[1];
    grad[3 * i + 2] += v[2];
}
inline fn distance(pos: []const f64, i: u32, j: u32) f64 {
    return norm(sub(pointAt(pos, i), pointAt(pos, j)));
}

/// The terms of a molecule, ready to evaluate at any set of positions.
pub const ForceField = struct {
    allocator: Allocator,
    n_atoms: u32,
    bonds: []BondTerm,
    angles: []AngleTerm,
    stretch_bends: []StretchBendTerm,
    oops: []OopTerm,
    torsions: []TorsionTerm,
    nonbonded: []NonbondedTerm,
    /// Extra terms: distance, angle, torsion and position constraints and
    /// fixed atoms (`constraints.Set`). Empty unless a caller adds some.
    constraints: constraints_mod.Set = .{},

    /// Builds the field for `mol` at its coordinates (which choose the
    /// non-bonded pairs).
    pub fn init(allocator: Allocator, mol: *Mol, options: Options) Error!ForceField {
        const coords = mol.coords orelse return error.NoCoordinates;
        if (!mol.coords_3d) return error.NoCoordinates;
        return initAt(allocator, mol, coords, options);
    }

    /// `init` with positions given separately.
    pub fn initAt(allocator: Allocator, mol: *Mol, coords: []const Coord, options: Options) Error!ForceField {
        std.debug.assert(coords.len == mol.numAtoms());
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const t = try Typed.init(arena, mol);
        if (!t.valid) return error.MissingAtomTypes;
        const n = mol.numAtoms();

        var bonds: std.ArrayList(BondTerm) = .empty;
        defer bonds.deinit(allocator);
        var angles: std.ArrayList(AngleTerm) = .empty;
        defer angles.deinit(allocator);
        var stbns: std.ArrayList(StretchBendTerm) = .empty;
        defer stbns.deinit(allocator);
        var oops: std.ArrayList(OopTerm) = .empty;
        defer oops.deinit(allocator);
        var torsions: std.ArrayList(TorsionTerm) = .empty;
        defer torsions.deinit(allocator);
        var nonbonded: std.ArrayList(NonbondedTerm) = .empty;
        defer nonbonded.deinit(allocator);

        if (options.terms.bond) {
            for (t.mol.bonds.items, 0..) |b, bi| {
                const p = t.bondParams(@intCast(bi)) orelse continue;
                try bonds.append(allocator, .{ .i = b.begin, .j = b.end, .r0 = p.r0, .kb = p.kb });
            }
        }

        if (options.terms.angle or options.terms.stretch_bend) {
            for (0..n) |ji| {
                const j: AtomIdx = @intCast(ji);
                if (t.degree(j) == 1) continue;
                const central = propOf(t.types[j]).?;
                const nbrs = t.bondsOf(j);
                for (nbrs, 0..) |b1, x| {
                    const i = t.other(j, b1);
                    for (nbrs[x + 1 ..]) |b2| {
                        const k = t.other(j, b2);
                        if (options.terms.angle) {
                            if (t.angleParams(i, j, k)) |p| {
                                try angles.append(allocator, .{ .i = i, .j = j, .k = k, .theta0 = p.theta0, .ka = p.ka, .linear = central.linh > 0 });
                            }
                        }
                        if (options.terms.stretch_bend) {
                            var bp: [2]Typed.BondParams = undefined;
                            var ap: Typed.AngleParams = undefined;
                            if (t.stretchBendParams(i, j, k, &bp, &ap)) |p| {
                                try stbns.append(allocator, .{
                                    .i = i,
                                    .j = j,
                                    .k = k,
                                    .r0_ij = bp[0].r0,
                                    .r0_kj = bp[1].r0,
                                    .theta0 = ap.theta0,
                                    .kba_ijk = p.kba_ijk,
                                    .kba_kji = p.kba_kji,
                                });
                            }
                        }
                    }
                }
            }
        }

        if (options.terms.oop) {
            for (0..n) |ji| {
                const j: AtomIdx = @intCast(ji);
                if (t.degree(j) != 3) continue;
                const nbrs = t.bondsOf(j);
                const idx = [3]u32{ t.other(j, nbrs[0]), t.other(j, nbrs[1]), t.other(j, nbrs[2]) };
                const koop = t.oopParams(options.variant, idx[0], j, idx[1], idx[2]) orelse continue;
                const perms = [3][3]u8{ .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 2, 0 } };
                for (perms) |p| {
                    try oops.append(allocator, .{ .i = idx[p[0]], .j = j, .k = idx[p[1]], .l = idx[p[2]], .koop = koop });
                }
            }
        }

        if (options.terms.torsion) {
            // Bonds between atoms that are not terminal and have no triple
            // bond (RDKit's `[!$(*#*)&!D1]~[!$(*#*)&!D1]`), both ends sp2 or
            // sp3.
            const has_triple = try arena.alloc(bool, n);
            @memset(has_triple, false);
            for (t.mol.bonds.items) |b| {
                if (b.order == .triple) {
                    has_triple[b.begin] = true;
                    has_triple[b.end] = true;
                }
            }
            for (t.mol.bonds.items, 0..) |b, bi| {
                const j = b.begin;
                const k = b.end;
                if (t.degree(j) == 1 or t.degree(k) == 1 or has_triple[j] or has_triple[k]) continue;
                if ((t.hyb[j] != 2 and t.hyb[j] != 3) or (t.hyb[k] != 2 and t.hyb[k] != 3)) continue;
                for (t.bondsOf(j)) |b1| {
                    if (b1 == bi) continue;
                    const i = t.other(j, b1);
                    for (t.bondsOf(k)) |b2| {
                        if (b2 == bi or b2 == b1) continue;
                        const l = t.other(k, b2);
                        if (l == i) continue;
                        const p = t.torsionParams(options.variant, i, j, k, l) orelse continue;
                        try torsions.append(allocator, .{ .i = i, .j = j, .k = k, .l = l, .v1 = p.v1, .v2 = p.v2, .v3 = p.v3 });
                    }
                }
            }
        }

        if (options.terms.vdw or options.terms.electrostatic) {
            try addNonbonded(allocator, arena, &nonbonded, &t, coords, options);
        }

        const bonds_owned = try bonds.toOwnedSlice(allocator);
        errdefer allocator.free(bonds_owned);
        const angles_owned = try angles.toOwnedSlice(allocator);
        errdefer allocator.free(angles_owned);
        const stbns_owned = try stbns.toOwnedSlice(allocator);
        errdefer allocator.free(stbns_owned);
        const oops_owned = try oops.toOwnedSlice(allocator);
        errdefer allocator.free(oops_owned);
        const torsions_owned = try torsions.toOwnedSlice(allocator);
        errdefer allocator.free(torsions_owned);
        const nonbonded_owned = try nonbonded.toOwnedSlice(allocator);
        return .{
            .allocator = allocator,
            .n_atoms = n,
            .bonds = bonds_owned,
            .angles = angles_owned,
            .stretch_bends = stbns_owned,
            .oops = oops_owned,
            .torsions = torsions_owned,
            .nonbonded = nonbonded_owned,
        };
    }

    pub fn deinit(self: *ForceField) void {
        self.allocator.free(self.bonds);
        self.allocator.free(self.angles);
        self.allocator.free(self.stretch_bends);
        self.allocator.free(self.oops);
        self.allocator.free(self.torsions);
        self.allocator.free(self.nonbonded);
        self.constraints.deinit(self.allocator);
        self.* = undefined;
    }

    /// Energy in kcal/mol at `pos` (x, y, z per atom).
    pub fn energy(self: *const ForceField, pos: []const f64) f64 {
        return self.terms(pos).total();
    }

    pub fn terms(self: *const ForceField, pos: []const f64) Terms {
        std.debug.assert(pos.len == 3 * @as(usize, self.n_atoms));
        var t: Terms = .{};
        for (self.bonds) |b| t.bond += bondEnergy(b.r0, b.kb, distance(pos, b.i, b.j));
        for (self.angles) |a| {
            const cos_t = cosAngle(pos, a.i, a.j, a.k);
            t.angle += angleEnergy(a.theta0, a.ka, a.linear, cos_t);
        }
        for (self.stretch_bends) |s| {
            const d1 = distance(pos, s.i, s.j);
            const d2 = distance(pos, s.j, s.k);
            const cos_t = cosAngle(pos, s.i, s.j, s.k);
            const factor = mdyne_a_to_kcal_mol * deg2rad * (rad2deg * std.math.acos(cos_t) - s.theta0);
            t.stretch_bend += factor * s.kba_ijk * (d1 - s.r0_ij) + factor * s.kba_kji * (d2 - s.r0_kj);
        }
        for (self.oops) |o| {
            const chi = oopChi(pointAt(pos, o.i), pointAt(pos, o.j), pointAt(pos, o.k), pointAt(pos, o.l));
            t.oop += 0.5 * mdyne_a_to_kcal_mol * deg2rad * deg2rad * o.koop * chi * chi;
        }
        for (self.torsions) |x| {
            const cos_phi = torsionCosPhi(pointAt(pos, x.i), pointAt(pos, x.j), pointAt(pos, x.k), pointAt(pos, x.l));
            t.torsion += torsionEnergy(x.v1, x.v2, x.v3, cos_phi);
        }
        for (self.nonbonded) |p| {
            const d = distance(pos, p.i, p.j);
            if (p.vdw) t.vdw += vdwEnergy(d, p.r_star, p.epsilon);
            if (p.ele) t.electrostatic += eleEnergy(d, p.charge_term, p.diel_model, p.is_1_4);
        }
        t.constraint = self.constraints.energy(pos);
        return t;
    }

    /// Overwrites `grad` with the gradient of the energy at `pos`.
    pub fn gradient(self: *const ForceField, pos: []const f64, grad: []f64) void {
        std.debug.assert(pos.len == grad.len);
        @memset(grad, 0);
        for (self.bonds) |b| {
            const p1 = pointAt(pos, b.i);
            const p2 = pointAt(pos, b.j);
            const d = norm(sub(p1, p2));
            const dt = d - b.r0;
            const cs = -2.0;
            const c3 = 7.0 / 12.0;
            const de_dr = mdyne_a_to_kcal_mol * b.kb * dt * (1.0 + 1.5 * cs * dt + 2.0 * c3 * cs * cs * dt * dt);
            const g: V3 = if (d > 0.0) scale(sub(p1, p2), de_dr / d) else .{ b.kb * 0.01, b.kb * 0.01, b.kb * 0.01 };
            addTo(grad, b.i, g);
            addTo(grad, b.j, scale(g, -1.0));
        }
        for (self.angles) |a| angleGradient(a, pos, grad);
        for (self.stretch_bends) |s| stretchBendGradient(s, pos, grad);
        for (self.oops) |o| oopGradient(o, pos, grad);
        for (self.torsions) |x| torsionGradient(x, pos, grad);
        for (self.nonbonded) |p| {
            const p1 = pointAt(pos, p.i);
            const p2 = pointAt(pos, p.j);
            const d = norm(sub(p1, p2));
            if (d <= 0.0) {
                // RDKit stops at the first such pair; a push apart is enough.
                if (p.vdw) {
                    addTo(grad, p.i, .{ p.r_star * 0.01, p.r_star * 0.01, p.r_star * 0.01 });
                    addTo(grad, p.j, .{ -p.r_star * 0.01, -p.r_star * 0.01, -p.r_star * 0.01 });
                }
                if (p.ele) {
                    addTo(grad, p.i, .{ 0.02, 0.02, 0.02 });
                    addTo(grad, p.j, .{ -0.02, -0.02, -0.02 });
                }
                continue;
            }
            var de_dr: f64 = 0;
            if (p.vdw) {
                const vdw1 = 1.07;
                const vdw1m1 = vdw1 - 1.0;
                const vdw2 = 1.12;
                const vdw2m1 = vdw2 - 1.0;
                const vdw2t7 = vdw2 * 7.0;
                const q = d / p.r_star;
                const q2 = q * q;
                const q6 = q2 * q2 * q2;
                const q7 = q6 * q;
                const q7pvdw2m1 = q7 + vdw2m1;
                const tt = vdw1 / (q + vdw1 - 1.0);
                const t2 = tt * tt;
                const t7 = t2 * t2 * t2 * tt;
                const e = p.epsilon / p.r_star * t7 *
                    (-vdw2t7 * q6 / (q7pvdw2m1 * q7pvdw2m1) + ((-vdw2t7 / q7pvdw2m1 + 14.0) / (q + vdw1m1)));
                de_dr += e / d;
            }
            if (p.ele) {
                var corr = d + 0.05;
                corr *= if (p.diel_model == 2.0) corr * corr else corr;
                const e = -332.0716 * p.diel_model * p.charge_term / corr * scale14(p.is_1_4);
                de_dr += e / d;
            }
            const g = scale(sub(p1, p2), de_dr);
            addTo(grad, p.i, g);
            addTo(grad, p.j, scale(g, -1.0));
        }
        self.constraints.addGradient(pos, grad);
    }

    /// Minimizes the energy from `pos`, in place.
    pub fn minimize(self: *const ForceField, allocator: Allocator, pos: []f64, options: bfgs.Options) Allocator.Error!bfgs.Result {
        const Context = struct {
            field: *const ForceField,
            pub fn energy(ctx: @This(), p: []const f64) f64 {
                return ctx.field.energy(p);
            }
            pub fn gradient(ctx: @This(), p: []const f64, g: []f64) f64 {
                ctx.field.gradient(p, g);
                return bfgs.scaleGradient(g);
            }
        };
        var result = try bfgs.minimize(allocator, Context{ .field = self }, pos, options);
        // Stopped at the start on a zero gradient with two bonded atoms at
        // one point: not a minimum, the guarded gradient of a degenerate
        // geometry.
        if (result.iterations == 0 and result.status == .converged and bfgs.bondCollapsed(self.bonds, pos))
            result.status = .bad_direction;
        return result;
    }
};

/// The van der Waals and electrostatic pairs (`addNonbonded`): atoms three
/// or more bonds apart (1-4 pairs with scaled electrostatics), closer than
/// the threshold.
fn addNonbonded(
    allocator: Allocator,
    arena: Allocator,
    out: *std.ArrayList(NonbondedTerm),
    t: *const Typed,
    coords: []const Coord,
    options: Options,
) Allocator.Error!void {
    const n = t.mol.numAtoms();
    // Topological distance capped at 3 (3 meaning 1-4 or further, or not
    // connected at all) from every atom, by breadth-first search.
    const dist = try arena.alloc(u8, n);
    const queue = try arena.alloc(AtomIdx, n);
    const fragment = try arena.alloc(u32, n);
    {
        const none = std.math.maxInt(u32);
        @memset(fragment, none);
        var next: u32 = 0;
        for (0..n) |s| {
            if (fragment[s] != none) continue;
            fragment[s] = next;
            var head: usize = 0;
            var tail: usize = 0;
            queue[tail] = @intCast(s);
            tail += 1;
            while (head < tail) : (head += 1) {
                const a = queue[head];
                for (t.bondsOf(a)) |b| {
                    const o = t.other(a, b);
                    if (fragment[o] != none) continue;
                    fragment[o] = next;
                    queue[tail] = o;
                    tail += 1;
                }
            }
            next += 1;
        }
    }
    for (0..n) |ii| {
        const i: AtomIdx = @intCast(ii);
        @memset(dist, 255);
        dist[i] = 0;
        var head: usize = 0;
        var tail: usize = 0;
        queue[tail] = i;
        tail += 1;
        while (head < tail) : (head += 1) {
            const a = queue[head];
            if (dist[a] >= 3) continue;
            for (t.bondsOf(a)) |b| {
                const o = t.other(a, b);
                if (dist[o] != 255) continue;
                dist[o] = dist[a] + 1;
                queue[tail] = o;
                tail += 1;
            }
        }
        for (ii + 1..n) |jj| {
            const j: AtomIdx = @intCast(jj);
            if (options.ignore_interfragment and fragment[i] != fragment[j]) continue;
            if (dist[j] < 3) continue;
            const is_1_4 = dist[j] == 3;
            const d = norm(sub(coords[i], coords[j]));
            if (d > options.nonbonded_threshold) continue;
            var term: NonbondedTerm = .{
                .i = i,
                .j = j,
                .vdw = false,
                .r_star = 0,
                .epsilon = 0,
                .ele = false,
                .charge_term = 0,
                .diel_model = 0,
                .is_1_4 = is_1_4,
            };
            if (options.terms.vdw) {
                if (t.vdwParams(i, j)) |p| {
                    term.vdw = true;
                    term.r_star = p.r_star;
                    term.epsilon = p.epsilon;
                }
            }
            const qi = t.partial_charges[i];
            const qj = t.partial_charges[j];
            if (options.terms.electrostatic and !isDoubleZero(qi) and !isDoubleZero(qj)) {
                term.ele = true;
                term.charge_term = qi * qj / options.dielectric_constant;
                term.diel_model = options.dielectric_model.number();
            }
            if (term.vdw or term.ele) try out.append(allocator, term);
        }
    }
}

fn bondEnergy(r0: f64, kb: f64, d: f64) f64 {
    const dt = d - r0;
    const dt2 = dt * dt;
    const cs = -2.0;
    const c3 = 7.0 / 12.0;
    return 0.5 * mdyne_a_to_kcal_mol * kb * dt2 * (1.0 + cs * dt + c3 * cs * cs * dt2);
}

fn cosAngle(pos: []const f64, i: u32, j: u32, k: u32) f64 {
    const p12 = sub(pointAt(pos, i), pointAt(pos, j));
    const p32 = sub(pointAt(pos, k), pointAt(pos, j));
    return std.math.clamp(dot(p12, p32) / (norm(p12) * norm(p32)), -1.0, 1.0);
}

fn angleEnergy(theta0: f64, ka: f64, linear: bool, cos_t: f64) f64 {
    if (linear) return mdyne_a_to_kcal_mol * ka * (1.0 + cos_t);
    const angle = rad2deg * std.math.acos(cos_t) - theta0;
    const cb = -0.006981317;
    const c2 = mdyne_a_to_kcal_mol * deg2rad * deg2rad;
    return 0.5 * c2 * ka * angle * angle * (1.0 + cb * angle);
}

fn angleGradient(a: AngleTerm, pos: []const f64, grad: []f64) void {
    const p1 = pointAt(pos, a.i);
    const p2 = pointAt(pos, a.j);
    const p3 = pointAt(pos, a.k);
    const d = [2]f64{ norm(sub(p1, p2)), norm(sub(p3, p2)) };
    const r = [2]V3{ scale(sub(p1, p2), 1.0 / d[0]), scale(sub(p3, p2), 1.0 / d[1]) };
    const cos_t = std.math.clamp(dot(r[0], r[1]), -1.0, 1.0);
    const sin_sq = 1.0 - cos_t * cos_t;
    const sin_t = @max(if (sin_sq > 0.0) @sqrt(sin_sq) else 0.0, 1.0e-8);
    const angle_term = rad2deg * std.math.acos(cos_t) - a.theta0;
    const cb = -0.006981317;
    const c2 = mdyne_a_to_kcal_mol * deg2rad * deg2rad;
    const de_dtheta = if (a.linear)
        -mdyne_a_to_kcal_mol * a.ka * sin_t
    else
        rad2deg * c2 * a.ka * angle_term * (1.0 + 1.5 * cb * angle_term);
    const f = de_dtheta / (-sin_t);
    const dc1 = scale(sub(r[1], scale(r[0], cos_t)), 1.0 / d[0]);
    const dc3 = scale(sub(r[0], scale(r[1], cos_t)), 1.0 / d[1]);
    addTo(grad, a.i, scale(dc1, f));
    addTo(grad, a.j, scale(.{ -dc1[0] - dc3[0], -dc1[1] - dc3[1], -dc1[2] - dc3[2] }, f));
    addTo(grad, a.k, scale(dc3, f));
}

fn stretchBendGradient(s: StretchBendTerm, pos: []const f64, grad: []f64) void {
    const p1 = pointAt(pos, s.i);
    const p2 = pointAt(pos, s.j);
    const p3 = pointAt(pos, s.k);
    const d1 = norm(sub(p1, p2));
    const d2 = norm(sub(p3, p2));
    const p12 = scale(sub(p1, p2), 1.0 / d1);
    const p32 = scale(sub(p3, p2), 1.0 / d2);
    const c5 = mdyne_a_to_kcal_mol * deg2rad;
    const cos_t = std.math.clamp(dot(p12, p32), -1.0, 1.0);
    const sin_t = @max(@sqrt(1.0 - cos_t * cos_t), 1.0e-8);
    const angle_term = rad2deg * std.math.acos(cos_t) - s.theta0;
    const dist_term = rad2deg * (s.kba_ijk * (d1 - s.r0_ij) + s.kba_kji * (d2 - s.r0_kj));
    const dc1 = scale(sub(p32, scale(p12, cos_t)), 1.0 / d1);
    const dc4 = scale(sub(p12, scale(p32, cos_t)), 1.0 / d2);
    var g1: V3 = undefined;
    var g2: V3 = undefined;
    var g3: V3 = undefined;
    for (0..3) |x| {
        g1[x] = c5 * (p12[x] * s.kba_ijk * angle_term + dc1[x] / (-sin_t) * dist_term);
        g2[x] = c5 * ((-p12[x] * s.kba_ijk - p32[x] * s.kba_kji) * angle_term + (-dc1[x] - dc4[x]) / (-sin_t) * dist_term);
        g3[x] = c5 * (p32[x] * s.kba_kji * angle_term + dc4[x] / (-sin_t) * dist_term);
    }
    addTo(grad, s.i, g1);
    addTo(grad, s.j, g2);
    addTo(grad, s.k, g3);
}

/// Wilson out-of-plane angle of the bond j-l to the plane i-j-k, degrees.
fn oopChi(pi: V3, pj: V3, pk: V3, pl: V3) f64 {
    var r_ji = sub(pi, pj);
    var r_jk = sub(pk, pj);
    var r_jl = sub(pl, pj);
    r_ji = scale(r_ji, 1.0 / norm(r_ji));
    r_jk = scale(r_jk, 1.0 / norm(r_jk));
    r_jl = scale(r_jl, 1.0 / norm(r_jl));
    var n = cross(r_ji, r_jk);
    n = scale(n, 1.0 / norm(n));
    const sin_chi = std.math.clamp(dot(n, r_jl), -1.0, 1.0);
    return rad2deg * std.math.asin(sin_chi);
}

fn oopGradient(o: OopTerm, pos: []const f64, grad: []f64) void {
    const pj = pointAt(pos, o.j);
    var r_ji = sub(pointAt(pos, o.i), pj);
    var r_jk = sub(pointAt(pos, o.k), pj);
    var r_jl = sub(pointAt(pos, o.l), pj);
    const d_ji = norm(r_ji);
    const d_jk = norm(r_jk);
    const d_jl = norm(r_jl);
    if (isDoubleZero(d_ji) or isDoubleZero(d_jk) or isDoubleZero(d_jl)) return;
    r_ji = scale(r_ji, 1.0 / d_ji);
    r_jk = scale(r_jk, 1.0 / d_jk);
    r_jl = scale(r_jl, 1.0 / d_jl);
    var n = cross(scale(r_ji, -1.0), r_jk);
    n = scale(n, 1.0 / norm(n));
    const c2 = mdyne_a_to_kcal_mol * deg2rad * deg2rad;
    const sin_chi = std.math.clamp(dot(r_jl, n), -1.0, 1.0);
    const cos_chi_sq = 1.0 - sin_chi * sin_chi;
    const cos_chi = @max(if (cos_chi_sq > 0.0) @sqrt(cos_chi_sq) else 0.0, 1.0e-8);
    const chi = rad2deg * std.math.asin(sin_chi);
    const cos_theta = std.math.clamp(dot(r_ji, r_jk), -1.0, 1.0);
    const sin_theta_sq = @max(1.0 - cos_theta * cos_theta, 1.0e-8);
    const sin_theta = @max(@sqrt(sin_theta_sq), 1.0e-8);
    const de_dchi = rad2deg * c2 * o.koop * chi;
    const t1 = cross(r_jl, r_jk);
    const t2 = cross(r_ji, r_jl);
    const t3 = cross(r_jk, r_ji);
    const term1 = cos_chi * sin_theta;
    const term2 = sin_chi / (cos_chi * sin_theta_sq);
    var tg1: V3 = undefined;
    var tg3: V3 = undefined;
    var tg4: V3 = undefined;
    for (0..3) |x| {
        tg1[x] = (t1[x] / term1 - (r_ji[x] - r_jk[x] * cos_theta) * term2) / d_ji;
        tg3[x] = (t2[x] / term1 - (r_jk[x] - r_ji[x] * cos_theta) * term2) / d_jk;
        tg4[x] = (t3[x] / term1 - r_jl[x] * sin_chi / cos_chi) / d_jl;
    }
    addTo(grad, o.i, scale(tg1, de_dchi));
    addTo(grad, o.j, .{
        -de_dchi * (tg1[0] + tg3[0] + tg4[0]),
        -de_dchi * (tg1[1] + tg3[1] + tg4[1]),
        -de_dchi * (tg1[2] + tg3[2] + tg4[2]),
    });
    addTo(grad, o.k, scale(tg3, de_dchi));
    addTo(grad, o.l, scale(tg4, de_dchi));
}

fn torsionCosPhi(pi: V3, pj: V3, pk: V3, pl: V3) f64 {
    const t1 = cross(sub(pi, pj), sub(pk, pj));
    const t2 = cross(sub(pj, pk), sub(pl, pk));
    const l1 = norm(t1);
    const l2 = norm(t2);
    if (isDoubleZero(l1) or isDoubleZero(l2)) return 0.0;
    return std.math.clamp(dot(t1, t2) / (l1 * l2), -1.0, 1.0);
}

fn torsionEnergy(v1: f64, v2: f64, v3: f64, cos_phi: f64) f64 {
    const cos2 = 2.0 * cos_phi * cos_phi - 1.0;
    const cos3 = cos_phi * (2.0 * cos2 - 1.0);
    return 0.5 * (v1 * (1.0 + cos_phi) + v2 * (1.0 - cos2) + v3 * (1.0 + cos3));
}

fn torsionGradient(x: TorsionTerm, pos: []const f64, grad: []f64) void {
    const p1 = pointAt(pos, x.i);
    const p2 = pointAt(pos, x.j);
    const p3 = pointAt(pos, x.k);
    const p4 = pointAt(pos, x.l);
    // RDKit's `computeDihedral`.
    const r = [4]V3{ sub(p1, p2), sub(p3, p2), sub(p2, p3), sub(p4, p3) };
    var tv = [2]V3{ cross(r[0], r[1]), cross(r[2], r[3]) };
    const d = [2]f64{ @max(norm(tv[0]), 1.0e-5), @max(norm(tv[1]), 1.0e-5) };
    tv[0] = scale(tv[0], 1.0 / d[0]);
    tv[1] = scale(tv[1], 1.0 / d[1]);
    const cos_phi = std.math.clamp(dot(tv[0], tv[1]), -1.0, 1.0);
    const sin_sq = 1.0 - cos_phi * cos_phi;
    const sin_phi: f64 = if (sin_sq > 0.0) @sqrt(sin_sq) else 0.0;
    const sin2 = 2.0 * sin_phi * cos_phi;
    const sin3 = 3.0 * sin_phi - 4.0 * sin_phi * sin_sq;
    const de_dphi = 0.5 * (-x.v1 * sin_phi + 2.0 * x.v2 * sin2 - 3.0 * x.v3 * sin3);
    const sin_term = -de_dphi * (if (isDoubleZero(sin_phi)) 1.0 / cos_phi else 1.0 / sin_phi);
    const dc = [6]f64{
        1.0 / d[0] * (tv[1][0] - cos_phi * tv[0][0]),
        1.0 / d[0] * (tv[1][1] - cos_phi * tv[0][1]),
        1.0 / d[0] * (tv[1][2] - cos_phi * tv[0][2]),
        1.0 / d[1] * (tv[0][0] - cos_phi * tv[1][0]),
        1.0 / d[1] * (tv[0][1] - cos_phi * tv[1][1]),
        1.0 / d[1] * (tv[0][2] - cos_phi * tv[1][2]),
    };
    addTo(grad, x.i, .{
        sin_term * (dc[2] * r[1][1] - dc[1] * r[1][2]),
        sin_term * (dc[0] * r[1][2] - dc[2] * r[1][0]),
        sin_term * (dc[1] * r[1][0] - dc[0] * r[1][1]),
    });
    addTo(grad, x.j, .{
        sin_term * (dc[1] * (r[1][2] - r[0][2]) + dc[2] * (r[0][1] - r[1][1]) + dc[4] * (-r[3][2]) + dc[5] * (r[3][1])),
        sin_term * (dc[0] * (r[0][2] - r[1][2]) + dc[2] * (r[1][0] - r[0][0]) + dc[3] * (r[3][2]) + dc[5] * (-r[3][0])),
        sin_term * (dc[0] * (r[1][1] - r[0][1]) + dc[1] * (r[0][0] - r[1][0]) + dc[3] * (-r[3][1]) + dc[4] * (r[3][0])),
    });
    addTo(grad, x.k, .{
        sin_term * (dc[1] * (r[0][2]) + dc[2] * (-r[0][1]) + dc[4] * (r[3][2] - r[2][2]) + dc[5] * (r[2][1] - r[3][1])),
        sin_term * (dc[0] * (-r[0][2]) + dc[2] * (r[0][0]) + dc[3] * (r[2][2] - r[3][2]) + dc[5] * (r[3][0] - r[2][0])),
        sin_term * (dc[0] * (r[0][1]) + dc[1] * (-r[0][0]) + dc[3] * (r[3][1] - r[2][1]) + dc[4] * (r[2][0] - r[3][0])),
    });
    addTo(grad, x.l, .{
        sin_term * (dc[4] * r[2][2] - dc[5] * r[2][1]),
        sin_term * (dc[5] * r[2][0] - dc[3] * r[2][2]),
        sin_term * (dc[3] * r[2][1] - dc[4] * r[2][0]),
    });
}

/// Buffered 14-7 potential.
fn vdwEnergy(d: f64, r_star: f64, eps: f64) f64 {
    const vdw1 = 1.07;
    const vdw1m1 = vdw1 - 1.0;
    const vdw2 = 1.12;
    const vdw2m1 = vdw2 - 1.0;
    const d2 = d * d;
    const d7 = d2 * d2 * d2 * d;
    const a = vdw1 * r_star / (d + vdw1m1 * r_star);
    const a2 = a * a;
    const a7 = a2 * a2 * a2 * a;
    const r2 = r_star * r_star;
    const r7 = r2 * r2 * r2 * r_star;
    const b = vdw2 * r7 / (d7 + vdw2m1 * r7) - 2.0;
    return eps * a7 * b;
}

/// Electrostatics between 1-4 pairs are scaled down by a quarter.
fn scale14(is_1_4: bool) f64 {
    return if (is_1_4) 0.75 else 1.0;
}

/// Buffered Coulomb term; 1-4 pairs are scaled by 0.75.
fn eleEnergy(d: f64, charge_term: f64, diel_model: f64, is_1_4: bool) f64 {
    var corr = d + 0.05;
    if (diel_model == 2.0) corr *= corr;
    return 332.0716 * charge_term / corr * scale14(is_1_4);
}

/// Copies the coordinates of a molecule into a flat array (x, y, z per
/// atom). The caller owns the result.
pub fn flatten(allocator: Allocator, coords: []const Coord) Allocator.Error![]f64 {
    const pos = try allocator.alloc(f64, 3 * coords.len);
    for (coords, 0..) |c, i| pos[3 * i ..][0..3].* = c;
    return pos;
}

/// MMFF energy of a molecule at its 3D coordinates, in kcal/mol.
pub fn energy(allocator: Allocator, mol: *Mol, options: Options) Error!f64 {
    return (try energyTerms(allocator, mol, options)).total();
}

/// `energy`, split by kind of term.
pub fn energyTerms(allocator: Allocator, mol: *Mol, options: Options) Error!Terms {
    var field = try ForceField.init(allocator, mol, options);
    defer field.deinit();
    const pos = try flatten(allocator, mol.coords.?);
    defer allocator.free(pos);
    return field.terms(pos);
}

pub const OptimizeOptions = struct {
    max_iterations: u32 = 200,
    /// Convergence threshold on the scaled gradient.
    gradient_tolerance: f64 = 1e-4,
    field: Options = .{},
};

pub const OptimizeResult = struct {
    /// False when `max_iterations` were not enough (calling again
    /// continues from the coordinates reached), or when the minimizer
    /// stopped without a minimum (`failure` says why).
    converged: bool,
    /// Set when the minimization failed: no descent direction (atoms piled
    /// on one point and the like) or a NaN energy. Calling again does not
    /// help. Null when it converged or only ran out of steps.
    failure: ?bfgs.Failure = null,
    iterations: u32,
    /// Energy at the final coordinates, in kcal/mol.
    energy: f64,
};

/// Moves the atoms of a molecule to a nearby minimum of its MMFF energy,
/// what RDKit's `MMFFOptimizeMolecule` does.
pub fn optimize(allocator: Allocator, mol: *Mol, options: OptimizeOptions) Error!OptimizeResult {
    var field = try ForceField.init(allocator, mol, options.field);
    defer field.deinit();
    const pos = try flatten(allocator, mol.coords.?);
    defer allocator.free(pos);
    const result = try field.minimize(allocator, pos, .{
        .max_iterations = options.max_iterations,
        .gradient_tolerance = options.gradient_tolerance,
    });
    for (mol.coords.?, 0..) |*c, i| c.* = pos[3 * i ..][0..3].*;
    return .{
        .converged = result.converged(),
        .failure = result.failure(),
        .iterations = result.iterations,
        .energy = field.energy(pos),
    };
}

const testing = std.testing;
const sdf = @import("../sdf.zig");
const reference_sdf = @embedFile("../testdata/mmff_reference.sdf");

/// Runs `check` on every record of the reference file (conformers from
/// RDKit with RDKit's MMFF data; see `scripts/gen_mmff_testdata.py`).
fn forEachReference(check: *const fn (record: *sdf.Record) anyerror!void) !void {
    var input: std.Io.Reader = .fixed(reference_sdf);
    var reader = sdf.Reader.init(testing.allocator, &input, .{ .remove_hs = false });
    defer reader.deinit();
    var count: usize = 0;
    while (try reader.next()) |found| {
        var record = found;
        defer record.deinit();
        check(&record) catch |err| {
            std.debug.print("reference molecule: {s}\n", .{record.name});
            return err;
        };
        count += 1;
    }
    try testing.expect(count >= 30);
}

fn expectValues(text: []const u8, got: anytype, tolerance: f64) !void {
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    var n: usize = 0;
    while (it.next()) |field| : (n += 1) {
        const want = try std.fmt.parseFloat(f64, field);
        const value: f64 = switch (@typeInfo(@TypeOf(got[n]))) {
            .int => @floatFromInt(got[n]),
            else => got[n],
        };
        try testing.expectApproxEqAbs(want, value, tolerance);
    }
    try testing.expectEqual(got.len, n);
}

fn checkProperties(record: *sdf.Record) !void {
    var props = try Properties.init(testing.allocator, &record.mol);
    defer props.deinit();
    try testing.expect(props.valid);
    try expectValues(record.get("MMFF_TYPES").?, props.types, 0);
    try expectValues(record.get("MMFF_CHARGES").?, props.partial_charges, 2e-6);
}

test "atom types and partial charges agree with RDKit" {
    try forEachReference(checkProperties);
}

fn checkEnergies(record: *sdf.Record) !void {
    inline for (.{ .{ Variant.mmff94, "MMFF94" }, .{ Variant.mmff94s, "MMFF94S" } }) |v| {
        const t = try energyTerms(testing.allocator, &record.mol, .{ .variant = v[0] });
        const got = [7]f64{ t.bond, t.angle, t.stretch_bend, t.oop, t.torsion, t.vdw, t.electrostatic };
        try expectValues(record.get(v[1] ++ "_TERMS").?, &got, 2e-6);
        const total = try std.fmt.parseFloat(f64, record.get(v[1] ++ "_ENERGY").?);
        try testing.expectApproxEqAbs(total, t.total(), 1e-5);
    }
}

test "energies agree with RDKit" {
    try forEachReference(checkEnergies);
}

fn checkGradientWith(record: *sdf.Record, options: Options) !void {
    const allocator = testing.allocator;
    var field = try ForceField.init(allocator, &record.mol, options);
    defer field.deinit();
    const pos = try flatten(allocator, record.mol.coords.?);
    defer allocator.free(pos);
    const grad = try allocator.alloc(f64, pos.len);
    defer allocator.free(grad);
    field.gradient(pos, grad);
    const h = 1e-5;
    for (0..pos.len) |i| {
        const saved = pos[i];
        pos[i] = saved + h;
        const up = field.energy(pos);
        pos[i] = saved - h;
        const down = field.energy(pos);
        pos[i] = saved;
        const numeric = (up - down) / (2.0 * h);
        try testing.expectApproxEqAbs(numeric, grad[i], 1e-4 * @max(1.0, @abs(numeric)));
    }
}

fn checkGradient(record: *sdf.Record) !void {
    try checkGradientWith(record, .{});
    try checkGradientWith(record, .{ .variant = .mmff94s, .dielectric_model = .distance, .dielectric_constant = 4.0 });
}

test "gradients agree with finite differences" {
    try forEachReference(checkGradient);
}

fn checkOptimize(record: *sdf.Record) !void {
    const allocator = testing.allocator;
    inline for (.{ .{ Variant.mmff94, "MMFF94" }, .{ Variant.mmff94s, "MMFF94S" } }) |v| {
        var mol = try record.mol.clone(allocator);
        defer mol.deinit();
        const reference = try std.fmt.parseFloat(f64, record.get(v[1] ++ "_OPTIMIZED").?);
        const field: Options = .{ .variant = v[0] };
        const before = try energy(allocator, &mol, field);
        const result = try optimize(allocator, &mol, .{ .max_iterations = 5000, .field = field });
        try testing.expect(result.converged);
        try testing.expect(result.energy <= before);
        try testing.expectApproxEqAbs(result.energy, try energy(allocator, &mol, field), 1e-9);
        // The same minimizer from the same start: the same minimum, up to how
        // far each run goes before it calls the gradient small enough.
        try testing.expectApproxEqAbs(reference, result.energy, 0.02);
    }
}

test "optimization reaches RDKit's minima" {
    try forEachReference(checkOptimize);
}

fn expectTypes(smiles: []const u8, expected: []const u8) !void {
    const root = @import("../root.zig");
    const hydrogens = @import("../hydrogens.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    try hydrogens.addHs(&m);
    const types = try atomTypes(testing.allocator, &m);
    defer testing.allocator.free(types);
    try testing.expectEqualSlices(u8, expected, types[0..expected.len]);
}

test "atom types of common environments" {
    try expectTypes("CC(=O)Nc1ccccc1", &.{ 1, 3, 7, 10, 37, 37 });
    try expectTypes("c1ccncc1", &.{ 37, 37, 37, 38, 37, 37 });
    try expectTypes("c1cc[nH]c1", &.{ 64, 64, 63, 39, 63, 5, 5, 5, 23, 5 });
    try expectTypes("c1ncco1", &.{ 63, 66, 64, 63, 59 });
    try expectTypes("CC(=O)[O-]", &.{ 1, 41, 32, 32 });
    try expectTypes("C[N+](=O)[O-]", &.{ 1, 45, 32, 32 });
    try expectTypes("NC(N)=[NH2+]", &.{ 56, 57, 56, 56 });
    try expectTypes("CS(C)(=O)=O", &.{ 1, 18, 1, 32, 32 });
    try expectTypes("CC#N", &.{ 1, 4, 42 });
    try expectTypes("O", &.{ 70, 31, 31 });
    // Hydrogens: on carbon, on an alcohol, on a carboxylic acid.
    try expectTypes("CO", &.{ 1, 6, 5, 5, 5, 21 });
    try expectTypes("OC=O", &.{ 6, 3, 7, 24, 5 });
}

test "charges add up to the formal charge" {
    const root = @import("../root.zig");
    const hydrogens = @import("../hydrogens.zig");
    for ([_][]const u8{ "CC(=O)[O-]", "c1nnn[n-]1", "C[n+]1cc[nH]c1", "NC(N)=[NH2+]", "[NH3+]CC(=O)[O-]" }) |smiles| {
        var m = try root.parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        try hydrogens.addHs(&m);
        const q = try partialCharges(testing.allocator, &m);
        defer testing.allocator.free(q);
        var sum: f64 = 0;
        for (q) |x| sum += x;
        var formal: f64 = 0;
        for (m.atoms.items) |a| formal += @floatFromInt(a.formal_charge);
        try testing.expectApproxEqAbs(formal, sum, 1e-9);
    }
}

test "molecules MMFF cannot describe are refused" {
    const root = @import("../root.zig");
    const hydrogens = @import("../hydrogens.zig");
    var m = try root.parseSmiles(testing.allocator, "CB(C)C", .{});
    defer m.deinit();
    try hydrogens.addHs(&m);
    try testing.expect(!try hasAllParams(testing.allocator, &m));
    try testing.expectError(error.MissingAtomTypes, partialCharges(testing.allocator, &m));
    try testing.expectError(error.NoCoordinates, energy(testing.allocator, &m, .{}));
    var c = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer c.deinit();
    try hydrogens.addHs(&c);
    try testing.expect(try hasAllParams(testing.allocator, &c));
    try testing.expectError(error.NoCoordinates, energy(testing.allocator, &c, .{}));
}

test "atoms piled on one point do not count as a minimum" {
    const root = @import("../root.zig");
    const hydrogens = @import("../hydrogens.zig");
    const uff = @import("uff.zig");
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try hydrogens.addHs(&m);
    const zeros = try testing.allocator.alloc(Coord, m.numAtoms());
    defer testing.allocator.free(zeros);
    @memset(zeros, .{ 0, 0, 0 });
    try m.setCoords(zeros, true);
    const r = try optimize(testing.allocator, &m, .{});
    try testing.expect(!r.converged);
    try testing.expect(r.failure != null);
    try m.setCoords(zeros, true);
    const u = try uff.optimize(testing.allocator, &m, .{});
    try testing.expect(!u.converged);
    try testing.expect(u.failure != null);
    // Running out of steps is not a failure.
    var ok = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer ok.deinit();
    try hydrogens.addHs(&ok);
    const coords = try testing.allocator.alloc(Coord, ok.numAtoms());
    defer testing.allocator.free(coords);
    for (coords, 0..) |*c, i| {
        const x: f64 = @floatFromInt(i);
        c.* = .{ x, 0.3 * x * x, 0.1 * x };
    }
    try ok.setCoords(coords, true);
    const one = try uff.optimize(testing.allocator, &ok, .{ .max_iterations = 1 });
    try testing.expect(!one.converged and one.failure == null);
}
