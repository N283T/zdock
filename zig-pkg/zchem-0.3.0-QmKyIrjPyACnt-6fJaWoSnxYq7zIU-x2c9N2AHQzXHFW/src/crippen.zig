//! Wildman-Crippen logP and molar refractivity (RDKit `Crippen.MolLogP`,
//! `Crippen.MolMR`; S. A. Wildman and G. M. Crippen, J. Chem. Inf. Comput.
//! Sci. 39 (1999) 868).
//!
//! Every atom, hydrogens included, is assigned the first atom type of a
//! fixed list whose SMARTS pattern has a match starting at that atom, and
//! contributes that type's two parameters. Atoms no pattern accepts
//! contribute nothing.
//!
//! RDKit runs the patterns on a copy of the molecule with every hydrogen
//! added as an atom. zchem keeps hydrogens as counts, so the work is split:
//! the heavy-atom patterns are RDKit's table verbatim, run through the
//! SMARTS matcher (none of them can match a hydrogen atom, and hydrogen
//! counts read the same either way), and the nine hydrogen patterns are
//! ported by hand in `hydrogenType`, each quoted next to its predicate.
//!
//! The pattern table is compiled once into a `Model`, which is immutable
//! afterwards and can be shared.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const Query = query_mod.Query;

pub const Params = struct {
    logp: f64,
    mr: f64,
};

const AtomType = struct {
    label: []const u8,
    smarts: []const u8,
    logp: f64,
    mr: f64 = 0,
};

/// Heavy-atom types in matching order, from `defaultParamData` in RDKit's
/// `Descriptors/Crippen.cpp`. A molar refractivity left empty there is zero.
/// The order within an element matters (the first match wins) and is not
/// always the numbering of the paper.
pub const atom_types = [_]AtomType{
    .{ .label = "C1", .smarts = "[CH4]", .logp = 0.1441, .mr = 2.503 },
    .{ .label = "C1", .smarts = "[CH3]C", .logp = 0.1441, .mr = 2.503 },
    .{ .label = "C1", .smarts = "[CH2](C)C", .logp = 0.1441, .mr = 2.503 },
    .{ .label = "C2", .smarts = "[CH](C)(C)C", .logp = 0, .mr = 2.433 },
    .{ .label = "C2", .smarts = "[C](C)(C)(C)C", .logp = 0, .mr = 2.433 },
    .{ .label = "C3", .smarts = "[CH3][N,O,P,S,F,Cl,Br,I]", .logp = -0.2035, .mr = 2.753 },
    .{ .label = "C3", .smarts = "[CH2X4]([N,O,P,S,F,Cl,Br,I])[A;!#1]", .logp = -0.2035, .mr = 2.753 },
    .{ .label = "C4", .smarts = "[CH1X4]([N,O,P,S,F,Cl,Br,I])([A;!#1])[A;!#1]", .logp = -0.2051, .mr = 2.731 },
    .{ .label = "C4", .smarts = "[CH0X4]([N,O,P,S,F,Cl,Br,I])([A;!#1])([A;!#1])[A;!#1]", .logp = -0.2051, .mr = 2.731 },
    .{ .label = "C5", .smarts = "[C]=[!C;A;!#1]", .logp = -0.2783, .mr = 5.007 },
    .{ .label = "C6", .smarts = "[CH2]=C", .logp = 0.1551, .mr = 3.513 },
    .{ .label = "C6", .smarts = "[CH1](=C)[A;!#1]", .logp = 0.1551, .mr = 3.513 },
    .{ .label = "C6", .smarts = "[CH0](=C)([A;!#1])[A;!#1]", .logp = 0.1551, .mr = 3.513 },
    .{ .label = "C6", .smarts = "[C](=C)=C", .logp = 0.1551, .mr = 3.513 },
    .{ .label = "C7", .smarts = "[CX2]#[A;!#1]", .logp = 0.0017, .mr = 3.888 },
    .{ .label = "C8", .smarts = "[CH3]c", .logp = 0.08452, .mr = 2.464 },
    .{ .label = "C9", .smarts = "[CH3]a", .logp = -0.1444, .mr = 2.412 },
    .{ .label = "C10", .smarts = "[CH2X4]a", .logp = -0.0516, .mr = 2.488 },
    .{ .label = "C11", .smarts = "[CHX4]a", .logp = 0.1193, .mr = 2.582 },
    .{ .label = "C12", .smarts = "[CH0X4]a", .logp = -0.0967, .mr = 2.576 },
    .{ .label = "C13", .smarts = "[cH0]-[A;!C;!N;!O;!S;!F;!Cl;!Br;!I;!#1]", .logp = -0.5443, .mr = 4.041 },
    .{ .label = "C14", .smarts = "[c][#9]", .logp = 0, .mr = 3.257 },
    .{ .label = "C15", .smarts = "[c][#17]", .logp = 0.245, .mr = 3.564 },
    .{ .label = "C16", .smarts = "[c][#35]", .logp = 0.198, .mr = 3.18 },
    .{ .label = "C17", .smarts = "[c][#53]", .logp = 0, .mr = 3.104 },
    .{ .label = "C18", .smarts = "[cH]", .logp = 0.1581, .mr = 3.35 },
    .{ .label = "C19", .smarts = "[c](:a)(:a):a", .logp = 0.2955, .mr = 4.346 },
    .{ .label = "C20", .smarts = "[c](:a)(:a)-a", .logp = 0.2713, .mr = 3.904 },
    .{ .label = "C21", .smarts = "[c](:a)(:a)-C", .logp = 0.136, .mr = 3.509 },
    .{ .label = "C22", .smarts = "[c](:a)(:a)-N", .logp = 0.4619, .mr = 4.067 },
    .{ .label = "C23", .smarts = "[c](:a)(:a)-O", .logp = 0.5437, .mr = 3.853 },
    .{ .label = "C24", .smarts = "[c](:a)(:a)-S", .logp = 0.1893, .mr = 2.673 },
    .{ .label = "C25", .smarts = "[c](:a)(:a)=[C,N,O]", .logp = -0.8186, .mr = 3.135 },
    .{ .label = "C26", .smarts = "[C](=C)(a)[A;!#1]", .logp = 0.264, .mr = 4.305 },
    .{ .label = "C26", .smarts = "[C](=C)(c)a", .logp = 0.264, .mr = 4.305 },
    .{ .label = "C26", .smarts = "[CH1](=C)a", .logp = 0.264, .mr = 4.305 },
    .{ .label = "C26", .smarts = "[C]=c", .logp = 0.264, .mr = 4.305 },
    .{ .label = "C27", .smarts = "[CX4][A;!C;!N;!O;!P;!S;!F;!Cl;!Br;!I;!#1]", .logp = 0.2148, .mr = 2.693 },
    .{ .label = "CS", .smarts = "[#6]", .logp = 0.08129, .mr = 3.243 },
    .{ .label = "N1", .smarts = "[NH2+0][A;!#1]", .logp = -1.019, .mr = 2.262 },
    .{ .label = "N2", .smarts = "[NH+0]([A;!#1])[A;!#1]", .logp = -0.7096, .mr = 2.173 },
    .{ .label = "N3", .smarts = "[NH2+0]a", .logp = -1.027, .mr = 2.827 },
    .{ .label = "N4", .smarts = "[NH1+0]([!#1;A,a])a", .logp = -0.5188, .mr = 3 },
    .{ .label = "N5", .smarts = "[NH+0]=[!#1;A,a]", .logp = 0.08387, .mr = 1.757 },
    .{ .label = "N6", .smarts = "[N+0](=[!#1;A,a])[!#1;A,a]", .logp = 0.1836, .mr = 2.428 },
    .{ .label = "N7", .smarts = "[N+0]([A;!#1])([A;!#1])[A;!#1]", .logp = -0.3187, .mr = 1.839 },
    .{ .label = "N8", .smarts = "[N+0](a)([!#1;A,a])[A;!#1]", .logp = -0.4458, .mr = 2.819 },
    .{ .label = "N8", .smarts = "[N+0](a)(a)a", .logp = -0.4458, .mr = 2.819 },
    .{ .label = "N9", .smarts = "[N+0]#[A;!#1]", .logp = 0.01508, .mr = 1.725 },
    .{ .label = "N10", .smarts = "[NH3,NH2,NH;+,+2,+3]", .logp = -1.95 },
    .{ .label = "N11", .smarts = "[n+0]", .logp = -0.3239, .mr = 2.202 },
    .{ .label = "N12", .smarts = "[n;+,+2,+3]", .logp = -1.119 },
    .{ .label = "N13", .smarts = "[NH0;+,+2,+3]([A;!#1])([A;!#1])([A;!#1])[A;!#1]", .logp = -0.3396, .mr = 0.2604 },
    .{ .label = "N13", .smarts = "[NH0;+,+2,+3](=[A;!#1])([A;!#1])[!#1;A,a]", .logp = -0.3396, .mr = 0.2604 },
    .{ .label = "N13", .smarts = "[NH0;+,+2,+3](=[#6])=[#7]", .logp = -0.3396, .mr = 0.2604 },
    .{ .label = "N14", .smarts = "[N;+,+2,+3]#[A;!#1]", .logp = 0.2887, .mr = 3.359 },
    .{ .label = "N14", .smarts = "[N;-,-2,-3]", .logp = 0.2887, .mr = 3.359 },
    .{ .label = "N14", .smarts = "[N;+,+2,+3](=[N;-,-2,-3])=N", .logp = 0.2887, .mr = 3.359 },
    .{ .label = "NS", .smarts = "[#7]", .logp = -0.4806, .mr = 2.134 },
    .{ .label = "O1", .smarts = "[o]", .logp = 0.1552, .mr = 1.08 },
    .{ .label = "O2", .smarts = "[OH,OH2]", .logp = -0.2893, .mr = 0.8238 },
    .{ .label = "O3", .smarts = "[O]([A;!#1])[A;!#1]", .logp = -0.0684, .mr = 1.085 },
    .{ .label = "O4", .smarts = "[O](a)[!#1;A,a]", .logp = -0.4195, .mr = 1.182 },
    .{ .label = "O5", .smarts = "[O]=[#7,#8]", .logp = 0.0335, .mr = 3.367 },
    .{ .label = "O5", .smarts = "[OX1;-,-2,-3][#7]", .logp = 0.0335, .mr = 3.367 },
    .{ .label = "O6", .smarts = "[OX1;-,-2,-2][#16]", .logp = -0.3339, .mr = 0.7774 },
    .{ .label = "O6", .smarts = "[O;-0]=[#16;-0]", .logp = -0.3339, .mr = 0.7774 },
    .{ .label = "O12", .smarts = "[O-]C(=O)", .logp = -1.326 },
    .{ .label = "O7", .smarts = "[OX1;-,-2,-3][!#1;!N;!S]", .logp = -1.189, .mr = 0 },
    .{ .label = "O8", .smarts = "[O]=c", .logp = 0.1788, .mr = 3.135 },
    .{ .label = "O9", .smarts = "[O]=[CH]C", .logp = -0.1526, .mr = 0 },
    .{ .label = "O9", .smarts = "[O]=C(C)([A;!#1])", .logp = -0.1526, .mr = 0 },
    .{ .label = "O9", .smarts = "[O]=[CH][N,O]", .logp = -0.1526, .mr = 0 },
    .{ .label = "O9", .smarts = "[O]=[CH2]", .logp = -0.1526, .mr = 0 },
    .{ .label = "O9", .smarts = "[O]=[CX2]=O", .logp = -0.1526, .mr = 0 },
    .{ .label = "O10", .smarts = "[O]=[CH]c", .logp = 0.1129, .mr = 0.2215 },
    .{ .label = "O10", .smarts = "[O]=C([C,c])[a;!#1]", .logp = 0.1129, .mr = 0.2215 },
    .{ .label = "O10", .smarts = "[O]=C(c)[A;!#1]", .logp = 0.1129, .mr = 0.2215 },
    .{ .label = "O11", .smarts = "[O]=C([!#1;!#6])[!#1;!#6]", .logp = 0.4833, .mr = 0.389 },
    .{ .label = "OS", .smarts = "[#8]", .logp = -0.1188, .mr = 0.6865 },
    .{ .label = "F", .smarts = "[#9-0]", .logp = 0.4202, .mr = 1.108 },
    .{ .label = "Cl", .smarts = "[#17-0]", .logp = 0.6895, .mr = 5.853 },
    .{ .label = "Br", .smarts = "[#35-0]", .logp = 0.8456, .mr = 8.927 },
    .{ .label = "I", .smarts = "[#53-0]", .logp = 0.8857, .mr = 14.02 },
    .{ .label = "Hal", .smarts = "[#9,#17,#35,#53;-]", .logp = -2.996 },
    .{ .label = "Hal", .smarts = "[#53;+,+2,+3]", .logp = -2.996 },
    .{ .label = "Hal", .smarts = "[+;#3,#11,#19,#37,#55]", .logp = -2.996 },
    .{ .label = "P", .smarts = "[#15]", .logp = 0.8612, .mr = 6.92 },
    .{ .label = "S2", .smarts = "[S;-,-2,-3,-4,+1,+2,+3,+5,+6]", .logp = -0.0024, .mr = 7.365 },
    .{ .label = "S2", .smarts = "[S-0]=[N,O,P,S]", .logp = -0.0024, .mr = 7.365 },
    .{ .label = "S1", .smarts = "[S;A]", .logp = 0.6482, .mr = 7.591 },
    .{ .label = "S3", .smarts = "[s;a]", .logp = 0.6237, .mr = 6.691 },
    .{ .label = "Me1", .smarts = "[#3,#11,#19,#37,#55]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me1", .smarts = "[#4,#12,#20,#38,#56]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me1", .smarts = "[#5,#13,#31,#49,#81]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me1", .smarts = "[#14,#32,#50,#82]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me1", .smarts = "[#33,#51,#83]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me1", .smarts = "[#34,#52,#84]", .logp = -0.3808, .mr = 5.754 },
    .{ .label = "Me2", .smarts = "[#21,#22,#23,#24,#25,#26,#27,#28,#29,#30]", .logp = -0.0025 },
    .{ .label = "Me2", .smarts = "[#39,#40,#41,#42,#43,#44,#45,#46,#47,#48]", .logp = -0.0025 },
    .{ .label = "Me2", .smarts = "[#72,#73,#74,#75,#76,#77,#78,#79,#80]", .logp = -0.0025 },
};

/// Hydrogen types of the same table.
pub const HydrogenType = enum {
    /// On carbon or hydrogen.
    h1,
    /// Alcohol, water, and hydrogen on anything but C, N and O.
    h2,
    /// Amine, and hydroxyl on nitrogen.
    h3,
    /// Acid: hydroxyl next to a double bond, peroxide, hydroxyl on sulfur.
    h4,
    /// Everything else.
    hs,

    pub fn params(self: HydrogenType) Params {
        return switch (self) {
            .h1 => .{ .logp = 0.123, .mr = 1.057 },
            .h2 => .{ .logp = -0.2677, .mr = 1.395 },
            .h3 => .{ .logp = 0.2142, .mr = 0.9627 },
            .h4 => .{ .logp = 0.298, .mr = 1.805 },
            .hs => .{ .logp = 0.1125, .mr = 1.112 },
        };
    }
};

/// A bond SMARTS leaves unwritten: single or aromatic.
fn isDefaultBond(b: mol_mod.Bond) bool {
    return b.order == .single or b.order == .aromatic;
}

fn isAliphatic(a: Atom, atomic_num: u8) bool {
    return a.atomic_num == atomic_num and !a.is_aromatic;
}

/// `[CX4,c]`
fn isSaturatedOrAromaticCarbon(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    if (a.atomic_num != 6) return false;
    return a.is_aromatic or mol.degree(atom) + a.totalHs() == 4;
}

/// `[!#6;!#7;!#8;!#16]`
fn isNotCNOS(mol: *const Mol, atom: AtomIdx) bool {
    return switch (mol.atoms.items[atom].atomic_num) {
        6, 7, 8, 16 => false,
        else => true,
    };
}

/// `[#7]`
fn isNitrogen(mol: *const Mol, atom: AtomIdx) bool {
    return mol.atoms.items[atom].atomic_num == 7;
}

/// `C=[#6,#7,O,S]`
fn isUnsaturatedCarbon(mol: *const Mol, atom: AtomIdx) bool {
    if (!isAliphatic(mol.atoms.items[atom], 6)) return false;
    for (mol.bondsOf(atom)) |bi| {
        if (mol.bonds.items[bi].order != .double) continue;
        const nbr = mol.atoms.items[mol.neighbor(atom, bi)];
        if (nbr.atomic_num == 6 or nbr.atomic_num == 7 or isAliphatic(nbr, 8) or isAliphatic(nbr, 16)) return true;
    }
    return false;
}

/// `[O,S]`
fn isOxygenOrSulfur(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    return isAliphatic(a, 8) or isAliphatic(a, 16);
}

/// Whether `oxygen` has a neighbour, other than the hydrogen atom `h`,
/// across a single bond that satisfies `predicate`.
fn hasNeighbor(mol: *const Mol, oxygen: AtomIdx, h: ?AtomIdx, predicate: *const fn (*const Mol, AtomIdx) bool) bool {
    for (mol.bondsOf(oxygen)) |bi| {
        if (!isDefaultBond(mol.bonds.items[bi])) continue;
        const nbr = mol.neighbor(oxygen, bi);
        if (h != null and nbr == h.?) continue;
        if (predicate(mol, nbr)) return true;
    }
    return false;
}

/// Type of a hydrogen bonded to the atoms `parents`: the first pattern, in
/// table order, that some parent satisfies.
///
/// `h` is the hydrogen's own index when it is an atom of the graph and null
/// when it is one of the hydrogens counted on its single parent. Either way
/// the other hydrogens counted on a parent are neighbours of that parent as
/// far as the patterns are concerned.
fn hydrogenTypeOf(mol: *const Mol, h: ?AtomIdx, parents: []const AtomIdx) HydrogenType {
    // [#1][#6,#1]
    for (parents) |p| {
        const z = mol.atoms.items[p].atomic_num;
        if (z == 6 or z == 1) return .h1;
    }
    // [#1]O[CX4,c]
    for (parents) |p| {
        if (isAliphatic(mol.atoms.items[p], 8) and hasNeighbor(mol, p, h, isSaturatedOrAromaticCarbon)) return .h2;
    }
    // [#1]O[!#6;!#7;!#8;!#16], where the third atom may be another hydrogen
    // (water).
    for (parents) |p| {
        const a = mol.atoms.items[p];
        if (!isAliphatic(a, 8)) continue;
        const other_hs = a.totalHs() - @intFromBool(h == null);
        if (other_hs > 0 or hasNeighbor(mol, p, h, isNotCNOS)) return .h2;
    }
    // [#1][!#6;!#7;!#8]
    for (parents) |p| {
        switch (mol.atoms.items[p].atomic_num) {
            6, 7, 8 => {},
            else => return .h2,
        }
    }
    // [#1][#7]
    for (parents) |p| {
        if (mol.atoms.items[p].atomic_num == 7) return .h3;
    }
    // [#1]O[#7]
    for (parents) |p| {
        if (isAliphatic(mol.atoms.items[p], 8) and hasNeighbor(mol, p, h, isNitrogen)) return .h3;
    }
    // [#1]OC=[#6,#7,O,S]
    for (parents) |p| {
        if (isAliphatic(mol.atoms.items[p], 8) and hasNeighbor(mol, p, h, isUnsaturatedCarbon)) return .h4;
    }
    // [#1]O[O,S]
    for (parents) |p| {
        if (isAliphatic(mol.atoms.items[p], 8) and hasNeighbor(mol, p, h, isOxygenOrSulfur)) return .h4;
    }
    return .hs;
}

/// Type of the hydrogens counted on `parent` (they are all alike).
pub fn implicitHydrogenType(mol: *const Mol, parent: AtomIdx) HydrogenType {
    return hydrogenTypeOf(mol, null, &.{parent});
}

/// Type of a hydrogen that is an atom of the graph: an isotope, a proton,
/// a bridging hydrogen, half of H2.
pub fn hydrogenAtomType(mol: *const Mol, h: AtomIdx) HydrogenType {
    std.debug.assert(mol.atoms.items[h].atomic_num == 1);
    // A hydrogen counted on a hydrogen atom is a hydrogen neighbour.
    if (mol.atoms.items[h].totalHs() > 0) return .h1;
    var buffer: [8]AtomIdx = undefined;
    var n: usize = 0;
    for (mol.bondsOf(h)) |bi| {
        if (!isDefaultBond(mol.bonds.items[bi]) or n == buffer.len) continue;
        buffer[n] = mol.neighbor(h, bi);
        n += 1;
    }
    return hydrogenTypeOf(mol, h, buffer[0..n]);
}

const ElementSet = std.StaticBitSet(256);

/// Atomic numbers the atom expression can accept, erring on the side of
/// accepting: used to skip patterns that cannot match an atom.
fn possibleElements(q: *const Query, expr: query_mod.ExprIdx) ElementSet {
    switch (q.atom_exprs[expr]) {
        .element, .aliphatic_element, .aromatic_element => |z| {
            var set = ElementSet.empty;
            set.set(z);
            return set;
        },
        .recursive => |r| return possibleElements(q, q.recursive[r].atoms[0].expr),
        .both => |c| {
            var set = possibleElements(q, c[0]);
            set.setIntersection(possibleElements(q, c[1]));
            return set;
        },
        .either => |c| {
            var set = possibleElements(q, c[0]);
            set.setUnion(possibleElements(q, c[1]));
            return set;
        },
        else => return ElementSet.full,
    }
}

/// The compiled atom-type table.
pub const Model = struct {
    allocator: Allocator,
    queries: []Query,
    elements: []ElementSet,

    pub fn init(allocator: Allocator) Allocator.Error!Model {
        const queries = try allocator.alloc(Query, atom_types.len);
        errdefer allocator.free(queries);
        const elements = try allocator.alloc(ElementSet, atom_types.len);
        errdefer allocator.free(elements);
        var done: usize = 0;
        errdefer for (queries[0..done]) |*q| q.deinit();
        inline for (atom_types, 0..) |t, i| {
            // As a recursive environment the pattern becomes a test on its
            // first atom, which is the atom being typed.
            queries[i] = smarts.parse(allocator, "[$(" ++ t.smarts ++ ")]", null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done = i + 1;
            elements[i] = possibleElements(&queries[i], queries[i].pattern.atoms[0].expr);
        }
        return .{ .allocator = allocator, .queries = queries, .elements = elements };
    }

    pub fn deinit(self: *Model) void {
        for (self.queries) |*q| q.deinit();
        self.allocator.free(self.queries);
        self.allocator.free(self.elements);
        self.* = undefined;
    }

    /// Index into `atom_types` for every atom of the sanitized molecule;
    /// null for hydrogen atoms (see `hydrogenAtomType`) and for atoms no
    /// pattern accepts. `types` must have one entry per atom.
    pub fn assignTypes(self: *const Model, allocator: Allocator, mol: *Mol, types: []?u8) Allocator.Error!void {
        std.debug.assert(types.len == mol.numAtoms());
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        var target = try substructure.Target.init(scratch, mol);
        const tests = try scratch.alloc(?substructure.AtomTest, self.queries.len);
        @memset(tests, null);

        for (mol.atoms.items, types, 0..) |a, *t, i| {
            t.* = null;
            if (a.atomic_num == 1) continue;
            for (self.queries, self.elements, tests, 0..) |*q, set, *slot, k| {
                if (!set.isSet(a.atomic_num)) continue;
                if (slot.* == null) slot.* = try substructure.AtomTest.init(scratch, &target, q);
                if (try slot.*.?.matches(@intCast(i))) {
                    t.* = @intCast(k);
                    break;
                }
            }
        }
    }

    /// Contribution of every atom to logP and molar refractivity, as RDKit's
    /// `_CalcCrippenContribs` gives them for a molecule whose hydrogens are
    /// counts: the type of the atom itself, nothing for the counted
    /// hydrogens. A hydrogen atom of the graph has its own type; an atom no
    /// pattern accepts contributes zero. Both slices need one entry per atom.
    pub fn atomContribs(self: *const Model, allocator: Allocator, mol: *Mol, logp: []f64, mr: []f64) Allocator.Error!void {
        std.debug.assert(logp.len == mol.numAtoms() and mr.len == mol.numAtoms());
        const types = try allocator.alloc(?u8, mol.numAtoms());
        defer allocator.free(types);
        try self.assignTypes(allocator, mol, types);
        contribsOfTypes(mol, types, logp, mr);
    }

    /// `atomContribs` for types `assignTypes` gave: a caller that needs
    /// both the contributions and the sums assigns the types once, which
    /// is nearly all of the work.
    pub fn contribsOfTypes(mol: *const Mol, types: []const ?u8, logp: []f64, mr: []f64) void {
        std.debug.assert(types.len == mol.numAtoms() and logp.len == types.len and mr.len == types.len);
        for (mol.atoms.items, types, logp, mr, 0..) |a, t, *l, *m, i| {
            if (a.atomic_num == 1) {
                const p = hydrogenAtomType(mol, @intCast(i)).params();
                l.* = p.logp;
                m.* = p.mr;
            } else if (t) |k| {
                l.* = atom_types[k].logp;
                m.* = atom_types[k].mr;
            } else {
                l.* = 0;
                m.* = 0;
            }
        }
    }

    /// logP and molar refractivity of the sanitized molecule.
    ///
    /// Contributions are added in the order RDKit adds them (the atoms,
    /// then the counted hydrogens parent by parent), so the sums come out
    /// the same to the last bit.
    pub fn calc(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error!Params {
        const types = try allocator.alloc(?u8, mol.numAtoms());
        defer allocator.free(types);
        try self.assignTypes(allocator, mol, types);
        return paramsOfTypes(mol, types);
    }

    /// `calc` for types `assignTypes` gave (see `contribsOfTypes`).
    pub fn paramsOfTypes(mol: *const Mol, types: []const ?u8) Params {
        std.debug.assert(types.len == mol.numAtoms());
        var sum: Params = .{ .logp = 0, .mr = 0 };
        for (mol.atoms.items, types, 0..) |a, t, i| {
            if (a.atomic_num == 1) {
                const p = hydrogenAtomType(mol, @intCast(i)).params();
                sum.logp += p.logp;
                sum.mr += p.mr;
            } else if (t) |k| {
                sum.logp += atom_types[k].logp;
                sum.mr += atom_types[k].mr;
            }
        }
        for (mol.atoms.items, 0..) |a, i| {
            const n = a.totalHs();
            if (n == 0) continue;
            const p = implicitHydrogenType(mol, @intCast(i)).params();
            for (0..n) |_| {
                sum.logp += p.logp;
                sum.mr += p.mr;
            }
        }
        return sum;
    }
};

comptime {
    std.debug.assert(atom_types.len <= std.math.maxInt(u8));
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Reference = struct {
    smi: []const u8,
    logp: f64,
    mr: f64,
};

// Crippen.MolLogP and Crippen.MolMR of RDKit 2026.09.2, printed with repr.
const references = [_]Reference{
    .{ .smi = "CC", .logp = 1.0262, .mr = 11.348000000000003 },
    .{ .smi = "CCO", .logp = -0.0014000000000000123, .mr = 12.759800000000002 },
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .logp = 1.3101, .mr = 44.71030000000002 },
    .{ .smi = "CC(=O)NCCc1ccccc1", .logp = 1.3652000000000002, .mr = 48.82970000000003 },
    .{ .smi = "OC(=O)[C@H](C)N", .logp = -0.5817999999999999, .mr = 21.2852 },
    .{ .smi = "[NH4+]", .logp = 0.3762, .mr = 5.9848 },
    .{ .smi = "[O-]S(=O)(=O)[O-]", .logp = -1.3379999999999996, .mr = 10.4746 },
    .{ .smi = "c1ccc2[nH]ccc2c1", .logp = 2.1678999999999995, .mr = 38.29870000000001 },
    .{ .smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", .logp = -1.0293, .mr = 51.19600000000001 },
    .{ .smi = "CC(C)(C)c1ccccc1C(F)(F)F", .logp = 4.002900000000003, .mr = 50.14400000000003 },
    .{ .smi = "NC(=N)NCCC[C@H](N)C(=O)O", .logp = -1.338429999999999, .mr = 44.76200000000001 },
    .{ .smi = "CS(=O)(=O)O", .logp = -0.49599999999999983, .mr = 17.472600000000003 },
    .{ .smi = "C[N+](=O)[O-]", .logp = -0.10710000000000008, .mr = 12.9184 },
    .{ .smi = "OB(O)c1ccccc1", .logp = -0.6336000000000004, .mr = 36.267600000000016 },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .logp = -1.8630000000000002, .mr = 73.6551 },
    .{ .smi = "C#N", .logp = 0.13978, .mr = 6.67 },
    .{ .smi = "C=C=O", .logp = 0.0040000000000000036, .mr = 11.320500000000001 },
    .{ .smi = "Oc1ccccn1", .logp = 0.7871999999999999, .mr = 25.90179999999999 },
    .{ .smi = "C[S+](C)C", .logp = 0.4941, .mr = 25.13699999999999 },
    .{ .smi = "CSC(=S)N", .logp = 0.5930000000000001, .mr = 30.3004 },
    // Hydrogen types: water and hydronium (H2), peroxide (H4), hydroxylamine
    // (H3 twice), protonated carbonyl (HS).
    .{ .smi = "O", .logp = -0.8247, .mr = 3.6138 },
    .{ .smi = "[OH3+]", .logp = -0.9218999999999999, .mr = 4.8715 },
    .{ .smi = "OO", .logp = 0.01739999999999997, .mr = 5.2576 },
    .{ .smi = "NO", .logp = -0.6657000000000002, .mr = 5.9738999999999995 },
    .{ .smi = "[OH+]=C", .logp = -0.2091, .mr = 9.0568 },
    .{ .smi = "Cl", .logp = 0.4218, .mr = 7.247999999999999 },
    // Hydrogens that are atoms get the same types as counted ones.
    .{ .smi = "[2H]O[2H]", .logp = -0.8247, .mr = 3.6138 },
    .{ .smi = "[2H]O", .logp = -0.8247, .mr = 3.6138 },
    .{ .smi = "[H][H]", .logp = 0.246, .mr = 2.114 },
    .{ .smi = "[H+]", .logp = 0.1125, .mr = 1.112 },
    // Ions and metals; helium and the dummy atom have no type.
    .{ .smi = "[Na+].[Cl-]", .logp = -5.992, .mr = 0.0 },
    .{ .smi = "[Fe+2]", .logp = -0.0025, .mr = 0.0 },
    .{ .smi = "[He]", .logp = 0.0, .mr = 0.0 },
    .{ .smi = "*c1ccccc1", .logp = 0.8612, .mr = 26.075999999999993 },
    .{ .smi = "", .logp = 0.0, .mr = 0.0 },
    // A long sum that ends on the double just below 2.51545: one unit in
    // the last place more and it would print differently.
    .{ .smi = "c1ccc2c(c1)C(=CC3=[N]2[Ru]4567([C]8[C]4[C]5[C]6[C]78)(OC3=O)[O])N9CCN(CC9)C(=O)CCCC[C@H]1[C@@H]2[C@H](CS1)NC(=O)N2", .logp = 2.51545, .mr = 146.81039999999985 },
};

test "logP and MR are RDKit's to the last bit" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        const got = try model.calc(testing.allocator, &m);
        try testing.expectEqual(ref.logp, got.logp);
        try testing.expectEqual(ref.mr, got.mr);
    }
}

fn expectTypes(model: *const Model, smiles: []const u8, expected: []const []const u8) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const types = try testing.allocator.alloc(?u8, m.numAtoms());
    defer testing.allocator.free(types);
    try model.assignTypes(testing.allocator, &m, types);
    try testing.expectEqual(expected.len, types.len);
    for (types, expected) |t, label| {
        try testing.expectEqualStrings(label, if (t) |k| atom_types[k].label else "");
    }
}

// Labels from rdMolDescriptors._CalcCrippenContribs.
test "atom types" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    try expectTypes(&model, "CC(=O)Oc1ccccc1C(=O)O", &.{ "C1", "C5", "O9", "O4", "C23", "C18", "C18", "C18", "C18", "C21", "C5", "O10", "O2" });
    try expectTypes(&model, "CCN(C)c1ncc(Cl)cc1[N+](=O)[O-]", &.{ "C1", "C3", "N8", "C3", "C22", "N11", "C18", "C15", "Cl", "C18", "C22", "N13", "O5", "O5" });
    // The deuterium is an atom and typed as a hydrogen; the dummy atom
    // matches nothing.
    try expectTypes(&model, "[2H]C(F)=C[Si](C)(C)C.[K+].*", &.{ "", "C6", "F", "C6", "Me1", "C27", "C27", "C27", "Hal", "" });
}

test "hydrogen types" {
    const cases = [_]struct { smi: []const u8, atom: AtomIdx, expected: HydrogenType }{
        .{ .smi = "CO", .atom = 0, .expected = .h1 },
        .{ .smi = "CO", .atom = 1, .expected = .h2 },
        .{ .smi = "Oc1ccccc1", .atom = 0, .expected = .h2 },
        .{ .smi = "O[Si](C)(C)C", .atom = 0, .expected = .h2 },
        .{ .smi = "SC", .atom = 0, .expected = .h2 },
        .{ .smi = "CN", .atom = 1, .expected = .h3 },
        .{ .smi = "ON=C", .atom = 0, .expected = .h3 },
        .{ .smi = "OC(C)=O", .atom = 0, .expected = .h4 },
        .{ .smi = "OC=C", .atom = 0, .expected = .h4 },
        .{ .smi = "OS(C)(=O)=O", .atom = 0, .expected = .h4 },
        // Neither saturated nor aromatic carbon, and no double bond on it.
        .{ .smi = "OC#C", .atom = 0, .expected = .hs },
    };
    for (cases) |c| {
        errdefer std.debug.print("smiles: {s}\n", .{c.smi});
        var m = try parseSmiles(testing.allocator, c.smi, .{});
        defer m.deinit();
        try testing.expectEqual(c.expected, implicitHydrogenType(&m, c.atom));
    }
}
