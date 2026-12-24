//! AutoDock Vina X-Score (XS) atom typing for receptors (PDB) and ligands (`zchem`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const pdb_io = @import("pdb_io.zig");

pub const XsType = enum(u8) {
    C_H = 0,
    C_P = 1,
    N_P = 2,
    N_D = 3,
    N_A = 4,
    N_DA = 5,
    O_P = 6,
    O_D = 7,
    O_A = 8,
    O_DA = 9,
    S_P = 10,
    P_P = 11,
    F_H = 12,
    Cl_H = 13,
    Br_H = 14,
    I_H = 15,
    Met_D = 16,

    pub const count: usize = 17;

    pub fn radius(self: XsType) f64 {
        return xs_radii[@backingInt(self)];
    }

    pub fn isHydrophobic(self: XsType) bool {
        return switch (self) {
            .C_H, .F_H, .Cl_H, .Br_H, .I_H => true,
            else => false,
        };
    }

    pub fn isDonor(self: XsType) bool {
        return switch (self) {
            .N_D, .N_DA, .O_D, .O_DA, .Met_D => true,
            else => false,
        };
    }

    pub fn isAcceptor(self: XsType) bool {
        return switch (self) {
            .N_A, .N_DA, .O_A, .O_DA => true,
            else => false,
        };
    }

    pub fn name(self: XsType) []const u8 {
        return switch (self) {
            .C_H => "C_H",
            .C_P => "C_P",
            .N_P => "N_P",
            .N_D => "N_D",
            .N_A => "N_A",
            .N_DA => "N_DA",
            .O_P => "O_P",
            .O_D => "O_D",
            .O_A => "O_A",
            .O_DA => "O_DA",
            .S_P => "S_P",
            .P_P => "P_P",
            .F_H => "F_H",
            .Cl_H => "Cl_H",
            .Br_H => "Br_H",
            .I_H => "I_H",
            .Met_D => "Met_D",
        };
    }
};

/// Exact AutoDock Vina X-Score van der Waals radii (Å).
pub const xs_radii = [XsType.count]f64{
    1.9, // C_H
    1.9, // C_P
    1.8, // N_P
    1.8, // N_D
    1.8, // N_A
    1.8, // N_DA
    1.7, // O_P
    1.7, // O_D
    1.7, // O_A
    1.7, // O_DA
    2.0, // S_P
    2.1, // P_P
    1.5, // F_H
    1.8, // Cl_H
    2.0, // Br_H
    2.2, // I_H
    1.2, // Met_D
};

pub fn xsIsHBond(a: XsType, b: XsType) bool {
    return (a.isDonor() and b.isAcceptor()) or (a.isAcceptor() and b.isDonor());
}

pub fn xsIsHydrophobicPair(a: XsType, b: XsType) bool {
    return a.isHydrophobic() and b.isHydrophobic();
}

/// Assign XS type to a ligand molecule's heavy atoms using `zchem` connectivity, aromaticity, and H-counts.
/// Follows AutoDock Vina's `assign_xs_types` convention:
/// - C bonded only to C/H (or halogens? Vina defines C_H as C NOT bonded to heteroatom N/O/S/P/F/Cl/Br/I) -> C_H, else C_P
/// - N: donor if has H, acceptor if not positively charged/4-bonded/amide-like (or has lone pair)
/// - O: donor if has H, acceptor otherwise (in Vina, OH is O_DA, =O and -O- are O_A)
pub fn typeLigand(allocator: Allocator, mol: *const zchem.mol.Mol) ![]XsType {
    const n = mol.atoms.items.len;
    const types = try allocator.alloc(XsType, n);
    for (mol.atoms.items, 0..) |atom, i| {
        const adj = mol.adjacency.items[i].items;
        const total_h = atom.totalHs();
        switch (atom.atomic_num) {
            6 => { // Carbon
                var polar = false;
                for (adj) |bidx| {
                    const b = mol.bonds.items[bidx];
                    const nb = b.other(@intCast(i));
                    const nz = mol.atoms.items[nb].atomic_num;
                    if (nz != 6 and nz != 1) {
                        polar = true;
                        break;
                    }
                }
                types[i] = if (polar) .C_P else .C_H;
            },
            7 => { // Nitrogen
                const is_donor = total_h > 0;
                // Vina acceptor rule (AutoDock N vs NA): aromatic/sp/sp2 non-amide N without 4 bonds,
                // or sp3 amine with <=3 heavy+H bonds and formal charge <= 0.
                // Exclude protonated amines (formal_charge > 0) and amide nitrogens (bonded to C=O/C=S/S=O).
                var has_carbonyl_nb = false;
                var total_bonds: u8 = total_h;
                var has_multi_bond = false;
                for (adj) |bidx| {
                    const b = mol.bonds.items[bidx];
                    const nb = b.other(@intCast(i));
                    const nb_atom = mol.atoms.items[nb];
                    if (nb_atom.atomic_num != 1) total_bonds += 1;
                    if (b.order == .double or b.order == .triple) has_multi_bond = true;
                    if (nb_atom.atomic_num == 6 or nb_atom.atomic_num == 16) {
                        for (mol.adjacency.items[nb].items) |nb_bidx| {
                            const nb_b = mol.bonds.items[nb_bidx];
                            const nb2 = nb_b.other(nb);
                            const nb2_z = mol.atoms.items[nb2].atomic_num;
                            if ((nb_b.order == .double) and (nb2_z == 8 or nb2_z == 16)) {
                                has_carbonyl_nb = true;
                            }
                        }
                    }
                }
                const is_acceptor = atom.formal_charge <= 0 and
                    ((atom.is_aromatic and total_h == 0) or
                        (has_multi_bond and !is_donor) or
                        (total_bonds <= 3 and !has_carbonyl_nb and !atom.is_aromatic));
                types[i] = if (is_donor and is_acceptor) .N_DA else if (is_donor) .N_D else if (is_acceptor) .N_A else .N_P;
            },
            8 => { // Oxygen
                const is_donor = total_h > 0;
                const is_acceptor = true;
                types[i] = if (is_donor and is_acceptor) .O_DA else if (is_donor) .O_D else if (is_acceptor) .O_A else .O_P;
            },
            16 => types[i] = .S_P,
            15 => types[i] = .P_P,
            9 => types[i] = .F_H,
            17 => types[i] = .Cl_H,
            35 => types[i] = .Br_H,
            53 => types[i] = .I_H,
            else => {
                if (zchem.element.isMetal(atom.atomic_num)) {
                    types[i] = .Met_D;
                } else {
                    types[i] = .C_H;
                }
            },
        }
    }
    return types;
}

/// Assign exact AutoDock Vina XS type to standard protein receptor PDB atoms.
pub fn typeReceptorAtom(atom: *const pdb_io.ProteinAtom) XsType {
    const nm = atom.atomName();
    const res = std.mem.trim(u8, atom.resName(), " ");

    // Metals
    if (zchem.element.isMetal(atom.element)) return .Met_D;

    // Backbone atoms common to all standard amino acids
    if (std.mem.eql(u8, nm, "N")) {
        return if (std.mem.eql(u8, res, "PRO")) .N_P else .N_D;
    }
    if (std.mem.eql(u8, nm, "CA") or std.mem.eql(u8, nm, "C")) return .C_P;
    if (std.mem.eql(u8, nm, "O") or std.mem.eql(u8, nm, "OXT")) return .O_A;

    // Standard sidechain atoms
    if (atom.element == 6) {
        if (std.mem.eql(u8, res, "SER") and std.mem.eql(u8, nm, "CB")) return .C_P;
        if (std.mem.eql(u8, res, "THR") and std.mem.eql(u8, nm, "CB")) return .C_P;
        if (std.mem.eql(u8, res, "TYR") and std.mem.eql(u8, nm, "CZ")) return .C_P;
        if (std.mem.eql(u8, res, "ASN") and std.mem.eql(u8, nm, "CG")) return .C_P;
        if (std.mem.eql(u8, res, "GLN") and std.mem.eql(u8, nm, "CD")) return .C_P;
        if (std.mem.eql(u8, res, "ASP") and std.mem.eql(u8, nm, "CG")) return .C_P;
        if (std.mem.eql(u8, res, "GLU") and std.mem.eql(u8, nm, "CD")) return .C_P;
        if (std.mem.eql(u8, res, "LYS") and std.mem.eql(u8, nm, "CE")) return .C_P;
        if (std.mem.eql(u8, res, "ARG") and (std.mem.eql(u8, nm, "CD") or std.mem.eql(u8, nm, "CZ"))) return .C_P;
        if (std.mem.eql(u8, res, "HIS") and (std.mem.eql(u8, nm, "CG") or std.mem.eql(u8, nm, "CD2") or std.mem.eql(u8, nm, "CE1"))) return .C_P;
        if (std.mem.eql(u8, res, "TRP") and (std.mem.eql(u8, nm, "CD1") or std.mem.eql(u8, nm, "CE2"))) return .C_P;
        if (std.mem.eql(u8, res, "MET") and (std.mem.eql(u8, nm, "CG") or std.mem.eql(u8, nm, "CE"))) return .C_P;
        if (std.mem.eql(u8, res, "CYS") and std.mem.eql(u8, nm, "CB")) return .C_P;
        if (std.mem.eql(u8, res, "PRO") and std.mem.eql(u8, nm, "CD")) return .C_P;
        return .C_H;
    }

    if (atom.element == 7) {
        if (std.mem.eql(u8, res, "HIS")) {
            if (std.mem.eql(u8, nm, "ND1")) return .N_A;
            if (std.mem.eql(u8, nm, "NE2")) return .N_D;
        }
        if (std.mem.eql(u8, res, "ASN") or std.mem.eql(u8, res, "GLN") or
            std.mem.eql(u8, res, "ARG") or std.mem.eql(u8, res, "LYS") or std.mem.eql(u8, res, "TRP"))
        {
            return .N_D;
        }
        return .N_D;
    }

    if (atom.element == 8) {
        if (std.mem.eql(u8, res, "SER") and std.mem.eql(u8, nm, "OG")) return .O_DA;
        if (std.mem.eql(u8, res, "THR") and std.mem.eql(u8, nm, "OG1")) return .O_DA;
        if (std.mem.eql(u8, res, "TYR") and std.mem.eql(u8, nm, "OH")) return .O_DA;
        return .O_A;
    }

    return switch (atom.element) {
        16 => .S_P,
        15 => .P_P,
        9 => .F_H,
        17 => .Cl_H,
        35 => .Br_H,
        53 => .I_H,
        else => .C_H,
    };
}

pub fn typeReceptor(allocator: Allocator, rec: *const pdb_io.Receptor) ![]XsType {
    const out = try allocator.alloc(XsType, rec.atoms.len);
    for (rec.atoms, 0..) |*a, i| out[i] = typeReceptorAtom(a);
    return out;
}

test "typeReceptorAtom standard residues" {
    const mk = struct {
        fn a(name: []const u8, res: [3]u8, z: u8) pdb_io.ProteinAtom {
            var nb: [4]u8 = .{ ' ', ' ', ' ', ' ' };
            @memcpy(nb[0..name.len], name);
            return .{
                .coord = .{ 0, 0, 0 },
                .element = z,
                .atom_name = nb,
                .atom_name_len = @intCast(name.len),
                .res_name = res,
                .chain_id = 'A',
                .res_seq = 1,
                .res_idx = 0,
                .is_hetatm = false,
            };
        }
    }.a;
    try std.testing.expectEqual(XsType.N_D, typeReceptorAtom(&mk("N", "ALA".*, 7)));
    try std.testing.expectEqual(XsType.N_P, typeReceptorAtom(&mk("N", "PRO".*, 7)));
    try std.testing.expectEqual(XsType.O_DA, typeReceptorAtom(&mk("OG", "SER".*, 8)));
    try std.testing.expectEqual(XsType.O_A, typeReceptorAtom(&mk("O", "GLY".*, 8)));
    try std.testing.expectEqual(XsType.C_H, typeReceptorAtom(&mk("CB", "ALA".*, 6)));
    try std.testing.expectEqual(XsType.C_P, typeReceptorAtom(&mk("CB", "SER".*, 6)));
}
