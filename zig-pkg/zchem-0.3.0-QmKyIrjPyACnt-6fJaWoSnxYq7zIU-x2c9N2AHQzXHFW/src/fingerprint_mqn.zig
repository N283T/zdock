//! Molecular Quantum Numbers (Nguyen, Reymond et al., ChemMedChem 4, 1803,
//! 2009): 42 integer counts of atoms, bonds, polarity, topology and ring
//! sizes, as RDKit's `rdMolDescriptors.MQNs_` computes them (`MQN.cpp`).
//!
//! Like RDKit this is not the paper's definition: donors and acceptors are
//! counted as in `MQN.cpp`, and aromatic bonds are split evenly between the
//! cyclic single and double bond counts. Ring counts use zchem's relevant
//! cycles where RDKit uses its symmetrized SSSR; the two agree on ordinary
//! molecules (see `docs/rdkit-differences.md`).
//!
//! Indices, as in RDKit: 0 C, 1 F, 2 Cl, 3 Br, 4 I, 5 S, 6 P, 7 acyclic N,
//! 8 cyclic N, 9 acyclic O, 10 cyclic O, 11 heavy atoms, 12-14 acyclic
//! single, double, triple bonds, 15-17 cyclic ones, 18 rotatable bonds,
//! 19 H-bond acceptor sites, 20 acceptor atoms, 21 donor sites, 22 donor
//! atoms, 23 negative charges, 24 positive charges, 25 heavy atoms of
//! degree 1, 26-28 acyclic of degree 2, 3, 4, 29-31 cyclic of degree 2, 3,
//! 4, 32-38 rings of 3 to 9 atoms (`index = size + 29`), 39 larger rings,
//! 40 atoms in two or more rings, 41 bonds in two or more rings.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const size = 42;

/// The 42 counts of a sanitized molecule.
pub fn compute(mol: *Mol) Allocator.Error![size]u32 {
    var res: [size]u32 = @splat(0);
    const info = try mol.ringInfo();

    for (mol.atoms.items, 0..) |a, i| {
        const atom: AtomIdx = @intCast(i);
        const n_hs: u32 = a.totalHs();
        const n_rings: u32 = info.atom_ring_count[i];
        const degree = mol.degree(atom);
        switch (a.atomic_num) {
            6 => res[0] += 1,
            9 => res[1] += 1,
            17 => res[2] += 1,
            35 => res[3] += 1,
            53 => res[4] += 1,
            16 => res[5] += 1,
            15 => res[6] += 1,
            7 => {
                if (n_rings == 0) res[7] += 1 else res[8] += 1;
                if (degree != 4) {
                    res[19] += 1;
                    res[20] += 1;
                }
                if (n_hs > 0) {
                    res[21] += n_hs;
                    res[22] += 1;
                }
            },
            8 => {
                if (n_rings == 0) res[9] += 1 else res[10] += 1;
                res[20] += 1;
                res[19] += if (a.formal_charge != -1) 2 else 3;
                if (n_hs > 0) {
                    res[21] += n_hs;
                    res[22] += 1;
                }
            },
            else => {},
        }
        if (a.formal_charge > 0) {
            res[24] += 1;
        } else if (a.formal_charge < 0) {
            res[23] += 1;
        }
        if (a.atomic_num != 1) {
            switch (degree) {
                1 => res[25] += 1,
                2 => if (n_rings == 0) {
                    res[26] += 1;
                } else {
                    res[29] += 1;
                },
                3 => if (n_rings == 0) {
                    res[27] += 1;
                } else {
                    res[30] += 1;
                },
                4 => if (n_rings == 0) {
                    res[28] += 1;
                } else {
                    res[31] += 1;
                },
                else => {},
            }
            if (n_rings >= 2) res[40] += 1;
        }
    }
    res[11] = descriptors.heavyAtomCount(mol);

    var n_aromatic: u32 = 0;
    for (mol.bonds.items, 0..) |b, i| {
        if (b.is_aromatic) n_aromatic += 1;
        const cyclic = info.bond_ring_count[i] > 0;
        // RDKit's bond type AROMATIC is neither of these.
        if (!b.is_aromatic and b.order != .aromatic) {
            const base: usize = switch (b.order) {
                .single => 12,
                .double => 13,
                .triple => 14,
                else => size,
            };
            if (base < size) res[if (cyclic) base + 3 else base] += 1;
        }
        if (info.bond_ring_count[i] >= 2) res[41] += 1;
    }
    res[15] += n_aromatic / 2;
    res[16] += n_aromatic / 2;
    res[15] += n_aromatic % 2;
    res[18] = try descriptors.rotatableBondCount(mol);

    for (info.atom_rings) |ring| {
        if (ring.len < 10) res[ring.len + 29] += 1 else res[39] += 1;
    }
    return res;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectMqn(smiles: []const u8, expected: [size]u32) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    try testing.expectEqualSlices(u32, &expected, &try compute(&m));
}

// rdMolDescriptors.MQNs_ of RDKit 2026.09.2.
test "MQN agrees with RDKit" {
    try expectMqn("CCO", .{ 2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 3, 2, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    try expectMqn("CC(=O)Oc1ccccc1C(=O)O", .{ 9, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 13, 5, 2, 0, 3, 3, 0, 2, 8, 4, 1, 1, 0, 0, 4, 1, 2, 0, 4, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 });
    try expectMqn("C[N+](C)(C)CC1CC1.[Cl-]", .{ 7, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 9, 5, 0, 0, 3, 0, 0, 2, 0, 0, 0, 0, 1, 1, 3, 1, 0, 1, 2, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
}
