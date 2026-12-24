//! Exact `LigandPro/Matcha` ligand atom featurization (`lig_feature_dims`) and
//! rotatable bond / torsion rotation mask construction (`bond_processing.py`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const pdb_io = @import("pdb_io.zig");

pub const Vec3f = pdb_io.Vec3f;

/// Exact 16 categorical feature dimensions from `matcha/utils/preprocessing.py` (`lig_feature_dims`).
/// Each tensor embedding table has size `dim + 1` (0 is padding index).
pub const lig_feature_dims = [16]usize{
    23, // 0: atomic_num
    4, // 1: chirality
    12, // 2: total_degree
    12, // 3: formal_charge
    8, // 4: implicit_valence
    10, // 5: total_num_hs
    6, // 6: radical_electrons
    6, // 7: hybridization
    2, // 8: is_aromatic
    8, // 9: num_rings
    2, // 10: is_in_ring3
    2, // 11: is_in_ring4
    2, // 12: is_in_ring5
    2, // 13: is_in_ring6
    2, // 14: is_in_ring7
    2, // 15: is_in_ring8
};

const possible_atomic_nums = [_]u8{ 1, 5, 6, 7, 8, 9, 12, 14, 15, 16, 17, 26, 33, 34, 35, 44, 45, 51, 53, 75, 77, 78 };

fn idxAtomicNum(z: u8) u32 {
    for (possible_atomic_nums, 0..) |p, i| {
        if (p == z) return @intCast(i + 1); // +1 padding shift
    }
    return 22 + 1; // 'misc'
}

fn idxChirality(tag: zchem.mol.ChiralTag) u32 {
    // RDKit: CHI_UNSPECIFIED=0, CHI_TETRAHEDRAL_CW=1, CHI_TETRAHEDRAL_CCW=2, CHI_OTHER=3
    return switch (tag) {
        .none => 0 + 1,
        .cw => 1 + 1,
        .ccw => 2 + 1,
    };
}

fn idxDegree(deg: usize) u32 {
    return @intCast(@min(deg, 11) + 1);
}

fn idxFormalCharge(fc: i8) u32 {
    if (fc >= -5 and fc <= 5) return @intCast(@as(i32, fc) + 5 + 1);
    return 11 + 1; // 'misc'
}

fn idxImplicitValence(iv: i8) u32 {
    if (iv >= 0 and iv <= 6) return @intCast(@as(i32, iv) + 1);
    return 7 + 1; // 'misc'
}

fn idxNumHs(nh: u8) u32 {
    if (nh <= 8) return @as(u32, nh) + 1;
    return 9 + 1; // 'misc'
}

fn idxRadicals(rad: u8) u32 {
    if (rad <= 4) return @as(u32, rad) + 1;
    return 5 + 1; // 'misc'
}

/// Infer RDKit hybridization index matching `['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc']` + 1.
fn idxHybridization(mol: *const zchem.mol.Mol, ai: usize) u32 {
    const atom = mol.atoms.items[ai];
    const adj = mol.adjacency.items[ai].items;
    var n_double: usize = 0;
    var n_triple: usize = 0;
    var has_arom: bool = atom.is_aromatic;
    for (adj) |bi| {
        const b = mol.bonds.items[bi];
        if (b.is_aromatic) has_arom = true;
        if (b.order == .double) n_double += 1;
        if (b.order == .triple) n_triple += 1;
    }
    const total_deg: usize = adj.len + atom.totalHs();
    // Match RDKit common organic/hypervalent rules
    if (n_triple >= 1 or n_double >= 2) return 0 + 1; // SP
    if (has_arom or n_double == 1) return 1 + 1; // SP2
    // Lone-pair conjugation approximation for aromatic-adjacent O/N/S
    if ((atom.atomic_num == 7 or atom.atomic_num == 8 or atom.atomic_num == 16) and atom.formal_charge <= 0) {
        for (adj) |bi| {
            const b = mol.bonds.items[bi];
            const nb = b.other(@intCast(ai));
            const nb_atom = mol.atoms.items[nb];
            if (nb_atom.is_aromatic) return 1 + 1; // SP2 (conjugated to aromatic ring)
            for (mol.adjacency.items[nb].items) |nb_bi| {
                const nb_b = mol.bonds.items[nb_bi];
                if (nb_b.order == .double) {
                    const nb2 = nb_b.other(nb);
                    const nb2_z = mol.atoms.items[nb2].atomic_num;
                    if (nb_atom.atomic_num == 6 and (nb2_z == 8 or nb2_z == 16 or nb2_z == 7 or nb2_z == 6)) {
                        // Amide/ester/enol N/O are SP2 in RDKit
                        if (atom.atomic_num == 7 or atom.atomic_num == 8) return 1 + 1;
                    }
                }
            }
        }
    }
    if (total_deg == 5) return 3 + 1; // SP3D
    if (total_deg == 6) return 4 + 1; // SP3D2
    if (total_deg <= 4) return 2 + 1; // SP3
    return 5 + 1; // misc
}

pub const LigFeatures = struct {
    allocator: Allocator,
    n_atoms: usize,
    // `[n_atoms * 16]` categorical indices (1-based, 0 = padding)
    x: []u32,
    // `[n_rotatable_bonds]` pairs `(u, v)` where `mask_rotate[b]` rotates around `pos[u] - pos[v]` around pivot `pos[v]`
    rot_bonds: [][2]u32,
    // `[n_rotatable_bonds * n_atoms]` boolean rotation masks (after collinear fix)
    mask_rotate: []bool,

    pub fn nRotBonds(self: *const LigFeatures) usize {
        return self.rot_bonds.len;
    }

    pub fn deinit(self: *LigFeatures) void {
        self.allocator.free(self.x);
        self.allocator.free(self.rot_bonds);
        self.allocator.free(self.mask_rotate);
        self.* = undefined;
    }
};

/// Featurize a heavy-atom `zchem.mol.Mol` (with 3D coords) to match `Matcha`'s exact input tensors.
pub fn featurizeLigand(allocator: Allocator, mol: *const zchem.mol.Mol, coords_f32: []const Vec3f) !LigFeatures {
    const n = mol.atoms.items.len;
    var ring_info = try zchem.rings.find(allocator, mol);
    defer ring_info.deinit();

    const x = try allocator.alloc(u32, n * 16);
    errdefer allocator.free(x);

    for (mol.atoms.items, 0..) |atom, i| {
        const adj = mol.adjacency.items[i].items;
        const total_h = atom.totalHs();
        const total_deg = adj.len + total_h;
        const imp_val: i8 = if (atom.implicit_hs >= 0) atom.implicit_hs else 0;
        const row = x[i * 16 .. (i + 1) * 16];

        var in_ring_size: [9]bool = @splat(false);
        for (ring_info.atom_rings) |r| {
            if (r.len < 3 or r.len > 8) continue;
            for (r) |ai| {
                if (ai == @as(u32, @intCast(i))) {
                    in_ring_size[r.len] = true;
                    break;
                }
            }
        }
        const n_rings: usize = if (i < ring_info.atom_ring_count.len) ring_info.atom_ring_count[i] else 0;

        row[0] = idxAtomicNum(atom.atomic_num);
        row[1] = idxChirality(atom.chiral_tag);
        row[2] = idxDegree(total_deg);
        row[3] = idxFormalCharge(atom.formal_charge);
        row[4] = idxImplicitValence(imp_val);
        row[5] = idxNumHs(total_h);
        row[6] = idxRadicals(atom.radical_electrons);
        row[7] = idxHybridization(mol, i);
        row[8] = if (atom.is_aromatic) 2 else 1;
        row[9] = @intCast(@min(n_rings, 7) + 1);
        row[10] = if (in_ring_size[3]) 2 else 1;
        row[11] = if (in_ring_size[4]) 2 else 1;
        row[12] = if (in_ring_size[5]) 2 else 1;
        row[13] = if (in_ring_size[6]) 2 else 1;
        row[14] = if (in_ring_size[7]) 2 else 1;
        row[15] = if (in_ring_size[8]) 2 else 1;
    }

    // Detect rotatable bonds matching `matcha/utils/bond_processing.py`:
    // single bond whose removal disconnects the molecule into 2 components each of size > 1.
    var rot_list: std.ArrayList([2]u32) = .empty;
    errdefer rot_list.deinit(allocator);
    var mask_list: std.ArrayList(bool) = .empty;
    errdefer mask_list.deinit(allocator);

    const vis = try allocator.alloc(bool, n);
    defer allocator.free(vis);
    const q = try allocator.alloc(u32, n);
    defer allocator.free(q);

    // Iterate edges in NetworkX G.edges() order: by min endpoint ascending, then adjacency order.
    for (0..n) |a_idx| {
        const a: u32 = @intCast(a_idx);
        for (mol.adjacency.items[a_idx].items) |bi| {
            const b = mol.bonds.items[bi];
            const other = b.other(a);
            if (other <= a) continue;
            if (b.order != .single or b.is_aromatic) continue;
            if (ring_info.isBondInRing(bi)) continue;

            // BFS from b.begin skipping edge bi
            @memset(vis, false);
            var qh: usize = 0;
            var qt: usize = 0;
            vis[b.begin] = true;
            q[qt] = b.begin;
            qt += 1;
            while (qh < qt) {
                const u_q = q[qh];
                qh += 1;
                for (mol.adjacency.items[u_q].items) |nb_bi| {
                    if (nb_bi == bi) continue;
                    const v_q = mol.bonds.items[nb_bi].other(u_q);
                    if (!vis[v_q]) {
                        vis[v_q] = true;
                        q[qt] = v_q;
                        qt += 1;
                    }
                }
            }
            if (qt == n) continue; // still connected
            const comp0 = qt;
            const comp1 = n - qt;
            if (comp0 <= 1 or comp1 <= 1) continue;

            // Pick smaller component to rotate (matches `sorted(components, key=len)[0]`)
            const rotate_begin_side = comp0 <= comp1;
            const u: u32, const v: u32 = if (rotate_begin_side) .{ b.end, b.begin } else .{ b.begin, b.end };
            try rot_list.append(allocator, .{ u, v });
            for (0..n) |ai| {
                try mask_list.append(allocator, if (rotate_begin_side) vis[ai] else !vis[ai]);
            }
        }
    }

    const rot_bonds = try rot_list.toOwnedSlice(allocator);
    errdefer allocator.free(rot_bonds);
    const mask_rotate = try mask_list.toOwnedSlice(allocator);
    errdefer allocator.free(mask_rotate);

    // Apply `fix_mask_rotate_using_bonds_on_one_line` (collinear bonds)
    if (rot_bonds.len >= 2 and coords_f32.len == n) {
        fixCollinearMasks(allocator, rot_bonds, mask_rotate, n, coords_f32) catch {};
    }

    return .{
        .allocator = allocator,
        .n_atoms = n,
        .x = x,
        .rot_bonds = rot_bonds,
        .mask_rotate = mask_rotate,
    };
}

fn dirVec(a: Vec3f, b: Vec3f) Vec3f {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    const l = @sqrt(dx * dx + dy * dy + dz * dz);
    if (l < 1e-8) return .{ 1, 0, 0 };
    return .{ dx / l, dy / l, dz / l };
}

fn absDot(a: Vec3f, b: Vec3f) f32 {
    return @abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}

fn fixCollinearMasks(
    allocator: Allocator,
    rot_bonds: [][2]u32,
    mask_rotate: []bool,
    n_atoms: usize,
    pos: []const Vec3f,
) !void {
    const nb = rot_bonds.len;
    const dirs = try allocator.alloc(Vec3f, nb);
    defer allocator.free(dirs);
    for (rot_bonds, 0..) |rb, i| dirs[i] = dirVec(pos[rb[0]], pos[rb[1]]);

    // Find collinear pairs: |dir_i · dir_j| > 0.995 AND swapped bond direction also > 0.995
    for (0..nb) |i| {
        for (i + 1..nb) |j| {
            if (absDot(dirs[i], dirs[j]) <= 0.995) continue;
            const bi = rot_bonds[i];
            const bj = rot_bonds[j];
            // Pick one atom from each bond not in the other
            const e1 = if (bi[0] != bj[0] and bi[0] != bj[1]) bi[0] else bi[1];
            const e2 = if (bj[0] != bi[0] and bj[0] != bi[1]) bj[0] else bj[1];
            const cross_dir = dirVec(pos[e1], pos[e2]);
            if (absDot(dirs[i], cross_dir) <= 0.995) continue;

            // Zero out smaller mask's atoms from larger mask
            var cnt_i: usize = 0;
            var cnt_j: usize = 0;
            for (0..n_atoms) |a| {
                if (mask_rotate[i * n_atoms + a]) cnt_i += 1;
                if (mask_rotate[j * n_atoms + a]) cnt_j += 1;
            }
            const small_idx = if (cnt_i <= cnt_j) i else j;
            const big_idx = if (cnt_i <= cnt_j) j else i;
            for (0..n_atoms) |a| {
                if (mask_rotate[small_idx * n_atoms + a] and mask_rotate[big_idx * n_atoms + a]) {
                    mask_rotate[big_idx * n_atoms + a] = false;
                }
            }
        }
    }
}
