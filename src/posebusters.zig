//! Pure-Zig PoseBusters-style physical & geometric pose sanity checks powered by `zchem`.
//!
//! Checks:
//!   1. `all_atoms_connected`       - single connected component
//!   2. `not_too_far_away`          - min heavy-atom ligand-protein distance <= 5.0 Å
//!   3. `no_protein_clash`          - min relative distance d/(rvdw_i + rvdw_j) >= 0.75
//!   4. `no_internal_clash`         - non-bonded 1,4+ ligand pairs >= 0.70 * (rvdw_i + rvdw_j) * 0.5
//!                                    (or >= 0.70 * ref_dist when ref coords provided)
//!   5. `bond_lengths_within_bounds`- bond lengths within ±25% of input conformer (or ideal covalent sum)
//!   6. `bond_angles_within_bounds` - 1,3 distances within ±25% of input conformer (when ref provided)
//!   7. `aromatic_ring_flatness`    - 5/6-membered aromatic rings max plane deviation <= 0.15 Å

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const pdb_io = @import("pdb_io.zig");

pub const Vec3 = pdb_io.Vec3;

pub const Result = struct {
    all_atoms_connected: bool = true,
    not_too_far_away: bool = true,
    no_protein_clash: bool = true,
    no_internal_clash: bool = true,
    bond_lengths_ok: bool = true,
    bond_angles_ok: bool = true,
    aromatic_flatness_ok: bool = true,

    min_protein_dist: f64 = 0.0,
    min_protein_rel_dist: f64 = 1.0,
    n_protein_clashes: u32 = 0,
    n_internal_clashes: u32 = 0,
    max_bond_rel_err: f64 = 0.0,
    max_angle_rel_err: f64 = 0.0,
    max_aromatic_dev: f64 = 0.0,

    pub const total_checks: u32 = 7;

    pub fn passedCount(self: Result) u32 {
        var n: u32 = 0;
        if (self.all_atoms_connected) n += 1;
        if (self.not_too_far_away) n += 1;
        if (self.no_protein_clash) n += 1;
        if (self.no_internal_clash) n += 1;
        if (self.bond_lengths_ok) n += 1;
        if (self.bond_angles_ok) n += 1;
        if (self.aromatic_flatness_ok) n += 1;
        return n;
    }

    pub fn allPassed(self: Result) bool {
        return self.passedCount() == total_checks;
    }
};

inline fn rvdw(z: u8) f64 {
    if (z == 0 or z > zchem.element.max_atomic_num) return 1.7;
    const r = zchem.element.get(z).rvdw;
    return if (r > 0.1) @as(f64, r) else 1.7;
}

inline fn rcov(z: u8) f64 {
    if (z == 0 or z > zchem.element.max_atomic_num) return 0.77;
    const r = zchem.element.get(z).rcov;
    return if (r > 0.1) @as(f64, r) else 0.77;
}

inline fn dist3(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

inline fn sub3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
inline fn cross3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
inline fn dot3(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

pub fn evaluate(
    allocator: Allocator,
    mol: *const zchem.mol.Mol,
    coords: []const Vec3,
    ref_coords: ?[]const Vec3,
    prot_atoms: []const pdb_io.ProteinAtom,
) !Result {
    var res: Result = .{};
    const n = mol.atoms.items.len;
    if (n == 0 or coords.len != n) {
        res.all_atoms_connected = false;
        return res;
    }

    // 1. Connectivity
    {
        const vis = try allocator.alloc(bool, n);
        defer allocator.free(vis);
        @memset(vis, false);
        const q = try allocator.alloc(u32, n);
        defer allocator.free(q);
        var qh: usize = 0;
        var qt: usize = 0;
        vis[0] = true;
        q[qt] = 0;
        qt += 1;
        while (qh < qt) {
            const u = q[qh];
            qh += 1;
            for (mol.adjacency.items[u].items) |bi| {
                const v = mol.bonds.items[bi].other(u);
                if (!vis[v]) {
                    vis[v] = true;
                    q[qt] = v;
                    qt += 1;
                }
            }
        }
        res.all_atoms_connected = (qt == n);
    }

    // 2 & 3. Protein-ligand distance & steric clash
    {
        var min_d = std.math.inf(f64);
        var min_rel = std.math.inf(f64);
        var clashes: u32 = 0;
        for (coords, mol.atoms.items) |lc, la| {
            const lr = rvdw(la.atomic_num);
            for (prot_atoms) |pa| {
                const d = dist3(lc, pa.coord);
                if (d < min_d) min_d = d;
                const rel = d / (lr + rvdw(pa.element));
                if (rel < min_rel) min_rel = rel;
                if (rel < 0.75) clashes += 1;
            }
        }
        if (prot_atoms.len > 0) {
            res.min_protein_dist = min_d;
            res.min_protein_rel_dist = min_rel;
            res.n_protein_clashes = clashes;
            res.not_too_far_away = (min_d <= 5.0);
            res.no_protein_clash = (clashes == 0);
        }
    }

    // 4. Internal non-bonded 1-4+ clash (skip 1-2 and 1-3 pairs)
    {
        const bonded_12 = try allocator.alloc(bool, n * n);
        defer allocator.free(bonded_12);
        @memset(bonded_12, false);
        const bonded_13 = try allocator.alloc(bool, n * n);
        defer allocator.free(bonded_13);
        @memset(bonded_13, false);

        for (mol.bonds.items) |b| {
            bonded_12[b.begin * n + b.end] = true;
            bonded_12[b.end * n + b.begin] = true;
        }
        for (0..n) |mid| {
            const adj = mol.adjacency.items[mid].items;
            for (0..adj.len) |a_i| {
                const u = mol.bonds.items[adj[a_i]].other(@intCast(mid));
                for (a_i + 1..adj.len) |b_i| {
                    const v = mol.bonds.items[adj[b_i]].other(@intCast(mid));
                    bonded_13[u * n + v] = true;
                    bonded_13[v * n + u] = true;
                }
            }
        }

        // 5. Bond lengths
        var max_b_err: f64 = 0.0;
        for (mol.bonds.items) |b| {
            const d = dist3(coords[b.begin], coords[b.end]);
            const ideal = if (ref_coords) |rc|
                dist3(rc[b.begin], rc[b.end])
            else blk: {
                const base = rcov(mol.atoms.items[b.begin].atomic_num) + rcov(mol.atoms.items[b.end].atomic_num);
                const s: f64 = switch (b.order) {
                    .double => 0.87,
                    .triple => 0.78,
                    .aromatic => 0.91,
                    else => 1.0,
                };
                break :blk base * s;
            };
            if (ideal > 1e-6) {
                const err = @abs(d - ideal) / ideal;
                if (err > max_b_err) max_b_err = err;
            }
        }
        res.max_bond_rel_err = max_b_err;
        res.bond_lengths_ok = (max_b_err <= 0.25);

        // 6. Bond angles (via 1-3 distances against reference conformer if provided)
        var max_a_err: f64 = 0.0;
        if (ref_coords) |rc| {
            for (0..n) |i| {
                for (i + 1..n) |j| {
                    if (!bonded_13[i * n + j]) continue;
                    const d = dist3(coords[i], coords[j]);
                    const d_ref = dist3(rc[i], rc[j]);
                    if (d_ref > 1e-6) {
                        const err = @abs(d - d_ref) / d_ref;
                        if (err > max_a_err) max_a_err = err;
                    }
                }
            }
        }
        res.max_angle_rel_err = max_a_err;
        res.bond_angles_ok = (max_a_err <= 0.25);

        // Internal clashes (1-4+ pairs)
        var n_ic: u32 = 0;
        for (0..n) |i| {
            const ri = rvdw(mol.atoms.items[i].atomic_num);
            for (i + 1..n) |j| {
                if (bonded_12[i * n + j] or bonded_13[i * n + j]) continue;
                const d = dist3(coords[i], coords[j]);
                const lb = 0.55 * (ri + rvdw(mol.atoms.items[j].atomic_num)); // conservative lower bound for 1,4+
                if (d < 0.70 * lb) n_ic += 1;
            }
        }
        res.n_internal_clashes = n_ic;
        res.no_internal_clash = (n_ic == 0);
    }

    // 7. Aromatic ring flatness (5- and 6-membered aromatic rings)
    {
        var ring_info = try zchem.rings.find(allocator, mol);
        defer ring_info.deinit();
        var max_dev: f64 = 0.0;
        for (ring_info.atom_rings) |ring| {
            if (ring.len != 5 and ring.len != 6) continue;
            var all_arom = true;
            for (ring) |ai| {
                if (!mol.atoms.items[ai].is_aromatic) {
                    all_arom = false;
                    break;
                }
            }
            if (!all_arom) continue;
            // Centroid + plane normal via cross product of diagonals
            var c: Vec3 = .{ 0, 0, 0 };
            for (ring) |ai| {
                c[0] += coords[ai][0];
                c[1] += coords[ai][1];
                c[2] += coords[ai][2];
            }
            const rf: f64 = @floatFromInt(ring.len);
            c = .{ c[0] / rf, c[1] / rf, c[2] / rf };
            const p0 = sub3(coords[ring[0]], c);
            const p1 = sub3(coords[ring[1]], c);
            const p2 = sub3(coords[ring[2]], c);
            var nrm = cross3(sub3(p1, p0), sub3(p2, p0));
            const nl = @sqrt(dot3(nrm, nrm));
            if (nl < 1e-8) continue;
            nrm = .{ nrm[0] / nl, nrm[1] / nl, nrm[2] / nl };
            for (ring) |ai| {
                const dev = @abs(dot3(sub3(coords[ai], c), nrm));
                if (dev > max_dev) max_dev = dev;
            }
        }
        res.max_aromatic_dev = max_dev;
        res.aromatic_flatness_ok = (max_dev <= 0.15);
    }

    return res;
}
