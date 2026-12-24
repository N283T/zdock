//! Rooted torsion tree for flexible ligand docking with exact analytical
//! forward kinematics and gradient backpropagation `(dE/dx_i) -> (dE/dT, dE/dw, dE/dphi_j)`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const pdb_io = @import("pdb_io.zig");

pub const Vec3 = pdb_io.Vec3;
pub const Quat = [4]f64; // (w, x, y, z)
pub const Mat3 = [9]f64; // row-major 3x3

pub fn add3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}
pub fn sub3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
pub fn scale3(a: Vec3, s: f64) Vec3 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}
pub fn dot3(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
pub fn cross3(a: Vec3, b: Vec3) Vec3 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}
pub fn norm3(a: Vec3) f64 {
    return @sqrt(dot3(a, a));
}
pub fn normalize3(a: Vec3) Vec3 {
    const n = norm3(a);
    if (n < 1e-12) return .{ 1, 0, 0 };
    return scale3(a, 1.0 / n);
}

pub fn quatNormalize(q: Quat) Quat {
    const n = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12) return .{ 1, 0, 0, 0 };
    return .{ q[0] / n, q[1] / n, q[2] / n, q[3] / n };
}

pub fn quatMul(a: Quat, b: Quat) Quat {
    return .{
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

/// Incremental rotation `dq = exp(0.5 * w)` left-multiplied onto `q` (world-frame angular velocity `w`).
pub fn quatApplyOmega(q: Quat, w: Vec3) Quat {
    const angle = norm3(w);
    if (angle < 1e-12) return quatNormalize(q);
    const half = 0.5 * angle;
    const s = @sin(half) / angle;
    const dq: Quat = .{ @cos(half), w[0] * s, w[1] * s, w[2] * s };
    return quatNormalize(quatMul(dq, q));
}

pub fn quatToMat(q_in: Quat) Mat3 {
    const q = quatNormalize(q_in);
    const w = q[0];
    const x = q[1];
    const y = q[2];
    const z = q[3];
    return .{
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
    };
}

pub fn matVec(m: Mat3, v: Vec3) Vec3 {
    return .{
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

pub fn matMul(a: Mat3, b: Mat3) Mat3 {
    var c: Mat3 = undefined;
    inline for (0..3) |i| {
        inline for (0..3) |j| {
            c[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] +
                a[i * 3 + 1] * b[1 * 3 + j] +
                a[i * 3 + 2] * b[2 * 3 + j];
        }
    }
    return c;
}

pub fn axisAngleMat(axis_unit: Vec3, angle: f64) Mat3 {
    const c = @cos(angle);
    const s = @sin(angle);
    const t = 1.0 - c;
    const x = axis_unit[0];
    const y = axis_unit[1];
    const z = axis_unit[2];
    return .{
        t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c,
    };
}

pub const Conf = struct {
    position: Vec3,
    orientation: Quat,
    torsions: []f64,

    pub fn init(allocator: Allocator, n_torsions: usize) !Conf {
        const tor = try allocator.alloc(f64, n_torsions);
        @memset(tor, 0.0);
        return .{ .position = .{ 0, 0, 0 }, .orientation = .{ 1, 0, 0, 0 }, .torsions = tor };
    }

    pub fn deinit(self: *Conf, allocator: Allocator) void {
        allocator.free(self.torsions);
        self.* = undefined;
    }

    pub fn copyFrom(self: *Conf, other: *const Conf) void {
        self.position = other.position;
        self.orientation = other.orientation;
        @memcpy(self.torsions, other.torsions);
    }

    pub fn dofCount(self: *const Conf) usize {
        return 6 + self.torsions.len;
    }
};

pub const Grad = struct {
    d_pos: Vec3,
    d_rot: Vec3, // gradient w.r.t. world-frame infinitesimal rotation vector w
    d_tor: []f64,

    pub fn init(allocator: Allocator, n_torsions: usize) !Grad {
        const tor = try allocator.alloc(f64, n_torsions);
        @memset(tor, 0.0);
        return .{ .d_pos = .{ 0, 0, 0 }, .d_rot = .{ 0, 0, 0 }, .d_tor = tor };
    }

    pub fn deinit(self: *Grad, allocator: Allocator) void {
        allocator.free(self.d_tor);
        self.* = undefined;
    }

    pub fn clear(self: *Grad) void {
        self.d_pos = .{ 0, 0, 0 };
        self.d_rot = .{ 0, 0, 0 };
        @memset(self.d_tor, 0.0);
    }
};

pub const Segment = struct {
    parent: i32, // -1 for root
    parent_atom: u32, // anchor atom in parent fragment
    child_atom: u32, // pivot atom in this fragment (local rotation origin)
    axis_ref: Vec3, // unit vector (child - parent) in reference frame
    pivot_ref: Vec3, // ref_coords[child_atom]
    atoms: []u32, // heavy atoms belonging strictly to this rigid fragment
};

pub const IntraPair = struct {
    i: u32,
    j: u32,
};

pub const TorsionTree = struct {
    allocator: Allocator,
    n_atoms: usize,
    ref_coords: []Vec3, // centered so initial root centroid is at origin
    init_center: Vec3,
    segments: []Segment, // topologically sorted: segments[0] is root, parent < idx
    atom_segment: []u32,
    intra_pairs: []IntraPair, // non-bonded 1-4+ pairs across different rigid fragments

    pub fn nTorsions(self: *const TorsionTree) usize {
        return if (self.segments.len > 0) self.segments.len - 1 else 0;
    }

    pub fn deinit(self: *TorsionTree) void {
        for (self.segments) |seg| self.allocator.free(seg.atoms);
        self.allocator.free(self.segments);
        self.allocator.free(self.ref_coords);
        self.allocator.free(self.atom_segment);
        self.allocator.free(self.intra_pairs);
        self.* = undefined;
    }

    /// Detect whether a bond is an amide C(=O)-N bond (non-rotatable in Vina).
    fn isAmideBond(mol: *const zchem.mol.Mol, b: zchem.mol.Bond) bool {
        const z0 = mol.atoms.items[b.begin].atomic_num;
        const z1 = mol.atoms.items[b.end].atomic_num;
        const c_idx: u32, const n_idx: u32 = if (z0 == 6 and z1 == 7)
            .{ b.begin, b.end }
        else if (z0 == 7 and z1 == 6)
            .{ b.end, b.begin }
        else
            return false;
        _ = n_idx;
        for (mol.adjacency.items[c_idx].items) |nb_bidx| {
            const nb_b = mol.bonds.items[nb_bidx];
            if (nb_b.order != .double) continue;
            const nb = nb_b.other(c_idx);
            const nz = mol.atoms.items[nb].atomic_num;
            if (nz == 8 or nz == 16) return true;
        }
        return false;
    }

    /// Build a rooted torsion tree from a heavy-atom `zchem.mol.Mol` with 3D coordinates.
    pub fn build(allocator: Allocator, mol: *const zchem.mol.Mol) !TorsionTree {
        const coords_src = mol.coords orelse return error.NoCoordinates;
        const n = mol.atoms.items.len;
        if (n == 0) return error.EmptyMolecule;

        var ring_info = try zchem.rings.find(allocator, mol);
        defer ring_info.deinit();

        // Mark rotatable single bonds: non-ring, non-amide, non-terminal (both endpoints have degree >= 2).
        const is_rot = try allocator.alloc(bool, mol.bonds.items.len);
        defer allocator.free(is_rot);
        for (mol.bonds.items, 0..) |b, bi| {
            const single = b.order == .single and !b.is_aromatic;
            const in_ring = ring_info.isBondInRing(@intCast(bi));
            const deg0 = mol.adjacency.items[b.begin].items.len;
            const deg1 = mol.adjacency.items[b.end].items.len;
            const non_term = deg0 >= 2 and deg1 >= 2;
            const amide = if (single and !in_ring and non_term) isAmideBond(mol, b) else false;
            is_rot[bi] = single and !in_ring and non_term and !amide;
        }

        // Partition atoms into rigid fragments via BFS avoiding rotatable bonds.
        const atom_frag = try allocator.alloc(i32, n);
        defer allocator.free(atom_frag);
        @memset(atom_frag, -1);

        var queue = try allocator.alloc(u32, n);
        defer allocator.free(queue);

        var frag_atoms: std.ArrayList([]u32) = .empty;
        errdefer {
            for (frag_atoms.items) |fa| allocator.free(fa);
            frag_atoms.deinit(allocator);
        }

        for (0..n) |start| {
            if (atom_frag[start] != -1) continue;
            const fid: i32 = @intCast(frag_atoms.items.len);
            var qh: usize = 0;
            var qt: usize = 0;
            atom_frag[start] = fid;
            queue[qt] = @intCast(start);
            qt += 1;
            while (qh < qt) {
                const u = queue[qh];
                qh += 1;
                for (mol.adjacency.items[u].items) |bidx| {
                    if (is_rot[bidx]) continue;
                    const v = mol.bonds.items[bidx].other(u);
                    if (atom_frag[v] == -1) {
                        atom_frag[v] = fid;
                        queue[qt] = v;
                        qt += 1;
                    }
                }
            }
            const slice = try allocator.dupe(u32, queue[0..qt]);
            try frag_atoms.append(allocator, slice);
        }

        const n_frags = frag_atoms.items.len;

        // Pick largest rigid fragment as root.
        var root_frag: usize = 0;
        for (frag_atoms.items, 0..) |fa, fi| {
            if (fa.len > frag_atoms.items[root_frag].len) root_frag = fi;
        }

        // Build fragment adjacency list across rotatable bonds.
        const FragEdge = struct { to_frag: u32, parent_atom: u32, child_atom: u32 };
        var frag_adj = try allocator.alloc(std.ArrayList(FragEdge), n_frags);
        defer {
            for (frag_adj) |*l| l.deinit(allocator);
            allocator.free(frag_adj);
        }
        for (frag_adj) |*l| l.* = .empty;

        for (mol.bonds.items, 0..) |b, bi| {
            if (!is_rot[bi]) continue;
            const f0: u32 = @intCast(atom_frag[b.begin]);
            const f1: u32 = @intCast(atom_frag[b.end]);
            if (f0 == f1) continue;
            try frag_adj[f0].append(allocator, .{ .to_frag = f1, .parent_atom = b.begin, .child_atom = b.end });
            try frag_adj[f1].append(allocator, .{ .to_frag = f0, .parent_atom = b.end, .child_atom = b.begin });
        }

        // Compute initial center = centroid of all heavy atoms (matches Matcha/Vina).
        var init_center: Vec3 = .{ 0, 0, 0 };
        for (coords_src) |c| {
            init_center[0] += c[0];
            init_center[1] += c[1];
            init_center[2] += c[2];
        }
        const nf: f64 = @floatFromInt(n);
        init_center = scale3(init_center, 1.0 / nf);

        const ref_coords = try allocator.alloc(Vec3, n);
        errdefer allocator.free(ref_coords);
        for (coords_src, 0..) |c, i| {
            ref_coords[i] = sub3(c, init_center);
        }

        // BFS from root_frag to build topologically sorted segment list (supports disconnected components too).
        const visited = try allocator.alloc(bool, n_frags);
        defer allocator.free(visited);
        @memset(visited, false);

        const atom_segment = try allocator.alloc(u32, n);
        errdefer allocator.free(atom_segment);

        var segments: std.ArrayList(Segment) = .empty;
        errdefer {
            for (segments.items) |s| allocator.free(s.atoms);
            segments.deinit(allocator);
        }

        var f_queue = try allocator.alloc(u32, n_frags);
        defer allocator.free(f_queue);
        var frag_to_seg = try allocator.alloc(i32, n_frags);
        defer allocator.free(frag_to_seg);
        @memset(frag_to_seg, -1);

        var qh: usize = 0;
        var qt: usize = 0;
        visited[root_frag] = true;
        f_queue[qt] = @intCast(root_frag);
        qt += 1;
        frag_to_seg[root_frag] = 0;
        const root_atoms = try allocator.dupe(u32, frag_atoms.items[root_frag]);
        for (root_atoms) |ai| atom_segment[ai] = 0;
        try segments.append(allocator, .{
            .parent = -1,
            .parent_atom = 0,
            .child_atom = 0,
            .axis_ref = .{ 1, 0, 0 },
            .pivot_ref = .{ 0, 0, 0 },
            .atoms = root_atoms,
        });

        while (qh < qt) {
            const uf = f_queue[qh];
            qh += 1;
            const useg = frag_to_seg[uf];
            for (frag_adj[uf].items) |e| {
                if (visited[e.to_frag]) continue;
                visited[e.to_frag] = true;
                const sidx: u32 = @intCast(segments.items.len);
                frag_to_seg[e.to_frag] = @intCast(sidx);
                f_queue[qt] = e.to_frag;
                qt += 1;
                const seg_atoms = try allocator.dupe(u32, frag_atoms.items[e.to_frag]);
                for (seg_atoms) |ai| atom_segment[ai] = sidx;
                const p_ref = ref_coords[e.parent_atom];
                const c_ref = ref_coords[e.child_atom];
                try segments.append(allocator, .{
                    .parent = useg,
                    .parent_atom = e.parent_atom,
                    .child_atom = e.child_atom,
                    .axis_ref = normalize3(sub3(c_ref, p_ref)),
                    .pivot_ref = c_ref,
                    .atoms = seg_atoms,
                });
            }
        }

        // Attach any disconnected fragments directly to root without torsion (not expected for single ligand).
        for (0..n_frags) |fi| {
            if (visited[fi]) continue;
            const merged_len = segments.items[0].atoms.len + frag_atoms.items[fi].len;
            const merged = try allocator.alloc(u32, merged_len);
            @memcpy(merged[0..segments.items[0].atoms.len], segments.items[0].atoms);
            @memcpy(merged[segments.items[0].atoms.len..], frag_atoms.items[fi]);
            allocator.free(segments.items[0].atoms);
            segments.items[0].atoms = merged;
            for (frag_atoms.items[fi]) |ai| atom_segment[ai] = 0;
        }

        for (frag_atoms.items) |fa| allocator.free(fa);
        frag_atoms.deinit(allocator);

        // Compute intramolecular 1-4+ non-bonded pairs across different rigid fragments (BFS graph distance >= 3).
        // Vina ignores 1-2, 1-3, AND 1-4 pairs? Wait: AutoDock Vina ignores 1-2, 1-3, AND pairs in the same rigid body,
        // and actually ignores 1-4 pairs too in default vina (`graph_distance < 4` is ignored in `non_cache.cpp` / `model.cpp` `num_bonds < 4`!).
        // Wait: let's check Vina's exact rule: in `vina/src/lib/model.cpp`, `bonded_to(a, 3, ...)` excludes 1-2 (1 bond), 1-3 (2 bonds), AND 1-4 (3 bonds), i.e., distance <= 3 bonds!
        const dist_buf = try allocator.alloc(i32, n);
        defer allocator.free(dist_buf);
        var pairs: std.ArrayList(IntraPair) = .empty;
        errdefer pairs.deinit(allocator);

        for (0..n) |src| {
            @memset(dist_buf, -1);
            var bq_h: usize = 0;
            var bq_t: usize = 0;
            dist_buf[src] = 0;
            queue[bq_t] = @intCast(src);
            bq_t += 1;
            while (bq_h < bq_t) {
                const u = queue[bq_h];
                bq_h += 1;
                const d = dist_buf[u];
                if (d >= 3) continue;
                for (mol.adjacency.items[u].items) |bidx| {
                    const v = mol.bonds.items[bidx].other(u);
                    if (dist_buf[v] == -1) {
                        dist_buf[v] = d + 1;
                        queue[bq_t] = v;
                        bq_t += 1;
                    }
                }
            }
            for (src + 1..n) |dst| {
                if (atom_segment[src] == atom_segment[dst]) continue;
                if (dist_buf[dst] != -1 and dist_buf[dst] <= 3) continue;
                try pairs.append(allocator, .{ .i = @intCast(src), .j = @intCast(dst) });
            }
        }

        return .{
            .allocator = allocator,
            .n_atoms = n,
            .ref_coords = ref_coords,
            .init_center = init_center,
            .segments = try segments.toOwnedSlice(allocator),
            .atom_segment = atom_segment,
            .intra_pairs = try pairs.toOwnedSlice(allocator),
        };
    }

    pub const Scratch = struct {
        seg_rot: []Mat3,
        seg_trans: []Vec3, // x_world(p) = seg_rot * p_ref + seg_trans
        seg_origin: []Vec3, // world pivot position
        seg_axis: []Vec3, // world unit rotation axis
        seg_force: []Vec3, // accumulated force on segment atoms (=-dE/dx)
        seg_torque: []Vec3, // accumulated torque around seg_origin

        pub fn init(allocator: Allocator, n_segs: usize) !Scratch {
            return .{
                .seg_rot = try allocator.alloc(Mat3, n_segs),
                .seg_trans = try allocator.alloc(Vec3, n_segs),
                .seg_origin = try allocator.alloc(Vec3, n_segs),
                .seg_axis = try allocator.alloc(Vec3, n_segs),
                .seg_force = try allocator.alloc(Vec3, n_segs),
                .seg_torque = try allocator.alloc(Vec3, n_segs),
            };
        }

        pub fn deinit(self: *Scratch, allocator: Allocator) void {
            allocator.free(self.seg_rot);
            allocator.free(self.seg_trans);
            allocator.free(self.seg_origin);
            allocator.free(self.seg_axis);
            allocator.free(self.seg_force);
            allocator.free(self.seg_torque);
            self.* = undefined;
        }
    };

    /// Forward kinematics: compute world-space atom coordinates `coords_out` from `conf`.
    pub fn forward(self: *const TorsionTree, conf: *const Conf, coords_out: []Vec3, scratch: *Scratch) void {
        const root_r = quatToMat(conf.orientation);
        scratch.seg_rot[0] = root_r;
        scratch.seg_trans[0] = conf.position;
        scratch.seg_origin[0] = conf.position;
        scratch.seg_axis[0] = .{ 1, 0, 0 };

        for (self.segments[0].atoms) |ai| {
            coords_out[ai] = add3(matVec(root_r, self.ref_coords[ai]), conf.position);
        }

        for (self.segments[1..], 1..) |seg, si| {
            const p: usize = @intCast(seg.parent);
            const pr = scratch.seg_rot[p];
            const pt = scratch.seg_trans[p];
            const origin = add3(matVec(pr, seg.pivot_ref), pt);
            const axis = normalize3(matVec(pr, seg.axis_ref));
            const phi = conf.torsions[si - 1];
            const r_local = axisAngleMat(axis, phi);
            const sr = matMul(r_local, pr);
            // x_world = r_local * (pr * x_ref + pt - origin) + origin
            const st = add3(matVec(r_local, sub3(pt, origin)), origin);

            scratch.seg_rot[si] = sr;
            scratch.seg_trans[si] = st;
            scratch.seg_origin[si] = origin;
            scratch.seg_axis[si] = axis;

            for (seg.atoms) |ai| {
                coords_out[ai] = add3(matVec(sr, self.ref_coords[ai]), st);
            }
        }
    }

    /// Backpropagate energy gradients `dE_dx[i] = ∂E/∂x_i` into generalized gradient `grad`
    /// (`∂E/∂T`, `∂E/∂ω`, `∂E/∂φ_j`).
    /// Must be called after `forward` with the same `coords` and `scratch`.
    pub fn backward(
        self: *const TorsionTree,
        coords: []const Vec3,
        dE_dx: []const Vec3,
        scratch: *Scratch,
        grad: *Grad,
    ) void {
        const ns = self.segments.len;
        @memset(scratch.seg_force, .{ 0, 0, 0 });
        @memset(scratch.seg_torque, .{ 0, 0, 0 });

        for (self.segments, 0..) |seg, si| {
            const orig = scratch.seg_origin[si];
            var f_sum: Vec3 = .{ 0, 0, 0 };
            var t_sum: Vec3 = .{ 0, 0, 0 };
            for (seg.atoms) |ai| {
                const g = dE_dx[ai];
                f_sum = add3(f_sum, g);
                t_sum = add3(t_sum, cross3(sub3(coords[ai], orig), g));
            }
            scratch.seg_force[si] = f_sum;
            scratch.seg_torque[si] = t_sum;
        }

        // Reverse topological traversal accumulating subtree force & torque onto parent.
        var si: usize = ns;
        while (si > 1) {
            si -= 1;
            const seg = self.segments[si];
            const p: usize = @intCast(seg.parent);
            const f = scratch.seg_force[si];
            const t = scratch.seg_torque[si];
            grad.d_tor[si - 1] = dot3(t, scratch.seg_axis[si]);

            const r_po = sub3(scratch.seg_origin[si], scratch.seg_origin[p]);
            scratch.seg_force[p] = add3(scratch.seg_force[p], f);
            scratch.seg_torque[p] = add3(scratch.seg_torque[p], add3(t, cross3(r_po, f)));
        }

        grad.d_pos = scratch.seg_force[0];
        grad.d_rot = scratch.seg_torque[0];
    }
};

test "torsion tree finite-difference gradient check" {
    const alloc = std.testing.allocator;
    // Build a 6-atom chain with 3 rotatable bonds (n-hexane): C0-C1-C2-C3-C4-C5
    const atoms = [_]zchem.AtomSpec{
        .{ .atomic_num = 6 }, .{ .atomic_num = 6 }, .{ .atomic_num = 6 },
        .{ .atomic_num = 6 }, .{ .atomic_num = 6 }, .{ .atomic_num = 6 },
    };
    const bonds = [_]zchem.BondSpec{
        .{ .begin = 0, .end = 1, .order = .single },
        .{ .begin = 1, .end = 2, .order = .single },
        .{ .begin = 2, .end = 3, .order = .single },
        .{ .begin = 3, .end = 4, .order = .single },
        .{ .begin = 4, .end = 5, .order = .single },
    };
    var mol = try zchem.buildMol(alloc, &atoms, &bonds, .{});
    defer mol.deinit();
    const init_coords = try alloc.alloc(zchem.mol.Coord, 6);
    init_coords[0] = .{ 0.0, 0.0, 0.0 };
    init_coords[1] = .{ 1.5, 0.0, 0.0 };
    init_coords[2] = .{ 2.2, 1.3, 0.0 };
    init_coords[3] = .{ 3.7, 1.3, 0.3 };
    init_coords[4] = .{ 4.4, 2.5, -0.4 };
    init_coords[5] = .{ 5.9, 2.5, 0.1 };
    mol.coords = init_coords;
    mol.coords_3d = true;

    var tree = try TorsionTree.build(alloc, &mol);
    defer tree.deinit();
    try std.testing.expectEqual(@as(usize, 3), tree.nTorsions());

    var scratch = try TorsionTree.Scratch.init(alloc, tree.segments.len);
    defer scratch.deinit(alloc);
    var conf = try Conf.init(alloc, tree.nTorsions());
    defer conf.deinit(alloc);
    conf.position = .{ 1.2, -0.7, 2.3 };
    conf.orientation = quatNormalize(.{ 0.7, 0.3, -0.4, 0.5 });
    conf.torsions[0] = 0.6;
    conf.torsions[1] = -1.1;
    conf.torsions[2] = 0.4;

    const coords = try alloc.alloc(Vec3, 6);
    defer alloc.free(coords);
    const dE = try alloc.alloc(Vec3, 6);
    defer alloc.free(dE);
    const targets = [_]Vec3{
        .{ 3.0, 1.0, -2.0 }, .{ -1.5, 4.0, 0.5 },  .{ 2.0, -3.0, 1.0 },
        .{ 0.5, 2.5, 4.0 },  .{ -2.0, -1.0, 3.0 }, .{ 4.0, 0.2, -1.5 },
    };

    const evalEnergy = struct {
        fn f(t: *const TorsionTree, c: *const Conf, crd: []Vec3, sc: *TorsionTree.Scratch, tgt: []const Vec3, grad_out: ?[]Vec3) f64 {
            t.forward(c, crd, sc);
            var e: f64 = 0.0;
            for (crd, tgt, 0..) |p, tg, i| {
                const dx = p[0] - tg[0];
                const dy = p[1] - tg[1];
                const dz = p[2] - tg[2];
                const w: f64 = 1.0 + 0.3 * @as(f64, @floatFromInt(i));
                e += 0.5 * w * (dx * dx + dy * dy + dz * dz);
                if (grad_out) |g| g[i] = .{ w * dx, w * dy, w * dz };
            }
            return e;
        }
    }.f;

    var grad = try Grad.init(alloc, tree.nTorsions());
    defer grad.deinit(alloc);
    _ = evalEnergy(&tree, &conf, coords, &scratch, &targets, dE);
    tree.backward(coords, dE, &scratch, &grad);

    const eps: f64 = 1e-6;
    // Check translation
    inline for (0..3) |k| {
        var cp = try Conf.init(alloc, tree.nTorsions());
        defer cp.deinit(alloc);
        cp.copyFrom(&conf);
        cp.position[k] += eps;
        const ep = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        cp.copyFrom(&conf);
        cp.position[k] -= eps;
        const em = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        const fd = (ep - em) / (2.0 * eps);
        const rel = @abs(fd - grad.d_pos[k]) / @max(1.0, @abs(fd));
        try std.testing.expect(rel < 1e-6);
    }
    // Check rotation (world-frame infinitesimal angle)
    inline for (0..3) |k| {
        var w: Vec3 = .{ 0, 0, 0 };
        w[k] = eps;
        var cp = try Conf.init(alloc, tree.nTorsions());
        defer cp.deinit(alloc);
        cp.copyFrom(&conf);
        cp.orientation = quatApplyOmega(conf.orientation, w);
        const ep = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        w[k] = -eps;
        cp.copyFrom(&conf);
        cp.orientation = quatApplyOmega(conf.orientation, w);
        const em = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        const fd = (ep - em) / (2.0 * eps);
        const rel = @abs(fd - grad.d_rot[k]) / @max(1.0, @abs(fd));
        try std.testing.expect(rel < 1e-6);
    }
    // Check torsions
    for (0..tree.nTorsions()) |j| {
        var cp = try Conf.init(alloc, tree.nTorsions());
        defer cp.deinit(alloc);
        cp.copyFrom(&conf);
        cp.torsions[j] += eps;
        const ep = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        cp.copyFrom(&conf);
        cp.torsions[j] -= eps;
        const em = evalEnergy(&tree, &cp, coords, &scratch, &targets, null);
        const fd = (ep - em) / (2.0 * eps);
        const rel = @abs(fd - grad.d_tor[j]) / @max(1.0, @abs(fd));
        try std.testing.expect(rel < 1e-6);
    }
}
