//! Ring analysis: ring systems and ring conformation.
//!
//! Ring systems (`ringSystems`): rings that share an atom form one system.
//! Each system is classified as monocyclic, spiro (rings joined by a single
//! shared atom), fused (rings sharing a bond), fused-spiro (both) or bridged
//! (two rings that share three or more atoms). Counts follow the smallest
//! set of smallest rings (`RingInfo.in_sssr`); the classification looks at
//! all relevant cycles, so cages whose faces meet only in edges (cubane) are
//! reported as fused. `systemSmiles` writes a system on its own.
//!
//! Puckering (`pucker`): Cremer and Pople, J. Am. Chem. Soc. 97, 1354
//! (1975), for rings of 3 to 32 atoms with 3D coordinates. The ring atoms are
//! taken in ring order, 1..N, with the mean-plane normal such that the atoms
//! run clockwise seen from its tip; q_m and phi_m for m = 2..floor((N-1)/2)
//! and, for even N, the signed amplitude of the last mode. For 6-rings the
//! spherical coordinates Q, theta (0 to 180 degrees) and phi = phi_2 are
//! given. Starting the numbering at another atom shifts phi_m by multiples
//! of 2 pi m / N, reversing the direction changes theta to 180 - theta and
//! phi to -phi.
//!
//! Conformation labels (`classify`) for 5- and 6-rings pick the nearest of
//! the ideal forms: for 6-rings chair (theta 0 or 180), boat (theta 90,
//! phi a multiple of 60), twist-boat (skew, theta 90, phi 30 + 60 k),
//! half-chair (theta 50.8 or 129.2, phi 30 + 60 k) and envelope (theta 54.7
//! or 125.3, phi 60 k); for 5-rings envelope (phi_2 a multiple of 36) and
//! twist (18 + 36 k). A ring whose total amplitude Q is below
//! `planar_threshold` is planar. The notation names the atoms by their number
//! in the ring: `1C4` is a chair with atom 1 above the plane and atom 4
//! below, `1,4B` a boat with atoms 1 and 4 above, `B1,4` below, `1S2` a
//! twist-boat with atom 1 above and atom 2 below, `1H2` a half-chair, `1E`
//! an envelope with atom 1 above (`E1` below) and `1T2` a 5-ring twist; this
//! numbering depends on where the ring list starts, and is not the carbohydrate
//! convention, which fixes the numbering by the ring's substituents.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const scaffold = @import("scaffold.zig");
const sanitize_mod = @import("sanitize.zig");
const standardize = @import("standardize.zig");
const valence = @import("valence.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;

pub const Error = Allocator.Error;

// ---------------------------------------------------------------------------
// Ring systems

pub const Kind = enum {
    monocyclic,
    spiro,
    fused,
    fused_spiro,
    bridged,

    pub fn name(self: Kind) []const u8 {
        return switch (self) {
            .monocyclic => "monocyclic",
            .spiro => "spiro",
            .fused => "fused",
            .fused_spiro => "fused-spiro",
            .bridged => "bridged",
        };
    }
};

pub const RingSystem = struct {
    /// Atoms of the system, ascending.
    atoms: []AtomIdx,
    /// Indices (into `RingInfo.atom_rings`) of the rings of the system that
    /// belong to the SSSR.
    rings: []u32,
    kind: Kind,
    /// Atoms that belong to two or more rings of the SSSR.
    n_fusion_atoms: u32,
    /// Bonds that belong to two or more rings of the SSSR.
    n_fusion_bonds: u32,
    /// Size of the largest ring of the SSSR in the system.
    largest_ring: u32,
    /// Atoms other than carbon (and hydrogen).
    n_hetero_atoms: u32,
    /// Every ring of the system is aromatic.
    aromatic: bool,
    /// At least one ring is aromatic.
    any_aromatic: bool,
    /// An aromatic ring contains a hetero atom.
    heteroaromatic: bool,

    pub fn nRings(self: RingSystem) usize {
        return self.rings.len;
    }

    pub fn deinit(self: *RingSystem, allocator: Allocator) void {
        allocator.free(self.atoms);
        allocator.free(self.rings);
        self.* = undefined;
    }
};

pub fn freeRingSystems(allocator: Allocator, systems: []RingSystem) void {
    for (systems) |*s| s.deinit(allocator);
    allocator.free(systems);
}

fn find(parent: []u32, x: u32) u32 {
    var r = x;
    while (parent[r] != r) r = parent[r];
    var c = x;
    while (parent[c] != r) {
        const next = parent[c];
        parent[c] = r;
        c = next;
    }
    return r;
}

fn ringIsAromatic(mol: *const Mol, bonds: []const BondIdx) bool {
    for (bonds) |bi| {
        if (mol.bonds.items[bi].order != .aromatic) return false;
    }
    return true;
}

/// The ring systems of the molecule, in order of their lowest atom. The
/// caller frees them with `freeRingSystems`.
pub fn ringSystems(allocator: Allocator, mol: *Mol) Error![]RingSystem {
    const info = try mol.ringInfo();
    const n = mol.numAtoms();
    const parent = try allocator.alloc(u32, n);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    for (info.atom_rings) |ring| {
        for (ring[1..]) |a| {
            const x = find(parent, ring[0]);
            const y = find(parent, a);
            if (x != y) parent[@max(x, y)] = @min(x, y);
        }
    }
    var out: std.ArrayList(RingSystem) = .empty;
    errdefer {
        for (out.items) |*s| s.deinit(allocator);
        out.deinit(allocator);
    }
    const done = try allocator.alloc(bool, n);
    defer allocator.free(done);
    @memset(done, false);
    var members: std.ArrayList(AtomIdx) = .empty;
    defer members.deinit(allocator);
    var all_rings: std.ArrayList(u32) = .empty;
    defer all_rings.deinit(allocator);
    var sssr: std.ArrayList(u32) = .empty;
    defer sssr.deinit(allocator);
    const ring_count_atom = try allocator.alloc(u32, n);
    defer allocator.free(ring_count_atom);
    const mark = try allocator.alloc(u8, n);
    defer allocator.free(mark);

    for (0..n) |start| {
        if (!info.isAtomInRing(@intCast(start)) or done[start]) continue;
        const rep = find(parent, @intCast(start));
        members.clearRetainingCapacity();
        all_rings.clearRetainingCapacity();
        sssr.clearRetainingCapacity();
        for (start..n) |a| {
            if (info.isAtomInRing(@intCast(a)) and find(parent, @intCast(a)) == rep) {
                try members.append(allocator, @intCast(a));
                done[a] = true;
            }
        }
        for (info.atom_rings, 0..) |ring, ri| {
            if (find(parent, ring[0]) != rep) continue;
            try all_rings.append(allocator, @intCast(ri));
            if (info.in_sssr[ri]) try sssr.append(allocator, @intCast(ri));
        }

        // Kind: look at every pair of relevant rings.
        var spiro = false;
        var fused = false;
        var bridged = false;
        @memset(mark, 0);
        for (all_rings.items, 0..) |r1, i| {
            for (info.atom_rings[r1]) |a| mark[a] = 1;
            for (all_rings.items[i + 1 ..]) |r2| {
                var shared: u32 = 0;
                for (info.atom_rings[r2]) |a| shared += mark[a];
                switch (shared) {
                    0 => {},
                    1 => spiro = true,
                    2 => fused = true,
                    else => bridged = true,
                }
            }
            for (info.atom_rings[r1]) |a| mark[a] = 0;
        }
        const kind: Kind = if (bridged) .bridged else if (spiro and fused) .fused_spiro else if (fused) .fused else if (spiro) .spiro else .monocyclic;

        // Fusion atoms and bonds, from the SSSR rings.
        @memset(ring_count_atom, 0);
        var largest: u32 = 0;
        var any_arom = false;
        var all_arom = true;
        var hetarom = false;
        var fusion_bonds: std.AutoHashMapUnmanaged(BondIdx, u32) = .empty;
        defer fusion_bonds.deinit(allocator);
        for (sssr.items) |ri| {
            const ring = info.atom_rings[ri];
            largest = @max(largest, @as(u32, @intCast(ring.len)));
            for (ring) |a| ring_count_atom[a] += 1;
            for (info.bond_rings[ri]) |bi| {
                const gop = try fusion_bonds.getOrPut(allocator, bi);
                if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
            }
            const arom = ringIsAromatic(mol, info.bond_rings[ri]);
            any_arom = any_arom or arom;
            all_arom = all_arom and arom;
            if (arom) {
                for (ring) |a| {
                    const z = mol.atoms.items[a].atomic_num;
                    if (z != 6 and z != 1) hetarom = true;
                }
            }
        }
        var n_fusion_atoms: u32 = 0;
        var n_hetero: u32 = 0;
        for (members.items) |a| {
            if (ring_count_atom[a] >= 2) n_fusion_atoms += 1;
            const z = mol.atoms.items[a].atomic_num;
            if (z != 6 and z != 1) n_hetero += 1;
        }
        var n_fusion_bonds: u32 = 0;
        var it = fusion_bonds.valueIterator();
        while (it.next()) |v| n_fusion_bonds += @intFromBool(v.* >= 2);

        const atoms_copy = try allocator.dupe(AtomIdx, members.items);
        errdefer allocator.free(atoms_copy);
        const rings_copy = try allocator.dupe(u32, sssr.items);
        errdefer allocator.free(rings_copy);
        try out.append(allocator, .{
            .atoms = atoms_copy,
            .rings = rings_copy,
            .kind = kind,
            .n_fusion_atoms = n_fusion_atoms,
            .n_fusion_bonds = n_fusion_bonds,
            .largest_ring = largest,
            .n_hetero_atoms = n_hetero,
            .aromatic = all_arom and sssr.items.len > 0,
            .any_aromatic = any_arom,
            .heteroaromatic = hetarom,
        });
    }
    return out.toOwnedSlice(allocator);
}

pub const SmilesOptions = struct {
    /// Keep atoms double-bonded to a ring atom of the system and nothing
    /// else (C=O, C=S, C=N exocyclic).
    exocyclic_double: bool = false,
};

/// The ring system on its own as canonical SMILES: the atoms of the system
/// (and with `exocyclic_double` the terminal atoms double-bonded to them),
/// stereo removed, hydrogens in place of what was cut. The caller frees it.
pub fn systemSmiles(allocator: Allocator, mol: *Mol, system: RingSystem, options: SmilesOptions) (Error || valence.ValenceError)![]u8 {
    const n = mol.numAtoms();
    const keep = try allocator.alloc(bool, n);
    defer allocator.free(keep);
    @memset(keep, false);
    for (system.atoms) |a| keep[a] = true;
    if (options.exocyclic_double) {
        for (system.atoms) |a| {
            for (mol.bondsOf(a)) |bi| {
                const b = mol.bonds.items[bi];
                const o = b.other(a);
                if (!keep[o] and b.order == .double and mol.degree(o) == 1) keep[o] = true;
            }
        }
    }
    var work = try mol.clone(allocator);
    defer work.deinit();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    for (remove, keep) |*r, k| r.* = !k;
    for (0..n) |i| {
        if (!keep[i]) continue;
        var lost = false;
        for (mol.bondsOf(@intCast(i))) |bi| {
            if (!keep[mol.neighbor(@intCast(i), bi)]) lost = true;
        }
        if (!lost) continue;
        const a = &work.atoms.items[i];
        if (a.is_aromatic and a.atomic_num != 6) {
            a.explicit_hs = 1;
        } else if (a.is_aromatic and a.atomic_num == 6 and a.formal_charge == 1) {
            a.explicit_hs = 1;
        } else if (a.no_implicit or a.chiral_tag != .none) {
            a.no_implicit = false;
            a.explicit_hs = 0;
            a.chiral_tag = .none;
            a.nontet = .none;
        }
    }
    var piece = try scaffold.withoutAtoms(allocator, &work, remove);
    defer piece.deinit();
    try valence.update(&piece, false, null);
    try standardize.removeStereo(&piece);
    return smiles_writer.write(allocator, &piece, .{});
}

// ---------------------------------------------------------------------------
// Puckering

pub const max_ring_size = 32;
const max_modes = (max_ring_size - 1) / 2;

/// Below this total amplitude (angstrom) a ring is called planar.
pub const planar_threshold = 0.1;

pub const Mode = struct {
    m: u8,
    /// Amplitude in angstrom (signed for the last mode of an even ring).
    q: f64,
    /// Phase in degrees, 0 to 360; 0 for the last mode of an even ring.
    phi: f64,
};

pub const Conformation = enum {
    /// Not a 5- or 6-ring.
    unclassified,
    planar,
    chair,
    boat,
    twist_boat,
    half_chair,
    envelope,
    twist,

    pub fn name(self: Conformation) []const u8 {
        return switch (self) {
            .unclassified => "-",
            .planar => "planar",
            .chair => "chair",
            .boat => "boat",
            .twist_boat => "twist-boat",
            .half_chair => "half-chair",
            .envelope => "envelope",
            .twist => "twist",
        };
    }
};

pub const Label = struct {
    kind: Conformation = .unclassified,
    notation_buf: [8]u8 = undefined,
    notation_len: u8 = 0,

    pub fn notation(self: *const Label) []const u8 {
        return self.notation_buf[0..self.notation_len];
    }

    fn set(self: *Label, kind: Conformation, comptime fmt: []const u8, args: anytype) void {
        self.kind = kind;
        const s = std.fmt.bufPrint(&self.notation_buf, fmt, args) catch "";
        self.notation_len = @intCast(s.len);
    }
};

pub const Pucker = struct {
    ring_size: u8,
    /// Total puckering amplitude Q, the root of the summed squared
    /// displacements from the mean plane.
    q_total: f64,
    /// RMS deviation of the ring atoms from their best-fit plane.
    plane_rms: f64,
    n_modes: u8,
    modes: [max_modes]Mode,
    /// Signed amplitude of the mode N/2 of an even ring.
    q_half: ?f64,
    /// 6-rings: theta in degrees (0 to 180) and phi = phi_2 (0 to 360).
    theta: ?f64,
    phi: ?f64,
    label: Label,

    pub fn mode(self: *const Pucker, m: u8) ?Mode {
        for (self.modes[0..self.n_modes]) |x| if (x.m == m) return x;
        return null;
    }
};

pub const PuckerError = error{ NoCoordinates, RingSize, DegenerateRing };

fn sub(a: Coord, b: Coord) Coord {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn cross(a: Coord, b: Coord) Coord {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn dot(a: Coord, b: Coord) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn degrees(x: f64) f64 {
    return x * 180.0 / std.math.pi;
}

fn wrap360(x: f64) f64 {
    var y = @mod(x, 360.0);
    if (y < 0) y += 360.0;
    return y;
}

/// Smallest eigenvalue of a symmetric 3 x 3 matrix (closed form).
fn smallestEigenvalue(m: [3][3]f64) f64 {
    const p1 = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
    if (p1 == 0) return @min(m[0][0], @min(m[1][1], m[2][2]));
    const q = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    const p2 = (m[0][0] - q) * (m[0][0] - q) + (m[1][1] - q) * (m[1][1] - q) + (m[2][2] - q) * (m[2][2] - q) + 2.0 * p1;
    const p = @sqrt(p2 / 6.0);
    var b: [3][3]f64 = undefined;
    for (0..3) |i| for (0..3) |j| {
        b[i][j] = (m[i][j] - (if (i == j) q else 0.0)) / p;
    };
    const det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) -
        b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) +
        b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    const r = std.math.clamp(det / 2.0, -1.0, 1.0);
    const phi = std.math.acos(r) / 3.0;
    // Eigenvalues are q + 2p cos(phi + 2 pi k / 3); the smallest is k = 1.
    return q + 2.0 * p * libm.cos(phi + 2.0 * std.math.pi / 3.0);
}

/// RMS deviation of the points from their best-fit plane.
pub fn planeRms(points: []const Coord) f64 {
    const n: f64 = @floatFromInt(points.len);
    var c: Coord = .{ 0, 0, 0 };
    for (points) |p| for (0..3) |k| {
        c[k] += p[k] / n;
    };
    var s: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (points) |p| {
        const d = sub(p, c);
        for (0..3) |i| for (0..3) |j| {
            s[i][j] += d[i] * d[j];
        };
    }
    return @sqrt(@max(smallestEigenvalue(s), 0.0) / n);
}

/// Cremer-Pople parameters of the ring whose atoms, in order, are `ring`.
pub fn pucker(coords: []const Coord, ring: []const AtomIdx) PuckerError!Pucker {
    const n = ring.len;
    if (n < 3 or n > max_ring_size) return error.RingSize;
    var pts: [max_ring_size]Coord = undefined;
    for (ring, 0..) |a, i| {
        if (a >= coords.len) return error.NoCoordinates;
        pts[i] = coords[a];
    }
    const nf: f64 = @floatFromInt(n);
    var centroid: Coord = .{ 0, 0, 0 };
    for (pts[0..n]) |p| for (0..3) |k| {
        centroid[k] += p[k] / nf;
    };
    var r1: Coord = .{ 0, 0, 0 };
    var r2: Coord = .{ 0, 0, 0 };
    for (pts[0..n], 0..) |p, j| {
        const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(j)) / nf;
        const d = sub(p, centroid);
        for (0..3) |k| {
            r1[k] += d[k] * libm.sin(ang);
            r2[k] += d[k] * libm.cos(ang);
        }
    }
    var normal = cross(r1, r2);
    const len = @sqrt(dot(normal, normal));
    if (len < 1e-12) return error.DegenerateRing;
    for (&normal) |*x| x.* /= len;
    var z: [max_ring_size]f64 = undefined;
    var q2sum: f64 = 0;
    for (pts[0..n], 0..) |p, j| {
        z[j] = dot(sub(p, centroid), normal);
        q2sum += z[j] * z[j];
    }

    var out: Pucker = .{
        .ring_size = @intCast(n),
        .q_total = @sqrt(q2sum),
        .plane_rms = planeRms(pts[0..n]),
        .n_modes = 0,
        .modes = undefined,
        .q_half = null,
        .theta = null,
        .phi = null,
        .label = .{},
    };
    const scale = @sqrt(2.0 / nf);
    var m: usize = 2;
    while (m <= (n - 1) / 2) : (m += 1) {
        var a: f64 = 0;
        var b: f64 = 0;
        for (0..n) |j| {
            const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(m * j)) / nf;
            a += z[j] * libm.cos(ang);
            b += z[j] * libm.sin(ang);
        }
        a *= scale;
        b *= -scale;
        out.modes[out.n_modes] = .{ .m = @intCast(m), .q = @sqrt(a * a + b * b), .phi = wrap360(degrees(std.math.atan2(b, a))) };
        out.n_modes += 1;
    }
    if (n % 2 == 0) {
        var s: f64 = 0;
        for (0..n) |j| s += if (j % 2 == 0) z[j] else -z[j];
        out.q_half = s / @sqrt(nf);
    }
    if (n == 6) {
        const q2 = out.modes[0].q;
        const q3 = out.q_half.?;
        out.theta = if (out.q_total > 0) degrees(std.math.acos(std.math.clamp(q3 / out.q_total, -1.0, 1.0))) else 0.0;
        _ = q2;
        out.phi = out.modes[0].phi;
    }
    out.label = classify(&out);
    return out;
}

const Ideal6 = struct {
    kind: Conformation,
    theta: f64,
    phi: f64,
};

fn ideal6Points() [38]Ideal6 {
    var pts: [38]Ideal6 = undefined;
    var i: usize = 0;
    pts[i] = .{ .kind = .chair, .theta = 0, .phi = 0 };
    i += 1;
    pts[i] = .{ .kind = .chair, .theta = 180, .phi = 0 };
    i += 1;
    for (0..6) |k| {
        const kf: f64 = @floatFromInt(k);
        pts[i] = .{ .kind = .boat, .theta = 90, .phi = 60 * kf };
        i += 1;
        pts[i] = .{ .kind = .twist_boat, .theta = 90, .phi = 30 + 60 * kf };
        i += 1;
        pts[i] = .{ .kind = .half_chair, .theta = 50.8, .phi = 30 + 60 * kf };
        i += 1;
        pts[i] = .{ .kind = .half_chair, .theta = 129.2, .phi = 30 + 60 * kf };
        i += 1;
        pts[i] = .{ .kind = .envelope, .theta = 54.7, .phi = 60 * kf };
        i += 1;
        pts[i] = .{ .kind = .envelope, .theta = 125.3, .phi = 60 * kf };
        i += 1;
    }
    return pts;
}

/// Displacements of the six atoms of an ideal 6-ring with Q = 1.
fn ideal6Z(theta: f64, phi: f64) [6]f64 {
    const rad = std.math.pi / 180.0;
    const q2 = libm.sin(theta * rad);
    const q3 = libm.cos(theta * rad);
    var z: [6]f64 = undefined;
    for (0..6) |j| {
        const jf: f64 = @floatFromInt(j);
        const sign: f64 = if (j % 2 == 0) 1.0 else -1.0;
        z[j] = @sqrt(2.0 / 6.0) * q2 * libm.cos((phi + 120.0 * jf) * rad) + @sqrt(1.0 / 6.0) * q3 * sign;
    }
    return z;
}

/// First index of the extreme value (largest, or with `abs` largest in
/// absolute value), taking the lowest among ties.
fn argExtreme(z: []const f64, comptime mode: enum { max, min, abs }) usize {
    var best: usize = 0;
    var best_v: f64 = switch (mode) {
        .max => z[0],
        .min => -z[0],
        .abs => @abs(z[0]),
    };
    for (z[1..], 1..) |x, i| {
        const v: f64 = switch (mode) {
            .max => x,
            .min => -x,
            .abs => @abs(x),
        };
        if (v > best_v + 1e-6) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

fn angularDistance(t1: f64, p1: f64, t2: f64, p2: f64) f64 {
    const rad = std.math.pi / 180.0;
    const c = libm.cos(t1 * rad) * libm.cos(t2 * rad) + libm.sin(t1 * rad) * libm.sin(t2 * rad) * libm.cos((p1 - p2) * rad);
    return std.math.acos(std.math.clamp(c, -1.0, 1.0));
}

/// Conformation label of a ring from its Cremer-Pople parameters.
pub fn classify(p: *const Pucker) Label {
    var label: Label = .{};
    if (p.ring_size != 5 and p.ring_size != 6) return label;
    if (p.q_total < planar_threshold) {
        label.kind = .planar;
        return label;
    }
    if (p.ring_size == 5) {
        const phi = p.modes[0].phi;
        const k: usize = @intFromFloat(@round(phi / 18.0));
        const ideal_phi: f64 = @as(f64, @floatFromInt(k)) * 18.0;
        var z: [5]f64 = undefined;
        for (0..5) |j| z[j] = libm.cos((ideal_phi + 144.0 * @as(f64, @floatFromInt(j))) * std.math.pi / 180.0);
        if (k % 2 == 0) {
            const m = argExtreme(&z, .abs);
            if (z[m] > 0) label.set(.envelope, "{d}E", .{m + 1}) else label.set(.envelope, "E{d}", .{m + 1});
        } else {
            const a = argExtreme(&z, .max);
            const b = argExtreme(&z, .min);
            label.set(.twist, "{d}T{d}", .{ a + 1, b + 1 });
        }
        return label;
    }
    const theta = p.theta.?;
    const phi = p.phi.?;
    const pts = ideal6Points();
    var best: usize = 0;
    var best_d: f64 = std.math.inf(f64);
    for (pts, 0..) |c, i| {
        const d = angularDistance(theta, phi, c.theta, c.phi);
        if (d < best_d - 1e-12) {
            best_d = d;
            best = i;
        }
    }
    const c = pts[best];
    const z = ideal6Z(c.theta, c.phi);
    switch (c.kind) {
        .chair => {
            const a: usize = if (z[0] > 0) 0 else 1;
            label.set(.chair, "{d}C{d}", .{ a + 1, a + 4 });
        },
        .boat => {
            const m = argExtreme(&z, .abs);
            const lo = m % 3 + 1;
            if (z[m] > 0) label.set(.boat, "{d},{d}B", .{ lo, lo + 3 }) else label.set(.boat, "B{d},{d}", .{ lo, lo + 3 });
        },
        .twist_boat => {
            const a = argExtreme(&z, .max);
            const b = argExtreme(&z, .min);
            label.set(.twist_boat, "{d}S{d}", .{ a + 1, b + 1 });
        },
        .half_chair => {
            const a = argExtreme(&z, .max);
            const b = argExtreme(&z, .min);
            label.set(.half_chair, "{d}H{d}", .{ a + 1, b + 1 });
        },
        else => {
            const m = argExtreme(&z, .abs);
            if (z[m] > 0) label.set(.envelope, "{d}E", .{m + 1}) else label.set(.envelope, "E{d}", .{m + 1});
        },
    }
    return label;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectSystems(smiles: []const u8, expected: []const struct { Kind, u32, u32, u32, u32 }) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const systems = try ringSystems(testing.allocator, &m);
    defer freeRingSystems(testing.allocator, systems);
    try testing.expectEqual(expected.len, systems.len);
    for (expected, systems) |e, s| {
        try testing.expectEqual(e[0], s.kind);
        try testing.expectEqual(e[1], @as(u32, @intCast(s.rings.len)));
        try testing.expectEqual(e[2], s.n_fusion_atoms);
        try testing.expectEqual(e[3], s.n_fusion_bonds);
        try testing.expectEqual(e[4], s.largest_ring);
    }
}

test "ring systems are classified" {
    // kind, rings, fusion atoms, fusion bonds, largest ring
    try expectSystems("c1ccccc1", &.{.{ .monocyclic, 1, 0, 0, 6 }});
    try expectSystems("c1ccc2ccccc2c1", &.{.{ .fused, 2, 2, 1, 6 }});
    try expectSystems("C1CCC2(CC1)CCCC2", &.{.{ .spiro, 2, 1, 0, 6 }});
    try expectSystems("C1CC2CCC1C2", &.{.{ .bridged, 2, 3, 2, 5 }});
    try expectSystems("C1C2CC3CC1CC(C2)C3", &.{.{ .bridged, 3, 7, 6, 6 }});
    try expectSystems("c1ccccc1-c1ccccc1", &.{ .{ .monocyclic, 1, 0, 0, 6 }, .{ .monocyclic, 1, 0, 0, 6 } });
    try expectSystems("c1ccc2c(c1)C1(CCC1)CC2", &.{.{ .fused_spiro, 3, 3, 1, 6 }});
}

test "ring system flags" {
    var m = try root.parseSmiles(testing.allocator, "c1ccc2[nH]ccc2c1.C1CCNCC1.c1ccc2CCCc2c1", .{});
    defer m.deinit();
    const s = try ringSystems(testing.allocator, &m);
    defer freeRingSystems(testing.allocator, s);
    try testing.expectEqual(@as(usize, 3), s.len);
    try testing.expect(s[0].aromatic and s[0].heteroaromatic and s[0].any_aromatic);
    try testing.expectEqual(@as(u32, 1), s[0].n_hetero_atoms);
    try testing.expect(!s[1].aromatic and !s[1].any_aromatic and !s[1].heteroaromatic);
    try testing.expect(!s[2].aromatic and s[2].any_aromatic and !s[2].heteroaromatic);
}

test "ring system smiles" {
    var m = try root.parseSmiles(testing.allocator, "CC(=O)N1CCC(c2ccc3[nH]c(=O)ccc3c2)CC1", .{});
    defer m.deinit();
    const s = try ringSystems(testing.allocator, &m);
    defer freeRingSystems(testing.allocator, s);
    try testing.expectEqual(@as(usize, 2), s.len);
    const a = try systemSmiles(testing.allocator, &m, s[0], .{});
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("C1CCNCC1", a);
    const b = try systemSmiles(testing.allocator, &m, s[1], .{ .exocyclic_double = true });
    defer testing.allocator.free(b);
    var want = try root.parseSmiles(testing.allocator, "O=c1ccc2cc[cH]cc2[nH]1", .{});
    defer want.deinit();
    const want_text = try root.writeSmiles(testing.allocator, &want, .{});
    defer testing.allocator.free(want_text);
    try testing.expectEqualStrings(want_text, b);
}

/// Atoms of a ring built from Cremer-Pople coordinates: on a circle run
/// clockwise (so the normal of `pucker` points up), with
/// z from the inverse formula.
fn buildRing(comptime n: usize, modes: []const Mode, q_half: f64) [n]Coord {
    var pts: [n]Coord = undefined;
    for (0..n) |j| {
        const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(j)) / n;
        var z: f64 = 0;
        for (modes) |md| {
            z += @sqrt(2.0 / @as(f64, n)) * md.q * libm.cos(md.phi * std.math.pi / 180.0 + @as(f64, @floatFromInt(md.m)) * ang);
        }
        if (n % 2 == 0) z += @sqrt(1.0 / @as(f64, n)) * q_half * (if (j % 2 == 0) @as(f64, 1.0) else -1.0);
        pts[j] = .{ 1.45 * libm.cos(ang), -1.45 * libm.sin(ang), z };
    }
    return pts;
}

fn expectLabel(comptime n: usize, modes: []const Mode, q_half: f64, kind: Conformation, notation: []const u8) !void {
    const pts = buildRing(n, modes, q_half);
    var ring: [n]AtomIdx = undefined;
    for (&ring, 0..) |*r, i| r.* = @intCast(i);
    const p = try pucker(&pts, &ring);
    errdefer std.debug.print("label {s} {s}\n", .{ p.label.kind.name(), p.label.notation() });
    try testing.expectEqual(kind, p.label.kind);
    try testing.expectEqualStrings(notation, p.label.notation());
}

test "puckering of ideal six-rings" {
    const tol = 1e-9;
    // Chair: theta 0 and 180.
    const pts = buildRing(6, &.{.{ .m = 2, .q = 0.0, .phi = 0 }}, 0.6);
    var ring: [6]AtomIdx = .{ 0, 1, 2, 3, 4, 5 };
    const p = try pucker(&pts, &ring);
    try testing.expectApproxEqAbs(@as(f64, 0.6), p.q_total, tol);
    try testing.expectApproxEqAbs(@as(f64, 0.0), p.theta.?, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.6), p.q_half.?, tol);
    try expectLabel(6, &.{.{ .m = 2, .q = 0.0, .phi = 0 }}, 0.6, .chair, "1C4");
    try expectLabel(6, &.{.{ .m = 2, .q = 0.0, .phi = 0 }}, -0.6, .chair, "2C5");
    // Boat, twist-boat: theta 90.
    try expectLabel(6, &.{.{ .m = 2, .q = 0.6, .phi = 0 }}, 0.0, .boat, "1,4B");
    try expectLabel(6, &.{.{ .m = 2, .q = 0.6, .phi = 60 }}, 0.0, .boat, "B2,5");
    try expectLabel(6, &.{.{ .m = 2, .q = 0.6, .phi = 30 }}, 0.0, .twist_boat, "1S2");
    // Envelope and half-chair: theta 54.7 and 50.8 (Q 0.6).
    const th_e = 54.7 * std.math.pi / 180.0;
    try expectLabel(6, &.{.{ .m = 2, .q = 0.6 * libm.sin(th_e), .phi = 0 }}, 0.6 * libm.cos(th_e), .envelope, "1E");
    const th_h = 50.8 * std.math.pi / 180.0;
    try expectLabel(6, &.{.{ .m = 2, .q = 0.6 * libm.sin(th_h), .phi = 30 }}, 0.6 * libm.cos(th_h), .half_chair, "1H2");
    // Flat.
    try expectLabel(6, &.{.{ .m = 2, .q = 0.0, .phi = 0 }}, 0.0, .planar, "");
}

test "puckering of five-rings" {
    try expectLabel(5, &.{.{ .m = 2, .q = 0.4, .phi = 0 }}, 0, .envelope, "1E");
    try expectLabel(5, &.{.{ .m = 2, .q = 0.4, .phi = 180 }}, 0, .envelope, "E1");
    try expectLabel(5, &.{.{ .m = 2, .q = 0.4, .phi = 18 }}, 0, .twist, "1T2");
    // Parameters are recovered.
    const pts = buildRing(5, &.{.{ .m = 2, .q = 0.4, .phi = 123.0 }}, 0);
    const p = try pucker(&pts, &.{ 0, 1, 2, 3, 4 });
    try testing.expectApproxEqAbs(@as(f64, 0.4), p.modes[0].q, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 123.0), p.modes[0].phi, 1e-7);
}

test "puckering of a seven-ring has two modes" {
    const pts = buildRing(7, &.{ .{ .m = 2, .q = 0.3, .phi = 40 }, .{ .m = 3, .q = 0.2, .phi = 200 } }, 0);
    const p = try pucker(&pts, &.{ 0, 1, 2, 3, 4, 5, 6 });
    try testing.expectEqual(@as(u8, 2), p.n_modes);
    try testing.expectApproxEqAbs(@as(f64, 0.3), p.mode(2).?.q, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 200.0), p.mode(3).?.phi, 1e-7);
    try testing.expectApproxEqAbs(@as(f64, @sqrt(0.3 * 0.3 + 0.2 * 0.2)), p.q_total, 1e-9);
    try testing.expectEqual(Conformation.unclassified, p.label.kind);
}

test "plane rms" {
    const pts = [_]Coord{ .{ 0, 0, 0.1 }, .{ 1, 0, -0.1 }, .{ 1, 1, 0.1 }, .{ 0, 1, -0.1 } };
    try testing.expectApproxEqAbs(@as(f64, 0.1), planeRms(&pts), 1e-9);
    const flat = [_]Coord{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 1, 1, 0 }, .{ 0, 1, 0 } };
    try testing.expectApproxEqAbs(@as(f64, 0.0), planeRms(&flat), 1e-9);
}
