//! Universal Force Field (Rappe et al., J. Am. Chem. Soc. 1992, 114,
//! 10024-10035) as RDKit implements it: the atom typing of
//! `Code/GraphMol/ForceFieldHelpers/UFF/AtomTyper.cpp`, the terms that
//! `Builder.cpp` sets up, and the energy expressions and gradients of
//! `Code/ForceField/UFF`. On the same molecule and coordinates the energy
//! agrees with `UFFGetMoleculeForceField(mol).CalcEnergy()`.
//!
//! The molecule has to be sanitized, with its hydrogens as atoms
//! (`hydrogens.addHs`, or a Molfile read with `remove_hs = false`) and one
//! 3D position per atom. Like RDKit's, the field has no electrostatic term,
//! and atoms without a UFF type take part in no term but the inversions.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("../mol.zig");
const element = @import("../element.zig");
const stereo = @import("../stereo.zig");
const topological = @import("../topological.zig");
const params_mod = @import("uff_params.zig");
const bfgs = @import("bfgs.zig");
const constraints_mod = @import("constraints.zig");
/// Platform-independent sin, cos, exp and log: see `detmath.zig`.
const dm = @import("detmath.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
pub const Params = params_mod.Params;

/// Scaling factor of the bond-order correction to a bond length.
const lambda = 0.1332;
/// Prefactor of the bond force constant.
const big_g = 332.06;
const deg2rad = std.math.pi / 180.0;

pub const Error = Allocator.Error || error{
    /// The molecule has no 3D coordinates.
    NoCoordinates,
    /// A zero-order bond: UFF has no rest length for it.
    UnsupportedBond,
};

/// RDKit's hybridization, by the SMARTS `^n` numbers of
/// `topological.hybridization`.
const Hyb = struct {
    const s: i8 = 0;
    const sp: i8 = 1;
    const sp2: i8 = 2;
    const sp3: i8 = 3;
    const sp3d: i8 = 4;
    const sp3d2: i8 = 5;
};

const label_map = blk: {
    @setEvalBranchQuota(100_000);
    var entries: [params_mod.table.len]struct { []const u8, u16 } = undefined;
    for (params_mod.table, 0..) |p, i| entries[i] = .{ p.label, i };
    break :blk std.StaticStringMap(u16).initComptime(entries);
};

/// Parameters of a UFF atom type (`C_3`, `N_R`, `S_3+6`), or null.
pub fn paramsOf(label: []const u8) ?*const Params {
    const idx = label_map.get(label) orelse return null;
    return &params_mod.table[idx];
}

pub const Label = struct {
    buf: [8]u8 = undefined,
    len: u8 = 0,

    pub fn slice(self: *const Label) []const u8 {
        return self.buf[0..self.len];
    }

    fn append(self: *Label, text: []const u8) void {
        @memcpy(self.buf[self.len..][0..text.len], text);
        self.len += @intCast(text.len);
    }
};

fn totalValence(a: mol_mod.Atom) i32 {
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    return @as(i32, a.explicit_valence) + implicit;
}

/// `addAtomChargeFlags`, with RDKit's default of tolerating a charge state
/// the parameter set has no entry for.
fn addChargeFlags(label: *Label, a: mol_mod.Atom, hyb: i8) void {
    const tv = totalValence(a);
    switch (a.atomic_num) {
        29, 47 => label.append("+1"),
        4, 20, 25, 26, 28, 46, 78 => label.append("+2"),
        21, 24, 27, 79, 89, 96...103 => label.append("+3"),
        2, 18, 22, 36, 54, 90...95 => label.append("+4"),
        23, 41, 43, 73 => label.append("+5"),
        42 => label.append("+6"),
        12, 30, 34, 48, 52, 80, 84 => label.append("+2"),
        31, 33, 49, 51, 81, 82, 83 => label.append("+3"),
        15 => label.append(if (tv == 3) "+3" else "+5"),
        16 => if (hyb != Hyb.sp2) label.append(switch (tv) {
            2 => "+2",
            4 => "+4",
            else => "+6",
        }),
        75 => {
            if (std.mem.eql(u8, label.slice(), "Re6")) label.append("+5") else if (std.mem.eql(u8, label.slice(), "Re3")) label.append("+7");
        },
        57...71 => label.append("+3"),
        else => {},
    }
}

/// The UFF atom type RDKit gives an atom (`Tools::getAtomLabel`).
/// `conjugated` is the result of `stereo.findConjugatedBonds`.
pub fn atomLabel(mol: *const Mol, conjugated: []const bool, idx: AtomIdx) Label {
    const a = mol.atoms.items[idx];
    var label: Label = .{};
    const sym = element.symbol(a.atomic_num);
    label.append(sym);
    if (sym.len == 1) label.append("_");
    const hyb = topological.hybridization(mol, conjugated, idx);
    if (a.atomic_num != 0) {
        const n_outer = element.outerElectrons(a.atomic_num);
        // No hybridization on alkali metals and halogens.
        if (element.defaultValence(a.atomic_num) == -1 or (n_outer != 1 and n_outer != 7)) {
            switch (a.atomic_num) {
                12, 13, 14, 15, 50, 51, 52, 81, 82, 83, 84 => label.append("3"),
                80 => label.append("1"),
                else => switch (hyb) {
                    Hyb.sp => label.append("1"),
                    Hyb.sp2 => {
                        const resonant = (a.is_aromatic or stereo.hasConjugatedBond(mol, conjugated, idx)) and
                            (a.atomic_num == 6 or a.atomic_num == 7 or a.atomic_num == 8 or a.atomic_num == 16);
                        label.append(if (resonant) "R" else "2");
                    },
                    Hyb.sp3 => label.append("3"),
                    Hyb.sp3d => label.append("5"),
                    Hyb.sp3d2 => label.append("6"),
                    else => {},
                },
            }
        }
    }
    addChargeFlags(&label, a, hyb);
    return label;
}

fn bondOrderValue(order: mol_mod.BondOrder) f64 {
    return switch (order) {
        .zero => 0.0,
        .single, .dative => 1.0,
        .double => 2.0,
        .triple => 3.0,
        .quadruple => 4.0,
        .aromatic => 1.5,
    };
}

/// Natural bond length of two atom types at a bond order.
pub fn bondRestLength(bond_order: f64, p1: *const Params, p2: *const Params) f64 {
    const ri = p1.r1;
    const rj = p2.r1;
    const r_bo = -lambda * (ri + rj) * dm.log(bond_order);
    const xi = p1.gmp_xi;
    const xj = p2.gmp_xi;
    const d = @sqrt(xi) - @sqrt(xj);
    const r_en = ri * rj * d * d / (xi * ri + xj * rj);
    return ri + rj + r_bo - r_en;
}

fn bondForceConstant(rest: f64, p1: *const Params, p2: *const Params) f64 {
    return 2.0 * big_g * p1.z1 * p2.z1 / (rest * rest * rest);
}

fn angleForceConstant(theta0: f64, bo12: f64, bo23: f64, p1: *const Params, p2: *const Params, p3: *const Params) f64 {
    const cos0 = dm.cos(theta0);
    const r12 = bondRestLength(bo12, p1, p2);
    const r23 = bondRestLength(bo23, p2, p3);
    const r13 = @sqrt(r12 * r12 + r23 * r23 - 2.0 * r12 * r23 * cos0);
    const beta = 2.0 * big_g / (r12 * r23);
    const r13_5 = r13 * r13 * r13 * r13 * r13;
    const pre = beta * p1.z1 * p3.z1 / r13_5;
    const r_term = r12 * r23;
    const inner = 3.0 * r_term * (1.0 - cos0 * cos0) - r13 * r13 * cos0;
    return pre * r_term * inner;
}

fn isGroup6(z: u8) bool {
    return z == 8 or z == 16 or z == 34 or z == 52 or z == 84;
}

fn equation17(bond_order: f64, p2: *const Params, p3: *const Params) f64 {
    return 5.0 * @sqrt(p2.u1 * p3.u1) * (1.0 + 4.18 * dm.log(bond_order));
}

const BondTerm = struct { i: u32, j: u32, r0: f64, k: f64 };

const AngleTerm = struct {
    i: u32,
    j: u32,
    k: u32,
    /// 0 for the general cosine expansion, else the periodicity (1 linear,
    /// 2 and 4 the axes of a trigonal bipyramid or an octahedron, 3 trigonal).
    order: u8,
    theta0: f64,
    force: f64,
    c0: f64 = 0,
    c1: f64 = 0,
    c2: f64 = 0,
};

const TorsionTerm = struct {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    order: u8,
    cos_term: f64,
    force: f64,
};

pub const InversionTerm = struct {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    force: f64,
    c0: f64,
    c1: f64,
    c2: f64,
};

const VdwTerm = struct { i: u32, j: u32, x: f64, depth: f64, thresh: f64 };

pub const Options = struct {
    /// Pairs further apart than this many times their van der Waals minimum
    /// distance when the field is built get no van der Waals term.
    vdw_threshold: f64 = 10.0,
    /// No van der Waals terms between atoms of different fragments.
    ignore_interfragment: bool = true,
};

/// Energy by kind of term, in kcal/mol.
pub const Terms = struct {
    bond: f64 = 0,
    angle: f64 = 0,
    torsion: f64 = 0,
    inversion: f64 = 0,
    vdw: f64 = 0,
    /// The constraints added to the field.
    constraint: f64 = 0,

    pub fn total(self: Terms) f64 {
        return self.bond + self.angle + self.torsion + self.inversion + self.vdw + self.constraint;
    }
};

const V3 = [3]f64;

inline fn at(pos: []const f64, i: u32) V3 {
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
    return norm(sub(at(pos, i), at(pos, j)));
}
inline fn isZero(x: f64) bool {
    return x < 1.0e-10 and x > -1.0e-10;
}

/// The terms of a molecule, ready to evaluate at any set of positions.
pub const ForceField = struct {
    allocator: Allocator,
    n_atoms: u32,
    /// Atom types; null where UFF has none for the atom.
    params: []?*const Params,
    bonds: []BondTerm,
    angles: []AngleTerm,
    torsions: []TorsionTerm,
    inversions: []InversionTerm,
    vdw: []VdwTerm,
    /// Extra terms: distance, angle, torsion and position constraints and
    /// fixed atoms (`constraints.Set`). Empty unless a caller adds some.
    constraints: constraints_mod.Set = .{},

    /// Builds the field for `mol` at its coordinates (which choose the van
    /// der Waals pairs and the axes of trigonal bipyramids).
    pub fn init(allocator: Allocator, mol: *Mol, options: Options) Error!ForceField {
        const coords = mol.coords orelse return error.NoCoordinates;
        if (!mol.coords_3d) return error.NoCoordinates;
        return initAt(allocator, mol, coords, options);
    }

    /// `init` with positions given separately.
    pub fn initAt(allocator: Allocator, mol: *Mol, coords: []const Coord, options: Options) Error!ForceField {
        std.debug.assert(coords.len == mol.numAtoms());
        const n = mol.numAtoms();
        for (mol.bonds.items) |b| {
            if (b.order == .zero) return error.UnsupportedBond;
        }
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const conjugated = try arena.alloc(bool, mol.numBonds());
        stereo.findConjugatedBonds(mol, conjugated);
        const hyb = try arena.alloc(i8, n);
        const params = try allocator.alloc(?*const Params, n);
        errdefer allocator.free(params);
        for (0..n) |i| {
            const idx: AtomIdx = @intCast(i);
            hyb[i] = topological.hybridization(mol, conjugated, idx);
            const label = atomLabel(mol, conjugated, idx);
            params[i] = paramsOf(label.slice());
        }

        // Membership in three- and four-membered rings.
        const in3 = try arena.alloc(bool, n);
        const in4 = try arena.alloc(bool, n);
        @memset(in3, false);
        @memset(in4, false);
        const info = try mol.ringInfo();
        for (info.atom_rings) |ring| {
            if (ring.len == 3) for (ring) |a| {
                in3[a] = true;
            };
            if (ring.len == 4) for (ring) |a| {
                in4[a] = true;
            };
        }

        var bonds: std.ArrayList(BondTerm) = .empty;
        defer bonds.deinit(allocator);
        var angles: std.ArrayList(AngleTerm) = .empty;
        defer angles.deinit(allocator);
        var torsions: std.ArrayList(TorsionTerm) = .empty;
        defer torsions.deinit(allocator);
        var inversions: std.ArrayList(InversionTerm) = .empty;
        defer inversions.deinit(allocator);
        var vdw: std.ArrayList(VdwTerm) = .empty;
        defer vdw.deinit(allocator);

        // Bond stretches.
        for (mol.bonds.items) |b| {
            const p1 = params[b.begin] orelse continue;
            const p2 = params[b.end] orelse continue;
            const r0 = bondRestLength(bondOrderValue(b.order), p1, p2);
            try bonds.append(allocator, .{ .i = b.begin, .j = b.end, .r0 = r0, .k = bondForceConstant(r0, p1, p2) });
        }

        // Angle bends.
        for (0..n) |ji| {
            const j: AtomIdx = @intCast(ji);
            const pj = params[j] orelse continue;
            const nbrs = mol.bondsOf(j);
            if (nbrs.len < 2) continue;
            if (hyb[j] == Hyb.sp3d and nbrs.len == 5) {
                try addBipyramid(allocator, &angles, mol, coords, params, j);
                continue;
            }
            for (nbrs, 0..) |b1, x| {
                const i = mol.neighbor(j, b1);
                const pi = params[i] orelse continue;
                for (nbrs[x + 1 ..]) |b2| {
                    const k = mol.neighbor(j, b2);
                    const pk = params[k] orelse continue;
                    var order: u8 = 0;
                    var theta0 = pj.theta0 * deg2rad;
                    switch (hyb[j]) {
                        Hyb.sp => order = 1,
                        Hyb.sp2 => {
                            order = 3;
                            // RDKit's fix for sp2 atoms in three- and
                            // four-membered rings: the ring angle and the
                            // angle to a substituent get their own minimum.
                            if (in3[j]) {
                                if (in3[i] != in3[k]) {
                                    theta0 = 150.0 * deg2rad;
                                    order = 0;
                                } else if (in3[i] and in3[k]) {
                                    theta0 = 60.0 * deg2rad;
                                    order = 0;
                                }
                            } else if (in4[j]) {
                                if (in4[i] != in4[k]) {
                                    theta0 = 135.0 * deg2rad;
                                    order = 0;
                                } else if (in4[i] and in4[k]) {
                                    theta0 = 90.0 * deg2rad;
                                    order = 0;
                                }
                            }
                        },
                        Hyb.sp3d2 => order = 4,
                        else => {},
                    }
                    try angles.append(allocator, makeAngle(
                        i,
                        j,
                        k,
                        bondOrderValue(mol.bonds.items[b1].order),
                        bondOrderValue(mol.bonds.items[b2].order),
                        pi,
                        pj,
                        pk,
                        order,
                        theta0,
                    ));
                }
            }
        }

        // Van der Waals terms between atoms more than two bonds apart.
        {
            const words = (n + 63) / 64;
            const close = try arena.alloc(u64, @as(usize, n) * words);
            @memset(close, 0);
            for (0..n) |ai| {
                const a: AtomIdx = @intCast(ai);
                const row = close[ai * words ..][0..words];
                row[ai / 64] |= @as(u64, 1) << @intCast(ai % 64);
                for (mol.bondsOf(a)) |b1| {
                    const x = mol.neighbor(a, b1);
                    row[x / 64] |= @as(u64, 1) << @intCast(x % 64);
                    for (mol.bondsOf(x)) |b2| {
                        const y = mol.neighbor(x, b2);
                        row[y / 64] |= @as(u64, 1) << @intCast(y % 64);
                    }
                }
            }
            const fragment = try arena.alloc(u32, n);
            try fragments(arena, mol, fragment);
            for (0..n) |i| {
                const pi = params[i] orelse continue;
                const row = close[i * words ..][0..words];
                for (i + 1..n) |j| {
                    const pj = params[j] orelse continue;
                    if (options.ignore_interfragment and fragment[i] != fragment[j]) continue;
                    if (row[j / 64] & (@as(u64, 1) << @intCast(j % 64)) != 0) continue;
                    const x = @sqrt(pi.x1 * pj.x1);
                    const d = norm(sub(coords[i], coords[j]));
                    if (d < options.vdw_threshold * x) {
                        try vdw.append(allocator, .{
                            .i = @intCast(i),
                            .j = @intCast(j),
                            .x = x,
                            .depth = @sqrt(pi.d1 * pj.d1),
                            .thresh = 10.0 * x,
                        });
                    }
                }
            }
        }

        // Torsions about bonds between non-terminal atoms without a triple
        // bond (RDKit's `[!$(*#*)&!D1]~[!$(*#*)&!D1]`).
        const has_triple = try arena.alloc(bool, n);
        @memset(has_triple, false);
        for (mol.bonds.items) |b| {
            if (b.order == .triple) {
                has_triple[b.begin] = true;
                has_triple[b.end] = true;
            }
        }
        for (mol.bonds.items, 0..) |b, bi| {
            const a1 = b.begin;
            const a2 = b.end;
            if (mol.degree(a1) < 2 or mol.degree(a2) < 2) continue;
            if (has_triple[a1] or has_triple[a2]) continue;
            const p1 = params[a1] orelse continue;
            const p2 = params[a2] orelse continue;
            const h1 = hyb[a1];
            const h2 = hyb[a2];
            if ((h1 != Hyb.sp2 and h1 != Hyb.sp3) or (h2 != Hyb.sp2 and h2 != Hyb.sp3)) continue;
            const first = torsions.items.len;
            for (mol.bondsOf(a1)) |b1| {
                if (b1 == bi) continue;
                const begin = mol.neighbor(a1, b1);
                for (mol.bondsOf(a2)) |b2| {
                    if (b2 == bi or b2 == b1) continue;
                    const end = mol.neighbor(a2, b2);
                    // A three-membered ring.
                    if (end == begin) continue;
                    const end_sp2 = hyb[begin] == Hyb.sp2 or hyb[end] == Hyb.sp2;
                    try torsions.append(allocator, makeTorsion(
                        begin,
                        a1,
                        a2,
                        end,
                        bondOrderValue(b.order),
                        mol.atoms.items[a1].atomic_num,
                        mol.atoms.items[a2].atomic_num,
                        h1,
                        h2,
                        p1,
                        p2,
                        end_sp2,
                    ));
                }
            }
            const count: f64 = @floatFromInt(torsions.items.len - first);
            for (torsions.items[first..]) |*t| t.force /= count;
        }

        // Inversions at three-coordinate centres.
        for (0..n) |ji| {
            const j: AtomIdx = @intCast(ji);
            const z = mol.atoms.items[j].atomic_num;
            const first_row = z == 6 or z == 7 or z == 8;
            if (!first_row and z != 15 and z != 33 and z != 51 and z != 83) continue;
            const nbrs = mol.bondsOf(j);
            if (nbrs.len != 3) continue;
            if (first_row and hyb[j] != Hyb.sp2) continue;
            var idx: [3]u32 = undefined;
            var bound_to_sp2_o = false;
            for (nbrs, 0..) |b, x| {
                idx[x] = mol.neighbor(j, b);
                if (z == 6 and mol.atoms.items[idx[x]].atomic_num == 8 and hyb[idx[x]] == Hyb.sp2) bound_to_sp2_o = true;
            }
            const c = inversionCoefficients(z, bound_to_sp2_o);
            const perms = [3][3]u8{ .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 2, 0 } };
            for (perms) |p| {
                try inversions.append(allocator, .{
                    .i = idx[p[0]],
                    .j = j,
                    .k = idx[p[1]],
                    .l = idx[p[2]],
                    .force = c.force,
                    .c0 = c.c0,
                    .c1 = c.c1,
                    .c2 = c.c2,
                });
            }
        }

        const bonds_owned = try bonds.toOwnedSlice(allocator);
        errdefer allocator.free(bonds_owned);
        const angles_owned = try angles.toOwnedSlice(allocator);
        errdefer allocator.free(angles_owned);
        const torsions_owned = try torsions.toOwnedSlice(allocator);
        errdefer allocator.free(torsions_owned);
        const inversions_owned = try inversions.toOwnedSlice(allocator);
        errdefer allocator.free(inversions_owned);
        const vdw_owned = try vdw.toOwnedSlice(allocator);
        return .{
            .allocator = allocator,
            .n_atoms = n,
            .params = params,
            .bonds = bonds_owned,
            .angles = angles_owned,
            .torsions = torsions_owned,
            .inversions = inversions_owned,
            .vdw = vdw_owned,
        };
    }

    pub fn deinit(self: *ForceField) void {
        self.allocator.free(self.params);
        self.allocator.free(self.bonds);
        self.allocator.free(self.angles);
        self.allocator.free(self.torsions);
        self.allocator.free(self.inversions);
        self.allocator.free(self.vdw);
        self.constraints.deinit(self.allocator);
        self.* = undefined;
    }

    /// Whether every atom has a UFF type.
    pub fn fullyTyped(self: *const ForceField) bool {
        for (self.params) |p| {
            if (p == null) return false;
        }
        return true;
    }

    /// Energy in kcal/mol at `pos` (x, y, z per atom).
    pub fn energy(self: *const ForceField, pos: []const f64) f64 {
        return self.terms(pos).total();
    }

    pub fn terms(self: *const ForceField, pos: []const f64) Terms {
        std.debug.assert(pos.len == 3 * @as(usize, self.n_atoms));
        var t: Terms = .{};
        for (self.bonds) |b| {
            const d = distance(pos, b.i, b.j) - b.r0;
            t.bond += 0.5 * b.k * d * d;
        }
        for (self.angles) |a| t.angle += angleEnergy(a, pos);
        for (self.torsions) |x| t.torsion += torsionEnergy(x, pos);
        for (self.inversions) |x| t.inversion += inversionEnergy(x, pos);
        for (self.vdw) |v| {
            const d = distance(pos, v.i, v.j);
            if (d > v.thresh or d <= 0.0) continue;
            const r = v.x / d;
            const r6 = r * r * r * r * r * r;
            t.vdw += v.depth * (r6 * r6 - 2.0 * r6);
        }
        t.constraint = self.constraints.energy(pos);
        return t;
    }

    /// Overwrites `grad` with the gradient of the energy at `pos`.
    pub fn gradient(self: *const ForceField, pos: []const f64, grad: []f64) void {
        std.debug.assert(pos.len == grad.len);
        @memset(grad, 0);
        for (self.bonds) |b| {
            const p1 = at(pos, b.i);
            const p2 = at(pos, b.j);
            const d = norm(sub(p1, p2));
            const pre = b.k * (d - b.r0);
            var g: V3 = undefined;
            if (d > 0.0) {
                g = scale(sub(p1, p2), pre / d);
            } else {
                g = .{ b.k * 0.01, b.k * 0.01, b.k * 0.01 };
            }
            addTo(grad, b.i, g);
            addTo(grad, b.j, scale(g, -1.0));
        }
        for (self.angles) |a| angleGradient(a, pos, grad);
        for (self.torsions) |x| torsionGradient(x, pos, grad);
        for (self.inversions) |x| inversionGradient(x, pos, grad);
        for (self.vdw) |v| {
            const p1 = at(pos, v.i);
            const p2 = at(pos, v.j);
            const d = norm(sub(p1, p2));
            if (d > v.thresh) continue;
            if (d <= 0) {
                addTo(grad, v.i, .{ 100.0, 100.0, 100.0 });
                addTo(grad, v.j, .{ -100.0, -100.0, -100.0 });
                continue;
            }
            const d_safe = @max(d, 1e-4);
            const r = v.x / d_safe;
            const r2 = r * r;
            const r6 = r2 * r2 * r2;
            const r7 = r6 * r;
            const r13 = r6 * r7;
            const pre = 12.0 * v.depth / v.x * (r7 - r13);
            const g = scale(sub(p1, p2), pre / d_safe);
            addTo(grad, v.i, g);
            addTo(grad, v.j, scale(g, -1.0));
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
        if (bfgs.bondCollapsed(self.bonds, pos)) {
            return .{ .status = .bad_direction, .iterations = 0, .value = self.energy(pos) };
        }
        var result = try bfgs.minimize(allocator, Context{ .field = self }, pos, options);
        // Stopped on a zero/tiny-step gradient with two bonded atoms at
        // one point: not a minimum, the guarded gradient of a degenerate
        // geometry.
        if (result.status == .converged and bfgs.bondCollapsed(self.bonds, pos))
            result.status = .bad_direction;
        return result;
    }
};

fn fragments(arena: Allocator, mol: *const Mol, out: []u32) Allocator.Error!void {
    const none = std.math.maxInt(u32);
    @memset(out, none);
    var stack: std.ArrayList(AtomIdx) = .empty;
    var next: u32 = 0;
    for (0..mol.numAtoms()) |start| {
        if (out[start] != none) continue;
        out[start] = next;
        try stack.append(arena, @intCast(start));
        while (stack.pop()) |a| {
            for (mol.bondsOf(a)) |bi| {
                const o = mol.neighbor(a, bi);
                if (out[o] != none) continue;
                out[o] = next;
                try stack.append(arena, o);
            }
        }
        next += 1;
    }
}

fn makeAngle(
    i: u32,
    j: u32,
    k: u32,
    bo12: f64,
    bo23: f64,
    pi: *const Params,
    pj: *const Params,
    pk: *const Params,
    order: u8,
    theta0: f64,
) AngleTerm {
    var term: AngleTerm = .{
        .i = i,
        .j = j,
        .k = k,
        .order = order,
        .theta0 = theta0,
        .force = angleForceConstant(theta0, bo12, bo23, pi, pj, pk),
    };
    if (order == 0) {
        const sin0 = dm.sin(theta0);
        const cos0 = dm.cos(theta0);
        term.c2 = 1.0 / (4.0 * @max(sin0 * sin0, 1e-8));
        term.c1 = -4.0 * term.c2 * cos0;
        term.c0 = term.c2 * (2.0 * cos0 * cos0 + 1.0);
    }
    return term;
}

/// The angles of a five-coordinate sp3d centre: the two bonds most nearly
/// opposite each other are the axis, the other three the equator.
fn addBipyramid(
    allocator: Allocator,
    angles: *std.ArrayList(AngleTerm),
    mol: *const Mol,
    coords: []const Coord,
    params: []const ?*const Params,
    j: AtomIdx,
) Allocator.Error!void {
    const pj = params[j].?;
    const nbrs = mol.bondsOf(j);
    var dirs: [5]V3 = undefined;
    for (nbrs, 0..) |b, x| {
        const v = sub(coords[mol.neighbor(j, b)], coords[j]);
        const len = norm(v);
        dirs[x] = if (len > 0) scale(v, 1.0 / len) else v;
    }
    var most_negative: f64 = 100.0;
    var ax: [2]usize = .{ 0, 1 };
    for (0..5) |x| {
        for (0..5) |y| {
            if (nbrs[y] <= nbrs[x]) continue;
            const d = dot(dirs[x], dirs[y]);
            if (d < most_negative) {
                most_negative = d;
                ax = .{ x, y };
            }
        }
    }
    var eq: [3]usize = undefined;
    var n_eq: usize = 0;
    for (0..5) |x| {
        if (x == ax[0] or x == ax[1]) continue;
        eq[n_eq] = x;
        n_eq += 1;
    }
    const Pair = struct { a: usize, b: usize, order: u8 };
    const pairs = [_]Pair{
        .{ .a = ax[0], .b = ax[1], .order = 2 },
        .{ .a = eq[0], .b = eq[1], .order = 3 },
        .{ .a = eq[0], .b = eq[2], .order = 3 },
        .{ .a = eq[1], .b = eq[2], .order = 3 },
        .{ .a = ax[0], .b = eq[0], .order = 0 },
        .{ .a = ax[0], .b = eq[1], .order = 0 },
        .{ .a = ax[0], .b = eq[2], .order = 0 },
        .{ .a = ax[1], .b = eq[0], .order = 0 },
        .{ .a = ax[1], .b = eq[1], .order = 0 },
        .{ .a = ax[1], .b = eq[2], .order = 0 },
    };
    for (pairs) |p| {
        const i = mol.neighbor(j, nbrs[p.a]);
        const k = mol.neighbor(j, nbrs[p.b]);
        const pi = params[i] orelse continue;
        const pk = params[k] orelse continue;
        try angles.append(allocator, makeAngle(
            i,
            j,
            k,
            bondOrderValue(mol.bonds.items[nbrs[p.a]].order),
            bondOrderValue(mol.bonds.items[nbrs[p.b]].order),
            pi,
            pj,
            pk,
            p.order,
            pj.theta0 * deg2rad,
        ));
    }
}

fn makeTorsion(
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    bond_order: f64,
    z2: u8,
    z3: u8,
    hyb2: i8,
    hyb3: i8,
    p2: *const Params,
    p3: *const Params,
    end_sp2: bool,
) TorsionTerm {
    var t: TorsionTerm = .{ .i = i, .j = j, .k = k, .l = l, .order = 0, .cos_term = 0, .force = 0 };
    if (hyb2 == Hyb.sp3 and hyb3 == Hyb.sp3) {
        t.force = @sqrt(p2.v1 * p3.v1);
        t.order = 3;
        t.cos_term = -1; // phi0 = 60
        // Single bonds between group 6 elements.
        if (bond_order == 1.0 and isGroup6(z2) and isGroup6(z3)) {
            const v2: f64 = if (z2 == 8) 2.0 else 6.8;
            const v3: f64 = if (z3 == 8) 2.0 else 6.8;
            t.force = @sqrt(v2 * v3);
            t.order = 2;
            t.cos_term = -1; // phi0 = 90
        }
    } else if (hyb2 == Hyb.sp2 and hyb3 == Hyb.sp2) {
        t.force = equation17(bond_order, p2, p3);
        t.order = 2;
        t.cos_term = 1.0; // phi0 = 180
    } else {
        // sp2 - sp3
        t.force = 1.0;
        t.order = 6;
        t.cos_term = 1.0; // phi0 = 0
        if (bond_order == 1.0) {
            if ((hyb2 == Hyb.sp3 and isGroup6(z2) and !isGroup6(z3)) or
                (hyb3 == Hyb.sp3 and isGroup6(z3) and !isGroup6(z2)))
            {
                t.force = equation17(bond_order, p2, p3);
                t.order = 2;
                t.cos_term = -1; // phi0 = 90
            } else if (end_sp2) {
                // sp3 - sp2 - sp2, as in propene.
                t.force = 2.0;
                t.order = 3;
                t.cos_term = -1; // phi0 = 180
            }
        }
    }
    return t;
}

pub const InversionCoefficients = struct { force: f64, c0: f64, c1: f64, c2: f64 };

pub fn inversionCoefficients(z: u8, c_bound_to_o: bool) InversionCoefficients {
    var res: InversionCoefficients = undefined;
    if (z == 6 or z == 7 or z == 8) {
        res = .{ .c0 = 1.0, .c1 = -1.0, .c2 = 0.0, .force = if (c_bound_to_o) 50.0 else 6.0 };
    } else {
        const w0 = deg2rad * @as(f64, switch (z) {
            15 => 84.4339,
            33 => 86.9735,
            51 => 87.7047,
            83 => 90.0,
            else => 1.0,
        });
        const c2: f64 = 1.0;
        const c1 = -4.0 * dm.cos(w0);
        const c0 = -(c1 * dm.cos(w0) + c2 * dm.cos(2.0 * w0));
        res = .{ .c0 = c0, .c1 = c1, .c2 = c2, .force = 22.0 / (c0 + c1 + c2) };
    }
    res.force /= 3.0;
    return res;
}

const angle_correction_threshold = 0.8660;

fn angleEnergyTerm(a: AngleTerm, cos_t: f64, sin_sq: f64) f64 {
    const cos2 = cos_t * cos_t - sin_sq;
    if (a.order == 0) return a.c0 + a.c1 * cos_t + a.c2 * cos2;
    const res: f64 = switch (a.order) {
        1 => -cos_t,
        2 => cos2,
        3 => cos_t * (cos_t * cos_t - 3.0 * sin_sq),
        4 => cos_t * cos_t * cos_t * cos_t - 6.0 * cos_t * cos_t * sin_sq + sin_sq * sin_sq,
        else => unreachable,
    };
    const order: f64 = @floatFromInt(a.order);
    return (1.0 - res) / (order * order);
}

fn angleEnergy(a: AngleTerm, pos: []const f64) f64 {
    const p1 = at(pos, a.i);
    const p2 = at(pos, a.j);
    const p3 = at(pos, a.k);
    const p12 = sub(p1, p2);
    const p32 = sub(p3, p2);
    const d1 = norm(p12);
    const d2 = norm(p32);
    if (d1 < 1e-10 or d2 < 1e-10) return 0.0;
    var cos_t = dot(p12, p32) / (d1 * d2);
    cos_t = std.math.clamp(cos_t, -1.0, 1.0);
    const sin_sq = 1.0 - cos_t * cos_t;
    var res = a.force * angleEnergyTerm(a, cos_t, sin_sq);
    if (a.order != 0 and cos_t > angle_correction_threshold) {
        // Keeps the periodic forms from folding the angle shut.
        const theta = std.math.acos(cos_t);
        res += dm.exp(-20.0 * (theta - a.theta0 + 0.25));
    }
    return res;
}

fn angleGradient(a: AngleTerm, pos: []const f64, grad: []f64) void {
    const p1 = at(pos, a.i);
    const p2 = at(pos, a.j);
    const p3 = at(pos, a.k);
    const d1 = norm(sub(p1, p2));
    const d2 = norm(sub(p3, p2));
    if (d1 < 1e-10 or d2 < 1e-10) return;
    const r1 = scale(sub(p1, p2), 1.0 / d1);
    const r2 = scale(sub(p3, p2), 1.0 / d2);
    const cos_t = std.math.clamp(dot(r1, r2), -1.0, 1.0);
    const sin_sq = 1.0 - cos_t * cos_t;
    const sin_t = @max(@sqrt(sin_sq), 1.0e-8);

    var de: f64 = undefined;
    const sin2 = 2.0 * sin_t * cos_t;
    if (a.order == 0) {
        de = -1.0 * a.force * (a.c1 * sin_t + 2.0 * a.c2 * sin2);
    } else {
        de = switch (a.order) {
            1 => -sin_t,
            2 => sin2,
            3 => sin_t * (3.0 - 4.0 * sin_t * sin_t),
            4 => cos_t * sin_t * (4.0 - 8.0 * sin_t * sin_t),
            else => unreachable,
        };
        de *= a.force / @as(f64, @floatFromInt(a.order));
        if (cos_t > angle_correction_threshold) {
            const theta = std.math.acos(cos_t);
            de += -20.0 * dm.exp(-20.0 * (theta - a.theta0 + 0.25));
        }
    }
    const f = de / (-sin_t);
    const dc1 = scale(sub(r2, scale(r1, cos_t)), 1.0 / d1);
    const dc3 = scale(sub(r1, scale(r2, cos_t)), 1.0 / d2);
    addTo(grad, a.i, scale(dc1, f));
    addTo(grad, a.j, scale(.{ -dc1[0] - dc3[0], -dc1[1] - dc3[1], -dc1[2] - dc3[2] }, f));
    addTo(grad, a.k, scale(dc3, f));
}

fn torsionEnergy(t: TorsionTerm, pos: []const f64) f64 {
    const p1 = at(pos, t.i);
    const p2 = at(pos, t.j);
    const p3 = at(pos, t.k);
    const p4 = at(pos, t.l);
    const t1 = cross(sub(p1, p2), sub(p3, p2));
    const t2 = cross(sub(p2, p3), sub(p4, p3));
    const d1 = norm(t1);
    const d2 = norm(t2);
    var cos_phi: f64 = 0.0;
    if (!isZero(d1) and !isZero(d2)) cos_phi = std.math.clamp(dot(t1, t2) / (d1 * d2), -1.0, 1.0);
    const sin_sq = 1.0 - cos_phi * cos_phi;
    const cos_n: f64 = switch (t.order) {
        2 => 1.0 - 2.0 * sin_sq,
        3 => cos_phi * (cos_phi * cos_phi - 3.0 * sin_sq),
        6 => 1.0 + sin_sq * (-32.0 * sin_sq * sin_sq + 48.0 * sin_sq - 18.0),
        else => unreachable,
    };
    return t.force / 2.0 * (1.0 - t.cos_term * cos_n);
}

fn torsionGradient(t: TorsionTerm, pos: []const f64, grad: []f64) void {
    const p1 = at(pos, t.i);
    const p2 = at(pos, t.j);
    const p3 = at(pos, t.k);
    const p4 = at(pos, t.l);
    const r = [4]V3{ sub(p1, p2), sub(p3, p2), sub(p2, p3), sub(p4, p3) };
    var tv = [2]V3{ cross(r[0], r[1]), cross(r[2], r[3]) };
    const d = [2]f64{ @max(norm(tv[0]), 1.0e-5), @max(norm(tv[1]), 1.0e-5) };
    tv[0] = scale(tv[0], 1.0 / d[0]);
    tv[1] = scale(tv[1], 1.0 / d[1]);
    const cos_phi = std.math.clamp(dot(tv[0], tv[1]), -1.0, 1.0);
    const sin_sq = 1.0 - cos_phi * cos_phi;
    const sin_phi: f64 = if (sin_sq > 0.0) @sqrt(sin_sq) else 0.0;

    var de: f64 = switch (t.order) {
        2 => 2.0 * sin_phi * cos_phi,
        3 => sin_phi * (3.0 - 4.0 * sin_sq),
        6 => cos_phi * sin_phi * (32.0 * sin_sq * (sin_sq - 1.0) + 6.0),
        else => unreachable,
    };
    de *= t.force / 2.0 * t.cos_term * -1.0 * @as(f64, @floatFromInt(t.order));
    const sin_term = de * (if (isZero(sin_phi)) 1.0 / cos_phi else 1.0 / sin_phi);

    const dc = [6]f64{
        1.0 / d[0] * (tv[1][0] - cos_phi * tv[0][0]),
        1.0 / d[0] * (tv[1][1] - cos_phi * tv[0][1]),
        1.0 / d[0] * (tv[1][2] - cos_phi * tv[0][2]),
        1.0 / d[1] * (tv[0][0] - cos_phi * tv[1][0]),
        1.0 / d[1] * (tv[0][1] - cos_phi * tv[1][1]),
        1.0 / d[1] * (tv[0][2] - cos_phi * tv[1][2]),
    };
    addTo(grad, t.i, .{
        sin_term * (dc[2] * r[1][1] - dc[1] * r[1][2]),
        sin_term * (dc[0] * r[1][2] - dc[2] * r[1][0]),
        sin_term * (dc[1] * r[1][0] - dc[0] * r[1][1]),
    });
    addTo(grad, t.j, .{
        sin_term * (dc[1] * (r[1][2] - r[0][2]) + dc[2] * (r[0][1] - r[1][1]) + dc[4] * (-r[3][2]) + dc[5] * (r[3][1])),
        sin_term * (dc[0] * (r[0][2] - r[1][2]) + dc[2] * (r[1][0] - r[0][0]) + dc[3] * (r[3][2]) + dc[5] * (-r[3][0])),
        sin_term * (dc[0] * (r[1][1] - r[0][1]) + dc[1] * (r[0][0] - r[1][0]) + dc[3] * (-r[3][1]) + dc[4] * (r[3][0])),
    });
    addTo(grad, t.k, .{
        sin_term * (dc[1] * (r[0][2]) + dc[2] * (-r[0][1]) + dc[4] * (r[3][2] - r[2][2]) + dc[5] * (r[2][1] - r[3][1])),
        sin_term * (dc[0] * (-r[0][2]) + dc[2] * (r[0][0]) + dc[3] * (r[2][2] - r[3][2]) + dc[5] * (r[3][0] - r[2][0])),
        sin_term * (dc[0] * (r[0][1]) + dc[1] * (-r[0][0]) + dc[3] * (r[3][1] - r[2][1]) + dc[4] * (r[2][0] - r[3][0])),
    });
    addTo(grad, t.l, .{
        sin_term * (dc[4] * r[2][2] - dc[5] * r[2][1]),
        sin_term * (dc[5] * r[2][0] - dc[3] * r[2][2]),
        sin_term * (dc[3] * r[2][1] - dc[4] * r[2][0]),
    });
}

pub fn inversionEnergy(t: InversionTerm, pos: []const f64) f64 {
    const pj = at(pos, t.j);
    const r_ji = sub(at(pos, t.i), pj);
    const r_jk = sub(at(pos, t.k), pj);
    const r_jl = sub(at(pos, t.l), pj);
    const zero_tol = 1.0e-16;
    const l2_ji = dot(r_ji, r_ji);
    const l2_jk = dot(r_jk, r_jk);
    const l2_jl = dot(r_jl, r_jl);
    var cos_y: f64 = 0.0;
    if (!(l2_ji < zero_tol or l2_jk < zero_tol or l2_jl < zero_tol)) {
        const n = scale(cross(r_ji, r_jk), 1.0 / (@sqrt(l2_ji) * @sqrt(l2_jk)));
        const l2n = dot(n, n);
        if (!(l2n < zero_tol)) cos_y = dot(n, r_jl) / (@sqrt(l2_jl) * @sqrt(l2n));
    }
    const sin_sq = 1.0 - cos_y * cos_y;
    const sin_y: f64 = if (sin_sq > 0.0) @sqrt(sin_sq) else 0.0;
    const cos_2w = 2.0 * sin_y * sin_y - 1.0;
    return t.force * (t.c0 + t.c1 * sin_y + t.c2 * cos_2w);
}

pub fn inversionGradient(t: InversionTerm, pos: []const f64, grad: []f64) void {
    const pj = at(pos, t.j);
    var r_ji = sub(at(pos, t.i), pj);
    var r_jk = sub(at(pos, t.k), pj);
    var r_jl = sub(at(pos, t.l), pj);
    const d_ji = norm(r_ji);
    const d_jk = norm(r_jk);
    const d_jl = norm(r_jl);
    if (isZero(d_ji) or isZero(d_jk) or isZero(d_jl)) return;
    r_ji = scale(r_ji, 1.0 / d_ji);
    r_jk = scale(r_jk, 1.0 / d_jk);
    r_jl = scale(r_jl, 1.0 / d_jl);
    var n = cross(scale(r_ji, -1.0), r_jk);
    const n_len = norm(n);
    // Collinear neighbours: no plane to measure the angle against.
    if (n_len == 0.0) return;
    n = scale(n, 1.0 / n_len);
    const cos_y = std.math.clamp(dot(n, r_jl), -1.0, 1.0);
    const sin_y_sq = 1.0 - cos_y * cos_y;
    const sin_y = @max(@sqrt(sin_y_sq), 1.0e-8);
    const cos_theta = std.math.clamp(dot(r_ji, r_jk), -1.0, 1.0);
    const sin_theta_sq = 1.0 - cos_theta * cos_theta;
    const sin_theta = @max(@sqrt(sin_theta_sq), 1.0e-8);
    const de = -t.force * (t.c1 * cos_y + 4.0 * t.c2 * cos_y * sin_y);
    const t1 = cross(r_jl, r_jk);
    const t2 = cross(r_ji, r_jl);
    const t3 = cross(r_jk, r_ji);
    const term1 = sin_y * sin_theta;
    const term2 = cos_y / (sin_y * sin_theta_sq);
    var tg1: V3 = undefined;
    var tg3: V3 = undefined;
    var tg4: V3 = undefined;
    for (0..3) |x| {
        tg1[x] = (t1[x] / term1 - (r_ji[x] - r_jk[x] * cos_theta) * term2) / d_ji;
        tg3[x] = (t2[x] / term1 - (r_jk[x] - r_ji[x] * cos_theta) * term2) / d_jk;
        tg4[x] = (t3[x] / term1 - r_jl[x] * cos_y / sin_y) / d_jl;
    }
    addTo(grad, t.i, scale(tg1, de));
    addTo(grad, t.j, .{
        -de * (tg1[0] + tg3[0] + tg4[0]),
        -de * (tg1[1] + tg3[1] + tg4[1]),
        -de * (tg1[2] + tg3[2] + tg4[2]),
    });
    addTo(grad, t.k, scale(tg3, de));
    addTo(grad, t.l, scale(tg4, de));
}

/// Copies the coordinates of a molecule into a flat array (x, y, z per
/// atom). The caller owns the result.
pub fn flatten(allocator: Allocator, coords: []const Coord) Allocator.Error![]f64 {
    const pos = try allocator.alloc(f64, 3 * coords.len);
    for (coords, 0..) |c, i| pos[3 * i ..][0..3].* = c;
    return pos;
}

/// UFF energy of a molecule at its 3D coordinates, in kcal/mol.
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

/// Moves the atoms of a molecule to a nearby minimum of its UFF energy,
/// what RDKit's `UFFOptimizeMolecule` does.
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
const reference_sdf = @embedFile("../testdata/uff_reference.sdf");

/// Runs `check` on every record of the reference file (conformers from
/// RDKit with RDKit's energies; see `scripts/gen_uff_testdata.py`).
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
    try testing.expect(count >= 25);
}

fn checkEnergy(record: *sdf.Record) !void {
    const expected = try std.fmt.parseFloat(f64, record.get("UFF_ENERGY").?);
    const got = try energy(testing.allocator, &record.mol, .{});
    try testing.expectApproxEqAbs(expected, got, 1e-4);
}

test "energies agree with RDKit" {
    try forEachReference(checkEnergy);
}

fn checkGradient(record: *sdf.Record) !void {
    const allocator = testing.allocator;
    var field = try ForceField.init(allocator, &record.mol, .{});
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

test "gradients agree with finite differences" {
    try forEachReference(checkGradient);
}

fn checkOptimize(record: *sdf.Record) !void {
    const allocator = testing.allocator;
    const reference = try std.fmt.parseFloat(f64, record.get("UFF_OPTIMIZED").?);
    const before = try energy(allocator, &record.mol, .{});
    const result = try optimize(allocator, &record.mol, .{ .max_iterations = 5000 });
    try testing.expect(result.converged);
    try testing.expect(result.energy <= before);
    try testing.expectApproxEqAbs(result.energy, try energy(allocator, &record.mol, .{}), 1e-9);
    // The same minimizer from the same start: the same minimum, up to how
    // far each run goes before it calls the gradient small enough.
    try testing.expectApproxEqAbs(reference, result.energy, 0.02);
}

test "optimization reaches RDKit's minima" {
    try forEachReference(checkOptimize);
}

fn expectTypes(smiles: []const u8, expected: []const []const u8) !void {
    const root = @import("../root.zig");
    const hydrogens = @import("../hydrogens.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var h = try m.clone(testing.allocator);
    defer h.deinit();
    try hydrogens.addHs(&h);
    const conjugated = try testing.allocator.alloc(bool, h.numBonds());
    defer testing.allocator.free(conjugated);
    stereo.findConjugatedBonds(&h, conjugated);
    for (expected, 0..) |want, i| {
        const label = atomLabel(&h, conjugated, @intCast(i));
        try testing.expectEqualStrings(want, label.slice());
    }
}

test "atom types of common environments" {
    try expectTypes("CCO", &.{ "C_3", "C_3", "O_3", "H_" });
    try expectTypes("C=CC#N", &.{ "C_R", "C_R", "C_1", "N_1" });
    try expectTypes("CC=C", &.{ "C_3", "C_2", "C_2" });
    try expectTypes("CC(=O)Nc1ccccc1", &.{ "C_3", "C_R", "O_R", "N_R", "C_R" });
    try expectTypes("CC(=O)C", &.{ "C_3", "C_2", "O_2", "C_3" });
    try expectTypes("c1ccoc1", &.{ "C_R", "C_R", "C_R", "O_R", "C_R" });
    try expectTypes("CSC", &.{ "C_3", "S_3+2", "C_3" });
    try expectTypes("CS(C)=O", &.{ "C_3", "S_3+4", "C_3", "O_2" });
    try expectTypes("CS(C)(=O)=O", &.{ "C_3", "S_3+6", "C_3", "O_2", "O_2" });
    try expectTypes("CP(C)C", &.{ "C_3", "P_3+3", "C_3", "C_3" });
    try expectTypes("COP(=O)(O)O", &.{ "C_3", "O_3", "P_3+5", "O_2", "O_3", "O_3" });
    try expectTypes("FC(Cl)(Br)I", &.{ "F_", "C_3", "Cl", "Br", "I_" });
    try expectTypes("C[Si](C)(C)C", &.{ "C_3", "Si3" });
    try expectTypes("[Na+].[Cl-]", &.{ "Na", "Cl" });
    try expectTypes("C[N+](C)(C)C", &.{ "C_3", "N_3" });
    try expectTypes("C[N+](=O)[O-]", &.{ "C_3", "N_R", "O_R", "O_R" });
    try expectTypes("CB(O)O", &.{ "C_3", "B_2", "O_3", "O_3" });
    try expectTypes("[Zn+2]", &.{"Zn+2"});
    try testing.expect(paramsOf("Zn+2") == null);
    try testing.expect(paramsOf("Zn3+2") != null);
    try testing.expectEqual(@as(f64, 0.757), paramsOf("C_3").?.r1);
}

test "a molecule without 3D coordinates is refused" {
    const root = @import("../root.zig");
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.NoCoordinates, energy(testing.allocator, &m, .{}));
}

test "UFF angle energy and gradient stay finite on coincident atoms" {
    const a: AngleTerm = .{
        .i = 0,
        .j = 1,
        .k = 2,
        .order = 0,
        .force = 100.0,
        .c0 = 1.0,
        .c1 = 0.0,
        .c2 = 0.0,
        .theta0 = 2.0,
    };
    const pos = [_]f64{ 0, 0, 0, 0, 0, 0, 1, 0, 0 };
    var grad = [_]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try testing.expectEqual(@as(f64, 0.0), angleEnergy(a, &pos));
    angleGradient(a, &pos, &grad);
    for (grad) |g| try testing.expect(std.math.isFinite(g));
}

test "heavy-atom-only CCO piled on one point fails without mutating coords" {
    const root = @import("../root.zig");
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    const zeros = [_]Coord{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    try m.setCoords(&zeros, true);
    const u = try optimize(testing.allocator, &m, .{});
    try testing.expect(!u.converged);
    try testing.expectEqual(@as(?bfgs.Failure, .bad_direction), u.failure);
    try testing.expectEqual(@as(u32, 0), u.iterations);
    for (m.coords.?) |c| {
        try testing.expectEqual(Coord{ 0, 0, 0 }, c);
    }
}
