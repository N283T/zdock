//! Hydrogen handling: folding explicit hydrogen atoms into their neighbours.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const stereo = @import("stereo.zig");
const topological = @import("topological.zig");

const Mol = mol_mod.Mol;
const Coord = mol_mod.Coord;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

/// Whether hydrogen atom `h` is an ordinary hydrogen that can be expressed
/// as a hydrogen count on its neighbour.
fn isRemovable(mol: *const Mol, h: AtomIdx) bool {
    const a = mol.atoms.items[h];
    if (a.atomic_num != 1 or a.isotope != 0 or a.formal_charge != 0 or a.atom_map != 0) return false;
    if (a.explicit_hs != 0) return false;
    const bonds = mol.bondsOf(h);
    if (bonds.len != 1) return false;
    const b = mol.bonds.items[bonds[0]];
    if (b.order != .single) return false;
    const nbr = mol.atoms.items[b.other(h)];
    // H2 and hydrogens on dummy atoms keep their atoms.
    if (nbr.atomic_num == 1 or nbr.atomic_num == 0) return false;
    // So do hydrogens on a non-tetrahedral centre, as RDKit's `removeHs`
    // keeps them (`removeNontetrahedralNeighbors`).
    if (nbr.nontet.shape != .none) return false;
    return true;
}

/// Removes explicit hydrogen atoms, recording them as hydrogen counts.
///
/// Hydrogens that carry information of their own stay: isotopes, charged or
/// mapped hydrogens, bridging hydrogens, H2, and a hydrogen that is the only
/// substituent defining the geometry of a stereo double bond. Chirality tags
/// and double-bond stereo references of the neighbours are adjusted, and
/// coordinates of the remaining atoms are kept.
pub fn removeHs(mol: *Mol) Allocator.Error!void {
    _ = try removeHsTracked(mol, null);
}

/// `removeHs` that also says whether any atom went, and keeps a per-atom
/// table in step: `origin` has one entry per atom on entry, and afterwards
/// its first `mol.numAtoms()` entries are those of the atoms that remain.
pub fn removeHsTracked(mol: *Mol, origin: ?[]AtomIdx) Allocator.Error!bool {
    return removeHsKeeping(mol, origin, null);
}

/// `removeHsTracked` that leaves some hydrogen atoms in place: `keep` says
/// which, by the atom's entry in `origin` (its index before any removal).
pub fn removeHsKeeping(mol: *Mol, origin: ?[]AtomIdx, keep: ?[]const bool) Allocator.Error!bool {
    const allocator = mol.allocator;
    const n = mol.numAtoms();
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    for (0..n) |i| {
        remove[i] = isRemovable(mol, @intCast(i));
        if (keep) |k| {
            if (k[origin.?[i]]) remove[i] = false;
        }
    }
    return removeSelected(mol, remove, origin);
}

/// The implicit hydrogens an organic-subset atom will get that a SMILES
/// writer spells out as a bracket count: those of an atom whose valence is
/// not its default one (`[H]/S=C(/C)N` is written `[H]/[SH]=C(/C)N`).
/// Read back, they are explicit hydrogens and count as a second hydrogen on
/// the end, so they count here too. The implicit hydrogen of an end at its
/// default valence (`[H]/C=C/F`) stays implicit in the text and is not
/// counted, as on reading it back.
fn spelledOutImplicitHs(mol: *const Mol, idx: AtomIdx) usize {
    const atom = mol.atoms.items[idx];
    if (atom.no_implicit or atom.atomic_num == 0 or mol.isAromaticAtom(idx)) return 0;
    const explicit = valence.calcExplicit(mol, idx, false) catch return 0;
    const implicit = valence.calcImplicit(mol, idx, explicit, false) catch return 0;
    if (implicit <= 0) return 0;
    if (@as(i32, explicit) + implicit == element.defaultValence(atom.atomic_num)) return 0;
    return @intCast(implicit);
}

/// Removes the hydrogen atoms marked in `remove` (one entry per atom, each
/// marked atom a hydrogen with exactly one bond, single or of order zero),
/// recording those on single bonds as hydrogen counts on their neighbours,
/// as `removeHsTracked` does. A
/// hydrogen that is the only stereo reference of a double bond end stays;
/// on return `remove` says which atoms went. `origin` as for
/// `removeHsTracked`.
pub fn removeSelected(mol: *Mol, remove: []bool, origin: ?[]AtomIdx) Allocator.Error!bool {
    const allocator = mol.allocator;
    const n = mol.numAtoms();
    std.debug.assert(remove.len == n);
    var any = false;
    for (remove) |r| any = any or r;
    if (!any) return false;

    // Hydrogens used as double-bond stereo references: move the reference to
    // the other substituent, or keep the hydrogen if there is none.
    for (mol.bonds.items, 0..) |*b, bi| {
        if (b.stereo == .none) continue;
        const ends = [2]AtomIdx{ b.begin, b.end };
        for (ends, 0..) |end, k| {
            const ref = b.stereo_atoms[k];
            if (!remove[ref]) continue;
            var other: ?AtomIdx = null;
            for (mol.bondsOf(end)) |obi| {
                if (obi == bi) continue;
                const cand = mol.neighbor(end, obi);
                if (cand != ref and !remove[cand]) other = cand;
            }
            if (other) |o| {
                b.stereo_atoms[k] = o;
                b.stereo = if (b.stereo == .cis) .trans else .cis;
                continue;
            }
            // No other substituent. With a second hydrogen on this end
            // (`[H]/C([H])=C/F`) there is no geometry to keep.
            var hydrogens: usize = mol.atoms.items[end].explicit_hs + spelledOutImplicitHs(mol, end);
            for (mol.bondsOf(end)) |obi| {
                if (obi != bi and mol.atoms.items[mol.neighbor(end, obi)].atomic_num == 1) hydrogens += 1;
            }
            if (hydrogens >= 2) {
                b.stereo = .none;
                break;
            }
            remove[ref] = false;
        }
    }

    // Atropisomer references that go: the other substituent of the end
    // takes over, which flips the mark; without one the mark goes.
    for (mol.bonds.items, 0..) |*b, bi| {
        if (b.atrop == .none) continue;
        const e = atrop.ends(mol, @intCast(bi)) orelse {
            b.atrop = .none;
            continue;
        };
        for (0..2) |k| {
            if (!remove[e.ref(k)]) continue;
            const other = e.second(k);
            b.atrop = if (other != null and !remove[other.?]) b.atrop.flipped() else .none;
        }
    }

    // A non-tetrahedral centre that loses a hydrogen gets an empty place
    // for it.
    if (nontetrahedral.anyMark(mol)) {
        const gone = try allocator.alloc(bool, mol.numBonds());
        defer allocator.free(gone);
        for (mol.bonds.items, gone) |b, *g| g.* = remove[b.begin] or remove[b.end];
        for (mol.atoms.items, 0..) |*a, i| {
            if (a.nontet.shape != .none and !remove[i]) a.nontet = nontetrahedral.dropPositions(mol, @intCast(i), gone);
        }
    }

    // Fold each hydrogen into its neighbour.
    for (0..n) |i| {
        if (!remove[i]) continue;
        const bi = mol.bondsOf(@intCast(i))[0];
        const heavy_idx = mol.neighbor(@intCast(i), bi);
        const heavy = &mol.atoms.items[heavy_idx];
        // A hydrogen on a zero-order (query) bond added nothing to the
        // valence and leaves no count behind.
        if (mol.bonds.items[bi].order == .single) heavy.explicit_hs +|= 1;
        if (heavy.chiral_tag != .none) {
            // The hydrogen moves from its place in the bond list to the
            // implicit position at the end.
            const bonds = mol.bondsOf(heavy_idx);
            const pos = std.mem.indexOfScalar(BondIdx, bonds, bi).?;
            if ((bonds.len - 1 - pos) % 2 == 1) heavy.chiral_tag = heavy.chiral_tag.flipped();
        } else if (allene.markedAxisAt(mol, heavy_idx)) |axis| {
            // The hydrogen on an allene terminal moves to the terminal's
            // second reference position.
            const e: usize = if (axis.ends[0] == heavy_idx) 0 else 1;
            if (axis.refs[2 * e] == i and axis.refs[2 * e + 1] != allene.implicit) {
                const c = &mol.atoms.items[axis.center];
                c.chiral_tag = c.chiral_tag.flipped();
            }
        }
    }

    // Rebuild without the removed atoms. Adding bonds in index order keeps
    // every atom's bond order, which chirality depends on.
    var out = Mol.init(allocator);
    errdefer out.deinit();
    const map = try allocator.alloc(AtomIdx, n);
    defer allocator.free(map);
    for (mol.atoms.items, 0..) |a, i| {
        map[i] = if (remove[i]) mol_mod.removed_atom else try out.addAtom(a);
    }
    for (mol.bonds.items) |b| {
        if (remove[b.begin] or remove[b.end]) continue;
        const nb = try out.addBond(map[b.begin], map[b.end], b.order);
        var copy = b;
        copy.begin = map[b.begin];
        copy.end = map[b.end];
        if (b.stereo != .none) copy.stereo_atoms = .{ map[b.stereo_atoms[0]], map[b.stereo_atoms[1]] };
        out.bonds.items[nb] = copy;
    }
    if (mol.coords) |coords| {
        const kept = try allocator.alloc(mol_mod.Coord, out.numAtoms());
        for (coords, 0..) |c, i| {
            if (!remove[i]) kept[map[i]] = c;
        }
        out.coords = kept;
        out.coords_3d = mol.coords_3d;
    }
    // A hydrogen is never a stereocentre, but a group may name one.
    std.mem.swap(std.ArrayList(mol_mod.StereoGroup), &out.stereo_groups, &mol.stereo_groups);
    try out.remapStereoGroups(map);
    std.mem.swap(std.ArrayList(Mol.AtomLabel), &out.atom_labels, &mol.atom_labels);
    out.remapAtomLabels(map);
    const removed = out.numAtoms() != n;
    if (origin) |o| {
        for (0..n) |i| {
            if (!remove[i]) o[map[i]] = o[i];
        }
    }
    mol.deinit();
    mol.* = out;
    return removed;
}

/// Adds every counted hydrogen as an atom of its own (RDKit `AddHs`): the
/// hydrogens of atom 0 first, then those of atom 1, and so on, after the
/// existing atoms. Valences must be up to date. Chirality tags stay valid,
/// since a single hydrogen takes the implicit position at the end of the
/// bond list; coordinates are dropped.
pub fn addHs(mol: *Mol) Allocator.Error!void {
    const n = mol.numAtoms();
    for (0..n) |i| {
        const a = &mol.atoms.items[i];
        const count = a.totalHs();
        // The explicit valence already counts `explicit_hs`; the implicit
        // hydrogens become bonds too.
        if (a.explicit_valence >= 0 and a.implicit_hs > 0) a.explicit_valence += a.implicit_hs;
        a.explicit_hs = 0;
        a.implicit_hs = 0;
        a.no_implicit = true;
        for (0..count) |_| {
            const h = try mol.addAtom(.{ .atomic_num = 1, .no_implicit = true, .explicit_valence = 1, .implicit_hs = 0 });
            _ = try mol.addBond(@intCast(i), h, .single);
        }
    }
}

/// `addHs` for a molecule with coordinates (RDKit's `AddHs` with
/// `addCoords`): the same atoms and bonds, and every new hydrogen placed
/// from the positions of its neighbour and the neighbour's other
/// substituents, hydrogens placed before it included. A port of RDKit's
/// `setTerminalAtomCoords` (`Code/GraphMol/AddHs.cpp`): bond length from
/// the bond radii, tetrahedral, trigonal or linear directions by the
/// neighbour's hybridization, 2D placement in the plane for 2D
/// coordinates. A molecule without coordinates gets plain `addHs`.
///
/// Differences: a planar three-coordinate centre is put right by its
/// chirality tag where RDKit asks for a CIP label as well, and a hydrogen
/// on an atom with five or more neighbours goes 1 bond length along z
/// from it rather than to the origin.
pub fn addHsWithCoords(mol: *Mol) Allocator.Error!void {
    const old = mol.coords orelse return addHs(mol);
    const allocator = mol.allocator;
    const is_3d = mol.coords_3d;
    const n = mol.numAtoms();
    var coords: std.ArrayList(Coord) = .empty;
    defer coords.deinit(allocator);
    try coords.appendSlice(allocator, old);
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);
    const hyb = try allocator.alloc(i8, n);
    defer allocator.free(hyb);
    for (hyb, 0..) |*h, i| h.* = topological.hybridization(mol, conjugated, @intCast(i));

    for (0..n) |i| {
        const a = &mol.atoms.items[i];
        const count = a.totalHs();
        if (a.explicit_valence >= 0 and a.implicit_hs > 0) a.explicit_valence += a.implicit_hs;
        a.explicit_hs = 0;
        a.implicit_hs = 0;
        a.no_implicit = true;
        for (0..count) |_| {
            const h = try mol.addAtom(.{ .atomic_num = 1, .no_implicit = true, .explicit_valence = 1, .implicit_hs = 0 });
            _ = try mol.addBond(@intCast(i), h, .single);
            try coords.append(allocator, .{ 0, 0, 0 });
            coords.items[h] = terminalPosition(mol, coords.items, h, @intCast(i), hyb[i], conjugated, is_3d);
        }
    }
    try mol.setCoords(coords.items, is_3d);
}

const sq_dist_zero_tol = 1e-4;

fn vsub(a: Coord, b: Coord) Coord {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn vadd(a: Coord, b: Coord) Coord {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

fn vscale(a: Coord, s: f64) Coord {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}

fn vdot(a: Coord, b: Coord) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn vcross(a: Coord, b: Coord) Coord {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn vnormalize(a: Coord) Coord {
    const l = @sqrt(vdot(a, a));
    return .{ a[0] / l, a[1] / l, a[2] / l };
}

/// `Point3D::getPerpendicular`.
fn perpendicular(p: Coord) Coord {
    var r: Coord = .{ 0, 0, 0 };
    if (p[0] != 0) {
        if (p[1] != 0) {
            r[1] = -p[0];
            r[0] = p[1];
        } else if (p[2] != 0) {
            r[2] = -p[0];
            r[0] = p[2];
        } else {
            r[1] = 1;
        }
    } else if (p[1] != 0) {
        if (p[2] != 0) {
            r[2] = -p[1];
            r[1] = p[2];
        } else {
            r[0] = 1;
        }
    } else if (p[2] != 0) {
        r[0] = 1;
    }
    return vnormalize(r);
}

/// `p` rotated by `angle` about the unit vector `axis`
/// (`Transform3D::SetRotation` applied to a point).
fn rotate(p: Coord, angle: f64, axis: Coord) Coord {
    const c = libm.cos(angle);
    const s = libm.sin(angle);
    const t = 1 - c;
    const x = axis[0];
    const y = axis[1];
    const z = axis[2];
    const m = [3][3]f64{
        .{ t * x * x + c, t * x * y - s * z, t * x * z + s * y },
        .{ t * x * y + s * z, t * y * y + c, t * y * z - s * x },
        .{ t * x * z - s * y, t * y * z + s * x, t * z * z + c },
    };
    return .{ vdot(m[0], p), vdot(m[1], p), vdot(m[2], p) };
}

/// The angle between two vectors (`Point3D::angleTo`).
fn angleTo(a: Coord, b: Coord) f64 {
    const l1 = @sqrt(vdot(a, a));
    const l2 = @sqrt(vdot(b, b));
    var d = vdot(a, b) / (l1 * l2);
    d = @max(-1.0, @min(1.0, d));
    return std.math.acos(d);
}

/// `pickBisector`: the direction halfway between `v2` and `v3`, on the
/// side of `v1`.
fn pickBisector(v1: Coord, v2: Coord, v3: Coord) Coord {
    var dir = vadd(v2, v3);
    if (vdot(dir, dir) < sq_dist_zero_tol) {
        dir = .{ -v2[1], v2[0], v2[2] };
    }
    if (vdot(dir, v1) < 0) dir = vscale(dir, -1);
    return dir;
}

/// A neighbour of `atom` other than `other`, the first in bond order.
fn neighborNot(mol: *const Mol, atom: AtomIdx, other: AtomIdx) ?AtomIdx {
    for (mol.bondsOf(atom)) |b| {
        const nb = mol.bonds.items[b].other(atom);
        if (nb != other) return nb;
    }
    return null;
}

/// A double with the decimal value of the `f32` table entry.
fn tableDouble(value: f32) f64 {
    var buf: [32]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{value}) catch return value;
    return std.fmt.parseFloat(f64, text) catch value;
}

/// RDKit's `setTerminalAtomCoords`: where hydrogen `h`, bonded to `other`
/// only, goes. `coords` holds the positions of every atom placed so far.
fn terminalPosition(mol: *const Mol, coords: []const Coord, h: AtomIdx, other: AtomIdx, hyb: i8, conjugated: []const bool, is_3d: bool) Coord {
    const bond_length = tableDouble(element.get(1).rb0) + tableDouble(element.get(mol.atoms.items[other].atomic_num).rb0);
    const len: f64 = if (is_3d) bond_length else 1.0;
    const other_pos = coords[other];
    var nbrs: [3]AtomIdx = undefined;
    var k: usize = 0;
    for (mol.bondsOf(other)) |b| {
        const nb = mol.bonds.items[b].other(other);
        if (nb == h) continue;
        if (k < 3) nbrs[k] = nb;
        k += 1;
    }
    switch (mol.degree(other)) {
        1 => {
            const dir: Coord = if (is_3d) .{ 0, 0, 1 } else .{ 1, 0, 0 };
            return vadd(other_pos, vscale(dir, len));
        },
        2 => {
            const nbr1 = nbrs[0];
            const nbr1_pos = coords[nbr1];
            var v1 = vsub(nbr1_pos, other_pos);
            if (vdot(v1, v1) < sq_dist_zero_tol) return other_pos;
            v1 = vscale(vnormalize(v1), -1);
            const dir: Coord = switch (hyb) {
                3 => blk: {
                    const perp: Coord = if (is_3d) perpendicular(v1) else .{ 0, 0, 1 };
                    break :blk rotate(v1, (180.0 - 109.471) * std.math.pi / 180.0, perp);
                },
                2 => blk: {
                    var perp: Coord = if (is_3d) perpendicular(v1) else .{ 0, 0, 1 };
                    if (mol.degree(nbr1) > 1) {
                        const nb = mol.bondBetween(other, nbr1).?;
                        const bond = mol.bonds.items[nb];
                        if (bond.is_aromatic or bond.order == .aromatic or bond.order == .double or (nb < conjugated.len and conjugated[nb])) {
                            const nbr2 = neighborNot(mol, nbr1, other).?;
                            const v2 = vnormalize(vsub(coords[nbr2], nbr1_pos));
                            const cross = vcross(v2, v1);
                            if (vdot(cross, cross) >= sq_dist_zero_tol) perp = cross;
                        }
                    }
                    perp = vnormalize(perp);
                    break :blk rotate(v1, 60.0 * std.math.pi / 180.0, perp);
                },
                else => v1,
            };
            return vadd(other_pos, vscale(dir, len));
        },
        3 => {
            var v1 = vsub(other_pos, coords[nbrs[0]]);
            var v2 = vsub(other_pos, coords[nbrs[1]]);
            if (vdot(v1, v1) < sq_dist_zero_tol or vdot(v2, v2) < sq_dist_zero_tol) return other_pos;
            v1 = vnormalize(v1);
            v2 = vnormalize(v2);
            var dir = vadd(v1, v2);
            // The two cancel out: RDKit leaves the hydrogen where it was
            // created, at the origin.
            if (vdot(dir, dir) < sq_dist_zero_tol) return .{ 0, 0, 0 };
            dir = vnormalize(dir);
            if (is_3d and hyb == 3) {
                const axis = vnormalize(vcross(vcross(v1, v2), dir));
                dir = rotate(dir, (109.471 / 2.0) * std.math.pi / 180.0, axis);
            }
            return vadd(other_pos, vscale(dir, len));
        },
        4 => {
            var v1 = vsub(other_pos, coords[nbrs[0]]);
            var v2 = vsub(other_pos, coords[nbrs[1]]);
            var v3 = vsub(other_pos, coords[nbrs[2]]);
            if (vdot(v1, v1) < sq_dist_zero_tol or vdot(v2, v2) < sq_dist_zero_tol or vdot(v3, v3) < sq_dist_zero_tol) return other_pos;
            v1 = vnormalize(v1);
            v2 = vnormalize(v2);
            v3 = vnormalize(v3);
            var dir: Coord = undefined;
            if (is_3d) {
                if (@abs(vdot(v3, vcross(v1, v2))) < 0.1) {
                    // Nearly planar: the normal, on the side the chirality
                    // tag asks for.
                    dir = vcross(v1, v2);
                    if (vdot(dir, dir) < sq_dist_zero_tol) dir = vscale(vcross(v1, v3), -1);
                    if (vdot(dir, dir) < sq_dist_zero_tol) dir = vcross(v2, v3);
                    if (vdot(dir, dir) < sq_dist_zero_tol) return .{ 0, 0, 0 };
                    const tag = mol.atoms.items[other].chiral_tag;
                    if (tag == .ccw or tag == .cw) {
                        const vol = vdot(vsub(dir, v3), vcross(vsub(v1, v3), vsub(v2, v3)));
                        if ((tag == .ccw and vol < 0) or (tag == .cw and vol > 0)) dir = vscale(dir, -1);
                    }
                } else {
                    dir = vadd(vadd(v1, v2), v3);
                }
            } else {
                const a12 = angleTo(v1, v2);
                const a13 = angleTo(v1, v3);
                const a23 = angleTo(v2, v3);
                const acc1 = a12 + a13;
                const acc2 = a12 + a23;
                const acc3 = a13 + a23;
                dir = if (acc1 <= acc2 and acc1 <= acc3)
                    pickBisector(v1, v2, v3)
                else if (acc2 <= acc1 and acc2 <= acc3)
                    pickBisector(v2, v1, v3)
                else
                    pickBisector(v3, v1, v2);
            }
            return vadd(other_pos, vscale(vnormalize(dir), len));
        },
        else => return vadd(other_pos, .{ 0, 0, len }),
    }
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

test "addHs makes hydrogen counts atoms" {
    var m = try @import("root.zig").parseSmiles(testing.allocator, "C[NH3+]", .{});
    defer m.deinit();
    try addHs(&m);
    try testing.expectEqual(@as(u32, 8), m.numAtoms());
    try testing.expectEqual(@as(u32, 7), m.numBonds());
    try testing.expectEqual(@as(u8, 0), m.atoms.items[0].totalHs());
    try testing.expectEqual(@as(i8, 4), m.atoms.items[0].explicit_valence);
    try testing.expectEqual(@as(i8, 4), m.atoms.items[1].explicit_valence);
    try testing.expectEqual(@as(u32, 4), m.degree(0));
    try testing.expectEqual(@as(u32, 4), m.degree(1));
    try testing.expectEqual(@as(AtomIdx, 0), m.neighbor(2, m.bondsOf(2)[0]));
}

test "addHsWithCoords places hydrogens at bond length in sensible directions" {
    const allocator = testing.allocator;
    // Ethanol heavy atoms in 3D.
    var m = try @import("root.zig").parseSmiles(allocator, "CCO", .{});
    defer m.deinit();
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.52, 0, 0 }, .{ 2.03, 1.35, 0 } }, true);
    var plain = try m.clone(allocator);
    defer plain.deinit();
    try addHs(&plain);
    try addHsWithCoords(&m);
    // The same atoms and bonds as addHs.
    try testing.expectEqual(plain.numAtoms(), m.numAtoms());
    try testing.expectEqual(plain.numBonds(), m.numBonds());
    for (plain.bonds.items, m.bonds.items) |a, b| {
        try testing.expectEqual(a.begin, b.begin);
        try testing.expectEqual(a.end, b.end);
    }
    const c = m.coords.?;
    try testing.expect(m.coords_3d);
    for (3..m.numAtoms()) |hi| {
        const h: AtomIdx = @intCast(hi);
        const heavy = m.bonds.items[m.bondsOf(h)[0]].other(h);
        const d = vsub(c[h], c[heavy]);
        const want = tableDouble(element.get(1).rb0) + tableDouble(element.get(m.atoms.items[heavy].atomic_num).rb0);
        try testing.expect(want > 0.9 and want < 1.2);
        try testing.expectApproxEqAbs(want, @sqrt(vdot(d, d)), 1e-9);
        // No hydrogen sits on another atom.
        for (0..m.numAtoms()) |o| {
            if (o == hi) continue;
            const e = vsub(c[h], c[o]);
            try testing.expect(vdot(e, e) > 0.5);
        }
    }
    // Without coordinates it is addHs.
    var bare = try @import("root.zig").parseSmiles(allocator, "CO", .{});
    defer bare.deinit();
    try addHsWithCoords(&bare);
    try testing.expectEqual(@as(u32, 6), bare.numAtoms());
    try testing.expectEqual(@as(?[]Coord, null), bare.coords);
}

test "explicit hydrogens become counts" {
    var m = try parseRaw(testing.allocator, "[H]C([H])([H])O[H]", null);
    defer m.deinit();
    try removeHs(&m);
    try testing.expectEqual(@as(u32, 2), m.numAtoms());
    try testing.expectEqual(@as(u32, 1), m.numBonds());
    try testing.expectEqual(@as(u8, 3), m.atoms.items[0].explicit_hs);
    try testing.expectEqual(@as(u8, 1), m.atoms.items[1].explicit_hs);
}

test "special hydrogens are kept" {
    var m = try parseRaw(testing.allocator, "[2H]C.[H][H].[H+].[H]*.[H-]", null);
    defer m.deinit();
    const before = m.numAtoms();
    try removeHs(&m);
    try testing.expectEqual(before, m.numAtoms());
}

test "two hydrogens on a double bond end leave no stereo" {
    var m = try parseRaw(testing.allocator, "[H]/C([H])=C/F", null);
    defer m.deinit();
    @import("stereo.zig").assignBondStereoFromDirections(&m);
    try removeHs(&m);
    try testing.expectEqual(@as(u32, 3), m.numAtoms());
    try testing.expectEqual(mol_mod.BondStereo.none, m.bonds.items[0].stereo);
}

test "a hydrogen reference next to a spelled-out implicit hydrogen leaves no stereo" {
    const root = @import("root.zig");
    // The S gets an implicit hydrogen that is written as [SH]: two
    // hydrogens on the end, read either way.
    const cases = [_][2][]const u8{
        .{ "[H]/S=C(/C)\\N", "CC(N)=[SH2]" },
        .{ "[H]/[SH]=C(/C)N", "CC(N)=[SH2]" },
        // An end at its default valence keeps its implicit hydrogen
        // implicit in the text, and the mark as before.
        .{ "[H]/C=C/F", "[H]/C=C/F" },
        .{ "[H]/N=C(\\N)C", "[H]/N=C(/C)N" },
    };
    for (cases) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case[0]});
        var m = try root.parseSmiles(testing.allocator, case[0], .{});
        defer m.deinit();
        const out = try root.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(case[1], out);
        var again = try root.parseSmiles(testing.allocator, out, .{});
        defer again.deinit();
        const twice = try root.writeSmiles(testing.allocator, &again, .{});
        defer testing.allocator.free(twice);
        try testing.expectEqualStrings(out, twice);
    }
}

test "chirality survives hydrogen removal" {
    var a = try parseRaw(testing.allocator, "F[C@]([H])(Cl)Br", null);
    defer a.deinit();
    try removeHs(&a);
    var b = try parseRaw(testing.allocator, "F[C@H](Cl)Br", null);
    defer b.deinit();
    try testing.expectEqual(b.atoms.items[1].chiral_tag, a.atoms.items[1].chiral_tag);

    var c = try parseRaw(testing.allocator, "F[C@](Cl)(Br)[H]", null);
    defer c.deinit();
    try removeHs(&c);
    // Moving H from second to last place is an even permutation.
    var d = try parseRaw(testing.allocator, "F[C@H](Cl)Br", null);
    defer d.deinit();
    try testing.expectEqual(d.atoms.items[1].chiral_tag, c.atoms.items[1].chiral_tag);
}

test "coordinates follow the remaining atoms" {
    var m = try parseRaw(testing.allocator, "[H]C([H])([H])O[H]", null);
    defer m.deinit();
    try m.setCoords(&.{ .{ 9, 0, 0 }, .{ 1, 0, 0 }, .{ 9, 1, 0 }, .{ 9, 2, 0 }, .{ 2, 0, 0 }, .{ 9, 3, 0 } }, false);
    try removeHs(&m);
    try testing.expectEqualSlices(mol_mod.Coord, &.{ .{ 1, 0, 0 }, .{ 2, 0, 0 } }, m.coords.?);
}
