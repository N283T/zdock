//! Stereochemistry from and to coordinates.
//!
//! Reading: tetrahedral chirality from the wedge bonds of a 2D depiction or
//! from a 3D geometry, and cis/trans double bonds from the positions of their
//! substituents. Writing: wedge bonds that express the chiral tags in a given
//! 2D depiction.
//!
//! The functions here only translate geometry into `Atom.chiral_tag` and
//! `Bond.stereo`. Whether a mark means anything (a carbon with two methyl
//! groups, a double bond in a small ring) is left to `stereo.cleanup`, as on
//! the SMILES path.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const allene = @import("allene.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const ChiralTag = mol_mod.ChiralTag;
const Coord = mol_mod.Coord;

/// Stereo mark drawn on a bond.
///
/// On a single bond `up` is a solid wedge and `down` a hashed one, with the
/// narrow end at the bond's first atom, which is the atom the mark says
/// something about; `either` is a wavy bond. On a double bond `either` means
/// the drawn cis/trans geometry is not to be taken literally.
pub const Wedge = enum(u2) { none, up, down, either };

fn sub(a: Coord, b: Coord) Coord {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Coord, b: Coord) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn cross(a: Coord, b: Coord) Coord {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn lengthSq(a: Coord) f64 {
    return dot(a, a);
}

fn normalized(a: Coord) Coord {
    const len = @sqrt(lengthSq(a));
    if (len == 0) return a;
    return .{ a[0] / len, a[1] / len, a[2] / len };
}

fn flat(a: Coord) Coord {
    return .{ a[0], a[1], 0 };
}

/// The atom at the narrow end of a wedge. `reversed` marks bonds that are
/// drawn from `end` to `begin`.
fn narrowEnd(mol: *const Mol, reversed: ?[]const bool, bond: BondIdx) AtomIdx {
    const b = mol.bonds.items[bond];
    if (reversed) |r| {
        if (r[bond]) return b.end;
    }
    return b.begin;
}

fn hasWavyBond(mol: *const Mol, wedges: []const Wedge, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        if (wedges[bi] == .either and b.order == .single and b.begin == atom) return true;
    }
    return false;
}

/// Chirality of the atom at the narrow end of wedge bond `ref`, from a 2D
/// depiction. Returns null when the drawing does not determine it.
///
/// This is RDKit's `atomChiralTypeFromBondDirPseudo3D`, kept step for step
/// including its tolerances: wedged bonds get a small out-of-plane
/// displacement and the sign of a chiral volume decides, with special cases
/// for the drawing styles that show up in practice (T-shaped centres, two
/// collinear bonds, sugar-style opposite wedges). Staying with one set of
/// rules matters more here than their elegance: drawings are ambiguous and
/// two readers that disagree on a corner case produce different molecules.
fn tagFromWedge(
    mol: *const Mol,
    coords: []const Coord,
    wedges: []const Wedge,
    reversed: ?[]const bool,
    ref: BondIdx,
) ?ChiralTag {
    const coord_zero_tol = 1e-4;
    const zero_tol = 1e-3;
    // Just under 178 degrees between two bonds: a T-shaped centre.
    const t_shape_tol = 0.00031;
    const pseudo_3d_offset = 0.1;
    // The volume a T-shaped arrangement of just over 178 degrees gives.
    const volume_tol = 0.00174;

    std.debug.assert(wedges[ref] == .up or wedges[ref] == .down);
    const atom = narrowEnd(mol, reversed, ref);
    const bonds = mol.bondsOf(atom);
    const n = bonds.len;
    if (n < 3 or n > 4) return null;

    const center = flat(coords[atom]);
    // The out-of-plane offset scales with the wedged bond so that it neither
    // vanishes nor dominates in depictions with unusual bond lengths.
    var offset: f64 = pseudo_3d_offset;
    const ref_length = @sqrt(lengthSq(sub(center, coords[mol.neighbor(atom, ref)])));
    if (ref_length != 0) offset *= ref_length;

    var v: [4]Coord = undefined;
    var ref_idx: usize = 0;
    var all_single = true;
    for (bonds, 0..) |bi, i| {
        var p = flat(coords[mol.neighbor(atom, bi)]);
        const w = wedges[bi];
        if ((w == .up or w == .down) and narrowEnd(mol, reversed, bi) == atom) {
            p[2] = if (w == .up) offset else -offset;
        }
        if (bi == ref) {
            ref_idx = i;
        } else if (lengthSq(sub(center, p)) < zero_tol) {
            // A neighbour drawn on top of the centre. Checked after the
            // displacement: a wedged bond may point straight at the viewer.
            return null;
        }
        // A dative bond occupies a coordination site like a single bond.
        const order = mol.bonds.items[bi].order;
        if (order != .single and order != .dative) all_single = false;
        v[i] = normalized(sub(p, center));
    }

    for (0..n) |i| {
        for (0..i) |j| {
            if (lengthSq(sub(v[i], v[j])) < zero_tol) return null;
        }
    }

    // Wedges at unsaturated atoms mean something only for P and S.
    const atomic_num = mol.atoms.items[atom].atomic_num;
    if (!all_single and atomic_num != 15 and atomic_num != 16) return null;

    // `order` is rearranged until it lists the wedged bond first and the
    // others in rotation order; `prefactor` tracks the parity of that
    // rearrangement relative to the bond list the tag refers to.
    var order = [4]usize{ 0, 1, 2, 3 };
    var prefactor: f64 = 1;
    if (ref_idx != 0) {
        std.mem.swap(usize, &order[0], &order[ref_idx]);
        prefactor = -1;
    }

    // Bonds 1 and 2 collinear, but not with the wedged bond: treat one of
    // them as wedged the other way.
    if (n > 3 and
        lengthSq(cross(v[order[1]], v[order[2]])) < 10 * zero_tol and
        lengthSq(cross(v[order[1]], v[order[0]])) > 10 * zero_tol)
    {
        v[order[1]][2] = -v[order[0]][2];
    }

    if (n == 3) {
        const cp01 = cross(v[order[0]], v[order[1]]);
        const cp02 = cross(v[order[0]], v[order[2]]);
        const dp01 = dot(v[order[0]], v[order[1]]);
        const dp02 = dot(v[order[0]], v[order[2]]);
        const needs_swap = blk: {
            if (@abs(dp01) - 1 > -zero_tol) break :blk cp02[2] < 0;
            if (@abs(dp02) - 1 > -zero_tol and cp01[2] < 0) break :blk true;
            if (cp01[2] * cp02[2] < -zero_tol) break :blk cp01[2] < cp02[2];
            if (dp01 * dp02 < -zero_tol) break :blk dp01 < dp02;
            break :blk @abs(dp01) > @abs(dp02);
        };
        if (needs_swap) {
            std.mem.swap(usize, &order[1], &order[2]);
            prefactor = -prefactor;
        }
    } else {
        // Sort bonds 1 to 3 by their angle to the wedged bond.
        const Key = struct {
            sign: f64,
            proj: f64,
            idx: usize,

            fn greater(_: void, a: @This(), b: @This()) bool {
                if (a.sign != b.sign) return a.sign > b.sign;
                if (a.proj != b.proj) return a.proj > b.proj;
                return a.idx > b.idx;
            }
        };
        var keys: [3]Key = undefined;
        for (1..4) |i| {
            const sign: f64 = if (cross(v[order[0]], v[order[i]])[2] < -zero_tol) -1 else 1;
            keys[i - 1] = .{ .sign = sign, .proj = sign * dot(v[order[0]], v[order[i]]), .idx = order[i] };
        }
        std.mem.sort(Key, &keys, {}, Key.greater);
        var n_changed: usize = 0;
        for (1..4) |i| {
            if (order[i] != keys[i - 1].idx) {
                order[i] = keys[i - 1].idx;
                n_changed += 1;
            }
        }
        // Two moved entries are a swap; three are a rotation, which is even.
        if (n_changed == 2) prefactor = -prefactor;
    }

    // Opposing bonds with opposite wedging contradict each other, except for
    // adjacent substituents in sugar-style drawings.
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (v[order[i]][2] * v[order[j]][2] >= -zero_tol) continue;
            if (lengthSq(cross(v[order[i]], v[order[j]])) >= 0.01) continue;
            if (n == 4 and @abs(dot(v[order[i]], v[order[j]]) + 1) < zero_tol and
                (j - i == 1 or (i == 0 and j == 3)))
            {
                v[order[j]][2] = 0;
                continue;
            }
            return null;
        }
    }

    // Three neighbours, two of them wedged in opposite directions on the
    // same side of the flat one (ST-1.2.10 in the IUPAC recommendations).
    if (n == 3) {
        const v0 = v[order[0]];
        const v1 = v[order[1]];
        const v2 = v[order[2]];
        var conflict = false;
        if (v1[2] * v0[2] < -coord_zero_tol and @abs(v2[2]) < coord_zero_tol) {
            conflict = cross(v2, v0)[2] * cross(v2, v1)[2] < -1e-4;
        } else if (v2[2] * v0[2] < -coord_zero_tol and @abs(v1[2]) < coord_zero_tol) {
            conflict = cross(v1, v0)[2] * cross(v1, v2)[2] < -coord_zero_tol;
        }
        if (conflict) return null;
    }

    var bv1 = flat(v[order[1]]);
    var bv2 = flat(v[order[2]]);
    var crossp1 = cross(bv1, bv2);
    if (n == 3) {
        if (lengthSq(crossp1) < t_shape_tol) {
            // T-shaped: the two collinear bonds are taken to point away
            // from the wedged one. Not a recommended drawing, but common in
            // fused ring systems.
            bv1[2] = -v[order[0]][2];
            bv2[2] = -v[order[0]][2];
            crossp1 = cross(bv1, bv2);
        }
    } else if (lengthSq(crossp1) < 10 * zero_tol) {
        if (@abs(v[order[3]][2]) < coord_zero_tol) v[order[3]][2] = -v[order[0]][2];
    }

    var vol = dot(crossp1, v[order[0]]);
    if (n == 4) {
        const dotp1 = dot(v[order[1]], v[order[2]]);
        const crossp2 = cross(bv1, flat(v[order[3]]));
        const dotp2 = dot(v[order[1]], v[order[3]]);
        const vol2 = dot(crossp2, v[order[0]]);
        if (@abs(vol) < zero_tol) {
            if (@abs(vol2) < zero_tol) return null;
            vol = vol2;
            prefactor = -prefactor;
        } else if (vol * vol2 > 0 and @abs(vol2) > volume_tol and dotp1 < dotp2) {
            // Both agree; prefer the pair of bonds that is further apart.
            vol = vol2;
            prefactor = -prefactor;
        } else if (@abs(vol) < volume_tol and @abs(vol2) > volume_tol) {
            if (vol * vol2 < 0) prefactor = -prefactor;
            vol = vol2;
        }
    }
    vol *= prefactor;
    if (vol > volume_tol) return .ccw;
    if (vol < -volume_tol) return .cw;
    return null;
}

/// Assigns chiral tags from the wedge bonds of a 2D depiction. An atom with
/// a wavy bond gets none. The molecule must have coordinates.
pub fn assignChiralTagsFromWedges(allocator: Allocator, mol: *Mol, wedges: []const Wedge) Allocator.Error!void {
    const coords = mol.coords.?;
    const settled = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(settled);
    @memset(settled, false);
    for (mol.bonds.items, wedges, 0..) |b, w, i| {
        switch (w) {
            .none => {},
            .either => if (b.order == .single) {
                mol.atoms.items[b.begin].chiral_tag = .none;
                settled[b.begin] = true;
            },
            .up, .down => {
                if (settled[b.begin]) continue;
                // If this wedge leaves the centre undetermined, another one
                // at the same atom may still settle it.
                const tag = tagFromWedge(mol, coords, wedges, null, @intCast(i)) orelse continue;
                mol.atoms.items[b.begin].chiral_tag = tag;
                settled[b.begin] = true;
            },
        }
    }
    for (0..mol.numAtoms()) |i| {
        if (mol.degree(@intCast(i)) != 2) continue;
        const axis = allene.find(mol, @intCast(i)) orelse continue;
        if (hasWavyBond(mol, wedges, axis.ends[0]) or hasWavyBond(mol, wedges, axis.ends[1])) {
            mol.atoms.items[i].chiral_tag = .none;
        } else if (alleneTagFromWedges(mol, coords, wedges, null, axis)) |tag| {
            mol.atoms.items[i].chiral_tag = tag;
        }
    }
}

/// Configuration of an allene from wedges on the substituent bonds of its
/// terminals (narrow end at the terminal) in a 2D depiction: each wedged
/// substituent is lifted out of the plane, and the positions are read as in
/// 3D. Null without a wedge, with a wavy bond at a terminal, or when the
/// drawing does not decide. RDKit reads no allene stereo; this is the
/// convention of CDK and ChemDraw.
fn alleneTagFromWedges(mol: *const Mol, coords: []const Coord, wedges: []const Wedge, reversed: ?[]const bool, axis: allene.Axis) ?ChiralTag {
    var pos: [4]Coord = undefined;
    var ends: [2]Coord = undefined;
    var any = false;
    for (0..2) |e| {
        const end = axis.ends[e];
        if (hasWavyBond(mol, wedges, end)) return null;
        ends[e] = flat(coords[end]);
        for (0..2) |k| {
            const r = axis.refs[2 * e + k];
            if (r == allene.implicit) {
                pos[2 * e + k] = ends[e];
                continue;
            }
            var p = flat(coords[r]);
            const bi = mol.bondBetween(end, r).?;
            const w = wedges[bi];
            if ((w == .up or w == .down) and narrowEnd(mol, reversed, bi) == end) {
                const len = @sqrt(lengthSq(sub(p, ends[e])));
                p[2] = (if (w == .up) len else -len) * 0.5;
                any = true;
            }
            pos[2 * e + k] = p;
        }
    }
    if (!any) return null;
    return tagFromRefPositions(axis, pos, ends);
}

/// `allene.tagFromPositions` for positions given per reference.
fn tagFromRefPositions(axis: allene.Axis, pos: [4]Coord, ends: [2]Coord) ?ChiralTag {
    // Atom numbers 0 to 5 stand for the references and the terminals.
    var local = axis;
    local.ends = .{ 4, 5 };
    var table: [6]Coord = undefined;
    for (0..4) |k| {
        local.refs[k] = if (axis.refs[k] == allene.implicit) allene.implicit else @intCast(k);
        table[k] = pos[k];
    }
    table[4] = ends[0];
    table[5] = ends[1];
    return allene.tagFromPositions(local, &table);
}

/// Whether two neighbours of `atom` are bonded to each other.
fn inThreeRing(mol: *const Mol, atom: AtomIdx) bool {
    const bonds = mol.bondsOf(atom);
    for (bonds, 0..) |b1, i| {
        for (bonds[i + 1 ..]) |b2| {
            if (mol.bondBetween(mol.neighbor(atom, b1), mol.neighbor(atom, b2)) != null) return true;
        }
    }
    return false;
}

/// Assigns chiral tags from a 3D geometry, by the sign of the volume spanned
/// by the bonds of each atom. Valences must be current (`valence.update`).
///
/// Atoms with three or four neighbours in total are looked at, and
/// `stereo.cleanup` decides afterwards which of them can be stereocentres.
/// Two kinds of atom are left out because their geometry says nothing about
/// configuration:
///
/// - three-coordinate nitrogen outside three-membered rings, which is
///   pyramidal in any 3D structure but inverts freely, or sits at a
///   bridgehead where the ring system leaves it no choice (InChI draws the
///   same line; RDKit reads no nitrogen lone-pair centre from 3D at all);
/// - four-coordinate metals that are closer to square planar than to
///   tetrahedral.
///
/// RDKit skips every three-coordinate atom except S and Se here, so that a
/// phosphine is chiral when read from a wedged 2D drawing but not from 3D
/// coordinates; zchem reads P and As from both.
///
/// Before that, as in RDKit's `assignChiralTypesFrom3D`, an atom from
/// phosphorus on with three to six neighbours (at most six with hydrogens)
/// gets a non-tetrahedral mark when two of its neighbours are on opposite
/// sides (`nontetrahedral.fromPositions`): T-shapes, see-saws, square
/// planar, trigonal bipyramidal, square pyramidal and octahedral centres.
pub fn assignChiralTagsFrom3D(mol: *Mol, wedges: ?[]const Wedge) void {
    // Below this volume (in cubic angstroms) the atom is treated as planar.
    const zero_volume_tol = 0.1;
    // Cosine of the widest angle a tetrahedral metal centre is allowed:
    // about 135 degrees, halfway between tetrahedral and trans ligands.
    const max_ligand_cos = -0.7;
    const coords = mol.coords.?;
    for (mol.atoms.items, 0..) |*a, i| {
        const atom: AtomIdx = @intCast(i);
        a.chiral_tag = .none;
        a.nontet = .none;
        const bonds = mol.bondsOf(atom);
        const total = bonds.len + a.totalHs();
        if (bonds.len == 2) {
            const axis = allene.find(mol, atom) orelse continue;
            if (wedges) |w| {
                if (hasWavyBond(mol, w, axis.ends[0]) or hasWavyBond(mol, w, axis.ends[1])) continue;
            }
            a.chiral_tag = allene.tagFromPositions(axis, coords) orelse .none;
            continue;
        }
        if (bonds.len >= 3 and total <= 6 and nonzeroDegree(mol, atom) >= 3) {
            const wavy = if (wedges) |w| hasWavyBond(mol, w, atom) else false;
            if (!wavy) {
                if (nontetrahedral.fromPositions(mol, coords, atom)) |s| {
                    a.nontet = s;
                    continue;
                }
            }
        }
        if (bonds.len < 3 or total > 4) continue;
        if (a.atomic_num == 7 and total == 3 and !inThreeRing(mol, atom)) continue;
        if (wedges) |w| {
            if (hasWavyBond(mol, w, atom)) continue;
        }
        if (bonds.len == 4 and element.isMetal(a.atomic_num)) {
            var planar = false;
            for (bonds, 0..) |b1, k| {
                const u = normalized(sub(coords[mol.neighbor(atom, b1)], coords[atom]));
                for (bonds[k + 1 ..]) |b2| {
                    const w = normalized(sub(coords[mol.neighbor(atom, b2)], coords[atom]));
                    planar = planar or dot(u, w) < max_ligand_cos;
                }
            }
            if (planar) continue;
        }

        const p0 = coords[atom];
        const v1 = sub(coords[mol.neighbor(atom, bonds[0])], p0);
        const v2 = sub(coords[mol.neighbor(atom, bonds[1])], p0);
        const v3 = sub(coords[mol.neighbor(atom, bonds[2])], p0);
        var vol = dot(v1, cross(v2, v3));
        if (@abs(vol) <= zero_volume_tol and bonds.len == 4) {
            // The first three neighbours lie in a plane with the atom; the
            // fourth is then on the opposite side from where the third
            // would be.
            const v4 = sub(coords[mol.neighbor(atom, bonds[3])], p0);
            vol = -dot(v1, cross(v2, v4));
        }
        if (vol > zero_volume_tol) {
            a.chiral_tag = .ccw;
        } else if (vol < -zero_volume_tol) {
            a.chiral_tag = .cw;
        }
    }
}

/// Number of bonds of `atom` other than zero-order ones (RDKit's
/// `getAtomNonzeroDegree`).
fn nonzeroDegree(mol: *const Mol, atom: AtomIdx) usize {
    var n: usize = 0;
    for (mol.bondsOf(atom)) |bi| n += @intFromBool(mol.bonds.items[bi].order != .zero);
    return n;
}

/// Whether `atom` has the right coordination for one end of an
/// atropisomeric bond: two or three neighbours, hydrogens included.
fn atropEndOk(mol: *const Mol, atom: AtomIdx) bool {
    const total = mol.degree(atom) + mol.atoms.items[atom].totalHs();
    return total >= 2 and total <= 3;
}

/// Lift of end `k`'s reference substituent from the wedges at that end
/// (narrow end at the bond atom): +1, -1 or 0; null for contradicting
/// marks or a wavy bond (RDKit's `getBondDir`).
fn atropLift(mol: *const Mol, wedges: []const Wedge, atom: AtomIdx, e: atrop.Ends, k: usize) ?f64 {
    var lift: f64 = 0;
    var subs: [2]AtomIdx = undefined;
    subs[0] = e.ref(k);
    var n: usize = 1;
    if (e.second(k)) |s| {
        subs[1] = s;
        n = 2;
    }
    for (subs[0..n], 0..) |s, j| {
        const bi = mol.bondBetween(atom, s).?;
        const w = wedges[bi];
        if (w == .either) return null;
        // Deliberately not RDKit: its `getBondDir` also takes a wedge whose
        // narrow end is at the substituent; here it must be at `atom`.
        if (w == .none or mol.bonds.items[bi].begin != atom) continue;
        var l: f64 = if (w == .up) 1 else -1;
        if (j == 1) l = -l;
        if (lift != 0 and lift != l) return null;
        lift = l;
    }
    return lift;
}

/// Sets atropisomer marks from the drawing or the geometry, on single bonds
/// next to a wedge or hash whose narrow end is at one of their atoms (the
/// bonds RDKit's `detectAtropisomerChirality` tries). In 2D the wedged
/// substituents are lifted out of the plane; in 3D the wedge is only a
/// marker and the positions decide. Valences must be current. Whether the
/// bond can be an atropisomer at all is left to `stereo.cleanup`.
pub fn assignAtropisomers(mol: *Mol, wedges: []const Wedge) void {
    const coords = mol.coords orelse return;
    for (mol.bonds.items) |*b| b.atrop = .none;
    for (mol.bonds.items, wedges, 0..) |wb, w, wbi| {
        if (w != .up and w != .down) continue;
        if (wb.order != .single and wb.order != .aromatic) continue;
        const atom = wb.begin;
        for (mol.bondsOf(atom)) |bi| {
            if (bi == wbi) continue;
            const b = mol.bonds.items[bi];
            if (b.atrop != .none or !atrop.isCandidateShape(mol, bi)) continue;
            if (!atropEndOk(mol, b.begin) or !atropEndOk(mol, b.end)) continue;
            const e = atrop.ends(mol, bi).?;
            var lifts: [2]f64 = .{ 0, 0 };
            if (!mol.coords_3d) {
                for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
                    lifts[k] = atropLift(mol, wedges, end, e, k) orelse break;
                } else {
                    if (lifts[0] == 0 and lifts[1] == 0) continue;
                    mol.bonds.items[bi].atrop = atrop.fromPositions(mol, bi, coords, lifts) orelse .none;
                    continue;
                }
                continue;
            }
            var wavy = false;
            for ([2]AtomIdx{ b.begin, b.end }) |end| wavy = wavy or hasWavyBond(mol, wedges, end);
            if (wavy) continue;
            mol.bonds.items[bi].atrop = atrop.fromPositions(mol, bi, coords, lifts) orelse .none;
        }
    }
}

/// Whether `v1` and `v2` point in opposite directions to within two degrees.
/// Zero-length vectors count as linear.
fn isLinear(v1: Coord, v2: Coord) bool {
    const cos178 = -0.999388;
    const lsq = lengthSq(v1) * lengthSq(v2);
    if (lsq < 1.0e-6) return true;
    return dot(v1, v2) < cos178 * @sqrt(lsq);
}

/// An ordinary hydrogen atom, one that reading folds into a hydrogen count.
fn isPlainHydrogen(mol: *const Mol, atom: AtomIdx) bool {
    const a = mol.atoms.items[atom];
    return a.atomic_num == 1 and a.isotope == 0 and a.formal_charge == 0 and mol.degree(atom) == 1;
}

/// A substituent of `atom` whose position defines the geometry of double
/// bond `skip`: on a single or aromatic bond, and not in line with the
/// double bond. Null also when the end carries two hydrogens, drawn or
/// implied, since then there is nothing to tell apart; a drawn hydrogen is
/// otherwise only used when it is the sole substituent (an imine N-H).
fn stereoSubstituent(mol: *const Mol, coords: []const Coord, atom: AtomIdx, skip: BondIdx) ?AtomIdx {
    const other = mol.neighbor(atom, skip);
    const axis = sub(coords[other], coords[atom]);
    var n_hydrogens: usize = mol.atoms.items[atom].totalHs();
    var hydrogen: ?AtomIdx = null;
    var heavy: ?AtomIdx = null;
    for (mol.bondsOf(atom)) |bi| {
        if (bi == skip) continue;
        const b = mol.bonds.items[bi];
        const nbr = b.other(atom);
        const plain_h = isPlainHydrogen(mol, nbr);
        if (plain_h) n_hydrogens += 1;
        if (b.order != .single and b.order != .aromatic) continue;
        if (isLinear(sub(coords[nbr], coords[atom]), axis)) continue;
        if (plain_h) {
            if (hydrogen == null) hydrogen = nbr;
        } else if (heavy == null) heavy = nbr;
    }
    if (n_hydrogens >= 2) return null;
    return heavy orelse hydrogen;
}

/// The geometry the coordinates show for double bond `bi`, with the
/// substituents it was measured on.
fn bondGeometry(mol: *const Mol, coords: []const Coord, wedges: ?[]const Wedge, bi: BondIdx) ?struct { stereo: mol_mod.BondStereo, atoms: [2]AtomIdx } {
    const b = mol.bonds.items[bi];
    if (b.order != .double) return null;
    const deg_a = mol.degree(b.begin);
    const deg_b = mol.degree(b.end);
    if (deg_a < 2 or deg_a > 3 or deg_b < 2 or deg_b > 3) return null;
    if (wedges) |w| {
        if (w[bi] == .either or hasWavyBond(mol, w, b.begin) or hasWavyBond(mol, w, b.end)) return null;
    }
    const x = stereoSubstituent(mol, coords, b.begin, bi) orelse return null;
    const y = stereoSubstituent(mol, coords, b.end, bi) orelse return null;

    // Compare the parts of the two substituent bonds that are perpendicular
    // to the double bond: on the same side means cis. This is the sign of
    // the cosine of the dihedral angle, and works in 2D and 3D alike.
    const pa = coords[b.begin];
    const pb = coords[b.end];
    const axis = normalized(sub(pb, pa));
    const u = sub(coords[x], pa);
    const w = sub(coords[y], pb);
    const du = dot(u, axis);
    const dw = dot(w, axis);
    const u_perp = Coord{ u[0] - du * axis[0], u[1] - du * axis[1], u[2] - du * axis[2] };
    const w_perp = Coord{ w[0] - dw * axis[0], w[1] - dw * axis[1], w[2] - dw * axis[2] };
    return .{ .stereo = if (dot(u_perp, w_perp) > 0) .cis else .trans, .atoms = .{ x, y } };
}

/// Assigns cis/trans marks to double bonds from the atom positions. Bonds
/// marked `either`, and bonds next to a wavy bond, are left unspecified.
/// Valences must be current (`valence.update`).
pub fn assignBondStereoFromCoords(mol: *Mol, wedges: ?[]const Wedge) void {
    const coords = mol.coords.?;
    for (mol.bonds.items, 0..) |*b, i| {
        b.stereo = .none;
        const g = bondGeometry(mol, coords, wedges, @intCast(i)) orelse continue;
        b.stereo = g.stereo;
        b.stereo_atoms = g.atoms;
    }
}

/// Sets `Bond.stereo` on every double bond to the geometry the coordinates
/// show, without touching bonds that already have a mark. Returns whether
/// anything was set. Used to find out which unmarked bonds would be read as
/// stereo bonds.
pub fn fillBondStereoFromCoords(mol: *Mol) bool {
    const coords = mol.coords.?;
    var any = false;
    for (mol.bonds.items, 0..) |*b, i| {
        if (b.stereo != .none) continue;
        const g = bondGeometry(mol, coords, null, @intCast(i)) orelse continue;
        b.stereo = g.stereo;
        b.stereo_atoms = g.atoms;
        any = true;
    }
    return any;
}

/// Chooses wedge bonds that express the chiral tags in the molecule's 2D
/// depiction. `wedges` receives one mark per bond; `reversed` is set for
/// bonds that have to be written from `end` to `begin` to put the centre at
/// the narrow end. Returns the number of centres that could not be
/// expressed (a neighbour drawn on top of another, no single bond left).
///
/// Each candidate bond is tried as a solid wedge and read back with the same
/// rules the reader uses, so what is written is what will be read.
pub fn wedgesFromChiralTags(mol: *Mol, wedges: []Wedge, reversed: []bool) Allocator.Error!usize {
    const coords = mol.coords.?;
    const info = try mol.ringInfo();
    var failed: usize = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.chiral_tag == .none) continue;
        const atom: AtomIdx = @intCast(i);
        const bonds = mol.bondsOf(atom);
        if (bonds.len == 2) {
            if (allene.find(mol, atom)) |axis| {
                if (!wedgeAllene(mol, coords, info, wedges, reversed, axis)) failed += 1;
                continue;
            }
        }
        if (bonds.len < 3 or bonds.len > 4) {
            failed += 1;
            continue;
        }

        const Candidate = struct { bond: BondIdx, cost: u32 };
        var candidates: [4]Candidate = undefined;
        var n: usize = 0;
        for (bonds) |bi| {
            const b = mol.bonds.items[bi];
            if (b.order != .single or wedges[bi] != .none) continue;
            const nbr_idx = b.other(atom);
            const nbr = mol.atoms.items[nbr_idx];
            // A wedge is clearest on a bond that says nothing else: towards
            // a terminal atom, outside rings, away from other stereo.
            var cost: u32 = 10 * mol.degree(nbr_idx);
            if (nbr.atomic_num == 1) cost = 0;
            if (nbr.chiral_tag != .none) cost += 1000;
            if (info.isBondInRing(bi)) cost += 100;
            for (mol.bondsOf(nbr_idx)) |nb| {
                if (mol.bonds.items[nb].stereo != .none) cost += 50;
            }
            candidates[n] = .{ .bond = bi, .cost = cost };
            n += 1;
        }
        std.mem.sort(Candidate, candidates[0..n], {}, struct {
            fn less(_: void, x: Candidate, y: Candidate) bool {
                return x.cost < y.cost;
            }
        }.less);

        var done = false;
        for (candidates[0..n]) |c| {
            const was_reversed = reversed[c.bond];
            reversed[c.bond] = mol.bonds.items[c.bond].begin != atom;
            wedges[c.bond] = .up;
            if (tagFromWedge(mol, coords, wedges, reversed, c.bond)) |tag| {
                if (tag != a.chiral_tag) wedges[c.bond] = .down;
                done = true;
                break;
            }
            wedges[c.bond] = .none;
            reversed[c.bond] = was_reversed;
        }
        if (!done) failed += 1;
    }
    return failed;
}

/// A wedge for an atropisomer: on bond `bond`, narrow end at `end`, the
/// `end_index`-th end (0 is `begin`) of the marked bond, on its substituent
/// `sub_index` (0 is the reference).
pub const AtropWedge = struct { bond: BondIdx, end: AtomIdx, end_index: u8, sub_index: u8, cost: u32, tie: u64 = 0 };

/// Bonds a wedge for atropisomer bond `bi` can go on, cheapest first: the
/// substituent bonds of its two atoms that are single (or aromatic, unless
/// `single_only`) and not yet marked. A wedge also makes every other single
/// bond at its narrow end a candidate for RDKit (and for zchem's reader),
/// so ends where that would add a bond between two unsaturated atoms (the
/// C-N bond of an anilide) come last. `rank`, when given, breaks ties by
/// the rank of the narrow end and then of the substituent (canonical
/// output); otherwise ties keep bond-list order.
pub fn atropWedgeCandidates(mol: *const Mol, wedges: []const Wedge, bi: BondIdx, single_only: bool, rank: ?[]const u32, out: *[4]AtropWedge) usize {
    const b = mol.bonds.items[bi];
    const e = atrop.ends(mol, bi) orelse return 0;
    var n: usize = 0;
    for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
        for (0..e.count[k]) |j| {
            const s = e.subs[k][j];
            const sb = mol.bondBetween(end, s).?;
            const order = mol.bonds.items[sb].order;
            if (wedges[sb] != .none or mol.bonds.items[sb].atrop != .none) continue;
            if (order != .single and (single_only or order != .aromatic)) continue;
            var cost: u32 = 0;
            for (mol.bondsOf(end)) |obi| {
                if (obi == bi or obi == sb) continue;
                const ob = mol.bonds.items[obi];
                if (ob.order == .single and !ob.is_aromatic and isUnsaturated(mol, ob.other(end))) cost += 1000;
                if (ob.atrop != .none) cost += 100;
            }
            if (mol.atoms.items[s].chiral_tag != .none) cost += 50;
            // RDKit's `getBondDir` also takes a wedge whose narrow end is
            // at the far atom: one on a bond to an end of another marked
            // bond (the middle ring of a terphenyl) would change RDKit's
            // reading of that bond too.
            for (mol.bondsOf(s)) |obi| {
                if (obi != sb and mol.bonds.items[obi].atrop != .none) cost += 200;
            }
            cost += 10 * mol.degree(s);
            out[n] = .{ .bond = sb, .end = end, .end_index = @intCast(k), .sub_index = @intCast(j), .cost = cost, .tie = 0 };
            if (rank) |r| out[n].tie = @as(u64, r[end]) << 32 | r[s];
            n += 1;
        }
    }
    std.mem.sort(AtropWedge, out[0..n], {}, struct {
        fn less(_: void, x: AtropWedge, y: AtropWedge) bool {
            if (x.cost != y.cost) return x.cost < y.cost;
            return x.tie < y.tie;
        }
    }.less);
    return n;
}

/// Chooses one wedge per atropisomer bond that the reader turns back into
/// its mark: in 2D read back with the same rules as `assignAtropisomers`;
/// in 3D any wedge marks the bond (the geometry decides), and the one
/// chosen is checked against the geometry. `wedges` and `reversed` are as
/// for `wedgesFromChiralTags`; `single_only` keeps wedges off aromatic
/// bonds (Molfiles write a Kekule structure, where a wedge on a double
/// bond would not be read). `rank`, when given, makes the choice
/// independent of the atom order: the bonds are taken by the ranks of
/// their atoms and ties broken by rank (`atropWedgeCandidates`). Returns
/// the number of marks not expressed.
pub fn wedgesFromAtropisomers(mol: *const Mol, wedges: []Wedge, reversed: []bool, single_only: bool, rank: ?[]const u32) usize {
    const coords = mol.coords orelse return 0;
    var failed: usize = 0;
    var last: ?u64 = null;
    var i: usize = 0;
    while (true) : (i += 1) {
        // Without ranks, bond index order; with them, the order of the
        // (lower, higher) ranks of the bonds' atoms.
        if (rank) |r| {
            var best: ?u64 = null;
            for (mol.bonds.items, 0..) |b, k| {
                if (b.atrop == .none) continue;
                const key = atropKey(r, b);
                if (last != null and key <= last.?) continue;
                if (best == null or key < best.?) {
                    best = key;
                    i = k;
                }
            }
            last = best orelse break;
        } else {
            if (i >= mol.numBonds()) break;
            if (mol.bonds.items[i].atrop == .none) continue;
        }
        const b = mol.bonds.items[i];
        const bi: BondIdx = @intCast(i);
        var cands: [4]AtropWedge = undefined;
        const n = atropWedgeCandidates(mol, wedges, bi, single_only, rank, &cands);
        var done = false;
        if (mol.coords_3d) {
            if (n > 0 and atrop.fromPositions(mol, bi, coords, .{ 0, 0 }) == b.atrop) {
                const c = cands[0];
                reversed[c.bond] = mol.bonds.items[c.bond].begin != c.end;
                wedges[c.bond] = .up;
                done = true;
            }
        } else {
            for (cands[0..n]) |c| {
                var lifts: [2]f64 = .{ 0, 0 };
                lifts[c.end_index] = if (c.sub_index == 0) 1 else -1;
                const got = atrop.fromPositions(mol, bi, coords, lifts) orelse continue;
                reversed[c.bond] = mol.bonds.items[c.bond].begin != c.end;
                wedges[c.bond] = if (got == b.atrop) .up else .down;
                done = true;
                break;
            }
        }
        if (!done) failed += 1;
    }
    return failed;
}

fn atropKey(rank: []const u32, b: mol_mod.Bond) u64 {
    const x = rank[b.begin];
    const y = rank[b.end];
    return @as(u64, @min(x, y)) << 32 | @max(x, y);
}

fn isUnsaturated(mol: *const Mol, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        if (b.is_aromatic or (b.order != .single and b.order != .dative and b.order != .zero)) return true;
    }
    return false;
}

/// Puts one wedge on a substituent bond of an allene terminal so that the
/// drawing shows the centre's tag. Returns false when no bond works.
fn wedgeAllene(mol: *const Mol, coords: []const Coord, info: *const @import("rings.zig").RingInfo, wedges: []Wedge, reversed: []bool, axis: allene.Axis) bool {
    const tag = mol.atoms.items[axis.center].chiral_tag;
    const Candidate = struct { bond: BondIdx, end: AtomIdx, cost: u32 };
    var candidates: [4]Candidate = undefined;
    var n: usize = 0;
    for (axis.refs, 0..) |r, k| {
        if (r == allene.implicit) continue;
        const end = axis.ends[k / 2];
        const bi = mol.bondBetween(end, r).?;
        if (wedges[bi] != .none) continue;
        var cost: u32 = 10 * mol.degree(r);
        if (mol.atoms.items[r].atomic_num == 1) cost = 0;
        if (mol.atoms.items[r].chiral_tag != .none) cost += 1000;
        if (info.isBondInRing(bi)) cost += 100;
        // RDKit reads a wedge at an sp2 atom as marking the single bonds
        // next to it as atropisomeric when both of their atoms are sp2:
        // keep the wedge away from a terminal whose other substituent is
        // unsaturated.
        const sibling = axis.refs[k ^ 1];
        if (sibling != allene.implicit and isUnsaturated(mol, sibling)) cost += 500;
        candidates[n] = .{ .bond = bi, .end = end, .cost = cost };
        n += 1;
    }
    std.mem.sort(Candidate, candidates[0..n], {}, struct {
        fn less(_: void, x: Candidate, y: Candidate) bool {
            return x.cost < y.cost;
        }
    }.less);
    for (candidates[0..n]) |c| {
        const was_reversed = reversed[c.bond];
        reversed[c.bond] = mol.bonds.items[c.bond].begin != c.end;
        wedges[c.bond] = .up;
        if (alleneTagFromWedges(mol, coords, wedges, reversed, axis)) |got| {
            if (got != tag) wedges[c.bond] = .down;
            return true;
        }
        wedges[c.bond] = .none;
        reversed[c.bond] = was_reversed;
    }
    return false;
}

const testing = std.testing;

/// A centre with neighbours at the given 2D positions, bonded in order, the
/// first `n_wedged` marks taken from `marks`.
fn star(positions: []const Coord, marks: []const Wedge) !Mol {
    var m = Mol.init(testing.allocator);
    errdefer m.deinit();
    const c = try m.addAtom(.{ .atomic_num = 6 });
    const elements = [_]u8{ 9, 17, 35, 53 };
    for (positions, 0..) |_, i| {
        const x = try m.addAtom(.{ .atomic_num = elements[i] });
        _ = try m.addBond(c, x, .single);
    }
    var coords: [5]Coord = undefined;
    coords[0] = .{ 0, 0, 0 };
    @memcpy(coords[1..][0..positions.len], positions);
    try m.setCoords(coords[0 .. positions.len + 1], false);
    try assignChiralTagsFromWedges(testing.allocator, &m, marks);
    return m;
}

test "wedge on a three-coordinate centre" {
    // F up, Cl right-down, Br left-down, as seen from above; the implicit
    // hydrogen points away. Looking from F, Cl -> Br -> H runs clockwise.
    const positions = [_]Coord{ .{ 0, 1, 0 }, .{ 0.87, -0.5, 0 }, .{ -0.87, -0.5, 0 } };
    var up = try star(&positions, &.{ .up, .none, .none });
    defer up.deinit();
    var down = try star(&positions, &.{ .down, .none, .none });
    defer down.deinit();
    try testing.expect(up.atoms.items[0].chiral_tag != .none);
    try testing.expectEqual(up.atoms.items[0].chiral_tag.flipped(), down.atoms.items[0].chiral_tag);

    // The wedge may be on any of the three bonds: F towards the viewer is
    // the same molecule as Cl towards the viewer with the others in place.
    var other = try star(&positions, &.{ .none, .up, .none });
    defer other.deinit();
    try testing.expectEqual(up.atoms.items[0].chiral_tag, other.atoms.items[0].chiral_tag);
}

test "wedge agrees with the 3D reading" {
    // The same centre drawn flat with a wedge, and with a real z coordinate.
    const positions = [_]Coord{ .{ 0, 1, 0 }, .{ 0.87, -0.5, 0 }, .{ -0.87, -0.5, 0 }, .{ 0.3, 0.2, 0 } };
    var drawn = try star(&positions, &.{ .none, .none, .none, .up });
    defer drawn.deinit();

    var solid = try star(&positions, &.{ .none, .none, .none, .none });
    defer solid.deinit();
    solid.coords.?[4][2] = 1.0;
    for (solid.coords.?[1..4]) |*p| p[2] = -0.3;
    solid.coords_3d = true;
    for (solid.atoms.items) |*a| a.implicit_hs = 0;
    assignChiralTagsFrom3D(&solid, null);

    try testing.expect(drawn.atoms.items[0].chiral_tag != .none);
    try testing.expectEqual(solid.atoms.items[0].chiral_tag, drawn.atoms.items[0].chiral_tag);
}

test "wavy bond and contradictions leave the centre unspecified" {
    const positions = [_]Coord{ .{ 0, 1, 0 }, .{ 0.87, -0.5, 0 }, .{ -0.87, -0.5, 0 } };
    var wavy = try star(&positions, &.{ .up, .either, .none });
    defer wavy.deinit();
    try testing.expectEqual(ChiralTag.none, wavy.atoms.items[0].chiral_tag);

    // Opposite bonds wedged in opposite directions.
    const cross_positions = [_]Coord{ .{ 0, 1, 0 }, .{ 1, 0, 0 }, .{ 0, -1, 0 }, .{ -1, 0, 0 } };
    var bad = try star(&cross_positions, &.{ .up, .none, .down, .none });
    defer bad.deinit();
    try testing.expectEqual(ChiralTag.none, bad.atoms.items[0].chiral_tag);
}

test "written wedges read back as the same tags" {
    const positions = [_]Coord{ .{ 0, 1, 0 }, .{ 0.87, -0.5, 0 }, .{ -0.87, -0.5, 0 } };
    for ([_]ChiralTag{ .ccw, .cw }) |tag| {
        var m = try star(&positions, &.{ .none, .none, .none });
        defer m.deinit();
        m.atoms.items[0].chiral_tag = tag;
        var wedges: [3]Wedge = @splat(.none);
        var reversed: [3]bool = @splat(false);
        try testing.expectEqual(@as(usize, 0), try wedgesFromChiralTags(&m, &wedges, &reversed));
        m.atoms.items[0].chiral_tag = .none;
        try assignChiralTagsFromWedges(testing.allocator, &m, &wedges);
        try testing.expectEqual(tag, m.atoms.items[0].chiral_tag);
    }
}

test "double bond geometry from coordinates" {
    // F-C=C-F with both fluorines above the bond (cis), then one below.
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    const f1 = try m.addAtom(.{ .atomic_num = 9 });
    const c1 = try m.addAtom(.{ .atomic_num = 6 });
    const c2 = try m.addAtom(.{ .atomic_num = 6 });
    const f2 = try m.addAtom(.{ .atomic_num = 9 });
    _ = try m.addBond(f1, c1, .single);
    const db = try m.addBond(c1, c2, .double);
    _ = try m.addBond(c2, f2, .single);
    try m.setCoords(&.{ .{ -0.7, 1, 0 }, .{ 0, 0, 0 }, .{ 1.3, 0, 0 }, .{ 2, 1, 0 } }, false);
    assignBondStereoFromCoords(&m, null);
    try testing.expectEqual(mol_mod.BondStereo.cis, m.bonds.items[db].stereo);
    try testing.expectEqual([2]AtomIdx{ f1, f2 }, m.bonds.items[db].stereo_atoms);

    m.coords.?[3] = .{ 2, -1, 0 };
    assignBondStereoFromCoords(&m, null);
    try testing.expectEqual(mol_mod.BondStereo.trans, m.bonds.items[db].stereo);

    // Marked as unknown, or drawn linear: no geometry.
    assignBondStereoFromCoords(&m, &.{ .none, .either, .none });
    try testing.expectEqual(mol_mod.BondStereo.none, m.bonds.items[db].stereo);
    m.coords.?[3] = .{ 2.6, 0, 0 };
    assignBondStereoFromCoords(&m, null);
    try testing.expectEqual(mol_mod.BondStereo.none, m.bonds.items[db].stereo);
}

test "3D reading of lone-pair centres and metals" {
    // A pyramid of three different substituents: a centre for phosphorus,
    // not for nitrogen.
    const pyramid = [_]Coord{ .{ 0, 0, 0.6 }, .{ 0, 1.4, 0 }, .{ 1.2, -0.7, 0 }, .{ -1.2, -0.7, 0 } };
    for ([_]u8{ 15, 7 }) |atomic_num| {
        var m = Mol.init(testing.allocator);
        defer m.deinit();
        const c = try m.addAtom(.{ .atomic_num = atomic_num, .implicit_hs = 0 });
        for ([_]u8{ 9, 17, 35 }) |z| _ = try m.addBond(c, try m.addAtom(.{ .atomic_num = z }), .single);
        try m.setCoords(&pyramid, true);
        assignChiralTagsFrom3D(&m, null);
        try testing.expectEqual(atomic_num == 15, m.atoms.items[0].chiral_tag != .none);
    }

    // Four ligands around a metal: tetrahedral gives a tag, a slightly
    // buckled square does not.
    const tetrahedron = [_]Coord{ .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const square = [_]Coord{ .{ 0, 0, 0 }, .{ 2, 0, 0.3 }, .{ 0, 2, -0.3 }, .{ -2, 0, 0.3 }, .{ 0, -2, -0.3 } };
    for ([_][]const Coord{ &tetrahedron, &square }, [_]bool{ true, false }) |shape, expected| {
        var m = Mol.init(testing.allocator);
        defer m.deinit();
        const c = try m.addAtom(.{ .atomic_num = 30, .implicit_hs = 0 });
        for ([_]u8{ 9, 17, 35, 53 }) |z| _ = try m.addBond(c, try m.addAtom(.{ .atomic_num = z }), .single);
        try m.setCoords(shape, true);
        assignChiralTagsFrom3D(&m, null);
        try testing.expectEqual(expected, m.atoms.items[0].chiral_tag != .none);
    }
}
