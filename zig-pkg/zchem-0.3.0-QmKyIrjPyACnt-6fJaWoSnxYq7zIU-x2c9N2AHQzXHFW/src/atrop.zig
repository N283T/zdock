//! Atropisomers: stereo of a single bond between two sp2 atoms whose
//! rotation is hindered (ortho-substituted biaryls, N-aryl amides), as RDKit
//! represents it with `STEREOATROPCW` / `STEREOATROPCCW`
//! (`Code/GraphMol/Atropisomers.cpp`).
//!
//! The mark is `Bond.atrop`, relative to one reference neighbour per end:
//! the first neighbour in the end's bond list, the bond itself left out
//! (`refs`). `cw` is a positive dihedral angle from the reference of
//! `begin` to the reference of `end`. RDKit refers its marks to the
//! lowest-numbered neighbour on each end instead; `fromRdkit` and
//! `toRdkit` convert. A mark stays valid when the molecule is rebuilt with
//! the bonds of each atom in the same relative order; code that removes a
//! reference neighbour (keeping the other) flips it with `flipForRemoved`.
//!
//! Marks come from coordinates and wedges only, as in RDKit: a wedge or
//! hash whose narrow end is at one atom of a single bond makes that bond a
//! candidate, and the drawing (2D, the wedged substituents lifted out of
//! the plane) or the geometry (3D) gives the configuration. CXSMILES
//! without coordinates uses RDKit's convention for wedges without a
//! drawing (`fromWedgesNoCoords`). Whether a mark is real is decided in
//! `stereo.cleanup`; see "Atropisomers" in `docs/rdkit-differences.md`.

const std = @import("std");
const mol_mod = @import("mol.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
const AtropStereo = mol_mod.AtropStereo;

/// The neighbours of each end besides the bond, in bond-list order: one or
/// two per end. Null when an end has none or more than two.
pub const Ends = struct {
    /// `subs[0]` belongs to `begin`, `subs[1]` to `end`.
    subs: [2][2]AtomIdx,
    count: [2]u8,

    pub fn ref(self: Ends, e: usize) AtomIdx {
        return self.subs[e][0];
    }

    /// The second substituent of end `e`, if it has one.
    pub fn second(self: Ends, e: usize) ?AtomIdx {
        return if (self.count[e] == 2) self.subs[e][1] else null;
    }
};

pub fn ends(mol: *const Mol, bi: BondIdx) ?Ends {
    const b = mol.bonds.items[bi];
    var out: Ends = .{ .subs = undefined, .count = .{ 0, 0 } };
    for ([2]AtomIdx{ b.begin, b.end }, 0..) |atom, e| {
        for (mol.bondsOf(atom)) |obi| {
            if (obi == bi) continue;
            if (out.count[e] == 2) return null;
            out.subs[e][out.count[e]] = mol.neighbor(atom, obi);
            out.count[e] += 1;
        }
        if (out.count[e] == 0) return null;
    }
    return out;
}

/// A single bond that could carry a mark, judged from the graph alone: not
/// aromatic, one or two other neighbours on each end.
pub fn isCandidateShape(mol: *const Mol, bi: BondIdx) bool {
    const b = mol.bonds.items[bi];
    if (b.order != .single or b.is_aromatic) return false;
    return ends(mol, bi) != null;
}

/// Converts a mark relative to the lowest-numbered neighbour of each end
/// (RDKit's convention) into one relative to the bond-list references.
pub fn fromRdkit(mol: *const Mol, bi: BondIdx, rdkit: AtropStereo) AtropStereo {
    const e = ends(mol, bi) orelse return .none;
    var out = rdkit;
    for (0..2) |k| {
        if (e.second(k)) |s| {
            if (s < e.ref(k)) out = out.flipped();
        }
    }
    return out;
}

/// The mark relative to the neighbour with the smallest `position` on each
/// end: RDKit's convention when `position` is the atom index of the output.
pub fn relativeToOrder(mol: *const Mol, bi: BondIdx, position: anytype) AtropStereo {
    const mark = mol.bonds.items[bi].atrop;
    const e = ends(mol, bi) orelse return .none;
    var out = mark;
    for (0..2) |k| {
        if (e.second(k)) |s| {
            if (position.of(s) < position.of(e.ref(k))) out = out.flipped();
        }
    }
    return out;
}

/// Before `removed` (a neighbour of `atom`) is taken out of the molecule,
/// keeps the marks of the other bonds of `atom` valid: a removed reference
/// is replaced by the other substituent of its end, which flips the mark;
/// an end left without substituents loses it.
pub fn flipForRemoved(mol: *Mol, atom: AtomIdx, removed: AtomIdx) void {
    for (mol.bondsOf(atom)) |bi| {
        const b = &mol.bonds.items[bi];
        if (b.atrop == .none or b.other(atom) == removed) continue;
        const e = ends(mol, bi) orelse {
            b.atrop = .none;
            continue;
        };
        const k: usize = if (b.begin == atom) 0 else 1;
        if (e.ref(k) != removed) continue;
        if (e.second(k) != null) b.atrop = b.atrop.flipped() else b.atrop = .none;
    }
}

/// A new atom of a built molecule that stands in for the neighbour `nbr`
/// of `end` (indices of the source): a dummy at a cut bond.
pub const Replacement = @import("allene.zig").Replacement;

/// The mark `mark` of bond `bi` of `src` re-expressed on the image of that
/// bond in `dst`, a molecule built from `src` (or a reaction product).
/// `map.of(x)` gives the image of atom `x` of `src` in `dst`, or null when
/// it is gone; `map.ref(end, x)`, if declared, the atom that takes the
/// place of neighbour `x` of `end` (a dummy at a cut). On each end the
/// image of the source reference is looked for among the new end's
/// substituents (the same place keeps the mark, the other flips it); when
/// it is gone, the image of the second substituent decides, the new atom
/// (or hydrogen) taking the reference's place. Null when neither
/// substituent of an end is found: the mark cannot be carried.
pub fn carriedMark(src: *const Mol, bi: BondIdx, mark: AtropStereo, dst: *const Mol, map: anytype) ?AtropStereo {
    if (mark == .none) return null;
    const sb = src.bonds.items[bi];
    const se = ends(src, bi) orelse return null;
    const p_begin = map.of(sb.begin) orelse return null;
    const p_end = map.of(sb.end) orelse return null;
    const dbi = dst.bondBetween(p_begin, p_end) orelse return null;
    const db = dst.bonds.items[dbi];
    if (db.order != .single or db.is_aromatic) return null;
    const de = ends(dst, dbi) orelse return null;
    var out = mark;
    for ([2]AtomIdx{ sb.begin, sb.end }, 0..) |atom, k| {
        const dk: usize = if (db.begin == map.of(atom).?) 0 else 1;
        const d0 = de.ref(dk);
        const d1 = de.second(dk);
        const r0 = imageOf(map, atom, se.ref(k));
        if (r0) |x| {
            if (x == d0) continue;
            if (d1 != null and x == d1.?) {
                out = out.flipped();
                continue;
            }
        }
        const r1 = if (se.second(k)) |s| imageOf(map, atom, s) else null;
        if (r1) |x| {
            if (x == d0) {
                out = out.flipped();
                continue;
            }
            if (d1 != null and x == d1.?) continue;
        }
        return null;
    }
    return out;
}

fn imageOf(map: anytype, end: AtomIdx, x: AtomIdx) ?AtomIdx {
    if (comptime @hasDecl(@TypeOf(map), "ref")) return map.ref(end, x);
    return map.of(x);
}

/// Re-expresses the atropisomer marks of `src` on `dst`, a molecule built
/// from it whose atoms may hold their substituents in another order or
/// have lost or gained some (fragmentation, scaffolds, R-groups,
/// standardization). `map` gives the index in `dst` of each atom of `src`
/// (`mol.removed_atom` for one that is gone); null means the same indices.
/// `replacements` name the atoms that stand in for lost neighbours. Every
/// mark of `dst` is replaced: the carried mark on the image of each marked
/// bond (`carriedMark`), none elsewhere. A mark that cannot be carried is
/// lost rather than wrong; whether the bond is still an atropisomer is left
/// to `stereo.cleanup`.
pub fn carryMarks(src: *const Mol, dst: *Mol, map: ?[]const AtomIdx, replacements: []const Replacement) void {
    clearAll(dst);
    if (!hasAny(src)) return;
    const Map = struct {
        map: ?[]const AtomIdx,
        replacements: []const Replacement,
        n: usize,
        pub fn of(self: @This(), x: AtomIdx) ?AtomIdx {
            const y = if (self.map) |m| m[x] else x;
            return if (y == mol_mod.removed_atom or y >= self.n) null else y;
        }
        pub fn ref(self: @This(), end: AtomIdx, x: AtomIdx) ?AtomIdx {
            for (self.replacements) |r| {
                if (r.end == end and r.nbr == x) return r.atom;
            }
            return self.of(x);
        }
    };
    const m: Map = .{ .map = map, .replacements = replacements, .n = dst.numAtoms() };
    for (src.bonds.items, 0..) |b, i| {
        if (b.atrop == .none) continue;
        const bi: BondIdx = @intCast(i);
        const mark = carriedMark(src, bi, b.atrop, dst, m) orelse continue;
        const db = dst.bondBetween(m.of(b.begin).?, m.of(b.end).?).?;
        dst.bonds.items[db].atrop = mark;
    }
}

/// Clears every atropisomer mark.
pub fn clearAll(mol: *Mol) void {
    for (mol.bonds.items) |*b| b.atrop = .none;
}

pub fn hasAny(mol: *const Mol) bool {
    for (mol.bonds.items) |b| {
        if (b.atrop != .none) return true;
    }
    return false;
}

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

fn scale(a: Coord, f: f64) Coord {
    return .{ a[0] * f, a[1] * f, a[2] * f };
}

/// The part of `v` perpendicular to the unit vector `axis`.
fn perp(v: Coord, axis: Coord) Coord {
    const d = dot(v, axis);
    return .{ v[0] - d * axis[0], v[1] - d * axis[1], v[2] - d * axis[2] };
}

const tiny = 1e-7;

/// Direction of end `k`'s reference perpendicular to the axis, as RDKit's
/// `DetectAtropisomerChiralityOneBond` takes it: the first substituent, or
/// the opposite of the second when the first lies on the axis. `lift` adds
/// an out-of-plane component (2D wedges) of the given sign. Null when both
/// substituents are on the same side or nothing is off the axis.
fn endVector(pos: []const Coord, e: Ends, k: usize, atom: AtomIdx, axis: Coord, lift: f64) ?Coord {
    var v = perp(sub(pos[e.ref(k)], pos[atom]), axis);
    if (e.second(k)) |s| {
        const w = perp(sub(pos[s], pos[atom]), axis);
        if (dot(v, v) < tiny) {
            v = scale(w, -1);
        } else if (dot(v, w) > tiny) return null;
    }
    const len = @sqrt(dot(v, v));
    if (len < tiny) return null;
    v = scale(v, 1 / len);
    if (lift != 0) {
        // Tilted 45 degrees out of the plane, as RDKit does.
        v = .{ v[0] * 0.707, v[1] * 0.707, lift * 0.707 };
    }
    return v;
}

/// The mark the positions show, with optional lifts per end (+1 towards
/// the viewer, -1 away, 0 in the plane) relative to the reference
/// substituent. Null when the two reference directions are (anti)parallel.
pub fn fromPositions(mol: *const Mol, bi: BondIdx, pos: []const Coord, lifts: [2]f64) ?AtropStereo {
    const s = twist(mol, bi, pos, lifts) orelse return null;
    if (s > tiny) return .cw;
    if (s < -tiny) return .ccw;
    return null;
}

/// The sine of the angle from the reference direction of `begin` to that
/// of `end`, seen along the bond (the directions of `fromPositions`):
/// positive for `cw`. Near zero the bond is close to flat and the reading
/// depends on which substituents are looked at. Null when an end gives no
/// direction.
pub fn twist(mol: *const Mol, bi: BondIdx, pos: []const Coord, lifts: [2]f64) ?f64 {
    const b = mol.bonds.items[bi];
    const e = ends(mol, bi) orelse return null;
    var axis = sub(pos[b.end], pos[b.begin]);
    const len = @sqrt(dot(axis, axis));
    if (len < tiny) return null;
    axis = scale(axis, 1 / len);
    const v0 = endVector(pos, e, 0, b.begin, axis, lifts[0]) orelse return null;
    const v1 = endVector(pos, e, 1, b.end, axis, lifts[1]) orelse return null;
    return dot(cross(v0, v1), axis);
}

/// RDKit's reading of wedges without coordinates (`conf == nullptr` in
/// `DetectAtropisomerChiralityOneBond`): `dirs[k]` is +1 for a wedge, -1
/// for a hash and 0 for nothing at end `k` (end 0 the lower-numbered atom)
/// on the bond to its lowest-numbered neighbour; a mark on the other
/// neighbour's bond counts as the opposite mark there. Returns the mark in
/// RDKit's convention (relative to the lowest-numbered neighbours).
pub fn rdkitNoCoords(dirs: [2]i8) ?AtropStereo {
    if (dirs[0] != 0 and dirs[0] == dirs[1]) return null;
    if (dirs[0] == 1 or dirs[1] == -1) return .ccw;
    if (dirs[0] == -1 or dirs[1] == 1) return .cw;
    return null;
}

const testing = std.testing;

test "dihedral sign" {
    // F-C(-Cl)... a twisted biaryl stand-in: Cl-C-C-Br with Cl up, Br along z.
    const parseRaw = @import("smiles_parser.zig").parseRaw;
    var m = try parseRaw(testing.allocator, "ClC(F)C(Br)I", null);
    defer m.deinit();
    // Atoms: Cl0 C1 F2 C3 Br4 I5; bond 2 is C1-C3.
    const pos = [_]Coord{
        .{ 0, 1, 0 }, .{ 0, 0, 0 }, .{ 0, -1, 0 }, .{ 1.5, 0, 0 }, .{ 1.5, 0, 1 }, .{ 1.5, 0, -1 },
    };
    // Looking along +x, y turned to +z is a positive turn about x: cw.
    try testing.expectEqual(@as(?AtropStereo, .cw), fromPositions(&m, 2, &pos, .{ 0, 0 }));
    var mirrored = pos;
    mirrored[4][2] = -1;
    mirrored[5][2] = 1;
    try testing.expectEqual(@as(?AtropStereo, .ccw), fromPositions(&m, 2, &mirrored, .{ 0, 0 }));
    // Flat: nothing, unless a lift says which way.
    var flat = pos;
    flat[4] = .{ 2, 1, 0 };
    flat[5] = .{ 2, -1, 0 };
    try testing.expectEqual(@as(?AtropStereo, null), fromPositions(&m, 2, &flat, .{ 0, 0 }));
    try testing.expect(fromPositions(&m, 2, &flat, .{ 1, 0 }) != null);
    try testing.expect(fromPositions(&m, 2, &flat, .{ 1, 0 }).? != fromPositions(&m, 2, &flat, .{ -1, 0 }).?);
}

fn canonicalCx(smiles: []const u8) ![]u8 {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return root.writeSmiles(testing.allocator, &m, .{ .cx = true });
}

test "atropisomers in CXSMILES without coordinates" {
    // RDKit's convention for wedges without a drawing; the two marks give
    // different canonical CXSMILES, each read back as itself.
    const a = try canonicalCx("Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|");
    defer testing.allocator.free(a);
    const b = try canonicalCx("Cc1cccc(Cl)c1-c1c(Br)cccc1I |wD:7.7|");
    defer testing.allocator.free(b);
    try testing.expect(!std.mem.eql(u8, a, b));
    try testing.expect(std.mem.indexOf(u8, a, "|w") != null);
    const again = try canonicalCx(a);
    defer testing.allocator.free(again);
    try testing.expectEqualStrings(a, again);
    // Two equal substituents on one end: no atropisomer.
    const sym = try canonicalCx("Cc1cccc(C)c1-c1c(Br)cccc1I |wU:7.7|");
    defer testing.allocator.free(sym);
    try testing.expectEqualStrings("Cc1cccc(C)c1-c1c(Br)cccc1I", sym);
    // A plain SMILES has no way to say it.
    const plain = try canonicalCx("Cc1cccc(Cl)c1-c1c(Br)cccc1I");
    defer testing.allocator.free(plain);
    try testing.expect(std.mem.indexOfScalar(u8, plain, '|') == null);
}

test "an axis written as a ring closure, as RDKit begins it" {
    // RDKit begins a ring-closure bond at the closing atom unless a bond
    // order is written at the opening digit; its convention for wedges
    // without coordinates draws the begin atom below. The same
    // atropisomer of a bridged biphenyl, the axis written as a closure
    // with the order at the closing digit, and as a chain bond.
    const a = try canonicalCx("c1ccc2c(c1)CCCCCc1cccc-2c1 |wD:3.2|");
    defer testing.allocator.free(a);
    const b = try canonicalCx("c1ccc2-c3cccc(c3)CCCCCc2c1 |wU:3.2|");
    defer testing.allocator.free(b);
    try testing.expectEqualStrings(b, a);
    const c = try canonicalCx("c1ccc2-c3cccc(c3)CCCCCc2c1 |wD:3.2|");
    defer testing.allocator.free(c);
    try testing.expect(!std.mem.eql(u8, a, c));
}

test "atropisomers survive serialization behind their own flag" {
    const root = @import("root.zig");
    const serialize = @import("serialize.zig");
    var m = try root.parseSmiles(testing.allocator, "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|", .{});
    defer m.deinit();
    try testing.expect(hasAny(&m));
    const bytes = try serialize.write(testing.allocator, &m);
    defer testing.allocator.free(bytes);
    try testing.expect(bytes[3] & 64 != 0);
    var back = try serialize.read(testing.allocator, bytes);
    defer back.deinit();
    for (m.bonds.items, back.bonds.items) |x, y| try testing.expectEqual(x.atrop, y.atrop);
    var plain = try root.parseSmiles(testing.allocator, "Cc1cccc(Cl)c1-c1c(Br)cccc1I", .{});
    defer plain.deinit();
    const plain_bytes = try serialize.write(testing.allocator, &plain);
    defer testing.allocator.free(plain_bytes);
    try testing.expect(plain_bytes[3] & 64 == 0);
}

// -- test support, for the tests of the modules that carry marks ------------

/// `smiles` (CXSMILES with atropisomer wedges) embedded in 3D, its
/// hydrogens removed again: a molecule whose marks can be checked against
/// its coordinates after an edit that keeps them.
pub fn testEmbedded(allocator: std.mem.Allocator, smiles: []const u8) !Mol {
    const root = @import("root.zig");
    var m = try root.parseSmiles(allocator, smiles, .{});
    defer m.deinit();
    var e = try @import("embed.zig").embed(allocator, &m, .{});
    errdefer e.deinit();
    try @import("hydrogens.zig").removeHs(&e);
    return e;
}

/// The number of marked bonds of `mol`; an error when a mark is not the
/// one its 3D coordinates show.
pub fn expectMarksFromCoords(mol: *const Mol) !usize {
    const coords = mol.coords.?;
    try testing.expect(mol.coords_3d);
    var n: usize = 0;
    for (mol.bonds.items, 0..) |b, i| {
        if (b.atrop == .none) continue;
        const got = fromPositions(mol, @intCast(i), coords, .{ 0, 0 });
        errdefer std.debug.print("bond {d}: mark {s}, coordinates {?}\n", .{ i, @tagName(b.atrop), got });
        try testing.expectEqual(@as(?AtropStereo, b.atrop), got);
        n += 1;
    }
    return n;
}

test "carried marks follow lost and reordered substituents" {
    const a = testing.allocator;
    // N-aryl amide: the N end has the acyl and the ethyl, the ring end the
    // two ortho carbons.
    var m = try testEmbedded(a, "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|");
    defer m.deinit();
    try testing.expectEqual(@as(usize, 1), try expectMarksFromCoords(&m));
    const axis = for (m.bonds.items, 0..) |b, i| {
        if (b.atrop != .none) break i;
    } else unreachable;
    const ab = m.bonds.items[axis];
    // Drop each atom off the axis in turn, and build the rest with atoms
    // and bonds in reverse order, so that every bond list is reversed too:
    // the mark stays (each end keeps a substituent) and agrees with the
    // coordinates.
    const n = m.numAtoms();
    for (0..n) |drop| {
        if (drop == ab.begin or drop == ab.end) continue;
        const map = try a.alloc(AtomIdx, n);
        defer a.free(map);
        var dst = Mol.init(a);
        defer dst.deinit();
        var pos: std.ArrayList(Coord) = .empty;
        defer pos.deinit(a);
        var i = n;
        while (i > 0) {
            i -= 1;
            if (i == drop) {
                map[i] = mol_mod.removed_atom;
                continue;
            }
            map[i] = try dst.addAtom(m.atoms.items[i]);
            try pos.append(a, m.coords.?[i]);
        }
        var bi = m.numBonds();
        while (bi > 0) {
            bi -= 1;
            const b = m.bonds.items[bi];
            if (map[b.begin] == mol_mod.removed_atom or map[b.end] == mol_mod.removed_atom) continue;
            _ = try dst.addBond(map[b.end], map[b.begin], b.order);
        }
        try dst.setCoords(pos.items, true);
        carryMarks(&m, &dst, map, &.{});
        try testing.expectEqual(@as(usize, 1), try expectMarksFromCoords(&dst));
    }
}

test "atropisomer bonds in enhanced stereo groups" {
    const a = testing.allocator;
    const root = @import("root.zig");
    // RDKit reads an atom of a marked bond in a group as the bond in the
    // group; zchem keeps both atoms of the bond as members.
    for ([_][]const u8{ "&1", "o1" }) |label| {
        var texts: [4][]u8 = undefined;
        var n: usize = 0;
        defer for (texts[0..n]) |t| a.free(t);
        for ([_][]const u8{ "wU:7.7", "wD:7.7" }) |wedge| {
            for ([_][]const u8{ ":7", ":8" }) |member| {
                const smiles = try std.fmt.allocPrint(a, "Cc1cccc(Cl)c1-c1c(Br)cccc1I |{s},{s}{s}|", .{ wedge, label, member });
                defer a.free(smiles);
                var m = try root.parseSmiles(a, smiles, .{});
                defer m.deinit();
                try testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
                try testing.expectEqualSlices(AtomIdx, &.{ 7, 8 }, m.stereo_groups.items[0].atoms);
                texts[n] = try root.writeSmiles(a, &m, .{ .cx = true });
                n += 1;
                // The text reads back as itself.
                var back = try root.parseSmiles(a, texts[n - 1], .{});
                defer back.deinit();
                const again = try root.writeSmiles(a, &back, .{ .cx = true });
                defer a.free(again);
                try testing.expectEqualStrings(texts[n - 1], again);
            }
        }
        // Either configuration, either member: one group meaning both.
        for (texts[1..n]) |t| try testing.expectEqualStrings(texts[0], t);
        try testing.expect(std.mem.indexOf(u8, texts[0], label) != null);
    }
    // An absolute mark, an AND group and an OR group give three molecules.
    var abs = try root.parseSmiles(a, "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|", .{});
    defer abs.deinit();
    const abs_text = try root.writeSmiles(a, &abs, .{ .cx = true });
    defer a.free(abs_text);
    try testing.expect(std.mem.indexOf(u8, abs_text, "&") == null);
    // Through a V3000 Molfile.
    const molfile = @import("molfile.zig");
    var m = try root.parseSmiles(a, "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7,&1:7|", .{});
    defer m.deinit();
    const block = try molfile.write(a, &m, .{});
    defer a.free(block);
    try testing.expect(std.mem.indexOf(u8, block, "STERAC1") != null);
    var back = try root.parseMolfile(a, block, .{});
    defer back.deinit();
    back.clearCoords();
    const want = try root.writeSmiles(a, &m, .{ .cx = true });
    defer a.free(want);
    const got = try root.writeSmiles(a, &back, .{ .cx = true });
    defer a.free(got);
    try testing.expectEqualStrings(want, got);
}
