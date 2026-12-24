//! Marvin S-groups on output: the part of RDKit's `MolToMarvinMol`
//! (`MarvinWriter.cpp`) that makes Marvin groups of a molecule's substance
//! groups, and `processSgroupsFromRDKit` with what it calls
//! (`MarvinDefs.cpp`), function by function.
//!
//! The molecule is flat: every atom and bond belongs to it, and an S-group
//! (`mrv_sgroup.Sgroup`) names some of them. A Marvin file is a tree. An
//! expanded superatom becomes a `SuperatomSgroup`, a molecule of its own
//! under the one it was in, which keeps an `R` atom in its place; the bonds
//! that left the group are the attachment points. A multiple group keeps
//! the atoms of one copy and loses the others, the bonds that crossed
//! between copies being joined again. A group whose atoms all lie in a
//! superatom or a multiple group becomes its child. The other kinds (SRU,
//! copolymer, modification, data, generic, monomer) stay lists of atoms.
//! Then molecules, groups, atoms and bonds are numbered in the order they
//! are written.
//!
//! RDKit finds atoms, bonds and groups by their ids; here they are
//! pointers, and a group keeps the id it was given first (`key`), which a
//! superatom passes on to the group that replaces it, as RDKit's does.

const std = @import("std");
const Allocator = std.mem.Allocator;
const sg = @import("mrv_sgroup.zig");

pub const Role = sg.Role;
pub const Sgroup = sg.Sgroup;

pub const Error = Allocator.Error || error{
    /// S-groups RDKit's writer refuses: a group that holds part of a
    /// superatom, an atom or bond index outside the molecule.
    InvalidSgroup,
};

pub const Atom = struct {
    /// The atom of the molecule, or null for the `R` atom that stands for
    /// a contracted superatom.
    src: ?u32,
    /// Position of an `R` atom, when the molecule has 2D coordinates.
    xy: ?[2]f64 = null,
    /// `key` of the group named in `sgroupRef`.
    sgroup_ref: ?u32 = null,
    ref_is_superatom: bool = false,
    /// `sgroupAttachmentPoint`, 0 for none.
    attachment: u32 = 0,
    /// `a<number>` once the tree is numbered.
    number: u32 = 0,
};

pub const Bond = struct {
    src: u32,
    /// The two atoms in the order they are written.
    ends: [2]*Atom,
    number: u32 = 0,
};

pub const AttachmentPoint = struct { atom: *Atom, bond: *Bond, order: u32 };

pub const Group = struct {
    role: Role,
    parent: ?*Group = null,
    /// What the group was made from; null for the molecule.
    info: ?*const Sgroup = null,
    key: u32 = 0,
    atoms: std.ArrayList(*Atom) = .empty,
    bonds: std.ArrayList(*Bond) = .empty,
    sgroups: std.ArrayList(*Group) = .empty,
    parent_atoms: std.ArrayList(*Atom) = .empty,
    is_expanded: bool = false,
    attachment_points: std.ArrayList(AttachmentPoint) = .empty,
    /// `sg<number>` and `m<number>` once the tree is numbered.
    sg_number: u32 = 0,
    mol_number: u32 = 0,

    /// Molecules with atom and bond arrays of their own.
    pub fn hasBlocks(self: *const Group) bool {
        return self.role == .mol or self.role == .superatom;
    }

    /// Kinds whose child groups are written inside them.
    pub fn writesChildren(self: *const Group) bool {
        return self.role == .mol or self.role == .superatom or self.role == .multiple;
    }
};

/// The tree of a molecule with `n_atoms` atoms, bonds between the atoms of
/// `bonds` (in the order they are written) and S-groups `groups`, ready to
/// be written: contracted, nested and numbered. `xy` are the 2D positions,
/// if the molecule has them. Everything is allocated from `a`, an arena.
pub fn build(a: Allocator, n_atoms: usize, bonds: []const [2]u32, xy: ?[]const [2]f64, groups: []const Sgroup) Error!*Group {
    var st: State = .{ .a = a, .xy = xy };
    const root = try a.create(Group);
    root.* = .{ .role = .mol };
    const atoms = try a.alloc(*Atom, n_atoms);
    for (atoms, 0..) |*slot, i| {
        const atom = try a.create(Atom);
        atom.* = .{ .src = @intCast(i) };
        slot.* = atom;
    }
    try root.atoms.appendSlice(a, atoms);
    const all_bonds = try a.alloc(*Bond, bonds.len);
    for (all_bonds, bonds, 0..) |*slot, ends, i| {
        if (ends[0] >= n_atoms or ends[1] >= n_atoms) return error.InvalidSgroup;
        const bond = try a.create(Bond);
        bond.* = .{ .src = @intCast(i), .ends = .{ atoms[ends[0]], atoms[ends[1]] } };
        slot.* = bond;
    }
    try root.bonds.appendSlice(a, all_bonds);

    // RDKit's loop over the substance groups in `MolToMarvinMol`.
    for (groups) |*info| {
        for (info.atoms) |i| if (i >= n_atoms) return error.InvalidSgroup;
        for (info.parent_atoms) |i| if (i >= n_atoms) return error.InvalidSgroup;
        for (info.bonds) |i| if (i >= bonds.len) return error.InvalidSgroup;
        const role: Role = switch (info.role) {
            // A superatom of a molecule is an expanded one.
            .superatom, .superatom_expanded => .superatom_expanded,
            .sru, .copolymer, .modification, .data, .multiple, .generic, .monomer => info.role,
            // Not substance groups of a molecule.
            .mol, .multicenter => continue,
        };
        const g = try a.create(Group);
        st.keys += 1;
        g.* = .{ .role = role, .parent = root, .info = info, .key = st.keys };
        try root.sgroups.append(a, g);
        switch (role) {
            .sru, .copolymer, .modification => {
                try addAtoms(&st, g, atoms, info.atoms, true);
                for (info.bonds) |i| try g.bonds.append(a, all_bonds[i]);
            },
            .data, .generic => try addAtoms(&st, g, atoms, info.atoms, true),
            .superatom_expanded => try addAtoms(&st, g, atoms, info.atoms, false),
            .multiple => {
                try addAtoms(&st, g, atoms, info.atoms, true);
                for (info.parent_atoms) |i| try g.parent_atoms.append(a, atoms[i]);
                g.is_expanded = true;
            },
            // Deliberately not RDKit, which writes a monomer group without
            // atoms and cannot read it again ("Expected atomRefs for a
            // MonomerSgroup").
            .monomer => try addAtoms(&st, g, atoms, info.atoms, true),
            else => unreachable,
        }
    }

    try process(&st, root);
    var numbers: Numbers = .{};
    numberGroups(root, &numbers);
    numberBlocks(root, &numbers);
    return root;
}

const State = struct {
    a: Allocator,
    xy: ?[]const [2]f64,
    keys: u32 = 0,
};

fn addAtoms(st: *State, g: *Group, atoms: []const *Atom, indices: []const u32, comptime mark: bool) Allocator.Error!void {
    for (indices) |i| {
        try g.atoms.append(st.a, atoms[i]);
        if (mark and !atoms[i].ref_is_superatom) atoms[i].sgroup_ref = g.key;
    }
}

fn indexOf(comptime T: type, items: []const *T, item: *const T) ?usize {
    for (items, 0..) |x, i| {
        if (x == item) return i;
    }
    return null;
}

fn remove(comptime T: type, list: *std.ArrayList(*T), item: *const T) bool {
    const i = indexOf(T, list.items, item) orelse return false;
    _ = list.orderedRemove(i);
    return true;
}

/// `getActualParent`: the nearest ancestor that is not a multiple group.
fn actualParent(g: *const Group) *Group {
    var p = g.parent.?;
    while (p.role == .multiple) p = p.parent.?;
    return p;
}

/// `isPassiveRoleForContraction`.
fn isPassive(g: *const Group) bool {
    return switch (g.role) {
        .mol, .superatom_expanded, .multiple => false,
        else => true,
    };
}

const InSet = enum { in, not_in, both };

/// `isSgroupInSetOfAtoms`: for a contracted superatom the question is
/// asked of its `R` atom.
fn inSet(g: *const Group, set: []const *Atom) Error!InSet {
    if (g.role == .superatom) {
        const parent = g.parent orelse return error.InvalidSgroup;
        const dummy = for (parent.atoms.items) |atom| {
            if (atom.sgroup_ref != null and atom.sgroup_ref.? == g.key) break atom;
        } else return error.InvalidSgroup;
        return if (indexOf(Atom, set, dummy) != null) .in else .not_in;
    }
    var in = false;
    var out = false;
    for (g.atoms.items) |atom| {
        if (indexOf(Atom, set, atom) != null) in = true else out = true;
    }
    if (in and out) return .both;
    return if (in) .in else .not_in;
}

/// Whether the atoms of `g` are in `set`: all, none or some.
fn membersIn(g: *const Group, set: []const *Atom) InSet {
    var in = false;
    var out = false;
    for (g.atoms.items) |atom| {
        if (indexOf(Atom, set, atom) != null) in = true else out = true;
    }
    if (in and out) return .both;
    return if (in) .in else .not_in;
}

/// `moveSgroup`.
fn moveSgroup(st: *State, g: *Group, new_parent: *Group, remove_from_old: bool) Error!void {
    const old = g.parent orelse return error.InvalidSgroup;
    const i = indexOf(Group, old.sgroups.items, g) orelse return error.InvalidSgroup;
    try new_parent.sgroups.append(st.a, g);
    if (remove_from_old) _ = old.sgroups.orderedRemove(i);
    g.parent = new_parent;
}

fn seen(keys: []const u32, key: u32) bool {
    return std.mem.indexOfScalar(u32, keys, key) != null;
}

/// `MarvinMolBase::processSgroupsFromRDKit`.
fn process(st: *State, g: *Group) Error!void {
    if (isPassive(g)) return;

    // The group as it goes on: a superatom is replaced by its contraction.
    var current = g;
    if (g.parent) |parent| {
        // Siblings whose atoms are all in this group become its children;
        // moving one changes the list, so the walk starts again.
        var done: std.ArrayList(u32) = .empty;
        var all_done = false;
        while (!all_done) {
            all_done = true;
            for (parent.sgroups.items) |sibling| {
                if (seen(done.items, sibling.key)) continue;
                all_done = false;
                try done.append(st.a, sibling.key);
                if (sibling == g) continue;
                if ((try inSet(sibling, g.atoms.items)) != .in) continue;
                try moveSgroup(st, sibling, g, true);
                break;
            }
        }

        if (g.role == .superatom_expanded) {
            current = try contractSuperatom(st, g);
        } else if (g.role == .multiple and g.is_expanded) {
            contractMultiple(st, g) catch |err| switch (err) {
                // RDKit logs the reason and leaves the group out.
                error.InvalidSgroup => {
                    _ = remove(Group, &parent.sgroups, g);
                    return;
                },
                error.OutOfMemory => return error.OutOfMemory,
            };
        }
    }

    var done: std.ArrayList(u32) = .empty;
    var all_done = false;
    while (!all_done) {
        all_done = true;
        for (current.sgroups.items) |child| {
            if (seen(done.items, child.key)) continue;
            try done.append(st.a, child.key);
            try process(st, child);
            all_done = false;
            break;
        }
    }
}

/// `MarvinSuperatomSgroupExpanded::convertToOneSuperAtom`.
fn contractSuperatom(st: *State, g: *Group) Error!*Group {
    const a = st.a;
    const parent = g.parent.?;
    const actual = actualParent(g);

    const s = try a.create(Group);
    s.* = .{ .role = .superatom, .parent = parent, .info = g.info, .key = g.key };
    try parent.sgroups.append(a, s);

    // Whether the atoms of the group have 2D positions, before the `R`
    // atom is there.
    const coords = st.xy != null and for (g.atoms.items) |atom| {
        if (atom.src == null and atom.xy == null) break false;
    } else true;

    const dummy = try a.create(Atom);
    dummy.* = .{ .src = null, .sgroup_ref = s.key, .ref_is_superatom = true };
    // The `R` atom joins the parent and every ancestor up to the molecule
    // that holds the atoms.
    var up = parent;
    while (true) : (up = up.parent.?) {
        try up.atoms.append(a, dummy);
        if (up.role == .multiple) try up.parent_atoms.append(a, dummy);
        if (up == actual) break;
    }

    var center: [2]f64 = .{ 0, 0 };
    for (g.atoms.items) |atom| {
        atom.sgroup_ref = null;
        try s.atoms.append(a, atom);
        up = parent;
        while (true) : (up = up.parent.?) {
            if (!remove(Atom, &up.atoms, atom)) return error.InvalidSgroup;
            if (up.role == .multiple and !remove(Atom, &up.parent_atoms, atom)) return error.InvalidSgroup;
            if (up == actual) break;
        }
        if (coords) {
            const p = position(st, atom);
            center[0] += p[0];
            center[1] += p[1];
        }
    }

    // Bonds inside the group go with it; a bond with one end inside is an
    // attachment point and ends at the `R` atom from now on.
    var attach_center: [2]f64 = .{ 0, 0 };
    var n_attached: u32 = 0;
    for (actual.bonds.items) |bond| {
        const in0 = indexOf(Atom, s.atoms.items, bond.ends[0]) != null;
        const in1 = indexOf(Atom, s.atoms.items, bond.ends[1]) != null;
        if (in0 and in1) {
            try s.bonds.append(a, bond);
        } else if (in0 or in1) {
            const k: usize = if (in0) 0 else 1;
            const inner = bond.ends[k];
            bond.ends[k] = dummy;
            n_attached += 1;
            inner.attachment = n_attached;
            try s.attachment_points.append(a, .{ .atom = inner, .bond = bond, .order = n_attached });
            if (coords) {
                const p = position(st, inner);
                attach_center[0] += p[0];
                attach_center[1] += p[1];
            }
        }
    }
    for (s.bonds.items) |bond| {
        if (!remove(Bond, &actual.bonds, bond)) return error.InvalidSgroup;
    }

    if (coords) {
        if (n_attached > 0) {
            const n: f64 = @floatFromInt(n_attached);
            dummy.xy = .{ attach_center[0] / n, attach_center[1] / n };
        } else if (s.atoms.items.len > 0) {
            const n: f64 = @floatFromInt(s.atoms.items.len);
            dummy.xy = .{ center[0] / n, center[1] / n };
        }
    }

    for (g.sgroups.items) |child| try moveSgroup(st, child, s, false);
    g.sgroups.clearRetainingCapacity();
    if (!remove(Group, &parent.sgroups, g)) return error.InvalidSgroup;

    // A sibling that holds the atoms of the superatom holds its `R` atom
    // instead from now on.
    //
    // Deliberately not RDKit: RDKit asks whether the sibling holds the `R`
    // atom, which was only just made, so no sibling ever does and each
    // keeps the atoms that are no longer in its molecule; RDKit's reader
    // then refuses the file RDKit wrote ("AtomRef specification ... was
    // not found in any parent"). The test here is the one the code after
    // it was written for.
    for (parent.sgroups.items) |sibling| {
        if (sibling == s) continue;
        switch (membersIn(s, sibling.atoms.items)) {
            .in => {
                try sibling.atoms.append(a, dummy);
                for (s.atoms.items) |atom| {
                    if (!remove(Atom, &sibling.atoms, atom)) return error.InvalidSgroup;
                }
            },
            .not_in => {},
            .both => return error.InvalidSgroup,
        }
    }
    return s;
}

fn position(st: *const State, atom: *const Atom) [2]f64 {
    if (atom.src) |i| return st.xy.?[i];
    return atom.xy.?;
}

/// `MarvinMultipleSgroup::getMatchedOrphanBondIndex`: the orphaned bond a
/// walk over the bonds to delete reaches from `atom`.
fn matchedOrphan(atom: *const Atom, to_try: []?*Bond, orphaned: []const *Bond) ?usize {
    for (to_try) |*slot| {
        const bond = slot.* orelse continue;
        const other = if (bond.ends[0] == atom)
            bond.ends[1]
        else if (bond.ends[1] == atom)
            bond.ends[0]
        else
            continue;
        if (indexOf(Bond, orphaned, bond)) |i| return i;
        slot.* = null;
        if (matchedOrphan(other, to_try, orphaned)) |i| return i;
    }
    return null;
}

/// `MarvinMultipleSgroup::contractOneMultipleSgroup`.
fn contractMultiple(st: *State, g: *Group) Error!void {
    if (!g.is_expanded) return;
    const a = st.a;
    const parent = g.parent.?;
    const actual = actualParent(g);

    var atoms_to_delete: std.ArrayList(*Atom) = .empty;
    for (g.atoms.items) |atom| {
        if (indexOf(Atom, g.parent_atoms.items, atom) == null) try atoms_to_delete.append(a, atom);
    }
    // Bonds between deleted atoms go. A bond with one deleted end is an
    // orphan: its kept atom comes first, and two orphans are joined into
    // one bond between their kept atoms.
    var bonds_to_delete: std.ArrayList(*Bond) = .empty;
    var orphaned: std.ArrayList(*Bond) = .empty;
    for (actual.bonds.items) |bond| {
        const del0 = indexOf(Atom, atoms_to_delete.items, bond.ends[0]) != null;
        const del1 = indexOf(Atom, atoms_to_delete.items, bond.ends[1]) != null;
        if (del0 and del1) {
            try bonds_to_delete.append(a, bond);
        } else if (del0 or del1) {
            if (del0) std.mem.swap(*Atom, &bond.ends[0], &bond.ends[1]);
            try orphaned.append(a, bond);
            try bonds_to_delete.append(a, bond);
        }
    }
    if (orphaned.items.len != 0 and orphaned.items.len != 2 and orphaned.items.len != 4) return error.InvalidSgroup;

    var groups_to_delete: std.ArrayList(*Group) = .empty;
    for (g.sgroups.items) |child| {
        if ((try inSet(child, atoms_to_delete.items)) != .not_in) try groups_to_delete.append(a, child);
    }

    while (orphaned.items.len > 0) {
        const fix = orphaned.orderedRemove(0);
        var match: usize = 0;
        if (orphaned.items.len == 3) {
            // Two pairs: the partner is the one the deleted atoms lead to.
            const to_try = try a.alloc(?*Bond, bonds_to_delete.items.len);
            for (to_try, bonds_to_delete.items) |*slot, bond| slot.* = if (bond == fix) null else bond;
            match = matchedOrphan(fix.ends[1], to_try, orphaned.items) orelse return error.InvalidSgroup;
        } else if (orphaned.items.len != 1) {
            return error.InvalidSgroup;
        }
        const partner = orphaned.items[match];
        fix.ends[1] = partner.ends[0];
        _ = remove(Bond, &bonds_to_delete, fix);
        // The groups at this level that listed the partner list the
        // joined bond.
        for (parent.sgroups.items) |sibling| {
            for (sibling.bonds.items) |*slot| {
                if (slot.* == partner) slot.* = fix;
            }
        }
        _ = orphaned.orderedRemove(match);
    }

    for (groups_to_delete.items) |child| _ = remove(Group, &g.sgroups, child);
    for (atoms_to_delete.items) |atom| {
        var up = parent;
        while (true) : (up = up.parent.?) {
            if (!remove(Atom, &up.atoms, atom)) return error.InvalidSgroup;
            if (up == actual) break;
        }
        for (parent.sgroups.items) |sibling| _ = remove(Atom, &sibling.atoms, atom);
    }
    for (bonds_to_delete.items) |bond| {
        if (!remove(Bond, &actual.bonds, bond)) return error.InvalidSgroup;
    }
    g.is_expanded = false;
}

const Numbers = struct {
    groups: u32 = 0,
    mols: u32 = 0,
    atoms: u32 = 0,
    bonds: u32 = 0,
};

/// `cleanUpSgNumbering`: groups in the order they are written.
fn numberGroups(g: *Group, n: *Numbers) void {
    for (g.sgroups.items) |child| {
        n.groups += 1;
        child.sg_number = n.groups;
        numberGroups(child, n);
    }
}

/// `cleanUpNumberingMolsAtomsBonds`: molecules, and the atoms and bonds of
/// those that have arrays of their own.
fn numberBlocks(g: *Group, n: *Numbers) void {
    n.mols += 1;
    g.mol_number = n.mols;
    if (g.hasBlocks()) {
        for (g.atoms.items) |atom| {
            n.atoms += 1;
            atom.number = n.atoms;
        }
        for (g.bonds.items) |bond| {
            n.bonds += 1;
            bond.number = n.bonds;
        }
    }
    for (g.sgroups.items) |child| numberBlocks(child, n);
}

/// The group a `sgroupRef` names.
pub fn groupOf(root: *const Group, key: u32) ?*const Group {
    for (root.sgroups.items) |child| {
        if (child.key == key) return child;
        if (groupOf(child, key)) |found| return found;
    }
    return null;
}

const testing = std.testing;

fn atomNumbers(a: Allocator, atoms: []const *Atom) ![]u32 {
    const out = try a.alloc(u32, atoms.len);
    for (out, atoms) |*o, atom| o.* = atom.number;
    return out;
}

test "an expanded superatom is contracted to an R atom and a molecule of its own" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Chlorocyclopentane with a tert-butyl group: atoms 0 to 4 the ring, 5
    // the chlorine, 6 to 9 the tert-butyl group, which is in an SRU group
    // with the ring (RDKit's EmbeddedSgroupSRU_SUP.mrv).
    const bonds = [_][2]u32{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 3 }, .{ 2, 4 }, .{ 3, 4 }, .{ 0, 6 }, .{ 6, 7 }, .{ 6, 8 }, .{ 6, 9 }, .{ 2, 5 } };
    const groups = [_]Sgroup{
        .{ .role = .sru, .title = "Chain", .connect = "ht", .atoms = &.{ 0, 1, 2, 3, 4, 6, 7, 8, 9 } },
        .{ .role = .superatom_expanded, .title = "tBu", .atoms = &.{ 6, 7, 8, 9 } },
    };
    const root = try build(a, 10, &bonds, null, &groups);
    // Ring, chlorine and the R atom; the superatom's atoms after them.
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7 }, try atomNumbers(a, root.atoms.items));
    try testing.expect(root.atoms.items[6].src == null);
    try testing.expectEqual(@as(usize, 7), root.bonds.items.len);
    try testing.expectEqual(@as(usize, 2), root.sgroups.items.len);
    const sru = root.sgroups.items[0];
    const sup = root.sgroups.items[1];
    try testing.expectEqual(Role.sru, sru.role);
    try testing.expectEqual(Role.superatom, sup.role);
    try testing.expectEqual(@as(u32, 1), sru.sg_number);
    try testing.expectEqual(@as(u32, 2), sup.sg_number);
    try testing.expectEqual(@as(u32, 3), sup.mol_number);
    // The SRU group lists the R atom for the atoms that went into the
    // superatom (RDKit keeps listing those: a8 to a11).
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 7 }, try atomNumbers(a, sru.atoms.items));
    try testing.expectEqualSlices(u32, &.{ 8, 9, 10, 11 }, try atomNumbers(a, sup.atoms.items));
    try testing.expectEqual(@as(usize, 1), sup.attachment_points.items.len);
    try testing.expectEqual(@as(u32, 8), sup.attachment_points.items[0].atom.number);
    try testing.expectEqual(@as(u32, 1), sup.attachment_points.items[0].atom.attachment);
    // The bond to the ring ends at the R atom.
    const link = sup.attachment_points.items[0].bond;
    try testing.expectEqual(@as(u32, 1), link.ends[0].number);
    try testing.expectEqual(@as(u32, 7), link.ends[1].number);
    try testing.expectEqual(sup.key, root.atoms.items[6].sgroup_ref.?);
}

test "a multiple group keeps one copy and joins the bonds that crossed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // C-(O)3-C drawn out: 0 C, 1 2 3 O, 4 C; the copy drawn is atom 1.
    const bonds = [_][2]u32{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 4 } };
    const groups = [_]Sgroup{.{ .role = .multiple, .title = "3", .atoms = &.{ 1, 2, 3 }, .parent_atoms = &.{1} }};
    const root = try build(a, 5, &bonds, null, &groups);
    try testing.expectEqual(@as(usize, 3), root.atoms.items.len);
    try testing.expectEqual(@as(usize, 2), root.bonds.items.len);
    const mul = root.sgroups.items[0];
    try testing.expect(!mul.is_expanded);
    try testing.expectEqualSlices(u32, &.{2}, try atomNumbers(a, mul.atoms.items));
    // 0-1 stays; 1-2 was an orphan and now runs from 1 to 4.
    const joined = root.bonds.items[1];
    try testing.expectEqual(@as(?u32, 1), joined.ends[0].src);
    try testing.expectEqual(@as(?u32, 4), joined.ends[1].src);
}

test "indices outside the molecule are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const groups = [_]Sgroup{.{ .role = .generic, .atoms = &.{7} }};
    try testing.expectError(error.InvalidSgroup, build(arena.allocator(), 2, &.{.{ 0, 1 }}, null, &groups));
}
