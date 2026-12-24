//! The molecule tree of a Marvin document: the nested `molecule` elements
//! with a `role` (S-groups) and their preparation, a port of the reading
//! side of RDKit's `MarvinDefs.cpp` (`MarvinMolBase` and its subclasses,
//! `prepSgroupsForRDKit`).
//!
//! Marvin draws S-groups as `molecule` elements inside the molecule they
//! belong to. A contracted superatom (`SuperatomSgroup` with an
//! `atomArray`) holds the atoms of the group and stands in the parent by one
//! atom that refers to it with `sgroupRef`; a `MultipleSgroup` names atoms of
//! the parent and the number of copies; a `MulticenterSgroup` names a dummy
//! atom that marks the centre of a set of atoms. `prepare` turns all that
//! into the molecule RDKit builds: contracted superatoms are expanded in
//! place of their dummy atom, multiple groups are replicated and
//! multicenter dummy atoms removed. The atoms and bonds of the root group
//! are then the molecule. Groups that need nothing done (SRU, data, generic,
//! monomer, copolymer, modification and the expanded superatom itself) stay
//! in the tree as records of what the file says; `summarize` lists them.
//!
//! The functions follow RDKit's, including its habit of finding an S-group
//! by its `id` (the first with that `id`), which matters when copies of a
//! group share one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const xml = @import("xml.zig");
const json = @import("json.zig");
const mrv = @import("mrv.zig");
const wedge_mod = @import("coord_stereo.zig");

pub const ParseError = mrv.ParseError;
pub const ReadOptions = json.ReadOptions;
const Wedge = wedge_mod.Wedge;

pub const Atom = struct {
    id: []const u8 = "",
    element: []const u8 = "",
    xy: ?[2]f64 = null,
    xyz: ?[3]f64 = null,
    charge: i32 = 0,
    radical: []const u8 = "",
    isotope: u32 = 0,
    valence: i32 = -1,
    hydrogens: i32 = -1,
    rgroup: i32 = -1,
    stereo_group: []const u8 = "",
    map: u32 = 0,
    /// The S-group this atom stands for (a contracted superatom's dummy).
    sgroup_ref: []const u8 = "",
};

pub const Kind = enum { single, double, triple, aromatic, dative, hydrogen, sd, sa, da, any };

pub const Bond = struct {
    id: []const u8 = "",
    begin: []const u8,
    end: []const u8,
    kind: Kind,
    wedge: Wedge = .none,
};

pub const Role = enum {
    mol,
    superatom,
    superatom_expanded,
    sru,
    copolymer,
    modification,
    data,
    multiple,
    multicenter,
    generic,
    monomer,

    pub fn name(self: Role) []const u8 {
        return switch (self) {
            .mol => "MarvinMol",
            .superatom => "SuperatomSgroup",
            .superatom_expanded => "SuperatomSgroupExpanded",
            .sru => "SruSgroup",
            .copolymer => "CopolymerSgroup",
            .modification => "ModificationSgroup",
            .data => "DataSgroup",
            .multiple => "MultipleSgroup",
            .multicenter => "MulticenterSgroup",
            .generic => "GenericSgroup",
            .monomer => "MonomerSgroup",
        };
    }
};

pub const AttachmentPoint = struct { atom: []const u8, order: []const u8, bond: []const u8 };

pub const Group = struct {
    role: Role,
    mol_id: []const u8 = "",
    id: []const u8 = "",
    parent: ?*Group = null,
    atoms: std.ArrayList(*Atom) = .empty,
    bonds: std.ArrayList(*Bond) = .empty,
    sgroups: std.ArrayList(*Group) = .empty,
    /// Superatom, SRU-like, monomer and multiple groups: `title`.
    title: []const u8 = "",
    /// SRU-like groups.
    connect: []const u8 = "",
    correspondence: []const u8 = "",
    /// Monomer and generic groups: `charge`.
    charge: []const u8 = "",
    /// Data groups.
    context: []const u8 = "",
    field_name: []const u8 = "",
    placement: []const u8 = "",
    units_displayed: []const u8 = "",
    query_type: []const u8 = "",
    query_op: []const u8 = "",
    field_data: []const u8 = "",
    units: []const u8 = "",
    x: f64 = 0,
    y: f64 = 0,
    /// Multiple groups.
    is_expanded: bool = false,
    parent_atoms: std.ArrayList(*Atom) = .empty,
    bonds_outside: std.ArrayList(*Bond) = .empty,
    /// Contracted superatoms.
    attachment_points: std.ArrayList(AttachmentPoint) = .empty,
    /// Multicenter groups.
    center: ?*Atom = null,

    fn atomIndex(self: *const Group, id: []const u8) ?usize {
        for (self.atoms.items, 0..) |a, i| {
            if (std.mem.eql(u8, a.id, id)) return i;
        }
        return null;
    }

    fn bondIndex(self: *const Group, id: []const u8) ?usize {
        for (self.bonds.items, 0..) |b, i| {
            if (std.mem.eql(u8, b.id, id)) return i;
        }
        return null;
    }

    fn findAtomByRef(self: *const Group, id: []const u8) ?*Atom {
        if (self.atomIndex(id)) |i| return self.atoms.items[i];
        if (self.parent) |p| return p.findAtomByRef(id);
        return null;
    }

    fn findBondByRef(self: *const Group, id: []const u8) ?*Bond {
        if (self.bondIndex(id)) |i| return self.bonds.items[i];
        if (self.parent) |p| return p.findBondByRef(id);
        return null;
    }

    fn hasAtom(self: *const Group, atom: *const Atom) bool {
        return indexOfPtr(Atom, self.atoms.items, atom) != null;
    }

    /// Whether every atom of the group has 2D coordinates.
    fn has2dCoords(self: *const Group) bool {
        for (self.atoms.items) |a| {
            if (a.xy == null) return false;
        }
        return true;
    }
};

fn indexOfPtr(comptime T: type, items: []const *T, item: *const T) ?usize {
    for (items, 0..) |p, i| {
        if (p == item) return i;
    }
    return null;
}

fn insertAfterOrEnd(a: Allocator, list: *std.ArrayList(*Atom), after: *const Atom, item: *Atom) Allocator.Error!void {
    if (indexOfPtr(Atom, list.items, after)) |i| {
        try list.insert(a, i + 1, item);
    } else {
        try list.append(a, item);
    }
}

fn fail(options: ReadOptions, message: []const u8) ParseError {
    if (options.diagnostic) |d| d.* = .{ .message = message };
    return error.BadFormat;
}

fn attr(node: *const xml.Node, name: []const u8) []const u8 {
    return node.attr(name) orelse "";
}

// ---------------------------------------------------------------------------
// Reading.

const State = struct {
    a: Allocator,
    options: ReadOptions,
};

fn splitRefs(st: *State, text: []const u8) Allocator.Error![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitAny(u8, text, " \t\r\n");
    while (it.next()) |t| try out.append(st.a, t);
    return out.items;
}

fn commonIds(st: *State, g: *Group, node: *const xml.Node) ParseError!void {
    g.id = attr(node, "id");
    if (g.id.len == 0) return fail(st.options, "Expected a iD in MRV file");
    g.mol_id = attr(node, "molID");
    if (g.mol_id.len == 0) return fail(st.options, "Expected a molID in MRV file");
}

/// The atoms an `atomRefs` attribute names, found in the group's parent.
fn refAtoms(st: *State, g: *Group, node: *const xml.Node, what: []const u8, missing: []const u8) (ParseError || Allocator.Error)!void {
    const refs = attr(node, "atomRefs");
    if (refs.len == 0) return fail(st.options, what);
    for (try splitRefs(st, refs)) |r| {
        const atom = g.parent.?.findAtomByRef(r) orelse return fail(st.options, missing);
        try g.atoms.append(st.a, atom);
    }
}

fn cleanNumber(comptime T: type, text: []const u8) ?T {
    if (text.len == 0 or !std.mem.eql(u8, std.mem.trim(u8, text, " \t\r\n"), text)) return null;
    return switch (@typeInfo(T)) {
        .int => std.fmt.parseInt(T, text, 10) catch null,
        else => std.fmt.parseFloat(T, text) catch null,
    };
}

fn newGroup(st: *State, role: Role, parent: ?*Group) Allocator.Error!*Group {
    const g = try st.a.create(Group);
    g.* = .{ .role = role, .parent = parent };
    return g;
}

fn readSubMolecule(st: *State, node: *const xml.Node, parent: *Group) (ParseError || Allocator.Error)!*Group {
    const role = attr(node, "role");
    if (role.len == 0) return fail(st.options, "Expected a role for a sub-molecule in MRV file");
    if (std.mem.eql(u8, role, "SuperatomSgroup")) {
        if (attr(node, "atomRefs").len == 0 and node.child("atomArray") != null) {
            const g = try newGroup(st, .superatom, parent);
            try commonIds(st, g, node);
            g.title = attr(node, "title");
            if (g.title.len == 0) return fail(st.options, "Expected  title for a SuperatomSgroup definition in MRV file");
            try mrv.readAtomsAndBonds(st.a, st.options, node, g);
            if (node.child("AttachmentPointArray")) |array| {
                for (array.children) |c| {
                    const bond = attr(&c, "bond");
                    if (bond.len == 0) continue;
                    const ap: AttachmentPoint = .{ .atom = attr(&c, "atom"), .order = attr(&c, "order"), .bond = bond };
                    if (ap.atom.len == 0 or ap.order.len == 0) return fail(st.options, "Expected atom, order and bond, for an AttachmentPoint definition in MRV file");
                    if (g.atomIndex(ap.atom) == null) return fail(st.options, "Atom specification for an AttachmentPoint definition must be in the parent's atom array in MRV file");
                    if (parent.findBondByRef(ap.bond) == null) return fail(st.options, "Bond specification for an AttachmentPoint definition must be in the bond array in MRV file");
                    if (cleanNumber(i32, ap.order) == null) return fail(st.options, "Order for an AttachmentPoint definition must be an integer in MRV file");
                    try g.attachment_points.append(st.a, ap);
                }
            }
            return g;
        }
        const g = try newGroup(st, .superatom_expanded, parent);
        try commonIds(st, g, node);
        const refs = attr(node, "atomRefs");
        if (refs.len > 0) {
            for (try splitRefs(st, refs)) |r| {
                const atom = parent.findAtomByRef(r) orelse return fail(st.options, "AtomRef specification for an SuperatomSgroupExpanded group definition was not found in any parent");
                try g.atoms.append(st.a, atom);
            }
        } else {
            for (parent.atoms.items) |atom| {
                if (std.mem.eql(u8, atom.sgroup_ref, g.id)) try g.atoms.append(st.a, atom);
            }
        }
        g.title = attr(node, "title");
        if (g.title.len == 0) return fail(st.options, "Expected  title for a SuperatomSgroupExpanded definition in MRV file");
        return g;
    }
    if (std.mem.eql(u8, role, "SruSgroup") or std.mem.eql(u8, role, "CopolymerSgroup") or std.mem.eql(u8, role, "ModificationSgroup")) {
        const kind: Role = if (std.mem.eql(u8, role, "SruSgroup")) .sru else if (std.mem.eql(u8, role, "CopolymerSgroup")) .copolymer else .modification;
        const g = try newGroup(st, kind, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a SruSgroup definition in MRV file", "AtomRef specification for an SRU, Copolymer, or Modification group definition was not found in any parent");
        g.title = attr(node, "title");
        if (g.title.len == 0) return fail(st.options, "Expected title for a SruSgroup definition in MRV file");
        g.connect = attr(node, "connect");
        if (g.connect.len == 0) g.connect = "ht";
        const choices = [_][]const u8{ "hh", "ht", "eu" };
        var ok = false;
        for (choices) |c| ok = ok or std.mem.eql(u8, c, g.connect);
        if (!ok) return fail(st.options, "Expected a connect  string of \"hh, ht, eu\" for a SruSgroup definition in MRV file");
        g.correspondence = attr(node, "correspondence");
        const bond_list = attr(node, "bondList");
        if (bond_list.len > 0) {
            for (try splitRefs(st, bond_list)) |r| {
                const bond = parent.findBondByRef(r) orelse return fail(st.options, "BondList specification for an SRU, Copolymer, or Modification group definition was not found in any parent");
                try g.bonds.append(st.a, bond);
            }
        }
        return g;
    }
    if (std.mem.eql(u8, role, "MultipleSgroup")) {
        const g = try newGroup(st, .multiple, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a MultipleSgroup definition in MRV file", "AtomRef specification for a MultipleSgroup definition was not found in any parent");
        try g.parent_atoms.appendSlice(st.a, g.atoms.items);
        g.title = attr(node, "title");
        const n = cleanNumber(i32, g.title);
        if (n == null or n.? <= 0) return fail(st.options, "Expected a positive integer title for a MultipleSgroup definition in MRV file");
        return g;
    }
    if (std.mem.eql(u8, role, "MulticenterSgroup")) {
        const g = try newGroup(st, .multicenter, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a MulticenterSgroup definition in MRV file", "AtomRef specification for a MulticenterSgroup definition was not found in any parent");
        g.center = parent.findAtomByRef(attr(node, "center")) orelse return fail(st.options, "Center specification for a MulticenterSgroup definition was not found in any parent");
        return g;
    }
    if (std.mem.eql(u8, role, "GenericSgroup")) {
        const g = try newGroup(st, .generic, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a GenericSgroup definition in MRV file", "AtomRef specification for a GenericSgroup definition was not found in any parent");
        g.charge = attr(node, "charge");
        if (!std.mem.eql(u8, g.charge, "onAtoms") and !std.mem.eql(u8, g.charge, "onBracket")) {
            return fail(st.options, "Expected  omAtoms or onBracket for a charge attr of a GenericSgroup definition in MRV file");
        }
        return g;
    }
    if (std.mem.eql(u8, role, "MonomerSgroup")) {
        const g = try newGroup(st, .monomer, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a MonomerSgroup definition in MRV file", "AtomRef specification for a MonomerSgroup definition was not found in any parent");
        g.title = attr(node, "title");
        if (g.title.len == 0) return fail(st.options, "Expected  title for a MonomerSgroup definition in MRV file");
        g.charge = attr(node, "charge");
        if (g.charge.len == 0) return fail(st.options, "Expected  omAtoms or onBracket for a charge attr of a MonomerSgroup definition in MRV file");
        return g;
    }
    if (std.mem.eql(u8, role, "DataSgroup")) {
        const g = try newGroup(st, .data, parent);
        try commonIds(st, g, node);
        try refAtoms(st, g, node, "Expected  atomRefs for a DataSgroup definition in MRV file", "AtomRef specification for a DataSgroup definition was not found in any parent");
        g.context = attr(node, "context");
        g.field_name = attr(node, "fieldName");
        g.placement = attr(node, "placement");
        g.units_displayed = node.attr("unitsDisplayed") orelse "Unit not displayed";
        if (g.units_displayed.len == 0) g.units_displayed = "Unit not displayed";
        if (!std.ascii.eqlIgnoreCase(g.units_displayed, "unit displayed") and !std.ascii.eqlIgnoreCase(g.units_displayed, "unit not displayed")) {
            return fail(st.options, "Expected unitsDisplayed to be either \"Unit displayed\" or \"Unit not displayed\" for a DataSgroup definition in MRV file");
        }
        g.query_type = attr(node, "queryType");
        g.query_op = attr(node, "queryOp");
        g.units = attr(node, "units");
        g.field_data = attr(node, "fieldData");
        const x = node.attr("x") orelse "0.0";
        const y = node.attr("y") orelse "0.0";
        if (x.len == 0) return fail(st.options, "Expected x for a DataSgroup definition in MRV file");
        g.x = cleanNumber(f64, x) orelse return fail(st.options, "The value for x must be a floating point value in MRV file");
        if (y.len == 0) return fail(st.options, "Expected y for a DataSgroup definition in MRV file");
        g.y = cleanNumber(f64, y) orelse return fail(st.options, "The value for y must be a floating point value in MRV file");
        return g;
    }
    return fail(st.options, "Unexpected role in MRV file");
}

fn readChildren(st: *State, node: *const xml.Node, g: *Group) (ParseError || Allocator.Error)!void {
    for (node.children) |*c| {
        if (!std.mem.eql(u8, c.name, "molecule")) continue;
        const sub = try readSubMolecule(st, c, g);
        try g.sgroups.append(st.a, sub);
        try readChildren(st, c, sub);
    }
}

/// Reads a `molecule` element and the S-groups inside it. Everything is
/// allocated from `a`, an arena the caller owns.
pub fn read(a: Allocator, options: ReadOptions, node: *const xml.Node) (ParseError || Allocator.Error)!*Group {
    var st: State = .{ .a = a, .options = options };
    const root = try newGroup(&st, .mol, null);
    try mrv.readAtomsAndBonds(a, options, node, root);
    try readChildren(&st, node, root);
    return root;
}

// ---------------------------------------------------------------------------
// Preparation.

const Prep = struct {
    a: Allocator,
    options: ReadOptions,

    fn err(self: *Prep, message: []const u8) ParseError {
        return fail(self.options, message);
    }
};

fn actualParent(g: *const Group) *Group {
    var p = g.parent.?;
    while (p.role == .multiple) p = p.parent.?;
    return p;
}

fn isPassiveForExpansion(g: *const Group) bool {
    return switch (g.role) {
        .superatom, .multiple => false,
        else => true,
    };
}

const InSet = enum { in, not_in, both };

fn inSetOfAtoms(p: *Prep, g: *const Group, set: []const *Atom) ParseError!InSet {
    if (g.role == .superatom) {
        // In the set when the condensed atom in the parent is.
        for (g.parent.?.atoms.items) |a| {
            if (!std.mem.eql(u8, a.sgroup_ref, g.id)) continue;
            for (set) |s| {
                if (std.mem.eql(u8, s.id, a.id)) return .in;
            }
            return .not_in;
        }
        return p.err("No contracted atom found for a superatomSgroup");
    }
    var in = false;
    var out = false;
    for (g.atoms.items) |one| {
        var found = false;
        for (set) |s| {
            if (std.mem.eql(u8, s.id, one.id)) found = true;
        }
        if (found) in = true else out = true;
    }
    if (in and out) return .both;
    return if (in) .in else .not_in;
}

fn sgroupIndexById(list: []const *Group, id: []const u8) ?usize {
    for (list, 0..) |g, i| {
        if (std.mem.eql(u8, g.id, id)) return i;
    }
    return null;
}

fn moveSgroup(p: *Prep, g: *Group, new_parent: *Group, remove_from_old: bool) (ParseError || Allocator.Error)!void {
    const old = g.parent.?;
    const i = sgroupIndexById(old.sgroups.items, g.id) orelse return p.err("Unexpected error - sgroup not found in its parent");
    const found = old.sgroups.items[i];
    try new_parent.sgroups.append(p.a, found);
    if (remove_from_old) _ = old.sgroups.orderedRemove(i);
    g.parent = new_parent;
}

fn promoteChild(p: *Prep, g: *Group) (ParseError || Allocator.Error)!void {
    return moveSgroup(p, g, g.parent.?.parent.?, true);
}

fn removeFromAncestors(p: *Prep, start: *Group, stop: *Group, atom: *Atom) ParseError!void {
    var this_parent = start;
    while (true) {
        const i = indexOfPtr(Atom, this_parent.atoms.items, atom) orelse return p.err("Unexpected error: assertion failed");
        _ = this_parent.atoms.orderedRemove(i);
        if (this_parent.role == .multiple) {
            const j = indexOfPtr(Atom, this_parent.parent_atoms.items, atom) orelse return p.err("Unexpected error: assertion failed");
            _ = this_parent.parent_atoms.orderedRemove(j);
        }
        if (this_parent == stop) break;
        this_parent = this_parent.parent orelse return p.err("Unexpected error: assertion failed");
    }
}

fn copyAtom(p: *Prep, src: *const Atom, id: []const u8) Allocator.Error!*Atom {
    const c = try p.a.create(Atom);
    c.* = src.*;
    c.id = id;
    return c;
}

fn idPlus(p: *Prep, id: []const u8, suffix: []const u8) Allocator.Error![]const u8 {
    return std.mem.concat(p.a, u8, &.{ id, suffix });
}

/// RDKit's `copyMol`: a copy of a child of a multiple group for one
/// replicate, which finds its atoms (and bonds) among the new ones.
fn copyChild(p: *Prep, g: *Group, suffix: []const u8) (ParseError || Allocator.Error)!*Group {
    const parent = g.parent.?;
    const out = try p.a.create(Group);
    out.* = .{ .role = g.role, .parent = parent };
    try parent.sgroups.append(p.a, out);
    out.mol_id = try idPlus(p, g.mol_id, suffix);
    const missing_atom = "unexpected error - new atom not found in parent";
    const missing_bond = "unexpected error - new bond not found in parent";
    switch (g.role) {
        .data => {
            out.id = try idPlus(p, g.id, suffix);
            out.context = g.context;
            out.field_name = g.field_name;
            out.placement = g.placement;
            out.units_displayed = g.units_displayed;
            out.units = g.units;
            out.field_data = g.field_data;
            out.query_type = g.query_type;
            out.query_op = g.query_op;
            out.x = g.x;
            out.y = g.y;
            for (g.atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, parent.atoms.items[i]);
            }
        },
        .sru, .copolymer, .modification => {
            // The copy keeps no id, as in RDKit.
            out.title = g.title;
            out.connect = g.connect;
            out.correspondence = g.correspondence;
            const actual = actualParent(g);
            for (g.atoms.items) |a| {
                const i = actual.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, actual.atoms.items[i]);
            }
            for (g.bonds.items) |b| {
                const i = actual.bondIndex(try idPlus(p, b.id, suffix)) orelse return p.err(missing_bond);
                try out.bonds.append(p.a, actual.bonds.items[i]);
            }
        },
        .multiple => {
            out.id = try idPlus(p, g.id, suffix);
            out.title = g.title;
            for (g.atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, parent.atoms.items[i]);
            }
            for (g.parent_atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.parent_atoms.append(p.a, parent.atoms.items[i]);
            }
            for (g.bonds.items) |b| {
                const i = parent.bondIndex(try idPlus(p, b.id, suffix)) orelse return p.err(missing_bond);
                try out.bonds.append(p.a, parent.bonds.items[i]);
            }
            out.is_expanded = g.is_expanded;
        },
        .multicenter => {
            out.id = g.id;
            for (g.atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, parent.atoms.items[i]);
            }
            const c = parent.atomIndex(try idPlus(p, g.center.?.id, suffix)) orelse return p.err(missing_atom);
            out.center = parent.atoms.items[c];
        },
        .generic => {
            out.id = try idPlus(p, g.id, suffix);
            for (g.atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, parent.atoms.items[i]);
            }
        },
        .monomer => {
            out.id = try idPlus(p, g.id, suffix);
            out.title = g.title;
            out.charge = g.charge;
            for (g.atoms.items) |a| {
                const i = parent.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, parent.atoms.items[i]);
            }
        },
        .superatom_expanded => {
            out.id = try idPlus(p, g.id, suffix);
            out.title = g.title;
            const actual = actualParent(g);
            for (g.atoms.items) |a| {
                const i = actual.atomIndex(try idPlus(p, a.id, suffix)) orelse return p.err(missing_atom);
                try out.atoms.append(p.a, actual.atoms.items[i]);
            }
            for (g.bonds.items) |b| {
                const i = actual.bondIndex(try idPlus(p, b.id, suffix)) orelse return p.err(missing_bond);
                try out.bonds.append(p.a, actual.bonds.items[i]);
            }
        },
        .superatom, .mol => return p.err("Internal error:  copying a SuperatomSgroup"),
    }
    return out;
}

/// The most atoms a molecule may have after a MultipleSgroup is expanded.
pub const max_multiple_atoms: usize = 10_000;

fn expandMultiple(p: *Prep, g: *Group) (ParseError || Allocator.Error)!void {
    if (g.is_expanded) return;
    const a = p.a;
    var original_connectors: std.ArrayList([]const u8) = .empty;
    var connector_atoms: [2][]const u8 = .{ "", "" };
    var outside_connector_atom: []const u8 = "";
    var bonds_in_group: std.ArrayList(*Bond) = .empty;
    g.bonds_outside.clearRetainingCapacity();
    const actual = actualParent(g);

    for (actual.bonds.items) |bond| {
        const in1 = g.atomIndex(bond.begin) != null;
        const in2 = g.atomIndex(bond.end) != null;
        if (in1 and in2) {
            try bonds_in_group.append(a, bond);
        } else if (in1) {
            try original_connectors.append(a, bond.begin);
            try g.bonds_outside.append(a, bond);
            outside_connector_atom = bond.end;
        } else if (in2) {
            try original_connectors.append(a, bond.end);
            try g.bonds_outside.append(a, bond);
            outside_connector_atom = bond.begin;
        }
    }
    if (g.bonds_outside.items.len != 2 and g.bonds_outside.items.len != 0) {
        return p.err("Error - there must be zero or two bonds from the group to atoms not in the group");
    }

    // Not RDKit, which reads past the end of the atoms here: a contracted
    // superatom without atoms, expanded before this group, can have taken
    // the last atom of the molecule with it.
    if (actual.atoms.items.len == 0) return p.err("MultipleSgroup in a molecule without atoms");
    var highest: usize = 0;
    for (g.atoms.items) |atom| {
        const index = actual.atomIndex(atom.id) orelse 0;
        if (index > highest) highest = index;
    }
    var last_atom: *Atom = actual.atoms.items[highest];

    const copy_count: usize = @intCast(cleanNumber(i32, g.title).?);
    // Not RDKit: the copies make the molecule grow without bound (and the
    // insertions take quadratic time), so a group may expand to at most
    // `max_multiple_atoms` atoms in all.
    if (copy_count > 1 and (copy_count - 1) * g.parent_atoms.items.len + actual.atoms.items.len > max_multiple_atoms) {
        return p.err(std.fmt.comptimePrint("MultipleSgroup expands the molecule to more than {d} atoms", .{max_multiple_atoms}));
    }
    if (g.bonds_outside.items.len == 2) connector_atoms[1] = original_connectors.items[1];

    var copy_index: usize = 2;
    while (copy_index <= copy_count) : (copy_index += 1) {
        const suffix = try std.fmt.allocPrint(a, "_{s}:{d}", .{ g.id, copy_index });
        // The atoms of the group may grow while copies are made; copy the
        // original set.
        const originals = try a.dupe(*Atom, g.parent_atoms.items);
        for (originals) |parent_atom| {
            const copy = try copyAtom(p, parent_atom, try idPlus(p, parent_atom.id, suffix));
            if (parent_atom.sgroup_ref.len > 0) copy.sgroup_ref = try idPlus(p, parent_atom.sgroup_ref, suffix);
            var this_parent = g.parent.?;
            while (true) {
                try insertAfterOrEnd(a, &this_parent.atoms, last_atom, copy);
                if (this_parent.role == .multiple) try insertAfterOrEnd(a, &this_parent.parent_atoms, last_atom, copy);
                if (this_parent == actual) break;
                this_parent = this_parent.parent orelse return p.err("Unexpected error: assertion failed");
            }
            last_atom = copy;
            try g.atoms.append(a, copy);
        }

        for (bonds_in_group.items) |parent_bond| {
            const copy = try a.create(Bond);
            copy.* = parent_bond.*;
            copy.id = try idPlus(p, parent_bond.id, suffix);
            copy.begin = try idPlus(p, parent_bond.begin, suffix);
            copy.end = try idPlus(p, parent_bond.end, suffix);
            try actual.bonds.append(a, copy);
        }

        var i = g.sgroups.items.len;
        while (i > 0) {
            i -= 1;
            const copied = try copyChild(p, g.sgroups.items[i], suffix);
            try moveSgroup(p, copied, g.parent.?, true);
        }

        if (g.bonds_outside.items.len == 2) {
            connector_atoms[0] = try idPlus(p, original_connectors.items[0], suffix);
            const src = g.bonds_outside.items[0];
            const connector = try a.create(Bond);
            connector.* = src.*;
            connector.id = try idPlus(p, src.id, suffix);
            connector.begin = connector_atoms[0];
            connector.end = connector_atoms[1];
            try actual.bonds.append(a, connector);
            connector_atoms[1] = try idPlus(p, original_connectors.items[1], suffix);
        }
    }

    if (g.bonds_outside.items.len == 2) {
        g.bonds_outside.items[1].begin = outside_connector_atom;
        g.bonds_outside.items[1].end = connector_atoms[1];
    }

    var i = g.sgroups.items.len;
    while (i > 0) {
        i -= 1;
        try promoteChild(p, g.sgroups.items[i]);
    }
    g.is_expanded = true;
}

fn convertSuperatom(p: *Prep, g: *Group) (ParseError || Allocator.Error)!void {
    const a = p.a;
    const parent = g.parent.?;
    const expanded = try newGroupIn(a, .superatom_expanded, parent);
    try parent.sgroups.append(a, expanded);
    expanded.title = g.title;
    expanded.id = g.id;
    expanded.mol_id = g.mol_id;

    const actual = actualParent(g);
    const coords = g.has2dCoords();
    var dummy: ?*Atom = null;
    for (actual.atoms.items) |atom| {
        if (std.mem.eql(u8, atom.sgroup_ref, g.id)) {
            dummy = atom;
            break;
        }
    }
    const dummy_atom = dummy orelse return p.err("No contracted atom found for a superatomSgroup");

    // Siblings that contain the dummy atom get the atoms of the group.
    for (parent.sgroups.items) |sibling| {
        if (sibling == g) continue;
        if (indexOfPtr(Atom, sibling.atoms.items, dummy_atom)) |at| {
            _ = sibling.atoms.orderedRemove(at);
            for (g.atoms.items) |atom| try sibling.atoms.append(a, atom);
        }
    }

    var attached: usize = 0;
    var center: [2]f64 = .{ 0, 0 };
    for (actual.bonds.items) |bond| {
        var other: []const u8 = "";
        if (std.mem.eql(u8, bond.begin, dummy_atom.id)) {
            other = bond.end;
        } else if (std.mem.eql(u8, bond.end, dummy_atom.id)) {
            other = bond.begin;
        }
        if (other.len == 0) continue;
        var point: ?AttachmentPoint = null;
        for (g.attachment_points.items) |ap| {
            if (std.mem.eql(u8, ap.bond, bond.id)) {
                point = ap;
                break;
            }
        }
        const ap = point orelse return p.err("No attachment point found for bond to the condensed atom in a superatomSgroup");
        const idx = g.atomIndex(ap.atom) orelse return p.err("Attachment atom not found in the superatomsGroup");
        attached += 1;
        if (coords) {
            const xy = g.atoms.items[idx].xy.?;
            center[0] += xy[0];
            center[1] += xy[1];
        }
    }

    if (coords) {
        var offset: [2]f64 = .{ 0, 0 };
        const dummy_xy = dummy_atom.xy orelse .{ 0, 0 };
        if (attached > 0) {
            const n: f64 = @floatFromInt(attached);
            offset = .{ dummy_xy[0] - center[0] / n, dummy_xy[1] - center[1] / n };
        } else {
            var c: [2]f64 = .{ 0, 0 };
            for (g.atoms.items) |atom| {
                c[0] += atom.xy.?[0];
                c[1] += atom.xy.?[1];
            }
            const n: f64 = @floatFromInt(g.atoms.items.len);
            offset = .{ dummy_xy[0] - c[0] / n, dummy_xy[1] - c[1] / n };
        }
        for (g.atoms.items) |atom| {
            atom.xy = .{ atom.xy.?[0] + offset[0], atom.xy.?[1] + offset[1] };
        }
    }

    // Remove the dummy atom from the parents up to the real one.
    try removeFromAncestors(p, parent, actual, dummy_atom);

    for (g.atoms.items) |sub| {
        var this_parent = parent;
        while (true) {
            try this_parent.atoms.append(a, sub);
            if (this_parent.role == .multiple) try this_parent.parent_atoms.append(a, sub);
            if (this_parent == actual) break;
            this_parent = this_parent.parent orelse return p.err("Unexpected error: assertion failed");
        }
        try expanded.atoms.append(a, sub);
    }
    for (g.bonds.items) |bond| try actual.bonds.append(a, bond);

    // The bonds the dummy atom had now end on the attachment atoms.
    for (g.attachment_points.items) |ap| {
        const bi = actual.bondIndex(ap.bond) orelse return p.err("Bond specification for an AttachmentPoint definition was not found in the bond array in MRV file");
        const bond = actual.bonds.items[bi];
        try expanded.bonds.append(a, bond);
        if (actual.atomIndex(bond.begin) == null) {
            bond.begin = ap.atom;
        } else if (actual.atomIndex(bond.end) == null) {
            bond.end = ap.atom;
        } else {
            return p.err("Bond from attachment point did not have a missing atom in MRV file");
        }
    }

    g.attachment_points.clearRetainingCapacity();
    g.atoms.clearRetainingCapacity();
    g.bonds.clearRetainingCapacity();

    for (g.sgroups.items) |child| try moveSgroup(p, child, actual, false);
    g.sgroups.clearRetainingCapacity();
    const at = sgroupIndexById(parent.sgroups.items, g.id) orelse return p.err("Unexpected error: assertion failed");
    _ = parent.sgroups.orderedRemove(at);
}

fn newGroupIn(a: Allocator, role: Role, parent: ?*Group) Allocator.Error!*Group {
    const g = try a.create(Group);
    g.* = .{ .role = role, .parent = parent };
    return g;
}

fn processMulticenter(p: *Prep, g: *Group) (ParseError || Allocator.Error)!void {
    const actual = actualParent(g);
    const center = g.center.?;
    // The bonds to the dummy atom go.
    var i: usize = 0;
    while (i < actual.bonds.items.len) {
        const bond = actual.bonds.items[i];
        if (std.mem.eql(u8, bond.begin, center.id) or std.mem.eql(u8, bond.end, center.id)) {
            _ = actual.bonds.orderedRemove(i);
        } else i += 1;
    }
    // It may be gone already, with another multicenter group.
    if (indexOfPtr(Atom, actual.atoms.items, center) != null) {
        try removeFromAncestors(p, g.parent.?, actual, center);
    }
    var this_parent = g.parent.?;
    while (true) {
        const at = sgroupIndexById(this_parent.sgroups.items, g.id) orelse return p.err("Unexpected error: assertion failed");
        _ = this_parent.sgroups.orderedRemove(at);
        if (this_parent == actual) break;
        this_parent = this_parent.parent orelse return p.err("Unexpected error: assertion failed");
    }
}

fn prepGroup(p: *Prep, g: *Group) (ParseError || Allocator.Error)!void {
    // Fix the children first; fixing one can add groups to this level.
    var done: std.ArrayList([]const u8) = .empty;
    var all_done = false;
    while (!all_done) {
        all_done = true;
        for (g.sgroups.items) |child| {
            var seen = false;
            for (done.items) |d| seen = seen or std.mem.eql(u8, d, child.mol_id);
            if (seen) continue;
            try done.append(p.a, child.mol_id);
            try prepGroup(p, child);
            all_done = false;
            break;
        }
    }
    const parent = g.parent orelse return;

    // A group that does not belong under its parent moves up a level.
    if (parent.parent != null) {
        if (isPassiveForExpansion(parent)) {
            try promoteChild(p, g);
            return;
        }
        switch (try inSetOfAtoms(p, g, parent.atoms.items)) {
            .not_in => {
                try promoteChild(p, g);
                return;
            },
            .in => {},
            .both => return p.err("Child sGroup has atoms both in the parent and NOT in the parent"),
        }
    }

    switch (g.role) {
        .superatom => try convertSuperatom(p, g),
        .multicenter => try processMulticenter(p, g),
        .multiple => try expandMultiple(p, g),
        else => {},
    }
}

/// Expands contracted superatoms and multiple groups and removes multicenter
/// dummy atoms, as RDKit does before it builds the molecule. The atoms and
/// bonds of `root` are then the molecule's.
pub fn prepare(a: Allocator, options: ReadOptions, root: *Group) (ParseError || Allocator.Error)!void {
    var p: Prep = .{ .a = a, .options = options };
    try prepGroup(&p, root);
}

/// Per atom of `root`, after `prepare`: whether a bond that an S-group
/// lists as crossing its boundary ends there (RDKit's `XBOND`: a bond of
/// the group's bond list with one end among its atoms). RDKit's `removeHs`
/// keeps a hydrogen atom at such a bond: it caps the group.
pub fn boundaryAtoms(a: Allocator, root: *const Group) Allocator.Error![]bool {
    const out = try a.alloc(bool, root.atoms.items.len);
    @memset(out, false);
    for (root.sgroups.items) |g| {
        // What RDKit puts in the substance group's bond list.
        const listed = if (g.role == .multiple) g.bonds_outside.items else g.bonds.items;
        for (listed) |bond| {
            const begin = root.atomIndex(bond.begin) orelse continue;
            const end = root.atomIndex(bond.end) orelse continue;
            if (g.hasAtom(root.atoms.items[begin]) == g.hasAtom(root.atoms.items[end])) continue;
            out[begin] = true;
            out[end] = true;
        }
    }
    return out;
}

/// One S-group as the file leaves it after `prepare`: its kind and the
/// atoms and bonds, as indices into the molecule's atoms and bonds. What
/// RDKit keeps in a `SubstanceGroup` for the same group, and what
/// `mrv.WriteOptions.sgroups` takes to write the groups again.
pub const Sgroup = struct {
    role: Role,
    id: []const u8 = "",
    /// Superatom, SRU-like, monomer and multiple groups (a multiple
    /// group's is its count).
    title: []const u8 = "",
    /// SRU-like groups: `ht`, `hh` or `eu`.
    connect: []const u8 = "",
    atoms: []const u32 = &.{},
    /// SRU-like groups: the crossing bonds (`bondList`).
    bonds: []const u32 = &.{},
    /// Multiple groups: the atoms of the one copy the file drew.
    parent_atoms: []const u32 = &.{},
    /// Data groups.
    context: []const u8 = "",
    field_name: []const u8 = "",
    placement: []const u8 = "",
    units_displayed: []const u8 = "",
    field_data: []const u8 = "",
    units: []const u8 = "",
    query_type: []const u8 = "",
    query_op: []const u8 = "",
    x: f64 = 0,
    y: f64 = 0,
};

/// The S-groups directly under the root, after `prepare`.
pub fn summarize(a: Allocator, root: *const Group) Allocator.Error![]Sgroup {
    var out: std.ArrayList(Sgroup) = .empty;
    for (root.sgroups.items) |g| {
        var atoms: std.ArrayList(u32) = .empty;
        for (g.atoms.items) |atom| {
            if (root.atomIndex(atom.id)) |i| try atoms.append(a, @intCast(i));
        }
        var parent_atoms: std.ArrayList(u32) = .empty;
        for (g.parent_atoms.items) |atom| {
            if (root.atomIndex(atom.id)) |i| try parent_atoms.append(a, @intCast(i));
        }
        var bonds: std.ArrayList(u32) = .empty;
        for (g.bonds.items) |bond| {
            if (root.bondIndex(bond.id)) |i| try bonds.append(a, @intCast(i));
        }
        try out.append(a, .{
            .role = g.role,
            .id = g.id,
            .title = g.title,
            .connect = g.connect,
            .atoms = atoms.items,
            .bonds = bonds.items,
            .parent_atoms = parent_atoms.items,
            .context = g.context,
            .field_name = g.field_name,
            .placement = g.placement,
            .units_displayed = g.units_displayed,
            .field_data = g.field_data,
            .units = g.units,
            .query_type = g.query_type,
            .query_op = g.query_op,
            .x = g.x,
            .y = g.y,
        });
    }
    return out.items;
}
