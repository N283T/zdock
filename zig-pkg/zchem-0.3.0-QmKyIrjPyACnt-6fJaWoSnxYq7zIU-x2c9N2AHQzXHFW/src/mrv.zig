//! Marvin documents (MRV, ChemAxon's dialect of CML), after RDKit's
//! `MarvinParser.cpp` and `MarvinWriter.cpp` (Tad Hurst, Greg Landrum),
//! for molecules and reactions.
//!
//! Reading takes the first `MChemicalStruct` of each `MDocument` (RDKit
//! reads the first document only; a file of several, as `writeDocument`
//! makes them, gives one molecule for each). Atoms come in two forms: one
//! `<atom>` element each, or lists
//! in the attributes of `atomArray` (`atomID`, `elementType`, `x2`, `y2`,
//! `formalCharge`, `isotope`, `radical`, `hydrogenCount`, `mrvValence`,
//! `mrvMap`, `mrvStereoGroup`). Bonds are `<bond>` elements (`atomRefs2`,
//! `order` 1, 2, 3 or A, `convention` for dative bonds, `bondStereo` W or H
//! or an MDL convention); the attribute-list form of `bondArray`
//! (`atomRef1`, `atomRef2`, `order`) is read too, which RDKit does not do.
//! Tetrahedral centres come from the wedges of 2D coordinates or from 3D
//! coordinates, double bonds from the coordinates; `cisTrans` is not read, as
//! in RDKit. A molecule with both 2D and 3D coordinates keeps one set: the 2D
//! one when it has wedges, else the 3D one. Hydrogens are folded into counts
//! as `mrvValence` says. `rgroupRef` atoms become dummy atoms with the
//! number as isotope, as in RDKit.
//!
//! S-groups (the nested `molecule` elements with a `role`) are read as
//! RDKit's `prepSgroupsForRDKit` leaves them (`mrv_sgroup.zig`): contracted
//! superatoms are expanded in place of the atom that stands for them,
//! multiple groups replicated, multicenter dummy atoms removed. Repeat units
//! (`SruSgroup`) are kept for `parseRaw` (`mol_enumerator`); the other
//! groups (data, generic, monomer, copolymer, modification, the expanded
//! superatom) change nothing and are not kept, as a `Mol` has nowhere to
//! carry them; `parseWithSgroups` returns them beside the molecule and
//! `WriteOptions.sgroups` writes them (`mrv_sgroup_write.zig`).
//!
//! A query bond (`queryType` SD, SA, DA, Any) in a molecule is a bond of
//! unspecified type (`~`, as RDKit's SMILES writer shows it) and `parseQuery`
//! reads the molecule as a query (`molfile_query`, the features of a Mol
//! block), as `zchem smarts --from-mol` and `zchem match --query-mol` do.
//!
//! Reactions (`cml/MDocument/MChemicalStruct/reaction`: `reactantList`,
//! `agentList` and `productList` of `molecule` elements) are read by
//! `parseReaction` as RDKit's `ReactionFromMrvBlock` does with its default
//! parameters: nothing is sanitized and hydrogens stay, wedges give chirality
//! tags, and the reactant and product atoms are matched as RDKit matches the
//! atomic-number queries it makes of them (as for an RXN file: the
//! templates are `reaction_io.ChemicalReaction`s of origin `mdl`). Inside a
//! reaction `*` and `R` atoms are query atoms and `queryType` SD, SA, DA and
//! Any are query bonds. The arrow, the plus signs and the text boxes
//! are not read, as in RDKit. `reaction_io` writes them as SMARTS, SMILES
//! and RXN; `mrv_reaction.zig` writes Marvin documents.
//!
//! Writing gives one `<atom>` per atom with 2D or 3D coordinates, kekulized
//! bonds, wedges chosen as the Molfile writer does, radicals, isotopes,
//! atom maps, stereo groups and, where the hydrogen count cannot follow from
//! the bonds, `mrvValence`. A molecule without coordinates is drawn first.
//! A file of several molecules is `header`, a `writeDocument` for each one
//! and `footer`: one `cml` element with an `MDocument` for each molecule
//! (RDKit writes one molecule per file; a `molecule` element next to
//! another inside one `MChemicalStruct` would be one drawing, not records).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const mol_mod = @import("mol.zig");
const json = @import("json.zig");
const xml = @import("xml.zig");
const builder = @import("builder.zig");
const coord_stereo = @import("coord_stereo.zig");
const atrop = @import("atrop.zig");
const depict = @import("depict.zig");
const element = @import("element.zig");
const kekulize = @import("kekulize.zig");
const molfile = @import("molfile.zig");
const molfile_query = @import("molfile_query.zig");
const rio = @import("reaction_io.zig");
const rxn_mdl = @import("reaction_mdl.zig");
const sanitize_mod = @import("sanitize.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;
const Wedge = coord_stereo.Wedge;

pub const ReadOptions = json.ReadOptions;
pub const Document = json.Document;
pub const ParseError = error{
    /// The text is not XML.
    InvalidXml,
    /// XML, but not a molecule RDKit would read.
    BadFormat,
} || sanitize_mod.SanitizeError;

pub const WriteError = error{
    /// A bond order Marvin has no word for.
    UnsupportedBondOrder,
    /// S-groups that cannot be written: an index outside the molecule, a
    /// group that holds part of a superatom.
    InvalidSgroup,
} || Allocator.Error || Io.Writer.Error;

pub const WriteOptions = struct {
    /// Draw a molecule that has no coordinates (2D, with wedges for its
    /// stereocentres). Without it the molecule is written without positions
    /// and without stereo.
    generate_coords: bool = true,
    /// S-groups of the molecule, atoms and bonds as its indices (what
    /// `parseSgroups` reads): written as RDKit's `MolToMrvBlock` writes
    /// substance groups, superatoms contracted to an `R` atom and a
    /// molecule of their own, multiple groups to one copy.
    sgroups: []const sg.Sgroup = &.{},
};

const radical_names = [_]struct { []const u8, u8 }{
    .{ "monovalent", 1 },
    .{ "divalent", 2 },
    .{ "divalent1", 2 },
    .{ "divalent3", 2 },
    .{ "trivalent", 3 },
    .{ "trivalent2", 3 },
    .{ "trivalent4", 3 },
    .{ "4", 4 },
};

const sg = @import("mrv_sgroup.zig");
const sgw = @import("mrv_sgroup_write.zig");
const mrv_reaction = @import("mrv_reaction.zig");
const Atom = sg.Atom;
const Kind = sg.Kind;
const Bond = sg.Bond;

/// What `buildMolecule` reports beyond the molecule when it reads a
/// template of a reaction: which atoms are `*` or R groups and which bonds
/// are query bonds (`queryType` SD, SA, DA or Any, as Molfile bond types 5
/// to 8), and the wedges, for the stereo perception the caller runs. A
/// molecule read with it may carry query bonds and is not perceived. The
/// slices are allocated from `allocator`, an arena the caller owns.
pub const Details = struct {
    allocator: Allocator,
    /// Per atom: `elementType="*"`.
    star: []bool = &.{},
    /// Per atom: the `rgroupRef` of an R group atom, else -1.
    rgroup: []i32 = &.{},
    /// Per bond: 0, or the Molfile type (5 to 8) of the query bond.
    query_bond: []u8 = &.{},
    /// Per bond: the stereo mark.
    wedges: []Wedge = &.{},
    /// The S-groups of the molecule left after the superatoms are expanded
    /// and the multiple groups replicated, atoms and bonds as indices of
    /// the molecule.
    sgroups: []sg.Sgroup = &.{},
};

fn fail(options: ReadOptions, message: []const u8) ParseError {
    if (options.diagnostic) |d| d.* = .{ .message = message };
    return error.BadFormat;
}

/// `getCleanNumber`: the whole text is the number, no blanks.
fn number(comptime T: type, text: []const u8) ?T {
    if (text.len == 0 or !std.mem.eql(u8, std.mem.trim(u8, text, " \t\r\n"), text)) return null;
    return switch (@typeInfo(T)) {
        .int => std.fmt.parseInt(T, text, 10) catch null,
        // Not finite: no position (and the writers could not write one).
        else => if (std.fmt.parseFloat(T, text)) |v| (if (std.math.isFinite(v)) v else null) else |_| null,
    };
}

fn sameIgnoreCase(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

/// The list attribute `name` of an element, split at blanks.
fn list(node: *const xml.Node, name: []const u8) ?std.mem.TokenIterator(u8, .any) {
    const value = node.attr(name) orelse return null;
    if (value.len == 0) return null;
    return std.mem.tokenizeAny(u8, value, " \t\r\n");
}

fn attrOr(node: *const xml.Node, name: []const u8) []const u8 {
    return node.attr(name) orelse "";
}

fn nth(node: *const xml.Node, name: []const u8, index: usize) ?[]const u8 {
    var it = list(node, name) orelse return null;
    var k: usize = 0;
    while (it.next()) |t| : (k += 1) {
        if (k == index) return t;
    }
    return null;
}

fn parseAtomLong(options: ReadOptions, node: *const xml.Node) ParseError!Atom {
    var a: Atom = .{};
    a.id = node.attr("id") orelse "";
    a.element = node.attr("elementType") orelse "";
    if (a.id.len == 0 or a.element.len == 0) return fail(options, "Expected id, elementType for an atom definition in MRV file");
    const x2 = node.attr("x2") orelse "";
    const y2 = node.attr("y2") orelse "";
    if (x2.len > 0 and y2.len > 0) {
        a.xy = .{
            number(f64, x2) orelse return fail(options, "The values x2 and y2 must be large floats in MRV file"),
            number(f64, y2) orelse return fail(options, "The values x2 and y2 must be large floats in MRV file"),
        };
    }
    const x3 = node.attr("x3") orelse "";
    const y3 = node.attr("y3") orelse "";
    const z3 = node.attr("z3") orelse "";
    if (x3.len > 0 and y3.len > 0 and z3.len > 0) {
        const bad = "The values x3, y3, and z3 must be large floats in MRV file";
        a.xyz = .{
            number(f64, x3) orelse return fail(options, bad),
            number(f64, y3) orelse return fail(options, bad),
            number(f64, z3) orelse return fail(options, bad),
        };
    }
    if (node.attr("formalCharge")) |t| {
        if (t.len > 0) a.charge = number(i32, t) orelse return fail(options, "The value for formalCharge must be an integer in MRV file");
    }
    a.radical = node.attr("radical") orelse "";
    if (a.radical.len > 0 and radicalElectrons(a.radical) == null) return fail(options, "Unknown radical in MRV file");
    if (node.attr("isotope")) |t| {
        if (t.len > 0) {
            const n = number(i32, t) orelse return fail(options, "The value for isotope must be a positive number in MRV file");
            if (n <= 0) return fail(options, "The value for isotope must be a positive number in MRV file");
            a.isotope = @intCast(n);
        }
    }
    if (node.attr("mrvValence")) |t| {
        if (t.len > 0) {
            a.valence = number(i32, t) orelse -1;
            if (a.valence < 0) return fail(options, "The value for mrvValence must be a positive number in MRV file");
        }
    }
    if (node.attr("hydrogenCount")) |t| {
        if (t.len > 0) {
            a.hydrogens = number(i32, t) orelse -1;
            if (a.hydrogens < 0) return fail(options, "The value for hydrogenCount must be a non-negative number in MRV file");
        }
    }
    if (node.attr("rgroupRef")) |t| a.rgroup = number(i32, t) orelse -1;
    a.stereo_group = node.attr("mrvStereoGroup") orelse "";
    if (std.mem.eql(u8, a.stereo_group, "0")) a.stereo_group = "";
    if (node.attr("mrvMap")) |t| {
        if (t.len > 0) {
            const n = number(i32, t) orelse return fail(options, "The value for mrvMap must be an integer in MRV file");
            if (n <= 0) return fail(options, "The value for mrvMap must be a positive integer in MRV file");
            a.map = @intCast(n);
        }
    }
    a.sgroup_ref = node.attr("sgroupRef") orelse "";
    return a;
}

fn radicalElectrons(name: []const u8) ?u8 {
    for (radical_names) |r| {
        if (std.mem.eql(u8, r[0], name)) return r[1];
    }
    return null;
}

fn parseAtomShort(options: ReadOptions, node: *const xml.Node, ids: []const []const u8, index: usize) ParseError!Atom {
    var a: Atom = .{};
    a.id = ids[index];
    a.element = nth(node, "elementType", index) orelse "";
    if (a.element.len == 0) return fail(options, "There must be an element type for each atom id");
    if (nth(node, "x2", index)) |x| {
        if (nth(node, "y2", index)) |y| {
            const bad = "The values x2 and y2 must be large floats in MRV file";
            a.xy = .{ number(f64, x) orelse return fail(options, bad), number(f64, y) orelse return fail(options, bad) };
        }
    }
    if (nth(node, "formalCharge", index)) |t| a.charge = number(i32, t) orelse return fail(options, "The value for formalCharge must be an integer in MRV file");
    if (nth(node, "isotope", index)) |t| {
        const n = number(i32, t) orelse return fail(options, "The value for isotope must be an integer in MRV file");
        a.isotope = if (n > 0) @intCast(n) else 0;
    }
    if (nth(node, "mrvValence", index)) |t| {
        if (!std.mem.eql(u8, t, "-")) a.valence = number(i32, t) orelse return fail(options, "The value for mrvValence must be an integer in MRV file");
    }
    if (nth(node, "hydrogenCount", index)) |t| {
        if (!std.mem.eql(u8, t, "-")) a.hydrogens = number(i32, t) orelse return fail(options, "The value for hydrogenCount must be an integer in MRV file");
    }
    if (nth(node, "radical", index)) |t| {
        if (!std.mem.eql(u8, t, "0")) {
            if (radicalElectrons(t) == null) return fail(options, "Unknown radical in MRV file");
            a.radical = t;
        }
    }
    if (nth(node, "rgroupRef", index)) |t| a.rgroup = number(i32, t) orelse return fail(options, "rgroupRef value must be an integer in MRV file");
    if (nth(node, "mrvStereoGroup", index)) |t| {
        if (!std.mem.eql(u8, t, "0")) a.stereo_group = t;
    }
    if (nth(node, "mrvMap", index)) |t| {
        const n = number(i32, t) orelse return fail(options, "The value for mrvMap must be a non-negative integer in MRV file");
        if (n < 0) return fail(options, "The value for mrvMap must be a non-negative integer in MRV file");
        a.map = @intCast(n);
    }
    if (nth(node, "sgroupRef", index)) |t| {
        if (!std.mem.eql(u8, t, "0")) a.sgroup_ref = t;
    }
    return a;
}

fn parseKind(options: ReadOptions, order: []const u8, query: []const u8, convention: []const u8) ParseError!Kind {
    if (query.len > 0) {
        if (sameIgnoreCase(query, "SD")) return .sd;
        if (sameIgnoreCase(query, "SA")) return .sa;
        if (sameIgnoreCase(query, "DA")) return .da;
        if (sameIgnoreCase(query, "ANY")) return .any;
        return fail(options, "unrecognized query bond type in MRV File");
    }
    if (convention.len > 0) {
        if (sameIgnoreCase(convention, "cxn:coord")) return .dative;
        if (sameIgnoreCase(convention, "cxn:hydrogen")) return .hydrogen;
        return fail(options, "unrecognized convention in MRV file");
    }
    if (std.mem.eql(u8, order, "1")) return .single;
    if (std.mem.eql(u8, order, "2")) return .double;
    if (std.mem.eql(u8, order, "3")) return .triple;
    if (std.mem.eql(u8, order, "A") or std.mem.eql(u8, order, "a")) return .aromatic;
    if (order.len == 0) return fail(options, "bond must have one of: order, queryType, or convention in MRV File");
    return fail(options, "unrecognized bond type in MRV File");
}

fn parseBondElement(options: ReadOptions, node: *const xml.Node, atoms: []const *Atom) ParseError!Bond {
    const bond_id = attrOr(node, "id");
    if (bond_id.len == 0) return fail(options, "Expected id for an bond definition in MRV file");
    const refs = node.attr("atomRefs2") orelse "";
    var it = std.mem.tokenizeAny(u8, refs, " \t\r\n");
    const first = it.next() orelse return fail(options, "atomRefs2 must contain two atom refs that must appear in the atoms array in MRV file");
    const second = it.next() orelse return fail(options, "atomRefs2 must contain two atom refs that must appear in the atoms array in MRV file");
    if (it.next() != null or !hasAtomId(atoms, first) or !hasAtomId(atoms, second)) {
        return fail(options, "atomRefs2 must contain two atom refs that must appear in the atoms array in MRV file");
    }
    const order = node.attr("order") orelse "";
    if (order.len > 0 and !std.mem.eql(u8, order, "1") and !std.mem.eql(u8, order, "2") and !std.mem.eql(u8, order, "3") and !std.mem.eql(u8, order, "A")) {
        return fail(options, "Expected one of 1, 2, 3, A for order for an bond definition in MRV file");
    }
    var bond: Bond = .{
        .id = bond_id,
        .begin = first,
        .end = second,
        .kind = try parseKind(options, order, node.attr("queryType") orelse "", node.attr("convention") orelse ""),
    };

    // At most one of: a value, a dictRef or an MDL convention.
    var declarations: usize = 0;
    if (node.child("bondStereo")) |stereo| {
        const text = std.mem.trim(u8, stereo.text, " \t\r\n");
        if (text.len > 0) {
            declarations += 1;
            if (sameIgnoreCase(text, "w")) {
                bond.wedge = .up;
            } else if (sameIgnoreCase(text, "h")) {
                bond.wedge = .down;
            } else if (!sameIgnoreCase(text, "c") and !sameIgnoreCase(text, "t")) {
                return fail(options, "The value for bondStereo must be \"H\", \"W\", \"C\" or \"T\" in MRV file");
            }
        }
        if (stereo.attr("convention")) |c| {
            if (c.len > 0) {
                declarations += 1;
                if (!std.mem.eql(u8, c, "MDL")) return fail(options, "Expected MDL as value for the bond convention attribute");
                const v = stereo.attr("conventionValue") orelse "";
                // Only the value is read when no plain value was given.
                if (text.len == 0 or bond.wedge == .none) {
                    if (std.mem.eql(u8, v, "1")) {
                        bond.wedge = .up;
                    } else if (std.mem.eql(u8, v, "6")) {
                        bond.wedge = .down;
                    } else if (std.mem.eql(u8, v, "3") or std.mem.eql(u8, v, "4")) {
                        bond.wedge = .either;
                        // "Either" overrides the order: a double bond (3)
                        // or a single bond (4), as in RDKit.
                        const is_query = switch (bond.kind) {
                            .sd, .sa, .da, .any => true,
                            else => false,
                        };
                        if (!is_query) bond.kind = if (std.mem.eql(u8, v, "3")) .double else .single;
                    } else return fail(options, "MDL Convention Value must be one of: 1, 3, 4, 6");
                }
            }
        }
        if (stereo.attr("dictRef")) |d| {
            if (d.len > 0) {
                declarations += 1;
                if (std.mem.eql(u8, d, "cml:W")) {
                    bond.wedge = .up;
                } else if (std.mem.eql(u8, d, "cml:H")) {
                    bond.wedge = .down;
                } else return fail(options, "dictRef must be one of: cml:W or cml:H");
            }
        }
    }
    if (declarations > 1) return fail(options, "bondStereo can either have only one of: a value, dictRef, or convention value");
    return bond;
}

fn hasAtomId(atoms: []const *Atom, id: []const u8) bool {
    for (atoms) |a| {
        if (std.mem.eql(u8, a.id, id)) return true;
    }
    return false;
}

fn indexOfId(atoms: []const Atom, id: []const u8) ?usize {
    for (atoms, 0..) |a, i| {
        if (std.mem.eql(u8, a.id, id)) return i;
    }
    return null;
}

/// Hydrogen count `mrvValence` asks for beyond the bonds, as RDKit counts
/// the bonds (aromatic bonds 1.5, dative and hydrogen bonds nothing).
fn drawnValence(atoms: []const Atom, bonds: []const Bond, index: usize) i32 {
    var times10: i32 = 0;
    const id = atoms[index].id;
    for (bonds) |b| {
        if (!std.mem.eql(u8, b.begin, id) and !std.mem.eql(u8, b.end, id)) continue;
        times10 += switch (b.kind) {
            .single => 10,
            .double => 20,
            .triple => 30,
            .aromatic, .sd, .sa, .da => 15,
            .any => 10,
            .dative, .hydrogen => 0,
        };
    }
    return @divTrunc(times10, 10);
}

/// Reads the atoms and bonds of a `molecule` element into `group`: the
/// atoms as `<atom>` elements or as lists in the attributes of `atomArray`,
/// the bonds as `<bond>` elements (or, as RDKit does not, lists).
pub fn readAtomsAndBonds(arena: Allocator, options: ReadOptions, molecule: *const xml.Node, group: *sg.Group) (ParseError || Allocator.Error)!void {
    const array = molecule.child("atomArray") orelse return fail(options, "Expected an atomArray in MRV file");
    if (array.attr("atomID")) |ids_text| {
        var ids: std.ArrayList([]const u8) = .empty;
        var it = std.mem.tokenizeAny(u8, ids_text, " \t\r\n");
        while (it.next()) |t| try ids.append(arena, t);
        if (ids.items.len > 0 and attrOr(array, "elementType").len == 0) {
            return fail(options, "Expected an elementType array for an atomArray definition in MRV file");
        }
        for (0..ids.items.len) |i| {
            const atom = try arena.create(Atom);
            atom.* = try parseAtomShort(options, array, ids.items, i);
            try group.atoms.append(arena, atom);
        }
    } else {
        for (array.children) |*c| {
            if (!std.mem.eql(u8, c.name, "atom")) continue;
            const atom = try arena.create(Atom);
            atom.* = try parseAtomLong(options, c);
            try group.atoms.append(arena, atom);
        }
    }

    if (molecule.child("bondArray")) |bond_array| {
        for (bond_array.children) |*c| {
            if (!std.mem.eql(u8, c.name, "bond")) continue;
            const bond = try arena.create(Bond);
            bond.* = try parseBondElement(options, c, group.atoms.items);
            try group.bonds.append(arena, bond);
        }
        // The attribute-list form: atomRef1, atomRef2 and order lists.
        if (bond_array.attr("atomRef1") != null and bond_array.attr("atomRef2") != null) {
            var k: usize = 0;
            while (nth(bond_array, "atomRef1", k)) |first| : (k += 1) {
                const second = nth(bond_array, "atomRef2", k) orelse return fail(options, "atomRef2 is missing for a bond in MRV file");
                if (!hasAtomId(group.atoms.items, first) or !hasAtomId(group.atoms.items, second)) {
                    return fail(options, "atomRefs2 must contain two atom refs that must appear in the atoms array in MRV file");
                }
                const order = nth(bond_array, "order", k) orelse "";
                const bond = try arena.create(Bond);
                bond.* = .{
                    .begin = first,
                    .end = second,
                    .kind = try parseKind(options, order, nth(bond_array, "queryType", k) orelse "", nth(bond_array, "convention", k) orelse ""),
                };
                try group.bonds.append(arena, bond);
            }
        }
    }
}

fn buildMolecule(allocator: Allocator, options: ReadOptions, molecule: *const xml.Node, details: ?*Details) (ParseError || Allocator.Error)!Mol {
    return buildMoleculeAnd(allocator, options, molecule, details, null);
}

/// `buildMolecule`, which with `groups` also gives the S-groups of the
/// molecule it returns: atoms and bonds as indices of that molecule, so
/// without the hydrogen atoms that perception removed.
fn buildMoleculeAnd(allocator: Allocator, options: ReadOptions, molecule: *const xml.Node, details: ?*Details, groups: ?*Groups) (ParseError || Allocator.Error)!Mol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // The atoms and bonds after the S-groups are prepared as RDKit does:
    // contracted superatoms expanded, multiple groups replicated.
    const root = try sg.read(arena, options, molecule);
    try sg.prepare(arena, options, root);
    const atom_values = try arena.alloc(Atom, root.atoms.items.len);
    for (root.atoms.items, atom_values) |p, *v| v.* = p.*;
    const bond_values = try arena.alloc(Bond, root.bonds.items.len);
    for (root.bonds.items, bond_values) |p, *v| v.* = p.*;
    const atoms = .{ .items = atom_values };
    const bonds = .{ .items = bond_values };

    var m = Mol.init(allocator);
    errdefer m.deinit();
    var any_2d = false;
    var any_3d = false;
    const star = try arena.alloc(bool, atoms.items.len);
    @memset(star, false);
    const rgroup = try arena.alloc(i32, atoms.items.len);
    @memset(rgroup, -1);
    for (atoms.items, 0..) |a, i| {
        var atom: mol_mod.Atom = .{};
        const symbol = std.mem.trim(u8, a.element, " \t\r\n");
        if (std.mem.eql(u8, symbol, "*")) {
            atom.no_implicit = true;
            star[i] = true;
        } else if (std.mem.eql(u8, symbol, "R")) {
            if (a.rgroup < 0) return fail(options, "Expected an R group atom to have an rgroupRef designation");
            atom.isotope = std.math.cast(u16, a.rgroup) orelse return fail(options, "rgroupRef out of range");
            rgroup[i] = a.rgroup;
        } else if (symbol.len <= 2 and symbol.len > 0) {
            var buf: [2]u8 = undefined;
            @memcpy(buf[0..symbol.len], symbol);
            if (symbol.len == 2 and std.ascii.isUpper(buf[1])) buf[1] = std.ascii.toLower(buf[1]);
            atom.atomic_num = element.fromSymbol(buf[0..symbol.len]) orelse return fail(options, "Unrecognized element in MRV file");
        } else return fail(options, "Unrecognized atom type in MRV file");

        if (a.charge < -127 or a.charge > 127) return fail(options, "formalCharge out of range");
        atom.formal_charge = @intCast(a.charge);
        if (atom.atomic_num != 0 or atom.isotope == 0) atom.isotope = @intCast(@min(a.isotope, std.math.maxInt(u16)));
        if (a.hydrogens >= 0) atom.explicit_hs = @intCast(@min(a.hydrogens, 255));
        if (a.valence >= 0) {
            const h = a.valence - drawnValence(atoms.items, bonds.items, i);
            if (h >= 0) {
                if (a.hydrogens >= 0) {
                    if (a.hydrogens != h) return fail(options, "mrvValence and hydrogenCount both specified for an atom, and they do not agree");
                } else {
                    atom.no_implicit = true;
                    atom.explicit_hs = @intCast(@min(h, 255));
                }
            }
        }
        if (a.radical.len > 0) atom.radical_electrons = radicalElectrons(a.radical).?;
        atom.atom_map = a.map;
        _ = try m.addAtom(atom);
        any_2d = any_2d or a.xy != null;
        any_3d = any_3d or a.xyz != null;
    }

    const wedges = try arena.alloc(Wedge, bonds.items.len);
    const query_bond = try arena.alloc(u8, bonds.items.len);
    @memset(query_bond, 0);
    var wedged = false;
    for (bonds.items, 0..) |b, i| {
        // Expanding the S-groups can leave a bond to an atom that went (a
        // bond from a contracted superatom's atom to itself) or was never
        // made (the copies of a multiple group whose atom a superatom
        // replaced).
        const dangling = "bond to an atom that is not in the molecule after the S-groups are expanded";
        const begin: AtomIdx = @intCast(indexOfId(atoms.items, b.begin) orelse return fail(options, dangling));
        const end: AtomIdx = @intCast(indexOfId(atoms.items, b.end) orelse return fail(options, dangling));
        var kind = b.kind;
        var wedge = b.wedge;
        // A wedge means a single bond (a query bond keeps its query); the
        // "either" mark of a double bond keeps it.
        const is_query = switch (kind) {
            .sd, .sa, .da, .any => true,
            else => false,
        };
        if ((wedge == .up or wedge == .down) and !is_query) kind = .single;
        if (wedge == .either and kind != .single and kind != .double) wedge = .none;
        if (begin == end) return fail(options, "bond from an atom to itself");
        if (m.bondBetween(begin, end) != null) return fail(options, "two bonds between the same atoms");
        const order: mol_mod.BondOrder = switch (kind) {
            .single => .single,
            .double => .double,
            .triple => .triple,
            .aromatic => .aromatic,
            .dative => .dative,
            .hydrogen, .sd, .sa, .da, .any => .zero,
        };
        query_bond[i] = switch (kind) {
            .sd => 5,
            .sa => 6,
            .da => 7,
            .any => 8,
            else => 0,
        };
        _ = try m.addBond(begin, end, order);
        if (order == .aromatic) {
            m.atoms.items[begin].is_aromatic = true;
            m.atoms.items[end].is_aromatic = true;
        }
        wedges[i] = wedge;
        wedged = wedged or wedge == .up or wedge == .down;
    }

    try addStereoGroups(arena, options, &m, atoms.items);

    if (any_2d or any_3d) {
        const coords = try arena.alloc(Coord, atoms.items.len);
        const use_3d = any_3d and !(any_2d and wedged);
        for (atoms.items, coords) |a, *c| {
            c.* = if (use_3d)
                (a.xyz orelse .{ 0, 0, 0 })
            else if (a.xy) |xy| .{ xy[0], xy[1], 0 } else .{ 0, 0, 0 };
        }
        try m.setCoords(coords, use_3d);
    }

    if (details) |d| {
        d.star = try d.allocator.dupe(bool, star);
        errdefer d.allocator.free(d.star);
        d.rgroup = try d.allocator.dupe(i32, rgroup);
        errdefer d.allocator.free(d.rgroup);
        d.query_bond = try d.allocator.dupe(u8, query_bond);
        errdefer d.allocator.free(d.query_bond);
        d.wedges = try d.allocator.dupe(Wedge, wedges);
        d.sgroups = try sg.summarize(d.allocator, root);
        return m;
    }

    const raw_groups: []const sg.Sgroup = if (groups != null) try sg.summarize(arena, root) else &.{};
    const raw_ends = try arena.alloc([2]AtomIdx, m.numBonds());
    for (raw_ends, m.bonds.items) |*e, b| e.* = .{ b.begin, b.end };
    const origin = try arena.alloc(AtomIdx, m.numAtoms());
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    const n_raw = m.numAtoms();
    // A hydrogen atom at a bond that crosses the boundary of an S-group
    // stays an atom, as in RDKit.
    const keep_hs = try sg.boundaryAtoms(arena, root);

    if (options.sanitize) {
        var atom: ?AtomIdx = null;
        var message: []const u8 = "";
        builder.perceive(allocator, &m, .{ .wedges = wedges, .atom = &atom, .message = &message, .origin = origin, .keep_hs = keep_hs }) catch |err| {
            if (options.diagnostic) |d| d.* = .{ .message = message };
            return err;
        };
    }
    if (groups) |out| out.sgroups = try remapSgroups(out.allocator, raw_groups, n_raw, raw_ends, &m, origin[0..m.numAtoms()]);
    return m;
}

/// The S-groups of one molecule, for `buildMoleculeAnd`; allocated from
/// `allocator`, an arena the caller owns.
const Groups = struct {
    allocator: Allocator,
    sgroups: []sg.Sgroup = &.{},
};

/// `raw`, whose atoms and bonds are indices of the molecule as read, for
/// molecule `m`, whose atom `i` was atom `origin[i]`. Atoms that went leave
/// the lists; a crossing bond that went leaves its list too.
fn remapSgroups(a: Allocator, raw: []const sg.Sgroup, n_raw: usize, raw_ends: []const [2]AtomIdx, m: *const Mol, origin: []const AtomIdx) Allocator.Error![]sg.Sgroup {
    const none = std.math.maxInt(u32);
    const map = try a.alloc(u32, n_raw);
    @memset(map, none);
    for (origin, 0..) |o, i| map[o] = @intCast(i);
    const out = try a.alloc(sg.Sgroup, raw.len);
    for (out, raw) |*g, r| {
        g.* = r;
        inline for (.{ "id", "title", "connect", "context", "field_name", "placement", "units_displayed", "field_data", "units", "query_type", "query_op" }) |field| {
            @field(g, field) = try a.dupe(u8, @field(r, field));
        }
        inline for (.{ "atoms", "parent_atoms" }) |field| {
            var kept: std.ArrayList(u32) = .empty;
            for (@field(r, field)) |i| {
                if (map[i] != none) try kept.append(a, map[i]);
            }
            @field(g, field) = kept.items;
        }
        var bonds: std.ArrayList(u32) = .empty;
        for (r.bonds) |bi| {
            const ends = raw_ends[bi];
            if (map[ends[0]] == none or map[ends[1]] == none) continue;
            if (m.bondBetween(map[ends[0]], map[ends[1]])) |now| try bonds.append(a, now);
        }
        g.bonds = bonds.items;
    }
    return out;
}

pub const Sgroup = sg.Sgroup;
pub const SgroupRole = sg.Role;

/// The S-groups of each `MDocument` of a Marvin document, in step with the
/// entries of `parse`: none for a document without a molecule or with one
/// that cannot be read. Allocated from `arena`.
pub fn parseSgroups(arena: Allocator, text: []const u8, options: ReadOptions) (error{InvalidXml} || Allocator.Error)![]const []const sg.Sgroup {
    var doc = xml.parse(arena, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    var out: std.ArrayList([]const sg.Sgroup) = .empty;
    var quiet = options;
    quiet.diagnostic = null;
    for (doc.root.children) |*mdoc| {
        if (!std.mem.eql(u8, mdoc.name, "MDocument")) continue;
        var groups: Groups = .{ .allocator = arena };
        if (if (mdoc.child("MChemicalStruct")) |s| s.child("molecule") else null) |molecule| {
            if (buildMoleculeAnd(arena, quiet, molecule, null, &groups)) |m| {
                var built = m;
                built.deinit();
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => groups.sgroups = &.{},
            }
        }
        try out.append(arena, groups.sgroups);
    }
    return out.items;
}

/// One molecule of `parseWithSgroups`.
pub const WithSgroups = struct {
    mol: Mol,
    sgroups: []const sg.Sgroup,
};

/// The molecules of a Marvin document with their S-groups, which
/// `WriteOptions.sgroups` writes again: one entry for each `MDocument` that
/// has a molecule, read as `parse` reads it (superatoms expanded, multiple
/// groups replicated), and the groups RDKit keeps as substance groups. A
/// molecule that cannot be read is an error. Everything is allocated from
/// `arena`.
pub fn parseWithSgroups(arena: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)![]WithSgroups {
    var doc = xml.parse(arena, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    if (!std.mem.eql(u8, doc.root.name, "cml")) return fail(options, "Expected \"molecule\" in MRV file");
    var out: std.ArrayList(WithSgroups) = .empty;
    for (doc.root.children) |*mdoc| {
        if (!std.mem.eql(u8, mdoc.name, "MDocument")) continue;
        const molecule = (if (mdoc.child("MChemicalStruct")) |s| s.child("molecule") else null) orelse continue;
        var groups: Groups = .{ .allocator = arena };
        const m = try buildMoleculeAnd(arena, options, molecule, null, &groups);
        try out.append(arena, .{ .mol = m, .sgroups = groups.sgroups });
    }
    return out.items;
}

fn addStereoGroups(arena: Allocator, options: ReadOptions, m: *Mol, atoms: []const Atom) (ParseError || Allocator.Error)!void {
    const Key = struct { kind: mol_mod.StereoGroupKind, id: u32 };
    var keys: std.ArrayList(Key) = .empty;
    var members: std.ArrayList(std.ArrayList(AtomIdx)) = .empty;
    for (atoms, 0..) |a, i| {
        if (a.stereo_group.len == 0) continue;
        var lower_buf: [32]u8 = undefined;
        if (a.stereo_group.len > lower_buf.len) return fail(options, "Unrecognized group definition");
        const lower = std.ascii.lowerString(&lower_buf, a.stereo_group);
        var key: Key = undefined;
        if (std.mem.eql(u8, lower, "abs")) {
            key = .{ .kind = .absolute, .id = 0 };
        } else if (std.mem.startsWith(u8, lower, "and") or std.mem.startsWith(u8, lower, "or")) {
            const is_and = lower[0] == 'a';
            const digits = lower[if (is_and) 3 else 2..];
            const n = number(u32, digits) orelse return fail(options, "Group Number must be an integer in a stereo group in a MRV file");
            key = .{ .kind = if (is_and) .@"and" else .@"or", .id = n };
        } else return fail(options, "Unrecognized group definition");
        var found: ?usize = null;
        for (keys.items, 0..) |k, j| {
            if (k.kind == key.kind and k.id == key.id) found = j;
        }
        if (found == null) {
            try keys.append(arena, key);
            try members.append(arena, .empty);
            found = keys.items.len - 1;
        }
        try members.items[found.?].append(arena, @intCast(i));
    }
    for (keys.items, members.items) |k, ms| try m.addStereoGroup(k.kind, k.id, ms.items);
}

/// Reads the molecules of a Marvin document: one entry for each `MDocument`
/// (the first molecule of its first `MChemicalStruct`, as RDKit reads a
/// document; empty when there is none), one empty entry for a document
/// without any.
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!Document {
    var doc = xml.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    if (!std.mem.eql(u8, doc.root.name, "cml")) return fail(options, "Expected \"molecule\" in MRV file");

    var entries: std.ArrayList(json.Entry) = .empty;
    errdefer {
        for (entries.items) |*e| e.mol.deinit();
        entries.deinit(allocator);
    }
    for (doc.root.children) |*mdoc| {
        if (!std.mem.eql(u8, mdoc.name, "MDocument")) continue;
        const molecule = if (mdoc.child("MChemicalStruct")) |s| s.child("molecule") else null;
        var diag: json.Diagnostic = .{};
        var mol_options = options;
        if (options.keep_failures) mol_options.diagnostic = &diag;
        var failure: ?json.Failure = null;
        var m = if (molecule) |node| buildMolecule(allocator, mol_options, node, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => if (options.keep_failures) blk: {
                failure = .{ .err = err, .message = diag.message };
                break :blk Mol.init(allocator);
            } else return err,
        } else Mol.init(allocator);
        errdefer m.deinit();
        try entries.append(allocator, .{ .mol = m, .failure = failure });
    }
    if (entries.items.len == 0) try entries.append(allocator, .{ .mol = Mol.init(allocator) });
    return .{ .allocator = allocator, .entries = try entries.toOwnedSlice(allocator) };
}

/// The first molecule of a Marvin document as a bare graph with what the
/// file says besides, as `molfile.parseRaw` gives a Molfile: coordinates,
/// the wedges, and the repeat units (`SruSgroup` molecules, whose
/// `title` is the repeat count, `bondList` the crossing bonds and `connect`
/// `ht`, `hh` or `eu`) in `Raw.features`, which `mol_enumerator` enumerates.
/// Contracted superatoms are expanded and multiple groups replicated first,
/// as for `parse`. The other S-groups (data, generic, monomer, copolymer,
/// modification) are not kept: a molecule has nowhere to carry them. Everything
/// is allocated from `allocator`, an arena the caller owns.
pub fn parseRaw(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!molfile.Raw {
    var doc = xml.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    if (!std.mem.eql(u8, doc.root.name, "cml")) return fail(options, "Expected \"molecule\" in MRV file");
    const mdoc = doc.root.child("MDocument") orelse return fail(options, "Expected \"molecule\" in MRV file");
    const struct_node = mdoc.child("MChemicalStruct") orelse return fail(options, "Expected \"molecule\" in MRV file");
    const molecule = struct_node.child("molecule") orelse return fail(options, "Expected \"molecule\" in MRV file");
    var details: Details = .{ .allocator = allocator };
    var m = try buildMolecule(allocator, options, molecule, &details);
    errdefer m.deinit();
    var units: std.ArrayList(molfile.Sru) = .empty;
    for (details.sgroups) |g| {
        if (g.role != .sru) continue;
        const connect: molfile.SruConnect = if (std.mem.eql(u8, g.connect, "ht")) .head_to_tail else if (std.mem.eql(u8, g.connect, "hh")) .head_to_head else .other;
        try units.append(allocator, .{
            .number = @intCast(units.items.len + 1),
            .atoms = try allocator.dupe(u32, g.atoms),
            .bonds = try allocator.dupe(u32, g.bonds),
            .xbcorr = &.{},
            .connect = connect,
            .label = try allocator.dupe(u8, g.title),
        });
    }
    return .{
        .allocator = allocator,
        .mol = m,
        .wedges = details.wedges,
        .name = "",
        .chiral_flag = false,
        .end = text.len,
        .features = .{ .sru = try units.toOwnedSlice(allocator) },
    };
}

/// The first molecule of a Marvin document as a query, as RDKit's
/// `MolFromMrvBlock` leaves it: `*` and R group atoms, and the query bonds
/// (`queryType` SD, SA, DA and Any) become what `molfile_query` builds for
/// the same features of a Mol block, after the same sanitization and
/// removal of hydrogens. `options.sanitize` is `ParseOptions.sanitize`.
pub fn parseQuery(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || molfile_query.ParseError)!molfile_query.QueryMol {
    var doc = xml.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    if (!std.mem.eql(u8, doc.root.name, "cml")) return fail(options, "Expected \"molecule\" in MRV file");
    const mdoc = doc.root.child("MDocument") orelse return fail(options, "Expected \"molecule\" in MRV file");
    const struct_node = mdoc.child("MChemicalStruct") orelse return fail(options, "Expected \"molecule\" in MRV file");
    const molecule = struct_node.child("molecule") orelse return fail(options, "Expected \"molecule\" in MRV file");
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const tmpl = try buildTemplate(arena_state.allocator(), options, molecule);
    var diag: molfile_query.Diagnostic = .{};
    return molfile_query.fromTemplate(allocator, &tmpl, .{ .sanitize = options.sanitize, .diagnostic = &diag }) catch |err| {
        if (err == error.InvalidMolfile) return fail(options, if (diag.message.len > 0) diag.message else "query that cannot be read");
        return err;
    };
}

// ---------------------------------------------------------------------------
// Reactions.

/// Whether the document holds a reaction (RDKit's `MrvBlockIsReaction`:
/// `cml.MDocument.MChemicalStruct.reaction` exists).
pub fn isReaction(allocator: Allocator, text: []const u8) (ParseError || Allocator.Error)!bool {
    var doc = xml.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    return reactionNode(&doc.root) != null;
}

fn reactionNode(root: *const xml.Node) ?*const xml.Node {
    if (!std.mem.eql(u8, root.name, "cml")) return null;
    const mdoc = root.child("MDocument") orelse return null;
    return documentReaction(mdoc);
}

fn documentReaction(mdoc: *const xml.Node) ?*const xml.Node {
    const struct_node = mdoc.child("MChemicalStruct") orelse return null;
    return struct_node.child("reaction");
}

/// A template as RDKit's `ReactionFromMrvBlock` (default parameters: no
/// sanitization, hydrogens kept) leaves it. Atoms and bonds are as the
/// document gives them; the reactant and product atoms RDKit turns into
/// query atoms (`replaceAtomWithQueryAtom`: an atomic-number query) are
/// plain atoms here, as for an RXN file, where `reaction_io` treats them the
/// same way. `*` and R group atoms and the query bonds SD, SA, DA and Any
/// carry their Molfile equivalents.
fn buildTemplate(a: Allocator, options: ReadOptions, molecule: *const xml.Node) (ParseError || Allocator.Error)!rio.Template {
    var details: Details = .{ .allocator = a };
    var mol = try buildMolecule(a, options, molecule, &details);
    const n_atoms = mol.numAtoms();
    const atoms = try a.alloc(rio.AtomInfo, n_atoms);
    @memset(atoms, .{});
    for (atoms, mol.atoms.items, 0..) |*info, *atom, i| {
        // The aromatic flag stays on the bonds, as in RDKit.
        atom.is_aromatic = false;
        if (details.star[i]) {
            _ = try rxn_mdl.setSymbol(a, atom, info, "*");
        } else if (details.rgroup[i] >= 0) {
            rxn_mdl.setRGroup(info, atom, @intCast(details.rgroup[i]));
        }
        // Query atoms have no implicit hydrogens.
        if (info.query != null) atom.no_implicit = true;
    }
    const bonds = try a.alloc(rio.BondInfo, mol.numBonds());
    @memset(bonds, .{});
    for (bonds, mol.bonds.items, details.query_bond) |*info, *bond, q| {
        if (q != 0) _ = rxn_mdl.bondFromType(info, bond, q);
        if (bond.order == .aromatic) bond.is_aromatic = true;
    }

    if (n_atoms > 0) {
        valence.update(&mol, false, null) catch {};
        // The stereo RDKit reads before anything else happens to the
        // molecule: from the wedges of 2D coordinates, else from 3D ones.
        if (mol.coords != null) {
            if (mol.coords_3d) {
                coord_stereo.assignChiralTagsFrom3D(&mol, details.wedges);
            } else {
                var has_wedge = false;
                for (details.wedges) |w| has_wedge = has_wedge or w == .up or w == .down;
                if (has_wedge) try coord_stereo.assignChiralTagsFromWedges(a, &mol, details.wedges);
            }
            coord_stereo.assignAtropisomers(&mol, details.wedges);
            coord_stereo.assignBondStereoFromCoords(&mol, details.wedges);
            // RDKit does not look for double bond stereo in rings of fewer
            // than eight atoms.
            const ring_info = try mol.ringInfo();
            for (mol.bonds.items, 0..) |*b, bi| {
                const size = ring_info.minBondRingSize(@intCast(bi));
                if (b.stereo != .none and size != 0 and size < 8) b.stereo = .none;
            }
        }
    }
    return .{ .mol = mol, .atoms = atoms, .bonds = bonds, .has_coords = mol.coords != null };
}

fn buildReaction(gpa: Allocator, options: ReadOptions, node: *const xml.Node) (ParseError || Allocator.Error)!rio.ChemicalReaction {
    var rxn = try rio.ChemicalReaction.init(gpa, .mdl);
    errdefer rxn.deinit();
    const a = rxn.allocator();
    const lists = [_]struct { name: []const u8, role: rio.Role }{
        .{ .name = "reactantList", .role = .reactant },
        .{ .name = "agentList", .role = .agent },
        .{ .name = "productList", .role = .product },
    };
    for (lists) |l| {
        const list_node = node.child(l.name) orelse continue;
        for (list_node.children) |*c| {
            if (!std.mem.eql(u8, c.name, "molecule")) continue;
            try rxn.templates(l.role).append(a, try buildTemplate(a, options, c));
        }
    }
    return rxn;
}

/// Reads the first reaction of a Marvin document (RDKit's
/// `ReactionFromMrvBlock`).
pub fn parseReaction(gpa: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!rio.ChemicalReaction {
    var doc = xml.parse(gpa, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    const node = reactionNode(&doc.root) orelse return fail(options, "Expected a reaction in MRV file");
    return buildReaction(gpa, options, node);
}

/// Every reaction of a Marvin document: one per `MDocument` that has one
/// (`zchem rxn convert --to mrv` writes such a file). The caller
/// deinitializes them.
pub fn parseReactions(gpa: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!std.ArrayList(rio.ChemicalReaction) {
    var doc = xml.parse(gpa, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();
    if (!std.mem.eql(u8, doc.root.name, "cml")) return fail(options, "Expected \"cml\" in MRV file");
    var out: std.ArrayList(rio.ChemicalReaction) = .empty;
    errdefer {
        for (out.items) |*r| r.deinit();
        out.deinit(gpa);
    }
    for (doc.root.children) |*mdoc| {
        if (!std.mem.eql(u8, mdoc.name, "MDocument")) continue;
        const node = documentReaction(mdoc) orelse continue;
        var rxn = try buildReaction(gpa, options, node);
        errdefer rxn.deinit();
        try out.append(gpa, rxn);
    }
    if (out.items.len == 0) return fail(options, "Expected a reaction in MRV file");
    return out;
}

// ---------------------------------------------------------------------------
// Writing.

fn radicalName(electrons: u8) ?[]const u8 {
    return switch (electrons) {
        1 => "monovalent",
        2 => "divalent",
        3 => "trivalent4",
        4 => "4",
        else => null,
    };
}

fn writeNumber(w: *Io.Writer, value: f64) Io.Writer.Error!void {
    // No "-0.000000".
    try w.print("{d:.6}", .{if (@abs(value) < 5e-7) 0.0 else value});
}

/// The start of a Marvin file: the XML declaration and the `cml` element,
/// which holds any number of `MDocument` elements (`writeDocument`).
pub const header =
    "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" ++
    "<cml xmlns=\"http://www.chemaxon.com\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" " ++
    "xsi:schemaLocation=\"http://www.chemaxon.com http://www.chemaxon.com/marvin/schema/mrvSchema_20_20_0.xsd\">";

/// The end of a Marvin file.
pub const footer = "</cml>\n";

/// Writes a molecule as a Marvin file: `header`, one `MDocument` with one
/// molecule, `footer`. A file of several molecules is `header`, a
/// `writeDocument` for each and `footer`.
pub fn write(allocator: Allocator, out: *Io.Writer, given: *Mol, options: WriteOptions) WriteError!void {
    try out.writeAll(header);
    try writeDocument(allocator, out, given, options);
    try out.writeAll(footer);
}

/// Writes a molecule as one `MDocument` element. `mol` may gain ring
/// information and, when it has no coordinates, is drawn on a copy.
pub fn writeDocument(allocator: Allocator, out: *Io.Writer, given: *Mol, options: WriteOptions) WriteError!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var mol = given;
    if (given.coords == null and options.generate_coords and given.numAtoms() > 0) {
        const drawn = try arena.create(Mol);
        drawn.* = try given.clone(arena);
        _ = try depict.compute2DCoords(arena, drawn, .{});
        mol = drawn;
    }

    var kekule = try mol.clone(arena);
    valence.update(&kekule, false, null) catch {};
    var has_aromatic = false;
    for (kekule.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        const info = try kekule.ringInfo();
        kekulize.kekulize(arena, &kekule, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.CannotKekulize, error.AromaticOutsideRing => kekule = try mol.clone(arena),
        };
        valence.update(&kekule, false, null) catch {};
    }

    const n_bonds = mol.numBonds();
    const wedges = try arena.alloc(Wedge, n_bonds);
    @memset(wedges, .none);
    const reversed = try arena.alloc(bool, n_bonds);
    @memset(reversed, false);
    var chiral = false;
    for (mol.atoms.items) |a| chiral = chiral or a.chiral_tag != .none;
    if (mol.coords != null) {
        if (chiral and !mol.coords_3d) _ = try coord_stereo.wedgesFromChiralTags(mol, wedges, reversed);
        // Atropisomers: a wedge next to the bond, in 3D as a marker only,
        // on a single bond of the Kekule structure written.
        if (atrop.hasAny(mol)) _ = coord_stereo.wedgesFromAtropisomers(&kekule, wedges, reversed, true, null);
        try molfile.markUnspecifiedDoubleBonds(arena, mol, wedges);
    }

    // Stereo group labels, numbered per kind.
    const group_labels = try arena.alloc([]const u8, mol.numAtoms());
    @memset(group_labels, "");
    var n_or: usize = 0;
    var n_and: usize = 0;
    for (mol.stereo_groups.items) |g| {
        const label = switch (g.kind) {
            .absolute => "abs",
            .@"or" => blk: {
                n_or += 1;
                break :blk try std.fmt.allocPrint(arena, "or{d}", .{n_or});
            },
            .@"and" => blk: {
                n_and += 1;
                break :blk try std.fmt.allocPrint(arena, "and{d}", .{n_and});
            },
        };
        for (g.atoms) |a| group_labels[a] = label;
    }

    const parts: Parts = .{ .mol = mol, .kekule = &kekule, .group_labels = group_labels, .wedges = wedges, .reversed = reversed };
    if (options.sgroups.len > 0) return writeWithSgroups(arena, out, parts, options.sgroups);

    try out.writeAll("<MDocument><MChemicalStruct><molecule molID=\"m1\"><atomArray>");
    for (0..mol.numAtoms()) |i| try parts.atom(out, @intCast(i), @intCast(i + 1), null);
    try out.writeAll("</atomArray>");
    if (n_bonds > 0) {
        try out.writeAll("<bondArray>");
        for (kekule.bonds.items, 0..) |b, i| {
            const first: AtomIdx = if (reversed[i]) b.end else b.begin;
            const second: AtomIdx = if (reversed[i]) b.begin else b.end;
            try parts.bond(out, @intCast(i), @intCast(i + 1), first + 1, second + 1);
        }
        try out.writeAll("</bondArray>");
    }
    try out.writeAll("</molecule></MChemicalStruct></MDocument>");
}

/// What the atom and bond elements are written from.
const Parts = struct {
    mol: *Mol,
    kekule: *Mol,
    group_labels: []const []const u8,
    wedges: []const Wedge,
    reversed: []const bool,

    /// The `atom` element of atom `i` as `a<id>`; `extra` goes after the
    /// atom's own attributes (`sgroupRef`, `sgroupAttachmentPoint`).
    fn atom(self: Parts, out: *Io.Writer, i: AtomIdx, id: u32, extra: ?[]const u8) WriteError!void {
        const mol = self.mol;
        const a = mol.atoms.items[i];
        try out.print("<atom id=\"a{d}\" elementType=\"{s}\"", .{ id, if (a.atomic_num == 0) "*" else element.symbol(a.atomic_num) });
        if (mol.coords) |coords| {
            const c = coords[i];
            if (mol.coords_3d) {
                try out.writeAll(" x3=\"");
                try writeNumber(out, c[0]);
                try out.writeAll("\" y3=\"");
                try writeNumber(out, c[1]);
                try out.writeAll("\" z3=\"");
                try writeNumber(out, c[2]);
            } else {
                try out.writeAll(" x2=\"");
                try writeNumber(out, c[0]);
                try out.writeAll("\" y2=\"");
                try writeNumber(out, c[1]);
            }
            try out.writeByte('"');
        }
        if (a.formal_charge != 0) try out.print(" formalCharge=\"{d}\"", .{a.formal_charge});
        const radical = radicalName(a.radical_electrons);
        if (radical) |r| try out.print(" radical=\"{s}\"", .{r});
        if (a.atomic_num != 0 and a.isotope != 0) try out.print(" isotope=\"{d}\"", .{a.isotope});
        if (a.atomic_num != 0) {
            if (try valenceToWrite(self.kekule, i, a, radical != null)) |v| try out.print(" mrvValence=\"{d}\"", .{v});
        }
        if (self.group_labels[i].len > 0) try out.print(" mrvStereoGroup=\"{s}\"", .{self.group_labels[i]});
        if (a.atom_map != 0) try out.print(" mrvMap=\"{d}\"", .{a.atom_map});
        if (extra) |text| try out.writeAll(text);
        try out.writeAll("/>");
    }

    /// The `bond` element of bond `i` as `b<id>` between `a<first>` and
    /// `a<second>`.
    fn bond(self: Parts, out: *Io.Writer, i: u32, id: u32, first: u32, second: u32) WriteError!void {
        const b = self.kekule.bonds.items[i];
        try out.print("<bond id=\"b{d}\" atomRefs2=\"a{d} a{d}\"", .{ id, first, second });
        switch (b.order) {
            .single => try out.writeAll(" order=\"1\""),
            .double => try out.writeAll(" order=\"2\""),
            .triple => try out.writeAll(" order=\"3\""),
            .aromatic => try out.writeAll(" order=\"A\""),
            .dative => try out.writeAll(" convention=\"cxn:coord\""),
            .zero, .quadruple => return error.UnsupportedBondOrder,
        }
        switch (self.wedges[i]) {
            .none => try out.writeAll("/>"),
            .up => try out.writeAll("><bondStereo>W</bondStereo></bond>"),
            .down => try out.writeAll("><bondStereo>H</bondStereo></bond>"),
            .either => try out.print("><bondStereo convention=\"MDL\" conventionValue=\"{s}\"/></bond>", .{if (b.order == .double) "3" else "4"}),
        }
    }
};

/// The molecule with its S-groups: the tree `mrv_sgroup_write` builds,
/// written as RDKit's `MarvinMolBase::toPtree` and its overrides write it.
fn writeWithSgroups(arena: Allocator, out: *Io.Writer, parts: Parts, groups: []const sg.Sgroup) WriteError!void {
    const mol = parts.mol;
    const ends = try arena.alloc([2]u32, mol.numBonds());
    for (ends, parts.kekule.bonds.items, parts.reversed) |*e, b, rev| e.* = if (rev) .{ b.end, b.begin } else .{ b.begin, b.end };
    var xy: ?[][2]f64 = null;
    if (mol.coords) |coords| {
        if (!mol.coords_3d) {
            xy = try arena.alloc([2]f64, coords.len);
            for (xy.?, coords) |*p, c| p.* = .{ c[0], c[1] };
        }
    }
    const root = try sgw.build(arena, mol.numAtoms(), ends, xy, groups);
    try out.writeAll("<MDocument><MChemicalStruct>");
    try writeGroup(arena, out, parts, root, root);
    try out.writeAll("</MChemicalStruct></MDocument>");
}

fn writeRefs(out: *Io.Writer, comptime prefix: []const u8, numbers: anytype) Io.Writer.Error!void {
    for (numbers, 0..) |item, i| {
        if (i > 0) try out.writeByte(' ');
        try out.print(prefix ++ "{d}", .{item.number});
    }
}

fn writeAttribute(out: *Io.Writer, comptime name: []const u8, value: []const u8) Io.Writer.Error!void {
    try out.writeAll(" " ++ name ++ "=\"");
    for (value) |c| switch (c) {
        '&' => try out.writeAll("&amp;"),
        '<' => try out.writeAll("&lt;"),
        '>' => try out.writeAll("&gt;"),
        '"' => try out.writeAll("&quot;"),
        '\n' => try out.writeAll("&#10;"),
        else => try out.writeByte(c),
    };
    try out.writeByte('"');
}

fn writeGroup(arena: Allocator, out: *Io.Writer, parts: Parts, root: *const sgw.Group, g: *const sgw.Group) WriteError!void {
    try out.print("<molecule molID=\"m{d}\"", .{g.mol_number});
    if (g.parent != null) try out.print(" id=\"sg{d}\" role=\"{s}\"", .{ g.sg_number, g.role.name() });
    const info: sg.Sgroup = if (g.info) |i| i.* else .{ .role = .mol };
    switch (g.role) {
        .mol => {},
        .superatom => try writeAttribute(out, "title", info.title),
        .sru, .copolymer, .modification => {
            try out.writeAll(" atomRefs=\"");
            try writeRefs(out, "a", g.atoms.items);
            try out.writeByte('"');
            try writeAttribute(out, "title", info.title);
            try writeAttribute(out, "connect", info.connect);
            try out.writeAll(" correspondence=\"\" bondList=\"");
            try writeRefs(out, "b", g.bonds.items);
            try out.writeByte('"');
        },
        .data => {
            try out.writeAll(" atomRefs=\"");
            try writeRefs(out, "a", g.atoms.items);
            try out.writeByte('"');
            try writeAttribute(out, "context", info.context);
            try writeAttribute(out, "fieldName", info.field_name);
            try writeAttribute(out, "placement", info.placement);
            try writeAttribute(out, "unitsDisplayed", info.units_displayed);
            try writeAttribute(out, "fieldData", info.field_data);
            if (info.units.len > 0) try writeAttribute(out, "units", info.units);
            if (info.query_type.len > 0 and info.query_op.len > 0) {
                try writeAttribute(out, "queryType", info.query_type);
                try writeAttribute(out, "queryOp", info.query_op);
            }
            var text: std.ArrayList(u8) = .empty;
            try mrv_reaction.appendGeneral(arena, &text, info.x);
            try writeAttribute(out, "x", text.items);
            text.clearRetainingCapacity();
            try mrv_reaction.appendGeneral(arena, &text, info.y);
            try writeAttribute(out, "y", text.items);
        },
        .multiple, .superatom_expanded => {
            try out.writeAll(" atomRefs=\"");
            try writeRefs(out, "a", g.atoms.items);
            try out.writeByte('"');
            try writeAttribute(out, "title", info.title);
        },
        .generic => {
            try out.writeAll(" atomRefs=\"");
            try writeRefs(out, "a", g.atoms.items);
            // Deliberately not RDKit, which leaves `charge` out and then
            // cannot read the group ("Expected onAtoms or onBracket").
            try out.writeAll("\" charge=\"onAtoms\"");
        },
        .monomer => {
            try out.writeAll(" atomRefs=\"");
            try writeRefs(out, "a", g.atoms.items);
            try out.writeByte('"');
            try writeAttribute(out, "title", info.title);
            // RDKit has nowhere to keep where the charge is shown.
            try out.writeAll(" charge=\"onAtoms\"");
        },
        .multicenter => unreachable,
    }
    const has_children = g.writesChildren() and g.sgroups.items.len > 0;
    const has_blocks = g.hasBlocks() and (g.atoms.items.len > 0 or g.bonds.items.len > 0);
    const has_points = g.role == .superatom and g.attachment_points.items.len > 0;
    if (!has_children and !has_blocks and !has_points) return out.writeAll("/>");
    try out.writeByte('>');
    if (g.hasBlocks()) {
        if (g.atoms.items.len > 0) {
            try out.writeAll("<atomArray>");
            for (g.atoms.items) |atom| {
                var extra: std.ArrayList(u8) = .empty;
                if (atom.sgroup_ref) |key| {
                    if (sgw.groupOf(root, key)) |named| try extra.print(arena, " sgroupRef=\"sg{d}\"", .{named.sg_number});
                }
                if (atom.attachment != 0) try extra.print(arena, " sgroupAttachmentPoint=\"{d}\"", .{atom.attachment});
                if (atom.src) |i| {
                    try parts.atom(out, i, atom.number, extra.items);
                } else {
                    try out.print("<atom id=\"a{d}\" elementType=\"R\"", .{atom.number});
                    if (atom.xy) |p| {
                        try out.writeAll(" x2=\"");
                        try writeNumber(out, p[0]);
                        try out.writeAll("\" y2=\"");
                        try writeNumber(out, p[1]);
                        try out.writeByte('"');
                    }
                    try out.writeAll(extra.items);
                    try out.writeAll("/>");
                }
            }
            try out.writeAll("</atomArray>");
        }
        if (g.bonds.items.len > 0) {
            try out.writeAll("<bondArray>");
            for (g.bonds.items) |bond| try parts.bond(out, bond.src, bond.number, bond.ends[0].number, bond.ends[1].number);
            try out.writeAll("</bondArray>");
        }
    }
    if (has_points) {
        try out.writeAll("<AttachmentPointArray>");
        for (g.attachment_points.items) |point| {
            try out.print("<attachmentPoint atom=\"a{d}\" order=\"{d}\" bond=\"b{d}\"/>", .{ point.atom.number, point.order, point.bond.number });
        }
        try out.writeAll("</AttachmentPointArray>");
    }
    if (g.writesChildren()) {
        for (g.sgroups.items) |child| try writeGroup(arena, out, parts, root, child);
    }
    try out.writeAll("</molecule>");
}

/// The value for `mrvValence`, where the reader would not arrive at the
/// atom's hydrogen count from the bonds alone (or the atom has a valence
/// that is not the usual one). The bonds count as RDKit counts them: a
/// dative bond adds nothing to either end.
fn valenceToWrite(kekule: *Mol, idx: AtomIdx, saved: mol_mod.Atom, has_radical_name: bool) Allocator.Error!?u32 {
    const atom = &kekule.atoms.items[idx];
    defer atom.* = saved;
    const total_hs = saved.totalHs();
    atom.explicit_hs = 0;
    atom.no_implicit = false;
    if (!has_radical_name) atom.radical_electrons = 0;
    const drawn = valence.calcExplicit(kekule, idx, false) catch 0;
    const implied = valence.calcImplicit(kekule, idx, drawn, false) catch 0;
    const unusual = saved.no_implicit and saved.atomic_num != 0 and
        @as(i32, drawn) + total_hs != @max(valence.defaultValenceOf(saved), 0);
    if (implied == total_hs and !unusual) return null;
    // What a reader counts from the bonds.
    var bonds_valence: u32 = 0;
    for (kekule.bondsOf(idx)) |bi| {
        const b = kekule.bonds.items[bi];
        bonds_valence += switch (b.order) {
            .single => 1,
            .double => 2,
            .triple => 3,
            .quadruple => 4,
            else => 0,
        };
    }
    return bonds_valence + total_hs;
}

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

fn firstSmiles(doc: *Document) ![]u8 {
    return smiles_writer.write(testing.allocator, &doc.entries[0].mol, .{});
}

test "atoms and bonds as elements" {
    var doc = try parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C" x2="0" y2="0"/>
        \\<atom id="a2" elementType="C" x2="1.3" y2="0.75"/>
        \\<atom id="a3" elementType="O" x2="2.6" y2="0" formalCharge="-1"/>
        \\<atom id="a4" elementType="Fe" x2="3" y2="1" isotope="56"/>
        \\</atomArray><bondArray>
        \\<bond id="b1" atomRefs2="a1 a2" order="2"/><bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\</bondArray></molecule></MChemicalStruct></MDocument></cml>
    , .{});
    defer doc.deinit();
    const s = try firstSmiles(&doc);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C=C[O-].[56Fe]", s);
}

test "atom lists and a wedge" {
    var doc = try parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1">
        \\<atomArray atomID="a1 a2 a3 a4" elementType="C C N O" x2="0 1 1.5 1.5" y2="0 0.5 1.5 -0.5"/>
        \\<bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/>
        \\<bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\<bond id="b3" atomRefs2="a2 a4" order="1"><bondStereo>W</bondStereo></bond>
        \\</bondArray></molecule></MChemicalStruct></MDocument></cml>
    , .{});
    defer doc.deinit();
    try testing.expectEqual(@as(u32, 4), doc.entries[0].mol.numAtoms());
    try testing.expect(doc.entries[0].mol.atoms.items[1].chiral_tag != .none);
}

test "bonds as attribute lists" {
    var doc = try parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule>
        \\<atomArray atomID="a1 a2 a3" elementType="C C O"/>
        \\<bondArray atomRef1="a1 a2" atomRef2="a2 a3" order="1 2"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    , .{});
    defer doc.deinit();
    const s = try firstSmiles(&doc);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("CC=O", s);
}

test "write and read back" {
    var m = try @import("root.zig").parseSmiles(testing.allocator, "C[C@H](N)C(=O)O", .{});
    defer m.deinit();
    var aw: Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write(testing.allocator, &aw.writer, &m, .{});
    var doc = try parse(testing.allocator, aw.written(), .{});
    defer doc.deinit();
    const s = try firstSmiles(&doc);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C[C@H](N)C(=O)O", s);
}

test "errors" {
    try testing.expectError(error.InvalidXml, parse(testing.allocator, "<cml>", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator, "<other/>", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule><atomArray>
        \\<atom id="a1" elementType="Xx"/></atomArray></molecule></MChemicalStruct></MDocument></cml>
    , .{}));
    // No molecule: an empty one.
    var doc = try parse(testing.allocator, "<cml><MDocument/></cml>", .{});
    defer doc.deinit();
    try testing.expectEqual(@as(u32, 0), doc.entries[0].mol.numAtoms());
}

test "atropisomers are written as wedges and read back" {
    const root = @import("root.zig");
    const a = testing.allocator;
    for ([_][]const u8{ "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", "CC(=O)N(CC)c1c(C)cccc1Cl |wD:6.6|", "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|" }) |smiles| {
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        var aw: Io.Writer.Allocating = .init(a);
        defer aw.deinit();
        try write(a, &aw.writer, &m, .{});
        var doc = try parse(a, aw.written(), .{});
        defer doc.deinit();
        const want = try root.writeSmiles(a, &m, .{ .cx = true });
        defer a.free(want);
        var back = &doc.entries[0].mol;
        // The coordinates of the drawing are not part of the comparison.
        back.clearCoords();
        const got = try root.writeSmiles(a, back, .{ .cx = true });
        defer a.free(got);
        try testing.expectEqualStrings(want, got);
    }
}

test "several molecules make one file with a document each" {
    const root = @import("root.zig");
    const a = testing.allocator;
    var aw: Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    try aw.writer.writeAll(header);
    for ([_][]const u8{ "CCO", "c1ccccc1", "[NH4+]" }) |smiles| {
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        try writeDocument(a, &aw.writer, &m, .{});
    }
    try aw.writer.writeAll(footer);
    var doc = try parse(a, aw.written(), .{});
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 3), doc.entries.len);
    const want = [_][]const u8{ "CCO", "c1ccccc1", "[NH4+]" };
    for (doc.entries, want) |*e, expected| {
        const got = try smiles_writer.write(a, &e.mol, .{});
        defer a.free(got);
        try testing.expectEqualStrings(expected, got);
    }
}

const reaction_with_wedge =
    \\<cml><MDocument><MChemicalStruct><reaction>
    \\<reactantList><molecule molID="m1"><atomArray>
    \\<atom id="a1" elementType="C" x2="0" y2="0" mrvMap="1"/><atom id="a2" elementType="F" x2="-1" y2="0.5"/>
    \\<atom id="a3" elementType="Cl" x2="1" y2="0.5"/><atom id="a4" elementType="Br" x2="0" y2="-1"/>
    \\<atom id="a5" elementType="*" x2="-2" y2="1"/></atomArray><bondArray>
    \\<bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a1 a3" order="1"/>
    \\<bond id="b3" atomRefs2="a1 a4" order="1"><bondStereo>W</bondStereo></bond>
    \\<bond id="b4" atomRefs2="a2 a5" order="1" queryType="SD"/></bondArray></molecule></reactantList>
    \\<agentList><molecule molID="m2"><atomArray><atom id="a6" elementType="Na" formalCharge="1"/></atomArray></molecule></agentList>
    \\<productList><molecule molID="m3"><atomArray><atom id="a7" elementType="C" mrvMap="1"/></atomArray></molecule></productList>
    \\<arrow type="DEFAULT" x1="2" y1="0" x2="4" y2="0"/></reaction></MChemicalStruct></MDocument></cml>
;

test "a reaction is read as templates with their query features" {
    const a = testing.allocator;
    try testing.expect(try isReaction(a, reaction_with_wedge));
    try testing.expect(!try isReaction(a, "<cml><MDocument><MChemicalStruct><molecule/></MChemicalStruct></MDocument></cml>"));
    var rxn = try parseReaction(a, reaction_with_wedge, .{});
    defer rxn.deinit();
    try testing.expectEqual(@as(usize, 1), rxn.reactants.items.len);
    try testing.expectEqual(@as(usize, 1), rxn.agents.items.len);
    try testing.expectEqual(@as(usize, 1), rxn.products.items.len);
    try testing.expectEqual(rio.Origin.mdl, rxn.origin);
    const t = rxn.reactants.items[0];
    // `*` is a null query; the SD bond a zero-order query bond.
    try testing.expectEqual(rio.AtomKind.null_query, t.atoms[4].kind);
    try testing.expectEqual(rio.BondKind.single_or_double, t.bonds[3].kind);
    try testing.expectEqual(@as(u8, 5), t.bonds[3].mdl_type);
    try testing.expectEqual(mol_mod.BondOrder.zero, t.mol.bonds.items[3].order);
    // The wedge gives the centre a chirality tag; nothing is sanitized.
    try testing.expect(t.mol.atoms.items[0].chiral_tag != .none);
    try testing.expectEqual(@as(u32, 1), t.mol.atoms.items[0].atom_map);
    try testing.expectEqual(@as(i8, 1), rxn.agents.items[0].mol.atoms.items[0].formal_charge);
    const smarts = try rio.writeSmarts(a, &rxn, .{});
    defer a.free(smarts);
    try testing.expect(std.mem.indexOf(u8, smarts, ">[Na+]>[#6:1]") != null);
    try testing.expect(std.mem.indexOf(u8, smarts, "-,=*") != null);
}

test "the reactions of a file are read one for each document" {
    const a = testing.allocator;
    const one =
        "<MDocument><MChemicalStruct><reaction><reactantList><molecule molID=\"m1\"><atomArray><atom id=\"a1\" elementType=\"C\"/></atomArray></molecule></reactantList>" ++
        "<productList><molecule molID=\"m2\"><atomArray><atom id=\"a2\" elementType=\"N\"/></atomArray></molecule></productList></reaction></MChemicalStruct></MDocument>";
    const text = "<cml>" ++ one ++ "<MDocument/>" ++ one ++ "</cml>";
    var all = try parseReactions(a, text, .{});
    defer {
        for (all.items) |*r| r.deinit();
        all.deinit(a);
    }
    try testing.expectEqual(@as(usize, 2), all.items.len);
    try testing.expectError(error.BadFormat, parseReactions(a, "<cml><MDocument/></cml>", .{}));
    try testing.expectError(error.InvalidXml, isReaction(a, "<cml>"));
}

fn smilesOf(text: []const u8) ![]u8 {
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    return firstSmiles(&doc);
}

test "a query bond in a molecule is a bond of unspecified type" {
    const s = try smilesOf(
        \\<cml><MDocument><MChemicalStruct><molecule><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="C"/></atomArray>
        \\<bondArray><bond id="b1" atomRefs2="a1 a2" order="1" queryType="SA"/></bondArray></molecule></MChemicalStruct></MDocument></cml>
    );
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C~C", s);
}

test "the query of a molecule with query bonds" {
    var q = try parseQuery(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="C"/><atom id="a3" elementType="C"/></atomArray>
        \\<bondArray><bond id="b1" atomRefs2="a1 a2" order="1" queryType="SD"/>
        \\<bond id="b2" atomRefs2="a2 a3" order="1" queryType="Any"/></bondArray></molecule></MChemicalStruct></MDocument></cml>
    , .{});
    defer q.deinit();
    const text = try @import("smarts_writer.zig").write(testing.allocator, &q.query);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("[#6]-,=[#6]~[#6]", text);
}

const contracted_superatom =
    \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
    \\<atom id="a1" elementType="C" x2="0" y2="0"/>
    \\<atom id="a2" elementType="R" x2="1" y2="0" sgroupRef="sg1"/>
    \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/></bondArray>
    \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="OEt"><atomArray>
    \\<atom id="a3" elementType="O" x2="5" y2="5"/><atom id="a4" elementType="C" x2="6" y2="5"/>
    \\<atom id="a5" elementType="C" x2="7" y2="5"/></atomArray>
    \\<bondArray><bond id="b2" atomRefs2="a3 a4" order="1"/><bond id="b3" atomRefs2="a4 a5" order="1"/></bondArray>
    \\<AttachmentPointArray><attachmentPoint atom="a3" order="1" bond="b1"/></AttachmentPointArray>
    \\</molecule></molecule></MChemicalStruct></MDocument></cml>
;

test "a contracted superatom is expanded in place of its atom" {
    const s = try smilesOf(contracted_superatom);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("CCOC", s);
}

test "a multiple group is replicated" {
    const s = try smilesOf(
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="O"/><atom id="a3" elementType="C"/><atom id="a4" elementType="N"/>
        \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\<bond id="b3" atomRefs2="a3 a4" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="MultipleSgroup" atomRefs="a2 a3" title="3"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    );
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("COCOCOCN", s);
}

test "a multicenter dummy atom goes" {
    const s = try smilesOf(
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="C"/><atom id="a3" elementType="O"/><atom id="a4" elementType="Fe"/>
        \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\<bond id="b3" atomRefs2="a4 a1" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="MulticenterSgroup" atomRefs="a1 a2" center="a4"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    );
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("CCO", s);
}

test "S-groups that change nothing are read and left out" {
    const s = try smilesOf(
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="C"/><atom id="a3" elementType="O"/>
        \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="DataSgroup" atomRefs="a1" fieldName="mass" fieldData="3"/>
        \\<molecule molID="m3" id="sg2" role="GenericSgroup" atomRefs="a1 a2" charge="onAtoms"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    );
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("CCO", s);
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="C"/></atomArray>
        \\<molecule molID="m2" id="sg1" role="NoSuchGroup" atomRefs="a1"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    , .{}));
}

test "repeat units are kept as features" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const raw = try parseRaw(arena_state.allocator(),
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C"/><atom id="a2" elementType="C"/><atom id="a3" elementType="O"/><atom id="a4" elementType="N"/>
        \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\<bond id="b3" atomRefs2="a3 a4" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="SruSgroup" atomRefs="a2 a3" title="2-3" connect="ht" bondList="b1 b3"/>
        \\</molecule></MChemicalStruct></MDocument></cml>
    , .{});
    try testing.expectEqual(@as(usize, 1), raw.features.sru.len);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, raw.features.sru[0].atoms);
    try testing.expectEqualSlices(u32, &.{ 0, 2 }, raw.features.sru[0].bonds);
    try testing.expectEqualStrings("2-3", raw.features.sru[0].label);
    var result = try @import("mol_enumerator.zig").enumerate(testing.allocator, &raw, .{}, null);
    defer result.deinit();
    try testing.expectEqual(@as(usize, 2), result.mols.len);
}

test "values out of range are errors, a bad molecule can be skipped" {
    var diag: json.Diagnostic = .{};
    // Audit: rgroupRef was cast to the u16 isotope unchecked.
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="R" rgroupRef="70000" x2="0" y2="0"/>
        \\<atom id="a2" elementType="C" x2="1" y2="0"/></atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/></bondArray></molecule></MChemicalStruct></MDocument></cml>
    , .{ .diagnostic = &diag }));
    try testing.expectEqualStrings("rgroupRef out of range", diag.message);
    // Audit: NaN and infinite positions were kept and written as "nan".
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="C" x2="nan" y2="0"/>
        \\</atomArray></molecule></MChemicalStruct></MDocument></cml>
    , .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="C" x2="0" y2="inf"/>
        \\</atomArray></molecule></MChemicalStruct></MDocument></cml>
    , .{}));
    // Audit: the copy count was unbounded (quadratic time).
    const multiple =
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="C" x2="0" y2="0"/><atom id="a2" elementType="O" x2="1" y2="0"/>
        \\</atomArray><bondArray><bond id="b1" atomRefs2="a1 a2" order="1"/></bondArray>
        \\<molecule id="sg1" role="MultipleSgroup" molID="m2" atomRefs="a1 a2" title="100000000"/></molecule></MChemicalStruct></MDocument>
    ;
    try testing.expectError(error.BadFormat, parse(testing.allocator, multiple ++ "</cml>", .{ .diagnostic = &diag }));
    try testing.expectEqualStrings("MultipleSgroup expands the molecule to more than 10000 atoms", diag.message);
    // Audit: an index past the end. The superatom without atoms takes the
    // only atom of the molecule, which the multiple group then looks for.
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="R" sgroupRef="sg1" x2="0" y2="0"/></atomArray><bondArray/>
        \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="X"><atomArray/><bondArray/></molecule>
        \\<molecule molID="m3" id="sg2" role="MultipleSgroup" title="2" atomRefs="a1"/></molecule></MChemicalStruct></MDocument></cml>
    , .{ .diagnostic = &diag }));
    try testing.expectEqualStrings("MultipleSgroup in a molecule without atoms", diag.message);
    // Audit: null unwrapped. Bonds whose atoms are gone once the S-groups
    // are expanded: the copy of a bond inside a superatom that took the
    // place of a multiple group's atom, and a bond from a superatom's atom
    // to itself.
    const dangling = [_][]const u8{
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="C" sgroupRef="sg1" x2="0" y2="0"/></atomArray><bondArray/>
        \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="X"><atomArray><atom id="x1" elementType="C" x2="0" y2="0"/><atom id="x2" elementType="O" x2="1" y2="0"/></atomArray>
        \\<bondArray><bond id="b1" atomRefs2="x1 x2" order="1"/></bondArray></molecule>
        \\<molecule molID="m3" id="sg2" role="MultipleSgroup" title="2" atomRefs="a1"/></molecule></MChemicalStruct></MDocument></cml>
        ,
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="R" sgroupRef="sg1" x2="0" y2="0"/><atom id="a2" elementType="C" x2="1" y2="0"/></atomArray>
        \\<bondArray><bond id="b9" atomRefs2="a1 a1" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="X"><atomArray><atom id="x1" elementType="C" x2="0" y2="0"/></atomArray><bondArray/>
        \\<AttachmentPointArray><attachmentPoint atom="x1" order="1" bond="b9"/></AttachmentPointArray></molecule></molecule></MChemicalStruct></MDocument></cml>
        ,
    };
    for (dangling) |text| {
        try testing.expectError(error.BadFormat, parse(testing.allocator, text, .{ .diagnostic = &diag }));
        try testing.expectEqualStrings("bond to an atom that is not in the molecule after the S-groups are expanded", diag.message);
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        try testing.expectError(error.BadFormat, parseWithSgroups(arena.allocator(), text, .{}));
    }
    // With `keep_failures` the next document is read.
    var doc = try parse(testing.allocator, multiple ++
        \\<MDocument><MChemicalStruct><molecule molID="m1"><atomArray><atom id="a1" elementType="N"/></atomArray></molecule></MChemicalStruct></MDocument></cml>
    , .{ .keep_failures = true });
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 2), doc.entries.len);
    try testing.expectEqual(error.BadFormat, doc.entries[0].failure.?.err);
    try testing.expect(doc.entries[1].failure == null);
    try testing.expectEqual(@as(u32, 1), doc.entries[1].mol.numAtoms());
}

const sgroup_document =
    \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
    \\<atom id="a1" elementType="C" x2="0" y2="0" sgroupRef="sg2"/>
    \\<atom id="a2" elementType="O" x2="1.54" y2="0" sgroupRef="sg2"/>
    \\<atom id="a3" elementType="R" x2="3.08" y2="0" sgroupRef="sg1"/>
    \\<atom id="a4" elementType="N" x2="-1.54" y2="0"/>
    \\</atomArray><bondArray>
    \\<bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/><bond id="b3" atomRefs2="a4 a1" order="1"/>
    \\</bondArray>
    \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="Et"><atomArray>
    \\<atom id="a5" elementType="C" x2="3.08" y2="0" sgroupAttachmentPoint="1"/>
    \\<atom id="a6" elementType="C" x2="4.62" y2="0"/>
    \\</atomArray><bondArray><bond id="b4" atomRefs2="a5 a6" order="1"/></bondArray>
    \\<AttachmentPointArray><attachmentPoint atom="a5" order="1" bond="b2"/></AttachmentPointArray></molecule>
    \\<molecule molID="m3" id="sg2" role="SruSgroup" atomRefs="a1 a2" title="n" connect="hh" correspondence="" bondList="b2 b3"/>
    \\<molecule molID="m4" id="sg3" role="DataSgroup" atomRefs="a4" context="Atom" fieldName="pKa" placement="Relative" unitsDisplayed="Unit not displayed" fieldData="9 &lt; 10" x="0.5" y="-1.25"/>
    \\</molecule></MChemicalStruct></MDocument></cml>
;

// RDKit 2026.09.2: `MolToMrvBlock(MolFromMrvFile(...))` writes the same
// elements and attributes (its coordinates have six significant digits).
test "S-groups are written as RDKit writes substance groups" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mols = try parseWithSgroups(a, sgroup_document, .{});
    try testing.expectEqual(@as(usize, 1), mols.len);
    // The superatom is expanded: N, C, O and the two carbons of the ethyl
    // group, which the superatom group lists.
    try testing.expectEqual(@as(usize, 5), mols[0].mol.numAtoms());
    try testing.expectEqual(@as(usize, 3), mols[0].sgroups.len);
    try testing.expectEqual(SgroupRole.sru, mols[0].sgroups[0].role);
    try testing.expectEqual(SgroupRole.data, mols[0].sgroups[1].role);
    try testing.expectEqual(SgroupRole.superatom_expanded, mols[0].sgroups[2].role);
    try testing.expectEqualStrings("Et", mols[0].sgroups[2].title);
    try testing.expectEqual(@as(usize, 2), mols[0].sgroups[2].atoms.len);

    var out: Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var mol = mols[0].mol;
    try writeDocument(testing.allocator, &out.writer, &mol, .{ .sgroups = mols[0].sgroups });
    // The document is one line; it is broken here to be read.
    const expected = try std.mem.replaceOwned(u8, a,
        \\<MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="C" x2="0.000000" y2="0.000000" sgroupRef="sg1"/>
        \\<atom id="a2" elementType="O" x2="1.540000" y2="0.000000" sgroupRef="sg1"/>
        \\<atom id="a3" elementType="N" x2="-1.540000" y2="0.000000" sgroupRef="sg2"/>
        \\<atom id="a4" elementType="R" x2="3.080000" y2="0.000000" sgroupRef="sg3"/></atomArray><bondArray>
        \\<bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a4" order="1"/>
        \\<bond id="b3" atomRefs2="a3 a1" order="1"/></bondArray>
        \\<molecule molID="m2" id="sg1" role="SruSgroup" atomRefs="a1 a2" title="n" connect="hh" correspondence="" bondList="b2 b3"/>
        \\<molecule molID="m3" id="sg2" role="DataSgroup" atomRefs="a3" context="Atom" fieldName="pKa" placement="Relative" unitsDisplayed="Unit not displayed" fieldData="9 &lt; 10" x="0.5" y="-1.25"/>
        \\<molecule molID="m4" id="sg3" role="SuperatomSgroup" title="Et"><atomArray>
        \\<atom id="a5" elementType="C" x2="3.080000" y2="0.000000" sgroupAttachmentPoint="1"/>
        \\<atom id="a6" elementType="C" x2="4.620000" y2="0.000000"/></atomArray><bondArray>
        \\<bond id="b4" atomRefs2="a5 a6" order="1"/></bondArray><AttachmentPointArray>
        \\<attachmentPoint atom="a5" order="1" bond="b2"/></AttachmentPointArray></molecule></molecule>
        \\</MChemicalStruct></MDocument>
    , "\n", "");
    try testing.expectEqualStrings(expected, out.written());

    // Read again: the same molecule and groups.
    const text = try std.mem.concat(a, u8, &.{ header, out.written(), footer });
    const again = try parseWithSgroups(a, text, .{});
    try testing.expectEqual(@as(usize, 5), again[0].mol.numAtoms());
    try testing.expectEqual(@as(usize, 3), again[0].sgroups.len);
    for (mols[0].sgroups, again[0].sgroups) |x, y| {
        try testing.expectEqual(x.role, y.role);
        try testing.expectEqualStrings(x.title, y.title);
        try testing.expectEqualSlices(u32, x.atoms, y.atoms);
        try testing.expectEqualSlices(u32, x.bonds, y.bonds);
        try testing.expectEqualStrings(x.field_data, y.field_data);
    }

    // Without the groups the molecule is written as before.
    var plain: Io.Writer.Allocating = .init(testing.allocator);
    defer plain.deinit();
    try writeDocument(testing.allocator, &plain.writer, &mol, .{});
    try testing.expect(std.mem.indexOf(u8, plain.written(), "role=") == null);
}

test {
    _ = sgw;
}

test "a hydrogen atom that caps an S-group stays an atom" {
    // H-[Gly]-OH with the glycine as a superatom: the bond from the
    // hydrogen crosses the group's boundary (RDKit's `removeHs` keeps such
    // a hydrogen; without it the group would have one attachment point).
    const text =
        \\<cml><MDocument><MChemicalStruct><molecule molID="m1"><atomArray>
        \\<atom id="a1" elementType="H" x2="0" y2="0"/>
        \\<atom id="a2" elementType="R" x2="1.5" y2="0" sgroupRef="sg1"/>
        \\<atom id="a3" elementType="O" x2="3" y2="0"/>
        \\</atomArray><bondArray>
        \\<bond id="b1" atomRefs2="a1 a2" order="1"/><bond id="b2" atomRefs2="a2 a3" order="1"/>
        \\</bondArray>
        \\<molecule molID="m2" id="sg1" role="SuperatomSgroup" title="Gly"><atomArray>
        \\<atom id="a4" elementType="N" x2="1" y2="0" sgroupAttachmentPoint="1"/>
        \\<atom id="a5" elementType="C" x2="1.5" y2="1"/>
        \\<atom id="a6" elementType="C" x2="2" y2="0" sgroupAttachmentPoint="2"/>
        \\<atom id="a7" elementType="O" x2="2" y2="-1"/>
        \\</atomArray><bondArray>
        \\<bond id="b3" atomRefs2="a4 a5" order="1"/><bond id="b4" atomRefs2="a5 a6" order="1"/><bond id="b5" atomRefs2="a6 a7" order="2"/>
        \\</bondArray><AttachmentPointArray>
        \\<attachmentPoint atom="a4" order="1" bond="b1"/><attachmentPoint atom="a6" order="2" bond="b2"/>
        \\</AttachmentPointArray></molecule>
        \\</molecule></MChemicalStruct></MDocument></cml>
    ;
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    const s = try firstSmiles(&doc);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("[H]NCC(=O)O", s);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const mols = try parseWithSgroups(arena.allocator(), text, .{});
    var out: Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var mol = mols[0].mol;
    try writeDocument(testing.allocator, &out.writer, &mol, .{ .sgroups = mols[0].sgroups });
    // Both attachment points are written again.
    try testing.expect(std.mem.indexOf(u8, out.written(), "sgroupAttachmentPoint=\"2\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "elementType=\"H\"") != null);
}
