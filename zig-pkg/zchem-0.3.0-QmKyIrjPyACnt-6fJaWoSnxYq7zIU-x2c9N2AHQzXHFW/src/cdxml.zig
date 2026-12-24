//! ChemDraw XML (CDXML), after RDKit's `CDXMLParser.cpp` (Brian Kelley) and,
//! where the two differ, RDKit's reader built on the ChemDraw library
//! (`External/ChemDraw`: `node.cpp`, `utils.cpp`, `reaction.cpp`), which is
//! what the RDKit wheels use.
//!
//! Each `fragment` of a page (also inside groups) is one molecule. Nodes
//! (`n`) give the atom (`Element`, default carbon; `Charge`, `Isotope`,
//! `NumHydrogens`, `Radical`, enhanced stereo groups, position `p`), bonds
//! (`b`) the order (`1` to `4`, `1.5` aromatic, `dative`, `hydrogen`), and
//! the wedge, hash and wavy marks of `Display`, from which tetrahedral
//! stereo is read with the 2D coordinates (y is inverted, and the drawing is
//! scaled to a bond length of 1.5). Double bond geometry comes from the
//! coordinates. As the ChemDraw library reader: an atom ChemDraw marks
//! `NeedsClean` with `NumHydrogens="0"` (and no radical) takes its hydrogens
//! from its valence, and a centre that ChemDraw marks only with its CIP
//! label (`AS="R"` with `Geometry="Tetrahedral"`, no wedge) gets the
//! configuration with that label (`chemDrawTetrahedral`).
//!
//! A node of type `Nickname` or `Fragment` that holds a `fragment` (the
//! abbreviation spelled out) is replaced by it: the fragment's
//! `ExternalConnectionPoint` atoms stand for the bonds of the node, in the
//! order of its `BondOrdering` (`replaceFragments`), or, where the node has
//! no ordering, one point is joined to one other as RDKit's `molzip` does.
//! A nickname without its fragment stays a dummy atom.
//!
//! As RDKit: a fragment with a bond to an atom that is not in it, a repeated
//! atom id or a valence that cannot be sanitized is left out; a document
//! needs a `BondLength`. Query atoms (`A`, `Q`, `X`, `M`, `MH` labels,
//! element lists) have no implicit hydrogens, as RDKit's query atoms; as
//! atoms of a molecule they are dummy atoms (an element list is its first
//! element). R groups and `*` become dummy atoms (an R group with its
//! number as atom map). Query bonds (`any`, `1 2`, `1 1.5` and `2 1.5`) are
//! bonds of unspecified type (`~`) in a molecule; ring and chain topology
//! changes nothing there. `parseQueries` reads the molecules as queries
//! (`molfile_query`, the features of a Mol block): `zchem smarts --from-mol
//! FILE.cdxml` gives a SMARTS for each molecule, `zchem match --query-mol`
//! takes the first; it also reads ChemDraw's atom restrictions (ring bond
//! count, substituent counts, free sites, unsaturation, no implicit
//! hydrogens), which a molecule ignores. Reaction templates keep their
//! query features too.
//!
//! `parseReactions` reads the reaction schemes (`scheme`, `step`): one
//! reaction per step, with atom maps from the step's `ReactionStepAtomMap`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const json = @import("json.zig");
const xml = @import("xml.zig");
const builder = @import("builder.zig");
const coord_stereo = @import("coord_stereo.zig");
const element = @import("element.zig");
const sanitize_mod = @import("sanitize.zig");
const cip = @import("cip.zig");
const stereo = @import("stereo.zig");
const reaction_io = @import("reaction_io.zig");
const valence = @import("valence.zig");
const rxn_mdl = @import("reaction_mdl.zig");
const molfile_query = @import("molfile_query.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;
const Wedge = coord_stereo.Wedge;
const Node = xml.Node;

pub const ReadOptions = json.ReadOptions;
pub const Document = json.Document;
pub const ParseError = error{
    /// The text is not XML.
    InvalidXml,
    /// XML, but not a CDXML document RDKit would read.
    BadFormat,
} || sanitize_mod.SanitizeError;

const target_bond_length = 1.5;

const StereoMark = struct { number: i32, kind: mol_mod.StereoGroupKind };

/// What makes an atom a query: a generic label (`A`, `Q`, `X`, `M`, `MH`,
/// `*`, R groups as `*`) or an element list.
const AtomQuery = struct {
    label: []const u8,
    list: []const u8 = &.{},
    negated: bool = false,
};

const RawAtom = struct {
    atomic_num: u8 = 6,
    query: ?AtomQuery = null,
    charge: i32 = 0,
    isotope: u32 = 0,
    hydrogens: ?u32 = null,
    map: u32 = 0,
    /// RDKit's `CDXML_NODE_ID` property: the label molzip joins atoms by.
    fuse: u32 = 0,
    ordering: ?[]const i32 = null,
    pos: ?[2]f64 = null,
    id: u32 = 0,
    stereo: ?StereoMark = null,
    /// ChemDraw's CIP label of a tetrahedral atom (`AS` with
    /// `Geometry="Tetrahedral"`): 'R', 'r', 'S', 's', or 0.
    cip: u8 = 0,
    radicals: u8 = 0,
    removed: bool = false,
    restrict: Restrict = .{},
};

/// ChemDraw's query properties of an atom, as RDKit's ChemDraw reader
/// takes them (`parseNode` and `applyAtomQueryRestrictions` in
/// `External/ChemDraw/node.cpp`); only `parseQueries` uses them.
const Restrict = struct {
    /// `ImplicitHydrogens`: no implicit hydrogens.
    no_implicit_hs: bool = false,
    /// `RingBondCount` as the Molfile count it means: 0 none given, -1 no
    /// ring bonds, 2 (`SimpleRing`), 3 (`Fusion`), 4 or more
    /// (`SpiroOrHigher`).
    ring_bonds: i8 = 0,
    ring_bonds_as_drawn: bool = false,
    /// `SubstituentsExactly`, `SubstituentsUpTo`, `FreeSites`: ChemDraw
    /// keeps one of the three, the last one in the file here.
    substituents: i8 = -1,
    substituents_up_to: i8 = -1,
    free_sites: i8 = -1,
    /// `UnsaturatedBonds`: 1 must be present, -1 must be absent.
    unsaturation: i8 = 0,
};

const RawBond = struct {
    begin: u32,
    end: u32,
    order: mol_mod.BondOrder,
    cdx_id: i32,
    wedge: Wedge = .none,
    /// Molfile query bond type 5 to 8 (single or double, single or
    /// aromatic, double or aromatic, any), 0 for none.
    query: u8 = 0,
    /// Molfile topology: 1 ring, 2 chain, 0 either.
    topology: u8 = 0,
    removed: bool = false,
};

const Fail = error{Skip};

/// What one top-level fragment builds up, nested fragments included.
const Fragment = struct {
    arena: Allocator,
    atoms: std.ArrayList(RawAtom) = .empty,
    bonds: std.ArrayList(RawBond) = .empty,
    needs_fuse: bool = false,
    /// The fragment's CDX id (0 when it has none).
    id: u32 = 0,
    /// Atom id -> index in `atoms`.
    ids: std.AutoHashMapUnmanaged(u32, u32) = .empty,
};

const Context = struct {
    arena: Allocator,
    options: ReadOptions,
    /// Atom ids of the whole document: a repeated id skips the fragment.
    seen: std.AutoHashMapUnmanaged(u32, void) = .empty,
    unsupported: ?[]const u8 = null,
    /// Collected for reactions when set.
    meta: ?*Meta = null,
    /// With `meta`, a query read as a molecule (`parseQueries`): molecules
    /// are read as RDKit reads them with sanitization, but as drawn.
    query_mode: bool = false,
    /// Ids of the groups the current node is in, innermost last.
    groups: std.ArrayList(u32) = .empty,
    /// Why the last fragment `buildMolecule` left out failed sanitization.
    last_failure: ?json.Failure = null,
    /// With `options.keep_failures`: fragments left out because they do not
    /// sanitize, each with the number of molecules read before it.
    failed: std.ArrayList(struct { at: usize, failure: json.Failure }) = .empty,
};

/// What reactions are made of: where each molecule came from and the
/// steps of the reaction schemes.
const Meta = struct {
    /// One per molecule: the id of its fragment and the CDX id of each atom.
    mols: std.ArrayList(MolMeta) = .empty,
    /// Group id -> ids of the fragments in it (nested groups included).
    groups: std.AutoHashMapUnmanaged(u32, std.ArrayList(u32)) = .empty,
    steps: std.ArrayList(Step) = .empty,
};

const MolMeta = struct {
    frag_id: u32,
    atom_ids: []const u32,
    /// The query features of each atom and bond, as `reaction_mdl` reads
    /// them from a Mol block.
    atoms: []const reaction_io.AtomInfo,
    bonds: []const reaction_io.BondInfo,
};

const Step = struct {
    reactants: []const i32 = &.{},
    products: []const i32 = &.{},
    above: []const i32 = &.{},
    below: []const i32 = &.{},
    atom_map: []const i32 = &.{},
};

fn fail(options: ReadOptions, message: []const u8) ParseError {
    if (options.diagnostic) |d| d.* = .{ .message = message };
    return error.BadFormat;
}

/// C++ `stoi`: leading blanks, a sign and digits; the rest is ignored.
fn stoi(text: []const u8) ?i32 {
    var i: usize = 0;
    while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
    const start = i;
    if (i < text.len and (text[i] == '+' or text[i] == '-')) i += 1;
    const digits_start = i;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == digits_start) return null;
    return std.fmt.parseInt(i32, text[start..i], 10) catch null;
}

fn parseDouble(text: []const u8) ?f64 {
    return std.fmt.parseFloat(f64, std.mem.trim(u8, text, " \t\r\n")) catch null;
}

fn intList(arena: Allocator, text: []const u8) Allocator.Error![]const i32 {
    var out: std.ArrayList(i32) = .empty;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    while (it.next()) |t| {
        const n = std.fmt.parseInt(i32, t, 10) catch break;
        try out.append(arena, n);
    }
    return out.items;
}

fn isRLabel(label: []const u8) bool {
    return label.len > 0 and label[0] == 'R';
}

fn isQueryLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "A") or std.mem.eql(u8, label, "a") or std.mem.eql(u8, label, "Q") or
        std.mem.eql(u8, label, "X") or std.mem.eql(u8, label, "M") or std.mem.eql(u8, label, "MH");
}

/// The text of the first `s` of the first `t` child of a node.
fn labelText(node: *const Node) []const u8 {
    for (node.children) |t| {
        if (!std.mem.eql(u8, t.name, "t")) continue;
        for (t.children) |s| {
            if (std.mem.eql(u8, s.name, "s")) return std.mem.trim(u8, s.text, " \t\r\n");
        }
        return "";
    }
    return "";
}

fn parseAtomNode(ctx: *Context, frag: *Fragment, node: *const Node, external_attachment: i32) (Fail || Allocator.Error)!u32 {
    var atom: RawAtom = .{};
    var atom_id: i64 = -1;
    var elemno: i64 = 6;
    var rgroup: i64 = -1;
    var sgroup: i64 = -1;
    var group_kind: mol_mod.StereoGroupKind = .absolute;
    var nodetype: []const u8 = "";
    var generic_nickname: []const u8 = "";
    var query_label: []const u8 = "";
    var atommap: u32 = 0;
    var element_list = false;
    var listed: ?i32 = null;
    var listed_all: []const i32 = &.{};
    var list_negated = false;
    var needs_clean = false;
    var tetrahedral = false;
    var cip_label: u8 = 0;

    for (node.attributes) |attr| {
        const name = attr.name;
        const value = attr.value;
        if (std.mem.eql(u8, name, "id")) {
            const n = stoi(value) orelse return error.Skip;
            atom_id = n;
            if (n >= 0 and ctx.seen.contains(@intCast(n))) return error.Skip;
        } else if (std.mem.eql(u8, name, "Element")) {
            elemno = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "NumHydrogens")) {
            const n = stoi(value) orelse return error.Skip;
            atom.hydrogens = @intCast(@max(n, 0));
        } else if (std.mem.eql(u8, name, "Charge")) {
            atom.charge = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "Isotope")) {
            atom.isotope = @intCast(@max(stoi(value) orelse return error.Skip, 0));
        } else if (std.mem.eql(u8, name, "NodeType")) {
            nodetype = value;
            if (std.mem.eql(u8, value, "Nickname") or std.mem.eql(u8, value, "Fragment")) {
                elemno = 0;
                atommap = @intCast(@max(atom_id, 0));
            } else if (std.mem.eql(u8, value, "ExternalConnectionPoint")) {
                if (external_attachment <= 0) return error.Skip;
                elemno = 0;
                atommap = @intCast(external_attachment);
            } else if (std.mem.eql(u8, value, "GenericNickname")) {
                const s = labelText(node);
                if (s.len > 0) {
                    if (isRLabel(s)) {
                        if (s.len > 1) rgroup = stoi(s[1..]) orelse return error.Skip;
                        elemno = 0;
                        query_label = if (generic_nickname.len == 0) "R" else generic_nickname;
                    } else if (isQueryLabel(s)) {
                        query_label = s;
                        elemno = 0;
                    } else if (std.mem.eql(u8, s, "*")) {
                        query_label = s;
                        elemno = 0;
                    }
                }
            } else if (std.mem.eql(u8, value, "ElementList")) {
                element_list = true;
            }
        } else if (std.mem.eql(u8, name, "GenericNickname")) {
            generic_nickname = value;
        } else if (std.mem.eql(u8, name, "ElementList")) {
            list_negated = std.mem.startsWith(u8, value, "NOT ");
            const text = if (list_negated) value[4..] else value;
            const list = try intList(ctx.arena, text);
            if (list.len > 0) listed = list[0];
            listed_all = list;
        } else if (std.mem.eql(u8, name, "BondOrdering")) {
            atom.ordering = try intList(ctx.arena, value);
        } else if (std.mem.eql(u8, name, "p")) {
            var coords: [3]f64 = undefined;
            var n: usize = 0;
            var it = std.mem.tokenizeAny(u8, value, " \t\r\n");
            while (it.next()) |t| {
                coords[@min(n, 2)] = parseDouble(t) orelse break;
                if (!std.math.isFinite(coords[@min(n, 2)])) {
                    ctx.unsupported = "atom position is not finite";
                    return error.Skip;
                }
                n += 1;
            }
            if (n == 2) atom.pos = .{ coords[0], coords[1] };
        } else if (std.mem.eql(u8, name, "NeedsClean")) {
            needs_clean = std.mem.eql(u8, value, "yes");
        } else if (std.mem.eql(u8, name, "Geometry")) {
            tetrahedral = std.mem.eql(u8, value, "Tetrahedral");
        } else if (std.mem.eql(u8, name, "AS")) {
            if (value.len == 1 and std.mem.indexOfScalar(u8, "RrSs", value[0]) != null) cip_label = value[0];
        } else if (std.mem.eql(u8, name, "Radical")) {
            if (std.mem.eql(u8, value, "Doublet")) {
                atom.radicals = 1;
            } else if (std.mem.eql(u8, value, "Singlet") or std.mem.eql(u8, value, "Triplet")) {
                atom.radicals = 2;
            }
        } else if (std.mem.eql(u8, name, "ImplicitHydrogens")) {
            atom.restrict.no_implicit_hs = std.mem.eql(u8, value, "yes");
        } else if (std.mem.eql(u8, name, "RingBondCount")) {
            atom.restrict.ring_bonds_as_drawn = std.mem.eql(u8, value, "AsDrawn");
            atom.restrict.ring_bonds = if (std.mem.eql(u8, value, "NoRingBonds"))
                -1
            else if (std.mem.eql(u8, value, "SimpleRing"))
                2
            else if (std.mem.eql(u8, value, "Fusion"))
                3
            else if (std.mem.eql(u8, value, "SpiroOrHigher"))
                4
            else
                0;
        } else if (std.mem.eql(u8, name, "UnsaturatedBonds")) {
            atom.restrict.unsaturation = if (std.mem.eql(u8, value, "MustBePresent"))
                1
            else if (std.mem.eql(u8, value, "MustBeAbsent"))
                -1
            else
                0;
        } else if (std.mem.eql(u8, name, "SubstituentsExactly") or std.mem.eql(u8, name, "SubstituentsUpTo") or std.mem.eql(u8, name, "FreeSites")) {
            const n = stoi(value) orelse return error.Skip;
            const count: i8 = @intCast(std.math.clamp(n, 0, 127));
            atom.restrict.substituents = if (name[0] == 'S' and name[12] == 'E') count else -1;
            atom.restrict.substituents_up_to = if (name[0] == 'S' and name[12] == 'U') count else -1;
            atom.restrict.free_sites = if (name[0] == 'F') count else -1;
        } else if (std.mem.eql(u8, name, "EnhancedStereoGroupNum")) {
            sgroup = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "EnhancedStereoType")) {
            if (std.mem.eql(u8, value, "And")) {
                group_kind = .@"and";
            } else if (std.mem.eql(u8, value, "Or")) {
                group_kind = .@"or";
            } else if (std.mem.eql(u8, value, "Absolute")) {
                group_kind = .absolute;
            }
        }
    }
    if (atom_id < 0) {
        ctx.unsupported = "an atom without an id";
        return error.Skip;
    }
    if (std.mem.eql(u8, nodetype, "GenericNickname") and query_label.len == 0 and generic_nickname.len > 0) {
        if (isRLabel(generic_nickname)) {
            if (generic_nickname.len > 1) rgroup = stoi(generic_nickname[1..]) orelse return error.Skip;
            query_label = generic_nickname;
            elemno = 0;
        } else if (isQueryLabel(generic_nickname) or std.mem.eql(u8, generic_nickname, "*")) {
            query_label = generic_nickname;
            elemno = 0;
        }
    }
    // Query atoms are read as what they stand for in a graph: a dummy atom,
    // or the first element of the list.
    if (element_list and listed != null) elemno = listed.?;
    if (query_label.len > 0 and isQueryLabel(query_label)) elemno = 0;
    if (elemno < 0 or elemno > element.max_atomic_num) return error.Skip;
    // RDKit's ChemDraw reader (`shouldHonorNeedsCleanHydrogens`; the plain
    // XML reader always takes the count): an element atom that ChemDraw
    // marks `NeedsClean` with a count of zero and no radical takes its
    // hydrogens from its valence, when the molecule is sanitized (not for
    // reaction templates). Hydrogen atoms keep theirs.
    const element_node = nodetype.len == 0 or std.mem.eql(u8, nodetype, "Element");
    const sanitized = ctx.options.sanitize and (ctx.meta == null or ctx.query_mode);
    if (sanitized and needs_clean and element_node and elemno != 1 and atom.radicals == 0) {
        if (atom.hydrogens) |h| {
            if (h == 0) atom.hydrogens = null;
        }
    }
    if (tetrahedral) atom.cip = cip_label;
    // RDKit's query atoms: the generic labels, and an element list that
    // is not empty.
    if (element_list and listed_all.len > 0) {
        const elements = try ctx.arena.alloc(u8, listed_all.len);
        for (elements, listed_all) |*d, z| d.* = @intCast(std.math.clamp(z, 0, element.max_atomic_num));
        atom.query = .{ .label = "ElementList", .list = elements, .negated = list_negated };
    } else if (query_label.len > 0) {
        atom.query = .{ .label = if (isRLabel(query_label)) "*" else if (std.mem.eql(u8, query_label, "a")) "A" else query_label };
    }
    atom.atomic_num = @intCast(elemno);
    atom.id = @intCast(atom_id);
    if (rgroup >= 0) atom.map = @intCast(rgroup);
    atom.fuse = atommap;
    if (sgroup != -1) atom.stereo = .{ .number = @intCast(sgroup), .kind = group_kind };

    const index: u32 = @intCast(frag.atoms.items.len);
    try frag.atoms.append(ctx.arena, atom);
    try frag.ids.put(ctx.arena, atom.id, index);
    try ctx.seen.put(ctx.arena, atom.id, {});
    if (std.mem.eql(u8, nodetype, "Nickname") or std.mem.eql(u8, nodetype, "Fragment")) {
        for (node.children) |*child| {
            if (!std.mem.eql(u8, child.name, "fragment")) continue;
            try parseFragment(ctx, frag, child, @intCast(atom_id));
            frag.needs_fuse = true;
        }
    }
    return index;
}

/// Whether the two order words are the pair `a` and `b`, in either order.
fn eqPair(x: []const u8, y: []const u8, a: []const u8, b: []const u8) bool {
    return (std.mem.eql(u8, x, a) and std.mem.eql(u8, y, b)) or (std.mem.eql(u8, x, b) and std.mem.eql(u8, y, a));
}

const BondRow = struct { id: i32, start: i32, end: i32, order: mol_mod.BondOrder, display: []const u8, query: u8 = 0, topology: u8 = 0 };

fn parseBondNode(_: *Context, node: *const Node) (Fail || Allocator.Error)!BondRow {
    var bond_id: i32 = -1;
    var start: i32 = -1;
    var end: i32 = -1;
    var order: mol_mod.BondOrder = .single;
    var display: []const u8 = "";
    var query: u8 = 0;
    var topology: u8 = 0;
    for (node.attributes) |attr| {
        const name = attr.name;
        const value = attr.value;
        if (std.mem.eql(u8, name, "id")) {
            bond_id = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "B")) {
            start = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "E")) {
            end = stoi(value) orelse return error.Skip;
        } else if (std.mem.eql(u8, name, "Order")) {
            var tokens = std.mem.tokenizeAny(u8, value, " \t\r\n");
            const first = tokens.next() orelse return error.Skip;
            const second = tokens.next();
            if (second != null or std.mem.eql(u8, value, "any")) {
                // Query bonds: single or double, single or aromatic, double
                // or aromatic, any.
                if (std.mem.eql(u8, value, "any")) {
                    query = 8;
                    order = .zero;
                } else if (tokens.next() != null) {
                    return error.Skip;
                } else if (eqPair(first, second.?, "1", "2")) {
                    query = 5;
                    order = .single;
                } else if (eqPair(first, second.?, "1", "1.5")) {
                    query = 6;
                    order = .single;
                } else if (eqPair(first, second.?, "2", "1.5")) {
                    query = 7;
                    order = .double;
                } else return error.Skip;
            } else if (std.mem.eql(u8, value, "1.5")) {
                order = .aromatic;
            } else if (std.mem.eql(u8, value, "dative")) {
                order = .dative;
            } else if (std.mem.eql(u8, value, "hydrogen") or std.mem.eql(u8, value, "Hydrogen")) {
                order = .zero;
            } else switch (stoi(first) orelse 1) {
                // Text that is no number is a single bond, as in RDKit's
                // ChemDraw reader (the plain XML reader drops the fragment).
                1 => order = .single,
                2 => order = .double,
                3 => order = .triple,
                4 => order = .quadruple,
                else => return error.Skip,
            }
        } else if (std.mem.eql(u8, name, "Topology")) {
            if (std.mem.eql(u8, value, "Ring")) {
                topology = 1;
            } else if (std.mem.eql(u8, value, "Chain")) {
                topology = 2;
            } else if (!std.mem.eql(u8, value, "RingOrChain") and !std.mem.eql(u8, value, "Unspecified")) return error.Skip;
        } else if (std.mem.eql(u8, name, "Display")) {
            display = value;
        }
    }
    return .{ .id = bond_id, .start = start, .end = end, .order = order, .display = display, .query = query, .topology = topology };
}

fn parseFragment(ctx: *Context, frag: *Fragment, node: *const Node, external_attachment: i32) (Fail || Allocator.Error)!void {
    var rows: std.ArrayList(BondRow) = .empty;
    for (node.children) |*child| {
        if (std.mem.eql(u8, child.name, "n")) {
            _ = try parseAtomNode(ctx, frag, child, external_attachment);
        } else if (std.mem.eql(u8, child.name, "b")) {
            const b = try parseBondNode(ctx, child);
            // Both atoms have to be known by now.
            const s = frag.ids.get(@intCast(@max(b.start, 0)));
            const e = frag.ids.get(@intCast(@max(b.end, 0)));
            if (b.start < 0 or b.end < 0 or s == null or e == null or s.? == e.?) return error.Skip;
            try rows.append(ctx.arena, b);
        }
    }
    for (rows.items) |b| {
        var begin = frag.ids.get(@intCast(b.start)).?;
        var end = frag.ids.get(@intCast(b.end)).?;
        var display = b.display;
        if (std.mem.eql(u8, display, "WedgeEnd")) {
            std.mem.swap(u32, &begin, &end);
            display = "WedgeBegin";
        } else if (std.mem.eql(u8, display, "WedgedHashEnd")) {
            std.mem.swap(u32, &begin, &end);
            display = "WedgedHashBegin";
        }
        var wedge: Wedge = .none;
        if (std.mem.eql(u8, display, "WedgeBegin")) {
            wedge = .up;
        } else if (std.mem.eql(u8, display, "WedgedHashBegin")) {
            wedge = .down;
        } else if (std.mem.eql(u8, display, "Wavy") and (b.order == .single or b.order == .double)) {
            wedge = .either;
        }
        try frag.bonds.append(ctx.arena, .{ .begin = begin, .end = end, .order = b.order, .cdx_id = b.id, .wedge = wedge, .query = b.query, .topology = b.topology });
    }
}

// ---------------------------------------------------------------------------
// Fusing nicknames: `replaceFragments` and `molzip`.

fn bondsOf(frag: *const Fragment, atom: u32, out: *std.ArrayList(u32), arena: Allocator) Allocator.Error!void {
    out.clearRetainingCapacity();
    for (frag.bonds.items, 0..) |b, i| {
        if (b.removed) continue;
        if (b.begin == atom or b.end == atom) try out.append(arena, @intCast(i));
    }
}

fn removeAtom(frag: *Fragment, atom: u32) void {
    frag.atoms.items[atom].removed = true;
    for (frag.bonds.items) |*b| {
        if (b.begin == atom or b.end == atom) b.removed = true;
    }
}

/// `replaceFragments`; false when RDKit gives the fragment up.
fn replaceFragments(ctx: *Context, frag: *Fragment) Allocator.Error!bool {
    // Labels in ascending order, as RDKit's std::map.
    var labels: std.ArrayList(u32) = .empty;
    for (frag.atoms.items) |a| {
        if (a.fuse == 0) continue;
        if (std.mem.indexOfScalar(u32, labels.items, a.fuse) == null) try labels.append(ctx.arena, a.fuse);
    }
    std.mem.sort(u32, labels.items, {}, std.sort.asc(u32));
    var to_remove: std.ArrayList(u32) = .empty;
    var ok = true;
    var bond_list: std.ArrayList(u32) = .empty;
    var xbond_list: std.ArrayList(u32) = .empty;
    for (labels.items) |label| {
        var replacement: ?u32 = null;
        var fragment_atoms: std.ArrayList(u32) = .empty;
        for (frag.atoms.items, 0..) |a, i| {
            if (a.fuse != label) continue;
            if (a.ordering != null) {
                replacement = @intCast(i);
            } else {
                try fragment_atoms.append(ctx.arena, @intCast(i));
            }
        }
        const rep = replacement orelse continue;
        const ordering = frag.atoms.items[rep].ordering.?;
        try bondsOf(frag, rep, &bond_list, ctx.arena);
        const original = try ctx.arena.dupe(u32, bond_list.items);
        for (original) |bi| {
            const bond = frag.bonds.items[bi];
            const pos = std.mem.indexOfScalar(i32, ordering, bond.cdx_id) orelse {
                ok = false;
                break;
            };
            if (pos >= fragment_atoms.items.len) {
                ok = false;
                break;
            }
            const xatom = fragment_atoms.items[pos];
            try bondsOf(frag, xatom, &xbond_list, ctx.arena);
            const xbonds = try ctx.arena.dupe(u32, xbond_list.items);
            for (xbonds) |xi| {
                const xb = frag.bonds.items[xi];
                const inner = if (xb.begin == xatom) xb.end else xb.begin;
                if (bond.begin == rep) {
                    try frag.bonds.append(ctx.arena, .{ .begin = inner, .end = bond.end, .order = bond.order, .cdx_id = -1 });
                } else {
                    try frag.bonds.append(ctx.arena, .{ .begin = bond.begin, .end = inner, .order = bond.order, .cdx_id = -1 });
                }
            }
        }
        if (!ok) break;
        try to_remove.append(ctx.arena, rep);
        try to_remove.appendSlice(ctx.arena, fragment_atoms.items);
    }
    // The batch is committed even when a replacement failed, but the
    // fragment is given up anyway.
    for (to_remove.items) |a| removeAtom(frag, a);
    return ok;
}

fn bondBetween(frag: *const Fragment, a: u32, b: u32) ?u32 {
    for (frag.bonds.items, 0..) |bond, i| {
        if (bond.removed) continue;
        if ((bond.begin == a and bond.end == b) or (bond.begin == b and bond.end == a)) return @intCast(i);
    }
    return null;
}

/// `molzip` on the node label: atoms with the same label are removed and
/// their neighbours bonded. false for the cases RDKit raises on.
fn molzip(ctx: *Context, frag: *Fragment) Allocator.Error!bool {
    const Mapping = struct { label: u32, a: ?u32 = null, a_dummy: u32, b: ?u32 = null, b_dummy: ?u32 = null };
    var mappings: std.ArrayList(Mapping) = .empty;
    var bond_list: std.ArrayList(u32) = .empty;
    for (frag.atoms.items, 0..) |atom, i| {
        if (atom.removed or atom.fuse == 0) continue;
        try bondsOf(frag, @intCast(i), &bond_list, ctx.arena);
        const attached: ?u32 = if (bond_list.items.len == 1) blk: {
            const b = frag.bonds.items[bond_list.items[0]];
            break :blk if (b.begin == i) b.end else b.begin;
        } else null;
        if (attached) |o| {
            if (frag.atoms.items[o].fuse != 0) return false; // linker bonds: not supported
        }
        var existing: ?*Mapping = null;
        for (mappings.items) |*m| {
            if (m.label == atom.fuse) existing = m;
        }
        if (existing) |m| {
            if (m.a == null or m.b_dummy != null) return false;
            m.b = attached;
            m.b_dummy = @intCast(i);
        } else {
            try mappings.append(ctx.arena, .{ .label = atom.fuse, .a = attached, .a_dummy = @intCast(i) });
        }
    }
    std.mem.sort(Mapping, mappings.items, {}, struct {
        fn less(_: void, x: Mapping, y: Mapping) bool {
            return x.label < y.label;
        }
    }.less);

    var used: std.ArrayList(u32) = .empty;
    for (mappings.items) |m| {
        const a = m.a orelse continue;
        const b = m.b orelse continue;
        const b_dummy = m.b_dummy orelse continue;
        if (bondBetween(frag, a, b) != null) return false;
        const bond_a = frag.bonds.items[bondBetween(frag, a, m.a_dummy) orelse return false];
        const bond_b = frag.bonds.items[bondBetween(frag, b, b_dummy) orelse return false];
        const a_is_start = bond_a.begin == a;
        const b_is_start = bond_b.begin == b;
        var dir_a: Wedge = bond_a.wedge;
        var dir_b: Wedge = bond_b.wedge;
        if (dir_a != .none and dir_b != .none) {
            if (!(dir_a == dir_b and a_is_start != b_is_start)) {
                dir_a = .none;
                dir_b = .none;
            } else dir_b = .none;
        }
        var start = a;
        var end = b;
        var dir: Wedge = .none;
        if (dir_a != .none) {
            if (!a_is_start) {
                start = b;
                end = a;
            }
            dir = dir_a;
        } else if (dir_b != .none) {
            if (b_is_start) {
                start = b;
                end = a;
            }
            dir = dir_b;
        }
        const order: mol_mod.BondOrder = if (bond_a.order != .single) bond_a.order else if (bond_b.order != .single) bond_b.order else .single;
        try frag.bonds.append(ctx.arena, .{ .begin = start, .end = end, .order = order, .cdx_id = -1, .wedge = dir });
        try used.append(ctx.arena, m.a_dummy);
        try used.append(ctx.arena, b_dummy);
    }
    for (used.items) |a| removeAtom(frag, a);
    return true;
}

// ---------------------------------------------------------------------------

/// The query of an atom: RDKit's generic atom queries and element lists as
/// a Molfile reads them.
fn queryInfo(arena: Allocator, atom: *mol_mod.Atom, info: *reaction_io.AtomInfo, q: AtomQuery) Allocator.Error!void {
    if (std.mem.eql(u8, q.label, "ElementList")) {
        try rxn_mdl.setList(arena, info, atom, q.list, q.negated);
        // RDKit gives the atom the first element of the list.
        atom.atomic_num = q.list[0];
        return;
    }
    _ = try rxn_mdl.setSymbol(arena, atom, info, q.label);
}

/// The molecule of a finished fragment, or null when it is left out.
fn buildMolecule(allocator: Allocator, ctx: *Context, frag: *Fragment, bond_length: f64) (Allocator.Error || error{BadFormat})!?Mol {
    const arena = ctx.arena;
    const map = try arena.alloc(u32, frag.atoms.items.len);
    var kept: u32 = 0;
    for (frag.atoms.items, 0..) |a, i| {
        map[i] = if (a.removed) mol_mod.removed_atom else kept;
        if (!a.removed) kept += 1;
    }
    var m = Mol.init(allocator);
    errdefer m.deinit();
    const coords = try arena.alloc(Coord, kept);
    const scale: f64 = if (bond_length > 0) target_bond_length / bond_length else 1;
    var any_atoms = false;
    for (frag.atoms.items) |a| {
        if (a.removed) continue;
        any_atoms = true;
        var atom: mol_mod.Atom = .{ .atomic_num = a.atomic_num };
        atom.formal_charge = @intCast(std.math.clamp(a.charge, -127, 127));
        atom.isotope = @intCast(@min(a.isotope, std.math.maxInt(u16)));
        if (a.hydrogens) |h| {
            atom.explicit_hs = @intCast(@min(h, 255));
            atom.no_implicit = true;
        }
        // RDKit's query atoms have no implicit hydrogens. An element atom
        // with a ChemDraw query property is one too in RDKit, made before
        // its valence is looked at; here it keeps its hydrogens, so that
        // sanitization does not make it a radical the query would then ask
        // for.
        if (a.query != null) atom.no_implicit = true;
        atom.atom_map = a.map;
        atom.radical_electrons = a.radicals;
        const idx = try m.addAtom(atom);
        coords[idx] = if (a.pos) |p| .{ p[0] * scale, -p[1] * scale, 0 } else .{ 0, 0, 0 };
    }
    var wedges: std.ArrayList(Wedge) = .empty;
    var raw_bonds: std.ArrayList(RawBond) = .empty;
    for (frag.bonds.items) |b| {
        if (b.removed) continue;
        try raw_bonds.append(arena, b);
        const begin = map[b.begin];
        const end = map[b.end];
        if (begin == end or m.bondBetween(begin, end) != null) {
            m.deinit();
            return null;
        }
        // A molecule keeps a query bond as the zero-order bond that SMILES
        // writes `~` (RDKit's bond of unspecified type); a template keeps
        // the order RDKit gives it and the query in its bond info.
        const as_query = b.query != 0 and ctx.meta == null;
        const bond_index = try m.addBond(begin, end, if (as_query) .zero else b.order);
        if (as_query) m.bonds.items[bond_index].query = if (b.query == 8) .other else .order;
        if (b.order == .aromatic) {
            m.atoms.items[begin].is_aromatic = true;
            m.atoms.items[end].is_aromatic = true;
        }
        try wedges.append(arena, b.wedge);
    }

    // Enhanced stereo groups, by number and kind.
    const Key = struct { kind: mol_mod.StereoGroupKind, number: i32 };
    var keys: std.ArrayList(Key) = .empty;
    var members: std.ArrayList(std.ArrayList(AtomIdx)) = .empty;
    for (frag.atoms.items, 0..) |a, i| {
        if (a.removed) continue;
        const mark = a.stereo orelse continue;
        var found: ?usize = null;
        for (keys.items, 0..) |k, j| {
            if (k.kind == mark.kind and k.number == mark.number) found = j;
        }
        if (found == null) {
            try keys.append(arena, .{ .kind = mark.kind, .number = mark.number });
            try members.append(arena, .empty);
            found = keys.items.len - 1;
        }
        try members.items[found.?].append(arena, map[i]);
    }
    for (keys.items, members.items) |k, ms| {
        const id: u32 = if (k.kind != .absolute and k.number > 0) @intCast(k.number) else 0;
        try m.addStereoGroup(k.kind, id, ms.items);
    }

    if (any_atoms) try m.setCoords(coords, false);
    // The raw atom behind each atom, kept in step with hydrogen removal.
    const origin = try arena.alloc(AtomIdx, m.numAtoms());
    var any_label = false;
    for (frag.atoms.items, 0..) |a, i| {
        if (a.removed) continue;
        origin[map[i]] = @intCast(i);
        if (a.cip != 0) any_label = true;
    }
    if (ctx.meta != null) {
        // A reaction template, as RDKit reads it for reactions and as
        // `reaction_mdl` reads RXN templates: the graph as drawn, hydrogen
        // atoms kept, stereo from the wedges and the drawing.
        if (any_atoms) {
            valence.update(&m, false, null) catch {};
            try coord_stereo.assignChiralTagsFromWedges(allocator, &m, wedges.items);
            coord_stereo.assignAtropisomers(&m, wedges.items);
            coord_stereo.assignBondStereoFromCoords(&m, wedges.items);
        }
        if (ctx.query_mode and ctx.options.sanitize) {
            // RDKit leaves out a fragment it cannot sanitize, a query too:
            // try the molecule as `parse` reads it.
            var trial = try m.clone(arena);
            for (raw_bonds.items, 0..) |rb, i| {
                if (rb.query == 0) continue;
                trial.bonds.items[i].order = .zero;
                trial.bonds.items[i].query = if (rb.query == 8) .other else .order;
            }
            trial.invalidateRings();
            builder.perceive(arena, &trial, .{ .wedges = wedges.items, .origin = origin }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    m.deinit();
                    return null;
                },
            };
        }
    } else if (ctx.options.sanitize) {
        builder.perceive(allocator, &m, .{ .wedges = wedges.items, .origin = origin }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // RDKit leaves the fragment out.
            else => {
                m.deinit();
                ctx.last_failure = .{ .err = err, .message = builder.sanitizeMessage(err) };
                return null;
            },
        };
        if (any_label) try chemDrawTetrahedral(allocator, arena, &m, frag, origin[0..m.numAtoms()]);
    }
    if (ctx.meta) |meta| {
        const ids = try arena.alloc(u32, m.numAtoms());
        for (ids, origin[0..m.numAtoms()]) |*id, o| id.* = frag.atoms.items[o].id;
        const infos = try arena.alloc(reaction_io.AtomInfo, m.numAtoms());
        @memset(infos, .{});
        for (infos, origin[0..m.numAtoms()], 0..) |*info, o, i| {
            if (frag.atoms.items[o].query) |q| try queryInfo(arena, &m.atoms.items[i], info, q);
            if (!ctx.query_mode) continue;
            const r = frag.atoms.items[o].restrict;
            info.mdl_h0 = r.no_implicit_hs;
            info.mdl_rbc = r.ring_bonds;
            info.cdx_rbc_as_drawn = r.ring_bonds_as_drawn;
            // The Molfile's zero is -1.
            info.mdl_subst = if (r.substituents == 0) -1 else @max(r.substituents, 0);
            info.cdx_subst_max = r.substituents_up_to;
            info.cdx_free_sites = r.free_sites;
            info.mdl_unsat = r.unsaturation > 0;
            info.cdx_saturated = r.unsaturation < 0;
        }
        const bond_infos = try arena.alloc(reaction_io.BondInfo, m.numBonds());
        @memset(bond_infos, .{});
        for (bond_infos, raw_bonds.items, 0..) |*info, rb, i| {
            const bond = &m.bonds.items[i];
            if (rb.query != 0) {
                // The bond keeps the type RDKit gives it (single or double
                // for the either-or kinds) but the query decides.
                const keep = bond.order;
                _ = rxn_mdl.bondFromType(info, bond, rb.query);
                if (rb.query != 8) bond.order = keep;
            }
            if (rb.topology != 0) try rxn_mdl.setTopology(arena, info, bond, rb.topology);
        }
        try meta.mols.append(arena, .{ .frag_id = frag.id, .atom_ids = ids, .atoms = infos, .bonds = bond_infos });
    }
    return m;
}

/// After RDKit's `checkChemDrawTetrahedralGeometries` (ChemDraw reader):
/// ChemDraw often states the configuration of a centre only as its CIP
/// label (`AS="R"` on an atom with `Geometry="Tetrahedral"`), with no wedge
/// drawn. Every such atom without a configuration from the drawing (and
/// without an atropisomer bond) gets one, which is inverted when the CIP
/// labeler gives the other letter. The atoms are settled one after the
/// other, in atom order, with the labels of the whole molecule recomputed
/// for each, so a label that depends on another centre sees the corrections
/// made so far. As in RDKit the letters are compared as they are (`R`
/// against a computed `r` is a mismatch), and an atom whose label cannot be
/// computed keeps the first guess (clockwise, counter-clockwise for `s`).
/// Marks on atoms that are no stereocentres go in the clean-up at the end.
///
/// Deliberately not RDKit: RDKit starts from a tag read from the clockwise
/// order of the `BondOrdering` in the plane (`getChirality`), and once one
/// atom has such a tag, a later atom whose tag cannot be read that way (a
/// bond made when a nickname was joined has no CDX id) gets none, so its
/// label is lost, and the labels next to it may come out otherwise. Which
/// labels survive would depend on the order of the atoms in the file; here
/// every label counts.
fn chemDrawTetrahedral(allocator: Allocator, arena: Allocator, m: *Mol, frag: *const Fragment, origin: []const AtomIdx) Allocator.Error!void {
    var pending: std.ArrayList(AtomIdx) = .empty;
    for (0..m.numAtoms()) |i| {
        const atom: AtomIdx = @intCast(i);
        const want = frag.atoms.items[origin[i]].cip;
        if (want == 0 or m.atoms.items[i].chiral_tag != .none or atropBond(m, atom)) continue;
        m.atoms.items[i].chiral_tag = if (want == 's') .ccw else .cw;
        try pending.append(arena, atom);
    }
    if (pending.items.len == 0) return;
    // Labels can depend on each other (pseudo-asymmetric centres): repeat
    // the pass until nothing flips, a bounded number of times.
    var round: usize = 0;
    while (round < 4) : (round += 1) {
        var flipped = false;
        for (pending.items) |atom| {
            var labels = try cip.assign(allocator, m, .{});
            defer labels.deinit();
            const want = frag.atoms.items[origin[atom]].cip;
            switch (labels.atoms[atom]) {
                .R, .S, .r, .s => |l| if (l.text()[0] != want) {
                    m.atoms.items[atom].chiral_tag = m.atoms.items[atom].chiral_tag.flipped();
                    flipped = true;
                },
                else => {},
            }
        }
        if (!flipped) break;
    }
    try stereo.cleanup(allocator, m);
}

fn atropBond(m: *const Mol, atom: AtomIdx) bool {
    for (m.bondsOf(atom)) |bi| {
        if (m.bonds.items[bi].atrop != .none) return true;
    }
    return false;
}

fn visit(allocator: Allocator, ctx: *Context, node: *const Node, bond_length: f64, mols: *std.ArrayList(Mol)) (Allocator.Error || error{BadFormat})!void {
    for (node.children) |*child| {
        if (std.mem.eql(u8, child.name, "fragment")) {
            var frag: Fragment = .{ .arena = ctx.arena };
            ctx.unsupported = null;
            parseFragment(ctx, &frag, child, -1) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Skip => {
                    if (ctx.unsupported != null) return error.BadFormat;
                    continue;
                },
            };
            if (frag.needs_fuse) {
                if (!try replaceFragments(ctx, &frag)) continue;
                if (!try molzip(ctx, &frag)) continue;
            }
            frag.id = if (child.attr("id")) |t| @intCast(@max(stoi(t) orelse 0, 0)) else 0;
            ctx.last_failure = null;
            const built = try buildMolecule(allocator, ctx, &frag, bond_length);
            if (built == null and ctx.options.keep_failures) {
                if (ctx.last_failure) |f| try ctx.failed.append(ctx.arena, .{ .at = mols.items.len, .failure = f });
            }
            if (built) |m| {
                mols.append(allocator, m) catch |err| {
                    var unlisted = m;
                    unlisted.deinit();
                    return err;
                };
                if (ctx.meta) |meta| {
                    for (ctx.groups.items) |g| {
                        const entry = try meta.groups.getOrPut(ctx.arena, g);
                        if (!entry.found_existing) entry.value_ptr.* = .empty;
                        try entry.value_ptr.append(ctx.arena, frag.id);
                    }
                }
            }
        } else if (std.mem.eql(u8, child.name, "scheme")) {
            if (ctx.meta) |meta| {
                for (child.children) |*step| {
                    if (std.mem.eql(u8, step.name, "step")) try meta.steps.append(ctx.arena, try parseStep(ctx.arena, step));
                }
            }
        } else if (std.mem.eql(u8, child.name, "group")) {
            const id: ?u32 = if (child.attr("id")) |t| if (stoi(t)) |n| (if (n >= 0) @as(u32, @intCast(n)) else null) else null else null;
            if (id) |g| try ctx.groups.append(ctx.arena, g);
            defer if (id != null) {
                _ = ctx.groups.pop();
            };
            try visit(allocator, ctx, child, bond_length, mols);
        } else {
            try visit(allocator, ctx, child, bond_length, mols);
        }
    }
}

fn parseStep(arena: Allocator, node: *const Node) Allocator.Error!Step {
    var step: Step = .{};
    for (node.attributes) |attr| {
        const list = try intList(arena, attr.value);
        if (std.mem.eql(u8, attr.name, "ReactionStepReactants")) {
            step.reactants = list;
        } else if (std.mem.eql(u8, attr.name, "ReactionStepProducts")) {
            step.products = list;
        } else if (std.mem.eql(u8, attr.name, "ReactionStepObjectsAboveArrow")) {
            step.above = list;
        } else if (std.mem.eql(u8, attr.name, "ReactionStepObjectsBelowArrow")) {
            step.below = list;
        } else if (std.mem.eql(u8, attr.name, "ReactionStepAtomMap")) {
            step.atom_map = list;
        }
    }
    return step;
}

/// Reads the molecules of a CDXML document, in document order.
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!Document {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    var ctx: Context = .{ .arena = arena_state.allocator(), .options = options };
    var mols = try readMolecules(allocator, &ctx, text);
    const entries = allocator.alloc(json.Entry, mols.items.len + ctx.failed.items.len) catch |err| {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
        return err;
    };
    // The fragments that failed go where they were in the document.
    var k: usize = 0;
    var f: usize = 0;
    for (entries) |*e| {
        if (f < ctx.failed.items.len and ctx.failed.items[f].at == k) {
            e.* = .{ .mol = Mol.init(allocator), .failure = ctx.failed.items[f].failure };
            f += 1;
        } else {
            e.* = .{ .mol = mols.items[k] };
            k += 1;
        }
    }
    mols.deinit(allocator);
    return .{ .allocator = allocator, .entries = entries };
}

fn readMolecules(allocator: Allocator, ctx: *Context, text: []const u8) (ParseError || Allocator.Error)!std.ArrayList(Mol) {
    const options = ctx.options;
    var doc = xml.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidXml => return error.InvalidXml,
    };
    defer doc.deinit();

    var mols: std.ArrayList(Mol) = .empty;
    errdefer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
    }
    if (std.mem.eql(u8, doc.root.name, "CDXML")) {
        const bond_length = parseDouble(doc.root.attr("BondLength") orelse return fail(options, "a CDXML document needs a BondLength")) orelse
            return fail(options, "BondLength is not a number");
        for (doc.root.children) |*page| {
            if (!std.mem.eql(u8, page.name, "page")) continue;
            visit(allocator, ctx, page, bond_length, &mols) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.BadFormat => return fail(options, ctx.unsupported orelse "unreadable CDXML"),
            };
        }
    }
    return mols;
}

/// Reads the molecules of a CDXML document as queries, as RDKit's
/// `MolsFromCDXML` leaves them: `A`, `Q`, `X`, `M`, `MH` and `*` atoms,
/// element lists (with `NOT`), the query bonds `any`, single or double,
/// single or aromatic and double or aromatic, and ring or chain topology
/// are read as `molfile_query` reads the same features of a Mol block, after
/// the same sanitization and removal of hydrogens. One query for each
/// molecule, as `parse` gives molecules. `options.sanitize` is
/// `molfile_query.ParseOptions.sanitize`. The caller deinitializes them and
/// frees the slice.
pub fn parseQueries(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || molfile_query.ParseError)![]molfile_query.QueryMol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var meta: Meta = .{};
    var ctx: Context = .{ .arena = arena, .options = options, .meta = &meta, .query_mode = true };
    var mols = try readMolecules(allocator, &ctx, text);
    defer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
    }
    var out: std.ArrayList(molfile_query.QueryMol) = .empty;
    errdefer {
        for (out.items) |*q| q.deinit();
        out.deinit(allocator);
    }
    for (mols.items, meta.mols.items) |*m, mm| {
        const tmpl: reaction_io.Template = .{
            .mol = m.*,
            .atoms = @constCast(mm.atoms),
            .bonds = @constCast(mm.bonds),
            .has_coords = m.coords != null,
        };
        var diag: molfile_query.Diagnostic = .{};
        var q = molfile_query.fromTemplate(allocator, &tmpl, .{ .sanitize = options.sanitize, .diagnostic = &diag }) catch |err| {
            if (err == error.InvalidMolfile) return fail(options, if (diag.message.len > 0) diag.message else "query that cannot be read");
            return err;
        };
        out.append(allocator, q) catch |err| {
            q.deinit();
            return err;
        };
    }
    return out.toOwnedSlice(allocator);
}

/// The first molecule of `parseQueries`.
pub fn parseQuery(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || molfile_query.ParseError)!molfile_query.QueryMol {
    const all = try parseQueries(allocator, text, options);
    defer allocator.free(all);
    if (all.len == 0) {
        return fail(options, "no molecule in the CDXML document");
    }
    for (all[1..]) |*q| q.deinit();
    return all[0];
}

/// Reads the reactions of a CDXML document: one per step of a reaction
/// scheme (`scheme`, `step`), in document order, after RDKit's
/// `ReactionsFromCDXMLBlock`. A step's reactants and products are the
/// fragments (or groups of fragments, which become one template) of its
/// `ReactionStepReactants` and `ReactionStepProducts`, its agents those of
/// `ReactionStepObjectsAboveArrow` and `ReactionStepObjectsBelowArrow`;
/// objects that are no molecule (text, arrows) are left out, and so are
/// steps with no molecule at all. The pairs of node ids of
/// `ReactionStepAtomMap` give the atom maps, 1 for the first pair and so
/// on. The templates are the molecules as `parse` reads them, and like
/// RDKit's they have no implicit properties (`reaction_io.Origin.mdl`).
///
/// Deliberately not RDKit (see "CDXML" in `docs/rdkit-differences.md`):
/// RDKit gives each molecule the role and atom maps of the last step that
/// names it, so a molecule in several steps is only in the last one, and
/// it does not clear its templates between reactions, so each reaction
/// also holds the templates of the ones before it; RDKit also reads the
/// molecules without sanitization and keeps their hydrogen atoms.
pub fn parseReactions(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)![]reaction_io.ChemicalReaction {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var meta: Meta = .{};
    var ctx: Context = .{ .arena = arena, .options = options, .meta = &meta };
    var mols = try readMolecules(allocator, &ctx, text);
    defer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
    }

    var out: std.ArrayList(reaction_io.ChemicalReaction) = .empty;
    errdefer {
        for (out.items) |*r| r.deinit();
        out.deinit(allocator);
    }
    for (meta.steps.items) |step| {
        // Node id -> atom map number.
        var maps: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        var k: usize = 0;
        while (k + 1 < step.atom_map.len) : (k += 2) {
            const number: u32 = @intCast(k / 2 + 1);
            for (step.atom_map[k .. k + 2]) |id| {
                if (id >= 0) try maps.put(arena, @intCast(id), number);
            }
        }
        var rxn = try reaction_io.ChemicalReaction.init(allocator, .mdl);
        errdefer rxn.deinit();
        var any = false;
        const roles = [_]struct { role: reaction_io.Role, lists: [2][]const i32 }{
            .{ .role = .reactant, .lists = .{ step.reactants, &.{} } },
            .{ .role = .agent, .lists = .{ step.above, step.below } },
            .{ .role = .product, .lists = .{ step.products, &.{} } },
        };
        for (roles) |r| {
            for (r.lists) |list| {
                for (list) |entry| {
                    if (entry < 0) continue;
                    if (try stepTemplate(&rxn, &meta, mols.items, @intCast(entry), &maps)) |t| {
                        try rxn.templates(r.role).append(rxn.allocator(), t);
                        any = true;
                    }
                }
            }
        }
        if (!any) {
            rxn.deinit();
            continue;
        }
        try out.append(allocator, rxn);
    }
    return out.toOwnedSlice(allocator);
}

/// The template for one object of a step: the molecule of a fragment, or
/// the molecules of a group put together; null when it holds none.
fn stepTemplate(rxn: *reaction_io.ChemicalReaction, meta: *const Meta, mols: []const Mol, entry: u32, maps: *const std.AutoHashMapUnmanaged(u32, u32)) Allocator.Error!?reaction_io.Template {
    const a = rxn.allocator();
    var mol = Mol.init(a);
    var coords: std.ArrayList(Coord) = .empty;
    var any = false;
    var all_coords = true;
    const members: []const u32 = if (meta.groups.get(entry)) |g| g.items else &.{entry};
    for (meta.mols.items, mols) |mm, *src| {
        if (std.mem.indexOfScalar(u32, members, mm.frag_id) == null) continue;
        const offset: AtomIdx = @intCast(mol.numAtoms());
        for (src.atoms.items, mm.atom_ids) |atom, id| {
            var copy = atom;
            if (maps.get(id)) |n| copy.atom_map = n;
            _ = try mol.addAtom(copy);
        }
        for (src.bonds.items) |bond| {
            var b = bond;
            b.begin += offset;
            b.end += offset;
            b.stereo_atoms = .{ b.stereo_atoms[0] + offset, b.stereo_atoms[1] + offset };
            const bi = try mol.addBond(b.begin, b.end, b.order);
            mol.bonds.items[bi] = b;
        }
        for (src.stereo_groups.items) |g| {
            const atoms = try a.alloc(AtomIdx, g.atoms.len);
            for (atoms, g.atoms) |*d, s| d.* = s + offset;
            try mol.addStereoGroup(g.kind, g.id, atoms);
        }
        if (src.coords) |c| try coords.appendSlice(a, c) else all_coords = false;
        any = true;
    }
    if (!any) return null;
    if (all_coords and coords.items.len == mol.numAtoms()) try mol.setCoords(coords.items, false);
    const atoms = try a.alloc(reaction_io.AtomInfo, mol.numAtoms());
    const bonds = try a.alloc(reaction_io.BondInfo, mol.numBonds());
    var next_atom: usize = 0;
    var next_bond: usize = 0;
    for (meta.mols.items) |mm| {
        if (std.mem.indexOfScalar(u32, members, mm.frag_id) == null) continue;
        @memcpy(atoms[next_atom..][0..mm.atoms.len], mm.atoms);
        @memcpy(bonds[next_bond..][0..mm.bonds.len], mm.bonds);
        next_atom += mm.atoms.len;
        next_bond += mm.bonds.len;
    }
    return .{ .mol = mol, .atoms = atoms, .bonds = bonds, .has_coords = mol.coords != null };
}

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

fn expectMolecules(text: []const u8, expected: []const []const u8) !void {
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    try testing.expectEqual(expected.len, doc.entries.len);
    for (doc.entries, expected) |*e, want| {
        const s = try smiles_writer.write(testing.allocator, &e.mol, .{});
        defer testing.allocator.free(s);
        try testing.expectEqualStrings(want, s);
    }
}

test "a fragment with a wedge" {
    try expectMolecules(
        \\<?xml version="1.0"?><CDXML BondLength="14.4"><page>
        \\<fragment id="1">
        \\<n id="2" p="100 100"/><n id="3" p="114 108" Element="7"/>
        \\<n id="4" p="114 92" Element="8" Charge="-1"/><n id="5" p="128 100" Element="8"/>
        \\<b id="6" B="2" E="3"/><b id="7" B="2" E="4" Display="WedgeBegin"/><b id="8" B="2" E="5" Order="2"/>
        \\</fragment></page></CDXML>
    , &.{"NC([O-])=O"});
}

test "a nickname is replaced by its fragment" {
    // C-X with X = O-CH3 (nickname OMe).
    try expectMolecules(
        \\<CDXML BondLength="14.4"><page>
        \\<fragment id="1">
        \\<n id="2" p="0 0"/><n id="3" p="10 0" NodeType="Nickname" BondOrdering="5">
        \\<fragment id="10"><n id="11" NodeType="ExternalConnectionPoint" p="0 0"/><n id="12" Element="8" p="1 0"/><n id="13" p="2 0"/>
        \\<b id="14" B="11" E="12"/><b id="15" B="12" E="13"/></fragment></n>
        \\<b id="5" B="2" E="3"/>
        \\</fragment></page></CDXML>
    , &.{"COC"});
}

test "errors" {
    try testing.expectError(error.InvalidXml, parse(testing.allocator, "<CDXML>", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator, "<CDXML><page/></CDXML>", .{}));
    var doc = try parse(testing.allocator, "<other/>", .{});
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 0), doc.entries.len);
}

test "a fragment with two bonds between the same atoms is left out, and freed" {
    const text =
        \\<CDXML BondLength="14.4"><page>
        \\<fragment id="1"><n id="2" p="0 0"/><n id="3" p="14 0"/><n id="4" p="28 0"/>
        \\<b id="5" B="2" E="3"/><b id="6" B="3" E="4"/><b id="7" B="3" E="2"/></fragment>
        \\<fragment id="8"><n id="9" p="0 20"/><n id="10" p="14 20" Element="8"/><b id="11" B="9" E="10"/></fragment>
        \\</page></CDXML>
    ;
    try expectMolecules(text, &.{"CO"});
    const queries = try parseQueries(testing.allocator, text, .{});
    defer testing.allocator.free(queries);
    defer for (queries) |*q| q.deinit();
    try testing.expectEqual(@as(usize, 1), queries.len);
    const reactions = try parseReactions(testing.allocator, text, .{});
    defer testing.allocator.free(reactions);
    try testing.expectEqual(@as(usize, 0), reactions.len);
}

fn parseOrOutOfMemory(allocator: Allocator, text: []const u8) !void {
    var doc = try parse(allocator, text, .{});
    doc.deinit();
    const queries = try parseQueries(allocator, text, .{});
    for (queries) |*q| q.deinit();
    allocator.free(queries);
    const reactions = try parseReactions(allocator, text, .{});
    for (reactions) |*r| r.deinit();
    allocator.free(reactions);
}

test "running out of memory leaves nothing behind" {
    try testing.checkAllAllocationFailures(testing.allocator, parseOrOutOfMemory, .{
        \\<CDXML BondLength="14.4"><page>
        \\<fragment id="1"><n id="2" p="0 0"/><n id="3" p="14 0" Element="8"/><b id="4" B="2" E="3"/></fragment>
        \\<fragment id="5"><n id="6" p="40 0"/><n id="7" p="54 0" Element="7"/><b id="8" B="6" E="7"/></fragment>
        \\<scheme id="9"><step id="10" ReactionStepReactants="1" ReactionStepProducts="5"/></scheme>
        \\</page></CDXML>
    });
}

const query_cdxml =
    \\<CDXML BondLength="14.4"><page><fragment id="1">
    \\<n id="2" p="0 0"/><n id="3" p="14 0"/><n id="4" p="28 0" NodeType="ElementList" ElementList="7 8"/>
    \\<n id="5" p="42 0" NodeType="GenericNickname" GenericNickname="A"><t><s>A</s></t></n>
    \\<b id="6" B="2" E="3" Order="any"/><b id="7" B="3" E="4" Order="1 2"/><b id="8" B="4" E="5" Topology="Ring"/>
    \\</fragment></page></CDXML>
;

test "query atoms have no implicit hydrogens and query bonds are bonds of unspecified type" {
    // The element list is its first element, the `A` atom a dummy.
    try expectMolecules(query_cdxml, &.{"*[N]~C~C"});
}

test "the queries of a document" {
    const all = try parseQueries(testing.allocator, query_cdxml, .{});
    defer testing.allocator.free(all);
    defer for (all) |*q| q.deinit();
    try testing.expectEqual(@as(usize, 1), all.len);
    const text = try @import("smarts_writer.zig").write(testing.allocator, &all[0].query);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("[#6]~[#6]-,=[#7,#8]-&@[!#1]", text);
}

// RDKit 2026.09.2: `MolsFromCDXMLFile` with `parseQueries`, `MolToSmarts`
// (the files of `test_data/CDXML/queries`, one property each).
test "ChemDraw's atom restrictions are read into queries" {
    const cases = [_]struct { attribute: []const u8, smarts: []const u8 }{
        .{ .attribute = "ImplicitHydrogens=\"yes\"", .smarts = "[#6]-[#6]-[!#1&h0]" },
        .{ .attribute = "RingBondCount=\"NoRingBonds\"", .smarts = "[#6]-[#6]-[!#1&x0]" },
        .{ .attribute = "RingBondCount=\"SimpleRing\"", .smarts = "[#6]-[#6]-[!#1&x2]" },
        .{ .attribute = "RingBondCount=\"Fusion\"", .smarts = "[#6]-[#6]-[!#1&x3]" },
        .{ .attribute = "RingBondCount=\"SpiroOrHigher\"", .smarts = "[#6]-[#6]-[!#1&x{4-}]" },
        .{ .attribute = "RingBondCount=\"AsDrawn\"", .smarts = "[#6]-[#6]-[!#1&x0]" },
        .{ .attribute = "SubstituentsExactly=\"2\"", .smarts = "[#6]-[#6]-[!#1&D2]" },
        .{ .attribute = "SubstituentsUpTo=\"2\"", .smarts = "[#6]-[#6]-[!#1&D{0-2}]" },
        .{ .attribute = "FreeSites=\"1\"", .smarts = "[#6]-[#6]-[!#1&D{1-2}]" },
        .{ .attribute = "UnsaturatedBonds=\"MustBePresent\"", .smarts = "[#6]-[#6]-[!#1&$(*=,:,#*)]" },
        .{ .attribute = "UnsaturatedBonds=\"MustBeAbsent\"", .smarts = "[#6]-[#6]-[!#1&!$(*=,:,#*)]" },
        .{ .attribute = "RingBondCount=\"Unspecified\"", .smarts = "[#6]-[#6]-[!#1]" },
    };
    for (cases) |case| {
        const text = try std.fmt.allocPrint(testing.allocator,
            \\<CDXML BondLength="14.4"><page><fragment id="1">
            \\<n id="2" p="0 0"/><n id="3" p="14 0"/>
            \\<n id="4" p="28 0" NodeType="GenericNickname" GenericNickname="A" {s}><t><s>A</s></t></n>
            \\<b id="5" B="2" E="3"/><b id="6" B="3" E="4"/>
            \\</fragment></page></CDXML>
        , .{case.attribute});
        defer testing.allocator.free(text);
        const all = try parseQueries(testing.allocator, text, .{});
        defer testing.allocator.free(all);
        defer for (all) |*q| q.deinit();
        try testing.expectEqual(@as(usize, 1), all.len);
        const smarts_text = try @import("smarts_writer.zig").write(testing.allocator, &all[0].query);
        defer testing.allocator.free(smarts_text);
        try testing.expectEqualStrings(case.smarts, smarts_text);
        // A molecule does not have them.
        try expectMolecules(text, &.{"*CC"});
    }
}

test "a restriction on an element atom leaves its hydrogens alone" {
    // A ring carbon that must be a spiro atom: no radical in the query.
    const text =
        \\<CDXML BondLength="14.4"><page><fragment id="1">
        \\<n id="2" p="0 0"/><n id="3" p="14 0" RingBondCount="SpiroOrHigher"/><n id="4" p="7 12"/>
        \\<b id="5" B="2" E="3"/><b id="6" B="3" E="4"/><b id="7" B="4" E="2"/>
        \\</fragment></page></CDXML>
    ;
    const all = try parseQueries(testing.allocator, text, .{});
    defer testing.allocator.free(all);
    defer for (all) |*q| q.deinit();
    const smarts_text = try @import("smarts_writer.zig").write(testing.allocator, &all[0].query);
    defer testing.allocator.free(smarts_text);
    try testing.expectEqualStrings("[#6]1-[#6&x{4-}]-[#6]-1", smarts_text);
}

fn chiralCdxml(comptime label: []const u8) []const u8 {
    return
    \\<CDXML BondLength="14.4"><page><fragment id="1">
    \\<n id="2" p="100 100" Geometry="Tetrahedral" AS="
    ++ label ++
        \\"/>
        \\<n id="3" p="114 108" Element="9"/><n id="4" p="86 108" Element="17"/><n id="5" p="100 84" Element="35"/>
        \\<b id="6" B="2" E="3"/><b id="7" B="2" E="4"/><b id="8" B="2" E="5"/>
        \\</fragment></page></CDXML>
    ;
}

test "a centre marked only with its CIP label" {
    // (R)- and (S)-bromochlorofluoromethane, drawn without wedges.
    try expectMolecules(chiralCdxml("R"), &.{"F[C@H](Cl)Br"});
    try expectMolecules(chiralCdxml("S"), &.{"F[C@@H](Cl)Br"});
    try expectMolecules(chiralCdxml("N"), &.{"FC(Cl)Br"});
}

test "hydrogen counts ChemDraw marks for clean-up" {
    // A count of zero on an atom marked NeedsClean is recomputed (BH3); one
    // without the mark is kept.
    try expectMolecules(
        \\<CDXML BondLength="14.4"><page>
        \\<fragment id="1"><n id="2" p="0 0" Element="5" NumHydrogens="0" NeedsClean="yes"/></fragment>
        \\<fragment id="3"><n id="4" p="0 0" Element="5" NumHydrogens="0"/></fragment>
        \\</page></CDXML>
    , &.{ "B", "[B]" });
}

test "a reaction scheme" {
    const text =
        \\<CDXML BondLength="14.4"><page>
        \\<fragment id="1"><n id="2" p="0 0" Element="8"/><n id="3" p="14 0"/><b id="4" B="2" E="3"/></fragment>
        \\<group id="20"><fragment id="5"><n id="6" p="40 0" Element="7"/></fragment>
        \\<fragment id="7"><n id="8" p="60 0" Element="17"/></fragment></group>
        \\<fragment id="9"><n id="10" p="80 0" Element="11"/></fragment>
        \\<fragment id="11"><n id="12" p="100 0" Element="7"/><n id="13" p="114 0"/><b id="14" B="12" E="13"/></fragment>
        \\<scheme id="30"><step id="31" ReactionStepReactants="1 20" ReactionStepProducts="11"
        \\ ReactionStepObjectsBelowArrow="9 99" ReactionStepAtomMap="3 13"/></scheme>
        \\<scheme id="32"><step id="33"/></scheme>
        \\</page></CDXML>
    ;
    const rxns = try parseReactions(testing.allocator, text, .{});
    defer {
        for (rxns) |*r| r.deinit();
        testing.allocator.free(rxns);
    }
    try testing.expectEqual(@as(usize, 1), rxns.len);
    const smiles = try reaction_io.writeSmiles(testing.allocator, &rxns[0], .{ .canonical = false });
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings("O[CH3:1].(N.Cl)>[NaH]>N[CH3:1]", smiles);
}

test "non-finite positions are errors, fragments that do not sanitize can be reported" {
    var diag: json.Diagnostic = .{};
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\<CDXML BondLength="14.4"><page id="1"><fragment id="2"><n id="3" p="nan 0" Element="6"/><n id="4" p="14 0" Element="8"/><b id="5" B="3" E="4"/></fragment></page></CDXML>
    , .{ .diagnostic = &diag }));
    try testing.expectEqualStrings("atom position is not finite", diag.message);
    const text =
        \\<CDXML BondLength="14.4"><page id="1">
        \\<fragment id="2"><n id="3" p="0 0"/><n id="4" p="14 0" Element="9"/><n id="5" p="-14 0" Element="9"/><n id="6" p="0 14" Element="9"/>
        \\<n id="7" p="0 -14" Element="9"/><n id="8" p="10 10" Element="9"/>
        \\<b id="9" B="3" E="4"/><b id="10" B="3" E="5"/><b id="11" B="3" E="6"/><b id="12" B="3" E="7"/><b id="13" B="3" E="8"/></fragment>
        \\<fragment id="20"><n id="21" p="50 0" Element="8"/></fragment></page></CDXML>
    ;
    // RDKit leaves the fragment out.
    var plain = try parse(testing.allocator, text, .{});
    defer plain.deinit();
    try testing.expectEqual(@as(usize, 1), plain.entries.len);
    var doc = try parse(testing.allocator, text, .{ .keep_failures = true });
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 2), doc.entries.len);
    try testing.expectEqual(error.InvalidValence, doc.entries[0].failure.?.err);
    try testing.expect(doc.entries[1].failure == null);
    try testing.expectEqual(@as(u8, 8), doc.entries[1].mol.atoms.items[0].atomic_num);
}
