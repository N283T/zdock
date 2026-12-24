//! Reactions as Marvin documents (`ReactionToMrvBlock`), after RDKit's
//! `MarvinWriter.cpp` and `MarvinDefs.cpp`; reading is `mrv.parseReaction`.
//!
//! A document has one `MDocument` with `MChemicalStruct/reaction`:
//! `reactantList`, `agentList` and `productList` hold one `molecule` per
//! template (empty lists are left out), followed by the `arrow`; `MReactionSign`
//! elements next to the `MChemicalStruct` are the plus signs between
//! templates. Molecule, atom and bond identifiers (`m1`, `a1`, `b1`) count on
//! through the whole reaction. Like RDKit's, the writer
//!
//! - keeps aromatic bonds aromatic (`order="A"`), as it does not kekulize,
//! - writes coordinates only for templates that have them, and then with six
//!   significant digits (`%g`), and the wedges and crossed double bonds the
//!   Molfile writer draws; a reaction read from SMARTS or SMILES has neither,
//! - writes the query bonds SD, SA, DA and Any (`order="1"` with
//!   `queryType`), and refuses every other query bond, a query on a bond of
//!   the template that is not one of those (`-`, `@`, `-,#`) included,
//! - writes any atom with an element as that element, and every other atom
//!   as `*` or, for an R group, `R` with `rgroupRef`; the generic atoms
//!   `Q`, `X`, `M`, `AH`, `QH`, `XH`, `MH` of Molfiles are refused,
//! - writes `mrvValence` or `hydrogenCount` only for the atoms RDKit does:
//!   non-organic elements of templates that are not queries (agents, and all
//!   templates read from SMILES),
//! - puts the plus signs and the arrow where there is room between the
//!   templates' bounding boxes, by RDKit's rules (a reaction without
//!   coordinates gets an arrow with no type and all coordinates zero).
//!
//! `MolToMrvBlock`'s `GenericGroups` conversion, S-groups and the
//! `mrvAlias` of R groups are not written.

const std = @import("std");
const Allocator = std.mem.Allocator;
const rio = @import("reaction_io.zig");
const rxn_mdl = @import("reaction_mdl.zig");
const mol_mod = @import("mol.zig");
const coord_stereo = @import("coord_stereo.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const libm = @import("libm.zig");

const Template = rio.Template;
const Mol = mol_mod.Mol;

pub const WriteError = error{
    /// An atom or bond query Marvin has no word for (RDKit's
    /// `MarvinWriterException`); `WriteOptions.message` says which.
    UnsupportedQuery,
    /// A bond order Marvin has no word for.
    UnsupportedBondOrder,
} || Allocator.Error;

pub const WriteOptions = struct {
    message: ?*[]const u8 = null,
};

/// The start of a document: the XML declaration and the `cml` element.
pub const header =
    "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" ++
    "<cml xmlns=\"http://www.chemaxon.com\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" " ++
    "xsi:schemaLocation=\"http://www.chemaxon.com http://www.chemaxon.com/marvin/schema/mrvSchema_20_20_0.xsd\">";

pub const footer = "</cml>";

const arrow_min_length = 1.0;
const arrow_space = 0.5;
const plus_space = 1.0;
const dbl_max = std.math.floatMax(f64);

fn unsupported(options: WriteOptions, message: []const u8) WriteError {
    if (options.message) |m| m.* = message;
    return error.UnsupportedQuery;
}

// ---------------------------------------------------------------------------
// Numbers

/// Six significant digits of `v` (positive, finite): the integer of six
/// digits and the decimal exponent of the first, rounded from the exact
/// binary value as C's `printf` rounds (ties to even). Zig's own formatting
/// rounds the shortest text that reads back as `v`, which can differ in the
/// last digit.
fn sixDigits(a: Allocator, v: f64) Allocator.Error!struct { digits: u64, exponent: i32 } {
    const big = std.math.big.int.Managed;
    const bits: u64 = @bitCast(v);
    const biased: i32 = @intCast((bits >> 52) & 0x7ff);
    const frac = bits & ((@as(u64, 1) << 52) - 1);
    const m: u64 = if (biased == 0) frac else frac | (@as(u64, 1) << 52);
    const e: i32 = if (biased == 0) -1074 else biased - 1075;

    var x: i32 = @intFromFloat(@floor(libm.log10(v)));
    var tries: usize = 0;
    while (tries < 4) : (tries += 1) {
        var num = try big.initSet(a, m);
        defer num.deinit();
        var den = try big.initSet(a, 1);
        defer den.deinit();
        if (e > 0) try num.shiftLeft(&num, @intCast(e)) else if (e < 0) try den.shiftLeft(&den, @intCast(-e));
        var ten = try big.initSet(a, 10);
        defer ten.deinit();
        const k = 5 - x;
        if (k > 0) {
            var f = try big.init(a);
            defer f.deinit();
            try f.pow(&ten, @intCast(k));
            try num.mul(&num, &f);
        } else if (k < 0) {
            var f = try big.init(a);
            defer f.deinit();
            try f.pow(&ten, @intCast(-k));
            try den.mul(&den, &f);
        }
        var q = try big.init(a);
        defer q.deinit();
        var r = try big.init(a);
        defer r.deinit();
        try q.divFloor(&r, &num, &den);
        try r.shiftLeft(&r, 1);
        const order = r.toConst().order(den.toConst());
        var n: u64 = q.toInt(u64) catch std.math.maxInt(u64);
        if (order == .gt or (order == .eq and n % 2 == 1)) n += 1;
        if (n >= 1_000_000) {
            x += 1;
            continue;
        }
        if (n < 100_000) {
            x -= 1;
            continue;
        }
        return .{ .digits = n, .exponent = x };
    }
    unreachable;
}

/// `getDoubleAsText`: six significant digits as C++ streams write them
/// (`%g`), and "0.00000" for anything below 1e-5.
fn appendNumber(a: Allocator, out: *std.ArrayList(u8), value: f64) Allocator.Error!void {
    if (!(@abs(value) >= 0.00001) or !std.math.isFinite(value)) return out.appendSlice(a, "0.00000");
    return appendGeneral(a, out, value);
}

/// A number as a C++ stream writes it by default: six significant digits
/// (`%g`), "0" for zero.
pub fn appendGeneral(a: Allocator, out: *std.ArrayList(u8), value: f64) Allocator.Error!void {
    if (value == 0 or !std.math.isFinite(value)) return out.append(a, '0');
    const six = try sixDigits(a, @abs(value));
    var digits_buf: [6]u8 = undefined;
    _ = std.fmt.bufPrint(&digits_buf, "{d}", .{six.digits}) catch unreachable;
    const digits = std.mem.trimEnd(u8, &digits_buf, "0");
    if (value < 0) try out.append(a, '-');
    const exponent = six.exponent;
    if (exponent < -4 or exponent >= 6) {
        try out.append(a, digits[0]);
        if (digits.len > 1) {
            try out.append(a, '.');
            try out.appendSlice(a, digits[1..]);
        }
        try out.print(a, "e{s}{d:0>2}", .{ if (exponent < 0) "-" else "+", @abs(exponent) });
    } else if (exponent >= 0) {
        const int_len: usize = @intCast(exponent + 1);
        for (0..int_len) |i| try out.append(a, if (i < digits.len) digits[i] else '0');
        if (digits.len > int_len) {
            try out.append(a, '.');
            try out.appendSlice(a, digits[int_len..]);
        }
    } else {
        try out.appendSlice(a, "0.");
        try out.appendNTimes(a, '0', @intCast(-exponent - 1));
        try out.appendSlice(a, digits);
    }
}

// ---------------------------------------------------------------------------
// The Marvin view of a template

const Stereo = enum { none, wedge, hash, either_double, either_single };

const MAtom = struct {
    id: u32 = 0,
    element: []const u8 = "",
    x2: f64 = dbl_max,
    y2: f64 = dbl_max,
    x3: f64 = dbl_max,
    y3: f64 = dbl_max,
    z3: f64 = dbl_max,
    charge: i32 = 0,
    radical: []const u8 = "",
    isotope: u32 = 0,
    rgroup: i64 = -1,
    valence: i32 = -1,
    hydrogens: i32 = 0,
    group: []const u8 = "",
    map: u32 = 0,

    fn isElement(self: MAtom) bool {
        return !std.mem.eql(u8, self.element, "*") and !std.mem.eql(u8, self.element, "R");
    }
};

const MBond = struct {
    id: u32 = 0,
    first: u32 = 0,
    second: u32 = 0,
    order: []const u8 = "",
    query_type: []const u8 = "",
    convention: []const u8 = "",
    stereo: Stereo = .none,
};

const MMol = struct {
    id: u32 = 0,
    atoms: []MAtom = &.{},
    bonds: []MBond = &.{},

    fn has2d(self: *const MMol) bool {
        for (self.atoms) |a| {
            if (a.x2 == dbl_max or a.y2 == dbl_max) return false;
        }
        return true;
    }

    fn has3d(self: *const MMol) bool {
        for (self.atoms) |a| {
            if (a.x3 == dbl_max or a.y3 == dbl_max or a.z3 == dbl_max) return false;
        }
        return true;
    }

    fn hasCoords(self: *const MMol) bool {
        return self.has2d() or self.has3d();
    }
};

fn radicalName(electrons: u8) []const u8 {
    return switch (electrons) {
        1 => "monovalent",
        2 => "divalent",
        3 => "trivalent4",
        4 => "4",
        else => "",
    };
}

const organic_subset = [_]u8{ 5, 6, 7, 8, 9, 15, 16, 17, 35, 53 };

fn inOrganicSubset(z: u8) bool {
    return std.mem.indexOfScalar(u8, &organic_subset, z) != null;
}

/// Whether RDKit's template atom is a query atom: SMARTS atoms are, and so
/// are the reactant and product atoms RDKit turns into queries when it reads
/// an RXN or MRV file; the atoms of reaction SMILES and every agent of those
/// files are plain atoms.
fn isQueryAtom(rxn: *const rio.ChemicalReaction, role: rio.Role, info: rio.AtomInfo) bool {
    if (info.query != null or info.kind != .plain) return true;
    return rxn.origin == .mdl and role != .agent;
}

fn elementType(info: rio.AtomInfo, atom: mol_mod.Atom, options: WriteOptions) WriteError![]const u8 {
    if (info.rlabel != 0) return "R";
    if (atom.atomic_num != 0) return element.symbol(atom.atomic_num);
    if (info.label != null) return unsupported(options, "Query atoms are not supported for MarvinWriter");
    if (info.mdl_symbol) |s| {
        if (!std.mem.eql(u8, s, "A")) return unsupported(options, "Query atoms are not supported for MarvinWriter");
    }
    return "*";
}

fn bondWords(t: *const Template, bi: usize, options: WriteOptions) WriteError!struct { order: []const u8, query: []const u8, convention: []const u8 } {
    const bond = t.mol.bonds.items[bi];
    const info = t.bonds[bi];
    if (info.kind != .plain) {
        const query_message = "Only SA, DA, SD, and Any query bond are supported for MarvinWriter";
        if (info.topology != 0 or info.negated) return unsupported(options, query_message);
        const word: []const u8 = switch (info.kind) {
            .single_or_aromatic => "SA",
            .single_or_double => "SD",
            .double_or_aromatic => "DA",
            .any => "Any",
            .bond_or => blk: {
                const pair = info.or_orders orelse return unsupported(options, query_message);
                const has = struct {
                    fn f(p: [2]mol_mod.BondOrder, x: mol_mod.BondOrder) bool {
                        return p[0] == x or p[1] == x;
                    }
                }.f;
                if (pair[0] == pair[1]) return unsupported(options, query_message);
                if (has(pair, .single) and has(pair, .double)) break :blk "SD";
                if (has(pair, .single) and has(pair, .aromatic)) break :blk "SA";
                if (has(pair, .double) and has(pair, .aromatic)) break :blk "DA";
                return unsupported(options, query_message);
            },
            else => return unsupported(options, "Only 1,2,3,Aromatic, and query bonds SA, DA, and SD are supported for MarvinWriter"),
        };
        return .{ .order = "1", .query = word, .convention = "" };
    }
    return switch (bond.order) {
        .single, .double => .{ .order = if (bond.is_aromatic) "A" else if (bond.order == .single) "1" else "2", .query = "", .convention = "" },
        .triple => .{ .order = "3", .query = "", .convention = "" },
        .aromatic => .{ .order = "A", .query = "", .convention = "" },
        .dative => .{ .order = "", .query = "", .convention = "cxn:coord" },
        .zero, .quadruple => unsupported(options, "Only 1,2,3,Aromatic, and query bonds SA, DA, and SD are supported for MarvinWriter"),
    };
}

/// RDKit's `MolToMarvinMol` for one template. Identifiers continue from the
/// counters.
fn marvinMol(
    a: Allocator,
    rxn: *const rio.ChemicalReaction,
    role: rio.Role,
    t: *const Template,
    counters: *[3]u32,
    options: WriteOptions,
) WriteError!MMol {
    const n_atoms = t.mol.numAtoms();
    const n_bonds = t.mol.numBonds();
    var out: MMol = .{};
    counters[0] += 1;
    out.id = counters[0];
    out.atoms = try a.alloc(MAtom, n_atoms);
    out.bonds = try a.alloc(MBond, n_bonds);

    // Stereo groups: numbered per kind within the template.
    const group_labels = try a.alloc([]const u8, n_atoms);
    @memset(group_labels, "");
    var n_or: usize = 0;
    var n_and: usize = 0;
    for (t.mol.stereo_groups.items) |g| {
        const label = switch (g.kind) {
            .absolute => "abs",
            .@"or" => blk: {
                n_or += 1;
                break :blk try std.fmt.allocPrint(a, "or{d}", .{n_or});
            },
            .@"and" => blk: {
                n_and += 1;
                break :blk try std.fmt.allocPrint(a, "and{d}", .{n_and});
            },
        };
        for (g.atoms) |at| group_labels[at] = label;
    }

    for (out.atoms, 0..) |*m, i| {
        const atom = t.mol.atoms.items[i];
        const info = t.atoms[i];
        counters[1] += 1;
        m.* = .{ .id = counters[1] };
        m.element = try elementType(info, atom, options);
        if (info.rlabel != 0) m.rgroup = @intCast(info.rlabel);
        m.charge = atom.formal_charge;
        m.radical = radicalName(atom.radical_electrons);
        if (m.isElement()) {
            m.isotope = atom.isotope;
            const query = isQueryAtom(rxn, role, info);
            if (m.radical.len == 0 and !query and atom.atomic_num != 1 and !inOrganicSubset(atom.atomic_num)) {
                const idx: mol_mod.AtomIdx = @intCast(i);
                const explicit_valence: i32 = valence.calcExplicit(&t.mol, idx, false) catch 0;
                const implicit: i32 = if (atom.no_implicit) 0 else (valence.calcImplicit(&t.mol, idx, @intCast(explicit_valence), false) catch 0);
                const total_hs: i32 = @as(i32, atom.explicit_hs) + implicit;
                const degree: i32 = @intCast(t.mol.degree(idx));
                if (degree + total_hs != 0) {
                    if (atom.no_implicit and atom.explicit_hs > 0) {
                        m.hydrogens = atom.explicit_hs;
                    } else {
                        const total_valence = explicit_valence + implicit;
                        if (total_valence != 15) m.valence = @mod(total_valence, 15);
                    }
                }
            }
        }
        m.map = atom.atom_map;
        m.group = group_labels[i];
        if (t.mol.coords) |coords| {
            if (t.mol.coords_3d) {
                m.x3 = coords[i][0];
                m.y3 = coords[i][1];
                m.z3 = coords[i][2];
            } else {
                m.x2 = coords[i][0];
                m.y2 = coords[i][1];
            }
        }
    }

    // Stereo marks exist only where there are coordinates.
    var wedges: []coord_stereo.Wedge = &.{};
    var reversed: []bool = &.{};
    if (t.mol.coords != null and !t.mol.coords_3d) {
        const drawn = try rxn_mdl.drawing(a, t, false);
        wedges = drawn.wedges;
        reversed = drawn.reversed;
    }
    // Templates read from text list their ring-closure bonds last, from the
    // atom that closes the ring to the one that opened it, as RDKit's
    // parsers store them; zchem keeps them where the ring closes.
    const order = try a.alloc(u32, n_bonds);
    const closure = try a.alloc(bool, n_bonds);
    @memset(closure, false);
    if (rxn.origin != .mdl) {
        const has_chain = try a.alloc(bool, n_atoms);
        @memset(has_chain, false);
        for (t.mol.bonds.items, closure) |b, *c| {
            const hi = @max(b.begin, b.end);
            c.* = has_chain[hi];
            has_chain[hi] = true;
        }
    }
    var next: usize = 0;
    for (closure, 0..) |c, i| {
        if (!c) {
            order[next] = @intCast(i);
            next += 1;
        }
    }
    // RDKit closes the rings in the order of their digits, which a
    // SMILES writer hands out at the opening atom, the lowest free one
    // (rings closed at an atom free theirs first).
    const digit = try a.alloc(u32, n_bonds);
    @memset(digit, 0);
    var used: [100]bool = @splat(false);
    for (0..n_atoms) |atom| {
        for (t.mol.bonds.items, closure, 0..) |b, c, i| {
            if (c and @max(b.begin, b.end) == atom) used[digit[i]] = false;
        }
        var opened: std.ArrayList(u32) = .empty;
        for (t.mol.bonds.items, closure, 0..) |b, c, i| {
            if (c and @min(b.begin, b.end) == atom) try opened.append(a, @intCast(i));
        }
        const closer = struct {
            fn hi(mol: *const Mol, bi: u32) u32 {
                const b = mol.bonds.items[bi];
                return @max(b.begin, b.end);
            }
        };
        std.mem.sort(u32, opened.items, &t.mol, struct {
            fn lessThan(mol: *const Mol, x: u32, y: u32) bool {
                return closer.hi(mol, x) < closer.hi(mol, y);
            }
        }.lessThan);
        for (opened.items) |bi| {
            var d: u32 = 1;
            while (d < used.len - 1 and used[d]) d += 1;
            used[d] = true;
            digit[bi] = d;
        }
    }
    const first_closure = next;
    for (closure, 0..) |c, i| {
        if (c) {
            order[next] = @intCast(i);
            next += 1;
        }
    }
    std.mem.sort(u32, order[first_closure..], digit, struct {
        fn lessThan(d: []const u32, x: u32, y: u32) bool {
            return d[x] < d[y];
        }
    }.lessThan);
    for (out.bonds, order) |*m, i| {
        const bond = t.mol.bonds.items[i];
        counters[2] += 1;
        const words = try bondWords(t, i, options);
        m.* = .{ .id = counters[2], .order = words.order, .query_type = words.query, .convention = words.convention };
        const swap = if (closure[i]) bond.begin < bond.end else wedges.len > 0 and reversed[i];
        const begin = if (swap) bond.end else bond.begin;
        const end = if (swap) bond.begin else bond.end;
        m.first = out.atoms[begin].id;
        m.second = out.atoms[end].id;
        if (wedges.len > 0) {
            m.stereo = switch (wedges[i]) {
                .none => .none,
                .up => .wedge,
                .down => .hash,
                .either => if (bond.order == .double) .either_double else .either_single,
            };
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Layout: plus signs and the arrow

const Rect = struct {
    ulx: f64 = 0,
    uly: f64 = 0,
    lrx: f64 = 0,
    lry: f64 = 0,

    fn ofAtoms(atoms: []const MAtom) Rect {
        if (atoms.len == 0) return .{};
        var r: Rect = .{ .ulx = dbl_max, .uly = -dbl_max, .lrx = -dbl_max, .lry = dbl_max };
        for (atoms) |at| {
            r.ulx = @min(r.ulx, at.x2);
            r.lrx = @max(r.lrx, at.x2);
            r.uly = @max(r.uly, at.y2);
            r.lry = @min(r.lry, at.y2);
        }
        return r;
    }

    fn ofRects(rects: []const Rect) Rect {
        if (rects.len == 0) return .{};
        var r: Rect = .{ .ulx = dbl_max, .uly = -dbl_max, .lrx = -dbl_max, .lry = dbl_max };
        for (rects) |o| r.extend(o);
        return r;
    }

    fn extend(self: *Rect, o: Rect) void {
        if (o.ulx < self.ulx) self.ulx = o.ulx;
        if (o.lrx > self.lrx) self.lrx = o.lrx;
        if (o.uly > self.uly) self.uly = o.uly;
        if (o.lry < self.lry) self.lry = o.lry;
    }

    fn centerX(self: Rect) f64 {
        return (self.lrx + self.ulx) / 2.0;
    }

    fn centerY(self: Rect) f64 {
        return (self.lry + self.uly) / 2.0;
    }

    fn overlapsVertically(self: Rect, o: Rect) bool {
        return !(o.uly < self.lry or o.lry > self.uly);
    }

    fn overlapsHorizontally(self: Rect, o: Rect) bool {
        return !(o.ulx > self.lrx or o.lrx < self.ulx);
    }
};

fn byX(_: void, x: Rect, y: Rect) bool {
    return x.centerX() < y.centerX();
}

fn byYReverse(_: void, x: Rect, y: Rect) bool {
    return x.centerY() > y.centerY();
}

const Plus = struct { id: u32, x1: f64, y1: f64, x2: f64, y2: f64 };

/// `GetArrowPerdendicularPosition`, with its habits: rows are not extended
/// when a template overlaps one, and rows are searched top down for a gap
/// that the sort order never leaves.
fn arrowPerpendicular(a: Allocator, mols: []const MMol, vertical: bool) Allocator.Error!f64 {
    var rects: std.ArrayList(Rect) = .empty;
    for (mols) |m| {
        const rect = Rect.ofAtoms(m.atoms);
        var found = false;
        for (rects.items) |r| {
            if ((vertical and rect.overlapsVertically(r)) or (!vertical and rect.overlapsHorizontally(r))) {
                found = true;
                break;
            }
        }
        if (!found) try rects.append(a, rect);
    }
    if (rects.items.len == 0) return 0;
    if (vertical) {
        std.mem.sort(Rect, rects.items, {}, byYReverse);
    } else {
        std.mem.sort(Rect, rects.items, {}, byX);
    }
    var k: usize = 0;
    while (k + 1 < rects.items.len) : (k += 1) {
        const r1 = rects.items[k];
        const r2 = rects.items[k + 1];
        if (vertical) {
            if (r2.uly - r1.lry >= arrow_space) return (r2.uly + r1.lry) / 2.0;
        } else {
            if (r2.ulx - r1.lrx >= arrow_space) return (r2.ulx + r1.lrx) / 2.0;
        }
    }
    if (vertical) return rects.items[0].lry - arrow_space;
    return rects.items[0].ulx - arrow_space;
}

/// `AddMarvinPluses` for the templates of one role.
fn addPluses(a: Allocator, mols: []const MMol, pluses: *std.ArrayList(Plus), count: *u32) Allocator.Error!void {
    var rows: std.ArrayList(std.ArrayList(Rect)) = .empty;
    for (mols) |m| {
        if (!m.hasCoords()) return;
        const rect = Rect.ofAtoms(m.atoms);
        var found = false;
        for (rows.items) |*row| {
            for (row.items) |r| {
                if (rect.overlapsVertically(r)) {
                    found = true;
                    try row.append(a, rect);
                    break;
                }
            }
        }
        if (!found) {
            var row: std.ArrayList(Rect) = .empty;
            try row.append(a, rect);
            try rows.append(a, row);
        }
    }
    // The rows are sorted by their bounding boxes, top first. (RDKit sorts
    // copies of the rows themselves, so the templates of a row stay in the
    // order they were met.)
    const Order = struct {
        fn lessThan(_: void, x: std.ArrayList(Rect), y: std.ArrayList(Rect)) bool {
            return Rect.ofRects(x.items).centerY() > Rect.ofRects(y.items).centerY();
        }
    };
    std.mem.sort(std.ArrayList(Rect), rows.items, {}, Order.lessThan);

    for (rows.items, 0..) |row, ri| {
        var k: usize = 0;
        while (k + 1 < row.items.len) : (k += 1) {
            const r1 = row.items[k];
            const r2 = row.items[k + 1];
            const x = (r2.ulx + r1.lrx) / 2.0;
            const y = if (r2.lrx - r1.ulx >= plus_space)
                (r2.centerY() + r1.centerY()) / 2.0
            else
                @min(r1.lry, r2.lry) - plus_space / 2.0;
            count.* += 1;
            try pluses.append(a, .{ .id = count.*, .x1 = x, .y1 = y, .x2 = x + plus_space, .y2 = y + plus_space });
        }
        if (ri > 0) {
            const prev = Rect.ofRects(rows.items[ri - 1].items);
            const curr = Rect.ofRects(row.items);
            var x: f64 = undefined;
            var y: f64 = undefined;
            if (prev.lry - curr.uly > plus_space) {
                x = (prev.centerX() + curr.centerX()) / 2;
                y = (prev.lry + curr.uly) / 2;
            } else {
                x = row.items[0].ulx;
                y = row.items[0].centerY();
            }
            count.* += 1;
            try pluses.append(a, .{ .id = count.*, .x1 = x, .y1 = y, .x2 = x + plus_space, .y2 = y + plus_space });
        }
    }
}

const Arrow = struct {
    type: []const u8 = "",
    x1: f64 = 0,
    y1: f64 = 0,
    x2: f64 = 0,
    y2: f64 = 0,
};

/// `SetArrow`.
fn setArrow(a: Allocator, reactants: []const MMol, agents: []const MMol, products: []const MMol) Allocator.Error!Arrow {
    var arrow: Arrow = .{};
    if (reactants.len == 0 or products.len == 0) return arrow;
    for (reactants) |m| if (!m.hasCoords()) return arrow;
    for (products) |m| if (!m.hasCoords()) return arrow;
    arrow.type = "DEFAULT";

    var reactant_rect = Rect.ofAtoms(reactants[0].atoms);
    for (reactants[1..]) |m| reactant_rect.extend(Rect.ofAtoms(m.atoms));
    var product_rect = Rect.ofAtoms(products[0].atoms);
    for (products[1..]) |m| product_rect.extend(Rect.ofAtoms(m.atoms));

    if (product_rect.ulx - reactant_rect.lrx > arrow_min_length + 2.0 * arrow_space) {
        arrow.x1 = reactant_rect.lrx + arrow_space;
        arrow.x2 = product_rect.ulx - arrow_space;
        arrow.y1 = if (agents.len > 0)
            try arrowPerpendicular(a, agents, true)
        else
            (reactant_rect.centerY() + product_rect.centerY()) / 2.0;
        arrow.y2 = arrow.y1;
    } else if (reactant_rect.lry - product_rect.uly > arrow_min_length + 2.0 * arrow_space) {
        arrow.x1 = if (agents.len > 0)
            try arrowPerpendicular(a, agents, false)
        else
            (reactant_rect.centerX() + product_rect.centerX()) / 2.0;
        arrow.x2 = arrow.x1;
        arrow.y1 = reactant_rect.lry - arrow_space;
        arrow.y2 = product_rect.uly + arrow_space;
    } else if (std.math.hypot(reactant_rect.centerX() - product_rect.centerX(), reactant_rect.centerY() - product_rect.centerY()) >
        arrow_min_length + 2.0 * arrow_space)
    {
        arrow.x1 = reactant_rect.centerX();
        arrow.x2 = product_rect.centerX();
        arrow.y1 = reactant_rect.centerY();
        arrow.y2 = product_rect.centerY();
    } else {
        arrow.x1 = reactant_rect.lrx + arrow_space;
        arrow.x2 = reactant_rect.lrx + arrow_min_length + arrow_space;
        arrow.y1 = (reactant_rect.centerY() + product_rect.centerY()) / 2.0;
        arrow.y2 = arrow.y1;
    }
    return arrow;
}

// ---------------------------------------------------------------------------
// Output

fn appendMolecule(a: Allocator, out: *std.ArrayList(u8), m: MMol) Allocator.Error!void {
    try out.print(a, "<molecule molID=\"m{d}\"", .{m.id});
    if (m.atoms.len == 0) return out.appendSlice(a, "/>");
    try out.appendSlice(a, "><atomArray>");
    for (m.atoms) |at| {
        try out.print(a, "<atom id=\"a{d}\" elementType=\"{s}\"", .{ at.id, at.element });
        if (at.x2 != dbl_max and at.y2 != dbl_max) {
            try out.appendSlice(a, " x2=\"");
            try appendNumber(a, out, at.x2);
            try out.appendSlice(a, "\" y2=\"");
            try appendNumber(a, out, at.y2);
            try out.append(a, '"');
        }
        if (at.x3 != dbl_max and at.y3 != dbl_max and at.z3 != dbl_max) {
            try out.appendSlice(a, " x3=\"");
            try appendNumber(a, out, at.x3);
            try out.appendSlice(a, "\" y3=\"");
            try appendNumber(a, out, at.y3);
            try out.appendSlice(a, "\" z3=\"");
            try appendNumber(a, out, at.z3);
            try out.append(a, '"');
        }
        if (at.charge != 0) try out.print(a, " formalCharge=\"{d}\"", .{at.charge});
        if (at.radical.len > 0) try out.print(a, " radical=\"{s}\"", .{at.radical});
        if (at.isElement() and at.isotope != 0) try out.print(a, " isotope=\"{d}\"", .{at.isotope});
        if (at.valence >= 0) try out.print(a, " mrvValence=\"{d}\"", .{at.valence});
        if (at.hydrogens > 0) try out.print(a, " hydrogenCount=\"{d}\"", .{at.hydrogens});
        if (at.group.len > 0) try out.print(a, " mrvStereoGroup=\"{s}\"", .{at.group});
        if (at.map != 0) try out.print(a, " mrvMap=\"{d}\"", .{at.map});
        if (at.rgroup >= 0) try out.print(a, " rgroupRef=\"{d}\"", .{at.rgroup});
        try out.appendSlice(a, "/>");
    }
    try out.appendSlice(a, "</atomArray>");
    if (m.bonds.len > 0) {
        try out.appendSlice(a, "<bondArray>");
        for (m.bonds) |b| {
            try out.print(a, "<bond id=\"b{d}\" atomRefs2=\"a{d} a{d}\"", .{ b.id, b.first, b.second });
            if (b.order.len > 0) try out.print(a, " order=\"{s}\"", .{b.order});
            if (b.query_type.len > 0) try out.print(a, " queryType=\"{s}\"", .{b.query_type});
            if (b.convention.len > 0) try out.print(a, " convention=\"{s}\"", .{b.convention});
            switch (b.stereo) {
                .none => try out.appendSlice(a, "/>"),
                .wedge => try out.appendSlice(a, "><bondStereo>W</bondStereo></bond>"),
                .hash => try out.appendSlice(a, "><bondStereo>H</bondStereo></bond>"),
                .either_double => try out.appendSlice(a, "><bondStereo convention=\"MDL\" conventionValue=\"3\"/></bond>"),
                .either_single => try out.appendSlice(a, "><bondStereo convention=\"MDL\" conventionValue=\"4\"/></bond>"),
            }
        }
        try out.appendSlice(a, "</bondArray>");
    }
    try out.appendSlice(a, "</molecule>");
}

fn appendPlus(a: Allocator, out: *std.ArrayList(u8), p: Plus) Allocator.Error!void {
    try out.print(a, "<MReactionSign id=\"o{d}\" toptions=\"NOROT\" fontScale=\"14.0\" halign=\"CENTER\" valign=\"CENTER\" autoSize=\"true\">", .{p.id});
    try out.appendSlice(a, "<Field name=\"text\">{D font=SansSerif,size=18,bold}+</Field>");
    const points = [4][2]f64{ .{ p.x1, p.y1 }, .{ p.x2, p.y1 }, .{ p.x2, p.y2 }, .{ p.x1, p.y2 } };
    for (points) |pt| {
        try out.appendSlice(a, "<MPoint x=\"");
        try appendNumber(a, out, pt[0]);
        try out.appendSlice(a, "\" y=\"");
        try appendNumber(a, out, pt[1]);
        try out.appendSlice(a, "\"/>");
    }
    try out.appendSlice(a, "</MReactionSign>");
}

/// Appends the reaction as one `MDocument` element (RDKit's
/// `ChemicalReactionToMrvBlock` without the XML declaration and the `cml`
/// element, which `header` and `footer` give).
pub fn appendDocument(gpa: Allocator, out: *std.ArrayList(u8), rxn: *const rio.ChemicalReaction, options: WriteOptions) WriteError!void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var counters = [3]u32{ 0, 0, 0 };
    const roles = [_]rio.Role{ .reactant, .agent, .product };
    var lists: [3][]MMol = undefined;
    for (roles, 0..) |role, k| {
        const templates = rxn.templatesConst(role);
        lists[k] = try a.alloc(MMol, templates.len);
        for (templates, lists[k]) |*t, *m| m.* = try marvinMol(a, rxn, role, t, &counters, options);
    }

    var pluses: std.ArrayList(Plus) = .empty;
    var plus_count: u32 = 0;
    try addPluses(a, lists[0], &pluses, &plus_count);
    try addPluses(a, lists[2], &pluses, &plus_count);
    const arrow = try setArrow(a, lists[0], lists[1], lists[2]);

    try out.appendSlice(gpa, "<MDocument><MChemicalStruct><reaction>");
    const names = [_][]const u8{ "reactantList", "agentList", "productList" };
    var text: std.ArrayList(u8) = .empty;
    for (names, lists) |name, mols| {
        if (mols.len == 0) continue;
        text.clearRetainingCapacity();
        try text.print(a, "<{s}>", .{name});
        for (mols) |m| try appendMolecule(a, &text, m);
        try text.print(a, "</{s}>", .{name});
        try out.appendSlice(gpa, text.items);
    }
    text.clearRetainingCapacity();
    try text.print(a, "<arrow type=\"{s}\" x1=\"", .{arrow.type});
    try appendNumber(a, &text, arrow.x1);
    try text.appendSlice(a, "\" y1=\"");
    try appendNumber(a, &text, arrow.y1);
    try text.appendSlice(a, "\" x2=\"");
    try appendNumber(a, &text, arrow.x2);
    try text.appendSlice(a, "\" y2=\"");
    try appendNumber(a, &text, arrow.y2);
    try text.appendSlice(a, "\"/></reaction></MChemicalStruct>");
    for (pluses.items) |p| try appendPlus(a, &text, p);
    try text.appendSlice(a, "</MDocument>");
    try out.appendSlice(gpa, text.items);
}

/// The reaction as a Marvin document (RDKit's `ChemicalReactionToMrvBlock`,
/// without pretty printing).
pub fn writeReaction(gpa: Allocator, rxn: *const rio.ChemicalReaction, options: WriteOptions) WriteError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, header);
    try appendDocument(gpa, &out, rxn, options);
    try out.appendSlice(gpa, footer);
    return out.toOwnedSlice(gpa);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const mrv = @import("mrv.zig");

test "numbers are written as C++ streams write them" {
    const cases = [_]struct { f64, []const u8 }{
        .{ 9.62761, "9.62761" },
        .{ -7.46242, "-7.46242" },
        .{ 10.4626, "10.4626" },
        .{ 0.0, "0.00000" },
        .{ 1.0e-7, "0.00000" },
        .{ 100.0, "100" },
        .{ 123456.7, "123457" },
        .{ 1234567.0, "1.23457e+06" },
        .{ 0.0001234, "0.0001234" },
        .{ 0.00001234, "1.234e-05" },
        .{ -2.5, "-2.5" },
        .{ 11.54585, "11.5458" },
        .{ 2.675, "2.675" },
        .{ 1234565.0, "1.23456e+06" },
        .{ 999999.5, "1e+06" },
        .{ 0.99999995, "1" },
        .{ dbl_max, "1.79769e+308" },
    };
    for (cases) |c| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try appendNumber(testing.allocator, &out, c[0]);
        try testing.expectEqualStrings(c[1], out.items);
    }
}

test "a reaction from SMARTS has no coordinates and a zero arrow" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1]=,:[C:2]>[Pd]>[C:1]", null);
    defer rxn.deinit();
    const text = try writeReaction(testing.allocator, &rxn, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "<reactantList><molecule molID=\"m1\"><atomArray><atom id=\"a1\" elementType=\"C\" mrvMap=\"1\"/>") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<bond id=\"b1\" atomRefs2=\"a1 a2\" order=\"1\" queryType=\"DA\"/>") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<agentList><molecule molID=\"m2\"><atomArray><atom id=\"a3\" elementType=\"Pd\"/>") != null);
    try testing.expect(std.mem.endsWith(u8, text, "<arrow type=\"\" x1=\"0.00000\" y1=\"0.00000\" x2=\"0.00000\" y2=\"0.00000\"/></reaction></MChemicalStruct></MDocument></cml>"));
}

test "bond queries other than SD, SA, DA and Any are refused" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1]-[C:2]>>[C:1]", null);
    defer rxn.deinit();
    var message: []const u8 = "";
    try testing.expectError(error.UnsupportedQuery, writeReaction(testing.allocator, &rxn, .{ .message = &message }));
    try testing.expect(message.len > 0);
}

test "a reaction with coordinates gets plus signs and an arrow" {
    const doc =
        "<cml><MDocument><MChemicalStruct><reaction><reactantList>" ++
        "<molecule molID=\"m1\"><atomArray><atom id=\"a1\" elementType=\"C\" x2=\"0\" y2=\"0\"/><atom id=\"a2\" elementType=\"O\" x2=\"1.5\" y2=\"0\"/></atomArray>" ++
        "<bondArray><bond id=\"b1\" atomRefs2=\"a1 a2\" order=\"2\"/></bondArray></molecule>" ++
        "<molecule molID=\"m2\"><atomArray><atom id=\"a3\" elementType=\"N\" x2=\"5\" y2=\"0\"/></atomArray></molecule></reactantList>" ++
        "<productList><molecule molID=\"m3\"><atomArray><atom id=\"a4\" elementType=\"N\" x2=\"12\" y2=\"0\"/></atomArray></molecule></productList>" ++
        "<arrow type=\"DEFAULT\" x1=\"7\" y1=\"0\" x2=\"10\" y2=\"0\"/></reaction></MChemicalStruct></MDocument></cml>";
    var rxn = try mrv.parseReaction(testing.allocator, doc, .{});
    defer rxn.deinit();
    const text = try writeReaction(testing.allocator, &rxn, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "<MReactionSign id=\"o1\"") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<MPoint x=\"3.25\" y=\"0.00000\"/>") != null);
    try testing.expect(std.mem.indexOf(u8, text, "<arrow type=\"DEFAULT\" x1=\"5.5\" y1=\"0.00000\" x2=\"11.5\" y2=\"0.00000\"/>") != null);
}

test "what is written reads back to the same reaction" {
    const doc =
        "<cml><MDocument><MChemicalStruct><reaction><reactantList>" ++
        "<molecule molID=\"m1\"><atomArray><atom id=\"a1\" elementType=\"C\" mrvMap=\"1\"/><atom id=\"a2\" elementType=\"*\"/><atom id=\"a3\" elementType=\"R\" rgroupRef=\"2\"/></atomArray>" ++
        "<bondArray><bond id=\"b1\" atomRefs2=\"a1 a2\" order=\"1\" queryType=\"SA\"/><bond id=\"b2\" atomRefs2=\"a1 a3\" order=\"1\" queryType=\"Any\"/></bondArray></molecule></reactantList>" ++
        "<agentList><molecule molID=\"m2\"><atomArray><atom id=\"a4\" elementType=\"Pd\" formalCharge=\"2\"/></atomArray></molecule></agentList>" ++
        "<productList><molecule molID=\"m3\"><atomArray><atom id=\"a5\" elementType=\"C\" mrvMap=\"1\" isotope=\"13\"/></atomArray></molecule></productList>" ++
        "<arrow type=\"DEFAULT\" x1=\"0\" y1=\"0\" x2=\"1\" y2=\"1\"/></reaction></MChemicalStruct></MDocument></cml>";
    var rxn = try mrv.parseReaction(testing.allocator, doc, .{});
    defer rxn.deinit();
    const first = try writeReaction(testing.allocator, &rxn, .{});
    defer testing.allocator.free(first);
    var again = try mrv.parseReaction(testing.allocator, first, .{});
    defer again.deinit();
    const second = try writeReaction(testing.allocator, &again, .{});
    defer testing.allocator.free(second);
    try testing.expectEqualStrings(first, second);
    try testing.expect(std.mem.indexOf(u8, first, "<atom id=\"a3\" elementType=\"R\" rgroupRef=\"2\"/>") != null);
    try testing.expect(std.mem.indexOf(u8, first, "queryType=\"Any\"") != null);
}

test "valences are written for non-organic atoms of plain templates only" {
    var rxn = try rio.parseSmiles(testing.allocator, "[SiH3]C>[Mn](=O)(=O)(=O)[O-].C->[Pd]>C", null);
    defer rxn.deinit();
    const text = try writeReaction(testing.allocator, &rxn, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "elementType=\"Si\" hydrogenCount=\"3\"") != null);
    try testing.expect(std.mem.indexOf(u8, text, "elementType=\"Mn\" mrvValence=\"7\"") != null);
    try testing.expect(std.mem.indexOf(u8, text, "elementType=\"Pd\" mrvValence=\"1\"") != null);
    try testing.expect(std.mem.indexOf(u8, text, "convention=\"cxn:coord\"") != null);

    // The same atoms in SMARTS are queries.
    var query = try rio.parseSmarts(testing.allocator, "[Si:1]>>[Si:1]", null);
    defer query.deinit();
    const q = try writeReaction(testing.allocator, &query, .{});
    defer testing.allocator.free(q);
    try testing.expect(std.mem.indexOf(u8, q, "mrvValence") == null);
}

test "ring closure bonds come last, from the closing atom" {
    var rxn = try rio.parseSmiles(testing.allocator, "C1CC1C>>C", null);
    defer rxn.deinit();
    const text = try writeReaction(testing.allocator, &rxn, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "<bond id=\"b1\" atomRefs2=\"a1 a2\" order=\"1\"/><bond id=\"b2\" atomRefs2=\"a2 a3\" order=\"1\"/><bond id=\"b3\" atomRefs2=\"a3 a4\" order=\"1\"/><bond id=\"b4\" atomRefs2=\"a3 a1\"") != null);
}
