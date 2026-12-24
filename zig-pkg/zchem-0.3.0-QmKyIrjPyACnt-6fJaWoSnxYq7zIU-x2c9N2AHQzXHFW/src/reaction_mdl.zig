//! MDL reaction files: RXN blocks (V2000 and V3000) and RD files holding
//! several reactions with data fields.
//!
//! A port of RDKit's `MDLParser.cpp` (`ReactionFromRxnBlock`) and
//! `ReactionWriter.cpp` (`ReactionToRxnBlock`, `ReactionToV3KRxnBlock`) for
//! the parts that describe reaction templates. The templates are read as
//! RDKit reads them, without sanitization: atoms keep the element, charge,
//! isotope, radicals and atom-map numbers of the file, generic atoms (`A`,
//! `Q`, `*`, `R#`) and atom lists become queries, query bond types 5 to 8
//! and ring/chain topology become bond queries, and wedges are turned into
//! chiral tags and atropisomer marks. A V3000 SMARTSQ data S-group gives the atom its SMARTS
//! query; a V2000 `V` line is kept as the atom's value (RDKit does not read
//! it as a query either).
//!
//! The writers produce what RDKit writes: 2D coordinates for the
//! templates, wedges for chiral atoms and atropisomer bonds, `M  CHG`, `M  ISO`, `M  RAD`,
//! `M  RGP` and `M  ALS` lines, the SMARTS of complex query atoms as `V`
//! lines and SMARTSQ data S-groups. Agents follow the reactants unless
//! `separate_agents` asks for an agent section.
//!
//! RD files (`$RDFILE 1`) are read and written record by record; RDKit has
//! no reader for them. Molecule records (`$MFMT`) are skipped.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const depict = @import("depict.zig");
const coord_stereo = @import("coord_stereo.zig");
const atrop = @import("atrop.zig");
const rio = @import("reaction_io.zig");
const generic_groups = @import("generic_groups.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondOrder = mol_mod.BondOrder;
const Coord = mol_mod.Coord;
const Wedge = coord_stereo.Wedge;
const ChemicalReaction = rio.ChemicalReaction;
const Template = rio.Template;
const AtomInfo = rio.AtomInfo;
const BondInfo = rio.BondInfo;

pub const ParseError = error{
    /// Not a valid RXN block; see `Diagnostic`.
    InvalidRxn,
} || Allocator.Error;

pub const Diagnostic = struct {
    /// Line number within the input, from 1.
    line: usize = 0,
    message: []const u8 = "",
};

const Lines = struct {
    text: []const u8,
    pos: usize = 0,
    line_no: usize = 0,
    diag: ?*Diagnostic,

    fn next(self: *Lines) ?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const rest = self.text[self.pos..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n');
        const line = if (nl) |n| rest[0..n] else rest;
        self.pos += if (nl) |n| n + 1 else rest.len;
        self.line_no += 1;
        return std.mem.trimEnd(u8, line, "\r");
    }

    fn expect(self: *Lines, what: []const u8) ParseError![]const u8 {
        return self.next() orelse self.fail(what);
    }

    fn fail(self: *Lines, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .line = self.line_no, .message = message };
        return error.InvalidRxn;
    }

    /// A V3000 line without `M  V30 `, continuation lines joined.
    fn v30(self: *Lines, a: Allocator, what: []const u8) ParseError![]const u8 {
        var line = try self.expect(what);
        if (!std.mem.startsWith(u8, line, "M  V30 ")) return self.fail(what);
        line = line[7..];
        if (line.len == 0 or line[line.len - 1] != '-') return std.mem.trim(u8, line, " ");
        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(a, line[0 .. line.len - 1]);
        while (true) {
            var more = try self.expect(what);
            if (!std.mem.startsWith(u8, more, "M  V30 ")) return self.fail(what);
            more = more[7..];
            if (more.len > 0 and more[more.len - 1] == '-') {
                try buf.appendSlice(a, more[0 .. more.len - 1]);
            } else {
                try buf.appendSlice(a, more);
                break;
            }
        }
        return std.mem.trim(u8, buf.items, " ");
    }
};

fn field(line: []const u8, start: usize, len: usize) []const u8 {
    if (start >= line.len) return "";
    return std.mem.trim(u8, line[start..@min(line.len, start + len)], " ");
}

fn intField(lines: *Lines, line: []const u8, start: usize, len: usize) ParseError!i32 {
    const s = field(line, start, len);
    if (s.len == 0) return 0;
    return std.fmt.parseInt(i32, s, 10) catch lines.fail("expected a number");
}

fn floatField(lines: *Lines, line: []const u8, start: usize, len: usize) ParseError!f64 {
    const s = field(line, start, len);
    if (s.len == 0) return 0;
    const v = std.fmt.parseFloat(f64, s) catch return lines.fail("expected a number");
    if (!std.math.isFinite(v)) return lines.fail("coordinate is not finite");
    return v;
}

/// A template while it is read.
const Draft = struct {
    mol: Mol,
    atoms: std.ArrayList(AtomInfo) = .empty,
    bonds: std.ArrayList(BondInfo) = .empty,
    coords: std.ArrayList(Coord) = .empty,
    wedges: std.ArrayList(Wedge) = .empty,
    name: []const u8 = "",
    /// Read as a query molecule (`parseQueryMolBlock`): generic-group atom
    /// symbols and V2000 data and superatom S-groups are read too.
    query: bool = false,
};

/// An atom symbol `setSymbol` does not know: in a query block, a generic
/// group label becomes a dummy atom that only matches dummy atoms (RDKit's
/// `QueryAtom(0)` with the label kept).
fn unknownSymbol(a: Allocator, draft: *const Draft, atom: *Atom, info: *AtomInfo, symbol: []const u8) Allocator.Error!bool {
    if (!draft.query or !generic_groups.isLabel(symbol)) return false;
    atom.atomic_num = 0;
    atom.no_implicit = true;
    info.* = .{ .query = "#0", .kind = .atomic_num, .label = try a.dupe(u8, symbol) };
    return true;
}

/// Element for a Molfile atom symbol, and the query of the generic ones.
pub fn setSymbol(a: Allocator, atom: *Atom, info: *AtomInfo, symbol: []const u8) Allocator.Error!bool {
    const generic = [_]struct { sym: []const u8, smarts: []const u8 }{
        .{ .sym = "A", .smarts = "!#1" },
        .{ .sym = "Q", .smarts = "!#6&!#1" },
        .{ .sym = "AH", .smarts = "*" },
        .{ .sym = "QH", .smarts = "!#6" },
        .{ .sym = "X", .smarts = "#9,#17,#35,#53,#85" },
        .{ .sym = "XH", .smarts = "#1,#9,#17,#35,#53,#85" },
        .{ .sym = "M", .smarts = "!#0&!#1&!#2&!#5&!#6&!#7&!#8&!#9&!#10&!#14&!#15&!#16&!#17&!#18&!#33&!#34&!#35&!#36&!#52&!#53&!#54&!#85&!#86" },
        .{ .sym = "MH", .smarts = "!#0&!#2&!#5&!#6&!#7&!#8&!#9&!#10&!#14&!#15&!#16&!#17&!#18&!#33&!#34&!#35&!#36&!#52&!#53&!#54&!#85&!#86" },
    };
    _ = a;
    for (generic) |g| {
        if (std.mem.eql(u8, symbol, g.sym)) {
            atom.atomic_num = 0;
            atom.no_implicit = true;
            info.* = .{ .query = g.smarts, .kind = .other, .complex = true, .mdl_complex = true, .smartsq = false, .pattern_query = true, .mdl_symbol = g.sym };
            return true;
        }
    }
    if (std.mem.eql(u8, symbol, "*") or std.mem.eql(u8, symbol, "R")) {
        atom.atomic_num = 0;
        atom.no_implicit = true;
        info.* = .{ .query = "*", .kind = .null_query, .pattern_query = true, .mdl_complex = true };
        return true;
    }
    if (std.mem.eql(u8, symbol, "R#") or (symbol.len >= 2 and symbol[0] == 'R' and std.ascii.isDigit(symbol[1]))) {
        atom.atomic_num = 0;
        if (symbol.len >= 2 and std.ascii.isDigit(symbol[1])) {
            const label = std.fmt.parseInt(u16, symbol[1..], 10) catch 0;
            atom.isotope = label;
            info.rlabel = label;
            info.* = .{ .query = "*", .kind = .null_query, .pattern_query = true, .mdl_complex = true, .rlabel = label };
        }
        return true;
    }
    if (std.mem.eql(u8, symbol, "L")) {
        atom.atomic_num = 0;
        return true;
    }
    if (std.mem.eql(u8, symbol, "D") or std.mem.eql(u8, symbol, "T")) {
        atom.atomic_num = 1;
        atom.isotope = if (symbol[0] == 'D') 2 else 3;
        return true;
    }
    if (element.fromSymbol(symbol)) |z| {
        atom.atomic_num = z;
        return true;
    }
    return false;
}

/// RDKit's R-group atom: a null query labelled with its number, which is
/// also its isotope.
pub fn setRGroup(info: *AtomInfo, atom: *Atom, label: u32) void {
    atom.atomic_num = 0;
    atom.isotope = @intCast(@min(label, std.math.maxInt(u16)));
    info.query = "*";
    info.kind = .null_query;
    info.pattern_query = true;
    info.mdl_complex = true;
    info.rlabel = label;
}

pub fn setList(a: Allocator, info: *AtomInfo, atom: *Atom, elements: []const u8, negated: bool) Allocator.Error!void {
    var text: std.ArrayList(u8) = .empty;
    for (elements, 0..) |z, i| {
        if (i > 0) try text.appendSlice(a, if (negated) "&" else ",");
        if (negated) try text.append(a, '!');
        try text.print(a, "#{d}", .{z});
    }
    atom.atomic_num = if (elements.len == 1 and !negated) elements[0] else if (elements.len > 0 and !negated and false) elements[0] else 0;
    if (elements.len == 1) atom.atomic_num = elements[0];
    info.query = text.items;
    info.kind = if (elements.len == 1 and !negated) .atomic_num else .other;
    info.is_list = true;
    info.list = try a.dupe(u8, elements);
    info.list_negated = negated;
    info.complex = true;
    info.mdl_complex = true;
    info.pattern_query = true;
}

pub fn bondFromType(info: *BondInfo, bond: *mol_mod.Bond, t: i32) bool {
    switch (t) {
        0 => bond.order = .zero,
        1 => bond.order = .single,
        2 => bond.order = .double,
        3 => bond.order = .triple,
        4 => {
            bond.order = .aromatic;
            bond.is_aromatic = true;
        },
        5 => {
            bond.order = .zero;
            info.* = .{ .query = "-,=", .kind = .single_or_double, .mdl_type = 5, .complex_type = true };
        },
        6 => {
            bond.order = .zero;
            info.* = .{ .query = "-,:", .kind = .single_or_aromatic, .mdl_type = 6, .complex_type = true };
        },
        7 => {
            bond.order = .zero;
            info.* = .{ .query = "=,:", .kind = .double_or_aromatic, .mdl_type = 7, .complex_type = true };
        },
        8 => {
            bond.order = .zero;
            info.* = .{ .query = "~", .kind = .any, .mdl_type = 8 };
        },
        9 => bond.order = .dative,
        10 => bond.order = .zero,
        else => return false,
    }
    return true;
}

pub fn setTopology(a: Allocator, info: *BondInfo, bond: *const mol_mod.Bond, topo: i32) Allocator.Error!void {
    if (topo != 1 and topo != 2) return;
    info.topology = @intCast(topo);
    const ring: []const u8 = if (topo == 1) "@" else "!@";
    const base: []const u8 = info.query orelse switch (bond.order) {
        .single => "-",
        .double => "=",
        .triple => "#",
        .aromatic => ":",
        else => "~",
    };
    info.query = try std.fmt.allocPrint(a, "{s};{s}", .{ base, ring });
    if (info.kind == .plain) info.kind = .other;
}

fn parseV2000Ctab(a: Allocator, lines: *Lines, draft: *Draft, counts: []const u8) ParseError!void {
    const n_atoms: usize = @intCast(@max(0, try intField(lines, counts, 0, 3)));
    const n_bonds: usize = @intCast(@max(0, try intField(lines, counts, 3, 3)));
    for (0..n_atoms) |_| {
        const line = try lines.expect("atom line");
        if (line.len < 34) return lines.fail("atom line too short");
        const x = try floatField(lines, line, 0, 10);
        const y = try floatField(lines, line, 10, 10);
        const z = try floatField(lines, line, 20, 10);
        const symbol = field(line, 31, 3);
        var atom: Atom = .{};
        var info: AtomInfo = .{};
        if (!try setSymbol(a, &atom, &info, symbol) and !try unknownSymbol(a, draft, &atom, &info, symbol)) return lines.fail("unknown atom symbol");
        const mass_diff = try intField(lines, line, 34, 2);
        if (mass_diff != 0 and atom.atomic_num > 0) {
            const base: i32 = @intFromFloat(@round(element.atomicWeight(atom.atomic_num)));
            atom.isotope = @intCast(@max(0, base + mass_diff));
        }
        const chg = try intField(lines, line, 36, 3);
        switch (chg) {
            1 => atom.formal_charge = 3,
            2 => atom.formal_charge = 2,
            3 => atom.formal_charge = 1,
            4 => atom.radical_electrons = 1,
            5 => atom.formal_charge = -1,
            6 => atom.formal_charge = -2,
            7 => atom.formal_charge = -3,
            else => {},
        }
        const hcount = try intField(lines, line, 42, 3);
        if (hcount > 1) try setHCount(a, &info, &atom, hcount - 1) else if (hcount == 1) atom.no_implicit = true;
        info.mdl_h0 = hcount == 1;
        const map = try intField(lines, line, 60, 3);
        atom.atom_map = @intCast(@max(0, map));
        info.inversion = @intCast(@max(0, @min(255, try intField(lines, line, 63, 3))));
        info.exact_change = (try intField(lines, line, 66, 3)) == 1;
        _ = try draft.mol.addAtom(atom);
        try draft.atoms.append(a, info);
        try draft.coords.append(a, .{ x, y, z });
    }
    for (0..n_bonds) |_| {
        const line = try lines.expect("bond line");
        const a1 = try intField(lines, line, 0, 3);
        const a2 = try intField(lines, line, 3, 3);
        if (a1 < 1 or a2 < 1 or a1 > n_atoms or a2 > n_atoms or a1 == a2) return lines.fail("bad bond atoms");
        if (draft.mol.bondBetween(@intCast(a1 - 1), @intCast(a2 - 1)) != null) return lines.fail("two bonds between the same atoms");
        const t = try intField(lines, line, 6, 3);
        const st = try intField(lines, line, 9, 3);
        const topo = try intField(lines, line, 15, 3);
        const center = try intField(lines, line, 18, 3);
        const bi = try draft.mol.addBond(@intCast(a1 - 1), @intCast(a2 - 1), .single);
        const bond = &draft.mol.bonds.items[bi];
        var info: BondInfo = .{};
        if (!bondFromType(&info, bond, t)) return lines.fail("unknown bond type");
        try setTopology(a, &info, bond, topo);
        info.rxn_center = @intCast(@max(-128, @min(127, center)));
        if (st == 3 and bond.order == .double) info.crossed = true;
        try draft.bonds.append(a, info);
        try draft.wedges.append(a, switch (st) {
            1 => .up,
            6 => .down,
            4 => .either,
            3 => if (bond.order == .double) .either else .none,
            else => .none,
        });
    }
    // Properties.
    var sgroups: std.ArrayList(V2000Sgroup) = .empty;
    while (true) {
        const line = try lines.expect("M  END");
        if (std.mem.startsWith(u8, line, "M  END")) break;
        if (std.mem.startsWith(u8, line, "M  CHG") or std.mem.startsWith(u8, line, "M  ISO") or std.mem.startsWith(u8, line, "M  RAD") or std.mem.startsWith(u8, line, "M  RGP")) {
            const count: usize = @intCast(@max(0, try intField(lines, line, 6, 3)));
            for (0..count) |k| {
                // Four columns each, as in `molfile.zig`: a value of four
                // characters fills the blank before it.
                const idx = try intField(lines, line, 9 + 8 * k, 4);
                const val = try intField(lines, line, 13 + 8 * k, 4);
                if (idx < 1 or idx > n_atoms) return lines.fail("bad atom index");
                const atom = &draft.mol.atoms.items[@intCast(idx - 1)];
                if (std.mem.startsWith(u8, line, "M  CHG")) {
                    atom.formal_charge = std.math.cast(i8, val) orelse return lines.fail("charge out of range");
                } else if (std.mem.startsWith(u8, line, "M  ISO")) {
                    atom.isotope = @intCast(@max(0, val));
                } else if (std.mem.startsWith(u8, line, "M  RAD")) {
                    atom.radical_electrons = switch (val) {
                        2 => 1,
                        1, 3 => 2,
                        else => 0,
                    };
                } else {
                    setRGroup(&draft.atoms.items[@intCast(idx - 1)], atom, @intCast(@max(0, val)));
                }
            }
        } else if (std.mem.startsWith(u8, line, "M  RBC") or std.mem.startsWith(u8, line, "M  SUB") or std.mem.startsWith(u8, line, "M  UNS")) {
            const count: usize = @intCast(@max(0, try intField(lines, line, 6, 3)));
            for (0..count) |k| {
                const idx = try intField(lines, line, 9 + 8 * k, 4);
                const val = try intField(lines, line, 13 + 8 * k, 4);
                if (idx < 1 or idx > n_atoms) return lines.fail("bad atom index");
                const info = &draft.atoms.items[@intCast(idx - 1)];
                const v: i8 = @intCast(@max(-128, @min(127, val)));
                if (std.mem.startsWith(u8, line, "M  RBC")) {
                    info.mdl_rbc = v;
                } else if (std.mem.startsWith(u8, line, "M  SUB")) {
                    info.mdl_subst = v;
                } else {
                    info.mdl_unsat = v == 1;
                }
            }
        } else if (draft.query and (std.mem.startsWith(u8, line, "M  STY") or std.mem.startsWith(u8, line, "M  SAL") or
            std.mem.startsWith(u8, line, "M  SDT") or std.mem.startsWith(u8, line, "M  SED") or std.mem.startsWith(u8, line, "M  SMT")))
        {
            try v2000Sgroup(a, lines, &sgroups, line);
        } else if (std.mem.startsWith(u8, line, "M  ALS")) {
            const idx = try intField(lines, line, 7, 3);
            const count: usize = @intCast(@max(0, try intField(lines, line, 10, 3)));
            const negated = line.len > 14 and line[14] == 'T';
            if (idx < 1 or idx > n_atoms) return lines.fail("bad atom index");
            var elems: std.ArrayList(u8) = .empty;
            for (0..count) |k| {
                const sym = field(line, 16 + 4 * k, 4);
                try elems.append(a, element.fromSymbol(sym) orelse return lines.fail("unknown element in atom list"));
            }
            const i: usize = @intCast(idx - 1);
            try setList(a, &draft.atoms.items[i], &draft.mol.atoms.items[i], elems.items, negated);
        } else if (std.mem.startsWith(u8, line, "V  ")) {
            const idx = try intField(lines, line, 3, 3);
            if (idx >= 1 and idx <= n_atoms) {
                draft.atoms.items[@intCast(idx - 1)].value = try a.dupe(u8, if (line.len > 7) line[7..] else "");
            }
        } else if (std.mem.startsWith(u8, line, "M  MRV SMA")) {
            // Marvin's SMARTS query for an atom.
            const idx = try intField(lines, line, 10, 4);
            if (idx >= 1 and idx <= n_atoms) {
                const sma = std.mem.trim(u8, line[@min(line.len, 14)..], " ");
                const i: usize = @intCast(idx - 1);
                try setSmartsQuery(a, &draft.atoms.items[i], &draft.mol.atoms.items[i], sma);
            }
        } else if (std.mem.startsWith(u8, line, "A  ")) {
            _ = lines.next();
        } else if (std.mem.startsWith(u8, line, "$")) {
            return lines.fail("missing M  END");
        }
    }
    for (sgroups.items) |sg| {
        for (sg.atoms.items) |m| {
            if (m < 1 or m > draft.atoms.items.len) continue;
            const i = m - 1;
            if (sg.smartsq and sg.data.len > 0) {
                try setSmartsQuery(a, &draft.atoms.items[i], &draft.mol.atoms.items[i], sg.data);
            } else if (sg.sup and generic_groups.isLabel(sg.label)) {
                draft.atoms.items[i].label = sg.label;
            }
        }
    }
}

/// A V2000 S-group of a query block: SMARTSQ data or a superatom label.
const V2000Sgroup = struct {
    number: i32,
    sup: bool = false,
    dat: bool = false,
    smartsq: bool = false,
    atoms: std.ArrayList(u32) = .empty,
    label: []const u8 = "",
    data: []const u8 = "",
};

fn findSgroup(list: *std.ArrayList(V2000Sgroup), a: Allocator, number: i32) Allocator.Error!*V2000Sgroup {
    for (list.items) |*sg| {
        if (sg.number == number) return sg;
    }
    try list.append(a, .{ .number = number });
    return &list.items[list.items.len - 1];
}

fn v2000Sgroup(a: Allocator, lines: *Lines, sgroups: *std.ArrayList(V2000Sgroup), line: []const u8) ParseError!void {
    if (std.mem.startsWith(u8, line, "M  STY")) {
        const count: usize = @intCast(@max(0, try intField(lines, line, 6, 3)));
        for (0..count) |k| {
            const sg = try findSgroup(sgroups, a, try intField(lines, line, 10 + 8 * k, 3));
            const kind = field(line, 14 + 8 * k, 3);
            sg.sup = std.mem.eql(u8, kind, "SUP");
            sg.dat = std.mem.eql(u8, kind, "DAT");
        }
    } else if (std.mem.startsWith(u8, line, "M  SAL")) {
        const sg = try findSgroup(sgroups, a, try intField(lines, line, 7, 3));
        const count: usize = @intCast(@max(0, try intField(lines, line, 10, 3)));
        for (0..count) |k| {
            const idx = try intField(lines, line, 14 + 4 * k, 3);
            if (idx > 0) try sg.atoms.append(a, @intCast(idx));
        }
    } else if (std.mem.startsWith(u8, line, "M  SMT")) {
        const sg = try findSgroup(sgroups, a, try intField(lines, line, 7, 3));
        sg.label = try a.dupe(u8, std.mem.trim(u8, line[@min(line.len, 11)..], " "));
    } else if (std.mem.startsWith(u8, line, "M  SDT")) {
        // Field name in 30 columns, then format, units, query type and
        // operator.
        const sg = try findSgroup(sgroups, a, try intField(lines, line, 7, 3));
        const rest = line[@min(line.len, 11)..];
        const qtype = std.mem.trim(u8, if (rest.len > 52) rest[52..@min(rest.len, 54)] else "", " ");
        sg.smartsq = std.mem.eql(u8, qtype, "SQ") or std.mem.indexOf(u8, rest, "SMARTSQ") != null;
    } else if (std.mem.startsWith(u8, line, "M  SED")) {
        const sg = try findSgroup(sgroups, a, try intField(lines, line, 7, 3));
        sg.data = try a.dupe(u8, std.mem.trim(u8, line[@min(line.len, 11)..], " "));
    }
}

fn v3000Value(tokens: []const []const u8, key: []const u8) ?[]const u8 {
    for (tokens) |t| {
        if (t.len > key.len and std.ascii.startsWithIgnoreCase(t, key) and t[key.len] == '=') return t[key.len + 1 ..];
    }
    return null;
}

/// Splits a V3000 line at blanks outside parentheses and quotes.
fn v3000Tokens(a: Allocator, line: []const u8) Allocator.Error![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < line.len) {
        while (i < line.len and line[i] == ' ') i += 1;
        if (i >= line.len) break;
        const start = i;
        var depth: usize = 0;
        var quoted = false;
        while (i < line.len) : (i += 1) {
            const c = line[i];
            if (c == '"') quoted = !quoted;
            if (!quoted and c == '(') depth += 1;
            if (!quoted and c == ')') depth -|= 1;
            if (!quoted and depth == 0 and c == ' ') break;
        }
        try out.append(a, line[start..i]);
    }
    return out.items;
}

fn parseIntList(a: Allocator, text: []const u8) ![]u32 {
    // "(n a b c)"
    const inner = std.mem.trim(u8, text, "()");
    var it = std.mem.tokenizeScalar(u8, inner, ' ');
    var out: std.ArrayList(u32) = .empty;
    _ = it.next();
    while (it.next()) |t| try out.append(a, try std.fmt.parseInt(u32, t, 10));
    return out.items;
}

fn parseV3000Ctab(a: Allocator, lines: *Lines, draft: *Draft) ParseError!void {
    // Atom numbers need not be consecutive: bonds and S-groups refer to
    // atoms by number.
    var numbers: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    var line = try lines.v30(a, "BEGIN CTAB");
    if (!std.ascii.startsWithIgnoreCase(line, "BEGIN CTAB")) return lines.fail("BEGIN CTAB expected");
    line = try lines.v30(a, "COUNTS");
    if (!std.ascii.startsWithIgnoreCase(line, "COUNTS")) return lines.fail("COUNTS expected");
    while (true) {
        line = try lines.v30(a, "END CTAB");
        if (std.ascii.startsWithIgnoreCase(line, "END CTAB")) break;
        if (std.ascii.startsWithIgnoreCase(line, "BEGIN ATOM")) {
            while (true) {
                line = try lines.v30(a, "END ATOM");
                if (std.ascii.startsWithIgnoreCase(line, "END ATOM")) break;
                var tokens = try v3000Tokens(a, line);
                if (tokens.len > 1 and tokens[1].len >= 2 and tokens[1][0] == '"') {
                    // A quoted type: `"NOT [O]"`.
                    var split: std.ArrayList([]const u8) = .empty;
                    try split.append(a, tokens[0]);
                    var it = std.mem.tokenizeScalar(u8, std.mem.trim(u8, tokens[1], "\""), ' ');
                    while (it.next()) |t| try split.append(a, t);
                    try split.appendSlice(a, tokens[2..]);
                    tokens = split.items;
                }
                var negated_list = false;
                if (tokens.len > 2 and std.mem.eql(u8, tokens[1], "NOT")) {
                    negated_list = true;
                    var shifted: std.ArrayList([]const u8) = .empty;
                    try shifted.append(a, tokens[0]);
                    try shifted.appendSlice(a, tokens[2..]);
                    tokens = shifted.items;
                }
                if (tokens.len < 6) return lines.fail("atom line too short");
                const symbol = tokens[1];
                var atom: Atom = .{};
                var info: AtomInfo = .{};
                if (symbol.len > 0 and symbol[0] == '[') {
                    var elems: std.ArrayList(u8) = .empty;
                    var it = std.mem.tokenizeScalar(u8, std.mem.trim(u8, symbol, "[]"), ',');
                    while (it.next()) |s| try elems.append(a, element.fromSymbol(s) orelse return lines.fail("unknown element in atom list"));
                    try setList(a, &info, &atom, elems.items, negated_list);
                } else if (std.mem.eql(u8, symbol, "R")) {
                    // V3000 reads `R` as a plain dummy atom, V2000 as a
                    // null query.
                    atom.atomic_num = 0;
                } else if (!try setSymbol(a, &atom, &info, symbol) and !try unknownSymbol(a, draft, &atom, &info, symbol)) return lines.fail("unknown atom symbol");
                info.mdl_v3000 = true;
                const x = std.fmt.parseFloat(f64, tokens[2]) catch return lines.fail("bad coordinate");
                const y = std.fmt.parseFloat(f64, tokens[3]) catch return lines.fail("bad coordinate");
                const z = std.fmt.parseFloat(f64, tokens[4]) catch return lines.fail("bad coordinate");
                if (!std.math.isFinite(x) or !std.math.isFinite(y) or !std.math.isFinite(z)) return lines.fail("coordinate is not finite");
                const number = std.fmt.parseInt(u32, tokens[0], 10) catch return lines.fail("bad atom number");
                const slot = try numbers.getOrPut(a, number);
                if (slot.found_existing) return lines.fail("two atoms with the same number");
                slot.value_ptr.* = draft.mol.numAtoms();
                atom.atom_map = std.fmt.parseInt(u32, tokens[5], 10) catch return lines.fail("bad atom map");
                const props = tokens[6..];
                if (v3000Value(props, "CHG")) |v| atom.formal_charge = std.fmt.parseInt(i8, v, 10) catch 0;
                if (v3000Value(props, "MASS")) |v| atom.isotope = std.fmt.parseInt(u16, v, 10) catch 0;
                if (v3000Value(props, "RAD")) |v| atom.radical_electrons = switch (std.fmt.parseInt(u8, v, 10) catch 0) {
                    2 => 1,
                    1, 3 => 2,
                    else => 0,
                };
                if (v3000Value(props, "HCOUNT")) |v| {
                    const h = std.fmt.parseInt(i32, v, 10) catch 0;
                    try setHCount(a, &info, &atom, h);
                    info.mdl_h0 = h == -1;
                }
                if (v3000Value(props, "RBCNT")) |v| info.mdl_rbc = std.fmt.parseInt(i8, v, 10) catch 0;
                if (v3000Value(props, "SUBST")) |v| info.mdl_subst = std.fmt.parseInt(i8, v, 10) catch 0;
                if (v3000Value(props, "UNSAT")) |v| info.mdl_unsat = std.mem.eql(u8, v, "1");
                if (v3000Value(props, "INVRET")) |v| info.inversion = std.fmt.parseInt(u8, v, 10) catch 0;
                if (v3000Value(props, "EXACHG")) |v| info.exact_change = std.mem.eql(u8, v, "1");
                if (v3000Value(props, "RGROUPS")) |v| {
                    const labels = parseIntList(a, v) catch return lines.fail("bad RGROUPS");
                    if (labels.len > 0) setRGroup(&info, &atom, labels[0]);
                }
                _ = try draft.mol.addAtom(atom);
                try draft.atoms.append(a, info);
                try draft.coords.append(a, .{ x, y, z });
            }
        } else if (std.ascii.startsWithIgnoreCase(line, "BEGIN BOND")) {
            while (true) {
                line = try lines.v30(a, "END BOND");
                if (std.ascii.startsWithIgnoreCase(line, "END BOND")) break;
                const tokens = try v3000Tokens(a, line);
                if (tokens.len < 4) return lines.fail("bond line too short");
                const t = std.fmt.parseInt(i32, tokens[1], 10) catch return lines.fail("bad bond type");
                const a1 = numbers.get(std.fmt.parseInt(u32, tokens[2], 10) catch 0) orelse return lines.fail("bad bond atoms");
                const a2 = numbers.get(std.fmt.parseInt(u32, tokens[3], 10) catch 0) orelse return lines.fail("bad bond atoms");
                if (a1 == a2) return lines.fail("bad bond atoms");
                if (draft.mol.bondBetween(a1, a2) != null) return lines.fail("two bonds between the same atoms");
                const bi = try draft.mol.addBond(a1, a2, .single);
                const bond = &draft.mol.bonds.items[bi];
                var info: BondInfo = .{};
                if (!bondFromType(&info, bond, t)) return lines.fail("unknown bond type");
                const props = tokens[4..];
                if (v3000Value(props, "TOPO")) |v| try setTopology(a, &info, bond, std.fmt.parseInt(i32, v, 10) catch 0);
                if (v3000Value(props, "RXCTR")) |v| info.rxn_center = std.fmt.parseInt(i8, v, 10) catch 0;
                const cfg = if (v3000Value(props, "CFG")) |v| std.fmt.parseInt(i32, v, 10) catch 0 else 0;
                if (cfg == 2 and bond.order == .double) info.crossed = true;
                try draft.bonds.append(a, info);
                try draft.wedges.append(a, switch (cfg) {
                    1 => .up,
                    3 => .down,
                    2 => if (bond.order == .single or bond.order == .double) .either else .none,
                    else => .none,
                });
            }
        } else if (std.ascii.startsWithIgnoreCase(line, "BEGIN SGROUP")) {
            while (true) {
                line = try lines.v30(a, "END SGROUP");
                if (std.ascii.startsWithIgnoreCase(line, "END SGROUP")) break;
                const tokens = try v3000Tokens(a, line);
                if (draft.query and tokens.len >= 3 and std.mem.eql(u8, tokens[1], "SUP")) {
                    const label = std.mem.trim(u8, v3000Value(tokens[3..], "LABEL") orelse continue, "\"");
                    if (!generic_groups.isLabel(label)) continue;
                    const members = parseIntList(a, v3000Value(tokens[3..], "ATOMS") orelse continue) catch continue;
                    for (members) |m| {
                        if (numbers.get(m)) |i| draft.atoms.items[i].label = try a.dupe(u8, label);
                    }
                    continue;
                }
                if (tokens.len < 3 or !std.mem.eql(u8, tokens[1], "DAT")) continue;
                const qtype = v3000Value(tokens[3..], "QUERYTYPE") orelse continue;
                if (!std.mem.eql(u8, qtype, "SMARTSQ")) continue;
                const atoms_text = v3000Value(tokens[3..], "ATOMS") orelse continue;
                const data = v3000Value(tokens[3..], "FIELDDATA") orelse continue;
                const sma = std.mem.trim(u8, data, "\"");
                const members = parseIntList(a, atoms_text) catch continue;
                for (members) |m| {
                    const i = numbers.get(m) orelse continue;
                    try setSmartsQuery(a, &draft.atoms.items[i], &draft.mol.atoms.items[i], sma);
                }
            }
        } else if (std.ascii.startsWithIgnoreCase(line, "BEGIN COLLECTION")) {
            while (true) {
                line = try lines.v30(a, "END COLLECTION");
                if (std.ascii.startsWithIgnoreCase(line, "END COLLECTION")) break;
            }
        }
    }
}

/// A Molfile hydrogen count: at least `n` implicit hydrogens, written as
/// RDKit writes the query it makes of it.
fn setHCount(a: Allocator, info: *AtomInfo, atom: *Atom, n: i32) Allocator.Error!void {
    atom.no_implicit = true;
    if (n <= 0) return;
    const base = if (info.query) |q| try std.fmt.allocPrint(a, "{s}&", .{q}) else if (atom.atomic_num == 0) "" else try std.fmt.allocPrint(a, "#{d}&", .{atom.atomic_num});
    info.query = try std.fmt.allocPrint(a, "{s}h{{{d}-}}", .{ base, n });
    info.kind = .other;
    // An element and a hydrogen count: not a complex query for RDKit.
    info.complex = atom.atomic_num == 0;
    info.mdl_complex = true;
    info.smartsq = true;
    info.pattern_query = info.complex;
}

/// The atom's query becomes the SMARTS of a SMARTSQ S-group (brackets and
/// map number taken off).
fn setSmartsQuery(a: Allocator, info: *AtomInfo, atom: *Atom, sma: []const u8) Allocator.Error!void {
    var text = sma;
    if (text.len >= 2 and text[0] == '[' and text[text.len - 1] == ']') text = text[1 .. text.len - 1];
    // Strip a map number.
    if (std.mem.lastIndexOfScalar(u8, text, ':')) |k| {
        var digits = true;
        for (text[k + 1 ..]) |c| digits = digits and std.ascii.isDigit(c);
        if (digits and k + 1 < text.len and std.mem.indexOfScalar(u8, text[k..], ')') == null) text = text[0..k];
    }
    // Build the classification from a parsed template of one atom.
    const tmp = rio.parseSmarts(a, try std.fmt.allocPrint(a, "[{s}]>>C", .{text}), null) catch {
        info.query = try a.dupe(u8, text);
        info.kind = .other;
        info.complex = true;
        return;
    };
    const parsed = tmp.reactants.items[0];
    const keep = info.*;
    info.* = parsed.atoms[0];
    info.query = try a.dupe(u8, text);
    info.inversion = keep.inversion;
    info.exact_change = keep.exact_change;
    info.value = keep.value;
    // The atom keeps the element of its symbol (RDKit only replaces the
    // query). `tmp` is left to `a`, an arena: `info` points into it.
    _ = atom;
    info.mdl_complex = info.mdl_complex or info.kind != .atomic_num;
}

/// Finishes a template: coordinates, chirality from wedges, valences.
fn finish(a: Allocator, draft: *Draft) Allocator.Error!Template {
    var mol = draft.mol;
    if (mol.numAtoms() > 0) {
        try mol.setCoords(draft.coords.items, false);
        // Implicit hydrogens of plain atoms, as RDKit computes them on an
        // unsanitized template; query atoms have none.
        for (mol.atoms.items, draft.atoms.items) |*atom, info| {
            if (info.query != null) atom.no_implicit = true;
        }
        valence.update(&mol, false, null) catch {};
        var has_wedge = false;
        for (draft.wedges.items) |w| has_wedge = has_wedge or w != .none;
        if (has_wedge) {
            try coord_stereo.assignChiralTagsFromWedges(a, &mol, draft.wedges.items);
            coord_stereo.assignAtropisomers(&mol, draft.wedges.items);
        }
        coord_stereo.assignBondStereoFromCoords(&mol, draft.wedges.items);
    }
    return .{
        .mol = mol,
        .atoms = draft.atoms.items,
        .bonds = draft.bonds.items,
        .name = draft.name,
        .has_coords = true,
    };
}

/// Reads a Mol block as a query molecule: the template RDKit's
/// `MolFromMolBlock` reads, before sanitization, with the query features
/// in `AtomInfo` and `BondInfo` (see `molfile_query.zig`). Everything is
/// allocated from `a`, an arena.
pub fn parseQueryMolBlock(a: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Template {
    var lines: Lines = .{ .text = text, .diag = diag };
    return parseMolBlockWith(a, &lines, true);
}

fn parseMolBlock(a: Allocator, lines: *Lines) ParseError!Template {
    return parseMolBlockWith(a, lines, false);
}

fn parseMolBlockWith(a: Allocator, lines: *Lines, query: bool) ParseError!Template {
    var draft: Draft = .{ .mol = Mol.init(a), .query = query };
    draft.name = try a.dupe(u8, try lines.expect("molecule name"));
    _ = try lines.expect("program line");
    _ = try lines.expect("comment line");
    const counts = try lines.expect("counts line");
    if (std.mem.indexOf(u8, counts, "V3000") != null) {
        try parseV3000Ctab(a, lines, &draft);
        const end = try lines.expect("M  END");
        if (!std.mem.startsWith(u8, end, "M  END")) return lines.fail("M  END expected");
    } else {
        try parseV2000Ctab(a, lines, &draft, counts);
    }
    return finish(a, &draft);
}

/// Reads one RXN block (RDKit: `ReactionFromRxnBlock`).
pub fn parseRxnBlock(gpa: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!ChemicalReaction {
    var lines: Lines = .{ .text = text, .diag = diag };
    var rxn = try ChemicalReaction.init(gpa, .mdl);
    errdefer rxn.deinit();
    try readRxn(&rxn, &lines);
    return rxn;
}

fn readRxn(rxn: *ChemicalReaction, lines: *Lines) ParseError!void {
    const a = rxn.allocator();
    var header = try lines.expect("$RXN");
    while (header.len == 0) header = try lines.expect("$RXN");
    if (!std.mem.startsWith(u8, header, "$RXN")) return lines.fail("$RXN header not found");
    const v3000 = header.len >= 10 and std.mem.eql(u8, header[5..10], "V3000");
    rxn.name = try a.dupe(u8, try lines.expect("reaction name"));
    _ = try lines.expect("program line");
    _ = try lines.expect("comment line");
    if (!v3000) {
        const counts = try lines.expect("counts line");
        if (counts.len < 6) return lines.fail("rxn counts line is too short");
        const n_reactants: usize = @intCast(@max(0, try intField(lines, counts, 0, 3)));
        const n_products: usize = @intCast(@max(0, try intField(lines, counts, 3, 3)));
        const n_agents: usize = if (counts.len > 6) @intCast(@max(0, try intField(lines, counts, 6, 3))) else 0;
        const groups = [_]struct { n: usize, role: rio.Role }{
            .{ .n = n_reactants, .role = .reactant },
            .{ .n = n_products, .role = .product },
            .{ .n = n_agents, .role = .agent },
        };
        for (groups) |g| {
            for (0..g.n) |_| {
                const mol_header = try lines.expect("$MOL");
                if (!std.mem.startsWith(u8, mol_header, "$MOL")) return lines.fail("$MOL header not found");
                try rxn.templates(g.role).append(a, try parseMolBlock(a, lines));
            }
        }
        return;
    }
    var line = try lines.v30(a, "COUNTS");
    var upper_buf: [64]u8 = undefined;
    _ = &upper_buf;
    const tokens = try v3000Tokens(a, line);
    if (tokens.len < 3 or !std.ascii.eqlIgnoreCase(tokens[0], "COUNTS")) return lines.fail("bad counts line");
    const n_reactants = std.fmt.parseInt(usize, tokens[1], 10) catch return lines.fail("bad counts line");
    const n_products = std.fmt.parseInt(usize, tokens[2], 10) catch return lines.fail("bad counts line");
    const n_agents = if (tokens.len > 3) std.fmt.parseInt(usize, tokens[3], 10) catch return lines.fail("bad counts line") else 0;
    const sections = [_]struct { name: []const u8, n: usize, role: rio.Role }{
        .{ .name = "REACTANT", .n = n_reactants, .role = .reactant },
        .{ .name = "PRODUCT", .n = n_products, .role = .product },
        .{ .name = "AGENT", .n = n_agents, .role = .agent },
    };
    for (sections) |s| {
        if (s.role == .agent and s.n == 0) break;
        line = try lines.v30(a, "BEGIN section");
        if (!std.ascii.startsWithIgnoreCase(line, "BEGIN ") or !std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[6..], " "), s.name)) return lines.fail("BEGIN section expected");
        for (0..s.n) |_| {
            var draft: Draft = .{ .mol = Mol.init(a) };
            try parseV3000Ctab(a, lines, &draft);
            try rxn.templates(s.role).append(a, try finish(a, &draft));
        }
        line = try lines.v30(a, "END section");
        if (!std.ascii.startsWithIgnoreCase(line, "END ")) return lines.fail("END section expected");
    }
}

// ---------------------------------------------------------------------------
// Writing

pub const WriteOptions = struct {
    /// Write the agents in a section of their own instead of after the
    /// reactants (RDKit's `separateAgents`).
    separate_agents: bool = false,
    v3000: bool = false,
};

pub const WriteError = Allocator.Error;

/// The reaction as an RXN block (RDKit: `ReactionToRxnBlock`).
pub fn writeRxnBlock(gpa: Allocator, rxn: *const ChemicalReaction, options: WriteOptions) WriteError![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.ArrayList(u8) = .empty;
    const n_r = rxn.reactants.items.len;
    const n_p = rxn.products.items.len;
    const n_a = rxn.agents.items.len;
    var order: std.ArrayList(struct { t: *const Template, role: rio.Role }) = .empty;
    for (rxn.reactants.items) |*t| try order.append(a, .{ .t = t, .role = .reactant });
    if (!options.separate_agents) {
        for (rxn.agents.items) |*t| try order.append(a, .{ .t = t, .role = .agent });
    }
    for (rxn.products.items) |*t| try order.append(a, .{ .t = t, .role = .product });
    if (options.separate_agents) {
        for (rxn.agents.items) |*t| try order.append(a, .{ .t = t, .role = .agent });
    }
    if (options.v3000) {
        try out.appendSlice(a, "$RXN V3000\n\n      zchem\n\n");
        if (options.separate_agents) {
            try out.print(a, "M  V30 COUNTS {d} {d} {d}\n", .{ n_r, n_p, n_a });
        } else {
            try out.print(a, "M  V30 COUNTS {d} {d}\n", .{ n_r + n_a, n_p });
        }
        try out.appendSlice(a, "M  V30 BEGIN REACTANT\n");
        for (rxn.reactants.items) |*t| try writeV3000Ctab(a, &out, t);
        if (!options.separate_agents) {
            for (rxn.agents.items) |*t| try writeV3000Ctab(a, &out, t);
        }
        try out.appendSlice(a, "M  V30 END REACTANT\nM  V30 BEGIN PRODUCT\n");
        for (rxn.products.items) |*t| try writeV3000Ctab(a, &out, t);
        try out.appendSlice(a, "M  V30 END PRODUCT\n");
        if (options.separate_agents) {
            try out.appendSlice(a, "M  V30 BEGIN AGENT\n");
            for (rxn.agents.items) |*t| try writeV3000Ctab(a, &out, t);
            try out.appendSlice(a, "M  V30 END AGENT\n");
        }
        try out.appendSlice(a, "M  END\n");
    } else {
        try out.appendSlice(a, "$RXN\n\n      zchem\n\n");
        if (options.separate_agents) {
            try out.print(a, "{d:>3}{d:>3}{d:>3}\n", .{ n_r, n_p, n_a });
        } else {
            try out.print(a, "{d:>3}{d:>3}\n", .{ n_r + n_a, n_p });
        }
        for (order.items) |item| {
            try out.appendSlice(a, "$MOL\n");
            if (needsV3000(item.t)) {
                try out.print(a, "{s}\n  zchem             2D\n\n  0  0  0  0  0  0  0  0  0  0999 V3000\n", .{item.t.name});
                try writeV3000Ctab(a, &out, item.t);
                try out.appendSlice(a, "M  END\n");
            } else {
                try writeV2000Block(a, &out, item.t);
            }
        }
    }
    return gpa.dupe(u8, out.items);
}

/// Templates RDKit writes as V3000 even in a V2000 file: dative bonds,
/// more than 999 atoms or bonds. Also, unlike RDKit, a template with an
/// atom-map number, mass number or R-group number of more than three
/// digits, which the columns of a V2000 block cannot hold.
fn needsV3000(t: *const Template) bool {
    if (t.mol.numAtoms() > 999 or t.mol.numBonds() > 999) return true;
    for (t.mol.atoms.items, t.atoms) |atom, info| {
        if (atom.atom_map > 999 or atom.isotope > 999 or info.rlabel > 999) return true;
    }
    for (t.mol.bonds.items) |b| {
        if (b.order == .dative) return true;
    }
    return false;
}

fn sectionName(role: rio.Role) []const u8 {
    return switch (role) {
        .reactant => "REACTANT",
        .product => "PRODUCT",
        .agent => "AGENT",
    };
}

/// Coordinates and wedges for writing: the file's own coordinates, or a
/// fresh 2D layout; wedges from the chiral tags and atropisomer marks.
pub const Drawing = struct {
    coords: []Coord,
    wedges: []Wedge,
    reversed: []bool,
};

pub fn drawing(a: Allocator, t: *const Template, need_coords: bool) Allocator.Error!Drawing {
    const n = t.mol.numAtoms();
    var mol = try t.mol.clone(a);
    var have = mol.coords != null;
    if (!have and need_coords and n > 0) {
        _ = try depict.compute2DCoords(a, &mol, .{});
        have = mol.coords != null;
    }
    const coords = try a.alloc(Coord, n);
    if (mol.coords) |c| @memcpy(coords, c) else @memset(coords, .{ 0, 0, 0 });
    const wedges = try a.alloc(Wedge, mol.numBonds());
    @memset(wedges, .none);
    const reversed = try a.alloc(bool, mol.numBonds());
    @memset(reversed, false);
    var chiral = false;
    for (mol.atoms.items) |atom| chiral = chiral or atom.chiral_tag != .none;
    if (chiral and have) {
        // The wedge code needs valences and rings on a plain molecule.
        for (mol.atoms.items) |*atom| {
            if (atom.implicit_hs < 0) atom.implicit_hs = 0;
        }
        _ = try coord_stereo.wedgesFromChiralTags(&mol, wedges, reversed);
    }
    // Atropisomers: a wedge next to the marked bond. Templates keep their
    // aromatic bonds (type 4), which the reader takes wedges on too.
    if (have and atrop.hasAny(&mol)) _ = coord_stereo.wedgesFromAtropisomers(&mol, wedges, reversed, false, null);
    // Double bonds without a configuration that could have one are drawn
    // crossed, so that the drawing does not give them one (RDKit's
    // `shouldBeACrossedBond`).
    const info = try mol.ringInfo();
    for (mol.bonds.items, 0..) |b, bi| {
        if (b.order != .double or wedges[bi] != .none) continue;
        if (t.bonds[bi].crossed) {
            wedges[bi] = .either;
            continue;
        }
        if (!t.cross_unspecified or b.stereo != .none or info.isBondInRing(@intCast(bi))) continue;
        if (!stereoCandidateEnd(&mol, b.begin, @intCast(bi)) or !stereoCandidateEnd(&mol, b.end, @intCast(bi))) continue;
        wedges[bi] = .either;
    }
    return .{ .coords = coords, .wedges = wedges, .reversed = reversed };
}

/// An end of a double bond that can carry a configuration: another
/// neighbour, one unsaturation, no directed single bond.
fn stereoCandidateEnd(mol: *const Mol, atom: AtomIdx, double_bond: u32) bool {
    if (mol.degree(atom) < 2) return false;
    var twice: u32 = 0;
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        twice += b.valenceTwiceFor(atom);
        if (bi != double_bond and b.order == .single and b.dir != .none) return false;
    }
    const a = mol.atoms.items[atom];
    const total_valence = twice / 2 + a.explicit_hs + @as(u32, if (a.implicit_hs > 0) @intCast(a.implicit_hs) else 0);
    const total_degree = mol.degree(atom) + a.totalHs();
    return total_valence == total_degree + 1;
}

fn atomSymbol(t: *const Template, i: usize) []const u8 {
    const atom = t.mol.atoms.items[i];
    const info = t.atoms[i];
    if (info.rlabel != 0) return "R#";
    if (info.mdl_symbol) |s| return s;
    if (info.is_list and info.list.len > 1) return "L";
    if (atom.atomic_num != 0) return element.symbol(atom.atomic_num);
    if (info.is_list) return "L";
    if (info.query != null) return if (info.mdl_complex or info.kind == .null_query) "*" else "R";
    return "R";
}

fn queryText(a: Allocator, t: *const Template, i: usize) Allocator.Error![]const u8 {
    const atom = t.mol.atoms.items[i];
    const q = t.atoms[i].query.?;
    if (atom.atom_map != 0) return std.fmt.allocPrint(a, "[{s}:{d}]", .{ q, atom.atom_map });
    return std.fmt.allocPrint(a, "[{s}]", .{q});
}

fn bondType(t: *const Template, bi: usize) u8 {
    const bond = t.mol.bonds.items[bi];
    const info = t.bonds[bi];
    if (info.query != null and info.mdl_type != 0) return info.mdl_type;
    if (bond.is_aromatic) return 4;
    return switch (bond.order) {
        .single => 1,
        .double => 2,
        .triple => 3,
        .aromatic => 4,
        .dative => 9,
        .zero => 0,
        .quadruple => 8,
    };
}

fn writeV2000Block(a: Allocator, out: *std.ArrayList(u8), t: *const Template) Allocator.Error!void {
    return writeV2000BlockWith(a, out, t, false);
}

/// The Molfile hydrogen-count field of a query atom: V2000 `n + 1` for
/// "at least n" and 1 for none, V3000 `n` and -1; 0 when the atom has no
/// such query.
fn hcountField(info: AtomInfo, v3000: bool) i32 {
    if (info.mdl_h0) return if (v3000) -1 else 1;
    if (info.query) |q| {
        // `setHCount`'s form, `...h{n-}`.
        if (std.mem.lastIndexOf(u8, q, "h{")) |k| {
            const rest = q[k + 2 ..];
            const end = std.mem.indexOfScalar(u8, rest, '-') orelse return 0;
            const n = std.fmt.parseInt(i32, rest[0..end], 10) catch return 0;
            return if (v3000) n else n + 1;
        }
    }
    return 0;
}

/// A Mol block of a query molecule (see `molfile_query.write`): the
/// template writer plus the query properties RXN templates do not write
/// (hydrogen, ring bond and substitution counts, unsaturation) and V2000
/// SMARTSQ S-groups with their field description.
pub fn writeQueryMolBlock(gpa: Allocator, t: *const Template, v3000: bool) Allocator.Error![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.ArrayList(u8) = .empty;
    if (v3000) {
        try out.print(a, "{s}\n     RDKit          2D\n\n  0  0  0  0  0  0  0  0  0  0999 V3000\n", .{t.name});
        try writeV3000CtabWith(a, &out, t, true);
        try out.appendSlice(a, "M  END\n");
    } else {
        try writeV2000BlockWith(a, &out, t, true);
    }
    return gpa.dupe(u8, out.items);
}

fn writeQueryPropertyLines(a: Allocator, out: *std.ArrayList(u8), t: *const Template, comptime kind: []const u8) Allocator.Error!void {
    var entries: std.ArrayList([2]i32) = .empty;
    for (t.atoms, 0..) |info, i| {
        const v: i32 = if (comptime std.mem.eql(u8, kind, "RBC"))
            info.mdl_rbc
        else if (comptime std.mem.eql(u8, kind, "SUB"))
            info.mdl_subst
        else
            @intFromBool(info.mdl_unsat);
        if (v != 0) try entries.append(a, .{ @intCast(i + 1), v });
    }
    var k: usize = 0;
    while (k < entries.items.len) : (k += 8) {
        const chunk = entries.items[k..@min(k + 8, entries.items.len)];
        try out.print(a, "M  {s}{d:>3}", .{ kind, chunk.len });
        for (chunk) |e| {
            try out.print(a, " {d:>3} ", .{@as(u32, @intCast(e[0]))});
            try writeSigned(a, out, e[1], 3);
        }
        try out.append(a, '\n');
    }
}

fn writeV2000BlockWith(a: Allocator, out: *std.ArrayList(u8), t: *const Template, query_props: bool) Allocator.Error!void {
    const n = t.mol.numAtoms();
    const nb = t.mol.numBonds();
    const d = try drawing(a, t, true);
    var n_sgroups: usize = 0;
    for (t.atoms) |info| {
        if (info.query != null and info.smartsq and !info.is_list) n_sgroups += 1;
    }
    try out.print(a, "{s}\n  zchem             2D\n\n", .{t.name});
    try out.print(a, "{d:>3}{d:>3}  0{d:>3}  0  0  0  0  0  0999 V2000\n", .{ n, nb, n_sgroups });
    for (0..n) |i| {
        const atom = t.mol.atoms.items[i];
        const c = d.coords[i];
        const sym = atomSymbol(t, i);
        try out.print(a, "{d:>10.4}{d:>10.4}{d:>10.4} {s:<3} 0{d:>3}  0{d:>3}  0  0  0  0  0{d:>3}{d:>3}{d:>3}\n", .{
            c[0],
            c[1],
            c[2],
            sym,
            @as(u8, 0),
            @as(u32, if (query_props) @intCast(hcountField(t.atoms[i], false)) else 0),
            atom.atom_map,
            t.atoms[i].inversion,
            @as(u8, if (t.atoms[i].exact_change) 1 else 0),
        });
    }
    for (0..nb) |bi| {
        const bond = t.mol.bonds.items[bi];
        var b1 = bond.begin;
        var b2 = bond.end;
        if (d.reversed[bi]) std.mem.swap(u32, &b1, &b2);
        const stereo: u8 = switch (d.wedges[bi]) {
            .up => 1,
            .down => 6,
            .either => if (bond.order == .double) 3 else 4,
            .none => 0,
        };
        try out.print(a, "{d:>3}{d:>3}{d:>3}{d:>3}", .{ b1 + 1, b2 + 1, bondType(t, bi), stereo });
        const info = t.bonds[bi];
        if (info.topology != 0 or info.rxn_center != 0) {
            try out.print(a, "  0{d:>3}{d:>3}", .{ info.topology, info.rxn_center });
        }
        try out.append(a, '\n');
    }
    try writePropertyLines(a, out, t, "CHG");
    try writePropertyLines(a, out, t, "RAD");
    try writePropertyLines(a, out, t, "ISO");
    // R groups.
    var rgroups: std.ArrayList([2]u32) = .empty;
    for (t.atoms, 0..) |info, i| {
        if (info.rlabel != 0) try rgroups.append(a, .{ @intCast(i + 1), info.rlabel });
    }
    var k: usize = 0;
    while (k < rgroups.items.len) : (k += 8) {
        const chunk = rgroups.items[k..@min(k + 8, rgroups.items.len)];
        try out.print(a, "M  RGP{d:>3}", .{chunk.len});
        for (chunk) |e| try out.print(a, " {d:>3} {d:>3}", .{ e[0], e[1] });
        try out.append(a, '\n');
    }
    // Values and complex queries.
    for (t.atoms, 0..) |info, i| {
        if (info.query != null and info.mdl_complex and !info.is_list and info.rlabel == 0 and info.mdl_symbol == null) {
            try out.print(a, "V  {d:>3} {s}\n", .{ i + 1, try queryText(a, t, i) });
        } else if (info.value) |v| {
            try out.print(a, "V  {d:>3} {s}\n", .{ i + 1, v });
        }
    }
    for (t.atoms, 0..) |info, i| {
        if (!info.is_list or info.mdl_symbol != null) continue;
        try out.print(a, "M  ALS {d:>3}{d:>3} {s} ", .{ i + 1, info.list.len, if (info.list_negated) "T" else "F" });
        for (info.list) |z| try out.print(a, "{s:<4}", .{element.symbol(z)});
        try out.append(a, '\n');
    }
    if (query_props) {
        try writeQueryPropertyLines(a, out, t, "RBC");
        try writeQueryPropertyLines(a, out, t, "SUB");
        try writeQueryPropertyLines(a, out, t, "UNS");
    }
    var sg: usize = 0;
    for (t.atoms, 0..) |info, i| {
        if (info.query == null or !info.smartsq or info.is_list) continue;
        sg += 1;
        try out.print(a, "M  STY  1 {d:>3} DAT\nM  SAL {d:>3}  1 {d:>3}\n", .{ sg, sg, i + 1 });
        // RDKit only reads the data as a query with the field description.
        if (query_props) {
            try out.print(a, "M  SDT {d:>3} {s:<30}T {s:<20}SQ=\n", .{ sg, "SMARTSQ", "" });
            // Data lines hold 69 characters; longer data continues on
            // `M  SCD` lines.
            var data = try queryText(a, t, i);
            while (data.len > 69) : (data = data[69..]) try out.print(a, "M  SCD {d:>3} {s}\n", .{ sg, data[0..69] });
            try out.print(a, "M  SED {d:>3} {s}\n", .{ sg, data });
        } else {
            try out.print(a, "M  SED {d:>3} {s}\n", .{ sg, try queryText(a, t, i) });
        }
    }
    try out.appendSlice(a, "M  END\n");
}

fn chargeCode(atom: Atom) u8 {
    return switch (atom.formal_charge) {
        3 => 1,
        2 => 2,
        1 => 3,
        -1 => 5,
        -2 => 6,
        -3 => 7,
        else => if (atom.radical_electrons == 1 and atom.formal_charge == 0) 0 else 0,
    };
}

fn writePropertyLines(a: Allocator, out: *std.ArrayList(u8), t: *const Template, comptime kind: []const u8) Allocator.Error!void {
    var entries: std.ArrayList([2]i32) = .empty;
    for (t.mol.atoms.items, 0..) |atom, i| {
        const v: i32 = if (comptime std.mem.eql(u8, kind, "CHG"))
            atom.formal_charge
        else if (comptime std.mem.eql(u8, kind, "RAD"))
            switch (atom.radical_electrons) {
                0 => 0,
                1 => 2,
                else => 3,
            }
        else if (t.atoms[i].rlabel != 0) 0 else atom.isotope;
        if (v != 0) try entries.append(a, .{ @intCast(i + 1), v });
    }
    var k: usize = 0;
    while (k < entries.items.len) : (k += 8) {
        const chunk = entries.items[k..@min(k + 8, entries.items.len)];
        try out.print(a, "M  {s}{d:>3}", .{ kind, chunk.len });
        for (chunk) |e| {
            try out.print(a, " {d:>3} ", .{@as(u32, @intCast(e[0]))});
            try writeSigned(a, out, e[1], 3);
        }
        try out.append(a, '\n');
    }
}

/// A signed number right-aligned in `width` columns, without a plus sign.
fn writeSigned(a: Allocator, out: *std.ArrayList(u8), v: i32, width: usize) Allocator.Error!void {
    var buf: [16]u8 = undefined;
    const text = if (v < 0)
        std.fmt.bufPrint(&buf, "-{d}", .{@as(u32, @intCast(-v))}) catch unreachable
    else
        std.fmt.bufPrint(&buf, "{d}", .{@as(u32, @intCast(v))}) catch unreachable;
    var pad = width -| text.len;
    while (pad > 0) : (pad -= 1) try out.append(a, ' ');
    try out.appendSlice(a, text);
}

fn writeV3000Ctab(a: Allocator, out: *std.ArrayList(u8), t: *const Template) Allocator.Error!void {
    return writeV3000CtabWith(a, out, t, false);
}

fn writeV3000CtabWith(a: Allocator, out: *std.ArrayList(u8), t: *const Template, query_props: bool) Allocator.Error!void {
    const n = t.mol.numAtoms();
    const nb = t.mol.numBonds();
    const d = try drawing(a, t, false);
    var n_sgroups: usize = 0;
    for (t.atoms) |info| {
        if (info.query != null and info.smartsq and !info.is_list) n_sgroups += 1;
    }
    try out.appendSlice(a, "M  V30 BEGIN CTAB\n");
    try out.print(a, "M  V30 COUNTS {d} {d} {d} 0 0\n", .{ n, nb, n_sgroups });
    try out.appendSlice(a, "M  V30 BEGIN ATOM\n");
    for (0..n) |i| {
        const atom = t.mol.atoms.items[i];
        const info = t.atoms[i];
        const c = d.coords[i];
        try out.print(a, "M  V30 {d} ", .{i + 1});
        if (info.is_list and info.mdl_symbol == null) {
            if (info.list_negated) try out.appendSlice(a, "\"NOT ");
            try out.append(a, '[');
            for (info.list, 0..) |z, k| {
                if (k > 0) try out.append(a, ',');
                try out.appendSlice(a, element.symbol(z));
            }
            try out.append(a, ']');
            if (info.list_negated) try out.append(a, '"');
        } else {
            try out.appendSlice(a, atomSymbol(t, i));
        }
        try out.print(a, " {d:.6} {d:.6} {d:.6} {d}", .{ c[0], c[1], c[2], atom.atom_map });
        if (atom.formal_charge != 0) try out.print(a, " CHG={d}", .{atom.formal_charge});
        if (atom.radical_electrons != 0) try out.print(a, " RAD={d}", .{@as(u8, if (atom.radical_electrons == 1) 2 else 3)});
        if (atom.isotope != 0 and info.rlabel == 0) try out.print(a, " MASS={d}", .{atom.isotope});
        if (info.inversion != 0) try out.print(a, " INVRET={d}", .{info.inversion});
        if (info.exact_change) try out.appendSlice(a, " EXACHG=1");
        if (info.rlabel != 0) try out.print(a, " RGROUPS=(1 {d})", .{info.rlabel});
        if (query_props) {
            const h = hcountField(info, true);
            if (h != 0) try out.print(a, " HCOUNT={d}", .{h});
            if (info.mdl_rbc != 0) try out.print(a, " RBCNT={d}", .{info.mdl_rbc});
            if (info.mdl_subst != 0) try out.print(a, " SUBST={d}", .{info.mdl_subst});
            if (info.mdl_unsat) try out.appendSlice(a, " UNSAT=1");
        }
        try out.append(a, '\n');
    }
    try out.appendSlice(a, "M  V30 END ATOM\n");
    if (nb > 0) {
        try out.appendSlice(a, "M  V30 BEGIN BOND\n");
        for (0..nb) |bi| {
            const bond = t.mol.bonds.items[bi];
            var b1 = bond.begin;
            var b2 = bond.end;
            if (d.reversed[bi]) std.mem.swap(u32, &b1, &b2);
            try out.print(a, "M  V30 {d} {d} {d} {d}", .{ bi + 1, bondType(t, bi), b1 + 1, b2 + 1 });
            switch (d.wedges[bi]) {
                .up => try out.appendSlice(a, " CFG=1"),
                .down => try out.appendSlice(a, " CFG=3"),
                .either => try out.appendSlice(a, " CFG=2"),
                .none => {},
            }
            const info = t.bonds[bi];
            if (info.topology != 0) try out.print(a, " TOPO={d}", .{info.topology});
            if (info.rxn_center != 0) try out.print(a, " RXCTR={d}", .{info.rxn_center});
            try out.append(a, '\n');
        }
        try out.appendSlice(a, "M  V30 END BOND\n");
    }
    if (n_sgroups > 0) {
        try out.appendSlice(a, "M  V30 BEGIN SGROUP\n");
        var sg: usize = 0;
        for (t.atoms, 0..) |info, i| {
            if (info.query == null or !info.smartsq or info.is_list) continue;
            sg += 1;
            try out.print(a, "M  V30 {d} DAT 0 ATOMS=(1 {d}) QUERYTYPE=SMARTSQ QUERYOP== FIELDDATA=\"{s}\"\n", .{ sg, i + 1, try queryText(a, t, i) });
        }
        try out.appendSlice(a, "M  V30 END SGROUP\n");
    }
    try out.appendSlice(a, "M  V30 END CTAB\n");
}

// ---------------------------------------------------------------------------
// RD files

pub const DataField = struct { name: []const u8, value: []const u8 };

pub const Record = struct {
    reaction: ChemicalReaction,
    /// Data fields (`$DTYPE` / `$DATUM`), owned by the reaction's arena.
    fields: []DataField,
    /// Registry number from `$RIREG` or `$REREG`, if any.
    registry: ?[]const u8 = null,

    pub fn deinit(self: *Record) void {
        self.reaction.deinit();
        self.* = undefined;
    }
};

/// Reads the reactions of an RD file one by one. Molecule records are
/// skipped.
pub const RdfReader = struct {
    gpa: Allocator,
    lines: Lines,
    started: bool = false,

    pub fn init(gpa: Allocator, text: []const u8, diag: ?*Diagnostic) RdfReader {
        return .{ .gpa = gpa, .lines = .{ .text = text, .diag = diag } };
    }

    fn peekLine(self: *RdfReader) ?[]const u8 {
        const save = self.lines;
        const line = self.lines.next();
        self.lines = save;
        return line;
    }

    /// The next reaction record, or null at the end.
    pub fn next(self: *RdfReader) ParseError!?Record {
        if (!self.started) {
            self.started = true;
            const first = self.peekLine() orelse return null;
            if (std.mem.startsWith(u8, first, "$RDFILE")) {
                _ = self.lines.next();
                if (self.peekLine()) |l| {
                    if (std.mem.startsWith(u8, l, "$DATM")) _ = self.lines.next();
                }
            }
        }
        while (true) {
            const line = self.peekLine() orelse return null;
            if (std.mem.startsWith(u8, line, "$RFMT")) break;
            if (std.mem.startsWith(u8, line, "$RXN")) break;
            _ = self.lines.next();
        }
        var registry: ?[]const u8 = null;
        var head = self.peekLine().?;
        if (std.mem.startsWith(u8, head, "$RFMT")) {
            _ = self.lines.next();
            const rest = std.mem.trim(u8, head[5..], " ");
            if (rest.len > 0) registry = rest;
            head = self.peekLine() orelse return self.lines.fail("$RXN expected");
        }
        var rxn = try ChemicalReaction.init(self.gpa, .mdl);
        errdefer rxn.deinit();
        try readRxn(&rxn, &self.lines);
        const a = rxn.allocator();
        var fields: std.ArrayList(DataField) = .empty;
        while (self.peekLine()) |l| {
            if (std.mem.startsWith(u8, l, "$RFMT") or std.mem.startsWith(u8, l, "$MFMT")) break;
            _ = self.lines.next();
            if (std.mem.startsWith(u8, l, "$DTYPE")) {
                const name = std.mem.trim(u8, l[6..], " ");
                var value: std.ArrayList(u8) = .empty;
                if (self.peekLine()) |dl| {
                    if (std.mem.startsWith(u8, dl, "$DATUM")) {
                        _ = self.lines.next();
                        try value.appendSlice(a, std.mem.trimStart(u8, dl[6..], " "));
                        // Continuation lines until the next `$` line.
                        while (self.peekLine()) |cl| {
                            if (cl.len > 0 and cl[0] == '$') break;
                            _ = self.lines.next();
                            try value.append(a, '\n');
                            try value.appendSlice(a, cl);
                        }
                    }
                }
                try fields.append(a, .{ .name = try a.dupe(u8, name), .value = value.items });
            }
        }
        return .{
            .reaction = rxn,
            .fields = fields.items,
            .registry = if (registry) |r| try a.dupe(u8, r) else null,
        };
    }
};

/// Writes the RD file header.
pub fn writeRdfHeader(gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
    try out.appendSlice(gpa, "$RDFILE 1\n$DATM    \n");
}

/// Appends one reaction record to an RD file.
pub fn writeRdfRecord(gpa: Allocator, out: *std.ArrayList(u8), rxn: *const ChemicalReaction, fields: []const DataField, options: WriteOptions) WriteError!void {
    try out.appendSlice(gpa, "$RFMT\n");
    const block = try writeRxnBlock(gpa, rxn, options);
    defer gpa.free(block);
    try out.appendSlice(gpa, block);
    for (fields) |f| {
        try out.print(gpa, "$DTYPE {s}\n$DATUM {s}\n", .{ f.name, f.value });
    }
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

const amide_rxn =
    \\$RXN
    \\
    \\      RDKit
    \\
    \\  2  1
    \\$MOL
    \\
    \\     RDKit          2D
    \\
    \\  3  2  0  0  0  0  0  0  0  0999 V2000
    \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0
    \\    1.2990    0.7500    0.0000 O   0  0  0  0  0  0  0  0  0  2  0  0
    \\   -1.2990    0.7500    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    \\  1  2  2  0
    \\  1  3  1  0
    \\M  END
    \\$MOL
    \\
    \\     RDKit          2D
    \\
    \\  2  1  0  0  0  0  0  0  0  0999 V2000
    \\    1.2990    0.7500    0.0000 N   0  0  0  0  0  0  0  0  0  3  0  0
    \\    0.0000    0.0000    0.0000 R#  0  0  0  0  0  0  0  0  0  4  0  0
    \\  1  2  1  0
    \\M  RGP  1   2   1
    \\M  END
    \\$MOL
    \\
    \\     RDKit          2D
    \\
    \\  4  3  0  0  0  0  0  0  0  0999 V2000
    \\    2.5981   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0
    \\    3.8971    0.7500    0.0000 O   0  0  0  0  0  0  0  0  0  2  0  0
    \\    1.2990    0.7500    0.0000 N   0  0  0  0  0  0  0  0  0  3  0  0
    \\    0.0000    0.0000    0.0000 R#  0  0  0  0  0  0  0  0  0  4  0  0
    \\  1  2  2  0
    \\  1  3  1  0
    \\  3  4  1  0
    \\M  RGP  1   4   1
    \\M  END
    \\
;

test "RXN V2000 round trip" {
    var rxn = try parseRxnBlock(testing.allocator, amide_rxn, null);
    defer rxn.deinit();
    try testing.expectEqual(@as(usize, 2), rxn.reactants.items.len);
    try testing.expectEqual(@as(usize, 1), rxn.products.items.len);
    try testing.expectEqual(@as(u32, 1), rxn.reactants.items[1].atoms[1].rlabel);
    const block = try writeRxnBlock(testing.allocator, &rxn, .{});
    defer testing.allocator.free(block);
    var again = try parseRxnBlock(testing.allocator, block, null);
    defer again.deinit();
    const s1 = try rio.writeSmarts(testing.allocator, &rxn, .{});
    defer testing.allocator.free(s1);
    const s2 = try rio.writeSmarts(testing.allocator, &again, .{});
    defer testing.allocator.free(s2);
    try testing.expectEqualStrings(s1, s2);
    try testing.expectEqualStrings("[#6:1](=[#8:2])-[#8].[#7:3]-[*:4]>>[#6:1](=[#8:2])-[#7:3]-[*:4]", s1);

    const v3 = try writeRxnBlock(testing.allocator, &rxn, .{ .v3000 = true });
    defer testing.allocator.free(v3);
    var again3 = try parseRxnBlock(testing.allocator, v3, null);
    defer again3.deinit();
    const s3 = try rio.writeSmarts(testing.allocator, &again3, .{});
    defer testing.allocator.free(s3);
    try testing.expectEqualStrings(s1, s3);
}

test "numbers wider than the V2000 columns" {
    // An atom-map number of four digits: the template is written as V3000.
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1000][O:2]>>[C:1000]=[O:2]", null);
    defer rxn.deinit();
    const block = try writeRxnBlock(testing.allocator, &rxn, .{});
    defer testing.allocator.free(block);
    var again = try parseRxnBlock(testing.allocator, block, null);
    defer again.deinit();
    try testing.expectEqual(@as(u32, 1000), again.reactants.items[0].mol.atoms.items[0].atom_map);
    try testing.expectEqual(@as(u32, 1000), again.products.items[0].mol.atoms.items[0].atom_map);

    // A mass number of four digits fills the blank before its field, as
    // `molfile.write` writes it.
    const mol =
        \\
        \\  test
        \\
        \\  1  0  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\M  ISO  1   11234
        \\M  END
        \\
    ;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try parseQueryMolBlock(arena.allocator(), mol, null);
    try testing.expectEqual(@as(u16, 1234), t.mol.atoms.items[0].isotope);
}

test "RXN from SMARTS keeps queries in V3000" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1](=[O:2])[OH].[N;!H0:3][c,n:4]>[Pd]>[C:1](=[O:2])[N:3][*:4]", null);
    defer rxn.deinit();
    const v3 = try writeRxnBlock(testing.allocator, &rxn, .{ .v3000 = true, .separate_agents = true });
    defer testing.allocator.free(v3);
    try testing.expect(std.mem.indexOf(u8, v3, "FIELDDATA=\"[N;!H0:3]\"") != null);
    try testing.expect(std.mem.indexOf(u8, v3, "[C,N]") != null);
    var back = try parseRxnBlock(testing.allocator, v3, null);
    defer back.deinit();
    try testing.expectEqual(@as(usize, 1), back.agents.items.len);
    try testing.expectEqualStrings("N;!H0", back.reactants.items[1].atoms[0].query.?);
}

test "RD file with two reactions" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try writeRdfHeader(testing.allocator, &out);
    var r1 = try rio.parseSmarts(testing.allocator, "[C:1]=[O:2]>>[C:1][O:2]", null);
    defer r1.deinit();
    var r2 = try rio.parseSmarts(testing.allocator, "[N:1]>>[N+:1]", null);
    defer r2.deinit();
    try writeRdfRecord(testing.allocator, &out, &r1, &.{.{ .name = "NAME", .value = "reduction" }}, .{});
    try writeRdfRecord(testing.allocator, &out, &r2, &.{}, .{ .v3000 = true });
    var reader = RdfReader.init(testing.allocator, out.items, null);
    var rec1 = (try reader.next()).?;
    defer rec1.deinit();
    try testing.expectEqualStrings("reduction", rec1.fields[0].value);
    var rec2 = (try reader.next()).?;
    defer rec2.deinit();
    try testing.expectEqual(@as(i8, 1), rec2.reaction.products.items[0].mol.atoms.items[0].formal_charge);
    try testing.expect((try reader.next()) == null);
}

test "atropisomer marks of templates go through RXN blocks as wedges" {
    for ([_]mol_mod.AtropStereo{ .cw, .ccw }) |mark| {
        var rxn = try rio.parseSmiles(testing.allocator, "Cc1cccc(Cl)c1-c1c(Br)cccc1I>>Cc1cccc(Cl)c1-c1c(Br)cccc1I", null);
        defer rxn.deinit();
        // The axis is the bond between atoms 7 and 8 of both templates.
        for ([_]*Template{ &rxn.reactants.items[0], &rxn.products.items[0] }) |t| {
            const bi = t.mol.bondBetween(7, 8).?;
            t.mol.bonds.items[bi].atrop = mark;
        }
        // V2000 draws templates without coordinates (V3000, like RDKit,
        // writes them as they are: no drawing, no wedge); the V3000 block
        // is written from the reaction read back, which has a drawing.
        const block = try writeRxnBlock(testing.allocator, &rxn, .{});
        defer testing.allocator.free(block);
        var again = try parseRxnBlock(testing.allocator, block, null);
        defer again.deinit();
        const v3 = try writeRxnBlock(testing.allocator, &again, .{ .v3000 = true });
        defer testing.allocator.free(v3);
        var again3 = try parseRxnBlock(testing.allocator, v3, null);
        defer again3.deinit();
        for ([_]*const ChemicalReaction{ &again, &again3 }) |r| {
            for ([_]*const Template{ &r.reactants.items[0], &r.products.items[0] }) |t| {
                var n: usize = 0;
                for (t.mol.bonds.items) |b| n += @intFromBool(b.atrop != .none);
                try testing.expectEqual(@as(usize, 1), n);
                try testing.expectEqual(mark, t.mol.bonds.items[t.mol.bondBetween(7, 8).?].atrop);
            }
        }
    }
}

test "query blocks: bad charges, coordinates and bonds are errors" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const head = "\n  x\n\n";
    const atoms =
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    0.7500    1.3000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\
    ;
    const ring = "  1  2  1  0\n  2  3  1  0\n  3  1  1  0\n";
    var diag: Diagnostic = .{};
    // Audit: the charge was cast to i8 unchecked and panicked.
    try testing.expectError(error.InvalidRxn, parseQueryMolBlock(a, head ++ "  3  3  0  0  0  0  0  0  0  0999 V2000\n" ++ atoms ++ ring ++ "M  CHG  1   1 200\nM  END\n", &diag));
    try testing.expectEqualStrings("charge out of range", diag.message);
    // Audit: a bond listed twice made a template with a parallel bond.
    try testing.expectError(error.InvalidRxn, parseQueryMolBlock(a, head ++ "  3  4  0  0  0  0  0  0  0  0999 V2000\n" ++ atoms ++ ring ++ "  1  2  1  0\nM  END\n", &diag));
    try testing.expectEqualStrings("two bonds between the same atoms", diag.message);
    try testing.expectError(error.InvalidRxn, parseQueryMolBlock(a, try std.mem.concat(a, u8, &.{ head ++ "  3  3  0  0  0  0  0  0  0  0999 V2000\n", try std.mem.replaceOwned(u8, a, atoms, "    0.0000    0.0000    0.0000 C", "       nan    0.0000    0.0000 C"), ring ++ "M  END\n" }), &diag));
    try testing.expectEqualStrings("coordinate is not finite", diag.message);
    const ok = try parseQueryMolBlock(a, head ++ "  3  3  0  0  0  0  0  0  0  0999 V2000\n" ++ atoms ++ ring ++ "M  CHG  1   1  -1\nM  END\n", &diag);
    try testing.expectEqual(@as(i8, -1), ok.mol.atoms.items[0].formal_charge);
}

test "V3000 query blocks refer to atoms by number" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const block =
        \\
        \\  x
        \\
        \\  0  0  0     0  0            999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 3 2 0 0 0
        \\M  V30 BEGIN ATOM
        \\M  V30 10 C 0 0 0 0
        \\M  V30 20 O 1.5 0 0 0
        \\M  V30 30 N 3 0 0 0
        \\M  V30 END ATOM
        \\M  V30 BEGIN BOND
        \\M  V30 1 1 10 20
        \\M  V30 2 1 20 30
        \\M  V30 END BOND
        \\M  V30 END CTAB
        \\M  END
        \\
    ;
    const t = try parseQueryMolBlock(a, block, null);
    try testing.expect(t.mol.bondBetween(0, 1) != null);
    try testing.expect(t.mol.bondBetween(1, 2) != null);
    var diag: Diagnostic = .{};
    const dup = try std.mem.replaceOwned(u8, a, block, "M  V30 2 1 20 30\n", "M  V30 2 1 20 30\nM  V30 3 1 30 20\n");
    try testing.expectError(error.InvalidRxn, parseQueryMolBlock(a, dup, &diag));
    try testing.expectEqualStrings("two bonds between the same atoms", diag.message);
    const inf = try std.mem.replaceOwned(u8, a, block, "20 O 1.5", "20 O inf");
    try testing.expectError(error.InvalidRxn, parseQueryMolBlock(a, inf, &diag));
}
