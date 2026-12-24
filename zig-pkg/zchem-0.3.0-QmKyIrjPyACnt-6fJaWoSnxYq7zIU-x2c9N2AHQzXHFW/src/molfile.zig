//! MDL Molfile (CTAB) reader and writer, V2000 and V3000.
//!
//! `parseRaw` builds the graph as written, with coordinates and the stereo
//! marks drawn on the bonds. `parse` adds what the SMILES path does after
//! parsing, plus the step a Molfile needs first: turning wedges or 3D
//! coordinates into chiral tags, and atom positions into cis/trans marks.
//!
//! Only molecules are handled. Query features (atom lists, query atoms and
//! bond types 5 to 8) and reactions are rejected with
//! `error.UnsupportedMolfile` unless `ParseOptions.query_features` is
//! `.lenient`, which reads them as RDKit's molecule reader leaves them for
//! a SMILES: generic atoms and atom lists become dummy atoms, query bonds
//! bonds of order zero (`~`). `molfile_query.zig` reads such files as
//! queries. S-groups other than repeat units, and other annotations, are
//! skipped.
//!
//! Three features that describe several molecules at once are kept in
//! `Raw.features` for `mol_enumerator`, and otherwise leave the molecule as
//! drawn: position variation bonds (V3000 `ENDPTS=(...) ATTACH=ANY`, an
//! ordinary bond to the attachment atom, usually a dummy), link nodes
//! (V3000 `LINKNODE`, V2000 `M  LIN`) and repeat units (SRU S-groups; in
//! V2000 `M  STY`, `SAL`, `SBL`, `CRS`, `SCN` and `SMT`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const kekulize = @import("kekulize.zig");
const builder = @import("builder.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
const stereo = @import("stereo.zig");
const coord_stereo = @import("coord_stereo.zig");
const atrop = @import("atrop.zig");
const depict = @import("depict.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const Coord = mol_mod.Coord;
const Wedge = coord_stereo.Wedge;

pub const ParseError = error{
    /// The input is not a valid Molfile; see `Diagnostic` for the line.
    InvalidMolfile,
    /// A valid Molfile using a feature that is not implemented.
    UnsupportedMolfile,
} || Allocator.Error;

/// Optional error detail filled in when reading fails.
pub const Diagnostic = struct {
    /// Line number within the Molfile, starting at 1, for format errors.
    line: ?usize = null,
    /// Offending atom for chemistry errors, indexed as in the file with
    /// removed hydrogens not counted.
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

/// A bond of a V3000 file that may attach to any of several atoms
/// (`ENDPTS=(n a1 ... an) ATTACH=ANY`).
pub const VariableBond = struct {
    /// The bond as drawn, in `Raw.mol`.
    bond: BondIdx,
    /// The atoms it may attach to (atoms of `Raw.mol`).
    endpoints: []AtomIdx,
};

/// `LINKNODE min max nbonds a1 b1 [a2 b2]`: atom `a1` repeated `min` to
/// `max` times; `bonds[k]` is the bond (atom, neighbour) the repeats sit in.
pub const LinkNode = struct {
    min: u32,
    max: u32,
    bonds: [][2]AtomIdx,
};

pub const SruConnect = enum { head_to_tail, head_to_head, other };

/// A structural repeat unit S-group (`SRU`).
pub const Sru = struct {
    /// The S-group's number in the file.
    number: i32,
    /// The atoms of the repeat unit (atoms of `Raw.mol`).
    atoms: []AtomIdx,
    /// The crossing bonds (`XBONDS`), bonds of `Raw.mol`.
    bonds: []BondIdx,
    /// `XBCORR`: the crossing bonds in pairs that correspond (a ladder
    /// polymer), bonds of `Raw.mol`; empty when absent.
    xbcorr: []BondIdx,
    connect: SruConnect,
    /// The `LABEL` text (the repeat count), owned.
    label: []u8,
};

/// What a file says about molecules it describes in one drawing. Empty
/// for files without such features.
pub const Features = struct {
    variable_bonds: []VariableBond = &.{},
    link_nodes: []LinkNode = &.{},
    sru: []Sru = &.{},

    pub fn isEmpty(self: Features) bool {
        return self.variable_bonds.len == 0 and self.link_nodes.len == 0 and self.sru.len == 0;
    }

    pub fn deinit(self: *Features, allocator: Allocator) void {
        for (self.variable_bonds) |v| allocator.free(v.endpoints);
        allocator.free(self.variable_bonds);
        for (self.link_nodes) |l| allocator.free(l.bonds);
        allocator.free(self.link_nodes);
        for (self.sru) |u| {
            allocator.free(u.atoms);
            allocator.free(u.bonds);
            allocator.free(u.xbcorr);
            allocator.free(u.label);
        }
        allocator.free(self.sru);
        self.* = .{};
    }

    /// The features for `after`, a molecule made from `before` by removing
    /// atoms: `origin[i]` is the atom of `before` that atom `i` of `after`
    /// was. Bonds are found again by their atoms. Atoms that went leave the
    /// lists they were in; a variable bond, link node bond or crossing bond
    /// that went takes its feature with it.
    pub fn remap(self: Features, allocator: Allocator, before: *const Mol, after: *const Mol, origin: []const AtomIdx) Allocator.Error!Features {
        const none = std.math.maxInt(AtomIdx);
        const map = try allocator.alloc(AtomIdx, before.numAtoms());
        defer allocator.free(map);
        @memset(map, none);
        for (origin[0..after.numAtoms()], 0..) |o, i| map[o] = @intCast(i);
        const Bonds = struct {
            fn get(b: *const Mol, a: *const Mol, m: []const AtomIdx, bond: BondIdx) ?BondIdx {
                const rb = b.bonds.items[bond];
                if (m[rb.begin] == none or m[rb.end] == none) return null;
                return a.bondBetween(m[rb.begin], m[rb.end]);
            }
        };

        var out: Features = .{};
        errdefer out.deinit(allocator);
        var vars: std.ArrayList(VariableBond) = .empty;
        defer vars.deinit(allocator);
        var links: std.ArrayList(LinkNode) = .empty;
        defer links.deinit(allocator);
        var units: std.ArrayList(Sru) = .empty;
        defer units.deinit(allocator);
        errdefer {
            for (vars.items) |v| allocator.free(v.endpoints);
            for (links.items) |l| allocator.free(l.bonds);
            for (units.items) |u| {
                allocator.free(u.atoms);
                allocator.free(u.bonds);
                allocator.free(u.xbcorr);
                allocator.free(u.label);
            }
        }

        var atoms: std.ArrayList(AtomIdx) = .empty;
        defer atoms.deinit(allocator);
        for (self.variable_bonds) |v| {
            const bond = Bonds.get(before, after, map, v.bond) orelse continue;
            atoms.clearRetainingCapacity();
            for (v.endpoints) |e| if (map[e] != none) try atoms.append(allocator, map[e]);
            const endpoints = try allocator.dupe(AtomIdx, atoms.items);
            errdefer allocator.free(endpoints);
            try vars.append(allocator, .{ .bond = bond, .endpoints = endpoints });
        }
        next_link: for (self.link_nodes) |l| {
            const bonds = try allocator.dupe([2]AtomIdx, l.bonds);
            errdefer allocator.free(bonds);
            for (bonds) |*p| {
                if (map[p[0]] == none or map[p[1]] == none) {
                    allocator.free(bonds);
                    continue :next_link;
                }
                p.* = .{ map[p[0]], map[p[1]] };
            }
            try links.append(allocator, .{ .min = l.min, .max = l.max, .bonds = bonds });
        }
        var bond_list: std.ArrayList(BondIdx) = .empty;
        defer bond_list.deinit(allocator);
        next_unit: for (self.sru) |u| {
            atoms.clearRetainingCapacity();
            for (u.atoms) |x| if (map[x] != none) try atoms.append(allocator, map[x]);
            bond_list.clearRetainingCapacity();
            for (u.bonds) |b| try bond_list.append(allocator, Bonds.get(before, after, map, b) orelse continue :next_unit);
            const n_bonds = bond_list.items.len;
            for (u.xbcorr) |b| try bond_list.append(allocator, Bonds.get(before, after, map, b) orelse continue :next_unit);
            const unit_atoms = try allocator.dupe(AtomIdx, atoms.items);
            errdefer allocator.free(unit_atoms);
            const unit_bonds = try allocator.dupe(BondIdx, bond_list.items[0..n_bonds]);
            errdefer allocator.free(unit_bonds);
            const xbcorr = try allocator.dupe(BondIdx, bond_list.items[n_bonds..]);
            errdefer allocator.free(xbcorr);
            const label = try allocator.dupe(u8, u.label);
            errdefer allocator.free(label);
            try units.append(allocator, .{ .number = u.number, .atoms = unit_atoms, .bonds = unit_bonds, .xbcorr = xbcorr, .connect = u.connect, .label = label });
        }
        out.variable_bonds = try vars.toOwnedSlice(allocator);
        out.link_nodes = try links.toOwnedSlice(allocator);
        out.sru = try units.toOwnedSlice(allocator);
        return out;
    }
};

/// A Molfile as written: the bare graph and what the file says besides.
pub const Raw = struct {
    allocator: Allocator,
    mol: Mol,
    /// Stereo mark of each bond.
    wedges: []Wedge,
    /// First header line, a slice of the input.
    name: []const u8,
    /// The file's chiral flag: the wedges describe one enantiomer rather
    /// than relative configuration. Informational; zchem reads the drawn
    /// configuration either way.
    chiral_flag: bool,
    /// Length of the Molfile within the input, up to and including the
    /// `M  END` line. In an SD file the data fields follow.
    end: usize,
    /// Position variation, link nodes and repeat units; see `Features`.
    features: Features = .{},

    pub fn deinit(self: *Raw) void {
        self.mol.deinit();
        self.features.deinit(self.allocator);
        self.allocator.free(self.wedges);
        self.* = undefined;
    }
};

/// The S-groups of a V2000 block while it is read.
const V2000Sgroups = struct {
    const Entry = struct {
        index: i32,
        sru: bool,
        atoms: std.ArrayList(AtomIdx) = .empty,
        bonds: std.ArrayList(BondIdx) = .empty,
        xbcorr: std.ArrayList(BondIdx) = .empty,
        connect: SruConnect = .head_to_tail,
        label: []u8 = &.{},
    };
    items: std.ArrayList(Entry) = .empty,

    fn find(self: *V2000Sgroups, index: i32) ?*Entry {
        for (self.items.items) |*e| {
            if (e.index == index) return e;
        }
        return null;
    }

    fn deinit(self: *V2000Sgroups, allocator: Allocator) void {
        for (self.items.items) |*e| {
            e.atoms.deinit(allocator);
            e.bonds.deinit(allocator);
            e.xbcorr.deinit(allocator);
            allocator.free(e.label);
        }
        self.items.deinit(allocator);
    }
};

/// Sentinel in the valence field: no hydrogens at all.
const valence_zero = 15;

/// Per-atom data that only matters while the file is being read.
const Pending = struct {
    coords: std.ArrayList(Coord) = .empty,
    wedges: std.ArrayList(Wedge) = .empty,
    /// Total valence given in the file, 0 when absent.
    valences: std.ArrayList(u8) = .empty,

    fn deinit(self: *Pending, allocator: Allocator) void {
        self.coords.deinit(allocator);
        self.wedges.deinit(allocator);
        self.valences.deinit(allocator);
    }
};

const Parser = struct {
    allocator: Allocator,
    text: []const u8,
    pos: usize = 0,
    line_no: usize = 0,
    diag: ?*Diagnostic,
    mol: *Mol,
    pending: Pending = .{},
    /// Joined continuation lines of a V3000 entry.
    scratch: std.ArrayList(u8) = .empty,
    variable_bonds: std.ArrayList(VariableBond) = .empty,
    link_nodes: std.ArrayList(LinkNode) = .empty,
    sru: std.ArrayList(Sru) = .empty,
    /// `QueryFeatures.lenient`.
    lenient: bool = false,

    fn deinit(self: *Parser) void {
        self.pending.deinit(self.allocator);
        self.scratch.deinit(self.allocator);
        for (self.variable_bonds.items) |v| self.allocator.free(v.endpoints);
        self.variable_bonds.deinit(self.allocator);
        for (self.link_nodes.items) |l| self.allocator.free(l.bonds);
        self.link_nodes.deinit(self.allocator);
        for (self.sru.items) |u| {
            self.allocator.free(u.atoms);
            self.allocator.free(u.bonds);
            self.allocator.free(u.xbcorr);
            self.allocator.free(u.label);
        }
        self.sru.deinit(self.allocator);
    }

    /// Hands the features over; the parser no longer owns them.
    fn takeFeatures(self: *Parser) Allocator.Error!Features {
        const out: Features = .{
            .variable_bonds = try self.variable_bonds.toOwnedSlice(self.allocator),
            .link_nodes = try self.link_nodes.toOwnedSlice(self.allocator),
            .sru = try self.sru.toOwnedSlice(self.allocator),
        };
        return out;
    }

    fn fail(self: *Parser, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .line = self.line_no, .message = message };
        return error.InvalidMolfile;
    }

    fn unsupported(self: *Parser, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .line = self.line_no, .message = message };
        return error.UnsupportedMolfile;
    }

    fn nextLine(self: *Parser) ?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const rest = self.text[self.pos..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n');
        const line = if (nl) |n| rest[0..n] else rest;
        self.pos += if (nl) |n| n + 1 else rest.len;
        self.line_no += 1;
        return std.mem.trimEnd(u8, line, "\r");
    }

    fn expectLine(self: *Parser, what: []const u8) ParseError![]const u8 {
        return self.nextLine() orelse {
            self.line_no += 1;
            return self.fail(what);
        };
    }

    /// Fixed-width integer field; blank or missing counts as zero.
    fn intField(self: *Parser, line: []const u8, start: usize, len: usize) ParseError!i32 {
        const s = std.mem.trim(u8, column(line, start, len), " ");
        if (s.len == 0) return 0;
        return std.fmt.parseInt(i32, s, 10) catch self.fail("expected a number");
    }

    fn floatField(self: *Parser, line: []const u8, start: usize, len: usize) ParseError!f64 {
        const s = std.mem.trim(u8, column(line, start, len), " ");
        return parseCoord(s) orelse self.fail("invalid coordinate");
    }

    fn atomIndex(self: *Parser, number: i32) ParseError!AtomIdx {
        if (number < 1 or number > self.mol.numAtoms()) return self.fail("atom number out of range");
        return @intCast(number - 1);
    }

    fn addAtom(self: *Parser, atom: Atom, coord: Coord, total_valence: u8) ParseError!void {
        try self.pending.coords.append(self.allocator, coord);
        try self.pending.valences.append(self.allocator, total_valence);
        _ = try self.mol.addAtom(atom);
    }

    fn addBond(self: *Parser, a: AtomIdx, b: AtomIdx, bond_type: i32, wedge: Wedge) ParseError!void {
        const order: BondOrder = switch (bond_type) {
            1 => .single,
            2 => .double,
            3 => .triple,
            4 => .aromatic,
            5...8 => if (self.lenient) .zero else return self.unsupported("query bond type"),
            9 => .dative,
            10 => return self.unsupported("hydrogen bond"),
            else => return self.fail("invalid bond type"),
        };
        if (a == b) return self.fail("bond from an atom to itself");
        if (self.mol.bondBetween(a, b) != null) return self.fail("two bonds between the same atoms");
        _ = try self.mol.addBond(a, b, order);
        if (order == .aromatic) {
            self.mol.atoms.items[a].is_aromatic = true;
            self.mol.atoms.items[b].is_aromatic = true;
        }
        // The crossed-bond mark only exists for double bonds, wedges only
        // mean something on bonds that are drawn as one line.
        const kept: Wedge = if (wedge == .either and order != .single and order != .double) .none else wedge;
        try self.pending.wedges.append(self.allocator, kept);
    }

    fn atomFromSymbol(self: *Parser, raw_symbol: []const u8) ParseError!Atom {
        const symbol = std.mem.trim(u8, raw_symbol, " ");
        if (symbol.len == 0) return self.fail("missing atom symbol");
        if (std.mem.eql(u8, symbol, "D")) return .{ .atomic_num = 1, .isotope = 2 };
        if (std.mem.eql(u8, symbol, "T")) return .{ .atomic_num = 1, .isotope = 3 };
        if (std.mem.eql(u8, symbol, "*") or std.mem.eql(u8, symbol, "R#")) return .{ .atomic_num = 0 };
        if (symbol[0] == 'R') {
            var digits = true;
            for (symbol[1..]) |c| digits = digits and std.ascii.isDigit(c);
            if (digits) return .{ .atomic_num = 0 };
        }
        const queries = [_][]const u8{ "A", "AH", "Q", "QH", "X", "XH", "M", "MH", "L", "LP", "Pol", "Mod" };
        for (queries) |q| {
            if (std.mem.eql(u8, symbol, q)) {
                if (self.lenient) return .{ .atomic_num = 0, .no_implicit = true };
                return self.unsupported("query or pseudo atom");
            }
        }
        if (symbol[0] == '[' or symbol[0] == '"' or std.mem.startsWith(u8, symbol, "NOT")) {
            if (self.lenient) return .{ .atomic_num = 0, .no_implicit = true };
            return self.unsupported("atom list");
        }
        // Files in the wild write `CL` and `BR`.
        var buf: [2]u8 = undefined;
        if (symbol.len <= 2) {
            buf[0] = std.ascii.toUpper(symbol[0]);
            if (symbol.len == 2) buf[1] = std.ascii.toLower(symbol[1]);
            if (element.fromSymbol(buf[0..symbol.len])) |z| {
                if (z != 0) return .{ .atomic_num = z };
            }
        }
        return self.fail("unknown atom symbol");
    }

    fn setRadical(self: *Parser, atom: *Atom, code: i32) ParseError!void {
        atom.radical_electrons = switch (code) {
            0 => 0,
            // Singlet and triplet both have two unpaired-or-not electrons;
            // the molecule model does not tell them apart.
            1, 3 => 2,
            2 => 1,
            else => return self.fail("invalid radical value"),
        };
    }

    fn parseV2000(self: *Parser, n_atoms: usize, n_bonds: usize) ParseError!void {
        for (0..n_atoms) |_| {
            const line = try self.expectLine("file ends inside the atom block");
            if (line.len < 32) return self.fail("atom line too short");
            const coord = Coord{
                try self.floatField(line, 0, 10),
                try self.floatField(line, 10, 10),
                try self.floatField(line, 20, 10),
            };
            var atom = try self.atomFromSymbol(column(line, 31, 3));
            const mass_diff = try self.intField(line, 34, 2);
            if (mass_diff != 0) {
                const mass = @as(i32, element.get(atom.atomic_num).common_isotope) + mass_diff;
                atom.isotope = std.math.cast(u16, mass) orelse return self.fail("invalid mass difference");
            }
            switch (try self.intField(line, 36, 3)) {
                0 => {},
                1...3, 5...7 => |code| atom.formal_charge = @intCast(4 - code),
                4 => atom.radical_electrons = 1,
                else => return self.fail("invalid charge code"),
            }
            // H0: no hydrogens beyond the drawn ones. The other values of
            // this field are substructure query constraints.
            if (try self.intField(line, 42, 3) == 1) atom.no_implicit = true;
            const total_valence = try self.intField(line, 48, 3);
            if (total_valence < 0 or total_valence > valence_zero) return self.fail("invalid valence");
            const map = try self.intField(line, 60, 3);
            atom.atom_map = std.math.cast(u32, map) orelse return self.fail("invalid atom map number");
            try self.addAtom(atom, coord, @intCast(total_valence));
        }

        for (0..n_bonds) |_| {
            const line = try self.expectLine("file ends inside the bond block");
            if (line.len < 9) return self.fail("bond line too short");
            const a = try self.atomIndex(try self.intField(line, 0, 3));
            const b = try self.atomIndex(try self.intField(line, 3, 3));
            const wedge: Wedge = switch (try self.intField(line, 9, 3)) {
                1 => .up,
                6 => .down,
                3, 4 => .either,
                else => .none,
            };
            try self.addBond(a, b, try self.intField(line, 6, 3), wedge);
        }

        // The first charge or radical line replaces what the atom block said.
        var atom_block_charges = true;
        var sgroups: V2000Sgroups = .{};
        defer sgroups.deinit(self.allocator);
        while (true) {
            const line = try self.expectLine("missing M  END");
            if (std.mem.startsWith(u8, line, "M  END")) return self.finishV2000Sgroups(&sgroups);
            if (std.mem.startsWith(u8, line, "M  LIN")) {
                try self.v2000LinkNodes(line);
                continue;
            }
            if (try self.v2000Sgroup(line, &sgroups)) continue;
            if (std.mem.startsWith(u8, line, "M  ALS")) {
                if (!self.lenient) return self.unsupported("atom list");
                const idx = try self.atomIndex(try self.intField(line, 7, 3));
                self.mol.atoms.items[idx] = .{ .atomic_num = 0, .no_implicit = true };
                continue;
            }
            if (std.mem.startsWith(u8, line, "S  SKP")) {
                const n = try self.intField(line, 6, 3);
                for (0..@intCast(@max(n, 0))) |_| _ = self.nextLine();
                continue;
            }
            // Atom alias and group abbreviation: the text is on the next line.
            if (std.mem.startsWith(u8, line, "A  ") or std.mem.startsWith(u8, line, "G  ")) {
                _ = self.nextLine();
                continue;
            }
            const is_chg = std.mem.startsWith(u8, line, "M  CHG");
            const is_rad = std.mem.startsWith(u8, line, "M  RAD");
            const is_iso = std.mem.startsWith(u8, line, "M  ISO");
            if (!is_chg and !is_rad and !is_iso) continue;
            if ((is_chg or is_rad) and atom_block_charges) {
                atom_block_charges = false;
                for (self.mol.atoms.items) |*a| {
                    a.formal_charge = 0;
                    a.radical_electrons = 0;
                }
            }
            const n = try self.intField(line, 6, 3);
            if (n < 0 or n > 8) return self.fail("invalid entry count");
            for (0..@intCast(n)) |k| {
                const idx = try self.atomIndex(try self.intField(line, 9 + 8 * k, 4));
                const value = try self.intField(line, 13 + 8 * k, 4);
                const atom = &self.mol.atoms.items[idx];
                if (is_chg) {
                    atom.formal_charge = std.math.cast(i8, value) orelse return self.fail("charge out of range");
                } else if (is_rad) {
                    try self.setRadical(atom, value);
                } else {
                    atom.isotope = std.math.cast(u16, value) orelse return self.fail("invalid isotope");
                }
            }
        }
    }

    /// Content of the next V3000 line after the `M  V30 ` prefix, with
    /// continuation lines (trailing `-`) joined.
    fn v30Line(self: *Parser) ParseError![]const u8 {
        const prefix = "M  V30 ";
        self.scratch.clearRetainingCapacity();
        while (true) {
            const line = try self.expectLine("file ends inside the V3000 block");
            if (!std.mem.startsWith(u8, line, prefix)) return self.fail("expected a line starting with 'M  V30 '");
            const body = std.mem.trim(u8, line[prefix.len..], " ");
            if (body.len > 0 and body[body.len - 1] == '-') {
                try self.scratch.appendSlice(self.allocator, body[0 .. body.len - 1]);
                continue;
            }
            if (self.scratch.items.len == 0) return body;
            try self.scratch.appendSlice(self.allocator, body);
            return self.scratch.items;
        }
    }

    fn v30Int(self: *Parser, token: ?[]const u8) ParseError!i32 {
        const t = token orelse return self.fail("line too short");
        return std.fmt.parseInt(i32, t, 10) catch self.fail("expected a number");
    }

    fn v30Float(self: *Parser, token: ?[]const u8) ParseError!f64 {
        const t = token orelse return self.fail("line too short");
        return parseCoord(t) orelse self.fail("invalid coordinate");
    }

    fn v30Expect(self: *Parser, expected: []const u8) ParseError!void {
        const line = try self.v30Line();
        if (!std.ascii.eqlIgnoreCase(line, expected)) return self.fail("unexpected V3000 block");
    }

    fn parseV3000(self: *Parser) ParseError!bool {
        try self.v30Expect("BEGIN CTAB");
        var counts = V30Tokens{ .line = try self.v30Line() };
        const keyword = counts.next() orelse "";
        if (!std.ascii.eqlIgnoreCase(keyword, "COUNTS")) return self.fail("expected the COUNTS line");
        const n_atoms = try self.v30Int(counts.next());
        const n_bonds = try self.v30Int(counts.next());
        _ = counts.next();
        _ = counts.next();
        const chiral_flag = if (counts.next()) |t| std.mem.eql(u8, t, "1") else false;
        if (n_atoms < 0 or n_bonds < 0) return self.fail("negative count");

        // V3000 atom numbers need not be consecutive.
        var index: std.AutoHashMapUnmanaged(i32, AtomIdx) = .empty;
        defer index.deinit(self.allocator);

        if (n_atoms > 0) {
            try self.v30Expect("BEGIN ATOM");
            for (0..@intCast(n_atoms)) |i| {
                var tokens = V30Tokens{ .line = try self.v30Line() };
                const number = try self.v30Int(tokens.next());
                var atom = try self.atomFromSymbol(tokens.next() orelse return self.fail("line too short"));
                const coord = Coord{
                    try self.v30Float(tokens.next()),
                    try self.v30Float(tokens.next()),
                    try self.v30Float(tokens.next()),
                };
                const map = try self.v30Int(tokens.next());
                atom.atom_map = std.math.cast(u32, map) orelse return self.fail("invalid atom map number");
                var total_valence: u8 = 0;
                while (tokens.next()) |token| {
                    const eq = std.mem.indexOfScalar(u8, token, '=') orelse return self.fail("expected KEY=VALUE");
                    const key = token[0..eq];
                    const value = token[eq + 1 ..];
                    if (std.mem.eql(u8, key, "CHG")) {
                        atom.formal_charge = std.math.cast(i8, try self.v30Int(value)) orelse return self.fail("charge out of range");
                    } else if (std.mem.eql(u8, key, "RAD")) {
                        try self.setRadical(&atom, try self.v30Int(value));
                    } else if (std.mem.eql(u8, key, "MASS")) {
                        // Written as a mass number, sometimes as a real.
                        const mass = std.fmt.parseFloat(f64, value) catch return self.fail("invalid MASS");
                        if (!(mass >= 0 and mass < 65536)) return self.fail("invalid MASS");
                        atom.isotope = @intFromFloat(@floor(mass));
                    } else if (std.mem.eql(u8, key, "VAL")) {
                        const v = try self.v30Int(value);
                        if (v < -1 or v >= valence_zero) return self.fail("invalid valence");
                        total_valence = if (v == -1) valence_zero else @intCast(v);
                    } else if (std.mem.eql(u8, key, "HCOUNT")) {
                        if (try self.v30Int(value) == -1) atom.no_implicit = true;
                    } else if (std.mem.eql(u8, key, "RGROUPS") or std.mem.eql(u8, key, "ATTCHPT")) {
                        // Attachment bookkeeping on what is already a dummy
                        // or a plain atom; the graph is unaffected.
                    }
                }
                const entry = try index.getOrPut(self.allocator, number);
                if (entry.found_existing) return self.fail("duplicate atom number");
                entry.value_ptr.* = @intCast(i);
                try self.addAtom(atom, coord, total_valence);
            }
            try self.v30Expect("END ATOM");
        }

        var bond_index: std.AutoHashMapUnmanaged(i32, BondIdx) = .empty;
        defer bond_index.deinit(self.allocator);
        if (n_bonds > 0) {
            try self.v30Expect("BEGIN BOND");
            for (0..@intCast(n_bonds)) |_| {
                var tokens = V30Tokens{ .line = try self.v30Line() };
                const bond_number = try self.v30Int(tokens.next());
                const bond_type = try self.v30Int(tokens.next());
                const a = index.get(try self.v30Int(tokens.next())) orelse return self.fail("bond to an unknown atom");
                const b = index.get(try self.v30Int(tokens.next())) orelse return self.fail("bond to an unknown atom");
                var wedge: Wedge = .none;
                var endpoints: ?[]const u8 = null;
                var attach_any = false;
                while (tokens.next()) |token| {
                    if (std.mem.startsWith(u8, token, "CFG=")) {
                        wedge = switch (try self.v30Int(token[4..])) {
                            0 => .none,
                            1 => .up,
                            2 => .either,
                            3 => .down,
                            else => return self.fail("invalid bond CFG"),
                        };
                    } else if (std.ascii.startsWithIgnoreCase(token, "ENDPTS=")) {
                        endpoints = token["ENDPTS=".len..];
                    } else if (std.ascii.startsWithIgnoreCase(token, "ATTACH=")) {
                        attach_any = std.ascii.eqlIgnoreCase(token["ATTACH=".len..], "ANY");
                    }
                }
                try self.addBond(a, b, bond_type, wedge);
                const bond_idx: BondIdx = self.mol.numBonds() - 1;
                const entry = try bond_index.getOrPut(self.allocator, bond_number);
                if (entry.found_existing) return self.fail("duplicate bond number");
                entry.value_ptr.* = bond_idx;
                if (endpoints != null and attach_any) try self.variableBond(bond_idx, endpoints.?, &index);
            }
            try self.v30Expect("END BOND");
        }

        // Of S-groups, collections and 3D constraints only the stereo group
        // collections, link nodes and repeat units are interpreted.
        var in_collection = false;
        var in_sgroup = false;
        while (true) {
            const line = try self.v30Line();
            if (std.ascii.eqlIgnoreCase(line, "END CTAB")) break;
            if (std.ascii.eqlIgnoreCase(line, "BEGIN COLLECTION")) {
                in_collection = true;
            } else if (std.ascii.eqlIgnoreCase(line, "END COLLECTION")) {
                in_collection = false;
            } else if (std.ascii.eqlIgnoreCase(line, "BEGIN SGROUP")) {
                in_sgroup = true;
            } else if (std.ascii.eqlIgnoreCase(line, "END SGROUP")) {
                in_sgroup = false;
            } else if (in_collection) {
                try self.stereoCollection(line, &index);
            } else if (in_sgroup) {
                try self.sgroup(line, &index, &bond_index);
            } else if (std.ascii.startsWithIgnoreCase(line, "LINKNODE")) {
                try self.linkNode(line["LINKNODE".len..], &index);
            }
        }
        while (true) {
            const line = try self.expectLine("missing M  END");
            if (std.mem.startsWith(u8, line, "M  END")) return chiral_flag;
        }
    }

    /// `ENDPTS=(n a1 ... an)` of a bond with `ATTACH=ANY`.
    fn variableBond(self: *Parser, bond: BondIdx, text: []const u8, index: *const std.AutoHashMapUnmanaged(i32, AtomIdx)) ParseError!void {
        if (text.len < 3 or text[0] != '(' or text[text.len - 1] != ')') return self.fail("invalid ENDPTS");
        var list = std.mem.tokenizeScalar(u8, text[1 .. text.len - 1], ' ');
        const count = try self.v30Int(list.next());
        var atoms: std.ArrayList(AtomIdx) = .empty;
        errdefer atoms.deinit(self.allocator);
        while (list.next()) |t| {
            const a = index.get(try self.v30Int(t)) orelse return self.fail("ENDPTS with an unknown atom");
            try atoms.append(self.allocator, a);
        }
        if (count < 1 or atoms.items.len != count) return self.fail("wrong number of atoms in ENDPTS");
        const owned = try atoms.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned);
        try self.variable_bonds.append(self.allocator, .{ .bond = bond, .endpoints = owned });
    }

    /// `M  LINnn3 aaaa rrrr bbbb cccc ...`: atom `a` repeated 1 to `r`
    /// times between its neighbours `b` and `c` (RDKit's
    /// `ParseLinkNodeLine`; without `c`, one bond).
    fn v2000LinkNodes(self: *Parser, line: []const u8) ParseError!void {
        const n = try self.intField(line, 6, 3);
        if (n < 0) return self.fail("invalid M  LIN entry count");
        for (0..@intCast(n)) |k| {
            const at = 9 + 16 * k;
            if (line.len < at + 8) return self.fail("M  LIN line too short");
            const atom = try self.atomIndex(try self.intField(line, at, 4));
            const repeats = try self.intField(line, at + 4, 4);
            if (repeats < 2) return self.fail("M  LIN repeat count must be at least 2");
            const b = try self.intField(line, at + 8, 4);
            const c = try self.intField(line, at + 12, 4);
            if (b == 0) return self.fail("M  LIN without a substituent");
            var bonds: std.ArrayList([2]AtomIdx) = .empty;
            errdefer bonds.deinit(self.allocator);
            try bonds.append(self.allocator, .{ atom, try self.atomIndex(b) });
            if (c != 0) try bonds.append(self.allocator, .{ atom, try self.atomIndex(c) });
            const owned = try bonds.toOwnedSlice(self.allocator);
            errdefer self.allocator.free(owned);
            try self.link_nodes.append(self.allocator, .{ .min = 1, .max = @intCast(repeats), .bonds = owned });
        }
    }

    /// The S-group lines of a V2000 block that describe repeat units
    /// (`STY`, `SAL`, `SBL`, `CRS`, `SCN`, `SMT`); false for other lines.
    fn v2000Sgroup(self: *Parser, line: []const u8, sgroups: *V2000Sgroups) ParseError!bool {
        if (line.len < 6 or !std.mem.startsWith(u8, line, "M  ")) return false;
        const tag = line[3..6];
        const kinds = [_][]const u8{ "STY", "SAL", "SBL", "CRS", "SCN", "SMT" };
        for (kinds) |k| {
            if (std.mem.eql(u8, tag, k)) break;
        } else return false;
        const a = self.allocator;
        var tokens = std.mem.tokenizeAny(u8, line[6..], " \r");
        if (std.mem.eql(u8, tag, "STY")) {
            const n = try self.v30Int(tokens.next());
            for (0..@intCast(@max(n, 0))) |_| {
                const index = try self.v30Int(tokens.next());
                const kind = tokens.next() orelse return self.fail("M  STY line too short");
                try sgroups.items.append(a, .{ .index = index, .sru = std.mem.eql(u8, kind, "SRU") });
            }
        } else if (std.mem.eql(u8, tag, "SCN")) {
            const n = try self.v30Int(tokens.next());
            for (0..@intCast(@max(n, 0))) |_| {
                const index = try self.v30Int(tokens.next());
                const value = tokens.next() orelse return self.fail("M  SCN line too short");
                const g = sgroups.find(index) orelse continue;
                g.connect = if (std.ascii.eqlIgnoreCase(value, "HT")) .head_to_tail else if (std.ascii.eqlIgnoreCase(value, "HH")) .head_to_head else .other;
            }
        } else if (std.mem.eql(u8, tag, "SMT")) {
            const g = sgroups.find(try self.v30Int(tokens.next())) orelse return true;
            const label = if (line.len > 11) std.mem.trimEnd(u8, line[11..], " \r") else "";
            a.free(g.label);
            g.label = &.{};
            g.label = try a.dupe(u8, label);
        } else {
            const g = sgroups.find(try self.v30Int(tokens.next())) orelse return true;
            const n = try self.v30Int(tokens.next());
            for (0..@intCast(@max(n, 0))) |_| {
                const number = try self.v30Int(tokens.next());
                if (std.mem.eql(u8, tag, "SAL")) {
                    try g.atoms.append(a, try self.atomIndex(number));
                } else {
                    if (number < 1 or number > self.mol.numBonds()) return self.fail("S-group with an unknown bond");
                    const list = if (std.mem.eql(u8, tag, "SBL")) &g.bonds else &g.xbcorr;
                    try list.append(a, @intCast(number - 1));
                }
            }
        }
        return true;
    }

    /// Keeps the repeat units of a V2000 block, in S-group order.
    fn finishV2000Sgroups(self: *Parser, sgroups: *V2000Sgroups) ParseError!void {
        const lt = struct {
            fn f(_: void, x: V2000Sgroups.Entry, y: V2000Sgroups.Entry) bool {
                return x.index < y.index;
            }
        }.f;
        std.mem.sort(V2000Sgroups.Entry, sgroups.items.items, {}, lt);
        const a = self.allocator;
        for (sgroups.items.items) |*g| {
            if (!g.sru) continue;
            try self.sru.ensureUnusedCapacity(a, 1);
            const atoms = try g.atoms.toOwnedSlice(a);
            errdefer a.free(atoms);
            const bonds = try g.bonds.toOwnedSlice(a);
            errdefer a.free(bonds);
            const xbcorr = try g.xbcorr.toOwnedSlice(a);
            errdefer a.free(xbcorr);
            const label = if (g.label.len > 0) g.label else try a.alloc(u8, 0);
            g.label = &.{};
            self.sru.appendAssumeCapacity(.{
                .number = g.index,
                .atoms = atoms,
                .bonds = bonds,
                .xbcorr = xbcorr,
                .connect = g.connect,
                .label = label,
            });
        }
    }

    /// `LINKNODE min max nbonds a1 b1 [a2 b2]` (the text after the keyword).
    fn linkNode(self: *Parser, text: []const u8, index: *const std.AutoHashMapUnmanaged(i32, AtomIdx)) ParseError!void {
        var tokens = std.mem.tokenizeScalar(u8, text, ' ');
        const min = try self.v30Int(tokens.next());
        const max = try self.v30Int(tokens.next());
        const n_bonds = try self.v30Int(tokens.next());
        if (min < 1 or max < min or n_bonds < 1) return self.fail("invalid LINKNODE");
        var bonds: std.ArrayList([2]AtomIdx) = .empty;
        errdefer bonds.deinit(self.allocator);
        for (0..@intCast(n_bonds)) |_| {
            const a = index.get(try self.v30Int(tokens.next())) orelse return self.fail("LINKNODE with an unknown atom");
            const b = index.get(try self.v30Int(tokens.next())) orelse return self.fail("LINKNODE with an unknown atom");
            try bonds.append(self.allocator, .{ a, b });
        }
        const owned = try bonds.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned);
        try self.link_nodes.append(self.allocator, .{ .min = @intCast(min), .max = @intCast(max), .bonds = owned });
    }

    /// `index TYPE extindex ...` of the S-group block; only `SRU` is kept.
    fn sgroup(
        self: *Parser,
        line: []const u8,
        index: *const std.AutoHashMapUnmanaged(i32, AtomIdx),
        bond_index: *const std.AutoHashMapUnmanaged(i32, BondIdx),
    ) ParseError!void {
        var tokens = V30Tokens{ .line = line };
        const number = try self.v30Int(tokens.next());
        const kind = tokens.next() orelse return self.fail("line too short");
        if (!std.ascii.eqlIgnoreCase(kind, "SRU")) return;
        _ = tokens.next();
        var atoms: std.ArrayList(AtomIdx) = .empty;
        errdefer atoms.deinit(self.allocator);
        var bonds: std.ArrayList(BondIdx) = .empty;
        errdefer bonds.deinit(self.allocator);
        var xbcorr: std.ArrayList(BondIdx) = .empty;
        errdefer xbcorr.deinit(self.allocator);
        var connect: SruConnect = .head_to_tail;
        var label: []const u8 = "";
        while (tokens.next()) |token| {
            const eq = std.mem.indexOfScalar(u8, token, '=') orelse continue;
            const key = token[0..eq];
            const value = token[eq + 1 ..];
            if (std.ascii.eqlIgnoreCase(key, "ATOMS")) {
                var it = try self.numberList(value);
                while (it.next()) |t| {
                    try atoms.append(self.allocator, index.get(try self.v30Int(t)) orelse return self.fail("S-group with an unknown atom"));
                }
            } else if (std.ascii.eqlIgnoreCase(key, "XBONDS")) {
                var it = try self.numberList(value);
                while (it.next()) |t| {
                    try bonds.append(self.allocator, bond_index.get(try self.v30Int(t)) orelse return self.fail("S-group with an unknown bond"));
                }
            } else if (std.ascii.eqlIgnoreCase(key, "XBCORR")) {
                var it = try self.numberList(value);
                while (it.next()) |t| {
                    try xbcorr.append(self.allocator, bond_index.get(try self.v30Int(t)) orelse return self.fail("S-group with an unknown bond"));
                }
            } else if (std.ascii.eqlIgnoreCase(key, "CONNECT")) {
                connect = if (std.ascii.eqlIgnoreCase(value, "HT")) .head_to_tail else if (std.ascii.eqlIgnoreCase(value, "HH")) .head_to_head else .other;
            } else if (std.ascii.eqlIgnoreCase(key, "LABEL")) {
                label = std.mem.trim(u8, value, "\"");
            }
        }
        const owned_label = try self.allocator.dupe(u8, label);
        errdefer self.allocator.free(owned_label);
        const owned_atoms = try atoms.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_atoms);
        const owned_bonds = try bonds.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_bonds);
        const owned_xbcorr = try xbcorr.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_xbcorr);
        try self.sru.append(self.allocator, .{
            .number = number,
            .atoms = owned_atoms,
            .bonds = owned_bonds,
            .xbcorr = owned_xbcorr,
            .connect = connect,
            .label = owned_label,
        });
    }

    /// The numbers of `(n a1 ... an)`, without the count.
    fn numberList(self: *Parser, text: []const u8) ParseError!std.mem.TokenIterator(u8, .scalar) {
        if (text.len < 2 or text[0] != '(' or text[text.len - 1] != ')') return self.fail("invalid list");
        var it = std.mem.tokenizeScalar(u8, text[1 .. text.len - 1], ' ');
        _ = try self.v30Int(it.next());
        return it;
    }

    /// Reads one collection entry; `MDLV30/STEABS`, `STERELn` and `STERACn`
    /// become stereo groups, other collections are passed over.
    fn stereoCollection(self: *Parser, line: []const u8, index: *const std.AutoHashMapUnmanaged(i32, AtomIdx)) ParseError!void {
        var tokens = V30Tokens{ .line = line };
        const name = tokens.next() orelse return;
        const prefix = "MDLV30/";
        if (!std.ascii.startsWithIgnoreCase(name, prefix)) return;
        const what = name[prefix.len..];
        var kind: mol_mod.StereoGroupKind = undefined;
        var id: u32 = 0;
        if (std.ascii.eqlIgnoreCase(what, "STEABS")) {
            kind = .absolute;
        } else if (what.len > 6 and (std.ascii.startsWithIgnoreCase(what, "STEREL") or std.ascii.startsWithIgnoreCase(what, "STERAC"))) {
            kind = if (std.ascii.startsWithIgnoreCase(what, "STEREL")) .@"or" else .@"and";
            id = std.fmt.parseInt(u32, what[6..], 10) catch return self.fail("invalid stereo group number");
        } else return;
        var atoms: std.ArrayList(AtomIdx) = .empty;
        defer atoms.deinit(self.allocator);
        while (tokens.next()) |token| {
            if (!std.ascii.startsWithIgnoreCase(token, "ATOMS=(") or token[token.len - 1] != ')') continue;
            var list = std.mem.tokenizeScalar(u8, token["ATOMS=(".len .. token.len - 1], ' ');
            const count = try self.v30Int(list.next());
            var seen: usize = 0;
            while (list.next()) |t| : (seen += 1) {
                const a = index.get(try self.v30Int(t)) orelse return self.fail("stereo group with an unknown atom");
                if (self.mol.stereoGroupOf(a) != null or std.mem.indexOfScalar(AtomIdx, atoms.items, a) != null) {
                    return self.fail("atom in more than one stereo group");
                }
                try atoms.append(self.allocator, a);
            }
            if (seen != count) return self.fail("wrong number of atoms in a stereo group");
        }
        if (atoms.items.len == 0) return;
        // Entries of the same kind and number form one group.
        for (self.mol.stereo_groups.items) |*g| {
            if (g.kind != kind or g.id != id) continue;
            const merged = try self.allocator.alloc(AtomIdx, g.atoms.len + atoms.items.len);
            @memcpy(merged[0..g.atoms.len], g.atoms);
            @memcpy(merged[g.atoms.len..], atoms.items);
            self.allocator.free(g.atoms);
            g.atoms = merged;
            return;
        }
        try self.mol.addStereoGroup(kind, id, atoms.items);
    }

    /// Turns the valence fields into hydrogen counts.
    fn applyValences(self: *Parser) void {
        for (self.pending.valences.items, 0..) |total, i| {
            if (total == 0) continue;
            const idx: AtomIdx = @intCast(i);
            const atom = &self.mol.atoms.items[idx];
            atom.no_implicit = true;
            if (total == valence_zero) continue;
            const drawn = valence.calcExplicit(self.mol, idx, false) catch continue;
            // A valence below what is drawn cannot be honoured; the bonds win.
            if (drawn < total) atom.explicit_hs = @intCast(total - @as(u8, @intCast(@max(drawn, 0))));
        }
    }
};

/// Splits a V3000 line into tokens at spaces, keeping quoted strings and
/// parenthesized or bracketed lists together.
const V30Tokens = struct {
    line: []const u8,
    pos: usize = 0,

    fn next(self: *V30Tokens) ?[]const u8 {
        while (self.pos < self.line.len and self.line[self.pos] == ' ') self.pos += 1;
        if (self.pos >= self.line.len) return null;
        const start = self.pos;
        var depth: usize = 0;
        var quoted = false;
        while (self.pos < self.line.len) : (self.pos += 1) {
            const c = self.line[self.pos];
            if (c == '"') {
                quoted = !quoted;
            } else if (quoted) {
                continue;
            } else if (c == '(' or c == '[') {
                depth += 1;
            } else if (c == ')' or c == ']') {
                depth -|= 1;
            } else if (c == ' ' and depth == 0) {
                break;
            }
        }
        return self.line[start..self.pos];
    }
};

/// The part of `line` in the given columns; shorter lines give what is there.
fn column(line: []const u8, start: usize, len: usize) []const u8 {
    if (start >= line.len) return "";
    return line[start..@min(line.len, start + len)];
}

fn parseCoord(s: []const u8) ?f64 {
    const value = std.fmt.parseFloat(f64, s) catch return null;
    return if (std.math.isFinite(value)) value else null;
}

/// Parses a Molfile into the graph as written, without any perception.
pub fn parseRaw(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Raw {
    return parseRawWith(allocator, text, diag, .reject);
}

/// `parseRaw` with a choice of what to do with query features.
pub fn parseRawWith(allocator: Allocator, text: []const u8, diag: ?*Diagnostic, query_features: QueryFeatures) ParseError!Raw {
    var mol = Mol.init(allocator);
    errdefer mol.deinit();
    var p = Parser{ .allocator = allocator, .text = text, .diag = diag, .mol = &mol, .lenient = query_features == .lenient };
    defer p.deinit();

    const name = std.mem.trim(u8, try p.expectLine("empty input"), " ");
    const info = try p.expectLine("missing header");
    _ = try p.expectLine("missing header");
    const counts = try p.expectLine("missing counts line");

    var chiral_flag = false;
    if (std.mem.indexOf(u8, counts, "V3000") != null) {
        chiral_flag = try p.parseV3000();
    } else {
        if (counts.len < 6) return p.fail("counts line too short");
        const n_atoms = try p.intField(counts, 0, 3);
        const n_bonds = try p.intField(counts, 3, 3);
        if (n_atoms < 0 or n_bonds < 0) return p.fail("negative count");
        chiral_flag = try p.intField(counts, 12, 3) == 1;
        try p.parseV2000(@intCast(n_atoms), @intCast(n_bonds));
    }
    p.applyValences();

    // The header's dimension code is a hint; the coordinates decide. With
    // every z at zero the file is a drawing unless it says 3D and has no
    // wedges that would only make sense in a drawing.
    var nonzero_z = false;
    for (p.pending.coords.items) |c| nonzero_z = nonzero_z or c[2] != 0;
    var has_wedges = false;
    for (p.pending.wedges.items) |w| has_wedges = has_wedges or w == .up or w == .down;
    const marked_3d = std.mem.eql(u8, column(info, 20, 2), "3D");
    try mol.setCoords(p.pending.coords.items, nonzero_z or (marked_3d and !has_wedges));

    const wedges = try p.pending.wedges.toOwnedSlice(allocator);
    errdefer allocator.free(wedges);
    return .{
        .allocator = allocator,
        .mol = mol,
        .wedges = wedges,
        .name = name,
        .chiral_flag = chiral_flag,
        .end = p.pos,
        .features = try p.takeFeatures(),
    };
}

/// What the molecule reader does with query features.
pub const QueryFeatures = enum {
    /// `error.UnsupportedMolfile`.
    reject,
    /// Generic atoms (`A`, `Q`, `X`, `M`, ...) and atom lists become dummy
    /// atoms without hydrogens and query bonds (types 5 to 8) bonds of order
    /// zero; query properties are ignored. For SD files with a few query
    /// atoms; RDKit's molecule reader keeps them as query atoms, which its
    /// SMILES writer also writes as `*`.
    lenient,
};

pub const ParseOptions = struct {
    query_features: QueryFeatures = .reject,
    /// Perceive stereo from the coordinates, check valences and perceive
    /// aromaticity. Without it the molecule is the bare graph as written,
    /// with coordinates but without any stereo.
    sanitize: bool = true,
    /// Fold ordinary explicit hydrogen atoms into hydrogen counts.
    remove_hs: bool = true,
    /// See `sanitize.Options.lenient`.
    lenient: bool = false,
    diagnostic: ?*Diagnostic = null,
};

pub const Error = ParseError || sanitize_mod.SanitizeError;

/// Runs perception on a freshly parsed Molfile; see `builder.perceive`.
pub fn perceive(allocator: Allocator, raw: *Raw, options: ParseOptions) sanitize_mod.SanitizeError!void {
    if (!options.sanitize) return;
    var atom: ?AtomIdx = null;
    var message: []const u8 = "";
    builder.perceive(allocator, &raw.mol, .{
        .remove_hs = options.remove_hs,
        .lenient = options.lenient,
        .wedges = raw.wedges,
        .atom = &atom,
        .message = &message,
    }) catch |err| {
        if (options.diagnostic) |d| d.* = .{ .atom = atom, .message = message };
        return err;
    };
}

/// `perceive`, with `raw.features` renumbered for the molecule it leaves
/// (hydrogens removed; see `Features.remap`).
pub fn perceiveWithFeatures(allocator: Allocator, raw: *Raw, options: ParseOptions) sanitize_mod.SanitizeError!void {
    if (raw.features.isEmpty() or !options.sanitize) return perceive(allocator, raw, options);
    var before = try raw.mol.clone(allocator);
    defer before.deinit();
    const origin = try allocator.alloc(AtomIdx, raw.mol.numAtoms());
    defer allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    var atom: ?AtomIdx = null;
    var message: []const u8 = "";
    builder.perceive(allocator, &raw.mol, .{
        .remove_hs = options.remove_hs,
        .lenient = options.lenient,
        .wedges = raw.wedges,
        .origin = origin,
        .atom = &atom,
        .message = &message,
    }) catch |err| {
        if (options.diagnostic) |d| d.* = .{ .atom = atom, .message = message };
        return err;
    };
    const features = try raw.features.remap(allocator, &before, &raw.mol, origin);
    raw.features.deinit(allocator);
    raw.features = features;
}

/// Parses a Molfile into a molecule owned by `allocator`.
pub fn parse(allocator: Allocator, text: []const u8, options: ParseOptions) Error!Mol {
    var raw = try parseRawWith(allocator, text, options.diagnostic, options.query_features);
    errdefer raw.mol.deinit();
    defer allocator.free(raw.wedges);
    defer raw.features.deinit(allocator);
    try perceive(allocator, &raw, options);
    return raw.mol;
}

pub const WriteOptions = struct {
    /// First header line. Line breaks are replaced by spaces.
    name: []const u8 = "",
    /// Write V3000 even when the molecule fits into V2000.
    force_v3000: bool = false,
    /// Draw a molecule that has no coordinates (`depict.compute2DCoords`)
    /// so that its stereo can be written. The molecule itself is left
    /// without coordinates. When off, such a molecule is written with all
    /// atoms at the origin and without stereo.
    generate_coords: bool = true,
    /// Receives what the written block does not show.
    diagnostic: ?*WriteDiagnostic = null,
};

/// Stereo the written block fails to express.
pub const WriteDiagnostic = struct {
    /// Chiral centres left without a wedge: no single bond could carry one
    /// in the drawing, or the molecule was written without coordinates.
    undrawn_centres: usize = 0,
    /// Stereo double bonds whose geometry a generated drawing does not
    /// show, or all of them when the molecule was written without
    /// coordinates.
    undrawn_double_bonds: usize = 0,
};

pub const WriteError = error{
    /// The molecule has a bond the format cannot express (zero order or
    /// quadruple).
    UnsupportedBondOrder,
} || Allocator.Error;

/// What is written for one atom besides element and position.
const AtomRecord = struct {
    /// Value for the valence field: 0 to leave it out, `valence_zero` for
    /// "no hydrogens".
    total_valence: u8 = 0,
    /// Radical code: 0 none, 2 doublet, 3 triplet.
    radical: u8 = 0,
};

fn bondCode(order: BondOrder) WriteError!u8 {
    return switch (order) {
        .single => 1,
        .double => 2,
        .triple => 3,
        .aromatic => 4,
        .dative => 9,
        .zero, .quadruple => error.UnsupportedBondOrder,
    };
}

fn atomSymbol(atom: Atom) []const u8 {
    return if (atom.atomic_num == 0) "R" else atom.symbol();
}

/// Decides, for each atom, whether the reader would arrive at the same
/// hydrogen count from the bonds alone, and if not, which valence to write.
fn atomRecords(allocator: Allocator, kekule: *Mol) Allocator.Error![]AtomRecord {
    const records = try allocator.alloc(AtomRecord, kekule.numAtoms());
    for (records, 0..) |*rec, i| {
        const idx: AtomIdx = @intCast(i);
        const atom = &kekule.atoms.items[idx];
        const saved = atom.*;
        defer atom.* = saved;
        const total_hs = saved.totalHs();
        rec.* = .{
            .radical = switch (saved.radical_electrons) {
                1 => 2,
                2 => 3,
                // More unpaired electrons than the format has a code for; they
                // follow from the valence field when the file is read.
                else => 0,
            },
        };

        // The atom as a reader sees it before any valence field.
        atom.explicit_hs = 0;
        atom.no_implicit = false;
        if (rec.radical == 0) atom.radical_electrons = 0;
        const drawn = valence.calcExplicit(kekule, idx, false) catch 0;
        const implied = valence.calcImplicit(kekule, idx, drawn, false) catch 0;
        const total = @as(u32, @intCast(@max(drawn, 0))) + total_hs;
        // Besides the cases where the count would come out wrong, state the
        // valence where the atom was given one and it is unusual (a metal,
        // a bridging hydride): other readers reject or reinterpret such
        // atoms otherwise.
        const unusual = saved.no_implicit and saved.atomic_num != 0 and
            total != @max(valence.defaultValenceOf(saved), 0);
        if (implied == total_hs and !unusual) continue;
        rec.total_valence = if (total == 0 or total >= valence_zero) valence_zero else @intCast(total);
    }
    return records;
}

/// Marks unmarked double bonds whose drawn geometry a reader would take for
/// a definite cis or trans.
pub fn markUnspecifiedDoubleBonds(allocator: Allocator, mol: *const Mol, wedges: []Wedge) Allocator.Error!void {
    var trial = try mol.clone(allocator);
    defer trial.deinit();
    valence.update(&trial, false, null) catch return;
    if (!coord_stereo.fillBondStereoFromCoords(&trial)) return;
    // Clean-up tells real stereo bonds from those whose geometry cannot
    // matter (equal substituents, small rings).
    try stereo.cleanup(allocator, &trial);
    for (mol.bonds.items, trial.bonds.items, wedges) |b, t, *w| {
        if (b.stereo == .none and t.stereo != .none) w.* = .either;
    }
}

fn fitsFixedCoord(value: f64) bool {
    return value > -9999.99995 and value < 99999.99995;
}

fn printProperty(w: *std.Io.Writer, tag: []const u8, entries: []const [2]i32) std.Io.Writer.Error!void {
    var i: usize = 0;
    while (i < entries.len) : (i += 8) {
        const chunk = entries[i..@min(entries.len, i + 8)];
        try w.print("M  {s}{d:>3}", .{ tag, chunk.len });
        for (chunk) |e| {
            // Formatted separately: a width on a signed integer adds a '+'.
            var buf: [12]u8 = undefined;
            const value = std.fmt.bufPrint(&buf, "{d}", .{e[1]}) catch unreachable;
            try w.print("{d:>4}{s:>4}", .{ @as(u32, @intCast(e[0])), value });
        }
        try w.writeByte('\n');
    }
}

/// Writes a molecule as a Molfile. The caller owns the returned text.
///
/// Aromatic rings are written as alternating single and double bonds. V2000
/// is used unless the molecule does not fit (more than 999 atoms or bonds,
/// dative bonds, coordinates or atom-map numbers too wide for the columns).
///
/// Stereo: cis/trans geometry is in the coordinates, and unmarked double
/// bonds that would be read as stereo are flagged "either". Tetrahedral
/// centres are written as wedge bonds when the molecule has 2D coordinates;
/// with 3D coordinates the geometry itself carries them. A molecule without
/// coordinates is drawn first (`WriteOptions.generate_coords`); with that
/// turned off it is written with all positions at zero, and its stereo
/// cannot be expressed in this format: only the chiral flag says there was
/// some. `WriteOptions.diagnostic` reports stereo that was not written.
pub fn write(allocator: Allocator, given: *Mol, options: WriteOptions) WriteError![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var lost: WriteDiagnostic = .{};
    var mol = given;
    if (given.coords == null and options.generate_coords and given.numAtoms() > 0) {
        const drawn = try arena.create(Mol);
        drawn.* = try given.clone(arena);
        lost.undrawn_double_bonds = (try depict.compute2DCoords(arena, drawn, .{})).undrawn_double_bonds;
        mol = drawn;
    }
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();

    var kekule = try mol.clone(arena);
    valence.update(&kekule, false, null) catch {};
    var has_aromatic = false;
    for (kekule.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        const info = try kekule.ringInfo();
        kekulize.kekulize(arena, &kekule, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // An unsanitized molecule may have aromatic bonds no Kekule
            // structure fits; those stay bond type 4.
            error.CannotKekulize, error.AromaticOutsideRing => {
                kekule = try mol.clone(arena);
            },
        };
        valence.update(&kekule, false, null) catch {};
    }
    const records = try atomRecords(arena, &kekule);

    const wedges = try arena.alloc(Wedge, n_bonds);
    @memset(wedges, .none);
    const reversed = try arena.alloc(bool, n_bonds);
    @memset(reversed, false);
    var chiral = false;
    for (mol.atoms.items) |a| chiral = chiral or a.chiral_tag != .none;
    if (mol.coords != null) {
        if (chiral and !mol.coords_3d) lost.undrawn_centres = try coord_stereo.wedgesFromChiralTags(mol, wedges, reversed);
        // Atropisomers: a wedge next to the bond, in 3D as a marker only.
        // Chosen on the Kekule structure written, so that it sits on a
        // single bond.
        if (atrop.hasAny(mol)) lost.undrawn_centres += coord_stereo.wedgesFromAtropisomers(&kekule, wedges, reversed, true, null);
        try markUnspecifiedDoubleBonds(arena, mol, wedges);
    } else {
        for (mol.atoms.items) |a| lost.undrawn_centres += @intFromBool(a.chiral_tag != .none);
        for (mol.bonds.items) |b| lost.undrawn_double_bonds += @intFromBool(b.stereo != .none);
    }
    if (options.diagnostic) |d| d.* = lost;

    // Stereo groups exist only in V3000.
    var v3000 = options.force_v3000 or n_atoms > 999 or n_bonds > 999 or mol.stereo_groups.items.len != 0;
    for (kekule.bonds.items) |b| {
        _ = try bondCode(b.order);
        v3000 = v3000 or b.order == .dative;
    }
    // An `M  ISO` entry has four columns for the mass number.
    for (mol.atoms.items) |a| v3000 = v3000 or a.atom_map > 999 or a.isotope > 9999;
    if (mol.coords) |coords| {
        for (coords) |c| {
            for (c) |x| v3000 = v3000 or !fitsFixedCoord(x);
        }
    }

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    const origin: Coord = .{ 0, 0, 0 };
    const dim = if (mol.coords_3d) "3D" else "2D";
    const chiral_flag: u8 = @intFromBool(chiral);
    writeBody(w, .{
        .mol = mol,
        .kekule = &kekule,
        .records = records,
        .wedges = wedges,
        .reversed = reversed,
        .name = options.name,
        .dim = dim,
        .chiral_flag = chiral_flag,
        .origin = origin,
        .v3000 = v3000,
    }) catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

const Body = struct {
    mol: *const Mol,
    kekule: *const Mol,
    records: []const AtomRecord,
    wedges: []const Wedge,
    reversed: []const bool,
    name: []const u8,
    dim: []const u8,
    chiral_flag: u8,
    origin: Coord,
    v3000: bool,

    fn coord(self: Body, i: usize) Coord {
        const c = if (self.mol.coords) |coords| coords[i] else self.origin;
        // Adding zero turns -0.0 into 0.0, which would print as "-0.0000".
        return .{ c[0] + 0.0, c[1] + 0.0, c[2] + 0.0 };
    }
};

/// Writes the stereo groups as `MDLV30/STEABS`, `STERELn` and `STERACn`
/// collections, numbered per kind in the order of each group's lowest atom
/// (absolute groups merged into one), as RDKit writes them.
fn writeStereoCollections(w: *std.Io.Writer, mol: *const Mol) std.Io.Writer.Error!void {
    const groups = mol.stereo_groups.items;
    if (groups.len == 0) return;
    try w.writeAll("M  V30 BEGIN COLLECTION\n");
    var n_abs: usize = 0;
    for (groups) |g| {
        if (g.kind == .absolute) n_abs += g.atoms.len;
    }
    if (n_abs > 0) {
        var line: V30LineWriter = .{ .w = w };
        try line.add("MDLV30/STEABS");
        try line.print("ATOMS=({d}", .{n_abs});
        // Ascending over the merged groups.
        var last: ?AtomIdx = null;
        while (true) {
            var next: ?AtomIdx = null;
            for (groups) |g| {
                if (g.kind != .absolute) continue;
                for (g.atoms) |a| {
                    if ((last == null or a > last.?) and (next == null or a < next.?)) next = a;
                }
            }
            const a = next orelse break;
            try line.print("{d}", .{a + 1});
            last = a;
        }
        try line.finishList();
    }
    for ([_]mol_mod.StereoGroupKind{ .@"or", .@"and" }) |kind| {
        var number: usize = 0;
        var last_min: ?AtomIdx = null;
        while (true) {
            // Groups of this kind by their lowest atom.
            var pick: ?mol_mod.StereoGroup = null;
            var pick_min: AtomIdx = 0;
            for (groups) |g| {
                if (g.kind != kind) continue;
                const lo = std.mem.min(AtomIdx, g.atoms);
                if (last_min != null and lo <= last_min.?) continue;
                if (pick == null or lo < pick_min) {
                    pick = g;
                    pick_min = lo;
                }
            }
            const g = pick orelse break;
            last_min = pick_min;
            number += 1;
            var line: V30LineWriter = .{ .w = w };
            try line.print("MDLV30/{s}{d}", .{ if (kind == .@"or") "STEREL" else "STERAC", number });
            try line.print("ATOMS=({d}", .{g.atoms.len});
            var sorted_last: ?AtomIdx = null;
            for (0..g.atoms.len) |_| {
                var next: ?AtomIdx = null;
                for (g.atoms) |a| {
                    if ((sorted_last == null or a > sorted_last.?) and (next == null or a < next.?)) next = a;
                }
                try line.print("{d}", .{next.? + 1});
                sorted_last = next;
            }
            try line.finishList();
        }
    }
    try w.writeAll("M  V30 END COLLECTION\n");
}

/// Writes one V3000 entry, space-separated tokens, continued on a new line
/// (trailing `-`) before it would exceed 80 columns.
const V30LineWriter = struct {
    w: *std.Io.Writer,
    len: usize = 0,

    fn add(self: *V30LineWriter, token: []const u8) std.Io.Writer.Error!void {
        const prefix = "M  V30 ";
        if (self.len == 0) {
            try self.w.writeAll(prefix);
            self.len = prefix.len;
        } else if (self.len + 1 + token.len > 78) {
            try self.w.writeAll(" -\n" ++ prefix);
            self.len = prefix.len;
        } else {
            try self.w.writeByte(' ');
            self.len += 1;
        }
        try self.w.writeAll(token);
        self.len += token.len;
    }

    fn print(self: *V30LineWriter, comptime fmt: []const u8, args: anytype) std.Io.Writer.Error!void {
        var buf: [64]u8 = undefined;
        try self.add(std.fmt.bufPrint(&buf, fmt, args) catch unreachable);
    }

    /// Closes the parenthesized list and the line.
    fn finishList(self: *V30LineWriter) std.Io.Writer.Error!void {
        try self.w.writeAll(")\n");
        self.len = 0;
    }
};

fn writeBody(w: *std.Io.Writer, body: Body) std.Io.Writer.Error!void {
    for (body.name) |c| try w.writeByte(if (c == '\n' or c == '\r') ' ' else c);
    // Program name in columns 3 to 10, dimension code in 21 and 22.
    try w.print("\n  zchem             {s}\n\n", .{body.dim});

    const atoms = body.kekule.atoms.items;
    const bonds = body.kekule.bonds.items;
    if (body.v3000) {
        try w.writeAll("  0  0  0  0  0  0  0  0  0  0999 V3000\n");
        try w.writeAll("M  V30 BEGIN CTAB\n");
        try w.print("M  V30 COUNTS {d} {d} 0 0 {d}\n", .{ atoms.len, bonds.len, body.chiral_flag });
        try w.writeAll("M  V30 BEGIN ATOM\n");
        for (atoms, body.records, 0..) |a, rec, i| {
            const c = body.coord(i);
            try w.print("M  V30 {d} {s} {d:.4} {d:.4} {d:.4} {d}", .{ i + 1, atomSymbol(a), c[0], c[1], c[2], a.atom_map });
            if (a.formal_charge != 0) try w.print(" CHG={d}", .{a.formal_charge});
            if (rec.radical != 0) try w.print(" RAD={d}", .{rec.radical});
            if (a.isotope != 0) try w.print(" MASS={d}", .{a.isotope});
            if (rec.total_valence == valence_zero) {
                try w.writeAll(" VAL=-1");
            } else if (rec.total_valence != 0) {
                try w.print(" VAL={d}", .{rec.total_valence});
            }
            try w.writeByte('\n');
        }
        try w.writeAll("M  V30 END ATOM\n");
        if (bonds.len > 0) {
            try w.writeAll("M  V30 BEGIN BOND\n");
            for (bonds, body.wedges, body.reversed, 0..) |b, wedge, rev, i| {
                const first = if (rev) b.end else b.begin;
                const second = if (rev) b.begin else b.end;
                const code = bondCode(b.order) catch unreachable;
                try w.print("M  V30 {d} {d} {d} {d}", .{ i + 1, code, first + 1, second + 1 });
                switch (wedge) {
                    .none => {},
                    .up => try w.writeAll(" CFG=1"),
                    .either => try w.writeAll(" CFG=2"),
                    .down => try w.writeAll(" CFG=3"),
                }
                try w.writeByte('\n');
            }
            try w.writeAll("M  V30 END BOND\n");
        }
        try writeStereoCollections(w, body.mol);
        try w.writeAll("M  V30 END CTAB\nM  END\n");
        return;
    }

    try w.print("{d:>3}{d:>3}  0  0{d:>3}  0  0  0  0  0999 V2000\n", .{ atoms.len, bonds.len, body.chiral_flag });
    for (atoms, body.records, 0..) |a, rec, i| {
        const c = body.coord(i);
        const charge_code: u32 = if (a.formal_charge != 0 and @abs(a.formal_charge) <= 3) @intCast(4 - @as(i32, a.formal_charge)) else 0;
        try w.print("{d:>10.4}{d:>10.4}{d:>10.4} {s:<3} 0{d:>3}  0  0  0{d:>3}  0  0  0{d:>3}  0  0\n", .{
            c[0], c[1], c[2], atomSymbol(a), charge_code, rec.total_valence, a.atom_map,
        });
    }
    for (bonds, body.wedges, body.reversed) |b, wedge, rev| {
        const first = if (rev) b.end else b.begin;
        const second = if (rev) b.begin else b.end;
        const stereo_code: u8 = switch (wedge) {
            .none => 0,
            .up => 1,
            .down => 6,
            .either => if (b.order == .double) 3 else 4,
        };
        try w.print("{d:>3}{d:>3}{d:>3}{d:>3}\n", .{ first + 1, second + 1, bondCode(b.order) catch unreachable, stereo_code });
    }

    // Property lines hold at most eight entries each; gather, then print.
    var entries: [3]std.ArrayList([2]i32) = @splat(.empty);
    var buffer: [3][999][2]i32 = undefined;
    for (&entries, &buffer) |*list, *buf| list.* = .initBuffer(buf);
    for (atoms, body.records, 0..) |a, rec, i| {
        const number: i32 = @intCast(i + 1);
        if (a.formal_charge != 0) entries[0].appendAssumeCapacity(.{ number, a.formal_charge });
        if (rec.radical != 0) entries[1].appendAssumeCapacity(.{ number, rec.radical });
        if (a.isotope != 0) entries[2].appendAssumeCapacity(.{ number, a.isotope });
    }
    try printProperty(w, "CHG", entries[0].items);
    try printProperty(w, "RAD", entries[1].items);
    try printProperty(w, "ISO", entries[2].items);
    try w.writeAll("M  END\n");
}

const testing = std.testing;
const smiles_parser = @import("smiles_parser.zig");
const smiles_writer = @import("smiles_writer.zig");

fn smilesOf(text: []const u8) ![]u8 {
    var m = try parse(testing.allocator, text, .{});
    defer m.deinit();
    return smiles_writer.write(testing.allocator, &m, .{});
}

fn expectSmiles(expected: []const u8, text: []const u8) !void {
    const got = try smilesOf(text);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(expected, got);
}

fn canonical(smiles: []const u8) ![]u8 {
    var m = try fromSmiles(smiles);
    defer m.deinit();
    return smiles_writer.write(testing.allocator, &m, .{});
}

fn fromSmiles(smiles: []const u8) !Mol {
    var m = try smiles_parser.parseRaw(testing.allocator, smiles, null);
    errdefer m.deinit();
    stereo.assignBondStereoFromDirections(&m);
    try hydrogens.removeHs(&m);
    try sanitize_mod.sanitize(testing.allocator, &m, null);
    try stereo.cleanup(testing.allocator, &m);
    return m;
}

const alanine_2d =
    \\L-alanine
    \\     RDKit          2D
    \\
    \\  6  5  0  0  0  0  0  0  0  0999 V2000
    \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    \\    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    \\    1.2990    2.2500    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    \\    2.5981   -0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    \\    2.5981   -1.5000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    \\    3.8971    0.7500    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    \\  2  1  1  6
    \\  2  3  1  0
    \\  2  4  1  0
    \\  4  5  2  0
    \\  4  6  1  0
    \\M  END
    \\
;

test "V2000 with a wedge bond" {
    const expected = try canonical("C[C@H](N)C(=O)O");
    defer testing.allocator.free(expected);
    try expectSmiles(expected, alanine_2d);

    var raw = try parseRaw(testing.allocator, alanine_2d, null);
    defer raw.deinit();
    try testing.expectEqualStrings("L-alanine", raw.name);
    try testing.expectEqual(Wedge.down, raw.wedges[0]);
    try testing.expectEqual(false, raw.mol.coords_3d);
    try testing.expectEqual(alanine_2d.len, raw.end);
}

test "V3000 with charges, isotopes and a wedge" {
    const text =
        \\
        \\  test
        \\
        \\  0  0  0  0  0  0  0  0  0  0999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 7 6 0 0 1
        \\M  V30 BEGIN ATOM
        \\M  V30 1 C 0 0 0 0
        \\M  V30 2 C 1.299 0.75 0 0
        \\M  V30 3 N 1.299 2.25 0 0 CHG=1
        \\M  V30 4 C 2.5981 0 0 0 -
        \\M  V30 MASS=13
        \\M  V30 5 O 2.5981 -1.5 0 0
        \\M  V30 6 O 3.8971 0.75 0 0 CHG=-1
        \\M  V30 7 D -1 0 0 0
        \\M  V30 END ATOM
        \\M  V30 BEGIN BOND
        \\M  V30 1 1 2 1 CFG=3
        \\M  V30 2 1 2 3
        \\M  V30 3 1 2 4
        \\M  V30 4 2 4 5
        \\M  V30 5 1 4 6
        \\M  V30 6 1 1 7
        \\M  V30 END BOND
        \\M  V30 END CTAB
        \\M  END
    ;
    const expected = try canonical("[2H]C[C@H]([NH3+])[13C](=O)[O-]");
    defer testing.allocator.free(expected);
    try expectSmiles(expected, text);
}

test "atom block charges, M  CHG, radicals and valence field" {
    // Atom block: N+ (code 3). No property lines.
    try expectSmiles("[NH4+]",
        \\
        \\
        \\
        \\  1  0  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 N   0  3  0  0  0  0  0  0  0  0  0  0
        \\M  END
    );
    // M  CHG overrides the atom block for every atom.
    try expectSmiles("N.[OH-]",
        \\
        \\
        \\
        \\  2  0  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 N   0  3  0  0  0  0  0  0  0  0  0  0
        \\    2.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\M  CHG  1   2  -1
        \\M  END
    );
    // Methyl radical, bare sodium atom (valence 15) and CH2 by valence 2.
    try expectSmiles("[CH2].[CH3].[Na]",
        \\
        \\
        \\
        \\  3  0  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.0000    0.0000    0.0000 Na  0  0  0  0  0 15  0  0  0  0  0  0
        \\    4.0000    0.0000    0.0000 C   0  0  0  0  0  2  0  0  0  0  0  0
        \\M  RAD  1   1   2
        \\M  END
    );
}

test "aromatic bond type and explicit hydrogens" {
    try expectSmiles("c1ccncc1",
        \\
        \\
        \\
        \\  7  7  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    1.0000    0.0000    0.0000 C   0  0
        \\    2.0000    0.0000    0.0000 C   0  0
        \\    3.0000    0.0000    0.0000 N   0  0
        \\    4.0000    0.0000    0.0000 C   0  0
        \\    5.0000    0.0000    0.0000 C   0  0
        \\    6.0000    0.0000    0.0000 H   0  0
        \\  1  2  4  0
        \\  2  3  4  0
        \\  3  4  4  0
        \\  4  5  4  0
        \\  5  6  4  0
        \\  6  1  4  0
        \\  1  7  1  0
        \\M  END
    );
}

test "double bond geometry and the either mark" {
    const template =
        \\
        \\
        \\
        \\  4  3  0  0  0  0  0  0  0  0999 V2000
        \\   -0.7000    1.0000    0.0000 F   0  0
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    1.3000    0.0000    0.0000 C   0  0
        \\    2.0000{s}    0.0000 F   0  0
        \\  1  2  1  0
        \\  2  3  2{s}
        \\  3  4  1  0
        \\M  END
    ;
    var buf: [512]u8 = undefined;
    try expectSmiles("F/C=C\\F", try std.fmt.bufPrint(&buf, template, .{ "    1.0000", "  0" }));
    try expectSmiles("F/C=C/F", try std.fmt.bufPrint(&buf, template, .{ "   -1.0000", "  0" }));
    try expectSmiles("FC=CF", try std.fmt.bufPrint(&buf, template, .{ "   -1.0000", "  3" }));
}

test "explicit hydrogens do not create stereo on a terminal double bond" {
    // Propene with all hydrogens drawn: the CH2 end has two hydrogens.
    try expectSmiles("C=CC",
        \\
        \\
        \\
        \\  9  8  0  0  0  0  0  0  0  0999 V2000
        \\   -0.7000    1.0000    0.0000 H   0  0
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    1.3000    0.0000    0.0000 C   0  0
        \\    2.0000    1.0000    0.0000 C   0  0
        \\   -0.7000   -1.0000    0.0000 H   0  0
        \\    2.0000   -1.0000    0.0000 H   0  0
        \\    3.0000    1.0000    0.0000 H   0  0
        \\    2.0000    2.0000    0.0000 H   0  0
        \\    1.5000    1.5000    0.0000 H   0  0
        \\  1  2  1  0
        \\  2  3  2  0
        \\  3  4  1  0
        \\  2  5  1  0
        \\  3  6  1  0
        \\  4  7  1  0
        \\  4  8  1  0
        \\  4  9  1  0
        \\M  END
    );
}

test "chirality from 3D coordinates" {
    // (R)-CHFClBr with the hydrogen drawn, then its mirror image.
    const template =
        \\
        \\                    3D
        \\
        \\  5  4  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    0.0000    0.0000    1.4000 F   0  0
        \\    1.6000    0.0000   -0.6000 Cl  0  0
        \\   -0.9000{s}   -0.6000 Br  0  0
        \\   -0.5000{s}   -0.4000 H   0  0
        \\  1  2  1  0
        \\  1  3  1  0
        \\  1  4  1  0
        \\  1  5  1  0
        \\M  END
    ;
    var buf: [512]u8 = undefined;
    const a = try smilesOf(try std.fmt.bufPrint(&buf, template, .{ "    1.6000", "   -0.9000" }));
    defer testing.allocator.free(a);
    const b = try smilesOf(try std.fmt.bufPrint(&buf, template, .{ "   -1.6000", "    0.9000" }));
    defer testing.allocator.free(b);
    const r = try canonical("F[C@H](Cl)Br");
    defer testing.allocator.free(r);
    const s = try canonical("F[C@@H](Cl)Br");
    defer testing.allocator.free(s);
    // Looking from F (top), Cl -> Br -> H runs counter-clockwise when Br is
    // at +y: that is `@`.
    try testing.expectEqualStrings(r, a);
    try testing.expectEqualStrings(s, b);
}

test "errors carry the line number" {
    var diag: Diagnostic = .{};
    const query =
        \\
        \\
        \\
        \\  2  1  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    1.0000    0.0000    0.0000 C   0  0
        \\  1  2  5  0
        \\M  END
    ;
    try testing.expectError(error.UnsupportedMolfile, parse(testing.allocator, query, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?usize, 7), diag.line);
    {
        // Read leniently: the query bond becomes a bond of order zero.
        var m = try parse(testing.allocator, query, .{ .query_features = .lenient });
        defer m.deinit();
        try testing.expectEqual(BondOrder.zero, m.bonds.items[0].order);
    }

    const truncated =
        \\
        \\
        \\
        \\  2  1  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0
    ;
    try testing.expectError(error.InvalidMolfile, parse(testing.allocator, truncated, .{ .diagnostic = &diag }));
    try testing.expectError(error.InvalidMolfile, parse(testing.allocator, "", .{}));

    const pentavalent =
        \\
        \\
        \\
        \\  2  1  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 F   0  0
        \\    1.0000    0.0000    0.0000 F   0  0
        \\  1  2  2  0
        \\M  END
    ;
    try testing.expectError(error.InvalidValence, parse(testing.allocator, pentavalent, .{ .diagnostic = &diag }));
    try testing.expectEqual(@as(?AtomIdx, 0), diag.atom);
}

/// Writes `smiles` without its stereo as a Molfile and reads it back; the
/// graph must survive.
fn expectRoundTrip(smiles: []const u8, options: WriteOptions) !void {
    var m = try fromSmiles(smiles);
    defer m.deinit();
    for (m.atoms.items) |*a| a.chiral_tag = .none;
    for (m.bonds.items) |*b| b.stereo = .none;
    const expected = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(expected);
    const text = try write(testing.allocator, &m, options);
    defer testing.allocator.free(text);
    expectSmiles(expected, text) catch |err| {
        std.debug.print("round trip of {s}:\n{s}\n", .{ smiles, text });
        return err;
    };
}

test "write and read back" {
    const cases = [_][]const u8{
        "CCO",           "c1ccccc1",      "c1cc[nH]c1",       "Cn1cccc1",
        "[NH4+].[Cl-]",  "C[N+](=O)[O-]", "[13CH4]",          "[2H]O[2H]",
        "[CH3]",         "[CH2]",         "[C]",              "[Na]",
        "[Na+]",         "[Fe+2]",        "[FeH2]",           "C[CH2]",
        "[OH2]->[Ca+2]", "*c1ccccc1",     "[CH3:7]O",         "[H][H]",
        "[H+]",          "O=S(=O)(O)O",   "c1ccc2[nH]ccc2c1", "[O-][Cl+3]([O-])([O-])O",
        "[SiH4]",        "[PH5]",         "C#N",              "[C-]#[O+]",
        "",
    };
    for (cases) |smi| {
        try expectRoundTrip(smi, .{});
        try expectRoundTrip(smi, .{ .force_v3000 = true });
    }
}

test "writer output format" {
    var m = try fromSmiles("[NH3+]C[13C]([O-])=O");
    defer m.deinit();
    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 1.5, 0, 0 }, .{ 2.25, 1.299, 0 }, .{ 3.75, 1.299, 0 }, .{ 1.5, 2.598, 0 } }, false);
    const text = try write(testing.allocator, &m, .{ .name = "glycine" });
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(
        \\glycine
        \\  zchem             2D
        \\
        \\  5  4  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 N   0  3  0  0  0  0  0  0  0  0  0  0
        \\    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.2500    1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    3.7500    1.2990    0.0000 O   0  5  0  0  0  0  0  0  0  0  0  0
        \\    1.5000    2.5980    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\  1  2  1  0
        \\  2  3  1  0
        \\  3  4  1  0
        \\  3  5  2  0
        \\M  CHG  2   1   1   4  -1
        \\M  ISO  1   3  13
        \\M  END
        \\
    , text);
}

test "wedges and either marks survive a round trip" {
    var m = try parse(testing.allocator, alanine_2d, .{});
    defer m.deinit();
    const expected = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(expected);
    const text = try write(testing.allocator, &m, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "  1  0  0  0  0  0999 V2000") != null);
    try expectSmiles(expected, text);

    // An unspecified stereo double bond with definite coordinates.
    const either =
        \\
        \\
        \\
        \\  4  3  0  0  0  0  0  0  0  0999 V2000
        \\   -0.7000    1.0000    0.0000 F   0  0
        \\    0.0000    0.0000    0.0000 C   0  0
        \\    1.3000    0.0000    0.0000 C   0  0
        \\    2.0000    1.0000    0.0000 F   0  0
        \\  1  2  1  0
        \\  2  3  2  3
        \\  3  4  1  0
        \\M  END
    ;
    var unspecified = try parse(testing.allocator, either, .{});
    defer unspecified.deinit();
    const again = try write(testing.allocator, &unspecified, .{});
    defer testing.allocator.free(again);
    try testing.expect(std.mem.indexOf(u8, again, "  2  3  2  3\n") != null);
    try expectSmiles("FC=CF", again);
}

test "large molecules switch to V3000" {
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    var prev = try m.addAtom(.{ .atomic_num = 6 });
    for (0..1000) |_| {
        const next = try m.addAtom(.{ .atomic_num = 6 });
        _ = try m.addBond(prev, next, .single);
        prev = next;
    }
    const text = try write(testing.allocator, &m, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "V3000") != null);
    var back = try parse(testing.allocator, text, .{});
    defer back.deinit();
    try testing.expectEqual(@as(u32, 1001), back.numAtoms());
    try testing.expectEqual(@as(u32, 1000), back.numBonds());
}

test "a mass number wider than the columns of M  ISO switches to V3000" {
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    _ = try m.addAtom(.{ .atomic_num = 6, .isotope = 12345, .no_implicit = true });
    const text = try write(testing.allocator, &m, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "V3000") != null);
    var back = try parse(testing.allocator, text, .{});
    defer back.deinit();
    try testing.expectEqual(@as(u16, 12345), back.atoms.items[0].isotope);

    m.atoms.items[0].isotope = 9999;
    const narrow = try write(testing.allocator, &m, .{});
    defer testing.allocator.free(narrow);
    try testing.expect(std.mem.indexOf(u8, narrow, "V2000") != null);
    var back2 = try parse(testing.allocator, narrow, .{});
    defer back2.deinit();
    try testing.expectEqual(@as(u16, 9999), back2.atoms.items[0].isotope);
}

test "stereo of a molecule without coordinates is written through a generated drawing" {
    const cases = [_][]const u8{
        "C[C@H](N)C(=O)O",
        "C[C@@H](O)[C@H](N)C(=O)O",
        "C/C=C/C=C\\C(=O)O",
        "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O",
        "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
        "C[S@](=O)c1ccccc1",
        "C[P@](c1ccccc1)C1CCCCC1",
        "F[C@](Cl)(Br)I",
        "C[C@H]1CC[C@@H](C)CC1",
        "C1C/C=C/CCCC1",
        "N[C@@H](Cc1ccccc1)C(=O)N[C@@H](C)C(=O)O.[Na+].[Cl-]",
    };
    for (cases) |smi| {
        var m = try fromSmiles(smi);
        defer m.deinit();
        const expected = try smiles_writer.write(testing.allocator, &m, .{});
        defer testing.allocator.free(expected);
        var lost: WriteDiagnostic = .{};
        const text = try write(testing.allocator, &m, .{ .diagnostic = &lost });
        defer testing.allocator.free(text);
        errdefer std.debug.print("round trip of {s}:\n{s}\n", .{ smi, text });
        try expectSmiles(expected, text);
        try testing.expectEqual(WriteDiagnostic{}, lost);
        // The drawing is made for the file only.
        try testing.expectEqual(@as(?[]Coord, null), m.coords);
    }
}

test "without coordinate generation the stereo is reported as lost" {
    var m = try fromSmiles("C[C@H](N)C(=O)O/C=C/C");
    defer m.deinit();
    var lost: WriteDiagnostic = .{};
    const text = try write(testing.allocator, &m, .{ .generate_coords = false, .diagnostic = &lost });
    defer testing.allocator.free(text);
    try testing.expectEqual(WriteDiagnostic{ .undrawn_centres = 1, .undrawn_double_bonds = 1 }, lost);
    try testing.expect(std.mem.indexOf(u8, text, "    0.0000    0.0000    0.0000 N ") != null);
    try expectSmiles("CC=COC(=O)C(C)N", text);
}

fn cxOf(m: *Mol) ![]u8 {
    return smiles_writer.write(testing.allocator, m, .{ .cx = true, .cx_fields = .{ .coords = false } });
}

test "stereo groups as V3000 collections" {
    const root = @import("root.zig");
    const inputs = [_][]const u8{
        "C[C@H](O)[C@@H](C)[C@H](F)Cl |a:5,o3:1,&2:3|",
        "C[C@H](O)[C@H](C)F |&1:1,3|",
        // Enough members to need a continuation line.
        "C[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)" ++
            "[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H](O)CO " ++
            "|&1:1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39|",
    };
    for (inputs) |input| {
        var m = try root.parseSmiles(testing.allocator, input, .{});
        defer m.deinit();
        const expected = try cxOf(&m);
        defer testing.allocator.free(expected);
        const text = try write(testing.allocator, &m, .{});
        defer testing.allocator.free(text);
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "V3000") != null);
        try testing.expect(std.mem.indexOf(u8, text, "M  V30 BEGIN COLLECTION") != null);
        var back = try parse(testing.allocator, text, .{});
        defer back.deinit();
        const got = try cxOf(&back);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(expected, got);
    }
}

test "stereo group collections as other programs write them" {
    const text =
        \\
        \\     RDKit          2D
        \\
        \\  0  0  0  0  0  0  0  0  0  0999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 6 5 0 0 0
        \\M  V30 BEGIN ATOM
        \\M  V30 1 C 0.000000 0.000000 0.000000 0
        \\M  V30 2 C 1.299038 0.750000 0.000000 0
        \\M  V30 3 O 1.299038 2.250000 0.000000 0
        \\M  V30 4 C 2.598076 -0.000000 0.000000 0
        \\M  V30 5 C 3.897114 0.750000 0.000000 0
        \\M  V30 6 F 2.598076 -1.500000 0.000000 0
        \\M  V30 END ATOM
        \\M  V30 BEGIN BOND
        \\M  V30 1 1 1 2
        \\M  V30 2 1 2 3 CFG=1
        \\M  V30 3 1 2 4
        \\M  V30 4 1 4 5
        \\M  V30 5 1 4 6 CFG=3
        \\M  V30 END BOND
        \\M  V30 BEGIN COLLECTION
        \\M  V30 MDLV30/STERAC1 ATOMS=(1 2)
        \\M  V30 MDLV30/STEREL7 ATOMS=(1 4)
        \\M  V30 END COLLECTION
        \\M  V30 END CTAB
        \\M  END
        \\
    ;
    var m = try parse(testing.allocator, text, .{});
    defer m.deinit();
    try testing.expectEqual(@as(usize, 2), m.stereo_groups.items.len);
    try testing.expectEqual(mol_mod.StereoGroupKind.@"and", m.stereo_groups.items[0].kind);
    try testing.expectEqual(@as(u32, 7), m.stereo_groups.items[1].id);
    const cx = try cxOf(&m);
    defer testing.allocator.free(cx);
    try testing.expect(std.mem.endsWith(u8, cx, "|o1:3,&1:1|") or std.mem.endsWith(u8, cx, "|o1:1,&1:3|"));

    const twice = try std.mem.replaceOwned(u8, testing.allocator, text, "STEREL7 ATOMS=(1 4)", "STEREL7 ATOMS=(1 2)");
    defer testing.allocator.free(twice);
    try testing.expectError(error.InvalidMolfile, parse(testing.allocator, twice, .{}));
}
