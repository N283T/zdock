//! Tripos Mol2 files: reading (several molecules per file) and writing.
//!
//! A Mol2 file says less than it seems to: there are no formal charges
//! unless a `UNITY_ATOM_ATTR` section lists them, aromatic rings have bond
//! type `ar` instead of a Kekule structure, and charged groups are written
//! by convention (`O.co2` on both oxygens of a carboxylate, `C.cat` for an
//! amidinium or guanidinium carbon, `N.4` for an ammonium nitrogen). RDKit's
//! `Mol2FileParser.cpp` repairs these with rules per group and guesses the
//! remaining charges from valences. This reader instead hands what the file
//! leaves open to the bond-order solver of `determine_bonds`, which needs
//! the hydrogens to be atoms (as Mol2 files have them):
//!
//! - bonds `1`, `2`, `3` and `am` keep their order; `ar` bonds get 1 or 2,
//!   `du` and `un` 1 to 3; bonds to `O.co2` and `C.cat` atoms are treated as
//!   `ar` unless the file lists charges;
//! - charges listed in `UNITY_ATOM_ATTR` (`charge N`, or RDKit's
//!   `AtomExpr N`) are kept, and then every other atom is neutral;
//!   otherwise `N.4` is +1 and the solver places as few charges as the
//!   bonds and hydrogens allow (partial charges are not a reliable guide to
//!   the net charge);
//! - if that has no solution, every bond between heavy atoms is left to
//!   the solver.
//!
//! A file without hydrogens is read as written, with implied hydrogens and
//! aromatic bonds kekulized by sanitization. Stereo comes from the 3D
//! coordinates through `builder.build`.
//!
//! The writer writes SYBYL atom types, `ar` and `am` bonds, Gasteiger
//! partial charges and the formal charges in `UNITY_ATOM_ATTR`, as Open
//! Babel does.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const builder = @import("builder.zig");
const determine_bonds = @import("determine_bonds.zig");
const xyz = @import("xyz.zig");
const depict = @import("depict.zig");
const gasteiger = @import("gasteiger.zig");
const kekulize = @import("kekulize.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

pub const ReadOptions = struct {
    /// Check valences and perceive aromaticity and stereo.
    sanitize: bool = true,
    /// Fold hydrogen atoms into hydrogen counts.
    remove_hs: bool = true,
    /// Let the bond-order solver settle aromatic bonds and charges (see the
    /// module comment). Without it, bonds and charges are taken as written
    /// and aromatic bonds are kekulized by sanitization.
    cleanup: bool = true,
    max_steps: usize = determine_bonds.default_max_steps,
};

pub const Diagnostic = struct {
    /// Line of the record (or of the file, from `Reader`), starting at 1.
    line: ?usize = null,
    /// Atom (row of the ATOM section, from 0) for chemistry errors.
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

pub const ParseError = error{
    /// Not a valid Mol2 record; see `Diagnostic.line`.
    InvalidMol2,
} || Allocator.Error;

pub const Error = ParseError || builder.Error || determine_bonds.OrderError;

const BondType = enum { single, double, triple, amide, aromatic, unknown };

const RawAtom = struct {
    atomic_num: u8,
    type: []const u8,
    coord: Coord,
    partial: ?f64,
};

const RawBond = struct { a: u32, b: u32, type: BondType };

/// A record as written.
const Raw = struct {
    name: []const u8 = "",
    charge_type: []const u8 = "",
    atoms: std.ArrayList(RawAtom) = .empty,
    bonds: std.ArrayList(RawBond) = .empty,
    /// Formal charges from UNITY_ATOM_ATTR, by atom row.
    charges: std.AutoHashMapUnmanaged(u32, i8) = .empty,
};

const Section = enum { none, molecule, atom, bond, unity, other };

/// Element of a SYBYL atom type; null for a lone pair.
fn typeElement(t: []const u8) ?u8 {
    const sym = t[0 .. std.mem.indexOfScalar(u8, t, '.') orelse t.len];
    if (std.ascii.eqlIgnoreCase(sym, "LP")) return null;
    for ([_][]const u8{ "Du", "Any", "Hal", "Het", "Hev" }) |d| {
        if (std.ascii.eqlIgnoreCase(sym, d)) return 0;
    }
    return xyz.parseElement(sym) orelse 0;
}

fn fail(diag: ?*Diagnostic, line: usize, message: []const u8) ParseError {
    if (diag) |d| d.* = .{ .line = line, .message = message };
    return error.InvalidMol2;
}

/// Reads the first record of `text` (strings point into `text`).
fn parseRaw(arena: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Raw {
    var raw: Raw = .{};
    var section: Section = .none;
    var mol_line: usize = 0;
    var n_atoms: ?usize = null;
    var seen_molecule = false;
    var ids: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    // Atom rows by line, including lone pairs (null).
    var rows: std.ArrayList(?u32) = .empty;
    var unity_atom: ?u32 = null;
    var unity_left: usize = 0;
    var bond_pairs: std.AutoHashMapUnmanaged([2]u32, void) = .empty;

    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |full| {
        line_no += 1;
        const line = std.mem.trim(u8, full, " \t\r");
        if (std.mem.startsWith(u8, line, "@<TRIPOS>")) {
            const tag = line["@<TRIPOS>".len..];
            if (std.mem.startsWith(u8, tag, "MOLECULE")) {
                if (seen_molecule) break;
                seen_molecule = true;
                section = .molecule;
                mol_line = 0;
            } else if (std.mem.startsWith(u8, tag, "ATOM")) {
                section = .atom;
            } else if (std.mem.startsWith(u8, tag, "BOND")) {
                section = .bond;
            } else if (std.mem.startsWith(u8, tag, "UNITY_ATOM_ATTR")) {
                section = .unity;
                unity_left = 0;
            } else section = .other;
            continue;
        }
        if (line.len > 0 and line[0] == '#') continue;
        switch (section) {
            .none, .other => {},
            .molecule => {
                switch (mol_line) {
                    0 => raw.name = line,
                    1 => {
                        var it = std.mem.tokenizeAny(u8, line, " \t");
                        const first = it.next() orelse return fail(diag, line_no, "empty counts line");
                        n_atoms = std.fmt.parseInt(usize, first, 10) catch return fail(diag, line_no, "atom count is not a number");
                    },
                    3 => raw.charge_type = line,
                    else => {},
                }
                mol_line += 1;
            },
            .atom => {
                if (line.len == 0) continue;
                var it = std.mem.tokenizeAny(u8, line, " \t");
                const id_text = it.next().?;
                _ = it.next() orelse return fail(diag, line_no, "atom line too short");
                var c: Coord = undefined;
                for (&c) |*x| {
                    const f = it.next() orelse return fail(diag, line_no, "atom line too short");
                    x.* = std.fmt.parseFloat(f64, f) catch return fail(diag, line_no, "coordinate is not a number");
                    if (!std.math.isFinite(x.*)) return fail(diag, line_no, "coordinate is not finite");
                }
                const t = it.next() orelse return fail(diag, line_no, "atom line has no atom type");
                _ = it.next(); // substructure id
                _ = it.next(); // substructure name
                const partial: ?f64 = if (it.next()) |q| std.fmt.parseFloat(f64, q) catch null else null;
                const id = std.fmt.parseInt(u32, id_text, 10) catch return fail(diag, line_no, "atom id is not a number");
                if (typeElement(t)) |z| {
                    const row: u32 = @intCast(raw.atoms.items.len);
                    try raw.atoms.append(arena, .{ .atomic_num = z, .type = t, .coord = c, .partial = partial });
                    try ids.put(arena, id, row);
                    try rows.append(arena, row);
                } else {
                    try ids.put(arena, id, std.math.maxInt(u32));
                    try rows.append(arena, null);
                }
            },
            .bond => {
                if (line.len == 0) continue;
                var it = std.mem.tokenizeAny(u8, line, " \t");
                _ = it.next();
                var ends: [2]u32 = undefined;
                for (&ends) |*e| {
                    const f = it.next() orelse return fail(diag, line_no, "bond line too short");
                    const id = std.fmt.parseInt(u32, f, 10) catch return fail(diag, line_no, "bond atom is not a number");
                    e.* = ids.get(id) orelse return fail(diag, line_no, "bond names an atom that is not in the ATOM section");
                }
                const t = it.next() orelse return fail(diag, line_no, "bond line has no bond type");
                const bt: ?BondType = if (std.mem.eql(u8, t, "1")) .single else if (std.mem.eql(u8, t, "2")) .double else if (std.mem.eql(u8, t, "3")) .triple else if (std.ascii.eqlIgnoreCase(t, "am")) .amide else if (std.ascii.eqlIgnoreCase(t, "ar")) .aromatic else if (std.ascii.eqlIgnoreCase(t, "du") or std.ascii.eqlIgnoreCase(t, "un")) .unknown else null;
                // Lone pairs and `nc` (not connected) bonds are dropped.
                if (bt == null or ends[0] == std.math.maxInt(u32) or ends[1] == std.math.maxInt(u32)) continue;
                if (ends[0] == ends[1]) return fail(diag, line_no, "bond joins an atom to itself");
                if ((try bond_pairs.getOrPut(arena, .{ @min(ends[0], ends[1]), @max(ends[0], ends[1]) })).found_existing)
                    return fail(diag, line_no, "two bonds between the same atoms");
                try raw.bonds.append(arena, .{ .a = ends[0], .b = ends[1], .type = bt.? });
            },
            .unity => {
                if (line.len == 0) continue;
                var it = std.mem.tokenizeAny(u8, line, " \t");
                const first = it.next().?;
                if (unity_left == 0) {
                    const id = std.fmt.parseInt(u32, first, 10) catch return fail(diag, line_no, "UNITY_ATOM_ATTR atom is not a number");
                    const count = std.fmt.parseInt(usize, it.next() orelse "0", 10) catch return fail(diag, line_no, "UNITY_ATOM_ATTR count is not a number");
                    unity_atom = ids.get(id) orelse return fail(diag, line_no, "UNITY_ATOM_ATTR names an unknown atom");
                    unity_left = count;
                } else {
                    unity_left -= 1;
                    if (std.ascii.eqlIgnoreCase(first, "charge") or std.ascii.eqlIgnoreCase(first, "AtomExpr")) {
                        const v = it.next() orelse continue;
                        const q = std.fmt.parseInt(i8, v, 10) catch continue;
                        if (unity_atom) |a| if (a != std.math.maxInt(u32)) try raw.charges.put(arena, a, q);
                    }
                }
            },
        }
    }
    if (!seen_molecule) return fail(diag, 1, "no @<TRIPOS>MOLECULE section");
    if (n_atoms) |n| {
        if (rows.items.len < n) return fail(diag, line_no, "fewer atoms than the counts line says");
    } else return fail(diag, line_no, "no counts line");
    return raw;
}

fn isType(t: []const u8, name: []const u8) bool {
    return std.ascii.eqlIgnoreCase(t, name);
}

/// Bond orders and charges of a record with hydrogens, by the solver.
fn solve(arena: Allocator, raw: *const Raw, all_free: bool, max_steps: usize, ddiag: *determine_bonds.Diagnostic) determine_bonds.OrderError!determine_bonds.Assignment {
    const atoms = raw.atoms.items;
    const n = atoms.len;
    const has_charges = raw.charges.count() > 0;
    const z = try arena.alloc(u8, n);
    for (atoms, 0..) |a, i| z[i] = a.atomic_num;
    const pairs = try arena.alloc(determine_bonds.Pair, raw.bonds.items.len);
    const fixed = try arena.alloc(?u8, raw.bonds.items.len);
    const max = try arena.alloc(u8, raw.bonds.items.len);
    for (raw.bonds.items, 0..) |b, i| {
        pairs[i] = .{ b.a, b.b };
        max[i] = 3;
        fixed[i] = switch (b.type) {
            .single, .amide => 1,
            .double => 2,
            .triple => 3,
            .aromatic => null,
            .unknown => null,
        };
        if (b.type == .aromatic) max[i] = 2;
        if (!has_charges) {
            for ([_]u32{ b.a, b.b }) |e| {
                const t = atoms[e].type;
                if (isType(t, "O.co2") or isType(t, "C.cat")) {
                    fixed[i] = null;
                    max[i] = 2;
                }
            }
        }
        if (all_free and z[b.a] != 1 and z[b.b] != 1) {
            fixed[i] = null;
            max[i] = 3;
        }
    }
    const charges = try arena.alloc(?i8, n);
    for (atoms, 0..) |a, i| {
        charges[i] = if (has_charges)
            raw.charges.get(@intCast(i)) orelse 0
        else if (isType(a.type, "N.4")) 1 else null;
    }
    return determine_bonds.assignOrders(arena, .{
        .atomic_nums = z,
        .bonds = pairs,
        .fixed_orders = fixed,
        .max_orders = max,
        .charges = charges,
        // Partial charges do not tell the net charge: Open Babel's Gasteiger
        // charges can add up to 1 for a neutral molecule.
        .total_charge = null,
        .max_steps = max_steps,
        .diagnostic = ddiag,
    });
}

fn toMol(allocator: Allocator, raw: *const Raw, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const atoms = raw.atoms.items;
    const n = atoms.len;

    var has_h = false;
    var has_dummy = false;
    var planar = true;
    for (atoms) |a| {
        has_h = has_h or a.atomic_num == 1;
        has_dummy = has_dummy or a.atomic_num == 0;
        planar = planar and a.coord[2] == 0;
    }
    const specs = try arena.alloc(builder.AtomSpec, n);
    for (atoms, 0..) |a, i| specs[i] = .{ .atomic_num = a.atomic_num, .formal_charge = raw.charges.get(@intCast(i)) orelse 0 };
    const bonds = try arena.alloc(builder.BondSpec, raw.bonds.items.len);
    for (raw.bonds.items, 0..) |b, i| {
        bonds[i] = .{ .begin = b.a, .end = b.b, .order = switch (b.type) {
            .single, .amide, .unknown => .single,
            .double => .double,
            .triple => .triple,
            .aromatic => .aromatic,
        } };
    }

    var model: builder.HydrogenModel = .implicit;
    var solved = false;
    if (options.cleanup and has_h and !has_dummy and options.sanitize) {
        solved = true;
        var ddiag: determine_bonds.Diagnostic = .{};
        const result = solve(arena, raw, false, options.max_steps, &ddiag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoBondOrders, error.NoValenceState => solve(arena, raw, true, options.max_steps, &ddiag),
            else => err,
        } catch |err| {
            if (diag) |d| d.* = .{ .atom = ddiag.atom, .message = ddiag.message };
            return err;
        };
        for (bonds, result.orders) |*b, o| b.order = switch (o) {
            2 => .double,
            3 => .triple,
            else => .single,
        };
        for (specs, result.charges) |*s, q| s.formal_charge = q;
        model = .complete;
    } else if (has_h) {
        model = .complete;
    }

    const coords = try arena.alloc(Coord, n);
    for (atoms, 0..) |a, i| coords[i] = a.coord;
    var bdiag: builder.Diagnostic = .{};
    var rows: []AtomIdx = &.{};
    var m = builder.build(allocator, specs, bonds, .{
        .coords = if (n > 0) coords else null,
        .coords_2d = planar,
        .hydrogens = model,
        .sanitize = options.sanitize,
        .remove_hs = options.remove_hs,
        .rows = &rows,
        .diagnostic = &bdiag,
    }) catch |err| {
        if (diag) |d| d.* = .{ .atom = bdiag.atom, .message = bdiag.message };
        return err;
    };
    defer allocator.free(rows);
    errdefer m.deinit();
    if (solved) {
        const z = try arena.alloc(u8, n);
        for (atoms, z) |a, *e| e.* = a.atomic_num;
        const pairs = try arena.alloc(determine_bonds.Pair, bonds.len);
        for (bonds, pairs) |b, *p| p.* = .{ b.begin, b.end };
        const classes = try determine_bonds.connectivityClasses(arena, z, pairs);
        _ = try determine_bonds.clearResonanceStereo(allocator, &m, classes, rows);
    }
    return m;
}

/// Reads the first molecule of a Mol2 file.
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const raw = try parseRaw(arena_state.allocator(), text, diag);
    return toMol(allocator, &raw, options, diag);
}

pub const Record = struct {
    mol: Mol,
    name: []u8,
    allocator: Allocator,

    pub fn deinit(self: *Record) void {
        self.mol.deinit();
        self.allocator.free(self.name);
        self.* = undefined;
    }
};

/// Reads the molecules of a Mol2 file one by one; each starts at a
/// `@<TRIPOS>MOLECULE` line. A molecule that cannot be read is consumed
/// before its error is returned.
pub const Reader = struct {
    allocator: Allocator,
    input: *std.Io.Reader,
    options: ReadOptions,
    buffer: std.ArrayList(u8) = .empty,
    diagnostic: Diagnostic = .{},
    lines_read: usize = 0,
    record_line: usize = 0,
    pending_header: bool = false,
    at_end: bool = false,

    pub const ReadError = Error || error{ ReadFailed, StreamTooLong };

    pub fn init(allocator: Allocator, input: *std.Io.Reader, options: ReadOptions) Reader {
        return .{ .allocator = allocator, .input = input, .options = options };
    }

    pub fn deinit(self: *Reader) void {
        self.buffer.deinit(self.allocator);
        self.* = undefined;
    }

    fn readRecord(self: *Reader) ReadError!bool {
        self.buffer.clearRetainingCapacity();
        var started = false;
        if (self.pending_header) {
            self.pending_header = false;
            started = true;
            self.record_line = self.lines_read;
            try self.buffer.appendSlice(self.allocator, "@<TRIPOS>MOLECULE\n");
        }
        if (self.at_end) return started;
        while (try self.input.takeDelimiter('\n')) |line| {
            self.lines_read += 1;
            if (std.mem.startsWith(u8, std.mem.trimStart(u8, line, " \t"), "@<TRIPOS>MOLECULE")) {
                if (started) {
                    self.pending_header = true;
                    return true;
                }
                started = true;
                self.record_line = self.lines_read;
            }
            if (!started) continue;
            try self.buffer.appendSlice(self.allocator, line);
            try self.buffer.append(self.allocator, '\n');
        }
        self.at_end = true;
        return started;
    }

    pub fn next(self: *Reader) ReadError!?Record {
        self.diagnostic = .{};
        if (!try self.readRecord()) return null;
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const raw = parseRaw(arena_state.allocator(), self.buffer.items, &self.diagnostic) catch |err| {
            if (self.diagnostic.line) |*l| l.* += self.record_line - 1;
            return err;
        };
        const name = try self.allocator.dupe(u8, raw.name);
        errdefer self.allocator.free(name);
        const m = try toMol(self.allocator, &raw, self.options, &self.diagnostic);
        return .{ .mol = m, .name = name, .allocator = self.allocator };
    }
};

// ---------------------------------------------------------------------------
// Writing

pub const WriteOptions = struct {
    name: []const u8 = "",
    /// Draw a molecule without coordinates in 2D first; without it such a
    /// molecule is written with all positions at zero.
    generate_coords: bool = true,
};

fn hasDoubleTo(m: *const Mol, atom: AtomIdx, z: u8) bool {
    for (m.bondsOf(atom)) |bi| {
        const b = m.bonds.items[bi];
        if (b.order == .double and m.atoms.items[b.other(atom)].atomic_num == z) return true;
    }
    return false;
}

const OrderCounts = struct { double: u32 = 0, triple: u32 = 0, aromatic: u32 = 0 };

fn countOrders(m: *const Mol, atom: AtomIdx) OrderCounts {
    var r: OrderCounts = .{};
    for (m.bondsOf(atom)) |bi| switch (m.bonds.items[bi].order) {
        .double => r.double += 1,
        .triple => r.triple += 1,
        .aromatic => r.aromatic += 1,
        else => {},
    };
    return r;
}

/// A terminal oxygen of a carboxylate or of a phosphate that carries a
/// negative charge somewhere among its terminal oxygens.
fn isCo2Oxygen(m: *const Mol, atom: AtomIdx) bool {
    const a = m.atoms.items[atom];
    if (a.atomic_num != 8) return false;
    var heavy: ?AtomIdx = null;
    for (m.bondsOf(atom)) |bi| {
        const o = m.bonds.items[bi].other(atom);
        if (m.atoms.items[o].atomic_num == 1) return false;
        if (heavy != null) return false;
        heavy = o;
    }
    const center = heavy orelse return false;
    const cz = m.atoms.items[center].atomic_num;
    if (cz != 6 and cz != 15) return false;
    var terminal: u32 = 0;
    var charged = false;
    for (m.bondsOf(center)) |bi| {
        const o = m.bonds.items[bi].other(center);
        const oa = m.atoms.items[o];
        if (oa.atomic_num != 8 or m.degree(o) != 1 or oa.totalHs() != 0) continue;
        terminal += 1;
        charged = charged or oa.formal_charge < 0;
    }
    return charged and (if (cz == 6) terminal == 2 else terminal >= 2);
}

fn isAmideCarbon(m: *const Mol, c: AtomIdx) bool {
    return m.atoms.items[c].atomic_num == 6 and !m.atoms.items[c].is_aromatic and (hasDoubleTo(m, c, 8) or hasDoubleTo(m, c, 16));
}

fn sybylType(m: *const Mol, atom: AtomIdx) []const u8 {
    const a = m.atoms.items[atom];
    const k = countOrders(m, atom);
    const degree = m.degree(atom) + a.totalHs();
    switch (a.atomic_num) {
        1 => return "H",
        6 => {
            if (a.is_aromatic) return "C.ar";
            var n_nitrogen: u32 = 0;
            var cation = false;
            for (m.bondsOf(atom)) |bi| {
                const b = m.bonds.items[bi];
                const o = m.atoms.items[b.other(atom)];
                if (o.atomic_num != 7) continue;
                n_nitrogen += 1;
                if (b.order == .double and o.formal_charge == 1) cation = true;
            }
            if (cation and n_nitrogen == 3 and a.formal_charge == 0) return "C.cat";
            if (k.triple > 0 or k.double >= 2) return "C.1";
            if (k.double == 1) return "C.2";
            return "C.3";
        },
        7 => {
            if (a.is_aromatic) return "N.ar";
            if (a.formal_charge == 1 and degree == 4 and k.double == 0 and k.triple == 0) return "N.4";
            if (k.triple > 0 or k.double >= 2) return "N.1";
            if (degree == 3) {
                for (m.bondsOf(atom)) |bi| {
                    const o = m.bonds.items[bi].other(atom);
                    if (m.bonds.items[bi].order == .single and isAmideCarbon(m, o)) return "N.am";
                }
                if (k.double > 0) return "N.pl3";
                for (m.bondsOf(atom)) |bi| {
                    const o = m.bonds.items[bi].other(atom);
                    const ko = countOrders(m, o);
                    if (m.atoms.items[o].is_aromatic or ko.double > 0 or ko.triple > 0) return "N.pl3";
                }
                return "N.3";
            }
            if (k.double == 1) return "N.2";
            return "N.3";
        },
        8 => {
            if (isCo2Oxygen(m, atom)) return "O.co2";
            if (k.double > 0 or a.is_aromatic) return "O.2";
            return "O.3";
        },
        15 => return "P.3",
        16 => {
            var oxo: u32 = 0;
            for (m.bondsOf(atom)) |bi| {
                const b = m.bonds.items[bi];
                if (b.order == .double and m.atoms.items[b.other(atom)].atomic_num == 8) oxo += 1;
            }
            if (oxo == 1 and degree == 3) return "S.O";
            if (oxo == 2 and degree == 4) return "S.O2";
            if (k.double > 0 or a.is_aromatic) return "S.2";
            return "S.3";
        },
        5 => return if (degree <= 3) "B.2" else "B.3",
        0 => return "Du",
        else => return a.symbol(),
    }
}

fn bondType(m: *const Mol, bi: usize) []const u8 {
    const b = m.bonds.items[bi];
    switch (b.order) {
        .aromatic => return "ar",
        .single => {
            if (b.is_aromatic) return "ar";
            for ([2]AtomIdx{ b.begin, b.end }, 0..) |c, k| {
                const n = if (k == 0) b.end else b.begin;
                const na = m.atoms.items[n];
                if (na.atomic_num == 7 and !na.is_aromatic and isAmideCarbon(m, c)) return "am";
            }
            return "1";
        },
        .double => return "2",
        .triple => return "3",
        else => return "du",
    }
}

pub const WriteError = std.Io.Writer.Error || Allocator.Error;

/// Writes one molecule. The atoms are written as they are: hydrogens kept
/// only as counts are left out, so a file for programs that expect every
/// hydrogen needs a molecule read or embedded with its hydrogens kept.
pub fn write(allocator: Allocator, out: *std.Io.Writer, given: *Mol, options: WriteOptions) WriteError!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var m = given;
    if (given.coords == null and options.generate_coords and given.numAtoms() > 0) {
        const drawn = try arena.create(Mol);
        drawn.* = try given.clone(arena);
        _ = try depict.compute2DCoords(arena, drawn, .{});
        m = drawn;
    }
    const n = m.numAtoms();
    const h_charge = try arena.alloc(f64, n);
    const partial = try gasteiger.chargesAndHydrogens(arena, m, h_charge);

    try out.writeAll("@<TRIPOS>MOLECULE\n");
    const name = if (options.name.len > 0) options.name else "*****";
    for (name) |c| try out.writeByte(if (c == '\n' or c == '\r') ' ' else c);
    try out.print("\n {d} {d} 1 0 0\nSMALL\nGASTEIGER\n\n@<TRIPOS>ATOM\n", .{ n, m.numBonds() });
    var per_element: [256]u32 = @splat(0);
    for (m.atoms.items, 0..) |a, i| {
        per_element[a.atomic_num] += 1;
        const c: Coord = if (m.coords) |cs| cs[i] else .{ 0, 0, 0 };
        var name_buf: [16]u8 = undefined;
        const sym = if (a.atomic_num == 0) "Du" else a.symbol();
        const atom_name = std.fmt.bufPrint(&name_buf, "{s}{d}", .{ sym, per_element[a.atomic_num] }) catch sym;
        const q = partial[i] + h_charge[i];
        // The format is free: fields are told apart by white space, not by
        // columns. Each coordinate therefore carries its own leading space
        // (one space and a width of 9 is a width of 10 for every value that
        // fits), so that a wide value pushes the line out and does not run
        // into its neighbour.
        try out.print("{d:>7} {s:<8} {d:>9.4} {d:>9.4} {d:>9.4} {s:<8} 1  UNL1   {d:>10.4}\n", .{
            i + 1, atom_name, c[0], c[1], if (m.coords_3d) c[2] else 0.0, sybylType(m, @intCast(i)), if (std.math.isFinite(q)) q else 0.0,
        });
    }
    var any_charge = false;
    for (m.atoms.items) |a| any_charge = any_charge or a.formal_charge != 0;
    if (any_charge) {
        try out.writeAll("@<TRIPOS>UNITY_ATOM_ATTR\n");
        for (m.atoms.items, 0..) |a, i| {
            if (a.formal_charge == 0) continue;
            try out.print("{d} 1\ncharge {d}\n", .{ i + 1, a.formal_charge });
        }
    }
    try out.writeAll("@<TRIPOS>BOND\n");
    for (m.bonds.items, 0..) |b, i| {
        try out.print("{d:>6} {d:>5} {d:>5}   {s}\n", .{ i + 1, b.begin + 1, b.end + 1, bondType(m, i) });
    }
}

/// `write` into a string owned by the caller.
pub fn writeAlloc(allocator: Allocator, m: *Mol, options: WriteOptions) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    write(allocator, &aw.writer, m, options) catch |err| switch (err) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
    };
    return aw.toOwnedSlice();
}

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

fn expectSmiles(expected: []const u8, text: []const u8, options: ReadOptions) !void {
    var m = try parse(testing.allocator, text, options, null);
    defer m.deinit();
    const smiles = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings(expected, smiles);
}

// Pyrrole written by Open Babel: aromatic bonds, no charges.
const pyrrole =
    \\@<TRIPOS>MOLECULE
    \\pyrrole
    \\ 10 10 0 0 0
    \\SMALL
    \\GASTEIGER
    \\
    \\@<TRIPOS>ATOM
    \\      1 C           0.2446   -1.1256    0.0513 C.ar    1  UNL1       -0.0444
    \\      2 C          -1.0410   -0.6111   -0.0824 C.ar    1  UNL1       -0.0444
    \\      3 C          -0.8471    0.7647   -0.0988 C.ar    1  UNL1        0.0016
    \\      4 N           0.4589    1.0606    0.0164 N.ar    1  UNL1       -0.3670
    \\      5 C           1.1502   -0.0884    0.1102 C.ar    1  UNL1        0.0016
    \\      6 H           0.5139   -2.1838    0.1032 H       1  UNL1        0.0632
    \\      7 H          -1.9755   -1.1450   -0.1566 H       1  UNL1        0.0632
    \\      8 H          -1.6254    1.5307   -0.1911 H       1  UNL1        0.0807
    \\      9 H           0.8821    2.0162    0.0321 H       1  UNL1        0.1648
    \\     10 H           2.2394   -0.2184    0.2157 H       1  UNL1        0.0807
    \\@<TRIPOS>BOND
    \\     1     1     2   ar
    \\     2     2     3   ar
    \\     3     3     4   ar
    \\     4     4     5   ar
    \\     5     5     1   ar
    \\     6     1     6    1
    \\     7     2     7    1
    \\     8     3     8    1
    \\     9     4     9    1
    \\    10     5    10    1
    \\
;

// Acetate and methylammonium in one record, charges in UNITY_ATOM_ATTR.
const salt =
    \\@<TRIPOS>MOLECULE
    \\salt
    \\ 15 13 0 0 0
    \\SMALL
    \\GASTEIGER
    \\
    \\@<TRIPOS>ATOM
    \\      1 C          -0.6772   -0.0312   -0.0189 C.3     1  UNL1       -0.0252
    \\      2 C           0.8043   -0.0137    0.0132 C.2     1  UNL1        0.0387
    \\      3 O           1.3616    1.1084    0.0983 O.co2   1  UNL1       -0.5501
    \\      4 O           1.5886   -1.1298   -0.0436 O.co2   1  UNL1       -0.5501
    \\      5 C           4.6994    0.0265   -0.0281 C.3     1  UNL1       -0.0466
    \\      6 N           6.1338   -0.0092    0.0156 N.4     1  UNL1        0.2163
    \\      7 H          -0.9441    0.8023   -0.7108 H       1  UNL1        0.0289
    \\      8 H          -1.0505    0.2559    1.0070 H       1  UNL1        0.0289
    \\      9 H          -1.0827   -0.9918   -0.3451 H       1  UNL1        0.0289
    \\     10 H           4.2965   -0.7831   -0.6838 H       1  UNL1        0.0776
    \\     11 H           4.2731    0.9655   -0.4049 H       1  UNL1        0.0776
    \\     12 H           4.2408   -0.1317    0.9801 H       1  UNL1        0.0776
    \\     13 H           6.4348   -0.5454    0.8720 H       1  UNL1        0.1991
    \\     14 H           6.5702    0.9424    0.0871 H       1  UNL1        0.1991
    \\     15 H           6.5502   -0.4649   -0.8380 H       1  UNL1        0.1991
    \\@<TRIPOS>UNITY_ATOM_ATTR
    \\4 1
    \\charge -1
    \\6 1
    \\charge 1
    \\@<TRIPOS>BOND
    \\     1     1     2    1
    \\     2     2     3   ar
    \\     3     2     4   ar
    \\     4     5     6    1
    \\     5     1     7    1
    \\     6     1     8    1
    \\     7     1     9    1
    \\     8     5    10    1
    \\     9     5    11    1
    \\    10     5    12    1
    \\    11     6    13    1
    \\    12     6    14    1
    \\    13     6    15    1
    \\
;

test "aromatic bonds and charges" {
    try expectSmiles("c1cc[nH]c1", pyrrole, .{});
    try expectSmiles("CC([O-])=O.C[NH3+]", salt, .{});
    // Without the UNITY section the conventions and the partial charges
    // (which add up to 0) give the same.
    const start = std.mem.indexOf(u8, salt, "@<TRIPOS>UNITY_ATOM_ATTR").?;
    const end = std.mem.indexOf(u8, salt, "@<TRIPOS>BOND").?;
    const stripped = try std.mem.concat(testing.allocator, u8, &.{ salt[0..start], salt[end..] });
    defer testing.allocator.free(stripped);
    try expectSmiles("CC([O-])=O.C[NH3+]", stripped, .{});
    var m = try parse(testing.allocator, stripped, .{ .remove_hs = false }, null);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 15), m.numAtoms());
}

test "several molecules and the writer" {
    const two = pyrrole ++ salt;
    var input: std.Io.Reader = .fixed(two);
    var reader = Reader.init(testing.allocator, &input, .{ .remove_hs = false });
    defer reader.deinit();
    const expected = [_][]const u8{ "c1cc[nH]c1", "CC([O-])=O.C[NH3+]" };
    var k: usize = 0;
    while (try reader.next()) |r| {
        var rec = r;
        defer rec.deinit();
        const text = try writeAlloc(testing.allocator, &rec.mol, .{ .name = rec.name });
        defer testing.allocator.free(text);
        try expectSmiles(expected[k], text, .{});
        try expectSmiles(expected[k], text, .{ .cleanup = false });
        k += 1;
    }
    try testing.expectEqual(@as(usize, 2), k);
}

test "wide values do not run together" {
    // Issue 179: `-12345.0000-23456.0000` could not be read back.
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    _ = try m.addAtom(.{ .atomic_num = 6 });
    _ = try m.addAtom(.{ .atomic_num = 6 });
    _ = try m.addBond(0, 1, .single);
    const coords = [_]Coord{ .{ -12345, -23456, -34567.125 }, .{ -12346, -23457, 1e12 } };
    try m.setCoords(&coords, true);
    const text = try writeAlloc(testing.allocator, &m, .{});
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, " -12345.0000 -23456.0000 -34567.1250 ") != null);
    var back = try parse(testing.allocator, text, .{ .cleanup = false }, null);
    defer back.deinit();
    try testing.expectEqual(@as(u32, 2), back.numAtoms());
    try testing.expectEqual(@as(u32, 1), back.numBonds());
    for (coords, back.coords.?) |want, got| try testing.expectEqual(want, got);

    // Values that fit keep their columns.
    try m.setCoords(&.{ .{ -1234.5678, 0, 0 }, .{ 1.5, 0, 0 } }, true);
    const narrow = try writeAlloc(testing.allocator, &m, .{});
    defer testing.allocator.free(narrow);
    try testing.expect(std.mem.indexOf(u8, narrow, "      1 C1       -1234.5678    0.0000    0.0000 C.3      1  UNL1   ") != null);
    try testing.expect(std.mem.indexOf(u8, narrow, "\n     1     1     2   1\n") != null);
}

test "format errors" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidMol2, parse(testing.allocator, "nothing here\n", .{}, &diag));
    const bad = "@<TRIPOS>MOLECULE\nx\n 1 0\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n1 C 0 0 zero C.3\n";
    try testing.expectError(error.InvalidMol2, parse(testing.allocator, bad, .{}, &diag));
    try testing.expectEqual(@as(?usize, 7), diag.line);
}

test "a bond listed twice is an error, not a multigraph" {
    // Audit: the duplicate reached ring perception through the bond-order
    // solver and panicked there.
    const at = std.mem.indexOf(u8, pyrrole, "     2     2     3   ar\n").?;
    const dup = try std.mem.concat(testing.allocator, u8, &.{ pyrrole[0..at], "     2     2     3   ar\n", pyrrole[at..] });
    defer testing.allocator.free(dup);
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidMol2, parse(testing.allocator, dup, .{}, &diag));
    try testing.expectEqualStrings("two bonds between the same atoms", diag.message);
}
