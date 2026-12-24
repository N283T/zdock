//! Small molecules in PDB files: `ATOM`/`HETATM` and `CONECT` records,
//! read and written. Proteins, residue templates and the rest of the format
//! are not covered; every atom of a record goes into one molecule.
//!
//! Reading follows RDKit's `PDBParser.cpp` where the format is concerned:
//! the element comes from columns 77-78 or else from the atom name, the
//! charge from columns 79-80, alternate locations other than the first are
//! skipped, and a bond listed more than once in `CONECT` records (in one
//! direction) is a double or triple bond. When the `CONECT` records list no
//! single bond (there are none, or a writer listed only the bonds of higher
//! order), atoms close enough are bonded as well (`determine_bonds.connect`).
//! RDKit adds bonds by distance to every file; here `CONECT` records that
//! list single bonds are taken to be complete, so that atoms across a small
//! ring are not joined.
//!
//! Where the bonds carry no orders (no bond is listed twice) and the file
//! has hydrogen atoms, orders and charges come from `determine_bonds`:
//! charges given in columns 79-80 are kept and every other atom is then
//! neutral; without any, the solver places as few as the hydrogens allow.
//! RDKit instead keeps every such bond single. A file without hydrogens is
//! read as written, with implied hydrogens. Each record ends at `END` or
//! `ENDMDL`, so the models of a file are read one after the other.
//!
//! `CONECT` records outside the models of a file (after the last `ENDMDL`,
//! where the format puts them, or before the first `MODEL`) are given once
//! for all of them: each model up to the next `END` takes the ones that
//! name its serial numbers. RDKit does not read those records.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const builder = @import("builder.zig");
const determine_bonds = @import("determine_bonds.zig");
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
    /// Orders and charges from `determine_bonds` when the bonds have none
    /// and the file has hydrogens.
    bond_orders: bool = true,
    /// Bonds from distances when `CONECT` records list no single bond.
    proximity_bonds: bool = true,
    max_steps: usize = determine_bonds.default_max_steps,
};

pub const Diagnostic = struct {
    /// Line of the record (or of the file, from `Reader`), starting at 1.
    line: ?usize = null,
    /// Atom (in file order, from 0) for chemistry errors.
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

pub const ParseError = error{
    /// Not a readable PDB record; see `Diagnostic.line`.
    InvalidPdb,
} || Allocator.Error;

pub const Error = ParseError || builder.Error || determine_bonds.OrderError;

const RawAtom = struct {
    serial: i32,
    atomic_num: u8,
    isotope: u16,
    charge: i8,
    coord: Coord,
};

const Raw = struct {
    name: []const u8 = "",
    atoms: std.ArrayList(RawAtom) = .empty,
    /// Bond (lower row, higher row) -> times listed in each direction.
    bonds: BondCounts = .empty,
    has_charges: bool = false,
};

fn fail(diag: ?*Diagnostic, line: usize, message: []const u8) ParseError {
    if (diag) |d| d.* = .{ .line = line, .message = message };
    return error.InvalidPdb;
}

fn field(line: []const u8, start: usize, end: usize) []const u8 {
    if (line.len <= start) return "";
    return line[start..@min(end, line.len)];
}

fn elementFromSymbol(s: []const u8) ?struct { u8, u16 } {
    if (s.len == 0) return null;
    if (s.len == 1 and s[0] == 'D') return .{ 1, 2 };
    if (s.len == 1 and s[0] == 'T') return .{ 1, 3 };
    var buf: [2]u8 = undefined;
    buf[0] = std.ascii.toUpper(s[0]);
    if (s.len == 2) buf[1] = std.ascii.toLower(s[1]);
    const z = element.fromSymbol(buf[0..s.len]) orelse return null;
    return if (z == 0) null else .{ z, 0 };
}

/// Element from columns 77-78, else from the atom name (columns 13-16), as
/// RDKit reads it.
fn atomElement(line: []const u8, is_atom_record: bool) ?struct { u8, u16 } {
    const col = std.mem.trim(u8, field(line, 76, 78), " ");
    if (col.len > 0 and std.ascii.isAlphabetic(col[0])) {
        if (elementFromSymbol(col)) |e| return e;
    }
    const nm = field(line, 12, 16);
    if (nm.len < 2) return null;
    if (std.ascii.isUpper(nm[1])) {
        if (nm[0] == ' ' or std.ascii.isDigit(nm[0])) {
            if (nm[0] == ' ' and nm.len > 2 and std.ascii.isLower(nm[2])) return elementFromSymbol(nm[1..3]);
            return elementFromSymbol(nm[1..2]);
        }
        if (std.ascii.isUpper(nm[0])) {
            // No He, Hf, Hg, Ho or Hs in ATOM records.
            if (nm[0] == 'H' and is_atom_record) return elementFromSymbol("H");
            return elementFromSymbol(nm[0..2]);
        }
    }
    return null;
}

/// Charge from columns 79-80 ("1+", "2-", "+1", "-", ...).
fn atomCharge(line: []const u8) i8 {
    const c = field(line, 78, 80);
    if (c.len == 0) return 0;
    const a = c[0];
    const b: u8 = if (c.len > 1) c[1] else ' ';
    if (a >= '1' and a <= '9') {
        if (b == '-') return -@as(i8, @intCast(a - '0'));
        if (b == '+' or b == ' ') return @intCast(a - '0');
        return 0;
    }
    if (a == '+') return if (b >= '1' and b <= '9') @intCast(b - '0') else if (b == '+') 2 else if (b != '0') 1 else 0;
    if (a == '-') return if (b >= '1' and b <= '9') -@as(i8, @intCast(b - '0')) else if (b == '-') -2 else if (b != '0') -1 else 0;
    if (a == ' ') return if (b >= '1' and b <= '9') @intCast(b - '0') else if (b == '+') 1 else if (b == '-') -1 else 0;
    return 0;
}

fn parseFloatField(line: []const u8, start: usize, end: usize) ?f64 {
    const t = std.mem.trim(u8, field(line, start, end), " ");
    const v = std.fmt.parseFloat(f64, t) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

const BondCounts = std.AutoArrayHashMapUnmanaged([2]u32, [2]u8);

/// Adds the bonds of one `CONECT` line between atoms `serials` knows.
fn addConect(
    arena: Allocator,
    bonds: *BondCounts,
    serials: *const std.AutoHashMapUnmanaged(i32, u32),
    line: []const u8,
    line_no: usize,
    diag: ?*Diagnostic,
) ParseError!void {
    const src_serial = std.fmt.parseInt(i32, std.mem.trim(u8, field(line, 6, 11), " "), 10) catch
        return fail(diag, line_no, "CONECT atom is not a number");
    const src = serials.get(src_serial) orelse return;
    var pos: usize = 11;
    while (pos + 5 <= @min(line.len, 31)) : (pos += 5) {
        const t = std.mem.trim(u8, line[pos .. pos + 5], " ");
        if (t.len == 0) break;
        const dst_serial = std.fmt.parseInt(i32, t, 10) catch return fail(diag, line_no, "CONECT atom is not a number");
        const dst = serials.get(dst_serial) orelse continue;
        if (dst == src) continue;
        const key: [2]u32 = .{ @min(src, dst), @max(src, dst) };
        const gop = try bonds.getOrPut(arena, key);
        if (!gop.found_existing) gop.value_ptr.* = .{ 0, 0 };
        const dir: usize = if (src < dst) 0 else 1;
        gop.value_ptr[dir] +|= 1;
    }
}

fn isAtomLine(line: []const u8) bool {
    return std.mem.startsWith(u8, line, "ATOM  ") or std.mem.startsWith(u8, line, "HETATM");
}

fn isModelLine(line: []const u8) bool {
    return std.mem.startsWith(u8, line, "MODEL") and (line.len == 5 or line[5] == ' ');
}

/// A `CONECT` line outside the models of its entry, with its line in the
/// file.
const SharedLine = struct { line: usize, text: []const u8 };

/// The lines of one model: up to an `ENDMDL`, or to the end of the entry.
const Segment = struct { start: usize, end: usize, line: usize, has_atoms: bool };

/// What lies between two `END` lines of a file.
const Entry = struct {
    /// At least one after `scanEntry`, with or without atoms.
    models: std.ArrayList(Segment) = .empty,
    shared: std.ArrayList(SharedLine) = .empty,
};

/// Splits `text`, up to its first `END` line, into models and the `CONECT`
/// lines outside them. A model begins at `MODEL` or at its first atom and
/// ends at `ENDMDL`, so the `CONECT` lines of a file without models, which
/// follow the atoms, stay with those atoms. `first_line` is the line of the
/// file `text` begins at.
fn scanEntry(allocator: Allocator, text: []const u8, first_line: usize, entry: *Entry) Allocator.Error!void {
    entry.models.clearRetainingCapacity();
    entry.shared.clearRetainingCapacity();
    var in_model = false;
    var seg: Segment = .{ .start = 0, .end = 0, .line = first_line, .has_atoms = false };
    var pos: usize = 0;
    var line_no = first_line;
    while (pos < text.len) : (line_no += 1) {
        const nl = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
        const line = std.mem.trimEnd(u8, text[pos..nl], "\r");
        const next = @min(nl + 1, text.len);
        if (isEndLine(line)) {
            seg.end = pos;
            try entry.models.append(allocator, seg);
            if (!isEndmdlLine(line)) return;
            in_model = false;
            seg = .{ .start = next, .end = next, .line = line_no + 1, .has_atoms = false };
        } else if (isAtomLine(line)) {
            in_model = true;
            seg.has_atoms = true;
        } else if (isModelLine(line)) {
            in_model = true;
        } else if (!in_model and std.mem.startsWith(u8, line, "CONECT")) {
            try entry.shared.append(allocator, .{ .line = line_no, .text = line });
        }
        pos = next;
    }
    seg.end = text.len;
    try entry.models.append(allocator, seg);
}

/// Reads one model: `text` is its segment, which begins at line `first_line`
/// of the file, and `shared` the `CONECT` lines of its entry outside the
/// models (those inside `text` are among them and are skipped here).
fn parseRaw(arena: Allocator, text: []const u8, first_line: usize, shared: []const SharedLine, diag: ?*Diagnostic) ParseError!Raw {
    var raw: Raw = .{};
    var serials: std.AutoHashMapUnmanaged(i32, u32) = .empty;
    var res_name: []const u8 = "";
    var in_model = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = first_line - 1;
    while (lines.next()) |full| {
        line_no += 1;
        const line = std.mem.trimEnd(u8, full, "\r");
        const is_atom = std.mem.startsWith(u8, line, "ATOM  ");
        if (is_atom or std.mem.startsWith(u8, line, "HETATM")) {
            in_model = true;
            if (line.len < 16) continue;
            // Only the first alternate location.
            if (line.len > 16 and line[16] != ' ' and line[16] != 'A' and line[16] != '1') continue;
            const serial = std.fmt.parseInt(i32, std.mem.trim(u8, field(line, 6, 11), " "), 10) catch
                return fail(diag, line_no, "atom serial number is not a number");
            const e = atomElement(line, is_atom) orelse return fail(diag, line_no, "cannot tell the element of the atom");
            var c: Coord = undefined;
            const ranges = [_][2]usize{ .{ 30, 38 }, .{ 38, 46 }, .{ 46, 54 } };
            for (&c, ranges) |*x, r| x.* = parseFloatField(line, r[0], r[1]) orelse return fail(diag, line_no, "coordinate is not a number");
            const q = atomCharge(line);
            raw.has_charges = raw.has_charges or q != 0;
            if (res_name.len == 0) res_name = std.mem.trim(u8, field(line, 17, 20), " ");
            try serials.put(arena, serial, @intCast(raw.atoms.items.len));
            try raw.atoms.append(arena, .{ .serial = serial, .atomic_num = e[0], .isotope = e[1], .charge = q, .coord = c });
        } else if (isModelLine(line)) {
            in_model = true;
        } else if (std.mem.startsWith(u8, line, "CONECT")) {
            if (in_model) try addConect(arena, &raw.bonds, &serials, line, line_no, diag);
        } else if (std.mem.startsWith(u8, line, "COMPND") and raw.name.len == 0) {
            raw.name = std.mem.trim(u8, field(line, 10, line.len), " ");
        }
    }
    if (shared.len > 0) {
        // A bond listed in the model and outside it is the same bond, not
        // a bond of twice the order: the larger count of the two stands.
        var outside: BondCounts = .empty;
        for (shared) |s| try addConect(arena, &outside, &serials, s.text, s.line, diag);
        for (outside.keys(), outside.values()) |k, v| {
            const gop = try raw.bonds.getOrPut(arena, k);
            if (!gop.found_existing) gop.value_ptr.* = .{ 0, 0 };
            for (gop.value_ptr, v) |*have, more| have.* = @max(have.*, more);
        }
    }
    if (raw.name.len == 0) raw.name = res_name;
    return raw;
}

fn toMol(allocator: Allocator, raw: *Raw, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const atoms = raw.atoms.items;
    const n = atoms.len;
    const coords = try arena.alloc(Coord, n);
    const z = try arena.alloc(u8, n);
    var has_h = false;
    for (atoms, 0..) |a, i| {
        coords[i] = a.coord;
        z[i] = a.atomic_num;
        has_h = has_h or a.atomic_num == 1;
    }

    var pairs: std.ArrayList(determine_bonds.Pair) = .empty;
    var orders: std.ArrayList(u8) = .empty;
    for (raw.bonds.keys(), raw.bonds.values()) |k, v| {
        try pairs.append(arena, k);
        try orders.append(arena, std.math.clamp(@max(v[0], v[1]), 1, 3));
    }
    // CONECT records that list single bonds are taken to list them all;
    // otherwise (none, or only bonds of higher order, as RDKit writes with
    // flavor 2) the single bonds come from the distances.
    var lists_single = false;
    for (orders.items) |o| lists_single = lists_single or o == 1;
    if (options.proximity_bonds and !lists_single) {
        const found = try determine_bonds.connect(arena, z, coords, .{});
        for (found) |p| {
            if (raw.bonds.contains(p)) continue;
            try pairs.append(arena, p);
            try orders.append(arena, 1);
        }
    }
    var multiple = false;
    for (orders.items) |o| multiple = multiple or o > 1;

    const specs = try arena.alloc(builder.AtomSpec, n);
    for (atoms, 0..) |a, i| specs[i] = .{ .atomic_num = a.atomic_num, .isotope = a.isotope, .formal_charge = a.charge };
    var model: builder.HydrogenModel = .implicit;
    if (options.bond_orders and options.sanitize and has_h and !multiple and n > 1) {
        const charges = try arena.alloc(?i8, n);
        for (atoms, 0..) |a, i| charges[i] = if (raw.has_charges) a.charge else null;
        var ddiag: determine_bonds.Diagnostic = .{};
        const result = determine_bonds.assignOrders(arena, .{
            .atomic_nums = z,
            .bonds = pairs.items,
            .charges = charges,
            .total_charge = null,
            .max_steps = options.max_steps,
            .diagnostic = &ddiag,
        }) catch |err| {
            if (diag) |d| d.* = .{ .atom = ddiag.atom, .message = ddiag.message };
            return err;
        };
        @memcpy(orders.items, result.orders);
        for (specs, result.charges) |*s, q| s.formal_charge = q;
        model = .complete;
    }

    const bonds = try arena.alloc(builder.BondSpec, pairs.items.len);
    for (pairs.items, orders.items, 0..) |p, o, i| bonds[i] = .{ .begin = p[0], .end = p[1], .order = switch (o) {
        2 => .double,
        3 => .triple,
        else => .single,
    } };
    var planar = true;
    for (coords) |c| planar = planar and c[2] == 0;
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
    if (model == .complete) {
        const classes = try determine_bonds.connectivityClasses(arena, z, pairs.items);
        _ = try determine_bonds.clearResonanceStereo(allocator, &m, classes, rows);
    }
    return m;
}

/// Reads the atoms of `text` up to the first `END` or `ENDMDL` line as one
/// molecule: the first model of a file with several, with the `CONECT`
/// records that follow the last `ENDMDL` (up to `END`).
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var entry: Entry = .{};
    try scanEntry(arena, text, 1, &entry);
    const first = entry.models.items[0];
    var raw = try parseRaw(arena, text[first.start..first.end], first.line, entry.shared.items, diag);
    return toMol(allocator, &raw, options, diag);
}

fn isEndLine(line: []const u8) bool {
    const t = std.mem.trimEnd(u8, line, " \r");
    return std.mem.eql(u8, t, "END") or isEndmdlLine(t);
}

fn isEndmdlLine(line: []const u8) bool {
    return std.mem.startsWith(u8, line, "ENDMDL");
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

/// Reads the molecules of a PDB file one by one, each ending at `END` or
/// `ENDMDL`. `CONECT` records outside the models (after the last `ENDMDL`,
/// before the first `MODEL`) go to every model up to the next `END` that
/// has their serial numbers. To see them before the first model is
/// returned, the reader holds the lines up to the next `END` in memory: one
/// record of a file of `END`-terminated records, all the models of a file
/// that has `MODEL` and `ENDMDL`. A record that cannot be read is consumed
/// before its error is returned.
pub const Reader = struct {
    allocator: Allocator,
    input: *std.Io.Reader,
    options: ReadOptions,
    /// The lines up to the next `END`, which `entry` points into.
    buffer: std.ArrayList(u8) = .empty,
    entry: Entry = .{},
    next_model: usize = 0,
    diagnostic: Diagnostic = .{},
    lines_read: usize = 0,
    /// Line of the file the record returned last begins at.
    record_line: usize = 0,
    at_end: bool = false,

    pub const ReadError = Error || error{ ReadFailed, StreamTooLong };

    pub fn init(allocator: Allocator, input: *std.Io.Reader, options: ReadOptions) Reader {
        return .{ .allocator = allocator, .input = input, .options = options };
    }

    pub fn deinit(self: *Reader) void {
        self.buffer.deinit(self.allocator);
        self.entry.models.deinit(self.allocator);
        self.entry.shared.deinit(self.allocator);
        self.* = undefined;
    }

    /// Fills `buffer` with the lines up to the next `END` and splits them
    /// into models.
    fn readEntry(self: *Reader) ReadError!void {
        self.buffer.clearRetainingCapacity();
        self.entry.models.clearRetainingCapacity();
        self.entry.shared.clearRetainingCapacity();
        self.next_model = 0;
        const first_line = self.lines_read + 1;
        while (true) {
            const line = try self.input.takeDelimiter('\n') orelse {
                self.at_end = true;
                break;
            };
            self.lines_read += 1;
            if (isEndLine(line) and !isEndmdlLine(line)) break;
            try self.buffer.appendSlice(self.allocator, line);
            try self.buffer.append(self.allocator, '\n');
        }
        try scanEntry(self.allocator, self.buffer.items, first_line, &self.entry);
    }

    /// The next model that has atoms.
    fn nextSegment(self: *Reader) ReadError!?Segment {
        while (true) {
            while (self.next_model < self.entry.models.items.len) {
                const seg = self.entry.models.items[self.next_model];
                self.next_model += 1;
                if (seg.has_atoms) return seg;
            }
            if (self.at_end) return null;
            try self.readEntry();
        }
    }

    pub fn next(self: *Reader) ReadError!?Record {
        self.diagnostic = .{};
        const seg = try self.nextSegment() orelse return null;
        self.record_line = seg.line;
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        var raw = try parseRaw(arena_state.allocator(), self.buffer.items[seg.start..seg.end], seg.line, self.entry.shared.items, &self.diagnostic);
        const name = try self.allocator.dupe(u8, raw.name);
        errdefer self.allocator.free(name);
        const m = try toMol(self.allocator, &raw, self.options, &self.diagnostic);
        return .{ .mol = m, .name = name, .allocator = self.allocator };
    }
};

// ---------------------------------------------------------------------------
// Writing

pub const WriteError = error{
    /// The molecule has no coordinates.
    NoCoordinates,
    /// A coordinate does not fit the 8 columns of the format (at least
    /// -999.999 and at most 9999.999 after rounding).
    CoordinateOutOfRange,
    /// More atoms than the 5-column serial numbers can count (99,999).
    TooManyAtoms,
} || std.Io.Writer.Error || Allocator.Error;

/// The most atoms a PDB file can number.
pub const max_atoms: usize = 99_999;

fn fitsColumns(x: f64) bool {
    // `{d:>8.3}` takes 8 columns from -999.999 to 9999.999.
    return x > -999.9995 and x < 9999.9995;
}

/// Writes one molecule as `HETATM` records of a residue `UNL`, with
/// `CONECT` records that list a double bond twice and a triple bond three
/// times (aromatic bonds are kekulized), as RDKit does, and `END`. Atoms
/// are written as they are: hydrogens kept only as counts are left out.
/// Nothing is written for a molecule whose atoms or coordinates do not fit
/// the fixed columns.
pub fn write(allocator: Allocator, out: *std.Io.Writer, m: *const Mol, name: []const u8) WriteError!void {
    const coords = m.coords orelse return error.NoCoordinates;
    if (m.numAtoms() > max_atoms) return error.TooManyAtoms;
    for (coords) |c| {
        if (!fitsColumns(c[0]) or !fitsColumns(c[1]) or (m.coords_3d and !fitsColumns(c[2]))) return error.CoordinateOutOfRange;
    }
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var kekule = try m.clone(arena);
    var has_aromatic = false;
    for (kekule.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        valence.update(&kekule, false, null) catch {};
        kekulize.kekulize(arena, &kekule, try kekule.ringInfo()) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        };
    }

    if (name.len > 0) {
        try out.writeAll("COMPND    ");
        for (name) |c| try out.writeByte(if (c == '\n' or c == '\r') ' ' else c);
        try out.writeByte('\n');
    }
    var per_element: [256]u32 = @splat(0);
    for (m.atoms.items, coords, 0..) |a, c, i| {
        per_element[a.atomic_num] += 1;
        const sym = if (a.atomic_num == 0) "*" else a.symbol();
        var name_buf: [8]u8 = undefined;
        const atom_name = std.fmt.bufPrint(&name_buf, "{s}{d}", .{ sym, per_element[a.atomic_num] }) catch sym;
        var padded: [4]u8 = @splat(' ');
        // One-letter elements start in column 14, as in the PDB.
        const offset: usize = if (sym.len == 1 and atom_name.len < 4) 1 else 0;
        const len = @min(atom_name.len, 4 - offset);
        @memcpy(padded[offset .. offset + len], atom_name[0..len]);
        var upper: [2]u8 = undefined;
        const el = std.ascii.upperString(&upper, sym[0..@min(sym.len, 2)]);
        var charge: [2]u8 = @splat(' ');
        if (a.formal_charge != 0 and @abs(a.formal_charge) <= 9) {
            charge[0] = '0' + @as(u8, @intCast(@abs(a.formal_charge)));
            charge[1] = if (a.formal_charge > 0) '+' else '-';
        }
        try out.print("HETATM{d:>5} {s} UNL     1    {d:>8.3}{d:>8.3}{d:>8.3}  1.00  0.00          {s:>2}{s}\n", .{
            i + 1, padded, c[0], c[1], if (m.coords_3d) c[2] else 0.0, el, charge,
        });
    }
    // CONECT: every bond from both ends, repeated by its order.
    for (0..kekule.numAtoms()) |i| {
        var list: std.ArrayList(u32) = .empty;
        for (kekule.bondsOf(@intCast(i))) |bi| {
            const b = kekule.bonds.items[bi];
            const times: usize = switch (b.order) {
                .double => 2,
                .triple => 3,
                .zero => 0,
                else => 1,
            };
            for (0..times) |_| try list.append(arena, b.other(@intCast(i)));
        }
        var k: usize = 0;
        while (k < list.items.len) : (k += 4) {
            try out.print("CONECT{d:>5}", .{i + 1});
            for (list.items[k..@min(k + 4, list.items.len)]) |o| try out.print("{d:>5}", .{o + 1});
            try out.writeByte('\n');
        }
    }
    try out.writeAll("END\n");
}

/// `write` into a string owned by the caller.
pub fn writeAlloc(allocator: Allocator, m: *const Mol, name: []const u8) (error{ NoCoordinates, CoordinateOutOfRange, TooManyAtoms } || Allocator.Error)![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    write(allocator, &aw.writer, m, name) catch |err| switch (err) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
        error.NoCoordinates, error.CoordinateOutOfRange, error.TooManyAtoms => |e| return e,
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

// L-alanine as RDKit writes it (MolToPDBBlock with hydrogens).
const alanine =
    \\HETATM    1  C1  UNL     1      -1.167  -0.685  -0.507  1.00  0.00           C
    \\HETATM    2  C2  UNL     1      -0.207   0.130   0.360  1.00  0.00           C
    \\HETATM    3  N1  UNL     1      -0.655   1.507   0.238  1.00  0.00           N
    \\HETATM    4  C3  UNL     1       1.198  -0.044  -0.095  1.00  0.00           C
    \\HETATM    5  O1  UNL     1       1.834   0.959  -0.518  1.00  0.00           O
    \\HETATM    6  O2  UNL     1       1.801  -1.312  -0.049  1.00  0.00           O
    \\HETATM    7  H1  UNL     1      -1.604   0.008  -1.240  1.00  0.00           H
    \\HETATM    8  H2  UNL     1      -0.632  -1.535  -0.938  1.00  0.00           H
    \\HETATM    9  H3  UNL     1      -1.920  -1.116   0.204  1.00  0.00           H
    \\HETATM   10  H4  UNL     1      -0.244  -0.224   1.410  1.00  0.00           H
    \\HETATM   11  H5  UNL     1       0.173   2.095   0.484  1.00  0.00           H
    \\HETATM   12  H6  UNL     1      -1.343   1.657   1.009  1.00  0.00           H
    \\HETATM   13  H7  UNL     1       2.765  -1.439  -0.359  1.00  0.00           H
    \\CONECT    1    2    7    8    9
    \\CONECT    2    3    4   10
    \\CONECT    3   11   12
    \\CONECT    4    5    5    6
    \\CONECT    6   13
    \\END
    \\
;

test "bond orders from CONECT, from the solver and from distances" {
    try expectSmiles("C[C@H](N)C(=O)O", alanine, .{});
    // Without the repeated CONECT entry the solver finds the C=O.
    const single = try std.mem.replaceOwned(u8, testing.allocator, alanine, "CONECT    4    5    5    6", "CONECT    4    5    6");
    defer testing.allocator.free(single);
    try expectSmiles("C[C@H](N)C(=O)O", single, .{});
    // Without CONECT records at all.
    const start = std.mem.indexOf(u8, alanine, "CONECT").?;
    const bare = try std.mem.concat(testing.allocator, u8, &.{ alanine[0..start], "END\n" });
    defer testing.allocator.free(bare);
    try expectSmiles("C[C@H](N)C(=O)O", bare, .{});
}

test "the writer and several records" {
    var m = try parse(testing.allocator, alanine, .{ .remove_hs = false }, null);
    defer m.deinit();
    const text = try writeAlloc(testing.allocator, &m, "alanine");
    defer testing.allocator.free(text);
    const two = try std.mem.concat(testing.allocator, u8, &.{ text, text });
    defer testing.allocator.free(two);
    var input: std.Io.Reader = .fixed(two);
    var reader = Reader.init(testing.allocator, &input, .{});
    defer reader.deinit();
    var k: usize = 0;
    while (try reader.next()) |r| {
        var rec = r;
        defer rec.deinit();
        try testing.expectEqualStrings("alanine", rec.name);
        const smiles = try smiles_writer.write(testing.allocator, &rec.mol, .{});
        defer testing.allocator.free(smiles);
        try testing.expectEqualStrings("C[C@H](N)C(=O)O", smiles);
        k += 1;
    }
    try testing.expectEqual(@as(usize, 2), k);
}

// Carbon and oxygen 3 A apart: bonded only where a CONECT record says so.
fn farPair(comptime first: comptime_int, comptime second: comptime_int) []const u8 {
    return std.fmt.comptimePrint(
        "HETATM{d:>5}  C1  UNL     1       0.000   0.000   0.000  1.00  0.00           C\n" ++
            "HETATM{d:>5}  O1  UNL     1       3.000   0.000   0.000  1.00  0.00           O\n",
        .{ first, second },
    );
}

fn expectRecords(expected: []const []const u8, text: []const u8) !void {
    var input: std.Io.Reader = .fixed(text);
    var reader = Reader.init(testing.allocator, &input, .{});
    defer reader.deinit();
    var k: usize = 0;
    while (try reader.next()) |r| {
        var rec = r;
        defer rec.deinit();
        const smiles = try smiles_writer.write(testing.allocator, &rec.mol, .{});
        defer testing.allocator.free(smiles);
        try testing.expect(k < expected.len);
        try testing.expectEqualStrings(expected[k], smiles);
        k += 1;
    }
    try testing.expectEqual(expected.len, k);
    // `parse` reads the first of them.
    try expectSmiles(expected[0], text, .{});
}

test "CONECT records outside the models go to every model" {
    const pair = comptime farPair(1, 2);
    const m1 = "MODEL        1\n" ++ pair ++ "ENDMDL\n";
    const m2 = "MODEL        2\n" ++ pair ++ "ENDMDL\n";
    // Issue 180: after the last ENDMDL, where the format puts them.
    try expectRecords(&.{ "CO", "CO" }, m1 ++ m2 ++ "CONECT    1    2\nCONECT    2    1\nEND\n");
    // No END line, and no MODEL lines.
    try expectRecords(&.{ "CO", "CO" }, m1 ++ m2 ++ "CONECT    1    2\n");
    try expectRecords(&.{ "CO", "CO" }, pair ++ "ENDMDL\n" ++ pair ++ "ENDMDL\nCONECT    1    2\nEND\n");
    // Before the first MODEL.
    try expectRecords(&.{ "CO", "CO" }, "CONECT    1    2\n" ++ m1 ++ m2 ++ "END\n");
    // Inside a model: that model's alone.
    const m1_own = "MODEL        1\n" ++ pair ++ "CONECT    1    2\nENDMDL\n";
    try expectRecords(&.{ "CO", "C.O" }, m1_own ++ m2 ++ "END\n");
    // Inside and outside: one bond, not a double bond.
    try expectRecords(&.{ "CO", "CO" }, m1_own ++ m2 ++ "CONECT    1    2\nEND\n");
    // Repeated entries are a bond order, in every model.
    try expectRecords(&.{ "C=O", "C=O" }, m1 ++ m2 ++ "CONECT    1    2    2\nCONECT    2    1    1\nEND\n");
    // Models numbered on: each takes the records with its serial numbers.
    const m2_on = "MODEL        2\n" ++ comptime farPair(3, 4) ++ "ENDMDL\n";
    try expectRecords(&.{ "C.O", "CO" }, m1 ++ m2_on ++ "CONECT    3    4\nEND\n");
    try expectRecords(&.{ "CO", "C=O" }, m1 ++ m2_on ++ "CONECT    1    2\nCONECT    3    4    4\nEND\n");
    // END closes the entry: records after it are another file's.
    try expectRecords(&.{ "C.O", "C.O", "CO" }, m1 ++ m2 ++ "END\n" ++ pair ++ "CONECT    1    2\nEND\n");
    // Without models nothing changes: each record keeps its own.
    try expectRecords(&.{ "CO", "C.O" }, pair ++ "CONECT    1    2\nEND\n" ++ pair ++ "END\n");
    try expectRecords(&.{ "C.O", "CO" }, pair ++ "END\n" ++ pair ++ "CONECT    1    2\nEND\n");
}

test "the line of an error in a later model or in a shared CONECT record" {
    const pair = comptime farPair(1, 2);
    const bad = "HETATM    1  C1  UNL     1       0.000     abc   0.000  1.00  0.00           C\n";
    {
        var input: std.Io.Reader = .fixed("MODEL        1\n" ++ pair ++ "ENDMDL\nMODEL        2\n" ++ bad ++ "ENDMDL\n" ++ pair ++ "END\n");
        var reader = Reader.init(testing.allocator, &input, .{});
        defer reader.deinit();
        var first = (try reader.next()).?;
        first.deinit();
        try testing.expectError(error.InvalidPdb, reader.next());
        try testing.expectEqual(@as(?usize, 6), reader.diagnostic.line);
        // The record after the bad one is still read.
        var third = (try reader.next()).?;
        third.deinit();
        try testing.expectEqual(@as(usize, 8), reader.record_line);
        try testing.expectEqual(@as(?Record, null), try reader.next());
    }
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidPdb, parse(testing.allocator, "MODEL        1\n" ++ pair ++ "ENDMDL\nCONECT    1    x\n", .{}, &diag));
    try testing.expectEqual(@as(?usize, 5), diag.line);
}

test "charges and elements" {
    try testing.expectEqual(@as(i8, 1), atomCharge("HETATM    1  N1  UNL     1      -1.167  -0.685  -0.507  1.00  0.00           N1+"));
    try testing.expectEqual(@as(i8, -2), atomCharge("HETATM    1  O1  UNL     1      -1.167  -0.685  -0.507  1.00  0.00           O2-"));
    try testing.expectEqual(@as(u8, 17), atomElement("HETATM    1 CL1  UNL     1      -1.167  -0.685  -0.507", false).?[0]);
    try testing.expectEqual(@as(u8, 6), atomElement("ATOM      1  CA  ALA A   1      -1.167  -0.685  -0.507", true).?[0]);
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidPdb, parse(testing.allocator, "HETATM    1  C1  UNL     1      -1.167  abc  -0.507\n", .{}, &diag));
    try testing.expectEqual(@as(?usize, 1), diag.line);
}

test "coordinates that do not fit the columns are refused" {
    // Audit: -1234.000 took nine columns and the file could not be read back.
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    _ = try m.addAtom(.{ .atomic_num = 8 });
    try m.setCoords(&.{.{ -1234.0, 0, 0 }}, true);
    try testing.expectError(error.CoordinateOutOfRange, writeAlloc(testing.allocator, &m, ""));
    try m.setCoords(&.{.{ 12345.0, 0, 0 }}, true);
    try testing.expectError(error.CoordinateOutOfRange, writeAlloc(testing.allocator, &m, ""));
    try m.setCoords(&.{.{ -999.999, 9999.999, 0 }}, true);
    const text = try writeAlloc(testing.allocator, &m, "");
    defer testing.allocator.free(text);
    var back = try parse(testing.allocator, text, .{}, null);
    defer back.deinit();
    try testing.expectEqual(@as(f64, -999.999), back.coords.?[0][0]);
}
