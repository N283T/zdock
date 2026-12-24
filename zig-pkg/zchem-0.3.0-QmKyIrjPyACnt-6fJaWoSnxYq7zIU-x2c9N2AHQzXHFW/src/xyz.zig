//! XYZ files: an atom count, a comment line, and one line per atom with its
//! element and Cartesian coordinates in angstroms. A file may hold several
//! frames one after the other.
//!
//! XYZ has no bonds. As RDKit's `MolFromXYZBlock` the reader can return the
//! bare atoms (`Bonds.none`); by default it goes on as `rdDetermineBonds`
//! does, with connectivity from the distances and bond orders and charges
//! for a net charge (`determine_bonds`), and then the usual perception, so
//! that chirality and cis/trans come from the geometry.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const builder = @import("builder.zig");
const sanitize_mod = @import("sanitize.zig");
const determine_bonds = @import("determine_bonds.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;

pub const Bonds = enum {
    /// Atoms only, as in the file: no bonds and no perception.
    none,
    /// Single bonds between close atoms, no perception.
    connectivity,
    /// Bond orders and charges as well, then perception.
    orders,
};

pub const ReadOptions = struct {
    bonds: Bonds = .orders,
    /// Net charge of each frame for `Bonds.orders`; null for as few charges
    /// as the bonds allow.
    charge: ?i32 = 0,
    connect: determine_bonds.ConnectOptions = .{},
    max_steps: usize = determine_bonds.default_max_steps,
    /// Run perception after the bond orders (stereo, aromaticity).
    sanitize: bool = true,
    /// Fold hydrogen atoms into hydrogen counts.
    remove_hs: bool = true,
};

pub const Diagnostic = struct {
    /// Line of the input, starting at 1, for format errors.
    line: ?usize = null,
    /// Atom (row of the frame, from 0) for chemistry errors.
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

pub const ParseError = error{
    /// Not a valid XYZ frame; see `Diagnostic.line`.
    InvalidXyz,
} || Allocator.Error;

pub const Error = ParseError || determine_bonds.Error || builder.Error;

/// One frame as read: elements, positions and the comment line.
pub const Frame = struct {
    atomic_nums: []u8,
    coords: []Coord,
    comment: []u8,

    pub fn deinit(self: *Frame, allocator: Allocator) void {
        allocator.free(self.atomic_nums);
        allocator.free(self.coords);
        allocator.free(self.comment);
        self.* = undefined;
    }
};

/// Element of an XYZ atom field: a symbol in any case, or an atomic number.
pub fn parseElement(field: []const u8) ?u8 {
    if (field.len == 0) return null;
    if (std.ascii.isDigit(field[0])) {
        const z = std.fmt.parseInt(u8, field, 10) catch return null;
        return if (z >= 1 and z <= element.max_atomic_num) z else null;
    }
    if (field.len > 2) return null;
    var buf: [2]u8 = undefined;
    buf[0] = std.ascii.toUpper(field[0]);
    if (field.len == 2) buf[1] = std.ascii.toLower(field[1]);
    const z = element.fromSymbol(buf[0..field.len]) orelse return null;
    return if (z == 0) null else z;
}

fn fail(diag: ?*Diagnostic, line: usize, message: []const u8) ParseError {
    if (diag) |d| d.* = .{ .line = line, .message = message };
    return error.InvalidXyz;
}

fn parseCount(line: []const u8) ?usize {
    const t = std.mem.trim(u8, line, " \t\r");
    return std.fmt.parseInt(usize, t, 10) catch null;
}

fn parseAtomLine(line: []const u8) ?struct { u8, Coord } {
    var it = std.mem.tokenizeAny(u8, line, " \t\r");
    const sym = it.next() orelse return null;
    const z = parseElement(sym) orelse return null;
    var c: Coord = undefined;
    for (&c) |*x| {
        const field = it.next() orelse return null;
        x.* = std.fmt.parseFloat(f64, field) catch return null;
        if (!std.math.isFinite(x.*)) return null;
    }
    return .{ z, c };
}

/// Reads the first frame of `text`. Line numbers in the diagnostic count
/// from 1.
pub fn parseFrame(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Frame {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    var count_line: []const u8 = "";
    while (lines.next()) |l| {
        line_no += 1;
        if (std.mem.trim(u8, l, " \t\r").len != 0) {
            count_line = l;
            break;
        }
    } else return fail(diag, line_no, "no atom count");
    const n = parseCount(count_line) orelse return fail(diag, line_no, "atom count is not a number");
    line_no += 1;
    const comment = std.mem.trimEnd(u8, lines.next() orelse return fail(diag, line_no, "missing comment line"), "\r");
    // Grown as atom lines are read: the count alone must not decide how
    // much memory is taken.
    var atomic_nums: std.ArrayList(u8) = .empty;
    defer atomic_nums.deinit(allocator);
    var coords: std.ArrayList(Coord) = .empty;
    defer coords.deinit(allocator);
    for (0..n) |_| {
        line_no += 1;
        const l = lines.next() orelse return fail(diag, line_no, "fewer atom lines than the count says");
        const parsed = parseAtomLine(l) orelse return fail(diag, line_no, "atom line needs an element and three coordinates");
        try atomic_nums.append(allocator, parsed[0]);
        try coords.append(allocator, parsed[1]);
    }
    var frame: Frame = .{ .atomic_nums = &.{}, .coords = &.{}, .comment = try allocator.dupe(u8, comment) };
    errdefer allocator.free(frame.comment);
    frame.atomic_nums = try atomic_nums.toOwnedSlice(allocator);
    errdefer allocator.free(frame.atomic_nums);
    frame.coords = try coords.toOwnedSlice(allocator);
    return frame;
}

/// Turns elements and positions into a molecule, with bonds as asked for.
pub fn toMol(allocator: Allocator, atomic_nums: []const u8, coords: []const Coord, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (atomic_nums) |z| _ = try m.addAtom(.{ .atomic_num = z, .no_implicit = true });
    try m.setCoords(coords, true);
    if (options.bonds == .none) return m;
    try determine_bonds.determineConnectivity(allocator, &m, options.connect);
    if (options.bonds == .connectivity) return m;
    var ddiag: determine_bonds.Diagnostic = .{};
    const pairs = try allocator.alloc(determine_bonds.Pair, m.numBonds());
    defer allocator.free(pairs);
    for (m.bonds.items, pairs) |b, *p| p.* = .{ b.begin, b.end };
    const classes = try determine_bonds.connectivityClasses(allocator, atomic_nums, pairs);
    defer allocator.free(classes);
    if (m.numAtoms() > 1) {
        determine_bonds.determineBondOrders(allocator, &m, .{
            .charge = options.charge,
            .max_steps = options.max_steps,
            .diagnostic = &ddiag,
        }) catch |err| {
            if (diag) |d| d.* = .{ .atom = ddiag.atom, .message = ddiag.message };
            return err;
        };
    } else if (m.numAtoms() == 1) {
        // A lone atom: an ion when the charge says so.
        m.atoms.items[0].formal_charge = @intCast(std.math.clamp(options.charge orelse 0, -8, 8));
    }
    if (!options.sanitize) return m;
    var atom: ?AtomIdx = null;
    var message: []const u8 = "";
    const origin = try allocator.alloc(AtomIdx, m.numAtoms());
    defer allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    builder.perceive(allocator, &m, .{ .remove_hs = options.remove_hs, .origin = origin, .atom = &atom, .message = &message }) catch |err| {
        if (diag) |d| d.* = .{ .atom = if (atom) |a| origin[a] else null, .message = message };
        return err;
    };
    _ = try determine_bonds.clearResonanceStereo(allocator, &m, classes, origin);
    return m;
}

/// Reads the first frame of `text` as a molecule.
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions, diag: ?*Diagnostic) Error!Mol {
    var frame = try parseFrame(allocator, text, diag);
    defer frame.deinit(allocator);
    return toMol(allocator, frame.atomic_nums, frame.coords, options, diag);
}

pub const Record = struct {
    mol: Mol,
    /// The comment line.
    name: []u8,
    allocator: Allocator,

    pub fn deinit(self: *Record) void {
        self.mol.deinit();
        self.allocator.free(self.name);
        self.* = undefined;
    }
};

/// Reads the frames of an XYZ file one by one. A frame that cannot be
/// turned into a molecule is consumed before its error is returned; a
/// frame whose count line is not a number ends the input.
pub const Reader = struct {
    allocator: Allocator,
    input: *std.Io.Reader,
    options: ReadOptions,
    diagnostic: Diagnostic = .{},
    lines_read: usize = 0,
    at_end: bool = false,

    pub const ReadError = Error || error{ ReadFailed, StreamTooLong };

    pub fn init(allocator: Allocator, input: *std.Io.Reader, options: ReadOptions) Reader {
        return .{ .allocator = allocator, .input = input, .options = options };
    }

    fn line(self: *Reader) ReadError!?[]u8 {
        const l = try self.input.takeDelimiter('\n') orelse return null;
        self.lines_read += 1;
        return l;
    }

    pub fn next(self: *Reader) ReadError!?Record {
        self.diagnostic = .{};
        if (self.at_end) return null;
        const count_line = while (try self.line()) |l| {
            if (std.mem.trim(u8, l, " \t\r").len != 0) break l;
        } else {
            self.at_end = true;
            return null;
        };
        const n = parseCount(count_line) orelse {
            self.at_end = true;
            return fail(&self.diagnostic, self.lines_read, "atom count is not a number");
        };
        const comment_line = try self.line() orelse {
            self.at_end = true;
            return fail(&self.diagnostic, self.lines_read + 1, "missing comment line");
        };
        const name = try self.allocator.dupe(u8, std.mem.trimEnd(u8, comment_line, "\r"));
        errdefer self.allocator.free(name);
        // Grown as atom lines are read: the count alone must not decide how
        // much memory is taken.
        var z: std.ArrayList(u8) = .empty;
        defer z.deinit(self.allocator);
        var coords: std.ArrayList(Coord) = .empty;
        defer coords.deinit(self.allocator);
        var bad: ?usize = null;
        for (0..n) |_| {
            const l = try self.line() orelse {
                self.at_end = true;
                return fail(&self.diagnostic, self.lines_read + 1, "fewer atom lines than the count says");
            };
            if (parseAtomLine(l)) |p| {
                if (bad == null) {
                    try z.append(self.allocator, p[0]);
                    try coords.append(self.allocator, p[1]);
                }
            } else if (bad == null) bad = self.lines_read;
        }
        if (bad) |b| return fail(&self.diagnostic, b, "atom line needs an element and three coordinates");
        const m = try toMol(self.allocator, z.items, coords.items, self.options, &self.diagnostic);
        return .{ .mol = m, .name = name, .allocator = self.allocator };
    }
};

pub const WriteError = error{
    /// The molecule has no coordinates.
    NoCoordinates,
} || std.Io.Writer.Error;

/// Writes one frame. The atoms are written as they are in the molecule:
/// hydrogens folded into counts have no position and are left out, so a
/// complete geometry needs a molecule read or embedded with its hydrogens
/// kept. 2D coordinates are written with z = 0.
pub fn write(out: *std.Io.Writer, m: *const Mol, comment: []const u8) WriteError!void {
    const coords = m.coords orelse return error.NoCoordinates;
    try out.print("{d}\n", .{m.numAtoms()});
    for (comment) |c| try out.writeByte(if (c == '\n' or c == '\r') ' ' else c);
    try out.writeByte('\n');
    for (m.atoms.items, coords) |a, c| {
        const sym = if (a.atomic_num == 0) "X" else a.symbol();
        try out.print("{s:<3}{d:>15.6}{d:>15.6}{d:>15.6}\n", .{ sym, c[0], c[1], if (m.coords_3d) c[2] else 0.0 });
    }
}

/// `write` into a string owned by the caller.
pub fn writeAlloc(allocator: Allocator, m: *const Mol, comment: []const u8) (WriteError || Allocator.Error)![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    write(&aw.writer, m, comment) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        error.NoCoordinates => return error.NoCoordinates,
    };
    return aw.toOwnedSlice();
}

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

const methanol =
    \\6
    \\methanol
    \\C     -0.3713   0.0122   0.0028
    \\O      0.9713   0.3946  -0.2013
    \\h     -0.9897   0.8936   0.2016
    \\H     -0.4021  -0.6797   0.8579
    \\H     -0.7735  -0.4979  -0.8749
    \\1      1.5652  -0.1229   0.0140
    \\
;

test "read a frame with bonds perceived" {
    var m = try parse(testing.allocator, methanol, .{}, null);
    defer m.deinit();
    const smiles = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings("CO", smiles);
    try testing.expect(m.coords_3d);

    var bare = try parse(testing.allocator, methanol, .{ .bonds = .none }, null);
    defer bare.deinit();
    try testing.expectEqual(@as(u32, 6), bare.numAtoms());
    try testing.expectEqual(@as(u32, 0), bare.numBonds());
}

test "frames one after the other and the writer" {
    const two = methanol ++ "\n" ++ methanol;
    var input: std.Io.Reader = .fixed(two);
    var reader = Reader.init(testing.allocator, &input, .{ .remove_hs = false });
    defer _ = &reader;
    var n: usize = 0;
    while (try reader.next()) |r| {
        var rec = r;
        defer rec.deinit();
        try testing.expectEqualStrings("methanol", rec.name);
        try testing.expectEqual(@as(u32, 6), rec.mol.numAtoms());
        const text = try writeAlloc(testing.allocator, &rec.mol, rec.name);
        defer testing.allocator.free(text);
        var again = try parse(testing.allocator, text, .{}, null);
        defer again.deinit();
        const smiles = try smiles_writer.write(testing.allocator, &again, .{});
        defer testing.allocator.free(smiles);
        try testing.expectEqualStrings("CO", smiles);
        n += 1;
    }
    try testing.expectEqual(@as(usize, 2), n);
}

test "format errors" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidXyz, parse(testing.allocator, "2\nx\nC 0 0 0\n", .{}, &diag));
    try testing.expectEqual(@as(?usize, 4), diag.line);
    try testing.expectError(error.InvalidXyz, parse(testing.allocator, "1\nx\nQq 0 0 0\n", .{}, &diag));
    try testing.expectEqual(@as(?usize, 3), diag.line);
    try testing.expectError(error.InvalidXyz, parse(testing.allocator, "one\n", .{}, &diag));
}

test "a huge atom count takes no memory before the atoms are there" {
    // Audit: the count was allocated for up front (2.5 GB for this text).
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const text = "100000000\n\nC 0 0 0";
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidXyz, parseFrame(fba.allocator(), text, &diag));
    try testing.expectEqualStrings("fewer atom lines than the count says", diag.message);
    fba.reset();
    var input: std.Io.Reader = .fixed(text);
    var reader = Reader.init(fba.allocator(), &input, .{});
    try testing.expectError(error.InvalidXyz, reader.next());
    try testing.expectEqualStrings("fewer atom lines than the count says", reader.diagnostic.message);
}
