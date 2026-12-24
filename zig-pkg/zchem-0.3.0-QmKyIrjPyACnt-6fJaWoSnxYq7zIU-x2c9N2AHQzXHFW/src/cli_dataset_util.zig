//! What the dataset commands (`featurize`, `split`, `dataset`, `sdf`) share:
//! argument reading, input and output files, and the lines of a SMILES file.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const cli_common = @import("cli_common.zig");

pub const Error = error{Usage} || Io.Writer.Error;

pub const Args = struct {
    args: []const []const u8,
    next: usize = 0,
    stderr: *Io.Writer,
    command: []const u8,
    /// The input file `Input.open` opened, which `Output.create` refuses to
    /// write.
    input: ?[]const u8 = null,

    pub fn fail(self: *Args, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.command} ++ values);
        return error.Usage;
    }

    pub fn done(self: *const Args) bool {
        return self.next >= self.args.len;
    }

    /// The next argument, or null at the end.
    pub fn take(self: *Args) ?[]const u8 {
        if (self.next >= self.args.len) return null;
        defer self.next += 1;
        return self.args[self.next];
    }

    pub fn value(self: *Args, option: []const u8) Error![]const u8 {
        if (self.next >= self.args.len) return self.fail("{s} needs a value", .{option});
        defer self.next += 1;
        return self.args[self.next];
    }

    pub fn int(self: *Args, comptime T: type, option: []const u8) Error!T {
        const text = try self.value(option);
        return std.fmt.parseInt(T, text, 10) catch self.fail("invalid value '{s}' for {s}", .{ text, option });
    }

    pub fn float(self: *Args, option: []const u8) Error!f64 {
        const text = try self.value(option);
        const x = std.fmt.parseFloat(f64, text) catch return self.fail("invalid value '{s}' for {s}", .{ text, option });
        if (std.math.isNan(x)) return self.fail("invalid value '{s}' for {s}", .{ text, option });
        return x;
    }

    pub fn dialect(self: *Args, option: []const u8) Error!zchem.smiles_parser.Dialect {
        const text = try self.value(option);
        return std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
            self.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
    }
};

pub fn helpRequested(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) return true;
    return false;
}

pub fn isOption(arg: []const u8) bool {
    return arg.len > 1 and arg[0] == '-';
}

/// A file read as a stream ("-" or null: standard input). Pinned in memory:
/// create it with `open`.
pub const Input = struct {
    gpa: Allocator,
    io: Io,
    file: Io.File,
    owned: bool,
    buffer: []u8,
    reader: Io.File.Reader,

    pub fn open(init: std.process.Init, a: *Args, path: ?[]const u8) !*Input {
        const self = try init.gpa.create(Input);
        errdefer init.gpa.destroy(self);
        var file: Io.File = .stdin();
        var owned = false;
        if (path) |p| if (!std.mem.eql(u8, p, "-")) {
            file = cli_common.openInput(init.io, p) catch |err|
                return a.fail("cannot open '{s}': {t}", .{ p, err });
            owned = true;
            a.input = p;
        };
        errdefer if (owned) file.close(init.io);
        const buffer = try init.gpa.alloc(u8, 4 * 1024 * 1024);
        self.* = .{ .gpa = init.gpa, .io = init.io, .file = file, .owned = owned, .buffer = buffer, .reader = undefined };
        self.reader = file.readerStreaming(init.io, buffer);
        return self;
    }

    pub fn interface(self: *Input) *Io.Reader {
        return &self.reader.interface;
    }

    pub fn close(self: *Input) void {
        if (self.owned) self.file.close(self.io);
        self.gpa.free(self.buffer);
        self.gpa.destroy(self);
    }
};

/// A file written as a stream (`stdout` when the path is null or "-").
pub const Output = struct {
    gpa: Allocator,
    io: Io,
    file: ?Io.File,
    buffer: []u8,
    writer: Io.File.Writer,
    stdout: *Io.Writer,

    pub fn create(init: std.process.Init, a: *Args, path: ?[]const u8, stdout: *Io.Writer) !*Output {
        const self = try init.gpa.create(Output);
        errdefer init.gpa.destroy(self);
        self.* = .{ .gpa = init.gpa, .io = init.io, .file = null, .buffer = &.{}, .writer = undefined, .stdout = stdout };
        if (path) |p| if (!std.mem.eql(u8, p, "-")) {
            if (a.input) |input| if (cli_common.sameFile(init.io, input, p)) {
                try cli_common.reportSameFile(a.stderr, a.command, p);
                return error.Usage;
            };
            const file = Io.Dir.cwd().createFile(init.io, p, .{}) catch |err|
                return a.fail("cannot create '{s}': {t}", .{ p, err });
            self.file = file;
            self.buffer = try init.gpa.alloc(u8, 1024 * 1024);
            self.writer = .init(file, init.io, self.buffer);
        };
        return self;
    }

    pub fn out(self: *Output) *Io.Writer {
        return if (self.file != null) &self.writer.interface else self.stdout;
    }

    /// Flushes and closes; the object is gone afterwards.
    pub fn close(self: *Output) !void {
        defer {
            if (self.file != null) self.gpa.free(self.buffer);
            self.gpa.destroy(self);
        }
        try self.out().flush();
        if (self.file) |f| f.close(self.io);
    }
};

/// Refuses a set of files a command is about to write when one of them is
/// the input file, or two of them are the same file (the same path, or two
/// names of one file: see `cli_common.sameFile` and `sameOutput`). Call it
/// before the first of them is created; "-" entries are skipped.
pub fn checkOutputs(gpa: std.mem.Allocator, io: Io, a: *Args, input: ?[]const u8, outputs: []const []const u8) (Error || std.mem.Allocator.Error)!void {
    for (outputs, 0..) |output, i| {
        if (input) |in| if (cli_common.sameFile(io, in, output)) {
            try cli_common.reportSameFile(a.stderr, a.command, output);
            return error.Usage;
        };
        for (outputs[0..i]) |earlier| if (try cli_common.sameOutput(gpa, io, earlier, output)) {
            if (std.mem.eql(u8, earlier, output)) return a.fail("two outputs would be written to '{s}'", .{output});
            return a.fail("the output files '{s}' and '{s}' are the same file", .{ earlier, output });
        };
    }
}

/// A value as one field of a tab-separated line: every tab, line feed and
/// carriage return is written as a space (as `sdf to-table` writes values).
pub fn tsvField(out: *Io.Writer, text: []const u8) Io.Writer.Error!void {
    for (text) |c| try out.writeByte(if (c == '\t' or c == '\n' or c == '\r') ' ' else c);
}

/// The path without its extension, and whether it had `.ext`.
pub fn stem(path: []const u8) []const u8 {
    const base_start = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| i + 1 else 0;
    if (std.mem.lastIndexOfScalar(u8, path[base_start..], '.')) |dot| {
        if (dot > 0) return path[0 .. base_start + dot];
    }
    return path;
}

pub fn hasExtension(path: []const u8, ext: []const u8) bool {
    return path.len > ext.len and std.ascii.eqlIgnoreCase(path[path.len - ext.len ..], ext);
}

/// Where the molecule ends on a line: after the SMILES, or after the
/// CXSMILES block that follows it.
pub fn moleculeEnd(text: []const u8) usize {
    const parts = zchem.cxsmiles.split(text);
    if (parts.block) |b| return parts.block_pos + b.len;
    return parts.smiles.len;
}

/// A line of a SMILES file: the molecule, and what follows it.
pub const SmilesLine = struct {
    text: []const u8,
    smiles: []const u8,
    /// After the SMILES, without the separating whitespace.
    rest: []const u8,

    pub fn parse(raw: []const u8) SmilesLine {
        const text = std.mem.trimEnd(u8, raw, "\r");
        const end = moleculeEnd(text);
        return .{ .text = text, .smiles = text[0..end], .rest = std.mem.trim(u8, text[end..], " \t") };
    }

    /// The `n`-th (1-based) field of the line: field 1 is the SMILES. When
    /// the line contains a TAB, fields are separated by TABs and an empty
    /// field counts (as `esol --mp-column` and `efficiency` read them);
    /// otherwise by runs of blanks. Empty when missing.
    pub fn field(self: SmilesLine, n: usize) []const u8 {
        if (n <= 1) return self.smiles;
        if (std.mem.indexOfScalar(u8, self.text, '\t') != null) {
            var cols = std.mem.splitScalar(u8, self.text, '\t');
            var k: usize = 1;
            while (cols.next()) |f| : (k += 1) if (k == n) return std.mem.trim(u8, f, " ");
            return "";
        }
        var it = std.mem.tokenizeAny(u8, self.rest, " \t");
        var k: usize = 2;
        while (it.next()) |f| : (k += 1) if (k == n) return f;
        return "";
    }
};

/// The non-blank lines of a file, read whole.
pub const Lines = struct {
    gpa: Allocator,
    text: []u8,
    lines: std.ArrayList([]const u8),
    /// One-based line number in the file of each line.
    numbers: std.ArrayList(usize),

    pub fn read(init: std.process.Init, a: *Args, path: ?[]const u8) !Lines {
        const input = try Input.open(init, a, path);
        defer input.close();
        const text = try input.interface().allocRemaining(init.gpa, .unlimited);
        var self: Lines = .{ .gpa = init.gpa, .text = text, .lines = .empty, .numbers = .empty };
        errdefer self.deinit();
        var it = std.mem.splitScalar(u8, text, '\n');
        var number: usize = 0;
        while (it.next()) |raw| {
            number += 1;
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (std.mem.trim(u8, line, " \t").len == 0) continue;
            try self.lines.append(init.gpa, line);
            try self.numbers.append(init.gpa, number);
        }
        return self;
    }

    pub fn deinit(self: *Lines) void {
        self.gpa.free(self.text);
        self.lines.deinit(self.gpa);
        self.numbers.deinit(self.gpa);
    }
};

/// Where the `n`-th (1-based) field of a line is, as `start` and `end`
/// offsets: the field `SmilesLine.field` reads. The first is the SMILES
/// (with its CXSMILES block); on a line with a TAB fields are separated by
/// TABs (an empty field counts, blanks around a value are not part of
/// it), otherwise by runs of blanks.
pub fn fieldSpan(text: []const u8, n: usize) ?struct { start: usize, end: usize } {
    var pos = moleculeEnd(text);
    if (n <= 1) return .{ .start = 0, .end = pos };
    if (std.mem.indexOfScalar(u8, text, '\t') != null) {
        var start: usize = 0;
        var k: usize = 1;
        while (true) : (k += 1) {
            const end = std.mem.indexOfScalarPos(u8, text, start, '\t') orelse text.len;
            if (k == n) {
                var s = start;
                var e = end;
                while (s < e and text[s] == ' ') s += 1;
                while (e > s and text[e - 1] == ' ') e -= 1;
                return .{ .start = s, .end = e };
            }
            if (end == text.len) return null;
            start = end + 1;
        }
    }
    var k: usize = 2;
    while (true) : (k += 1) {
        while (pos < text.len and (text[pos] == ' ' or text[pos] == '\t')) pos += 1;
        if (pos >= text.len) return null;
        const start = pos;
        while (pos < text.len and text[pos] != ' ' and text[pos] != '\t') pos += 1;
        if (k == n) return .{ .start = start, .end = pos };
    }
}

/// JSON string with escapes.
pub fn jsonString(out: *Io.Writer, text: []const u8) Io.Writer.Error!void {
    try out.writeByte('"');
    for (text) |c| switch (c) {
        '"' => try out.writeAll("\\\""),
        '\\' => try out.writeAll("\\\\"),
        '\n' => try out.writeAll("\\n"),
        '\r' => try out.writeAll("\\r"),
        '\t' => try out.writeAll("\\t"),
        0...8, 11, 12, 14...31 => try out.print("\\u{x:0>4}", .{c}),
        else => try out.writeByte(c),
    };
    try out.writeByte('"');
}

const testing = std.testing;

test "fields of a line" {
    const l = SmilesLine.parse("CCO\tname\t1.5\r");
    try testing.expectEqualStrings("CCO", l.field(1));
    try testing.expectEqualStrings("name", l.field(2));
    try testing.expectEqualStrings("1.5", l.field(3));
    try testing.expectEqualStrings("", l.field(4));
    // An empty tab-separated field keeps its place.
    const e = SmilesLine.parse("CCC\t\t3");
    try testing.expectEqualStrings("", e.field(2));
    try testing.expectEqualStrings("3", e.field(3));
    // Without a TAB, runs of blanks separate the fields.
    const b = SmilesLine.parse("CCC  name   3");
    try testing.expectEqualStrings("name", b.field(2));
    try testing.expectEqualStrings("3", b.field(3));
    try testing.expectEqualStrings("name\t1.5", l.rest);
    // `fieldSpan` finds the field `field` reads.
    for ([_][]const u8{ "CCO\tethyl alcohol\t1.0", "CCC\t\t3", "CCC  name   3", "CCO\ta\t 2.5 \tz" }) |text| {
        const line = SmilesLine.parse(text);
        for (1..5) |n| {
            const span = fieldSpan(text, n) orelse {
                try testing.expectEqualStrings("", line.field(n));
                continue;
            };
            try testing.expectEqualStrings(line.field(n), text[span.start..span.end]);
        }
    }
}

test "tsvField" {
    var buffer: [64]u8 = undefined;
    var out: Io.Writer = .fixed(&buffer);
    try tsvField(&out, "a\tb c\r\\t\"");
    try testing.expectEqualStrings("a b c \\t\"", out.buffered());
}

test "checkOutputs" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "in.smi", .data = "CCO\n" });
    try tmp.dir.symLink(io, "in.smi", "link.tsv", .{});
    var dir_buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    const dir = dir_buffer[0..try tmp.dir.realPath(io, &dir_buffer)];
    var paths: [5][Io.Dir.max_path_bytes]u8 = undefined;
    const input = try std.fmt.bufPrint(&paths[0], "{s}/in.smi", .{dir});
    const link = try std.fmt.bufPrint(&paths[1], "{s}/link.tsv", .{dir});
    const out = try std.fmt.bufPrint(&paths[2], "{s}/out.npy", .{dir});
    const json = try std.fmt.bufPrint(&paths[3], "{s}/out.json", .{dir});
    const json_again = try std.fmt.bufPrint(&paths[4], "{s}/./out.json", .{dir});
    var message: [1024]u8 = undefined;
    var stderr: Io.Writer = .fixed(&message);
    var a: Args = .{ .args = &.{}, .stderr = &stderr, .command = "test" };
    try checkOutputs(testing.allocator, io, &a, input, &.{ out, json, "-" });
    try checkOutputs(testing.allocator, io, &a, null, &.{ out, link });
    try testing.expectEqualStrings("", stderr.buffered());
    try testing.expectError(error.Usage, checkOutputs(testing.allocator, io, &a, input, &.{ out, link }));
    try testing.expect(std.mem.indexOf(u8, stderr.buffered(), "is an input file") != null);
    stderr.end = 0;
    try testing.expectError(error.Usage, checkOutputs(testing.allocator, io, &a, input, &.{ out, json, json_again }));
    try testing.expect(std.mem.indexOf(u8, stderr.buffered(), "are the same file") != null);
    stderr.end = 0;
    try testing.expectError(error.Usage, checkOutputs(testing.allocator, io, &a, null, &.{ json, out, json }));
    try testing.expect(std.mem.indexOf(u8, stderr.buffered(), "two outputs would be written") != null);
}

test "stem" {
    try testing.expectEqualStrings("a/b.c/x", stem("a/b.c/x.npy"));
    try testing.expectEqualStrings("a/b.c/x", stem("a/b.c/x"));
    try testing.expectEqualStrings("x", stem("x.tar.npy")[0..1]);
}
