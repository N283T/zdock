//! What the command line tool's files share: how the text after the SMILES
//! on an input line (its name, or other columns) reaches the output.
//!
//! The rule (stated in `zchem --help`): a command that writes one line per
//! input line carries the rest of the input line as the last column.
//!
//! - A SMILES line (one molecule, as `canon` writes it) copies the rest as
//!   it is, separating whitespace included, so the output reads back as
//!   SMILES with the same names: `rest` is written unchanged.
//! - A table with a header line has a last column `name`, present on every
//!   row (empty when the line has no name): `endRow`.
//! - Any other tab-separated line ends in a tab and the name when the line
//!   has one: `endLine`.

const std = @import("std");
const Io = std.Io;

/// The name: the rest of the line without the whitespace that separates it
/// from the SMILES (blanks or tabs inside it stay).
pub fn name(rest: []const u8) []const u8 {
    return std.mem.trimStart(u8, rest, " \t");
}

/// Ends an output line without a header: a tab and the name if there is
/// one, then the line break.
pub fn endLine(out: *Io.Writer, rest: []const u8) Io.Writer.Error!void {
    const n = name(rest);
    if (n.len > 0) {
        try out.writeByte('\t');
        try out.writeAll(n);
    }
    try out.writeByte('\n');
}

/// Ends a table row: the `name` cell (a tab, then the name, possibly
/// empty) and the line break.
pub fn endRow(out: *Io.Writer, rest: []const u8) Io.Writer.Error!void {
    try out.writeByte('\t');
    try out.writeAll(name(rest));
    try out.writeByte('\n');
}

/// Whether `output` names a file that already exists and is the same file
/// as `input`: creating `output` would empty the input before it is read.
/// The same file is the same device and inode (Linux and macOS; elsewhere
/// the same resolved path, as `Io.File.Stat` has no device number); "-"
/// (standard input or output) and paths that cannot be looked at (an
/// output that does not exist yet) are never the same. Only regular files
/// count: `/dev/null` as both is harmless.
pub fn sameFile(io: Io, input: []const u8, output: []const u8) bool {
    if (std.mem.eql(u8, input, "-") or std.mem.eql(u8, output, "-")) return false;
    const cwd = Io.Dir.cwd();
    const a = cwd.statFile(io, input, .{}) catch return false;
    const b = cwd.statFile(io, output, .{}) catch return false;
    if (a.kind != .file or b.kind != .file) return false;
    if (comptime has_file_id) {
        const id_a = fileId(input) orelse return false;
        const id_b = fileId(output) orelse return false;
        return id_a.dev == id_b.dev and id_a.ino == id_b.ino;
    }
    var buffers: [2][Io.Dir.max_path_bytes]u8 = undefined;
    const len_a = cwd.realPathFile(io, input, &buffers[0]) catch return false;
    const len_b = cwd.realPathFile(io, output, &buffers[1]) catch return false;
    return std.mem.eql(u8, buffers[0][0..len_a], buffers[1][0..len_b]);
}

const builtin = @import("builtin");
const has_file_id = builtin.os.tag == .linux or builtin.os.tag.isDarwin();

/// The device and inode of the file `path` names (symbolic links
/// followed), null when it cannot be looked at.
fn fileId(path: []const u8) ?struct { dev: u64, ino: u64 } {
    var buffer: [Io.Dir.max_path_bytes:0]u8 = undefined;
    if (path.len >= buffer.len or std.mem.indexOfScalar(u8, path, 0) != null) return null;
    @memcpy(buffer[0..path.len], path);
    buffer[path.len] = 0;
    const z: [*:0]const u8 = &buffer;
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var st: linux.Statx = undefined;
        const rc = linux.statx(linux.AT.FDCWD, z, 0, .{ .INO = true }, &st);
        if (linux.errno(rc) != .SUCCESS) return null;
        return .{ .dev = (@as(u64, st.dev_major) << 32) | st.dev_minor, .ino = st.ino };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstatat(std.c.AT.FDCWD, z, &st, 0) != 0) return null;
        return .{ .dev = @bitCast(@as(i64, st.dev)), .ino = st.ino };
    }
}

/// Whether creating `a` and creating `b` would write the same file: two
/// outputs of one command of which the second would replace the first.
/// Unlike `sameFile` this also holds for files that do not exist yet:
/// the paths are compared after resolving their directories and following
/// symbolic links (a dangling one included, since creating it creates its
/// target). "-" is never the same as anything, and of files that exist
/// only regular ones count, as for `sameFile`.
pub fn sameOutput(gpa: std.mem.Allocator, io: Io, a: []const u8, b: []const u8) std.mem.Allocator.Error!bool {
    if (std.mem.eql(u8, a, "-") or std.mem.eql(u8, b, "-")) return false;
    // Two files that exist are compared as files, which also settles that
    // `/dev/null` twice is harmless.
    const cwd = Io.Dir.cwd();
    const exists_a = if (cwd.statFile(io, a, .{})) |_| true else |_| false;
    const exists_b = if (cwd.statFile(io, b, .{})) |_| true else |_| false;
    if (exists_a and exists_b) return sameFile(io, a, b);
    if (exists_a != exists_b) return false;
    const path_a = try outputPath(gpa, io, a);
    defer gpa.free(path_a);
    const path_b = try outputPath(gpa, io, b);
    defer gpa.free(path_b);
    return std.mem.eql(u8, path_a, path_b);
}

/// The absolute path of the file that creating `path` writes; owned by the
/// caller. Where the directory does not exist (creating fails anyway) the
/// path is only tidied up.
fn outputPath(gpa: std.mem.Allocator, io: Io, path: []const u8) std.mem.Allocator.Error![]u8 {
    const cwd = Io.Dir.cwd();
    var current = try gpa.dupe(u8, path);
    defer gpa.free(current);
    // As many links as the system follows before it gives up.
    for (0..40) |_| {
        var real: [Io.Dir.max_path_bytes]u8 = undefined;
        if (cwd.realPathFile(io, current, &real)) |len| return gpa.dupe(u8, real[0..len]) else |_| {}
        const dir_len = cwd.realPathFile(io, std.fs.path.dirname(current) orelse ".", &real) catch break;
        const dir = real[0..dir_len];
        const candidate = try std.fs.path.resolveAlloc(gpa, &.{ dir, std.fs.path.basename(current) });
        var target: [Io.Dir.max_path_bytes]u8 = undefined;
        const target_len = cwd.readLink(io, candidate, &target) catch return candidate;
        defer gpa.free(candidate);
        const next = try std.fs.path.resolveAlloc(gpa, &.{ dir, target[0..target_len] });
        gpa.free(current);
        current = next;
    }
    return std.fs.path.resolveAlloc(gpa, &.{current});
}

/// Writes the message for an output file that is one of the inputs.
pub fn reportSameFile(stderr: *Io.Writer, command: []const u8, output: []const u8) Io.Writer.Error!void {
    try stderr.print("zchem {s}: the output file '{s}' is an input file; writing it would destroy the input\n", .{ command, output });
}

/// Opens an input file for reading; a directory is refused with
/// `error.IsDir` (opening one succeeds, and only the first read fails).
pub fn openInput(io: Io, path: []const u8) !Io.File {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    errdefer file.close(io);
    const st = try file.stat(io);
    if (st.kind == .directory) return error.IsDir;
    return file;
}

/// A `std.process.Init` for tests of command code: the testing allocator
/// and `Io`, the given arena; no arguments or environment.
pub fn testInit(arena: *std.heap.ArenaAllocator) std.process.Init {
    return .{
        .minimal = undefined,
        .arena = arena,
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .environ_map = undefined,
        .preopens = undefined,
    };
}

test "sameFile" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "a.smi", .data = "CCO\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.smi", .data = "CCO\n" });
    var buffer: [3][Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &buffer[0]);
    const dir = buffer[0][0..dir_len];
    const a = try std.fmt.bufPrint(&buffer[1], "{s}/a.smi", .{dir});
    const b = try std.fmt.bufPrint(&buffer[2], "{s}/b.smi", .{dir});
    try std.testing.expect(sameFile(io, a, a));
    try std.testing.expect(!sameFile(io, a, b));
    var dotted: [Io.Dir.max_path_bytes]u8 = undefined;
    try std.testing.expect(sameFile(io, a, try std.fmt.bufPrint(&dotted, "{s}/./a.smi", .{dir})));
    try std.testing.expect(!sameFile(io, a, "-"));
    try std.testing.expect(!sameFile(io, a, "no/such/file.smi"));
    // A hard link and a symbolic link name the same file.
    try tmp.dir.hardLink("a.smi", tmp.dir, "hard.smi", io, .{});
    try tmp.dir.symLink(io, "a.smi", "soft.smi", .{});
    var linked: [Io.Dir.max_path_bytes]u8 = undefined;
    try std.testing.expect(sameFile(io, a, try std.fmt.bufPrint(&linked, "{s}/hard.smi", .{dir})));
    try std.testing.expect(sameFile(io, a, try std.fmt.bufPrint(&linked, "{s}/soft.smi", .{dir})));
    try std.testing.expectError(error.IsDir, openInput(io, dir));
}

test "sameOutput" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "sub", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "old.smi", .data = "CCO\n" });
    try tmp.dir.symLink(io, "old.smi", "soft.smi", .{});
    try tmp.dir.symLink(io, "new.smi", "dangling.smi", .{});
    try tmp.dir.symLink(io, "sub", "dir", .{});
    var buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    const dir = buffer[0..try tmp.dir.realPath(io, &buffer)];
    const Case = struct { a: []const u8, b: []const u8, same: bool };
    for ([_]Case{
        // Files that do not exist yet.
        .{ .a = "new.smi", .b = "new.smi", .same = true },
        .{ .a = "new.smi", .b = "./new.smi", .same = true },
        .{ .a = "new.smi", .b = "sub/../new.smi", .same = true },
        .{ .a = "sub/new.smi", .b = "dir/new.smi", .same = true },
        .{ .a = "new.smi", .b = "dangling.smi", .same = true },
        .{ .a = "new.smi", .b = "other.smi", .same = false },
        .{ .a = "new.smi", .b = "sub/new.smi", .same = false },
        .{ .a = "nodir/new.smi", .b = "nodir/./new.smi", .same = true },
        // Files that exist.
        .{ .a = "old.smi", .b = "soft.smi", .same = true },
        .{ .a = "old.smi", .b = "new.smi", .same = false },
        .{ .a = "old.smi", .b = "sub/../old.smi", .same = true },
        .{ .a = "old.smi", .b = "dangling.smi", .same = false },
        .{ .a = "sub", .b = "dir", .same = false },
    }) |case| {
        const a = try std.fs.path.join(gpa, &.{ dir, case.a });
        defer gpa.free(a);
        const b = try std.fs.path.join(gpa, &.{ dir, case.b });
        defer gpa.free(b);
        std.testing.expectEqual(case.same, try sameOutput(gpa, io, a, b)) catch |err| {
            std.debug.print("{s} and {s}\n", .{ case.a, case.b });
            return err;
        };
    }
    try std.testing.expect(!try sameOutput(gpa, io, "-", "-"));
    try std.testing.expect(!try sameOutput(gpa, io, "/dev/null", "/dev/null"));
}

test "name column" {
    var buffer: [64]u8 = undefined;
    var out: Io.Writer = .fixed(&buffer);
    try endLine(&out, " ethanol");
    try endLine(&out, "");
    try endRow(&out, "\tbenzene\tx");
    try endRow(&out, "");
    try std.testing.expectEqualStrings("\tethanol\n\n\tbenzene\tx\n\t\n", out.buffered());
}
