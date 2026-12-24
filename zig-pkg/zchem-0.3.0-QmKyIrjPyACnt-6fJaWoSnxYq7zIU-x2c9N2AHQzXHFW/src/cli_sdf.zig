//! `zchem sdf`: SD file utilities: data fields, tables and splitting.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const util = @import("cli_dataset_util.zig");

const Args = util.Args;

pub const usage_text =
    \\Usage:
    \\  zchem sdf fields [FILE.sdf]
    \\  zchem sdf to-table [--fields A,B,...] [--no-header] [--keep-hs] [FILE.sdf]
    \\  zchem sdf from-table --smiles-column COLUMN [options] [FILE.tsv]
    \\  zchem sdf split --records N -o PREFIX [FILE.sdf]
    \\
    \\Every command takes -o FILE (standard output otherwise; "-" or no input
    \\file is standard input).
    \\
    \\fields lists the data fields of the file, one line per field, in the
    \\order of first appearance: its name and the number of records that have
    \\it, tab-separated, then the line "records" with the number of records.
    \\The file is scanned as text, so records that cannot be parsed count too.
    \\
    \\to-table writes a table, tab-separated, with a header line: "smiles",
    \\"name" (the first line of the Molfile) and the chosen fields (default:
    \\every field of the file, in order of first appearance; --fields A,B
    \\chooses and orders them). Tabs and line breaks in values become single
    \\spaces. Records that cannot be read are reported on standard error and
    \\written as a row of empty cells, one per column (exit status 2).
    \\
    \\from-table reads a table with a header line (tab-separated) and writes an
    \\SD file: the molecule from the SMILES column, the other columns as data
    \\fields (empty values left out), the molecule's name from --name-column.
    \\  --smiles-column C  Header name or number (1-based) of the SMILES column
    \\  --name-column C    The column for the record name (default: none)
    \\  --coords M         2d (default: a drawing, as the Molfile writer does),
    \\                     3d (embedded conformer with hydrogens) or none
    \\                     (all coordinates zero)
    \\  --seed S           Seed of the 3d embedding (default 42)
    \\  --smiles-dialect D opensmiles (default) or rdkit
    \\Rows that cannot be turned into a molecule are reported on standard error
    \\and left out (exit status 2).
    \\
    \\split cuts an SD file into files of N records each: PREFIX_0001.sdf,
    \\PREFIX_0002.sdf, ... The records are copied as text, so none is parsed
    \\and none is lost or changed.
    \\
;

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (args.len == 0 or util.helpRequested(args)) {
        try (if (args.len == 0) stderr else stdout).writeAll(usage_text);
        return if (args.len == 0) 1 else 0;
    }
    const sub = args[0];
    var a: Args = .{ .args = args[1..], .stderr = stderr, .command = "sdf" };
    const code = blk: {
        if (std.mem.eql(u8, sub, "fields")) break :blk fields(init, &a, stdout);
        if (std.mem.eql(u8, sub, "to-table")) break :blk toTable(init, &a, stdout);
        if (std.mem.eql(u8, sub, "from-table")) break :blk fromTable(init, &a, stdout);
        if (std.mem.eql(u8, sub, "split")) break :blk splitFile(init, &a, stdout);
        break :blk a.fail("unknown command '{s}' (fields, to-table, from-table or split)", .{sub});
    };
    return code catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

/// The name in a data field header line, `> <NAME>`: the commands that
/// scan the text take the lines the reader takes for a header wherever
/// they stand (`sdf.dataHeaderName`).
const fieldName = zchem.sdf.dataHeaderName;

/// The line that ends a record: `$$$$` alone, not a value such as
/// `$$$$100`.
const isDelimiter = zchem.sdf.isDelimiter;

const InOut = struct {
    path: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
};

fn fields(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var io_args: InOut = .{};
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            io_args.out_path = try a.value(arg);
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (io_args.path != null) {
            return a.fail("more than one input file", .{});
        } else io_args.path = arg;
    }
    const input = try util.Input.open(init, a, io_args.path);
    defer input.close();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var names: std.ArrayList([]const u8) = .empty;
    var counts: std.ArrayList(usize) = .empty;
    var index: std.StringHashMapUnmanaged(usize) = .empty;
    var seen: std.ArrayList(usize) = .empty;
    var records: usize = 0;
    var in_record = false;
    while (try input.interface().takeDelimiter('\n')) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (isDelimiter(line)) {
            records += 1;
            in_record = false;
            seen.clearRetainingCapacity();
            continue;
        }
        if (line.len > 0) in_record = true;
        const name = fieldName(line) orelse continue;
        const entry = try index.getOrPut(arena, name);
        if (!entry.found_existing) {
            const copy = try arena.dupe(u8, name);
            entry.key_ptr.* = copy;
            entry.value_ptr.* = names.items.len;
            try names.append(arena, copy);
            try counts.append(arena, 0);
        }
        const k = entry.value_ptr.*;
        if (std.mem.indexOfScalar(usize, seen.items, k) == null) {
            try seen.append(arena, k);
            counts.items[k] += 1;
        }
    }
    // A last record without its $$$$ line.
    if (in_record) records += 1;
    const output = try util.Output.create(init, a, io_args.out_path, stdout);
    const out = output.out();
    for (names.items, counts.items) |n, c| try out.print("{s}\t{d}\n", .{ n, c });
    try out.print("records\t{d}\n", .{records});
    try output.close();
    return 0;
}

fn cleanCell(out: *Io.Writer, text: []const u8) !void {
    var pending_space = false;
    var wrote = false;
    for (text) |c| {
        if (c == '\t' or c == '\n' or c == '\r') {
            pending_space = wrote;
            continue;
        }
        if (pending_space) try out.writeByte(' ');
        pending_space = false;
        wrote = true;
        try out.writeByte(c);
    }
}

/// The row of a record that could not be read: every cell empty, as many
/// cells as the header has (`smiles`, `name` and `fields` field columns).
fn writeEmptyRow(out: *Io.Writer, fields_len: usize) !void {
    try out.splatByteAll('\t', fields_len + 1);
    try out.writeByte('\n');
}

fn toTable(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var io_args: InOut = .{};
    var chosen: ?[]const u8 = null;
    var header = true;
    var keep_hs = false;
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            io_args.out_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--fields")) {
            chosen = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--no-header")) {
            header = false;
        } else if (std.mem.eql(u8, arg, "--keep-hs")) {
            keep_hs = true;
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (io_args.path != null) {
            return a.fail("more than one input file", .{});
        } else io_args.path = arg;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Without --fields the table has every field: a first pass over the text.
    var columns: std.ArrayList([]const u8) = .empty;
    var text: []u8 = &.{};
    defer gpa.free(text);
    {
        const input = try util.Input.open(init, a, io_args.path);
        defer input.close();
        text = try input.interface().allocRemaining(gpa, .unlimited);
    }
    if (chosen) |list| {
        var it = std.mem.splitScalar(u8, list, ',');
        while (it.next()) |f| try columns.append(arena, f);
    } else {
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |raw| {
            const name = fieldName(std.mem.trimEnd(u8, raw, "\r")) orelse continue;
            if (seen.contains(name)) continue;
            try seen.put(arena, name, {});
            try columns.append(arena, name);
        }
    }

    const output = try util.Output.create(init, a, io_args.out_path, stdout);
    const out = output.out();
    if (header) {
        try out.writeAll("smiles\tname");
        for (columns.items) |c| try out.print("\t{s}", .{c});
        try out.writeByte('\n');
    }
    var input: Io.Reader = .fixed(text);
    var reader = zchem.SdfReader.init(gpa, &input, .{ .remove_hs = !keep_hs });
    defer reader.deinit();
    var failures: usize = 0;
    while (true) {
        var record = reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return err,
            else => {
                failures += 1;
                try a.stderr.print("zchem sdf: record {d} (line {d}): {t}\n", .{ reader.record_no, reader.record_line, err });
                try writeEmptyRow(out, columns.items.len);
                continue;
            },
        } orelse break;
        defer record.deinit();
        const smiles = try zchem.writeSmiles(gpa, &record.mol, .{});
        defer gpa.free(smiles);
        try out.writeAll(smiles);
        try out.writeByte('\t');
        try cleanCell(out, record.name);
        for (columns.items) |c| {
            try out.writeByte('\t');
            if (record.get(c)) |v| try cleanCell(out, v);
        }
        try out.writeByte('\n');
    }
    try output.close();
    return if (failures > 0) 2 else 0;
}

fn columnIndex(header: []const []const u8, spec: []const u8) ?usize {
    for (header, 0..) |h, i| if (std.mem.eql(u8, h, spec)) return i;
    const n = std.fmt.parseInt(usize, spec, 10) catch return null;
    return if (n >= 1 and n <= header.len) n - 1 else null;
}

fn fromTable(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var io_args: InOut = .{};
    var smiles_column: ?[]const u8 = null;
    var name_column: ?[]const u8 = null;
    var coords: enum { none, d2, d3 } = .d2;
    var seed: u64 = 42;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            io_args.out_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--smiles-column")) {
            smiles_column = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--name-column")) {
            name_column = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--coords")) {
            const t = try a.value(arg);
            if (std.mem.eql(u8, t, "2d")) {
                coords = .d2;
            } else if (std.mem.eql(u8, t, "3d")) {
                coords = .d3;
            } else if (std.mem.eql(u8, t, "none")) {
                coords = .none;
            } else return a.fail("unknown --coords '{s}' (2d, 3d or none)", .{t});
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (io_args.path != null) {
            return a.fail("more than one input file", .{});
        } else io_args.path = arg;
    }
    const smiles_spec = smiles_column orelse return a.fail("--smiles-column is required", .{});
    const input = try util.Input.open(init, a, io_args.path);
    defer input.close();
    const text = try input.interface().allocRemaining(gpa, .unlimited);
    defer gpa.free(text);

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var lines = std.mem.splitScalar(u8, text, '\n');
    const header_line = std.mem.trimEnd(u8, lines.next() orelse return a.fail("the table is empty", .{}), "\r");
    var header: std.ArrayList([]const u8) = .empty;
    var hit = std.mem.splitScalar(u8, header_line, '\t');
    while (hit.next()) |h| try header.append(arena, h);
    const smiles_at = columnIndex(header.items, smiles_spec) orelse return a.fail("no column '{s}' in the header", .{smiles_spec});
    const name_at: ?usize = if (name_column) |c| columnIndex(header.items, c) orelse return a.fail("no column '{s}' in the header", .{c}) else null;

    const output = try util.Output.create(init, a, io_args.out_path, stdout);
    const out = output.out();
    var writer = zchem.SdfWriter.init(gpa, out);
    writer.generate_coords = coords != .none;
    var failures: usize = 0;
    var row_number: usize = 1;
    var cells: std.ArrayList([]const u8) = .empty;
    var data: std.ArrayList(zchem.SdfField) = .empty;
    while (lines.next()) |raw| {
        row_number += 1;
        const row = std.mem.trimEnd(u8, raw, "\r");
        if (row.len == 0) continue;
        cells.clearRetainingCapacity();
        data.clearRetainingCapacity();
        var cit = std.mem.splitScalar(u8, row, '\t');
        while (cit.next()) |c| try cells.append(arena, c);
        if (cells.items.len <= smiles_at) {
            failures += 1;
            try a.stderr.print("zchem sdf: row {d} has no SMILES\n", .{row_number});
            continue;
        }
        var m = zchem.parseSmiles(gpa, std.mem.trim(u8, cells.items[smiles_at], " "), .{ .smiles_dialect = dialect }) catch |err| {
            failures += 1;
            try a.stderr.print("zchem sdf: row {d}: {t}: {s}\n", .{ row_number, err, cells.items[smiles_at] });
            continue;
        };
        defer m.deinit();
        if (coords == .d3) {
            const m3 = zchem.embed.embed(gpa, &m, .{ .seed = seed }) catch |err| {
                failures += 1;
                try a.stderr.print("zchem sdf: row {d}: 3d embedding failed: {t}\n", .{ row_number, err });
                continue;
            };
            m.deinit();
            m = m3;
        }
        for (header.items, 0..) |h, i| {
            if (i == smiles_at or (name_at != null and i == name_at.?)) continue;
            if (i >= cells.items.len or cells.items[i].len == 0) continue;
            try data.append(arena, .{ .name = h, .value = cells.items[i] });
        }
        const name: []const u8 = if (name_at) |k| (if (k < cells.items.len) cells.items[k] else "") else "";
        writer.write(&m, name, data.items) catch |err| {
            if (err == error.WriteFailed) return err;
            failures += 1;
            try a.stderr.print("zchem sdf: row {d}: cannot write the record: {t}\n", .{ row_number, err });
        };
    }
    try output.close();
    return if (failures > 0) 2 else 0;
}

fn splitFile(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var io_args: InOut = .{};
    var per_file: usize = 0;
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            io_args.out_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--records")) {
            per_file = try a.int(usize, arg);
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (io_args.path != null) {
            return a.fail("more than one input file", .{});
        } else io_args.path = arg;
    }
    if (per_file == 0) return a.fail("--records N (at least 1) is required", .{});
    const prefix = io_args.out_path orelse return a.fail("-o PREFIX is required", .{});
    const input = try util.Input.open(init, a, io_args.path);
    defer input.close();

    var output: ?*util.Output = null;
    var in_file: usize = 0;
    var files: usize = 0;
    var records: usize = 0;
    var open_record = false;
    // Blank lines before the first line with text of a record are written
    // with it (a title can be empty), but blank lines at the end of the
    // file belong to no record.
    var pending_blank: usize = 0;
    while (try input.interface().takeDelimiter('\n')) |raw| {
        const blank = std.mem.trim(u8, raw, " \t\r").len == 0;
        if (output == null) {
            if (blank) {
                pending_blank += 1;
                continue;
            }
            files += 1;
            const name = try std.fmt.allocPrint(gpa, "{s}_{d:0>4}.sdf", .{ prefix, files });
            defer gpa.free(name);
            output = try util.Output.create(init, a, name, stdout);
            in_file = 0;
            for (0..pending_blank) |_| try output.?.out().writeByte('\n');
            pending_blank = 0;
        }
        const out = output.?.out();
        try out.writeAll(raw);
        try out.writeByte('\n');
        if (!blank) open_record = true;
        if (isDelimiter(raw)) {
            open_record = false;
            records += 1;
            in_file += 1;
            if (in_file == per_file) {
                try output.?.close();
                output = null;
            }
        }
    }
    if (output) |o| try o.close();
    try a.stderr.print("zchem sdf: {d} records in {d} files\n", .{ records + @intFromBool(open_record), files });
    return 0;
}

test "the row of a failed record has a cell for every column" {
    var buffer: [16]u8 = undefined;
    var out: Io.Writer = .fixed(&buffer);
    // smiles, name and two fields: four cells, three tabs.
    try writeEmptyRow(&out, 2);
    try writeEmptyRow(&out, 0);
    try std.testing.expectEqualStrings("\t\t\t\n\t\n", out.buffered());
}

test "data lines are not delimiters or headers" {
    try std.testing.expect(isDelimiter("$$$$\r"));
    try std.testing.expect(!isDelimiter("$$$$100"));
    try std.testing.expectEqualStrings("NOTE", fieldName(">  <NOTE>  (1)").?);
    try std.testing.expectEqual(@as(?[]const u8, null), fieldName("> comparison x < y"));
}
