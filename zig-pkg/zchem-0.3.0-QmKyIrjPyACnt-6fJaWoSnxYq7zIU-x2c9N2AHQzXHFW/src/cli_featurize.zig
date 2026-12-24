//! `zchem featurize`: a SMILES file to a dense matrix (NumPy, CSV or raw
//! binary), computed on all cores with the rows in input order.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const util = @import("cli_dataset_util.zig");

const featurize = zchem.featurize;
const parallel = zchem.parallel;
const Args = util.Args;

pub const usage_text =
    \\Usage: zchem featurize --spec SPEC -o OUT [options] [FILE.smi]
    \\
    \\Computes the features of every molecule of a SMILES file (one per line,
    \\the text after it is the row's name; "-" or no file: standard input)
    \\and writes them as a matrix with one row per input line, in input order
    \\whatever the number of threads. A line that cannot be read, or is
    \\blank, gives a row of NaN (zeros for u8 and packed output) and is
    \\listed as a failure; the exit status is 2 if there is one.
    \\
    \\  --spec SPEC     Blocks separated by ";", e.g.
    \\                  "morgan:radius=2,size=2048;maccs;rdkit217". Blocks:
    \\                  morgan[:radius=,size=,counts,features,chirality],
    \\                  rdkitfp[:size=], pattern[:size=],
    \\                  atompair[:size=,counts,chirality], torsion[...],
    \\                  maccs, mqn, erg, rdkit217, desc, mordred
    \\  -o, --output F  The output file (standard output for csv and tsv)
    \\  --format F      npy, csv, tsv or bin; by default from the extension
    \\                  of the output (.npy, .csv, .tsv, .bin), else npy
    \\  --dtype T       f32 (default), f64, u8 (0 or 1 per column) or packed
    \\                  (8 columns to a byte); u8 and packed need a spec of
    \\                  bit fingerprints only
    \\  --names FILE    Write the column names, one per line
    \\  --threads N     Threads (0: one per CPU, the default)
    \\  --skip-header   The first line of the input is a header
    \\  --smiles-dialect D   opensmiles (default) or rdkit
    \\
    \\npy and bin outputs come with sidecars next to them (the output
    \\without its extension, then): .json (shape, dtype, columns, failures),
    \\.rows.tsv (row, name, status, SMILES; a tab in a name is written as a
    \\space) and .valid.npy or .valid.bin (one byte per row, 1 for a valid
    \\row). csv and tsv have a header line and the row name in the first
    \\column; failed rows are empty. No output may be the input file or
    \\another output.
    \\
;

const Format = enum { npy, csv, tsv, bin };

const Context = struct {
    featurizer: *const featurize.Featurizer,
    dtype: featurize.DType,
    format: Format,
    dialect: zchem.smiles_parser.Dialect,
    /// Lines before the first row (a header).
    skipped: usize,
    /// Failed rows, per worker.
    failures: []std.ArrayList(usize),

    fn row(ctx: *const Context, worker: *parallel.Worker, item: parallel.Line, out: *Io.Writer, log: *Io.Writer) !void {
        const parsed = util.SmilesLine.parse(item.text);
        // `index`: the zero-based row; `number`: the line of the file.
        const index = item.number - 1;
        const number = item.number + ctx.skipped;
        const scratch = worker.scratch();
        const values = try scratch.alloc(f64, ctx.featurizer.n_columns);
        var status: []const u8 = "ok";
        if (parsed.smiles.len == 0) {
            status = "empty";
        } else if (zchem.parseSmiles(scratch, parsed.smiles, .{ .smiles_dialect = ctx.dialect })) |parsed_mol| {
            var m = parsed_mol;
            ctx.featurizer.compute(scratch, &m, values) catch |err| {
                status = @errorName(err);
            };
        } else |err| {
            status = @errorName(err);
        }
        const valid = std.mem.eql(u8, status, "ok");
        if (!valid) {
            try ctx.failures[worker.id].append(worker.allocator(), index);
            @memset(values, std.math.nan(f64));
        }
        const name = if (parsed.rest.len > 0) parsed.rest else "";
        switch (ctx.format) {
            .npy, .bin => {
                try featurize.writeRow(out, ctx.dtype, values, valid);
                try log.print("{d}\t", .{index});
                // One field each: a name can have tabs in it, and so can a
                // CXSMILES block.
                if (name.len > 0) try util.tsvField(log, name) else try log.print("{d}", .{number});
                try log.print("\t{s}\t", .{status});
                try util.tsvField(log, parsed.smiles);
                try log.writeByte('\n');
            },
            .csv, .tsv => {
                const sep: u8 = if (ctx.format == .csv) ',' else '\t';
                if (name.len > 0) try writeText(out, name, sep) else try out.print("{d}", .{number});
                for (values) |x| {
                    try out.writeByte(sep);
                    if (!valid or std.math.isNan(x)) continue;
                    switch (ctx.dtype) {
                        .f32 => try out.print("{d}", .{@as(f32, @floatCast(x))}),
                        .f64 => try out.print("{d}", .{x}),
                        else => try out.print("{d}", .{@as(u8, if (x != 0) 1 else 0)}),
                    }
                }
                try out.writeByte('\n');
            },
        }
    }
};

/// Text in a csv or tsv field: separators and line breaks become spaces.
fn writeText(out: *Io.Writer, text: []const u8, sep: u8) !void {
    for (text) |c| try out.writeByte(if (c == sep or c == '\n' or c == '\r' or c == '"') ' ' else c);
}

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (util.helpRequested(args)) {
        try stdout.writeAll(usage_text);
        return 0;
    }
    var a: Args = .{ .args = args, .stderr = stderr, .command = "featurize" };
    return command(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn command(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var spec_text: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var format: ?Format = null;
    var dtype: featurize.DType = .f32;
    var names_path: ?[]const u8 = null;
    var threads: usize = 0;
    var skip_header = false;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var path: ?[]const u8 = null;
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "--spec")) {
            spec_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            out_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--format")) {
            const t = try a.value(arg);
            format = std.meta.stringToEnum(Format, t) orelse return a.fail("unknown format '{s}' (npy, csv, tsv or bin)", .{t});
        } else if (std.mem.eql(u8, arg, "--dtype")) {
            const t = try a.value(arg);
            dtype = if (std.mem.eql(u8, t, "packed")) .packed_bits else std.meta.stringToEnum(featurize.DType, t) orelse
                return a.fail("unknown dtype '{s}' (f32, f64, u8 or packed)", .{t});
        } else if (std.mem.eql(u8, arg, "--names")) {
            names_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--skip-header")) {
            skip_header = true;
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (path == null) {
            path = arg;
        } else return a.fail("more than one input file", .{});
    }
    const text = spec_text orelse return a.fail("--spec is required", .{});
    var diag: featurize.Diagnostic = .{};
    var spec = featurize.Spec.parse(gpa, text, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return a.fail("invalid spec: {s}", .{diag.message()}),
    };
    defer spec.deinit();

    const fmt: Format = format orelse blk: {
        if (out_path) |p| {
            if (util.hasExtension(p, ".csv")) break :blk .csv;
            if (util.hasExtension(p, ".tsv")) break :blk .tsv;
            if (util.hasExtension(p, ".bin")) break :blk .bin;
        }
        break :blk .npy;
    };
    const binary = fmt == .npy or fmt == .bin;
    const to_stdout = out_path == null or std.mem.eql(u8, out_path.?, "-");
    if (binary and to_stdout) return a.fail("{s} output needs -o FILE", .{@tagName(fmt)});
    if (dtype.needsBits() and !spec.allBits()) return a.fail("--dtype {s} needs a spec of bit fingerprints only", .{@tagName(dtype)});
    if (!binary and dtype == .packed_bits) return a.fail("packed output is for npy and bin", .{});

    const featurizer = try featurize.Featurizer.create(gpa, spec);
    defer featurizer.destroy();
    var names_arena = std.heap.ArenaAllocator.init(gpa);
    defer names_arena.deinit();
    const names = try spec.columnNames(names_arena.allocator());

    // Every file this command writes, checked against the input and each
    // other before the first is created: the sidecars' names come from the
    // output's, and one of them can be the input (`in.rows.tsv` with `-o
    // in.npy`) or the file `--names` gives.
    const sidecars: ?Sidecars = if (binary) try Sidecars.of(names_arena.allocator(), out_path.?, fmt) else null;
    {
        var outputs: [5][]const u8 = undefined;
        var n: usize = 0;
        if (!to_stdout) {
            outputs[n] = out_path.?;
            n += 1;
        }
        if (names_path) |p| {
            outputs[n] = p;
            n += 1;
        }
        if (sidecars) |sc| {
            outputs[n..][0..3].* = .{ sc.rows, sc.valid, sc.json };
            n += 3;
        }
        const input_path: ?[]const u8 = if (path) |p| (if (std.mem.eql(u8, p, "-")) null else p) else null;
        try util.checkOutputs(init.gpa, init.io, a, input_path, outputs[0..n]);
    }

    if (names_path) |p| {
        const file = Io.Dir.cwd().createFile(init.io, p, .{}) catch |err| return a.fail("cannot create '{s}': {t}", .{ p, err });
        defer file.close(init.io);
        var buf: [16 * 1024]u8 = undefined;
        var w: Io.File.Writer = .init(file, init.io, &buf);
        for (names) |n| try w.interface.print("{s}\n", .{n});
        try w.interface.flush();
    }

    const input = try util.Input.open(init, a, path);
    defer input.close();
    if (skip_header) _ = input.interface().takeDelimiter('\n') catch {};

    const output = try util.Output.create(init, a, out_path, stdout);
    var output_open = true;
    defer if (output_open) output.close() catch {};
    const out = output.out();

    // The npy header is written first with a row count of 0 and rewritten
    // when the count is known; it has room for any count.
    const header_size = 128;
    var shape: [2]usize = .{ 0, dtype.rowElements(spec.columns()) };
    var header_buffer: [header_size]u8 = undefined;
    if (fmt == .npy) try out.writeAll(npyHeader(&header_buffer, dtype, &shape));

    var rows_file: ?Io.File = null;
    var rows_buffer: [64 * 1024]u8 = undefined;
    var rows_writer: Io.File.Writer = undefined;
    var discard_buffer: [64]u8 = undefined;
    var discarding: Io.Writer.Discarding = .init(&discard_buffer);
    var log: *Io.Writer = &discarding.writer;
    if (sidecars) |sc| {
        const rows_path = sc.rows;
        rows_file = Io.Dir.cwd().createFile(init.io, rows_path, .{}) catch |err| return a.fail("cannot create '{s}': {t}", .{ rows_path, err });
        rows_writer = .init(rows_file.?, init.io, &rows_buffer);
        log = &rows_writer.interface;
        try log.writeAll("row\tname\tstatus\tsmiles\n");
    } else {
        try out.writeAll("name");
        const sep: u8 = if (fmt == .csv) ',' else '\t';
        for (names) |n| {
            try out.writeByte(sep);
            try out.writeAll(n);
        }
        try out.writeByte('\n');
    }
    defer if (rows_file) |f| f.close(init.io);

    var pool = try parallel.Pool.init(gpa, init.io, threads);
    defer pool.deinit();
    const failures = try gpa.alloc(std.ArrayList(usize), pool.threadCount());
    defer gpa.free(failures);
    @memset(failures, .empty);
    const context: Context = .{
        .featurizer = featurizer,
        .dtype = dtype,
        .format = fmt,
        .dialect = dialect,
        .skipped = if (skip_header) 1 else 0,
        .failures = failures,
    };
    var summary: parallel.Summary = .{};
    _ = parallel.streamLines(&pool, input.interface(), out, log, .{
        .chunk = .{ .max_lines = @max(2048, 128 * pool.threadCount()) },
    }, &summary, &context, Context.row) catch |err| switch (err) {
        error.StreamTooLong => return a.fail("line {d} is too long", .{summary.lines + 1}),
        // Standard output closed by its reader: quiet (status 141).
        error.WriteFailed => if (to_stdout) return err else return a.fail("{t} after {d} lines", .{ err, summary.lines }),
        else => return a.fail("{t} after {d} lines", .{ err, summary.lines }),
    };
    const rows = summary.lines;

    var failed: std.ArrayList(usize) = .empty;
    defer failed.deinit(gpa);
    for (failures) |f| try failed.appendSlice(gpa, f.items);
    std.mem.sort(usize, failed.items, {}, std.sort.asc(usize));

    try log.flush();
    try output.out().flush();
    if (fmt == .npy) {
        shape[0] = rows;
        output.file.?.writePositionalAll(init.io, npyHeader(&header_buffer, dtype, &shape), 0) catch |err|
            return a.fail("cannot rewrite the header: {t}", .{err});
    }
    if (sidecars) |sc| try writeSidecars(init, a, sc, out_path.?, fmt, dtype, text, names, rows, spec.columns(), failed.items);
    try output.close();
    output_open = false;

    if (failed.items.len > 0) {
        try a.stderr.print("zchem featurize: {d} of {d} rows failed (first: line {d})\n", .{ failed.items.len, rows, failed.items[0] + 1 + shape_skip(skip_header) });
        return 2;
    }
    return 0;
}

fn shape_skip(skip_header: bool) usize {
    return if (skip_header) 1 else 0;
}

fn npyHeader(buffer: *[128]u8, dtype: featurize.DType, shape: *const [2]usize) []const u8 {
    return featurize.npyHeader(buffer, dtype.descr(), shape, 128);
}

/// The files written next to an npy or bin output: its path without the
/// extension, then `.rows.tsv`, `.valid.npy` or `.valid.bin`, and `.json`.
const Sidecars = struct {
    rows: []const u8,
    valid: []const u8,
    json: []const u8,

    fn of(arena: Allocator, out_path: []const u8, fmt: Format) !Sidecars {
        const base = util.stem(out_path);
        return .{
            .rows = try std.fmt.allocPrint(arena, "{s}.rows.tsv", .{base}),
            .valid = try std.fmt.allocPrint(arena, "{s}.valid.{s}", .{ base, if (fmt == .npy) "npy" else "bin" }),
            .json = try std.fmt.allocPrint(arena, "{s}.json", .{base}),
        };
    }
};

fn writeSidecars(
    init: std.process.Init,
    a: *Args,
    sidecars: Sidecars,
    out_path: []const u8,
    fmt: Format,
    dtype: featurize.DType,
    spec_text: []const u8,
    names: []const []const u8,
    rows: usize,
    columns: usize,
    failed: []const usize,
) !void {
    // The validity mask.
    {
        const path = sidecars.valid;
        const file = Io.Dir.cwd().createFile(init.io, path, .{}) catch |err| return a.fail("cannot create '{s}': {t}", .{ path, err });
        defer file.close(init.io);
        var buf: [64 * 1024]u8 = undefined;
        var w: Io.File.Writer = .init(file, init.io, &buf);
        if (fmt == .npy) {
            var header: [128]u8 = undefined;
            try w.interface.writeAll(featurize.npyHeader(&header, "|b1", &.{rows}, 128));
        }
        var next_failure: usize = 0;
        var i: usize = 0;
        while (i < rows) : (i += 1) {
            if (next_failure < failed.len and failed[next_failure] == i) {
                next_failure += 1;
                try w.interface.writeByte(0);
            } else try w.interface.writeByte(1);
        }
        try w.interface.flush();
    }
    const path = sidecars.json;
    const file = Io.Dir.cwd().createFile(init.io, path, .{}) catch |err| return a.fail("cannot create '{s}': {t}", .{ path, err });
    defer file.close(init.io);
    var buf: [64 * 1024]u8 = undefined;
    var fw: Io.File.Writer = .init(file, init.io, &buf);
    try writeMetadata(&fw.interface, sidecars, out_path, dtype, spec_text, names, rows, columns, failed);
    try fw.interface.flush();
}

/// The `.json` sidecar. The files are named without their directory (they
/// are next to this one), as JSON strings.
fn writeMetadata(
    w: *Io.Writer,
    sidecars: Sidecars,
    out_path: []const u8,
    dtype: featurize.DType,
    spec_text: []const u8,
    names: []const []const u8,
    rows: usize,
    columns: usize,
    failed: []const usize,
) !void {
    const basename = std.fs.path.basename;
    const dtype_name: []const u8 = switch (dtype) {
        .f32 => "float32",
        .f64 => "float64",
        .u8, .packed_bits => "uint8",
    };
    try w.writeAll("{\n  \"format\": \"zchem-featurize-1\",\n  \"spec\": ");
    try util.jsonString(w, spec_text);
    try w.writeAll(",\n  \"file\": ");
    try util.jsonString(w, basename(out_path));
    try w.writeAll(",\n  \"order\": \"C\",\n  \"byte_order\": \"little\"");
    try w.print(",\n  \"dtype\": \"{s}\",\n  \"packed_bits\": {s}", .{ dtype_name, if (dtype == .packed_bits) "true" else "false" });
    try w.print(",\n  \"shape\": [{d}, {d}],\n  \"columns_count\": {d}", .{ rows, dtype.rowElements(columns), columns });
    try w.writeAll(",\n  \"rows_file\": ");
    try util.jsonString(w, basename(sidecars.rows));
    try w.writeAll(",\n  \"valid_file\": ");
    try util.jsonString(w, basename(sidecars.valid));
    try w.print(",\n  \"failures_count\": {d},\n  \"failures\": [", .{failed.len});
    for (failed, 0..) |f, i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("{d}", .{f});
    }
    try w.writeAll("],\n  \"columns\": [");
    for (names, 0..) |n, i| {
        if (i > 0) try w.writeAll(", ");
        try util.jsonString(w, n);
    }
    try w.writeAll("]\n}\n");
}

test "metadata names the output and is JSON" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    // An output without a known extension keeps its name; quotes, a
    // backslash and a control character in it are escaped.
    const out_path = "dir/q\"x\\y\x01.data";
    const sidecars = try Sidecars.of(arena.allocator(), out_path, .npy);
    try std.testing.expectEqualStrings("dir/q\"x\\y\x01.rows.tsv", sidecars.rows);
    var buffer: [2048]u8 = undefined;
    var w: Io.Writer = .fixed(&buffer);
    try writeMetadata(&w, sidecars, out_path, .f32, "morgan:size=16", &.{ "morgan2_0", "morgan2_1" }, 3, 2, &.{1});
    const Metadata = struct {
        file: []const u8,
        rows_file: []const u8,
        valid_file: []const u8,
        shape: [2]usize,
        failures: []const usize,
        columns: []const []const u8,
    };
    const parsed = try std.json.parseFromSlice(Metadata, gpa, w.buffered(), .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqualStrings("q\"x\\y\x01.data", parsed.value.file);
    try std.testing.expectEqualStrings("q\"x\\y\x01.rows.tsv", parsed.value.rows_file);
    try std.testing.expectEqualStrings("q\"x\\y\x01.valid.npy", parsed.value.valid_file);
    try std.testing.expectEqual([2]usize{ 3, 2 }, parsed.value.shape);
    try std.testing.expectEqualSlices(usize, &.{1}, parsed.value.failures);
    try std.testing.expectEqual(2, parsed.value.columns.len);
}
