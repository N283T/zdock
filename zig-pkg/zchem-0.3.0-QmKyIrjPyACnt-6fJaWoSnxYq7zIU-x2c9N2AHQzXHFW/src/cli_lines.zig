//! The line loop of the line commands in `src/cli_*.zig` (`main.zig` has
//! its own, `Cli.forEachLine`): every input line goes to
//! `handler.line(allocator, number, field, rest, out, log)`, which returns
//! false for a line that failed (exit status 2). `field` is the SMILES with
//! its CXSMILES block (`Split.smiles`) or the text up to the first blank
//! (`Split.blank`); `rest` is what follows, separating whitespace included.
//! Messages about the line go to `log`.
//!
//! A handler that declares `pub const thread_safe = true` (its `line` takes
//! `*const` and writes only to `out` and `log`) runs on `threads` workers
//! when `threads` is not 1: `zchem.parallel.streamLines` writes each line's
//! output and messages in input order, so the output, standard error and
//! exit status are the same for any thread count.

const std = @import("std");
const Io = std.Io;
const zchem = @import("zchem");

pub const Split = enum { smiles, blank };

pub const Options = struct {
    /// Command name, for messages.
    name: []const u8,
    /// Input file; null or "-" is standard input.
    path: ?[]const u8,
    split: Split = .smiles,
    threads: usize = 1,
    /// Written to `stdout` once the input is open (nothing is written when
    /// it cannot be).
    header: []const u8 = "",
};

/// Where the first field of `text` ends.
fn fieldEnd(text: []const u8, split: Split) usize {
    return switch (split) {
        .smiles => blk: {
            const parts = zchem.cxsmiles.split(text);
            break :blk if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
        },
        .blank => std.mem.indexOfAny(u8, text, " \t") orelse text.len,
    };
}

fn oneLine(allocator: std.mem.Allocator, handler: anytype, split: Split, number: usize, raw: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
    const text = std.mem.trimEnd(u8, raw, "\r");
    const end = fieldEnd(text, split);
    return handler.line(allocator, number, text[0..end], text[end..], out, log);
}

/// Runs `handler` on every line of the input; returns the exit status.
pub fn forEachLine(init: std.process.Init, stdout: *Io.Writer, stderr: *Io.Writer, options: Options, handler: anytype) !u8 {
    const io = init.io;
    var file: Io.File = .stdin();
    var close_file = false;
    if (options.path) |p| {
        if (!std.mem.eql(u8, p, "-")) {
            file = @import("cli_common.zig").openInput(io, p) catch |err| {
                try stderr.print("zchem {s}: cannot open '{s}': {s}\n", .{ options.name, p, @errorName(err) });
                return 1;
            };
            close_file = true;
        }
    }
    defer if (close_file) file.close(io);
    try stdout.writeAll(options.header);
    const gpa = init.gpa;
    const buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(buffer);
    var file_reader = file.readerStreaming(io, buffer);
    const reader = &file_reader.interface;

    const Handler = @TypeOf(handler.*);
    if (comptime @hasDecl(Handler, "thread_safe") and Handler.thread_safe) {
        if (options.threads != 1) return parallel(init, reader, stdout, stderr, options, handler) catch |err| switch (err) {
            error.ReadFailed => readFailed(stderr, options, file_reader.err),
            else => err,
        };
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                try stderr.print("zchem {s}: line {d} is too long\n", .{ options.name, number + 1 });
                return 1;
            },
            error.ReadFailed => return readFailed(stderr, options, file_reader.err),
        } orelse break;
        number += 1;
        _ = arena.reset(.retain_capacity);
        if (!try oneLine(arena.allocator(), handler, options.split, number, raw, stdout, stderr)) failures += 1;
    }
    return if (failures > 0) 2 else 0;
}

/// Reports an input that could not be read; returns the exit status.
fn readFailed(stderr: *Io.Writer, options: Options, err: ?Io.File.Reader.Error) Io.Writer.Error!u8 {
    const p = options.path orelse "-";
    const name = if (std.mem.eql(u8, p, "-")) "standard input" else p;
    if (err) |e| {
        try stderr.print("zchem {s}: cannot read '{s}': {s}\n", .{ options.name, name, @errorName(e) });
    } else try stderr.print("zchem {s}: cannot read '{s}'\n", .{ options.name, name });
    return 1;
}

fn parallel(init: std.process.Init, reader: *Io.Reader, stdout: *Io.Writer, stderr: *Io.Writer, options: Options, handler: anytype) !u8 {
    const Handler = @TypeOf(handler.*);
    comptime {
        // Concurrent calls must not be able to change the handler.
        const self_type = @typeInfo(@TypeOf(Handler.line)).@"fn".param_types[0].?;
        if (self_type != *const Handler) @compileError(@typeName(Handler) ++ ".line must take *const");
    }
    const gpa = init.gpa;
    var pool = try zchem.parallel.Pool.init(gpa, init.io, options.threads);
    defer pool.deinit();
    const failures = try gpa.alloc(usize, pool.threadCount());
    defer gpa.free(failures);
    @memset(failures, 0);

    const Context = struct {
        handler: *const Handler,
        split: Split,
        failures: []usize,

        fn line(ctx: *const @This(), worker: *zchem.parallel.Worker, item: zchem.parallel.Line, out: *Io.Writer, log: *Io.Writer) !void {
            if (!try oneLine(worker.scratch(), ctx.handler, ctx.split, item.number, item.text, out, log)) ctx.failures[worker.id] += 1;
        }
    };
    const context: Context = .{ .handler = handler, .split = options.split, .failures = failures };
    var summary: zchem.parallel.Summary = .{};
    _ = zchem.parallel.streamLines(&pool, reader, stdout, stderr, .{
        .stop_on_error = true,
        .chunk = .{ .max_lines = @max(4096, 256 * pool.threadCount()) },
    }, &summary, &context, Context.line) catch |err| switch (err) {
        error.StreamTooLong => {
            try stderr.print("zchem {s}: line {d} is too long\n", .{ options.name, summary.lines + 1 });
            return 1;
        },
        else => return err,
    };
    var total: usize = 0;
    for (failures) |n| total += n;
    return if (total > 0) 2 else 0;
}
