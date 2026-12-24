//! Parallel batch processing: a per-item function run over many inputs on
//! all cores, with the results in input order whatever the thread count.
//!
//! Built on `std.Io`: the workers are `Io.Group.concurrent` tasks of the
//! `Io` the caller passes (in a program, the `std.Io.Threaded` of
//! `std.process.Init`), so the threads come from that implementation's pool
//! and go back to it. The calling thread works too. Items are handed out
//! `grain` at a time through an atomic counter, which balances items of very
//! different cost; each result is stored at its item's index, so the output
//! never depends on which worker ran what.
//!
//! - `Pool`: the workers and their memory. Each `Worker` owns two arenas, so
//!   workers never contend for an allocator after warm-up: `scratch` is reset
//!   before every item, `allocator` keeps what items produce until
//!   `Pool.reset`. The backing allocator must be thread-safe (the process
//!   `gpa`, `std.heap.smp_allocator`, `std.testing.allocator`).
//! - `Pool.forEach`: the primitive, `body(context, worker, index)` for every
//!   index.
//! - `Pool.map`: one `Result` (a value or the item's error) per index; an
//!   error ends that item only, never the batch.
//! - `LineChunks` and `streamLines`: the streaming driver for line-oriented
//!   files of any size. A chunk of lines is read, processed in parallel into
//!   per-worker buffers, then written in input order before the next chunk is
//!   read, so memory is bounded by the chunk, not the file.
//!
//! Whatever runs on the workers must not share mutable state. zchem's
//! compiled models (`crippen.Model`, `qed.Model`, `mordred.Calculator`,
//! `fingerprint.pattern.Generator`, `standardize.Uncharger`, ...) are
//! immutable after `init`: their methods take `*const`, and every cache
//! belongs to the molecule (`Mol.ring_cache`) or to per-call state
//! (`substructure.Target`, mordred's `Context`), so one instance is shared
//! by all workers. A `Mol` is not: its ring cache is filled on first use,
//! so each molecule belongs to one worker at a time.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

/// Upper limit on the number of workers.
pub const max_threads = 1024;

/// The number of workers for a requested count: 0 means one per logical
/// CPU; the result is between 1 and `max_threads`.
pub fn resolveThreads(requested: usize) usize {
    const n = if (requested == 0) std.Thread.getCpuCount() catch 1 else requested;
    return std.math.clamp(n, 1, max_threads);
}

/// What one worker owns. Only the worker running an item touches it.
pub const Worker = struct {
    /// 0 for the calling thread, then 1, 2, ...: an index into per-worker
    /// state the caller keeps (counters, buffers).
    id: usize,
    /// Memory of what items produce; kept until `Pool.reset`.
    arena: std.heap.ArenaAllocator,
    /// Working memory of one item; reset before every item.
    scratch_arena: std.heap.ArenaAllocator,

    pub fn allocator(self: *Worker) Allocator {
        return self.arena.allocator();
    }

    pub fn scratch(self: *Worker) Allocator {
        return self.scratch_arena.allocator();
    }
};

/// A value or the error its item ended with.
pub fn Result(comptime T: type) type {
    return union(enum) {
        ok: T,
        err: anyerror,
    };
}

pub const ForEachOptions = struct {
    /// Items taken from the counter at a time: 1 balances best; larger
    /// values suit very cheap items.
    grain: usize = 1,
};

pub const Pool = struct {
    gpa: Allocator,
    io: Io,
    workers: []Worker,

    /// `threads` workers (0: one per CPU), the calling thread included.
    /// `gpa` backs the workers' arenas and must be thread-safe.
    pub fn init(gpa: Allocator, io: Io, threads: usize) Allocator.Error!Pool {
        const workers = try gpa.alloc(Worker, resolveThreads(threads));
        for (workers, 0..) |*w, i| w.* = .{ .id = i, .arena = .init(gpa), .scratch_arena = .init(gpa) };
        return .{ .gpa = gpa, .io = io, .workers = workers };
    }

    pub fn deinit(self: *Pool) void {
        for (self.workers) |w| {
            w.arena.deinit();
            w.scratch_arena.deinit();
        }
        self.gpa.free(self.workers);
        self.* = undefined;
    }

    pub fn threadCount(self: *const Pool) usize {
        return self.workers.len;
    }

    /// Frees what items allocated with `Worker.allocator`, keeping the
    /// capacity for the next batch.
    pub fn reset(self: *Pool) void {
        for (self.workers) |*w| _ = w.arena.reset(.retain_capacity);
    }

    /// Calls `body(context, worker, index)` once for every index in
    /// `0..n`, spread over the workers, and returns when all calls have
    /// returned. `body` returns void; per-item results go into memory the
    /// context points to, at the item's index. Runs everything on the
    /// calling thread when there is one worker, or when the `Io` cannot run
    /// tasks concurrently.
    pub fn forEach(self: *Pool, n: usize, options: ForEachOptions, context: anytype, comptime body: anytype) void {
        const Context = @TypeOf(context);
        const grain = @max(options.grain, 1);
        const Run = struct {
            next: std.atomic.Value(usize) = .init(0),
            n: usize,
            grain: usize,
            context: Context,

            fn loop(run: *@This(), worker: *Worker) void {
                while (true) {
                    const start = run.next.fetchAdd(run.grain, .monotonic);
                    if (start >= run.n) return;
                    for (start..@min(run.n, start + run.grain)) |i| {
                        _ = worker.scratch_arena.reset(.retain_capacity);
                        body(run.context, worker, i);
                    }
                }
            }
        };
        var run: Run = .{ .n = n, .grain = grain, .context = context };
        const batches = (n + grain - 1) / grain;
        const helpers = @min(self.workers.len, batches) -| 1;
        var group: Io.Group = .init;
        for (self.workers[1 .. 1 + helpers]) |*w| {
            // Fewer helpers is still correct: the counter hands their items
            // to whoever is running.
            group.concurrent(self.io, Run.loop, .{ &run, w }) catch break;
        }
        Run.loop(&run, &self.workers[0]);
        // Waits for the helpers. Cancelation cannot lose items: the calling
        // thread drained the counter before getting here.
        group.await(self.io) catch {};
    }

    /// `out[i]` = `f(context, worker, i)` for every index of `out`, where
    /// `f` returns `anyerror!T` (an error union of any error set). Memory a
    /// value points to should come from `worker.allocator()`.
    pub fn map(self: *Pool, comptime T: type, out: []Result(T), context: anytype, comptime f: anytype) void {
        const Context = @TypeOf(context);
        const Map = struct {
            out: []Result(T),
            context: Context,

            fn body(m: *const @This(), worker: *Worker, i: usize) void {
                m.out[i] = if (f(m.context, worker, i)) |value| .{ .ok = value } else |err| .{ .err = err };
            }
        };
        const m: Map = .{ .out = out, .context = context };
        self.forEach(out.len, .{}, &m, Map.body);
    }
};

/// One input line.
pub const Line = struct {
    /// One-based line number in the input.
    number: usize,
    /// The line without its `\n` (a `\r` before it is kept).
    text: []const u8,
};

/// Reads a stream in chunks of whole lines, so that a file of any size can
/// be processed with bounded memory.
pub const LineChunks = struct {
    gpa: Allocator,
    reader: *Io.Reader,
    options: Options,
    bytes: std.ArrayList(u8) = .empty,
    ends: std.ArrayList(usize) = .empty,
    lines: std.ArrayList(Line) = .empty,
    /// Lines returned so far.
    lines_read: usize = 0,
    pending: ?Error = null,

    pub const Options = struct {
        /// A chunk ends after this many lines,
        max_lines: usize = 4096,
        /// or once it holds this many bytes.
        max_bytes: usize = 16 * 1024 * 1024,
    };

    /// `error.StreamTooLong`: a line does not fit the reader's buffer.
    pub const Error = error{ ReadFailed, StreamTooLong } || Allocator.Error;

    pub fn init(gpa: Allocator, reader: *Io.Reader, options: Options) LineChunks {
        return .{ .gpa = gpa, .reader = reader, .options = options };
    }

    pub fn deinit(self: *LineChunks) void {
        self.bytes.deinit(self.gpa);
        self.ends.deinit(self.gpa);
        self.lines.deinit(self.gpa);
        self.* = undefined;
    }

    /// The next lines, valid until the next call; empty at the end of the
    /// stream. A read error ends the chunk before the failing line and is
    /// returned by the next call, with `lines_read` the number of lines
    /// before it.
    pub fn next(self: *LineChunks) Error![]const Line {
        if (self.pending) |err| return err;
        self.bytes.clearRetainingCapacity();
        self.ends.clearRetainingCapacity();
        self.lines.clearRetainingCapacity();
        while (self.ends.items.len < @max(self.options.max_lines, 1) and self.bytes.items.len < self.options.max_bytes) {
            const text = self.reader.takeDelimiter('\n') catch |err| {
                if (self.ends.items.len == 0) return err;
                self.pending = err;
                break;
            } orelse break;
            try self.bytes.appendSlice(self.gpa, text);
            try self.ends.append(self.gpa, self.bytes.items.len);
        }
        try self.lines.ensureTotalCapacity(self.gpa, self.ends.items.len);
        var start: usize = 0;
        for (self.ends.items) |end| {
            self.lines_read += 1;
            self.lines.appendAssumeCapacity(.{ .number = self.lines_read, .text = self.bytes.items[start..end] });
            start = end;
        }
        return self.lines.items;
    }
};

pub const StreamOptions = struct {
    chunk: LineChunks.Options = .{},
    /// The first error in input order ends the stream (after the output of
    /// the lines before it, and what the failing line wrote, has been
    /// written) and is returned. Otherwise errors are counted in `Summary`
    /// and the stream goes on.
    stop_on_error: bool = false,
};

pub const Summary = struct {
    /// Lines processed.
    lines: usize = 0,
    /// Lines whose function returned an error.
    failed: usize = 0,
    /// The first of them, in input order.
    first_failure: ?struct { line: usize, err: anyerror } = null,
};

/// Runs `f(context, worker, line, out, log)` for every line of `reader`
/// on the pool's workers, where `f` returns `anyerror!void`, and writes what
/// each call wrote to `out` and to `log` to the real `out` and `log` in input
/// order: the same bytes for any thread count. Lines are read in chunks
/// (`options.chunk`); a chunk is written once all its lines are done.
/// `summary`, when given, is kept up to date (its `lines` also tells where a
/// read error happened).
pub fn streamLines(
    pool: *Pool,
    reader: *Io.Reader,
    out: *Io.Writer,
    log: *Io.Writer,
    options: StreamOptions,
    summary: ?*Summary,
    context: anytype,
    comptime f: anytype,
) anyerror!Summary {
    const gpa = pool.gpa;
    const Buffers = struct { out: Io.Writer.Allocating, log: Io.Writer.Allocating };
    const buffers = try gpa.alloc(Buffers, pool.threadCount());
    defer gpa.free(buffers);
    for (buffers) |*b| b.* = .{ .out = .init(gpa), .log = .init(gpa) };
    defer for (buffers) |*b| {
        b.out.deinit();
        b.log.deinit();
    };
    const Slot = struct {
        worker: usize = 0,
        out: [2]usize = .{ 0, 0 },
        log: [2]usize = .{ 0, 0 },
        err: ?anyerror = null,
    };
    var slots: std.ArrayList(Slot) = .empty;
    defer slots.deinit(gpa);

    const Context = @TypeOf(context);
    const Chunk = struct {
        lines: []const Line,
        slots: []Slot,
        buffers: []Buffers,
        context: Context,

        fn body(chunk: *const @This(), worker: *Worker, i: usize) void {
            const b = &chunk.buffers[worker.id];
            const slot = &chunk.slots[i];
            slot.worker = worker.id;
            slot.out[0] = b.out.written().len;
            slot.log[0] = b.log.written().len;
            slot.err = null;
            f(chunk.context, worker, chunk.lines[i], &b.out.writer, &b.log.writer) catch |err| {
                slot.err = err;
            };
            slot.out[1] = b.out.written().len;
            slot.log[1] = b.log.written().len;
        }
    };

    var local: Summary = .{};
    const s = summary orelse &local;
    var chunks: LineChunks = .init(gpa, reader, options.chunk);
    defer chunks.deinit();
    while (true) {
        const lines = try chunks.next();
        if (lines.len == 0) break;
        for (buffers) |*b| {
            b.out.clearRetainingCapacity();
            b.log.clearRetainingCapacity();
        }
        try slots.resize(gpa, lines.len);
        const chunk: Chunk = .{ .lines = lines, .slots = slots.items, .buffers = buffers, .context = context };
        pool.forEach(lines.len, .{}, &chunk, Chunk.body);
        for (slots.items, lines) |slot, line| {
            const b = &buffers[slot.worker];
            try out.writeAll(b.out.written()[slot.out[0]..slot.out[1]]);
            try log.writeAll(b.log.written()[slot.log[0]..slot.log[1]]);
            s.lines += 1;
            if (slot.err) |err| {
                s.failed += 1;
                if (s.first_failure == null) s.first_failure = .{ .line = line.number, .err = err };
                if (options.stop_on_error) return err;
            }
        }
    }
    return s.*;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "resolveThreads" {
    try testing.expectEqual(@as(usize, 1), resolveThreads(1));
    try testing.expectEqual(@as(usize, 7), resolveThreads(7));
    try testing.expect(resolveThreads(0) >= 1);
    try testing.expectEqual(@as(usize, max_threads), resolveThreads(1 << 40));
}

test "forEach visits every index once, for any thread count and grain" {
    for ([_]usize{ 1, 2, 3, 8, 33 }) |threads| {
        var pool = try Pool.init(testing.allocator, testing.io, threads);
        defer pool.deinit();
        for ([_]usize{ 0, 1, 5, 1000 }) |n| {
            for ([_]usize{ 1, 3, 64 }) |grain| {
                const hits = try testing.allocator.alloc(std.atomic.Value(u32), n);
                defer testing.allocator.free(hits);
                for (hits) |*h| h.* = .init(0);
                const Body = struct {
                    fn body(h: []std.atomic.Value(u32), worker: *Worker, i: usize) void {
                        // Scratch memory is usable and private to the worker.
                        const buf = worker.scratch().alloc(u8, 16 + i % 7) catch unreachable;
                        @memset(buf, @truncate(i));
                        _ = h[i].fetchAdd(1, .monotonic);
                    }
                };
                pool.forEach(n, .{ .grain = grain }, hits, Body.body);
                for (hits) |h| try testing.expectEqual(@as(u32, 1), h.load(.monotonic));
            }
        }
    }
}

test "map keeps per-item errors and input order" {
    var pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit();
    const n = 500;
    var out: [n]Result([]const u8) = undefined;
    const F = struct {
        fn f(_: void, worker: *Worker, i: usize) error{ Odd, OutOfMemory }![]const u8 {
            if (i % 3 == 1) return error.Odd;
            return std.fmt.allocPrint(worker.allocator(), "item {d}", .{i});
        }
    };
    pool.map([]const u8, &out, {}, F.f);
    defer pool.reset();
    for (out, 0..) |r, i| {
        if (i % 3 == 1) {
            try testing.expectEqual(error.Odd, r.err);
        } else {
            var buf: [32]u8 = undefined;
            try testing.expectEqualStrings(try std.fmt.bufPrint(&buf, "item {d}", .{i}), r.ok);
        }
    }
}

fn testInput(gpa: Allocator, n: usize) ![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    for (0..n) |i| {
        if (i % 97 == 0) try text.appendSlice(gpa, "bad\n") else try text.print(gpa, "{d}\n", .{i * 7919 % 10007});
    }
    // No newline after the last line.
    try text.appendSlice(gpa, "last");
    return text.toOwnedSlice(gpa);
}

const TestLines = struct {
    fn f(_: void, worker: *Worker, line: Line, out: *Io.Writer, log: *Io.Writer) !void {
        // Some work and some memory, so that workers interleave.
        const copy = try worker.scratch().dupe(u8, line.text);
        if (std.mem.eql(u8, copy, "bad")) {
            try log.print("line {d}: bad\n", .{line.number});
            return error.Bad;
        }
        const value = std.fmt.parseInt(u64, copy, 10) catch 0;
        var x = value;
        for (0..value % 50) |_| x = x *% 6364136223846793005 +% 1442695040888963407;
        try out.print("{d}\t{s}\t{x}\n", .{ line.number, copy, x });
    }
};

test "streamLines writes the same bytes for every thread count and chunk size" {
    const gpa = testing.allocator;
    const input = try testInput(gpa, 3000);
    defer gpa.free(input);

    var expected_out: Io.Writer.Allocating = .init(gpa);
    defer expected_out.deinit();
    var expected_log: Io.Writer.Allocating = .init(gpa);
    defer expected_log.deinit();
    {
        var pool = try Pool.init(gpa, testing.io, 1);
        defer pool.deinit();
        var reader: Io.Reader = .fixed(input);
        const summary = try streamLines(&pool, &reader, &expected_out.writer, &expected_log.writer, .{}, null, {}, TestLines.f);
        try testing.expectEqual(@as(usize, 3001), summary.lines);
        try testing.expectEqual(@as(usize, 31), summary.failed);
        try testing.expectEqual(@as(usize, 1), summary.first_failure.?.line);
    }
    try testing.expect(std.mem.endsWith(u8, expected_out.written(), "\tlast\t0\n"));

    for ([_]usize{ 2, 5, 16 }) |threads| {
        for ([_]usize{ 1, 7, 4096 }) |chunk_lines| {
            var pool = try Pool.init(gpa, testing.io, threads);
            defer pool.deinit();
            var out: Io.Writer.Allocating = .init(gpa);
            defer out.deinit();
            var log: Io.Writer.Allocating = .init(gpa);
            defer log.deinit();
            var reader: Io.Reader = .fixed(input);
            const summary = try streamLines(&pool, &reader, &out.writer, &log.writer, .{
                .chunk = .{ .max_lines = chunk_lines },
            }, null, {}, TestLines.f);
            try testing.expectEqual(@as(usize, 31), summary.failed);
            try testing.expectEqualStrings(expected_out.written(), out.written());
            try testing.expectEqualStrings(expected_log.written(), log.written());
        }
    }
}

test "streamLines stops at the first error in input order" {
    const gpa = testing.allocator;
    const input = try testInput(gpa, 1000);
    defer gpa.free(input);
    for ([_]usize{ 1, 6 }) |threads| {
        var pool = try Pool.init(gpa, testing.io, threads);
        defer pool.deinit();
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var log: Io.Writer.Allocating = .init(gpa);
        defer log.deinit();
        // Skip line 1 ("bad") so that the first failure is line 98.
        var reader: Io.Reader = .fixed(input[4..]);
        var summary: Summary = .{};
        try testing.expectError(error.Bad, streamLines(&pool, &reader, &out.writer, &log.writer, .{
            .stop_on_error = true,
            .chunk = .{ .max_lines = 64 },
        }, &summary, {}, TestLines.f));
        try testing.expectEqual(@as(usize, 97), summary.lines);
        try testing.expectEqual(@as(usize, 96), std.mem.count(u8, out.written(), "\n"));
        try testing.expectEqualStrings("line 97: bad\n", log.written());
    }
}

test "LineChunks bounds chunks by lines and bytes" {
    const gpa = testing.allocator;
    var reader: Io.Reader = .fixed("a\nbb\nccc\n\ndddd");
    var chunks: LineChunks = .init(gpa, &reader, .{ .max_lines = 2, .max_bytes = 1000 });
    defer chunks.deinit();
    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(gpa);
    while (true) {
        const lines = try chunks.next();
        if (lines.len == 0) break;
        try sizes.append(gpa, lines.len);
        for (lines) |line| try all.print(gpa, "{d}:{s};", .{ line.number, line.text });
    }
    try testing.expectEqualStrings("1:a;2:bb;3:ccc;4:;5:dddd;", all.items);
    try testing.expectEqualSlices(usize, &.{ 2, 2, 1 }, sizes.items);

    var reader2: Io.Reader = .fixed("aaaa\nbbbb\ncccc\n");
    var by_bytes: LineChunks = .init(gpa, &reader2, .{ .max_bytes = 6 });
    defer by_bytes.deinit();
    try testing.expectEqual(@as(usize, 2), (try by_bytes.next()).len);
    try testing.expectEqual(@as(usize, 1), (try by_bytes.next()).len);
    try testing.expectEqual(@as(usize, 0), (try by_bytes.next()).len);
}
