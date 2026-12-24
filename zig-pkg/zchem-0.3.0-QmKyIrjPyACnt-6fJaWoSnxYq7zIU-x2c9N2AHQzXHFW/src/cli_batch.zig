//! Ordered `--threads` processing for commands that hold their input in
//! memory (a file read whole, a list of records read ahead) instead of
//! streaming lines through `cli_lines` or `Cli.forEachLine`.
//!
//! `Runner.run` calls `body(context, worker, index, out, log)` for every
//! index on the pool's workers; `body` returns false for an item that
//! failed (it counts towards exit status 2) and writes its output and
//! messages to `out` and `log`, buffers of its own. Once a chunk of items
//! is done the buffers are written to the real streams in index order, and
//! `after(context, index)`, when the context type declares it, runs for
//! each item on the calling thread in that order: the place to fold an
//! item's result into a whole-file summary. Output, messages, summaries and
//! the failure count are therefore the same for any thread count; one
//! thread runs the same code on the calling thread.
//!
//! What `body` keeps for `after` must come from `worker.allocator()`, which
//! lasts until the chunk has been written; `worker.scratch()` is reset
//! before every item.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const parallel = zchem.parallel;

pub const Runner = struct {
    gpa: Allocator,
    pool: parallel.Pool,
    slots: []Slot = &.{},

    const Slot = struct {
        out: []const u8 = "",
        log: []const u8 = "",
        ok: bool = true,
        err: ?anyerror = null,
    };

    pub fn init(gpa: Allocator, io: Io, threads: usize) Allocator.Error!Runner {
        return .{ .gpa = gpa, .pool = try parallel.Pool.init(gpa, io, threads) };
    }

    pub fn deinit(self: *Runner) void {
        self.gpa.free(self.slots);
        self.pool.deinit();
        self.* = undefined;
    }

    /// Items per chunk: enough that waiting for the slowest item of a chunk
    /// costs little, few enough that the buffered output stays small.
    pub fn chunkSize(self: *const Runner) usize {
        return @max(1024, 64 * self.pool.threadCount());
    }

    /// Runs `body` on items `0..n` (see the file comment) and returns the
    /// number of items whose `body` returned false. An error of `body` or
    /// `after` ends the run after the output of the items before it, and
    /// what the failing item wrote, has been written.
    pub fn run(self: *Runner, n: usize, stdout: *Io.Writer, stderr: *Io.Writer, context: anytype, comptime body: anytype) !usize {
        const Context = @TypeOf(context);
        const Inner = switch (@typeInfo(Context)) {
            .pointer => |p| p.child,
            else => Context,
        };
        const chunk = self.chunkSize();
        if (self.slots.len < @min(n, chunk)) {
            self.gpa.free(self.slots);
            self.slots = &.{};
            self.slots = try self.gpa.alloc(Slot, @min(n, chunk));
        }
        const Job = struct {
            context: Context,
            slots: []Slot,
            start: usize,

            fn item(job: *const @This(), worker: *parallel.Worker, i: usize) void {
                const slot = &job.slots[i];
                slot.* = .{};
                var out: Io.Writer.Allocating = .init(worker.allocator());
                var log: Io.Writer.Allocating = .init(worker.allocator());
                if (body(job.context, worker, job.start + i, &out.writer, &log.writer)) |ok| {
                    slot.ok = ok;
                } else |err| {
                    slot.err = err;
                }
                slot.out = out.written();
                slot.log = log.written();
            }
        };
        var failures: usize = 0;
        var start: usize = 0;
        while (start < n) {
            const len = @min(chunk, n - start);
            const job: Job = .{ .context = context, .slots = self.slots[0..len], .start = start };
            self.pool.forEach(len, .{}, &job, Job.item);
            defer self.pool.reset();
            for (self.slots[0..len], start..) |slot, index| {
                try stdout.writeAll(slot.out);
                try stderr.writeAll(slot.log);
                if (slot.err) |err| return err;
                if (!slot.ok) failures += 1;
                if (comptime @hasDecl(Inner, "after")) try context.after(index);
            }
            start += len;
        }
        return failures;
    }
};
