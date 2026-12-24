//! `zchem protonate`, `zchem selfies` and `zchem deepsmiles`: protonation
//! states after Dimorphite-DL and the SELFIES and DeepSMILES string
//! encodings on the command line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const cli_lines = @import("cli_lines.zig");

pub const usage_text =
    \\Usage:
    \\  zchem protonate [--min-ph X] [--max-ph Y] [--precision P]
    \\                  [--max-variants N] [--sites] [FILE]
    \\  zchem selfies [--decode] [--raw] [FILE]
    \\  zchem deepsmiles [--decode] [--raw] [--no-rings] [--no-branches] [FILE]
    \\
    \\protonate  Write the protonation states of each molecule at a pH range
    \\           (Dimorphite-DL's method and site table), one line per
    \\           state: canonical SMILES, then the rest of the input line.
    \\           --min-ph and --max-ph give the range (default 6.4 to 8.4),
    \\           --precision the width of a pKa range in standard
    \\           deviations (default 1), --max-variants the most states per
    \\           molecule (default 128; the most probable are kept). --sites
    \\           writes one line per ionizable site instead: the input SMILES,
    \\           the atom (from 0, input order), the group, the pKa mean,
    \\           standard deviation and range, and its state (protonated,
    \\           deprotonated or both), tab-separated.
    \\selfies    Write each molecule as SELFIES (from its canonical Kekule
    \\           SMILES), then the rest of the input line. --decode reads
    \\           SELFIES strings (first field) and writes canonical SMILES;
    \\           with --raw the SMILES the selfies package's decoder writes.
    \\           For SELFIES made from RDKit's SMILES, decode with
    \\           --smiles-dialect rdkit (lone-pair stereocentres).
    \\deepsmiles Write each molecule's canonical SMILES as DeepSMILES (ring
    \\           closures as ring sizes, no opening parentheses); --raw
    \\           converts the SMILES text as it is, --no-rings and
    \\           --no-branches turn either change off. --decode reads
    \\           DeepSMILES (first field) and writes canonical SMILES, or
    \\           with --raw the decoded text.
    \\
    \\A line that cannot be converted is reported on standard error and
    \\written with an empty first field (not at all with protonate --sites);
    \\the exit status is then 2.
    \\
    \\Options for the three commands:
    \\  --smiles-dialect D  opensmiles (default) or rdkit
    \\  --threads N         Process lines on N threads (0: one per CPU;
    \\                      default 1); the output is the same for any N
    \\
;

const Context = struct {
    init: std.process.Init,
    name: []const u8,
    stdout: *Io.Writer,
    stderr: *Io.Writer,

    fn usage(self: *const Context, comptime fmt: []const u8, values: anytype) !u8 {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return 1;
    }
};

fn reportSmilesError(log: *Io.Writer, number: usize, err: anyerror, diag: zchem.Diagnostic, text: []const u8) !void {
    try log.print("line {d}: {s}", .{ number, @errorName(err) });
    if (diag.pos) |pos| try log.print(" at position {d}", .{pos + 1});
    if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
    try log.print(": {s}\n", .{text});
}

fn parse(log: *Io.Writer, allocator: Allocator, number: usize, text: []const u8, dialect: zchem.smiles_parser.Dialect) !?zchem.Mol {
    var diag: zchem.Diagnostic = .{};
    return zchem.parseSmiles(allocator, text, .{ .diagnostic = &diag, .smiles_dialect = dialect }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try reportSmilesError(log, number, err, diag, text);
            return null;
        },
    };
}

/// Option parsing shared by the three commands: `--smiles-dialect`, one
/// input file.
const Args = struct {
    ctx: *const Context,
    args: []const []const u8,
    i: usize = 0,
    path: ?[]const u8 = null,
    dialect: zchem.smiles_parser.Dialect = .opensmiles,
    /// Whether the command takes `--threads`.
    threaded: bool = false,
    threads: usize = 1,

    const Next = union(enum) { option: []const u8, done, failed: u8 };

    fn next(self: *Args) !Next {
        while (self.i < self.args.len) {
            const arg = self.args[self.i];
            self.i += 1;
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try self.ctx.stdout.writeAll(usage_text);
                return .{ .failed = 0 };
            }
            if (std.mem.eql(u8, arg, "--threads") and self.threaded) {
                const v = self.value() orelse return .{ .failed = try self.ctx.usage("--threads needs a number of threads", .{}) };
                self.threads = std.fmt.parseInt(usize, v, 10) catch
                    return .{ .failed = try self.ctx.usage("invalid number of threads '{s}'", .{v}) };
                continue;
            }
            if (std.mem.eql(u8, arg, "--smiles-dialect")) {
                const v = self.value() orelse return .{ .failed = try self.ctx.usage("--smiles-dialect needs opensmiles or rdkit", .{}) };
                self.dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, v) orelse
                    return .{ .failed = try self.ctx.usage("unknown SMILES dialect '{s}'", .{v}) };
                continue;
            }
            if (arg.len > 1 and arg[0] == '-') return .{ .option = arg };
            if (self.path != null) return .{ .failed = try self.ctx.usage("more than one input file", .{}) };
            self.path = arg;
        }
        return .done;
    }

    fn value(self: *Args) ?[]const u8 {
        if (self.i >= self.args.len) return null;
        defer self.i += 1;
        return self.args[self.i];
    }

    fn number(self: *Args, comptime T: type, option: []const u8) !union(enum) { ok: T, failed: u8 } {
        const text = self.value() orelse return .{ .failed = try self.ctx.usage("{s} needs a value", .{option}) };
        const v = (if (T == f64) std.fmt.parseFloat(f64, text) else std.fmt.parseInt(T, text, 10)) catch
            return .{ .failed = try self.ctx.usage("invalid value '{s}' for {s}", .{ text, option }) };
        return .{ .ok = v };
    }
};

// ---------------------------------------------------------------------------

const Protonate = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    model: *const zchem.protonation.Model,
    options: zchem.protonation.Options,
    sites: bool,
    dialect: zchem.smiles_parser.Dialect,

    pub fn line(self: *const Protonate, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            if (!self.sites) try out.print("{s}\n", .{rest});
            return false;
        };
        if (self.sites) {
            const sites = try self.model.findSites(allocator, &m, self.options);
            for (sites) |s| {
                try out.print("{s}\t{d}\t{s}\t{d:.3}\t{d:.3}\t{d:.3}\t{d:.3}\t{s}\n", .{
                    text, s.atom, s.name, s.mean, s.stdev, s.pka_min, s.pka_max, @tagName(s.state),
                });
            }
            return true;
        }
        var variants = try self.model.enumerate(allocator, &m, self.options);
        defer variants.deinit();
        if (variants.fallback) try log.print("line {d}: the neutral form cannot be sanitized; written unchanged: {s}\n", .{ number, text });
        for (variants.smiles) |s| try out.print("{s}{s}\n", .{ s, rest });
        return true;
    }
};

pub fn protonate(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "protonate", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    var options: zchem.protonation.Options = .{};
    var sites = false;
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (std.mem.eql(u8, o, "--sites")) {
                    sites = true;
                } else if (std.mem.eql(u8, o, "--min-ph") or std.mem.eql(u8, o, "--max-ph") or std.mem.eql(u8, o, "--precision")) {
                    const v = switch (try a.number(f64, o)) {
                        .ok => |v| v,
                        .failed => |code| return code,
                    };
                    if (std.mem.eql(u8, o, "--min-ph")) options.min_ph = v else if (std.mem.eql(u8, o, "--max-ph")) options.max_ph = v else options.precision = v;
                } else if (std.mem.eql(u8, o, "--max-variants")) {
                    options.max_variants = switch (try a.number(usize, o)) {
                        .ok => |v| v,
                        .failed => |code| return code,
                    };
                } else return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    if (!options.valid()) return ctx.usage("need --min-ph <= --max-ph, --precision 0 to 10 and --max-variants 1 to 10000", .{});
    var model = try zchem.protonation.Model.init(init.gpa);
    defer model.deinit();
    var handler: Protonate = .{ .ctx = &ctx, .model = &model, .options = options, .sites = sites, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads }, &handler);
}

// ---------------------------------------------------------------------------

const Selfies = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    decode: bool,
    raw: bool,
    dialect: zchem.smiles_parser.Dialect,

    pub fn line(self: *const Selfies, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var diag: zchem.selfies.Diagnostic = .{};
        if (self.decode) {
            const smiles = zchem.selfies.decodeToSmiles(allocator, text, &diag) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => return self.failed(log, number, err, diag, text, rest, out),
            };
            if (self.raw) {
                try out.print("{s}{s}\n", .{ smiles, rest });
                return true;
            }
            var m = (try parse(log, allocator, number, smiles, self.dialect)) orelse {
                try out.print("{s}\n", .{rest});
                return false;
            };
            try out.print("{s}{s}\n", .{ try zchem.writeSmiles(allocator, &m, .{}), rest });
            return true;
        }
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.print("{s}\n", .{rest});
            return false;
        };
        const s = zchem.selfies.encode(allocator, &m, &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return self.failed(log, number, err, diag, text, rest, out),
        };
        try out.print("{s}{s}\n", .{ s, rest });
        return true;
    }

    fn failed(_: *const Selfies, log: *Io.Writer, number: usize, err: anyerror, diag: zchem.selfies.Diagnostic, text: []const u8, rest: []const u8, out: *Io.Writer) !bool {
        try log.print("line {d}: {s}", .{ number, @errorName(err) });
        if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
        try log.print(": {s}\n", .{text});
        try out.print("{s}\n", .{rest});
        return false;
    }
};

pub fn selfies(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "selfies", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    var handler: Selfies = .{ .ctx = &ctx, .decode = false, .raw = false, .dialect = .opensmiles };
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (std.mem.eql(u8, o, "--decode")) {
                    handler.decode = true;
                } else if (std.mem.eql(u8, o, "--raw")) {
                    handler.raw = true;
                } else return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    handler.dialect = a.dialect;
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .split = if (handler.decode) .blank else .smiles, .threads = a.threads }, &handler);
}

// ---------------------------------------------------------------------------

const DeepSmiles = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    decode: bool,
    raw: bool,
    options: zchem.deepsmiles.Options,
    dialect: zchem.smiles_parser.Dialect,

    pub fn line(self: *const DeepSmiles, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var diag: zchem.deepsmiles.Diagnostic = .{};
        if (self.decode) {
            const smiles = zchem.deepsmiles.decode(allocator, text, self.options, &diag) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => return self.failed(log, number, err, diag, text, rest, out),
            };
            if (self.raw) {
                try out.print("{s}{s}\n", .{ smiles, rest });
                return true;
            }
            var m = (try parse(log, allocator, number, smiles, self.dialect)) orelse {
                try out.print("{s}\n", .{rest});
                return false;
            };
            try out.print("{s}{s}\n", .{ try zchem.writeSmiles(allocator, &m, .{}), rest });
            return true;
        }
        var input = text;
        if (!self.raw) {
            var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
                try out.print("{s}\n", .{rest});
                return false;
            };
            input = try zchem.writeSmiles(allocator, &m, .{});
        }
        const s = zchem.deepsmiles.encode(allocator, input, self.options, &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return self.failed(log, number, err, diag, text, rest, out),
        };
        try out.print("{s}{s}\n", .{ s, rest });
        return true;
    }

    fn failed(_: *const DeepSmiles, log: *Io.Writer, number: usize, err: anyerror, diag: zchem.deepsmiles.Diagnostic, text: []const u8, rest: []const u8, out: *Io.Writer) !bool {
        try log.print("line {d}: {s} at position {d}", .{ number, @errorName(err), diag.pos + 1 });
        if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
        try log.print(": {s}\n", .{text});
        try out.print("{s}\n", .{rest});
        return false;
    }
};

pub fn deepsmiles(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "deepsmiles", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    var handler: DeepSmiles = .{ .ctx = &ctx, .decode = false, .raw = false, .options = .{}, .dialect = .opensmiles };
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (std.mem.eql(u8, o, "--decode")) {
                    handler.decode = true;
                } else if (std.mem.eql(u8, o, "--raw")) {
                    handler.raw = true;
                } else if (std.mem.eql(u8, o, "--no-rings")) {
                    handler.options.rings = false;
                } else if (std.mem.eql(u8, o, "--no-branches")) {
                    handler.options.branches = false;
                } else return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    handler.dialect = a.dialect;
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .split = if (handler.decode or handler.raw) .blank else .smiles, .threads = a.threads }, &handler);
}
