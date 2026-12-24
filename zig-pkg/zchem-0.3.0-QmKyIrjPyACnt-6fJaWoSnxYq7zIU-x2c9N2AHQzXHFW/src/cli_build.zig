//! `zchem brics-build`, `zchem molzip` and `zchem enumerate`: building
//! molecules from BRICS fragments, joining fragments at labelled dummy
//! atoms, and enumerating the molecules a V3000 Molfile describes with
//! position variation, link nodes and repeat units.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

pub const usage_text =
    \\Usage:
    \\  zchem brics-build [--max-depth N] [--limit N] [--partial] [--no-uniquify]
    \\                    [--smiles-dialect D] [FRAGMENTS.smi]
    \\  zchem molzip [--label mapnum|isotope|fragment] [--smiles-dialect D] [FILE.smi]
    \\  zchem enumerate [--max N] [--smiles] [--smiles-dialect D] [FILE.sdf]
    \\
    \\brics-build  Build molecules from BRICS fragments (RDKit's BRICSBuild,
    \\             without shuffling): one SMILES per line, the fragment
    \\             being the first field of each input line (dummies
    \\             written as [4*]CCC). --max-depth N sets how many times
    \\             an incomplete molecule is extended (default 3), --limit N
    \\             stops after N molecules (default: no limit), --partial
    \\             also writes molecules that still have dummies and
    \\             --no-uniquify keeps duplicates.
    \\molzip       Join the fragments of each molecule at matching labelled
    \\             dummies and write the canonical SMILES of the result,
    \\             then the rest of the input line. --label says what labels
    \\             a dummy: its atom map number (mapnum, the default), its
    \\             isotope, or the atom index fragment-on-bonds labels are
    \\             (fragment: atom indices count the atoms written,
    \\             dummies not included). A line that cannot be joined is reported on
    \\             standard error and written with an empty first field.
    \\enumerate    Enumerate the molecules described by position variation
    \\             bonds (ENDPTS/ATTACH=ANY), link nodes (LINKNODE) and
    \\             repeat units (SRU) of each record (V3000, or V2000 M  LIN
    \\             and SRU S-groups): one SMILES per line, keeping the
    \\             record's stereo, followed by the record's name and the
    \\             number of the record, tab-separated. --max N limits the number per
    \\             operation (default 1000). Records without any of these
    \\             features give no lines. With --smiles (or a file named
    \\             .smi or .cxsmi) the input is one SMILES per line whose
    \\             CXSMILES block holds the features: LN: link nodes, m:
    \\             position variation and Sg:n repeat units; the number
    \\             is then the line's. A Marvin document (it starts with `<`)
    \\             is read as its first molecule, whose repeat units are its
    \\             SruSgroup molecules (title: the repeat count).
    \\             A record whose products would have more than 10000
    \\             atoms, or with a link node outside 1 <= min <= max, is
    \\             reported and gives no lines.
    \\
    \\Exit status is 2 when an input line or record failed.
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

    /// The input: a file, or standard input for none or "-".
    fn readInput(self: *const Context, path: ?[]const u8) ![]u8 {
        const io = self.init.io;
        if (path) |p| {
            if (!std.mem.eql(u8, p, "-")) return Io.Dir.cwd().readFileAlloc(io, p, self.init.gpa, .unlimited);
        }
        var buf: [64 * 1024]u8 = undefined;
        var reader = Io.File.stdin().readerStreaming(io, &buf);
        return reader.interface.allocRemaining(self.init.gpa, .unlimited);
    }
};

/// Options shared by the commands, and the ones each takes.
const Options = struct {
    path: ?[]const u8 = null,
    dialect: zchem.smiles_parser.Dialect = .opensmiles,
    max_depth: u32 = 3,
    limit: usize = 0,
    partial: bool = false,
    uniquify: bool = true,
    label: zchem.molzip.Label = .atom_map,
    max: usize = 1000,
    /// `enumerate`: the input is SMILES with CXSMILES blocks.
    smiles: bool = false,
};

const Parsed = union(enum) { ok: Options, exit: u8 };

fn parseArgs(ctx: *const Context, args: []const []const u8) !Parsed {
    var o: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try ctx.stdout.writeAll(usage_text);
            return .{ .exit = 0 };
        } else if (std.mem.eql(u8, arg, "--partial")) {
            o.partial = true;
        } else if (std.mem.eql(u8, arg, "--no-uniquify")) {
            o.uniquify = false;
        } else if (std.mem.eql(u8, arg, "--smiles") and std.mem.eql(u8, ctx.name, "enumerate")) {
            o.smiles = true;
        } else if (std.mem.eql(u8, arg, "--smiles-dialect") or std.mem.eql(u8, arg, "--label") or
            std.mem.eql(u8, arg, "--max-depth") or std.mem.eql(u8, arg, "--limit") or std.mem.eql(u8, arg, "--max"))
        {
            i += 1;
            if (i >= args.len) return .{ .exit = try ctx.usage("{s} needs a value", .{arg}) };
            const v = args[i];
            if (std.mem.eql(u8, arg, "--smiles-dialect")) {
                o.dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, v) orelse
                    return .{ .exit = try ctx.usage("unknown SMILES dialect '{s}'", .{v}) };
            } else if (std.mem.eql(u8, arg, "--label")) {
                o.label = if (std.mem.eql(u8, v, "mapnum"))
                    .atom_map
                else if (std.mem.eql(u8, v, "isotope"))
                    .isotope
                else if (std.mem.eql(u8, v, "fragment"))
                    .fragment_on_bonds
                else
                    return .{ .exit = try ctx.usage("--label needs mapnum, isotope or fragment", .{}) };
            } else {
                const n = std.fmt.parseInt(usize, v, 10) catch return .{ .exit = try ctx.usage("{s} needs a number", .{arg}) };
                if (std.mem.eql(u8, arg, "--max-depth")) o.max_depth = std.math.cast(u32, n) orelse return .{ .exit = try ctx.usage("{s} is too large", .{arg}) } else if (std.mem.eql(u8, arg, "--limit")) o.limit = n else o.max = n;
            }
        } else if (arg.len > 1 and arg[0] == '-') {
            return .{ .exit = try ctx.usage("unknown option '{s}'", .{arg}) };
        } else {
            if (o.path != null) return .{ .exit = try ctx.usage("more than one input file", .{}) };
            o.path = arg;
        }
    }
    return .{ .ok = o };
}

fn firstField(line: []const u8) struct { text: []const u8, rest: []const u8 } {
    const parts = zchem.cxsmiles.split(line);
    const end = if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
    return .{ .text = line[0..end], .rest = line[end..] };
}

pub fn bricsBuild(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "brics-build", .stdout = stdout, .stderr = stderr };
    const o = switch (try parseArgs(&ctx, args)) {
        .ok => |o| o,
        .exit => |code| return code,
    };
    const gpa = init.gpa;
    const text = ctx.readInput(o.path) catch |err| return ctx.usage("cannot read input: {s}", .{@errorName(err)});
    defer gpa.free(text);

    var mols: std.ArrayList(zchem.Mol) = .empty;
    defer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(gpa);
    }
    var failures: usize = 0;
    var number: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        number += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const f = firstField(line);
        var diag: zchem.Diagnostic = .{};
        const m = zchem.parseSmiles(gpa, f.text, .{ .diagnostic = &diag, .smiles_dialect = o.dialect }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), f.text });
                failures += 1;
                continue;
            },
        };
        try mols.append(gpa, m);
    }

    var rules = try zchem.brics_build.Rules.init(gpa);
    defer rules.deinit();
    var builder = try zchem.brics_build.Builder.init(gpa, &rules, mols.items, null, .{
        .only_complete_mols = !o.partial,
        .max_depth = o.max_depth,
        .uniquify = o.uniquify,
        .max_products = o.limit,
    });
    defer builder.deinit();
    while (try builder.next()) |built| {
        var m = built;
        defer m.deinit();
        const s = try zchem.writeSmiles(gpa, &m, .{});
        defer gpa.free(s);
        try stdout.print("{s}\n", .{s});
    }
    return if (failures > 0) 2 else 0;
}

pub fn molzip(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "molzip", .stdout = stdout, .stderr = stderr };
    const o = switch (try parseArgs(&ctx, args)) {
        .ok => |o| o,
        .exit => |code| return code,
    };
    const gpa = init.gpa;
    const text = ctx.readInput(o.path) catch |err| return ctx.usage("cannot read input: {s}", .{@errorName(err)});
    defer gpa.free(text);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var failures: usize = 0;
    var number: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const trimmed = std.mem.trimEnd(u8, raw, "\r");
        number += 1;
        if (std.mem.trim(u8, trimmed, " \t").len == 0) continue;
        _ = arena.reset(.retain_capacity);
        const a = arena.allocator();
        const f = firstField(trimmed);
        var diag: zchem.Diagnostic = .{};
        var m = zchem.parseSmiles(a, f.text, .{ .diagnostic = &diag, .smiles_dialect = o.dialect }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), f.text });
                try stdout.print("{s}\n", .{f.rest});
                failures += 1;
                continue;
            },
        };
        var zipped = zchem.molzip.zip(a, &.{&m}, .{ .label = o.label, .real_atom_labels = true }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), f.text });
                try stdout.print("{s}\n", .{f.rest});
                failures += 1;
                continue;
            },
        };
        zchem.reaction.sanitizeProduct(a, &zipped) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("line {d}: cannot sanitize the zipped molecule ({s}): {s}\n", .{ number, @errorName(err), f.text });
                try stdout.print("{s}\n", .{f.rest});
                failures += 1;
                continue;
            },
        };
        const s = try zchem.writeSmiles(a, &zipped, .{});
        try stdout.print("{s}{s}\n", .{ s, f.rest });
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem enumerate --smiles`: one CXSMILES per line.
fn enumerateSmiles(gpa: std.mem.Allocator, text: []const u8, o: Options, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    var failures: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var number: usize = 0;
    while (lines.next()) |raw_line| {
        number += 1;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var diag: zchem.Diagnostic = .{};
        var raw = zchem.mol_enumerator.rawFromCxsmiles(arena.allocator(), line, .{ .smiles_dialect = o.dialect, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), diag.message });
                failures += 1;
                continue;
            },
        };
        var ediag: zchem.mol_enumerator.Diagnostic = .{};
        var result = zchem.mol_enumerator.enumerate(gpa, &raw, .{ .max_per_operation = o.max }, &ediag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.CannotEnumerate => {
                try stderr.print("line {d}: cannot enumerate: {s}\n", .{ number, ediag.message });
                failures += 1;
                continue;
            },
        };
        defer result.deinit();
        if (result.failed > 0) {
            try stderr.print("line {d}: {d} molecules could not be sanitized\n", .{ number, result.failed });
            failures += 1;
        }
        for (result.mols) |*m| {
            const s = try zchem.writeSmiles(gpa, m, .{});
            defer gpa.free(s);
            try stdout.print("{s}\t{s}\t{d}\n", .{ s, raw.name, number });
        }
    }
    return if (failures > 0) 2 else 0;
}

/// A Marvin document: the repeat units (`SruSgroup`) of its first molecule.
fn enumerateMrv(gpa: std.mem.Allocator, text: []const u8, o: Options, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var jdiag: zchem.json.Diagnostic = .{};
    var raw = zchem.mrv.parseRaw(arena.allocator(), text, .{ .diagnostic = &jdiag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try stderr.print("record 1: {s}: {s}\n", .{ @errorName(err), jdiag.message });
            return 2;
        },
    };
    var ediag: zchem.mol_enumerator.Diagnostic = .{};
    var result = zchem.mol_enumerator.enumerate(gpa, &raw, .{ .max_per_operation = o.max }, &ediag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.CannotEnumerate => {
            try stderr.print("record 1: cannot enumerate: {s}\n", .{ediag.message});
            return 2;
        },
    };
    defer result.deinit();
    var status: u8 = 0;
    if (result.failed > 0) {
        try stderr.print("record 1: {d} molecules could not be sanitized\n", .{result.failed});
        status = 2;
    }
    for (result.mols) |*m| {
        const s = try zchem.writeSmiles(gpa, m, .{});
        defer gpa.free(s);
        try stdout.print("{s}\t{s}\t1\n", .{ s, raw.name });
    }
    return status;
}

pub fn enumerate(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "enumerate", .stdout = stdout, .stderr = stderr };
    const o = switch (try parseArgs(&ctx, args)) {
        .ok => |o| o,
        .exit => |code| return code,
    };
    const gpa = init.gpa;
    const text = ctx.readInput(o.path) catch |err| return ctx.usage("cannot read input: {s}", .{@errorName(err)});
    defer gpa.free(text);
    if (o.smiles or (o.path != null and (std.mem.endsWith(u8, o.path.?, ".smi") or std.mem.endsWith(u8, o.path.?, ".cxsmi")))) {
        return enumerateSmiles(gpa, text, o, stdout, stderr);
    }
    if (std.mem.startsWith(u8, std.mem.trimStart(u8, text, " \t\r\n"), "<")) return enumerateMrv(gpa, text, o, stdout, stderr);

    var failures: usize = 0;
    var number: usize = 0;
    var pos: usize = 0;
    while (pos < text.len) {
        // One record: up to the line of `$$$$`, or the end.
        var end = text.len;
        var next = text.len;
        var line_start = pos;
        while (line_start < text.len) {
            const nl = std.mem.indexOfScalarPos(u8, text, line_start, '\n') orelse text.len;
            if (zchem.sdf.isDelimiter(text[line_start..nl])) {
                end = line_start;
                next = @min(nl + 1, text.len);
                break;
            }
            line_start = nl + 1;
        }
        const record = text[pos..end];
        pos = next;
        if (std.mem.trim(u8, record, " \t\r\n").len == 0) continue;
        number += 1;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var mdiag: zchem.molfile.Diagnostic = .{};
        var raw = zchem.molfile.parseRaw(a, record, &mdiag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("record {d}: {s}: {s}\n", .{ number, @errorName(err), mdiag.message });
                failures += 1;
                continue;
            },
        };
        var ediag: zchem.mol_enumerator.Diagnostic = .{};
        var result = zchem.mol_enumerator.enumerate(gpa, &raw, .{ .max_per_operation = o.max }, &ediag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.CannotEnumerate => {
                try stderr.print("record {d}: cannot enumerate: {s}\n", .{ number, ediag.message });
                failures += 1;
                continue;
            },
        };
        defer result.deinit();
        if (result.failed > 0) {
            try stderr.print("record {d}: {d} molecules could not be sanitized\n", .{ number, result.failed });
            failures += 1;
        }
        for (result.mols) |*m| {
            const s = try zchem.writeSmiles(gpa, m, .{});
            defer gpa.free(s);
            try stdout.print("{s}\t{s}\t{d}\n", .{ s, raw.name, number });
        }
    }
    return if (failures > 0) 2 else 0;
}
