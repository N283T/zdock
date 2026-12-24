//! Query Mol blocks on the command line: `zchem match --query-mol FILE`
//! (a Mol block with query features as the pattern) and `zchem smarts
//! --from-mol FILE` (its SMARTS); `zchem match --generic` (generic groups,
//! from a Mol block or a pattern with CXSMILES atom labels).

const std = @import("std");
const Io = std.Io;
const zchem = @import("zchem");

const mq = zchem.molfile_query;
const gg = zchem.generic_groups;

const usage =
    \\usage: zchem match --query-mol FILE.mol [options] [SMILES-FILE]
    \\       zchem match --generic [--smiles] PATTERN [options] [SMILES-FILE]
    \\
    \\Reads FILE.mol (V2000 or V3000, with MDL query features) as a query
    \\(a Marvin or ChemDraw document works too: its first molecule, with
    \\query bonds and atoms)
    \\and searches the molecules of SMILES-FILE (default standard input).
    \\With --generic, an atom labelled with a generic group (RDKit's names:
    \\ARY, ALK, CYC, ... as an atom symbol or a SUP S-group) only matches
    \\where a group of that kind is attached. Without --query-mol the
    \\pattern is SMARTS (with --smiles, SMILES) whose CXSMILES block labels
    \\the atoms, as in '*C=O |$ARY_p;;$|'.
    \\Prints the lines that match, or with
    \\  -c, --count        the number of matches before each line
    \\  --matches          the matches (atom indices of the target in query
    \\                     atom order, `,` within a match, `;` between)
    \\  --generic          check generic groups (RDKit's useGenericMatchers)
    \\  --smiles           with --generic and a pattern: read it as SMILES
    \\  --keep-hs          keep the explicit hydrogens of the molecules
    \\                     (`[H]`), as RDKit's removeHs=False
    \\  --chirality        compare tetrahedral and cis/trans stereo
    \\  --no-uniquify      report every mapping, not each atom set once
    \\  --max-matches N    stop after N matches (default 1000)
    \\  --threads N        process lines on N threads (0: one per CPU;
    \\                     default 1); the output is the same for any N
    \\  --write-mol        print the query as a V2000 Mol block and stop
    \\  --write-v3000      the same as V3000
    \\  --write-smarts     print the query as SMARTS and stop
    \\
;

fn readQuery(init: std.process.Init, path: []const u8, stderr: *Io.Writer) !?mq.QueryMol {
    const text = Io.Dir.cwd().readFileAlloc(init.io, path, init.arena.allocator(), .unlimited) catch |err| {
        try stderr.print("zchem: cannot read '{s}': {s}\n", .{ path, @errorName(err) });
        return null;
    };
    if (isXml(text)) return readXmlQuery(init, path, text, stderr);
    var diag: mq.Diagnostic = .{};
    return mq.parseQueryMol(init.gpa, text, .{ .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try stderr.print("zchem: {s}: {s}", .{ path, @errorName(err) });
            if (diag.line != 0) try stderr.print(" at line {d}", .{diag.line});
            if (diag.message.len > 0) try stderr.print(": {s}", .{diag.message});
            try stderr.writeByte('\n');
            return null;
        },
    };
}

fn isXml(text: []const u8) bool {
    return std.mem.startsWith(u8, std.mem.trimStart(u8, text, " \t\r\n"), "<");
}

/// The queries of a Marvin or ChemDraw document: one for each molecule of a
/// CDXML document, the first molecule of a Marvin one. The caller
/// deinitializes them and frees the slice.
fn readXmlQueries(init: std.process.Init, path: []const u8, text: []const u8, stderr: *Io.Writer) !?[]mq.QueryMol {
    var jdiag: zchem.json.Diagnostic = .{};
    const gpa = init.gpa;
    const result: anyerror![]mq.QueryMol = blk: {
        if (std.mem.indexOf(u8, text, "<CDXML") != null) break :blk zchem.cdxml.parseQueries(gpa, text, .{ .diagnostic = &jdiag });
        const one = zchem.mrv.parseQuery(gpa, text, .{ .diagnostic = &jdiag }) catch |err| break :blk err;
        const all = gpa.alloc(mq.QueryMol, 1) catch |err| {
            var q = one;
            q.deinit();
            break :blk err;
        };
        all[0] = one;
        break :blk all;
    };
    return result catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try stderr.print("zchem: {s}: {s}", .{ path, @errorName(err) });
            if (jdiag.message.len > 0) try stderr.print(": {s}", .{jdiag.message});
            try stderr.writeByte('\n');
            return null;
        },
    };
}

/// A Marvin or ChemDraw document as the query (its first molecule).
fn readXmlQuery(init: std.process.Init, path: []const u8, text: []const u8, stderr: *Io.Writer) !?mq.QueryMol {
    const all = try readXmlQueries(init, path, text, stderr) orelse return null;
    defer init.gpa.free(all);
    if (all.len == 0) {
        try stderr.print("zchem: {s}: no molecule\n", .{path});
        return null;
    }
    for (all[1..]) |*q| q.deinit();
    return all[0];
}

/// A SMARTS (or SMILES) pattern with an optional CXSMILES block whose atom
/// labels name generic groups. The labels are kept in their short form.
fn readPattern(init: std.process.Init, text: []const u8, as_smiles: bool, stderr: *Io.Writer) !?mq.QueryMol {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const parts = zchem.cxsmiles.split(text);
    var query: zchem.Query = undefined;
    var groups: []?gg.Group = undefined;
    if (as_smiles) {
        var diag: zchem.Diagnostic = .{};
        var m = zchem.parseSmiles(gpa, text, .{ .strict_cx = false, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("zchem match: pattern: {s}", .{@errorName(err)});
                if (diag.message.len > 0) try stderr.print(": {s}", .{diag.message});
                try stderr.print(": {s}\n", .{text});
                return null;
            },
        };
        defer m.deinit();
        query = try zchem.queryFromMol(gpa, &m);
        groups = try gg.fromMolLabels(arena, &m);
    } else {
        if (parts.rest.len != 0) {
            try stderr.print("zchem match: text after the pattern: {s}\n", .{text});
            return null;
        }
        var diag: zchem.Diagnostic = .{};
        query = zchem.parseSmarts(gpa, parts.smiles, .{ .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try stderr.print("zchem match: pattern: {s}", .{@errorName(err)});
                if (diag.message.len > 0) try stderr.print(": {s}", .{diag.message});
                try stderr.print(": {s}\n", .{text});
                return null;
            },
        };
        groups = try gg.fromCxBlock(arena, parts.block orelse "", query.numAtoms());
    }
    errdefer query.deinit();
    const labels = try query.arena.allocator().alloc(?[]const u8, query.numAtoms());
    for (labels, 0..) |*l, i| l.* = if (i < groups.len) if (groups[i]) |g| g.abbreviation() else null else null;
    return .{ .query = query, .labels = labels };
}

/// `zchem smarts --from-mol FILE`: the SMARTS of a query Mol block (or of
/// each molecule of a Marvin or ChemDraw document).
pub fn smartsFromMol(init: std.process.Init, path: []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const text_in = Io.Dir.cwd().readFileAlloc(init.io, path, init.arena.allocator(), .unlimited) catch |err| {
        try stderr.print("zchem: cannot read '{s}': {s}\n", .{ path, @errorName(err) });
        return 1;
    };
    if (isXml(text_in)) {
        // A document: one line for each molecule.
        const all = try readXmlQueries(init, path, text_in, stderr) orelse return 1;
        defer init.gpa.free(all);
        for (all) |*q| {
            defer q.deinit();
            const text = try zchem.writeSmarts(init.gpa, &q.query);
            defer init.gpa.free(text);
            try stdout.print("{s}\n", .{text});
        }
        return 0;
    }
    var qm = try readQuery(init, path, stderr) orelse return 1;
    defer qm.deinit();
    const text = try zchem.writeSmarts(init.gpa, &qm.query);
    defer init.gpa.free(text);
    try stdout.print("{s}\n", .{text});
    return 0;
}

/// `zchem match --query-mol FILE ...`; `args` are the arguments after
/// `match`.
pub fn match(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var options: zchem.substructure.Options = .{};
    var query_path: ?[]const u8 = null;
    var pattern: ?[]const u8 = null;
    var input: ?[]const u8 = null;
    var count = false;
    var show_matches = false;
    var generic = false;
    var as_smiles = false;
    var keep_hs = false;
    const Write = enum { none, v2000, v3000, smarts };
    var write: Write = .none;
    var threads: usize = 1;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--query-mol")) {
            i += 1;
            if (i >= args.len) {
                try stderr.writeAll("zchem match: --query-mol needs a path\n");
                return 1;
            }
            query_path = args[i];
        } else if (std.mem.eql(u8, arg, "-c") or std.mem.eql(u8, arg, "--count")) {
            count = true;
        } else if (std.mem.eql(u8, arg, "--matches")) {
            show_matches = true;
        } else if (std.mem.eql(u8, arg, "--generic")) {
            generic = true;
        } else if (std.mem.eql(u8, arg, "--smiles")) {
            as_smiles = true;
        } else if (std.mem.eql(u8, arg, "--keep-hs")) {
            keep_hs = true;
        } else if (std.mem.eql(u8, arg, "--chirality")) {
            options.use_chirality = true;
        } else if (std.mem.eql(u8, arg, "--no-uniquify")) {
            options.uniquify = false;
        } else if (std.mem.eql(u8, arg, "--max-matches")) {
            i += 1;
            options.max_matches = std.fmt.parseInt(usize, if (i < args.len) args[i] else "", 10) catch {
                try stderr.writeAll("zchem match: --max-matches needs a number\n");
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            threads = std.fmt.parseInt(usize, if (i < args.len) args[i] else "", 10) catch {
                try stderr.writeAll("zchem match: --threads needs a number of threads\n");
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "--write-mol")) {
            write = .v2000;
        } else if (std.mem.eql(u8, arg, "--write-v3000")) {
            write = .v3000;
        } else if (std.mem.eql(u8, arg, "--write-smarts")) {
            write = .smarts;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try stdout.writeAll(usage);
            return 0;
        } else if (arg.len > 1 and arg[0] == '-') {
            try stderr.print("zchem match: unknown option '{s}' with {s} (see zchem match --query-mol FILE --help)\n", .{ arg, if (query_path != null) "--query-mol" else "--generic" });
            return 1;
        } else if (query_path == null and pattern == null) {
            pattern = arg;
        } else if (input == null) {
            input = arg;
        } else {
            try stderr.writeAll("zchem match: too many arguments\n");
            return 1;
        }
    }
    // Without --query-mol the first argument is the pattern.
    if (query_path != null and pattern != null) {
        if (input != null) {
            try stderr.writeAll("zchem match: too many arguments\n");
            return 1;
        }
        input = pattern;
        pattern = null;
    }
    if (query_path != null and as_smiles) {
        try stderr.writeAll("zchem match: --smiles and --query-mol cannot be combined\n");
        return 1;
    }
    var qm = (if (query_path) |p| try readQuery(init, p, stderr) else try readPattern(init, pattern orelse {
        try stderr.writeAll("zchem match: missing pattern\n");
        return 1;
    }, as_smiles, stderr)) orelse return 1;
    defer qm.deinit();
    var groups: []?gg.Group = &.{};
    if (generic) {
        groups = try gg.fromLabels(init.arena.allocator(), qm.labels);
        try gg.prepareQuery(&qm.query, groups);
    }
    switch (write) {
        .none => {},
        .smarts => {
            const text = try zchem.writeSmarts(gpa, &qm.query);
            defer gpa.free(text);
            try stdout.print("{s}\n", .{text});
            return 0;
        },
        .v2000, .v3000 => {
            const text = try mq.write(gpa, &qm.query, .{ .v3000 = write == .v3000, .labels = qm.labels, .coords = qm.coords, .kekule = qm.kekule, .crossed = qm.crossed });
            defer gpa.free(text);
            try stdout.writeAll(text);
            return 0;
        },
    }

    const handler: QueryMatch = .{ .query = &qm.query, .options = options, .count = count, .show_matches = show_matches, .generic = generic, .groups = groups, .keep_hs = keep_hs };
    // 2 when a line cannot be read, as plain `zchem match`.
    return @import("cli_lines.zig").forEachLine(init, stdout, stderr, .{ .name = "match", .path = input, .split = .blank, .threads = threads }, &handler);
}

const QueryMatch = struct {
    pub const thread_safe = true;

    query: *const zchem.Query,
    options: zchem.substructure.Options,
    count: bool,
    show_matches: bool,
    /// With `--generic`: the generic group of each query atom.
    generic: bool = false,
    groups: []const ?gg.Group = &.{},
    keep_hs: bool = false,

    pub fn line(self: *const QueryMatch, allocator: std.mem.Allocator, line_no: usize, smiles: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        // The SMILES and the rest are adjacent parts of the line.
        const text = smiles.ptr[0 .. smiles.len + rest.len];
        var m = zchem.parseSmiles(allocator, smiles, .{ .remove_hs = !self.keep_hs }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try log.print("line {d}: {s}: {s}\n", .{ line_no, @errorName(err), smiles });
                if (self.count or self.show_matches) try out.print("\t{s}\n", .{text});
                return false;
            },
        };
        var target = try zchem.substructure.Target.init(allocator, &m);
        var found = if (self.generic)
            try gg.allMatches(allocator, &target, &m, self.query, self.groups, self.options)
        else
            try target.allMatches(allocator, self.query, self.options);
        defer found.deinit();
        if (self.show_matches) {
            for (0..found.len()) |k| {
                if (k > 0) try out.writeByte(';');
                for (found.get(k), 0..) |a, j| {
                    if (j > 0) try out.writeByte(',');
                    try out.print("{d}", .{a});
                }
            }
            try out.print("\t{s}\n", .{text});
        } else if (self.count) {
            try out.print("{d}\t{s}\n", .{ found.len(), text });
        } else if (found.len() > 0) {
            try out.print("{s}\n", .{text});
        }
        return true;
    }
};
