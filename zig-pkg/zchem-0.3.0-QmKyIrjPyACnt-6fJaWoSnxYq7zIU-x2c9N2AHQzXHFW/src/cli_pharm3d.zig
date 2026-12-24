//! `zchem pharm3d` and `zchem featmap`: 3D pharmacophore matching and
//! feature-map scoring on SD files.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const cli_lines = @import("cli_lines.zig");

const pharm3d = zchem.pharm3d;
const featmap = zchem.featmap;

pub const usage_text =
    \\Usage:
    \\  zchem pharm3d match --features FAMILIES [options] FILE.sdf
    \\  zchem pharm3d embed --features FAMILIES --bounds LIST [options] [FILE]
    \\  zchem featmap score (--ref REF.sdf | --map FILE.fm) [options] FILE.sdf
    \\  zchem featmap write --ref REF.sdf [options]
    \\
    \\pharm3d match looks for the pharmacophore in each record of an SD file
    \\(its coordinates are the conformer) and writes one line per record:
    \\record number, name, number of matches and the matches, separated by
    \\vertical bars. A match lists, for each pharmacophore feature in order,
    \\Family@atoms (the atoms of the molecule feature, comma separated),
    \\separated by spaces. No two features of a match share an atom.
    \\  --features LIST     Comma separated families (Donor, Acceptor,
    \\                      Aromatic, ...), one per pharmacophore feature
    \\  --bounds LIST       Distance bounds in angstroms, as I-J:LOW-HIGH
    \\                      (zero-based feature numbers), comma separated;
    \\                      pairs not listed are unconstrained
    \\  --bounds2d LIST     The same for bond-count distances (integers)
    \\  --use-2d            Apply the --bounds2d limits
    \\  --no-3d             Ignore the 3D distances (records need no
    \\                      coordinates)
    \\  --limit N           At most N matches per record (default 100000,
    \\                      0 for all; a record that reaches the limit is
    \\                      reported on standard error)
    \\  --fdef FILE         Feature definitions (default: RDKit's
    \\                      BaseFeatures.fdef)
    \\
    \\pharm3d embed generates conformers of each SMILES line of FILE whose
    \\features keep the distances of the pharmacophore (RDKit's
    \\EmbedPharmacophore), as an SD file with hydrogens. The features of the
    \\molecule are assigned to the pharmacophore as pharm3d match assigns
    \\them (without the 3D check); a feature of several atoms is placed at
    \\their centre. Each conformer is a record titled with the rest of the
    \\line, with the fields PHARM_MATCH (the assignment, as pharm3d match
    \\writes it), PHARM_ATTEMPT (from 0; the seed is SEED + 10 * attempt)
    \\and PHARM_MAX_VIOLATION (Angstrom by which the farthest pair of
    \\feature centres misses its bounds; 0 when all are met). A molecule
    \\without an assignment whose bounds are consistent, or without any
    \\conformer, is reported on standard error (exit status 2).
    \\  --features LIST     Comma separated families, as for match
    \\  --bounds LIST       Distance bounds, as for match
    \\  --bounds2d LIST     Bond-count bounds, applied with --use-2d
    \\  --use-2d            Apply the --bounds2d limits to the assignments
    \\  --match ATOMS       Use these atoms instead of the features: one
    \\                      comma separated list (zero-based) per feature,
    \\                      separated by semicolons, e.g. 0,1,2,3,4,5;9
    \\  --matches N         Embed onto the first N assignments whose bounds
    \\                      are consistent (default 1)
    \\  --count N           Attempts per assignment (default 10)
    \\  --target N          Stop after N conformers per assignment
    \\                      (default: --count)
    \\  --seed N            Seed of the first attempt (default 1)
    \\  --no-optimize       Write the distance-geometry coordinates (as
    \\                      RDKit does) instead of optimizing with UFF,
    \\                      the pharmacophore held as restraints
    \\  --fdef FILE         Feature definitions
    \\
    \\featmap score builds a feature map from the features of every record of
    \\the reference file (or reads one in RDKit's text format) and writes the
    \\score of each record's features as placed: record number, name, score.
    \\  --ref FILE          Reference molecules (their features, weighted
    \\                      --weight, are the map's points)
    \\  --map FILE          A feature map in the text format
    \\  --mode M            all (default), closest or best
    \\  --radius R          Cutoff radius of every family (default 2.5)
    \\  --width W           Profile width (default 1.0)
    \\  --profile P         gaussian (default), triangle or box
    \\  --weight W          Weight of the points built from --ref (default 1)
    \\  --family NAME       Only features of these families (comma
    \\                      separated) take part
    \\  --fdef FILE         Feature definitions
    \\
    \\featmap write prints the map built from --ref (or read from --map) in
    \\the text format.
    \\
    \\featmap merge --map FILE [--map2 FILE] --metric distance|overlap
    \\writes a map after RDKit's MergeFeatPoints (one map) or CombineFeatMaps
    \\(two maps; their points are merged by weighted average).
    \\  --metric M          distance or overlap
    \\  --tol T             Distance (or minimum score) for merging
    \\                      (default 1.5). As in RDKit, the squared
    \\                      distance is compared with T itself, so with
    \\                      --metric distance points merge only when
    \\                      closer than min(T, sqrt(T))
    \\  --method M          weighted_average (default), average or use_larger
    \\
;

const Args = struct {
    args: []const []const u8,
    next: usize = 0,
    stderr: *Io.Writer,
    name: []const u8,

    const Error = error{Usage} || Io.Writer.Error;

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return error.Usage;
    }

    fn value(self: *Args, option: []const u8) Error![]const u8 {
        if (self.next >= self.args.len) return self.fail("{s} needs a value", .{option});
        defer self.next += 1;
        return self.args[self.next];
    }

    fn int(self: *Args, comptime T: type, option: []const u8) Error!T {
        const text = try self.value(option);
        return std.fmt.parseInt(T, text, 10) catch self.fail("invalid value '{s}' for {s}", .{ text, option });
    }

    fn float(self: *Args, option: []const u8) Error!f64 {
        const text = try self.value(option);
        const v = std.fmt.parseFloat(f64, text) catch return self.fail("invalid value '{s}' for {s}", .{ text, option });
        if (!std.math.isFinite(v)) return self.fail("invalid value '{s}' for {s}", .{ text, option });
        return v;
    }
};

/// `zchem pharm3d ...`
pub fn runPharm3d(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    return dispatch(init, "pharm3d", "match", args, stdout, stderr);
}

/// `zchem featmap ...`
pub fn runFeatmap(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    return dispatch(init, "featmap", "score", args, stdout, stderr);
}

fn dispatch(init: std.process.Init, name: []const u8, default_command: []const u8, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    _ = default_command;
    if (args.len == 0) {
        try stderr.writeAll(usage_text);
        return 1;
    }
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    const command = args[0];
    var a: Args = .{ .args = args[1..], .stderr = stderr, .name = name };
    const result = if (std.mem.eql(u8, name, "pharm3d") and std.mem.eql(u8, command, "match"))
        match(init, &a, stdout)
    else if (std.mem.eql(u8, name, "pharm3d") and std.mem.eql(u8, command, "embed"))
        embedCommand(init, &a, stdout)
    else if (std.mem.eql(u8, name, "featmap") and std.mem.eql(u8, command, "score"))
        score(init, &a, stdout)
    else if (std.mem.eql(u8, name, "featmap") and std.mem.eql(u8, command, "write"))
        writeMap(init, &a, stdout)
    else if (std.mem.eql(u8, name, "featmap") and std.mem.eql(u8, command, "merge"))
        mergeMaps(init, &a, stdout)
    else {
        try stderr.print("zchem {s}: unknown command '{s}'\n\n", .{ name, command });
        try stderr.writeAll(usage_text);
        return 1;
    };
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn loadFactory(init: std.process.Init, a: *Args, fdef_path: ?[]const u8) !zchem.features.Factory {
    const gpa = init.gpa;
    const path = fdef_path orelse return zchem.features.Factory.initBase(gpa);
    const text = Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .unlimited) catch |err|
        return a.fail("cannot read '{s}': {t}", .{ path, err });
    defer gpa.free(text);
    var diag: zchem.features.Diagnostic = .{};
    return zchem.features.Factory.init(gpa, text, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.InvalidDefinition => return a.fail("{s}:{d}: {s}: {s}", .{ path, diag.line, diag.message, diag.text() }),
    };
}

/// Calls `visit` for every record of an SD file (`-` is standard input).
/// Records that cannot be read are reported on standard error.
fn forEachRecord(init: std.process.Init, a: *Args, path: []const u8, context: anytype, comptime visit: anytype) !void {
    const io = init.io;
    const gpa = init.gpa;
    var file: Io.File = .stdin();
    var close_file = false;
    if (!std.mem.eql(u8, path, "-")) {
        file = @import("cli_common.zig").openInput(io, path) catch |err| return a.fail("cannot open '{s}': {t}", .{ path, err });
        close_file = true;
    }
    defer if (close_file) file.close(io);
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var reader = file.readerStreaming(io, read_buffer);
    var sdf = zchem.sdf.Reader.init(gpa, &reader.interface, .{});
    defer sdf.deinit();
    while (true) {
        var record = sdf.next() catch |err| switch (err) {
            error.ReadFailed, error.StreamTooLong, error.OutOfMemory => return a.fail("{s}: {t}", .{ path, err }),
            else => {
                try a.stderr.print("zchem {s}: {s}: record {d}: {t}\n", .{ a.name, path, sdf.record_no, err });
                context.bad += 1;
                continue;
            },
        } orelse break;
        defer record.deinit();
        try visit(context, sdf.record_no, &record);
    }
}

fn splitList(arena: Allocator, text: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |piece| {
        const t = std.mem.trim(u8, piece, " ");
        if (t.len > 0) try out.append(arena, t);
    }
    return out.items;
}

const Bound = struct { i: usize, j: usize, lo: f64, hi: f64 };

/// `I-J:LOW-HIGH,...` of `option`; `whole`: bond counts, whole numbers
/// (`bound2D`). A value that is not finite is out of range; a finite one
/// of `--bounds2d` that is no usable whole number is reported as such
/// before the range is checked.
fn parseBounds(a: *Args, arena: Allocator, text: []const u8, n: usize, option: []const u8, whole: bool) ![]const Bound {
    var out: std.ArrayList(Bound) = .empty;
    for (try splitList(arena, text)) |item| {
        const colon = std.mem.indexOfScalar(u8, item, ':') orelse return a.fail("bad bound '{s}' (I-J:LOW-HIGH)", .{item});
        const pair = item[0..colon];
        const range = item[colon + 1 ..];
        const d1 = std.mem.indexOfScalar(u8, pair, '-') orelse return a.fail("bad bound '{s}' (I-J:LOW-HIGH)", .{item});
        const d2 = std.mem.indexOfScalar(u8, range, '-') orelse return a.fail("bad bound '{s}' (I-J:LOW-HIGH)", .{item});
        const i = std.fmt.parseInt(usize, pair[0..d1], 10) catch return a.fail("bad bound '{s}'", .{item});
        const j = std.fmt.parseInt(usize, pair[d1 + 1 ..], 10) catch return a.fail("bad bound '{s}'", .{item});
        const lo = std.fmt.parseFloat(f64, range[0..d2]) catch return a.fail("bad bound '{s}'", .{item});
        const hi = std.fmt.parseFloat(f64, range[d2 + 1 ..]) catch return a.fail("bad bound '{s}'", .{item});
        if (i >= n or j >= n or i == j) return a.fail("bound '{s}': feature numbers must differ and be below {d}", .{ item, n });
        if (whole) for ([_]f64{ lo, hi }) |v| {
            if (std.math.isFinite(v)) _ = try bound2D(a, v);
        };
        if (!std.math.isFinite(lo) or !std.math.isFinite(hi) or lo < 0 or hi < lo) return a.fail("{s} bound '{s}': needs 0 <= LOW <= HIGH, finite numbers", .{ option, item });
        try out.append(arena, .{ .i = i, .j = j, .lo = lo, .hi = hi });
    }
    return out.items;
}

/// A bond-count bound of `--bounds2d`: a whole number.
fn bound2D(a: *Args, v: f64) Args.Error!i64 {
    if (!std.math.isFinite(v) or v != @floor(v) or @abs(v) > 1e15) return a.fail("invalid bond-count bound {d} in --bounds2d (a whole number)", .{v});
    return @intFromFloat(v);
}

const MatchContext = struct {
    gpa: Allocator,
    out: *Io.Writer,
    factory: *const zchem.features.Factory,
    pharmacophore: *const pharm3d.Pharmacophore,
    options: pharm3d.MatchOptions,
    stderr: *Io.Writer,
    bad: usize = 0,
};

fn matchRecord(ctx: *MatchContext, number: usize, record: *zchem.sdf.Record) !void {
    var list = try ctx.factory.features(ctx.gpa, &record.mol, .{});
    defer list.deinit();
    if (ctx.options.check_3d and record.mol.coords == null) {
        try ctx.stderr.print("zchem pharm3d: record {d}: no coordinates\n", .{number});
        ctx.bad += 1;
        return;
    }
    var matches = try pharm3d.getAllPharmacophoreMatches(ctx.gpa, &record.mol, list.items, ctx.pharmacophore, ctx.options);
    defer matches.deinit();
    if (ctx.options.limit != 0 and matches.items.len >= ctx.options.limit)
        try ctx.stderr.print("zchem pharm3d: record {d}: stopped at {d} matches (--limit)\n", .{ number, matches.items.len });
    try ctx.out.print("{d}\t{s}\t{d}\t", .{ number, record.name, matches.items.len });
    for (matches.items, 0..) |m, mi| {
        if (mi > 0) try ctx.out.writeByte('|');
        for (m, 0..) |fi, k| {
            if (k > 0) try ctx.out.writeByte(' ');
            const f = list.items[fi];
            try ctx.out.print("{s}@", .{f.family});
            for (f.atoms, 0..) |atom, ai| try ctx.out.print("{s}{d}", .{ if (ai > 0) "," else "", atom });
        }
    }
    try ctx.out.writeByte('\n');
}

/// `pharm3d match`'s default `--limit`.
const default_match_limit = 100_000;

fn match(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var families_text: ?[]const u8 = null;
    var bounds_text: ?[]const u8 = null;
    var bounds2d_text: ?[]const u8 = null;
    var fdef: ?[]const u8 = null;
    var input: ?[]const u8 = null;
    // The number of assignments grows as a power of the number of features:
    // a cap keeps one record from filling the memory.
    var options: pharm3d.MatchOptions = .{ .limit = default_match_limit };
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--features")) {
            families_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--bounds")) {
            bounds_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--bounds2d")) {
            bounds2d_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--use-2d")) {
            options.use_2d_limits = true;
        } else if (std.mem.eql(u8, arg, "--no-3d")) {
            options.check_3d = false;
        } else if (std.mem.eql(u8, arg, "--limit")) {
            options.limit = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--fdef")) {
            fdef = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const families = try splitList(arena, families_text orelse return a.fail("missing --features", .{}));
    if (families.len == 0) return a.fail("--features lists no family", .{});
    const path = input orelse return a.fail("missing input file", .{});

    var factory = try loadFactory(init, a, fdef);
    defer factory.deinit();
    for (families) |fam| {
        for (factory.definitions) |d| {
            if (std.mem.eql(u8, d.family, fam)) break;
        } else return a.fail("no feature of family '{s}' is defined", .{fam});
    }
    const specs = try arena.alloc(pharm3d.Feature, families.len);
    for (families, specs) |fam, *s| s.* = .{ .family = fam, .pos = .{ 0, 0, 0 } };
    var p = try pharm3d.Pharmacophore.initUnbounded(init.gpa, specs);
    defer p.deinit();
    if (bounds_text) |t| for (try parseBounds(a, arena, t, families.len, "--bounds", false)) |b| {
        try p.setLowerBound(b.i, b.j, b.lo);
        try p.setUpperBound(b.i, b.j, b.hi);
    };
    if (bounds2d_text) |t| for (try parseBounds(a, arena, t, families.len, "--bounds2d", true)) |b| {
        try p.setLowerBound2D(b.i, b.j, try bound2D(a, b.lo));
        try p.setUpperBound2D(b.i, b.j, try bound2D(a, b.hi));
    };

    try stdout.writeAll("record\tname\tmatches\tassignments\n");
    var ctx: MatchContext = .{ .gpa = init.gpa, .out = stdout, .factory = &factory, .pharmacophore = &p, .options = options, .stderr = a.stderr };
    try forEachRecord(init, a, path, &ctx, matchRecord);
    return if (ctx.bad > 0) 2 else 0;
}

// ---------------------------------------------------------------------------

/// `--match 0,1,2;5`: one atom list per feature.
fn parseMatch(a: *Args, arena: Allocator, text: []const u8, n: usize) ![]const []const zchem.AtomIdx {
    var out: std.ArrayList([]const zchem.AtomIdx) = .empty;
    var it = std.mem.splitScalar(u8, text, ';');
    while (it.next()) |group| {
        var atoms: std.ArrayList(zchem.AtomIdx) = .empty;
        for (try splitList(arena, group)) |item| {
            try atoms.append(arena, std.fmt.parseInt(zchem.AtomIdx, item, 10) catch return a.fail("bad atom '{s}' in --match", .{item}));
        }
        if (atoms.items.len == 0) return a.fail("--match: a feature without atoms", .{});
        try out.append(arena, atoms.items);
    }
    if (out.items.len != n) return a.fail("--match lists {d} feature(s), --features {d}", .{ out.items.len, n });
    return out.items;
}

const EmbedHandler = struct {
    factory: *const zchem.features.Factory,
    pharmacophore: *const pharm3d.Pharmacophore,
    families: []const []const u8,
    match_options: pharm3d.MatchOptions,
    options: pharm3d.EmbedOptions,
    fixed_match: ?[]const []const zchem.AtomIdx,
    matches: usize,

    pub fn line(self: *const EmbedHandler, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = zchem.parseSmiles(allocator, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try log.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), text });
                return false;
            },
        };
        defer m.deinit();
        const title = std.mem.trim(u8, rest, " \t");
        if (self.fixed_match) |fixed| {
            for (fixed) |atoms| for (atoms) |x| if (x >= m.numAtoms()) {
                try log.print("line {d}: --match names atom {d}, the molecule has {d}: {s}\n", .{ number, x, m.numAtoms(), text });
                return false;
            };
            const label = try matchLabel(allocator, self.families, fixed);
            return switch (try self.embedOne(allocator, &m, fixed, label, title, out)) {
                .written => true,
                .cannot_smooth => blk: {
                    try log.print("line {d}: the bounds contradict each other: {s}\n", .{ number, text });
                    break :blk false;
                },
                .no_conformer => blk: {
                    try log.print("line {d}: no conformer after {d} attempt(s): {s}\n", .{ number, self.options.count, text });
                    break :blk false;
                },
            };
        }
        var list = try self.factory.features(allocator, &m, .{});
        defer list.deinit();
        var found = try pharm3d.getAllPharmacophoreMatches(allocator, &m, list.items, self.pharmacophore, self.match_options);
        defer found.deinit();
        var embedded: usize = 0;
        var consistent: usize = 0;
        for (found.items) |assignment| {
            if (embedded >= self.matches) break;
            const atom_match = try allocator.alloc([]const zchem.AtomIdx, assignment.len);
            for (assignment, atom_match) |fi, *am| am.* = list.items[fi].atoms;
            const label = try matchLabel(allocator, self.families, atom_match);
            switch (try self.embedOne(allocator, &m, atom_match, label, title, out)) {
                .written => {
                    consistent += 1;
                    embedded += 1;
                },
                .no_conformer => consistent += 1,
                .cannot_smooth => {},
            }
        }
        if (embedded > 0) return true;
        if (found.items.len == 0) {
            try log.print("line {d}: no assignment of the features: {s}\n", .{ number, text });
        } else if (consistent == 0) {
            try log.print("line {d}: the bounds contradict each other for all {d} assignment(s): {s}\n", .{ number, found.items.len, text });
        } else {
            try log.print("line {d}: no conformer for {d} assignment(s): {s}\n", .{ number, consistent, text });
        }
        return false;
    }

    const Outcome = enum { written, cannot_smooth, no_conformer };

    fn embedOne(self: *const EmbedHandler, allocator: Allocator, m: *const zchem.Mol, atom_match: []const []const zchem.AtomIdx, label: []const u8, title: []const u8, out: *Io.Writer) !Outcome {
        var res = pharm3d.embedPharmacophore(allocator, m, atom_match, self.pharmacophore, self.options) catch |err| switch (err) {
            error.CannotSmooth => return .cannot_smooth,
            error.InvalidMatch, error.EmbedFailed => return .cannot_smooth,
            else => |e| return e,
        };
        defer res.deinit();
        if (res.items.len == 0) return .no_conformer;
        var writer = zchem.SdfWriter.init(allocator, out);
        writer.generate_coords = false;
        for (res.items) |*e| {
            const fields = [_]zchem.SdfField{
                .{ .name = "PHARM_MATCH", .value = label },
                .{ .name = "PHARM_ATTEMPT", .value = try std.fmt.allocPrint(allocator, "{d}", .{e.attempt}) },
                .{ .name = "PHARM_MAX_VIOLATION", .value = try std.fmt.allocPrint(allocator, "{d:.4}", .{e.max_violation}) },
            };
            try writer.write(&e.mol, title, &fields);
        }
        return .written;
    }
};

/// `Family@1,2 Family@3`, as `pharm3d match` writes an assignment.
fn matchLabel(allocator: Allocator, families: []const []const u8, atom_match: []const []const zchem.AtomIdx) ![]const u8 {
    var buf: Io.Writer.Allocating = .init(allocator);
    const w = &buf.writer;
    for (atom_match, 0..) |atoms, k| {
        if (k > 0) try w.writeByte(' ');
        try w.print("{s}@", .{families[k]});
        for (atoms, 0..) |x, ai| try w.print("{s}{d}", .{ if (ai > 0) "," else "", x });
    }
    return buf.written();
}

fn embedCommand(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var families_text: ?[]const u8 = null;
    var bounds_text: ?[]const u8 = null;
    var bounds2d_text: ?[]const u8 = null;
    var match_text: ?[]const u8 = null;
    var fdef: ?[]const u8 = null;
    var input: ?[]const u8 = null;
    var match_options: pharm3d.MatchOptions = .{ .check_3d = false };
    var options: pharm3d.EmbedOptions = .{};
    var matches: usize = 1;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--features")) {
            families_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--bounds")) {
            bounds_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--bounds2d")) {
            bounds2d_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--use-2d")) {
            match_options.use_2d_limits = true;
        } else if (std.mem.eql(u8, arg, "--match")) {
            match_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--matches")) {
            matches = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--count")) {
            options.count = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--target")) {
            options.target = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            options.seed = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "--no-optimize")) {
            options.optimize = false;
        } else if (std.mem.eql(u8, arg, "--fdef")) {
            fdef = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const families = try splitList(arena, families_text orelse return a.fail("missing --features", .{}));
    if (families.len == 0) return a.fail("--features lists no family", .{});
    const fixed = if (match_text) |t| try parseMatch(a, arena, t, families.len) else null;

    var factory = try loadFactory(init, a, fdef);
    defer factory.deinit();
    if (fixed == null) for (families) |fam| {
        for (factory.definitions) |d| {
            if (std.mem.eql(u8, d.family, fam)) break;
        } else return a.fail("no feature of family '{s}' is defined", .{fam});
    };
    const specs = try arena.alloc(pharm3d.Feature, families.len);
    for (families, specs) |fam, *sp| sp.* = .{ .family = fam, .pos = .{ 0, 0, 0 } };
    var p = try pharm3d.Pharmacophore.initUnbounded(init.gpa, specs);
    defer p.deinit();
    if (bounds_text) |t| for (try parseBounds(a, arena, t, families.len, "--bounds", false)) |b| {
        if (!(b.lo <= b.hi) or b.lo < 0) return a.fail("bound {d}-{d}: the range {d}-{d} is empty", .{ b.i, b.j, b.lo, b.hi });
        try p.setLowerBound(b.i, b.j, b.lo);
        try p.setUpperBound(b.i, b.j, b.hi);
    };
    if (bounds2d_text) |t| for (try parseBounds(a, arena, t, families.len, "--bounds2d", true)) |b| {
        try p.setLowerBound2D(b.i, b.j, try bound2D(a, b.lo));
        try p.setUpperBound2D(b.i, b.j, try bound2D(a, b.hi));
    };
    var handler: EmbedHandler = .{
        .factory = &factory,
        .pharmacophore = &p,
        .families = families,
        .match_options = match_options,
        .options = options,
        .fixed_match = fixed,
        .matches = matches,
    };
    return cli_lines.forEachLine(init, stdout, a.stderr, .{ .name = "pharm3d embed", .path = input }, &handler);
}

// ---------------------------------------------------------------------------

const MapSettings = struct {
    ref: ?[]const u8 = null,
    map_file: ?[]const u8 = null,
    fdef: ?[]const u8 = null,
    mode: featmap.ScoreMode = .all,
    params: featmap.Params = .{},
    weight: f64 = 1.0,
    families: ?[]const []const u8 = null,
    map2_file: ?[]const u8 = null,
    merge: featmap.MergeOptions = .{},
};

fn familyWanted(s: *const MapSettings, family: []const u8) bool {
    const list = s.families orelse return true;
    for (list) |f| if (std.mem.eql(u8, f, family)) return true;
    return false;
}

const BuildContext = struct {
    gpa: Allocator,
    factory: *const zchem.features.Factory,
    settings: *const MapSettings,
    map: *featmap.FeatMap,
    bad: usize = 0,
};

fn addRecordToMap(ctx: *BuildContext, _: usize, record: *zchem.sdf.Record) !void {
    if (record.mol.coords == null) {
        ctx.bad += 1;
        return;
    }
    var list = try ctx.factory.features(ctx.gpa, &record.mol, .{});
    defer list.deinit();
    for (list.items) |f| {
        if (!familyWanted(ctx.settings, f.family)) continue;
        try ctx.map.addFeature(f, ctx.settings.weight);
    }
}

fn parseMapSettings(a: *Args, arena: Allocator, input: *?[]const u8) !MapSettings {
    var s: MapSettings = .{};
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--ref")) {
            s.ref = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--map")) {
            s.map_file = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--map2")) {
            s.map2_file = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--metric")) {
            const t = try a.value(arg);
            s.merge.metric = if (std.mem.eql(u8, t, "distance")) .distance else if (std.mem.eql(u8, t, "overlap")) .overlap else return a.fail("unknown metric '{s}' (distance or overlap)", .{t});
        } else if (std.mem.eql(u8, arg, "--tol")) {
            s.merge.tol = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--method")) {
            const t = try a.value(arg);
            s.merge.method = std.meta.stringToEnum(featmap.MergeMethod, t) orelse return a.fail("unknown method '{s}'", .{t});
        } else if (std.mem.eql(u8, arg, "--fdef")) {
            s.fdef = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--mode")) {
            const t = try a.value(arg);
            s.mode = std.meta.stringToEnum(featmap.ScoreMode, t) orelse return a.fail("unknown mode '{s}' (all, closest or best)", .{t});
        } else if (std.mem.eql(u8, arg, "--radius")) {
            s.params.radius = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--width")) {
            s.params.width = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--profile")) {
            const t = try a.value(arg);
            s.params.profile = std.meta.stringToEnum(featmap.Profile, t) orelse return a.fail("unknown profile '{s}' (gaussian, triangle or box)", .{t});
        } else if (std.mem.eql(u8, arg, "--weight")) {
            s.weight = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--family")) {
            s.families = try splitList(arena, try a.value(arg));
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input.* != null) return a.fail("more than one input file", .{});
            input.* = arg;
        }
    }
    return s;
}

/// The map of the settings: from the text file, or from the reference
/// molecules with the same parameters for every family of the factory.
/// `skipped` counts the reference records left out.
fn buildMap(init: std.process.Init, a: *Args, s: *const MapSettings, factory: *const zchem.features.Factory, skipped: *usize) !featmap.FeatMap {
    const gpa = init.gpa;
    if (s.map_file) |path| {
        if (s.ref != null) return a.fail("--ref and --map are exclusive", .{});
        // No map exists until the file is read: nothing to free when
        // that fails.
        return readMapFile(init, a, path);
    }
    var fm = featmap.FeatMap.init(gpa);
    errdefer fm.deinit();
    const ref = s.ref orelse return a.fail("needs --ref or --map", .{});
    fm.score_mode = s.mode;
    for (factory.definitions) |d| try fm.setParams(d.family, s.params);
    var ctx: BuildContext = .{ .gpa = gpa, .factory = factory, .settings = s, .map = &fm };
    try forEachRecord(init, a, ref, &ctx, addRecordToMap);
    if (ctx.bad > 0) try a.stderr.print("zchem {s}: {d} reference records skipped\n", .{ a.name, ctx.bad });
    skipped.* = ctx.bad;
    return fm;
}

const ScoreContext = struct {
    gpa: Allocator,
    out: *Io.Writer,
    factory: *const zchem.features.Factory,
    settings: *const MapSettings,
    map: *const featmap.FeatMap,
    stderr: *Io.Writer,
    bad: usize = 0,
};

fn scoreRecord(ctx: *ScoreContext, number: usize, record: *zchem.sdf.Record) !void {
    if (record.mol.coords == null) {
        try ctx.stderr.print("zchem featmap: record {d}: no coordinates\n", .{number});
        ctx.bad += 1;
        return;
    }
    var list = try ctx.factory.features(ctx.gpa, &record.mol, .{});
    defer list.deinit();
    var probe: std.ArrayList(featmap.Point) = .empty;
    defer probe.deinit(ctx.gpa);
    for (list.items) |f| {
        if (!familyWanted(ctx.settings, f.family)) continue;
        try probe.append(ctx.gpa, featmap.pointFromFeature(f, 0).?);
    }
    var result = try ctx.map.scoreFeats(ctx.gpa, probe.items);
    defer result.deinit();
    try ctx.out.print("{d}\t{s}\t{d:.6}\n", .{ number, record.name, result.total });
}

fn score(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    var input: ?[]const u8 = null;
    const settings = try parseMapSettings(a, arena_state.allocator(), &input);
    const path = input orelse return a.fail("missing input file", .{});
    var factory = try loadFactory(init, a, settings.fdef);
    defer factory.deinit();
    var ref_skipped: usize = 0;
    var fm = try buildMap(init, a, &settings, &factory, &ref_skipped);
    defer fm.deinit();
    if (settings.map_file != null) {
        // A map from a file keeps its own modes.
    }
    try stdout.writeAll("record\tname\tscore\n");
    var ctx: ScoreContext = .{ .gpa = init.gpa, .out = stdout, .factory = &factory, .settings = &settings, .map = &fm, .stderr = a.stderr };
    forEachRecord(init, a, path, &ctx, scoreRecord) catch |err| switch (err) {
        error.UnknownFamily => return a.fail("a feature family has no parameters in the map", .{}),
        else => return err,
    };
    return if (ctx.bad + ref_skipped > 0) 2 else 0;
}

fn writeMap(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    var input: ?[]const u8 = null;
    const settings = try parseMapSettings(a, arena_state.allocator(), &input);
    if (input != null) return a.fail("unexpected argument '{s}'", .{input.?});
    var factory = try loadFactory(init, a, settings.fdef);
    defer factory.deinit();
    var ref_skipped: usize = 0;
    var fm = try buildMap(init, a, &settings, &factory, &ref_skipped);
    defer fm.deinit();
    try featmap.write(&fm, stdout);
    return if (ref_skipped > 0) 2 else 0;
}

fn readMapFile(init: std.process.Init, a: *Args, path: []const u8) !featmap.FeatMap {
    const gpa = init.gpa;
    const text = Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .unlimited) catch |err|
        return a.fail("cannot read '{s}': {t}", .{ path, err });
    defer gpa.free(text);
    var diag: featmap.ParseDiagnostic = .{};
    return featmap.parse(gpa, text, &diag) catch |err| switch (err) {
        error.InvalidFeatMap => return a.fail("{s}:{d}: {s}", .{ path, diag.line, diag.message }),
        else => |e| return e,
    };
}

fn mergeMaps(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    var input: ?[]const u8 = null;
    const settings = try parseMapSettings(a, arena_state.allocator(), &input);
    if (input != null) return a.fail("unexpected argument '{s}'", .{input.?});
    const path = settings.map_file orelse return a.fail("needs --map", .{});
    if (settings.merge.metric == .no_merge) return a.fail("needs --metric", .{});
    var fm = try readMapFile(init, a, path);
    defer fm.deinit();
    if (settings.map2_file) |path2| {
        var fm2 = try readMapFile(init, a, path2);
        defer fm2.deinit();
        var o = settings.merge;
        o.method = .weighted_average;
        var combined = try featmap.combineFeatMaps(init.gpa, &fm, &fm2, o);
        defer combined.deinit();
        try featmap.write(&combined, stdout);
    } else {
        _ = try featmap.mergeFeatPoints(init.gpa, &fm, settings.merge);
        try featmap.write(&fm, stdout);
    }
    return 0;
}
