//! `zchem fp --type e3fp|gobbi3d|pharm3d|electroshape|atompair3d`: fingerprints of
//! the conformers in an SD file, one line per record.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const fingerprint = zchem.fingerprint;

pub const Kind = enum { e3fp, gobbi3d, pharm3d, electroshape, atompair3d };

pub const usage_text =
    \\Usage: zchem fp --type e3fp|gobbi3d|pharm3d|electroshape|atompair3d [options]
    \\       FILE.sdf
    \\
    \\Fingerprints of the conformer (the coordinates) of each record of an SD
    \\file. One line per record: the fingerprint, a tab and the record name.
    \\Records that cannot be read or described are reported on standard error
    \\and give an empty fingerprint.
    \\
    \\  e3fp          E3FP (Axen et al. 2017), written as bit ids, or as
    \\                id:count with --format counts
    \\  gobbi3d       Gobbi pharmacophore bits (--type gobbi) with the
    \\                distances between the features taken from the conformer
    \\  pharm3d       the same for RDKit's BaseFeatures.fdef (--type pharm2d)
    \\  electroshape  15 numbers: USR with the partial charge as a fourth
    \\                dimension (Armstrong et al. 2010)
    \\  atompair3d    atom pairs (--type atompair) with the distance between
    \\                the atoms in whole angstroms, rounded down (RDKit's
    \\                use2D=False), unfolded: pair codes, or code:count
    \\
    \\Options:
    \\  --format bits|counts   Bit ids (default) or id:count (e3fp, gobbi3d,
    \\                         pharm3d, atompair3d)
    \\  --keep-hs, --remove-hs Read the records with the hydrogens as atoms,
    \\                         or without them (default: removed for e3fp,
    \\                         which ignores them, kept for the others)
    \\  --first N              Conformers: only the first N consecutive records
    \\                         with the same name (the e3fp package's `first`;
    \\                         the others are skipped). A record without a
    \\                         name is a molecule of its own
    \\  --conformers each|union
    \\                         each  one line per record (default)
    \\                         union one line per molecule, the consecutive
    \\                               records of one name being its conformers:
    \\                               the union of their bit ids, or with
    \\                               --format counts the counts added up
    \\                               (e3fp, gobbi3d, pharm3d, atompair3d)
    \\
    \\Options for e3fp (the defaults of the e3fp package):
    \\  --size N               Fold to N bits, a power of two up to 2^32
    \\                         (default 4294967296: no folding)
    \\  --level N              Iterations, -1 until nothing new (default 5)
    \\  --radius-multiplier X  Shell radius per level in angstroms (1.718)
    \\  --no-stereo            Leave out the position of the neighbours
    \\  --no-disconnected      Only bonded atoms in a shell
    \\  --keep-floating        Keep atoms without bonds
    \\  --rdkit-invariants     Start from RDKit's Morgan atom invariants
    \\
    \\Options for gobbi3d and pharm3d (distances are cut to whole angstroms):
    \\  --bins LIST            Distance bins as MIN-MAX, comma separated
    \\                         (default: Gobbi's 2-3, 3-4, ..., 8-100 and
    \\                         0-2, 2-5, 5-8)
    \\  --fdef FILE            Feature definitions (with --bins)
    \\  --no-triangle-prune    Number the bins that cannot form a triangle
    \\  --min-points N, --max-points N   Features per pharmacophore (2 and 3)
    \\
    \\Options for electroshape:
    \\  --charges gasteiger|mmff94   Partial charges (default gasteiger)
    \\  --hydrogen-charges     Use the charge of hydrogen atoms (default 0)
    \\
;

/// Whether the arguments of `zchem fp` select one of these types.
pub fn selects(args: []const []const u8) bool {
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--type") and std.meta.stringToEnum(Kind, args[i + 1]) != null) return true;
    }
    return false;
}

const Settings = struct {
    kind: Kind = .e3fp,
    counts: bool = false,
    remove_hs: ?bool = null,
    e3fp: fingerprint.e3fp.Options = .{},
    bins: ?[]const fingerprint.pharm2d.Bin = null,
    fdef: ?[]const u8 = null,
    triangle_prune: bool = true,
    min_points: u32 = 2,
    max_points: u32 = 3,
    mmff: bool = false,
    hydrogen_charges: bool = false,
    /// Conformers (consecutive records of one name) per molecule.
    first: ?usize = null,
    union_conformers: bool = false,
};

const Args = struct {
    args: []const []const u8,
    next: usize = 0,
    stderr: *Io.Writer,

    const Error = error{Usage} || Io.Writer.Error;

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem fp: " ++ fmt ++ "\n", values);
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
        return std.fmt.parseFloat(f64, text) catch self.fail("invalid value '{s}' for {s}", .{ text, option });
    }
};

fn parseBins(a: *Args, arena: Allocator, text: []const u8) ![]const fingerprint.pharm2d.Bin {
    var out: std.ArrayList(fingerprint.pharm2d.Bin) = .empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |piece| {
        const dash = std.mem.indexOfScalar(u8, piece, '-') orelse return a.fail("bad bin '{s}' (MIN-MAX)", .{piece});
        const lo = std.fmt.parseInt(u32, piece[0..dash], 10) catch return a.fail("bad bin '{s}'", .{piece});
        const hi = std.fmt.parseInt(u32, piece[dash + 1 ..], 10) catch return a.fail("bad bin '{s}'", .{piece});
        if (hi <= lo or (out.items.len > 0 and out.items[out.items.len - 1].max != lo)) return a.fail("bins must be contiguous and increasing: '{s}'", .{piece});
        try out.append(arena, .{ .min = lo, .max = hi });
    }
    if (out.items.len == 0 or out.items.len >= 256) return a.fail("--bins needs 1 to 255 bins", .{});
    return out.items;
}

/// `zchem fp ...` for the types above; `args` follow the command name.
pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var a: Args = .{ .args = args, .stderr = stderr };
    return runChecked(init, &a, arena, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn runChecked(init: std.process.Init, a: *Args, arena: Allocator, stdout: *Io.Writer) !u8 {
    var s: Settings = .{};
    var input: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--type")) {
            const text = try a.value(arg);
            s.kind = std.meta.stringToEnum(Kind, text) orelse return a.fail("unknown fingerprint type '{s}'", .{text});
        } else if (std.mem.eql(u8, arg, "--format")) {
            const text = try a.value(arg);
            if (std.mem.eql(u8, text, "counts")) {
                s.counts = true;
            } else if (!std.mem.eql(u8, text, "bits")) return a.fail("unknown format '{s}'", .{text});
        } else if (std.mem.eql(u8, arg, "--keep-hs")) {
            s.remove_hs = false;
        } else if (std.mem.eql(u8, arg, "--remove-hs")) {
            s.remove_hs = true;
        } else if (std.mem.eql(u8, arg, "--first")) {
            s.first = try a.int(usize, arg);
            if (s.first == 0) return a.fail("--first needs at least 1", .{});
        } else if (std.mem.eql(u8, arg, "--conformers")) {
            const text = try a.value(arg);
            if (std.mem.eql(u8, text, "union")) {
                s.union_conformers = true;
            } else if (!std.mem.eql(u8, text, "each")) return a.fail("unknown --conformers '{s}' (each or union)", .{text});
        } else if (std.mem.eql(u8, arg, "--size")) {
            s.e3fp.bits = try a.int(u64, arg);
            const bits = s.e3fp.bits;
            if (bits == 0 or bits > (1 << 32) or !std.math.isPowerOfTwo(bits)) return a.fail("--size must be a power of two up to 2^32", .{});
        } else if (std.mem.eql(u8, arg, "--level")) {
            s.e3fp.level = try a.int(i32, arg);
        } else if (std.mem.eql(u8, arg, "--radius-multiplier")) {
            s.e3fp.radius_multiplier = try a.float(arg);
            if (!(s.e3fp.radius_multiplier > 0 and std.math.isFinite(s.e3fp.radius_multiplier)))
                return a.fail("--radius-multiplier needs a number above 0", .{});
        } else if (std.mem.eql(u8, arg, "--no-stereo")) {
            s.e3fp.stereo = false;
        } else if (std.mem.eql(u8, arg, "--no-disconnected")) {
            s.e3fp.include_disconnected = false;
        } else if (std.mem.eql(u8, arg, "--keep-floating")) {
            s.e3fp.exclude_floating = false;
        } else if (std.mem.eql(u8, arg, "--rdkit-invariants")) {
            s.e3fp.rdkit_invariants = true;
        } else if (std.mem.eql(u8, arg, "--bins")) {
            s.bins = try parseBins(a, arena, try a.value(arg));
        } else if (std.mem.eql(u8, arg, "--fdef")) {
            s.fdef = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--no-triangle-prune")) {
            s.triangle_prune = false;
        } else if (std.mem.eql(u8, arg, "--min-points")) {
            s.min_points = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--max-points")) {
            s.max_points = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--charges")) {
            const text = try a.value(arg);
            if (std.mem.eql(u8, text, "mmff94")) {
                s.mmff = true;
            } else if (!std.mem.eql(u8, text, "gasteiger")) return a.fail("unknown charge model '{s}'", .{text});
        } else if (std.mem.eql(u8, arg, "--hydrogen-charges")) {
            s.hydrogen_charges = true;
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    if (s.min_points < 2 or s.max_points > 3 or s.min_points > s.max_points) return a.fail("--min-points and --max-points must be within 2 and 3", .{});
    if (s.union_conformers and s.kind == .electroshape) return a.fail("--conformers union does not apply to electroshape fingerprints", .{});
    const gpa = init.gpa;

    var sig: ?fingerprint.pharm2d.SigFactory = null;
    defer if (sig) |*x| x.deinit();
    switch (s.kind) {
        .gobbi3d, .pharm3d => {
            const bins = s.bins orelse if (s.kind == .gobbi3d) &fingerprint.pharm2d.gobbi_bins else &fingerprint.pharm2d.base_bins;
            const factory = if (s.fdef) |path| blk: {
                const text = Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .unlimited) catch |err|
                    return a.fail("cannot read '{s}': {t}", .{ path, err });
                defer gpa.free(text);
                var diag: zchem.features.Diagnostic = .{};
                break :blk zchem.features.Factory.init(gpa, text, &diag) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidDefinition => return a.fail("{s}: {s}", .{ path, diag.text() }),
                };
            } else if (s.kind == .gobbi3d)
                zchem.features.Factory.init(gpa, fingerprint.pharm2d.gobbi_fdef, null) catch unreachable
            else
                try zchem.features.Factory.initBase(gpa);
            sig = try fingerprint.pharm2d.SigFactory.init(gpa, factory, .{
                .bins = bins,
                .min_points = s.min_points,
                .max_points = s.max_points,
                .triangle_prune = s.triangle_prune and s.kind == .gobbi3d,
            });
        },
        else => {},
    }

    const path = input orelse "-";
    var file: Io.File = .stdin();
    var close_file = false;
    if (!std.mem.eql(u8, path, "-")) {
        file = @import("cli_common.zig").openInput(init.io, path) catch |err| return a.fail("cannot open '{s}': {t}", .{ path, err });
        close_file = true;
    }
    defer if (close_file) file.close(init.io);
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var reader = file.readerStreaming(init.io, read_buffer);
    const remove_hs = s.remove_hs orelse (s.kind == .e3fp);
    var sdf = zchem.sdf.Reader.init(gpa, &reader.interface, .{ .remove_hs = remove_hs });
    defer sdf.deinit();
    var failures: usize = 0;
    var group: Group = .{};
    defer group.deinit(gpa);
    while (true) {
        var record = sdf.next() catch |err| switch (err) {
            error.ReadFailed, error.StreamTooLong, error.OutOfMemory => return a.fail("{s}: {t}", .{ path, err }),
            else => {
                try a.stderr.print("zchem fp: {s}: record {d}: {t}\n", .{ path, sdf.record_no, err });
                try stdout.writeByte('\n');
                failures += 1;
                continue;
            },
        } orelse break;
        defer record.deinit();
        if (s.first != null or s.union_conformers) {
            // A molecule is the consecutive records of one name.
            const same = record.name.len > 0 and group.started and std.mem.eql(u8, group.name, record.name);
            if (!same) {
                try group.flush(gpa, &s, stdout);
                try group.start(gpa, record.name);
            }
            group.seen += 1;
            if (s.first) |limit| if (group.seen > limit) continue;
        }
        if (s.union_conformers) {
            const described = codesOf(gpa, &s, if (sig) |*x| x else null, &record) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
            };
            var fp = described orelse {
                try a.stderr.print("zchem fp: record {d}: cannot describe '{s}'\n", .{ sdf.record_no, record.name });
                failures += 1;
                continue;
            };
            defer fp.deinit();
            try group.items.appendSlice(gpa, fp.items);
            continue;
        }
        if (!try describe(gpa, &s, if (sig) |*x| x else null, &record, stdout)) {
            try a.stderr.print("zchem fp: record {d}: cannot describe '{s}'\n", .{ sdf.record_no, record.name });
            try stdout.print("\t{s}\n", .{record.name});
            failures += 1;
        }
    }
    try group.flush(gpa, &s, stdout);
    return if (failures > 0) 2 else 0;
}

/// The molecule of `--conformers union` being read: its name, how many
/// records of it were seen and the codes of the conformers described so far.
const Group = struct {
    started: bool = false,
    name: []u8 = &.{},
    seen: usize = 0,
    items: std.ArrayList(fingerprint.CountFingerprint64.Item) = .empty,

    fn deinit(self: *Group, gpa: Allocator) void {
        gpa.free(self.name);
        self.items.deinit(gpa);
    }

    fn start(self: *Group, gpa: Allocator, name: []const u8) !void {
        gpa.free(self.name);
        self.name = &.{};
        self.name = try gpa.dupe(u8, name);
        self.started = true;
        self.seen = 0;
        self.items.clearRetainingCapacity();
    }

    /// Writes the line of the finished molecule: every code once, with the
    /// counts of the conformers added up.
    fn flush(self: *Group, gpa: Allocator, s: *const Settings, out: *Io.Writer) !void {
        if (!self.started or !s.union_conformers) return;
        const Item = fingerprint.CountFingerprint64.Item;
        std.mem.sort(Item, self.items.items, {}, struct {
            fn lt(_: void, x: Item, y: Item) bool {
                return x.code < y.code;
            }
        }.lt);
        var merged: std.ArrayList(Item) = .empty;
        defer merged.deinit(gpa);
        for (self.items.items) |item| {
            if (merged.items.len > 0 and merged.items[merged.items.len - 1].code == item.code) {
                merged.items[merged.items.len - 1].count += item.count;
            } else try merged.append(gpa, item);
        }
        try writeCodes(out, merged.items, s.counts);
        try out.print("\t{s}\n", .{self.name});
        self.started = false;
    }
};

/// The codes of a record for the types written as codes; null when it
/// cannot be described.
fn codesOf(gpa: Allocator, s: *const Settings, sig: ?*const fingerprint.pharm2d.SigFactory, record: *zchem.sdf.Record) error{OutOfMemory}!?fingerprint.CountFingerprint64 {
    const m = &record.mol;
    switch (s.kind) {
        .e3fp => return fingerprint.e3fp.counts(gpa, m, s.e3fp) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        },
        .gobbi3d, .pharm3d => return sig.?.counts3d(gpa, m) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoCoordinates => return null,
        },
        .atompair3d => {
            const xyz = m.coords orelse return null;
            return try fingerprint.atom_pair.counts(gpa, m, .{ .coords = xyz });
        },
        .electroshape => unreachable,
    }
}

/// Writes the line of a record; false when it cannot be described (nothing
/// written then).
fn describe(gpa: Allocator, s: *const Settings, sig: ?*const fingerprint.pharm2d.SigFactory, record: *zchem.sdf.Record, out: *Io.Writer) !bool {
    const m = &record.mol;
    switch (s.kind) {
        .e3fp => {
            var fp = fingerprint.e3fp.counts(gpa, m, s.e3fp) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return false,
            };
            defer fp.deinit();
            try writeCodes(out, fp.items, s.counts);
        },
        .gobbi3d, .pharm3d => {
            var fp = sig.?.counts3d(gpa, m) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NoCoordinates => return false,
            };
            defer fp.deinit();
            try writeCodes(out, fp.items, s.counts);
        },
        .atompair3d => {
            const xyz = m.coords orelse return false;
            var fp = try fingerprint.atom_pair.counts(gpa, m, .{ .coords = xyz });
            defer fp.deinit();
            try writeCodes(out, fp.items, s.counts);
        },
        .electroshape => {
            if (m.coords == null) return false;
            const charges = if (s.mmff)
                zchem.forcefield.mmff.partialCharges(gpa, m) catch return false
            else
                try zchem.gasteiger.charges(gpa, m);
            defer gpa.free(charges);
            const values = fingerprint.electroshape.electroshape(gpa, m, charges, .{ .hydrogen_charges = s.hydrogen_charges }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return false,
            };
            for (values, 0..) |x, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d:.8}", .{x});
            }
        },
    }
    try out.print("\t{s}\n", .{record.name});
    return true;
}

fn writeCodes(out: *Io.Writer, items: anytype, with_counts: bool) !void {
    for (items, 0..) |item, i| {
        if (i > 0) try out.writeByte(',');
        if (with_counts) try out.print("{d}:{d}", .{ item.code, item.count }) else try out.print("{d}", .{item.code});
    }
}
