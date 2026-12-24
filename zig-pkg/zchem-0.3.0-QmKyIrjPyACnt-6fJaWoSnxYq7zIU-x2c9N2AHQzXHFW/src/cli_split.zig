//! `zchem split`: training, validation and test sets (or folds) of a SMILES
//! file.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const util = @import("cli_dataset_util.zig");
const cli_common = @import("cli_common.zig");

const dataset_split = zchem.dataset_split;
const parallel = zchem.parallel;
const diversity = zchem.diversity;
const Args = util.Args;

pub const usage_text =
    \\Usage: zchem split --method M [options] (-o PREFIX | --assign FILE) [FILE.smi]
    \\
    \\Divides a SMILES file (one molecule per line, the text after it kept as it
    \\is; "-" or no file: standard input) into a training, a validation and a
    \\test set, or into folds. Lines that cannot be read are reported on
    \\standard error and left out (exit status 2).
    \\
    \\  --method M      random, scaffold, scaffold-balanced, cluster,
    \\                  stratified or time (see docs/dataset-tools.md)
    \\  --frac A,B,C    Training, validation and test fractions (or A,B for
    \\                  training and test); default 0.8,0.1,0.1
    \\  --folds K       K folds instead of fractions (random, scaffold,
    \\                  scaffold-balanced, cluster, stratified)
    \\  --seed S        Seed (default 0)
    \\  --column N      The column (1 is the SMILES, 2 the first field after
    \\                  it, ...) that stratified and time read; on a line
    \\                  with a TAB, fields are separated by TABs (an empty
    \\                  field counts), otherwise by runs of blanks
    \\                  time: a number on every line, or a date on every
    \\                  line (YYYY, YYYY-MM or YYYY-MM-DD, a day of the
    \\                  calendar; a time hh:mm[:ss] may follow a full date)
    \\  --classes       stratified: the column holds labels, not numbers
    \\                  (otherwise labels are recognised by there being at
    \\                  most 20 distinct numbers)
    \\  --bins B        stratified: quantile bins of a numeric column (10)
    \\  --generic       scaffold: use generic (all-carbon, single-bond)
    \\                  scaffolds
    \\  --cutoff D      cluster: Butina distance cutoff on Morgan
    \\                  fingerprints, 1 - Tanimoto (default 0.4)
    \\  --radius R, --size N   cluster: the Morgan fingerprint (2, 2048)
    \\  -o, --output PREFIX    Write PREFIX.train.smi, PREFIX.valid.smi and
    \\                  PREFIX.test.smi (PREFIX.fold0.smi, ... with --folds):
    \\                  the input lines, in input order
    \\  --assign FILE   Write every input line followed by a tab and the set
    \\                  (train, valid, test) or fold number; "-" is standard
    \\                  output. Lines left out get "-"
    \\  --groups FILE   scaffold, scaffold-balanced, cluster: write the group of
    \\                  every line (its scaffold SMILES, or for a cluster
    \\                  its smallest member SMILES; empty for a molecule
    \\                  without a ring; "-" for unreadable lines) after the
    \\                  line number, tab-separated; groups of equal size are
    \\                  ordered by this text
    \\                  None of these files may be the input or the same
    \\                  file as another of them
    \\  --threads N     Threads for reading the molecules (0: one per CPU,
    \\                  the default)
    \\  --smiles-dialect D   opensmiles (default) or rdkit
    \\
;

const Item = struct {
    ok: bool = false,
    key: []const u8 = "",
    scaffold: []const u8 = "",
    words: []const u64 = &.{},
};

const Work = struct {
    lines: []const []const u8,
    items: []Item,
    need_scaffold: bool,
    generic: bool,
    need_fp: bool,
    radius: u8,
    size: usize,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const Work, worker: *parallel.Worker, i: usize) void {
        w.item(worker, i) catch {
            w.items[i].ok = false;
        };
    }

    fn item(w: *const Work, worker: *parallel.Worker, i: usize) !void {
        const line = util.SmilesLine.parse(w.lines[i]);
        const scratch = worker.scratch();
        var m = try zchem.parseSmiles(scratch, line.smiles, .{ .smiles_dialect = w.dialect });
        const keep = worker.allocator();
        var it: Item = .{ .ok = true };
        it.key = try zchem.writeSmiles(keep, &m, .{});
        if (w.need_scaffold) it.scaffold = try dataset_split.scaffoldKey(keep, &m, w.generic);
        if (w.need_fp) {
            const words = try keep.alloc(u64, zchem.fingerprint.wordCount(w.size));
            try zchem.fingerprint.morganBits(scratch, &m, .{ .radius = w.radius }, w.size, words);
            it.words = words;
        }
        w.items[i] = it;
    }
};

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (util.helpRequested(args)) {
        try stdout.writeAll(usage_text);
        return 0;
    }
    var a: Args = .{ .args = args, .stderr = stderr, .command = "split" };
    return command(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn parseFractions(a: *Args, text: []const u8, out: *[3]f64) !usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        if (n == 3) return a.fail("--frac takes two or three fractions", .{});
        out[n] = std.fmt.parseFloat(f64, std.mem.trim(u8, part, " ")) catch return a.fail("invalid fraction '{s}'", .{part});
        n += 1;
    }
    if (n < 2) return a.fail("--frac takes two or three fractions", .{});
    return n;
}

fn parseMethod(text: []const u8) ?dataset_split.Method {
    if (std.mem.eql(u8, text, "scaffold-balanced")) return .scaffold_balanced;
    return std.meta.stringToEnum(dataset_split.Method, text);
}

fn command(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var method: ?dataset_split.Method = null;
    var fractions: [3]f64 = .{ 0.8, 0.1, 0.1 };
    var n_fractions: usize = 3;
    var folds: usize = 0;
    var seed: u64 = 0;
    var column: usize = 0;
    var force_classes = false;
    var bins: usize = 10;
    var generic = false;
    var cutoff: f64 = 0.4;
    var radius: u8 = 2;
    var size: usize = 2048;
    var prefix: ?[]const u8 = null;
    var assign_path: ?[]const u8 = null;
    var groups_path: ?[]const u8 = null;
    var threads: usize = 0;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var path: ?[]const u8 = null;
    while (a.take()) |arg| {
        if (std.mem.eql(u8, arg, "--method")) {
            const t = try a.value(arg);
            method = parseMethod(t) orelse return a.fail("unknown method '{s}'", .{t});
        } else if (std.mem.eql(u8, arg, "--frac")) {
            n_fractions = try parseFractions(a, try a.value(arg), &fractions);
        } else if (std.mem.eql(u8, arg, "--folds")) {
            folds = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "--column")) {
            column = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--classes")) {
            force_classes = true;
        } else if (std.mem.eql(u8, arg, "--bins")) {
            bins = try a.int(usize, arg);
            if (bins == 0) return a.fail("--bins must be positive", .{});
        } else if (std.mem.eql(u8, arg, "--generic")) {
            generic = true;
        } else if (std.mem.eql(u8, arg, "--cutoff")) {
            cutoff = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--radius")) {
            radius = try a.int(u8, arg);
        } else if (std.mem.eql(u8, arg, "--size")) {
            size = try a.int(usize, arg);
            if (size == 0 or size > 1 << 20) return a.fail("--size must be between 1 and {d}", .{1 << 20});
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            prefix = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--assign")) {
            assign_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--groups")) {
            groups_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (util.isOption(arg)) {
            return a.fail("unknown option '{s}'", .{arg});
        } else if (path == null) {
            path = arg;
        } else return a.fail("more than one input file", .{});
    }
    const m = method orelse return a.fail("--method is required", .{});
    if (prefix == null and assign_path == null) return a.fail("give -o PREFIX or --assign FILE", .{});
    if ((m == .stratified or m == .time) and column == 0) return a.fail("{s} needs --column N", .{@tagName(m)});
    if (folds == 1 or folds > 255) return a.fail("--folds must be between 2 and 255", .{});
    if (folds > 0 and m == .time) return a.fail("time cannot be split into folds", .{});

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Every file that will be written, in the order they are written. None
    // may be the input and no two the same file: checked before anything is
    // read or written.
    const n_sets: usize = if (folds > 0) folds else if (n_fractions == 2) 2 else 3;
    var destinations: std.ArrayList(Destination) = .empty;
    if (groups_path) |p| try destinations.append(arena, .{ .path = p, .what = "the --groups file" });
    const set_paths = try arena.alloc([]const u8, if (prefix != null) n_sets else 0);
    if (prefix) |p| for (set_paths, 0..) |*set_path, k| {
        set_path.* = if (folds > 0)
            try std.fmt.allocPrint(arena, "{s}.fold{d}.smi", .{ p, k })
        else
            try std.fmt.allocPrint(arena, "{s}.{s}.smi", .{ p, setLabel(k, n_fractions) });
        try destinations.append(arena, .{ .path = set_path.*, .what = "the -o file" });
    };
    if (assign_path) |p| try destinations.append(arena, .{ .path = p, .what = "the --assign file" });
    try checkDestinations(init, a, path, destinations.items);
    var written: Written = .{ .init = init, .a = a };

    // Everything is read first: the groups need the whole file.
    var file = try util.Lines.read(init, a, path);
    defer file.deinit();
    const lines = &file.lines;
    const line_numbers = &file.numbers;
    const n = lines.items.len;

    var pool = try parallel.Pool.init(gpa, init.io, threads);
    defer pool.deinit();
    const items = try gpa.alloc(Item, n);
    defer gpa.free(items);
    @memset(items, .{});
    const work: Work = .{
        .lines = lines.items,
        .items = items,
        .need_scaffold = m == .scaffold or m == .scaffold_balanced,
        .generic = generic,
        .need_fp = m == .cluster,
        .radius = radius,
        .size = size,
        .dialect = dialect,
    };
    pool.forEach(n, .{ .grain = 16 }, &work, Work.body);

    // The readable lines, as positions into `lines`.
    var valid: std.ArrayList(u32) = .empty;
    defer valid.deinit(gpa);
    var failures: usize = 0;
    for (items, 0..) |it, i| {
        if (it.ok) {
            try valid.append(gpa, @intCast(i));
        } else {
            failures += 1;
            if (failures <= 10) try a.stderr.print("zchem split: line {d} cannot be read\n", .{line_numbers.items[i]});
        }
    }
    if (failures > 10) try a.stderr.print("zchem split: ... and {d} more lines\n", .{failures - 10});
    const count = valid.items.len;
    if (count == 0) return a.fail("no molecule could be read", .{});

    const keys = try arena.alloc([]const u8, count);
    for (valid.items, keys) |i, *k| k.* = items[i].key;

    var split_items: dataset_split.Items = .{ .keys = keys };
    const group_ids = try arena.alloc(u32, count);
    const class_ids = try arena.alloc(u32, count);
    const values = try arena.alloc(f64, count);
    switch (m) {
        .random => {},
        .scaffold, .scaffold_balanced => {
            const labels = try arena.alloc([]const u8, count);
            for (valid.items, labels) |i, *l| l.* = items[i].scaffold;
            split_items.group_keys = try dataset_split.groupLabels(arena, labels, group_ids);
            split_items.groups = group_ids;
        },
        .cluster => try clusterGroups(arena, items, valid.items, keys, cutoff, size, group_ids, &split_items),
        .stratified, .time => {
            const column_text = try arena.alloc([]const u8, count);
            for (valid.items, column_text) |i, *t| t.* = util.SmilesLine.parse(lines.items[i]).field(column);
            const numeric = parseNumbers(column_text, values);
            if (numeric == .missing) return a.fail("column {d} is empty or missing in some lines (first: line {d})", .{ column, line_numbers.items[valid.items[numeric.missing]] });
            if (m == .time) {
                // Not all numbers: then every one must be a date.
                if (numeric != .all) if (parseDates(column_text, values)) |first| {
                    const bad = firstUnreadable(column_text) orelse {
                        // Every line can be read, but not all the same way.
                        const number = for (column_text, 0..) |t, i| {
                            if (parseDate(t) == null) break i;
                        } else first;
                        const date = for (column_text, 0..) |t, i| {
                            if (!isNumber(t)) break i;
                        } else first;
                        return a.fail("column {d} holds numbers (line {d}: '{s}') and dates (line {d}: '{s}'); a time split needs one kind on every line", .{
                            column,
                            line_numbers.items[valid.items[number]],
                            column_text[number],
                            line_numbers.items[valid.items[date]],
                            column_text[date],
                        });
                    };
                    return a.fail("line {d}: column {d} holds '{s}', which is neither a number nor a date (YYYY, YYYY-MM or YYYY-MM-DD)", .{ line_numbers.items[valid.items[bad]], column, column_text[bad] });
                };
                split_items.values = values;
            } else {
                const distinct = if (numeric == .all) countDistinct(arena, values) else 0;
                if (numeric == .all and !force_classes and distinct > 20) {
                    try dataset_split.quantileBins(arena, values, bins, class_ids);
                } else {
                    _ = try dataset_split.groupLabels(arena, column_text, class_ids);
                }
                split_items.classes = class_ids;
            }
        },
    }

    const result = dataset_split.assign(arena, split_items, .{
        .method = m,
        .fractions = fractions[0..n_fractions],
        .seed = seed,
        .folds = folds,
    }) catch |err| switch (err) {
        error.InvalidFractions => return a.fail("the fractions must be non-negative and add up to 1", .{}),
        else => return a.fail("{t}", .{err}),
    };

    // Which set every line is in; -1 for lines left out.
    const set_of = try arena.alloc(i16, n);
    @memset(set_of, -1);
    for (valid.items, result) |i, s| set_of[i] = s;

    const set_counts = try arena.alloc(usize, n_sets);
    @memset(set_counts, 0);
    for (result) |s| {
        const k: usize = if (folds == 0 and n_fractions == 2 and s == 2) 1 else s;
        set_counts[k] += 1;
    }

    if (groups_path) |p| {
        const gk = split_items.group_keys orelse return a.fail("--groups needs a scaffold or cluster method", .{});
        const output = try written.create(arena, p, stdout);
        const out = output.out();
        const label = try arena.alloc(?[]const u8, n);
        @memset(label, null);
        for (valid.items, split_items.groups.?) |i, g| label[i] = gk[g];
        for (label, line_numbers.items) |l, number| try out.print("{d}\t{s}\n", .{ number, l orelse "-" });
        try output.close();
    }
    for (set_paths, 0..) |set_path, k| {
        const output = try written.create(arena, set_path, stdout);
        const out = output.out();
        for (lines.items, set_of) |line, s| {
            if (s < 0) continue;
            const idx: usize = if (folds == 0 and n_fractions == 2 and s == 2) 1 else @intCast(s);
            if (idx != k) continue;
            try out.writeAll(line);
            try out.writeByte('\n');
        }
        try output.close();
    }
    if (assign_path) |p| {
        const output = try written.create(arena, p, stdout);
        const out = output.out();
        for (lines.items, set_of) |line, s| {
            try out.writeAll(line);
            if (s < 0) {
                try out.writeAll("\t-\n");
            } else if (folds > 0) {
                try out.print("\t{d}\n", .{s});
            } else try out.print("\t{s}\n", .{dataset_split.set_names[@intCast(s)]});
        }
        try output.close();
    }

    try a.stderr.print("zchem split: {s}, {d} molecules", .{ @tagName(m), count });
    for (set_counts, 0..) |c, k| {
        if (folds > 0) try a.stderr.print(", fold{d} {d}", .{ k, c }) else try a.stderr.print(", {s} {d}", .{ setLabel(k, n_fractions), c });
    }
    try a.stderr.writeByte('\n');
    return if (failures > 0) 2 else 0;
}

/// A file the command writes, and what to call it in a message.
const Destination = struct {
    path: []const u8,
    what: []const u8,
};

/// Refuses a destination that is the input file, or the same file as
/// another destination: the file written later would replace the earlier
/// one (the assignment table in place of the test set, say), and the
/// command would report success.
fn checkDestinations(init: std.process.Init, a: *Args, input: ?[]const u8, destinations: []const Destination) !void {
    for (destinations, 0..) |d, i| {
        if (input) |p| if (cli_common.sameFile(init.io, p, d.path)) {
            try cli_common.reportSameFile(a.stderr, a.command, d.path);
            return error.Usage;
        };
        for (destinations[0..i]) |earlier| {
            if (try cli_common.sameOutput(init.gpa, init.io, earlier.path, d.path)) {
                return a.fail("{s} '{s}' and {s} '{s}' are the same file; nothing was written", .{ earlier.what, earlier.path, d.what, d.path });
            }
        }
    }
}

/// The files written so far. `checkDestinations` compares paths; this
/// looks at the files themselves just before each is created, which also
/// finds two names of one file that only the file system knows to be the
/// same (names that differ in case where case does not count).
const Written = struct {
    init: std.process.Init,
    a: *Args,
    paths: std.ArrayList([]const u8) = .empty,

    fn create(self: *Written, arena: Allocator, path: []const u8, stdout: *Io.Writer) !*util.Output {
        for (self.paths.items) |earlier| {
            if (cli_common.sameFile(self.init.io, earlier, path)) {
                return self.a.fail("'{s}' and '{s}' are the same file; '{s}' was not written again", .{ earlier, path, earlier });
            }
        }
        const output = try util.Output.create(self.init, self.a, path, stdout);
        errdefer output.close() catch {};
        try self.paths.append(arena, path);
        return output;
    }
};

fn setLabel(k: usize, n_fractions: usize) []const u8 {
    if (n_fractions == 2 and k == 1) return "test";
    return dataset_split.set_names[k];
}

const Numbers = union(enum) { all, some, missing: usize };

/// Parses the texts as numbers into `out`: `all` if every one is a number,
/// `missing` (with the position) at the first empty text.
fn parseNumbers(text: []const []const u8, out: []f64) Numbers {
    var all = true;
    for (text, out, 0..) |t, *o, i| {
        if (t.len == 0) return .{ .missing = i };
        o.* = std.fmt.parseFloat(f64, t) catch blk: {
            all = false;
            break :blk 0;
        };
        if (std.math.isNan(o.*)) all = false;
    }
    return if (all) .all else .some;
}

fn isNumber(text: []const u8) bool {
    const x = std.fmt.parseFloat(f64, text) catch return false;
    return !std.math.isNan(x);
}

/// The position of the first text that is neither a number nor a date.
fn firstUnreadable(text: []const []const u8) ?usize {
    for (text, 0..) |t, i| {
        if (!isNumber(t) and parseDate(t) == null) return i;
    }
    return null;
}

/// Parses the texts as dates into `out`; null if every one is a date, or
/// the position of the first that is not.
fn parseDates(text: []const []const u8, out: []f64) ?usize {
    for (text, out, 0..) |t, *o, i| o.* = parseDate(t) orelse return i;
    return null;
}

/// A date as a number that orders like it: `YYYY`, `YYYY-MM` or
/// `YYYY-MM-DD` (four digits for the year, one or two for the others; `/`
/// or `.` instead of `-`, the same one twice), which must be a day of the
/// calendar. A date with a day may be followed by `T` or a blank and a time
/// `hh:mm`, `hh:mm:ss` or `hh:mm:ss.fff`, with or without a final `Z`; it
/// orders the molecules of one day. Null for anything else: nothing may
/// follow, and a time zone offset is not read, since ordering by it would
/// need every row to have one.
fn parseDate(text: []const u8) ?f64 {
    var pos: usize = 0;
    const year = digits(text, &pos, 4, 4) orelse return null;
    var month: u32 = 0;
    var day: u32 = 0;
    var seconds: f64 = 0;
    if (pos < text.len) {
        const separator = text[pos];
        if (separator != '-' and separator != '/' and separator != '.') return null;
        pos += 1;
        month = digits(text, &pos, 1, 2) orelse return null;
        if (month < 1 or month > 12) return null;
        if (pos < text.len) {
            if (text[pos] != separator) return null;
            pos += 1;
            day = digits(text, &pos, 1, 2) orelse return null;
            if (day < 1 or day > daysInMonth(year, month)) return null;
            if (pos < text.len) {
                if (text[pos] != 'T' and text[pos] != ' ') return null;
                pos += 1;
                seconds = parseTime(text[pos..]) orelse return null;
            }
        }
    }
    const date: f64 = @floatFromInt(year * 10000 + month * 100 + day);
    return date + seconds / 86400.0;
}

/// `hh:mm`, `hh:mm:ss` or `hh:mm:ss.fff` with an optional final `Z`, as
/// seconds since midnight (at most 86399.999: no leap second, no `24:00`;
/// times are told apart to about a millisecond).
fn parseTime(text_in: []const u8) ?f64 {
    var text = text_in;
    if (text.len > 0 and text[text.len - 1] == 'Z') text = text[0 .. text.len - 1];
    var pos: usize = 0;
    const hour = digits(text, &pos, 2, 2) orelse return null;
    if (pos >= text.len or text[pos] != ':') return null;
    pos += 1;
    const minute = digits(text, &pos, 2, 2) orelse return null;
    if (hour > 23 or minute > 59) return null;
    var seconds: f64 = @floatFromInt(hour * 3600 + minute * 60);
    if (pos == text.len) return seconds;
    if (text[pos] != ':') return null;
    pos += 1;
    const second = digits(text, &pos, 2, 2) orelse return null;
    if (second > 59) return null;
    seconds += @floatFromInt(second);
    if (pos == text.len) return seconds;
    if (text[pos] != '.') return null;
    pos += 1;
    const start = pos;
    var scale: f64 = 1;
    while (pos < text.len and std.ascii.isDigit(text[pos])) : (pos += 1) {
        scale /= 10;
        seconds += scale * @as(f64, @floatFromInt(text[pos] - '0'));
    }
    if (pos == start or pos != text.len) return null;
    // The date is a number near 2e7, which leaves a third of a millisecond
    // of a day: the last millisecond stays apart from the next day.
    return @min(seconds, 86399.999);
}

/// The number written with `min` to `max` digits at `pos`, which moves
/// past it; null when there are fewer or more digits.
fn digits(text: []const u8, pos: *usize, min: usize, max: usize) ?u32 {
    const start = pos.*;
    var value: u32 = 0;
    while (pos.* < text.len and std.ascii.isDigit(text[pos.*])) : (pos.* += 1) {
        if (pos.* - start == max) return null;
        value = value * 10 + (text[pos.*] - '0');
    }
    if (pos.* - start < min) return null;
    return value;
}

/// Days of a month of the Gregorian calendar.
fn daysInMonth(year: u32, month: u32) u32 {
    return switch (month) {
        4, 6, 9, 11 => 30,
        2 => if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) 29 else 28,
        else => 31,
    };
}

fn countDistinct(arena: Allocator, values: []const f64) usize {
    const sorted = arena.dupe(f64, values) catch return std.math.maxInt(usize);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    var n: usize = 0;
    for (sorted, 0..) |v, i| {
        if (i == 0 or v != sorted[i - 1]) n += 1;
    }
    return n;
}

/// Butina clusters of the readable molecules, taken in the order of their
/// canonical SMILES so that the result does not depend on the order of the
/// lines.
fn clusterGroups(
    arena: Allocator,
    items: []const Item,
    valid: []const u32,
    keys: []const []const u8,
    cutoff: f64,
    size: usize,
    group_ids: []u32,
    split_items: *dataset_split.Items,
) !void {
    const count = valid.len;
    const order = try arena.alloc(u32, count);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        keys: []const []const u8,
        fn less(c: @This(), x: u32, y: u32) bool {
            return switch (std.mem.order(u8, c.keys[x], c.keys[y])) {
                .lt => true,
                .gt => false,
                .eq => x < y,
            };
        }
    };
    std.mem.sort(u32, order, Ctx{ .keys = keys }, Ctx.less);
    const n_words = zchem.fingerprint.wordCount(size);
    const words = try arena.alloc(u64, count * n_words);
    for (order, 0..) |orig, pos| @memcpy(words[pos * n_words ..][0..n_words], items[valid[orig]].words);
    const set: diversity.BitVectors = .{ .n_words = n_words, .words = words };
    var clusters = try diversity.butina(arena, count, diversity.Distance.tanimoto(&set), cutoff, .{});
    defer clusters.deinit();
    const group_keys = try arena.alloc([]const u8, clusters.len());
    for (0..clusters.len()) |c| {
        var first: u32 = std.math.maxInt(u32);
        for (clusters.get(c)) |pos| {
            group_ids[order[pos]] = @intCast(c);
            first = @min(first, pos);
        }
        // Positions follow the canonical order: the smallest is the smallest
        // SMILES.
        group_keys[c] = keys[order[first]];
    }
    split_items.groups = group_ids;
    split_items.group_keys = group_keys;
}

const testing = std.testing;

test "dates of a time split" {
    // Shapes that are read, as numbers that order like the dates.
    try testing.expectEqual(@as(?f64, 20240000), parseDate("2024"));
    try testing.expectEqual(@as(?f64, 20240500), parseDate("2024-05"));
    try testing.expectEqual(@as(?f64, 20240517), parseDate("2024-05-17"));
    try testing.expectEqual(@as(?f64, 20240517), parseDate("2024/05/17"));
    try testing.expectEqual(@as(?f64, 20240517), parseDate("2024.05.17"));
    try testing.expectEqual(@as(?f64, 20240507), parseDate("2024-5-7"));
    try testing.expectEqual(@as(?f64, 20240229), parseDate("2024-02-29"));
    try testing.expectEqual(@as(?f64, 20000229), parseDate("2000-02-29"));
    try testing.expectEqual(@as(?f64, 20241231), parseDate("2024-12-31"));
    try testing.expectEqual(@as(?f64, 20240517.5), parseDate("2024-05-17T12:00"));
    try testing.expectEqual(@as(?f64, 20240517.5), parseDate("2024-05-17 12:00:00"));
    try testing.expectEqual(@as(?f64, 20240517.5), parseDate("2024-05-17T12:00:00.000Z"));
    const order = [_][]const u8{
        "1999",       "1999-12",             "1999-12-31",            "2000",
        "2000-01-01", "2000-01-01T00:00:01", "2000-01-01T00:00:01.5", "2000-01-01 23:59:59.999999999",
        "2000-01-02", "2000-02",             "2000-02-29",            "2000-03-01",
    };
    for (order[0 .. order.len - 1], order[1..]) |a, b| {
        testing.expect(parseDate(a).? < parseDate(b).?) catch |err| {
            std.debug.print("{s} is not before {s}\n", .{ a, b });
            return err;
        };
    }
    // No day of the calendar, or not the whole field.
    for ([_][]const u8{
        "2024-99-01",             "2024-00-10",              "2024-13-01",           "2024-01-00",
        "2024-01-32",             "2024-04-31",              "2023-02-29",           "1900-02-29",
        "2100-02-29",             "2024-02-30",              "",                     "24-01-01",
        "02024-01-01",            "2024-001-01",             "2024-01-001",          "2024-",
        "2024-01-",               "2024--01",                "2024-01/02",           "2024-01-02-03",
        "2024-01-02x",            "2024-01-02 ",             "2024-01-02T",          "2024-01T10:00",
        "2024T10:00",             "2024-01-02T24:00",        "2024-01-02T10:60",     "2024-01-02T10:00:60",
        "2024-01-02T10",          "2024-01-02T1:00",         "2024-01-02T10:00:00.", "2024-01-02T10:00:00.5x",
        "2024-01-02T10:00+01:00", "2024-01-02T10:00:00 UTC", "-2024-01-02",          "+2024",
        "2024 01 02",             "x",                       "Jan 2024",             "2024-01-02T10:00ZZ",
    }) |text| {
        testing.expectEqual(@as(?f64, null), parseDate(text)) catch |err| {
            std.debug.print("'{s}' was read as a date\n", .{text});
            return err;
        };
    }
    var out: [3]f64 = undefined;
    try testing.expectEqual(@as(?usize, null), parseDates(&.{ "2024", "2024-05", "2023-01-09" }, &out));
    try testing.expectEqual(@as(?usize, 1), parseDates(&.{ "2025-01-01", "2024-99-01", "x" }, &out));
    try testing.expectEqual(@as(?usize, 2), firstUnreadable(&.{ "1", "2024-01-01", "nan" }));
    try testing.expectEqual(@as(?usize, null), firstUnreadable(&.{ "1.5", "2024-01-01" }));
}
