//! `zchem dataset`: duplicates, filters, sorting, sampling and statistics of a
//! SMILES file.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const util = @import("cli_dataset_util.zig");

const dataset = zchem.dataset;
const parallel = zchem.parallel;
const descriptor_list = zchem.rdkit_descriptors;
const Args = util.Args;

pub const usage_text =
    \\Usage:
    \\  zchem dataset dedupe [--key K] [--policy P] [options] [FILE.smi]
    \\  zchem dataset filter [options] [FILE.smi]
    \\  zchem dataset sort (--by DESCRIPTOR | --column N) [--reverse] [FILE.smi]
    \\  zchem dataset sample (--n N | --frac F) [--method M] [--seed S] [FILE.smi]
    \\  zchem dataset stats [--descriptors A,B,...] [FILE.smi]
    \\
    \\Input is a SMILES file: one molecule per line, the text after it is kept
    \\(a name, columns); "-" or no file is standard input. Column 1 is the
    \\SMILES; on a line with a TAB, columns are separated by TABs (an empty
    \\field counts), otherwise by runs of blanks. Output goes to
    \\standard output, or to the file of -o. Lines that cannot be read are
    \\reported on standard error and left out (exit status 2); sort --column
    \\and sample --method random do not read the molecules and keep every
    \\line. Every command also takes --threads N (0: one per CPU, the
    \\default), --smiles-dialect D and -o FILE.
    \\
    \\dedupe: molecules with the same key are duplicates.
    \\  --key K         smiles (canonical, with stereo; default), nostereo
    \\                  (canonical without stereo and isotopes, RDKit's
    \\                  isomericSmiles=False: labelled compounds merge with
    \\                  their unlabelled forms), inchikey (needs a build
    \\                  with -Dinchi), tautomer
    \\                  (RDKit's HetAtomTautomerv2 hash), parent (charge
    \\                  parent: largest fragment, neutralized), fragment
    \\                  (largest fragment)
    \\  --policy P      first: keep the first of each group (default); flag:
    \\                  keep every line and add two columns, the line number
    \\                  of the group's first member and 0 or 1 (1 for a
    \\                  later member); aggregate: one line per group, the
    \\                  first one's, with the value of --column replaced by
    \\                  the aggregate of the group's values
    \\  --column N      aggregate: the numeric column (2 is the first field
    \\                  after the SMILES)
    \\  --agg A         mean (default), median, min or max
    \\  --tol X         aggregate: drop groups whose values differ by more
    \\                  than X (largest minus smallest; default: keep all)
    \\  --rel           with --tol: X is a fraction of the mean absolute value
    \\
    \\filter: keeps the lines that satisfy every condition.
    \\  --desc NAME=RANGE   An RDKit descriptor (zchem desc --rdkit names) or
    \\                  "heavy" (heavy atoms) in RANGE: A:B, A: (at least),
    \\                  :B (at most) or A (exactly). Repeatable
    \\  --elements LIST     Only atoms of these elements (symbols, comma
    \\                  separated)
    \\  --exclude-elements LIST   No atom of these elements
    \\  --smarts S          Must match the SMARTS S. Repeatable
    \\  --not-smarts S      Must not match S. Repeatable
    \\  --catalog NAMES     Must match none of the filter catalogs (as zchem
    \\                  filter: all, pains, brenk, nih, zinc, chembl, ...)
    \\  --catalog-match     With --catalog: must match one
    \\  -v, --invert        Keep the lines that do not satisfy them
    \\
    \\sort: stable, ascending; molecules without a value come last.
    \\  --by NAME           RDKit descriptor name, or "heavy"
    \\  --column N          Sort by a numeric column
    \\  --reverse           Descending
    \\
    \\sample: the chosen lines, in input order.
    \\  --n N, --frac F     Number or fraction of the molecules
    \\  --method M          random (default; depends on the order of the
    \\                  lines) or diverse (MaxMin on Morgan fingerprints,
    \\                  1 - Tanimoto, the first pick chosen by --seed)
    \\  --seed S            Seed (default 0)
    \\  --radius R, --size N   diverse: the Morgan fingerprint (2, 2048)
    \\
    \\stats: one line per fact, tab-separated, the first column the kind:
    \\counts (molecules, parsed, failed, unique_smiles, duplicate_lines,
    \\duplicate_groups, net_charged), element (symbol, molecules with it,
    \\atoms), descriptor (name, count, mean, min, 5%, 25%, median, 75%, 95%,
    \\max), scaffold (unique Murcko scaffolds, acyclic molecules, scaffolds of
    \\one molecule, the largest group and its scaffold).
    \\  --descriptors LIST  The descriptors to summarize (default: MolWt,
    \\                  HeavyAtomCount, MolLogP, TPSA, NumHDonors,
    \\                  NumHAcceptors, NumRotatableBonds, RingCount,
    \\                  NumAromaticRings, FractionCSP3, qed)
    \\
;

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (args.len == 0 or util.helpRequested(args[0..1])) {
        try (if (args.len == 0) stderr else stdout).writeAll(usage_text);
        return if (args.len == 0) 1 else 0;
    }
    const sub = args[0];
    var a: Args = .{ .args = args[1..], .stderr = stderr, .command = "dataset" };
    if (util.helpRequested(args[1..])) {
        try stdout.writeAll(usage_text);
        return 0;
    }
    const code = blk: {
        if (std.mem.eql(u8, sub, "dedupe")) break :blk dedupe(init, &a, stdout);
        if (std.mem.eql(u8, sub, "filter")) break :blk filter(init, &a, stdout);
        if (std.mem.eql(u8, sub, "sort")) break :blk sort(init, &a, stdout);
        if (std.mem.eql(u8, sub, "sample")) break :blk sample(init, &a, stdout);
        if (std.mem.eql(u8, sub, "stats")) break :blk stats(init, &a, stdout);
        break :blk a.fail("unknown command '{s}' (dedupe, filter, sort, sample or stats)", .{sub});
    };
    return code catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

/// Options every command takes.
const Common = struct {
    threads: usize = 0,
    dialect: zchem.smiles_parser.Dialect = .opensmiles,
    out_path: ?[]const u8 = null,
    path: ?[]const u8 = null,

    /// Whether `arg` was one of them.
    fn take(self: *Common, a: *Args, arg: []const u8) !bool {
        if (std.mem.eql(u8, arg, "--threads")) {
            self.threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            self.dialect = try a.dialect(arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            self.out_path = try a.value(arg);
        } else return false;
        return true;
    }

    fn positional(self: *Common, a: *Args, arg: []const u8) !void {
        if (util.isOption(arg)) return a.fail("unknown option '{s}'", .{arg});
        if (self.path != null) return a.fail("more than one input file", .{});
        self.path = arg;
    }
};

fn reportFailures(a: *Args, file: *const util.Lines, ok: []const bool) !usize {
    var failures: usize = 0;
    for (ok, 0..) |good, i| {
        if (good) continue;
        failures += 1;
        if (failures <= 10) try a.stderr.print("zchem dataset: line {d} cannot be read\n", .{file.numbers.items[i]});
    }
    if (failures > 10) try a.stderr.print("zchem dataset: ... and {d} more lines\n", .{failures - 10});
    return failures;
}

// ---------------------------------------------------------------------------
// dedupe

const Policy = enum { first, flag, aggregate };

const KeyWork = struct {
    lines: []const []const u8,
    keys: [][]const u8,
    ok: []bool,
    kind: dataset.KeyKind,
    models: *const dataset.KeyModels,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const KeyWork, worker: *parallel.Worker, i: usize) void {
        const line = util.SmilesLine.parse(w.lines[i]);
        var m = zchem.parseSmiles(worker.scratch(), line.smiles, .{ .smiles_dialect = w.dialect }) catch return;
        w.keys[i] = dataset.molKey(worker.allocator(), w.models, w.kind, &m) catch return;
        w.ok[i] = true;
    }
};

fn dedupe(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var common: Common = .{};
    var kind: dataset.KeyKind = .smiles;
    var policy: Policy = .first;
    var column: usize = 0;
    var agg: dataset.Aggregate = .mean;
    var tol: ?f64 = null;
    var relative = false;
    while (a.take()) |arg| {
        if (try common.take(a, arg)) continue;
        if (std.mem.eql(u8, arg, "--key")) {
            const t = try a.value(arg);
            kind = dataset.KeyKind.fromName(t) orelse return a.fail("unknown key '{s}'", .{t});
        } else if (std.mem.eql(u8, arg, "--policy")) {
            const t = try a.value(arg);
            policy = std.meta.stringToEnum(Policy, t) orelse return a.fail("unknown policy '{s}' (first, flag or aggregate)", .{t});
        } else if (std.mem.eql(u8, arg, "--column")) {
            column = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--agg")) {
            const t = try a.value(arg);
            agg = std.meta.stringToEnum(dataset.Aggregate, t) orelse return a.fail("unknown aggregate '{s}'", .{t});
        } else if (std.mem.eql(u8, arg, "--tol")) {
            tol = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--rel")) {
            relative = true;
        } else try common.positional(a, arg);
    }
    if (policy == .aggregate and column < 2) return a.fail("--policy aggregate needs --column N (2 or more)", .{});

    var models = dataset.KeyModels.init(gpa, kind) catch |err| switch (err) {
        error.InchiNotAvailable => return a.fail("this build has no InChI library (zig build -Dinchi=PATH)", .{}),
        else => return err,
    };
    defer models.deinit();
    var file = try util.Lines.read(init, a, common.path);
    defer file.deinit();
    const n = file.lines.items.len;

    var pool = try parallel.Pool.init(gpa, init.io, common.threads);
    defer pool.deinit();
    const keys = try gpa.alloc([]const u8, n);
    defer gpa.free(keys);
    const ok = try gpa.alloc(bool, n);
    defer gpa.free(ok);
    @memset(ok, false);
    const work: KeyWork = .{ .lines = file.lines.items, .keys = keys, .ok = ok, .kind = kind, .models = &models, .dialect = common.dialect };
    pool.forEach(n, .{ .grain = 16 }, &work, KeyWork.body);
    const failures = try reportFailures(a, &file, ok);

    // Groups, numbered in order of their first member.
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var by_key: std.StringHashMapUnmanaged(u32) = .empty;
    const group_of = try arena.alloc(u32, n);
    var group_first: std.ArrayList(u32) = .empty;
    for (0..n) |i| {
        if (!ok[i]) continue;
        const entry = try by_key.getOrPut(arena, keys[i]);
        if (!entry.found_existing) {
            entry.value_ptr.* = @intCast(group_first.items.len);
            try group_first.append(arena, @intCast(i));
        }
        group_of[i] = entry.value_ptr.*;
    }
    const n_groups = group_first.items.len;
    const readable = n - failures;

    const output = try util.Output.create(init, a, common.out_path, stdout);
    var closed = false;
    defer if (!closed) output.close() catch {};
    const out = output.out();
    var dropped_disagree: usize = 0;
    var dropped_no_value: usize = 0;
    switch (policy) {
        .first => for (0..n) |i| {
            if (ok[i] and group_first.items[group_of[i]] == i) try out.print("{s}\n", .{file.lines.items[i]});
        },
        .flag => for (0..n) |i| {
            if (!ok[i]) continue;
            const first = group_first.items[group_of[i]];
            try out.print("{s}\t{d}\t{d}\n", .{ file.lines.items[i], file.numbers.items[first], @as(u8, if (first == i) 0 else 1) });
        },
        .aggregate => {
            // Members of every group, in input order.
            const start = try arena.alloc(u32, n_groups + 1);
            @memset(start, 0);
            for (0..n) |i| if (ok[i]) {
                start[group_of[i] + 1] += 1;
            };
            for (0..n_groups) |g| start[g + 1] += start[g];
            const members = try arena.alloc(u32, start[n_groups]);
            const fill = try arena.dupe(u32, start[0..n_groups]);
            for (0..n) |i| if (ok[i]) {
                members[fill[group_of[i]]] = @intCast(i);
                fill[group_of[i]] += 1;
            };
            var values: std.ArrayList(f64) = .empty;
            for (0..n_groups) |g| {
                values.clearRetainingCapacity();
                for (members[start[g]..start[g + 1]]) |i| {
                    const f = util.SmilesLine.parse(file.lines.items[i]).field(column);
                    const v = std.fmt.parseFloat(f64, f) catch continue;
                    if (!std.math.isNan(v)) try values.append(arena, v);
                }
                if (values.items.len == 0) {
                    dropped_no_value += 1;
                    continue;
                }
                if (tol) |t| if (!dataset.agree(values.items, t, relative)) {
                    dropped_disagree += 1;
                    continue;
                };
                const combined = agg.of(values.items);
                const line = file.lines.items[group_first.items[g]];
                const span = util.fieldSpan(line, column) orelse {
                    dropped_no_value += 1;
                    continue;
                };
                try out.print("{s}{d}{s}\n", .{ line[0..span.start], combined, line[span.end..] });
            }
        },
    }
    try output.close();
    closed = true;
    try a.stderr.print("zchem dataset dedupe: {d} lines, {d} readable, {d} groups, {d} duplicates", .{ n, readable, n_groups, readable - n_groups });
    if (policy == .aggregate) try a.stderr.print(", {d} groups dropped for disagreeing values, {d} for having no value", .{ dropped_disagree, dropped_no_value });
    try a.stderr.writeByte('\n');
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------
// filter

const DescRange = struct { index: ?usize, range: dataset.Range };

const FilterWork = struct {
    lines: []const []const u8,
    pass: []u8,
    /// 0: not read, 1: no, 2: yes.
    calculator: ?*const descriptor_list.Calculator,
    ranges: []const DescRange,
    heavy: ?dataset.Range,
    only: ?dataset.ElementSet,
    exclude: ?dataset.ElementSet,
    smarts: []const zchem.Query,
    not_smarts: []const zchem.Query,
    catalog: ?*const zchem.filter_catalog.Catalog,
    catalog_match: bool,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const FilterWork, worker: *parallel.Worker, i: usize) void {
        w.pass[i] = if (w.check(worker, i) catch null) |yes| (if (yes) 2 else 1) else 0;
    }

    fn check(w: *const FilterWork, worker: *parallel.Worker, i: usize) !?bool {
        const line = util.SmilesLine.parse(w.lines[i]);
        const scratch = worker.scratch();
        var m = zchem.parseSmiles(scratch, line.smiles, .{ .smiles_dialect = w.dialect }) catch return null;
        if (w.heavy) |r| {
            var heavy: u32 = 0;
            for (m.atoms.items) |atom| if (atom.atomic_num != 1) {
                heavy += 1;
            };
            if (!r.contains(@floatFromInt(heavy))) return false;
        }
        if (w.only) |set| if (!set.containsAll(&m)) return false;
        if (w.exclude) |set| if (set.containsAny(&m)) return false;
        if (w.ranges.len > 0) {
            const values = try scratch.alloc(f64, descriptor_list.names.len);
            try w.calculator.?.calc(scratch, &m, values);
            for (w.ranges) |r| if (!r.range.contains(values[r.index.?])) return false;
        }
        for (w.smarts) |*q| if (!try zchem.hasSubstructMatch(scratch, &m, q, .{})) return false;
        for (w.not_smarts) |*q| if (try zchem.hasSubstructMatch(scratch, &m, q, .{})) return false;
        if (w.catalog) |c| {
            const hit = try c.hasMatch(scratch, &m);
            if (hit != w.catalog_match) return false;
        }
        return true;
    }
};

fn addCatalogSets(sets: *std.ArrayList(zchem.filter_catalog.Id), gpa: Allocator, name: []const u8) !bool {
    const fc = zchem.filter_catalog;
    var buf: [64]u8 = undefined;
    if (name.len > buf.len) return false;
    const lower = std.ascii.lowerString(&buf, name);
    if (std.mem.eql(u8, lower, "all")) {
        try sets.appendSlice(gpa, &fc.all);
    } else if (std.mem.eql(u8, lower, "pains")) {
        try sets.appendSlice(gpa, &fc.pains);
    } else if (std.mem.eql(u8, lower, "chembl")) {
        try sets.appendSlice(gpa, &fc.chembl);
    } else if (std.meta.stringToEnum(fc.Id, lower)) |id| {
        try sets.append(gpa, id);
    } else return false;
    return true;
}

fn filter(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var common: Common = .{};
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ranges: std.ArrayList(DescRange) = .empty;
    var heavy: ?dataset.Range = null;
    var only: ?dataset.ElementSet = null;
    var exclude: ?dataset.ElementSet = null;
    var smarts_text: std.ArrayList([]const u8) = .empty;
    var not_smarts_text: std.ArrayList([]const u8) = .empty;
    var sets: std.ArrayList(zchem.filter_catalog.Id) = .empty;
    var catalog_match = false;
    var invert = false;
    while (a.take()) |arg| {
        if (try common.take(a, arg)) continue;
        if (std.mem.eql(u8, arg, "--desc")) {
            const t = try a.value(arg);
            const eq = std.mem.indexOfScalar(u8, t, '=') orelse return a.fail("--desc needs NAME=RANGE, not '{s}'", .{t});
            const name = t[0..eq];
            const range = dataset.Range.parse(t[eq + 1 ..]) catch return a.fail("invalid range '{s}'", .{t[eq + 1 ..]});
            if (std.mem.eql(u8, name, "heavy")) {
                heavy = range;
            } else {
                const index = descriptor_list.indexOf(name) orelse return a.fail("unknown descriptor '{s}' (zchem desc --rdkit lists them)", .{name});
                try ranges.append(arena, .{ .index = index, .range = range });
            }
        } else if (std.mem.eql(u8, arg, "--elements")) {
            only = dataset.ElementSet.parse(try a.value(arg)) catch return a.fail("unknown element in the list", .{});
        } else if (std.mem.eql(u8, arg, "--exclude-elements")) {
            exclude = dataset.ElementSet.parse(try a.value(arg)) catch return a.fail("unknown element in the list", .{});
        } else if (std.mem.eql(u8, arg, "--smarts")) {
            try smarts_text.append(arena, try a.value(arg));
        } else if (std.mem.eql(u8, arg, "--not-smarts")) {
            try not_smarts_text.append(arena, try a.value(arg));
        } else if (std.mem.eql(u8, arg, "--catalog")) {
            var names = std.mem.splitScalar(u8, try a.value(arg), ',');
            while (names.next()) |name| {
                if (!try addCatalogSets(&sets, arena, name)) return a.fail("unknown catalog '{s}'", .{name});
            }
        } else if (std.mem.eql(u8, arg, "--catalog-match")) {
            catalog_match = true;
        } else if (std.mem.eql(u8, arg, "-v") or std.mem.eql(u8, arg, "--invert")) {
            invert = true;
        } else try common.positional(a, arg);
    }
    const compile = struct {
        fn all(a_: *Args, alloc: Allocator, texts: []const []const u8) ![]zchem.Query {
            const queries = try alloc.alloc(zchem.Query, texts.len);
            for (texts, queries) |t, *q| {
                q.* = zchem.parseSmarts(alloc, t, .{}) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => return a_.fail("invalid SMARTS '{s}'", .{t}),
                };
            }
            return queries;
        }
    };
    const smarts = try compile.all(a, arena, smarts_text.items);
    const not_smarts = try compile.all(a, arena, not_smarts_text.items);
    var calculator: ?descriptor_list.Calculator = null;
    defer if (calculator) |*c| c.deinit();
    if (ranges.items.len > 0) calculator = try descriptor_list.Calculator.init(gpa);
    var catalog: ?zchem.filter_catalog.Catalog = null;
    defer if (catalog) |*c| c.deinit();
    if (sets.items.len > 0) catalog = try zchem.filter_catalog.Catalog.init(gpa, sets.items);

    var file = try util.Lines.read(init, a, common.path);
    defer file.deinit();
    const n = file.lines.items.len;
    var pool = try parallel.Pool.init(gpa, init.io, common.threads);
    defer pool.deinit();
    const pass = try gpa.alloc(u8, n);
    defer gpa.free(pass);
    @memset(pass, 0);
    const work: FilterWork = .{
        .lines = file.lines.items,
        .pass = pass,
        .calculator = if (calculator) |*c| c else null,
        .ranges = ranges.items,
        .heavy = heavy,
        .only = only,
        .exclude = exclude,
        .smarts = smarts,
        .not_smarts = not_smarts,
        .catalog = if (catalog) |*c| c else null,
        .catalog_match = catalog_match,
        .dialect = common.dialect,
    };
    pool.forEach(n, .{ .grain = 8 }, &work, FilterWork.body);

    const output = try util.Output.create(init, a, common.out_path, stdout);
    var closed = false;
    defer if (!closed) output.close() catch {};
    const out = output.out();
    var kept: usize = 0;
    var failures: usize = 0;
    for (pass, 0..) |p, i| {
        if (p == 0) {
            failures += 1;
            if (failures <= 10) try a.stderr.print("zchem dataset: line {d} cannot be read\n", .{file.numbers.items[i]});
            continue;
        }
        if ((p == 2) != invert) {
            kept += 1;
            try out.print("{s}\n", .{file.lines.items[i]});
        }
    }
    try output.close();
    closed = true;
    try a.stderr.print("zchem dataset filter: kept {d} of {d} lines ({d} unreadable)\n", .{ kept, n, failures });
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------
// sort

const ValueWork = struct {
    lines: []const []const u8,
    values: []f64,
    ok: []bool,
    calculator: ?*const descriptor_list.Calculator,
    index: ?usize,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const ValueWork, worker: *parallel.Worker, i: usize) void {
        const line = util.SmilesLine.parse(w.lines[i]);
        const scratch = worker.scratch();
        var m = zchem.parseSmiles(scratch, line.smiles, .{ .smiles_dialect = w.dialect }) catch return;
        w.ok[i] = true;
        if (w.index) |k| {
            const all = scratch.alloc(f64, descriptor_list.names.len) catch return;
            w.calculator.?.calc(scratch, &m, all) catch return;
            w.values[i] = all[k];
        } else {
            var heavy: u32 = 0;
            for (m.atoms.items) |atom| if (atom.atomic_num != 1) {
                heavy += 1;
            };
            w.values[i] = @floatFromInt(heavy);
        }
    }
};

fn sort(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var common: Common = .{};
    var by: ?[]const u8 = null;
    var column: usize = 0;
    var reverse = false;
    while (a.take()) |arg| {
        if (try common.take(a, arg)) continue;
        if (std.mem.eql(u8, arg, "--by")) {
            by = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--column")) {
            column = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--reverse")) {
            reverse = true;
        } else try common.positional(a, arg);
    }
    if ((by == null) == (column == 0)) return a.fail("give --by DESCRIPTOR or --column N", .{});
    var index: ?usize = null;
    if (by) |name| {
        if (!std.mem.eql(u8, name, "heavy")) index = descriptor_list.indexOf(name) orelse return a.fail("unknown descriptor '{s}'", .{name});
    }
    var calculator: ?descriptor_list.Calculator = null;
    defer if (calculator) |*c| c.deinit();
    if (index != null) calculator = try descriptor_list.Calculator.init(gpa);

    var file = try util.Lines.read(init, a, common.path);
    defer file.deinit();
    const n = file.lines.items.len;
    const values = try gpa.alloc(f64, n);
    defer gpa.free(values);
    @memset(values, std.math.nan(f64));
    const ok = try gpa.alloc(bool, n);
    defer gpa.free(ok);
    @memset(ok, false);
    var failures: usize = 0;
    if (by != null) {
        var pool = try parallel.Pool.init(gpa, init.io, common.threads);
        defer pool.deinit();
        const work: ValueWork = .{
            .lines = file.lines.items,
            .values = values,
            .ok = ok,
            .calculator = if (calculator) |*c| c else null,
            .index = index,
            .dialect = common.dialect,
        };
        pool.forEach(n, .{ .grain = 8 }, &work, ValueWork.body);
        failures = try reportFailures(a, &file, ok);
    } else {
        for (file.lines.items, values, ok) |line, *v, *good| {
            good.* = true;
            v.* = std.fmt.parseFloat(f64, util.SmilesLine.parse(line).field(column)) catch std.math.nan(f64);
        }
    }

    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    var count: usize = 0;
    for (0..n) |i| if (ok[i]) {
        order[count] = @intCast(i);
        count += 1;
    };
    const Ctx = struct {
        values: []const f64,
        reverse: bool,
        // NaN last in either direction.
        fn less(c: @This(), x: u32, y: u32) bool {
            const vx = c.values[x];
            const vy = c.values[y];
            if (std.math.isNan(vx)) return false;
            if (std.math.isNan(vy)) return true;
            return if (c.reverse) vx > vy else vx < vy;
        }
    };
    std.mem.sort(u32, order[0..count], Ctx{ .values = values, .reverse = reverse }, Ctx.less);
    const output = try util.Output.create(init, a, common.out_path, stdout);
    const out = output.out();
    for (order[0..count]) |i| try out.print("{s}\n", .{file.lines.items[i]});
    try output.close();
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------
// sample

const FpWork = struct {
    lines: []const []const u8,
    words: []u64,
    n_words: usize,
    ok: []bool,
    radius: u8,
    size: usize,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const FpWork, worker: *parallel.Worker, i: usize) void {
        const line = util.SmilesLine.parse(w.lines[i]);
        const scratch = worker.scratch();
        var m = zchem.parseSmiles(scratch, line.smiles, .{ .smiles_dialect = w.dialect }) catch return;
        zchem.fingerprint.morganBits(scratch, &m, .{ .radius = w.radius }, w.size, w.words[i * w.n_words ..][0..w.n_words]) catch return;
        w.ok[i] = true;
    }
};

fn sample(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var common: Common = .{};
    var count_wanted: ?usize = null;
    var frac: ?f64 = null;
    var diverse = false;
    var seed: u32 = 0;
    var radius: u8 = 2;
    var size: usize = 2048;
    while (a.take()) |arg| {
        if (try common.take(a, arg)) continue;
        if (std.mem.eql(u8, arg, "--n")) {
            count_wanted = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--frac")) {
            frac = try a.float(arg);
            if (frac.? < 0 or frac.? > 1) return a.fail("--frac must be between 0 and 1", .{});
        } else if (std.mem.eql(u8, arg, "--method")) {
            const t = try a.value(arg);
            if (std.mem.eql(u8, t, "diverse")) {
                diverse = true;
            } else if (!std.mem.eql(u8, t, "random")) return a.fail("unknown method '{s}' (random or diverse)", .{t});
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--radius")) {
            radius = try a.int(u8, arg);
        } else if (std.mem.eql(u8, arg, "--size")) {
            size = try a.int(usize, arg);
            if (size == 0 or size > 1 << 20) return a.fail("--size must be between 1 and {d}", .{1 << 20});
        } else try common.positional(a, arg);
    }
    if ((count_wanted == null) == (frac == null)) return a.fail("give --n N or --frac F", .{});

    var file = try util.Lines.read(init, a, common.path);
    defer file.deinit();
    const n = file.lines.items.len;
    const ok = try gpa.alloc(bool, n);
    defer gpa.free(ok);
    @memset(ok, true);
    var failures: usize = 0;
    const n_words = zchem.fingerprint.wordCount(size);
    var words: []u64 = &.{};
    defer gpa.free(words);
    if (diverse) {
        words = try gpa.alloc(u64, n * n_words);
        @memset(ok, false);
        var pool = try parallel.Pool.init(gpa, init.io, common.threads);
        defer pool.deinit();
        const work: FpWork = .{ .lines = file.lines.items, .words = words, .n_words = n_words, .ok = ok, .radius = radius, .size = size, .dialect = common.dialect };
        pool.forEach(n, .{ .grain = 16 }, &work, FpWork.body);
        failures = try reportFailures(a, &file, ok);
    }
    // The candidates: the readable lines.
    const pool_index = try gpa.alloc(u32, n);
    defer gpa.free(pool_index);
    var pool_size: usize = 0;
    for (0..n) |i| if (ok[i]) {
        pool_index[pool_size] = @intCast(i);
        pool_size += 1;
    };
    const want: usize = if (count_wanted) |c| @min(c, pool_size) else @intFromFloat(@round(frac.? * @as(f64, @floatFromInt(pool_size))));
    const chosen = try gpa.alloc(bool, n);
    defer gpa.free(chosen);
    @memset(chosen, false);
    if (want > 0) {
        if (diverse) {
            const compact = try gpa.alloc(u64, pool_size * n_words);
            defer gpa.free(compact);
            for (pool_index[0..pool_size], 0..) |i, k| @memcpy(compact[k * n_words ..][0..n_words], words[@as(usize, i) * n_words ..][0..n_words]);
            const set: zchem.diversity.BitVectors = .{ .n_words = n_words, .words = compact };
            const picks = try zchem.diversity.maxMinPick(gpa, zchem.diversity.Distance.tanimoto(&set), @intCast(pool_size), @intCast(want), .{ .seed = seed });
            defer gpa.free(picks);
            for (picks) |k| chosen[pool_index[k]] = true;
        } else {
            // A partial Fisher-Yates shuffle of the candidates.
            var prng = std.Random.DefaultPrng.init(seed);
            const random = prng.random();
            for (0..want) |k| {
                const j = k + random.uintLessThan(usize, pool_size - k);
                std.mem.swap(u32, &pool_index[k], &pool_index[j]);
                chosen[pool_index[k]] = true;
            }
        }
    }
    const output = try util.Output.create(init, a, common.out_path, stdout);
    const out = output.out();
    for (file.lines.items, chosen) |line, c| if (c) try out.print("{s}\n", .{line});
    try output.close();
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------
// stats

const default_descriptors = "MolWt,HeavyAtomCount,MolLogP,TPSA,NumHDonors,NumHAcceptors,NumRotatableBonds,RingCount,NumAromaticRings,FractionCSP3,qed";

const Counters = struct {
    atoms: [120]u64 = @splat(0),
    molecules: [120]u64 = @splat(0),
    net_charged: u64 = 0,
};

const StatsWork = struct {
    lines: []const []const u8,
    ok: []bool,
    keys: [][]const u8,
    scaffolds: [][]const u8,
    /// `selected.len` values per line.
    values: []f64,
    selected: []const usize,
    counters: []Counters,
    calculator: *const descriptor_list.Calculator,
    dialect: zchem.smiles_parser.Dialect,

    fn body(w: *const StatsWork, worker: *parallel.Worker, i: usize) void {
        w.item(worker, i) catch {
            w.ok[i] = false;
        };
    }

    fn item(w: *const StatsWork, worker: *parallel.Worker, i: usize) !void {
        const line = util.SmilesLine.parse(w.lines[i]);
        const scratch = worker.scratch();
        var m = try zchem.parseSmiles(scratch, line.smiles, .{ .smiles_dialect = w.dialect });
        const keep = worker.allocator();
        w.keys[i] = try zchem.writeSmiles(keep, &m, .{});
        w.scaffolds[i] = try zchem.dataset_split.scaffoldKey(keep, &m, false);
        const all = try scratch.alloc(f64, descriptor_list.names.len);
        try w.calculator.calc(scratch, &m, all);
        for (w.selected, 0..) |k, j| w.values[i * w.selected.len + j] = all[k];
        const c = &w.counters[worker.id];
        var seen: [120]bool = @splat(false);
        var charge: i32 = 0;
        for (m.atoms.items) |atom| {
            c.atoms[atom.atomic_num] += 1;
            seen[atom.atomic_num] = true;
            charge += atom.formal_charge;
        }
        for (seen, 0..) |s, z| if (s) {
            c.molecules[z] += 1;
        };
        if (charge != 0) c.net_charged += 1;
        w.ok[i] = true;
    }
};

fn stats(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var common: Common = .{};
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var selected: std.ArrayList(usize) = .empty;
    var selected_text: []const u8 = default_descriptors;
    while (a.take()) |arg| {
        if (try common.take(a, arg)) continue;
        if (std.mem.eql(u8, arg, "--descriptors")) {
            selected_text = try a.value(arg);
        } else try common.positional(a, arg);
    }
    var names = std.mem.tokenizeScalar(u8, selected_text, ',');
    while (names.next()) |name| {
        const k = descriptor_list.indexOf(name) orelse return a.fail("unknown descriptor '{s}'", .{name});
        try selected.append(arena, k);
    }
    var calculator = try descriptor_list.Calculator.init(gpa);
    defer calculator.deinit();

    var file = try util.Lines.read(init, a, common.path);
    defer file.deinit();
    const n = file.lines.items.len;
    var pool = try parallel.Pool.init(gpa, init.io, common.threads);
    defer pool.deinit();
    const ok = try gpa.alloc(bool, n);
    defer gpa.free(ok);
    @memset(ok, false);
    const keys = try gpa.alloc([]const u8, n);
    defer gpa.free(keys);
    const scaffolds = try gpa.alloc([]const u8, n);
    defer gpa.free(scaffolds);
    const values = try gpa.alloc(f64, n * selected.items.len);
    defer gpa.free(values);
    const counters = try gpa.alloc(Counters, pool.threadCount());
    defer gpa.free(counters);
    @memset(counters, .{});
    const work: StatsWork = .{
        .lines = file.lines.items,
        .ok = ok,
        .keys = keys,
        .scaffolds = scaffolds,
        .values = values,
        .selected = selected.items,
        .counters = counters,
        .calculator = &calculator,
        .dialect = common.dialect,
    };
    pool.forEach(n, .{ .grain = 8 }, &work, StatsWork.body);
    const failures = try reportFailures(a, &file, ok);

    var unique: std.StringHashMapUnmanaged(u32) = .empty;
    var scaffold_sizes: std.StringHashMapUnmanaged(u32) = .empty;
    var acyclic: usize = 0;
    for (0..n) |i| {
        if (!ok[i]) continue;
        const e = try unique.getOrPut(arena, keys[i]);
        e.value_ptr.* = if (e.found_existing) e.value_ptr.* + 1 else 1;
        if (scaffolds[i].len == 0) {
            acyclic += 1;
        } else {
            const s = try scaffold_sizes.getOrPut(arena, scaffolds[i]);
            s.value_ptr.* = if (s.found_existing) s.value_ptr.* + 1 else 1;
        }
    }
    var duplicate_groups: usize = 0;
    var duplicate_lines: usize = 0;
    var it = unique.valueIterator();
    while (it.next()) |c| if (c.* > 1) {
        duplicate_groups += 1;
        duplicate_lines += c.* - 1;
    };
    var total: Counters = .{};
    for (counters) |c| {
        total.net_charged += c.net_charged;
        for (0..120) |z| {
            total.atoms[z] += c.atoms[z];
            total.molecules[z] += c.molecules[z];
        }
    }

    const output = try util.Output.create(init, a, common.out_path, stdout);
    const out = output.out();
    try out.print("counts\tmolecules\t{d}\n", .{n});
    try out.print("counts\tparsed\t{d}\n", .{n - failures});
    try out.print("counts\tfailed\t{d}\n", .{failures});
    try out.print("counts\tunique_smiles\t{d}\n", .{unique.count()});
    try out.print("counts\tduplicate_lines\t{d}\n", .{duplicate_lines});
    try out.print("counts\tduplicate_groups\t{d}\n", .{duplicate_groups});
    try out.print("counts\tnet_charged\t{d}\n", .{total.net_charged});
    for (0..120) |z| {
        if (total.molecules[z] == 0) continue;
        try out.print("element\t{s}\t{d}\t{d}\n", .{ zchem.element.symbol(@intCast(z)), total.molecules[z], total.atoms[z] });
    }
    const column = try gpa.alloc(f64, n);
    defer gpa.free(column);
    for (selected.items, 0..) |k, j| {
        var count: usize = 0;
        for (0..n) |i| if (ok[i]) {
            column[count] = values[i * selected.items.len + j];
            count += 1;
        };
        try out.print("descriptor\t{s}", .{descriptor_list.names[k]});
        if (dataset.Summary.of(column[0..count])) |s| {
            try out.print("\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ s.count, s.mean, s.min, s.p05, s.p25, s.median, s.p75, s.p95, s.max });
        } else try out.writeAll("\t0\t\t\t\t\t\t\t\t\n");
    }
    var largest: u32 = 0;
    var largest_key: []const u8 = "";
    var singletons: usize = 0;
    var sit = scaffold_sizes.iterator();
    while (sit.next()) |e| {
        if (e.value_ptr.* == 1) singletons += 1;
        if (e.value_ptr.* > largest or (e.value_ptr.* == largest and std.mem.lessThan(u8, e.key_ptr.*, largest_key))) {
            largest = e.value_ptr.*;
            largest_key = e.key_ptr.*;
        }
    }
    try out.print("scaffold\tunique\t{d}\n", .{scaffold_sizes.count()});
    try out.print("scaffold\tacyclic_molecules\t{d}\n", .{acyclic});
    try out.print("scaffold\tsingletons\t{d}\n", .{singletons});
    try out.print("scaffold\tlargest\t{d}\t{s}\n", .{ largest, largest_key });
    try output.close();
    return if (failures > 0) 2 else 0;
}

test "dataset filter --catalog is case-insensitive" {
    const gpa = std.testing.allocator;
    var upper: std.ArrayList(zchem.filter_catalog.Id) = .empty;
    defer upper.deinit(gpa);
    var lower: std.ArrayList(zchem.filter_catalog.Id) = .empty;
    defer lower.deinit(gpa);
    try std.testing.expect(try addCatalogSets(&upper, gpa, "PAINS"));
    try std.testing.expect(try addCatalogSets(&upper, gpa, "BRENK"));
    try std.testing.expect(try addCatalogSets(&lower, gpa, "pains"));
    try std.testing.expect(try addCatalogSets(&lower, gpa, "brenk"));
    try std.testing.expectEqualSlices(zchem.filter_catalog.Id, lower.items, upper.items);

    var mixed: std.ArrayList(zchem.filter_catalog.Id) = .empty;
    defer mixed.deinit(gpa);
    try std.testing.expect(try addCatalogSets(&mixed, gpa, "ChEMBL"));
    try std.testing.expect(try addCatalogSets(&mixed, gpa, "All"));
    try std.testing.expect(try addCatalogSets(&mixed, gpa, "Pains_A"));
    const long_name = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    try std.testing.expectEqual(@as(usize, 65), long_name.len);
    try std.testing.expect(!(try addCatalogSets(&mixed, gpa, long_name)));
    try std.testing.expect(!(try addCatalogSets(&mixed, gpa, "NO_SUCH_CATALOG")));
}
