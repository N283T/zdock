//! `zchem rascal`, `zchem fraggle` and `zchem sublib`: RASCAL maximum common
//! edge subgraphs of pairs of molecules, Fraggle similarity of pairs, and
//! substructure libraries on the command line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const rascal = zchem.rascal;
const Runner = @import("cli_batch.zig").Runner;

pub const rascal_usage =
    \\Usage: zchem rascal [options] FILE.smi
    \\
    \\Maximum common edge subgraph (RDKit's rdRascalMCES.FindMCES) of pairs of
    \\molecules. FILE has two SMILES per line, separated by white space ("-" is
    \\standard input); text after the second is ignored. One line of
    \\tab-separated fields is written per MCES, after a header line:
    \\pair (line number), result (1, 2, ... with --all-best), similarity
    \\(Johnson), bonds, atoms, fragments, largest_fragment, tier1, tier2,
    \\timed_out (0/1), smarts, bond_matches (first-second, comma-separated) and
    \\atom_matches. A pair below the similarity threshold writes "-" in the
    \\fields it has no value for (with the screening values when they were
    \\reached). Lines that do not parse are reported on standard error (exit
    \\status 2).
    \\  --threshold T              Similarity threshold (default 0.7)
    \\  --no-complete-aromatic-rings  Allow partial aromatic rings
    \\  --ring-matches-ring-only   Ring bonds only match ring bonds
    \\  --complete-smallest-rings  Rings must match as rings
    \\  --exact-connections        Atoms match when their degrees are equal
    \\  --single-largest-frag      Keep only the largest fragment
    \\  --min-frag-size N          Smallest fragment, in atoms
    \\  --max-frag-separation N    Largest distance between fragments
    \\  --all-best                 Every MCES of the best size
    \\  --max-best N               Cap for --all-best (default 10000)
    \\  --ignore-bond-orders       Any bond matches any bond
    \\  --atom-aromaticity         Aromatic and aliphatic atoms differ
    \\  --min-clique-size N        Minimum bonds, instead of the threshold
    \\  --equivalent-atoms 'S ...' Space-separated SMARTS, each a class of
    \\                             atoms that match each other (at most 9)
    \\  --equiv-bond-pruning       Skip symmetry-equivalent first bond pairs
    \\  --max-pairs N              Largest modular product (default 1000)
    \\  --return-empty             A row (no matches) for pairs under threshold
    \\  --max-steps N              Stop a search after N steps (0: no limit)
    \\  --time-limit S             Stop a search after S seconds (default 60, as RDKit; 0: no limit)
    \\  --canonical                Search in canonical atom order, so that the
    \\                             answer does not depend on the input order
    \\  --smiles-dialect D         opensmiles (default) or rdkit
    \\  --threads N                Process pairs on N threads (0: one per CPU;
    \\                             default 1); the output is the same for any
    \\                             N unless a search reaches --time-limit
    \\
;

const Args = struct {
    args: []const []const u8,
    next: usize = 0,
    stderr: *Io.Writer,
    command: []const u8,

    const Error = error{Usage} || Io.Writer.Error;

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.command} ++ values);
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

    /// `--time-limit`: seconds, 0 (no limit) up to 1e9 (about 30 years),
    /// so that the deadline in nanoseconds fits.
    fn timeLimit(self: *Args, option: []const u8) Error!f64 {
        const text = try self.value(option);
        const v = std.fmt.parseFloat(f64, text) catch return self.fail("invalid value '{s}' for {s}", .{ text, option });
        if (!(v >= 0 and v <= 1e9)) return self.fail("invalid value '{s}' for {s} (seconds, 0 to 1e9)", .{ text, option });
        return v;
    }

    fn dialect(self: *Args, option: []const u8) Error!zchem.smiles_parser.Dialect {
        const text = try self.value(option);
        return std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
            self.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
    }
};

fn readInput(io: Io, gpa: Allocator, path: ?[]const u8, a: *Args) ![]u8 {
    if (path) |p| if (!std.mem.eql(u8, p, "-")) {
        return Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited) catch |err|
            return a.fail("cannot read '{s}': {t}", .{ p, err });
    };
    var buffer: [64 * 1024]u8 = undefined;
    var reader = Io.File.stdin().readerStreaming(io, &buffer);
    return reader.interface.allocRemaining(gpa, .unlimited) catch |err|
        return a.fail("cannot read standard input: {t}", .{err});
}

fn wrap(a: *Args, result: anyerror!u8) !u8 {
    _ = a;
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

// ---------------------------------------------------------------------
// rascal

// The deadline of the pair the thread is working on (`--time-limit`); per
// thread, since `--threads` runs several pairs at once. `clock_io` is set
// before the pairs start.
threadlocal var deadline_ns: i96 = 0;
var clock_io: ?Io = null;

fn deadlinePassed() bool {
    const io = clock_io orelse return false;
    return Io.Timestamp.now(io, .awake).nanoseconds > deadline_ns;
}

const Pair = struct {
    line: usize,
    first: []const u8,
    second: []const u8,
};

/// Splits `FILE` lines into pairs; a line with fewer than two fields is
/// counted in `bad`.
fn readPairs(gpa: Allocator, text: []const u8, stderr: *Io.Writer, command: []const u8) !struct { pairs: []Pair, bad: usize } {
    var pairs: std.ArrayList(Pair) = .empty;
    errdefer pairs.deinit(gpa);
    var bad: usize = 0;
    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        var fields = std.mem.tokenizeAny(u8, line, " \t");
        const first = fields.next() orelse continue;
        const second = fields.next() orelse {
            try stderr.print("zchem {s}: line {d}: expected two SMILES\n", .{ command, line_no });
            bad += 1;
            continue;
        };
        try pairs.append(gpa, .{ .line = line_no, .first = first, .second = second });
    }
    return .{ .pairs = try pairs.toOwnedSlice(gpa), .bad = bad };
}

pub fn rascalCommand(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(rascal_usage);
        return 0;
    };
    var a: Args = .{ .args = args, .stderr = stderr, .command = "rascal" };
    return wrap(&a, runRascal(init, &a, stdout, stderr));
}

fn runRascal(init: std.process.Init, a: *Args, out: *Io.Writer, stderr: *Io.Writer) !u8 {
    var options: rascal.Options = .{};
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var input: ?[]const u8 = null;
    var time_limit: f64 = 60;
    var threads: usize = 1;
    var equivalent_text: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--threshold")) {
            options.similarity_threshold = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--no-complete-aromatic-rings")) {
            options.complete_aromatic_rings = false;
        } else if (std.mem.eql(u8, arg, "--ring-matches-ring-only")) {
            options.ring_matches_ring_only = true;
        } else if (std.mem.eql(u8, arg, "--complete-smallest-rings")) {
            options.complete_smallest_rings = true;
        } else if (std.mem.eql(u8, arg, "--exact-connections")) {
            options.exact_connections_match = true;
        } else if (std.mem.eql(u8, arg, "--single-largest-frag")) {
            options.single_largest_frag = true;
        } else if (std.mem.eql(u8, arg, "--min-frag-size")) {
            options.min_frag_size = try a.int(i32, arg);
        } else if (std.mem.eql(u8, arg, "--max-frag-separation")) {
            options.max_frag_separation = try a.int(i32, arg);
        } else if (std.mem.eql(u8, arg, "--all-best")) {
            options.all_best_mcess = true;
        } else if (std.mem.eql(u8, arg, "--max-best")) {
            options.max_best_mcess = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--ignore-bond-orders")) {
            options.ignore_bond_orders = true;
        } else if (std.mem.eql(u8, arg, "--atom-aromaticity")) {
            options.ignore_atom_aromaticity = false;
        } else if (std.mem.eql(u8, arg, "--min-clique-size")) {
            options.min_clique_size = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--max-pairs")) {
            options.max_bond_match_pairs = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--equivalent-atoms")) {
            equivalent_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--equiv-bond-pruning")) {
            options.do_equiv_bond_pruning = true;
        } else if (std.mem.eql(u8, arg, "--return-empty")) {
            options.return_empty_mces = true;
        } else if (std.mem.eql(u8, arg, "--max-steps")) {
            options.max_steps = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "--time-limit")) {
            time_limit = try a.timeLimit(arg);
        } else if (std.mem.eql(u8, arg, "--canonical")) {
            options.canonical_order = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const gpa = init.gpa;
    var equivalent = try compileEquivalent(gpa, a, equivalent_text);
    defer if (equivalent) |*e| e.deinit();
    if (equivalent) |*e| options.equivalent_atoms = e;
    const text = try readInput(init.io, gpa, input, a);
    defer gpa.free(text);
    const read = try readPairs(gpa, text, stderr, "rascal");
    defer gpa.free(read.pairs);
    clock_io = init.io;
    try out.writeAll("pair\tresult\tsimilarity\tbonds\tatoms\tfragments\tlargest_fragment\ttier1\ttier2\ttimed_out\tsmarts\tbond_matches\tatom_matches\n");
    var runner = try Runner.init(gpa, init.io, threads);
    defer runner.deinit();
    const job: RascalJob = .{ .pairs = read.pairs, .options = options, .dialect = dialect, .time_limit = time_limit, .io = init.io };
    const failed = read.bad + try runner.run(read.pairs.len, out, stderr, &job, RascalJob.body);
    return if (failed > 0) 2 else 0;
}

fn compileEquivalent(gpa: Allocator, a: *Args, text: ?[]const u8) !?rascal.EquivalentAtoms {
    const t = text orelse return null;
    return rascal.EquivalentAtoms.compile(gpa, t, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.TooManyClasses => return a.fail("--equivalent-atoms: at most 9 classes", .{}),
        error.InvalidSmarts => return a.fail("--equivalent-atoms: invalid SMARTS in '{s}'", .{t}),
    };
}

fn parsePair(allocator: Allocator, command: []const u8, pair: Pair, dialect: zchem.smiles_parser.Dialect, log: *Io.Writer) !?[2]zchem.Mol {
    var mols: [2]zchem.Mol = undefined;
    for (&mols, [_][]const u8{ pair.first, pair.second }) |*m, smiles| {
        m.* = zchem.parseSmiles(allocator, smiles, .{ .smiles_dialect = dialect }) catch |err| {
            try log.print("zchem {s}: line {d}: cannot parse '{s}': {t}\n", .{ command, pair.line, smiles, err });
            return null;
        };
    }
    return mols;
}

const RascalJob = struct {
    pairs: []const Pair,
    options: rascal.Options,
    dialect: zchem.smiles_parser.Dialect,
    time_limit: f64,
    io: Io,

    fn body(job: *const RascalJob, worker: *zchem.parallel.Worker, i: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        const pair = job.pairs[i];
        const allocator = worker.scratch();
        var mols = (try parsePair(allocator, "rascal", pair, job.dialect, log)) orelse return false;
        var options = job.options;
        var interrupt: rascal.Interrupt = .{ .requested = deadlinePassed };
        if (job.time_limit > 0) {
            options.interrupt = &interrupt;
            deadline_ns = Io.Timestamp.now(job.io, .awake).nanoseconds + @as(i96, @intFromFloat(job.time_limit * 1e9));
        }
        const res = try rascal.findMces(allocator, &mols[0], &mols[1], options);
        if (res.items.len == 0) {
            try out.print("{d}\t-\t-\t-\t-\t-\t-\t", .{pair.line});
            try writeScreen(out, res.tier1_sim);
            try out.writeByte('\t');
            try writeScreen(out, res.tier2_sim);
            try out.writeAll("\t-\t-\t-\t-\n");
            return true;
        }
        for (res.items, 1..) |r, k| {
            try out.print("{d}\t{d}\t{d:.6}\t{d}\t{d}\t{d}\t{d}\t", .{ pair.line, k, r.similarity, r.bond_matches.len, r.atom_matches.len, r.num_frags, r.largest_frag_size });
            try writeScreen(out, r.tier1_sim);
            try out.writeByte('\t');
            try writeScreen(out, r.tier2_sim);
            try out.print("\t{d}\t{s}\t", .{ @intFromBool(r.timed_out), if (r.smarts.len == 0) "-" else r.smarts });
            try writePairs(out, r.bond_matches);
            try out.writeByte('\t');
            try writePairs(out, r.atom_matches);
            try out.writeByte('\n');
        }
        return true;
    }
};

fn writeScreen(out: *Io.Writer, v: f64) !void {
    if (v < 0) try out.writeByte('-') else try out.print("{d:.6}", .{v});
}

fn writePairs(out: *Io.Writer, pairs: []const [2]u32) !void {
    if (pairs.len == 0) return out.writeByte('-');
    for (pairs, 0..) |p, i| {
        if (i > 0) try out.writeByte(',');
        try out.print("{d}-{d}", .{ p[0], p[1] });
    }
}

// ---------------------------------------------------------------------
// rascal-cluster

pub const rascal_cluster_usage =
    \\Usage: zchem rascal-cluster [options] FILE.smi
    \\
    \\Clusters of molecules by their maximum common edge subgraphs: RDKit's
    \\rdRascalMCES.RascalCluster (fuzzy clusters: a molecule can be in several)
    \\or, with --butina, RascalButinaCluster (each molecule in one cluster).
    \\FILE has one SMILES per line ("-" is standard input); text after it is
    \\ignored. One line is written per cluster: the line numbers of its
    \\members, separated by spaces, largest cluster first. Fuzzy clusters list
    \\their members by decreasing mean similarity to the others, and the last
    \\line lists the molecules with no neighbour (empty when there are none);
    \\Butina clusters start with their centroid. The MCES of every pair is
    \\searched, so the time grows with the square of the number of molecules.
    \\Lines that do not parse are reported on standard error and left out
    \\(exit status 2).
    \\  --butina                   Butina clusters instead of fuzzy ones
    \\  --graph                    Write the proximity graph both start from
    \\                             instead: a header, then the line numbers of
    \\                             each pair of neighbours and the similarity
    \\                             of their MCES
    \\  --cutoff T                 Similarity of neighbours (default 0.7)
    \\  --a X                      Penalty per extra MCES fragment (default 0.05)
    \\  --b X                      Weight of bonds over atoms (default 2)
    \\  --min-frag-size N          Bonds a fragment needs to count (default 3)
    \\  --min-intra-cluster-sim X  Sub-cluster threshold (default 0.9)
    \\  --cluster-merge-sim X      Shared fraction to merge clusters (default 0.6)
    \\  --max-num-frags N          Fragments kept of each MCES (default 2)
    \\  --max-steps N              Stop a search after N steps (0: no limit)
    \\  --time-limit S             Stop a search after S seconds (default 60, as
    \\                             RDKit; 0: no limit)
    \\  --canonical                Search in canonical atom order
    \\  --smiles-dialect D         opensmiles (default) or rdkit
    \\  --threads N                Search pairs on N threads (0: one per CPU;
    \\                             default 1); the output is the same for any
    \\                             N unless a search reaches --time-limit
    \\
;

pub fn rascalClusterCommand(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(rascal_cluster_usage);
        return 0;
    };
    var a: Args = .{ .args = args, .stderr = stderr, .command = "rascal-cluster" };
    return wrap(&a, runRascalCluster(init, &a, stdout, stderr));
}

var search_time_limit: f64 = 0;

/// `ClusterOptions.search_started`: the deadline of the search the thread
/// starts.
fn startSearchClock() void {
    const io = clock_io orelse return;
    deadline_ns = Io.Timestamp.now(io, .awake).nanoseconds + @as(i96, @intFromFloat(search_time_limit * 1e9));
}

fn runRascalCluster(init: std.process.Init, a: *Args, out: *Io.Writer, stderr: *Io.Writer) !u8 {
    var options: zchem.rascal_cluster.Options = .{};
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var input: ?[]const u8 = null;
    var time_limit: f64 = 60;
    var threads: usize = 1;
    var butina = false;
    var graph = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--butina")) {
            butina = true;
        } else if (std.mem.eql(u8, arg, "--graph")) {
            graph = true;
        } else if (std.mem.eql(u8, arg, "--cutoff")) {
            options.similarity_cutoff = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--a")) {
            options.a = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--b")) {
            options.b = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--min-frag-size")) {
            options.min_frag_size = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--min-intra-cluster-sim")) {
            options.min_intra_cluster_sim = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--cluster-merge-sim")) {
            options.cluster_merge_sim = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--max-num-frags")) {
            options.max_num_frags = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--max-steps")) {
            options.search.max_steps = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "--time-limit")) {
            time_limit = try a.timeLimit(arg);
        } else if (std.mem.eql(u8, arg, "--canonical")) {
            options.search.canonical_order = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const gpa = init.gpa;
    const text = try readInput(init.io, gpa, input, a);
    defer gpa.free(text);

    var mols: std.ArrayList(zchem.Mol) = .empty;
    defer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(gpa);
    }
    var line_numbers: std.ArrayList(usize) = .empty;
    defer line_numbers.deinit(gpa);
    var failed: usize = 0;
    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        var fields = std.mem.tokenizeAny(u8, line, " \t");
        const smiles = fields.next() orelse continue;
        const mol = zchem.parseSmiles(gpa, smiles, .{ .smiles_dialect = dialect }) catch |err| {
            try stderr.print("zchem rascal-cluster: line {d}: cannot parse '{s}': {t}\n", .{ line_no, smiles, err });
            failed += 1;
            continue;
        };
        try mols.append(gpa, mol);
        try line_numbers.append(gpa, line_no);
    }

    clock_io = init.io;
    search_time_limit = time_limit;
    if (time_limit > 0) {
        options.interrupt_requested = deadlinePassed;
        options.search_started = startSearchClock;
    }
    var pool = try zchem.parallel.Pool.init(gpa, init.io, threads);
    defer pool.deinit();
    const pool_ptr: ?*zchem.parallel.Pool = if (pool.threadCount() > 1) &pool else null;
    if (graph) {
        const edges = try zchem.rascal_cluster.proximityEdges(gpa, mols.items, options, pool_ptr);
        defer gpa.free(edges);
        try out.writeAll("first\tsecond\tsimilarity\n");
        for (edges) |e| try out.print("{d}\t{d}\t{d:.6}\n", .{ line_numbers.items[e.i], line_numbers.items[e.j], e.sim });
        return if (failed > 0) 2 else 0;
    }
    var clusters = if (butina)
        try zchem.rascal_cluster.butinaCluster(gpa, mols.items, options, pool_ptr)
    else
        try zchem.rascal_cluster.cluster(gpa, mols.items, options, pool_ptr);
    defer clusters.deinit();
    for (clusters.items) |c| {
        for (c, 0..) |member, k| {
            if (k > 0) try out.writeByte(' ');
            try out.print("{d}", .{line_numbers.items[member]});
        }
        try out.writeByte('\n');
    }
    return if (failed > 0) 2 else 0;
}

// ---------------------------------------------------------------------
// fraggle

pub const fraggle_usage =
    \\Usage: zchem fraggle [options] FILE.smi
    \\
    \\Fraggle similarity (RDKit's FraggleSim.GetFraggleSimilarity) of pairs of
    \\molecules: FILE has the query and the reference SMILES on each line,
    \\separated by white space ("-" is standard input). One line is written
    \\per pair, after a header: pair (line number), similarity, and the part of
    \\the query that gave it ("-" when the similarity is 0). Lines that do not
    \\parse, or whose parts cannot be read back, are reported on standard
    \\error (exit status 2).
    \\  --tversky-threshold T  Atoms below this Tversky similarity to the part
    \\                         are replaced (default 0.8)
    \\  --smiles-dialect D     opensmiles (default) or rdkit
    \\  --threads N            Process pairs on N threads (0: one per CPU;
    \\                         default 1); the output is the same for any N
    \\
;

pub fn fraggleCommand(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(fraggle_usage);
        return 0;
    };
    var a: Args = .{ .args = args, .stderr = stderr, .command = "fraggle" };
    return wrap(&a, runFraggle(init, &a, stdout, stderr));
}

fn runFraggle(init: std.process.Init, a: *Args, out: *Io.Writer, stderr: *Io.Writer) !u8 {
    var options: zchem.fraggle.Options = .{};
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var input: ?[]const u8 = null;
    var threads: usize = 1;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--tversky-threshold")) {
            options.tversky_threshold = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const gpa = init.gpa;
    const text = try readInput(init.io, gpa, input, a);
    defer gpa.free(text);
    const read = try readPairs(gpa, text, stderr, "fraggle");
    defer gpa.free(read.pairs);
    try out.writeAll("pair\tsimilarity\tfragment\n");
    var runner = try Runner.init(gpa, init.io, threads);
    defer runner.deinit();
    const job: FraggleJob = .{ .pairs = read.pairs, .options = options, .dialect = dialect };
    const failed = read.bad + try runner.run(read.pairs.len, out, stderr, &job, FraggleJob.body);
    return if (failed > 0) 2 else 0;
}

const FraggleJob = struct {
    pairs: []const Pair,
    options: zchem.fraggle.Options,
    dialect: zchem.smiles_parser.Dialect,

    fn body(job: *const FraggleJob, worker: *zchem.parallel.Worker, i: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        const pair = job.pairs[i];
        const allocator = worker.scratch();
        var mols = (try parsePair(allocator, "fraggle", pair, job.dialect, log)) orelse return false;
        const r = zchem.fraggle.similarity(allocator, &mols[0], &mols[1], job.options) catch |err| switch (err) {
            error.UnreadableFragment => {
                try log.print("zchem fraggle: line {d}: a part of the query cannot be read back as SMILES\n", .{pair.line});
                return false;
            },
            else => |e| return e,
        };
        try out.print("{d}\t{d:.8}\t{s}\n", .{ pair.line, r.similarity, r.fragment orelse "-" });
        return true;
    }
};

// ---------------------------------------------------------------------
// sublib

pub const sublib_usage =
    \\Usage:
    \\  zchem sublib build FILE.smi -o LIB [options]
    \\  zchem sublib search LIB --smarts PATTERN [options]
    \\
    \\A substructure library holds molecules with their pattern fingerprints
    \\(RDKit's SubstructLibrary). build reads one SMILES per line ("-" is
    \\standard input; text after the SMILES is the label), parses and
    \\fingerprints the lines on all threads and writes LIB. Lines that do not
    \\parse are reported on standard error and left out (exit status 2).
    \\  -o, --output FILE    The library file (required)
    \\  --holder H           binary (default: zchem's compact form) or smiles
    \\  --bits N             Pattern fingerprint size (default 2048)
    \\  --threads N          Threads (0: one per CPU, the default)
    \\  --smiles-dialect D   opensmiles (default) or rdkit
    \\
    \\search writes the molecules that contain the SMARTS pattern, in library
    \\order, as tab-separated index (from 0), label and SMILES, after a header;
    \\the order does not depend on the number of threads.
    \\  --smarts PATTERN     The query (required)
    \\  --max N              Stop after the first N hits
    \\  --count              Write only the number of hits
    \\  --has                Write only "true" or "false" (exit status 0)
    \\  --chirality          Match stereo (RDKit's useChirality)
    \\  --threads N          Threads (0: one per CPU, the default)
    \\
;

pub fn sublibCommand(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (args.len == 0) {
        try stderr.writeAll(sublib_usage);
        return 1;
    }
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(sublib_usage);
        return 0;
    };
    var a: Args = .{ .args = args[1..], .stderr = stderr, .command = "sublib" };
    if (std.mem.eql(u8, args[0], "build")) return wrap(&a, sublibBuild(init, &a, stderr));
    if (std.mem.eql(u8, args[0], "search")) return wrap(&a, sublibSearch(init, &a, stdout));
    try stderr.print("zchem sublib: unknown command '{s}'\n\n", .{args[0]});
    try stderr.writeAll(sublib_usage);
    return 1;
}

fn sublibBuild(init: std.process.Init, a: *Args, stderr: *Io.Writer) !u8 {
    const lib_mod = zchem.substruct_library;
    var options: lib_mod.Options = .{};
    var threads: usize = 0;
    var input: ?[]const u8 = null;
    var output: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--holder")) {
            const text = try a.value(arg);
            options.holder = std.meta.stringToEnum(lib_mod.Holder, text) orelse
                return a.fail("unknown holder '{s}' (binary or smiles)", .{text});
        } else if (std.mem.eql(u8, arg, "--bits")) {
            options.n_bits = try a.int(u32, arg);
            if (options.n_bits == 0) return a.fail("--bits must be positive", .{});
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            options.parse.smiles_dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const out_path = output orelse return a.fail("missing -o LIB", .{});
    const gpa = init.gpa;
    const io = init.io;
    if (input) |p| if (@import("cli_common.zig").sameFile(io, p, out_path)) {
        try @import("cli_common.zig").reportSameFile(stderr, "sublib", out_path);
        return error.Usage;
    };
    const text = try readInput(io, gpa, input, a);
    defer gpa.free(text);

    var pool = try zchem.parallel.Pool.init(gpa, io, threads);
    defer pool.deinit();
    var lib = try lib_mod.Library.init(gpa, options);
    defer lib.deinit();

    var items: std.ArrayList(lib_mod.Item) = .empty;
    defer items.deinit(gpa);
    var numbers: std.ArrayList(usize) = .empty;
    defer numbers.deinit(gpa);
    var failed_items: std.ArrayList(usize) = .empty;
    defer failed_items.deinit(gpa);
    var failed: usize = 0;
    var lines_read: usize = 0;
    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    const batch = 8192;
    while (true) {
        items.clearRetainingCapacity();
        numbers.clearRetainingCapacity();
        failed_items.clearRetainingCapacity();
        while (items.items.len < batch) {
            const raw = lines.next() orelse break;
            line_no += 1;
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (std.mem.trim(u8, line, " \t").len == 0) continue;
            const parts = zchem.cxsmiles.split(line);
            const end = if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
            const label = std.mem.trim(u8, line[end..], " \t");
            try items.append(gpa, .{ .smiles = line[0..end], .label = label });
            try numbers.append(gpa, line_no);
        }
        if (items.items.len == 0) break;
        lines_read += items.items.len;
        try lib.addSmilesBatch(&pool, items.items, &failed_items);
        for (failed_items.items) |i| {
            try stderr.print("zchem sublib: line {d}: cannot parse '{s}'\n", .{ numbers.items[i], items.items[i].smiles });
            failed += 1;
        }
    }
    lib.save(io, Io.Dir.cwd(), out_path) catch |err| return a.fail("cannot write '{s}': {t}", .{ out_path, err });
    try stderr.print("zchem sublib build: {d} lines, {d} molecules, {d} failed\n", .{ lines_read, lib.count(), failed });
    return if (failed > 0) 2 else 0;
}

fn sublibSearch(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    const lib_mod = zchem.substruct_library;
    var smarts: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var threads: usize = 0;
    var search: lib_mod.SearchOptions = .{};
    var count_only = false;
    var has_only = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--smarts")) {
            smarts = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--max")) {
            search.max_results = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--count")) {
            count_only = true;
        } else if (std.mem.eql(u8, arg, "--has")) {
            has_only = true;
        } else if (std.mem.eql(u8, arg, "--chirality")) {
            search.match.use_chirality = true;
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (path != null) return a.fail("more than one library file", .{});
            path = arg;
        }
    }
    const lib_path = path orelse return a.fail("missing library file", .{});
    const pattern = smarts orelse return a.fail("missing --smarts PATTERN", .{});
    const gpa = init.gpa;
    var lib = lib_mod.Library.load(gpa, init.io, Io.Dir.cwd(), lib_path) catch |err|
        return a.fail("cannot read '{s}': {t}", .{ lib_path, err });
    defer lib.deinit();
    var query = zchem.parseSmarts(gpa, pattern, .{}) catch return a.fail("invalid SMARTS '{s}'", .{pattern});
    defer query.deinit();
    var pool = try zchem.parallel.Pool.init(gpa, init.io, threads);
    defer pool.deinit();

    if (has_only) search.max_results = 1;
    const hits = try lib.getMatches(gpa, &pool, &query, search);
    defer gpa.free(hits);
    if (has_only) {
        try out.writeAll(if (hits.len > 0) "true\n" else "false\n");
        return 0;
    }
    if (count_only) {
        try out.print("{d}\n", .{hits.len});
        return 0;
    }
    try out.writeAll("index\tlabel\tsmiles\n");
    for (hits) |i| {
        var mol = try lib.getMol(gpa, i);
        defer mol.deinit();
        const smiles = try zchem.writeSmiles(gpa, &mol, .{});
        defer gpa.free(smiles);
        try out.print("{d}\t{s}\t{s}\n", .{ i, lib.label(i), smiles });
    }
    return 0;
}
