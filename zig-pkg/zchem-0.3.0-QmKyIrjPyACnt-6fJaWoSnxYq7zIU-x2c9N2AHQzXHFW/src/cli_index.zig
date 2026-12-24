//! `zchem index`: fingerprint index files (`zchem.fpindex`) on the command
//! line: build one from a SMILES file, describe it, search it.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const fpindex = zchem.fpindex;
const parallel = zchem.parallel;

pub const usage_text =
    \\Usage:
    \\  zchem index build FILE.smi -o FILE.zfp [options]
    \\  zchem index info FILE.zfp [--verify]
    \\  zchem index search FILE.zfp (--query SMILES | --queries FILE) [options]
    \\  zchem index dump FILE.zfp
    \\
    \\build reads one SMILES per line (text after the SMILES is the
    \\identifier; "-" is standard input) and writes an index of their
    \\fingerprints sorted by popcount, with the identifiers and the SMILES.
    \\Lines that do not parse are reported on standard error and left out
    \\(exit status 2); blank lines are skipped.
    \\  -o, --output FILE   The index file (required)
    \\  --type T            morgan (default), rdkit, pattern, maccs, atompair,
    \\                      torsion or layered
    \\  --radius R          Morgan radius (default 2)
    \\  --size N            Bits (default 2048; MACCS keys have 167; at
    \\                      least 5 for atompair and torsion with count
    \\                      simulation)
    \\  --features          Morgan with feature invariants (FCFP)
    \\  --chirality         Include chirality (morgan, atompair, torsion)
    \\  --no-count-simulation  Atom pairs and torsions without count simulation
    \\  --no-smiles         Do not store the SMILES (no substructure search)
    \\  --quiet             Do not report the counts and the time on standard
    \\                      error (failed lines are still reported)
    \\
    \\info prints the header and popcount statistics; --verify also checks
    \\every fingerprint against its popcount bin.
    \\
    \\search computes each query's fingerprint with the index's parameters and
    \\writes one line per hit, best first: query line, query id, target line
    \\(in the file the index was built from), target id and score,
    \\tab-separated, after a header line. Ties are in input order.
    \\  --query SMILES      One query
    \\  --queries FILE      One query SMILES per line (text after it is its id)
    \\  --threshold T       Hits scoring at least T (default 0.7, or 0 with --k)
    \\  --k K               The K best hits (with --threshold: of those above it)
    \\  --metric M          tanimoto (default), dice or tversky
    \\  --alpha A, --beta B Tversky weights of query and target (default 0.5)
    \\  --substructure      Queries are SMARTS: write the entries containing
    \\                      them, in input order (needs an index built with
    \\                      --type pattern, with the SMILES)
    \\  --smiles            Add the target SMILES as a last column
    \\  --timing            Report the search time on standard error
    \\
    \\dump writes every entry as line, id and fingerprint (hexadecimal, FPS
    \\byte order), in index order.
    \\
    \\Options for build and search:
    \\  --threads N         Threads (0: one per CPU; default 1)
    \\  --smiles-dialect D  opensmiles (default) or rdkit
    \\
;

const Args = struct {
    args: []const []const u8,
    next: usize = 0,
    stderr: *Io.Writer,
    command: []const u8,

    const Error = error{Usage} || Io.Writer.Error;

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem index {s}: " ++ fmt ++ "\n", .{self.command} ++ values);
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

    fn dialect(self: *Args, option: []const u8) Error!zchem.smiles_parser.Dialect {
        const text = try self.value(option);
        return std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
            self.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
    }
};

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (args.len == 0) {
        try stderr.writeAll(usage_text);
        return 1;
    }
    const command = args[0];
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    var a: Args = .{ .args = args[1..], .stderr = stderr, .command = command };
    const result = if (std.mem.eql(u8, command, "build"))
        build(init, &a, stderr)
    else if (std.mem.eql(u8, command, "info"))
        info(init, &a, stdout)
    else if (std.mem.eql(u8, command, "search"))
        search(init, &a, stdout, stderr)
    else if (std.mem.eql(u8, command, "dump"))
        dump(init, &a, stdout)
    else {
        try stderr.print("zchem index: unknown command '{s}'\n\n", .{command});
        try stderr.writeAll(usage_text);
        return 1;
    };
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn build(init: std.process.Init, a: *Args, stderr: *Io.Writer) !u8 {
    const io = init.io;
    var options: fpindex.BuildOptions = .{};
    var input: ?[]const u8 = null;
    var output: ?[]const u8 = null;
    var size_given = false;
    var radius_given = false;
    var quiet = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--type")) {
            const text = try a.value(arg);
            options.spec.kind = std.meta.stringToEnum(fpindex.Kind, text) orelse
                return a.fail("unknown fingerprint type '{s}'", .{text});
        } else if (std.mem.eql(u8, arg, "--radius")) {
            options.spec.radius = try a.int(u8, arg);
            radius_given = true;
        } else if (std.mem.eql(u8, arg, "--size")) {
            options.spec.n_bits = try a.int(u32, arg);
            size_given = true;
        } else if (std.mem.eql(u8, arg, "--features")) {
            options.spec.features = true;
        } else if (std.mem.eql(u8, arg, "--chirality")) {
            options.spec.chirality = true;
        } else if (std.mem.eql(u8, arg, "--no-count-simulation")) {
            options.spec.count_simulation = false;
        } else if (std.mem.eql(u8, arg, "--no-smiles")) {
            options.store_smiles = false;
        } else if (std.mem.eql(u8, arg, "--quiet")) {
            quiet = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            options.threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            options.parse.smiles_dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input != null) return a.fail("more than one input file", .{});
            input = arg;
        }
    }
    const out_path = output orelse return a.fail("missing -o FILE.zfp", .{});
    if (options.spec.kind == .maccs) {
        if (size_given and options.spec.n_bits != zchem.fingerprint.maccs.bit_count) return a.fail("MACCS keys have 167 bits", .{});
        options.spec.n_bits = zchem.fingerprint.maccs.bit_count;
    }
    if (radius_given and options.spec.kind != .morgan) return a.fail("--radius applies to morgan only", .{});
    const simulated = options.spec.count_simulation and (options.spec.kind == .atompair or options.spec.kind == .torsion);
    if (simulated and !zchem.fingerprint.validFoldSize(options.spec.n_bits, &zchem.fingerprint.default_count_bounds)) {
        return a.fail("--size must be at least {d} for {t} fingerprints with count simulation", .{ zchem.fingerprint.default_count_bounds.len + 1, options.spec.kind });
    }
    options.spec = options.spec.normalized() catch
        return a.fail("these options do not apply to {t} fingerprints (or the size is not 1 to {d})", .{ options.spec.kind, fpindex.Spec.max_bits });

    const gpa = init.gpa;
    // The index replaces whatever its path names, and so do the files
    // written while building: none of them may be the input.
    if (input) |p| if (!std.mem.eql(u8, p, "-")) {
        const cli_common = @import("cli_common.zig");
        if (cli_common.sameFile(io, p, out_path)) {
            try cli_common.reportSameFile(stderr, "index build", out_path);
            return 1;
        }
        for (fpindex.temporary_suffixes) |suffix| {
            const temporary = try std.mem.concat(gpa, u8, &.{ out_path, suffix });
            defer gpa.free(temporary);
            if (cli_common.sameFile(io, p, temporary)) {
                return a.fail("the input file '{s}' is '{s}', a file written while '{s}' is built; writing it would destroy the input", .{ p, temporary, out_path });
            }
        }
    };
    var file: Io.File = .stdin();
    var close_file = false;
    if (input) |p| if (!std.mem.eql(u8, p, "-")) {
        file = @import("cli_common.zig").openInput(io, p) catch |err| return a.fail("cannot open '{s}': {t}", .{ p, err });
        close_file = true;
    };
    defer if (close_file) file.close(io);
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var reader = file.readerStreaming(io, read_buffer);

    const start = Io.Clock.Timestamp.now(io, .awake);
    var report: fpindex.BuildReport = .{};
    fpindex.build(gpa, io, &reader.interface, Io.Dir.cwd(), out_path, options, stderr, &report) catch |err| switch (err) {
        error.StreamTooLong => return a.fail("line {d} is too long", .{report.lines + 1}),
        else => return a.fail("cannot build '{s}': {t}", .{ out_path, err }),
    };
    const seconds = secondsSince(io, start);
    if (!quiet) try stderr.print("zchem index build: {d} lines, {d} entries, {d} failed, {d} blank; {d:.2} s ({d:.0} lines/s)\n", .{
        report.lines,                                                report.entries, report.failed, report.blank, seconds,
        @as(f64, @floatFromInt(report.lines)) / @max(seconds, 1e-9),
    });
    return if (report.failed > 0) 2 else 0;
}

fn secondsSince(io: Io, start: Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io).raw.nanoseconds)) / 1e9;
}

fn openIndex(io: Io, a: *Args, path: ?[]const u8) !fpindex.Index {
    const p = path orelse return a.fail("missing index file", .{});
    return fpindex.Index.open(io, Io.Dir.cwd(), p) catch |err| a.fail("cannot open '{s}': {t}", .{ p, err });
}

fn info(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    var path: ?[]const u8 = null;
    var verify = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--verify")) {
            verify = true;
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else path = arg;
    }
    var index = try openIndex(init.io, a, path);
    defer index.close();
    const h = index.header;
    try out.print("format\t{s} version {d}\n", .{ &h.magic, h.version });
    try out.print("fingerprint\t{f}\n", .{index.spec});
    try out.print("entries\t{d}\n", .{index.count});
    try out.print("smiles\t{s}\n", .{if (index.smiles != null) "stored" else "not stored"});
    if (index.smiles != null) try out.print("smiles_dialect\t{t}\n", .{index.smiles_dialect});
    try out.print("file_size\t{d}\n", .{h.file_size});
    var min: ?usize = null;
    var max: usize = 0;
    var sum: f64 = 0;
    for (0..@as(usize, index.spec.n_bits) + 1) |p| {
        const r = index.bin(p);
        if (r[0] == r[1]) continue;
        if (min == null) min = p;
        max = p;
        sum += @as(f64, @floatFromInt(p)) * @as(f64, @floatFromInt(r[1] - r[0]));
    }
    if (min) |m| try out.print("popcount\tmin {d} max {d} mean {d:.2}\n", .{ m, max, sum / @as(f64, @floatFromInt(index.count)) });
    if (verify) {
        index.verify() catch return a.fail("verification failed: the fingerprints do not match their popcount table", .{});
        try out.writeAll("verify\tok\n");
    }
    return 0;
}

fn dump(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    if (a.args.len != 1) return a.fail("needs exactly one index file", .{});
    var index = try openIndex(init.io, a, a.args[0]);
    defer index.close();
    for (0..index.count) |i| {
        try out.print("{d}\t{s}\t", .{ index.line(i), index.id(i) });
        try zchem.fingerprint.writeHex(out, index.fingerprintAt(i), index.spec.n_bits);
        try out.writeByte('\n');
    }
    return 0;
}

const Search = struct {
    io: Io,
    gpa: Allocator,
    index: *const fpindex.Index,
    generator: *const fpindex.Generator,
    pool: *parallel.Pool,
    options: fpindex.SearchOptions,
    dialect: zchem.smiles_parser.Dialect,
    with_smiles: bool,
    out: *Io.Writer,
    log: *Io.Writer,
    failures: usize = 0,

    fn writeHit(self: *Search, query: QueryLine, entry: u32, score: ?f64) !void {
        const index = self.index;
        try self.out.print("{d}\t{s}\t{d}\t{s}", .{ query.number, query.id, index.line(entry), index.id(entry) });
        if (score) |s| try self.out.print("\t{d}", .{s});
        if (self.with_smiles) try self.out.print("\t{s}", .{index.smilesAt(entry) orelse ""});
        try self.out.writeByte('\n');
    }
};

const QueryLine = struct {
    number: usize,
    smiles: []const u8,
    id: []const u8,

    fn split(number: usize, raw: []const u8) QueryLine {
        const text = std.mem.trimEnd(u8, raw, "\r");
        const parts = zchem.cxsmiles.split(text);
        const end = if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
        const id = std.mem.trim(u8, text[end..], " \t");
        return .{ .number = number, .smiles = text[0..end], .id = if (id.len > 0) id else text[0..end] };
    }
};

/// A query's fingerprint, or why there is none.
const QueryFp = struct {
    words: []u64,
    err: ?anyerror = null,
    diag: zchem.Diagnostic = .{},
};

const QueryJob = struct {
    generator: *const fpindex.Generator,
    lines: []const QueryLine,
    fps: []QueryFp,
    dialect: zchem.smiles_parser.Dialect,

    fn run(job: *const QueryJob, worker: *parallel.Worker, i: usize) void {
        const q = &job.fps[i];
        q.err = null;
        var m = zchem.parseSmiles(worker.scratch(), job.lines[i].smiles, .{
            .smiles_dialect = job.dialect,
            .diagnostic = &q.diag,
        }) catch |err| {
            q.err = err;
            return;
        };
        job.generator.compute(worker.scratch(), &m, q.words) catch |err| {
            q.err = err;
        };
    }
};

fn search(init: std.process.Init, a: *Args, out: *Io.Writer, stderr: *Io.Writer) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    var path: ?[]const u8 = null;
    var query_text: ?[]const u8 = null;
    var queries_path: ?[]const u8 = null;
    var threshold: ?f64 = null;
    var k: ?usize = null;
    var metric_name: []const u8 = "tanimoto";
    var alpha: f64 = 0.5;
    var beta: f64 = 0.5;
    var weights_given = false;
    var threads: usize = 1;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var with_smiles = false;
    var substructure = false;
    var timing = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--query")) {
            query_text = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--queries")) {
            queries_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--threshold")) {
            threshold = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--k")) {
            k = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--metric")) {
            metric_name = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            alpha = try a.float(arg);
            weights_given = true;
        } else if (std.mem.eql(u8, arg, "--beta")) {
            beta = try a.float(arg);
            weights_given = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (std.mem.eql(u8, arg, "--smiles")) {
            with_smiles = true;
        } else if (std.mem.eql(u8, arg, "--substructure")) {
            substructure = true;
        } else if (std.mem.eql(u8, arg, "--timing")) {
            timing = true;
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (path != null) return a.fail("more than one index file", .{});
            path = arg;
        }
    }
    if ((query_text == null) == (queries_path == null)) return a.fail("needs --query SMILES or --queries FILE", .{});
    const metric: fpindex.Metric = if (std.mem.eql(u8, metric_name, "tanimoto"))
        .tanimoto
    else if (std.mem.eql(u8, metric_name, "dice"))
        .dice
    else if (std.mem.eql(u8, metric_name, "tversky"))
        .{ .tversky = .{ .alpha = alpha, .beta = beta } }
    else
        return a.fail("unknown metric '{s}' (tanimoto, dice or tversky)", .{metric_name});
    if (weights_given and metric != .tversky) return a.fail("--alpha and --beta need --metric tversky", .{});
    if (!(alpha >= 0 and alpha <= 1 and beta >= 0 and beta <= 1)) return a.fail("Tversky weights must be between 0 and 1", .{});
    if (threshold) |t| if (!(t >= 0 and t <= 1)) return a.fail("the threshold must be between 0 and 1", .{});
    if (substructure and (threshold != null or k != null or weights_given)) {
        return a.fail("--substructure takes no --threshold, --k or --metric", .{});
    }

    var index = try openIndex(io, a, path);
    defer index.close();
    var generator = fpindex.Generator.init(gpa, index.spec) catch |err| return a.fail("cannot compute {f}: {t}", .{ index.spec, err });
    defer generator.deinit();
    var pool = try parallel.Pool.init(gpa, io, threads);
    defer pool.deinit();
    var s: Search = .{
        .io = io,
        .gpa = gpa,
        .index = &index,
        .generator = &generator,
        .pool = &pool,
        .options = .{ .metric = metric, .threshold = threshold orelse if (k != null) 0 else 0.7, .k = k },
        .dialect = dialect,
        .with_smiles = with_smiles,
        .out = out,
        .log = stderr,
    };
    if (substructure and index.spec.kind != .pattern) return a.fail("--substructure needs an index of pattern fingerprints", .{});
    if (substructure and index.smiles == null) return a.fail("--substructure needs an index with the SMILES", .{});

    // The queries file is opened before the header is written: nothing on
    // standard output when it cannot be.
    var file: Io.File = .stdin();
    var close_file = false;
    if (query_text == null) {
        const p = queries_path.?;
        if (!std.mem.eql(u8, p, "-")) {
            file = @import("cli_common.zig").openInput(io, p) catch |err| return a.fail("cannot open '{s}': {t}", .{ p, err });
            close_file = true;
        }
    }
    defer if (close_file) file.close(io);
    try out.writeAll(if (substructure) "query\tquery_id\ttarget\ttarget_id" else "query\tquery_id\ttarget\ttarget_id\tscore");
    try out.writeAll(if (with_smiles) "\tsmiles\n" else "\n");
    const start = Io.Clock.Timestamp.now(io, .awake);
    var n_queries: usize = 0;
    if (query_text) |text| {
        n_queries = 1;
        const q: QueryLine = .split(1, text);
        if (substructure) try substructureQuery(&s, q) else try singleQuery(&s, q);
    } else {
        const read_buffer = try gpa.alloc(u8, 1024 * 1024);
        defer gpa.free(read_buffer);
        var reader = file.readerStreaming(io, read_buffer);
        n_queries = manyQueries(&s, &reader.interface, substructure) catch |err| switch (err) {
            error.StreamTooLong => return a.fail("a query line is too long", .{}),
            else => return err,
        };
    }
    if (timing) {
        const seconds = secondsSince(io, start);
        try stderr.print("zchem index search: {d} queries in {d:.3} s ({d:.1} queries/s)\n", .{
            n_queries, seconds, @as(f64, @floatFromInt(n_queries)) / @max(seconds, 1e-9),
        });
    }
    return if (s.failures > 0) 2 else 0;
}

fn reportQuery(s: *Search, q: QueryLine, err: anyerror, diag: zchem.Diagnostic) !void {
    s.failures += 1;
    try s.log.print("query {d}: {t}", .{ q.number, err });
    if (diag.pos) |pos| try s.log.print(" at position {d}", .{pos + 1});
    if (diag.message.len > 0) try s.log.print(": {s}", .{diag.message});
    try s.log.print(": {s}\n", .{q.smiles});
}

fn singleQuery(s: *Search, q: QueryLine) !void {
    const words = try s.gpa.alloc(u64, s.index.words);
    defer s.gpa.free(words);
    var fp: QueryFp = .{ .words = words };
    const job: QueryJob = .{ .generator = s.generator, .lines = (&q)[0..1], .fps = (&fp)[0..1], .dialect = s.dialect };
    s.pool.forEach(1, .{}, &job, QueryJob.run);
    if (fp.err) |err| return reportQuery(s, q, err, fp.diag);
    const hits = try fpindex.searchParallel(s.index, s.pool, s.gpa, words, s.options);
    defer s.gpa.free(hits);
    for (hits) |h| try s.writeHit(q, h.entry, h.score);
}

fn substructureQuery(s: *Search, q: QueryLine) !void {
    var diag: zchem.Diagnostic = .{};
    var query = zchem.parseSmarts(s.gpa, q.smiles, .{ .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return reportQuery(s, q, err, diag),
    };
    defer query.deinit();
    const result = try fpindex.substructure(s.index, s.pool, s.gpa, s.generator, &query, .{});
    defer s.gpa.free(result.entries);
    for (result.entries) |e| try s.writeHit(q, e, null);
}

/// Queries from `reader`, a chunk at a time: fingerprints and searches on
/// the workers (one query per worker), hits written in query order.
fn manyQueries(s: *Search, reader: *Io.Reader, substructure: bool) !usize {
    const gpa = s.gpa;
    var chunks: parallel.LineChunks = .init(gpa, reader, .{ .max_lines = @max(1024, 128 * s.pool.threadCount()) });
    defer chunks.deinit();
    var lines: std.ArrayList(QueryLine) = .empty;
    defer lines.deinit(gpa);
    var fps: std.ArrayList(QueryFp) = .empty;
    defer fps.deinit(gpa);
    var words: std.ArrayList(u64) = .empty;
    defer words.deinit(gpa);
    var query_words: std.ArrayList([]const u64) = .empty;
    defer query_words.deinit(gpa);
    var results: std.ArrayList(parallel.Result([]fpindex.Hit)) = .empty;
    defer results.deinit(gpa);
    var n: usize = 0;
    while (true) {
        const chunk = try chunks.next();
        if (chunk.len == 0) break;
        lines.clearRetainingCapacity();
        for (chunk) |l| {
            const q: QueryLine = .split(l.number, l.text);
            if (std.mem.trim(u8, q.smiles, " \t").len == 0) continue;
            try lines.append(gpa, q);
        }
        n += lines.items.len;
        if (substructure) {
            for (lines.items) |q| try substructureQuery(s, q);
            continue;
        }
        const w = s.index.words;
        try words.resize(gpa, lines.items.len * w);
        try fps.resize(gpa, lines.items.len);
        for (fps.items, 0..) |*f, i| f.* = .{ .words = words.items[i * w ..][0..w] };
        const job: QueryJob = .{ .generator = s.generator, .lines = lines.items, .fps = fps.items, .dialect = s.dialect };
        s.pool.forEach(lines.items.len, .{}, &job, QueryJob.run);

        // Search the queries that have a fingerprint.
        query_words.clearRetainingCapacity();
        for (fps.items) |f| if (f.err == null) try query_words.append(gpa, f.words);
        try results.resize(gpa, query_words.items.len);
        fpindex.searchMany(s.index, s.pool, query_words.items, s.options, results.items);
        defer s.pool.reset();
        var r: usize = 0;
        for (lines.items, fps.items) |q, f| {
            if (f.err) |err| {
                try reportQuery(s, q, err, f.diag);
                continue;
            }
            const hits = switch (results.items[r]) {
                .ok => |hits| hits,
                .err => |err| return err,
            };
            r += 1;
            for (hits) |h| try s.writeHit(q, h.entry, h.score);
        }
    }
    return n;
}
