//! `zchem scaffold-tree`, `zchem rings` and `zchem ifg`: scaffold trees, ring
//! analysis and functional groups from the command line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const scaffold_tree = zchem.scaffold_tree;
const Runner = @import("cli_batch.zig").Runner;

pub const usage_text =
    \\Usage:
    \\  zchem scaffold-tree [--tree] [--rule7] [--smiles-dialect D] [--threads N] [FILE.smi]
    \\  zchem rings [--pucker] [--smiles-dialect D] [--threads N] [FILE]
    \\  zchem ifg [--table] [--smiles-dialect D] [--threads N] [FILE.smi]
    \\
    \\Input is one SMILES per line, the text after it is the name ("-" or no
    \\file: standard input). Lines that do not parse are reported on standard
    \\error and left out (exit status 2). --threads N processes the molecules
    \\on N threads (0: one per CPU; default 1); the output is the same for
    \\any N.
    \\
    \\scaffold-tree writes one line per molecule with a ring, tab-separated:
    \\name, number of levels, the scaffolds from the molecule's Murcko scaffold
    \\down to a single ring (space-separated canonical SMILES) and the rule that
    \\chose each step (space-separated: last, or the number of the rule of
    \\Schuffenhauer et al. 2007). With --tree it writes the scaffold tree of
    \\the whole file instead: one line per scaffold with id, parent id (-1 for
    \\a single ring), number of rings, the rule that chose the parent, the
    \\number of molecules whose chain contains it, the number whose scaffold
    \\it is, and its SMILES. --rule7 applies the paper's rule 7, which
    \\ScaffoldGraph leaves out.
    \\
    \\rings writes one line per ring system: molecule name, system number,
    \\number of rings, kind (monocyclic, spiro, fused, fused-spiro, bridged),
    \\atoms, ring-fusion atoms, ring-fusion bonds, largest ring, aromatic
    \\(every ring), heteroaromatic (an aromatic ring with a hetero atom),
    \\hetero atoms and the SMILES of the system. With --pucker the input is an
    \\SD file with 3D coordinates and the output one line per ring: molecule
    \\name, ring number, size, Cremer-Pople amplitude Q, theta (6-rings, else
    \\-), phi, q2, phi2 (angles in degrees, amplitudes in angstrom), plane RMS
    \\deviation, conformation and its notation.
    \\
    \\ifg writes one line per functional group (Ertl 2017): molecule name,
    \\the atom indices (space-separated), the atoms as SMILES and the group
    \\with its carbon environment ("type"). With --table the groups of the
    \\whole file are counted instead: type, atoms, number of occurrences, sorted
    \\by count.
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

    fn threads(self: *Args, option: []const u8) Error!usize {
        const text = try self.value(option);
        return std.fmt.parseInt(usize, text, 10) catch self.fail("invalid number of threads '{s}'", .{text});
    }

    fn dialect(self: *Args, option: []const u8) Error!zchem.smiles_parser.Dialect {
        const text = try self.value(option);
        return std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
            self.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
    }
};

fn helpRequested(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) return true;
    return false;
}

fn readInput(init: std.process.Init, path: ?[]const u8, a: *Args) ![]u8 {
    const io = init.io;
    if (path) |p| if (!std.mem.eql(u8, p, "-")) {
        return Io.Dir.cwd().readFileAlloc(io, p, init.gpa, .unlimited) catch |err|
            return a.fail("cannot read '{s}': {t}", .{ p, err });
    };
    var buf: [64 * 1024]u8 = undefined;
    var reader = Io.File.stdin().readerStreaming(io, &buf);
    return reader.interface.allocRemaining(init.gpa, .unlimited);
}

/// One molecule of the input: `number` counts molecules from 1, leaving
/// out blank lines and `#` comments (the name of a molecule without one);
/// `line_no` is its line in the file (for messages).
const Line = struct { smiles: []const u8, name: []const u8, number: usize = 0, line_no: usize = 0 };

fn splitLine(raw: []const u8) ?Line {
    const line = std.mem.trim(u8, raw, " \t\r");
    if (line.len == 0 or line[0] == '#') return null;
    // The SMILES with its CXSMILES block, as every line command reads it.
    const end = @import("cli_dataset_util.zig").moleculeEnd(line);
    return .{ .smiles = line[0..end], .name = std.mem.trim(u8, line[end..], " \t") };
}

/// The molecules of `text`, numbered; a pre-pass, so that the numbers are
/// known before the molecules go to the threads.
fn collectLines(gpa: Allocator, text: []const u8) ![]Line {
    var list: std.ArrayList(Line) = .empty;
    errdefer list.deinit(gpa);
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        var line = splitLine(raw) orelse continue;
        line.number = list.items.len + 1;
        line.line_no = line_no;
        try list.append(gpa, line);
    }
    return list.toOwnedSlice(gpa);
}

fn parseLine(allocator: Allocator, line: Line, dialect: zchem.smiles_parser.Dialect, log: *Io.Writer) !?zchem.Mol {
    return zchem.parseSmiles(allocator, line.smiles, .{ .smiles_dialect = dialect }) catch |err| {
        try log.print("line {d}: {t}: {s}\n", .{ line.line_no, err, line.smiles });
        return null;
    };
}

/// The name column: the name given, or the line number.
fn writeName(out: *Io.Writer, name: []const u8, number: usize) !void {
    if (name.len > 0) try out.writeAll(name) else try out.print("{d}", .{number});
}

pub fn run(init: std.process.Init, command: []const u8, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (helpRequested(args)) {
        try stdout.writeAll(usage_text);
        return 0;
    }
    var a: Args = .{ .args = args, .stderr = stderr, .command = command };
    const result = if (std.mem.eql(u8, command, "scaffold-tree"))
        scaffoldTreeCommand(init, &a, stdout)
    else if (std.mem.eql(u8, command, "rings"))
        ringsCommand(init, &a, stdout)
    else
        ifgCommand(init, &a, stdout);
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn ruleCode(rule: scaffold_tree.Rule) []const u8 {
    return switch (rule) {
        .none => "-",
        .last_remaining => "last",
        else => scaffold_tree.Rule.name(rule)["original rule ".len..],
    };
}

const TreeJob = struct {
    lines: []const Line,
    options: scaffold_tree.Options,
    dialect: zchem.smiles_parser.Dialect,
    /// `--tree`: the chain of each molecule, folded into `whole` in input
    /// order by `after`.
    whole: ?*scaffold_tree.ScaffoldTree,
    chains: []?[]scaffold_tree.Scaffold,

    fn body(job: *const TreeJob, worker: *zchem.parallel.Worker, i: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        const line = job.lines[i];
        const scratch = worker.scratch();
        var mol = (try parseLine(scratch, line, job.dialect, log)) orelse return false;
        const chain = scaffold_tree.treeWith(scratch, &mol, job.options) catch |err| {
            try log.print("line {d}: {t}: {s}\n", .{ line.line_no, err, line.smiles });
            return false;
        };
        if (job.whole != null) {
            // A chain for the tree lives until `after` has added it; the
            // tree needs its texts, ring counts and rules only.
            const keep = worker.allocator();
            const kept = try keep.alloc(scaffold_tree.Scaffold, chain.len);
            for (kept, chain) |*k, c| k.* = .{
                .mol = zchem.Mol.init(keep),
                .smiles = try keep.dupe(u8, c.smiles),
                .n_rings = c.n_rings,
                .rule = c.rule,
            };
            job.chains[i] = kept;
            return true;
        }
        if (chain.len == 0) return true;
        try writeName(out, line.name, line.number);
        try out.print("\t{d}\t", .{chain.len});
        for (chain, 0..) |s, k| {
            if (k > 0) try out.writeByte(' ');
            try out.writeAll(s.smiles);
        }
        try out.writeByte('\t');
        if (chain.len == 1) try out.writeByte('-');
        for (chain[1..], 0..) |s, k| {
            if (k > 0) try out.writeByte(' ');
            try out.writeAll(ruleCode(s.rule));
        }
        try out.writeByte('\n');
        return true;
    }

    pub fn after(job: *const TreeJob, i: usize) !void {
        const whole = job.whole orelse return;
        if (job.chains[i]) |chain| _ = try whole.addChain(chain);
        job.chains[i] = null;
    }
};

fn scaffoldTreeCommand(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var path: ?[]const u8 = null;
    var tree_mode = false;
    var options: scaffold_tree.Options = .{};
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var threads: usize = 1;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--tree")) {
            tree_mode = true;
        } else if (std.mem.eql(u8, arg, "--rule7")) {
            options.rule7 = true;
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.threads(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            path = arg;
        }
    }
    const text = try readInput(init, path, a);
    defer gpa.free(text);
    const lines = try collectLines(gpa, text);
    defer gpa.free(lines);

    var whole = scaffold_tree.ScaffoldTree.init(gpa, options);
    defer whole.deinit();
    const chains = try gpa.alloc(?[]scaffold_tree.Scaffold, if (tree_mode) lines.len else 0);
    defer gpa.free(chains);
    @memset(chains, null);
    var runner = try Runner.init(gpa, init.io, threads);
    defer runner.deinit();
    const job: TreeJob = .{
        .lines = lines,
        .options = options,
        .dialect = dialect,
        .whole = if (tree_mode) &whole else null,
        .chains = chains,
    };
    const failures = try runner.run(lines.len, out, a.stderr, &job, TreeJob.body);
    if (tree_mode) {
        try out.writeAll("id\tparent\trings\trule\tmolecules\tdirect\tsmiles\n");
        for (whole.nodes.items, 0..) |n, i| {
            const parent: i64 = if (n.parent) |p| p else -1;
            try out.print("{d}\t{d}\t{d}\t{s}\t{d}\t{d}\t{s}\n", .{ i, parent, n.n_rings, ruleCode(n.rule), n.n_molecules, n.n_direct, n.smiles });
        }
    }
    return if (failures > 0) 2 else 0;
}

fn isSdPath(path: ?[]const u8) bool {
    const p = path orelse return false;
    return std.ascii.endsWithIgnoreCase(p, ".sdf") or std.ascii.endsWithIgnoreCase(p, ".sd") or
        std.ascii.endsWithIgnoreCase(p, ".mol");
}

fn writeAtomList(out: *Io.Writer, atoms: []const zchem.AtomIdx) !void {
    for (atoms, 0..) |x, i| {
        if (i > 0) try out.writeByte(' ');
        try out.print("{d}", .{x});
    }
}

fn writeOptional(out: *Io.Writer, value: ?f64, comptime fmt: []const u8) !void {
    if (value) |v| try out.print(fmt, .{v}) else try out.writeByte('-');
}

fn ringsCommand(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var path: ?[]const u8 = null;
    var with_pucker = false;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var threads: usize = 1;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--pucker")) {
            with_pucker = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.threads(arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            path = arg;
        }
    }
    // Written once the input is open: nothing on standard output when it
    // cannot be.
    const header = if (with_pucker)
        "name\tring\tsize\tatoms\tQ\ttheta\tphi\tq2\tphi2\trms\tconformation\tnotation\n"
    else
        "name\tsystem\trings\tkind\tatoms\tfusion_atoms\tfusion_bonds\tlargest_ring\taromatic\theteroaromatic\thetero_atoms\tsmiles\n";
    var failures: usize = 0;
    var runner = try Runner.init(gpa, io, threads);
    defer runner.deinit();

    if (with_pucker or isSdPath(path)) {
        var file: Io.File = .stdin();
        var close_file = false;
        if (path) |p| if (!std.mem.eql(u8, p, "-")) {
            file = @import("cli_common.zig").openInput(io, p) catch |err| return a.fail("cannot open '{s}': {t}", .{ p, err });
            close_file = true;
        };
        defer if (close_file) file.close(io);
        try out.writeAll(header);
        const buffer = try gpa.alloc(u8, 1024 * 1024);
        defer gpa.free(buffer);
        var reader = file.readerStreaming(io, buffer);
        var sd = zchem.SdfReader.init(gpa, &reader.interface, .{});
        defer sd.deinit();
        // Records are read ahead a chunk at a time on this thread, then
        // analysed on the workers.
        var records: std.ArrayList(RingRecord) = .empty;
        defer {
            freeRecords(&records);
            records.deinit(gpa);
        }
        var number: usize = 0;
        var at_end = false;
        while (!at_end) {
            var read_error: ?anyerror = null;
            fill: while (records.items.len < runner.chunkSize()) {
                const record = sd.next() catch |err| switch (err) {
                    error.ReadFailed, error.StreamTooLong => {
                        read_error = err;
                        at_end = true;
                        break :fill;
                    },
                    else => {
                        number += 1;
                        try records.append(gpa, .{ .record = null, .err = err, .number = number });
                        continue :fill;
                    },
                } orelse {
                    at_end = true;
                    break :fill;
                };
                number += 1;
                records.append(gpa, .{ .record = record, .number = number }) catch |err| {
                    var r = record;
                    r.deinit();
                    return err;
                };
            }
            const job: RingsJob = .{ .records = records.items, .sd = true, .with_pucker = with_pucker, .dialect = dialect };
            failures += try runner.run(records.items.len, out, a.stderr, &job, RingsJob.body);
            freeRecords(&records);
            if (read_error) |err| return a.fail("cannot read the file: {t}", .{err});
        }
        return if (failures > 0) 2 else 0;
    }

    const text = try readInput(init, path, a);
    defer gpa.free(text);
    try out.writeAll(header);
    const lines = try collectLines(gpa, text);
    defer gpa.free(lines);
    const job: RingsJob = .{ .lines = lines, .with_pucker = false, .dialect = dialect };
    failures += try runner.run(lines.len, out, a.stderr, &job, RingsJob.body);
    return if (failures > 0) 2 else 0;
}

const RingRecord = struct {
    record: ?zchem.SdfRecord,
    /// Why the record could not be read.
    err: ?anyerror = null,
    number: usize,
};

fn freeRecords(records: *std.ArrayList(RingRecord)) void {
    for (records.items) |*r| if (r.record) |*rec| rec.deinit();
    records.clearRetainingCapacity();
}

const RingsJob = struct {
    /// SMILES input.
    lines: []const Line = &.{},
    /// SD input: `records` instead of `lines`.
    sd: bool = false,
    records: []RingRecord = &.{},
    with_pucker: bool,
    dialect: zchem.smiles_parser.Dialect,

    fn body(job: *const RingsJob, worker: *zchem.parallel.Worker, i: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        var failures: usize = 0;
        if (job.sd) {
            const r = &job.records[i];
            if (r.err) |err| {
                try log.print("record {d}: {t}\n", .{ r.number, err });
                return false;
            }
            const record = &r.record.?;
            try ringRows(worker.scratch(), out, log, &record.mol, record.name, r.number, .{ .unit = "record", .number = r.number }, job.with_pucker, &failures);
            return failures == 0;
        }
        const line = job.lines[i];
        var mol = (try parseLine(worker.scratch(), line, job.dialect, log)) orelse return false;
        try ringRows(worker.scratch(), out, log, &mol, line.name, line.number, .{ .unit = "line", .number = line.line_no }, false, &failures);
        return failures == 0;
    }
};

/// Where a molecule came from, for messages: "line" or "record" and its
/// number.
const Origin = struct { unit: []const u8, number: usize };

fn ringRows(gpa: Allocator, out: *Io.Writer, stderr: *Io.Writer, mol: *zchem.Mol, name: []const u8, number: usize, origin: Origin, with_pucker: bool, failures: *usize) !void {
    const ra = zchem.ring_analysis;
    if (with_pucker) {
        const coords = mol.coords orelse {
            failures.* += 1;
            try stderr.print("{s} {d}: no coordinates\n", .{ origin.unit, origin.number });
            return;
        };
        if (!mol.coords_3d) {
            failures.* += 1;
            try stderr.print("{s} {d}: the coordinates are 2D\n", .{ origin.unit, origin.number });
            return;
        }
        const info = try mol.ringInfo();
        for (info.atom_rings, 0..) |ring, ri| {
            const p = ra.pucker(coords, ring) catch continue;
            try writeName(out, name, number);
            try out.print("\t{d}\t{d}\t", .{ ri, ring.len });
            try writeAtomList(out, ring);
            try out.print("\t{d:.4}\t", .{p.q_total});
            try writeOptional(out, p.theta, "{d:.2}");
            try out.writeByte('\t');
            try writeOptional(out, p.phi, "{d:.2}");
            try out.writeByte('\t');
            const m2 = p.mode(2);
            try writeOptional(out, if (m2) |m| m.q else null, "{d:.4}");
            try out.writeByte('\t');
            try writeOptional(out, if (m2) |m| m.phi else null, "{d:.2}");
            try out.print("\t{d:.4}\t{s}\t{s}\n", .{ p.plane_rms, p.label.kind.name(), p.label.notation() });
        }
        return;
    }
    const systems = try ra.ringSystems(gpa, mol);
    defer ra.freeRingSystems(gpa, systems);
    for (systems, 0..) |s, i| {
        const text = ra.systemSmiles(gpa, mol, s, .{}) catch |err| {
            failures.* += 1;
            try stderr.print("{s} {d}: {t}\n", .{ origin.unit, origin.number, err });
            continue;
        };
        defer gpa.free(text);
        try writeName(out, name, number);
        try out.print("\t{d}\t{d}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{s}\n", .{
            i,
            s.rings.len,
            s.kind.name(),
            s.atoms.len,
            s.n_fusion_atoms,
            s.n_fusion_bonds,
            s.largest_ring,
            @intFromBool(s.aromatic),
            @intFromBool(s.heteroaromatic),
            s.n_hetero_atoms,
            text,
        });
    }
}

const IfgJob = struct {
    lines: []const Line,
    dialect: zchem.smiles_parser.Dialect,
    finder: *const zchem.functional_groups.Finder,
    /// `--table`: the groups of each molecule, counted in input order by
    /// `after`.
    table: ?*zchem.functional_groups.Table,
    groups: []?[]zchem.functional_groups.Group,

    fn body(job: *const IfgJob, worker: *zchem.parallel.Worker, i: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        const line = job.lines[i];
        var mol = (try parseLine(worker.scratch(), line, job.dialect, log)) orelse return false;
        if (job.table != null) {
            job.groups[i] = try job.finder.identify(worker.allocator(), &mol);
            return true;
        }
        const groups = try job.finder.identify(worker.scratch(), &mol);
        for (groups) |g| {
            try writeName(out, line.name, line.number);
            try out.writeByte('\t');
            try writeAtomList(out, g.atoms);
            try out.print("\t{s}\t{s}\n", .{ g.atoms_smiles, g.type });
        }
        return true;
    }

    pub fn after(job: *const IfgJob, i: usize) !void {
        const table = job.table orelse return;
        if (job.groups[i]) |groups| try table.add(groups);
        job.groups[i] = null;
    }
};

fn ifgCommand(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var path: ?[]const u8 = null;
    var table_mode = false;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var threads: usize = 1;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--table")) {
            table_mode = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.threads(arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            dialect = try a.dialect(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            path = arg;
        }
    }
    const text = try readInput(init, path, a);
    defer gpa.free(text);
    var finder = try zchem.functional_groups.Finder.init(gpa);
    defer finder.deinit();
    var table = zchem.functional_groups.Table.init(gpa);
    defer table.deinit();
    const lines = try collectLines(gpa, text);
    defer gpa.free(lines);
    const groups = try gpa.alloc(?[]zchem.functional_groups.Group, if (table_mode) lines.len else 0);
    defer gpa.free(groups);
    @memset(groups, null);
    var runner = try Runner.init(gpa, init.io, threads);
    defer runner.deinit();
    const job: IfgJob = .{
        .lines = lines,
        .dialect = dialect,
        .finder = &finder,
        .table = if (table_mode) &table else null,
        .groups = groups,
    };
    const failures = try runner.run(lines.len, out, a.stderr, &job, IfgJob.body);
    if (table_mode) {
        const rows = try table.sorted(gpa);
        defer gpa.free(rows);
        try out.writeAll("type\tatoms\tcount\tmolecules\n");
        for (rows) |r| try out.print("{s}\t{s}\t{d}\t{d}\n", .{ r.type, r.atoms_smiles, r.count, r.n_molecules });
    }
    return if (failures > 0) 2 else 0;
}
