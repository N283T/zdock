//! `zchem conformers`, `zchem torsion-scan` and `zchem rotor-search`:
//! analysis and generation of conformers on the command line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const conformers = zchem.conformers;
const parallel = zchem.parallel;
const cli_common = @import("cli_common.zig");

pub const usage_text =
    \\Usage:
    \\  zchem conformers cluster FILE.sdf [options]
    \\  zchem conformers boltzmann FILE.sdf [options]
    \\  zchem conformers constrain FILE.sdf [options]
    \\  zchem torsion-scan --atoms I,J,K,L [options] FILE.sdf
    \\  zchem rotor-search [options] FILE.smi
    \\
    \\conformers reads an SD file whose consecutive records with the same
    \\atoms and bonds are the conformers of one molecule (the output of
    \\zchem embed --conformers N --all, for example). The energy of a
    \\conformer is its ENERGY, MMFF_ENERGY or UFF_ENERGY field; one without
    \\is computed with --force-field. Energies are in kcal/mol.
    \\
    \\cluster writes a table (set, conformer, cluster, representative,
    \\energy, rel_energy; clusters and conformers from 1) after a header
    \\line. The representative of a cluster is its member of lowest energy.
    \\  --rms T             Butina clustering on the heavy-atom RMSD after
    \\                      superposition over the symmetries of the molecule
    \\                      (Angstrom, default 0.5)
    \\  --tfd T             Cluster on the torsion fingerprint deviation
    \\  --all-atoms         RMSD over hydrogens too
    \\  --no-symmetry       Atom i is compared with atom i only
    \\  -o, --output FILE   Write the representatives as an SD file, lowest
    \\                      energy first, with the fields CONFORMER, ENERGY,
    \\                      REL_ENERGY and CLUSTER
    \\
    \\boltzmann writes set, conformer, energy, rel_energy, weight and
    \\population (percent) per conformer.
    \\  --temperature K     Temperature (default 298.15)
    \\  --window E          Leave out conformers more than E kcal/mol above
    \\                      the lowest (before the weights are computed)
    \\  -o, --output FILE   Write the conformers kept as an SD file with a
    \\                      WEIGHT field
    \\
    \\Options for both:
    \\  --force-field NAME  uff, mmff94 (default) or mmff94s: energies of
    \\                      conformers without one
    \\  --threads N         Threads of the RMSD matrix (0: one per CPU;
    \\                      default 1)
    \\  --matrix FILE       (cluster) Write the distance matrix as lines
    \\                      set, i, j, value (i > j, from 1)
    \\
    \\constrain minimizes each record of an SD file with 3D coordinates and
    \\hydrogens with a force field to which constraints are added (RDKit's
    \\UFFAdd*Constraint and MMFFAdd*Constraint, 0-based atoms, Angstrom,
    \\degrees, kcal/mol) and writes record, energy_start, energy_end (with
    \\the constraints), unconstrained_end, quantity_start, quantity_end (of
    \\the first constraint: distance, angle, dihedral or displacement),
    \\converged, iterations and time_ms. Without --minimize it only
    \\evaluates the energy at the input coordinates.
    \\  --distance I,J,MIN,MAX,K       Energy 0.5 K d^2 outside MIN to MAX
    \\  --angle I,J,K,MIN,MAX,F        Energy F a^2 (degrees) outside
    \\  --torsion I,J,K,L,MIN,MAX,F    The same for a dihedral; the range
    \\                                  may wrap around 180
    \\  --position I,MAXDISP,K         Atom I within MAXDISP of its input
    \\                                  position
    \\  --fixed I[,I...]               Atoms the minimizer does not move
    \\  --relative                     Bounds are offsets from the input
    \\                                  value (distance, angle, torsion)
    \\  --minimize                     Minimize (dense BFGS; --lbfgs for
    \\                                  L-BFGS)
    \\  --max-iters N                  Iterations (default 2000)
    \\  -o, --output FILE              Write the minimized records
    \\
    \\torsion-scan turns the dihedral I-J-K-L (0-based atoms; J-K a bond
    \\outside rings) of each record of an SD file with 3D coordinates and
    \\hydrogens in steps, holds it with a torsion constraint and minimizes
    \\the rest of the molecule, each point from the geometry of the one
    \\before. It writes record, angle, achieved angle, energy, rel_energy
    \\and converged (energies in kcal/mol, without the constraint).
    \\  --atoms I,J,K,L     The four atoms (required)
    \\  --step D            Step in degrees (default 10)
    \\  --from A, --to B    Range of angles (default -180 to 180)
    \\  --force-field NAME  uff or mmff94 (default) or mmff94s
    \\  --force-constant K  Of the constraint, kcal/mol per degree^2 (100)
    \\  --lbfgs             Minimize with L-BFGS instead of dense BFGS
    \\  --restart           Start every point from the input geometry
    \\  --max-iters N       Iterations per point (default 2000)
    \\  -o, --output FILE   Write the geometries as an SD file (fields
    \\                      ANGLE and ENERGY)
    \\
    \\rotor-search reads one SMILES per line (text after it is the title),
    \\embeds a conformer, turns every rotatable bond (RDKit's strict
    \\definition) to every combination of a few dihedrals, minimizes each
    \\and writes the distinct minima, lowest energy first, as an SD file
    \\with the fields CONFORMER, ENERGY and REL_ENERGY. A molecule with
    \\more rotors than --max-rotors is reported and left out (exit 2).
    \\  --max-rotors N      Rotatable bonds allowed (default 4)
    \\  --values A,B,C      Dihedrals in degrees (default -60,60,180)
    \\  --prune-rms T       Drop a conformer closer than T Angstrom (RMSD,
    \\                      symmetry-aware) to a lower one (default 0.3)
    \\  --window E          Keep conformers within E kcal/mol of the lowest
    \\  --force-field NAME  uff or mmff94 (default) or mmff94s
    \\  --lbfgs             Minimize with L-BFGS instead of dense BFGS
    \\  --seed N            Seed of the embedding (default 42)
    \\  -o, --output FILE   Write to FILE instead of standard output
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

    fn forceField(self: *Args, option: []const u8) Error!zchem.embed.ForceFieldKind {
        const text = try self.value(option);
        return std.meta.stringToEnum(zchem.embed.ForceFieldKind, text) orelse
            self.fail("unknown force field '{s}' (uff, mmff94 or mmff94s)", .{text});
    }
};

/// `zchem conformers`.
pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    if (args.len == 0) {
        try stderr.writeAll(usage_text);
        return 1;
    }
    const command = args[0];
    var a: Args = .{ .args = args[1..], .stderr = stderr, .command = "conformers" };
    const result = if (std.mem.eql(u8, command, "cluster"))
        clusterCommand(init, &a, stdout)
    else if (std.mem.eql(u8, command, "boltzmann"))
        boltzmannCommand(init, &a, stdout)
    else if (std.mem.eql(u8, command, "constrain"))
        constrainCommand(init, &a, stdout)
    else {
        try stderr.print("zchem conformers: unknown command '{s}'\n\n", .{command});
        try stderr.writeAll(usage_text);
        return 1;
    };
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

pub fn help(stdout: *Io.Writer) !u8 {
    try stdout.writeAll(usage_text);
    return 0;
}

/// An open input: a file, or standard input for "-".
const Input = struct {
    file: Io.File,
    close_file: bool,
    buffer: []u8,
    gpa: Allocator,
    io: Io,
    reader: Io.File.Reader,

    fn open(init: std.process.Init, a: *Args, path: []const u8) !*Input {
        const gpa = init.gpa;
        const self = try gpa.create(Input);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.io = init.io;
        self.close_file = false;
        self.file = .stdin();
        if (!std.mem.eql(u8, path, "-")) {
            // `errdefer gpa.destroy(self)` frees `self` on this error too.
            self.file = cli_common.openInput(init.io, path) catch |err|
                return a.fail("cannot open '{s}': {t}", .{ path, err });
            self.close_file = true;
        }
        errdefer if (self.close_file) self.file.close(init.io);
        self.buffer = try gpa.alloc(u8, 1024 * 1024);
        self.reader = self.file.readerStreaming(init.io, self.buffer);
        return self;
    }

    fn close(self: *Input) void {
        if (self.close_file) self.file.close(self.io);
        self.gpa.free(self.buffer);
        self.gpa.destroy(self);
    }
};

/// An output file, or standard output.
const Output = struct {
    file: ?Io.File = null,
    writer: Io.File.Writer = undefined,
    buffer: []u8 = &.{},
    gpa: Allocator,
    io: Io,
    stdout: *Io.Writer,

    /// `input` is the file being read, which `path` must not be.
    fn open(init: std.process.Init, a: *Args, path: ?[]const u8, input: []const u8, stdout: *Io.Writer) !Output {
        var self: Output = .{ .gpa = init.gpa, .io = init.io, .stdout = stdout };
        if (path) |p| {
            if (cli_common.sameFile(init.io, input, p)) {
                try cli_common.reportSameFile(a.stderr, a.command, p);
                return error.Usage;
            }
            const file = Io.Dir.cwd().createFile(init.io, p, .{}) catch |err| return a.fail("cannot create '{s}': {t}", .{ p, err });
            self.file = file;
            self.buffer = try init.gpa.alloc(u8, 64 * 1024);
            self.writer = .init(file, init.io, self.buffer);
        }
        return self;
    }

    fn out(self: *Output) *Io.Writer {
        return if (self.file != null) &self.writer.interface else self.stdout;
    }

    fn close(self: *Output) !void {
        if (self.file) |f| {
            self.file = null;
            defer {
                f.close(self.io);
                self.gpa.free(self.buffer);
            }
            try self.writer.interface.flush();
        }
    }

    /// `close` at the end of a command: a failure is reported and is a
    /// failure of the command.
    fn finish(self: *Output, a: *Args) Args.Error!void {
        self.close() catch {
            const err: anyerror = self.writer.err orelse error.WriteFailed;
            return a.fail("cannot write the output: {t}", .{err});
        };
    }
};

fn failRead(a: *Args, name: []const u8, err: anyerror) Args.Error {
    return a.fail("cannot read '{s}': {t}", .{ name, err });
}

fn clusterCommand(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var rms: f64 = 0.5;
    var tfd: ?f64 = null;
    var rms_options: conformers.RmsOptions = .{};
    var kind: zchem.embed.ForceFieldKind = .mmff94;
    var threads: usize = 1;
    var output_path: ?[]const u8 = null;
    var matrix_path: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--matrix")) {
            matrix_path = try a.value(arg);
        } else if (std.mem.eql(u8, arg, "--rms")) {
            rms = try a.float(arg);
            tfd = null;
        } else if (std.mem.eql(u8, arg, "--tfd")) {
            tfd = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--all-atoms")) {
            rms_options.heavy_atoms_only = false;
        } else if (std.mem.eql(u8, arg, "--no-symmetry")) {
            rms_options.symmetry = false;
        } else if (std.mem.eql(u8, arg, "--force-field")) {
            kind = try a.forceField(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output_path = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input_path != null) return a.fail("more than one input file", .{});
            input_path = arg;
        }
    }
    const path = input_path orelse return a.fail("missing input file", .{});
    const cutoff = tfd orelse rms;
    if (cutoff < 0) return a.fail("the cutoff must not be negative", .{});
    if (output_path != null and matrix_path != null and try cli_common.sameOutput(init.gpa, init.io, output_path.?, matrix_path.?)) {
        return a.fail("-o and --matrix name the same file '{s}'", .{matrix_path.?});
    }

    const gpa = init.gpa;
    var input = try Input.open(init, a, path);
    defer input.close();
    var pool = try parallel.Pool.init(gpa, init.io, threads);
    defer pool.deinit();
    var output = try Output.open(init, a, output_path, path, stdout);
    defer output.close() catch {};
    var matrix_out = try Output.open(init, a, matrix_path, path, stdout);
    defer matrix_out.close() catch {};

    var reader = conformers.SetReader.init(gpa, &input.reader.interface);
    defer reader.deinit();
    try stdout.writeAll("set\tconformer\tcluster\trepresentative\tenergy\trel_energy\n");
    var set_number: usize = 0;
    var status: u8 = 0;
    while (true) {
        var named = (reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return failRead(a, path, err),
            else => {
                set_number += 1;
                try a.stderr.print("zchem conformers: record {d}: {t}\n", .{ reader.reader.record_no, err });
                status = 2;
                continue;
            },
        }) orelse break;
        defer named.deinit();
        set_number += 1;
        const set = &named.set;
        const n = set.conformers.len;
        // Without energies and without force field parameters the
        // representative of a cluster is its centroid.
        conformers.computeEnergies(gpa, set, kind, false) catch |err| switch (err) {
            error.NoParameters => {},
            else => return err,
        };
        const values: ?[]f64 = conformers.energies(gpa, set) catch |err| switch (err) {
            error.MissingEnergy => null,
            else => return err,
        };
        defer if (values) |v| gpa.free(v);

        const matrix = if (tfd != null)
            conformers.setTfdMatrix(gpa, set, .{}) catch |err| {
                try a.stderr.print("zchem conformers: set {d} ({s}): TFD: {t}\n", .{ set_number, named.name, err });
                status = 2;
                continue;
            }
        else
            try conformers.setRmsdMatrix(gpa, &pool, set, rms_options);
        defer gpa.free(matrix);
        if (matrix_path != null) {
            const mo = matrix_out.out();
            for (1..n) |i| {
                for (0..i) |j| try mo.print("{d}\t{d}\t{d}\t{d:.8}\n", .{ set_number, i + 1, j + 1, matrix[zchem.diversity.condensedIndex(i, j)] });
            }
        }
        var clustering = try conformers.cluster(gpa, n, matrix, cutoff, values);
        defer clustering.deinit();
        const assigned = try clustering.assignments(gpa, n);
        defer gpa.free(assigned);
        const is_rep = try gpa.alloc(bool, n);
        defer gpa.free(is_rep);
        @memset(is_rep, false);
        for (clustering.representatives) |r| is_rep[r] = true;

        var min: f64 = 0;
        if (values) |v| {
            min = std.math.inf(f64);
            for (v) |e| min = @min(min, e);
        }
        for (0..n) |i| {
            try stdout.print("{d}\t{d}\t{d}\t{d}\t", .{ set_number, i + 1, assigned[i] + 1, @intFromBool(is_rep[i]) });
            if (values) |v| try stdout.print("{d:.6}\t{d:.6}\n", .{ v[i], v[i] - min }) else try stdout.writeAll("NA\tNA\n");
        }
        if (output_path != null) {
            const order = try gpa.dupe(u32, clustering.representatives);
            defer gpa.free(order);
            if (values) |v| {
                const Ctx = struct {
                    v: []const f64,
                    fn less(ctx: @This(), x: u32, y: u32) bool {
                        return ctx.v[x] < ctx.v[y];
                    }
                };
                std.mem.sort(u32, order, Ctx{ .v = v }, Ctx.less);
            }
            try conformers.writeSdf(gpa, output.out(), set, .{ .name = named.name, .clusters = assigned, .order = order });
        }
    }
    try output.finish(a);
    try matrix_out.finish(a);
    return status;
}

fn boltzmannCommand(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var temperature: f64 = 298.15;
    var window: ?f64 = null;
    var kind: zchem.embed.ForceFieldKind = .mmff94;
    var output_path: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--temperature")) {
            temperature = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--window")) {
            window = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--force-field")) {
            kind = try a.forceField(arg);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            _ = try a.int(usize, arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output_path = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input_path != null) return a.fail("more than one input file", .{});
            input_path = arg;
        }
    }
    const path = input_path orelse return a.fail("missing input file", .{});
    if (temperature < 0) return a.fail("the temperature must not be negative", .{});

    const gpa = init.gpa;
    var input = try Input.open(init, a, path);
    defer input.close();
    var output = try Output.open(init, a, output_path, path, stdout);
    defer output.close() catch {};
    var reader = conformers.SetReader.init(gpa, &input.reader.interface);
    defer reader.deinit();
    try stdout.writeAll("set\tconformer\tenergy\trel_energy\tweight\tpopulation\n");
    var set_number: usize = 0;
    var status: u8 = 0;
    while (true) {
        var named = (reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return failRead(a, path, err),
            else => {
                set_number += 1;
                try a.stderr.print("zchem conformers: record {d}: {t}\n", .{ reader.reader.record_no, err });
                status = 2;
                continue;
            },
        }) orelse break;
        defer named.deinit();
        set_number += 1;
        const set = &named.set;
        conformers.computeEnergies(gpa, set, kind, false) catch |err| switch (err) {
            error.NoParameters => {
                try a.stderr.print("zchem conformers: set {d} ({s}): no energies and no force field parameters\n", .{ set_number, named.name });
                status = 2;
                continue;
            },
            else => return err,
        };
        const all = try conformers.energies(gpa, set);
        defer gpa.free(all);
        const keep = try conformers.energyWindow(gpa, all, window orelse std.math.inf(f64));
        defer gpa.free(keep);
        // Weights over the conformers kept; the indices stay the set's.
        const kept = try gpa.alloc(f64, keep.len);
        defer gpa.free(kept);
        for (keep, kept) |k, *e| e.* = all[k];
        const w = try conformers.boltzmannWeights(gpa, kept, temperature);
        defer gpa.free(w);
        var min: f64 = std.math.inf(f64);
        for (kept) |e| min = @min(min, e);
        for (keep, w, kept) |k, wi, e| {
            try stdout.print("{d}\t{d}\t{d:.6}\t{d:.6}\t{e}\t{d:.4}\n", .{ set_number, k + 1, e, e - min, wi, wi * 100.0 });
        }
        if (output_path != null) {
            const full = try gpa.alloc(f64, all.len);
            defer gpa.free(full);
            @memset(full, 0);
            for (keep, w) |k, wi| full[k] = wi;
            try conformers.writeSdf(gpa, output.out(), set, .{ .name = named.name, .weights = full, .order = keep });
        }
    }
    try output.finish(a);
    return status;
}

fn parseAtoms(a: *Args, text: []const u8) Args.Error![4]u32 {
    var out: [4]u32 = undefined;
    var it = std.mem.splitScalar(u8, text, ',');
    var n: usize = 0;
    while (it.next()) |part| {
        if (n == 4) return a.fail("--atoms needs four atoms: I,J,K,L", .{});
        out[n] = std.fmt.parseInt(u32, std.mem.trim(u8, part, " "), 10) catch return a.fail("invalid atom '{s}' in --atoms", .{part});
        n += 1;
    }
    if (n != 4) return a.fail("--atoms needs four atoms: I,J,K,L", .{});
    for (0..4) |i| for (0..i) |j| if (out[i] == out[j]) return a.fail("--atoms needs four different atoms", .{});
    return out;
}

/// `zchem torsion-scan`.
pub fn torsionScan(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return help(stdout);
    var a: Args = .{ .args = args, .stderr = stderr, .command = "torsion-scan" };
    return torsionScanRun(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn torsionScanRun(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    var options: conformers.ScanOptions = .{};
    var atoms: ?[4]u32 = null;
    var output_path: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--atoms")) {
            atoms = try parseAtoms(a, try a.value(arg));
        } else if (std.mem.eql(u8, arg, "--step")) {
            options.step = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--from")) {
            options.from = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--to")) {
            options.to = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--force-field")) {
            options.force_field = try a.forceField(arg);
        } else if (std.mem.eql(u8, arg, "--force-constant")) {
            options.force_constant = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--lbfgs")) {
            options.method = .lbfgs;
        } else if (std.mem.eql(u8, arg, "--restart")) {
            options.continuation = false;
        } else if (std.mem.eql(u8, arg, "--max-iters")) {
            options.max_iterations = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output_path = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input_path != null) return a.fail("more than one input file", .{});
            input_path = arg;
        }
    }
    const quartet = atoms orelse return a.fail("missing --atoms I,J,K,L", .{});
    const path = input_path orelse return a.fail("missing input file", .{});
    if (!(options.step > 0)) return a.fail("--step must be positive", .{});
    if (options.force_constant < 0) return a.fail("--force-constant must not be negative", .{});
    if (options.to < options.from) return a.fail("--to is below --from", .{});
    if ((options.to - options.from) / options.step > 100000) return a.fail("too many points", .{});

    const gpa = init.gpa;
    var input = try Input.open(init, a, path);
    defer input.close();
    var output = try Output.open(init, a, output_path, path, stdout);
    defer output.close() catch {};
    var reader = zchem.SdfReader.init(gpa, &input.reader.interface, .{ .remove_hs = false });
    defer reader.deinit();
    try stdout.writeAll("record\tangle\tachieved\tenergy\trel_energy\tconverged\n");
    var number: usize = 0;
    var status: u8 = 0;
    while (true) {
        var record = reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return failRead(a, path, err),
            else => {
                number += 1;
                try a.stderr.print("zchem torsion-scan: record {d}: {t}\n", .{ number, err });
                status = 2;
                continue;
            },
        } orelse break;
        defer record.deinit();
        number += 1;
        var missing: ?u32 = null;
        for (quartet) |q| if (q >= record.mol.numAtoms()) {
            missing = q;
        };
        if (missing) |q| {
            try a.stderr.print("zchem torsion-scan: record {d}: atom {d} does not exist ({d} atoms)\n", .{ number, q, record.mol.numAtoms() });
            status = 2;
            continue;
        }
        var scan = conformers.torsionScan(gpa, &record.mol, quartet, options) catch |err| {
            try a.stderr.print("zchem torsion-scan: record {d} ({s}): {t}\n", .{ number, record.name, err });
            status = 2;
            continue;
        };
        defer scan.deinit();
        var min: f64 = std.math.inf(f64);
        for (scan.energies) |e| min = @min(min, e);
        for (0..scan.angles.len) |p| {
            try stdout.print("{d}\t{d:.4}\t{d:.4}\t{d:.6}\t{d:.6}\t{d}\n", .{
                number,                 scan.angles[p],                  scan.achieved[p], scan.energies[p],
                scan.energies[p] - min, @intFromBool(scan.converged[p]),
            });
        }
        if (output_path != null) {
            var writer = zchem.SdfWriter.init(gpa, output.out());
            writer.generate_coords = false;
            var arena_state = std.heap.ArenaAllocator.init(gpa);
            defer arena_state.deinit();
            const arena = arena_state.allocator();
            for (0..scan.angles.len) |p| {
                try record.mol.setCoords(scan.geometry(p), true);
                const fields = [_]zchem.SdfField{
                    .{ .name = "ANGLE", .value = try std.fmt.allocPrint(arena, "{d:.4}", .{scan.angles[p]}) },
                    .{ .name = "ENERGY", .value = try std.fmt.allocPrint(arena, "{d:.6}", .{scan.energies[p]}) },
                };
                try writer.write(&record.mol, record.name, &fields);
            }
        }
    }
    try output.finish(a);
    return status;
}

/// `zchem rotor-search`.
pub fn rotorSearch(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return help(stdout);
    var a: Args = .{ .args = args, .stderr = stderr, .command = "rotor-search" };
    return rotorSearchRun(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn rotorSearchRun(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var options: conformers.RotorSearchOptions = .{};
    var embed_options: zchem.embed.Options = .{};
    var values_list: std.ArrayList(f64) = .empty;
    defer values_list.deinit(gpa);
    var output_path: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--max-rotors")) {
            options.max_rotors = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--values")) {
            const text = try a.value(arg);
            values_list.clearRetainingCapacity();
            var it = std.mem.splitScalar(u8, text, ',');
            while (it.next()) |part| {
                const v = std.fmt.parseFloat(f64, std.mem.trim(u8, part, " ")) catch return a.fail("invalid value '{s}' in --values", .{part});
                try values_list.append(gpa, v);
            }
            if (values_list.items.len == 0) return a.fail("--values is empty", .{});
            options.values = values_list.items;
        } else if (std.mem.eql(u8, arg, "--prune-rms")) {
            options.prune_rms = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--window")) {
            options.energy_window = try a.float(arg);
        } else if (std.mem.eql(u8, arg, "--force-field")) {
            options.force_field = try a.forceField(arg);
        } else if (std.mem.eql(u8, arg, "--lbfgs")) {
            options.method = .lbfgs;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            embed_options.seed = try a.int(u64, arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output_path = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input_path != null) return a.fail("more than one input file", .{});
            input_path = arg;
        }
    }
    const path = input_path orelse return a.fail("missing input file", .{});
    var input = try Input.open(init, a, path);
    defer input.close();
    var output = try Output.open(init, a, output_path, path, stdout);
    defer output.close() catch {};
    var status: u8 = 0;
    var number: usize = 0;
    while (true) {
        const raw = input.reader.interface.takeDelimiter('\n') catch |err| return failRead(a, path, err);
        const line_text = raw orelse break;
        number += 1;
        const text = std.mem.trim(u8, line_text, " \t\r");
        if (text.len == 0) continue;
        const split = std.mem.indexOfAny(u8, text, " \t");
        const smiles = if (split) |s| text[0..s] else text;
        const title = if (split) |s| std.mem.trim(u8, text[s..], " \t") else "";
        var mol = zchem.parseSmiles(gpa, smiles, .{}) catch |err| {
            try a.stderr.print("zchem rotor-search: line {d}: {t}: {s}\n", .{ number, err, smiles });
            status = 2;
            continue;
        };
        defer mol.deinit();
        var set = conformers.rotorSearch(gpa, &mol, embed_options, options) catch |err| {
            switch (err) {
                error.TooManyRotors => try a.stderr.print("zchem rotor-search: line {d}: more than {d} rotatable bonds: {s}\n", .{ number, options.max_rotors, smiles }),
                error.TooManyCombinations => try a.stderr.print("zchem rotor-search: line {d}: too many dihedral combinations: {s}\n", .{ number, smiles }),
                else => try a.stderr.print("zchem rotor-search: line {d}: {t}: {s}\n", .{ number, err, smiles }),
            }
            status = 2;
            continue;
        };
        defer set.deinit();
        conformers.writeSdf(gpa, output.out(), &set, .{ .name = if (title.len > 0) title else smiles }) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                try a.stderr.print("zchem rotor-search: line {d}: bond order has no Molfile equivalent: {s}\n", .{ number, smiles });
                status = 2;
            },
            else => return err,
        };
    }
    try output.finish(a);
    return status;
}

const constraints = zchem.forcefield.constraints;

fn parseFloats(a: *Args, text: []const u8, comptime n: usize, option: []const u8) Args.Error![n]f64 {
    var out: [n]f64 = undefined;
    var it = std.mem.splitScalar(u8, text, ',');
    var k: usize = 0;
    while (it.next()) |part| {
        if (k == n) return a.fail("{s} needs {d} values", .{ option, n });
        out[k] = std.fmt.parseFloat(f64, std.mem.trim(u8, part, " ")) catch return a.fail("invalid value '{s}' in {s}", .{ part, option });
        if (!std.math.isFinite(out[k])) return a.fail("invalid value '{s}' in {s}", .{ part, option });
        k += 1;
    }
    if (k != n) return a.fail("{s} needs {d} values", .{ option, n });
    return out;
}

fn atomOf(a: *Args, v: f64, option: []const u8) Args.Error!u32 {
    if (v < 0 or v != @floor(v) or v > 1e9) return a.fail("invalid atom {d} in {s}", .{ v, option });
    return @intFromFloat(v);
}

const Quantity = union(enum) {
    none,
    distance: [2]u32,
    angle: [3]u32,
    torsion: [4]u32,
    position: struct { atom: u32, origin: [3]f64 },

    fn value(self: Quantity, pos: []const f64) f64 {
        return switch (self) {
            .none => 0,
            .distance => |d| blk: {
                const p = pos[3 * d[0] ..][0..3];
                const q = pos[3 * d[1] ..][0..3];
                break :blk @sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
            },
            .angle => |x| constraints.angleDegrees(pos, x[0], x[1], x[2]),
            .torsion => |x| constraints.dihedralDegrees(pos, x[0], x[1], x[2], x[3]),
            .position => |p| blk: {
                const q = pos[3 * p.atom ..][0..3];
                break :blk @sqrt((q[0] - p.origin[0]) * (q[0] - p.origin[0]) + (q[1] - p.origin[1]) * (q[1] - p.origin[1]) + (q[2] - p.origin[2]) * (q[2] - p.origin[2]));
            },
        };
    }
};

const Spec = union(enum) {
    distance: struct { i: u32, j: u32, min: f64, max: f64, k: f64 },
    angle: struct { i: u32, j: u32, k_atom: u32, min: f64, max: f64, k: f64 },
    torsion: struct { i: u32, j: u32, k_atom: u32, l: u32, min: f64, max: f64, k: f64 },
    position: struct { i: u32, max: f64, k: f64 },
    fixed: u32,
};

fn constrainCommand(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const gpa = init.gpa;
    var specs: std.ArrayList(Spec) = .empty;
    defer specs.deinit(gpa);
    var kind: zchem.embed.ForceFieldKind = .mmff94;
    var relative = false;
    var minimize = false;
    var method: zchem.forcefield.bfgs.Method = .bfgs;
    var max_iterations: u32 = 2000;
    var output_path: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--distance")) {
            const v = try parseFloats(a, try a.value(arg), 5, arg);
            try specs.append(gpa, .{ .distance = .{ .i = try atomOf(a, v[0], arg), .j = try atomOf(a, v[1], arg), .min = v[2], .max = v[3], .k = v[4] } });
        } else if (std.mem.eql(u8, arg, "--angle")) {
            const v = try parseFloats(a, try a.value(arg), 6, arg);
            try specs.append(gpa, .{ .angle = .{ .i = try atomOf(a, v[0], arg), .j = try atomOf(a, v[1], arg), .k_atom = try atomOf(a, v[2], arg), .min = v[3], .max = v[4], .k = v[5] } });
        } else if (std.mem.eql(u8, arg, "--torsion")) {
            const v = try parseFloats(a, try a.value(arg), 7, arg);
            try specs.append(gpa, .{ .torsion = .{ .i = try atomOf(a, v[0], arg), .j = try atomOf(a, v[1], arg), .k_atom = try atomOf(a, v[2], arg), .l = try atomOf(a, v[3], arg), .min = v[4], .max = v[5], .k = v[6] } });
        } else if (std.mem.eql(u8, arg, "--position")) {
            const v = try parseFloats(a, try a.value(arg), 3, arg);
            try specs.append(gpa, .{ .position = .{ .i = try atomOf(a, v[0], arg), .max = v[1], .k = v[2] } });
        } else if (std.mem.eql(u8, arg, "--fixed")) {
            var it = std.mem.splitScalar(u8, try a.value(arg), ',');
            while (it.next()) |part| {
                const i = std.fmt.parseInt(u32, std.mem.trim(u8, part, " "), 10) catch return a.fail("invalid atom '{s}' in --fixed", .{part});
                try specs.append(gpa, .{ .fixed = i });
            }
        } else if (std.mem.eql(u8, arg, "--relative")) {
            relative = true;
        } else if (std.mem.eql(u8, arg, "--minimize")) {
            minimize = true;
        } else if (std.mem.eql(u8, arg, "--lbfgs")) {
            method = .lbfgs;
            minimize = true;
        } else if (std.mem.eql(u8, arg, "--max-iters")) {
            max_iterations = try a.int(u32, arg);
        } else if (std.mem.eql(u8, arg, "--force-field")) {
            kind = try a.forceField(arg);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            output_path = try a.value(arg);
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            if (input_path != null) return a.fail("more than one input file", .{});
            input_path = arg;
        }
    }
    const path = input_path orelse return a.fail("missing input file", .{});
    var input = try Input.open(init, a, path);
    defer input.close();
    var output = try Output.open(init, a, output_path, path, stdout);
    defer output.close() catch {};
    var reader = zchem.SdfReader.init(gpa, &input.reader.interface, .{ .remove_hs = false });
    defer reader.deinit();
    try stdout.writeAll("record\tenergy_start\tenergy_end\tunconstrained_end\tquantity_start\tquantity_end\tconverged\titerations\ttime_ms\n");
    var number: usize = 0;
    var status: u8 = 0;
    while (true) {
        var record = reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return failRead(a, path, err),
            else => {
                number += 1;
                try a.stderr.print("zchem conformers: record {d}: {t}\n", .{ number, err });
                status = 2;
                continue;
            },
        } orelse break;
        defer record.deinit();
        number += 1;
        var field = conformers.Field.init(gpa, &record.mol, kind) catch |err| {
            try a.stderr.print("zchem conformers: record {d} ({s}): {t}\n", .{ number, record.name, err });
            status = 2;
            continue;
        };
        defer field.deinit();
        const pos = try zchem.forcefield.uff.flatten(gpa, record.mol.coords.?);
        defer gpa.free(pos);
        const n_atoms: u32 = @intCast(record.mol.numAtoms());
        const set = field.constraintSet();
        var quantity: Quantity = .none;
        var failed = false;
        for (specs.items) |spec| {
            const added: constraints.Error!void = switch (spec) {
                .distance => |d| blk: {
                    if (quantity == .none) quantity = .{ .distance = .{ d.i, d.j } };
                    break :blk set.addDistance(gpa, pos, d.i, d.j, relative, d.min, d.max, d.k);
                },
                .angle => |d| blk: {
                    if (quantity == .none) quantity = .{ .angle = .{ d.i, d.j, d.k_atom } };
                    break :blk set.addAngle(gpa, pos, d.i, d.j, d.k_atom, relative, d.min, d.max, d.k);
                },
                .torsion => |d| blk: {
                    if (quantity == .none) quantity = .{ .torsion = .{ d.i, d.j, d.k_atom, d.l } };
                    break :blk set.addTorsion(gpa, pos, d.i, d.j, d.k_atom, d.l, relative, d.min, d.max, d.k);
                },
                .position => |d| blk: {
                    if (quantity == .none and d.i < n_atoms) quantity = .{ .position = .{ .atom = d.i, .origin = pos[3 * d.i ..][0..3].* } };
                    break :blk set.addPosition(gpa, pos, d.i, d.max, d.k);
                },
                .fixed => |i| set.addFixed(gpa, n_atoms, i),
            };
            added catch |err| {
                try a.stderr.print("zchem conformers: record {d}: {t}\n", .{ number, err });
                failed = true;
                break;
            };
        }
        if (failed) {
            status = 2;
            continue;
        }
        const e0 = field.energy(pos);
        const q0 = quantity.value(pos);
        var converged = true;
        var iterations: u32 = 0;
        const start = Io.Clock.Timestamp.now(init.io, .awake);
        if (minimize) {
            const r = try field.minimize(gpa, pos, .{ .max_iterations = max_iterations, .method = method });
            converged = r.converged();
            iterations = r.iterations;
        }
        const ms = @as(f64, @floatFromInt(start.untilNow(init.io).raw.nanoseconds)) / 1e6;
        try stdout.print("{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d}\t{d}\t{d:.2}\n", .{
            number, e0,                  field.energy(pos),       field.energyWithoutConstraints(pos),
            q0,     quantity.value(pos), @intFromBool(converged), iterations,
            ms,
        });
        if (output_path != null) {
            var writer = zchem.SdfWriter.init(gpa, output.out());
            writer.generate_coords = false;
            for (record.mol.coords.?, 0..) |*c, i| c.* = pos[3 * i ..][0..3].*;
            try writer.write(&record.mol, record.name, &.{});
        }
    }
    try output.finish(a);
    return status;
}

test "Input.open reports a missing file and frees once" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var buffer: [256]u8 = undefined;
    var stderr: Io.Writer = .fixed(&buffer);
    var a: Args = .{ .args = &.{}, .stderr = &stderr, .command = "conformers" };
    try std.testing.expectError(error.Usage, Input.open(cli_common.testInit(&arena), &a, "no/such/file.sdf"));
    try std.testing.expectEqualStrings("zchem conformers: cannot open 'no/such/file.sdf': FileNotFound\n", stderr.buffered());
}
