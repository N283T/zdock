const std = @import("std");
const Io = std.Io;
const zchem = @import("zchem");
const cli_embed = @import("cli_embed.zig");

const cli_help = @import("cli_help.zig");

pub fn main(init: std.process.Init) void {
    const code = run(init) catch |err| {
        std.debug.print("zchem: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    std.process.exit(code);
}

const depict_cli = @import("depict_cli.zig");

const Command = enum { canon, desc, mordred, cip, fp, sim, ccd, standardize, tautomers, scaffold, depict, embed, uff, mcs, filter, pick, cluster, features, rules, sascore, desc3d, rms, addhs, brics, recap, stereoisomers, mmff, replace, rgd, mmpa, resonance, usr, usrscore, shape, orient, setgeom, network, molhash, reghash, tfd, @"align", smarts, abbreviate, inchi };

const SmilesDialect = zchem.smiles_parser.Dialect;
const dialect_option = "--smiles-dialect";

/// The value of `--smiles-dialect`; reports a bad or missing one.
fn dialectValue(stderr: *Io.Writer, command: []const u8, text: ?[]const u8) !?SmilesDialect {
    const name = text orelse {
        try stderr.print("zchem {s}: {s} needs opensmiles or rdkit\n", .{ command, dialect_option });
        return null;
    };
    return std.meta.stringToEnum(SmilesDialect, name) orelse {
        try stderr.print("zchem {s}: unknown SMILES dialect '{s}' (opensmiles or rdkit)\n", .{ command, name });
        return null;
    };
}

/// The exit status when standard output is a pipe whose reader has gone
/// (`zchem canon FILE | head`): what a process killed by SIGPIPE reports
/// in a shell, without a message.
const broken_pipe_status = 128 + 13;

fn run(init: std.process.Init) !u8 {
    var stdout_buffer: [64 * 1024]u8 = undefined;
    // Streaming, not positional: standard output may be opened for appending
    // or share its file with standard error, and positional writes would
    // start at offset zero regardless.
    var stdout_writer: Io.File.Writer = .initStreaming(.stdout(), init.io, &stdout_buffer);
    const stdout = &stdout_writer.interface;
    var stderr_buffer: [4096]u8 = undefined;
    var stderr_writer: Io.File.Writer = .initStreaming(.stderr(), init.io, &stderr_buffer);
    const stderr = &stderr_writer.interface;
    defer stderr.flush() catch {};

    const code = dispatch(init, stdout, stderr) catch |err| {
        if (err == error.WriteFailed and brokenPipe(&stdout_writer)) return broken_pipe_status;
        // Keep the output written before the error, standard error first as
        // below; a failure to write it changes nothing about the error.
        stderr.flush() catch {};
        stdout.flush() catch {};
        return err;
    };
    // What is still buffered: a failure here must not leave exit status 0.
    // Standard error first, as the output has always come out.
    stderr.flush() catch {};
    stdout.flush() catch {
        if (brokenPipe(&stdout_writer)) return broken_pipe_status;
        try stderr.print("zchem: cannot write standard output: {s}\n", .{if (stdout_writer.err) |e| @errorName(e) else "WriteFailed"});
        return 1;
    };
    return code;
}

fn brokenPipe(writer: *const Io.File.Writer) bool {
    const err = writer.err orelse return false;
    return err == error.BrokenPipe;
}

fn dispatch(init: std.process.Init, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const arena = init.arena.allocator();
    var args = try init.minimal.args.toSlice(arena);

    if (args.len < 2) {
        try cli_help.writeOverview(stderr);
        return 1;
    }
    if (std.mem.eql(u8, args[1], "help") and args.len > 2) {
        // `zchem help COMMAND` is `zchem COMMAND --help`.
        const help_args = try arena.alloc([:0]const u8, 3);
        help_args[0] = args[0];
        help_args[1] = args[2];
        help_args[2] = "--help";
        args = help_args;
    }
    const name = args[1];
    if (std.mem.eql(u8, name, "-h") or std.mem.eql(u8, name, "--help") or std.mem.eql(u8, name, "help")) {
        try cli_help.writeOverview(stdout);
        return 0;
    }
    if (std.mem.eql(u8, name, "--version") or std.mem.eql(u8, name, "version")) {
        try stdout.print("zchem {s}\n", .{zchem.version});
        return 0;
    }
    if (std.mem.eql(u8, name, "featurize")) return @import("cli_featurize.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "split")) return @import("cli_split.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "sdf")) return @import("cli_sdf.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "dataset")) return @import("cli_dataset.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "match")) return match(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "convert")) return convert(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "rxn")) return @import("cli_rxn.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "protonate")) return @import("cli_encodings.zig").protonate(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "selfies")) return @import("cli_encodings.zig").selfies(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "deepsmiles")) return @import("cli_encodings.zig").deepsmiles(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "index")) return @import("cli_index.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "npscore")) return @import("cli_models.zig").npscore(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "esol")) return @import("cli_models.zig").esol(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "complexity")) return @import("cli_models.zig").complexity(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "efficiency")) return @import("cli_models.zig").efficiency(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "rules") and hasArgument(args[2..], "--all")) return @import("cli_models.zig").rulesAll(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "pharm3d")) return @import("cli_pharm3d.zig").runPharm3d(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "featmap")) return @import("cli_pharm3d.zig").runFeatmap(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "fp") and @import("cli_fp3d.zig").selects(args[2..])) return @import("cli_fp3d.zig").run(init, args[2..], stdout, stderr);
    for ([_][]const u8{ "formula", "isotopes", "adducts", "formula-search" }) |ms| {
        if (std.mem.eql(u8, name, ms)) return @import("cli_ms.zig").run(init, name, args[2..], stdout, stderr);
    }
    if (std.mem.eql(u8, name, "desc3d-vec")) return @import("cli_desc3d_more.zig").vec(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "sasa")) return @import("cli_desc3d_more.zig").area(init, args[2..], stdout, stderr, false);
    if (std.mem.eql(u8, name, "dclv")) return @import("cli_desc3d_more.zig").area(init, args[2..], stdout, stderr, true);
    if (std.mem.eql(u8, name, "jazzy")) return @import("cli_jazzy.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "scaffold-tree") or std.mem.eql(u8, name, "rings") or std.mem.eql(u8, name, "ifg"))
        return @import("cli_scaffold_tree.zig").run(init, name, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "conformers")) return @import("cli_conformers.zig").run(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "torsion-scan")) return @import("cli_conformers.zig").torsionScan(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "rotor-search")) return @import("cli_conformers.zig").rotorSearch(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "brics-build")) return @import("cli_build.zig").bricsBuild(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "molzip")) return @import("cli_build.zig").molzip(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "enumerate")) return @import("cli_build.zig").enumerate(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "rascal")) return @import("cli_rascal.zig").rascalCommand(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "rascal-cluster")) return @import("cli_rascal.zig").rascalClusterCommand(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "fraggle")) return @import("cli_rascal.zig").fraggleCommand(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "sublib")) return @import("cli_rascal.zig").sublibCommand(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "aromaticity")) return @import("cli_graph.zig").aromaticity(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "graph")) return @import("cli_graph.zig").graphCommand(init, args[2..], stdout, stderr);
    if (std.mem.eql(u8, name, "react")) {
        var react_cli: Cli = .{ .init = init, .name = name, .args = args[2..], .stdout = stdout, .stderr = stderr };
        return react(&react_cli) catch |err| switch (err) {
            error.Usage => 1,
            error.Help => 0,
            else => err,
        };
    }
    const command = std.meta.stringToEnum(Command, name) orelse {
        try stderr.print("zchem: unknown command '{s}' (zchem --help lists the commands; zchem COMMAND --help describes one)\n", .{name});
        return 1;
    };
    var cli: Cli = .{
        .init = init,
        .name = name,
        .args = args[2..],
        .stdout = stdout,
        .stderr = stderr,
    };
    const result = switch (command) {
        .canon => canon(&cli),
        .desc => desc(&cli),
        .mordred => mordred(&cli),
        .cip => cip(&cli),
        .fp => fp(&cli),
        .sim => sim(&cli),
        .ccd => ccd(&cli),
        .standardize => standardize(&cli),
        .tautomers => tautomers(&cli),
        .scaffold => scaffold(&cli),
        .molhash => molhashCommand(&cli),
        .reghash => reghashCommand(&cli),
        .depict => depictCommand(&cli),
        .embed => embedCommand(&cli),
        .uff => uffCommand(&cli),
        .mmff => mmffCommand(&cli),
        .mcs => mcs(&cli),
        .filter => filterCommand(&cli),
        .pick => pickCommand(&cli),
        .cluster => clusterCommand(&cli),
        .features => featuresCommand(&cli),
        .rules => rulesCommand(&cli),
        .sascore => sascoreCommand(&cli),
        .desc3d => desc3dCommand(&cli),
        .rms => rmsCommand(&cli),
        .tfd => tfdCommand(&cli),
        .@"align" => alignCommand(&cli),
        .addhs => addhsCommand(&cli),
        .brics => bricsCommand(&cli),
        .recap => recapCommand(&cli),
        .stereoisomers => stereoisomersCommand(&cli),
        .replace => replaceCommand(&cli),
        .rgd => rgdCommand(&cli),
        .mmpa => mmpaCommand(&cli),
        .resonance => resonanceCommand(&cli),
        .usr => usrCommand(&cli),
        .usrscore => usrScoreCommand(&cli),
        .shape => shapeCommand(&cli),
        .orient => orientCommand(&cli),
        .setgeom => setgeomCommand(&cli),
        .network => networkCommand(&cli),
        .smarts => smartsCommand(&cli),
        .abbreviate => abbreviateCommand(&cli),
        .inchi => inchiCommand(&cli),
    };
    const written = cli.closeOutput();
    const code = result catch |err| switch (err) {
        // Already reported; the usage error or help text is the output.
        error.Usage => 1,
        error.Help => 0,
        else => err,
    };
    return if (written) code else 1;
}

/// `zchem NAME --help`: the command's entry in `cli_help.commands` with the
/// common options it takes.
fn writeHelp(out: *Io.Writer, name: []const u8) Io.Writer.Error!void {
    const entry = cli_help.find(name) orelse return cli_help.writeOverview(out);
    try cli_help.writeCommand(out, entry, .{
        .dialect = !isOneOf(name, &Cli.no_dialect_commands),
        .threads = isOneOf(name, &Cli.threaded_commands),
        .lenient = isOneOf(name, &Cli.lenient_commands),
        .output = isOneOf(name, &Cli.file_output_commands),
    });
}

fn hasArgument(args: []const [:0]const u8, wanted: []const u8) bool {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, wanted)) return true;
    }
    return false;
}

fn isOneOf(name: []const u8, names: []const []const u8) bool {
    for (names) |n| {
        if (std.mem.eql(u8, name, n)) return true;
    }
    return false;
}

/// What every command needs: its arguments, the output streams and the loop
/// over input lines.
const Cli = struct {
    init: std.process.Init,
    /// Command name, for messages.
    name: []const u8,
    args: []const []const u8,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    next_arg: usize = 0,
    /// Positional arguments seen so far.
    positional: [3][]const u8 = undefined,
    n_positional: usize = 0,
    /// `--smiles-dialect`, which `nextOption` handles for every command.
    dialect: SmilesDialect = .opensmiles,
    /// `--threads` (0: one per CPU), which `nextOption` handles for the
    /// commands in `threaded_commands`.
    threads: usize = 1,
    /// `--lenient` (`ParseOptions.lenient`), for `lenient_commands`.
    lenient: bool = false,

    /// `-o FILE` (commands in `file_output_commands`): standard output is
    /// redirected to FILE once the options are read.
    output_path: ?[]const u8 = null,
    /// A file an option names that is read after `-o` is created (`embed
    /// --core`): checked against `output_path` like the positional inputs.
    option_input: ?[]const u8 = null,
    output: ?struct { file: Io.File, writer: Io.File.Writer } = null,

    /// Commands that write records (SD files, SVG documents) and take
    /// `-o`/`--output`.
    const file_output_commands = [_][]const u8{ "depict", "embed", "uff", "mmff", "addhs", "orient", "setgeom", "align" };

    /// Commands that read no SMILES (CCD files, SD files, tables), which
    /// do not take `--smiles-dialect`.
    const no_dialect_commands = [_][]const u8{ "ccd", "uff", "mmff", "desc3d", "rms", "tfd", "align", "addhs", "usr", "usrscore", "shape", "orient", "setgeom" };

    /// Commands whose line handler declares `thread_safe`.
    const threaded_commands = [_][]const u8{ "canon", "desc", "mordred", "cip", "fp", "sim", "standardize", "scaffold", "molhash", "filter", "features", "rules", "sascore", "tautomers", "reghash", "brics", "recap", "stereoisomers", "replace", "resonance", "mmpa", "abbreviate", "inchi", "match", "embed", "depict" };

    /// Commands that take `--lenient`: the threaded ones read their lines
    /// through `forEachLine` (`match` reads the option itself), and `ccd`.
    const lenient_commands = threaded_commands ++ [_][]const u8{"ccd"};

    const Error = error{ Usage, Help } || Io.Writer.Error;

    /// Next option (an argument starting with `-`), collecting positional
    /// arguments on the way. Returns null when the arguments are used up.
    fn nextOption(self: *Cli, max_positional: usize) Error!?[]const u8 {
        while (self.next_arg < self.args.len) {
            const arg = self.args[self.next_arg];
            self.next_arg += 1;
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try writeHelp(self.stdout, self.name);
                return error.Help;
            }
            if (std.mem.eql(u8, arg, dialect_option)) {
                if (isOneOf(self.name, &no_dialect_commands)) return self.unknownOption(arg);
                const text = if (self.next_arg < self.args.len) self.args[self.next_arg] else null;
                self.dialect = try dialectValue(self.stderr, self.name, text) orelse return error.Usage;
                self.next_arg += 1;
                continue;
            }
            if (std.mem.eql(u8, arg, "--lenient")) {
                if (!isOneOf(self.name, &lenient_commands)) return self.unknownOption(arg);
                self.lenient = true;
                continue;
            }
            if (std.mem.eql(u8, arg, "--threads")) {
                for (threaded_commands) |c| {
                    if (std.mem.eql(u8, self.name, c)) break;
                } else return self.unknownOption(arg);
                self.threads = try self.intValue(usize, "number of threads", arg);
                continue;
            }
            if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
                for (file_output_commands) |c| {
                    if (std.mem.eql(u8, self.name, c)) break;
                } else return self.unknownOption(arg);
                self.output_path = try self.value("a file name", arg);
                continue;
            }
            if (arg.len > 1 and arg[0] == '-') return arg;
            if (self.n_positional == max_positional) {
                if (max_positional == 1) return self.fail("more than one input file", .{});
                return self.fail("too many arguments (see zchem {s} --help)", .{self.name});
            }
            self.positional[self.n_positional] = arg;
            self.n_positional += 1;
        }
        try self.openOutput();
        return null;
    }

    /// Creates the `-o` file and makes it standard output.
    fn openOutput(self: *Cli) Error!void {
        const path = self.output_path orelse return;
        if (self.output != null) return;
        const io = self.init.io;
        // Creating the file empties it, before the input is read.
        for (self.positional[0..self.n_positional]) |input| {
            if (cli_common.sameFile(io, input, path)) {
                try cli_common.reportSameFile(self.stderr, self.name, path);
                return error.Usage;
            }
        }
        if (self.option_input) |input| if (cli_common.sameFile(io, input, path)) {
            try cli_common.reportSameFile(self.stderr, self.name, path);
            return error.Usage;
        };
        const file = Io.Dir.cwd().createFile(io, path, .{}) catch |err| {
            return self.fail("cannot create '{s}': {s}", .{ path, @errorName(err) });
        };
        const buffer = self.init.arena.allocator().alloc(u8, 64 * 1024) catch {
            file.close(io);
            return self.fail("out of memory", .{});
        };
        self.output = .{ .file = file, .writer = .init(file, io, buffer) };
        self.stdout = &self.output.?.writer.interface;
    }

    /// Writes out and closes the `-o` file; false (reported) when the
    /// rest of the output could not be written.
    fn closeOutput(self: *Cli) bool {
        var ok = true;
        if (self.output) |*output| {
            output.writer.interface.flush() catch {
                const err: anyerror = output.writer.err orelse error.WriteFailed;
                self.stderr.print("zchem {s}: cannot write '{s}': {s}\n", .{ self.name, self.output_path.?, @errorName(err) }) catch {};
                ok = false;
            };
            output.file.close(self.init.io);
        }
        self.output = null;
        return ok;
    }

    fn fail(self: *Cli, comptime fmt: []const u8, values: anytype) Error {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return error.Usage;
    }

    fn unknownOption(self: *Cli, option: []const u8) Error {
        return self.fail("unknown option '{s}' (see zchem {s} --help)", .{ option, self.name });
    }

    /// The value following an option, as text.
    fn value(self: *Cli, comptime what: []const u8, option: []const u8) Error![]const u8 {
        if (self.next_arg >= self.args.len) return self.fail("{s} needs {s}", .{ option, what });
        defer self.next_arg += 1;
        return self.args[self.next_arg];
    }

    /// The value following an option, as an integer.
    fn intValue(self: *Cli, comptime T: type, comptime what: []const u8, option: []const u8) Error!T {
        const text = try self.value("a " ++ what, option);
        return std.fmt.parseInt(T, text, 10) catch self.fail("invalid " ++ what ++ " '{s}'", .{text});
    }

    /// The value following an option, as a number.
    fn floatValue(self: *Cli, comptime what: []const u8, option: []const u8) Error!f64 {
        const text = try self.value("a " ++ what, option);
        return std.fmt.parseFloat(f64, text) catch self.fail("invalid " ++ what ++ " '{s}'", .{text});
    }

    /// Reads SMILES lines from `path` (standard input when null or "-"),
    /// parses each and hands it to `handler`:
    ///
    ///     fn molecule(handler, allocator, mol: *zchem.Mol, line: Line, out: *Io.Writer) !void
    ///     fn failed(handler, line: Line, out: *Io.Writer) !void
    ///     pub fn begin(handler, out: *Io.Writer) !void   (optional)
    ///
    /// `failed` writes the placeholder for a line that did not parse; the
    /// reason goes to standard error here. `begin` runs once the input is
    /// open. Messages about a line go to `line.log`. Returns the exit status.
    ///
    /// A handler that declares `pub const thread_safe = true` runs on
    /// `--threads` workers (`forEachLineParallel`): its `molecule` and
    /// `failed` take `*const` and write only to `out` and `line.log`.
    fn forEachLine(self: *Cli, path: ?[]const u8, parse_options: zchem.ParseOptions, handler: anytype) !u8 {
        const io = self.init.io;
        var file: Io.File = .stdin();
        var close_file = false;
        if (path) |p| {
            if (!std.mem.eql(u8, p, "-")) {
                file = cli_common.openInput(io, p) catch |err| {
                    return self.fail("cannot open '{s}': {s}", .{ p, @errorName(err) });
                };
                close_file = true;
            }
        }
        defer if (close_file) file.close(io);

        const gpa = self.init.gpa;
        const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
        defer gpa.free(read_buffer);
        var file_reader = file.readerStreaming(io, read_buffer);
        const reader = &file_reader.interface;

        if (@hasDecl(@TypeOf(handler.*), "begin")) try handler.begin(self.stdout);

        var options = parse_options;
        options.smiles_dialect = self.dialect;
        options.lenient = options.lenient or self.lenient;
        const Handler = @TypeOf(handler.*);
        if (comptime @hasDecl(Handler, "thread_safe") and Handler.thread_safe) {
            if (self.threads != 1) return self.forEachLineParallel(reader, options, handler) catch |err| switch (err) {
                error.ReadFailed => self.readFailed(path, file_reader.err),
                else => err,
            };
        }

        // Per-line allocations are released together after each line.
        var line_arena = std.heap.ArenaAllocator.init(gpa);
        defer line_arena.deinit();

        var failures: usize = 0;
        var line_no: usize = 0;
        while (true) {
            const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
                error.StreamTooLong => {
                    try self.stderr.print("zchem {s}: line {d} is too long\n", .{ self.name, line_no + 1 });
                    return 1;
                },
                error.ReadFailed => return self.readFailed(path, file_reader.err),
            } orelse break;
            line_no += 1;
            const line: Line = .init(line_no, raw, self.stderr, &failures);

            _ = line_arena.reset(.retain_capacity);
            try parseLine(line_arena.allocator(), line, options, handler, self.stdout);
        }
        return if (failures > 0) 2 else 0;
    }

    /// Reports an input that could not be read; returns the exit status.
    fn readFailed(self: *Cli, path: ?[]const u8, err: ?Io.File.Reader.Error) Io.Writer.Error!u8 {
        const p = path orelse "-";
        const name = if (std.mem.eql(u8, p, "-")) "standard input" else p;
        if (err) |e| {
            try self.stderr.print("zchem {s}: cannot read '{s}': {s}\n", .{ self.name, name, @errorName(e) });
        } else try self.stderr.print("zchem {s}: cannot read '{s}'\n", .{ self.name, name });
        return 1;
    }

    /// The `--threads` loop: `zchem.parallel.streamLines` reads the lines
    /// in chunks, runs `parseLine` on the workers with each worker's output
    /// and messages in its own buffers, and writes them in input order. The
    /// failure count is one counter per worker.
    fn forEachLineParallel(self: *Cli, reader: *Io.Reader, options: zchem.ParseOptions, handler: anytype) !u8 {
        const Handler = @TypeOf(handler.*);
        comptime {
            // Concurrent calls must not be able to change the handler.
            const self_type = @typeInfo(@TypeOf(Handler.molecule)).@"fn".param_types[0].?;
            if (self_type != *const Handler) @compileError(@typeName(Handler) ++ ".molecule must take *const");
        }
        const gpa = self.init.gpa;
        var pool = try zchem.parallel.Pool.init(gpa, self.init.io, self.threads);
        defer pool.deinit();
        const failures = try gpa.alloc(usize, pool.threadCount());
        defer gpa.free(failures);
        @memset(failures, 0);

        const Context = struct {
            handler: *const Handler,
            options: zchem.ParseOptions,
            failures: []usize,

            fn line(ctx: *const @This(), worker: *zchem.parallel.Worker, item: zchem.parallel.Line, out: *Io.Writer, log: *Io.Writer) !void {
                const l: Line = .init(item.number, item.text, log, &ctx.failures[worker.id]);
                try parseLine(worker.scratch(), l, ctx.options, ctx.handler, out);
            }
        };
        const context: Context = .{ .handler = handler, .options = options, .failures = failures };
        var summary: zchem.parallel.Summary = .{};
        _ = zchem.parallel.streamLines(&pool, reader, self.stdout, self.stderr, .{
            .stop_on_error = true,
            // Enough lines per chunk that waiting for the slowest line of a
            // chunk costs little.
            .chunk = .{ .max_lines = @max(4096, 256 * pool.threadCount()) },
        }, &summary, &context, Context.line) catch |err| switch (err) {
            error.StreamTooLong => {
                try self.stderr.print("zchem {s}: line {d} is too long\n", .{ self.name, summary.lines + 1 });
                return 1;
            },
            else => return err,
        };
        var total: usize = 0;
        for (failures) |n| total += n;
        return if (total > 0) 2 else 0;
    }
};

/// Parses one line and hands the molecule, or the failure, to `handler`.
fn parseLine(allocator: std.mem.Allocator, line: Line, parse_options: zchem.ParseOptions, handler: anytype, out: *Io.Writer) !void {
    var options = parse_options;
    var diag: zchem.Diagnostic = .{};
    options.diagnostic = &diag;
    if (zchem.parseSmiles(allocator, line.smiles, options)) |parsed| {
        var m = parsed;
        try handler.molecule(allocator, &m, line, out);
    } else |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            line.failures.* += 1;
            const log = line.log;
            try log.print("line {d}: {s}", .{ line.number, @errorName(err) });
            if (diag.pos) |pos| try log.print(" at position {d}", .{pos + 1});
            if (diag.atom) |atom| try log.print(" at atom {d}", .{atom + 1});
            if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
            try log.print(": {s}\n", .{line.smiles});
            try handler.failed(line, out);
        },
    }
}

const Line = struct {
    /// One-based line number.
    number: usize,
    /// The whole line without its line ending.
    text: []const u8,
    /// The SMILES, with its CXSMILES extension block if it has one.
    smiles: []const u8,
    /// Everything after the SMILES, starting with the separating whitespace.
    rest: []const u8,
    /// Where messages about the line go: standard error, or the line's own
    /// buffer with --threads.
    log: *Io.Writer,
    /// The count of failed lines (exit status 2); a handler that rejects
    /// the line adds one.
    failures: *usize,

    fn init(number: usize, raw: []const u8, log: *Io.Writer, failures: *usize) Line {
        const text = std.mem.trimEnd(u8, raw, "\r");
        const smiles_end = moleculeEnd(text);
        return .{
            .number = number,
            .text = text,
            .smiles = text[0..smiles_end],
            .rest = text[smiles_end..],
            .log = log,
            .failures = failures,
        };
    }

    /// The rest without its separating whitespace (`cli_common.name`).
    fn name(self: Line) []const u8 {
        return cli_common.name(self.rest);
    }

    /// Ends a headerless output line: a tab and the name if any.
    fn endLine(self: Line, out: *Io.Writer) !void {
        try cli_common.endLine(out, self.rest);
    }

    /// Ends a table row: the `name` cell.
    fn endRow(self: Line, out: *Io.Writer) !void {
        try cli_common.endRow(out, self.rest);
    }
};

const cli_common = @import("cli_common.zig");
const cli_lines = @import("cli_lines.zig");

/// Where the molecule ends on a line: after the SMILES, or after the
/// CXSMILES block `|...|` that follows it (as RDKit reads a line). What
/// comes after is a name or other columns.
fn moleculeEnd(text: []const u8) usize {
    const parts = zchem.cxsmiles.split(text);
    if (parts.block) |b| return parts.block_pos + b.len;
    return parts.smiles.len;
}

// ---------------------------------------------------------------------------

const Canon = struct {
    pub const thread_safe = true;

    options: zchem.WriteOptions = .{},
    /// `--atoms-field`: the fragment's atoms are the first field after the
    /// SMILES, as comma-separated indices.
    atoms_from_line: bool = false,
    /// `--atom-order`: write the output order of the atoms after a tab.
    atom_order: bool = false,

    fn molecule(self: *const Canon, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var options = self.options;
        // A different order for every line.
        if (options.shuffle_seed) |seed| options.shuffle_seed = seed +% line.number *% 0x9E3779B97F4A7C15;
        if (options.rooted_at_atom) |r| {
            if (r >= m.numAtoms()) return self.reject(line, out, "--rooted-at atom index out of range");
        }
        if (self.atoms_from_line) {
            var fields = std.mem.tokenizeAny(u8, line.rest, " \t");
            options.atoms = parseIndexList(allocator, fields.next() orelse "", m.numAtoms()) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.InvalidAtomList => return self.reject(line, out, "--atoms-field needs atom indices in range, separated by commas"),
            };
        }
        const result = try zchem.writeSmilesWithOrder(allocator, m, options);
        if (result.kekule_failed) {
            try line.log.print("line {d}: warning: no Kekule structure, written with aromatic atoms: {s}\n", .{ line.number, line.smiles });
        }
        try out.writeAll(result.smiles);
        if (self.atom_order) {
            try out.writeByte('\t');
            for (result.atom_order, 0..) |a, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d}", .{a});
            }
        }
        try self.failed(line, out);
    }

    /// Comma-separated atom indices, at least one, each below `n`.
    fn parseIndexList(allocator: std.mem.Allocator, text: []const u8, n: u32) error{ OutOfMemory, InvalidAtomList }![]zchem.AtomIdx {
        var list: std.ArrayList(zchem.AtomIdx) = .empty;
        var it = std.mem.tokenizeScalar(u8, text, ',');
        while (it.next()) |field| {
            const idx = std.fmt.parseInt(zchem.AtomIdx, field, 10) catch return error.InvalidAtomList;
            if (idx >= n) return error.InvalidAtomList;
            try list.append(allocator, idx);
        }
        if (list.items.len == 0) return error.InvalidAtomList;
        return list.items;
    }

    /// A line the options cannot apply to: a message and an empty SMILES.
    fn reject(self: *const Canon, line: Line, out: *Io.Writer, message: []const u8) !void {
        line.failures.* += 1;
        try line.log.print("line {d}: {s}: {s}\n", .{ line.number, message, line.text });
        try self.failed(line, out);
    }

    fn failed(_: *const Canon, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.rest);
        try out.writeByte('\n');
    }
};

const Inchi = struct {
    /// The IUPAC library is reentrant from 1.07.2 on (see `src/inchi.zig`);
    /// `inchiCommand` keeps an older one on one thread.
    pub const thread_safe = true;

    options: zchem.inchi.Options = .{},
    key: bool = false,
    aux: bool = false,
    warnings: bool = false,

    fn molecule(self: *const Inchi, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var diag: zchem.inchi.Diagnostic = .{};
        var options = self.options;
        options.diagnostic = &diag;
        const result = zchem.inchi.fromMol(allocator, m, options) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                line.failures.* += 1;
                try line.log.print("line {d}: {s}", .{ line.number, @errorName(err) });
                if (diag.len > 0) try line.log.print(": {s}", .{diag.message()});
                try line.log.print(": {s}\n", .{line.smiles});
                return self.failed(line, out);
            },
        };
        try out.writeAll(result.inchi);
        if (self.key) {
            const key = try zchem.inchi.keyFromInchi(allocator, result.inchi);
            try out.print("\t{s}", .{&key});
        }
        if (self.aux) try out.print("\t{s}", .{result.aux_info orelse ""});
        if (self.warnings and result.warnings.len > 0) {
            try line.log.print("line {d}: warning: {s}\n", .{ line.number, result.warnings });
        }
        try line.endLine(out);
    }

    /// An empty InChI, InChIKey and AuxInfo.
    fn failed(self: *const Inchi, line: Line, out: *Io.Writer) !void {
        if (self.key) try out.writeByte('\t');
        if (self.aux) try out.writeByte('\t');
        try line.endLine(out);
    }
};

/// Whether the InChI library of `version` (its CURRENT_VER, "1.07.5") may
/// be called from several threads at once: 1.07.2 and later.
fn inchiReentrant(version: []const u8) bool {
    const start = std.mem.indexOfAny(u8, version, "0123456789") orelse return false;
    var parts = std.mem.splitScalar(u8, version[start..], '.');
    var numbers: [3]u32 = .{ 0, 0, 0 };
    for (&numbers) |*n| {
        const part = parts.next() orelse break;
        const digits = part[0 .. std.mem.indexOfNone(u8, part, "0123456789") orelse part.len];
        n.* = std.fmt.parseInt(u32, digits, 10) catch return false;
    }
    return numbers[0] > 1 or (numbers[0] == 1 and (numbers[1] > 7 or (numbers[1] == 7 and numbers[2] >= 2)));
}

fn inchiCommand(cli: *Cli) !u8 {
    var handler: Inchi = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--key")) {
            handler.key = true;
        } else if (std.mem.eql(u8, option, "--aux")) {
            handler.aux = true;
        } else if (std.mem.eql(u8, option, "--warnings")) {
            handler.warnings = true;
        } else if (std.mem.eql(u8, option, "--options")) {
            handler.options.options = try cli.value("InChI options", option);
        } else return cli.unknownOption(option);
    }
    if (!zchem.inchi.available) return cli.fail("zchem was built without InChI (zig build -Dinchi=PATH)", .{});
    if (!inchiReentrant(try zchem.inchi.libraryVersion())) cli.threads = 1;
    return cli.forEachLine(if (cli.n_positional > 0) cli.positional[0] else null, .{}, &handler);
}

const Depict = struct {
    cmd: depict_cli.Command,

    fn molecule(self: *Depict, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        self.cmd.molecule(allocator, m, std.mem.trim(u8, line.rest, " \t"), out, line.log) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                line.failures.* += 1;
                try line.log.print("line {d}: bond order has no Molfile equivalent: {s}\n", .{ line.number, line.smiles });
            },
            else => return err,
        };
    }

    fn failed(_: *Depict, _: Line, _: *Io.Writer) !void {}
};

/// `Depict` for a command that draws every molecule on its own
/// (`Command.threadSafe`), which `--threads` can spread over threads.
const DepictShared = struct {
    pub const thread_safe = true;

    cmd: *const depict_cli.Command,

    fn molecule(self: *const DepictShared, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        self.cmd.moleculeShared(allocator, m, std.mem.trim(u8, line.rest, " \t"), out, line.log) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                line.failures.* += 1;
                try line.log.print("line {d}: bond order has no Molfile equivalent: {s}\n", .{ line.number, line.smiles });
            },
            else => return err,
        };
    }

    fn failed(_: *const DepictShared, _: Line, _: *Io.Writer) !void {}
};

/// Reads "WxH" (or "W" alone for a square).
fn sizeValue(cli: *Cli, option: []const u8, width: *f64, height: *f64) !void {
    const text = try cli.value("a size such as 300x200", option);
    const x = std.mem.indexOfAny(u8, text, "xX");
    const w = std.fmt.parseFloat(f64, if (x) |i| text[0..i] else text) catch 0;
    const h = if (x) |i| std.fmt.parseFloat(f64, text[i + 1 ..]) catch 0 else w;
    if (!(w >= 16 and w <= 20000 and h >= 16 and h <= 20000)) return cli.fail("invalid size '{s}'", .{text});
    width.* = w;
    height.* = h;
}

fn depictCommand(cli: *Cli) !u8 {
    var handler: Depict = .{ .cmd = .{ .gpa = cli.init.gpa, .warn = cli.stderr } };
    defer handler.cmd.deinit();
    const cmd = &handler.cmd;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--highlight")) {
            const text = try cli.value("a SMARTS pattern", option);
            if (cmd.highlight) |*q| q.deinit();
            cmd.highlight = zchem.parseSmarts(cli.init.gpa, text, .{}) catch
                return cli.fail("invalid SMARTS '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--bond-length")) {
            const text = try cli.value("a length in pixels", option);
            const length = std.fmt.parseFloat(f64, text) catch 0;
            if (!(length >= 4 and length <= 1000)) return cli.fail("invalid bond length '{s}'", .{text});
            cmd.options.bond_length = length;
        } else if (std.mem.eql(u8, option, "--background")) {
            cmd.options.background = try cli.value("a colour", option);
        } else if (std.mem.eql(u8, option, "--no-color")) {
            cmd.options.element_colors = false;
            cmd.options.color = "currentColor";
        } else if (std.mem.eql(u8, option, "--methyl")) {
            cmd.options.label_terminal_carbons = true;
        } else if (std.mem.eql(u8, option, "--align-to")) {
            cmd.align_to = try cli.value("a SMILES or SMARTS", option);
        } else if (std.mem.eql(u8, option, "--straighten")) {
            cmd.straighten = true;
        } else if (std.mem.eql(u8, option, "--molfile")) {
            cmd.molfile = true;
        } else if (std.mem.eql(u8, option, "--indices")) {
            cmd.options.atom_indices = true;
        } else if (std.mem.eql(u8, option, "--bond-indices")) {
            cmd.options.bond_indices = true;
        } else if (std.mem.eql(u8, option, "--no-maps")) {
            cmd.options.atom_map_numbers = false;
        } else if (std.mem.eql(u8, option, "--maps")) {
            cmd.reaction_maps = true;
        } else if (std.mem.eql(u8, option, "--stereo")) {
            cmd.options.stereo_labels = true;
            cmd.options.stereo_group_labels = true;
        } else if (std.mem.eql(u8, option, "--wavy")) {
            cmd.options.wavy_unspecified = true;
        } else if (std.mem.eql(u8, option, "--legend")) {
            cmd.legend = true;
        } else if (std.mem.eql(u8, option, "--size")) {
            var w: f64 = 0;
            var h: f64 = 0;
            try sizeValue(cli, option, &w, &h);
            cmd.options.width = w;
            cmd.options.height = h;
        } else if (std.mem.eql(u8, option, "--grid")) {
            const n = try cli.intValue(usize, "number of columns", option);
            if (n == 0 or n > 100) return cli.fail("--grid needs between 1 and 100 columns", .{});
            cmd.grid_columns = n;
        } else if (std.mem.eql(u8, option, "--cell")) {
            try sizeValue(cli, option, &cmd.cell_width, &cmd.cell_height);
        } else if (std.mem.eql(u8, option, "--reaction")) {
            cmd.reaction = try cli.value("a reaction SMILES or SMARTS", option);
        } else if (std.mem.eql(u8, option, "--weights")) {
            const text = try cli.value("crippen or gasteiger", option);
            cmd.weights = std.meta.stringToEnum(depict_cli.Weights, text) orelse
                return cli.fail("unknown weights '{s}' (crippen or gasteiger)", .{text});
        } else return cli.unknownOption(option);
    }
    if (cmd.reaction != null) return cmd.drawReaction(cli.stdout);
    if (cmd.align_to) |text| {
        if (!try cmd.setTemplate(text)) return cli.fail("'{s}' is neither a SMILES nor a SMARTS", .{text});
    }
    try cmd.prepare();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    // A grid or a SMARTS template makes a molecule depend on the ones
    // before it; those run on one thread whatever --threads says.
    var shared: DepictShared = .{ .cmd = cmd };
    const status = if (cmd.threadSafe()) try cli.forEachLine(path, .{}, &shared) else try cli.forEachLine(path, .{}, &handler);
    try cmd.finish(cli.stdout);
    return status;
}

fn canon(cli: *Cli) !u8 {
    var parse_options: zchem.ParseOptions = .{};
    var handler: Canon = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--shuffle")) {
            const text = try cli.value("a seed", option);
            handler.options.shuffle_seed = std.fmt.parseInt(u64, text, 10) catch
                return cli.fail("invalid seed '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--no-isomeric")) {
            handler.options.isomeric = false;
        } else if (std.mem.eql(u8, option, "--no-canonical")) {
            handler.options.canonical = false;
        } else if (std.mem.eql(u8, option, "--no-sanitize")) {
            parse_options.sanitize = false;
        } else if (std.mem.eql(u8, option, "--cx")) {
            handler.options.cx = true;
        } else if (std.mem.eql(u8, option, "--kekule")) {
            handler.options.kekule = true;
        } else if (std.mem.eql(u8, option, "--all-bonds-explicit")) {
            handler.options.all_bonds_explicit = true;
        } else if (std.mem.eql(u8, option, "--all-hs-explicit")) {
            handler.options.all_hs_explicit = true;
        } else if (std.mem.eql(u8, option, "--rooted-at")) {
            handler.options.rooted_at_atom = try cli.intValue(zchem.AtomIdx, "atom index", option);
        } else if (std.mem.eql(u8, option, "--atoms-field")) {
            handler.atoms_from_line = true;
        } else if (std.mem.eql(u8, option, "--atom-order")) {
            handler.atom_order = true;
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, parse_options, &handler);
}

// ---------------------------------------------------------------------------

const ToSmarts = struct {
    adjust: ?zchem.query_adjust.Parameters = null,

    fn molecule(self: *const ToSmarts, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var q = if (self.adjust) |p| try zchem.query_adjust.adjust(allocator, m, p) else try zchem.queryFromMol(allocator, m);
        defer q.deinit();
        try out.writeAll(try zchem.writeSmarts(allocator, &q));
        try self.failed(line, out);
    }

    fn failed(_: *const ToSmarts, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.rest);
        try out.writeByte('\n');
    }
};

fn smartsCommand(cli: *Cli) !u8 {
    var handler: ToSmarts = .{};
    var from_smarts = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--smarts")) {
            from_smarts = true;
        } else if (std.mem.eql(u8, option, "--from-mol")) {
            return @import("cli_query.zig").smartsFromMol(cli.init, try cli.value("file", option), cli.stdout, cli.stderr);
        } else if (std.mem.eql(u8, option, "--adjust")) {
            const text = try cli.value("parameters", option);
            const spec = if (std.mem.eql(u8, text, "default")) "" else text;
            handler.adjust = zchem.query_adjust.parseParameters(spec, .{}) catch
                return cli.fail("invalid parameters '{s}'", .{text});
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    if (!from_smarts) return cli.forEachLine(path, .{}, &handler);
    if (handler.adjust != null) return cli.fail("--adjust takes molecules, not --smarts", .{});

    const io = cli.init.io;
    var file: Io.File = .stdin();
    var close_file = false;
    if (path) |p| {
        if (!std.mem.eql(u8, p, "-")) {
            file = cli_common.openInput(io, p) catch |err| {
                return cli.fail("cannot open '{s}': {s}", .{ p, @errorName(err) });
            };
            close_file = true;
        }
    }
    defer if (close_file) file.close(io);
    const gpa = cli.init.gpa;
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(io, read_buffer);
    const reader = &file_reader.interface;
    var line_arena = std.heap.ArenaAllocator.init(gpa);
    defer line_arena.deinit();
    var failures: usize = 0;
    var line_no: usize = 0;
    while (true) {
        const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => return cli.fail("line {d} is too long", .{line_no + 1}),
            else => return err,
        } orelse break;
        line_no += 1;
        _ = line_arena.reset(.retain_capacity);
        const allocator = line_arena.allocator();
        const text = std.mem.trimEnd(u8, raw, "\r");
        const end = std.mem.indexOfAny(u8, text, " \t") orelse text.len;
        var diag: zchem.Diagnostic = .{};
        if (zchem.parseSmarts(allocator, text[0..end], .{ .diagnostic = &diag })) |parsed| {
            var q = parsed;
            defer q.deinit();
            try cli.stdout.writeAll(try zchem.writeSmarts(allocator, &q));
        } else |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try cli.stderr.print("line {d}: {s}", .{ line_no, @errorName(err) });
                if (diag.pos) |pos| try cli.stderr.print(" at position {d}", .{pos + 1});
                if (diag.message.len > 0) try cli.stderr.print(": {s}", .{diag.message});
                try cli.stderr.print(": {s}\n", .{text[0..end]});
            },
        }
        try cli.stdout.writeAll(text[end..]);
        try cli.stdout.writeByte('\n');
    }
    return if (failures > 0) 2 else 0;
}

const Abbreviate = struct {
    pub const thread_safe = true;

    defs: []const zchem.abbreviations.Definition = &.{},
    max_coverage: f64 = 0.4,
    label_only: bool = false,

    fn molecule(self: *const Abbreviate, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        if (self.label_only) {
            const labels = try zchem.abbreviations.label(allocator, m, self.defs, self.max_coverage);
            for (labels.items, 0..) |l, i| {
                if (i > 0) try out.writeByte('|');
                try out.print("{s}:", .{l.label});
                for (l.atoms, 0..) |a, k| {
                    if (k > 0) try out.writeByte(',');
                    try out.print("{d}", .{a});
                }
            }
        } else {
            try zchem.abbreviations.condense(allocator, m, self.defs, self.max_coverage);
            try out.writeAll(try zchem.writeSmiles(allocator, m, .{ .cx = true }));
        }
        try self.failed(line, out);
    }

    fn failed(self: *const Abbreviate, line: Line, out: *Io.Writer) !void {
        // A CXSMILES line keeps the rest as it is; the labels are a column.
        if (self.label_only) return line.endLine(out);
        try out.writeAll(line.rest);
        try out.writeByte('\n');
    }
};

fn abbreviateCommand(cli: *Cli) !u8 {
    var handler: Abbreviate = .{};
    var linkers = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--linkers")) {
            linkers = true;
        } else if (std.mem.eql(u8, option, "--label")) {
            handler.label_only = true;
        } else if (std.mem.eql(u8, option, "--max-coverage")) {
            const text = try cli.value("a fraction", option);
            handler.max_coverage = std.fmt.parseFloat(f64, text) catch return cli.fail("invalid fraction '{s}'", .{text});
        } else return cli.unknownOption(option);
    }
    var defs = if (linkers) try zchem.abbreviations.defaultLinkers(cli.init.gpa) else try zchem.abbreviations.defaultAbbreviations(cli.init.gpa);
    defer defs.deinit();
    handler.defs = defs.items;
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

const desc_header = "smiles\tformula\tmol_weight\texact_mass\tformal_charge\theavy_atoms\theteroatoms\trings" ++
    "\taromatic_rings\trotatable_bonds\th_bond_donors\th_bond_acceptors\tlipinski_donors\tlipinski_acceptors" ++
    "\tfraction_csp3\tstereocenters\tunspecified_stereocenters\ttpsa\tcrippen_logp\tcrippen_mr" ++
    "\tamide_bonds\tspiro_atoms\tbridgehead_atoms\tsaturated_rings\taliphatic_rings\taromatic_heterocycles" ++
    "\taromatic_carbocycles\tsaturated_heterocycles\tsaturated_carbocycles\taliphatic_heterocycles" ++
    "\taliphatic_carbocycles\theterocycles\tvalence_electrons\tradical_electrons\theavy_atom_mol_weight" ++
    "\tbalaban_j\tbertz_ct\tchi0\tchi1\tchi0v\tchi1v\tchi2v\tchi3v\tchi4v\tchi0n\tchi1n\tchi2n\tchi3n\tchi4n" ++
    "\tkappa1\tkappa2\tkappa3\thall_kier_alpha\tqed\tlabute_asa" ++
    "\tpeoe_vsa1\tpeoe_vsa2\tpeoe_vsa3\tpeoe_vsa4\tpeoe_vsa5\tpeoe_vsa6\tpeoe_vsa7\tpeoe_vsa8\tpeoe_vsa9" ++
    "\tpeoe_vsa10\tpeoe_vsa11\tpeoe_vsa12\tpeoe_vsa13\tpeoe_vsa14" ++
    "\tsmr_vsa1\tsmr_vsa2\tsmr_vsa3\tsmr_vsa4\tsmr_vsa5\tsmr_vsa6\tsmr_vsa7\tsmr_vsa8\tsmr_vsa9\tsmr_vsa10" ++
    "\tslogp_vsa1\tslogp_vsa2\tslogp_vsa3\tslogp_vsa4\tslogp_vsa5\tslogp_vsa6\tslogp_vsa7\tslogp_vsa8" ++
    "\tslogp_vsa9\tslogp_vsa10\tslogp_vsa11\tslogp_vsa12\tname\n";
/// Columns between the SMILES and the name.
const desc_columns = std.mem.count(u8, desc_header, "\t") - 1;

const Desc = struct {
    pub const thread_safe = true;

    crippen: zchem.crippen.Model,
    qed: zchem.qed.Model,

    pub fn begin(_: *const Desc, out: *Io.Writer) !void {
        try out.writeAll(desc_header);
    }

    fn molecule(self: *const Desc, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const d = try zchem.descriptors.calcAll(allocator, m);
        // The Crippen types serve logP and MR here, QED and the VSA columns
        // below: assigned once.
        const crippen_types = try allocator.alloc(?u8, m.numAtoms());
        try self.crippen.assignTypes(allocator, m, crippen_types);
        const crippen = zchem.crippen.Model.paramsOfTypes(m, crippen_types);
        try out.print("{s}\t{s}\t{d:.3}\t{d:.6}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d}\t{d}\t{d:.2}\t{d:.4}\t{d:.4}", .{
            line.smiles,                 d.formula,
            d.mol_weight,                d.exact_mass,
            d.formal_charge,             d.heavy_atoms,
            d.heteroatoms,               d.rings,
            d.aromatic_rings,            d.rotatable_bonds,
            d.h_bond_donors,             d.h_bond_acceptors,
            d.lipinski_donors,           d.lipinski_acceptors,
            d.fraction_csp3,             d.stereocenters,
            d.unspecified_stereocenters, d.tpsa,
            crippen.logp,                crippen.mr,
        });
        const k = d.ring_kinds;
        try out.print("\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.3}", .{
            d.amide_bonds,            d.spiro_atoms,            d.bridgehead_atoms,
            k.saturated,              k.aliphatic,              k.aromatic_heterocycles,
            k.aromatic_carbocycles,   k.saturated_heterocycles, k.saturated_carbocycles,
            k.aliphatic_heterocycles, k.aliphatic_carbocycles,  k.heterocycles,
            d.valence_electrons,      d.radical_electrons,      d.heavy_atom_mol_weight,
        });

        const topo = zchem.topological;
        try out.print("\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}", .{
            try topo.balabanJ(allocator, m), try topo.bertzCT(allocator, m), topo.chi0(m), topo.chi1(m),
        });
        for (0..5) |order| try out.print("\t{d:.4}", .{try topo.chiV(allocator, m, order)});
        for (0..5) |order| try out.print("\t{d:.4}", .{try topo.chiN_(allocator, m, order)});
        try out.print("\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}", .{
            try topo.kappa1(allocator, m),
            try topo.kappa2(allocator, m),
            try topo.kappa3(allocator, m),
            try topo.hallKierAlpha(allocator, m),
        });
        try out.print("\t{d:.4}\t{d:.4}", .{
            zchem.qed.fromProperties(try self.qed.properties(allocator, m, crippen.logp), zchem.qed.weights_mean),
            try zchem.surface.labuteAsa(allocator, m),
        });
        const contribs = try allocator.alloc(f64, 2 * m.numAtoms());
        const logp_contribs = contribs[0..m.numAtoms()];
        const mr_contribs = contribs[m.numAtoms()..];
        zchem.crippen.Model.contribsOfTypes(m, crippen_types, logp_contribs, mr_contribs);
        const vsa = try zchem.surface.vsaOfContribs(allocator, m, logp_contribs, mr_contribs);
        for (vsa.peoe) |v| try out.print("\t{d:.4}", .{v});
        for (vsa.smr) |v| try out.print("\t{d:.4}", .{v});
        for (vsa.slogp) |v| try out.print("\t{d:.4}", .{v});
        try line.endRow(out);
    }

    fn failed(_: *const Desc, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        try out.splatByteAll('\t', desc_columns);
        try line.endRow(out);
    }
};

const RdkitDesc = struct {
    pub const thread_safe = true;

    calculator: zchem.rdkit_descriptors.Calculator,

    pub fn begin(_: *const RdkitDesc, out: *Io.Writer) !void {
        try out.writeAll("smiles");
        for (zchem.rdkit_descriptors.names) |name| try out.print("\t{s}", .{name});
        try out.writeAll("\tname\n");
    }

    fn molecule(self: *const RdkitDesc, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const values = try allocator.alloc(f64, zchem.rdkit_descriptors.names.len);
        try self.calculator.calc(allocator, m, values);
        try out.writeAll(line.smiles);
        for (values) |x| {
            try out.writeByte('\t');
            // Shortest text that reads back as the same double.
            if (!std.math.isNan(x)) try out.print("{d}", .{x});
        }
        try line.endRow(out);
    }

    fn failed(_: *const RdkitDesc, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        try out.splatByteAll('\t', zchem.rdkit_descriptors.names.len);
        try line.endRow(out);
    }
};

fn rdkitDesc(cli: *Cli, path: ?[]const u8) !u8 {
    const gpa = cli.init.gpa;
    var handler: RdkitDesc = .{ .calculator = try .init(gpa) };
    defer handler.calculator.deinit();
    return cli.forEachLine(path, .{}, &handler);
}

fn desc(cli: *Cli) !u8 {
    var rdkit_names = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--rdkit")) {
            rdkit_names = true;
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    if (rdkit_names) return rdkitDesc(cli, path);
    var handler: Desc = .{ .crippen = try .init(cli.init.gpa), .qed = undefined };
    defer handler.crippen.deinit();
    handler.qed = try .init(cli.init.gpa);
    defer handler.qed.deinit();
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

const Mordred = struct {
    pub const thread_safe = true;

    calculator: zchem.mordred.Calculator,

    pub fn begin(_: *const Mordred, out: *Io.Writer) !void {
        try out.writeAll("smiles");
        for (zchem.mordred.names) |name| try out.print("\t{s}", .{name});
        try out.writeAll("\tname\n");
    }

    fn molecule(self: *const Mordred, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const values = try allocator.alloc(zchem.mordred.Value, zchem.mordred.names.len);
        try self.calculator.calc(allocator, m, values);
        try out.writeAll(line.smiles);
        for (values) |v| {
            try out.writeByte('\t');
            // Shortest text that reads back as the same double.
            if (v.get()) |x| try out.print("{d}", .{x});
        }
        try line.endRow(out);
    }

    fn failed(_: *const Mordred, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        try out.splatByteAll('\t', zchem.mordred.names.len);
        try line.endRow(out);
    }
};

fn mordred(cli: *Cli) !u8 {
    var list_names = false;
    var with_3d = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--names")) {
            list_names = true;
        } else if (std.mem.eql(u8, option, "--3d")) {
            with_3d = true;
        } else return cli.unknownOption(option);
    }
    if (list_names) {
        const list = if (with_3d) zchem.mordred.names_3d else zchem.mordred.names;
        for (list) |name| try cli.stdout.print("{s}\n", .{name});
        return 0;
    }
    if (with_3d) return mordred3D(cli);
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    const gpa = cli.init.gpa;
    var handler: Mordred = .{ .calculator = try .init(gpa) };
    defer handler.calculator.deinit();
    return cli.forEachLine(path, .{}, &handler);
}

/// `zchem mordred --3d`: the 2D and 3D descriptors of the records of an SD
/// file, read with their hydrogen atoms; the first column is the SMILES of
/// the record, the last its name.
fn mordred3D(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    const names = zchem.mordred.names_3d;
    var calculator = try zchem.mordred.Calculator.init(gpa);
    defer calculator.deinit();
    const values = try gpa.alloc(zchem.mordred.Value, names.len);
    defer gpa.free(values);
    var input: SdInput = undefined;
    try input.open(cli, if (cli.n_positional > 0) cli.positional[0] else null);
    defer input.deinit(gpa);
    try cli.stdout.writeAll("smiles");
    for (names) |name| try cli.stdout.print("\t{s}", .{name});
    try cli.stdout.writeAll("\tname\n");
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        var record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => {
                failures += 1;
                try cli.stdout.splatByteAll('\t', names.len);
                try cli.stdout.writeAll("\t\n");
                continue;
            },
            else => return err,
        }) orelse break;
        defer record.deinit();
        const arena = arena_state.allocator();
        var heavy = try record.mol.clone(arena);
        try zchem.hydrogens.removeHs(&heavy);
        try cli.stdout.writeAll(try zchem.writeSmiles(arena, &heavy, .{}));
        try calculator.calc3D(gpa, &record.mol, values);
        for (values) |v| {
            try cli.stdout.writeByte('\t');
            if (v.get()) |x| try cli.stdout.print("{d}", .{x});
        }
        try cli.stdout.print("\t{s}\n", .{record.name});
    }
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------

const Cip = struct {
    pub const thread_safe = true;

    fn molecule(self: *const Cip, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const labels = try zchem.cip.assign(allocator, m, .{});
        var first = true;
        for (labels.atoms, 0..) |label, i| {
            if (label == .none) continue;
            if (!first) try out.writeByte(' ');
            first = false;
            try out.print("{d}:{s}", .{ i, label.text() });
        }
        for (labels.bonds, m.bonds.items) |label, b| {
            if (label == .none) continue;
            if (!first) try out.writeByte(' ');
            first = false;
            try out.print("{d}-{d}:{s}", .{ b.begin, b.end, label.text() });
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Cip, line: Line, out: *Io.Writer) !void {
        try out.writeByte('\t');
        try out.writeAll(line.smiles);
        try line.endLine(out);
    }
};

fn cip(cli: *Cli) !u8 {
    while (try cli.nextOption(1)) |option| return cli.unknownOption(option);
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &Cip{});
}

// ---------------------------------------------------------------------------

const max_fp_size = 1 << 24;

const FpOptions = struct {
    morgan: zchem.fingerprint.MorganOptions = .{},
    size: usize = 2048,
    /// Compiled feature patterns, set with --features.
    features: zchem.fingerprint.feature.Patterns = undefined,

    /// Handles the options shared by `fp` and `sim`; false if `option` is
    /// not one of them.
    fn parse(self: *FpOptions, cli: *Cli, option: []const u8) Cli.Error!bool {
        if (std.mem.eql(u8, option, "--radius")) {
            self.morgan.radius = try cli.intValue(u8, "radius", option);
        } else if (std.mem.eql(u8, option, "--size")) {
            self.size = try cli.intValue(usize, "size", option);
            if (self.size == 0 or self.size > max_fp_size) {
                return cli.fail("size must be between 1 and {d}", .{max_fp_size});
            }
        } else if (std.mem.eql(u8, option, "--features")) {
            self.morgan.features = true;
        } else if (std.mem.eql(u8, option, "--chirality")) {
            self.morgan.include_chirality = true;
        } else return false;
        return true;
    }

    /// Compiles what the options need; `self` must not move afterwards.
    fn prepare(self: *FpOptions, gpa: std.mem.Allocator) !void {
        if (!self.morgan.features) return;
        self.features = try .init(gpa);
        self.morgan.feature_patterns = &self.features;
    }

    fn deinit(self: *FpOptions) void {
        if (self.morgan.features) self.features.deinit();
    }
};

const Fp = struct {
    pub const thread_safe = true;

    options: FpOptions = .{},
    format: Format = .hex,
    kind: Kind = .morgan,
    count_simulation: bool = true,
    /// gobbi, pharm2d: distances weighted by bond order.
    bond_order: bool = false,
    /// Compiled patterns, set for the kind in use.
    pattern: zchem.fingerprint.pattern.Generator = undefined,
    maccs: zchem.fingerprint.maccs.Generator = undefined,
    erg: zchem.fingerprint.erg.Generator = undefined,
    sig: zchem.fingerprint.pharm2d.SigFactory = undefined,
    mhfp: zchem.fingerprint.mhfp.Encoder = undefined,
    tmap: zchem.fingerprint.map4.Tmap = undefined,
    /// Options of the full Morgan generator and of the additional output.
    ext: Ext = .{},

    const Ext = struct {
        no_bond_types: bool = false,
        no_ring_membership: bool = false,
        only_nonzero: bool = false,
        redundant: bool = false,
        from_atoms_field: bool = false,
        ignore_atoms_field: bool = false,
        count_simulation: bool = false,
        additional: ?zchem.fingerprint.output.Kind = null,
        /// map4: write the shingles instead of the MinHash.
        shingles: bool = false,
        /// map4: TMAP's MinHash (the reference's numbers) instead of MHFP's.
        tmap_minhash: bool = false,
        /// rdkit: RDKitFPGenerator's minPath, maxPath, numBitsPerFeature
        /// and useHs=False (null: the default).
        min_path: ?u32 = null,
        max_path: ?u32 = null,
        bits_per_feature: ?u32 = null,
        no_hs: bool = false,

        fn active(self: Ext) bool {
            const plain: Ext = .{ .shingles = self.shingles, .tmap_minhash = self.tmap_minhash };
            return !std.meta.eql(self, plain);
        }
    };

    const Format = enum { hex, bits, counts };
    const Kind = enum { morgan, pattern, rdkit, maccs, atompair, torsion, layered, erg, gobbi, pharm2d, mhfp, secfp, mqn, map4 };

    /// Types written as a list of numbers: no --format, --size or counts.
    fn isValueList(kind: Kind) bool {
        return kind == .erg or kind == .mhfp or kind == .mqn or kind == .map4;
    }

    fn isPharmacophore(kind: Kind) bool {
        return kind == .gobbi or kind == .pharm2d;
    }

    fn countBounds(self: *const Fp) ?[]const u32 {
        return if (self.count_simulation) &zchem.fingerprint.default_count_bounds else null;
    }

    fn atomPairOptions(self: *const Fp) zchem.fingerprint.atom_pair.Options {
        return .{ .include_chirality = self.options.morgan.include_chirality, .count_bounds = self.countBounds() };
    }

    fn torsionOptions(self: *const Fp) zchem.fingerprint.torsion.Options {
        return .{ .include_chirality = self.options.morgan.include_chirality, .count_bounds = self.countBounds() };
    }

    fn writeCounts(out: *Io.Writer, items: anytype) !void {
        for (items, 0..) |item, i| {
            if (i > 0) try out.writeByte(',');
            try out.print("{d}:{d}", .{ item.code, item.count });
        }
    }

    /// Morgan through the generator that has every RDKit option, and the
    /// additional output tables.
    fn morganGenerator(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const fingerprint = zchem.fingerprint;
        const generator = fingerprint.morgan_generator;
        const morgan = self.options.morgan;
        var options: generator.Options = .{
            .radius = morgan.radius,
            .features = morgan.features,
            .feature_patterns = morgan.feature_patterns,
            .include_chirality = morgan.include_chirality,
            .use_bond_types = !self.ext.no_bond_types,
            .include_ring_membership = !self.ext.no_ring_membership,
            .only_nonzero_invariants = self.ext.only_nonzero,
            .include_redundant_environments = self.ext.redundant,
        };
        if (self.ext.from_atoms_field) {
            var from: std.ArrayList(zchem.mol.AtomIdx) = .empty;
            var fields = std.mem.tokenizeAny(u8, line.rest, " \t");
            var atoms = std.mem.tokenizeScalar(u8, fields.next() orelse "", ',');
            while (atoms.next()) |text| {
                const atom = std.fmt.parseInt(zchem.mol.AtomIdx, text, 10) catch continue;
                if (atom < m.numAtoms()) try from.append(allocator, atom);
            }
            options.from_atoms = from.items;
        }
        const bounds: ?[]const u32 = if (self.ext.count_simulation) &fingerprint.default_count_bounds else null;
        if (self.ext.additional) |kind| {
            var table = try generator.additionalOutput(allocator, m, options, self.options.size, bounds);
            defer table.deinit();
            try fingerprint.output.writeTable(allocator, out, &table, kind);
        } else if (self.format == .counts) {
            try writeCounts(out, (try generator.counts(allocator, m, options)).items);
        } else {
            const size = self.options.size;
            const words = try allocator.alloc(u64, fingerprint.wordCount(size));
            try generator.bits(allocator, m, options, size, bounds, words);
            if (self.format == .hex) {
                try fingerprint.writeHex(out, words, size);
            } else {
                var first = true;
                for (words, 0..) |word, w| {
                    var rest = word;
                    while (rest != 0) : (rest &= rest - 1) {
                        if (!first) try out.writeByte(',');
                        first = false;
                        try out.print("{d}", .{w * 64 + @ctz(rest)});
                    }
                }
            }
        }
        try self.failed(line, out);
    }

    /// The atoms in the `field`-th whitespace-separated field after the
    /// SMILES, comma-separated, as indices into the molecule.
    fn atomField(allocator: std.mem.Allocator, m: *const zchem.Mol, line: Line, field: usize) ![]zchem.mol.AtomIdx {
        var fields = std.mem.tokenizeAny(u8, line.rest, " \t");
        var text: []const u8 = "";
        for (0..field + 1) |_| text = fields.next() orelse "";
        var from: std.ArrayList(zchem.mol.AtomIdx) = .empty;
        var atoms = std.mem.tokenizeScalar(u8, text, ',');
        while (atoms.next()) |item| {
            const atom = std.fmt.parseInt(zchem.mol.AtomIdx, item, 10) catch continue;
            if (atom < m.numAtoms()) try from.append(allocator, atom);
        }
        return from.items;
    }

    fn writeBitList(out: *Io.Writer, words: []const u64) !void {
        var first = true;
        for (words, 0..) |word, w| {
            var rest = word;
            while (rest != 0) : (rest &= rest - 1) {
                if (!first) try out.writeByte(',');
                first = false;
                try out.print("{d}", .{w * 64 + @ctz(rest)});
            }
        }
    }

    /// The subgraph options of the RDKit fingerprint (`--min-path`,
    /// `--max-path`, `--bits-per-feature`, `--no-hs`, `--no-bond-types`).
    fn rdkitOptions(self: *const Fp) zchem.fingerprint.rdkit.Options {
        const defaults: zchem.fingerprint.rdkit.Options = .{};
        return .{
            .min_path = self.ext.min_path orelse defaults.min_path,
            .max_path = self.ext.max_path orelse defaults.max_path,
            .bits_per_feature = self.ext.bits_per_feature orelse defaults.bits_per_feature,
            .use_hs = !self.ext.no_hs,
            .use_bond_order = !self.ext.no_bond_types,
        };
    }

    /// The RDKit fingerprint with its subgraph options, `fromAtoms`,
    /// `ignoreAtoms`, count simulation and the additional output.
    fn rdkitGenerator(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const fingerprint = zchem.fingerprint;
        var field: usize = 0;
        var options = self.rdkitOptions();
        options.count_bounds = if (self.ext.count_simulation) &fingerprint.default_count_bounds else null;
        if (self.ext.from_atoms_field) {
            options.from_atoms = try atomField(allocator, m, line, field);
            field += 1;
        }
        if (self.ext.ignore_atoms_field) options.ignore_atoms = try atomField(allocator, m, line, field);
        const size = self.options.size;
        if (self.ext.additional) |kind| {
            var table = try fingerprint.rdkit.additionalOutput(allocator, m, options, size);
            defer table.deinit();
            try fingerprint.output.writeTable(allocator, out, &table, kind);
        } else if (self.format == .counts) {
            try writeCounts(out, (try fingerprint.rdkit.counts(allocator, m, options)).items);
        } else {
            const words = try allocator.alloc(u64, fingerprint.wordCount(size));
            try fingerprint.rdkit.bits(allocator, m, options, size, words);
            if (self.format == .hex) try fingerprint.writeHex(out, words, size) else try writeBitList(out, words);
        }
        try self.failed(line, out);
    }

    /// Atom pairs and torsions with `fromAtoms`, `ignoreAtoms` and the
    /// additional output.
    fn pairGenerator(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const fingerprint = zchem.fingerprint;
        var field: usize = 0;
        var from: ?[]zchem.mol.AtomIdx = null;
        var ignore: ?[]zchem.mol.AtomIdx = null;
        if (self.ext.from_atoms_field) {
            from = try atomField(allocator, m, line, field);
            field += 1;
        }
        if (self.ext.ignore_atoms_field) ignore = try atomField(allocator, m, line, field);
        const size = self.options.size;
        const chirality = self.options.morgan.include_chirality;
        if (self.kind == .atompair) {
            const options: fingerprint.atom_pair.Options = .{
                .include_chirality = chirality,
                .count_bounds = self.countBounds(),
                .from_atoms = from,
                .ignore_atoms = ignore,
            };
            if (self.ext.additional) |kind| {
                var table = try fingerprint.atom_pair.additionalOutput(allocator, m, options, size);
                defer table.deinit();
                try fingerprint.output.writeTable(allocator, out, &table, kind);
            } else if (self.format == .counts) {
                try writeCounts(out, (try fingerprint.atom_pair.counts(allocator, m, options)).items);
            } else {
                const words = try allocator.alloc(u64, fingerprint.wordCount(size));
                try fingerprint.atom_pair.bits(allocator, m, options, size, words);
                if (self.format == .hex) try fingerprint.writeHex(out, words, size) else try writeBitList(out, words);
            }
        } else {
            const options: fingerprint.torsion.Options = .{
                .include_chirality = chirality,
                .count_bounds = self.countBounds(),
                .from_atoms = from,
                .ignore_atoms = ignore,
            };
            if (self.ext.additional) |kind| {
                var table = try fingerprint.torsion.additionalOutput(allocator, m, options, size);
                defer table.deinit();
                try fingerprint.output.writeTable(allocator, out, &table, kind);
            } else if (self.format == .counts) {
                try writeCounts(out, (try fingerprint.torsion.counts(allocator, m, options)).items);
            } else {
                const words = try allocator.alloc(u64, fingerprint.wordCount(size));
                try fingerprint.torsion.bits(allocator, m, options, size, words);
                if (self.format == .hex) try fingerprint.writeHex(out, words, size) else try writeBitList(out, words);
            }
        }
        try self.failed(line, out);
    }

    fn molecule(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const fingerprint = zchem.fingerprint;
        if (self.kind == .morgan and self.ext.active()) return self.morganGenerator(allocator, m, line, out);
        if ((self.kind == .atompair or self.kind == .torsion) and self.ext.active()) return self.pairGenerator(allocator, m, line, out);
        if (self.kind == .rdkit and self.ext.active()) return self.rdkitGenerator(allocator, m, line, out);
        if (self.kind == .map4) {
            if (self.ext.shingles) {
                var arena_state = std.heap.ArenaAllocator.init(allocator);
                defer arena_state.deinit();
                for (try fingerprint.map4.shingles(arena_state.allocator(), m, .{}), 0..) |text, i| {
                    if (i > 0) try out.writeByte(0x1f);
                    try out.writeAll(text);
                }
            } else if (self.ext.tmap_minhash) {
                const values = try allocator.alloc(u32, self.tmap.permutations());
                try fingerprint.map4.encodeTmap(&self.tmap, allocator, m, .{}, values);
                for (values, 0..) |x, i| {
                    if (i > 0) try out.writeByte(',');
                    try out.print("{d}", .{x});
                }
            } else {
                const values = try allocator.alloc(u32, self.mhfp.permutations());
                try fingerprint.map4.encode(&self.mhfp, allocator, m, .{}, values);
                for (values, 0..) |x, i| {
                    if (i > 0) try out.writeByte(',');
                    try out.print("{d}", .{x});
                }
            }
        } else if (self.kind == .erg) {
            const values = try allocator.alloc(f64, fingerprint.erg.default_length);
            try self.erg.compute(allocator, m, .{}, values);
            for (values, 0..) |x, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d}", .{x});
            }
        } else if (self.kind == .mqn) {
            const values = try fingerprint.mqn.compute(m);
            for (values, 0..) |x, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d}", .{x});
            }
        } else if (self.kind == .mhfp) {
            const values = try allocator.alloc(u32, self.mhfp.permutations());
            try self.mhfp.encode(allocator, m, .{}, values);
            for (values, 0..) |x, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d}", .{x});
            }
        } else if (isPharmacophore(self.kind)) {
            const counts = try self.sig.counts(allocator, m);
            if (self.format == .counts) {
                try writeCounts(out, counts.items);
            } else for (counts.items, 0..) |item, i| {
                if (i > 0) try out.writeByte(',');
                try out.print("{d}", .{item.code});
            }
        } else if (self.format == .counts) {
            switch (self.kind) {
                .morgan => try writeCounts(out, (try fingerprint.morganCounts(allocator, m, self.options.morgan)).items),
                .rdkit => try writeCounts(out, (try fingerprint.rdkit.counts(allocator, m, .{})).items),
                .atompair => try writeCounts(out, (try fingerprint.atom_pair.counts(allocator, m, self.atomPairOptions())).items),
                .torsion => try writeCounts(out, (try fingerprint.torsion.counts(allocator, m, self.torsionOptions())).items),
                .pattern, .maccs, .layered, .erg, .gobbi, .pharm2d, .mhfp, .secfp, .mqn, .map4 => unreachable,
            }
        } else {
            const size = self.bitSize();
            const words = try allocator.alloc(u64, fingerprint.wordCount(size));
            try self.bits(allocator, m, words);
            if (self.format == .hex) {
                try fingerprint.writeHex(out, words, size);
            } else {
                var first = true;
                for (words, 0..) |word, w| {
                    var rest = word;
                    while (rest != 0) : (rest &= rest - 1) {
                        if (!first) try out.writeByte(',');
                        first = false;
                        try out.print("{d}", .{w * 64 + @ctz(rest)});
                    }
                }
            }
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Fp, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }

    /// Types with a bit vector, which `bits` computes.
    fn hasBits(kind: Kind) bool {
        return switch (kind) {
            .morgan, .pattern, .rdkit, .maccs, .atompair, .torsion, .layered, .secfp => true,
            .erg, .gobbi, .pharm2d, .mhfp, .mqn, .map4 => false,
        };
    }

    /// Types with an unfolded count form, which `countFingerprint` computes.
    fn hasCounts(kind: Kind) bool {
        return kind == .morgan or kind == .rdkit or kind == .atompair or kind == .torsion;
    }

    fn bitSize(self: *const Fp) usize {
        return if (self.kind == .maccs) zchem.fingerprint.maccs.bit_count else self.options.size;
    }

    /// The bit vector of `m` (`bitSize()` bits; `hasBits(self.kind)`).
    fn bits(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol, words: []u64) !void {
        const fingerprint = zchem.fingerprint;
        const size = self.bitSize();
        switch (self.kind) {
            .morgan => try fingerprint.morganBits(allocator, m, self.options.morgan, size, words),
            .pattern => try self.pattern.bits(allocator, m, size, words),
            .rdkit => try fingerprint.rdkit.bits(allocator, m, self.rdkitOptions(), size, words),
            .maccs => @memcpy(words, &(try self.maccs.bits(allocator, m)).words),
            .atompair => try fingerprint.atom_pair.bits(allocator, m, self.atomPairOptions(), size, words),
            .torsion => try fingerprint.torsion.bits(allocator, m, self.torsionOptions(), size, words),
            .layered => try fingerprint.layered.bits(allocator, m, .{}, size, words),
            .secfp => try fingerprint.mhfp.secfp(allocator, m, .{}, size, words),
            .erg, .gobbi, .pharm2d, .mhfp, .mqn, .map4 => unreachable,
        }
    }

    /// The unfolded count fingerprint of `m` (`hasCounts(self.kind)`), with
    /// 64-bit codes for every type.
    fn countFingerprint(self: *const Fp, allocator: std.mem.Allocator, m: *zchem.Mol) !zchem.fingerprint.CountFingerprint64 {
        const fingerprint = zchem.fingerprint;
        const narrow = switch (self.kind) {
            .morgan => try fingerprint.morganCounts(allocator, m, self.options.morgan),
            .rdkit => try fingerprint.rdkit.counts(allocator, m, self.rdkitOptions()),
            .atompair => return fingerprint.atom_pair.counts(allocator, m, self.atomPairOptions()),
            .torsion => return fingerprint.torsion.counts(allocator, m, self.torsionOptions()),
            else => unreachable,
        };
        const items = try allocator.alloc(fingerprint.CountFingerprint64.Item, narrow.items.len);
        for (items, narrow.items) |*wide, item| wide.* = .{ .code = item.code, .count = item.count };
        return .{ .allocator = allocator, .items = items };
    }

    /// What the options of `fp` gave, for `check`.
    const Given = struct { radius: bool = false, size: bool = false, format: bool = false };

    /// Handles an option of `fp` (also read by `sim`); false if `option` is
    /// not one.
    fn parseOption(self: *Fp, cli: *Cli, option: []const u8, given: *Given) Cli.Error!bool {
        if (try self.options.parse(cli, option)) {
            given.radius = given.radius or std.mem.eql(u8, option, "--radius");
            given.size = given.size or std.mem.eql(u8, option, "--size");
        } else if (std.mem.eql(u8, option, "--format")) {
            const text = try cli.value("a format", option);
            self.format = std.meta.stringToEnum(Format, text) orelse
                return cli.fail("unknown format '{s}'", .{text});
            given.format = true;
        } else if (std.mem.eql(u8, option, "--type")) {
            const text = try cli.value("a fingerprint type", option);
            self.kind = std.meta.stringToEnum(Kind, text) orelse
                return cli.fail("unknown fingerprint type '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--no-count-simulation")) {
            self.count_simulation = false;
        } else if (std.mem.eql(u8, option, "--bond-order")) {
            self.bond_order = true;
        } else if (std.mem.eql(u8, option, "--no-bond-types")) {
            self.ext.no_bond_types = true;
        } else if (std.mem.eql(u8, option, "--no-ring-membership")) {
            self.ext.no_ring_membership = true;
        } else if (std.mem.eql(u8, option, "--only-nonzero")) {
            self.ext.only_nonzero = true;
        } else if (std.mem.eql(u8, option, "--redundant")) {
            self.ext.redundant = true;
        } else if (std.mem.eql(u8, option, "--from-atoms-field")) {
            self.ext.from_atoms_field = true;
        } else if (std.mem.eql(u8, option, "--ignore-atoms-field")) {
            self.ext.ignore_atoms_field = true;
        } else if (std.mem.eql(u8, option, "--count-simulation")) {
            self.ext.count_simulation = true;
        } else if (std.mem.eql(u8, option, "--min-path")) {
            self.ext.min_path = try cli.intValue(u32, "number of bonds", option);
        } else if (std.mem.eql(u8, option, "--max-path")) {
            self.ext.max_path = try cli.intValue(u32, "number of bonds", option);
        } else if (std.mem.eql(u8, option, "--bits-per-feature")) {
            self.ext.bits_per_feature = try cli.intValue(u32, "number of bits", option);
        } else if (std.mem.eql(u8, option, "--no-hs")) {
            self.ext.no_hs = true;
        } else if (std.mem.eql(u8, option, "--shingles")) {
            self.ext.shingles = true;
        } else if (std.mem.eql(u8, option, "--minhash")) {
            const text = try cli.value("tmap or mhfp", option);
            if (std.mem.eql(u8, text, "tmap")) {
                self.ext.tmap_minhash = true;
            } else if (!std.mem.eql(u8, text, "mhfp")) return cli.fail("unknown MinHash '{s}' (tmap or mhfp)", .{text});
        } else if (std.mem.eql(u8, option, "--additional")) {
            const text = try cli.value("a table", option);
            self.ext.additional = std.meta.stringToEnum(zchem.fingerprint.output.Kind, text) orelse
                return cli.fail("unknown table '{s}'", .{text});
        } else return false;
        return true;
    }

    /// Rejects options that do not apply to the type.
    fn check(self: *Fp, cli: *Cli, given: Given) Cli.Error!void {
        const kind_name = @tagName(self.kind);
        if (given.radius and self.kind != .morgan) {
            return cli.fail("--radius does not apply to {s} fingerprints", .{kind_name});
        }
        if (self.options.morgan.features and self.kind != .morgan) {
            return cli.fail("--features does not apply to {s} fingerprints", .{kind_name});
        }
        const chiral_kind = self.kind == .morgan or self.kind == .atompair or self.kind == .torsion;
        if (self.options.morgan.include_chirality and !chiral_kind) {
            return cli.fail("--chirality does not apply to {s} fingerprints", .{kind_name});
        }
        if (self.ext.active() and !chiral_kind and self.kind != .rdkit) {
            return cli.fail("the generator options do not apply to {s} fingerprints", .{kind_name});
        }
        // The atom-pair and torsion generators read the atom fields and the
        // additional output only; Morgan has no --ignore-atoms-field.
        if ((self.kind == .atompair or self.kind == .torsion) and
            (self.ext.no_bond_types or self.ext.no_ring_membership or self.ext.only_nonzero or self.ext.redundant or self.ext.count_simulation))
        {
            return cli.fail("the generator options of {s} fingerprints are --from-atoms-field, --ignore-atoms-field and --additional", .{kind_name});
        }
        if (self.kind == .morgan and self.ext.ignore_atoms_field) {
            return cli.fail("--ignore-atoms-field does not apply to morgan fingerprints", .{});
        }
        if (self.kind == .rdkit and (self.ext.no_ring_membership or self.ext.only_nonzero or self.ext.redundant)) {
            return cli.fail("rdkit fingerprints take --min-path, --max-path, --bits-per-feature, --no-hs, --no-bond-types, --from-atoms-field, --ignore-atoms-field, --count-simulation and --additional only", .{});
        }
        const path_options = self.ext.min_path != null or self.ext.max_path != null or self.ext.bits_per_feature != null or self.ext.no_hs;
        if (path_options and self.kind != .rdkit) {
            return cli.fail("--min-path, --max-path, --bits-per-feature and --no-hs apply to rdkit only", .{});
        }
        if (self.kind == .rdkit) {
            const o = self.rdkitOptions();
            if (o.min_path < 1 or o.min_path > o.max_path or o.max_path > zchem.fingerprint.rdkit.max_path_limit) {
                return cli.fail("need 1 <= --min-path <= --max-path <= {d}", .{zchem.fingerprint.rdkit.max_path_limit});
            }
            if (o.bits_per_feature < 1 or o.bits_per_feature > zchem.fingerprint.rdkit.max_bits_per_feature) {
                return cli.fail("--bits-per-feature must be between 1 and {d}", .{zchem.fingerprint.rdkit.max_bits_per_feature});
            }
        }
        if (self.ext.shingles and self.kind != .map4) {
            return cli.fail("--shingles applies to map4 only", .{});
        }
        if (self.ext.tmap_minhash and self.kind != .map4) {
            return cli.fail("--minhash applies to map4 only", .{});
        }
        if (!self.count_simulation and self.kind != .atompair and self.kind != .torsion) {
            return cli.fail("--no-count-simulation does not apply to {s} fingerprints", .{kind_name});
        }
        const simulated = ((self.kind == .atompair or self.kind == .torsion) and self.count_simulation) or
            ((self.kind == .morgan or self.kind == .rdkit) and self.ext.count_simulation);
        const bounds = &zchem.fingerprint.default_count_bounds;
        // Unfolded counts are never folded; the additional output is.
        const folded = self.format != .counts or self.ext.additional != null;
        if (simulated and folded and !zchem.fingerprint.validFoldSize(self.options.size, bounds)) {
            return cli.fail("--size must be at least {d} with count simulation (--no-count-simulation for atompair and torsion)", .{bounds.len + 1});
        }
        if (given.format and isValueList(self.kind)) {
            return cli.fail("--format does not apply to {s} fingerprints", .{kind_name});
        }
        if (self.bond_order and !isPharmacophore(self.kind)) {
            return cli.fail("--bond-order applies to gobbi and pharm2d only", .{});
        }
        if (isPharmacophore(self.kind)) {
            if (!given.format) self.format = .bits;
            if (self.format == .hex) return cli.fail("{s} fingerprints are written as bits or counts", .{kind_name});
        }
        if (given.size and (self.kind == .maccs or isValueList(self.kind) or isPharmacophore(self.kind))) {
            return cli.fail("--size does not apply to {s} fingerprints", .{kind_name});
        }
        if (self.format == .counts and (self.kind == .pattern or self.kind == .maccs or self.kind == .layered or self.kind == .secfp)) {
            return cli.fail("{s} fingerprints have no count form", .{kind_name});
        }
    }

    /// Compiles what the type and the options need; `self` must not move
    /// afterwards.
    fn prepare(self: *Fp, gpa: std.mem.Allocator) !void {
        switch (self.kind) {
            .pattern => self.pattern = try .init(gpa),
            .maccs => self.maccs = try .init(gpa),
            .erg => self.erg = try .init(gpa),
            .gobbi => self.sig = try zchem.fingerprint.pharm2d.gobbi(gpa),
            .pharm2d => self.sig = try zchem.fingerprint.pharm2d.base(gpa),
            .mhfp => self.mhfp = try .init(gpa, zchem.fingerprint.mhfp.default_permutations, zchem.fingerprint.mhfp.default_seed),
            .map4 => if (self.ext.tmap_minhash) {
                self.tmap = try .init(gpa, zchem.fingerprint.map4.default_permutations, zchem.fingerprint.map4.Tmap.default_seed);
            } else {
                self.mhfp = try .init(gpa, zchem.fingerprint.map4.default_permutations, zchem.fingerprint.mhfp.default_seed);
            },
            .morgan, .rdkit, .atompair, .torsion, .layered, .secfp, .mqn => {},
        }
        if (isPharmacophore(self.kind)) self.sig.include_bond_order = self.bond_order;
        try self.options.prepare(gpa);
    }

    fn deinit(self: *Fp) void {
        self.options.deinit();
        switch (self.kind) {
            .pattern => self.pattern.deinit(),
            .maccs => self.maccs.deinit(),
            .erg => self.erg.deinit(),
            .gobbi, .pharm2d => self.sig.deinit(),
            .mhfp => self.mhfp.deinit(),
            .map4 => if (self.ext.tmap_minhash) self.tmap.deinit() else self.mhfp.deinit(),
            .morgan, .rdkit, .atompair, .torsion, .layered, .secfp, .mqn => {},
        }
    }
};

fn fp(cli: *Cli) !u8 {
    var handler: Fp = .{};
    var given: Fp.Given = .{};
    while (try cli.nextOption(1)) |option| {
        if (!try handler.parseOption(cli, option, &given)) return cli.unknownOption(option);
    }
    try handler.check(cli, given);
    try handler.prepare(cli.init.gpa);
    defer handler.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

const Sim = struct {
    pub const thread_safe = true;

    /// The fingerprint type and its options, as for `fp`.
    fp: Fp = .{},
    use_dice: bool = false,
    /// Set with --metric.
    metric: ?zchem.fingerprint.Metric = null,
    /// Decimals written.
    digits: u8 = 4,
    /// Weights of the query and the molecule for Tversky similarity.
    tversky: ?[2]f64 = null,
    use_counts: bool = false,
    query_bits: []const u64 = &.{},
    query_counts: zchem.fingerprint.CountFingerprint64 = undefined,

    fn molecule(self: *const Sim, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const fingerprint = zchem.fingerprint;
        var similarity: f64 = undefined;
        if (self.use_counts) {
            const counts = try self.fp.countFingerprint(allocator, m);
            similarity = if (self.tversky) |w|
                self.query_counts.tversky(counts, w[0], w[1])
            else if (self.use_dice)
                self.query_counts.dice(counts)
            else
                self.query_counts.tanimoto(counts);
        } else {
            const words = try allocator.alloc(u64, self.query_bits.len);
            try self.fp.bits(allocator, m, words);
            similarity = if (self.tversky) |w|
                fingerprint.tversky(self.query_bits, words, w[0], w[1])
            else if (self.metric) |metric|
                metric.of(self.query_bits, words, self.fp.bitSize())
            else if (self.use_dice)
                fingerprint.dice(self.query_bits, words)
            else
                fingerprint.tanimoto(self.query_bits, words);
        }
        try out.print("{d:.[1]}", .{ similarity, self.digits });
        try self.failed(line, out);
    }

    fn failed(_: *const Sim, line: Line, out: *Io.Writer) !void {
        try out.print("\t{s}", .{line.smiles});
        try line.endLine(out);
    }
};

fn sim(cli: *Cli) !u8 {
    var handler: Sim = .{};
    var given: Fp.Given = .{};
    while (try cli.nextOption(2)) |option| {
        if (try handler.fp.parseOption(cli, option, &given)) continue;
        if (std.mem.eql(u8, option, "--dice")) {
            handler.use_dice = true;
        } else if (std.mem.eql(u8, option, "--counts")) {
            handler.use_counts = true;
        } else if (std.mem.eql(u8, option, "--metric")) {
            const text = try cli.value("a similarity measure", option);
            handler.metric = std.meta.stringToEnum(zchem.fingerprint.Metric, text) orelse
                return cli.fail("unknown similarity measure '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--digits")) {
            handler.digits = try cli.intValue(u8, "digits", option);
            if (handler.digits > 17) return cli.fail("at most 17 digits", .{});
        } else if (std.mem.eql(u8, option, "--tversky")) {
            const text = try cli.value("two weights", option);
            var it = std.mem.splitScalar(u8, text, ',');
            var w: [2]f64 = undefined;
            for (&w) |*x| {
                const part = it.next() orelse return cli.fail("--tversky needs two weights, as A,B", .{});
                x.* = std.fmt.parseFloat(f64, part) catch return cli.fail("invalid weight '{s}'", .{part});
                if (!(x.* >= 0 and x.* <= 1)) return cli.fail("weights must be between 0 and 1", .{});
            }
            if (it.next() != null) return cli.fail("--tversky needs two weights, as A,B", .{});
            handler.tversky = w;
        } else return cli.unknownOption(option);
    }
    const kind = handler.fp.kind;
    if (given.format or handler.fp.ext.active() or handler.fp.ext.shingles) {
        return cli.fail("--format, --additional, --shingles and the generator options are for fp only", .{});
    }
    if (handler.use_counts and !Fp.hasCounts(kind)) {
        return cli.fail("{s} fingerprints have no count form (--counts: morgan, rdkit, atompair, torsion)", .{@tagName(kind)});
    }
    // `--counts` compares unfolded counts, which `check` knows by the format.
    if (handler.use_counts) handler.fp.format = .counts;
    try handler.fp.check(cli, given);
    if (!handler.use_counts and !Fp.hasBits(kind)) {
        return cli.fail("{s} fingerprints are not bit vectors; sim compares morgan, pattern, rdkit, maccs, atompair, torsion, layered and secfp", .{@tagName(kind)});
    }
    if (handler.tversky != null and (handler.use_dice or handler.metric != null)) {
        return cli.fail("--tversky cannot be combined with --dice or --metric", .{});
    }
    if (handler.metric) |metric| {
        if (handler.use_dice) return cli.fail("--dice cannot be combined with --metric", .{});
        if (handler.use_counts and metric != .tanimoto and metric != .dice) {
            return cli.fail("count fingerprints have Tanimoto, Dice and Tversky similarity only", .{});
        }
        if (metric == .dice) handler.use_dice = true;
        if (handler.use_counts) handler.metric = null;
    }
    if (cli.n_positional == 0) return cli.fail("missing query SMILES", .{});
    const query = cli.positional[0];
    const path = if (cli.n_positional > 1) cli.positional[1] else null;

    try handler.fp.prepare(cli.init.gpa);
    defer handler.fp.deinit();
    const arena = cli.init.arena.allocator();
    var diag: zchem.Diagnostic = .{};
    var m = zchem.parseSmiles(arena, query, .{ .smiles_dialect = cli.dialect, .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return cli.fail("cannot parse query '{s}': {s}", .{ query, diag.message }),
    };
    if (handler.use_counts) {
        handler.query_counts = try handler.fp.countFingerprint(arena, &m);
    } else {
        const words = try arena.alloc(u64, zchem.fingerprint.wordCount(handler.fp.bitSize()));
        try handler.fp.bits(arena, &m, words);
        handler.query_bits = words;
    }
    return cli.forEachLine(path, .{}, &handler);
}

const MatchPattern = struct {
    text: []const u8,
    /// Null when the pattern failed to parse.
    query: ?zchem.Query,
    /// With `--tautomer`: the pattern's tautomer query, which is matched
    /// instead of `query`.
    tautomer: ?zchem.tautomer_query.TautomerQuery = null,
};

fn parsePattern(gpa: std.mem.Allocator, text: []const u8, as_smiles: ?SmilesDialect, diag: *zchem.Diagnostic) !zchem.Query {
    const dialect = as_smiles orelse return zchem.parseSmarts(gpa, text, .{ .diagnostic = diag });
    var m = try zchem.parseSmiles(gpa, text, .{ .smiles_dialect = dialect, .diagnostic = diag });
    defer m.deinit();
    return zchem.queryFromMol(gpa, &m);
}

fn match(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--query-mol") or std.mem.eql(u8, arg, "--generic")) return @import("cli_query.zig").match(init, args, stdout, stderr);
    }
    const arena = init.arena.allocator();
    var options: zchem.MatchOptions = .{};
    var count = false;
    var invert = false;
    var as_smiles = false;
    var tautomer_patterns = false;
    var dialect: SmilesDialect = .opensmiles;
    var lenient = false;
    var timing = false;
    var threads: usize = 1;
    var pattern_file: ?[]const u8 = null;
    var positional: [2]?[]const u8 = .{ null, null };
    var n_positional: usize = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-c") or std.mem.eql(u8, arg, "--count")) {
            count = true;
        } else if (std.mem.eql(u8, arg, "-v") or std.mem.eql(u8, arg, "--invert-match")) {
            invert = true;
        } else if (std.mem.eql(u8, arg, "-f") or std.mem.eql(u8, arg, "--file")) {
            i += 1;
            if (i >= args.len) {
                try stderr.writeAll("zchem match: --file needs a path\n");
                return 1;
            }
            pattern_file = args[i];
        } else if (std.mem.eql(u8, arg, "--smiles")) {
            as_smiles = true;
        } else if (std.mem.eql(u8, arg, "--tautomer")) {
            as_smiles = true;
            tautomer_patterns = true;
        } else if (std.mem.eql(u8, arg, dialect_option)) {
            i += 1;
            dialect = try dialectValue(stderr, "match", if (i < args.len) args[i] else null) orelse return 1;
        } else if (std.mem.eql(u8, arg, "--lenient")) {
            lenient = true;
        } else if (std.mem.eql(u8, arg, "--chirality")) {
            options.use_chirality = true;
        } else if (std.mem.eql(u8, arg, "--no-uniquify")) {
            options.uniquify = false;
        } else if (std.mem.eql(u8, arg, "--max-matches")) {
            i += 1;
            if (i >= args.len) {
                try stderr.writeAll("zchem match: --max-matches needs a number\n");
                return 1;
            }
            options.max_matches = std.fmt.parseInt(usize, args[i], 10) catch {
                try stderr.print("zchem match: invalid number '{s}'\n", .{args[i]});
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "--timing")) {
            timing = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            if (i >= args.len) {
                try stderr.writeAll("zchem match: --threads needs a number of threads\n");
                return 1;
            }
            threads = std.fmt.parseInt(usize, args[i], 10) catch {
                try stderr.print("zchem match: invalid number of threads '{s}'\n", .{args[i]});
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try writeHelp(stdout, "match");
            return 0;
        } else if (arg.len > 1 and arg[0] == '-') {
            try stderr.print("zchem match: unknown option '{s}' (see zchem match --help)\n", .{arg});
            return 1;
        } else if (n_positional < positional.len) {
            positional[n_positional] = arg;
            n_positional += 1;
        } else {
            try stderr.writeAll("zchem match: too many arguments\n");
            return 1;
        }
    }
    if (count and invert) {
        try stderr.writeAll("zchem match: --count and --invert-match cannot be combined\n");
        return 1;
    }

    const gpa = init.gpa;
    var failures: usize = 0;
    var patterns: std.ArrayList(MatchPattern) = .empty;
    defer {
        for (patterns.items) |*p| {
            if (p.query) |*q| q.deinit();
            if (p.tautomer) |*t| t.deinit();
        }
        patterns.deinit(gpa);
    }
    var path: ?[]const u8 = null;
    if (pattern_file) |pf| {
        if (n_positional > 1) {
            try stderr.writeAll("zchem match: more than one input file\n");
            return 1;
        }
        path = positional[0];
        const text = Io.Dir.cwd().readFileAlloc(init.io, pf, arena, .unlimited) catch |err| {
            try stderr.print("zchem match: cannot read '{s}': {s}\n", .{ pf, @errorName(err) });
            return 1;
        };
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            const end = std.mem.indexOfAny(u8, line, " \t") orelse line.len;
            try patterns.append(gpa, .{ .text = line[0..end], .query = null });
        }
    } else {
        const text = positional[0] orelse {
            try stderr.writeAll("zchem match: missing pattern\n");
            return 1;
        };
        path = positional[1];
        try patterns.append(gpa, .{ .text = text, .query = null });
    }
    for (patterns.items, 0..) |*p, pi| {
        var diag: zchem.Diagnostic = .{};
        p.query = parsePattern(gpa, p.text, if (as_smiles) dialect else null, &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => blk: {
                failures += 1;
                try stderr.print("pattern {d}: {s}", .{ pi + 1, @errorName(err) });
                if (diag.pos) |pos| try stderr.print(" at position {d}", .{pos + 1});
                if (diag.message.len > 0) try stderr.print(": {s}", .{diag.message});
                try stderr.print(": {s}\n", .{p.text});
                break :blk null;
            },
        };
        if (tautomer_patterns and p.query != null) {
            var m = try zchem.parseSmiles(gpa, p.text, .{ .smiles_dialect = dialect });
            defer m.deinit();
            p.tautomer = try zchem.tautomer_query.TautomerQuery.init(gpa, &m);
        }
    }
    // A single pattern that does not parse leaves nothing to search for.
    if (pattern_file == null and failures > 0) return 1;

    var timing_totals: MatchLines.Timing = .{};
    const handler: MatchLines = .{
        .patterns = patterns.items,
        .options = options,
        .count = count,
        .invert = invert,
        .dialect = dialect,
        .lenient = lenient,
        .io = init.io,
        .timing = if (timing) &timing_totals else null,
    };
    const code = try cli_lines.forEachLine(init, stdout, stderr, .{ .name = "match", .path = path, .threads = threads }, &handler);
    if (timing) {
        const seconds = @as(f64, @floatFromInt(timing_totals.nanoseconds.load(.monotonic))) / 1e9;
        const n_pairs = timing_totals.pairs.load(.monotonic);
        const rate = if (seconds > 0) @as(f64, @floatFromInt(n_pairs)) / seconds else 0;
        try stderr.print("matched {d} pattern-molecule pairs in {d:.3} s ({d:.0} pairs/s)\n", .{ n_pairs, seconds, rate });
    }
    return if (code == 0 and failures > 0) 2 else code;
}

/// The line handler of `match`: every line, or the lines that match, as
/// they are.
const MatchLines = struct {
    pub const thread_safe = true;

    patterns: []const MatchPattern,
    options: zchem.MatchOptions,
    count: bool,
    invert: bool,
    dialect: SmilesDialect,
    /// `--lenient`: for the molecules, not the patterns.
    lenient: bool,
    io: Io,
    /// `--timing`: totals over all lines, added to atomically by the
    /// workers (only what is reported on standard error depends on them).
    timing: ?*Timing,

    const Timing = struct {
        nanoseconds: std.atomic.Value(u64) = .init(0),
        pairs: std.atomic.Value(usize) = .init(0),
    };

    pub fn line(self: *const MatchLines, allocator: std.mem.Allocator, line_no: usize, smiles: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        // The SMILES and the rest are adjacent parts of the line.
        const text = smiles.ptr[0 .. smiles.len + rest.len];
        var diag: zchem.Diagnostic = .{};
        var m = zchem.parseSmiles(allocator, smiles, .{ .smiles_dialect = self.dialect, .lenient = self.lenient, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                try log.print("line {d}: {s}", .{ line_no, @errorName(err) });
                if (diag.pos) |pos| try log.print(" at position {d}", .{pos + 1});
                if (diag.atom) |atom| try log.print(" at atom {d}", .{atom + 1});
                if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
                try log.print(": {s}\n", .{smiles});
                if (self.count) {
                    for (self.patterns) |_| try out.writeByte('\t');
                    try out.writeAll(text);
                    try out.writeByte('\n');
                }
                return false;
            },
        };

        const start: Io.Timestamp = if (self.timing != null) .now(self.io, .awake) else .zero;
        var n_pairs: usize = 0;
        var target = try zchem.substructure.Target.init(allocator, &m);
        var any = false;
        for (self.patterns) |*p| {
            const q = if (p.query) |*q| q else {
                if (self.count) try out.writeByte('\t');
                continue;
            };
            if (p.tautomer) |*t| {
                if (!self.count and any) continue;
                var once = self.options;
                if (!self.count) {
                    once.max_matches = 1;
                    once.uniquify = false;
                }
                var found = try t.matchesIn(allocator, &target, once);
                defer found.deinit();
                if (self.count) try out.print("{d}\t", .{found.len()}) else any = found.len() != 0;
            } else if (self.count) {
                try out.print("{d}\t", .{try target.countMatches(q, self.options)});
            } else if (!any) {
                any = try target.hasMatch(q, self.options);
            } else continue;
            n_pairs += 1;
        }
        if (self.timing) |t| {
            _ = t.nanoseconds.fetchAdd(@intCast(start.untilNow(self.io, .awake).nanoseconds), .monotonic);
            _ = t.pairs.fetchAdd(n_pairs, .monotonic);
        }
        if (self.count or any != self.invert) {
            try out.writeAll(text);
            try out.writeByte('\n');
        }
        return true;
    }
};

const FileFormat = enum {
    smiles,
    sdf,
    xyz,
    mol2,
    pdb,
    json,
    /// One InChI per line (then a name), with `zchem.inchi`.
    inchi,
    /// One SELFIES string per line, then a name (`zchem.selfies`).
    selfies,
    /// ChemDraw XML (`zchem.cdxml`, read only) and Marvin documents
    /// (`zchem.mrv`); whole documents, like JSON.
    cdxml,
    mrv,
    /// One peptide or nucleic acid sequence per line, FASTA records and
    /// HELM strings (`zchem.sequence`; `--flavor` picks the alphabet).
    seq,
    fasta,
    helm,

    fn fromName(name: []const u8) ?FileFormat {
        if (std.ascii.eqlIgnoreCase(name, "cdxml")) return .cdxml;
        if (std.ascii.eqlIgnoreCase(name, "mrv")) return .mrv;
        if (std.ascii.eqlIgnoreCase(name, "seq")) return .seq;
        if (std.ascii.eqlIgnoreCase(name, "fasta") or std.ascii.eqlIgnoreCase(name, "fa")) return .fasta;
        if (std.ascii.eqlIgnoreCase(name, "helm")) return .helm;
        if (std.ascii.eqlIgnoreCase(name, "inchi")) return .inchi;
        if (std.ascii.eqlIgnoreCase(name, "selfies")) return .selfies;
        const smiles_names = [_][]const u8{ "smi", "smiles", "ism", "can" };
        const sdf_names = [_][]const u8{ "sdf", "sd", "mol" };
        for (smiles_names) |n| if (std.ascii.eqlIgnoreCase(name, n)) return .smiles;
        for (sdf_names) |n| if (std.ascii.eqlIgnoreCase(name, n)) return .sdf;
        if (std.ascii.eqlIgnoreCase(name, "xyz")) return .xyz;
        if (std.ascii.eqlIgnoreCase(name, "mol2") or std.ascii.eqlIgnoreCase(name, "ml2")) return .mol2;
        if (std.ascii.eqlIgnoreCase(name, "pdb") or std.ascii.eqlIgnoreCase(name, "ent")) return .pdb;
        if (std.ascii.eqlIgnoreCase(name, "json")) return .json;
        return null;
    }

    fn fromPath(path: []const u8) ?FileFormat {
        const ext = std.fs.path.extension(path);
        return if (ext.len > 1) fromName(ext[1..]) else null;
    }
};

fn reportFailure(stderr: *Io.Writer, what: []const u8, number: usize, err: anyerror, diag: zchem.Diagnostic, label: []const u8) !void {
    try stderr.print("{s} {d}: {s}", .{ what, number, @errorName(err) });
    if (diag.pos) |pos| try stderr.print(" at position {d}", .{pos + 1});
    if (diag.line) |line| try stderr.print(" at line {d}", .{line});
    if (diag.atom) |atom| try stderr.print(" at atom {d}", .{atom + 1});
    if (diag.message.len > 0) try stderr.print(": {s}", .{diag.message});
    if (label.len > 0) try stderr.print(": {s}", .{label});
    try stderr.writeByte('\n');
}

/// A record of the XYZ, Mol2 or PDB reader (they have the same fields).
const OtherRecord = zchem.xyz.Record;

fn readOther(format: FileFormat, xyz_reader: *zchem.xyz.Reader, mol2_reader: *zchem.mol2.Reader, pdb_reader: *zchem.pdb.Reader) !?OtherRecord {
    switch (format) {
        .xyz => return try xyz_reader.next(),
        .mol2 => {
            const r = try mol2_reader.next() orelse return null;
            return .{ .mol = r.mol, .name = r.name, .allocator = r.allocator };
        },
        .pdb => {
            const r = try pdb_reader.next() orelse return null;
            return .{ .mol = r.mol, .name = r.name, .allocator = r.allocator };
        },
        else => unreachable,
    }
}

/// One line of a line format (SMILES, InChI, SELFIES) read by `convert`.
const ConvertLine = union(enum) {
    /// A blank line.
    skip,
    /// Reported.
    failed,
    mol: struct { mol: zchem.Mol, name: []const u8, features: zchem.molfile.Features = .{} },
};

/// `features`: a SMILES line whose block has link nodes, position
/// variation or repeat units is read with them (`convert --cx` writes them
/// again).
fn readConvertLine(allocator: std.mem.Allocator, from: FileFormat, raw: []const u8, number: usize, parse_options: zchem.ParseOptions, keep_hs: bool, features: bool, log: *Io.Writer) !ConvertLine {
    const line = std.mem.trim(u8, raw, " \t\r");
    if (line.len == 0) return .skip;
    const end = if (from == .smiles) moleculeEnd(line) else std.mem.indexOfAny(u8, line, " \t") orelse line.len;
    const name = try allocator.dupe(u8, std.mem.trim(u8, line[end..], " \t"));
    var diag: zchem.Diagnostic = .{};
    var idiag: zchem.inchi.Diagnostic = .{};
    var sdiag: zchem.selfies.Diagnostic = .{};
    var options = parse_options;
    options.diagnostic = &diag;
    if (features and from == .smiles and options.sanitize and hasFeatureFields(line[0..end])) {
        const read = zchem.mol_enumerator.parseSmilesWithFeatures(allocator, line[0..end], .{
            .smiles_dialect = options.smiles_dialect,
            .diagnostic = &diag,
            .remove_hs = !keep_hs,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try reportFailure(log, "line", number, err, diag, line[0..end]);
                return .failed;
            },
        };
        return .{ .mol = .{ .mol = read.mol, .name = name, .features = read.features } };
    }
    const attempt: anyerror!zchem.Mol = switch (from) {
        .smiles => zchem.parseSmiles(allocator, line[0..end], options),
        .inchi => zchem.inchi.toMol(allocator, line[0..end], .{ .remove_hs = !keep_hs, .diagnostic = &idiag }),
        .selfies => zchem.selfies.decode(allocator, line[0..end], .{ .smiles_dialect = parse_options.smiles_dialect }, &sdiag),
        else => unreachable,
    };
    const mol = attempt catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            switch (from) {
                .smiles => try reportFailure(log, "line", number, err, diag, line[0..end]),
                .inchi => try reportFailure(log, "line", number, err, .{ .message = idiag.message() }, line[0..end]),
                else => try reportFailure(log, "line", number, err, .{ .message = sdiag.message }, line[0..end]),
            }
            return .failed;
        },
    };
    return .{ .mol = .{ .mol = mol, .name = name } };
}

/// Whether the SMILES (with its block) has `LN:`, `m:` or `Sg:n` fields.
fn hasFeatureFields(text: []const u8) bool {
    const block = zchem.cxsmiles.split(text).block orelse return false;
    const fields = [_][]const u8{ "|LN:", ",LN:", "|m:", ",m:", "|Sg:n:", ",Sg:n:" };
    for (fields) |f| {
        if (std.mem.indexOf(u8, block, f) != null) return true;
    }
    return false;
}

/// What `convert` writes for one record, in every format but JSON (one
/// document for all records) and CDXML (read only).
const ConvertWriter = struct {
    to: FileFormat,
    write_options: zchem.WriteOptions,
    v3000: bool,
    generate_coords: bool,

    /// Writes the record to `out`, problems to `log`; false when it failed.
    /// `sequence` is the record's sequence when it was read from one.
    fn record(self: *const ConvertWriter, allocator: std.mem.Allocator, mol: *zchem.Mol, name: []const u8, fields: []const zchem.SdfField, features: ?*const zchem.molfile.Features, sequence: ?*const zchem.sequence.Sequence, number: usize, out: *Io.Writer, log: *Io.Writer) !bool {
        switch (self.to) {
            .smiles => {
                var options = self.write_options;
                if (features) |f| {
                    if (!f.isEmpty()) options.cx_fields.features = f;
                }
                const smiles = try zchem.writeSmiles(allocator, mol, options);
                try out.writeAll(smiles);
                if (name.len > 0) try out.print("\t{s}", .{name});
                try out.writeByte('\n');
            },
            .sdf => {
                var sdf_writer = zchem.SdfWriter.init(allocator, out);
                sdf_writer.force_v3000 = self.v3000;
                sdf_writer.generate_coords = self.generate_coords;
                var ok = true;
                sdf_writer.write(mol, name, fields) catch |err| switch (err) {
                    error.UnsupportedBondOrder => {
                        ok = false;
                        try reportFailure(log, "record", number, err, .{ .message = "bond order has no Molfile equivalent" }, name);
                    },
                    else => return err,
                };
                const lost = sdf_writer.diagnostic;
                if (self.generate_coords and (lost.undrawn_centres > 0 or lost.undrawn_double_bonds > 0)) {
                    try log.print("zchem convert: record {d}: stereo not drawn for {d} centre(s) and {d} double bond(s)", .{
                        number, lost.undrawn_centres, lost.undrawn_double_bonds,
                    });
                    if (name.len > 0) try log.print(": {s}", .{name});
                    try log.writeByte('\n');
                }
                return ok;
            },
            .inchi => {
                var idiag: zchem.inchi.Diagnostic = .{};
                if (zchem.inchi.fromMol(allocator, mol, .{ .diagnostic = &idiag })) |result| {
                    try out.writeAll(result.inchi);
                    if (name.len > 0) try out.print("\t{s}", .{name});
                    try out.writeByte('\n');
                } else |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        try reportFailure(log, "record", number, err, .{ .message = idiag.message() }, name);
                        return false;
                    },
                }
            },
            .selfies => {
                var sdiag: zchem.selfies.Diagnostic = .{};
                const text = zchem.selfies.encode(allocator, mol, &sdiag) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        try reportFailure(log, "record", number, err, .{ .message = sdiag.message }, name);
                        return false;
                    },
                };
                try out.writeAll(text);
                if (name.len > 0) try out.print("\t{s}", .{name});
                try out.writeByte('\n');
            },
            .json, .cdxml, .mrv => unreachable,
            .seq, .fasta, .helm => {
                const text: anyerror![]u8 = if (sequence) |s| switch (self.to) {
                    .seq => s.toSequence(allocator),
                    .fasta => s.toFasta(allocator),
                    else => s.toHelm(allocator),
                } else error.NoResidues;
                const written = text catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        try reportFailure(log, "record", number, err, .{ .message = "a sequence can only be written for a molecule read from a sequence" }, name);
                        return false;
                    },
                };
                try out.writeAll(written);
                if (self.to != .fasta) try out.writeByte('\n');
            },
            .xyz => zchem.xyz.write(out, mol, name) catch |err| switch (err) {
                error.NoCoordinates => {
                    try reportFailure(log, "record", number, err, .{ .message = "XYZ needs coordinates (see zchem embed)" }, name);
                    return false;
                },
                else => return err,
            },
            .mol2 => try zchem.mol2.write(allocator, out, mol, .{ .name = name, .generate_coords = self.generate_coords }),
            .pdb => zchem.pdb.write(allocator, out, mol, name) catch |err| switch (err) {
                error.NoCoordinates => {
                    try reportFailure(log, "record", number, err, .{ .message = "PDB needs coordinates (see zchem embed)" }, name);
                    return false;
                },
                error.CoordinateOutOfRange => {
                    try reportFailure(log, "record", number, err, .{ .message = "a coordinate does not fit the PDB columns (-999.999 to 9999.999)" }, name);
                    return false;
                },
                error.TooManyAtoms => {
                    try reportFailure(log, "record", number, err, .{ .message = "PDB serial numbers stop at 99999 atoms" }, name);
                    return false;
                },
                else => return err,
            },
        }
        return true;
    }
};

/// `convert --threads`: a line format (SMILES, InChI, SELFIES) read with
/// `zchem.parallel.streamLines`, each record written by `ConvertWriter`.
/// Other inputs are read record by record on one thread, and JSON output
/// is a single document; those run the sequential loop.
const ConvertLines = struct {
    from: FileFormat,
    parse_options: zchem.ParseOptions,
    keep_hs: bool,
    writer: ConvertWriter,
    failures: []usize = &.{},

    fn canRun(from: FileFormat, to: FileFormat) bool {
        const line_input = from == .smiles or from == .inchi or from == .selfies;
        if (!line_input or to == .json or to == .cdxml or to == .mrv) return false;
        // The InChI library keeps global state before 1.07.2.
        if (from == .inchi or to == .inchi) {
            const version = zchem.inchi.libraryVersion() catch return false;
            if (!inchiReentrant(version)) return false;
        }
        return true;
    }

    fn run(self: *ConvertLines, gpa: std.mem.Allocator, io: Io, threads: usize, reader: *Io.Reader, out: *Io.Writer, stderr: *Io.Writer) !u8 {
        var pool = try zchem.parallel.Pool.init(gpa, io, threads);
        defer pool.deinit();
        self.failures = try gpa.alloc(usize, pool.threadCount());
        defer gpa.free(self.failures);
        @memset(self.failures, 0);
        var summary: zchem.parallel.Summary = .{};
        _ = zchem.parallel.streamLines(&pool, reader, out, stderr, .{
            .stop_on_error = true,
            .chunk = .{ .max_lines = @max(4096, 256 * pool.threadCount()) },
        }, &summary, self, line) catch |err| switch (err) {
            error.StreamTooLong => {
                try stderr.print("zchem convert: line {d} is too long\n", .{summary.lines + 1});
                return 1;
            },
            else => return err,
        };
        var total: usize = 0;
        for (self.failures) |n| total += n;
        return if (total > 0) 2 else 0;
    }

    fn line(self: *const ConvertLines, worker: *zchem.parallel.Worker, item: zchem.parallel.Line, out: *Io.Writer, log: *Io.Writer) !void {
        const allocator = worker.scratch();
        const features = self.writer.to == .smiles and self.writer.write_options.cx;
        switch (try readConvertLine(allocator, self.from, item.text, item.number, self.parse_options, self.keep_hs, features, log)) {
            .skip => {},
            .failed => self.failures[worker.id] += 1,
            .mol => |r| {
                var mol = r.mol;
                if (!try self.writer.record(allocator, &mol, r.name, &.{}, &r.features, null, item.number, out, log)) self.failures[worker.id] += 1;
            },
        }
    }
};

fn convert(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    var parse_options: zchem.ParseOptions = .{};
    var write_options: zchem.WriteOptions = .{};
    var in_format: ?FileFormat = null;
    var out_format: ?FileFormat = null;
    var in_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var v3000 = false;
    var generate_coords = true;
    var xyz_charge: ?i32 = 0;
    var keep_hs = false;
    var flavor: u8 = 0;
    var threads: usize = 1;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        const is_output = std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output");
        const is_in = std.mem.eql(u8, arg, "--in");
        const is_out = std.mem.eql(u8, arg, "--out");
        if (is_output or is_in or is_out) {
            i += 1;
            if (i >= args.len) {
                try stderr.print("zchem convert: {s} needs a value\n", .{arg});
                return 1;
            }
            const value = args[i];
            if (is_output) {
                out_path = value;
            } else {
                const format = FileFormat.fromName(value) orelse {
                    try stderr.print("zchem convert: unknown format '{s}'\n", .{value});
                    return 1;
                };
                if (is_in) in_format = format else out_format = format;
            }
        } else if (std.mem.eql(u8, arg, "--charge")) {
            i += 1;
            if (i >= args.len) {
                try stderr.writeAll("zchem convert: --charge needs a value\n");
                return 1;
            }
            xyz_charge = if (std.mem.eql(u8, args[i], "auto")) null else std.fmt.parseInt(i32, args[i], 10) catch {
                try stderr.print("zchem convert: --charge needs a number or 'auto', not '{s}'\n", .{args[i]});
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "--flavor")) {
            i += 1;
            flavor = if (i < args.len) std.fmt.parseInt(u8, args[i], 10) catch 255 else 255;
            if (flavor > 9) {
                try stderr.writeAll("zchem convert: --flavor needs a number from 0 to 9\n");
                return 1;
            }
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            threads = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch {
                try stderr.print("zchem convert: invalid number of threads '{s}'\n", .{args[i]});
                return 1;
            } else {
                try stderr.writeAll("zchem convert: --threads needs a number of threads\n");
                return 1;
            };
        } else if (std.mem.eql(u8, arg, "--keep-hs")) {
            keep_hs = true;
        } else if (std.mem.eql(u8, arg, "--v3000")) {
            v3000 = true;
        } else if (std.mem.eql(u8, arg, "--no-coords")) {
            generate_coords = false;
        } else if (std.mem.eql(u8, arg, "--no-isomeric")) {
            write_options.isomeric = false;
        } else if (std.mem.eql(u8, arg, "--no-canonical")) {
            write_options.canonical = false;
        } else if (std.mem.eql(u8, arg, "--no-sanitize")) {
            parse_options.sanitize = false;
        } else if (std.mem.eql(u8, arg, "--cx")) {
            write_options.cx = true;
        } else if (std.mem.eql(u8, arg, dialect_option)) {
            i += 1;
            parse_options.smiles_dialect = try dialectValue(stderr, "convert", if (i < args.len) args[i] else null) orelse return 1;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try writeHelp(stdout, "convert");
            return 0;
        } else if (arg.len > 1 and arg[0] == '-') {
            try stderr.print("zchem convert: unknown option '{s}' (see zchem convert --help)\n", .{arg});
            return 1;
        } else if (in_path == null) {
            in_path = arg;
        } else {
            try stderr.writeAll("zchem convert: more than one input file\n");
            return 1;
        }
    }
    const from = in_format orelse (if (in_path) |p| FileFormat.fromPath(p) else null) orelse .smiles;
    const to = out_format orelse (if (out_path) |p| FileFormat.fromPath(p) else null) orelse .smiles;
    if ((from == .inchi or to == .inchi) and !zchem.inchi.available) {
        try stderr.writeAll("zchem convert: zchem was built without InChI (zig build -Dinchi=PATH)\n");
        return 1;
    }

    var file: Io.File = .stdin();
    var close_file = false;
    if (in_path) |p| {
        if (!std.mem.eql(u8, p, "-")) {
            file = cli_common.openInput(init.io, p) catch |err| {
                try stderr.print("zchem convert: cannot open '{s}': {s}\n", .{ p, @errorName(err) });
                return 1;
            };
            close_file = true;
        }
    }
    defer if (close_file) file.close(init.io);

    const gpa = init.gpa;
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(init.io, read_buffer);
    const reader = &file_reader.interface;

    var out_file: Io.File = undefined;
    var out_buffer: [64 * 1024]u8 = undefined;
    var out_writer: Io.File.Writer = undefined;
    var out = stdout;
    if (out_path) |p| {
        if (in_path) |input| if (cli_common.sameFile(init.io, input, p)) {
            try cli_common.reportSameFile(stderr, "convert", p);
            return 1;
        };
        out_file = Io.Dir.cwd().createFile(init.io, p, .{}) catch |err| {
            try stderr.print("zchem convert: cannot create '{s}': {s}\n", .{ p, @errorName(err) });
            return 1;
        };
        out_writer = .init(out_file, init.io, &out_buffer);
        out = &out_writer.interface;
    }
    defer if (out_path != null) out_file.close(init.io);

    // Per-record allocations are released together after each record.
    var record_arena = std.heap.ArenaAllocator.init(gpa);
    defer record_arena.deinit();
    const allocator = record_arena.allocator();

    parse_options.remove_hs = !keep_hs;
    var sdf_reader = zchem.SdfReader.init(gpa, reader, .{ .sanitize = parse_options.sanitize, .remove_hs = !keep_hs });
    defer sdf_reader.deinit();
    var xyz_reader = zchem.xyz.Reader.init(gpa, reader, .{
        .charge = xyz_charge,
        .bonds = if (parse_options.sanitize) .orders else .none,
        .remove_hs = !keep_hs,
    });
    var mol2_reader = zchem.mol2.Reader.init(gpa, reader, .{ .sanitize = parse_options.sanitize, .remove_hs = !keep_hs });
    defer mol2_reader.deinit();
    var pdb_reader = zchem.pdb.Reader.init(gpa, reader, .{ .sanitize = parse_options.sanitize, .remove_hs = !keep_hs });
    defer pdb_reader.deinit();
    const writer: ConvertWriter = .{ .to = to, .write_options = write_options, .v3000 = v3000, .generate_coords = generate_coords };
    if (threads != 1 and ConvertLines.canRun(from, to)) {
        var lines: ConvertLines = .{ .from = from, .parse_options = parse_options, .keep_hs = keep_hs, .writer = writer };
        const status = try lines.run(gpa, init.io, threads, reader, out, stderr);
        if (out_path != null) try out.flush();
        return status;
    }

    // JSON documents hold all their molecules: read whole, written as one.
    var json_doc: ?zchem.json.Document = null;
    defer if (json_doc) |*d| d.deinit();
    var json_next: usize = 0;
    // Sequence texts (seq, FASTA, HELM) are read whole, record by record.
    var seq_text: ?[]u8 = null;
    defer if (seq_text) |t| gpa.free(t);
    var seq_pos: usize = 0;
    var json_writer: zchem.json.Writer = .{ .out = out };
    if (to == .json) try json_writer.begin();
    var mrv_started = false;
    var mrv_arena = std.heap.ArenaAllocator.init(gpa);
    defer mrv_arena.deinit();
    var mrv_groups: ?[]const []const zchem.mrv.Sgroup = null;

    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        _ = record_arena.reset(.retain_capacity);
        number += 1;
        var parsed: zchem.Mol = undefined;
        // A pointer, so that caches built while writing land in the owner.
        var mol: *zchem.Mol = &parsed;
        var name: []const u8 = "";
        var fields: []const zchem.SdfField = &.{};
        // In the record arena, as the molecule of a line.
        var line_features: zchem.molfile.Features = .{};
        var features: ?*const zchem.molfile.Features = &line_features;
        var record: ?zchem.SdfRecord = null;
        defer if (record) |*r| r.deinit();
        var other: ?OtherRecord = null;
        defer if (other) |*r| r.deinit();
        var sequence: ?zchem.sequence.Sequence = null;
        defer if (sequence) |*s| s.deinit();

        switch (from) {
            .smiles, .inchi, .selfies => {
                const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
                    error.StreamTooLong => {
                        try stderr.print("zchem convert: line {d} is too long\n", .{number});
                        return 1;
                    },
                    else => return err,
                } orelse break;
                // The line buffer is reused; the name has to outlive it.
                switch (try readConvertLine(allocator, from, raw, number, parse_options, keep_hs, to == .smiles and write_options.cx, stderr)) {
                    .skip => continue,
                    .failed => {
                        failures += 1;
                        continue;
                    },
                    .mol => |r| {
                        parsed = r.mol;
                        name = r.name;
                        line_features = r.features;
                    },
                }
            },
            .sdf => {
                record = sdf_reader.next() catch |err| switch (err) {
                    error.OutOfMemory, error.ReadFailed => return err,
                    error.StreamTooLong => {
                        try stderr.writeAll("zchem convert: a line of the input is too long\n");
                        return 1;
                    },
                    else => {
                        failures += 1;
                        const d = sdf_reader.diagnostic;
                        try reportFailure(stderr, "record", number, err, .{ .line = d.line, .atom = d.atom, .message = d.message }, "");
                        continue;
                    },
                } orelse break;
                mol = &record.?.mol;
                name = record.?.name;
                fields = record.?.fields;
                features = &record.?.features;
            },
            .seq, .fasta, .helm => {
                if (seq_text == null) {
                    seq_text = reader.allocRemaining(gpa, .unlimited) catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => {
                            try stderr.print("zchem convert: cannot read the input: {s}\n", .{@errorName(err)});
                            return 1;
                        },
                    };
                }
                const record_text = zchem.sequence.nextRecord(from == .fasta, seq_text.?, &seq_pos) orelse break;
                // A sequence or HELM line may carry a name after a blank,
                // as a SMILES line does; a FASTA record has its title line.
                const text_end = if (from == .fasta) record_text.len else std.mem.indexOfAny(u8, record_text, " \t") orelse record_text.len;
                const entry = record_text[0..text_end];
                const line_name = std.mem.trim(u8, record_text[text_end..], " \t");
                const read_options: zchem.sequence.ReadOptions = .{ .sanitize = parse_options.sanitize };
                sequence = (switch (from) {
                    .seq => zchem.sequence.fromSequence(gpa, entry, flavor, read_options),
                    .fasta => zchem.sequence.fromFasta(gpa, entry, flavor, read_options),
                    else => zchem.sequence.fromHelm(gpa, entry, read_options),
                }) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        failures += 1;
                        try reportFailure(stderr, "record", number, err, .{}, entry);
                        continue;
                    },
                };
                // The name after the line is the molecule's name, which
                // RDKit's MolToFASTA writes as the header (`_Name`).
                if (sequence.?.name == null and line_name.len > 0) sequence.?.name = try gpa.dupe(u8, line_name);
                mol = &sequence.?.mol;
                name = sequence.?.name orelse line_name;
            },
            .json, .cdxml, .mrv => {
                if (json_doc == null) {
                    const text = reader.allocRemaining(gpa, .unlimited) catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => {
                            try stderr.print("zchem convert: cannot read the input: {s}\n", .{@errorName(err)});
                            return 1;
                        },
                    };
                    defer gpa.free(text);
                    var jdiag: zchem.json.Diagnostic = .{};
                    // A molecule that fails is reported and left out below.
                    const doc_options: zchem.json.ReadOptions = .{ .sanitize = parse_options.sanitize, .keep_failures = true, .diagnostic = &jdiag };
                    // Marvin to Marvin keeps the S-groups.
                    if (from == .mrv and to == .mrv) {
                        mrv_groups = zchem.mrv.parseSgroups(mrv_arena.allocator(), text, doc_options) catch |err| switch (err) {
                            error.OutOfMemory => return err,
                            error.InvalidXml => null,
                        };
                    }
                    json_doc = (switch (from) {
                        .cdxml => zchem.cdxml.parse(gpa, text, doc_options),
                        .mrv => zchem.mrv.parse(gpa, text, doc_options),
                        else => zchem.json.parse(gpa, text, doc_options),
                    }) catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => {
                            try stderr.print("zchem convert: {s}: {s}", .{ @tagName(from), @errorName(err) });
                            if (jdiag.molecule) |k| try stderr.print(" in molecule {d}", .{k + 1});
                            if (jdiag.message.len > 0) try stderr.print(": {s}", .{jdiag.message});
                            try stderr.writeByte('\n');
                            return 2;
                        },
                    };
                }
                if (json_next >= json_doc.?.entries.len) break;
                const entry = &json_doc.?.entries[json_next];
                json_next += 1;
                if (entry.failure) |f| {
                    failures += 1;
                    try reportFailure(stderr, "molecule", number, f.err, .{ .message = f.message }, entry.name orelse "");
                    continue;
                }
                mol = &entry.mol;
                name = entry.name orelse "";
            },
            .xyz, .mol2, .pdb => {
                other = readOther(from, &xyz_reader, &mol2_reader, &pdb_reader) catch |err| switch (err) {
                    error.OutOfMemory, error.ReadFailed => return err,
                    error.StreamTooLong => {
                        try stderr.writeAll("zchem convert: a line of the input is too long\n");
                        return 1;
                    },
                    else => {
                        failures += 1;
                        const d: zchem.Diagnostic = switch (from) {
                            .xyz => .{ .line = xyz_reader.diagnostic.line, .atom = xyz_reader.diagnostic.atom, .message = xyz_reader.diagnostic.message },
                            .mol2 => .{ .line = mol2_reader.diagnostic.line, .atom = mol2_reader.diagnostic.atom, .message = mol2_reader.diagnostic.message },
                            else => .{ .line = pdb_reader.diagnostic.line, .atom = pdb_reader.diagnostic.atom, .message = pdb_reader.diagnostic.message },
                        };
                        try reportFailure(stderr, "record", number, err, d, "");
                        continue;
                    },
                } orelse break;
                mol = &other.?.mol;
                name = other.?.name;
            },
        }

        switch (to) {
            .json => try json_writer.add(allocator, mol, if (name.len > 0) name else null),
            .cdxml => {
                try stderr.writeAll("zchem convert: CDXML is read only\n");
                return 1;
            },
            .mrv => {
                // One `cml` element with an `MDocument` for each molecule.
                var doc: Io.Writer.Allocating = .init(allocator);
                defer doc.deinit();
                const sgroups: []const zchem.mrv.Sgroup = if (mrv_groups) |all| (if (json_next > 0 and json_next - 1 < all.len) all[json_next - 1] else &.{}) else &.{};
                zchem.mrv.writeDocument(allocator, &doc.writer, mol, .{ .generate_coords = generate_coords, .sgroups = sgroups }) catch |err| switch (err) {
                    error.UnsupportedBondOrder => {
                        failures += 1;
                        try reportFailure(stderr, "record", number, err, .{ .message = "bond order has no Marvin equivalent" }, name);
                        continue;
                    },
                    error.InvalidSgroup => {
                        failures += 1;
                        try reportFailure(stderr, "record", number, err, .{ .message = "S-groups that cannot be written" }, name);
                        continue;
                    },
                    else => return err,
                };
                if (!mrv_started) try out.writeAll(zchem.mrv.header);
                mrv_started = true;
                try out.writeAll(doc.written());
            },
            else => if (!try writer.record(allocator, mol, name, if (from == .sdf) fields else &.{}, features, if (sequence) |*s| s else null, number, out, stderr)) {
                failures += 1;
            },
        }
    }
    if (to == .json) {
        try json_writer.end();
        try out.writeByte('\n');
    }
    if (mrv_started) try out.writeAll(zchem.mrv.footer);
    if (out_path != null) try out.flush();
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------

fn ccd(cli: *Cli) !u8 {
    var write_options: zchem.WriteOptions = .{};
    var coords: ?zchem.ccd.CoordSource = null;
    var keep_invalid = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--keep-invalid")) {
            keep_invalid = true;
        } else if (std.mem.eql(u8, option, "--coords")) {
            const text = try cli.value("a coordinate source", option);
            coords = if (std.mem.eql(u8, text, "best"))
                null
            else
                std.meta.stringToEnum(zchem.ccd.CoordSource, text) orelse
                    return cli.fail("unknown coordinate source '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--no-isomeric")) {
            write_options.isomeric = false;
        } else if (std.mem.eql(u8, option, "--no-canonical")) {
            write_options.canonical = false;
        } else return cli.unknownOption(option);
    }

    const io = cli.init.io;
    var file: Io.File = .stdin();
    var close_file = false;
    if (cli.n_positional > 0 and !std.mem.eql(u8, cli.positional[0], "-")) {
        file = cli_common.openInput(io, cli.positional[0]) catch |err| {
            return cli.fail("cannot open '{s}': {s}", .{ cli.positional[0], @errorName(err) });
        };
        close_file = true;
    }
    defer if (close_file) file.close(io);

    const gpa = cli.init.gpa;
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(io, read_buffer);
    const reader = &file_reader.interface;

    // Compressed input is recognized so that it gets a useful message
    // rather than a complaint about CIF syntax.
    const magic = reader.peek(2) catch "";
    if (magic.len == 2 and magic[0] == 0x1f and magic[1] == 0x8b) {
        return cli.fail("the input is gzip-compressed; decompress it first: gzip -dc FILE | zchem ccd", .{});
    }

    var splitter: zchem.ccd.BlockSplitter = .{ .allocator = gpa };
    defer splitter.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    var failures: usize = 0;
    var at_end = false;
    while (!at_end) {
        var block: ?[]const u8 = null;
        if (reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                try cli.stderr.print("zchem ccd: a line is too long\n", .{});
                return 1;
            },
            else => return err,
        }) |line| {
            block = try splitter.push(std.mem.trimEnd(u8, line, "\r"));
        } else {
            block = splitter.finish();
            at_end = true;
        }
        const text = block orelse continue;

        _ = arena.reset(.retain_capacity);
        const allocator = arena.allocator();
        var cdiag: zchem.ccd.Diagnostic = .{};
        const comp = zchem.ccd.parseBlock(allocator, text, &cdiag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                // The block name is the best label a block that cannot be
                // read has.
                const start = (std.ascii.findIgnoreCase(text, "data_") orelse 0) + 5;
                const end = std.mem.indexOfAnyPos(u8, text, @min(start, text.len), " \t\r\n") orelse text.len;
                const label = text[@min(start, text.len)..end];
                try cli.stderr.print("{s}: {s}", .{ label, @errorName(err) });
                if (cdiag.line) |n| try cli.stderr.print(" at line {d}", .{n});
                if (cdiag.message.len > 0) try cli.stderr.print(": {s}", .{cdiag.message});
                if (cdiag.value.len > 0) try cli.stderr.print(" '{s}'", .{cdiag.value});
                try cli.stderr.writeByte('\n');
                try cli.stdout.print("\t{s}\n", .{label});
                continue;
            },
        };
        var bdiag: zchem.builder.Diagnostic = .{};
        if (comp.toMol(allocator, .{ .coords = coords, .lenient = cli.lenient, .diagnostic = &bdiag })) |built| {
            var m = built;
            try cli.stdout.writeAll(try zchem.writeSmiles(allocator, &m, write_options));
        } else |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try cli.stderr.print("{s}: {s}", .{ comp.id, @errorName(err) });
                if (bdiag.atom) |atom| try cli.stderr.print(" at atom {d}", .{atom + 1});
                if (bdiag.bond) |bond| try cli.stderr.print(" at bond {d}", .{bond + 1});
                if (bdiag.message.len > 0) try cli.stderr.print(": {s}", .{bdiag.message});
                try cli.stderr.writeByte('\n');
                if (keep_invalid) {
                    if (comp.toMol(allocator, .{ .coords = .none, .sanitize = false })) |built| {
                        var m = built;
                        try zchem.hydrogens.removeHs(&m);
                        try cli.stdout.writeAll(try zchem.writeSmiles(allocator, &m, write_options));
                    } else |bare_err| switch (bare_err) {
                        error.OutOfMemory => return bare_err,
                        // The tables themselves are broken; nothing to write.
                        else => {},
                    }
                }
            },
        }
        try cli.stdout.print("\t{s}\n", .{comp.id});
    }
    return if (failures > 0) 2 else 0;
}

// ---------------------------------------------------------------------------

const Standardize = struct {
    pub const thread_safe = true;

    uncharger: zchem.standardize.Uncharger,
    normalizer: ?zchem.standardize.Normalizer = null,
    standardizer: ?zchem.standardize.Standardizer = null,
    metal_disconnector: ?zchem.standardize.MetalDisconnector = null,
    reionizer: ?zchem.standardize.Reionizer = null,
    fragment_remover: ?zchem.standardize.FragmentRemover = null,
    tautomer: ?zchem.tautomer.TautomerEnumerator = null,
    tautomer_options: zchem.tautomer.Options = .{},
    split: bool = false,
    cleanup: bool = false,
    disconnect_metals: bool = false,
    metal_options: zchem.standardize.MetalDisconnectorOptions = .{},
    reionize: bool = false,
    remove_fragments: bool = false,
    remover_options: zchem.standardize.FragmentRemoverOptions = .{},
    largest_fragment: bool = false,
    fragment_options: zchem.standardize.LargestFragmentOptions = .{},
    uncharge: bool = false,
    uncharge_options: zchem.standardize.UnchargeOptions = .{},
    parent: ?zchem.standardize.ParentKind = null,
    skip_standardize: bool = false,
    no_isotopes: bool = false,
    no_stereo: bool = false,
    no_atom_maps: bool = false,
    cx: bool = false,

    fn apply(self: *const Standardize, allocator: std.mem.Allocator, m: *zchem.Mol) zchem.standardize.Error!void {
        const ops = zchem.standardize;
        if (self.cleanup) try self.standardizer.?.cleanupInPlace(allocator, m);
        if (self.metal_disconnector) |*md| _ = try md.disconnectInPlace(allocator, m);
        if (self.normalizer) |*normalizer| {
            const normalized = try normalizer.normalize(allocator, m);
            m.deinit();
            m.* = normalized;
        }
        if (self.reionizer) |*r| _ = try r.reionizeInPlace(allocator, m, .{ .canonical_order = self.uncharge_options.canonical_order });
        if (self.fragment_remover) |*r| _ = try r.removeInPlace(allocator, m);
        if (self.largest_fragment) {
            const largest = try ops.largestFragment(allocator, m, self.fragment_options);
            m.deinit();
            m.* = largest;
        }
        if (self.uncharge) _ = try self.uncharger.unchargeInPlace(allocator, m, self.uncharge_options);
        if (self.parent) |kind| try self.standardizer.?.parentInPlace(allocator, m, kind, self.skip_standardize);
        if (self.tautomer) |*te| try te.canonicalizeInPlace(allocator, m);
        if (self.no_isotopes) try ops.removeIsotopes(allocator, m);
        if (self.no_stereo) try ops.removeStereo(m);
        if (self.no_atom_maps) try ops.clearAtomMaps(allocator, m);
    }

    fn molecule(self: *const Standardize, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        if (self.split) {
            const frags = try zchem.standardize.fragments(allocator, m);
            // All or nothing: the line is only written once every fragment
            // has come through.
            const smiles = try allocator.alloc([]const u8, frags.len);
            for (frags, smiles) |*frag, *text| {
                self.apply(allocator, frag) catch |err| return self.report(err, line, out);
                if (!self.cx) text.* = try zchem.writeSmiles(allocator, frag, .{});
            }
            if (self.cx) {
                // One CXSMILES for all of them: a block per fragment would
                // stand in the middle of the line, its atom numbers wrong.
                var joined = try zchem.standardize.joinFragments(allocator, frags);
                try out.writeAll(try zchem.writeSmiles(allocator, &joined, .{ .cx = true }));
            } else for (smiles, 0..) |text, i| {
                if (i > 0) try out.writeByte('.');
                try out.writeAll(text);
            }
        } else {
            self.apply(allocator, m) catch |err| return self.report(err, line, out);
            try out.writeAll(try zchem.writeSmiles(allocator, m, .{ .cx = self.cx }));
        }
        try self.failed(line, out);
    }

    fn report(self: *const Standardize, err: zchem.standardize.Error, line: Line, out: *Io.Writer) !void {
        if (err == error.OutOfMemory) return err;
        line.failures.* += 1;
        try line.log.print("line {d}: cannot standardize ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
        try self.failed(line, out);
    }

    fn failed(_: *const Standardize, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.rest);
        try out.writeByte('\n');
    }
};

fn standardize(cli: *Cli) !u8 {
    var handler: Standardize = .{ .uncharger = undefined };
    // Set by --tautomer; the enumerator is built once the options are read.
    var want_tautomer = false;
    var normalize = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--fragments")) {
            handler.split = true;
        } else if (std.mem.eql(u8, option, "--cleanup")) {
            handler.cleanup = true;
        } else if (std.mem.eql(u8, option, "--disconnect-metals")) {
            handler.disconnect_metals = true;
        } else if (std.mem.eql(u8, option, "--split-grignards")) {
            handler.metal_options.split_grignards = true;
        } else if (std.mem.eql(u8, option, "--split-aromatic-c")) {
            handler.metal_options.split_aromatic_c = true;
        } else if (std.mem.eql(u8, option, "--no-adjust-charges")) {
            handler.metal_options.adjust_charges = false;
        } else if (std.mem.eql(u8, option, "--normalize")) {
            normalize = true;
        } else if (std.mem.eql(u8, option, "--reionize")) {
            handler.reionize = true;
        } else if (std.mem.eql(u8, option, "--remove-fragments")) {
            handler.remove_fragments = true;
        } else if (std.mem.eql(u8, option, "--no-leave-last")) {
            handler.remover_options.leave_last = false;
        } else if (std.mem.eql(u8, option, "--skip-if-all-match")) {
            handler.remover_options.skip_if_all_match = true;
        } else if (std.mem.eql(u8, option, "--largest-fragment")) {
            handler.largest_fragment = true;
        } else if (std.mem.eql(u8, option, "--prefer-organic")) {
            handler.fragment_options.prefer_organic = true;
        } else if (std.mem.eql(u8, option, "--uncharge")) {
            handler.uncharge = true;
        } else if (std.mem.eql(u8, option, "--force")) {
            handler.uncharge_options.force = true;
        } else if (std.mem.eql(u8, option, "--protonation-only")) {
            handler.uncharge_options.protonation_only = true;
        } else if (std.mem.eql(u8, option, "--no-canonical-order")) {
            handler.uncharge_options.canonical_order = false;
            handler.metal_options.canonical_order = false;
        } else if (std.mem.eql(u8, option, "--parent")) {
            const kinds = "fragment, charge, isotope, stereo, tautomer or super";
            const kind = try cli.value(kinds, option);
            handler.parent = std.meta.stringToEnum(zchem.standardize.ParentKind, kind) orelse
                return cli.fail("unknown parent '{s}' ({s})", .{ kind, kinds });
        } else if (std.mem.eql(u8, option, "--tautomer")) {
            want_tautomer = true;
        } else if (std.mem.eql(u8, option, "--max-tautomers")) {
            handler.tautomer_options.max_tautomers = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--unique-matches")) {
            handler.tautomer_options.all_mappings = false;
        } else if (std.mem.eql(u8, option, "--max-transforms")) {
            handler.tautomer_options.max_transforms = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--skip-standardize")) {
            handler.skip_standardize = true;
        } else if (std.mem.eql(u8, option, "--no-isotopes")) {
            handler.no_isotopes = true;
        } else if (std.mem.eql(u8, option, "--no-stereo")) {
            handler.no_stereo = true;
        } else if (std.mem.eql(u8, option, "--cx")) {
            handler.cx = true;
        } else if (std.mem.eql(u8, option, "--no-atom-maps")) {
            handler.no_atom_maps = true;
        } else return cli.unknownOption(option);
    }
    if (handler.split and (handler.largest_fragment or handler.parent != null or handler.remove_fragments)) {
        return cli.fail("--fragments cannot be combined with --largest-fragment, --remove-fragments or --parent", .{});
    }
    const gpa = cli.init.gpa;
    handler.uncharger = try .init(gpa);
    defer handler.uncharger.deinit();
    if (normalize) handler.normalizer = try .init(gpa);
    defer if (handler.normalizer) |*n| n.deinit();
    if (handler.cleanup or handler.parent != null) handler.standardizer = try .init(gpa, .{
        .prefer_organic = handler.fragment_options.prefer_organic,
        .canonical_order = handler.uncharge_options.canonical_order,
        .tautomer = handler.tautomer_options,
    });
    defer if (handler.standardizer) |*s| s.deinit();
    if (handler.disconnect_metals) handler.metal_disconnector = try .init(gpa, handler.metal_options);
    defer if (handler.metal_disconnector) |*m| m.deinit();
    if (handler.reionize) handler.reionizer = try .init(gpa);
    defer if (handler.reionizer) |*r| r.deinit();
    if (handler.remove_fragments) handler.fragment_remover = try .init(gpa, handler.remover_options);
    defer if (handler.fragment_remover) |*r| r.deinit();
    if (want_tautomer) handler.tautomer = try .init(gpa, handler.tautomer_options);
    defer if (handler.tautomer) |*t| t.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

const Tautomers = struct {
    pub const thread_safe = true;

    enumerator: zchem.tautomer.TautomerEnumerator,

    fn molecule(self: *const Tautomers, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var result = self.enumerator.enumerate(allocator, m) catch |err| {
            if (err == error.OutOfMemory) return err;
            line.failures.* += 1;
            try line.log.print("line {d}: cannot enumerate tautomers ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
            return self.failed(line, out);
        };
        defer result.deinit();
        for (result.smiles, 0..) |s, i| {
            if (i > 0) try out.writeByte(' ');
            try out.writeAll(s);
        }
        try out.print("\t{s}", .{@tagName(result.status)});
        try line.endLine(out);
    }

    /// Empty fields for the tautomers and the status.
    fn failed(_: *const Tautomers, line: Line, out: *Io.Writer) !void {
        try out.writeByte('\t');
        try line.endLine(out);
    }
};

fn tautomers(cli: *Cli) !u8 {
    var options: zchem.tautomer.Options = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--max-tautomers")) {
            options.max_tautomers = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--max-transforms")) {
            options.max_transforms = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--keep-sp3-stereo")) {
            options.remove_sp3_stereo = false;
        } else if (std.mem.eql(u8, option, "--all-kekule")) {
            options.all_kekule = true;
        } else if (std.mem.eql(u8, option, "--unique-matches")) {
            options.all_mappings = false;
        } else if (std.mem.eql(u8, option, "--keep-bond-stereo")) {
            options.remove_bond_stereo = false;
        } else return cli.unknownOption(option);
    }
    var handler: Tautomers = .{ .enumerator = try .init(cli.init.gpa, options) };
    defer handler.enumerator.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

fn react(cli: *Cli) !u8 {
    var sanitize = true;
    var unique = false;
    var check = false;
    var run_options: zchem.reaction.RunOptions = .{};
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--no-sanitize")) {
            sanitize = false;
        } else if (std.mem.eql(u8, option, "--check")) {
            check = true;
        } else if (std.mem.eql(u8, option, "--unique")) {
            unique = true;
        } else if (std.mem.eql(u8, option, "--max-products")) {
            run_options.max_products = try cli.intValue(usize, "number", option);
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional == 0) return cli.fail("missing reaction SMARTS", .{});
    const gpa = cli.init.gpa;
    const io = cli.init.io;

    var rdiag: zchem.reaction.Diagnostic = .{};
    var rxn = zchem.reaction.Reaction.parse(gpa, cli.positional[0], &rdiag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.InvalidReaction => return cli.fail("cannot parse reaction at position {d}: {s}", .{ rdiag.pos + 1, rdiag.message }),
    };
    defer rxn.deinit();
    if (check) {
        try cli.stdout.print("reactants={d} products={d} agents={d} errors={d} warnings={d}\n", .{
            rxn.numReactants(),
            rxn.numProducts(),
            rxn.num_agents,
            rxn.validation.errors,
            rxn.validation.warnings,
        });
        return if (rxn.validation.errors > 0) 1 else 0;
    }
    if (rxn.validation.errors > 0) {
        return cli.fail("reaction is not valid: it needs reactants and products, and a map number may occur only once among the reactants", .{});
    }
    const n_reactants = rxn.numReactants();

    var file: Io.File = .stdin();
    var close_file = false;
    if (cli.n_positional > 1 and !std.mem.eql(u8, cli.positional[1], "-")) {
        file = cli_common.openInput(io, cli.positional[1]) catch |err| {
            return cli.fail("cannot open '{s}': {s}", .{ cli.positional[1], @errorName(err) });
        };
        close_file = true;
    }
    defer if (close_file) file.close(io);
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(io, read_buffer);
    const reader = &file_reader.interface;

    var line_arena = std.heap.ArenaAllocator.init(gpa);
    defer line_arena.deinit();
    var failures: usize = 0;
    var line_no: usize = 0;
    lines: while (true) {
        const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                try cli.stderr.print("zchem react: line {d} is too long\n", .{line_no + 1});
                return 1;
            },
            else => return err,
        } orelse break;
        line_no += 1;
        const text = std.mem.trimEnd(u8, raw, "\r");
        _ = line_arena.reset(.retain_capacity);
        const allocator = line_arena.allocator();

        // One column per reactant template; the rest is copied through.
        const mols = try allocator.alloc(zchem.Mol, n_reactants);
        const ptrs = try allocator.alloc(*zchem.Mol, n_reactants);
        var pos: usize = 0;
        for (mols, ptrs, 0..) |*m, *ptr, column| {
            if (column > 0) {
                while (pos < text.len and (text[pos] == ' ' or text[pos] == '\t')) pos += 1;
            }
            const end = std.mem.indexOfAnyPos(u8, text, pos, " \t") orelse text.len;
            const smiles = text[pos..end];
            pos = end;
            if (smiles.len == 0 and column > 0) {
                failures += 1;
                try cli.stderr.print("line {d}: the reaction has {d} reactant templates, so the line needs {d} SMILES; found {d}\n", .{ line_no, n_reactants, n_reactants, column });
                continue :lines;
            }
            var diag: zchem.Diagnostic = .{};
            m.* = zchem.parseSmiles(allocator, smiles, .{ .smiles_dialect = cli.dialect, .diagnostic = &diag }) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => {
                    failures += 1;
                    try cli.stderr.print("line {d}: {s}", .{ line_no, @errorName(err) });
                    if (diag.pos) |p| try cli.stderr.print(" at position {d}", .{p + 1});
                    if (diag.atom) |atom| try cli.stderr.print(" at atom {d}", .{atom + 1});
                    if (diag.message.len > 0) try cli.stderr.print(": {s}", .{diag.message});
                    try cli.stderr.print(": {s}\n", .{smiles});
                    continue :lines;
                },
            };
            ptr.* = m;
        }
        const rest = text[pos..];

        var sets = try rxn.runReactants(allocator, ptrs, run_options);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        sets: for (0..sets.len()) |i| {
            var out: std.ArrayList(u8) = .empty;
            for (sets.get(i), 0..) |*product, k| {
                if (k > 0) try out.append(allocator, '.');
                if (sanitize) {
                    zchem.reaction.sanitizeProduct(allocator, product) catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => {
                            try cli.stderr.print("line {d}: product set {d}: product {d} cannot be sanitized ({s})\n", .{ line_no, i + 1, k + 1, @errorName(err) });
                            continue :sets;
                        },
                    };
                }
                try out.appendSlice(allocator, try zchem.writeSmiles(allocator, product, .{ .canonical = sanitize }));
            }
            if (unique and (try seen.fetchPut(allocator, out.items, {})) != null) continue;
            try cli.stdout.writeAll(out.items);
            try cli.stdout.writeAll(rest);
            try cli.stdout.writeByte('\n');
        }
    }
    return if (failures > 0) 2 else 0;
}

const Scaffold = struct {
    pub const thread_safe = true;

    generic: bool = false,

    fn molecule(self: *const Scaffold, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var s = zchem.scaffold.murckoScaffold(allocator, m) catch |err| return self.report(err, line, out);
        if (self.generic) {
            s = zchem.scaffold.genericScaffold(allocator, &s) catch |err| return self.report(err, line, out);
        }
        try out.writeAll(try zchem.writeSmiles(allocator, &s, .{}));
        try self.failed(line, out);
    }

    fn report(self: *const Scaffold, err: zchem.scaffold.Error, line: Line, out: *Io.Writer) !void {
        if (err == error.OutOfMemory) return err;
        line.failures.* += 1;
        try line.log.print("line {d}: no scaffold ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
        try self.failed(line, out);
    }

    fn failed(_: *const Scaffold, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.rest);
        try out.writeByte('\n');
    }
};

fn scaffold(cli: *Cli) !u8 {
    var handler: Scaffold = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--generic")) {
            handler.generic = true;
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const MolHash = struct {
    pub const thread_safe = true;

    functions: []const zchem.molhash.Function,
    options: zchem.molhash.Options = .{},
    header: bool = false,

    pub fn begin(self: *const MolHash, out: *Io.Writer) !void {
        if (!self.header) return;
        try out.writeAll("smiles");
        for (self.functions) |f| try out.print("\t{s}", .{f.name()});
        try out.writeAll("\tname\n");
    }

    /// With --header the output is a table with a `name` column.
    fn end(self: *const MolHash, line: Line, out: *Io.Writer) !void {
        if (self.header) try line.endRow(out) else try line.endLine(out);
    }

    fn molecule(self: *const MolHash, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        for (self.functions) |f| {
            const h = try zchem.molhash.hash(allocator, m, f, self.options);
            try out.writeByte('\t');
            try out.writeAll(h);
        }
        try self.end(line, out);
    }

    fn failed(self: *const MolHash, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        for (self.functions) |_| try out.writeByte('\t');
        try self.end(line, out);
    }
};

fn molhashCommand(cli: *Cli) !u8 {
    const all = std.enums.values(zchem.molhash.Function);
    var handler: MolHash = .{ .functions = all };
    var chosen: std.ArrayList(zchem.molhash.Function) = .empty;
    defer chosen.deinit(cli.init.gpa);
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--function")) {
            const text = try cli.value("function names", option);
            if (!std.mem.eql(u8, text, "all")) {
                var it = std.mem.tokenizeScalar(u8, text, ',');
                while (it.next()) |n| {
                    const f = zchem.molhash.Function.fromName(n) orelse return cli.fail("unknown hash function '{s}'", .{n});
                    try chosen.append(cli.init.gpa, f);
                }
                handler.functions = chosen.items;
            }
        } else if (std.mem.eql(u8, option, "--cx")) {
            handler.options.cx_stereo_groups = true;
        } else if (std.mem.eql(u8, option, "--header")) {
            handler.header = true;
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const RegHash = struct {
    pub const thread_safe = true;

    model: zchem.molhash.Model,
    options: zchem.reghash.Options = .{},
    layers: bool = false,

    fn molecule(self: *const RegHash, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        var layers = try zchem.reghash.getMolLayers(allocator, &self.model, m, self.options);
        defer layers.deinit();
        if (self.layers) {
            for (std.enums.values(zchem.reghash.Layer)) |layer| {
                try out.writeByte('\t');
                try out.writeAll(layers.get(layer));
            }
        } else {
            for ([_]zchem.reghash.Scheme{ .all_layers, .stereo_insensitive_layers, .tautomer_insensitive_layers }) |scheme| {
                try out.writeByte('\t');
                try out.writeAll(&layers.hash(scheme));
            }
        }
        try line.endLine(out);
    }

    fn failed(self: *const RegHash, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        const columns: usize = if (self.layers) 7 else 3;
        for (0..columns) |_| try out.writeByte('\t');
        try line.endLine(out);
    }
};

fn reghashCommand(cli: *Cli) !u8 {
    var handler: RegHash = .{ .model = try zchem.molhash.Model.init(cli.init.gpa) };
    defer handler.model.deinit();
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--v2")) {
            handler.options.tautomer_hash_v2 = true;
        } else if (std.mem.eql(u8, option, "--layers")) {
            handler.layers = true;
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------

/// Opens the input file of a command (standard input when null or "-").
fn openInput(cli: *Cli, path: ?[]const u8, close: *bool) !Io.File {
    close.* = false;
    const p = path orelse return .stdin();
    if (std.mem.eql(u8, p, "-")) return .stdin();
    const file = cli_common.openInput(cli.init.io, p) catch |err| {
        return cli.fail("cannot open '{s}': {s}", .{ p, @errorName(err) });
    };
    close.* = true;
    return file;
}

/// `zchem uff`: UFF energies of the records of an SD file, or the records
/// with their geometry optimized.
fn uffCommand(cli: *Cli) !u8 {
    var optimize = false;
    var max_iterations: u32 = 200;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--optimize")) {
            optimize = true;
        } else if (std.mem.eql(u8, option, "--max-iters")) {
            max_iterations = try cli.intValue(u32, "number of iterations", option);
        } else return cli.unknownOption(option);
    }
    const io = cli.init.io;
    var close_file = false;
    const file = try openInput(cli, if (cli.n_positional > 0) cli.positional[0] else null, &close_file);
    defer if (close_file) file.close(io);

    const gpa = cli.init.gpa;
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(io, read_buffer);
    var record_arena = std.heap.ArenaAllocator.init(gpa);
    defer record_arena.deinit();
    const allocator = record_arena.allocator();

    var sdf_reader = zchem.SdfReader.init(gpa, &file_reader.interface, .{ .remove_hs = false });
    defer sdf_reader.deinit();
    var sdf_writer = zchem.SdfWriter.init(allocator, cli.stdout);
    sdf_writer.generate_coords = false;

    const uff = zchem.forcefield.uff;
    if (!optimize) try cli.stdout.writeAll("energy\tbond\tangle\ttorsion\tinversion\tvdw\ttypes\tname\n");
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        _ = record_arena.reset(.retain_capacity);
        number += 1;
        var record = sdf_reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => return cli.fail("a line of the input is too long", .{}),
            else => {
                failures += 1;
                const d = sdf_reader.diagnostic;
                try reportFailure(cli.stderr, "record", number, err, .{ .line = d.line, .atom = d.atom, .message = d.message }, "");
                if (!optimize) try cli.stdout.writeAll("\t\t\t\t\t\t\t\n");
                continue;
            },
        } orelse break;
        defer record.deinit();
        const mol = &record.mol;
        var field = uff.ForceField.init(allocator, mol, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try reportFailure(cli.stderr, "record", number, err, .{}, record.name);
                if (!optimize) try cli.stdout.print("\t\t\t\t\t\t\t{s}\n", .{record.name});
                continue;
            },
        };
        const pos = try uff.flatten(allocator, mol.coords.?);
        if (optimize) {
            const result = try field.minimize(allocator, pos, .{ .max_iterations = max_iterations });
            // Not converged: out of steps (no message; --max-iters goes on)
            // or a failed minimization, which more steps do not help.
            if (result.failure()) |failure| {
                try cli.stderr.print("record {d}: optimization failed: {s}", .{ number, failure.describe() });
                if (record.name.len > 0) try cli.stderr.print(": {s}", .{record.name});
                try cli.stderr.writeByte('\n');
            }
            for (mol.coords.?, 0..) |*c, i| c.* = pos[3 * i ..][0..3].*;
            const energy_text = try std.fmt.allocPrint(allocator, "{d:.6}", .{field.energy(pos)});
            const fields = [_]zchem.SdfField{
                .{ .name = "UFF_ENERGY", .value = energy_text },
                .{ .name = "UFF_CONVERGED", .value = if (result.converged()) "1" else "0" },
            };
            try sdf_writer.write(mol, record.name, &fields);
            continue;
        }
        const t = field.terms(pos);
        try cli.stdout.print("{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t", .{ t.total(), t.bond, t.angle, t.torsion, t.inversion, t.vdw });
        const conjugated = try allocator.alloc(bool, mol.numBonds());
        zchem.stereo.findConjugatedBonds(mol, conjugated);
        for (0..mol.numAtoms()) |i| {
            if (i > 0) try cli.stdout.writeByte(',');
            const label = uff.atomLabel(mol, conjugated, @intCast(i));
            try cli.stdout.writeAll(label.slice());
            if (field.params[i] == null) try cli.stdout.writeByte('?');
        }
        try cli.stdout.print("\t{s}\n", .{record.name});
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem mmff`: MMFF energies, atom types and partial charges of the
/// records of an SD file, or the records with their geometry optimized.
fn mmffCommand(cli: *Cli) !u8 {
    const mmff = zchem.forcefield.mmff;
    var optimize = false;
    var max_iterations: u32 = 200;
    var options: mmff.Options = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--optimize")) {
            optimize = true;
        } else if (std.mem.eql(u8, option, "--max-iters")) {
            max_iterations = try cli.intValue(u32, "number of iterations", option);
        } else if (std.mem.eql(u8, option, "--variant")) {
            const text = try cli.value("mmff94 or mmff94s", option);
            options.variant = std.meta.stringToEnum(mmff.Variant, text) orelse
                return cli.fail("unknown variant '{s}' (mmff94 or mmff94s)", .{text});
        } else if (std.mem.eql(u8, option, "--dielectric-model")) {
            const text = try cli.value("constant or distance", option);
            options.dielectric_model = std.meta.stringToEnum(mmff.DielectricModel, text) orelse
                return cli.fail("unknown dielectric model '{s}' (constant or distance)", .{text});
        } else if (std.mem.eql(u8, option, "--interfragment")) {
            options.ignore_interfragment = false;
        } else if (std.mem.eql(u8, option, "--dielectric")) {
            const text = try cli.value("a dielectric constant", option);
            options.dielectric_constant = std.fmt.parseFloat(f64, text) catch
                return cli.fail("invalid dielectric constant '{s}'", .{text});
            if (!(options.dielectric_constant > 0)) return cli.fail("invalid dielectric constant '{s}'", .{text});
        } else return cli.unknownOption(option);
    }
    const io = cli.init.io;
    var close_file = false;
    const file = try openInput(cli, if (cli.n_positional > 0) cli.positional[0] else null, &close_file);
    defer if (close_file) file.close(io);

    const gpa = cli.init.gpa;
    const read_buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(read_buffer);
    var file_reader = file.readerStreaming(io, read_buffer);
    var record_arena = std.heap.ArenaAllocator.init(gpa);
    defer record_arena.deinit();
    const allocator = record_arena.allocator();

    var sdf_reader = zchem.SdfReader.init(gpa, &file_reader.interface, .{ .remove_hs = false });
    defer sdf_reader.deinit();
    var sdf_writer = zchem.SdfWriter.init(allocator, cli.stdout);
    sdf_writer.generate_coords = false;

    if (!optimize) try cli.stdout.writeAll("energy\tbond\tangle\tstretch_bend\toop\ttorsion\tvdw\telectrostatic\ttypes\tcharges\tname\n");
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        _ = record_arena.reset(.retain_capacity);
        number += 1;
        var record = sdf_reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => return cli.fail("a line of the input is too long", .{}),
            else => {
                failures += 1;
                const d = sdf_reader.diagnostic;
                try reportFailure(cli.stderr, "record", number, err, .{ .line = d.line, .atom = d.atom, .message = d.message }, "");
                if (!optimize) try cli.stdout.writeAll("\t\t\t\t\t\t\t\t\t\t\n");
                continue;
            },
        } orelse break;
        defer record.deinit();
        const mol = &record.mol;
        const props = try mmff.Properties.init(allocator, mol);
        var field = mmff.ForceField.init(allocator, mol, options) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try reportFailure(cli.stderr, "record", number, err, .{}, record.name);
                if (!optimize) {
                    try cli.stdout.writeAll("\t\t\t\t\t\t\t\t");
                    try writeList(u8, cli.stdout, props.types, "{d}");
                    try cli.stdout.print("\t\t{s}\n", .{record.name});
                }
                continue;
            },
        };
        const pos = try mmff.flatten(allocator, mol.coords.?);
        if (optimize) {
            const result = try field.minimize(allocator, pos, .{ .max_iterations = max_iterations });
            // Not converged: out of steps (no message; --max-iters goes on)
            // or a failed minimization, which more steps do not help.
            if (result.failure()) |failure| {
                try cli.stderr.print("record {d}: optimization failed: {s}", .{ number, failure.describe() });
                if (record.name.len > 0) try cli.stderr.print(": {s}", .{record.name});
                try cli.stderr.writeByte('\n');
            }
            for (mol.coords.?, 0..) |*c, i| c.* = pos[3 * i ..][0..3].*;
            const energy_text = try std.fmt.allocPrint(allocator, "{d:.6}", .{field.energy(pos)});
            const fields = [_]zchem.SdfField{
                .{ .name = "MMFF_ENERGY", .value = energy_text },
                .{ .name = "MMFF_CONVERGED", .value = if (result.converged()) "1" else "0" },
            };
            try sdf_writer.write(mol, record.name, &fields);
            continue;
        }
        const t = field.terms(pos);
        try cli.stdout.print("{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t", .{ t.total(), t.bond, t.angle, t.stretch_bend, t.oop, t.torsion, t.vdw, t.electrostatic });
        try writeList(u8, cli.stdout, props.types, "{d}");
        try cli.stdout.writeByte('\t');
        try writeList(f64, cli.stdout, props.partial_charges, "{d:.5}");
        try cli.stdout.print("\t{s}\n", .{record.name});
    }
    return if (failures > 0) 2 else 0;
}

fn writeList(comptime T: type, out: *Io.Writer, values: []const T, comptime fmt: []const u8) !void {
    for (values, 0..) |v, i| {
        if (i > 0) try out.writeByte(',');
        try out.print(fmt, .{v});
    }
}

const Embed = struct {
    // The random generator starts from `options.seed` for every molecule,
    // so a conformer does not depend on which thread embeds it.
    pub const thread_safe = true;

    options: zchem.embed.Options = .{},
    verbose: bool = false,
    /// Write every conformer kept (`--all`), not only the best one.
    all: bool = false,
    prune_rms: f64 = 0,
    /// `--exp-torsions`: list the pattern torsions instead of embedding.
    exp_torsions: bool = false,
    model: ?*const zchem.embed.torsion_preferences.Model = null,
    /// `--core`, `--core-smarts`, `--bounds-matrix` (see `cli_embed.zig`).
    core: ?*const cli_embed.Core = null,
    bounds_matrix: bool = false,

    /// With `--core`: the coordinate map of `mol`, false (reported) when
    /// the core does not correspond to it.
    fn setCore(self: *const Embed, allocator: std.mem.Allocator, mol: *zchem.Mol, line: Line, options: *zchem.embed.Options) !bool {
        const core = self.core orelse return true;
        options.coord_map = (try cli_embed.coordMap(core, allocator, mol)) orelse {
            line.failures.* += 1;
            try line.log.print("line {d}: the core does not match: {s}\n", .{ line.number, line.smiles });
            return false;
        };
        return true;
    }

    pub fn molecule(self: *const Embed, allocator: std.mem.Allocator, mol: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        if (self.exp_torsions) return self.listTorsions(allocator, mol, line, out);
        if (self.bounds_matrix) return cli_embed.writeBounds(allocator, mol, std.mem.trim(u8, line.rest, " \t"), out) catch |err| switch (err) {
            error.EmbedFailed => {
                line.failures.* += 1;
                try line.log.print("line {d}: contradictory bounds: {s}\n", .{ line.number, line.smiles });
            },
            else => return err,
        };
        if (self.all) return self.moleculeAll(allocator, mol, line, out);
        var diag: zchem.embed.Diagnostic = .{};
        var options = self.options;
        options.diagnostic = &diag;
        if (!try self.setCore(allocator, mol, line, &options)) return;
        const result = zchem.embed.embed(allocator, mol, options);
        if (self.verbose) {
            try line.log.print("line {d}: attempts {d} (bounds {d}, minimization {d}, tetrahedral {d}, chirality {d}, geometry {d}, stereo check {d}, planarity {d}), optimized {}, converged {}, energy {d:.4}\n", .{
                line.number,             diag.attempts,         diag.failed_bounds,   diag.failed_minimization,
                diag.failed_tetrahedral, diag.failed_chirality, diag.failed_geometry, diag.failed_stereo_check,
                diag.failed_planarity,   diag.optimized,        diag.converged,       diag.energy,
            });
        }
        var conformer = result catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.EmbedFailed => {
                line.failures.* += 1;
                if (diag.invalid_constraints) {
                    try line.log.print("line {d}: the constraints do not fit the molecule (an atom it does not have, an empty range or a bounds matrix of another size): {s}\n", .{ line.number, line.smiles });
                } else {
                    try line.log.print("line {d}: no conformer after {d} attempt(s): {s}\n", .{ line.number, diag.attempts, line.smiles });
                }
                return;
            },
        };
        if (self.options.optimize and !diag.optimized) {
            try line.log.print("line {d}: not optimized, geometry from distance geometry: {s}\n", .{ line.number, line.smiles });
        }
        var writer = zchem.SdfWriter.init(allocator, out);
        writer.generate_coords = false;
        const rmsd = [_]zchem.SdfField{.{ .name = "CORE_RMSD", .value = try std.fmt.allocPrint(allocator, "{d:.4}", .{diag.coord_rmsd}) }};
        writer.write(&conformer, std.mem.trim(u8, line.rest, " \t"), if (self.core != null) &rmsd else &.{}) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                line.failures.* += 1;
                try line.log.print("line {d}: bond order has no Molfile equivalent: {s}\n", .{ line.number, line.smiles });
            },
            else => return err,
        };
    }

    /// `--all`: every conformer kept, lowest energy first, each a record
    /// with the fields CONFORMER (from 1), UFF_ENERGY and UFF_CONVERGED
    /// (empty when not optimized).
    fn moleculeAll(self: *const Embed, allocator: std.mem.Allocator, mol: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var diag: zchem.embed.Diagnostic = .{};
        var options = self.options;
        options.diagnostic = &diag;
        if (!try self.setCore(allocator, mol, line, &options)) return;
        const result = zchem.embed.embedMultiple(allocator, mol, options, .{
            .num_conformers = self.options.conformers,
            .prune_rms_thresh = self.prune_rms,
        });
        if (self.verbose) {
            try line.log.print("line {d}: attempts {d} (bounds {d}, minimization {d}, tetrahedral {d}, chirality {d}, geometry {d}, stereo check {d}), conformers {d}, lowest energy {d:.4}\n", .{
                line.number,                                     diag.attempts,         diag.failed_bounds,   diag.failed_minimization,
                diag.failed_tetrahedral,                         diag.failed_chirality, diag.failed_geometry, diag.failed_stereo_check,
                if (result) |set| set.conformers.len else |_| 0, diag.energy,
            });
        }
        var set = result catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.EmbedFailed => {
                line.failures.* += 1;
                if (diag.invalid_constraints) {
                    try line.log.print("line {d}: the constraints do not fit the molecule (an atom it does not have, an empty range or a bounds matrix of another size): {s}\n", .{ line.number, line.smiles });
                } else {
                    try line.log.print("line {d}: no conformer after {d} attempt(s): {s}\n", .{ line.number, diag.attempts, line.smiles });
                }
                return;
            },
        };
        defer set.deinit();
        if (self.options.optimize and !diag.optimized) {
            try line.log.print("line {d}: not optimized, geometry from distance geometry: {s}\n", .{ line.number, line.smiles });
        }
        var writer = zchem.SdfWriter.init(allocator, out);
        writer.generate_coords = false;
        for (set.conformers, 0..) |c, i| {
            try set.select(i);
            const number = try std.fmt.allocPrint(allocator, "{d}", .{i + 1});
            const energy = if (c.energy) |e| try std.fmt.allocPrint(allocator, "{d:.6}", .{e}) else "";
            const mmff = self.options.force_field != .uff;
            const fields = [_]zchem.SdfField{
                .{ .name = "CONFORMER", .value = number },
                .{ .name = if (mmff) "MMFF_ENERGY" else "UFF_ENERGY", .value = energy },
                .{ .name = if (mmff) "MMFF_CONVERGED" else "UFF_CONVERGED", .value = if (c.energy == null) "" else if (c.converged) "1" else "0" },
                .{ .name = "CORE_RMSD", .value = try std.fmt.allocPrint(allocator, "{d:.4}", .{c.coord_rmsd}) },
            };
            writer.write(&set.mol, std.mem.trim(u8, line.rest, " \t"), fields[0..if (self.core != null) 4 else 3]) catch |err| switch (err) {
                error.UnsupportedBondOrder => {
                    line.failures.* += 1;
                    try line.log.print("line {d}: bond order has no Molfile equivalent: {s}\n", .{ line.number, line.smiles });
                    return;
                },
                else => return err,
            };
        }
    }

    /// `--exp-torsions`: RDKit's `GetExperimentalTorsions` of the molecule
    /// with its hydrogens as atoms, as BOND:PATTERN:A1-A2-A3-A4 items (0-based
    /// indices, pattern numbers in table order) separated by spaces, then a
    /// tab, the input SMILES and the name.
    fn listTorsions(self: *const Embed, allocator: std.mem.Allocator, mol: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var withh = try mol.clone(allocator);
        defer withh.deinit();
        try zchem.hydrogens.addHs(&withh);
        const list = try zchem.embed.torsion_preferences.experimentalTorsions(allocator, self.model.?, &withh);
        defer allocator.free(list);
        for (list, 0..) |t, i| {
            if (i > 0) try out.writeByte(' ');
            try out.print("{d}:{d}:{d}-{d}-{d}-{d}", .{ t.bond, t.pattern, t.atoms[0], t.atoms[1], t.atoms[2], t.atoms[3] });
        }
        try out.print("\t{s}", .{line.smiles});
        try line.endLine(out);
    }

    pub fn failed(self: *const Embed, line: Line, out: *Io.Writer) !void {
        if (!self.exp_torsions) return;
        try out.print("\t{s}", .{line.smiles});
        try line.endLine(out);
    }
};

/// `zchem embed`: a 3D conformer of each SMILES, as an SD file.
/// The most conformers `zchem embed --conformers` asks for.
const max_embed_conformers = 100_000;

fn embedCommand(cli: *Cli) !u8 {
    var handler: Embed = .{};
    var core_path: ?[]const u8 = null;
    var core_smarts: ?[]const u8 = null;
    var distances: std.ArrayList(zchem.embed.DistanceConstraint) = .empty;
    defer distances.deinit(cli.init.gpa);
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--seed")) {
            handler.options.seed = try cli.intValue(u64, "seed", option);
        } else if (std.mem.eql(u8, option, "--no-optimize")) {
            handler.options.optimize = false;
        } else if (std.mem.eql(u8, option, "--force-field")) {
            const text = try cli.value("uff, mmff94 or mmff94s", option);
            handler.options.force_field = std.meta.stringToEnum(zchem.embed.ForceFieldKind, text) orelse
                return cli.fail("unknown force field '{s}' (uff, mmff94 or mmff94s)", .{text});
        } else if (std.mem.eql(u8, option, "--verbose")) {
            handler.verbose = true;
        } else if (std.mem.eql(u8, option, "--conformers")) {
            handler.options.conformers = try cli.intValue(u32, "number of conformers", option);
            if (handler.options.conformers > max_embed_conformers) return cli.fail("--conformers is at most {d}", .{max_embed_conformers});
        } else if (std.mem.eql(u8, option, "--max-attempts")) {
            handler.options.max_attempts = try cli.intValue(u32, "number of attempts", option);
        } else if (std.mem.eql(u8, option, "--max-iters")) {
            handler.options.max_iterations = try cli.intValue(u32, "number of iterations", option);
        } else if (std.mem.eql(u8, option, "--all")) {
            handler.all = true;
        } else if (std.mem.eql(u8, option, "--prune-rms")) {
            const text = try cli.value("a distance in Angstrom", option);
            handler.prune_rms = std.fmt.parseFloat(f64, text) catch return cli.fail("invalid RMSD threshold '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--torsions")) {
            const text = try cli.value("zchem, etkdg_v3 or sr_etkdg_v3", option);
            handler.options.torsions = std.meta.stringToEnum(zchem.embed.Torsions, text) orelse
                return cli.fail("unknown torsions '{s}' (zchem, etkdg_v3 or sr_etkdg_v3)", .{text});
        } else if (std.mem.eql(u8, option, "--exp-torsions")) {
            handler.exp_torsions = true;
        } else if (std.mem.eql(u8, option, "--core")) {
            core_path = try cli.value("an SD file", option);
            cli.option_input = core_path;
        } else if (std.mem.eql(u8, option, "--core-smarts")) {
            core_smarts = try cli.value("a SMARTS pattern", option);
        } else if (std.mem.eql(u8, option, "--distance")) {
            const text = try cli.value("I,J,MIN,MAX", option);
            try distances.append(cli.init.gpa, cli_embed.parseDistance(text) orelse return cli.fail("invalid distance '{s}' (I,J,MIN,MAX)", .{text}));
        } else if (std.mem.eql(u8, option, "--bounds-matrix")) {
            handler.bounds_matrix = true;
        } else return cli.unknownOption(option);
    }
    if (handler.prune_rms > 0 and !handler.all) return cli.fail("--prune-rms needs --all", .{});
    handler.options.distance_constraints = distances.items;
    if (core_smarts != null and core_path == null) return cli.fail("--core-smarts needs --core", .{});
    var core: ?cli_embed.Core = null;
    defer if (core) |*c| c.deinit(cli.init.gpa);
    if (core_path) |path| {
        core = cli_embed.loadCore(cli.init.gpa, cli.init.io, path, core_smarts, cli.stderr) catch |err| switch (err) {
            error.BadCore => return 1,
            else => return err,
        };
        handler.core = &core.?;
    }
    var model: ?zchem.embed.torsion_preferences.Model = null;
    defer if (model) |*m| m.deinit();
    if (handler.options.torsions.tables() != null or handler.exp_torsions) {
        model = try .init(cli.init.gpa, handler.options.torsions.tables() orelse .etkdg_v3);
        handler.model = &model.?;
        handler.options.torsion_model = &model.?;
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

/// Records of an SD file read with their hydrogens, one at a time.
const SdInput = struct {
    io: Io,
    file: Io.File,
    close: bool,
    buffer: []u8,
    file_reader: Io.File.Reader,
    reader: zchem.SdfReader,
    number: usize = 0,

    /// Initializes in place: the reader points into `file_reader`.
    fn open(self: *SdInput, cli: *Cli, path: ?[]const u8) !void {
        const gpa = cli.init.gpa;
        self.io = cli.init.io;
        self.number = 0;
        self.file = try openInput(cli, path, &self.close);
        errdefer if (self.close) self.file.close(self.io);
        self.buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
        self.file_reader = self.file.readerStreaming(self.io, self.buffer);
        self.reader = zchem.SdfReader.init(gpa, &self.file_reader.interface, .{ .remove_hs = false });
    }

    fn deinit(self: *SdInput, gpa: std.mem.Allocator) void {
        self.reader.deinit();
        gpa.free(self.buffer);
        if (self.close) self.file.close(self.io);
    }

    /// The next record, null at the end. A record that cannot be read is
    /// reported and comes back as `error.BadRecord`.
    fn next(self: *SdInput, cli: *Cli) !?zchem.sdf.Record {
        self.number += 1;
        return self.reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => return cli.fail("a line of the input is too long", .{}),
            else => {
                const d = self.reader.diagnostic;
                try reportFailure(cli.stderr, "record", self.number, err, .{ .line = d.line, .atom = d.atom, .message = d.message }, "");
                return error.BadRecord;
            },
        };
    }
};

/// `zchem desc3d`: shape descriptors of the records of an SD file.
fn desc3dCommand(cli: *Cli) !u8 {
    var options: zchem.descriptors3d.Options = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--no-masses")) {
            options.use_atomic_masses = false;
        } else return cli.unknownOption(option);
    }
    const gpa = cli.init.gpa;
    var input: SdInput = undefined;
    try input.open(cli, if (cli.n_positional > 0) cli.positional[0] else null);
    defer input.deinit(gpa);
    const names = zchem.descriptors3d.Descriptors.names;
    for (names) |name| try cli.stdout.print("{s}\t", .{name});
    try cli.stdout.writeAll("name\n");
    var failures: usize = 0;
    while (true) {
        var record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => {
                failures += 1;
                for (names) |_| try cli.stdout.writeByte('\t');
                try cli.stdout.writeByte('\n');
                continue;
            },
            else => return err,
        }) orelse break;
        defer record.deinit();
        const d = zchem.descriptors3d.compute(&record.mol, options) catch |err| {
            failures += 1;
            try reportFailure(cli.stderr, "record", input.number, err, .{}, record.name);
            for (names) |_| try cli.stdout.writeByte('\t');
            try cli.stdout.print("{s}\n", .{record.name});
            continue;
        };
        for (d.values()) |v| try cli.stdout.print("{d:.8}\t", .{v});
        try cli.stdout.print("{s}\n", .{record.name});
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem addhs`: the records of an SD file with their hydrogens as atoms,
/// placed from the coordinates of the rest.
fn addhsCommand(cli: *Cli) !u8 {
    while (try cli.nextOption(1)) |option| return cli.unknownOption(option);
    const gpa = cli.init.gpa;
    var input: SdInput = undefined;
    try input.open(cli, if (cli.n_positional > 0) cli.positional[0] else null);
    defer input.deinit(gpa);
    // Hydrogens already present become counts first, so that every
    // hydrogen is placed.
    input.reader.options.remove_hs = true;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        var record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => {
                failures += 1;
                continue;
            },
            else => return err,
        }) orelse break;
        defer record.deinit();
        try zchem.hydrogens.addHsWithCoords(&record.mol);
        var writer = zchem.SdfWriter.init(arena_state.allocator(), cli.stdout);
        writer.generate_coords = false;
        writer.write(&record.mol, record.name, record.fields) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                failures += 1;
                try reportFailure(cli.stderr, "record", input.number, err, .{}, record.name);
            },
            else => return err,
        };
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem rms`: RMSD between the records of two SD files, pair by pair.
fn rmsCommand(cli: *Cli) !u8 {
    var symmetry = true;
    var superpose = true;
    var match_options: zchem.alignment.MatchOptions = .{};
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--heavy")) {
            match_options.heavy_atoms_only = true;
        } else if (std.mem.eql(u8, option, "--no-symmetry")) {
            symmetry = false;
        } else if (std.mem.eql(u8, option, "--no-align")) {
            superpose = false;
        } else if (std.mem.eql(u8, option, "--max-matches")) {
            match_options.max_matches = try cli.intValue(usize, "number of matches", option);
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional != 2) return cli.fail("needs two SD files", .{});
    const gpa = cli.init.gpa;
    var ref_input: SdInput = undefined;
    try ref_input.open(cli, cli.positional[0]);
    defer ref_input.deinit(gpa);
    var probe_input: SdInput = undefined;
    try probe_input.open(cli, cli.positional[1]);
    defer probe_input.deinit(gpa);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        const allocator = arena_state.allocator();
        var bad = false;
        var ref = ref_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (ref) |*r| r.deinit();
        var probe = probe_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (probe) |*p| p.deinit();
        if (ref == null and probe == null and !bad) break;
        if (ref == null or probe == null) {
            failures += 1;
            if (bad) {
                try cli.stdout.writeAll("\t\n");
                continue;
            }
            try cli.stderr.print("record {d}: the files have different numbers of records\n", .{ref_input.number});
            break;
        }
        const name = probe.?.name;
        const value = rmsOf(allocator, &probe.?.mol, &ref.?.mol, symmetry, superpose, match_options) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try reportFailure(cli.stderr, "record", ref_input.number, err, .{}, name);
                try cli.stdout.print("\t{s}\n", .{name});
                continue;
            },
        };
        try cli.stdout.print("{d:.8}\t{s}\n", .{ value, name });
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem tfd`: torsion fingerprint deviations between the records of two
/// SD files, or between the records of one.
fn tfdCommand(cli: *Cli) !u8 {
    const tfd = zchem.tfd;
    var options: tfd.Options = .{};
    var details = false;
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--details")) {
            details = true;
        } else if (std.mem.eql(u8, option, "--no-weights")) {
            options.use_weights = false;
        } else if (std.mem.eql(u8, option, "--max-dev")) {
            const text = try cli.value("equal or spec", option);
            options.max_dev = std.meta.stringToEnum(tfd.MaxDev, text) orelse return cli.fail("invalid --max-dev '{s}' (equal or spec)", .{text});
        } else if (std.mem.eql(u8, option, "--symm-radius")) {
            options.symm_radius = try cli.intValue(u32, "radius", option);
        } else if (std.mem.eql(u8, option, "--keep-colinear")) {
            options.ignore_colinear_bonds = false;
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional == 0) return cli.fail("needs one or two SD files", .{});
    const gpa = cli.init.gpa;
    var ref_input: SdInput = undefined;
    try ref_input.open(cli, cli.positional[0]);
    defer ref_input.deinit(gpa);
    if (cli.n_positional == 1) return tfdMatrixCommand(cli, &ref_input, options);
    var probe_input: SdInput = undefined;
    try probe_input.open(cli, cli.positional[1]);
    defer probe_input.deinit(gpa);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        var bad = false;
        var ref = ref_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (ref) |*r| r.deinit();
        var probe = probe_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (probe) |*p| p.deinit();
        if (ref == null and probe == null and !bad) break;
        if (ref == null or probe == null) {
            failures += 1;
            if (bad) {
                try cli.stdout.writeAll("\t\n");
                continue;
            }
            try cli.stderr.print("record {d}: the files have different numbers of records\n", .{ref_input.number});
            break;
        }
        const name = probe.?.name;
        const value = tfd.tfdBetweenMolecules(arena_state.allocator(), &ref.?.mol, &probe.?.mol, options) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try reportFailure(cli.stderr, "record", ref_input.number, err, .{}, name);
                try cli.stdout.print("\t{s}\n", .{name});
                continue;
            },
        };
        try cli.stdout.print("{d:.8}\t{s}", .{ value, name });
        if (details) {
            try cli.stdout.writeByte('\t');
            try tfd.writeDetails(cli.stdout, arena_state.allocator(), &ref.?.mol, &probe.?.mol, options);
        }
        try cli.stdout.writeByte('\n');
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem align`: Open3DAlign of the records of PROBE onto those of REF.
fn alignCommand(cli: *Cli) !u8 {
    const o3a = zchem.o3a;
    var options: o3a.Options = .{};
    var kind: ?enum { mmff, crippen } = null;
    var table = false;
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--o3a")) {
            kind = .mmff;
        } else if (std.mem.eql(u8, option, "--crippen")) {
            kind = .crippen;
        } else if (std.mem.eql(u8, option, "--reflect")) {
            options.reflect = true;
        } else if (std.mem.eql(u8, option, "--accuracy")) {
            options.accuracy = try cli.intValue(u2, "accuracy (0 to 3)", option);
        } else if (std.mem.eql(u8, option, "--local")) {
            options.local_only = true;
        } else if (std.mem.eql(u8, option, "--table")) {
            table = true;
        } else return cli.unknownOption(option);
    }
    if (kind == null) return cli.fail("needs --o3a or --crippen", .{});
    if (cli.n_positional != 2) return cli.fail("needs two SD files", .{});
    const gpa = cli.init.gpa;
    var ref_input: SdInput = undefined;
    try ref_input.open(cli, cli.positional[0]);
    defer ref_input.deinit(gpa);
    var probe_input: SdInput = undefined;
    try probe_input.open(cli, cli.positional[1]);
    defer probe_input.deinit(gpa);
    var model: ?zchem.crippen.Model = null;
    defer if (model) |*m| m.deinit();
    if (kind == .crippen) model = try .init(gpa);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        const allocator = arena_state.allocator();
        // A record that cannot be read (reported) is a failure even when it
        // is the last of its file.
        var bad = false;
        var ref = ref_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (ref) |*r| r.deinit();
        var probe = probe_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (probe) |*p| p.deinit();
        if (ref == null and probe == null and !bad) break;
        if (ref == null or probe == null) {
            failures += 1;
            if (bad) continue;
            try cli.stderr.print("record {d}: the files have different numbers of records\n", .{ref_input.number});
            break;
        }
        const p = &probe.?.mol;
        const r = &ref.?.mol;
        var result = (switch (kind.?) {
            .mmff => o3a.computeMmff(allocator, p, r, options),
            .crippen => o3a.computeCrippenWith(allocator, &model.?, p, r, options),
        }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try reportFailure(cli.stderr, "record", ref_input.number, err, .{}, probe.?.name);
                if (table) try cli.stdout.print("\t\t\t{s}\n", .{probe.?.name});
                continue;
            },
        };
        defer result.deinit();
        const rmsd = try result.apply(p, r);
        if (table) {
            try cli.stdout.print("{d:.6}\t{d:.6}\t", .{ result.score, rmsd });
            for (result.matches, 0..) |m, i| {
                if (i > 0) try cli.stdout.writeByte(',');
                try cli.stdout.print("{d}:{d}", .{ m.probe, m.ref });
            }
            try cli.stdout.print("\t{s}\n", .{probe.?.name});
            continue;
        }
        const score_text = try std.fmt.allocPrint(allocator, "{d:.6}", .{result.score});
        const rmsd_text = try std.fmt.allocPrint(allocator, "{d:.6}", .{rmsd});
        var fields: std.ArrayList(zchem.SdfField) = .empty;
        try fields.appendSlice(allocator, probe.?.fields);
        try fields.append(allocator, .{ .name = "O3A_SCORE", .value = score_text });
        try fields.append(allocator, .{ .name = "O3A_RMSD", .value = rmsd_text });
        var writer = zchem.SdfWriter.init(allocator, cli.stdout);
        writer.generate_coords = false;
        writer.write(p, probe.?.name, fields.items) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                failures += 1;
                try reportFailure(cli.stderr, "record", ref_input.number, err, .{}, probe.?.name);
            },
            else => return err,
        };
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem tfd FILE`: every record against every earlier one, in the atom
/// order and with the torsions of the first record.
fn tfdMatrixCommand(cli: *Cli, input: *SdInput, options: zchem.tfd.Options) !u8 {
    const tfd = zchem.tfd;
    const gpa = cli.init.gpa;
    var records: std.ArrayList(zchem.sdf.Record) = .empty;
    defer {
        for (records.items) |*r| r.deinit();
        records.deinit(gpa);
    }
    while (true) {
        const record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => return 2,
            else => return err,
        }) orelse break;
        try records.append(gpa, record);
    }
    if (records.items.len == 0) return 0;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const first = &records.items[0].mol;
    const confs = try arena.alloc([]const zchem.mol.Coord, records.items.len);
    for (records.items, confs, 1..) |*r, *c, number| {
        const err: anyerror = blk: {
            // As GetTFDMatrix, which takes the conformers of one molecule,
            // stereo read from the coordinates is not compared.
            if (number > 1 and !try tfd.sameMolecule(arena, first, &r.mol, false)) break :blk error.DifferentMolecules;
            c.* = tfd.coordsInAtomOrder(arena, first, &r.mol) catch |e| switch (e) {
                error.OutOfMemory => return e,
                else => break :blk e,
            };
            continue;
        };
        try reportFailure(cli.stderr, "record", number, err, .{}, r.name);
        return 2;
    }
    const matrix = tfd.tfdMatrix(arena, first, confs, options) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try reportFailure(cli.stderr, "record", 1, err, .{}, records.items[0].name);
            return 2;
        },
    };
    var k: usize = 0;
    for (1..confs.len) |i| {
        for (0..i) |j| {
            if (j > 0) try cli.stdout.writeByte('\t');
            try cli.stdout.print("{d:.8}", .{matrix[k]});
            k += 1;
        }
        try cli.stdout.writeByte('\n');
    }
    return 0;
}

fn rmsOf(allocator: std.mem.Allocator, probe: *zchem.Mol, ref: *zchem.Mol, symmetry: bool, superpose: bool, options: zchem.alignment.MatchOptions) !f64 {
    const al = zchem.alignment;
    const pc = probe.coords orelse return error.NoCoordinates;
    const rc = ref.coords orelse return error.NoCoordinates;
    if (symmetry) {
        var matches = try al.findMatches(allocator, probe, ref, options);
        defer matches.deinit();
        if (superpose) {
            const best = al.bestAlignment(pc, rc, &matches, null) orelse return error.NoMatch;
            return best.rmsd;
        }
        return al.bestRmsInPlace(pc, rc, &matches) orelse error.NoMatch;
    }
    // Atom i against atom i, hydrogens left out with --heavy.
    if (probe.numAtoms() != ref.numAtoms()) return error.SizeMismatch;
    var pairs: std.ArrayList(al.AtomPair) = .empty;
    defer pairs.deinit(allocator);
    for (0..probe.numAtoms()) |i| {
        if (options.heavy_atoms_only and (probe.atoms.items[i].atomic_num == 1 or ref.atoms.items[i].atomic_num == 1)) continue;
        try pairs.append(allocator, .{ .probe = @intCast(i), .ref = @intCast(i) });
    }
    if (superpose) return al.alignMol(allocator, probe, ref, .{ .pairs = pairs.items }, .{});
    const p = try allocator.alloc(zchem.mol.Coord, pairs.items.len);
    defer allocator.free(p);
    const r = try allocator.alloc(zchem.mol.Coord, pairs.items.len);
    defer allocator.free(r);
    for (pairs.items, p, r) |pair, *pp, *rr| {
        pp.* = pc[pair.probe];
        rr.* = rc[pair.ref];
    }
    return al.rmsInPlace(r, p);
}

/// `zchem usr`: USR (or USRCAT with `--cat`) descriptors of the records of
/// an SD file, one per line, then a tab and the title.
fn usrCommand(cli: *Cli) !u8 {
    var cat = false;
    var classes = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--cat")) {
            cat = true;
        } else if (std.mem.eql(u8, option, "--classes")) {
            classes = true;
        } else return cli.unknownOption(option);
    }
    const gpa = cli.init.gpa;
    var input: SdInput = undefined;
    try input.open(cli, if (cli.n_positional > 0) cli.positional[0] else null);
    defer input.deinit(gpa);
    var model = try zchem.usr.Model.init(gpa);
    defer model.deinit();
    const width: usize = if (cat) 60 else 12;
    var failures: usize = 0;
    while (true) {
        var record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => {
                failures += 1;
                for (0..width) |_| try cli.stdout.writeByte('\t');
                try cli.stdout.writeByte('\n');
                continue;
            },
            else => return err,
        }) orelse break;
        defer record.deinit();
        if (classes) {
            // The atoms of each USRCAT feature class, for checking the patterns.
            const ids = try model.atomIds(gpa, &record.mol);
            defer zchem.usr.freeAtomIds(gpa, ids);
            for (ids, 0..) |list, k| {
                if (k > 0) try cli.stdout.writeByte('\t');
                for (list, 0..) |id, n| try cli.stdout.print("{s}{d}", .{ if (n > 0) "," else "", id });
            }
            try cli.stdout.print("\t{s}\n", .{record.name});
            continue;
        }
        const values: ?[]f64 = if (cat)
            zchem.usr.usrcat(gpa, &model, &record.mol, null) catch null
        else if (zchem.usr.usr(gpa, &record.mol)) |v| try gpa.dupe(f64, &v) else |_| null;
        defer if (values) |v| gpa.free(v);
        if (values) |v| {
            for (v) |x| try cli.stdout.print("{d:.8}\t", .{x});
        } else {
            failures += 1;
            try cli.stderr.print("record {d}: cannot describe: {s}\n", .{ input.number, record.name });
            for (0..width) |_| try cli.stdout.writeByte('\t');
        }
        try cli.stdout.print("{s}\n", .{record.name});
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem usrscore`: the USR similarity of two tab-separated descriptor
/// tables from `zchem usr`, line by line.
fn usrScoreCommand(cli: *Cli) !u8 {
    while (try cli.nextOption(2)) |option| return cli.unknownOption(option);
    if (cli.n_positional != 2) return cli.fail("needs two descriptor files", .{});
    const gpa = cli.init.gpa;
    var tables: [2][]u8 = undefined;
    var read: usize = 0;
    defer for (tables[0..read]) |t| gpa.free(t);
    for (cli.positional[0..2], 0..) |path, k| {
        tables[k] = Io.Dir.cwd().readFileAlloc(cli.init.io, path, gpa, .limited(1 << 30)) catch |err|
            return cli.fail("cannot read '{s}': {s}", .{ path, @errorName(err) });
        read += 1;
    }
    var it0 = tableLines(tables[0]);
    var it1 = tableLines(tables[1]);
    var failures: usize = 0;
    var line_no: usize = 0;
    while (true) {
        const n0 = it0.next();
        const n1 = it1.next();
        if (n0 == null and n1 == null) break;
        line_no += 1;
        const l0 = std.mem.trimEnd(u8, n0 orelse "", "\r");
        const l1 = std.mem.trimEnd(u8, n1 orelse "", "\r");
        if (l0.len == 0 and l1.len == 0) continue;
        if (l0.len == 0 or l1.len == 0) {
            if (n0 == null or n1 == null) {
                // One file ended: the rest of the other has nothing to pair.
                const longer = if (n0 == null) cli.positional[1] else cli.positional[0];
                try cli.stderr.print("zchem usrscore: line {d}: '{s}' has more lines than the other file\n", .{ line_no, longer });
                failures += 1;
                break;
            }
            try cli.stderr.print("zchem usrscore: line {d}: empty in '{s}'\n", .{ line_no, if (l0.len == 0) cli.positional[0] else cli.positional[1] });
            failures += 1;
            try cli.stdout.writeByte('\n');
            continue;
        }
        var v0: std.ArrayList(f64) = .empty;
        defer v0.deinit(gpa);
        var v1: std.ArrayList(f64) = .empty;
        defer v1.deinit(gpa);
        const ok0 = parseNumbers(gpa, l0, &v0);
        const ok1 = parseNumbers(gpa, l1, &v1);
        if (!ok0 or !ok1) {
            try cli.stderr.print("zchem usrscore: line {d}: no descriptor numbers in '{s}'\n", .{ line_no, if (!ok0) cli.positional[0] else cli.positional[1] });
        } else if (v0.items.len != v1.items.len) {
            try cli.stderr.print("zchem usrscore: line {d}: {d} numbers against {d} (USR and USRCAT?)\n", .{ line_no, v0.items.len, v1.items.len });
        } else if (zchem.usr.score(v0.items, v1.items, null)) |s| {
            try cli.stdout.print("{d:.8}\n", .{s});
            continue;
        } else |err| {
            try cli.stderr.print("zchem usrscore: line {d}: {t}\n", .{ line_no, err });
        }
        failures += 1;
        try cli.stdout.writeByte('\n');
    }
    return if (failures > 0) 2 else 0;
}

/// The lines of a table; a final line break ends the last line and does
/// not start another, and an empty file has no lines.
fn tableLines(text: []const u8) std.mem.SplitIterator(u8, .scalar) {
    const body = if (std.mem.endsWith(u8, text, "\n")) text[0 .. text.len - 1] else text;
    var it = std.mem.splitScalar(u8, body, '\n');
    if (text.len == 0) it.index = null;
    return it;
}

test tableLines {
    var it = tableLines("a\nb\n");
    try std.testing.expectEqualStrings("a", it.next().?);
    try std.testing.expectEqualStrings("b", it.next().?);
    try std.testing.expect(it.next() == null);
    it = tableLines("");
    try std.testing.expect(it.next() == null);
    it = tableLines("\n");
    try std.testing.expectEqualStrings("", it.next().?);
    try std.testing.expect(it.next() == null);
}

/// The leading tab-separated numbers of a line, as many as make whole
/// blocks of 12 (a title that happens to be a number is left out); false
/// if there are none.
fn parseNumbers(gpa: std.mem.Allocator, line: []const u8, out: *std.ArrayList(f64)) bool {
    var it = std.mem.splitScalar(u8, line, '\t');
    while (it.next()) |field| {
        const v = std.fmt.parseFloat(f64, field) catch break;
        out.append(gpa, v) catch return false;
    }
    out.shrinkRetainingCapacity(out.items.len - out.items.len % zchem.usr.block_len);
    return out.items.len > 0;
}

/// `zchem shape`: shape distance between the records of two SD files, pair
/// by pair, as placed (no alignment).
fn shapeCommand(cli: *Cli) !u8 {
    const Metric = enum { tanimoto, tversky, protrude };
    var metric: Metric = .tanimoto;
    var options: zchem.shape.Options = .{};
    var alpha: f64 = 1.0;
    var beta: f64 = 1.0;
    var orient = false;
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--metric")) {
            const text = try cli.value("tanimoto, tversky or protrude", option);
            metric = std.meta.stringToEnum(Metric, text) orelse return cli.fail("unknown metric '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--alpha")) {
            alpha = try cli.floatValue("alpha", option);
            if (!(alpha >= 0 and std.math.isFinite(alpha))) return cli.fail("--alpha needs a number of 0 or more", .{});
        } else if (std.mem.eql(u8, option, "--beta")) {
            beta = try cli.floatValue("beta", option);
            if (!(beta >= 0 and std.math.isFinite(beta))) return cli.fail("--beta needs a number of 0 or more", .{});
        } else if (std.mem.eql(u8, option, "--spacing")) {
            options.grid_spacing = try cli.floatValue("grid spacing", option);
            if (!(options.grid_spacing > 0 and std.math.isFinite(options.grid_spacing))) return cli.fail("--spacing needs a number above 0", .{});
        } else if (std.mem.eql(u8, option, "--bits")) {
            const n = try cli.intValue(u8, "number of bits", option);
            options.bits = switch (n) {
                1 => .one_bit,
                2 => .two_bits,
                4 => .four_bits,
                8 => .eight_bits,
                16 => .sixteen_bits,
                else => return cli.fail("bits must be 1, 2, 4, 8 or 16", .{}),
            };
        } else if (std.mem.eql(u8, option, "--vdw-scale")) {
            options.vdw_scale = try cli.floatValue("scale", option);
            if (!(options.vdw_scale >= 0 and std.math.isFinite(options.vdw_scale))) return cli.fail("--vdw-scale needs a number of 0 or more", .{});
        } else if (std.mem.eql(u8, option, "--step")) {
            options.step_size = try cli.floatValue("step size", option);
            if (!(options.step_size > 0 and std.math.isFinite(options.step_size))) return cli.fail("--step needs a number above 0", .{});
        } else if (std.mem.eql(u8, option, "--max-layers")) {
            options.max_layers = try cli.intValue(i32, "number of layers", option);
        } else if (std.mem.eql(u8, option, "--with-hs")) {
            options.ignore_hs = false;
        } else if (std.mem.eql(u8, option, "--no-reorder")) {
            options.allow_reordering = false;
        } else if (std.mem.eql(u8, option, "--orient")) {
            orient = true;
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional != 2) return cli.fail("needs two SD files", .{});
    if (orient and metric != .tanimoto) return cli.fail("--orient only goes with the tanimoto metric", .{});
    const gpa = cli.init.gpa;
    var ref_input: SdInput = undefined;
    try ref_input.open(cli, cli.positional[0]);
    defer ref_input.deinit(gpa);
    var probe_input: SdInput = undefined;
    try probe_input.open(cli, cli.positional[1]);
    defer probe_input.deinit(gpa);
    var failures: usize = 0;
    while (true) {
        var bad = false;
        var ref = ref_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (ref) |*r| r.deinit();
        var probe = probe_input.next(cli) catch |err| switch (err) {
            error.BadRecord => blk: {
                bad = true;
                break :blk null;
            },
            else => return err,
        };
        defer if (probe) |*p| p.deinit();
        if (ref == null and probe == null and !bad) break;
        if (ref == null or probe == null) {
            failures += 1;
            if (bad) {
                try cli.stdout.writeAll("\t\n");
                continue;
            }
            try cli.stderr.print("record {d}: the files have different numbers of records\n", .{ref_input.number});
            break;
        }
        const name = probe.?.name;
        const result = switch (metric) {
            .tanimoto => if (orient)
                zchem.shape.orientedTanimotoDist(gpa, &ref.?.mol, &probe.?.mol, options, true)
            else
                zchem.shape.tanimotoDist(gpa, &ref.?.mol, &probe.?.mol, options),
            .tversky => zchem.shape.tverskyIndex(gpa, &ref.?.mol, &probe.?.mol, alpha, beta, options),
            .protrude => zchem.shape.protrudeDist(gpa, &ref.?.mol, &probe.?.mol, options),
        };
        // Out of memory too is a failure of the record (the grids are by far
        // the largest allocation): the next pair may fit.
        const value = result catch |err| {
            failures += 1;
            try reportFailure(cli.stderr, "record", ref_input.number, err, .{}, name);
            try cli.stdout.print("\t{s}\n", .{name});
            continue;
        };
        try cli.stdout.print("{d:.8}\t{s}\n", .{ value, name });
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem orient`: the records of an SD file in the frame of their
/// principal axes (RDKit's CanonicalizeConformer).
fn orientCommand(cli: *Cli) !u8 {
    var ignore_hs = true;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--with-hs")) {
            ignore_hs = false;
        } else return cli.unknownOption(option);
    }
    return transformRecords(cli, .{ .orient = ignore_hs }, &.{});
}

const Reorient = union(enum) { none, orient: bool };

const GeomOp = struct {
    kind: enum { length, angle, dihedral },
    atoms: [4]u32,
    value: f64,
};

/// `zchem setgeom`: sets bond lengths (Angstrom), angles and dihedrals
/// (degrees) of the records of an SD file, in the order given. Atoms are
/// numbered from 0.
fn setgeomCommand(cli: *Cli) !u8 {
    var ops: [32]GeomOp = undefined;
    var n_ops: usize = 0;
    while (try cli.nextOption(1)) |option| {
        const n_atoms: usize = if (std.mem.eql(u8, option, "--length")) 2 else if (std.mem.eql(u8, option, "--angle")) 3 else if (std.mem.eql(u8, option, "--dihedral")) 4 else return cli.unknownOption(option);
        if (n_ops == ops.len) return cli.fail("too many operations", .{});
        var op: GeomOp = .{ .kind = switch (n_atoms) {
            2 => .length,
            3 => .angle,
            else => .dihedral,
        }, .atoms = .{ 0, 0, 0, 0 }, .value = 0 };
        for (0..n_atoms) |k| op.atoms[k] = try cli.intValue(u32, "atom index", option);
        for (0..n_atoms) |k| for (0..k) |m| if (op.atoms[k] == op.atoms[m])
            return cli.fail("{s} needs {d} different atoms", .{ option, n_atoms });
        op.value = try cli.floatValue("value", option);
        if (!std.math.isFinite(op.value)) return cli.fail("{s} needs a finite value", .{option});
        if (op.kind == .length and !(op.value > 0)) return cli.fail("--length needs a length above 0", .{});
        ops[n_ops] = op;
        n_ops += 1;
    }
    if (n_ops == 0) return cli.fail("needs --length, --angle or --dihedral", .{});
    return transformRecords(cli, .none, ops[0..n_ops]);
}

fn transformRecords(cli: *Cli, orient: Reorient, ops: []const GeomOp) !u8 {
    const gpa = cli.init.gpa;
    var input: SdInput = undefined;
    try input.open(cli, if (cli.n_positional > 0) cli.positional[0] else null);
    defer input.deinit(gpa);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        const allocator = arena_state.allocator();
        var record = (input.next(cli) catch |err| switch (err) {
            error.BadRecord => {
                failures += 1;
                continue;
            },
            else => return err,
        }) orelse break;
        defer record.deinit();
        const outcome = applyGeometry(allocator, &record.mol, orient, ops);
        outcome catch |err| {
            if (err == error.OutOfMemory) return err;
            failures += 1;
            try reportFailure(cli.stderr, "record", input.number, err, .{}, record.name);
            continue;
        };
        var writer = zchem.SdfWriter.init(allocator, cli.stdout);
        writer.generate_coords = false;
        writer.write(&record.mol, record.name, record.fields) catch |err| switch (err) {
            error.UnsupportedBondOrder => {
                failures += 1;
                try reportFailure(cli.stderr, "record", input.number, err, .{}, record.name);
            },
            else => return err,
        };
    }
    return if (failures > 0) 2 else 0;
}

fn applyGeometry(allocator: std.mem.Allocator, m: *zchem.Mol, orient: Reorient, ops: []const GeomOp) zchem.mol_transforms.Error!void {
    const mt = zchem.mol_transforms;
    switch (orient) {
        .orient => |ignore_hs| try mt.canonicalizeConformer(m, .{ .ignore_hs = ignore_hs }),
        .none => {},
    }
    for (ops) |op| {
        const a = op.atoms;
        const n: usize = switch (op.kind) {
            .length => 2,
            .angle => 3,
            .dihedral => 4,
        };
        for (a[0..n]) |idx| if (idx >= m.numAtoms()) return error.NotBonded;
        switch (op.kind) {
            .length => try mt.setBondLength(allocator, m, a[0], a[1], op.value),
            .angle => try mt.setAngleDeg(allocator, m, a[0], a[1], a[2], op.value),
            .dihedral => try mt.setDihedralDeg(allocator, m, a[0], a[1], a[2], a[3], op.value),
        }
    }
}

/// The molecules of the whole input with their names, for `zchem network`.
const NetworkInput = struct {
    gpa: std.mem.Allocator,
    mols: std.ArrayList(*zchem.Mol) = .empty,
    names: std.ArrayList([]const u8) = .empty,
    /// Line number and SMILES of each molecule, for messages.
    lines: std.ArrayList(struct { number: usize, smiles: []const u8 }) = .empty,

    fn molecule(self: *NetworkInput, _: std.mem.Allocator, m: *zchem.Mol, line: Line, _: *Io.Writer) !void {
        const copy = try self.gpa.create(zchem.Mol);
        errdefer self.gpa.destroy(copy);
        copy.* = try m.clone(self.gpa);
        errdefer copy.deinit();
        const name = try self.gpa.dupe(u8, std.mem.trim(u8, line.rest, " \t"));
        errdefer self.gpa.free(name);
        try self.mols.append(self.gpa, copy);
        errdefer _ = self.mols.pop();
        try self.names.append(self.gpa, name);
        errdefer self.gpa.free(self.names.pop().?);
        const smiles = try self.gpa.dupe(u8, line.smiles);
        errdefer self.gpa.free(smiles);
        try self.lines.append(self.gpa, .{ .number = line.number, .smiles = smiles });
    }

    fn failed(_: *NetworkInput, _: Line, _: *Io.Writer) !void {}

    fn deinit(self: *NetworkInput) void {
        for (self.mols.items) |m| {
            m.deinit();
            self.gpa.destroy(m);
        }
        self.mols.deinit(self.gpa);
        for (self.names.items) |n| self.gpa.free(n);
        self.names.deinit(self.gpa);
        for (self.lines.items) |l| self.gpa.free(l.smiles);
        self.lines.deinit(self.gpa);
    }
};

/// `zchem network`: the scaffold network of all the molecules of the input
/// (RDKit's CreateScaffoldNetwork). One `node` line per node (index, SMILES,
/// count, number of molecules) and one `edge` line per edge (begin and end
/// index, type), tab-separated.
fn networkCommand(cli: *Cli) !u8 {
    var params: zchem.scaffold_network.Params = .{};
    var breakers: std.ArrayList([]const u8) = .empty;
    defer breakers.deinit(cli.init.gpa);
    var brics = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--brics")) {
            brics = true;
        } else if (std.mem.eql(u8, option, "--breaker")) {
            try breakers.append(cli.init.gpa, try cli.value("a reaction SMARTS", option));
        } else if (std.mem.eql(u8, option, "--no-generic")) {
            params.include_generic_scaffolds = false;
        } else if (std.mem.eql(u8, option, "--generic-bonds")) {
            params.include_generic_bond_scaffolds = true;
        } else if (std.mem.eql(u8, option, "--no-with-attachments")) {
            params.include_scaffolds_with_attachments = false;
        } else if (std.mem.eql(u8, option, "--no-without-attachments")) {
            params.include_scaffolds_without_attachments = false;
        } else if (std.mem.eql(u8, option, "--all-fragments")) {
            params.keep_only_first_fragment = false;
        } else if (std.mem.eql(u8, option, "--no-prune")) {
            params.prune_before_fragmenting = false;
        } else if (std.mem.eql(u8, option, "--keep-isotopes")) {
            params.flatten_isotopes = false;
        } else if (std.mem.eql(u8, option, "--keep-chirality")) {
            params.flatten_chirality = false;
        } else if (std.mem.eql(u8, option, "--keep-fragments")) {
            params.flatten_keep_largest = false;
        } else if (std.mem.eql(u8, option, "--no-mol-counts")) {
            params.collect_mol_counts = false;
        } else if (std.mem.eql(u8, option, "--names")) {
            params.include_names = true;
        } else return cli.unknownOption(option);
    }
    if (brics) {
        // RDKit's BRICS parameters: the BRICS reactions, both fragments kept.
        params.bond_breakers = &zchem.scaffold_network.brics_definitions;
        params.keep_only_first_fragment = false;
    }
    if (breakers.items.len > 0) params.bond_breakers = breakers.items;

    const gpa = cli.init.gpa;
    var input: NetworkInput = .{ .gpa = gpa };
    defer input.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    const status = try cli.forEachLine(path, .{}, &input);

    var generator = zchem.scaffold_network.Generator.init(gpa, params) catch |err|
        return cli.fail("invalid bond breaker ({s})", .{@errorName(err)});
    defer generator.deinit();
    // One molecule at a time: one whose fragments cannot be sanitized (RDKit
    // throws for the whole input) is reported and left out.
    var net = zchem.scaffold_network.Network.init(gpa);
    defer net.deinit();
    var failures: usize = 0;
    for (input.mols.items, input.names.items, input.lines.items) |m, name, line| {
        const item: zchem.scaffold_network.Generator.Input = .{ .mol = m, .name = if (name.len > 0) name else null };
        generator.update(&net, &.{item}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.NothingIncluded => return cli.fail("cannot build the network ({s})", .{@errorName(err)}),
            else => {
                failures += 1;
                try cli.stderr.print("line {d}: cannot add to the network ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
            },
        };
    }
    for (net.nodes.items, 0..) |smi, i| {
        try cli.stdout.print("node\t{d}\t{s}\t{d}\t{d}\n", .{ i, smi, if (i < net.counts.items.len) net.counts.items[i] else 0, net.molCount(i) });
    }
    for (net.edges.items) |e| {
        try cli.stdout.print("edge\t{d}\t{d}\t{s}\n", .{ e.begin, e.end, e.type.name() });
    }
    return if (failures > 0) 2 else status;
}

/// Collects the molecules of the whole input.
const McsInput = struct {
    gpa: std.mem.Allocator,
    mols: std.ArrayList(*zchem.Mol) = .empty,

    fn molecule(self: *McsInput, _: std.mem.Allocator, m: *zchem.Mol, _: Line, _: *Io.Writer) !void {
        const copy = try self.gpa.create(zchem.Mol);
        errdefer self.gpa.destroy(copy);
        copy.* = try m.clone(self.gpa);
        errdefer copy.deinit();
        try self.mols.append(self.gpa, copy);
    }

    fn failed(_: *McsInput, _: Line, _: *Io.Writer) !void {}

    fn deinit(self: *McsInput) void {
        for (self.mols.items) |m| {
            m.deinit();
            self.gpa.destroy(m);
        }
        self.mols.deinit(self.gpa);
    }
};

fn mcs(cli: *Cli) !u8 {
    var options: zchem.mcs.Options = .{};
    var timing = false;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--atom-compare")) {
            const text = try cli.value("elements, any or isotopes", option);
            options.atom_compare = std.meta.stringToEnum(zchem.mcs.AtomCompare, text) orelse
                return cli.fail("unknown atom comparison '{s}' (elements, any or isotopes)", .{text});
        } else if (std.mem.eql(u8, option, "--bond-compare")) {
            const text = try cli.value("order, order-exact or any", option);
            options.bond_compare = if (std.mem.eql(u8, text, "order"))
                .order
            else if (std.mem.eql(u8, text, "order-exact"))
                .order_exact
            else if (std.mem.eql(u8, text, "any"))
                .any
            else
                return cli.fail("unknown bond comparison '{s}' (order, order-exact or any)", .{text});
        } else if (std.mem.eql(u8, option, "--ring-matches-ring-only")) {
            options.ring_matches_ring_only = true;
        } else if (std.mem.eql(u8, option, "--complete-rings-only")) {
            options.complete_rings_only = true;
        } else if (std.mem.eql(u8, option, "--maximize-atoms")) {
            options.maximize_bonds = false;
        } else if (std.mem.eql(u8, option, "--threshold")) {
            const text = try cli.value("a fraction", option);
            options.threshold = std.fmt.parseFloat(f64, text) catch return cli.fail("invalid threshold '{s}'", .{text});
            if (!(options.threshold <= 1.0)) return cli.fail("threshold must be at most 1", .{});
        } else if (std.mem.eql(u8, option, "--max-steps")) {
            options.max_steps = try cli.intValue(u64, "number of steps", option);
        } else if (std.mem.eql(u8, option, "--timing")) {
            timing = true;
        } else return cli.unknownOption(option);
    }
    const gpa = cli.init.gpa;
    var input: McsInput = .{ .gpa = gpa };
    defer input.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    const status = try cli.forEachLine(path, .{}, &input);
    if (input.mols.items.len < 2) {
        try cli.stderr.print("zchem mcs: need at least two molecules, got {d}\n", .{input.mols.items.len});
        return 1;
    }
    const io = cli.init.io;
    const start: Io.Timestamp = if (timing) .now(io, .awake) else .zero;
    var result = try zchem.mcs.findMcs(gpa, input.mols.items, options);
    defer result.deinit();
    if (timing) {
        const seconds = @as(f64, @floatFromInt(start.untilNow(io, .awake).nanoseconds)) / 1e9;
        try cli.stderr.print("searched {d} molecules in {d:.3} s\n", .{ input.mols.items.len, seconds });
    }
    try cli.stdout.print("{s}\t{d}\t{d}", .{ result.smarts, result.num_atoms, result.num_bonds });
    if (result.canceled) try cli.stdout.writeAll("\tcanceled");
    try cli.stdout.writeByte('\n');
    return status;
}

// ---------------------------------------------------------------------------

const Filter = struct {
    pub const thread_safe = true;

    catalog: *const zchem.filter_catalog.Catalog,

    fn molecule(self: *const Filter, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const found = try self.catalog.matches(allocator, m);
        for (found.items, 0..) |item, i| {
            if (i > 0) try out.writeByte('|');
            try out.writeAll(item.entry.name);
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Filter, line: Line, out: *Io.Writer) !void {
        try out.print("\t{s}", .{line.smiles});
        try line.endLine(out);
    }
};

/// Adds the sets named by one `--catalog` item; false if it names none.
fn addCatalogSets(sets: *std.ArrayList(zchem.filter_catalog.Id), gpa: std.mem.Allocator, name: []const u8) !bool {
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

fn filterCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var sets: std.ArrayList(zchem.filter_catalog.Id) = .empty;
    defer sets.deinit(gpa);
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--catalog")) {
            const text = try cli.value("a catalog name", option);
            var names = std.mem.splitScalar(u8, text, ',');
            while (names.next()) |name| {
                if (!try addCatalogSets(&sets, gpa, name)) return cli.fail("unknown catalog '{s}'", .{name});
            }
        } else return cli.unknownOption(option);
    }
    if (sets.items.len == 0) try sets.appendSlice(gpa, &zchem.filter_catalog.all);
    var catalog = try zchem.filter_catalog.Catalog.init(gpa, sets.items);
    defer catalog.deinit();
    var handler: Filter = .{ .catalog = &catalog };
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const Features = struct {
    pub const thread_safe = true;

    factory: *const zchem.features.Factory,
    family: ?[]const u8,

    fn molecule(self: *const Features, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var list = try self.factory.features(allocator, m, .{ .family = self.family });
        defer list.deinit();
        for (list.items, 0..) |f, i| {
            if (i > 0) try out.writeByte('|');
            try out.print("{s}/{s}:", .{ f.family, f.name });
            for (f.atoms, 0..) |a, k| try out.print("{s}{d}", .{ if (k > 0) "," else "", a });
            if (f.position) |p| try out.print("@{d:.4},{d:.4},{d:.4}", .{ p[0], p[1], p[2] });
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Features, line: Line, out: *Io.Writer) !void {
        try out.print("\t{s}", .{line.smiles});
        try line.endLine(out);
    }
};

fn featuresCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var fdef_path: ?[]const u8 = null;
    var family: ?[]const u8 = null;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--fdef")) {
            fdef_path = try cli.value("a file name", option);
        } else if (std.mem.eql(u8, option, "--family")) {
            family = try cli.value("a family name", option);
        } else return cli.unknownOption(option);
    }
    var factory = if (fdef_path) |fdef_file| blk: {
        const text = Io.Dir.cwd().readFileAlloc(cli.init.io, fdef_file, gpa, .unlimited) catch |err| {
            return cli.fail("cannot read '{s}': {s}", .{ fdef_file, @errorName(err) });
        };
        defer gpa.free(text);
        var diag: zchem.features.Diagnostic = .{};
        break :blk zchem.features.Factory.init(gpa, text, &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.InvalidDefinition => return cli.fail("{s}:{d}: {s}: {s}", .{ fdef_file, diag.line, diag.message, diag.text() }),
        };
    } else try zchem.features.Factory.initBase(gpa);
    defer factory.deinit();
    var handler: Features = .{ .factory = &factory, .family = family };
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const Rules = struct {
    pub const thread_safe = true;

    crippen: zchem.crippen.Model,

    const rule_names = std.enums.values(zchem.rules.Rule);

    pub fn begin(_: *const Rules, out: *Io.Writer) !void {
        try out.writeAll("smiles");
        for (rule_names) |r| try out.print("\t{s}", .{@tagName(r)});
        try out.writeAll("\tname\n");
    }

    fn molecule(self: *const Rules, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const report = try zchem.rules.check(allocator, &self.crippen, m);
        try out.writeAll(line.smiles);
        for (rule_names) |r| {
            const v = report.get(r);
            try out.writeAll(if (v.passes) "\tpass" else "\tfail");
            var first = true;
            for (std.enums.values(zchem.rules.Criterion)) |c| {
                if (!v.fails(c)) continue;
                try out.writeByte(if (first) ':' else ',');
                first = false;
                try out.writeAll(@tagName(c));
            }
        }
        try line.endRow(out);
    }

    fn failed(_: *const Rules, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        try out.splatByteAll('\t', rule_names.len);
        try line.endRow(out);
    }
};

fn rulesCommand(cli: *Cli) !u8 {
    while (try cli.nextOption(1)) |option| return cli.unknownOption(option);
    var handler: Rules = .{ .crippen = try .init(cli.init.gpa) };
    defer handler.crippen.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const SaScore = struct {
    pub const thread_safe = true;

    model: *const zchem.sascore.Model,

    pub fn begin(_: *const SaScore, out: *Io.Writer) !void {
        try out.writeAll("smiles\tsa_score\tname\n");
    }

    fn molecule(self: *const SaScore, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        try out.writeAll(line.smiles);
        if (try self.model.calc(allocator, m)) |score| {
            try out.print("\t{d:.6}", .{score});
        } else try out.writeByte('\t');
        try line.endRow(out);
    }

    fn failed(_: *const SaScore, line: Line, out: *Io.Writer) !void {
        try out.print("{s}\t", .{line.smiles});
        try line.endRow(out);
    }
};

fn sascoreCommand(cli: *Cli) !u8 {
    while (try cli.nextOption(1)) |option| return cli.unknownOption(option);
    var model = try zchem.sascore.Model.init(cli.init.gpa);
    defer model.deinit();
    var handler: SaScore = .{ .model = &model };
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

/// Morgan bit vectors of every molecule that parses, with the input lines.
const FingerprintSet = struct {
    gpa: std.mem.Allocator,
    options: FpOptions,
    words: std.ArrayList(u64) = .empty,
    line_numbers: std.ArrayList(usize) = .empty,
    texts: std.ArrayList([]const u8) = .empty,

    fn molecule(self: *FingerprintSet, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, _: *Io.Writer) !void {
        const n_words = zchem.fingerprint.wordCount(self.options.size);
        const words = try allocator.alloc(u64, n_words);
        try zchem.fingerprint.morganBits(allocator, m, self.options.morgan, self.options.size, words);
        try self.words.appendSlice(self.gpa, words);
        try self.line_numbers.append(self.gpa, line.number);
        try self.texts.append(self.gpa, try self.gpa.dupe(u8, line.text));
    }

    fn failed(_: *FingerprintSet, _: Line, _: *Io.Writer) !void {}

    fn deinit(self: *FingerprintSet) void {
        for (self.texts.items) |t| self.gpa.free(t);
        self.texts.deinit(self.gpa);
        self.line_numbers.deinit(self.gpa);
        self.words.deinit(self.gpa);
    }

    fn vectors(self: *const FingerprintSet) zchem.diversity.BitVectors {
        return .{ .n_words = zchem.fingerprint.wordCount(self.options.size), .words = self.words.items };
    }
};

fn pickCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var set: FingerprintSet = .{ .gpa = gpa, .options = .{} };
    defer set.deinit();
    var count: ?u32 = null;
    var seed: u32 = 0;
    var first_lines: std.ArrayList(usize) = .empty;
    defer first_lines.deinit(gpa);
    while (try cli.nextOption(1)) |option| {
        if (try set.options.parse(cli, option)) continue;
        if (std.mem.eql(u8, option, "--n")) {
            count = try cli.intValue(u32, "number of molecules", option);
        } else if (std.mem.eql(u8, option, "--seed")) {
            seed = try cli.intValue(u32, "seed", option);
        } else if (std.mem.eql(u8, option, "--first")) {
            const text = try cli.value("line numbers", option);
            var parts = std.mem.splitScalar(u8, text, ',');
            while (parts.next()) |part| {
                const n = std.fmt.parseInt(usize, part, 10) catch return cli.fail("invalid line number '{s}'", .{part});
                // A molecule is picked once.
                if (std.mem.indexOfScalar(usize, first_lines.items, n) != null) return cli.fail("--first: line {d} given twice", .{n});
                try first_lines.append(gpa, n);
            }
        } else return cli.unknownOption(option);
    }
    const n = count orelse return cli.fail("--n is required", .{});
    try set.options.prepare(gpa);
    defer set.options.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    const status = try cli.forEachLine(path, .{}, &set);

    const vectors = set.vectors();
    const pool: u32 = @intCast(vectors.len());
    var first: std.ArrayList(u32) = .empty;
    defer first.deinit(gpa);
    for (first_lines.items) |ln| {
        const idx = std.mem.indexOfScalar(usize, set.line_numbers.items, ln) orelse
            return cli.fail("--first: line {d} has no molecule", .{ln});
        try first.append(gpa, @intCast(idx));
    }
    const distance = zchem.diversity.Distance.tanimoto(&vectors);
    const picks = zchem.diversity.maxMinPick(gpa, distance, pool, n, .{ .first_picks = first.items, .seed = seed }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.EmptyPool => return cli.fail("no molecules to pick from", .{}),
        error.PickSizeTooLarge => return cli.fail("--n {d} is more than the {d} molecules", .{ n, pool }),
        error.FirstPickOutOfRange => unreachable,
    };
    defer gpa.free(picks);
    for (picks) |p| try cli.stdout.print("{d}\t{s}\n", .{ set.line_numbers.items[p], set.texts.items[p] });
    return status;
}

fn clusterCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var set: FingerprintSet = .{ .gpa = gpa, .options = .{} };
    defer set.deinit();
    var cutoff: ?f64 = null;
    var options: zchem.diversity.ButinaOptions = .{};
    while (try cli.nextOption(1)) |option| {
        if (try set.options.parse(cli, option)) continue;
        if (std.mem.eql(u8, option, "--cutoff")) {
            const text = try cli.value("a distance", option);
            cutoff = std.fmt.parseFloat(f64, text) catch return cli.fail("invalid cutoff '{s}'", .{text});
        } else if (std.mem.eql(u8, option, "--reordering")) {
            options.reordering = true;
        } else return cli.unknownOption(option);
    }
    const limit = cutoff orelse return cli.fail("--cutoff is required", .{});
    try set.options.prepare(gpa);
    defer set.options.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    const status = try cli.forEachLine(path, .{}, &set);

    const vectors = set.vectors();
    const distance = zchem.diversity.Distance.tanimoto(&vectors);
    var clusters = try zchem.diversity.butina(gpa, vectors.len(), distance, limit, options);
    defer clusters.deinit();
    for (0..clusters.len()) |i| {
        for (clusters.get(i), 0..) |member, k| {
            if (k > 0) try cli.stdout.writeByte(' ');
            try cli.stdout.print("{d}", .{set.line_numbers.items[member]});
        }
        try cli.stdout.writeByte('\n');
    }
    return status;
}

// Fragmentation and stereoisomers

fn writeSpaced(out: *Io.Writer, list: []const []const u8) !void {
    for (list, 0..) |text, i| {
        if (i > 0) try out.writeByte(' ');
        try out.writeAll(text);
    }
}

const Brics = struct {
    pub const thread_safe = true;

    brics: zchem.brics.Brics,
    options: zchem.brics.DecomposeOptions = .{},
    break_bonds: bool = false,

    fn molecule(self: *const Brics, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        if (self.break_bonds) {
            var broken = self.brics.breakBonds(allocator, m, null) catch |err| return self.report(err, line, out);
            try out.writeAll(try zchem.writeSmiles(allocator, &broken, .{}));
        } else {
            const frags = self.brics.decompose(allocator, m, self.options) catch |err| return self.report(err, line, out);
            try writeSpaced(out, frags);
        }
        try line.endLine(out);
    }

    fn report(_: *const Brics, err: zchem.brics.Error, line: Line, out: *Io.Writer) !void {
        if (err == error.OutOfMemory) return err;
        line.failures.* += 1;
        try line.log.print("line {d}: cannot fragment ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
        try line.endLine(out);
    }

    fn failed(_: *const Brics, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }
};

fn bricsCommand(cli: *Cli) !u8 {
    var handler: Brics = .{ .brics = undefined };
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--all-nodes")) {
            handler.options.keep_non_leaf_nodes = true;
        } else if (std.mem.eql(u8, option, "--single-pass")) {
            handler.options.single_pass = true;
        } else if (std.mem.eql(u8, option, "--min-size")) {
            handler.options.min_fragment_size = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--break")) {
            handler.break_bonds = true;
        } else return cli.unknownOption(option);
    }
    handler.brics = try .init(cli.init.gpa);
    defer handler.brics.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const Recap = struct {
    pub const thread_safe = true;

    recap: zchem.recap.Recap,
    options: zchem.recap.Options = .{},
    all: bool = false,

    fn molecule(self: *const Recap, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const tree = self.recap.decompose(allocator, m, self.options) catch |err| {
            if (err == error.OutOfMemory) return err;
            line.failures.* += 1;
            try line.log.print("line {d}: cannot fragment ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
            return line.endLine(out);
        };
        const frags = if (self.all) try tree.allChildren(allocator) else try tree.leaves(allocator);
        try writeSpaced(out, frags);
        try line.endLine(out);
    }

    fn failed(_: *const Recap, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }
};

fn recapCommand(cli: *Cli) !u8 {
    var handler: Recap = .{ .recap = undefined };
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--all")) {
            handler.all = true;
        } else if (std.mem.eql(u8, option, "--min-size")) {
            handler.options.min_fragment_size = try cli.intValue(u32, "number", option);
        } else return cli.unknownOption(option);
    }
    handler.recap = try .init(cli.init.gpa);
    defer handler.recap.deinit();
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const Stereoisomers = struct {
    pub const thread_safe = true;

    options: zchem.stereoisomers.Options = .{},

    fn molecule(self: *const Stereoisomers, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        const result = zchem.stereoisomers.enumerate(allocator, m, self.options) catch |err| {
            if (err == error.OutOfMemory) return err;
            line.failures.* += 1;
            try line.log.print("line {d}: cannot enumerate stereoisomers ({s}): {s}\n", .{ line.number, @errorName(err), line.smiles });
            return line.endLine(out);
        };
        try writeSpaced(out, result.smiles);
        try line.endLine(out);
    }

    fn failed(_: *const Stereoisomers, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }
};

fn stereoisomersCommand(cli: *Cli) !u8 {
    var handler: Stereoisomers = .{};
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--all-centres")) {
            handler.options.only_unassigned = false;
        } else if (std.mem.eql(u8, option, "--not-unique")) {
            handler.options.unique = false;
        } else if (std.mem.eql(u8, option, "--max-isomers")) {
            handler.options.max_isomers = try cli.intValue(u32, "number", option);
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------
// Core replacement and R-group decomposition

const ReplaceMode = enum { core, sidechains, delete, substructs };

const Replace = struct {
    pub const thread_safe = true;

    mode: ReplaceMode,
    query: *const zchem.Query,
    replacement: ?*const zchem.Mol = null,
    core_options: zchem.rgroup.ReplaceCoreOptions = .{},
    use_chirality: bool = false,
    only_frags: bool = false,
    replace_all: bool = false,
    connection: u32 = 0,

    fn molecule(self: *const Replace, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        switch (self.mode) {
            .core => {
                var options = self.core_options;
                options.use_chirality = self.use_chirality;
                if (try zchem.rgroup.replaceCore(allocator, m, self.query, options)) |r| {
                    var res = r;
                    try out.writeAll(try zchem.writeSmiles(allocator, &res, .{}));
                }
            },
            .sidechains => {
                if (try zchem.rgroup.replaceSidechains(allocator, m, self.query, .{ .use_chirality = self.use_chirality })) |r| {
                    var res = r;
                    try out.writeAll(try zchem.writeSmiles(allocator, &res, .{}));
                }
            },
            .delete => {
                var res = try zchem.rgroup.deleteSubstructs(allocator, m, self.query, .{
                    .only_frags = self.only_frags,
                    .use_chirality = self.use_chirality,
                });
                try out.writeAll(try zchem.writeSmiles(allocator, &res, .{}));
            },
            .substructs => {
                const products = try zchem.rgroup.replaceSubstructs(allocator, m, self.query, self.replacement.?, .{
                    .replace_all = self.replace_all,
                    .connection_point = self.connection,
                    .use_chirality = self.use_chirality,
                });
                for (products, 0..) |*p, i| {
                    if (i > 0) try out.writeByte(' ');
                    try out.writeAll(try zchem.writeSmiles(allocator, p, .{}));
                }
            },
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Replace, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }
};

/// A query given on the command line: SMARTS, or SMILES used as a molecule.
fn commandQuery(cli: *Cli, text: []const u8, as_smiles: bool) !zchem.Query {
    const gpa = cli.init.gpa;
    var diag: zchem.Diagnostic = .{};
    if (as_smiles) {
        var m = zchem.parseSmiles(gpa, text, .{ .smiles_dialect = cli.dialect, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return cli.fail("cannot parse SMILES '{s}': {s}", .{ text, diag.message }),
        };
        defer m.deinit();
        return zchem.queryFromMol(gpa, &m);
    }
    return zchem.parseSmarts(gpa, text, .{ .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return cli.fail("cannot parse SMARTS '{s}': {s}", .{ text, diag.message }),
    };
}

fn replaceCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var as_smiles = false;
    var with: ?[]const u8 = null;
    var handler: Replace = .{ .mode = .core, .query = undefined };
    while (try cli.nextOption(3)) |option| {
        if (std.mem.eql(u8, option, "--smiles")) {
            as_smiles = true;
        } else if (std.mem.eql(u8, option, "--chirality")) {
            handler.use_chirality = true;
        } else if (std.mem.eql(u8, option, "--keep-dummies")) {
            handler.core_options.replace_dummies = false;
        } else if (std.mem.eql(u8, option, "--label-by-index")) {
            handler.core_options.label_by_index = true;
        } else if (std.mem.eql(u8, option, "--require-dummy-match")) {
            handler.core_options.require_dummy_match = true;
        } else if (std.mem.eql(u8, option, "--only-frags")) {
            handler.only_frags = true;
        } else if (std.mem.eql(u8, option, "--all")) {
            handler.replace_all = true;
        } else if (std.mem.eql(u8, option, "--with")) {
            with = try cli.value("a SMILES", option);
        } else if (std.mem.eql(u8, option, "--connection")) {
            handler.connection = try cli.intValue(u32, "atom index", option);
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional < 2) return cli.fail("needs MODE (core, sidechains, delete, substructs) and QUERY", .{});
    handler.mode = std.meta.stringToEnum(ReplaceMode, cli.positional[0]) orelse
        return cli.fail("unknown mode '{s}' (core, sidechains, delete, substructs)", .{cli.positional[0]});
    var q = try commandQuery(cli, cli.positional[1], as_smiles);
    defer q.deinit();
    handler.query = &q;
    var replacement: ?zchem.Mol = null;
    defer if (replacement) |*r| r.deinit();
    if (handler.mode == .substructs) {
        const text = with orelse return cli.fail("substructs needs --with SMILES", .{});
        var diag: zchem.Diagnostic = .{};
        replacement = zchem.parseSmiles(gpa, text, .{ .smiles_dialect = cli.dialect, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return cli.fail("cannot parse SMILES '{s}': {s}", .{ text, diag.message }),
        };
        if (handler.connection >= replacement.?.numAtoms()) return cli.fail("--connection {d} is not an atom of the replacement", .{handler.connection});
        handler.replacement = &replacement.?;
    }
    const path = if (cli.n_positional > 2) cli.positional[2] else null;
    return cli.forEachLine(path, .{}, &handler);
}

const RgdInput = struct {
    gpa: std.mem.Allocator,
    mols: std.ArrayList(*zchem.Mol) = .empty,
    /// Per input line: index into `mols`, or null for a line that failed.
    lines: std.ArrayList(?usize) = .empty,
    rests: std.ArrayList([]u8) = .empty,

    fn molecule(self: *RgdInput, _: std.mem.Allocator, m: *zchem.Mol, line: Line, _: *Io.Writer) !void {
        const copy = try self.gpa.create(zchem.Mol);
        errdefer self.gpa.destroy(copy);
        copy.* = try m.clone(self.gpa);
        errdefer copy.deinit();
        try self.mols.append(self.gpa, copy);
        try self.lines.append(self.gpa, self.mols.items.len - 1);
        try self.rests.append(self.gpa, try self.gpa.dupe(u8, line.rest));
    }

    fn failed(self: *RgdInput, line: Line, _: *Io.Writer) !void {
        try self.lines.append(self.gpa, null);
        try self.rests.append(self.gpa, try self.gpa.dupe(u8, line.rest));
    }

    fn deinit(self: *RgdInput) void {
        for (self.mols.items) |m| {
            m.deinit();
            self.gpa.destroy(m);
        }
        self.mols.deinit(self.gpa);
        self.lines.deinit(self.gpa);
        for (self.rests.items) |r| self.gpa.free(r);
        self.rests.deinit(self.gpa);
    }
};

fn rgdCommand(cli: *Cli) !u8 {
    const gpa = cli.init.gpa;
    var as_smarts = false;
    var options: zchem.rgroup_decomp.Options = .{};
    while (try cli.nextOption(2)) |option| {
        if (std.mem.eql(u8, option, "--smarts")) {
            as_smarts = true;
        } else if (std.mem.eql(u8, option, "--only-match-at-rgroups")) {
            options.only_match_at_rgroups = true;
        } else if (std.mem.eql(u8, option, "--keep-hydrogen-rgroups")) {
            options.remove_all_hydrogen_rgroups = false;
        } else return cli.unknownOption(option);
    }
    if (cli.n_positional == 0) return cli.fail("missing CORE", .{});
    const text = cli.positional[0];
    var core = if (as_smarts) blk: {
        var sdiag: zchem.smarts.Diagnostic = .{};
        break :blk zchem.rgroup_decomp.Core.fromSmarts(gpa, text, &sdiag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return cli.fail("cannot parse SMARTS '{s}': {s}", .{ text, sdiag.message }),
        };
    } else blk: {
        var diag: zchem.Diagnostic = .{};
        var m = zchem.parseSmiles(gpa, text, .{ .smiles_dialect = cli.dialect, .diagnostic = &diag }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return cli.fail("cannot parse SMILES '{s}': {s}", .{ text, diag.message }),
        };
        defer m.deinit();
        break :blk try zchem.rgroup_decomp.Core.fromMol(gpa, &m);
    };
    defer core.deinit();

    var input: RgdInput = .{ .gpa = gpa };
    defer input.deinit();
    const path = if (cli.n_positional > 1) cli.positional[1] else null;
    const status = try cli.forEachLine(path, .{}, &input);
    var result = try zchem.rgroup_decomp.decompose(gpa, &core, input.mols.items, options);
    defer result.deinit();

    const row_of = try gpa.alloc(?usize, input.mols.items.len);
    defer gpa.free(row_of);
    @memset(row_of, null);
    for (result.rows, 0..) |row, k| row_of[row.index] = k;
    const out = cli.stdout;
    try out.writeAll("Core");
    for (result.labels) |l| try out.print("\tR{d}", .{l});
    try out.writeAll("\tname\n");
    for (input.lines.items, input.rests.items) |mi, rest| {
        const row: ?zchem.rgroup_decomp.Row = if (mi) |i| (if (row_of[i]) |k| result.rows[k] else null) else null;
        if (row) |r| try out.writeAll(r.core);
        for (0..result.labels.len) |c| {
            try out.writeByte('\t');
            if (row) |r| if (r.groups[c]) |g| try out.writeAll(g);
        }
        try cli_common.endRow(out, rest);
    }
    return status;
}

// ---------------------------------------------------------------------------
// Matched molecular pairs

const Mmpa = struct {
    pub const thread_safe = true;

    options: zchem.mmpa.Options,

    fn molecule(self: *const Mmpa, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var result = try zchem.mmpa.fragmentMol(allocator, m, self.options);
        defer result.deinit();
        for (result.items) |f| {
            try out.print("{s}\t{s}", .{ f.core orelse "", f.chains });
            try line.endLine(out);
        }
    }

    fn failed(_: *const Mmpa, _: Line, _: *Io.Writer) !void {}
};

fn mmpaCommand(cli: *Cli) !u8 {
    var handler: Mmpa = .{ .options = .{} };
    var pattern_text: ?[]const u8 = null;
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--min-cuts")) {
            handler.options.min_cuts = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--max-cuts")) {
            handler.options.max_cuts = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--max-cut-bonds")) {
            handler.options.max_cut_bonds = try cli.intValue(u32, "number", option);
        } else if (std.mem.eql(u8, option, "--pattern")) {
            pattern_text = try cli.value("a SMARTS", option);
        } else return cli.unknownOption(option);
    }
    if (handler.options.min_cuts == 0 or handler.options.min_cuts > handler.options.max_cuts or handler.options.max_cuts > 16) {
        return cli.fail("need 1 <= --min-cuts <= --max-cuts <= 16", .{});
    }
    var pattern: ?zchem.Query = null;
    defer if (pattern) |*p| p.deinit();
    if (pattern_text) |text| {
        pattern = try commandQuery(cli, text, false);
        if (pattern.?.numAtoms() != 2) return cli.fail("--pattern needs two atoms", .{});
        handler.options.pattern = &pattern.?;
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

// ---------------------------------------------------------------------------
// Resonance structures

const Resonance = struct {
    pub const thread_safe = true;

    options: zchem.resonance.Options,

    fn molecule(self: *const Resonance, allocator: std.mem.Allocator, m: *zchem.Mol, line: Line, out: *Io.Writer) !void {
        var result = try zchem.resonance.enumerate(allocator, m, self.options);
        defer result.deinit();
        if (result.truncated) try line.log.print("line {d}: search stopped at --max-steps, structures may be missing: {s}\n", .{ line.number, line.smiles });
        for (result.smiles, 0..) |s, i| {
            if (i > 0) try out.writeByte(' ');
            try out.writeAll(s);
        }
        try self.failed(line, out);
    }

    fn failed(_: *const Resonance, line: Line, out: *Io.Writer) !void {
        try line.endLine(out);
    }
};

fn resonanceCommand(cli: *Cli) !u8 {
    var handler: Resonance = .{ .options = .{} };
    while (try cli.nextOption(1)) |option| {
        if (std.mem.eql(u8, option, "--allow-incomplete-octets")) {
            handler.options.allow_incomplete_octets = true;
        } else if (std.mem.eql(u8, option, "--allow-charge-separation")) {
            handler.options.allow_charge_separation = true;
        } else if (std.mem.eql(u8, option, "--unconstrained-cations")) {
            handler.options.unconstrained_cations = true;
        } else if (std.mem.eql(u8, option, "--unconstrained-anions")) {
            handler.options.unconstrained_anions = true;
        } else if (std.mem.eql(u8, option, "--max-structs")) {
            handler.options.max_structs = try cli.intValue(usize, "number", option);
        } else if (std.mem.eql(u8, option, "--max-steps")) {
            handler.options.max_steps = try cli.intValue(usize, "number", option);
        } else return cli.unknownOption(option);
    }
    const path = if (cli.n_positional > 0) cli.positional[0] else null;
    return cli.forEachLine(path, .{}, &handler);
}

test "filter --catalog is case-insensitive" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Unit check of addCatalogSets for uppercase, mixed case, and oversized names.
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

    // End-to-end CLI check: `--catalog PAINS,BRENK` matches `--catalog pains,brenk`.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "in.smi",
        .data = "S=C1SC(=Cc2ccccc2)C(=O)N1c1ccccc1\trhodanine\nCC=O\tacetaldehyde\nCCO\tethanol\n",
    });
    var path_buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    var full_buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const smi_path = try std.fmt.bufPrint(&full_buf, "{s}/in.smi", .{path_buf[0..dir_len]});

    const run_filter = struct {
        fn call(catalog_arg: []const u8, input_path: []const u8) ![]u8 {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            var out: Io.Writer.Allocating = .init(std.testing.allocator);
            errdefer out.deinit();
            var err_buf: [256]u8 = undefined;
            var stderr: Io.Writer = .fixed(&err_buf);
            const args = [_][]const u8{ "--catalog", catalog_arg, input_path };
            var cli: Cli = .{
                .init = cli_common.testInit(&arena),
                .name = "filter",
                .args = &args,
                .stdout = &out.writer,
                .stderr = &stderr,
            };
            const rc = try filterCommand(&cli);
            try std.testing.expectEqual(@as(u8, 0), rc);
            try std.testing.expectEqual(@as(usize, 0), stderr.buffered().len);
            return try out.toOwnedSlice();
        }
    }.call;

    const out_upper = try run_filter("PAINS,BRENK", smi_path);
    defer gpa.free(out_upper);
    const out_lower = try run_filter("pains,brenk", smi_path);
    defer gpa.free(out_lower);
    try std.testing.expectEqualStrings(out_lower, out_upper);
    try std.testing.expect(std.mem.indexOf(u8, out_upper, "ene_rhod_A(235)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_upper, "aldehyde") != null);
}

test {
    // `zig build test` runs the tests of the command line files too.
    _ = @import("cli_batch.zig");
    _ = @import("cli_build.zig");
    _ = @import("cli_common.zig");
    _ = @import("cli_conformers.zig");
    _ = @import("cli_dataset.zig");
    _ = @import("cli_dataset_util.zig");
    _ = @import("cli_desc3d_more.zig");
    _ = @import("cli_embed.zig");
    _ = @import("cli_encodings.zig");
    _ = @import("cli_featurize.zig");
    _ = @import("cli_fp3d.zig");
    _ = @import("cli_graph.zig");
    _ = @import("cli_help.zig");
    _ = @import("cli_index.zig");
    _ = @import("cli_jazzy.zig");
    _ = @import("cli_lines.zig");
    _ = @import("cli_models.zig");
    _ = @import("cli_ms.zig");
    _ = @import("cli_pharm3d.zig");
    _ = @import("cli_query.zig");
    _ = @import("cli_rascal.zig");
    _ = @import("cli_rxn.zig");
    _ = @import("cli_scaffold_tree.zig");
    _ = @import("cli_sdf.zig");
    _ = @import("cli_split.zig");
    _ = @import("depict_cli.zig");
}
