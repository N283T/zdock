//! `zchem npscore`, `zchem esol`, `zchem complexity`, `zchem efficiency` and
//! `zchem rules --all`: the property models of `zchem.npscore`,
//! `zchem.property_models`, `zchem.bottcher` and the extended rules on the
//! command line.

const std = @import("std");
const common = @import("cli_common.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const cli_lines = @import("cli_lines.zig");

pub const usage_text =
    \\Usage:
    \\  zchem npscore [FILE]
    \\  zchem esol [--mp-column N] [FILE]
    \\  zchem complexity [FILE]
    \\  zchem efficiency --pic50-column N [--header] [FILE.tsv]
    \\  zchem rules --all [FILE]
    \\
    \\Every command reads one SMILES per line (text after it is the name;
    \\"-" is standard input), writes a header line, and then one line per
    \\input line: the SMILES, the new columns (empty for a line that cannot
    \\be read or has no value) and the name. Unreadable lines are reported
    \\on standard error; the exit status is then 2.
    \\
    \\npscore      Natural-product-likeness score (Ertl, Roggo and
    \\             Schuffenhauer 2008) and its confidence, the fraction of
    \\             the molecule's fragments the model knows. Meaningful for
    \\             organic molecules of drug-like size.
    \\esol         Aqueous solubility logS by Delaney's ESOL (2004), with
    \\             Wildman-Crippen logP. --mp-column N adds the general
    \\             solubility equation (Jain and Yalkowsky 2001) with the
    \\             melting point in degrees Celsius from the tab-separated
    \\             column N (the SMILES is column 1).
    \\complexity   Bertz CT, Boettcher complexity (empty when undefined, as
    \\             for methane or a metal), RDKit's SPS, Fsp3, the number of
    \\             aromatic rings, the aromatic atom proportion and the
    \\             number of tetrahedral stereocentres.
    \\efficiency   Ligand efficiency metrics from an activity: column N
    \\             (tab-separated, the SMILES is column 1) holds pIC50 (or
    \\             pKi, pKd). Writes heavy atoms, MW, TPSA, Crippen logP,
    \\             the activity, LE (kcal/mol per heavy atom), LLE (LipE),
    \\             BEI and SEI. --header treats the first line as column
    \\             names and extends it.
    \\rules --all  The columns of `zchem rules` followed by the Pfizer 3/75
    \\             and GSK 4/400 rules (pass or fail, and which limits fail).
    \\
    \\Option for every command: --smiles-dialect D (opensmiles or rdkit).
    \\Every command also takes --threads N: process lines on N threads (0:
    \\one per CPU; default 1); the output is the same for any N.
    \\
;

const Context = struct {
    init: std.process.Init,
    name: []const u8,
    stdout: *Io.Writer,
    stderr: *Io.Writer,

    fn usage(self: *const Context, comptime fmt: []const u8, values: anytype) !u8 {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return 1;
    }
};

fn parse(log: *Io.Writer, allocator: Allocator, number: usize, text: []const u8, dialect: zchem.smiles_parser.Dialect) !?zchem.Mol {
    var diag: zchem.Diagnostic = .{};
    return zchem.parseSmiles(allocator, text, .{ .diagnostic = &diag, .smiles_dialect = dialect }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try log.print("line {d}: {s}", .{ number, @errorName(err) });
            if (diag.pos) |pos| try log.print(" at position {d}", .{pos + 1});
            if (diag.message.len > 0) try log.print(": {s}", .{diag.message});
            try log.print(": {s}\n", .{text});
            return null;
        },
    };
}

/// Options shared by the commands: `--smiles-dialect`, one input file, and
/// the options of the command, which `next` hands back.
const Args = struct {
    ctx: *const Context,
    args: []const []const u8,
    i: usize = 0,
    path: ?[]const u8 = null,
    dialect: zchem.smiles_parser.Dialect = .opensmiles,
    /// Whether the command takes `--threads`.
    threaded: bool = false,
    threads: usize = 1,

    const Next = union(enum) { option: []const u8, done, failed: u8 };

    fn next(self: *Args) !Next {
        while (self.i < self.args.len) {
            const arg = self.args[self.i];
            self.i += 1;
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try self.ctx.stdout.writeAll(usage_text);
                return .{ .failed = 0 };
            }
            if (std.mem.eql(u8, arg, "--threads") and self.threaded) {
                const v = self.value() orelse return .{ .failed = try self.ctx.usage("--threads needs a number of threads", .{}) };
                self.threads = std.fmt.parseInt(usize, v, 10) catch
                    return .{ .failed = try self.ctx.usage("invalid number of threads '{s}'", .{v}) };
                continue;
            }
            if (std.mem.eql(u8, arg, "--smiles-dialect")) {
                const v = self.value() orelse return .{ .failed = try self.ctx.usage("--smiles-dialect needs opensmiles or rdkit", .{}) };
                self.dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, v) orelse
                    return .{ .failed = try self.ctx.usage("unknown SMILES dialect '{s}'", .{v}) };
                continue;
            }
            if (arg.len > 1 and arg[0] == '-') return .{ .option = arg };
            if (self.path != null) return .{ .failed = try self.ctx.usage("more than one input file", .{}) };
            self.path = arg;
        }
        return .done;
    }

    fn value(self: *Args) ?[]const u8 {
        if (self.i >= self.args.len) return null;
        defer self.i += 1;
        return self.args[self.i];
    }

    fn column(self: *Args, option: []const u8) !union(enum) { ok: usize, failed: u8 } {
        const text = self.value() orelse return .{ .failed = try self.ctx.usage("{s} needs a column number", .{option}) };
        const v = std.fmt.parseInt(usize, text, 10) catch
            return .{ .failed = try self.ctx.usage("invalid column '{s}' for {s}", .{ text, option }) };
        if (v < 2) return .{ .failed = try self.ctx.usage("{s}: column 1 is the SMILES, use 2 or more", .{option}) };
        return .{ .ok = v };
    }
};

/// The tab-separated field `column` (1-based, the SMILES is 1) of a line
/// whose text after the SMILES is `rest`; null when absent or blank.
fn field(rest: []const u8, column: usize) ?[]const u8 {
    if (rest.len == 0 or rest[0] != '\t') return null;
    var it = std.mem.splitScalar(u8, rest[1..], '\t');
    var k: usize = 2;
    while (it.next()) |f| : (k += 1) {
        if (k == column) {
            const t = std.mem.trim(u8, f, " \r");
            return if (t.len == 0) null else t;
        }
    }
    return null;
}

fn printOrBlank(out: *Io.Writer, value: ?f64) !void {
    try out.writeByte('\t');
    if (value) |v| {
        if (std.math.isFinite(v)) try out.print("{d:.6}", .{v});
    }
}

// ---------------------------------------------------------------------------

const NpScore = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    model: *const zchem.npscore.Model,
    dialect: zchem.smiles_parser.Dialect,

    pub fn line(self: *const NpScore, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.print("{s}\t\t", .{text});
            try common.endRow(out, rest);
            return false;
        };
        const r = try self.model.scoreMolWithConfidence(allocator, &m);
        try out.writeAll(text);
        try printOrBlank(out, if (r) |v| v.score else null);
        try printOrBlank(out, if (r) |v| v.confidence else null);
        try common.endRow(out, rest);
        return true;
    }
};

pub fn npscore(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "npscore", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name }),
        }
    }
    var model = try zchem.npscore.Model.init(init.gpa);
    defer model.deinit();
    var handler: NpScore = .{ .ctx = &ctx, .model = &model, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads, .header = "smiles\tnp_score\tnp_confidence\tname\n" }, &handler);
}

// ---------------------------------------------------------------------------

const Esol = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    crippen: *const zchem.crippen.Model,
    mp_column: ?usize,
    dialect: zchem.smiles_parser.Dialect,

    pub fn line(self: *const Esol, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.writeAll(text);
            try out.writeAll(if (self.mp_column != null) "\t\t" else "\t");
            try common.endRow(out, rest);
            return false;
        };
        const inputs = try zchem.property_models.esolInputs(allocator, self.crippen, &m);
        try out.writeAll(text);
        try printOrBlank(out, zchem.property_models.esol(inputs));
        var ok = true;
        if (self.mp_column) |col| {
            var gse: ?f64 = null;
            if (field(rest, col)) |f| {
                if (std.fmt.parseFloat(f64, f)) |mp| {
                    gse = zchem.property_models.generalSolubility(inputs.logp, mp);
                } else |_| {
                    try log.print("line {d}: invalid melting point '{s}'\n", .{ number, f });
                    ok = false;
                }
            }
            try printOrBlank(out, gse);
        }
        try common.endRow(out, rest);
        return ok;
    }
};

pub fn esol(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "esol", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    var mp_column: ?usize = null;
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (std.mem.eql(u8, o, "--mp-column")) {
                    mp_column = switch (try a.column(o)) {
                        .ok => |v| v,
                        .failed => |code| return code,
                    };
                } else return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    var model = try zchem.crippen.Model.init(init.gpa);
    defer model.deinit();
    const header = if (mp_column != null) "smiles\tesol_logs\tgse_logs\tname\n" else "smiles\tesol_logs\tname\n";
    var handler: Esol = .{ .ctx = &ctx, .crippen = &model, .mp_column = mp_column, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads, .header = header }, &handler);
}

// ---------------------------------------------------------------------------

const Complexity = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    dialect: zchem.smiles_parser.Dialect,

    const n_columns = 7;

    pub fn line(self: *const Complexity, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.writeAll(text);
            try out.splatByteAll('\t', n_columns);
            try common.endRow(out, rest);
            return false;
        };
        const flat = try zchem.property_models.flatness(allocator, &m);
        try out.writeAll(text);
        try printOrBlank(out, try zchem.topological.bertzCT(allocator, &m));
        try printOrBlank(out, try zchem.bottcher.complexity(allocator, &m));
        try printOrBlank(out, try zchem.spacial_score.spacialScore(allocator, &m, true));
        try printOrBlank(out, flat.fsp3);
        try out.print("\t{d}", .{flat.aromatic_rings});
        try printOrBlank(out, flat.aromatic_proportion);
        try out.print("\t{d}", .{flat.stereocenters});
        try common.endRow(out, rest);
        return true;
    }
};

pub fn complexity(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "complexity", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name }),
        }
    }
    var handler: Complexity = .{ .ctx = &ctx, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads, .header = "smiles\tbertz_ct\tbottcher\tsps\tfsp3\taromatic_rings\taromatic_proportion\tstereocenters\tname\n" }, &handler);
}

// ---------------------------------------------------------------------------

const Efficiency = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    crippen: *const zchem.crippen.Model,
    column: usize,
    header: bool,
    dialect: zchem.smiles_parser.Dialect,

    const n_columns = 9;
    const names = "heavy_atoms\tmol_weight\ttpsa\tlogp\tp_activity\tle\tlle\tbei\tsei";

    pub fn line(self: *const Efficiency, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        // The header goes with line 1 (the input's header line with
        // --header), so an empty input writes nothing; the line number,
        // unlike a flag, is the same on every thread.
        if (number == 1) {
            if (self.header) {
                try out.print("{s}\t{s}", .{ text, names });
                try common.endRow(out, rest);
                return true;
            }
            try out.print("smiles\t{s}\tname\n", .{names});
        }
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.writeAll(text);
            try out.splatByteAll('\t', n_columns);
            try common.endRow(out, rest);
            return false;
        };
        const heavy = zchem.descriptors.heavyAtomCount(&m);
        const mw = zchem.descriptors.molWeight(&m);
        const tpsa = try zchem.descriptors.tpsa(&m, .{});
        const logp = (try self.crippen.calc(allocator, &m)).logp;
        try out.writeAll(text);
        try out.print("\t{d}", .{heavy});
        try printOrBlank(out, mw);
        try printOrBlank(out, tpsa);
        try printOrBlank(out, logp);
        var ok = true;
        var p: ?f64 = null;
        if (field(rest, self.column)) |f| {
            if (std.fmt.parseFloat(f64, f)) |v| {
                p = v;
            } else |_| {
                try log.print("line {d}: invalid activity '{s}'\n", .{ number, f });
                ok = false;
            }
        }
        const pm = zchem.property_models;
        try printOrBlank(out, p);
        try printOrBlank(out, if (p != null and heavy > 0) pm.ligandEfficiency(p.?, heavy) else null);
        try printOrBlank(out, if (p) |v| pm.lipophilicEfficiency(v, logp) else null);
        try printOrBlank(out, if (p != null and mw > 0) pm.bindingEfficiencyIndex(p.?, mw) else null);
        try printOrBlank(out, if (p != null and tpsa > 0) pm.surfaceEfficiencyIndex(p.?, tpsa) else null);
        try common.endRow(out, rest);
        return ok;
    }
};

pub fn efficiency(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "efficiency", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    var column: ?usize = null;
    var header = false;
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (std.mem.eql(u8, o, "--pic50-column")) {
                    column = switch (try a.column(o)) {
                        .ok => |v| v,
                        .failed => |code| return code,
                    };
                } else if (std.mem.eql(u8, o, "--header")) {
                    header = true;
                } else return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    const col = column orelse return ctx.usage("--pic50-column is required", .{});
    var model = try zchem.crippen.Model.init(init.gpa);
    defer model.deinit();
    var handler: Efficiency = .{ .ctx = &ctx, .crippen = &model, .column = col, .header = header, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads }, &handler);
}

// ---------------------------------------------------------------------------

const RulesAll = struct {
    pub const thread_safe = true;

    ctx: *const Context,
    crippen: *const zchem.crippen.Model,
    dialect: zchem.smiles_parser.Dialect,

    const rule_names = std.enums.values(zchem.rules.Rule);
    const extended_names = std.enums.values(zchem.rules.ExtendedRule);

    fn writeVerdict(out: *Io.Writer, v: zchem.rules.Verdict) !void {
        try out.writeAll(if (v.passes) "\tpass" else "\tfail");
        var first = true;
        for (std.enums.values(zchem.rules.Criterion)) |c| {
            if (!v.fails(c)) continue;
            try out.writeByte(if (first) ':' else ',');
            first = false;
            try out.writeAll(@tagName(c));
        }
    }

    pub fn line(self: *const RulesAll, allocator: Allocator, number: usize, text: []const u8, rest: []const u8, out: *Io.Writer, log: *Io.Writer) !bool {
        var m = (try parse(log, allocator, number, text, self.dialect)) orelse {
            try out.writeAll(text);
            try out.splatByteAll('\t', rule_names.len + extended_names.len);
            try common.endRow(out, rest);
            return false;
        };
        const report = try zchem.rules.check(allocator, self.crippen, &m);
        try out.writeAll(text);
        for (rule_names) |r| try writeVerdict(out, report.get(r));
        for (extended_names) |r| try writeVerdict(out, zchem.rules.evaluateExtended(r, report.properties));
        try common.endRow(out, rest);
        return true;
    }
};

/// `zchem rules --all`; `args` are the arguments after `rules`.
pub fn rulesAll(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    const ctx: Context = .{ .init = init, .name = "rules", .stdout = stdout, .stderr = stderr };
    var a: Args = .{ .ctx = &ctx, .args = args, .threaded = true };
    while (true) {
        switch (try a.next()) {
            .done => break,
            .failed => |code| return code,
            .option => |o| {
                if (!std.mem.eql(u8, o, "--all")) return ctx.usage("unknown option '{s}' (see zchem {s} --help)", .{ o, ctx.name });
            },
        }
    }
    var model = try zchem.crippen.Model.init(init.gpa);
    defer model.deinit();
    const header = comptime blk: {
        var text: []const u8 = "smiles";
        for (RulesAll.rule_names) |r| text = text ++ "\t" ++ @tagName(r);
        for (RulesAll.extended_names) |r| text = text ++ "\t" ++ @tagName(r);
        break :blk text ++ "\tname\n";
    };
    var handler: RulesAll = .{ .ctx = &ctx, .crippen = &model, .dialect = a.dialect };
    return cli_lines.forEachLine(init, stdout, stderr, .{ .name = ctx.name, .path = a.path, .threads = a.threads, .header = header }, &handler);
}
