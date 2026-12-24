//! `zchem formula`, `isotopes`, `adducts` and `formula-search`: molecular
//! formulas and mass spectrometry on the command line (see
//! `docs/mass-spec.md`).

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const Runner = @import("cli_batch.zig").Runner;
const Formula = zchem.formula.Formula;
const Adduct = zchem.adduct.Adduct;

pub const usage_text =
    \\Usage:
    \\  zchem formula [--smiles | --formula] [--composition] [--threads N]
    \\                 [INPUT...]
    \\  zchem isotopes [--smiles | --formula] [--adduct A] [--resolution R]
    \\                 [--bin-width W] [--charge Z] [--min-abundance X]
    \\                 [--min-probability P] [--max-peaks N]
    \\                 [--normalize max|sum|probability] INPUT
    \\  zchem adducts [--smiles | --formula] [--mode pos|neg] [--threads N]
    \\                 [INPUT...]
    \\  zchem formula-search --mass M [--ppm P] [--adduct A]
    \\                 [--elements "C0-50H0-100N0-10O0-20"] [--halogens]
    \\                 [--rules] [--rdbe-min X] [--rdbe-max Y] [--lewis]
    \\                 [--senior] [--ratios common|extended] [--multiple-counts]
    \\                 [--limit N] [--pattern "MZ:INT,MZ:INT,..."]
    \\                 [--pattern-tolerance T] [--sort ppm|score]
    \\
    \\An INPUT is a molecular formula (C6H12O6, Ca(OH)2, CuSO4.5H2O,
    \\[13C]6H12O6, D2O, C2H3O2-, [Fe(CN)6]3-) or a SMILES string. Without
    \\--smiles or --formula the text is read as SMILES when it holds any of
    \\= # @ / \ % :, and otherwise as a formula, falling back to SMILES when
    \\that fails; an ambiguous string such as CCO is a formula (use --smiles).
    \\Brackets nest at most 256 deep.
    \\Without INPUT, lines are read from standard input (a SMILES line ends
    \\at the first blank). formula and adducts take --threads N: the inputs
    \\are processed on N threads (0: one per CPU; default 1), with the same
    \\output for any N.
    \\
    \\formula      One line per input: the Hill formula, monoisotopic mass,
    \\             average mass (standard atomic weights), nominal mass, mass
    \\             defect, RDBE and charge, tab-separated, after a header
    \\             line. --composition adds the mass percent of each element.
    \\isotopes     The isotope pattern of the (ion) formula as m/z and
    \\             intensity lines. Without --resolution or --bin-width the
    \\             exact fine structure; with --resolution R peaks closer than
    \\             half the FWHM (m/z over R) merge; --bin-width W merges
    \\             within W. --adduct A shows the pattern of that ion of the
    \\             molecule; --charge overrides the charge. Intensities are
    \\             relative to the base peak (--normalize sum: sum 1,
    \\             probability: as computed). --min-probability prunes the
    \\             fine structure (default 1e-12; above 0, at most 1),
    \\             --min-abundance drops peaks below that fraction of the
    \\             base peak. At most 1,000,000 atoms of an element with
    \\             several isotopes; --charge from -1000 to 1000.
    \\adducts      The common electrospray adducts of the molecule (--mode
    \\             pos, the default, or neg) as adduct, ion formula, charge
    \\             and m/z.
    \\formula-search  Formulas within P ppm (default 5) of the monoisotopic
    \\             mass M, over the element ranges (default CHNOPS; --halogens
    \\             adds F, Cl, Br and I), best first: formula, mass, error in
    \\             ppm and RDBE. With --adduct M is an observed m/z of that
    \\             ion. The filters of Kind and Fiehn's seven golden rules:
    \\             --rules sets them all, or choose among --rdbe-min,
    \\             --rdbe-max, --lewis, --senior, --ratios and
    \\             --multiple-counts. --pattern gives an observed isotope
    \\             pattern to score each formula against (cosine similarity).
    \\
;

const InputMode = enum { auto, smiles, formula };

const Ctx = struct {
    init: std.process.Init,
    name: []const u8,
    args: []const []const u8,
    i: usize = 0,
    stdout: *Io.Writer,
    stderr: *Io.Writer,

    fn fail(self: *const Ctx, comptime fmt: []const u8, values: anytype) !u8 {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return 1;
    }

    fn value(self: *Ctx) ?[]const u8 {
        if (self.i >= self.args.len) return null;
        defer self.i += 1;
        return self.args[self.i];
    }
};

const Failure = error{Usage};

fn needValue(ctx: *Ctx, option: []const u8) Failure![]const u8 {
    return ctx.value() orelse {
        ctx.stderr.print("zchem {s}: {s} needs a value\n", .{ ctx.name, option }) catch {};
        return error.Usage;
    };
}

fn numberValue(ctx: *Ctx, comptime T: type, option: []const u8) Failure!T {
    const text = try needValue(ctx, option);
    const parsed = if (@typeInfo(T) == .float) std.fmt.parseFloat(T, text) else std.fmt.parseInt(T, text, 10);
    return parsed catch {
        ctx.stderr.print("zchem {s}: invalid value '{s}' for {s}\n", .{ ctx.name, text, option }) catch {};
        return error.Usage;
    };
}

/// A finite number of `option` (not NaN or infinite) for which `ok` holds;
/// `what` says which numbers are accepted.
fn floatValue(ctx: *Ctx, option: []const u8, comptime what: []const u8, comptime ok: fn (f64) bool) Failure!f64 {
    const v = try numberValue(ctx, f64, option);
    if (!std.math.isFinite(v) or !ok(v)) {
        ctx.stderr.print("zchem {s}: {s} must be " ++ what ++ "\n", .{ ctx.name, option }) catch {};
        return error.Usage;
    }
    return v;
}

fn isPositive(v: f64) bool {
    return v > 0;
}

fn isNonNegative(v: f64) bool {
    return v >= 0;
}

fn isAny(_: f64) bool {
    return true;
}

fn isProbability(v: f64) bool {
    return v > 0 and v <= 1;
}

fn isFraction(v: f64) bool {
    return v >= 0 and v <= 1;
}

/// The largest charge `isotopes --charge` takes: removing more electrons
/// than that could leave a negative mass.
const max_charge = 1000;

fn unknownOption(ctx: *Ctx, arg: []const u8) Failure {
    ctx.stderr.print("zchem {s}: unknown option '{s}'\n", .{ ctx.name, arg }) catch {};
    return error.Usage;
}

/// Reads standard input into trimmed lines owned by `arena`.
fn stdinLines(ctx: *const Ctx, arena: Allocator, list: *std.ArrayList([]const u8)) !void {
    const io = ctx.init.io;
    const buffer = try arena.alloc(u8, 1 << 20);
    var reader = Io.File.stdin().readerStreaming(io, buffer);
    while (true) {
        const raw = reader.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => return error.StreamTooLong,
            else => return err,
        } orelse break;
        const t = std.mem.trim(u8, raw, " \t\r");
        if (t.len == 0) continue;
        try list.append(arena, try arena.dupe(u8, t));
    }
}

fn looksLikeSmiles(text: []const u8) bool {
    return std.mem.indexOfAny(u8, text, "=#@/\\%:") != null;
}

/// The formula of an input text, or null after reporting why not.
fn resolve(ctx: *const Ctx, log: *Io.Writer, allocator: Allocator, text: []const u8, mode: InputMode) !?Formula {
    var smiles_text = text;
    if (mode != .formula) {
        const end = std.mem.indexOfAny(u8, text, " \t") orelse text.len;
        smiles_text = text[0..end];
    }
    const try_smiles_first = mode == .smiles or (mode == .auto and looksLikeSmiles(text));
    if (!try_smiles_first) {
        if (Formula.parse(allocator, text)) |f| {
            return f;
        } else |err| switch (err) {
            error.OutOfMemory => return err,
            else => if (mode == .formula) {
                try log.print("zchem {s}: '{s}' is not a formula ({s})\n", .{ ctx.name, text, @errorName(err) });
                return null;
            },
        }
    }
    var diag: zchem.Diagnostic = .{};
    var mol = zchem.parseSmiles(allocator, smiles_text, .{ .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try log.print("zchem {s}: cannot read '{s}' as a formula or SMILES ({s})\n", .{ ctx.name, text, @errorName(err) });
            return null;
        },
    };
    defer mol.deinit();
    return Formula.fromMol(allocator, &mol) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try log.print("zchem {s}: '{s}': {s}\n", .{ ctx.name, text, @errorName(err) });
            return null;
        },
    };
}

fn parseAdduct(ctx: *const Ctx, allocator: Allocator, text: []const u8) !?Adduct {
    return Adduct.parse(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            try ctx.stderr.print("zchem {s}: invalid adduct '{s}' ({s})\n", .{ ctx.name, text, @errorName(err) });
            return null;
        },
    };
}

/// Entry for `zchem formula|isotopes|adducts|formula-search`.
pub fn run(init: std.process.Init, name: []const u8, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    var ctx: Ctx = .{ .init = init, .name = name, .args = args, .stdout = stdout, .stderr = stderr };
    const result = if (std.mem.eql(u8, name, "formula"))
        formulaCommand(&ctx)
    else if (std.mem.eql(u8, name, "isotopes"))
        isotopesCommand(&ctx)
    else if (std.mem.eql(u8, name, "adducts"))
        adductsCommand(&ctx)
    else
        searchCommand(&ctx);
    return result catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn symbolText(z: u8, isotope: u16, buf: []u8) []const u8 {
    if (isotope == 0) return zchem.element.symbol(z);
    return std.fmt.bufPrint(buf, "{d}{s}", .{ isotope, zchem.element.symbol(z) }) catch "?";
}

// ---------------------------------------------------------------------------

fn formulaCommand(ctx: *Ctx) !u8 {
    var mode: InputMode = .auto;
    var composition = false;
    var threads: usize = 1;
    var arena_state = std.heap.ArenaAllocator.init(ctx.init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var inputs: std.ArrayList([]const u8) = .empty;
    while (ctx.value()) |arg| {
        if (std.mem.eql(u8, arg, "--smiles")) {
            mode = .smiles;
        } else if (std.mem.eql(u8, arg, "--formula")) {
            mode = .formula;
        } else if (std.mem.eql(u8, arg, "--composition")) {
            composition = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try numberValue(ctx, usize, arg);
        } else if (std.mem.startsWith(u8, arg, "--")) {
            return unknownOption(ctx, arg);
        } else try inputs.append(arena, arg);
    }
    if (inputs.items.len == 0 or (inputs.items.len == 1 and std.mem.eql(u8, inputs.items[0], "-"))) {
        inputs.clearRetainingCapacity();
        try stdinLines(ctx, arena, &inputs);
    }

    const w = ctx.stdout;
    try w.writeAll("input\tformula\tmonoisotopic_mass\taverage_mass\tnominal_mass\tmass_defect\trdbe\tcharge");
    try w.writeAll(if (composition) "\tcomposition\n" else "\n");
    var runner = try Runner.init(ctx.init.gpa, ctx.init.io, threads);
    defer runner.deinit();
    const job: FormulaJob = .{ .ctx = ctx, .inputs = inputs.items, .mode = mode, .composition = composition };
    const failed = try runner.run(inputs.items.len, w, ctx.stderr, &job, FormulaJob.body);
    return if (failed > 0) 2 else 0;
}

const FormulaJob = struct {
    ctx: *const Ctx,
    inputs: []const []const u8,
    mode: InputMode,
    composition: bool,

    fn body(job: *const FormulaJob, worker: *zchem.parallel.Worker, i: usize, w: *Io.Writer, log: *Io.Writer) !bool {
        const text = job.inputs[i];
        const a = worker.scratch();
        var f = (try resolve(job.ctx, log, a, text, job.mode)) orelse return false;
        try w.print("{s}\t", .{text});
        try f.write(w);
        try w.print("\t{d:.8}\t{d:.8}\t{d}\t{d:.8}\t", .{ f.monoisotopicMass(), f.averageMass(), f.nominalMass(), f.massDefect() });
        if (f.rdbe()) |r| try w.print("{d:.1}", .{r}) else try w.writeAll("-");
        try w.print("\t{d}", .{f.charge});
        if (job.composition) {
            try w.writeByte('\t');
            const c = try f.composition(a);
            var buf: [8]u8 = undefined;
            for (c, 0..) |item, k| {
                if (k > 0) try w.writeByte(';');
                try w.print("{s}={d:.4}", .{ symbolText(item.atomic_num, item.isotope, &buf), item.percent });
            }
        }
        try w.writeByte('\n');
        return true;
    }
};

// ---------------------------------------------------------------------------

fn isotopesCommand(ctx: *Ctx) !u8 {
    var mode: InputMode = .auto;
    var options: zchem.isotope_pattern.Options = .{};
    var adduct_text: ?[]const u8 = null;
    var input: ?[]const u8 = null;
    while (ctx.value()) |arg| {
        if (std.mem.eql(u8, arg, "--smiles")) {
            mode = .smiles;
        } else if (std.mem.eql(u8, arg, "--formula")) {
            mode = .formula;
        } else if (std.mem.eql(u8, arg, "--adduct")) {
            adduct_text = try needValue(ctx, arg);
        } else if (std.mem.eql(u8, arg, "--resolution")) {
            options.resolution = try floatValue(ctx, arg, "a positive number", isPositive);
        } else if (std.mem.eql(u8, arg, "--bin-width")) {
            options.bin_width = try floatValue(ctx, arg, "a positive number", isPositive);
        } else if (std.mem.eql(u8, arg, "--charge")) {
            const z = try numberValue(ctx, i32, arg);
            if (@abs(z) > max_charge) {
                _ = try ctx.fail("--charge must be between -{d} and {d}", .{ max_charge, max_charge });
                return error.Usage;
            }
            options.charge = z;
        } else if (std.mem.eql(u8, arg, "--min-abundance")) {
            options.min_abundance = try floatValue(ctx, arg, "between 0 and 1", isFraction);
        } else if (std.mem.eql(u8, arg, "--min-probability")) {
            options.min_probability = try floatValue(ctx, arg, "above 0 and at most 1", isProbability);
        } else if (std.mem.eql(u8, arg, "--max-peaks")) {
            options.max_peaks = try numberValue(ctx, usize, arg);
        } else if (std.mem.eql(u8, arg, "--normalize")) {
            const v = try needValue(ctx, arg);
            options.normalize = if (std.mem.eql(u8, v, "max") or std.mem.eql(u8, v, "base"))
                .base_peak
            else if (std.mem.eql(u8, v, "sum"))
                .sum
            else if (std.mem.eql(u8, v, "probability"))
                .probability
            else {
                _ = try ctx.fail("--normalize takes max, sum or probability", .{});
                return error.Usage;
            };
        } else if (std.mem.startsWith(u8, arg, "--")) {
            return unknownOption(ctx, arg);
        } else if (input == null) {
            input = arg;
        } else {
            _ = try ctx.fail("one input only", .{});
            return error.Usage;
        }
    }
    const text = input orelse {
        _ = try ctx.fail("an input is needed", .{});
        return error.Usage;
    };
    var arena_state = std.heap.ArenaAllocator.init(ctx.init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var f = (try resolve(ctx, ctx.stderr, a, text, mode)) orelse return 2;
    if (adduct_text) |at| {
        var ad = (try parseAdduct(ctx, a, at)) orelse return 1;
        f = ad.ionFormula(&f) catch |err| {
            return ctx.fail("adduct {s} does not apply to {s} ({s})", .{ at, text, @errorName(err) });
        };
    }
    const pattern = zchem.isotope_pattern.calculate(a, &f, options) catch |err| {
        return ctx.fail("{s}", .{@errorName(err)});
    };
    try ctx.stdout.writeAll("mz\tintensity\n");
    for (pattern.peaks) |p| try ctx.stdout.print("{d:.8}\t{d:.8}\n", .{ p.mz, p.intensity });
    return 0;
}

// ---------------------------------------------------------------------------

fn adductsCommand(ctx: *Ctx) !u8 {
    var mode: InputMode = .auto;
    var polarity: zchem.adduct.Mode = .positive;
    var threads: usize = 1;
    var arena_state = std.heap.ArenaAllocator.init(ctx.init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var inputs: std.ArrayList([]const u8) = .empty;
    while (ctx.value()) |arg| {
        if (std.mem.eql(u8, arg, "--smiles")) {
            mode = .smiles;
        } else if (std.mem.eql(u8, arg, "--formula")) {
            mode = .formula;
        } else if (std.mem.eql(u8, arg, "--mode")) {
            const v = try needValue(ctx, arg);
            if (std.mem.eql(u8, v, "pos") or std.mem.eql(u8, v, "positive")) {
                polarity = .positive;
            } else if (std.mem.eql(u8, v, "neg") or std.mem.eql(u8, v, "negative")) {
                polarity = .negative;
            } else {
                _ = try ctx.fail("--mode takes pos or neg", .{});
                return error.Usage;
            }
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try numberValue(ctx, usize, arg);
        } else if (std.mem.startsWith(u8, arg, "--")) {
            return unknownOption(ctx, arg);
        } else try inputs.append(arena, arg);
    }
    if (inputs.items.len == 0 or (inputs.items.len == 1 and std.mem.eql(u8, inputs.items[0], "-"))) {
        inputs.clearRetainingCapacity();
        try stdinLines(ctx, arena, &inputs);
    }
    const w = ctx.stdout;
    try w.writeAll("input\tadduct\tion_formula\tcharge\tmz\n");
    var runner = try Runner.init(ctx.init.gpa, ctx.init.io, threads);
    defer runner.deinit();
    const job: AdductsJob = .{ .ctx = ctx, .inputs = inputs.items, .mode = mode, .polarity = polarity };
    const failed = try runner.run(inputs.items.len, w, ctx.stderr, &job, AdductsJob.body);
    return if (failed > 0) 2 else 0;
}

const AdductsJob = struct {
    ctx: *const Ctx,
    inputs: []const []const u8,
    mode: InputMode,
    polarity: zchem.adduct.Mode,

    fn body(job: *const AdductsJob, worker: *zchem.parallel.Worker, i: usize, w: *Io.Writer, log: *Io.Writer) !bool {
        const text = job.inputs[i];
        const a = worker.scratch();
        var f = (try resolve(job.ctx, log, a, text, job.mode)) orelse return false;
        for (zchem.adduct.defaultAdducts(job.polarity)) |notation| {
            var ad = try Adduct.parse(a, notation);
            var ion = ad.ionFormula(&f) catch continue; // a loss the molecule cannot afford
            const mz = try ad.mz(&f);
            try w.print("{s}\t{s}\t", .{ text, notation });
            try ion.write(w);
            try w.print("\t{d}\t{d:.8}\n", .{ ion.charge, mz });
        }
        return true;
    }
};

// ---------------------------------------------------------------------------

fn parsePattern(arena: Allocator, text: []const u8) ![]zchem.isotope_pattern.Peak {
    var out: std.ArrayList(zchem.isotope_pattern.Peak) = .empty;
    var it = std.mem.tokenizeAny(u8, text, ", ;");
    while (it.next()) |tok| {
        const colon = std.mem.indexOfScalar(u8, tok, ':') orelse return error.InvalidPattern;
        const mz = std.fmt.parseFloat(f64, tok[0..colon]) catch return error.InvalidPattern;
        const intensity = std.fmt.parseFloat(f64, tok[colon + 1 ..]) catch return error.InvalidPattern;
        if (!std.math.isFinite(mz) or !std.math.isFinite(intensity) or mz <= 0 or intensity < 0) return error.InvalidPattern;
        try out.append(arena, .{ .mz = mz, .intensity = intensity });
    }
    if (out.items.len == 0) return error.InvalidPattern;
    return out.items;
}

fn searchCommand(ctx: *Ctx) !u8 {
    const search = zchem.formula_search;
    var mass: ?f64 = null;
    var ppm: f64 = 5;
    var elements_text: ?[]const u8 = null;
    var halogens = false;
    var rules: search.Rules = .{};
    var all_rules = false;
    var limit: usize = 1000;
    var adduct_text: ?[]const u8 = null;
    var pattern_text: ?[]const u8 = null;
    var tolerance: f64 = 0.01;
    var sort: search.Sort = .ppm;
    while (ctx.value()) |arg| {
        if (std.mem.eql(u8, arg, "--mass")) {
            mass = try floatValue(ctx, arg, "a positive number", isPositive);
        } else if (std.mem.eql(u8, arg, "--ppm")) {
            ppm = try floatValue(ctx, arg, "a number of at least 0", isNonNegative);
        } else if (std.mem.eql(u8, arg, "--elements")) {
            elements_text = try needValue(ctx, arg);
        } else if (std.mem.eql(u8, arg, "--halogens")) {
            halogens = true;
        } else if (std.mem.eql(u8, arg, "--rules")) {
            all_rules = true;
        } else if (std.mem.eql(u8, arg, "--rdbe-min")) {
            rules.rdbe_min = try floatValue(ctx, arg, "a number", isAny);
        } else if (std.mem.eql(u8, arg, "--rdbe-max")) {
            rules.rdbe_max = try floatValue(ctx, arg, "a number", isAny);
        } else if (std.mem.eql(u8, arg, "--lewis")) {
            rules.lewis = true;
        } else if (std.mem.eql(u8, arg, "--senior")) {
            rules.senior = true;
        } else if (std.mem.eql(u8, arg, "--multiple-counts")) {
            rules.multiple_counts = true;
        } else if (std.mem.eql(u8, arg, "--ratios")) {
            const v = try needValue(ctx, arg);
            rules.ratios = std.meta.stringToEnum(search.RatioRange, v) orelse {
                _ = try ctx.fail("--ratios takes common or extended", .{});
                return error.Usage;
            };
        } else if (std.mem.eql(u8, arg, "--limit")) {
            limit = try numberValue(ctx, usize, arg);
        } else if (std.mem.eql(u8, arg, "--adduct")) {
            adduct_text = try needValue(ctx, arg);
        } else if (std.mem.eql(u8, arg, "--pattern")) {
            pattern_text = try needValue(ctx, arg);
        } else if (std.mem.eql(u8, arg, "--pattern-tolerance")) {
            tolerance = try floatValue(ctx, arg, "a positive number", isPositive);
        } else if (std.mem.eql(u8, arg, "--sort")) {
            const v = try needValue(ctx, arg);
            sort = std.meta.stringToEnum(search.Sort, v) orelse {
                _ = try ctx.fail("--sort takes ppm or score", .{});
                return error.Usage;
            };
        } else return unknownOption(ctx, arg);
    }
    const observed_mass = mass orelse {
        _ = try ctx.fail("--mass is required", .{});
        return error.Usage;
    };
    if (all_rules) {
        const keep = rules;
        rules = search.Rules.all;
        if (keep.rdbe_min) |v| rules.rdbe_min = v;
        if (keep.rdbe_max) |v| rules.rdbe_max = v;
        if (keep.ratios) |v| rules.ratios = v;
    }
    var arena_state = std.heap.ArenaAllocator.init(ctx.init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var adduct: ?Adduct = null;
    var target = observed_mass;
    if (adduct_text) |at| {
        adduct = (try parseAdduct(ctx, a, at)) orelse return 1;
        target = adduct.?.neutralMass(observed_mass);
    }
    const elements: []const search.ElementRange = if (elements_text) |t|
        search.parseRanges(a, t) catch |err| return ctx.fail("invalid --elements '{s}' ({s})", .{ t, @errorName(err) })
    else if (halogens)
        &search.chnops_halogens
    else
        &search.chnops;
    var observed: ?[]zchem.isotope_pattern.Peak = null;
    if (pattern_text) |t| observed = parsePattern(a, t) catch return ctx.fail("invalid --pattern (expected MZ:INTENSITY,...)", .{});

    const result = search.search(a, target, ppm, .{
        .elements = elements,
        .rules = rules,
        .max_results = limit,
        .observed = observed,
        .adduct = if (adduct) |*x| x else null,
        .pattern_tolerance = tolerance,
        .sort = sort,
    }) catch |err| return ctx.fail("{s}", .{@errorName(err)});
    const w = ctx.stdout;
    try w.writeAll(if (observed != null) "formula\tmass\terror_ppm\trdbe\tscore\n" else "formula\tmass\terror_ppm\trdbe\n");
    for (result.candidates) |c| {
        try c.formula.write(w);
        try w.print("\t{d:.8}\t{d:.3}\t", .{ c.mass, c.ppm });
        if (c.rdbe) |r| try w.print("{d:.1}", .{r}) else try w.writeAll("-");
        if (c.score) |s| try w.print("\t{d:.4}", .{s});
        try w.writeByte('\n');
    }
    if (result.truncated) try ctx.stderr.writeAll("zchem formula-search: the search stopped at its limits; the list is incomplete\n");
    if (result.total > result.candidates.len) try ctx.stderr.print("zchem formula-search: {d} formulas, {d} shown\n", .{ result.total, result.candidates.len });
    return 0;
}
