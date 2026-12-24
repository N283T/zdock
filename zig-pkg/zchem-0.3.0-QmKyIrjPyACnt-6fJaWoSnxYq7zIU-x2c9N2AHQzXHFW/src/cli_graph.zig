//! `zchem aromaticity` and `zchem graph`: alternative aromaticity models and
//! graph utilities (`aromaticity_models.zig`, `graph.zig`) from the command
//! line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const graph = zchem.graph;
const models = zchem.aromaticity_models;

pub const usage_text =
    \\Usage:
    \\  zchem aromaticity --model simple|mdl|mmff94|rdkit [--flags] [FILE.smi]
    \\  zchem graph distances [--bond-order | --3d] [FILE]
    \\  zchem graph paths [--mode MODE] [--length N] [--radius R] [--hs] [--bond-atoms] [FILE.smi]
    \\  zchem graph rings [FILE.smi]
    \\  zchem graph symmetry [--no-stereo] [FILE.smi]
    \\  zchem graph automorphisms [--max N] [FILE.smi]
    \\  zchem graph atoms [--rdkit-marks] [FILE.smi]
    \\
    \\Input is one SMILES per line, the text after it is the name ("-" or no
    \\file: standard input). With --3d, or a file ending in .sdf, input is an
    \\SD file. Lines that do not parse are reported on standard error and
    \\left out (exit status 2). Every command takes --smiles-dialect D.
    \\
    \\aromaticity re-perceives aromaticity of the sanitized molecule with one
    \\of RDKit's models (simple: single five- and six-membered rings; mdl;
    \\mmff94; rdkit: the default) and writes tab-separated SMILES and name.
    \\With --flags it writes name, the aromatic atoms (comma-separated
    \\indices) and the aromatic bonds (A-B, A < B) instead; "-" for none.
    \\
    \\graph writes one line per molecule, tab-separated, starting with the
    \\name:
    \\  distances    the number of atoms and the distance matrix, row by row
    \\               (topological; --bond-order: sums of 1/bond order;
    \\               --3d: from the coordinates). Atoms of different fragments
    \\               are 1e8 apart.
    \\  paths        the number of items and the items, separated by ";"
    \\               (indices in an item separated by ","). --mode paths
    \\               (default; bonds of FindAllPathsOfLengthN), subgraphs
    \\               (FindAllSubgraphsOfLengthN), unique
    \\               (FindUniqueSubgraphsOfLengthN), env (for every atom
    \\               ATOM:BONDS of FindAtomEnvironmentOfRadiusN, --radius) or
    \\               shortest (A-B:ATOMS for pairs (i, (7i+3) mod n)).
    \\               --length N is the number of bonds (default 2); --hs
    \\               includes bonds to hydrogen atoms; --bond-atoms writes a
    \\               bond as its end atoms A-B and not its index.
    \\  rings        the number of rings and the rings, separated by ";":
    \\               atoms in walk order, ":s" if the ring is in the SSSR and
    \\               ":r" if it is another relevant cycle.
    \\  symmetry     the symmetry class of every atom (canonical ranks
    \\               without tie breaking; --no-stereo leaves stereo out).
    \\  automorphisms  the number of automorphisms (up to --max, default 5000),
    \\               1 if the count is complete, 0 if not, and the orbit of
    \\               every atom (its lowest atom).
    \\  atoms        what RDKit's getters report on MolFromSmiles's molecule,
    \\               with RDKit's enum numbers: for every atom (";"-separated)
    \\               the atomic number, total degree, formal charge, chiral
    \\               tag (relative to RDKit's bond order), total hydrogens,
    \\               hybridization, aromatic flag and mass; then for every
    \\               bond A-B (A < B), its type, conjugated and ring flags and
    \\               stereo (legacy E/Z), comma-separated. --rdkit-marks
    \\               gives the tetrahedral marks RDKit keeps instead of
    \\               zchem's (RDKit's legacy clean-up of the marks as read)
    \\               and RDKit's hybridization from the marks as read.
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

    fn number(self: *Args, option: []const u8) Error!u32 {
        const text = try self.value(option);
        return std.fmt.parseInt(u32, text, 10) catch self.fail("{s} needs a number, not '{s}'", .{ option, text });
    }
};

fn helpRequested(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) return true;
    return false;
}

const Line = struct { smiles: []const u8, name: []const u8 };

fn splitLine(raw: []const u8) ?Line {
    const line = std.mem.trim(u8, raw, " \t\r");
    if (line.len == 0 or line[0] == '#') return null;
    // The SMILES with its CXSMILES block, as every line command reads it.
    const end = @import("cli_dataset_util.zig").moleculeEnd(line);
    return .{ .smiles = line[0..end], .name = std.mem.trim(u8, line[end..], " \t") };
}

fn writeName(out: *Io.Writer, name: []const u8, number: usize) !void {
    if (name.len > 0) try out.writeAll(name) else try out.print("{d}", .{number});
}

fn isSdPath(path: ?[]const u8) bool {
    const p = path orelse return false;
    return std.ascii.endsWithIgnoreCase(p, ".sdf") or std.ascii.endsWithIgnoreCase(p, ".sd");
}

/// Reads the molecules of the input one after the other and calls
/// `handler.molecule(mol, name_or_empty, number)` for each; a handler error
/// is reported as that molecule's failure.
fn forEachMolecule(init: std.process.Init, a: *Args, path: ?[]const u8, sd: bool, dialect: zchem.smiles_parser.Dialect, handler: anytype, failures: *usize) !void {
    const gpa = init.gpa;
    const io = init.io;
    if (sd) {
        var file: Io.File = .stdin();
        var close_file = false;
        if (path) |p| if (!std.mem.eql(u8, p, "-")) {
            file = @import("cli_common.zig").openInput(io, p) catch |err| return a.fail("cannot open '{s}': {t}", .{ p, err });
            close_file = true;
        };
        defer if (close_file) file.close(io);
        const buffer = try gpa.alloc(u8, 1024 * 1024);
        defer gpa.free(buffer);
        var reader = file.readerStreaming(io, buffer);
        var reader_sd = zchem.SdfReader.init(gpa, &reader.interface, .{});
        defer reader_sd.deinit();
        var number: usize = 0;
        while (true) {
            var record = reader_sd.next() catch |err| switch (err) {
                error.ReadFailed, error.StreamTooLong => return a.fail("cannot read the file: {t}", .{err}),
                else => {
                    number += 1;
                    failures.* += 1;
                    try a.stderr.print("record {d}: {t}\n", .{ number, err });
                    continue;
                },
            } orelse break;
            defer record.deinit();
            number += 1;
            handler.molecule(&record.mol, record.name, number) catch |err| {
                if (err == error.WriteFailed) return err;
                failures.* += 1;
                try a.stderr.print("record {d}: {t}\n", .{ number, err });
            };
        }
        return;
    }

    const text = blk: {
        if (path) |p| if (!std.mem.eql(u8, p, "-")) {
            break :blk Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited) catch |err|
                return a.fail("cannot read '{s}': {t}", .{ p, err });
        };
        var buf: [64 * 1024]u8 = undefined;
        var reader = Io.File.stdin().readerStreaming(io, &buf);
        break :blk try reader.interface.allocRemaining(gpa, .unlimited);
    };
    defer gpa.free(text);
    // `number` counts the molecules (the name of one without a name),
    // `line_no` the lines of the file (for messages).
    var number: usize = 0;
    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        line_no += 1;
        const line = splitLine(raw) orelse continue;
        number += 1;
        const wants_order = @hasField(@TypeOf(handler.*), "rdkit_bond_order");
        const wants_marks = wants_order and handler.rdkit_marks;
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(gpa);
        var marks: std.ArrayList(zchem.rdkit_props.ChiralType) = .empty;
        defer marks.deinit(gpa);
        var hybs: std.ArrayList(zchem.rdkit_props.Hybridization) = .empty;
        defer hybs.deinit(gpa);
        var mol = zchem.parseSmiles(gpa, line.smiles, .{
            .smiles_dialect = dialect,
            .rdkit_bond_order = if (wants_order) &order else null,
            .rdkit_chiral_tags = if (wants_marks) &marks else null,
            .rdkit_hybridizations = if (wants_marks) &hybs else null,
        }) catch |err| {
            failures.* += 1;
            try a.stderr.print("line {d}: {t}: {s}\n", .{ line_no, err, line.smiles });
            continue;
        };
        defer mol.deinit();
        if (wants_order) handler.rdkit_bond_order = order.items;
        if (wants_marks) {
            handler.rdkit_chiral_tags = marks.items;
            handler.rdkit_hybridizations = hybs.items;
        }
        handler.molecule(&mol, line.name, number) catch |err| {
            if (err == error.WriteFailed) return err;
            failures.* += 1;
            try a.stderr.print("line {d}: {t}: {s}\n", .{ line_no, err, line.smiles });
        };
    }
}

pub fn aromaticity(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (helpRequested(args)) {
        try stdout.writeAll(usage_text);
        return 0;
    }
    var a: Args = .{ .args = args, .stderr = stderr, .command = "aromaticity" };
    return aromaticityRun(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn aromaticityRun(init: std.process.Init, a: *Args, out: *Io.Writer) !u8 {
    var path: ?[]const u8 = null;
    var model: ?models.Model = null;
    var flags = false;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--model")) {
            const text = try a.value(arg);
            model = models.Model.parse(text) orelse return a.fail("unknown model '{s}' (simple, mdl, mmff94 or rdkit)", .{text});
        } else if (std.mem.eql(u8, arg, "--flags")) {
            flags = true;
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            const text = try a.value(arg);
            dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
                return a.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            path = arg;
        }
    }
    const chosen = model orelse return a.fail("--model is required", .{});

    const Handler = struct {
        gpa: Allocator,
        out: *Io.Writer,
        model: models.Model,
        flags: bool,

        fn molecule(self: *@This(), mol: *zchem.Mol, name: []const u8, number: usize) !void {
            var copy = try mol.clone(self.gpa);
            defer copy.deinit();
            try models.apply(self.gpa, &copy, self.model);
            if (self.flags) {
                try writeName(self.out, name, number);
                try self.out.writeByte('\t');
                var any = false;
                for (copy.atoms.items, 0..) |atom, i| {
                    if (!atom.is_aromatic) continue;
                    if (any) try self.out.writeByte(',');
                    try self.out.print("{d}", .{i});
                    any = true;
                }
                if (!any) try self.out.writeByte('-');
                try self.out.writeByte('\t');
                any = false;
                for (copy.bonds.items) |b| {
                    if (!b.is_aromatic) continue;
                    if (any) try self.out.writeByte(',');
                    try self.out.print("{d}-{d}", .{ @min(b.begin, b.end), @max(b.begin, b.end) });
                    any = true;
                }
                if (!any) try self.out.writeByte('-');
                try self.out.writeByte('\n');
                return;
            }
            const smiles = try zchem.writeSmiles(self.gpa, &copy, .{});
            defer self.gpa.free(smiles);
            try self.out.print("{s}\t", .{smiles});
            try writeName(self.out, name, number);
            try self.out.writeByte('\n');
        }
    };
    var handler: Handler = .{ .gpa = init.gpa, .out = out, .model = chosen, .flags = flags };
    var failures: usize = 0;
    try forEachMolecule(init, a, path, false, dialect, &handler, &failures);
    return if (failures > 0) 2 else 0;
}

const Sub = enum { distances, paths, rings, symmetry, automorphisms, atoms };
const Mode = enum { paths, subgraphs, unique, env, shortest };

pub fn graphCommand(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (helpRequested(args) or args.len == 0) {
        try stdout.writeAll(usage_text);
        return if (args.len == 0) 1 else 0;
    }
    var a: Args = .{ .args = args, .stderr = stderr, .command = "graph" };
    return graphRun(init, &a, stdout) catch |err| switch (err) {
        error.Usage => 1,
        else => err,
    };
}

fn graphRun(init: std.process.Init, a: *Args, stdout: *Io.Writer) !u8 {
    const sub_name = a.args[0];
    a.next = 1;
    const sub = std.meta.stringToEnum(Sub, sub_name) orelse
        return a.fail("unknown subcommand '{s}' (distances, paths, rings, symmetry, automorphisms or atoms)", .{sub_name});
    var path: ?[]const u8 = null;
    var dialect: zchem.smiles_parser.Dialect = .opensmiles;
    var use_bo = false;
    var three_d = false;
    var mode: Mode = .paths;
    var length: u32 = 2;
    var radius: u32 = 2;
    var use_hs = false;
    var max_maps: u32 = 5000;
    var bond_atoms = false;
    var no_stereo = false;
    var rdkit_marks = false;
    while (a.next < a.args.len) {
        const arg = a.args[a.next];
        a.next += 1;
        if (std.mem.eql(u8, arg, "--bond-order")) {
            use_bo = true;
        } else if (std.mem.eql(u8, arg, "--3d")) {
            three_d = true;
        } else if (std.mem.eql(u8, arg, "--hs")) {
            use_hs = true;
        } else if (std.mem.eql(u8, arg, "--bond-atoms")) {
            bond_atoms = true;
        } else if (std.mem.eql(u8, arg, "--no-stereo")) {
            no_stereo = true;
        } else if (std.mem.eql(u8, arg, "--rdkit-marks")) {
            rdkit_marks = true;
        } else if (std.mem.eql(u8, arg, "--mode")) {
            const text = try a.value(arg);
            mode = std.meta.stringToEnum(Mode, text) orelse return a.fail("unknown mode '{s}'", .{text});
        } else if (std.mem.eql(u8, arg, "--length")) {
            length = try a.number(arg);
        } else if (std.mem.eql(u8, arg, "--radius")) {
            radius = try a.number(arg);
        } else if (std.mem.eql(u8, arg, "--max")) {
            max_maps = try a.number(arg);
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            const text = try a.value(arg);
            dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, text) orelse
                return a.fail("unknown SMILES dialect '{s}' (opensmiles or rdkit)", .{text});
        } else if (arg.len > 1 and arg[0] == '-') {
            return a.fail("unknown option '{s}'", .{arg});
        } else {
            path = arg;
        }
    }

    const Handler = struct {
        gpa: Allocator,
        out: *Io.Writer,
        sub: Sub,
        mode: Mode,
        use_bo: bool,
        three_d: bool,
        length: u32,
        radius: u32,
        use_hs: bool,
        max_maps: u32,
        bond_atoms: bool,
        no_stereo: bool,
        /// RDKit's index of every bond, set by `forEachMolecule` for
        /// molecules read from SMILES.
        rdkit_bond_order: ?[]const u32 = null,
        /// With --rdkit-marks: RDKit's tag of every atom, set by
        /// `forEachMolecule` like `rdkit_bond_order`.
        rdkit_marks: bool,
        rdkit_chiral_tags: ?[]const zchem.rdkit_props.ChiralType = null,
        rdkit_hybridizations: ?[]const zchem.rdkit_props.Hybridization = null,

        /// Bond indices, or with --bond-atoms their end atoms (A-B).
        fn bonds(self: *@This(), mol: *const zchem.Mol, items: []const u32) !void {
            for (items, 0..) |x, i| {
                if (i > 0) try self.out.writeByte(',');
                if (self.bond_atoms) {
                    const b = mol.bonds.items[x];
                    try self.out.print("{d}-{d}", .{ @min(b.begin, b.end), @max(b.begin, b.end) });
                } else try self.out.print("{d}", .{x});
            }
        }

        fn list(self: *@This(), items: []const u32) !void {
            for (items, 0..) |x, i| {
                if (i > 0) try self.out.writeByte(',');
                try self.out.print("{d}", .{x});
            }
        }

        fn pathList(self: *@This(), mol: *const zchem.Mol, paths: *const graph.PathList) !void {
            try self.out.print("\t{d}\t", .{paths.len()});
            for (0..paths.len()) |k| {
                if (k > 0) try self.out.writeByte(';');
                try self.bonds(mol, paths.get(k));
            }
        }

        fn molecule(self: *@This(), mol: *zchem.Mol, name: []const u8, number: usize) !void {
            const gpa = self.gpa;
            const out = self.out;
            try writeName(out, name, number);
            switch (self.sub) {
                .distances => {
                    const d = if (self.three_d)
                        try graph.distanceMatrix3D(gpa, mol)
                    else
                        try graph.distanceMatrix(gpa, mol, .{ .use_bond_order = self.use_bo });
                    defer gpa.free(d);
                    try out.print("\t{d}\t", .{mol.numAtoms()});
                    for (d, 0..) |v, i| {
                        if (i > 0) try out.writeByte(' ');
                        try out.print("{d:.8}", .{v});
                    }
                },
                .paths => switch (self.mode) {
                    .paths => {
                        var paths = try graph.findAllPaths(gpa, mol, self.length, .{ .use_hs = self.use_hs });
                        defer paths.deinit();
                        try self.pathList(mol, &paths);
                    },
                    .subgraphs => {
                        var paths = try graph.findAllSubgraphs(gpa, mol, self.length, .{ .use_hs = self.use_hs });
                        defer paths.deinit();
                        try self.pathList(mol, &paths);
                    },
                    .unique => {
                        var paths = try graph.findUniqueSubgraphs(gpa, mol, self.length, .{ .use_hs = self.use_hs });
                        defer paths.deinit();
                        try self.pathList(mol, &paths);
                    },
                    .env => {
                        const n = mol.numAtoms();
                        try out.print("\t{d}\t", .{n});
                        for (0..n) |i| {
                            const env = try graph.atomEnvironment(gpa, mol, self.radius, @intCast(i), .{ .use_hs = self.use_hs });
                            defer gpa.free(env);
                            if (i > 0) try out.writeByte(';');
                            try out.print("{d}:", .{i});
                            try self.bonds(mol, env);
                        }
                    },
                    .shortest => {
                        const n = mol.numAtoms();
                        try out.writeAll("\t0\t");
                        var first = true;
                        for (0..n) |i| {
                            const j = (7 * i + 3) % n;
                            if (j == i) continue;
                            const p = try graph.shortestPath(gpa, mol, @intCast(i), @intCast(j));
                            defer gpa.free(p);
                            if (!first) try out.writeByte(';');
                            first = false;
                            try out.print("{d}-{d}:", .{ i, j });
                            try self.list(p);
                        }
                    },
                },
                .rings => {
                    const info = try mol.ringInfo();
                    try out.print("\t{d}\t", .{info.numRings()});
                    for (info.atom_rings, 0..) |r, i| {
                        if (i > 0) try out.writeByte(';');
                        try self.list(r);
                        try out.writeAll(if (info.in_sssr[i]) ":s" else ":r");
                    }
                },
                .symmetry => {
                    const info = try mol.ringInfo();
                    const cls = try zchem.canon.rankAtoms(gpa, mol, info, .{ .break_ties = false, .stereo = !self.no_stereo });
                    defer gpa.free(cls);
                    try out.writeByte('\t');
                    for (cls, 0..) |c, i| {
                        if (i > 0) try out.writeByte(' ');
                        try out.print("{d}", .{c});
                    }
                },
                .atoms => {
                    const props = zchem.rdkit_props;
                    const hyb = try props.hybridizations(gpa, mol);
                    defer gpa.free(hyb);
                    const conj = try props.conjugatedBonds(gpa, mol);
                    defer gpa.free(conj);
                    const st = try props.bondStereo(gpa, mol);
                    defer gpa.free(st);
                    const info = try mol.ringInfo();
                    try out.writeByte('\t');
                    for (mol.atoms.items, 0..) |atom, i| {
                        const idx: zchem.AtomIdx = @intCast(i);
                        if (i > 0) try out.writeByte(';');
                        try out.print("{d},{d},{d},{d},{d},{d},{d},{d}", .{
                            atom.atomic_num,
                            props.totalDegree(mol, idx),
                            atom.formal_charge,
                            @backingInt(if (self.rdkit_chiral_tags) |t| t[i] else props.chiralTag(mol, idx, self.rdkit_bond_order)),
                            atom.totalHs(),
                            @backingInt(if (self.rdkit_hybridizations) |h| h[i] else hyb[i]),
                            @intFromBool(mol.isAromaticAtom(idx)),
                            props.mass(atom),
                        });
                    }
                    try out.writeByte('\t');
                    for (mol.bonds.items, 0..) |b, i| {
                        const bi: zchem.BondIdx = @intCast(i);
                        if (i > 0) try out.writeByte(';');
                        try out.print("{d}-{d},{d},{d},{d},{d}", .{
                            @min(b.begin, b.end),
                            @max(b.begin, b.end),
                            @backingInt(props.bondType(mol, bi)),
                            @intFromBool(conj[i]),
                            @intFromBool(info.isBondInRing(bi)),
                            @backingInt(st[i]),
                        });
                    }
                },
                .automorphisms => {
                    var auts = try graph.automorphisms(gpa, mol, self.max_maps);
                    defer auts.deinit();
                    const orb = try graph.orbits(gpa, &auts);
                    defer gpa.free(orb);
                    try out.print("\t{d}\t{d}\t", .{ auts.len(), @intFromBool(auts.complete) });
                    for (orb, 0..) |o, i| {
                        if (i > 0) try out.writeByte(' ');
                        try out.print("{d}", .{o});
                    }
                },
            }
            try out.writeByte('\n');
        }
    };
    var handler: Handler = .{
        .gpa = init.gpa,
        .out = stdout,
        .sub = sub,
        .mode = mode,
        .use_bo = use_bo,
        .three_d = three_d,
        .length = length,
        .radius = radius,
        .use_hs = use_hs,
        .max_maps = max_maps,
        .bond_atoms = bond_atoms,
        .no_stereo = no_stereo,
        .rdkit_marks = rdkit_marks and sub == .atoms,
    };
    var failures: usize = 0;
    try forEachMolecule(init, a, path, three_d or isSdPath(path), dialect, &handler, &failures);
    return if (failures > 0) 2 else 0;
}
