//! `zchem desc3d-vec`, `zchem sasa` and `zchem dclv`: RDKit's 3D descriptor
//! vectors, accessible surface area and double cubic lattice volume of the
//! records of an SD file (hydrogens read as atoms), and the 2D
//! autocorrelation of SMILES.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

pub const usage_text =
    \\Usage:
    \\  zchem desc3d-vec --type T [options] [FILE]
    \\  zchem sasa [--probe R] [--points N] [--per-atom] [FILE.sdf]
    \\  zchem dclv [--probe R] [FILE.sdf]
    \\
    \\desc3d-vec  RDKit's descriptor vector T of each record of an SD file
    \\            (autocorr3d 80, rdf 210, morse 224, whim 114, getaway 273,
    \\            coulomb: the Coulomb matrix, one row per atom) or, for
    \\            autocorr2d (192), each SMILES of a text file (text after the
    \\            SMILES is the name). One line per molecule after a header
    \\            of Dragon-style names: the values, then the name. Hydrogens
    \\            of an SD file are atoms and count, as in RDKit.
    \\              --threshold X  WHIM symmetry threshold (default 0.001)
    \\              --precision N  GETAWAY significant digits (default 2; more
    \\                             than 17 count as 17)
    \\              --add-hs       autocorr2d: add hydrogens as atoms first
    \\sasa        Shrake-Rupley solvent accessible surface area with RDKit's
    \\            periodic-table van der Waals radii: total, polar (N, O and
    \\            their hydrogens) and apolar area, and the name. --per-atom
    \\            writes one line per atom instead (record name, atom index,
    \\            element, area). --probe is the probe radius (default 1.4),
    \\            --points the test points per atom (default 100).
    \\dclv        Double cubic lattice surface area and volume: area, volume,
    \\            van der Waals volume, compactness, packing density, polar
    \\            area and polar volume (N, O, S, P and their hydrogens),
    \\            and the name.
    \\
    \\A record that cannot be computed is reported on standard error and
    \\written with empty values (not at all with --per-atom), one that
    \\cannot be read is reported and left out; the exit status is then 2.
    \\
;

const Kind = enum { autocorr3d, rdf, morse, whim, getaway, coulomb, autocorr2d };

const Args = struct {
    name: []const u8,
    args: []const []const u8,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    i: usize = 0,
    path: ?[]const u8 = null,
    kind: ?Kind = null,
    threshold: f64 = zchem.descriptors3d_vectors.whim_default_threshold,
    precision: u32 = 2,
    add_hs: bool = false,
    probe: f64 = 1.4,
    points: u32 = 100,
    per_atom: bool = false,

    /// 0 to continue, otherwise the exit status (plus one).
    fn parse(self: *Args) !?u8 {
        while (self.i < self.args.len) {
            const arg = self.args[self.i];
            self.i += 1;
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try self.stdout.writeAll(usage_text);
                return 0;
            } else if (std.mem.eql(u8, arg, "--type") and std.mem.eql(u8, self.name, "desc3d-vec")) {
                const v = try self.value(arg) orelse return 1;
                self.kind = std.meta.stringToEnum(Kind, v) orelse return @as(?u8, try self.fail("unknown type '{s}'", .{v}));
            } else if (std.mem.eql(u8, arg, "--threshold")) {
                self.threshold = (try self.float(arg)) orelse return 1;
                if (!(self.threshold >= 0 and std.math.isFinite(self.threshold)))
                    return @as(?u8, try self.fail("--threshold needs a number of 0 or more", .{}));
            } else if (std.mem.eql(u8, arg, "--precision")) {
                self.precision = (try self.uint(arg)) orelse return 1;
            } else if (std.mem.eql(u8, arg, "--points")) {
                self.points = (try self.uint(arg)) orelse return 1;
                if (self.points == 0) return @as(?u8, try self.fail("--points needs at least 1", .{}));
            } else if (std.mem.eql(u8, arg, "--probe")) {
                self.probe = (try self.float(arg)) orelse return 1;
                if (!(self.probe >= 0 and std.math.isFinite(self.probe)))
                    return @as(?u8, try self.fail("--probe needs a radius of 0 or more", .{}));
            } else if (std.mem.eql(u8, arg, "--add-hs")) {
                self.add_hs = true;
            } else if (std.mem.eql(u8, arg, "--per-atom")) {
                self.per_atom = true;
            } else if (arg.len > 1 and arg[0] == '-') {
                return @as(?u8, try self.fail("unknown option '{s}'", .{arg}));
            } else if (self.path == null) {
                self.path = arg;
            } else return @as(?u8, try self.fail("more than one input file", .{}));
        }
        return null;
    }

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) !u8 {
        try self.stderr.print("zchem {s}: " ++ fmt ++ "\n", .{self.name} ++ values);
        return 1;
    }

    fn value(self: *Args, option: []const u8) !?[]const u8 {
        if (self.i >= self.args.len) {
            _ = try self.fail("{s} needs a value", .{option});
            return null;
        }
        defer self.i += 1;
        return self.args[self.i];
    }

    fn float(self: *Args, option: []const u8) !?f64 {
        const text = (try self.value(option)) orelse return null;
        return std.fmt.parseFloat(f64, text) catch {
            _ = try self.fail("invalid value '{s}' for {s}", .{ text, option });
            return null;
        };
    }

    fn uint(self: *Args, option: []const u8) !?u32 {
        const text = (try self.value(option)) orelse return null;
        return std.fmt.parseInt(u32, text, 10) catch {
            _ = try self.fail("invalid value '{s}' for {s}", .{ text, option });
            return null;
        };
    }
};

const Input = struct {
    io: Io,
    file: Io.File,
    close: bool,
    buffer: []u8,
    file_reader: Io.File.Reader,

    fn open(self: *Input, gpa: Allocator, io: Io, path: ?[]const u8, stderr: *Io.Writer, name: []const u8) !bool {
        self.io = io;
        self.close = false;
        self.file = .stdin();
        if (path) |p| {
            if (!std.mem.eql(u8, p, "-")) {
                self.file = @import("cli_common.zig").openInput(io, p) catch |err| {
                    try stderr.print("zchem {s}: cannot open '{s}': {s}\n", .{ name, p, @errorName(err) });
                    return false;
                };
                self.close = true;
            }
        }
        self.buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
        self.file_reader = self.file.readerStreaming(io, self.buffer);
        return true;
    }

    fn deinit(self: *Input, gpa: Allocator) void {
        gpa.free(self.buffer);
        if (self.close) self.file.close(self.io);
    }
};

pub fn vec(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    var a: Args = .{ .name = "desc3d-vec", .args = args, .stdout = stdout, .stderr = stderr };
    if (try a.parse()) |status| return status;
    const kind = a.kind orelse return a.fail("--type is required", .{});
    const gpa = init.gpa;
    var input: Input = undefined;
    if (!try input.open(gpa, init.io, a.path, stderr, a.name)) return 1;
    defer input.deinit(gpa);
    return switch (kind) {
        .autocorr2d => smilesVectors(gpa, &input, &a),
        else => sdVectors(gpa, &input, &a, kind),
    };
}

fn writeHeader(out: *Io.Writer, names: []const []const u8) !void {
    for (names) |n| try out.print("{s}\t", .{n});
    try out.writeAll("name\n");
}

fn writeRow(out: *Io.Writer, values: []const f64, name: []const u8) !void {
    for (values) |v| try out.print("{d}\t", .{v});
    try out.print("{s}\n", .{name});
}

fn writeEmptyRow(out: *Io.Writer, columns: usize, name: []const u8) !void {
    for (0..columns) |_| try out.writeByte('\t');
    try out.print("{s}\n", .{name});
}

fn sdVectors(gpa: Allocator, input: *Input, a: *Args, kind: Kind) !u8 {
    var reader = zchem.SdfReader.init(gpa, &input.file_reader.interface, .{ .remove_hs = false });
    defer reader.deinit();
    const v = zchem.descriptors3d_vectors;
    switch (kind) {
        .autocorr3d => try writeHeader(a.stdout, &v.autocorr3d_names),
        .rdf => try writeHeader(a.stdout, &v.rdf_names),
        .morse => try writeHeader(a.stdout, &v.morse_names),
        .whim => try writeHeader(a.stdout, &v.whim_names),
        .getaway => try writeHeader(a.stdout, &v.getaway_names),
        .coulomb => try a.stdout.writeAll("atom\tvalues\tname\n"),
        .autocorr2d => unreachable,
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        number += 1;
        var record = (reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => {
                _ = try a.fail("a line of the input is too long", .{});
                return 1;
            },
            else => {
                failures += 1;
                try a.stderr.print("record {d}: {s}\n", .{ number, @errorName(err) });
                continue;
            },
        }) orelse break;
        defer record.deinit();
        _ = arena_state.reset(.retain_capacity);
        const arena = arena_state.allocator();
        const ok = vectorRecord(arena, a.stdout, &record, kind, a) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.NoCoordinates => false,
            else => return err,
        };
        if (!ok) {
            failures += 1;
            try a.stderr.print("record {d}: no coordinates ({s})\n", .{ number, record.name });
            try writeEmptyRow(a.stdout, columnsOf(kind), record.name);
        }
    }
    return if (failures > 0) 2 else 0;
}

fn columnsOf(kind: Kind) usize {
    return switch (kind) {
        .autocorr3d => zchem.descriptors3d_vectors.autocorr3d_len,
        .rdf => zchem.descriptors3d_vectors.rdf_len,
        .morse => zchem.descriptors3d_vectors.morse_len,
        .whim => zchem.descriptors3d_vectors.whim_len,
        .getaway => zchem.descriptors3d_vectors.getaway_len,
        .coulomb => 1,
        .autocorr2d => zchem.autocorr2d.len,
    };
}

fn vectorRecord(arena: Allocator, out: *Io.Writer, record: *zchem.sdf.Record, kind: Kind, a: *const Args) !bool {
    const v = zchem.descriptors3d_vectors;
    const mol = &record.mol;
    if (mol.coords == null) return false;
    switch (kind) {
        .autocorr3d => {
            var r: [v.autocorr3d_len]f64 = undefined;
            try v.autocorr3d(arena, mol, &r);
            try writeRow(out, &r, record.name);
        },
        .rdf => {
            var r: [v.rdf_len]f64 = undefined;
            try v.rdf(arena, mol, &r);
            try writeRow(out, &r, record.name);
        },
        .morse => {
            var r: [v.morse_len]f64 = undefined;
            try v.morse(arena, mol, &r);
            try writeRow(out, &r, record.name);
        },
        .whim => {
            var r: [v.whim_len]f64 = undefined;
            try v.whim(arena, mol, a.threshold, &r);
            try writeRow(out, &r, record.name);
        },
        .getaway => {
            var r: [v.getaway_len]f64 = undefined;
            try v.getaway(arena, mol, a.precision, &r);
            try writeRow(out, &r, record.name);
        },
        .coulomb => {
            const m = try v.coulombMatrix(arena, mol);
            const n = mol.atoms.items.len;
            for (0..n) |i| {
                try out.print("{d}\t", .{i});
                for (m[i * n ..][0..n], 0..) |x, j| {
                    if (j > 0) try out.writeByte(' ');
                    try out.print("{d}", .{x});
                }
                try out.print("\t{s}\n", .{record.name});
            }
        },
        .autocorr2d => unreachable,
    }
    return true;
}

fn smilesVectors(gpa: Allocator, input: *Input, a: *Args) !u8 {
    try writeHeader(a.stdout, &zchem.autocorr2d.names);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const reader = &input.file_reader.interface;
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                _ = try a.fail("line {d} is too long", .{number + 1});
                return 1;
            },
            else => return err,
        } orelse break;
        number += 1;
        const text = std.mem.trim(u8, raw, " \t\r");
        if (text.len == 0) continue;
        const end = std.mem.indexOfAny(u8, text, " \t") orelse text.len;
        const name = std.mem.trim(u8, text[end..], " \t");
        _ = arena_state.reset(.retain_capacity);
        const arena = arena_state.allocator();
        var mol = zchem.parseSmiles(arena, text[0..end], .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failures += 1;
                try a.stderr.print("line {d}: {s}: {s}\n", .{ number, @errorName(err), text[0..end] });
                try writeEmptyRow(a.stdout, zchem.autocorr2d.len, name);
                continue;
            },
        };
        if (a.add_hs) try zchem.hydrogens.addHs(&mol);
        var r: [zchem.autocorr2d.len]f64 = undefined;
        try zchem.autocorr2d.compute(arena, &mol, &r);
        try writeRow(a.stdout, &r, name);
    }
    return if (failures > 0) 2 else 0;
}

/// `zchem sasa` and `zchem dclv`: one SD record per line (or per atom).
pub fn area(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer, comptime lattice: bool) !u8 {
    var a: Args = .{ .name = if (lattice) "dclv" else "sasa", .args = args, .stdout = stdout, .stderr = stderr };
    if (try a.parse()) |status| return status;
    const gpa = init.gpa;
    var input: Input = undefined;
    if (!try input.open(gpa, init.io, a.path, stderr, a.name)) return 1;
    defer input.deinit(gpa);
    var reader = zchem.SdfReader.init(gpa, &input.file_reader.interface, .{ .remove_hs = false });
    defer reader.deinit();
    if (lattice) {
        try stdout.writeAll("surface_area\tvolume\tvdw_volume\tcompactness\tpacking_density\tpolar_surface_area\tpolar_volume\tname\n");
    } else if (a.per_atom) {
        try stdout.writeAll("name\tatom\telement\tarea\n");
    } else {
        try stdout.writeAll("total\tpolar\tapolar\tname\n");
    }
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        number += 1;
        var record = (reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => {
                _ = try a.fail("a line of the input is too long", .{});
                return 1;
            },
            else => {
                failures += 1;
                try stderr.print("record {d}: {s}\n", .{ number, @errorName(err) });
                continue;
            },
        }) orelse break;
        defer record.deinit();
        const ok: bool = blk: {
            if (lattice) {
                const r = zchem.dclv.compute(gpa, &record.mol, null, .{ .probe_radius = a.probe }) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => break :blk false,
                };
                try stdout.print("{d:.8}\t{d:.8}\t{d:.8}\t{d:.8}\t{d:.8}\t{d:.8}\t{d:.8}\t{s}\n", .{ r.surface_area, r.volume, r.vdw_volume, r.compactness, r.packing_density, r.polar_surface_area, r.polar_volume, record.name });
            } else {
                const radii = try zchem.sasa.vdwRadii(gpa, &record.mol);
                defer gpa.free(radii);
                var r = zchem.sasa.compute(gpa, &record.mol, radii, .{ .probe_radius = a.probe, .n_points = a.points }) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => break :blk false,
                };
                defer r.deinit();
                if (a.per_atom) {
                    for (record.mol.atoms.items, 0..) |atom, i| {
                        try stdout.print("{s}\t{d}\t{s}\t{d:.8}\n", .{ record.name, i, atom.symbol(), r.atoms[i] });
                    }
                } else {
                    try stdout.print("{d:.8}\t{d:.8}\t{d:.8}\t{s}\n", .{ r.total, r.polar, r.apolar, record.name });
                }
            }
            break :blk true;
        };
        if (!ok) {
            failures += 1;
            try stderr.print("record {d}: could not compute ({s})\n", .{ number, record.name });
            if (!a.per_atom or lattice) try writeEmptyRow(stdout, if (lattice) 7 else 3, record.name);
        }
    }
    return if (failures > 0) 2 else 0;
}
