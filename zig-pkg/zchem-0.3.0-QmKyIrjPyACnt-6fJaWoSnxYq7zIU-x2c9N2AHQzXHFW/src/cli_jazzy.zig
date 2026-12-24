//! `zchem jazzy`: hydrogen-bond strengths and hydration free energy of the
//! records of an SD file (hydrogens read as atoms), after the Jazzy package.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

pub const usage_text =
    \\Usage:
    \\  zchem jazzy [--atoms] [--strengths] [FILE.sdf]
    \\
    \\Hydrogen-bond strengths and the free energy of hydration of each record
    \\of an SD file, as the Jazzy package computes them (Ghiandoni and
    \\Caldeweyher, Sci. Rep. 2023, 13, 4143) from kallisto's EEQ partial
    \\charges. A record needs coordinates and its hydrogens as atoms, which is
    \\what `zchem embed` writes:
    \\
    \\  zchem embed FILE.smi | zchem jazzy
    \\
    \\One line per record after a header:
    \\
    \\  sdc    summed donor strength of the hydrogens on carbon
    \\  sdx    summed donor strength of the other hydrogens
    \\  sa     summed acceptor strength (one lone pair per acceptor atom)
    \\  dga    apolar part of the free energy of hydration, kJ/mol
    \\  dgp    polar part
    \\  dgi    interaction part
    \\  dgtot  their sum
    \\  name   the record's title
    \\
    \\The strengths are scaled so that a hydrogen and a lone pair of water are
    \\about 1. On the same coordinates the numbers are Jazzy's; Jazzy's own
    \\numbers for a SMILES come from a conformer RDKit embeds, which differs
    \\from zchem's, and the strengths with it (a few percent).
    \\
    \\Options:
    \\  --atoms       One line per atom instead: record name, atom index from
    \\                0, element, formal charge, EEQ charge (eeq), static
    \\                polarizability in atomic units (alp), RDKit's
    \\                hybridization (hyb), lone pairs (num_lp), sdc, sdx, sa
    \\  --strengths   Leave out the free energy (sdc, sdx, sa and name only);
    \\                molecules whose free energy is undefined still get
    \\                their strengths
    \\
    \\Elements hydrogen to radon. A record that cannot be computed is
    \\reported on standard error and written with empty values (not at all
    \\with --atoms), one that cannot be read is reported and left out; the
    \\exit status is then 2.
    \\
;

const Args = struct {
    args: []const []const u8,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    path: ?[]const u8 = null,
    atoms: bool = false,
    strengths: bool = false,

    /// Null to continue, otherwise the exit status.
    fn parse(self: *Args) !?u8 {
        for (self.args) |arg| {
            if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
                try self.stdout.writeAll(usage_text);
                return 0;
            } else if (std.mem.eql(u8, arg, "--atoms")) {
                self.atoms = true;
            } else if (std.mem.eql(u8, arg, "--strengths")) {
                self.strengths = true;
            } else if (arg.len > 1 and arg[0] == '-') {
                return @as(?u8, try self.fail("unknown option '{s}'", .{arg}));
            } else if (self.path == null) {
                self.path = arg;
            } else return @as(?u8, try self.fail("more than one input file", .{}));
        }
        return null;
    }

    fn fail(self: *Args, comptime fmt: []const u8, values: anytype) !u8 {
        try self.stderr.print("zchem jazzy: " ++ fmt ++ "\n", values);
        return 1;
    }
};

fn reason(err: zchem.jazzy.Error) []const u8 {
    return switch (err) {
        error.NoCoordinates => "no coordinates",
        error.InvalidCoordinates => "a coordinate is not a finite number",
        error.ImplicitHydrogens => "hydrogens are not atoms (zchem addhs adds them)",
        error.UnsupportedElement => "an element outside H to Rn",
        error.ChargesFailed => "the charge equations have no solution",
        error.PolarizabilityFailed => "a polarizability is undefined",
        error.NegativeLonePairs => "an atom with more bonds than valence electrons",
        error.FreeEnergyFailed => "the free energy is not a finite number",
        error.OutOfMemory => "out of memory",
    };
}

pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    var a: Args = .{ .args = args, .stdout = stdout, .stderr = stderr };
    if (try a.parse()) |status| return status;
    const gpa = init.gpa;
    const io = init.io;

    var file: Io.File = .stdin();
    var close = false;
    if (a.path) |p| {
        if (!std.mem.eql(u8, p, "-")) {
            file = @import("cli_common.zig").openInput(io, p) catch |err| {
                try stderr.print("zchem jazzy: cannot open '{s}': {s}\n", .{ p, @errorName(err) });
                return 1;
            };
            close = true;
        }
    }
    defer if (close) file.close(io);
    const buffer = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(buffer);
    var file_reader = file.readerStreaming(io, buffer);
    var reader = zchem.SdfReader.init(gpa, &file_reader.interface, .{ .remove_hs = false });
    defer reader.deinit();

    if (a.atoms) {
        try stdout.writeAll("name\tatom\telement\tcharge\teeq\talp\thyb\tnum_lp\tsdc\tsdx\tsa\n");
    } else if (a.strengths) {
        try stdout.writeAll("sdc\tsdx\tsa\tname\n");
    } else {
        try stdout.writeAll("sdc\tsdx\tsa\tdga\tdgp\tdgi\tdgtot\tname\n");
    }
    const columns: usize = if (a.strengths) 3 else 7;
    var failures: usize = 0;
    var number: usize = 0;
    while (true) {
        number += 1;
        var record = (reader.next() catch |err| switch (err) {
            error.OutOfMemory, error.ReadFailed => return err,
            error.StreamTooLong => return a.fail("a line of the input is too long", .{}),
            else => {
                failures += 1;
                try stderr.print("record {d}: {s}\n", .{ number, @errorName(err) });
                continue;
            },
        }) orelse break;
        defer record.deinit();
        var r = zchem.jazzy.compute(gpa, &record.mol, .{ .free_energy = !a.strengths and !a.atoms }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => |e| {
                failures += 1;
                try stderr.print("record {d}: {s} ({s})\n", .{ number, reason(e), record.name });
                if (!a.atoms) {
                    for (0..columns) |_| try stdout.writeByte('\t');
                    try stdout.print("{s}\n", .{record.name});
                }
                continue;
            },
        };
        defer r.deinit();
        if (a.atoms) {
            for (r.atoms, 0..) |atom, i| {
                try stdout.print("{s}\t{d}\t{s}\t{d}\t{d}\t{d}\t{s}\t{d}\t{d}\t{d}\t{d}\n", .{
                    record.name,                  i,               zchem.element.symbol(atom.atomic_num),
                    atom.formal_charge,           atom.eeq,        atom.alp,
                    @tagName(atom.hybridization), atom.lone_pairs, atom.sdc,
                    atom.sdx,                     atom.sa,
                });
            }
        } else if (a.strengths) {
            try stdout.print("{d}\t{d}\t{d}\t{s}\n", .{ r.sdc, r.sdx, r.sa, record.name });
        } else {
            const e = r.free_energy.?;
            try stdout.print("{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{s}\n", .{ r.sdc, r.sdx, r.sa, e.apolar, e.polar, e.interaction, e.total, record.name });
        }
    }
    return if (failures > 0) 2 else 0;
}
