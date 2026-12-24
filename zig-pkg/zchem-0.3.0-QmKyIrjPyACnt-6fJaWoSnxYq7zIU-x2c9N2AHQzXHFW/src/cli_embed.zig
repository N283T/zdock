//! The constraint options of `zchem embed`: `--core`, `--core-smarts`,
//! `--distance` and `--bounds-matrix`. Option parsing stays in `main.zig`.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const embed = zchem.embed;
const Mol = zchem.Mol;
const AtomIdx = zchem.AtomIdx;

/// The reference of `--core`: the first record of an SD file, without its
/// hydrogens, and the `--core-smarts` pattern with its match in it.
pub const Core = struct {
    mol: Mol,
    query: ?zchem.Query = null,
    /// The match of `query` in `mol`.
    ref_match: []AtomIdx = &.{},

    pub fn deinit(self: *Core, gpa: Allocator) void {
        if (self.query) |*q| q.deinit();
        gpa.free(self.ref_match);
        self.mol.deinit();
    }
};

pub const LoadError = error{
    /// The file cannot be read, has no molecule with coordinates, or the
    /// pattern is not valid or does not occur in it; the message has been
    /// written.
    BadCore,
} || Allocator.Error || Io.Writer.Error;

/// Reads the reference of `--core`.
pub fn loadCore(gpa: Allocator, io: Io, path: []const u8, smarts: ?[]const u8, stderr: *Io.Writer) LoadError!Core {
    const file = @import("cli_common.zig").openInput(io, path) catch |err| {
        try stderr.print("zchem embed: cannot open '{s}': {t}\n", .{ path, err });
        return error.BadCore;
    };
    defer file.close(io);
    const buffer = try gpa.alloc(u8, 1024 * 1024);
    defer gpa.free(buffer);
    var reader = file.readerStreaming(io, buffer);
    var sdf = zchem.sdf.Reader.init(gpa, &reader.interface, .{});
    defer sdf.deinit();
    const record = sdf.next() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try stderr.print("zchem embed: {s}: first record: {t}\n", .{ path, err });
            return error.BadCore;
        },
    } orelse {
        try stderr.print("zchem embed: {s}: no record\n", .{path});
        return error.BadCore;
    };
    var rec = record;
    defer rec.deinit();
    if (rec.mol.coords == null) {
        try stderr.print("zchem embed: {s}: the reference has no coordinates\n", .{path});
        return error.BadCore;
    }
    var core: Core = .{ .mol = try rec.mol.clone(gpa) };
    errdefer core.deinit(gpa);
    if (smarts) |pattern| {
        core.query = zchem.parseSmarts(gpa, pattern, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try stderr.print("zchem embed: invalid --core-smarts '{s}'\n", .{pattern});
                return error.BadCore;
            },
        };
        core.ref_match = (try zchem.getSubstructMatch(gpa, &core.mol, &core.query.?, .{})) orelse {
            try stderr.print("zchem embed: --core-smarts does not match the reference\n", .{});
            return error.BadCore;
        };
    }
    return core;
}

/// The positions of the reference's atoms on the atoms of `mol` they
/// correspond to: through `--core-smarts` when given (its first match in
/// each), else the reference as a substructure of the molecule
/// (`AllChem.ConstrainedEmbed`), else their maximum common substructure
/// (complete rings only). Null when nothing corresponds.
pub fn coordMap(shared: *const Core, allocator: Allocator, mol: *Mol) Allocator.Error!?[]embed.CoordConstraint {
    // The core is shared by the `--threads` workers, and matching fills a
    // molecule's ring cache: work on a copy of its molecule.
    var core: Core = .{ .mol = try shared.mol.clone(allocator), .query = shared.query, .ref_match = shared.ref_match };
    defer core.mol.deinit();
    var pairs: std.ArrayList(embed.CorePair) = .empty;
    defer pairs.deinit(allocator);
    if (core.query) |*q| {
        const m = (try zchem.getSubstructMatch(allocator, mol, q, .{})) orelse return null;
        defer allocator.free(m);
        for (core.ref_match, m) |c, a| try pairs.append(allocator, .{ .core = c, .mol = a });
    } else {
        if (embed.coordMapFromCore(allocator, mol, &core.mol, .substructure)) |map| {
            return map;
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        var result = zchem.mcs.findMcs(allocator, &.{ &core.mol, mol }, .{
            .ring_matches_ring_only = true,
            .complete_rings_only = true,
            .max_steps = 1_000_000,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer result.deinit();
        const a = result.mappings[0] orelse return null;
        const b = result.mappings[1] orelse return null;
        for (a, b) |c, x| try pairs.append(allocator, .{ .core = c, .mol = x });
    }
    // Three points fix a superposition; fewer leave it open.
    if (pairs.items.len < 3) return null;
    return embed.coordMapFromCore(allocator, mol, &core.mol, .{ .pairs = pairs.items }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
}

/// `I,J,MIN,MAX` (zero-based atom indices, Angstrom).
pub fn parseDistance(text: []const u8) ?embed.DistanceConstraint {
    var it = std.mem.splitScalar(u8, text, ',');
    const i = std.fmt.parseInt(AtomIdx, std.mem.trim(u8, it.next() orelse return null, " "), 10) catch return null;
    const j = std.fmt.parseInt(AtomIdx, std.mem.trim(u8, it.next() orelse return null, " "), 10) catch return null;
    const lo = std.fmt.parseFloat(f64, std.mem.trim(u8, it.next() orelse return null, " ")) catch return null;
    const hi = std.fmt.parseFloat(f64, std.mem.trim(u8, it.next() orelse return null, " ")) catch return null;
    // An open upper bound (inf) is allowed, a lower one is not.
    if (it.next() != null or i == j or !(lo <= hi) or lo < 0 or !std.math.isFinite(lo)) return null;
    return .{ .i = i, .j = j, .min = lo, .max = hi };
}

/// `--bounds-matrix`: the bounds of the molecule with its hydrogens, one
/// line per pair: title, I, J, lower, upper, kind (bond, angle, torsion,
/// other).
pub fn writeBounds(allocator: Allocator, mol: *const Mol, title: []const u8, out: *Io.Writer) (embed.Error || Io.Writer.Error)!void {
    var bm = try embed.boundsMatrix(allocator, mol, .{});
    defer bm.deinit();
    for (0..bm.n) |i| {
        for (i + 1..bm.n) |j| {
            const kind: []const u8 = switch (bm.pairKind(i, j)) {
                .bond => "bond",
                .angle => "angle",
                .torsion => "torsion",
                else => "other",
            };
            try out.print("{s}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{s}\n", .{ title, i, j, bm.lower(i, j), bm.upper(i, j), kind });
        }
    }
}
