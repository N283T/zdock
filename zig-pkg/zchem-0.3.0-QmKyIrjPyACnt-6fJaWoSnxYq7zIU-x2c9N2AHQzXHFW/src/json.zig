//! JSON interchange after RDKit's `MolInterchange` (`MolsToJSON`,
//! `JSONToMols`; Greg Landrum), which is based on the commonchem format.
//!
//! A document holds any number of molecules. Atoms carry their atomic
//! number, hydrogen count (`impHs`), charge, isotope, radical electrons and
//! tetrahedral chirality; bonds their order (Kekule form), atoms and
//! cis/trans or atropisomer mark (`atrop_cw`, `atrop_ccw`, relative to the
//! lowest-numbered neighbours as in RDKit); there are enhanced stereo groups and conformers. Values
//! equal to the document's defaults are left out. RDKit's own extension
//! (`rdkitjson` header instead of `commonchem`) adds which atoms and bonds
//! are aromatic.
//!
//! Reading takes the bare graph of the file and runs zchem's perception on it
//! (`builder.perceive`), so aromaticity comes from zchem's model whether the
//! file says anything about it or not; the aromatic lists of the RDKit
//! extension are not used. Only the first conformer is kept, since a
//! `Mol` has one set of coordinates. Properties, substance groups, partial
//! charges and queries are not read.
//!
//! Writing kekulizes aromatic bonds and states the aromatic atoms and bonds
//! in the extension, as RDKit does.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const mol_mod = @import("mol.zig");
const atrop = @import("atrop.zig");
const builder = @import("builder.zig");
const sanitize_mod = @import("sanitize.zig");
const kekulize = @import("kekulize.zig");
const valence = @import("valence.zig");
const element = @import("element.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;

/// Version of the commonchem header RDKit writes without extensions.
pub const commonchem_version = 10;
/// Version of the `rdkitjson` header; RDKit reads 10 to 12.
pub const rdkitjson_version = 12;
const representation_version = 2;

pub const ParseError = error{
    /// The text is not JSON.
    InvalidJson,
    /// JSON, but not a molecule document (or one RDKit would refuse).
    BadFormat,
} || sanitize_mod.SanitizeError;

pub const Diagnostic = struct {
    /// Molecule of the document (from 0) the problem is in, when there is one.
    molecule: ?usize = null,
    message: []const u8 = "",
};

pub const ReadOptions = struct {
    /// Perceive aromaticity and stereo and fold hydrogen atoms into counts.
    /// Without it the molecule is the bare graph of the file.
    sanitize: bool = true,
    /// A molecule that cannot be read (or sanitized) does not fail the
    /// document: its entry has an empty molecule and `failure` set, and the
    /// others are read. Without it the first such molecule is the error of
    /// `parse`.
    keep_failures: bool = false,
    diagnostic: ?*Diagnostic = null,
};

/// Why the molecule of an entry could not be read (`ReadOptions.keep_failures`).
pub const Failure = struct {
    err: anyerror,
    message: []const u8 = "",
};

pub const Entry = struct {
    mol: Mol,
    /// The `name` of the molecule, if it has one.
    name: ?[]u8 = null,
    failure: ?Failure = null,
};

pub const Document = struct {
    allocator: Allocator,
    entries: []Entry,

    pub fn deinit(self: *Document) void {
        for (self.entries) |*e| {
            e.mol.deinit();
            if (e.name) |n| self.allocator.free(n);
        }
        self.allocator.free(self.entries);
        self.* = undefined;
    }
};

const Value = std.json.Value;

fn fail(options: ReadOptions, molecule: ?usize, message: []const u8) ParseError {
    if (options.diagnostic) |d| d.* = .{ .molecule = molecule, .message = message };
    return error.BadFormat;
}

fn field(v: Value, key: []const u8) ?Value {
    return switch (v) {
        .object => |o| o.get(key),
        else => null,
    };
}

fn asInt(v: Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (@floor(f) == f and @abs(f) < 1e15) @as(i64, @intFromFloat(f)) else null,
        else => null,
    };
}

fn asFloat(v: Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// The value of an integer key of an object, the document default, or zero.
fn intOr(obj: Value, defaults: ?Value, key: []const u8) error{BadFormat}!i64 {
    if (field(obj, key)) |v| return asInt(v) orelse error.BadFormat;
    if (defaults) |d| {
        if (field(d, key)) |v| return asInt(v) orelse error.BadFormat;
    }
    return 0;
}

fn stringOr(obj: Value, defaults: ?Value, key: []const u8) error{BadFormat}![]const u8 {
    if (field(obj, key)) |v| return switch (v) {
        .string => |s| s,
        else => error.BadFormat,
    };
    if (defaults) |d| {
        if (field(d, key)) |v| return switch (v) {
            .string => |s| s,
            else => error.BadFormat,
        };
    }
    return "";
}

/// Reads the molecules of a document.
pub fn parse(allocator: Allocator, text: []const u8, options: ReadOptions) (ParseError || Allocator.Error)!Document {
    var parsed = std.json.parseFromSlice(Value, allocator, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            if (options.diagnostic) |d| d.* = .{ .message = "not valid JSON" };
            return error.InvalidJson;
        },
    };
    defer parsed.deinit();
    const doc = parsed.value;
    if (doc != .object) return fail(options, null, "the document is not an object");

    if (field(doc, "commonchem")) |h| {
        const v = field(h, "version") orelse return fail(options, null, "missing version");
        if ((asInt(v) orelse -1) != commonchem_version) return fail(options, null, "bad version");
    } else if (field(doc, "rdkitjson")) |h| {
        const v = field(h, "version") orelse return fail(options, null, "missing version");
        const n = asInt(v) orelse -1;
        if (n > rdkitjson_version or n < 10) return fail(options, null, "bad version");
    } else return fail(options, null, "missing header");

    const defaults = field(doc, "defaults");
    const atom_defaults = if (defaults) |d| field(d, "atom") else null;
    const bond_defaults = if (defaults) |d| field(d, "bond") else null;

    var entries: std.ArrayList(Entry) = .empty;
    errdefer {
        for (entries.items) |*e| {
            e.mol.deinit();
            if (e.name) |n| allocator.free(n);
        }
        entries.deinit(allocator);
    }
    const molecules = field(doc, "molecules") orelse return .{ .allocator = allocator, .entries = try entries.toOwnedSlice(allocator) };
    if (molecules != .array) return fail(options, null, "molecules is not an array");
    for (molecules.array.items, 0..) |mv, index| {
        var diag: Diagnostic = .{};
        var mol_options = options;
        if (options.keep_failures) mol_options.diagnostic = &diag;
        var entry = readMolecule(allocator, mv, atom_defaults, bond_defaults, mol_options, index) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => if (options.keep_failures) blk: {
                const name: ?[]u8 = if (field(mv, "name")) |nv| (if (nv == .string) try allocator.dupe(u8, nv.string) else null) else null;
                break :blk Entry{ .mol = Mol.init(allocator), .name = name, .failure = .{ .err = err, .message = diag.message } };
            } else return err,
        };
        errdefer {
            entry.mol.deinit();
            if (entry.name) |n| allocator.free(n);
        }
        try entries.append(allocator, entry);
    }
    return .{ .allocator = allocator, .entries = try entries.toOwnedSlice(allocator) };
}

fn bondOrderOf(bo: i64) ?mol_mod.BondOrder {
    return switch (bo) {
        0 => .zero,
        1 => .single,
        2 => .double,
        3 => .triple,
        4 => .quadruple,
        17 => .dative,
        else => null,
    };
}

fn readMolecule(
    allocator: Allocator,
    mv: Value,
    atom_defaults: ?Value,
    bond_defaults: ?Value,
    options: ReadOptions,
    index: usize,
) (ParseError || Allocator.Error)!Entry {
    if (mv != .object) return fail(options, index, "molecule is not an object");
    const atoms_v = field(mv, "atoms") orelse return fail(options, index, "missing atoms");
    const bonds_v = field(mv, "bonds") orelse return fail(options, index, "missing bonds");
    if (atoms_v != .array or bonds_v != .array) return fail(options, index, "atoms and bonds must be arrays");

    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (atoms_v.array.items) |av| {
        const z = intOr(av, atom_defaults, "z") catch return fail(options, index, "bad atomic number");
        const chg = intOr(av, atom_defaults, "chg") catch return fail(options, index, "bad charge");
        const hs = intOr(av, atom_defaults, "impHs") catch return fail(options, index, "bad hydrogen count");
        const rad = intOr(av, atom_defaults, "nRad") catch return fail(options, index, "bad radical count");
        const iso = intOr(av, atom_defaults, "isotope") catch return fail(options, index, "bad isotope");
        const stereo = stringOr(av, atom_defaults, "stereo") catch return fail(options, index, "bad atom stereo");
        if (z < 0 or z > element.max_atomic_num) return fail(options, index, "atomic number beyond the periodic table");
        if (chg < -127 or chg > 127 or hs < 0 or hs > 255 or rad < 0 or rad > 255 or iso < 0 or iso > 65535) {
            return fail(options, index, "atom value out of range");
        }
        const tag: mol_mod.ChiralTag = if (stereo.len == 0 or std.mem.eql(u8, stereo, "unspecified") or std.mem.eql(u8, stereo, "other"))
            .none
        else if (std.mem.eql(u8, stereo, "cw"))
            .cw
        else if (std.mem.eql(u8, stereo, "ccw"))
            .ccw
        else
            return fail(options, index, "bad stereo value for atom");
        _ = try m.addAtom(.{
            .atomic_num = @intCast(z),
            .formal_charge = @intCast(chg),
            .isotope = @intCast(iso),
            .explicit_hs = @intCast(hs),
            .no_implicit = true,
            .radical_electrons = @intCast(rad),
            .chiral_tag = tag,
        });
    }
    const n_atoms: i64 = @intCast(m.numAtoms());
    for (bonds_v.array.items) |bv| {
        const bo = intOr(bv, bond_defaults, "bo") catch return fail(options, index, "bad bond order");
        const order = bondOrderOf(bo) orelse return fail(options, index, "bad bond order for bond");
        const atoms = field(bv, "atoms") orelse return fail(options, index, "bond without atoms");
        if (atoms != .array or atoms.array.items.len != 2) return fail(options, index, "bond atoms must be a pair");
        const a = asInt(atoms.array.items[0]) orelse return fail(options, index, "bad bond atom");
        const b = asInt(atoms.array.items[1]) orelse return fail(options, index, "bad bond atom");
        if (a < 0 or b < 0 or a >= n_atoms or b >= n_atoms or a == b) return fail(options, index, "bond atom out of range");
        if (m.bondBetween(@intCast(a), @intCast(b)) != null) return fail(options, index, "duplicate bond");
        _ = try m.addBond(@intCast(a), @intCast(b), order);
    }
    // Bond stereo needs the bonds to be there.
    for (bonds_v.array.items, 0..) |bv, bi| {
        const stereo = stringOr(bv, bond_defaults, "stereo") catch return fail(options, index, "bad bond stereo");
        if (stereo.len == 0 or std.mem.eql(u8, stereo, "unspecified")) continue;
        const known = [_][]const u8{ "cis", "trans", "either", "atrop_cw", "atrop_ccw" };
        var ok = false;
        for (known) |k| ok = ok or std.mem.eql(u8, k, stereo);
        if (!ok) return fail(options, index, "bad bond stereo value for bond");
        const sa = field(bv, "stereoAtoms");
        const cis_trans = std.mem.eql(u8, stereo, "cis") or std.mem.eql(u8, stereo, "trans");
        if (sa == null and cis_trans) return fail(options, index, "bond stereo provided without stereoAtoms");
        // Atropisomer marks refer to the lowest-numbered neighbour of each
        // end, as RDKit's `STEREOATROPCW` / `STEREOATROPCCW` do.
        if (std.mem.startsWith(u8, stereo, "atrop_")) {
            const rd: mol_mod.AtropStereo = if (std.mem.eql(u8, stereo, "atrop_cw")) .cw else .ccw;
            m.bonds.items[bi].atrop = atrop.fromRdkit(&m, @intCast(bi), rd);
            continue;
        }
        if (sa == null or !cis_trans) continue;
        if (sa.? != .array or sa.?.array.items.len != 2) return fail(options, index, "stereoAtoms must be a pair");
        var r0: i64 = asInt(sa.?.array.items[0]) orelse return fail(options, index, "bad stereo atom");
        var r1: i64 = asInt(sa.?.array.items[1]) orelse return fail(options, index, "bad stereo atom");
        if (r0 < 0 or r1 < 0 or r0 >= n_atoms or r1 >= n_atoms) return fail(options, index, "stereo atom out of range");
        const bond = &m.bonds.items[bi];
        // The first reference belongs to the begin atom; accept them the
        // other way round.
        if (m.bondBetween(bond.begin, @intCast(r0)) == null and m.bondBetween(bond.end, @intCast(r0)) != null) {
            const t = r0;
            r0 = r1;
            r1 = t;
        }
        if (m.bondBetween(bond.begin, @intCast(r0)) == null or m.bondBetween(bond.end, @intCast(r1)) == null) continue;
        // A reference must be a neighbour other than the bond's other end.
        if (r0 == bond.end or r1 == bond.begin) continue;
        bond.stereo = if (std.mem.eql(u8, stereo, "cis")) .cis else .trans;
        bond.stereo_atoms = .{ @intCast(r0), @intCast(r1) };
    }

    if (field(mv, "stereoGroups")) |groups| {
        if (groups != .array) return fail(options, index, "stereoGroups is not an array");
        for (groups.array.items) |gv| {
            const ty = field(gv, "type") orelse return fail(options, index, "stereo group without a type");
            const kind: mol_mod.StereoGroupKind = if (ty == .string and std.mem.eql(u8, ty.string, "abs"))
                .absolute
            else if (ty == .string and std.mem.eql(u8, ty.string, "and"))
                .@"and"
            else if (ty == .string and std.mem.eql(u8, ty.string, "or"))
                .@"or"
            else
                return fail(options, index, "bad stereo group type");
            const atoms_f = field(gv, "atoms");
            if (atoms_f == null and field(gv, "bonds") == null) return fail(options, index, "stereo group without atoms or bonds");
            var members: std.ArrayList(AtomIdx) = .empty;
            defer members.deinit(allocator);
            if (atoms_f) |af| {
                if (af != .array) return fail(options, index, "stereo group atoms must be an array");
                for (af.array.items) |x| {
                    const a = asInt(x) orelse return fail(options, index, "bad stereo group atom");
                    if (a < 0 or a >= n_atoms) return fail(options, index, "stereo group atom out of range");
                    const atom: AtomIdx = @intCast(a);
                    if (m.stereoGroupOf(atom) != null or std.mem.indexOfScalar(AtomIdx, members.items, atom) != null) {
                        return fail(options, index, "atom in more than one stereo group");
                    }
                    try members.append(allocator, atom);
                }
            }
            if (members.items.len == 0) continue;
            const id: i64 = if (kind == .absolute) 0 else (if (field(gv, "id")) |x| (asInt(x) orelse 0) else 0);
            try m.addStereoGroup(kind, @intCast(@max(id, 0)), members.items);
        }
    }

    // The first conformer, if any.
    var coords: ?[]Coord = null;
    defer if (coords) |c| allocator.free(c);
    var coords_3d = false;
    if (field(mv, "conformers")) |confs| {
        if (confs != .array) return fail(options, index, "conformers is not an array");
        if (confs.array.items.len > 0) {
            const cv = confs.array.items[0];
            const dim = asInt(field(cv, "dim") orelse return fail(options, index, "no conformer dimension")) orelse 0;
            if (dim != 2 and dim != 3) return fail(options, index, "conformer dimension is not 2 or 3");
            coords_3d = dim == 3;
            const cs = field(cv, "coords") orelse return fail(options, index, "no conformer coords");
            if (cs != .array or cs.array.items.len != m.numAtoms()) {
                return fail(options, index, "conformer does not contain coordinates for all atoms");
            }
            const out = try allocator.alloc(Coord, cs.array.items.len);
            errdefer allocator.free(out);
            for (cs.array.items, out) |pv, *c| {
                if (pv != .array or pv.array.items.len != dim) return fail(options, index, "coordinate contains the wrong number of values");
                const items = pv.array.items;
                c.* = .{
                    asFloat(items[0]) orelse return fail(options, index, "bad coordinate"),
                    asFloat(items[1]) orelse return fail(options, index, "bad coordinate"),
                    if (dim == 3) (asFloat(items[2]) orelse return fail(options, index, "bad coordinate")) else 0,
                };
                for (c.*) |x| if (!std.math.isFinite(x)) return fail(options, index, "coordinate is not finite");
            }
            coords = out;
        }
    }

    // Perception: hydrogen atoms fold into counts, so coordinates follow
    // the atoms that stay.
    const origin = try allocator.alloc(AtomIdx, m.numAtoms());
    defer allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    if (options.sanitize) {
        var bad_atom: ?AtomIdx = null;
        var message: []const u8 = "";
        builder.perceive(allocator, &m, .{ .origin = origin, .atom = &bad_atom, .message = &message }) catch |err| {
            if (options.diagnostic) |d| d.* = .{ .molecule = index, .message = message };
            return err;
        };
        // `origin` was shortened in step with the atoms; its tail is junk.
    } else {
        valence.update(&m, false, null) catch {};
    }
    if (coords) |c| {
        const kept = try allocator.alloc(Coord, m.numAtoms());
        defer allocator.free(kept);
        for (kept, 0..) |*k, i| k.* = c[origin[i]];
        try m.setCoords(kept, coords_3d);
    }

    var name: ?[]u8 = null;
    if (field(mv, "name")) |nv| {
        if (nv == .string) name = try allocator.dupe(u8, nv.string);
    }
    return .{ .mol = m, .name = name };
}

// -- writing ------------------------------------------------------------------

pub const WriteOptions = struct {
    /// Write RDKit's extensions (`rdkitjson` header, the aromatic atoms and
    /// bonds). Without them the document is plain commonchem; bond orders
    /// beyond 3 are then written as 0, as RDKit does.
    rdkit_extensions: bool = true,
    /// Written as the `toolkitVersion` of the extension.
    toolkit_version: []const u8 = "zchem",
};

pub const WriteError = Allocator.Error || Io.Writer.Error;

/// Writes a document of molecules one at a time: `begin`, `add` for each,
/// `end`.
pub const Writer = struct {
    out: *Io.Writer,
    options: WriteOptions = .{},
    count: usize = 0,

    pub fn begin(self: *Writer) Io.Writer.Error!void {
        const out = self.out;
        if (self.options.rdkit_extensions) {
            try out.print("{{\"rdkitjson\":{{\"version\":{d}}}", .{rdkitjson_version});
        } else {
            try out.print("{{\"commonchem\":{{\"version\":{d}}}", .{commonchem_version});
        }
        try out.writeAll(",\"defaults\":{\"atom\":{\"z\":6,\"impHs\":0,\"chg\":0,\"nRad\":0,\"isotope\":0,\"stereo\":\"unspecified\"}," ++
            "\"bond\":{\"bo\":1,\"stereo\":\"unspecified\"}},\"molecules\":[");
    }

    pub fn add(self: *Writer, allocator: Allocator, mol: *const Mol, name: ?[]const u8) WriteError!void {
        if (self.count > 0) try self.out.writeByte(',');
        self.count += 1;
        try writeMolecule(allocator, self.out, mol, name, self.options);
    }

    pub fn end(self: *Writer) Io.Writer.Error!void {
        try self.out.writeAll("]}");
    }
};

/// A whole document.
pub fn write(allocator: Allocator, out: *Io.Writer, entries: []const Entry, options: WriteOptions) WriteError!void {
    var w: Writer = .{ .out = out, .options = options };
    try w.begin();
    for (entries) |e| try w.add(allocator, &e.mol, e.name);
    try w.end();
}

fn writeString(out: *Io.Writer, text: []const u8) Io.Writer.Error!void {
    try out.writeByte('"');
    for (text) |c| switch (c) {
        '"' => try out.writeAll("\\\""),
        '\\' => try out.writeAll("\\\\"),
        '\n' => try out.writeAll("\\n"),
        '\r' => try out.writeAll("\\r"),
        '\t' => try out.writeAll("\\t"),
        0...8, 11, 12, 14...31 => try out.print("\\u{x:0>4}", .{c}),
        else => try out.writeByte(c),
    };
    try out.writeByte('"');
}

fn writeFloat(out: *Io.Writer, x: f64) Io.Writer.Error!void {
    if (!std.math.isFinite(x)) return out.writeAll("0.0");
    // RDKit's reader wants a JSON number that is a double: `1.0`, not `1`.
    if (@floor(x) == x and @abs(x) < 1e15) return out.print("{d}.0", .{x});
    try out.print("{d}", .{x});
}

fn writeMolecule(allocator: Allocator, out: *Io.Writer, mol: *const Mol, name: ?[]const u8, options: WriteOptions) WriteError!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Bond orders come from the Kekule form.
    var kekule = try mol.clone(arena);
    valence.update(&kekule, false, null) catch {};
    var has_aromatic = false;
    for (kekule.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        const info = try kekule.ringInfo();
        kekulize.kekulize(arena, &kekule, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // Aromatic bonds that no Kekule form fits keep order 0.
            error.CannotKekulize, error.AromaticOutsideRing => kekule = try mol.clone(arena),
        };
    }

    try out.writeByte('{');
    if (name) |n| {
        try out.writeAll("\"name\":");
        try writeString(out, n);
        try out.writeByte(',');
    }

    try out.writeAll("\"atoms\":[");
    for (mol.atoms.items, 0..) |a, i| {
        if (i > 0) try out.writeByte(',');
        try out.writeByte('{');
        var first = true;
        const Sep = struct {
            fn sep(o: *Io.Writer, f: *bool) Io.Writer.Error!void {
                if (!f.*) try o.writeByte(',');
                f.* = false;
            }
        };
        if (a.atomic_num != 6) {
            try Sep.sep(out, &first);
            try out.print("\"z\":{d}", .{a.atomic_num});
        }
        if (a.totalHs() != 0) {
            try Sep.sep(out, &first);
            try out.print("\"impHs\":{d}", .{a.totalHs()});
        }
        if (a.formal_charge != 0) {
            try Sep.sep(out, &first);
            try out.print("\"chg\":{d}", .{a.formal_charge});
        }
        if (a.isotope != 0) {
            try Sep.sep(out, &first);
            try out.print("\"isotope\":{d}", .{a.isotope});
        }
        if (a.radical_electrons != 0) {
            try Sep.sep(out, &first);
            try out.print("\"nRad\":{d}", .{a.radical_electrons});
        }
        if (a.chiral_tag != .none) {
            try Sep.sep(out, &first);
            try out.print("\"stereo\":\"{s}\"", .{if (a.chiral_tag == .cw) "cw" else "ccw"});
        }
        try out.writeByte('}');
    }
    try out.writeAll("],\"bonds\":[");
    for (mol.bonds.items, 0..) |b, i| {
        if (i > 0) try out.writeByte(',');
        const k = kekule.bonds.items[i];
        var bo: u8 = switch (k.order) {
            .zero => 0,
            .single => 1,
            .double => 2,
            .triple => 3,
            .quadruple => 4,
            .aromatic => 0,
            .dative => 17,
        };
        if (!options.rdkit_extensions and bo > 3) bo = 0;
        try out.writeByte('{');
        if (bo != 1) try out.print("\"bo\":{d},", .{bo});
        try out.print("\"atoms\":[{d},{d}]", .{ b.begin, b.end });
        if (b.stereo != .none) {
            try out.print(",\"stereo\":\"{s}\",\"stereoAtoms\":[{d},{d}]", .{
                if (b.stereo == .cis) "cis" else "trans",
                b.stereo_atoms[0],
                b.stereo_atoms[1],
            });
        } else if (b.atrop != .none) {
            // RDKit's convention: relative to the lowest-numbered
            // neighbours, no reference atoms written.
            const rd = atrop.relativeToOrder(mol, @intCast(i), IdentityOrder{});
            try out.print(",\"stereo\":\"{s}\"", .{if (rd == .cw) "atrop_cw" else "atrop_ccw"});
        }
        try out.writeByte('}');
    }
    try out.writeByte(']');

    if (options.rdkit_extensions and mol.stereo_groups.items.len != 0) {
        try out.writeAll(",\"stereoGroups\":[");
        var counts: [3]u32 = @splat(0);
        for (mol.stereo_groups.items, 0..) |g, i| {
            if (i > 0) try out.writeByte(',');
            const kind_name = switch (g.kind) {
                .absolute => "abs",
                .@"and" => "and",
                .@"or" => "or",
            };
            try out.print("{{\"type\":\"{s}\"", .{kind_name});
            if (g.kind != .absolute) {
                const slot = @backingInt(g.kind);
                counts[slot] += 1;
                try out.print(",\"id\":{d}", .{if (g.id != 0) g.id else counts[slot]});
            }
            try out.writeAll(",\"atoms\":[");
            for (g.atoms, 0..) |a, j| {
                if (j > 0) try out.writeByte(',');
                try out.print("{d}", .{a});
            }
            try out.writeAll("]}");
        }
        try out.writeByte(']');
    }

    if (mol.coords) |coords| {
        try out.print(",\"conformers\":[{{\"dim\":{d},\"coords\":[", .{@as(u8, if (mol.coords_3d) 3 else 2)});
        for (coords, 0..) |c, i| {
            if (i > 0) try out.writeByte(',');
            try out.writeByte('[');
            try writeFloat(out, c[0]);
            try out.writeByte(',');
            try writeFloat(out, c[1]);
            if (mol.coords_3d) {
                try out.writeByte(',');
                try writeFloat(out, c[2]);
            }
            try out.writeByte(']');
        }
        try out.writeAll("]}]");
    }

    if (options.rdkit_extensions) {
        try out.writeAll(",\"extensions\":[{\"name\":\"rdkitRepresentation\"");
        try out.print(",\"formatVersion\":{d},\"toolkitVersion\":", .{representation_version});
        try writeString(out, options.toolkit_version);
        var any_atom = false;
        for (mol.atoms.items) |a| any_atom = any_atom or a.is_aromatic;
        if (any_atom) {
            try out.writeAll(",\"aromaticAtoms\":[");
            var first = true;
            for (mol.atoms.items, 0..) |a, i| {
                if (!a.is_aromatic) continue;
                if (!first) try out.writeByte(',');
                first = false;
                try out.print("{d}", .{i});
            }
            try out.writeAll("],\"aromaticBonds\":[");
            first = true;
            for (mol.bonds.items, 0..) |b, i| {
                if (!(b.is_aromatic or b.order == .aromatic)) continue;
                if (!first) try out.writeByte(',');
                first = false;
                try out.print("{d}", .{i});
            }
            try out.writeByte(']');
        }
        try out.writeAll("}]");
    }
    try out.writeByte('}');
}

/// Atom positions for `atrop.relativeToOrder`: the atom indices.
const IdentityOrder = struct {
    pub fn of(_: IdentityOrder, x: mol_mod.AtomIdx) mol_mod.AtomIdx {
        return x;
    }
};

const testing = std.testing;

fn roundTrip(smiles: []const u8, options: WriteOptions) !void {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var buf: Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    var w: Writer = .{ .out = &buf.writer, .options = options };
    try w.begin();
    try w.add(testing.allocator, &m, "mol1");
    try w.end();

    var doc = try parse(testing.allocator, buf.written(), .{});
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 1), doc.entries.len);
    try testing.expectEqualStrings("mol1", doc.entries[0].name.?);
    const a = try root.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(a);
    const b = try root.writeSmiles(testing.allocator, &doc.entries[0].mol, .{});
    defer testing.allocator.free(b);
    try testing.expectEqualStrings(a, b);
}

test "round trip through JSON" {
    const smis = [_][]const u8{
        "CC(=O)Nc1ccc(O)cc1",
        "C[C@H](N)C(=O)[O-]",
        "C/C=C/C(=O)O",
        "C/C=C\\C",
        "[13CH3][NH3+]",
        "c1cc[nH]c1",
        "[CH3]",
        "C[S@](=O)c1ccccc1",
        "O=C1c2ccccc2C(=O)c2ccccc12",
        "[Na+].[Cl-]",
        "C1CC1.CC",
    };
    for (smis) |s| {
        try roundTrip(s, .{});
        try roundTrip(s, .{ .rdkit_extensions = false });
    }
}

test "enhanced stereo groups and defaults" {
    const text =
        \\{"commonchem":{"version":10},"defaults":{"atom":{"z":6,"impHs":0,"chg":0},"bond":{"bo":1}},
        \\ "molecules":[{"atoms":[{"impHs":3},{"impHs":1,"stereo":"ccw"},{"z":8,"impHs":1},{"impHs":2},{"impHs":3}],
        \\ "bonds":[{"atoms":[0,1]},{"atoms":[1,2]},{"atoms":[1,3]},{"atoms":[3,4]}],
        \\ "stereoGroups":[{"type":"and","id":1,"atoms":[1]}]}]}
    ;
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    const m = &doc.entries[0].mol;
    try testing.expectEqual(@as(u32, 5), m.numAtoms());
    try testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
    try testing.expectEqual(mol_mod.StereoGroupKind.@"and", m.stereo_groups.items[0].kind);
}

test "coordinates survive, also past removed hydrogens" {
    const text =
        \\{"rdkitjson":{"version":12},"defaults":{"atom":{"z":6,"impHs":0,"chg":0,"nRad":0,"isotope":0,"stereo":"unspecified"},"bond":{"bo":1,"stereo":"unspecified"}},
        \\ "molecules":[{"atoms":[{"z":1},{"z":8,"impHs":1},{"impHs":2}],
        \\ "bonds":[{"atoms":[0,2]},{"atoms":[1,2]}],
        \\ "conformers":[{"dim":3,"coords":[[9,9,9],[1,2,3],[4,5,6]]}]}]}
    ;
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    const m = &doc.entries[0].mol;
    try testing.expectEqual(@as(u32, 2), m.numAtoms());
    try testing.expect(m.coords_3d);
    try testing.expectEqual(@as(f64, 1), m.coords.?[0][0]);
    try testing.expectEqual(@as(f64, 4), m.coords.?[1][0]);
}

test "malformed documents are refused" {
    try testing.expectError(error.InvalidJson, parse(testing.allocator, "{", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator, "{}", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator, "{\"commonchem\":{\"version\":9},\"molecules\":[]}", .{}));
    try testing.expectError(error.BadFormat, parse(testing.allocator,
        \\{"commonchem":{"version":10},"molecules":[{"atoms":[{"z":6}],"bonds":[{"atoms":[0,5]}]}]}
    , .{}));
}

test "atropisomer marks, in RDKit's convention" {
    const root = @import("root.zig");
    const a = testing.allocator;
    for ([_][]const u8{ "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", "CC(=O)N(CC)c1c(C)cccc1Cl |wD:6.6|", "Cc1cccc(Cl)c1-c1c(Br)cccc1I |wU:7.7|" }) |smiles| {
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        var buf: Io.Writer.Allocating = .init(a);
        defer buf.deinit();
        var w: Writer = .{ .out = &buf.writer };
        try w.begin();
        try w.add(a, &m, "mol1");
        try w.end();
        try testing.expect(std.mem.indexOf(u8, buf.written(), "\"stereo\":\"atrop_c") != null);
        var doc = try parse(a, buf.written(), .{});
        defer doc.deinit();
        const want = try root.writeSmiles(a, &m, .{ .cx = true });
        defer a.free(want);
        const got = try root.writeSmiles(a, &doc.entries[0].mol, .{ .cx = true });
        defer a.free(got);
        try testing.expectEqualStrings(want, got);
    }
    // RDKit 2026.09.2's `MolToJSON` of the first anilide above
    // (`atrop_cw`, relative to the lowest-numbered neighbours).
    const text =
        \\{"rdkitjson":{"version":12},"defaults":{"atom":{"z":6,"impHs":0,"chg":0,"nRad":0,"isotope":0,"stereo":"unspecified"},"bond":{"bo":1,"stereo":"unspecified"}},
        \\"molecules":[{"atoms":[{"impHs":3},{},{"z":8},{"z":7},{"impHs":2},{"impHs":3},{},{},{"impHs":3},{"impHs":1},{"impHs":1},{"impHs":1},{},{"z":17}],
        \\"bonds":[{"atoms":[0,1]},{"bo":2,"atoms":[1,2]},{"atoms":[1,3]},{"atoms":[3,4]},{"atoms":[4,5]},{"atoms":[3,6],"stereo":"atrop_cw"},{"atoms":[6,7]},{"atoms":[7,8]},{"bo":2,"atoms":[7,9]},{"atoms":[9,10]},{"bo":2,"atoms":[10,11]},{"atoms":[11,12]},{"atoms":[12,13]},{"bo":2,"atoms":[12,6]}]}]}
    ;
    var doc = try parse(a, text, .{});
    defer doc.deinit();
    var m = try root.parseSmiles(a, "CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", .{});
    defer m.deinit();
    const want = try root.writeSmiles(a, &m, .{ .cx = true });
    defer a.free(want);
    const got = try root.writeSmiles(a, &doc.entries[0].mol, .{ .cx = true });
    defer a.free(got);
    try testing.expectEqualStrings(want, got);
}

test "a stereo group atom may be in one group only, once" {
    // Audit: repeated or shared atoms reached the SD writer, which panicked.
    const head =
        \\{"commonchem":{"version":10},"defaults":{"atom":{"z":6,"impHs":0,"chg":0},"bond":{"bo":1}},
        \\ "molecules":[{"atoms":[{"impHs":3},{"impHs":0,"stereo":"cw"},{"z":9},{"z":17},{"z":35}],
        \\ "bonds":[{"atoms":[0,1]},{"atoms":[1,2]},{"atoms":[1,3]},{"atoms":[1,4]}],
    ;
    var diag: Diagnostic = .{};
    try testing.expectError(error.BadFormat, parse(testing.allocator, head ++
        \\ "stereoGroups":[{"type":"or","id":1,"atoms":[1,1]}]}]}
    , .{ .diagnostic = &diag }));
    try testing.expectEqualStrings("atom in more than one stereo group", diag.message);
    try testing.expectError(error.BadFormat, parse(testing.allocator, head ++
        \\ "stereoGroups":[{"type":"or","id":1,"atoms":[1]},{"type":"and","id":1,"atoms":[1]}]}]}
    , .{}));
    var doc = try parse(testing.allocator, head ++
        \\ "stereoGroups":[{"type":"or","id":1,"atoms":[1]}]}]}
    , .{});
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 1), doc.entries[0].mol.stereo_groups.items.len);
}

test "a cis/trans reference that is the other end of the bond is ignored" {
    const text =
        \\{"commonchem":{"version":10},"defaults":{"atom":{"z":6,"impHs":0,"chg":0},"bond":{"bo":1}},
        \\ "molecules":[{"atoms":[{"impHs":1},{"impHs":1},{"z":9},{"z":17}],
        \\ "bonds":[{"atoms":[0,1],"bo":2,"stereo":"cis","stereoAtoms":[1,0]},{"atoms":[0,2]},{"atoms":[1,3]}]}]}
    ;
    var doc = try parse(testing.allocator, text, .{});
    defer doc.deinit();
    const root = @import("root.zig");
    const s = try root.writeSmiles(testing.allocator, &doc.entries[0].mol, .{});
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("FC=CCl", s);
}

test "a molecule that fails is kept as a failure, the others are read" {
    const text =
        \\{"commonchem":{"version":10},"defaults":{"atom":{"z":6,"impHs":0,"chg":0},"bond":{"bo":1}},
        \\ "molecules":[{"name":"ok","atoms":[{"impHs":4}],"bonds":[]},{"name":"bad","atoms":[{"impHs":5}],"bonds":[]},
        \\ {"atoms":[{"z":"x"}],"bonds":[]},{"name":"ok2","atoms":[{"impHs":4}],"bonds":[]}]}
    ;
    try testing.expectError(error.InvalidValence, parse(testing.allocator, text, .{}));
    var doc = try parse(testing.allocator, text, .{ .keep_failures = true });
    defer doc.deinit();
    try testing.expectEqual(@as(usize, 4), doc.entries.len);
    try testing.expect(doc.entries[0].failure == null);
    try testing.expectEqual(error.InvalidValence, doc.entries[1].failure.?.err);
    try testing.expectEqualStrings("bad", doc.entries[1].name.?);
    try testing.expectEqual(error.BadFormat, doc.entries[2].failure.?.err);
    try testing.expectEqualStrings("ok2", doc.entries[3].name.?);
    try testing.expectEqual(@as(u32, 1), doc.entries[3].mol.numAtoms());
}
