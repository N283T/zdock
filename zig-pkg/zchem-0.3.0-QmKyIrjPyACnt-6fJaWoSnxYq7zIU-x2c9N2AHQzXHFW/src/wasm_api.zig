//! WebAssembly interface (`zig build wasm`): `zchem.wasm`, built for
//! `wasm32-freestanding` and wrapped by `web/zchem.js`.
//!
//! The ABI is plain integers into linear memory:
//!
//! * `zchem_alloc(n)` / `zchem_free(ptr, n)` hand out buffers for the host's
//!   input text and options.
//! * Molecules and queries are handles (pointers); `zchem_mol_free` and
//!   `zchem_query_free` release them. A function that makes a new molecule
//!   returns its handle, or 0 with the message in `zchem_error_*`.
//! * A function with a text, JSON or binary result writes it into one shared
//!   result buffer and returns its length (-1 on failure, message in
//!   `zchem_error_*`). The host copies it out through `zchem_result_ptr` and
//!   `zchem_result_len` before the next call, which replaces it.
//! * Options are a blob of NUL-terminated `key`, `value` pairs
//!   (`width\x00300\x00legend\x00caffeine\x00`).
//!
//! Everything is single-threaded. Models compiled from tables (Crippen, QED,
//! the SMARTS-based descriptors, the standardizer) are built on first use and
//! kept. The build options of `build.zig` pick what goes in: `full` (the
//! default) adds the 217 RDKit descriptors, fingerprints, standardization,
//! 3D embedding and force fields to the small core (parsing, writers, SVG,
//! substructure search, the basic descriptors); `mordred` adds mordred's
//! 2D descriptors.

const std = @import("std");
const build_options = @import("wasm_options");
const zchem = @import("root.zig");

const Allocator = std.mem.Allocator;
const Mol = zchem.Mol;
const Query = zchem.Query;
const fp = zchem.fingerprint;

const full = build_options.full;
const with_mordred = build_options.mordred;
const with_inchi = build_options.inchi;

const gpa = std.heap.wasm_allocator;

/// What this build can do; bit values are part of the interface.
const feature_full: u32 = 1;
const feature_mordred: u32 = 2;
const feature_inchi: u32 = 4;

// ---------------------------------------------------------------------------
// Result and error buffers.

var result: std.ArrayList(u8) = .empty;
var error_buf: [512]u8 = undefined;
var error_len: usize = 0;
var last_energy: f64 = std.math.nan(f64);
var last_flag: u32 = 0;

fn setError(comptime fmt: []const u8, args: anytype) void {
    const text = std.fmt.bufPrint(&error_buf, fmt, args) catch error_buf[0..];
    error_len = text.len;
}

fn clearError() void {
    error_len = 0;
}

fn oom() void {
    setError("out of memory", .{});
}

fn unavailable(what: []const u8) void {
    setError("{s} is not part of this build of zchem.wasm", .{what});
}

fn inputError(err: anyerror, what: []const u8, diag: zchem.Diagnostic) void {
    if (err == error.OutOfMemory) return oom();
    const message = if (diag.message.len != 0) diag.message else @errorName(err);
    if (diag.pos) |pos| {
        setError("invalid {s}: {s} (position {d})", .{ what, message, pos + 1 });
    } else if (diag.line) |line| {
        setError("invalid {s}: {s} (line {d})", .{ what, message, line });
    } else if (diag.atom) |atom| {
        setError("invalid {s}: {s} (atom {d})", .{ what, message, atom + 1 });
    } else {
        setError("invalid {s}: {s}", .{ what, message });
    }
}

/// Finishes a call that filled `result`: its length, or -1.
fn done() i32 {
    return @intCast(result.items.len);
}

fn fail(comptime T: type) T {
    return switch (@typeInfo(T)) {
        .int => -1,
        .optional => null,
        .float => std.math.nan(f64),
        else => unreachable,
    };
}

fn resetResult() void {
    clearError();
    result.clearRetainingCapacity();
}

fn put(text: []const u8) Allocator.Error!void {
    try result.appendSlice(gpa, text);
}

fn print(comptime fmt: []const u8, args: anytype) Allocator.Error!void {
    try result.print(gpa, fmt, args);
}

/// Sets the result to `text` and returns its length.
fn textResult(text: []const u8) i32 {
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// Memory and buffers.

export fn zchem_alloc(n: usize) ?[*]u8 {
    const slice = gpa.alloc(u8, @max(n, 1)) catch return null;
    return slice.ptr;
}

export fn zchem_free(ptr: ?[*]u8, n: usize) void {
    const p = ptr orelse return;
    gpa.free(p[0..@max(n, 1)]);
}

export fn zchem_result_ptr() [*]const u8 {
    return result.items.ptr;
}

export fn zchem_result_len() usize {
    return result.items.len;
}

export fn zchem_error_ptr() [*]const u8 {
    return &error_buf;
}

export fn zchem_error_len() usize {
    return error_len;
}

/// Bit set of `feature_*`.
export fn zchem_features() u32 {
    return (if (full) feature_full else 0) | (if (with_mordred) feature_mordred else 0) | (if (with_inchi) feature_inchi else 0);
}

/// The energy of the last force-field call (NaN when there is none).
export fn zchem_last_energy() f64 {
    return last_energy;
}

/// Set by the last `zchem_mol_tautomers`: the enumeration hit a limit.
export fn zchem_last_flag() u32 {
    return last_flag;
}

// ---------------------------------------------------------------------------
// Options blob.

/// Set by `Opts.int` and `Opts.float` when a value is there but is not a
/// number of the type (the message is set too); `opts` clears it. A call
/// checks it once it has read its options, so that a bad value fails the
/// call instead of falling back to the default.
var bad_option = false;

const Opts = struct {
    blob: []const u8,

    fn invalid(key: []const u8, v: []const u8) void {
        if (!bad_option) setError("invalid value for option {s}: '{s}'", .{ key, v });
        bad_option = true;
    }

    fn get(self: Opts, key: []const u8) ?[]const u8 {
        var it = std.mem.splitScalar(u8, self.blob, 0);
        while (it.next()) |k| {
            const v = it.next() orelse return null;
            if (std.mem.eql(u8, k, key)) return v;
        }
        return null;
    }

    fn flag(self: Opts, key: []const u8) bool {
        const v = self.get(key) orelse return false;
        return !(v.len == 0 or std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "false"));
    }

    fn float(self: Opts, key: []const u8) ?f64 {
        const v = self.get(key) orelse return null;
        return std.fmt.parseFloat(f64, v) catch {
            invalid(key, v);
            return null;
        };
    }

    fn int(self: Opts, comptime T: type, key: []const u8) ?T {
        const v = self.get(key) orelse return null;
        return std.fmt.parseInt(T, v, 10) catch {
            invalid(key, v);
            return null;
        };
    }
};

fn opts(ptr: ?[*]const u8, len: usize) Opts {
    bad_option = false;
    return .{ .blob = if (ptr) |p| p[0..len] else "" };
}

// ---------------------------------------------------------------------------
// JSON helpers.

fn jsonString(text: []const u8) Allocator.Error!void {
    try result.append(gpa, '"');
    for (text) |c| switch (c) {
        '"' => try put("\\\""),
        '\\' => try put("\\\\"),
        '\n' => try put("\\n"),
        '\r' => try put("\\r"),
        '\t' => try put("\\t"),
        0...8, 11, 12, 14...31 => try print("\\u{x:0>4}", .{c}),
        else => try result.append(gpa, c),
    };
    try result.append(gpa, '"');
}

/// A number the way `Number()` reads it back; NaN and infinity are `null`.
fn jsonNumber(x: f64) Allocator.Error!void {
    if (std.math.isNan(x) or std.math.isInf(x)) return put("null");
    try print("{d}", .{x});
}

fn jsonKey(first: *bool, key: []const u8) Allocator.Error!void {
    if (!first.*) try result.append(gpa, ',');
    first.* = false;
    try jsonString(key);
    try result.append(gpa, ':');
}

// ---------------------------------------------------------------------------
// Compiled models, built on first use.

fn Lazy(comptime T: type) type {
    return struct {
        value: ?T = null,

        fn get(self: *@This()) Allocator.Error!*const T {
            if (self.value == null) self.value = try T.init(gpa);
            return &self.value.?;
        }
    };
}

var crippen_model: Lazy(zchem.crippen.Model) = .{};
var qed_model: Lazy(zchem.qed.Model) = .{};
var rdkit_calculator: Lazy(zchem.rdkit_descriptors.Calculator) = .{};
var pattern_generator: Lazy(fp.pattern.Generator) = .{};
var maccs_generator: Lazy(fp.maccs.Generator) = .{};
var feature_patterns: Lazy(fp.feature.Patterns) = .{};
var uncharger: Lazy(zchem.standardize.Uncharger) = .{};
var normalizer: Lazy(zchem.standardize.Normalizer) = .{};
var mordred_calculator: Lazy(zchem.mordred.Calculator) = .{};

const Pipeline = struct {
    standardizer: zchem.standardize.Standardizer,
    remover: zchem.standardize.FragmentRemover,

    fn init(allocator: Allocator) !Pipeline {
        var standardizer = try zchem.standardize.Standardizer.init(allocator, .{});
        errdefer standardizer.deinit();
        return .{ .standardizer = standardizer, .remover = try zchem.standardize.FragmentRemover.init(allocator, .{}) };
    }
};
var pipeline: Lazy(Pipeline) = .{};

// ---------------------------------------------------------------------------
// Molecules.

/// A data field of an SD file record.
const Prop = struct { name: []u8, value: []u8 };

/// The name and data fields of a molecule (what an SD file record carries),
/// kept beside the molecule by its handle: only molecules that have some are
/// in `metas`, and `zchem_mol_free` drops the entry.
const Meta = struct {
    name: ?[]u8 = null,
    props: std.ArrayList(Prop) = .empty,

    fn clearProps(self: *Meta) void {
        for (self.props.items) |p| {
            gpa.free(p.name);
            gpa.free(p.value);
        }
        self.props.clearRetainingCapacity();
    }

    fn deinit(self: *Meta) void {
        if (self.name) |n| gpa.free(n);
        self.clearProps();
        self.props.deinit(gpa);
    }

    fn setName(self: *Meta, name: []const u8) Allocator.Error!void {
        const copy = try gpa.dupe(u8, name);
        if (self.name) |old| gpa.free(old);
        self.name = copy;
    }

    /// Replaces the value of the field called `key`, or adds the field.
    fn setProp(self: *Meta, key: []const u8, value: []const u8) Allocator.Error!void {
        const v = try gpa.dupe(u8, value);
        errdefer gpa.free(v);
        for (self.props.items) |*p| {
            if (std.mem.eql(u8, p.name, key)) {
                gpa.free(p.value);
                p.value = v;
                return;
            }
        }
        const k = try gpa.dupe(u8, key);
        errdefer gpa.free(k);
        try self.props.append(gpa, .{ .name = k, .value = v });
    }
};

var metas: std.AutoHashMapUnmanaged(*const Mol, Meta) = .empty;

/// The entry of `handle` in `metas`, made when there is none.
fn metaOf(handle: *const Mol) Allocator.Error!*Meta {
    const entry = try metas.getOrPut(gpa, handle);
    if (!entry.found_existing) entry.value_ptr.* = .{};
    return entry.value_ptr;
}

/// A name or field name must stay on one line, a field name inside `> <...>`.
fn plainText(text: []const u8, what: []const u8, extra: []const u8) bool {
    if (std.mem.indexOfAny(u8, text, "\r\n") != null or std.mem.indexOfAny(u8, text, extra) != null) {
        setError("a {s} cannot contain a line break{s}", .{ what, if (extra.len > 0) " or '>'" else "" });
        return false;
    }
    return true;
}

fn failOom() i32 {
    oom();
    return -1;
}

/// The molecule whose handle `storeMols` stored last.
fn lastStored() *Mol {
    const addr = std.mem.readInt(u32, result.items[result.items.len - 4 ..][0..4], .little);
    return @ptrFromInt(addr);
}

fn wrapMol(mol: Mol) ?*Mol {
    const handle = gpa.create(Mol) catch {
        var m = mol;
        m.deinit();
        oom();
        return null;
    };
    handle.* = mol;
    return handle;
}

/// Flags: 1 reads the SMILES as RDKit writes it (lone-pair centres with a
/// ring-closure digit), 2 skips sanitization, 4 reads leniently (what the
/// checks reject is kept and marked; `ParseOptions.lenient`).
export fn zchem_mol_from_smiles(text: [*]const u8, len: usize, flags: u32) ?*Mol {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseSmiles(gpa, text[0..len], .{
        .diagnostic = &diag,
        .smiles_dialect = if (flags & 1 != 0) .rdkit else .opensmiles,
        .sanitize = flags & 2 == 0,
        .lenient = flags & 4 != 0,
    }) catch |err| {
        inputError(err, "SMILES", diag);
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_from_molblock(text: [*]const u8, len: usize, flags: u32) ?*Mol {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseMolfile(gpa, text[0..len], .{ .diagnostic = &diag, .sanitize = flags & 2 == 0, .lenient = flags & 4 != 0 }) catch |err| {
        inputError(err, "Molfile", diag);
        return null;
    };
    return wrapMol(mol);
}

/// A component in the wwPDB Chemical Component Dictionary format, from the
/// text of one data block; flags 4 reads leniently.
export fn zchem_mol_from_ccd(text: [*]const u8, len: usize, flags: u32) ?*Mol {
    clearError();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cdiag: zchem.ccd.Diagnostic = .{};
    const comp = zchem.ccd.parseBlock(arena.allocator(), text[0..len], &cdiag) catch |err| {
        if (err == error.OutOfMemory) {
            oom();
        } else if (cdiag.value.len != 0) {
            setError("invalid component: {s} '{s}'", .{ cdiag.message, cdiag.value });
        } else {
            setError("invalid component: {s}", .{if (cdiag.message.len != 0) cdiag.message else @errorName(err)});
        }
        return null;
    };
    var bdiag: zchem.builder.Diagnostic = .{};
    const mol = comp.toMol(gpa, .{ .lenient = flags & 4 != 0, .diagnostic = &bdiag }) catch |err| {
        if (err == error.OutOfMemory) {
            oom();
        } else if (bdiag.atom) |atom| {
            setError("invalid component: {s} (atom {s})", .{ if (bdiag.message.len != 0) bdiag.message else @errorName(err), comp.atoms[atom].name });
        } else {
            setError("invalid component: {s}", .{if (bdiag.message.len != 0) bdiag.message else @errorName(err)});
        }
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_from_bytes(bytes: [*]const u8, len: usize) ?*Mol {
    clearError();
    const mol = zchem.serialize.read(gpa, bytes[0..len]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidFormat => setError("not a serialized molecule, or one from a newer version", .{}),
            error.Corrupt => setError("serialized molecule is damaged", .{}),
        }
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_clone(handle: *const Mol) ?*Mol {
    clearError();
    const mol = handle.clone(gpa) catch {
        oom();
        return null;
    };
    const copy = wrapMol(mol) orelse return null;
    if (full and metas.contains(handle)) {
        const target = metaOf(copy) catch {
            zchem_mol_free(copy);
            oom();
            return null;
        };
        // `metaOf` may have moved the table: look the source up now.
        const source = metas.getPtr(handle).?;
        copyMeta(target, source) catch {
            zchem_mol_free(copy);
            oom();
            return null;
        };
    }
    return copy;
}

fn copyMeta(target: *Meta, source: *const Meta) Allocator.Error!void {
    if (source.name) |n| try target.setName(n);
    for (source.props.items) |p| try target.setProp(p.name, p.value);
}

export fn zchem_mol_free(handle: ?*Mol) void {
    const h = handle orelse return;
    if (full) {
        if (metas.fetchRemove(h)) |kv| {
            var meta = kv.value;
            meta.deinit();
        }
    }
    h.deinit();
    gpa.destroy(h);
}

export fn zchem_mol_num_atoms(handle: *const Mol) u32 {
    return handle.numAtoms();
}

export fn zchem_mol_num_bonds(handle: *const Mol) u32 {
    return handle.numBonds();
}

/// Flags as in the C interface: 1 not canonical, 2 not isomeric, 4 CXSMILES
/// without coordinates and radicals, 8 CXSMILES with everything.
export fn zchem_mol_to_smiles(handle: *Mol, flags: u32) i32 {
    resetResult();
    const text = zchem.writeSmiles(gpa, handle, .{
        .canonical = flags & 1 == 0,
        .isomeric = flags & 2 == 0,
        .cx = flags & (4 | 8) != 0,
        .cx_fields = if (flags & 8 != 0) .{} else .{ .coords = false, .radicals = false },
    }) catch {
        oom();
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

/// Flags: 1 V3000, 2 do not generate coordinates when there are none.
export fn zchem_mol_to_molblock(handle: *Mol, flags: u32) i32 {
    resetResult();
    const text = zchem.writeMolfile(gpa, handle, .{
        .force_v3000 = flags & 1 != 0,
        .generate_coords = flags & 2 == 0,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            else => setError("molecule cannot be written as a Molfile: {s}", .{@errorName(err)}),
        }
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

export fn zchem_mol_to_bytes(handle: *const Mol) i32 {
    resetResult();
    const bytes = zchem.serialize.write(gpa, handle) catch {
        oom();
        return -1;
    };
    defer gpa.free(bytes);
    return textResult(bytes);
}

/// `[{"atomic_num":6,...}, ...]` for every atom.
export fn zchem_mol_atoms(handle: *const Mol) i32 {
    resetResult();
    writeAtoms(handle) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeAtoms(mol: *const Mol) Allocator.Error!void {
    try result.append(gpa, '[');
    for (mol.atoms.items, 0..) |a, i| {
        if (i > 0) try result.append(gpa, ',');
        try print("{{\"atomic_num\":{d},\"formal_charge\":{d},\"isotope\":{d},\"hydrogens\":{d},\"radical_electrons\":{d},\"is_aromatic\":{},\"degree\":{d},\"atom_map\":{d},\"warnings\":{d}}}", .{
            a.atomic_num,            a.formal_charge,     a.isotope,
            a.totalHs(),             a.radical_electrons, a.is_aromatic,
            mol.degree(@intCast(i)), a.atom_map,          @as(u8, @bitCast(a.warnings)),
        });
    }
    try result.append(gpa, ']');
}

export fn zchem_mol_bonds(handle: *const Mol) i32 {
    resetResult();
    writeBonds(handle) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeBonds(mol: *const Mol) Allocator.Error!void {
    try result.append(gpa, '[');
    for (mol.bonds.items, 0..) |b, i| {
        if (i > 0) try result.append(gpa, ',');
        try print("{{\"begin\":{d},\"end\":{d},\"order\":{d},\"is_aromatic\":{}}}", .{ b.begin, b.end, @backingInt(b.order), b.is_aromatic });
    }
    try result.append(gpa, ']');
}

/// `{"dim":2,"coords":[[x,y,z],...]}`, or `null` without coordinates.
export fn zchem_mol_coords(handle: *const Mol) i32 {
    resetResult();
    writeCoords(handle) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeCoords(mol: *const Mol) Allocator.Error!void {
    const coords = mol.coords orelse return put("null");
    try print("{{\"dim\":{d},\"coords\":[", .{@as(u8, if (mol.coords_3d) 3 else 2)});
    for (coords, 0..) |c, i| {
        if (i > 0) try result.append(gpa, ',');
        try result.append(gpa, '[');
        for (c, 0..) |x, k| {
            if (k > 0) try result.append(gpa, ',');
            try jsonNumber(x);
        }
        try result.append(gpa, ']');
    }
    try put("]}");
}

export fn zchem_mol_compute_2d_coords(handle: *Mol) i32 {
    clearError();
    _ = zchem.compute2DCoords(gpa, handle, .{}) catch {
        oom();
        return -1;
    };
    return 0;
}

export fn zchem_mol_add_hs(handle: *Mol) i32 {
    clearError();
    zchem.hydrogens.addHs(handle) catch {
        oom();
        return -1;
    };
    return 0;
}

fn labelChar(label: zchem.cip.Label) u8 {
    return switch (label) {
        .none => ' ',
        .unknown => '?',
        .R => 'R',
        .S => 'S',
        .r => 'r',
        .s => 's',
        .E => 'E',
        .Z => 'Z',
        .seq_trans => 'e',
        .seq_cis => 'z',
        .M => 'M',
        .P => 'P',
        .m => 'm',
        .p => 'p',
    };
}

/// `{"atoms":{"3":"R"},"bonds":{"4":"E"}}`: the CIP labels that exist.
export fn zchem_mol_cip_labels(handle: *Mol) i32 {
    resetResult();
    var labels = zchem.cip.assign(gpa, handle, .{}) catch {
        oom();
        return -1;
    };
    defer labels.deinit();
    writeLabels(labels) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeLabels(labels: anytype) Allocator.Error!void {
    try put("{\"atoms\":{");
    var first = true;
    for (labels.atoms, 0..) |label, i| {
        const c = labelChar(label);
        if (c == ' ') continue;
        if (!first) try result.append(gpa, ',');
        first = false;
        try print("\"{d}\":\"{c}\"", .{ i, c });
    }
    try put("},\"bonds\":{");
    first = true;
    for (labels.bonds, 0..) |label, i| {
        const c = labelChar(label);
        if (c == ' ') continue;
        if (!first) try result.append(gpa, ',');
        first = false;
        try print("\"{d}\":\"{c}\"", .{ i, c });
    }
    try put("}}");
}

// ---------------------------------------------------------------------------
// SVG.

/// Options (all optional): `width`, `height`, `bond_length`, `padding`,
/// `legend`, `highlight` (SMARTS: every atom of every match),
/// `highlight_atoms` (comma-separated indices), `highlight_color`,
/// `background`, `color`, `no_element_colors`, `atom_indices`,
/// `bond_indices`, `stereo_labels`, `methyl`, `no_maps`, `wavy`.
export fn zchem_mol_to_svg(handle: *Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    const o = opts(opt_ptr, opt_len);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var options: zchem.svg.Options = .{};
    if (o.float("bond_length")) |v| options.bond_length = v;
    if (o.float("padding")) |v| options.padding = v;
    if (o.float("width")) |v| options.width = v;
    if (o.float("height")) |v| options.height = v;
    if (bad_option) return -1;
    // Sizes the CLI would refuse too: a NaN or infinite size makes a broken
    // drawing (and NaN reaches an integer conversion with `wavy`).
    for ([_]struct { []const u8, ?f64, f64 }{
        .{ "bond_length", options.bond_length, 1e4 },
        .{ "padding", options.padding, 1e4 },
        .{ "width", options.width, 1e5 },
        .{ "height", options.height, 1e5 },
    }) |c| {
        const v = c[1] orelse continue;
        const positive = !std.mem.eql(u8, c[0], "padding");
        if (!std.math.isFinite(v) or v < 0 or (positive and v == 0) or v > c[2]) {
            setError("option {s} must be a {s} number up to {d}, not {d}", .{ c[0], if (positive) "positive" else "non-negative", c[2], v });
            return -1;
        }
    }
    if (o.get("legend")) |v| {
        if (v.len > 0) options.legend = v;
    }
    if (o.get("highlight_color")) |v| options.highlight_color = v;
    if (o.get("background")) |v| options.background = v;
    if (o.get("color")) |v| options.color = v;
    if (o.flag("no_element_colors")) {
        options.element_colors = false;
        if (o.get("color") == null) options.color = "currentColor";
    }
    options.atom_indices = o.flag("atom_indices");
    options.bond_indices = o.flag("bond_indices");
    if (o.flag("stereo_labels")) {
        options.stereo_labels = true;
        options.stereo_group_labels = true;
    }
    options.label_terminal_carbons = o.flag("methyl");
    if (o.flag("no_maps")) options.atom_map_numbers = false;
    options.wavy_unspecified = o.flag("wavy");

    if (o.get("highlight")) |pattern| {
        if (pattern.len > 0) {
            var diag: zchem.Diagnostic = .{};
            var query = zchem.parseSmarts(gpa, pattern, .{ .diagnostic = &diag }) catch |err| {
                inputError(err, "SMARTS", diag);
                return -1;
            };
            defer query.deinit();
            const matches = zchem.getSubstructMatches(arena, handle, &query, .{}) catch {
                oom();
                return -1;
            };
            options.highlight_atoms = matches.atoms;
        }
    }
    if (o.get("highlight_atoms")) |list| {
        var atoms: std.ArrayList(zchem.AtomIdx) = .empty;
        var it = std.mem.tokenizeScalar(u8, list, ',');
        while (it.next()) |field| {
            const idx = std.fmt.parseInt(zchem.AtomIdx, field, 10) catch continue;
            if (idx < handle.numAtoms()) atoms.append(arena, idx) catch {
                oom();
                return -1;
            };
        }
        options.highlight_atoms = atoms.items;
    }

    const text = zchem.svg.write(gpa, handle, options) catch {
        oom();
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

// ---------------------------------------------------------------------------
// Descriptors.

/// The basic descriptors as an object, under the column names of
/// `zchem desc`.
export fn zchem_mol_descriptors(handle: *Mol) i32 {
    resetResult();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    basicDescriptors(arena_state.allocator(), handle) catch |err| {
        if (error_len == 0) {
            if (err == error.OutOfMemory) oom() else setError("descriptors failed: {s}", .{@errorName(err)});
        }
        return -1;
    };
    return done();
}

fn basicDescriptors(a: Allocator, m: *Mol) !void {
    const d = try zchem.descriptors.calcAll(a, m);
    const crippen = try crippen_model.get();
    const c = try crippen.calc(a, m);
    const topo = zchem.topological;
    const k = d.ring_kinds;
    var first = true;
    try result.append(gpa, '{');
    inline for (.{
        .{ "mol_weight", d.mol_weight },
        .{ "exact_mass", d.exact_mass },
        .{ "formal_charge", d.formal_charge },
        .{ "heavy_atoms", d.heavy_atoms },
        .{ "heteroatoms", d.heteroatoms },
        .{ "rings", d.rings },
        .{ "aromatic_rings", d.aromatic_rings },
        .{ "rotatable_bonds", d.rotatable_bonds },
        .{ "h_bond_donors", d.h_bond_donors },
        .{ "h_bond_acceptors", d.h_bond_acceptors },
        .{ "lipinski_donors", d.lipinski_donors },
        .{ "lipinski_acceptors", d.lipinski_acceptors },
        .{ "fraction_csp3", d.fraction_csp3 },
        .{ "stereocenters", d.stereocenters },
        .{ "unspecified_stereocenters", d.unspecified_stereocenters },
        .{ "tpsa", d.tpsa },
        .{ "crippen_logp", c.logp },
        .{ "crippen_mr", c.mr },
        .{ "amide_bonds", d.amide_bonds },
        .{ "spiro_atoms", d.spiro_atoms },
        .{ "bridgehead_atoms", d.bridgehead_atoms },
        .{ "saturated_rings", k.saturated },
        .{ "aliphatic_rings", k.aliphatic },
        .{ "aromatic_heterocycles", k.aromatic_heterocycles },
        .{ "aromatic_carbocycles", k.aromatic_carbocycles },
        .{ "saturated_heterocycles", k.saturated_heterocycles },
        .{ "saturated_carbocycles", k.saturated_carbocycles },
        .{ "aliphatic_heterocycles", k.aliphatic_heterocycles },
        .{ "aliphatic_carbocycles", k.aliphatic_carbocycles },
        .{ "heterocycles", k.heterocycles },
        .{ "valence_electrons", d.valence_electrons },
        .{ "radical_electrons", d.radical_electrons },
        .{ "heavy_atom_mol_weight", d.heavy_atom_mol_weight },
    }) |entry| {
        try jsonKey(&first, entry[0]);
        try jsonNumber(num(entry[1]));
    }
    try jsonKey(&first, "formula");
    try jsonString(d.formula);
    try jsonKey(&first, "balaban_j");
    try jsonNumber(try topo.balabanJ(a, m));
    try jsonKey(&first, "bertz_ct");
    try jsonNumber(try topo.bertzCT(a, m));
    try jsonKey(&first, "chi0");
    try jsonNumber(topo.chi0(m));
    try jsonKey(&first, "chi1");
    try jsonNumber(topo.chi1(m));
    inline for (.{ "chi0v", "chi1v", "chi2v", "chi3v", "chi4v" }, 0..) |name, order| {
        try jsonKey(&first, name);
        try jsonNumber(try topo.chiV(a, m, order));
    }
    inline for (.{ "chi0n", "chi1n", "chi2n", "chi3n", "chi4n" }, 0..) |name, order| {
        try jsonKey(&first, name);
        try jsonNumber(try topo.chiN_(a, m, order));
    }
    try jsonKey(&first, "kappa1");
    try jsonNumber(try topo.kappa1(a, m));
    try jsonKey(&first, "kappa2");
    try jsonNumber(try topo.kappa2(a, m));
    try jsonKey(&first, "kappa3");
    try jsonNumber(try topo.kappa3(a, m));
    try jsonKey(&first, "hall_kier_alpha");
    try jsonNumber(try topo.hallKierAlpha(a, m));
    try jsonKey(&first, "qed");
    try jsonNumber(try (try qed_model.get()).calc(a, m, crippen, zchem.qed.weights_mean));
    try jsonKey(&first, "labute_asa");
    try jsonNumber(try zchem.surface.labuteAsa(a, m));
    const vsa = try zchem.surface.vsa(a, m, crippen);
    for (vsa.peoe, 1..) |v, i| {
        try result.append(gpa, ',');
        try print("\"peoe_vsa{d}\":", .{i});
        try jsonNumber(v);
    }
    for (vsa.smr, 1..) |v, i| {
        try result.append(gpa, ',');
        try print("\"smr_vsa{d}\":", .{i});
        try jsonNumber(v);
    }
    for (vsa.slogp, 1..) |v, i| {
        try result.append(gpa, ',');
        try print("\"slogp_vsa{d}\":", .{i});
        try jsonNumber(v);
    }
    try result.append(gpa, '}');
}

fn num(x: anytype) f64 {
    return switch (@typeInfo(@TypeOf(x))) {
        .float, .comptime_float => x,
        else => @floatFromInt(x),
    };
}

/// All 217 descriptors of RDKit's `Descriptors.CalcMolDescriptors` as an
/// object under RDKit's names (`null` where RDKit has none).
export fn zchem_mol_descriptors_rdkit(handle: *Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("the RDKit descriptor list");
        return -1;
    }
    return rdkitDescriptors(handle);
}

fn rdkitDescriptors(handle: *Mol) i32 {
    const calculator = rdkit_calculator.get() catch {
        oom();
        return -1;
    };
    const values = gpa.alloc(f64, zchem.rdkit_descriptors.names.len) catch {
        oom();
        return -1;
    };
    defer gpa.free(values);
    calculator.calc(gpa, handle, values) catch {
        oom();
        return -1;
    };
    result.append(gpa, '{') catch {
        oom();
        return -1;
    };
    for (zchem.rdkit_descriptors.names, values, 0..) |name, x, i| {
        (blk: {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            jsonString(name) catch |e| break :blk e;
            result.append(gpa, ':') catch |e| break :blk e;
            jsonNumber(x) catch |e| break :blk e;
        }) catch {
            oom();
            return -1;
        };
    }
    result.append(gpa, '}') catch {
        oom();
        return -1;
    };
    return done();
}

export fn zchem_mol_formula(handle: *const Mol) i32 {
    resetResult();
    const text = zchem.descriptors.formula(gpa, handle) catch {
        oom();
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

/// The names of mordred's 2D descriptors as a JSON array.
export fn zchem_mordred_names() i32 {
    resetResult();
    if (!with_mordred) {
        unavailable("mordred");
        return -1;
    }
    return mordredNames();
}

fn mordredNames() i32 {
    put("[") catch {
        oom();
        return -1;
    };
    for (zchem.mordred.names, 0..) |name, i| {
        (blk: {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            jsonString(name) catch |e| break :blk e;
        }) catch {
            oom();
            return -1;
        };
    }
    put("]") catch {
        oom();
        return -1;
    };
    return done();
}

/// mordred's 2D descriptors as a JSON array of numbers (`null` for missing
/// ones), in the order of `zchem_mordred_names`.
export fn zchem_mol_mordred(handle: *Mol) i32 {
    resetResult();
    if (!with_mordred) {
        unavailable("mordred");
        return -1;
    }
    return mordredValues(handle);
}

fn mordredValues(handle: *Mol) i32 {
    const calculator = mordred_calculator.get() catch {
        oom();
        return -1;
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const values = calculator.calcAll(arena.allocator(), handle) catch {
        oom();
        return -1;
    };
    put("[") catch {
        oom();
        return -1;
    };
    for (values, 0..) |v, i| {
        (blk: {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            jsonNumber(v.get() orelse std.math.nan(f64)) catch |e| break :blk e;
        }) catch {
            oom();
            return -1;
        };
    }
    put("]") catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// Substructure search.

export fn zchem_query_from_smarts(text: [*]const u8, len: usize) ?*Query {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const query = zchem.parseSmarts(gpa, text[0..len], .{ .diagnostic = &diag }) catch |err| {
        inputError(err, "SMARTS", diag);
        return null;
    };
    return wrapQuery(query);
}

export fn zchem_query_from_mol(handle: *const Mol) ?*Query {
    clearError();
    const query = zchem.queryFromMol(gpa, handle) catch {
        oom();
        return null;
    };
    return wrapQuery(query);
}

fn wrapQuery(query: Query) ?*Query {
    const handle = gpa.create(Query) catch {
        var q = query;
        q.deinit();
        oom();
        return null;
    };
    handle.* = query;
    return handle;
}

export fn zchem_query_free(handle: ?*Query) void {
    const h = handle orelse return;
    h.deinit();
    gpa.destroy(h);
}

export fn zchem_query_num_atoms(handle: *const Query) u32 {
    return handle.numAtoms();
}

/// 0 when the text is a SMARTS pattern, -1 (with the message) otherwise.
export fn zchem_smarts_validate(text: [*]const u8, len: usize) i32 {
    clearError();
    var diag: zchem.Diagnostic = .{};
    var query = zchem.parseSmarts(gpa, text[0..len], .{ .diagnostic = &diag }) catch |err| {
        inputError(err, "SMARTS", diag);
        return -1;
    };
    query.deinit();
    return 0;
}

/// Flags: 1 use chirality, 2 count every mapping, not only unique atom sets.
fn matchOptions(flags: u32, max_matches: usize) zchem.MatchOptions {
    return .{
        .use_chirality = flags & 1 != 0,
        .uniquify = flags & 2 == 0,
        .max_matches = max_matches,
    };
}

export fn zchem_has_substruct_match(handle: *Mol, query: *const Query, flags: u32) i32 {
    clearError();
    const found = zchem.hasSubstructMatch(gpa, handle, query, matchOptions(flags, 1)) catch {
        oom();
        return -1;
    };
    return @intFromBool(found);
}

/// The matches as a JSON array of arrays of atom indices (one entry per
/// query atom).
export fn zchem_substruct_matches(handle: *Mol, query: *const Query, flags: u32, max_matches: u32) i32 {
    resetResult();
    var matches = zchem.getSubstructMatches(gpa, handle, query, matchOptions(flags, if (max_matches == 0) std.math.maxInt(usize) else max_matches)) catch {
        oom();
        return -1;
    };
    defer matches.deinit();
    (blk: {
        result.append(gpa, '[') catch |e| break :blk e;
        for (0..matches.len()) |i| {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            result.append(gpa, '[') catch |e| break :blk e;
            for (matches.get(i), 0..) |atom, k| {
                if (k > 0) result.append(gpa, ',') catch |e| break :blk e;
                print("{d}", .{atom}) catch |e| break :blk e;
            }
            result.append(gpa, ']') catch |e| break :blk e;
        }
        result.append(gpa, ']') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// Fingerprints.

const FingerprintType = enum(u32) {
    morgan = 0,
    rdkit = 1,
    pattern = 2,
    maccs = 3,
    atom_pair = 4,
    torsion = 5,
    feature_morgan = 6,
};
const fp_chirality_flag = 0x100;
const max_fp_bits = 1 << 24;

fn fingerprintBytes(kind: FingerprintType, n_bits: u32) usize {
    if (kind == .maccs) return (fp.maccs.Bits.bit_count + 7) / 8;
    if (n_bits == 0 or n_bits > max_fp_bits) return 0;
    return (n_bits + 7) / 8;
}

/// A fingerprint as raw bytes in the result (bit i is bit i % 8 of byte
/// i / 8). `kind_and_flags` is the type, or-ed with 0x100 for chirality.
export fn zchem_mol_fingerprint(handle: *Mol, kind_and_flags: u32, param: u32, n_bits: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("fingerprints");
        return -1;
    }
    return fingerprint(handle, kind_and_flags, param, n_bits);
}

fn fingerprint(handle: *Mol, kind_and_flags: u32, param: u32, n_bits: u32) i32 {
    const chirality = kind_and_flags & fp_chirality_flag != 0;
    const kind = kind_and_flags & ~@as(u32, fp_chirality_flag);
    const t = std.enums.fromInt(FingerprintType, kind) orelse {
        setError("unknown fingerprint type {d}", .{kind});
        return -1;
    };
    const n_bytes = fingerprintBytes(t, n_bits);
    if (n_bytes == 0) {
        setError("fingerprint size must be between 1 and {d} bits", .{max_fp_bits});
        return -1;
    }
    if ((t == .atom_pair or t == .torsion) and !fp.validFoldSize(n_bits, &fp.default_count_bounds)) {
        setError("fingerprint size must be at least {d} bits for atom-pair and torsion fingerprints", .{fp.default_count_bounds.len + 1});
        return -1;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    fingerprintInto(a, handle, t, chirality, param, n_bits, n_bytes) catch |err| {
        if (error_len == 0) {
            if (err == error.OutOfMemory) oom() else setError("fingerprint failed: {s}", .{@errorName(err)});
        }
        return -1;
    };
    return done();
}

fn fingerprintInto(a: Allocator, mol: *Mol, t: FingerprintType, chirality: bool, param: u32, n_bits: u32, n_bytes: usize) !void {
    var words: []u64 = undefined;
    if (t == .maccs) {
        const keys = try (try maccs_generator.get()).bits(a, mol);
        words = @constCast(&keys.words);
        return storeBits(words, n_bytes);
    }
    words = try a.alloc(u64, fp.wordCount(n_bits));
    switch (t) {
        .morgan => try fp.morganBits(a, mol, .{ .radius = param, .include_chirality = chirality }, n_bits, words),
        .feature_morgan => {
            const patterns = try feature_patterns.get();
            try fp.morganBits(a, mol, .{
                .radius = param,
                .features = true,
                .feature_patterns = patterns,
                .include_chirality = chirality,
            }, n_bits, words);
        },
        .atom_pair => try fp.atom_pair.bits(a, mol, .{ .include_chirality = chirality }, n_bits, words),
        .torsion => try fp.torsion.bits(a, mol, .{ .include_chirality = chirality }, n_bits, words),
        .rdkit => {
            if (param == 0 or param > fp.rdkit.max_path_limit) {
                setError("path length must be between 1 and {d}", .{fp.rdkit.max_path_limit});
                return error.Invalid;
            }
            fp.rdkit.bits(a, mol, .{ .max_path = param }, n_bits, words) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                // Checked above; a size of 0 never gets here and there is no count simulation.
                error.InvalidOptions, error.InvalidFingerprintSize => unreachable,
            };
        },
        .pattern => try (try pattern_generator.get()).bits(a, mol, n_bits, words),
        .maccs => unreachable,
    }
    try storeBits(words, n_bytes);
}

fn storeBits(words: []const u64, n_bytes: usize) !void {
    try result.ensureTotalCapacity(gpa, n_bytes);
    for (0..n_bytes) |i| result.appendAssumeCapacity(@truncate(words[i / 8] >> @intCast(8 * (i % 8))));
}

/// The pattern-fingerprint screen of a query (bits a molecule must have to
/// match it), as raw bytes.
export fn zchem_query_screen(query: *const Query, n_bits: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("fingerprints");
        return -1;
    }
    return queryScreen(query, n_bits);
}

fn queryScreen(query: *const Query, n_bits: u32) i32 {
    const n_bytes = fingerprintBytes(.pattern, n_bits);
    if (n_bytes == 0) {
        setError("fingerprint size must be between 1 and {d} bits", .{max_fp_bits});
        return -1;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    (blk: {
        const generator = pattern_generator.get() catch |e| break :blk e;
        const words = a.alloc(u64, fp.wordCount(n_bits)) catch |e| break :blk e;
        fp.pattern.QueryScreen.bits(generator, a, query, n_bits, words, null) catch |e| break :blk e;
        storeBits(words, n_bytes) catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

const BitCounts = struct { a: u64 = 0, b: u64 = 0, both: u64 = 0 };

fn bitCounts(a: [*]const u8, b: [*]const u8, len: usize) BitCounts {
    var counts: BitCounts = .{};
    for (a[0..len], b[0..len]) |x, y| {
        counts.a += @popCount(x);
        counts.b += @popCount(y);
        counts.both += @popCount(x & y);
    }
    return counts;
}

export fn zchem_tanimoto(a: [*]const u8, b: [*]const u8, len: usize) f64 {
    const c = bitCounts(a, b, len);
    const either = c.a + c.b - c.both;
    if (either == 0) return 0;
    return @as(f64, @floatFromInt(c.both)) / @as(f64, @floatFromInt(either));
}

export fn zchem_dice(a: [*]const u8, b: [*]const u8, len: usize) f64 {
    const c = bitCounts(a, b, len);
    if (c.a + c.b == 0) return 0;
    return 2.0 * @as(f64, @floatFromInt(c.both)) / @as(f64, @floatFromInt(c.a + c.b));
}

export fn zchem_bits_subset(sub: [*]const u8, super: [*]const u8, len: usize) i32 {
    for (sub[0..len], super[0..len]) |x, y| {
        if (x & ~y != 0) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Standardization.

fn standardizeError(err: anyerror) void {
    switch (err) {
        error.OutOfMemory => oom(),
        else => setError("molecule cannot be standardized: {s}", .{@errorName(err)}),
    }
}

const StandardizeOp = enum(u32) {
    cleanup = 0,
    disconnect_metals = 1,
    reionize = 2,
    remove_fragments = 3,
    canonical_tautomer = 4,
    fragment_parent = 5,
    charge_parent = 6,
    isotope_parent = 7,
    stereo_parent = 8,
    tautomer_parent = 9,
    super_parent = 10,
    uncharge = 11,
    uncharge_force = 12,
    normalize = 13,
    largest_fragment = 14,
    murcko_scaffold = 15,
    generic_scaffold = 16,
};
const standardize_skip_cleanup: u32 = 0x100;

/// One step of RDKit's `rdMolStandardize`, a parent, or a related
/// transformation (see `StandardizeOp`), as a new molecule.
export fn zchem_mol_standardize(handle: *const Mol, which: u32) ?*Mol {
    clearError();
    if (!full) {
        unavailable("standardization");
        return null;
    }
    return standardize(handle, which);
}

fn standardize(handle: *const Mol, which: u32) ?*Mol {
    const op = std.enums.fromInt(StandardizeOp, which & 0xff) orelse {
        setError("unknown standardization {d}", .{which & 0xff});
        return null;
    };
    const skip = which & standardize_skip_cleanup != 0;
    const models = pipeline.get() catch {
        oom();
        return null;
    };
    const st = &models.standardizer;
    const mol = (switch (op) {
        .cleanup => st.cleanup(gpa, handle),
        .disconnect_metals => st.metal_disconnector.disconnect(gpa, handle),
        .reionize => st.reionizer.reionize(gpa, handle, .{}),
        .remove_fragments => models.remover.remove(gpa, handle),
        .canonical_tautomer => st.tautomer_enumerator.canonicalize(gpa, handle),
        .fragment_parent => st.parent(gpa, handle, .fragment, skip),
        .charge_parent => st.parent(gpa, handle, .charge, skip),
        .isotope_parent => st.parent(gpa, handle, .isotope, skip),
        .stereo_parent => st.parent(gpa, handle, .stereo, skip),
        .tautomer_parent => st.parent(gpa, handle, .tautomer, skip),
        .super_parent => st.parent(gpa, handle, .super, skip),
        .uncharge, .uncharge_force => blk: {
            const model = uncharger.get() catch break :blk error.OutOfMemory;
            break :blk model.uncharge(gpa, handle, .{ .force = op == .uncharge_force });
        },
        .normalize => blk: {
            const model = normalizer.get() catch break :blk error.OutOfMemory;
            break :blk model.normalize(gpa, handle);
        },
        .largest_fragment => zchem.standardize.largestFragment(gpa, handle, .{}),
        .murcko_scaffold, .generic_scaffold => blk: {
            var copy = handle.clone(gpa) catch break :blk error.OutOfMemory;
            defer copy.deinit();
            var scaffold = zchem.scaffold.murckoScaffold(gpa, &copy) catch |e| break :blk e;
            if (op == .murcko_scaffold) break :blk scaffold;
            defer scaffold.deinit();
            break :blk zchem.scaffold.genericScaffold(gpa, &scaffold);
        },
    }) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(mol);
}

/// The connected components as molecules: their handles, as u32 values, in
/// the result (4 bytes each). Returns the count.
export fn zchem_mol_fragments(handle: *const Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("standardization");
        return -1;
    }
    const frags = zchem.standardize.fragments(gpa, handle) catch {
        oom();
        return -1;
    };
    defer gpa.free(frags);
    return storeMols(frags);
}

/// Wraps molecules and stores their handles in the result; the count.
fn storeMols(mols: []Mol) i32 {
    for (mols, 0..) |m, i| {
        const h = wrapMol(m) orelse {
            for (mols[i + 1 ..]) |*rest| rest.deinit();
            freeStoredHandles();
            return -1;
        };
        result.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intFromPtr(h)))) catch {
            zchem_mol_free(h);
            for (mols[i + 1 ..]) |*rest| rest.deinit();
            freeStoredHandles();
            oom();
            return -1;
        };
    }
    return @intCast(mols.len);
}

fn freeStoredHandles() void {
    var i: usize = 0;
    while (i + 4 <= result.items.len) : (i += 4) {
        const addr = std.mem.readInt(u32, result.items[i..][0..4], .little);
        zchem_mol_free(@ptrFromInt(addr));
    }
    result.clearRetainingCapacity();
}

/// The tautomers of RDKit's `TautomerEnumerator`, as handles in the result
/// (4 bytes each); `zchem_last_flag` tells when a limit cut the enumeration
/// short. Returns the count.
export fn zchem_mol_tautomers(handle: *const Mol) i32 {
    resetResult();
    last_flag = 0;
    if (!full) {
        unavailable("standardization");
        return -1;
    }
    const models = pipeline.get() catch {
        oom();
        return -1;
    };
    var found = models.standardizer.tautomer_enumerator.enumerate(gpa, handle) catch |err| {
        standardizeError(err);
        return -1;
    };
    defer found.deinit();
    last_flag = @intFromBool(found.status != .completed);
    var n: i32 = 0;
    for (found.tautomers) |*t| {
        const copy = t.clone(gpa) catch {
            freeStoredHandles();
            oom();
            return -1;
        };
        var one = [_]Mol{copy};
        if (storeMols(&one) < 0) {
            freeStoredHandles();
            return -1;
        }
        n += 1;
    }
    return n;
}

export fn zchem_mol_remove_stereo(handle: *Mol) i32 {
    clearError();
    zchem.standardize.removeStereo(handle) catch {
        oom();
        return -1;
    };
    return 0;
}

export fn zchem_mol_remove_isotopes(handle: *Mol) i32 {
    clearError();
    zchem.standardize.removeIsotopes(gpa, handle) catch |err| {
        standardizeError(err);
        return -1;
    };
    return 0;
}

// ---------------------------------------------------------------------------
// 3D.

/// A 3D conformer as a new molecule with explicit hydrogens. Options:
/// `seed`, `conformers`, `no_optimize`. The UFF energy is in
/// `zchem_last_energy` (NaN without optimization).
export fn zchem_mol_embed(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) ?*Mol {
    clearError();
    last_energy = std.math.nan(f64);
    if (!full) {
        unavailable("3D embedding");
        return null;
    }
    return embed(handle, opts(opt_ptr, opt_len));
}

fn embed(handle: *const Mol, o: Opts) ?*Mol {
    var info: zchem.embed.Diagnostic = .{};
    const seed = o.int(u64, "seed") orelse 42;
    const conformers = @max(o.int(u32, "conformers") orelse 1, 1);
    if (bad_option) return null;
    const mol = zchem.embed.embed(gpa, handle, .{
        .seed = seed,
        .conformers = conformers,
        .optimize = !o.flag("no_optimize"),
        .diagnostic = &info,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.EmbedFailed => setError("no 3D conformer found in {d} attempts", .{info.attempts}),
        }
        return null;
    };
    last_energy = if (info.optimized) info.energy else std.math.nan(f64);
    return wrapMol(mol);
}

fn uffError(err: zchem.forcefield.uff.Error) void {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("the molecule has no 3D coordinates", .{}),
        error.UnsupportedBond => setError("UFF has no parameters for a zero-order bond", .{}),
    }
}

/// The UFF energy of the 3D coordinates, in `zchem_last_energy`; 0 or -1.
export fn zchem_mol_uff_energy(handle: *Mol) i32 {
    clearError();
    last_energy = std.math.nan(f64);
    if (!full) {
        unavailable("force fields");
        return -1;
    }
    if (!handle.coords_3d) {
        uffError(error.NoCoordinates);
        return -1;
    }
    last_energy = zchem.forcefield.uff.energy(gpa, handle, .{}) catch |err| {
        uffError(err);
        return -1;
    };
    return 0;
}

/// Optimizes the 3D coordinates with UFF: 0 converged, 1 not converged, -1
/// failed. The final energy is in `zchem_last_energy`.
export fn zchem_mol_uff_optimize(handle: *Mol, max_iterations: u32) i32 {
    clearError();
    last_energy = std.math.nan(f64);
    if (!full) {
        unavailable("force fields");
        return -1;
    }
    if (!handle.coords_3d) {
        uffError(error.NoCoordinates);
        return -1;
    }
    const finished = zchem.forcefield.uff.optimize(gpa, handle, .{ .max_iterations = max_iterations }) catch |err| {
        uffError(err);
        return -1;
    };
    last_energy = finished.energy;
    return optimizeStatus("UFF", finished.converged, finished.failure);
}

// ---------------------------------------------------------------------------
// Equality.

/// 1 when both molecules have the same canonical CXSMILES (enhanced stereo
/// groups included), 0 if not, -1 on failure.
export fn zchem_mol_equals(a: *Mol, b: *Mol) i32 {
    clearError();
    if (a == b) return 1;
    const options: zchem.WriteOptions = .{ .cx = true, .cx_fields = .{ .coords = false, .radicals = false } };
    const sa = zchem.writeSmiles(gpa, a, options) catch {
        oom();
        return -1;
    };
    defer gpa.free(sa);
    const sb = zchem.writeSmiles(gpa, b, options) catch {
        oom();
        return -1;
    };
    defer gpa.free(sb);
    return @intFromBool(std.mem.eql(u8, sa, sb));
}

/// The molecules whose handles (u32 each) lie at `ptr`.
fn handleList(arena: Allocator, ptr: [*]const u32, n: usize) Allocator.Error![]*Mol {
    const list = try arena.alloc(*Mol, n);
    for (list, ptr[0..n]) |*slot, h| slot.* = @ptrFromInt(h);
    return list;
}

// ---------------------------------------------------------------------------
// Reactions.

/// A reaction written as reaction SMARTS; `zchem_reaction_free` releases it.
export fn zchem_reaction_from_smarts(text: [*]const u8, len: usize) ?*zchem.reaction.Reaction {
    clearError();
    if (!full) {
        unavailable("reactions");
        return null;
    }
    var diag: zchem.reaction.Diagnostic = .{};
    var reaction = zchem.reaction.Reaction.parse(gpa, text[0..len], &diag) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("invalid reaction SMARTS: {s}", .{if (diag.message.len != 0) diag.message else @errorName(err)});
        return null;
    };
    const handle = gpa.create(zchem.reaction.Reaction) catch {
        reaction.deinit();
        oom();
        return null;
    };
    handle.* = reaction;
    return handle;
}

export fn zchem_reaction_free(handle: ?*zchem.reaction.Reaction) void {
    const h = handle orelse return;
    h.deinit();
    gpa.destroy(h);
}

export fn zchem_reaction_num_reactants(handle: *const zchem.reaction.Reaction) u32 {
    return @intCast(handle.numReactants());
}

export fn zchem_reaction_num_products(handle: *const zchem.reaction.Reaction) u32 {
    return @intCast(handle.numProducts());
}

/// Applies the reaction to `numReactants` molecules (their handles, u32
/// each, at `reactants`). The products come as handles in the result (4
/// bytes each, `numProducts` per set, sanitized; a set with an invalid
/// product is left out). Returns the number of sets.
export fn zchem_reaction_run(handle: *const zchem.reaction.Reaction, reactants: [*]const u32, max_sets: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("reactions");
        return -1;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const mols = handleList(a, reactants, handle.numReactants()) catch {
        oom();
        return -1;
    };
    var sets = handle.runReactants(gpa, mols, .{ .max_products = if (max_sets == 0) 1000 else max_sets }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("the reaction could not be applied: {s}", .{@errorName(err)});
        return -1;
    };
    defer sets.deinit();
    const ok = a.alloc(bool, sets.mols.len) catch {
        oom();
        return -1;
    };
    _ = zchem.reaction.sanitizeProducts(gpa, &sets, ok) catch {
        oom();
        return -1;
    };
    var kept: i32 = 0;
    for (0..sets.len()) |i| {
        if (std.mem.indexOfScalar(bool, ok[i * sets.width ..][0..sets.width], false) != null) continue;
        for (sets.get(i)) |*product| {
            var one = [_]Mol{product.clone(gpa) catch {
                freeStoredHandles();
                oom();
                return -1;
            }};
            if (storeMols(&one) < 0) {
                freeStoredHandles();
                return -1;
            }
        }
        kept += 1;
    }
    return kept;
}

// ---------------------------------------------------------------------------
// Maximum common substructure.

/// The maximum common substructure of `n >= 2` molecules (their handles at
/// `mols`) as JSON `{"smarts","num_atoms","num_bonds","canceled"}`. Options:
/// `atoms` (`elements`, `any`, `isotopes`), `bonds` (`order`, `order_exact`,
/// `any`), `ring_matches_ring_only`, `complete_rings_only`, `maximize_atoms`,
/// `threshold`, `max_steps`.
export fn zchem_find_mcs(mols: [*]const u32, n: usize, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("maximum common substructure");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    var options: zchem.mcs.Options = .{
        .ring_matches_ring_only = o.flag("ring_matches_ring_only"),
        .complete_rings_only = o.flag("complete_rings_only"),
        .maximize_bonds = !o.flag("maximize_atoms"),
        .threshold = o.float("threshold") orelse 1.0,
        .max_steps = o.int(u64, "max_steps"),
    };
    if (bad_option) return -1;
    if (o.get("atoms")) |v| {
        options.atom_compare = std.meta.stringToEnum(zchem.mcs.AtomCompare, v) orelse {
            setError("unknown atom comparison '{s}'", .{v});
            return -1;
        };
    }
    if (o.get("bonds")) |v| {
        options.bond_compare = std.meta.stringToEnum(zchem.mcs.BondCompare, v) orelse {
            setError("unknown bond comparison '{s}'", .{v});
            return -1;
        };
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const list = handleList(arena.allocator(), mols, n) catch {
        oom();
        return -1;
    };
    var found = zchem.mcs.findMcs(gpa, list, options) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.TooFewMolecules => setError("a common substructure needs at least two molecules", .{}),
            error.InvalidThreshold => setError("the threshold must be at most 1", .{}),
        }
        return -1;
    };
    defer found.deinit();
    (blk: {
        var first = true;
        result.append(gpa, '{') catch |e| break :blk e;
        jsonKey(&first, "smarts") catch |e| break :blk e;
        jsonString(found.smarts) catch |e| break :blk e;
        jsonKey(&first, "num_atoms") catch |e| break :blk e;
        print("{d}", .{found.num_atoms}) catch |e| break :blk e;
        jsonKey(&first, "num_bonds") catch |e| break :blk e;
        print("{d}", .{found.num_bonds}) catch |e| break :blk e;
        jsonKey(&first, "canceled") catch |e| break :blk e;
        put(if (found.canceled) "true" else "false") catch |e| break :blk e;
        result.append(gpa, '}') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// File formats.

const Format = enum(u32) { molfile = 0, mrv = 1, pdb = 2, xyz = 3, mol2 = 4 };

fn formatName(format: Format) []const u8 {
    return switch (format) {
        .molfile => "Molfile",
        .mrv => "MRV",
        .pdb => "PDB",
        .xyz => "XYZ",
        .mol2 => "Mol2",
    };
}

fn commonDiagnostic(d: anytype) zchem.Diagnostic {
    return .{ .line = d.line, .atom = d.atom, .message = d.message };
}

/// Reads one molecule: format 0 Molfile, 1 MRV, 2 PDB, 3 XYZ, 4 Mol2.
export fn zchem_mol_from_text(text: [*]const u8, len: usize, format: u32) ?*Mol {
    clearError();
    if (!full) {
        unavailable("file formats other than Molfile");
        return null;
    }
    const kind = std.enums.fromInt(Format, format) orelse {
        setError("unknown format {d}", .{format});
        return null;
    };
    const input = text[0..len];
    var diag: zchem.Diagnostic = .{};
    const mol = switch (kind) {
        .molfile => zchem.parseMolfile(gpa, input, .{ .diagnostic = &diag }),
        .mrv => blk: {
            var jdiag: zchem.json.Diagnostic = .{};
            var doc = zchem.mrv.parse(gpa, input, .{ .diagnostic = &jdiag }) catch |err| {
                diag.message = jdiag.message;
                break :blk err;
            };
            defer doc.deinit();
            break :blk doc.entries[0].mol.clone(gpa);
        },
        .pdb => blk: {
            var d: zchem.pdb.Diagnostic = .{};
            const m = zchem.pdb.parse(gpa, input, .{}, &d);
            diag = commonDiagnostic(d);
            break :blk m;
        },
        .xyz => blk: {
            var d: zchem.xyz.Diagnostic = .{};
            const m = zchem.xyz.parse(gpa, input, .{}, &d);
            diag = commonDiagnostic(d);
            break :blk m;
        },
        .mol2 => blk: {
            var d: zchem.mol2.Diagnostic = .{};
            const m = zchem.mol2.parse(gpa, input, .{}, &d);
            diag = commonDiagnostic(d);
            break :blk m;
        },
    } catch |err| {
        inputError(err, formatName(kind), diag);
        return null;
    };
    return wrapMol(mol);
}

/// Writes the molecule as text in `format` (as `zchem_mol_from_text`).
export fn zchem_mol_to_text(handle: *Mol, format: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("file formats other than Molfile");
        return -1;
    }
    const kind = std.enums.fromInt(Format, format) orelse {
        setError("unknown format {d}", .{format});
        return -1;
    };
    const text = (switch (kind) {
        .molfile => zchem.writeMolfile(gpa, handle, .{}),
        .mrv => blk: {
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            zchem.mrv.write(gpa, &aw.writer, handle, .{}) catch |err| switch (err) {
                error.WriteFailed => break :blk error.OutOfMemory,
                else => |e| break :blk e,
            };
            break :blk aw.toOwnedSlice();
        },
        .pdb => zchem.pdb.writeAlloc(gpa, handle, ""),
        .xyz => zchem.xyz.writeAlloc(gpa, handle, ""),
        .mol2 => zchem.mol2.writeAlloc(gpa, handle, .{}),
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NoCoordinates => setError("a {s} file needs coordinates: the molecule has none", .{formatName(kind)}),
            else => setError("molecule cannot be written as {s}: {s}", .{ formatName(kind), @errorName(err) }),
        }
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

fn attachRecord(handle: *const Mol, name: []const u8, fields: []const zchem.sdf.Field) Allocator.Error!void {
    if (name.len == 0 and fields.len == 0) return;
    const meta = try metaOf(handle);
    if (name.len > 0) try meta.setName(name);
    for (fields) |f| try meta.setProp(f.name, f.value);
}

/// The records of an SD file as molecules, with their names and data fields
/// (`zchem_mol_meta`): handles in the result (4 bytes
/// each); the count is returned. Flag 1 skips records that cannot be read,
/// `zchem_last_flag` is then their number.
export fn zchem_mols_from_sdf(text: [*]const u8, len: usize, flags: u32) i32 {
    resetResult();
    last_flag = 0;
    if (!full) {
        unavailable("SD files");
        return -1;
    }
    var input: std.Io.Reader = .fixed(text[0..len]);
    // Flags: 1 skips records that cannot be read, 4 reads leniently.
    var reader = zchem.SdfReader.init(gpa, &input, .{ .lenient = flags & 4 != 0 });
    defer reader.deinit();
    var count: i32 = 0;
    var bad: u32 = 0;
    while (true) {
        var record = reader.next() catch |err| switch (err) {
            error.OutOfMemory => {
                freeStoredHandles();
                oom();
                return -1;
            },
            error.ReadFailed, error.StreamTooLong => {
                freeStoredHandles();
                setError("a line of the SD file is too long", .{});
                return -1;
            },
            else => {
                if (flags & 1 != 0) {
                    bad += 1;
                    continue;
                }
                freeStoredHandles();
                const record_no = reader.record_no;
                inputError(err, "SD file record", commonDiagnostic(reader.diagnostic));
                var buf: [480]u8 = undefined;
                const message = std.fmt.bufPrint(&buf, "record {d}: {s}", .{ record_no, error_buf[0..error_len] }) catch return -1;
                setError("{s}", .{message});
                return -1;
            },
        } orelse break;
        defer record.deinit();
        var one = [_]Mol{record.mol.clone(gpa) catch {
            freeStoredHandles();
            oom();
            return -1;
        }};
        if (storeMols(&one) < 0) {
            freeStoredHandles();
            return -1;
        }
        attachRecord(lastStored(), record.name, record.fields) catch {
            freeStoredHandles();
            oom();
            return -1;
        };
        count += 1;
    }
    last_flag = bad;
    return count;
}

/// The molecules (their handles, u32 each, at `mols`) as SD file records, with
/// their names and data fields.
export fn zchem_mols_to_sdf(mols: [*]const u32, n: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("SD files");
        return -1;
    }
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var writer = zchem.SdfWriter.init(gpa, &aw.writer);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    for (mols[0..n]) |h| {
        const mol: *Mol = @ptrFromInt(h);
        var name: []const u8 = "";
        var fields: []zchem.sdf.Field = &.{};
        if (metas.getPtr(mol)) |meta| {
            name = meta.name orelse "";
            fields = arena_state.allocator().alloc(zchem.sdf.Field, meta.props.items.len) catch return failOom();
            for (meta.props.items, fields) |p, *f| f.* = .{ .name = p.name, .value = p.value };
        }
        writer.write(mol, name, fields) catch |err| {
            switch (err) {
                error.OutOfMemory, error.WriteFailed => oom(),
                else => setError("molecule cannot be written as an SD file record: {s}", .{@errorName(err)}),
            }
            return -1;
        };
    }
    return textResult(aw.written());
}

// ---------------------------------------------------------------------------
// Fragmentation and filter catalogs.

/// A model whose patterns are built in: only running out of memory can make
/// `init` fail.
fn Builtin(comptime T: type) type {
    return struct {
        model: T,

        fn init(allocator: Allocator) Allocator.Error!@This() {
            return .{ .model = T.init(allocator) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            } };
        }
    };
}

var brics_model: Lazy(Builtin(zchem.brics.Brics)) = .{};
var recap_model: Lazy(Builtin(zchem.recap.Recap)) = .{};

fn jsonStringList(list: []const []const u8) Allocator.Error!void {
    try result.append(gpa, '[');
    for (list, 0..) |s, i| {
        if (i > 0) try result.append(gpa, ',');
        try jsonString(s);
    }
    try result.append(gpa, ']');
}

/// BRICS fragments as a JSON array of SMILES (sorted). Options:
/// `all_nodes`, `single_pass`, `min_fragment_size` (default 1).
export fn zchem_mol_brics(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("BRICS");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const model = &(brics_model.get() catch {
        oom();
        return -1;
    }).model;
    const min_fragment_size = o.int(u32, "min_fragment_size") orelse 1;
    if (bad_option) return -1;
    const list = model.decompose(gpa, handle, .{
        .min_fragment_size = min_fragment_size,
        .keep_non_leaf_nodes = o.flag("all_nodes"),
        .single_pass = o.flag("single_pass"),
    }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("BRICS decomposition failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer zchem.brics.freeSmiles(gpa, list);
    jsonStringList(@ptrCast(list)) catch {
        oom();
        return -1;
    };
    return done();
}

/// RECAP fragments as a JSON array of SMILES (sorted): the leaves, or with
/// the option `all_children` every fragment. Option `min_fragment_size`.
export fn zchem_mol_recap(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("RECAP");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const model = &(recap_model.get() catch {
        oom();
        return -1;
    }).model;
    const min_fragment_size = o.int(u32, "min_fragment_size") orelse 0;
    if (bad_option) return -1;
    var hierarchy = model.decompose(gpa, handle, .{ .min_fragment_size = min_fragment_size }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("RECAP decomposition failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer hierarchy.deinit();
    const list = (if (o.flag("all_children")) hierarchy.allChildren(gpa) else hierarchy.leaves(gpa)) catch {
        oom();
        return -1;
    };
    defer zchem.brics.freeSmiles(gpa, list);
    jsonStringList(@ptrCast(list)) catch {
        oom();
        return -1;
    };
    return done();
}

/// Compiled filter sets, built on first use.
fn FilterSlot(comptime id: zchem.filter_catalog.Id) type {
    return struct {
        catalog: zchem.filter_catalog.Catalog,

        fn init(allocator: Allocator) Allocator.Error!@This() {
            return .{
                .catalog = zchem.filter_catalog.Catalog.init(allocator, &.{id}) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidSmarts => unreachable, // the tables are built in
                },
            };
        }

        var lazy: Lazy(@This()) = .{};
    };
}

/// The entries of the sets (bit i of `sets` is the i-th of
/// `filter_catalog.Id`) that match, as JSON `[["PAINS_A","name"], ...]`.
export fn zchem_mol_filter_matches(handle: *Mol, sets: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("filter catalogs");
        return -1;
    }
    (blk: {
        result.append(gpa, '[') catch |e| break :blk e;
        var first = true;
        inline for (comptime std.enums.values(zchem.filter_catalog.Id)) |id| {
            if (sets & (@as(u32, 1) << @backingInt(id)) != 0) {
                const slot = FilterSlot(id).lazy.get() catch |e| break :blk e;
                var found = slot.catalog.matches(gpa, handle) catch |e| break :blk e;
                defer found.deinit();
                for (found.items) |m| {
                    if (!first) result.append(gpa, ',') catch |e| break :blk e;
                    first = false;
                    result.append(gpa, '[') catch |e| break :blk e;
                    jsonString(id.setName()) catch |e| break :blk e;
                    result.append(gpa, ',') catch |e| break :blk e;
                    jsonString(m.entry.name) catch |e| break :blk e;
                    result.append(gpa, ']') catch |e| break :blk e;
                }
            }
        }
        result.append(gpa, ']') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// MMFF and superposition.

fn mmffVariant(value: u32) ?zchem.forcefield.mmff.Variant {
    return switch (value) {
        0 => .mmff94,
        1 => .mmff94s,
        else => {
            setError("unknown MMFF variant {d}", .{value});
            return null;
        },
    };
}

fn mmffError(err: zchem.forcefield.mmff.Error) void {
    switch (err) {
        error.OutOfMemory => oom(),
        else => setError("MMFF cannot be applied: {s}", .{@errorName(err)}),
    }
}

/// The MMFF energy (variant 0 MMFF94, 1 MMFF94s) of the 3D coordinates, in
/// `zchem_last_energy`; 0 or -1.
export fn zchem_mol_mmff_energy(handle: *Mol, variant: u32) i32 {
    clearError();
    last_energy = std.math.nan(f64);
    if (!full) {
        unavailable("force fields");
        return -1;
    }
    const v = mmffVariant(variant) orelse return -1;
    if (!handle.coords_3d) {
        setError("the molecule has no 3D coordinates", .{});
        return -1;
    }
    last_energy = zchem.forcefield.mmff.energy(gpa, handle, .{ .variant = v }) catch |err| {
        mmffError(err);
        return -1;
    };
    return 0;
}

/// Optimizes the 3D coordinates with MMFF: 0 converged, 1 not converged, -1
/// failed. The final energy is in `zchem_last_energy`.
export fn zchem_mol_mmff_optimize(handle: *Mol, variant: u32, max_iterations: u32) i32 {
    clearError();
    last_energy = std.math.nan(f64);
    if (!full) {
        unavailable("force fields");
        return -1;
    }
    const v = mmffVariant(variant) orelse return -1;
    if (!handle.coords_3d) {
        setError("the molecule has no 3D coordinates", .{});
        return -1;
    }
    const finished = zchem.forcefield.mmff.optimize(gpa, handle, .{ .max_iterations = max_iterations, .field = .{ .variant = v } }) catch |err| {
        mmffError(err);
        return -1;
    };
    last_energy = finished.energy;
    return optimizeStatus("MMFF", finished.converged, finished.failure);
}

/// 0 converged, 1 out of steps (calling again continues), -1 failed.
fn optimizeStatus(field: []const u8, converged: bool, failure: ?zchem.forcefield.bfgs.Failure) i32 {
    if (failure) |f| {
        setError("{s} optimization failed: {s}", .{ field, f.describe() });
        return -1;
    }
    return if (converged) 0 else 1;
}

fn alignError(err: zchem.alignment.Error) void {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("both molecules need coordinates", .{}),
        error.NoMatch => setError("the probe is not a substructure of the reference", .{}),
        error.SizeMismatch => setError("the molecules differ in size", .{}),
    }
}

/// The best RMSD of the probe's atoms mapped onto the reference (RDKit's
/// `GetBestRMS`), NaN on failure. Flag 1 matches without hydrogens. The
/// probe is not moved.
export fn zchem_mol_best_rms(probe: *const Mol, ref: *const Mol, flags: u32) f64 {
    clearError();
    if (!full) {
        unavailable("alignment");
        return fail(f64);
    }
    var copy = probe.clone(gpa) catch {
        oom();
        return fail(f64);
    };
    defer copy.deinit();
    return zchem.alignment.bestRms(gpa, &copy, ref, .{ .heavy_atoms_only = flags & 1 != 0 }) catch |err| {
        alignError(err);
        return fail(f64);
    };
}

/// `zchem_mol_best_rms`, leaving the probe superimposed on the reference.
export fn zchem_mol_align(probe: *Mol, ref: *const Mol, flags: u32) f64 {
    clearError();
    if (!full) {
        unavailable("alignment");
        return fail(f64);
    }
    return zchem.alignment.bestRms(gpa, probe, ref, .{ .heavy_atoms_only = flags & 1 != 0 }) catch |err| {
        alignError(err);
        return fail(f64);
    };
}

// ---------------------------------------------------------------------------
// Documents with several molecules: CDXML and Marvin.

/// Wraps clones of `list` and stores their handles in the result; the count.
fn storeClones(list: []const Mol) i32 {
    for (list) |*m| {
        const copy = m.clone(gpa) catch {
            freeStoredHandles();
            oom();
            return -1;
        };
        var one = [_]Mol{copy};
        if (storeMols(&one) < 0) return -1;
    }
    return @intCast(list.len);
}

/// Every molecule of a document (format 0 ChemDraw CDXML, 1 Marvin) as
/// handles in the result (4 bytes each), with the names the document gives
/// them. Returns the count.
export fn zchem_mols_from_document(text: [*]const u8, len: usize, format: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("CDXML and Marvin documents");
        return -1;
    }
    const what, const is_cdxml = switch (format) {
        0 => .{ "CDXML", true },
        1 => .{ "MRV", false },
        else => {
            setError("unknown document format {d}", .{format});
            return -1;
        },
    };
    var jdiag: zchem.json.Diagnostic = .{};
    var doc = (if (is_cdxml)
        zchem.cdxml.parse(gpa, text[0..len], .{ .diagnostic = &jdiag })
    else
        zchem.mrv.parse(gpa, text[0..len], .{ .diagnostic = &jdiag })) catch |err| {
        inputError(err, what, .{ .message = jdiag.message });
        return -1;
    };
    defer doc.deinit();
    for (doc.entries) |*entry| {
        var one = [_]Mol{entry.mol.clone(gpa) catch {
            freeStoredHandles();
            oom();
            return -1;
        }};
        if (storeMols(&one) < 0) return -1;
        const stored = lastStored();
        if (entry.name) |name| {
            (metaOf(stored) catch {
                freeStoredHandles();
                oom();
                return -1;
            }).setName(name) catch {
                freeStoredHandles();
                oom();
                return -1;
            };
        }
    }
    return @intCast(doc.entries.len);
}

// ---------------------------------------------------------------------------
// Names and data fields.

/// Sets the name of a molecule (the first line of an SD file record).
export fn zchem_mol_set_name(handle: *Mol, text: [*]const u8, len: usize) i32 {
    clearError();
    if (!full) {
        unavailable("names and data fields");
        return -1;
    }
    if (!plainText(text[0..len], "name", "")) return -1;
    (metaOf(handle) catch return failOom()).setName(text[0..len]) catch return failOom();
    return 0;
}

/// Sets the data field `key`, replacing its value or adding it after the others.
export fn zchem_mol_set_prop(handle: *Mol, key: [*]const u8, key_len: usize, value: [*]const u8, value_len: usize) i32 {
    clearError();
    if (!full) {
        unavailable("names and data fields");
        return -1;
    }
    if (key_len == 0) {
        setError("a field needs a name", .{});
        return -1;
    }
    if (!plainText(key[0..key_len], "field name", ">")) return -1;
    (metaOf(handle) catch return failOom()).setProp(key[0..key_len], value[0..value_len]) catch return failOom();
    return 0;
}

export fn zchem_mol_clear_props(handle: *Mol) void {
    if (!full) return;
    if (metas.getPtr(handle)) |meta| meta.clearProps();
}

/// The name and data fields as JSON `{"name": "...", "props": [["key", "value"], ...]}`.
export fn zchem_mol_meta(handle: *const Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("names and data fields");
        return -1;
    }
    writeMeta(handle) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeMeta(handle: *const Mol) Allocator.Error!void {
    const meta = metas.getPtr(handle);
    try put("{\"name\":");
    try jsonString(if (meta) |m| m.name orelse "" else "");
    try put(",\"props\":[");
    if (meta) |m| {
        for (m.props.items, 0..) |p, i| {
            if (i > 0) try result.append(gpa, ',');
            try result.append(gpa, '[');
            try jsonString(p.name);
            try result.append(gpa, ',');
            try jsonString(p.value);
            try result.append(gpa, ']');
        }
    }
    try put("]}");
}

// ---------------------------------------------------------------------------
// Molecular hashes.

var molhash_model: Lazy(zchem.molhash.Model) = .{};

/// One of RDKit's `rdMolHash` functions (the numbers of `zchem.molhash.Function`);
/// flag 1 appends the enhanced stereo groups to the hashes that are SMILES.
export fn zchem_mol_molhash(handle: *const Mol, function: u32, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("molecular hashes");
        return -1;
    }
    const func = std.enums.fromInt(zchem.molhash.Function, function) orelse {
        setError("unknown hash function {d}", .{function});
        return -1;
    };
    const model = molhash_model.get() catch {
        oom();
        return -1;
    };
    const text = model.hash(gpa, handle, func, .{ .cx_stereo_groups = flags & 1 != 0 }) catch {
        oom();
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

fn reghashOptions(o: Opts) ?zchem.reghash.Options {
    const escape = o.get("escape");
    if (escape) |e| {
        if (std.mem.indexOfAny(u8, e, "\r\n") != null) {
            setError("the escape text cannot contain a line break", .{});
            return null;
        }
    }
    return .{ .escape = escape, .tautomer_hash_v2 = o.flag("tautomer_v2") };
}

/// RDKit's registration hash under the scheme (the numbers of
/// `zchem.reghash.Scheme`): 40 hexadecimal digits. Options: `escape` (free
/// text for the escape layer), `tautomer_v2`.
export fn zchem_mol_reghash(handle: *const Mol, scheme: u32, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("the registration hash");
        return -1;
    }
    const kind = std.enums.fromInt(zchem.reghash.Scheme, scheme) orelse {
        setError("unknown hash scheme {d}", .{scheme});
        return -1;
    };
    const options = reghashOptions(opts(opt_ptr, opt_len)) orelse return -1;
    const model = molhash_model.get() catch {
        oom();
        return -1;
    };
    const digest = zchem.reghash.getMolHash(gpa, model, handle, kind, options) catch {
        oom();
        return -1;
    };
    return textResult(&digest);
}

/// The layers of the registration hash as a JSON object (same options).
export fn zchem_mol_reghash_layers(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("the registration hash");
        return -1;
    }
    const options = reghashOptions(opts(opt_ptr, opt_len)) orelse return -1;
    const model = molhash_model.get() catch {
        oom();
        return -1;
    };
    var layers = zchem.reghash.getMolLayers(gpa, model, handle, options) catch {
        oom();
        return -1;
    };
    defer layers.deinit();
    (blk: {
        var first = true;
        result.append(gpa, '{') catch |e| break :blk e;
        inline for (comptime std.enums.values(zchem.reghash.Layer)) |layer| {
            jsonKey(&first, @tagName(layer)) catch |e| break :blk e;
            jsonString(layers.get(layer)) catch |e| break :blk e;
        }
        result.append(gpa, '}') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// Stereoisomers, protonation states and resonance structures.

fn stereoOptions(o: Opts) zchem.stereoisomers.Options {
    return .{
        .only_unassigned = !o.flag("all_elements"),
        .unique = !o.flag("not_unique"),
        .max_isomers = o.int(u32, "max_isomers") orelse 1024,
    };
}

/// The stereoisomers (RDKit's `EnumerateStereoisomers`) as handles in the
/// result (4 bytes each), sorted by canonical SMILES; the count. Options:
/// `all_elements` (also enumerate marked centres), `not_unique`,
/// `max_isomers` (default 1024; 0 for no limit).
export fn zchem_mol_stereoisomers(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("stereoisomer enumeration");
        return -1;
    }
    const options = stereoOptions(opts(opt_ptr, opt_len));
    if (bad_option) return -1;
    var found = zchem.stereoisomers.enumerate(gpa, handle, options) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.TooManyStereoElements => setError("more than 62 stereo elements: set a limit on the number of isomers", .{}),
        }
        return -1;
    };
    defer found.deinit();
    return storeClones(found.mols);
}

/// Two to the number of stereo elements, as decimal text (option
/// `all_elements`).
export fn zchem_mol_stereoisomer_count(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("stereoisomer enumeration");
        return -1;
    }
    const options = stereoOptions(opts(opt_ptr, opt_len));
    if (bad_option) return -1;
    const n = zchem.stereoisomers.count(gpa, handle, options) catch {
        oom();
        return -1;
    };
    print("{d}", .{n}) catch {
        oom();
        return -1;
    };
    return done();
}

var protonation_model: Lazy(zchem.protonation.Model) = .{};

/// Protonation states in a pH range (Dimorphite-DL) as JSON
/// `{"smiles": [...], "truncated": bool, "fallback": bool}`. Options:
/// `min_ph` (6.4), `max_ph` (8.4), `precision` (1), `max_variants` (128).
export fn zchem_mol_protonation_states(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("protonation states");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const model = protonation_model.get() catch {
        oom();
        return -1;
    };
    const options: zchem.protonation.Options = .{
        .min_ph = o.float("min_ph") orelse 6.4,
        .max_ph = o.float("max_ph") orelse 8.4,
        .precision = o.float("precision") orelse 1.0,
        .max_variants = o.int(usize, "max_variants") orelse 128,
    };
    if (bad_option) return -1;
    var variants = model.enumerate(gpa, handle, options) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidOptions => setError("invalid options: need min_ph <= max_ph, a precision of 0 to 10 and 1 to 10000 variants", .{}),
        }
        return -1;
    };
    defer variants.deinit();
    (blk: {
        put("{\"smiles\":") catch |e| break :blk e;
        jsonStringList(@ptrCast(variants.smiles)) catch |e| break :blk e;
        print(",\"truncated\":{},\"fallback\":{}}}", .{ variants.truncated, variants.fallback }) catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

/// The resonance structures (RDKit's `ResonanceMolSupplier`), most important
/// first, as handles in the result; the count. Options:
/// `allow_incomplete_octets`, `allow_charge_separation`,
/// `unconstrained_cations`, `unconstrained_anions`, `max_structs` (1000).
export fn zchem_mol_resonance_structures(handle: *Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("resonance structures");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const max_structs = o.int(usize, "max_structs") orelse 1000;
    const max_steps = o.int(usize, "max_steps") orelse zchem.resonance.default_max_steps;
    last_flag = 0;
    if (bad_option) return -1;
    var found = zchem.resonance.enumerate(gpa, handle, .{
        .allow_incomplete_octets = o.flag("allow_incomplete_octets"),
        .allow_charge_separation = o.flag("allow_charge_separation"),
        .unconstrained_cations = o.flag("unconstrained_cations"),
        .unconstrained_anions = o.flag("unconstrained_anions"),
        .max_structs = max_structs,
        .max_steps = max_steps,
    }) catch {
        oom();
        return -1;
    };
    defer found.deinit();
    // Whether the search stopped at `max_steps`, for `zchem_last_flag`.
    last_flag = @intFromBool(found.truncated);
    return storeClones(found.mols);
}

// ---------------------------------------------------------------------------
// SELFIES and DeepSMILES.

fn encodingError(err: anyerror, what: []const u8, message: []const u8, pos: ?usize) void {
    if (err == error.OutOfMemory) return oom();
    const detail = if (message.len > 0) message else @errorName(err);
    if (pos) |p| {
        setError("invalid {s}: {s} (position {d})", .{ what, detail, p + 1 });
    } else {
        setError("cannot convert {s}: {s}", .{ what, detail });
    }
}

export fn zchem_mol_to_selfies(handle: *Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("SELFIES");
        return -1;
    }
    var diag: zchem.selfies.Diagnostic = .{};
    const text = zchem.selfies.encode(gpa, handle, &diag) catch |err| {
        encodingError(err, "the molecule to SELFIES", diag.message, null);
        return -1;
    };
    defer gpa.free(text);
    return textResult(text);
}

export fn zchem_mol_from_selfies(text: [*]const u8, len: usize) ?*Mol {
    clearError();
    if (!full) {
        unavailable("SELFIES");
        return null;
    }
    var diag: zchem.selfies.Diagnostic = .{};
    const mol = zchem.selfies.decode(gpa, text[0..len], .{}, &diag) catch |err| {
        encodingError(err, "SELFIES", diag.message, if (diag.message.len > 0) diag.pos else null);
        return null;
    };
    return wrapMol(mol);
}

fn deepsmilesOptions(flags: u32) zchem.deepsmiles.Options {
    return .{ .rings = flags & 1 == 0, .branches = flags & 2 == 0 };
}

/// DeepSMILES of a SMILES string (text level). Flags: 1 keeps ring closure
/// digits, 2 keeps branch parentheses.
export fn zchem_smiles_to_deepsmiles(text: [*]const u8, len: usize, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("DeepSMILES");
        return -1;
    }
    var diag: zchem.deepsmiles.Diagnostic = .{};
    const out = zchem.deepsmiles.encode(gpa, text[0..len], deepsmilesOptions(flags), &diag) catch |err| {
        encodingError(err, "SMILES", diag.message, diag.pos);
        return -1;
    };
    defer gpa.free(out);
    return textResult(out);
}

export fn zchem_deepsmiles_to_smiles(text: [*]const u8, len: usize, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("DeepSMILES");
        return -1;
    }
    var diag: zchem.deepsmiles.Diagnostic = .{};
    const out = zchem.deepsmiles.decode(gpa, text[0..len], deepsmilesOptions(flags), &diag) catch |err| {
        encodingError(err, "DeepSMILES", diag.message, diag.pos);
        return -1;
    };
    defer gpa.free(out);
    return textResult(out);
}

// ---------------------------------------------------------------------------
// R-group decomposition and matched molecular pairs.

/// R-group decomposition of the `n` molecules at `mols` around a core (SMILES,
/// or SMARTS with the option `core_smarts`) as JSON `{"labels": ["R1", ...],
/// "rows": [{"index", "core", "groups": {"R1": "smiles"}}], "unmatched":
/// [index, ...]}`. Options: `core_smarts`, `only_match_at_rgroups`,
/// `keep_hydrogen_rgroups`.
export fn zchem_rgroup_decompose(core: [*]const u8, core_len: usize, mols: [*]const u32, n: usize, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("R-group decomposition");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const core_text = core[0..core_len];
    var query = if (o.flag("core_smarts")) blk: {
        var sdiag: zchem.smarts.Diagnostic = .{};
        break :blk zchem.rgroup_decomp.Core.fromSmarts(gpa, core_text, &sdiag) catch |err| {
            if (err == error.OutOfMemory) oom() else setError("invalid core SMARTS: {s}", .{if (sdiag.message.len > 0) sdiag.message else @errorName(err)});
            return -1;
        };
    } else blk: {
        var diag: zchem.Diagnostic = .{};
        var m = zchem.parseSmiles(gpa, core_text, .{ .diagnostic = &diag }) catch |err| {
            inputError(err, "core SMILES", diag);
            return -1;
        };
        defer m.deinit();
        break :blk zchem.rgroup_decomp.Core.fromMol(gpa, &m) catch {
            oom();
            return -1;
        };
    };
    defer query.deinit();

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const list = handleList(arena_state.allocator(), mols, n) catch {
        oom();
        return -1;
    };
    var found = zchem.rgroup_decomp.decompose(gpa, &query, list, .{
        .only_match_at_rgroups = o.flag("only_match_at_rgroups"),
        .remove_all_hydrogen_rgroups = !o.flag("keep_hydrogen_rgroups"),
    }) catch {
        oom();
        return -1;
    };
    defer found.deinit();
    writeDecomposition(&found) catch {
        oom();
        return -1;
    };
    return done();
}

fn writeDecomposition(found: *const zchem.rgroup_decomp.Result) Allocator.Error!void {
    try put("{\"labels\":[");
    for (found.labels, 0..) |l, i| {
        if (i > 0) try result.append(gpa, ',');
        try print("\"R{d}\"", .{l});
    }
    try put("],\"rows\":[");
    for (found.rows, 0..) |row, i| {
        if (i > 0) try result.append(gpa, ',');
        try print("{{\"index\":{d},\"core\":", .{row.index});
        try jsonString(row.core);
        try put(",\"groups\":{");
        var first = true;
        for (row.groups, found.labels) |g, l| {
            const text = g orelse continue;
            if (text.len == 0) continue;
            var key_buf: [16]u8 = undefined;
            try jsonKey(&first, std.fmt.bufPrint(&key_buf, "R{d}", .{l}) catch unreachable);
            try jsonString(text);
        }
        try put("}}");
    }
    try put("],\"unmatched\":[");
    for (found.unmatched, 0..) |u, i| {
        if (i > 0) try result.append(gpa, ',');
        try print("{d}", .{u});
    }
    try put("]}");
}

/// Matched molecular pair fragmentations (RDKit's `rdMMPA.FragmentMol`) as
/// JSON `[[core or null, "side chains"], ...]`. Options: `min_cuts` (1),
/// `max_cuts` (3), `max_cut_bonds` (20), `pattern` (SMARTS of two atoms and
/// the bond between them).
export fn zchem_mol_mmpa(handle: *Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("matched molecular pairs");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const min_cuts = o.int(u32, "min_cuts") orelse 1;
    const max_cuts = o.int(u32, "max_cuts") orelse 3;
    if (bad_option) return -1;
    if (min_cuts == 0 or min_cuts > max_cuts or max_cuts > 16) {
        setError("need 1 <= min_cuts <= max_cuts <= 16", .{});
        return -1;
    }
    var options: zchem.mmpa.Options = .{
        .min_cuts = min_cuts,
        .max_cuts = max_cuts,
        .max_cut_bonds = o.int(u32, "max_cut_bonds") orelse 20,
    };
    if (bad_option) return -1;
    var cut: ?Query = null;
    defer if (cut) |*q| q.deinit();
    if (o.get("pattern")) |text| {
        var diag: zchem.Diagnostic = .{};
        cut = zchem.parseSmarts(gpa, text, .{ .diagnostic = &diag }) catch |err| {
            inputError(err, "SMARTS", diag);
            return -1;
        };
        if (cut.?.numAtoms() != 2) {
            setError("the cut pattern needs two atoms", .{});
            return -1;
        }
        options.pattern = &cut.?;
    }
    var found = zchem.mmpa.fragmentMol(gpa, handle, options) catch {
        oom();
        return -1;
    };
    defer found.deinit();
    (blk: {
        result.append(gpa, '[') catch |e| break :blk e;
        for (found.items, 0..) |f, i| {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            result.append(gpa, '[') catch |e| break :blk e;
            if (f.core) |c| jsonString(c) catch |e| break :blk e else put("null") catch |e| break :blk e;
            result.append(gpa, ',') catch |e| break :blk e;
            jsonString(f.chains) catch |e| break :blk e;
            result.append(gpa, ']') catch |e| break :blk e;
        }
        result.append(gpa, ']') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// Picking and clustering.

/// `n` fingerprints of `bytes` bytes each as 64-bit words (little endian,
/// zero padded).
fn fingerprintWords(arena: Allocator, fps: [*]const u8, n: usize, bytes: usize) Allocator.Error!zchem.diversity.BitVectors {
    const n_words = (bytes + 7) / 8;
    const words = try arena.alloc(u64, n * n_words);
    @memset(words, 0);
    for (0..n) |i| {
        const row = std.mem.sliceAsBytes(words[i * n_words ..][0..n_words]);
        @memcpy(row[0..bytes], fps[i * bytes ..][0..bytes]);
    }
    return .{ .n_words = n_words, .words = words };
}

/// MaxMin picking (RDKit's `MaxMinPicker`) of `n_pick` of the `n`
/// fingerprints of `bytes` bytes each stored one after the other at `fps`
/// (distance 1 - Tanimoto), the first from a Mersenne Twister seeded with
/// `seed`. The picked indices as a JSON array.
export fn zchem_max_min_pick(fps: [*]const u8, n: usize, bytes: usize, n_pick: usize, seed: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("picking");
        return -1;
    }
    if (n == 0 or bytes == 0 or n_pick > n) {
        setError("cannot pick {d} of {d} fingerprints", .{ n_pick, n });
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const set = fingerprintWords(arena_state.allocator(), fps, n, bytes) catch {
        oom();
        return -1;
    };
    const picks = zchem.diversity.maxMinPick(gpa, zchem.diversity.Distance.tanimoto(&set), @intCast(n), @intCast(n_pick), .{ .seed = seed }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("picking failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer gpa.free(picks);
    (blk: {
        result.append(gpa, '[') catch |e| break :blk e;
        for (picks, 0..) |p, i| {
            if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
            print("{d}", .{p}) catch |e| break :blk e;
        }
        result.append(gpa, ']') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

/// Butina clustering (RDKit's `Butina.ClusterData`) of the fingerprints
/// (stored as for `zchem_max_min_pick`): items within `cutoff` (1 - Tanimoto)
/// are neighbours. Flag 1 updates the neighbour counts after each cluster
/// (`reordering`). JSON array of clusters, each the centroid followed by its
/// members, in RDKit's order.
export fn zchem_butina_cluster(fps: [*]const u8, n: usize, bytes: usize, cutoff: f64, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("clustering");
        return -1;
    }
    if (n == 0) return textResult("[]");
    if (bytes == 0) {
        setError("empty fingerprints", .{});
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const set = fingerprintWords(arena_state.allocator(), fps, n, bytes) catch {
        oom();
        return -1;
    };
    var clusters = zchem.diversity.butina(gpa, n, zchem.diversity.Distance.tanimoto(&set), cutoff, .{ .reordering = flags & 1 != 0 }) catch {
        oom();
        return -1;
    };
    defer clusters.deinit();
    (blk: {
        result.append(gpa, '[') catch |e| break :blk e;
        for (0..clusters.len()) |c| {
            if (c > 0) result.append(gpa, ',') catch |e| break :blk e;
            result.append(gpa, '[') catch |e| break :blk e;
            for (clusters.get(c), 0..) |m, i| {
                if (i > 0) result.append(gpa, ',') catch |e| break :blk e;
                print("{d}", .{m}) catch |e| break :blk e;
            }
            result.append(gpa, ']') catch |e| break :blk e;
        }
        result.append(gpa, ']') catch |e| break :blk e;
    }) catch {
        oom();
        return -1;
    };
    return done();
}

// ---------------------------------------------------------------------------
// 3D descriptors, surfaces, shape and conformer comparison (full profile).

fn geometryError(err: anyerror, what: []const u8) void {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("{s}: the molecule has no coordinates", .{what}),
        else => setError("{s}: {s}", .{ what, @errorName(err) }),
    }
}

fn jsonNumbers(values: []const f64) Allocator.Error!void {
    try put("[");
    for (values, 0..) |x, i| {
        if (i > 0) try put(",");
        try jsonNumber(x);
    }
    try put("]");
}

/// Writes a JSON object of named numbers.
fn jsonFields(names: []const []const u8, values: []const f64) Allocator.Error!void {
    try put("{");
    var first = true;
    for (names, values) |name, x| {
        try jsonKey(&first, name);
        try jsonNumber(x);
    }
    try put("}");
}

/// RDKit's `Descriptors3D` as a JSON object. Flag 1 weighs every atom 1.
export fn zchem_mol_descriptors3d(handle: *const Mol, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("3D descriptors");
        return -1;
    }
    const d = zchem.descriptors3d.compute(handle, .{ .use_atomic_masses = flags & 1 == 0 }) catch |err| {
        geometryError(err, "3D descriptors");
        return -1;
    };
    jsonFields(&zchem.descriptors3d.Descriptors.names, &d.values()) catch return failOom();
    return done();
}

/// A descriptor vector as a JSON array: 0 AUTOCORR2D, 1 AUTOCORR3D, 2 RDF,
/// 3 MORSE, 4 WHIM, 5 GETAWAY, with RDKit's default parameters.
export fn zchem_mol_descriptor_vector(handle: *const Mol, kind: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("descriptor vectors");
        return -1;
    }
    const v = zchem.descriptors3d_vectors;
    var buf: [v.getaway_len]f64 = undefined;
    const len: usize = switch (kind) {
        0 => zchem.autocorr2d.len,
        1 => v.autocorr3d_len,
        2 => v.rdf_len,
        3 => v.morse_len,
        4 => v.whim_len,
        5 => v.getaway_len,
        else => {
            setError("unknown descriptor vector {d}", .{kind});
            return -1;
        },
    };
    (switch (kind) {
        0 => zchem.autocorr2d.compute(gpa, handle, buf[0..zchem.autocorr2d.len]),
        1 => v.autocorr3d(gpa, handle, buf[0..v.autocorr3d_len]),
        2 => v.rdf(gpa, handle, buf[0..v.rdf_len]),
        3 => v.morse(gpa, handle, buf[0..v.morse_len]),
        4 => v.whim(gpa, handle, v.whim_default_threshold, buf[0..v.whim_len]),
        else => v.getaway(gpa, handle, 2, buf[0..v.getaway_len]),
    }) catch |err| {
        geometryError(err, "descriptor vector");
        return -1;
    };
    const values: []const f64 = buf[0..len];
    jsonNumbers(values) catch return failOom();
    return done();
}

/// RDKit's Coulomb matrix as a JSON array of rows.
export fn zchem_mol_coulomb_matrix(handle: *const Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("the Coulomb matrix");
        return -1;
    }
    const m = zchem.descriptors3d_vectors.coulombMatrix(gpa, handle) catch |err| {
        geometryError(err, "Coulomb matrix");
        return -1;
    };
    defer gpa.free(m);
    const n = handle.numAtoms();
    put("[") catch return failOom();
    for (0..n) |i| {
        if (i > 0) put(",") catch return failOom();
        jsonNumbers(m[i * n ..][0..n]) catch return failOom();
    }
    put("]") catch return failOom();
    return done();
}

/// Shrake-Rupley surface area as JSON: total, polar, apolar, atoms.
export fn zchem_mol_sasa(handle: *const Mol, probe_radius: f64, n_points: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("surface areas");
        return -1;
    }
    const radii = zchem.sasa.vdwRadii(gpa, handle) catch return failOom();
    defer gpa.free(radii);
    var found = zchem.sasa.compute(gpa, handle, radii, .{ .probe_radius = probe_radius, .n_points = n_points }) catch |err| {
        geometryError(err, "surface area");
        return -1;
    };
    defer found.deinit();
    writeSasa(&found) catch return failOom();
    return done();
}

fn writeSasa(found: *const zchem.sasa.Result) Allocator.Error!void {
    try print("{{\"total\":", .{});
    try jsonNumber(found.total);
    try put(",\"polar\":");
    try jsonNumber(found.polar);
    try put(",\"apolar\":");
    try jsonNumber(found.apolar);
    try put(",\"atoms\":");
    try jsonNumbers(found.atoms);
    try put("}");
}

/// RDKit's `DoubleCubicLatticeVolume` as a JSON object.
export fn zchem_mol_dclv(handle: *const Mol, probe_radius: f64) i32 {
    resetResult();
    if (!full) {
        unavailable("lattice volumes");
        return -1;
    }
    const r = zchem.dclv.compute(gpa, handle, null, .{ .probe_radius = probe_radius }) catch |err| {
        geometryError(err, "lattice volume");
        return -1;
    };
    jsonFields(
        &.{ "surfaceArea", "volume", "vdwVolume", "compactness", "packingDensity", "polarSurfaceArea", "polarVolume" },
        &.{ r.surface_area, r.volume, r.vdw_volume, r.compactness, r.packing_density, r.polar_surface_area, r.polar_volume },
    ) catch return failOom();
    return done();
}

var usr_model: ?zchem.usr.Model = null;

/// USR (12 values) or, with `cat` set, USRCAT (60 values) as a JSON array.
export fn zchem_mol_usr(handle: *Mol, cat: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("USR");
        return -1;
    }
    if (cat == 0) {
        const values = zchem.usr.usr(gpa, handle) catch |err| {
            geometryError(err, "USR");
            return -1;
        };
        jsonNumbers(&values) catch return failOom();
        return done();
    }
    if (usr_model == null) usr_model = zchem.usr.Model.init(gpa) catch return failOom();
    const values = zchem.usr.usrcat(gpa, &usr_model.?, handle, null) catch |err| {
        geometryError(err, "USRCAT");
        return -1;
    };
    defer gpa.free(values);
    jsonNumbers(values) catch return failOom();
    return done();
}

/// `GetUSRScore` of two descriptors of n doubles each; `weights` (0 for
/// none) has n / 12. NaN on failure.
export fn zchem_usr_score(a: [*]align(1) const f64, b: [*]align(1) const f64, n: usize, weights: ?[*]align(1) const f64) f64 {
    clearError();
    if (!full) {
        unavailable("USR");
        return fail(f64);
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const copies = arena.alloc(f64, 2 * n + n / 12) catch {
        oom();
        return fail(f64);
    };
    for (0..n) |i| {
        copies[i] = a[i];
        copies[n + i] = b[i];
    }
    var w: ?[]const f64 = null;
    if (weights) |p| {
        for (0..n / 12) |i| copies[2 * n + i] = p[i];
        w = copies[2 * n ..];
    }
    return zchem.usr.score(copies[0..n], copies[n .. 2 * n], w) catch {
        setError("USR descriptors need the same length, a multiple of 12", .{});
        return fail(f64);
    };
}

/// A shape measure of two molecules as placed: 0 Tanimoto distance, 1
/// Tversky index, 2 protrude distance, 3 Tanimoto distance on principal
/// axes. Flags: 1 counts hydrogens, 2 keeps the order (protrude), 4 tries
/// the half turns (oriented). NaN on failure.
export fn zchem_shape_distance(a: *const Mol, b: *const Mol, measure: u32, flags: u32, alpha: f64, beta: f64) f64 {
    clearError();
    if (!full) {
        unavailable("shape comparison");
        return fail(f64);
    }
    const options: zchem.shape.Options = .{ .ignore_hs = flags & 1 == 0, .allow_reordering = flags & 2 == 0 };
    const s = zchem.shape;
    return (switch (measure) {
        0 => s.tanimotoDist(gpa, a, b, options),
        1 => s.tverskyIndex(gpa, a, b, alpha, beta, options),
        2 => s.protrudeDist(gpa, a, b, options),
        3 => s.orientedTanimotoDist(gpa, a, b, options, flags & 4 != 0),
        else => {
            setError("unknown shape measure {d}", .{measure});
            return fail(f64);
        },
    }) catch |err| {
        geometryError(err, "shape comparison");
        return fail(f64);
    };
}

/// Torsion fingerprint deviation between two sets of coordinates of one
/// molecule; NaN on failure. Flags: 1 `spec` normalization, 2 no weights,
/// 4 torsions next to triple bonds too.
export fn zchem_mol_tfd(a: *Mol, b: *Mol, flags: u32) f64 {
    clearError();
    if (!full) {
        unavailable("TFD");
        return fail(f64);
    }
    return zchem.tfd.tfdBetweenMolecules(gpa, a, b, .{
        .max_dev = if (flags & 1 != 0) .spec else .equal,
        .use_weights = flags & 2 == 0,
        .ignore_colinear_bonds = flags & 4 == 0,
    }) catch |err| {
        switch (err) {
            error.DifferentMolecules => setError("TFD: the two are not the same molecule", .{}),
            error.NoCentralBond => setError("TFD: the molecule has no central bond", .{}),
            else => geometryError(err, "TFD"),
        }
        return fail(f64);
    };
}

fn o3aRmsd(found: *const zchem.o3a.Result, probe: *Mol, ref: *const Mol, move: bool) zchem.o3a.Error!f64 {
    if (move) return found.apply(probe, ref);
    return (try found.transform(probe, ref)).rmsd;
}

/// Open3DAlign: moves the probe onto the reference and writes
/// `{"score":..,"rmsd":..}`. Flags: 1 Crippen instead of MMFF94, 2 mirror
/// image allowed, 4 local only, 8 leaves the probe where it is.
export fn zchem_mol_o3a(probe: *Mol, ref: *Mol, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("Open3DAlign");
        return -1;
    }
    const options: zchem.o3a.Options = .{ .reflect = flags & 2 != 0, .local_only = flags & 4 != 0 };
    var found = (if (flags & 1 != 0) blk: {
        const model = crippen_model.get() catch return failOom();
        break :blk zchem.o3a.computeCrippenWith(gpa, model, probe, ref, options);
    } else zchem.o3a.computeMmff(gpa, probe, ref, options)) catch |err| {
        if (err == error.MissingAtomTypes) setError("Open3DAlign: MMFF94 has no parameters for a molecule", .{}) else geometryError(err, "Open3DAlign");
        return -1;
    };
    defer found.deinit();
    const rmsd = o3aRmsd(&found, probe, ref, flags & 8 == 0) catch |err| {
        geometryError(err, "Open3DAlign");
        return -1;
    };
    jsonFields(&.{ "score", "rmsd" }, &.{ found.score, rmsd }) catch return failOom();
    return done();
}

// ---------------------------------------------------------------------------
// RASCAL, Fraggle, scaffold trees and networks, molzip, enumeration,
// abbreviations, reaction templates (full profile).

/// RASCAL's MCES of two molecules as JSON: smarts, similarity, num_bonds,
/// num_atoms, timed_out. Options are the field names of `rascal.Options`
/// this reads below.
export fn zchem_rascal_mces(a: *Mol, b: *Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("RASCAL");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const options: zchem.rascal.Options = .{
        .similarity_threshold = o.float("similarity_threshold") orelse 0.7,
        .ring_matches_ring_only = o.flag("ring_matches_ring_only"),
        .complete_smallest_rings = o.flag("complete_smallest_rings"),
        .exact_connections_match = o.flag("exact_connections_match"),
        .single_largest_frag = o.flag("single_largest_frag"),
        .ignore_bond_orders = o.flag("ignore_bond_orders"),
        .complete_aromatic_rings = !o.flag("partial_aromatic_rings"),
        .ignore_atom_aromaticity = !o.flag("match_atom_aromaticity"),
        .canonical_order = o.flag("canonical_order"),
        .max_steps = o.int(u64, "max_steps") orelse 0,
    };
    if (bad_option) return -1;
    var found = zchem.rascal.findMces(gpa, a, b, options) catch return failOom();
    defer found.deinit();
    const best: zchem.rascal.Result = if (found.items.len > 0) found.items[0] else .{};
    writeMces(&best) catch return failOom();
    return done();
}

fn writeMces(best: *const zchem.rascal.Result) Allocator.Error!void {
    try put("{\"smarts\":");
    try jsonString(best.smarts);
    try put(",\"similarity\":");
    try jsonNumber(best.similarity);
    try print(",\"num_bonds\":{d},\"num_atoms\":{d},\"timed_out\":{}}}", .{ best.bond_matches.len, best.atom_matches.len, best.timed_out });
}

/// Fraggle similarity of `handle` to `query` as JSON: similarity, fragment
/// (null when the similarity is 0).
export fn zchem_fraggle_similarity(query: *Mol, handle: *Mol, tversky_threshold: f64) i32 {
    resetResult();
    if (!full) {
        unavailable("Fraggle");
        return -1;
    }
    var found = zchem.fraggle.similarity(gpa, query, handle, .{ .tversky_threshold = tversky_threshold }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.UnreadableFragment => setError("Fraggle: a fragment of the query cannot be read back", .{}),
        }
        return -1;
    };
    defer found.deinit(gpa);
    writeFraggle(&found) catch return failOom();
    return done();
}

fn writeFraggle(found: *const zchem.fraggle.Result) Allocator.Error!void {
    try put("{\"similarity\":");
    try jsonNumber(found.similarity);
    try put(",\"fragment\":");
    if (found.fragment) |f| try jsonString(f) else try put("null");
    try put("}");
}

/// The scaffold tree as a JSON array of {smiles, num_rings, rule}. Flag 1
/// applies the paper's rule 7.
export fn zchem_mol_scaffold_tree(handle: *Mol, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("scaffold trees");
        return -1;
    }
    const chain = zchem.scaffold_tree.treeWith(gpa, handle, .{ .rule7 = flags & 1 != 0 }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("scaffold tree: {s}", .{@errorName(err)});
        return -1;
    };
    defer zchem.scaffold_tree.freeScaffolds(gpa, chain);
    writeTree(chain) catch return failOom();
    return done();
}

fn writeTree(chain: []const zchem.scaffold_tree.Scaffold) Allocator.Error!void {
    try put("[");
    for (chain, 0..) |s, i| {
        if (i > 0) try put(",");
        try put("{\"smiles\":");
        try jsonString(s.smiles);
        try print(",\"num_rings\":{d},\"rule\":", .{s.n_rings});
        try jsonString(s.rule.name());
        try put("}");
    }
    try put("]");
}

/// The scaffold network of the molecules as JSON: nodes, counts,
/// mol_counts, edges ([from, to, type]). The flags are those of the C
/// interface (`ZCHEM_NETWORK_*`).
export fn zchem_scaffold_network(mols: [*]const u32, n: usize, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("scaffold networks");
        return -1;
    }
    var params: zchem.scaffold_network.Params = if (flags & 512 != 0) .brics() else .{};
    params.include_generic_scaffolds = flags & 1 == 0;
    params.include_generic_bond_scaffolds = flags & 2 != 0;
    params.include_scaffolds_without_attachments = flags & 4 == 0;
    params.include_scaffolds_with_attachments = flags & 8 == 0;
    if (flags & 16 != 0) params.keep_only_first_fragment = false;
    params.prune_before_fragmenting = flags & 32 == 0;
    params.flatten_isotopes = flags & 64 == 0;
    params.flatten_chirality = flags & 128 == 0;
    params.flatten_keep_largest = flags & 256 == 0;

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = handleList(arena, mols, n) catch return failOom();
    const inputs = arena.alloc(zchem.scaffold_network.Generator.Input, n) catch return failOom();
    for (list, inputs) |m, *slot| slot.* = .{ .mol = m };
    var generator = zchem.scaffold_network.Generator.init(gpa, params) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("scaffold network: {s}", .{@errorName(err)});
        return -1;
    };
    defer generator.deinit();
    var net = generator.create(gpa, inputs) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NothingIncluded => setError("scaffold network: scaffolds with or without attachment points must be included", .{}),
            else => setError("scaffold network: {s}", .{@errorName(err)}),
        }
        return -1;
    };
    defer net.deinit();
    writeNetwork(&net) catch return failOom();
    return done();
}

fn writeNetwork(net: *const zchem.scaffold_network.Network) Allocator.Error!void {
    try put("{\"nodes\":");
    try jsonStringList(@ptrCast(net.nodes.items));
    try put(",\"counts\":[");
    for (net.counts.items, 0..) |c, i| try print("{s}{d}", .{ if (i > 0) "," else "", c });
    try put("],\"mol_counts\":[");
    for (0..net.nodes.items.len) |i| try print("{s}{d}", .{ if (i > 0) "," else "", net.molCount(i) });
    try put("],\"edges\":[");
    for (net.edges.items, 0..) |e, i| try print("{s}[{d},{d},\"{s}\"]", .{ if (i > 0) "," else "", e.begin, e.end, e.type.name() });
    try put("]}");
}

/// Joins molecules at dummy atoms with the same label: 0 atom maps, 1
/// isotopes, 2 the labels of `FragmentOnBonds`.
export fn zchem_molzip(mols: [*]const u32, n: usize, label: u32) ?*Mol {
    clearError();
    if (!full) {
        unavailable("molzip");
        return null;
    }
    const which: zchem.molzip.Label = switch (label) {
        0 => .atom_map,
        1 => .isotope,
        2 => .fragment_on_bonds,
        else => {
            setError("unknown molzip label {d}", .{label});
            return null;
        },
    };
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const list = handleList(arena_state.allocator(), mols, n) catch {
        oom();
        return null;
    };
    const zipped = zchem.molzip.zip(gpa, @ptrCast(list), .{ .label = which, .real_atom_labels = true }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidLabels => setError("molzip: the labels do not pair up (each needs two atoms with one neighbour)", .{}),
            error.DuplicateBond => setError("molzip: the atoms to join are bonded already", .{}),
        }
        return null;
    };
    return wrapMol(zipped);
}

/// The molecules a Molfile (format 0) or CXSMILES line (format 1) with
/// position variation, link nodes or repeat units stands for; the handles
/// are in the result as for `zchem_mol_fragments`.
export fn zchem_enumerate(text: [*]const u8, len: usize, format: u32, max_per_operation: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("enumeration");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var raw = switch (format) {
        0 => blk: {
            var diag: zchem.molfile.Diagnostic = .{};
            break :blk zchem.molfile.parseRaw(arena, text[0..len], &diag) catch |err| {
                if (err == error.OutOfMemory) oom() else setError("invalid Molfile: {s}", .{if (diag.message.len != 0) diag.message else @errorName(err)});
                return -1;
            };
        },
        1 => blk: {
            var diag: zchem.Diagnostic = .{};
            break :blk zchem.mol_enumerator.rawFromCxsmiles(arena, std.mem.trim(u8, text[0..len], " \t\r\n"), .{ .diagnostic = &diag }) catch |err| {
                inputError(err, "SMILES", diag);
                return -1;
            };
        },
        else => {
            setError("unknown input format {d}", .{format});
            return -1;
        },
    };
    var ediag: zchem.mol_enumerator.Diagnostic = .{};
    var found = zchem.mol_enumerator.enumerate(gpa, &raw, .{ .max_per_operation = if (max_per_operation == 0) 1000 else max_per_operation }, &ediag) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.CannotEnumerate => setError("cannot enumerate: {s}", .{ediag.message}),
        }
        return -1;
    };
    defer found.deinit();
    return storeClones(found.mols);
}

var abbreviation_groups: ?zchem.abbreviations.Definitions = null;
var abbreviation_linkers: ?zchem.abbreviations.Definitions = null;

/// Replaces groups by labelled dummy atoms in place (flag 1: the linkers).
export fn zchem_mol_abbreviate(handle: *Mol, flags: u32, max_coverage: f64) i32 {
    clearError();
    if (!full) {
        unavailable("abbreviations");
        return -1;
    }
    const slot = if (flags & 1 != 0) &abbreviation_linkers else &abbreviation_groups;
    if (slot.* == null) {
        slot.* = (if (flags & 1 != 0) zchem.abbreviations.defaultLinkers(gpa) else zchem.abbreviations.defaultAbbreviations(gpa)) catch return failOom();
    }
    zchem.abbreviations.condense(gpa, handle, slot.*.?.items, max_coverage) catch return failOom();
    return 0;
}

var template_extractor: ?zchem.reaction_template.Extractor = null;

/// The retro template of an atom-mapped reaction SMILES as text.
export fn zchem_reaction_template(text: [*]const u8, len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("template extraction");
        return -1;
    }
    if (template_extractor == null) template_extractor = zchem.reaction_template.Extractor.init(gpa) catch return failOom();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const outcome = template_extractor.?.extractReactionSmiles(arena_state.allocator(), text[0..len]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NotAReaction => setError("not a reaction SMILES (reactants>agents>products)", .{}),
        }
        return -1;
    };
    switch (outcome) {
        .template => |t| return textResult(t.reaction_smarts),
        .failure => |f| {
            setError("no template: {s}", .{switch (f) {
                .unreadable => "a molecule cannot be read",
                .too_many_unmapped => "a product has more than five unmapped atoms",
                .no_change => "no mapped atom changes",
                .inconsistent_stereo => "the tetrahedral marks of a fragment are inconsistent",
                .invalid => "the template is not a valid reaction",
            }});
            return -1;
        },
    }
}

/// Applies a retro template to a SMILES: a JSON array of precursor sets.
export fn zchem_retro_run(template: [*]const u8, template_len: usize, smiles: [*]const u8, smiles_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("retro templates");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const outcomes = zchem.reaction_retro.runText(arena_state.allocator(), template[0..template_len], smiles[0..smiles_len]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidTemplate => setError("invalid template", .{}),
            error.InvalidReactant => setError("invalid SMILES", .{}),
            error.ReactantCountMismatch => setError("the template needs exactly one reactant template", .{}),
        }
        return -1;
    };
    jsonStringList(outcomes) catch return failOom();
    return done();
}

// ---------------------------------------------------------------------------
// Dataset tools: featurization and splits (full profile).

const FeaturizerHandle = struct {
    spec: zchem.featurize.Spec,
    featurizer: *zchem.featurize.Featurizer,
};

/// A featurizer for a spec string; 0 on failure. The `mordred` block works
/// in every full build: the featurizer brings mordred's code with it.
export fn zchem_featurizer_new(text: [*]const u8, len: usize) ?*FeaturizerHandle {
    clearError();
    if (!full) {
        unavailable("featurization");
        return null;
    }
    var diag: zchem.featurize.Diagnostic = .{};
    var spec = zchem.featurize.Spec.parse(gpa, text[0..len], &diag) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("invalid featurizer spec: {s}", .{diag.message()});
        return null;
    };
    const handle = gpa.create(FeaturizerHandle) catch {
        spec.deinit();
        oom();
        return null;
    };
    handle.spec = spec;
    handle.featurizer = zchem.featurize.Featurizer.create(gpa, handle.spec) catch {
        handle.spec.deinit();
        gpa.destroy(handle);
        oom();
        return null;
    };
    return handle;
}

export fn zchem_featurizer_free(handle: ?*FeaturizerHandle) void {
    // No featurizer exists in a build without the full profile; the checks
    // of this kind below keep its code out of that build.
    if (!full) return;
    const h = handle orelse return;
    h.featurizer.destroy();
    h.spec.deinit();
    gpa.destroy(h);
}

export fn zchem_featurizer_columns(handle: *const FeaturizerHandle) u32 {
    if (!full) return 0;
    return @intCast(handle.featurizer.n_columns);
}

export fn zchem_featurizer_all_bits(handle: *const FeaturizerHandle) u32 {
    if (!full) return 0;
    return @intFromBool(handle.spec.allBits());
}

/// The column names as a JSON array.
export fn zchem_featurizer_column_names(handle: *const FeaturizerHandle) i32 {
    resetResult();
    if (!full) {
        unavailable("featurization");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const names = handle.spec.columnNames(arena_state.allocator()) catch return failOom();
    jsonStringList(names) catch return failOom();
    return done();
}

/// The row of a molecule as little-endian doubles in the result buffer;
/// returns the number of bytes.
export fn zchem_featurizer_compute(handle: *const FeaturizerHandle, mol: *Mol) i32 {
    resetResult();
    if (!full) {
        unavailable("featurization");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const row = arena.alloc(f64, handle.featurizer.n_columns) catch return failOom();
    handle.featurizer.compute(arena, mol, row) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidFingerprintSize => setError("invalid fingerprint size in the spec", .{}),
        }
        return -1;
    };
    result.appendSlice(gpa, std.mem.sliceAsBytes(row)) catch return failOom();
    return done();
}

/// Splits molecules into sets or folds: one byte per molecule in the result
/// buffer. `method` is 0 random, 1 scaffold, 2 scaffold_balanced, 3 groups,
/// 4 stratified, 5 time; `groups` (u32 per molecule) and `values` (f64 per
/// molecule) are 0 when the method does not read them. Options: `fractions`
/// (comma-separated), `seed`, `folds`, `generic_scaffold`.
export fn zchem_split(mols: [*]const u32, n: usize, method: u32, groups: ?[*]align(1) const u32, values: ?[*]align(1) const f64, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("dataset splits");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const seed = o.int(u64, "seed") orelse 0;
    const folds = o.int(u32, "folds") orelse 0;
    if (bad_option) return -1;
    var fraction_buf: [3]f64 = .{ 0.8, 0.1, 0.1 };
    var n_fractions: usize = 3;
    if (o.get("fractions")) |text| {
        n_fractions = 0;
        var parts = std.mem.splitScalar(u8, text, ',');
        while (parts.next()) |part| {
            if (n_fractions == 3) {
                setError("split: two or three fractions", .{});
                return -1;
            }
            fraction_buf[n_fractions] = std.fmt.parseFloat(f64, part) catch {
                setError("invalid value for option fractions: '{s}'", .{text});
                return -1;
            };
            n_fractions += 1;
        }
    }

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = handleList(arena, mols, n) catch return failOom();
    const keys = arena.alloc([]const u8, n) catch return failOom();
    for (list, keys) |m, *k| k.* = zchem.writeSmiles(arena, m, .{}) catch return failOom();
    var items: zchem.dataset_split.Items = .{ .keys = keys };
    const ids = arena.alloc(u32, n) catch return failOom();
    const split_method: zchem.dataset_split.Method = switch (method) {
        0 => .random,
        1, 2 => blk: {
            const labels = arena.alloc([]const u8, n) catch return failOom();
            for (list, labels) |m, *l| {
                l.* = zchem.dataset_split.scaffoldKey(arena, m, o.flag("generic_scaffold")) catch |err| {
                    if (err == error.OutOfMemory) oom() else setError("split: no scaffold for a molecule: {s}", .{@errorName(err)});
                    return -1;
                };
            }
            items.group_keys = zchem.dataset_split.groupLabels(arena, labels, ids) catch return failOom();
            items.groups = ids;
            break :blk if (method == 1) .scaffold else .scaffold_balanced;
        },
        3, 4 => blk: {
            const given = groups orelse {
                setError("this split method needs a group for every molecule", .{});
                return -1;
            };
            // Group labels numbered from 0 without gaps, by value.
            const sorted = arena.alloc(u32, n) catch return failOom();
            for (sorted, 0..) |*s, i| s.* = given[i];
            std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
            var count: usize = 0;
            for (sorted) |v| {
                if (count == 0 or sorted[count - 1] != v) {
                    sorted[count] = v;
                    count += 1;
                }
            }
            for (ids, 0..) |*id, i| id.* = @intCast(std.mem.indexOfScalar(u32, sorted[0..count], given[i]).?);
            if (method == 4) {
                items.classes = ids;
                break :blk .stratified;
            }
            const group_keys = arena.alloc([]const u8, count) catch return failOom();
            const seen = arena.alloc(bool, count) catch return failOom();
            @memset(seen, false);
            for (ids, keys) |g, key| {
                if (!seen[g] or std.mem.lessThan(u8, key, group_keys[g])) group_keys[g] = key;
                seen[g] = true;
            }
            items.groups = ids;
            items.group_keys = group_keys;
            break :blk .cluster;
        },
        5 => blk: {
            const given = values orelse {
                setError("the time split needs a value for every molecule", .{});
                return -1;
            };
            const copy = arena.alloc(f64, n) catch return failOom();
            for (copy, 0..) |*v, i| v.* = given[i];
            items.values = copy;
            break :blk .time;
        },
        else => {
            setError("unknown split method {d}", .{method});
            return -1;
        },
    };
    const assigned = zchem.dataset_split.assign(arena, items, .{
        .method = split_method,
        .fractions = fraction_buf[0..n_fractions],
        .seed = seed,
        .folds = folds,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidFractions => setError("split: two or three fractions that are not negative and add up to 1", .{}),
            error.InvalidFolds => setError("split: folds must be 2 to 255, and the time split has none", .{}),
            error.MissingInput => setError("split: the method lacks its input", .{}),
        }
        return -1;
    };
    result.appendSlice(gpa, assigned) catch return failOom();
    return done();
}

/// RASCAL clusters of the molecules as a JSON array of arrays of indices
/// (flag 1: the Butina variant, clusters that do not overlap).
export fn zchem_rascal_cluster(mols: [*]const u32, n: usize, flags: u32, similarity_cutoff: f64) i32 {
    resetResult();
    if (!full) {
        unavailable("RASCAL clustering");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const handles = handleList(arena, mols, n) catch return failOom();
    // Views of the molecules in one slice, not copies to free.
    const list = arena.alloc(Mol, n) catch return failOom();
    for (handles, list) |h, *slot| slot.* = h.*;
    const options: zchem.rascal_cluster.Options = .{ .similarity_cutoff = similarity_cutoff };
    var found = (if (flags & 1 != 0)
        zchem.rascal_cluster.butinaCluster(gpa, list, options, null)
    else
        zchem.rascal_cluster.cluster(gpa, list, options, null)) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("RASCAL clustering: {s}", .{@errorName(err)});
        return -1;
    };
    defer found.deinit();
    writeClusters(found.items) catch return failOom();
    return done();
}

fn writeClusters(clusters: []const []const u32) Allocator.Error!void {
    try put("[");
    for (clusters, 0..) |members, c| {
        try put(if (c > 0) ",[" else "[");
        for (members, 0..) |m, k| try print("{s}{d}", .{ if (k > 0) "," else "", m });
        try put("]");
    }
    try put("]");
}

// ---------------------------------------------------------------------------
// Conformer sets, chemical features, pharmacophores, feature maps (full).

/// Several conformers; the handles are in the result as for
/// `zchem_mol_fragments`, lowest energy first. Options: `seed`,
/// `conformers`, `prune_rms`, `no_optimize`. Each molecule's UFF energy is
/// read with `zchem_mol_uff_energy`.
export fn zchem_mol_embed_multiple(handle: *const Mol, opt_ptr: ?[*]const u8, opt_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("3D embedding");
        return -1;
    }
    const o = opts(opt_ptr, opt_len);
    const seed = o.int(u64, "seed") orelse 42;
    const conformers = @max(o.int(u32, "conformers") orelse 10, 1);
    const prune_rms = o.float("prune_rms") orelse 0;
    if (bad_option) return -1;
    var info: zchem.embed.Diagnostic = .{};
    var set = zchem.embed.embedMultiple(gpa, handle, .{
        .seed = seed,
        .optimize = !o.flag("no_optimize"),
        .diagnostic = &info,
    }, .{ .num_conformers = conformers, .prune_rms_thresh = prune_rms }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.EmbedFailed => setError("no 3D conformer found in {d} attempts", .{info.attempts}),
        }
        return -1;
    };
    defer set.deinit();
    for (set.conformers) |c| {
        var copy = set.mol.clone(gpa) catch {
            freeStoredHandles();
            return failOom();
        };
        copy.setCoords(c.coords, true) catch {
            copy.deinit();
            freeStoredHandles();
            return failOom();
        };
        var one = [_]Mol{copy};
        if (storeMols(&one) < 0) return -1;
    }
    return @intCast(set.conformers.len);
}

fn conformerCoords(arena: Allocator, list: []const *Mol) ?[]const []const zchem.mol.Coord {
    const slices = arena.alloc([]const zchem.mol.Coord, list.len) catch {
        oom();
        return null;
    };
    for (list, slices, 0..) |m, *slot, i| {
        const coords = m.coords orelse {
            setError("conformer {d} has no coordinates", .{i});
            return null;
        };
        if (coords.len != list[0].numAtoms()) {
            setError("conformer {d} has another number of atoms than the first", .{i});
            return null;
        }
        slot.* = coords;
    }
    return slices;
}

/// The RMSD (kind 0) or TFD (kind 1) between every two conformers as a
/// JSON array, the lower triangle row by row. flags as in the C interface.
export fn zchem_conformer_matrix(mols: [*]const u32, n: usize, kind: u32, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("conformer matrices");
        return -1;
    }
    if (n == 0) return textResult("[]");
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = handleList(arena, mols, n) catch return failOom();
    const slices = conformerCoords(arena, list) orelse return -1;
    const matrix = (if (kind == 0)
        zchem.conformers.rmsdMatrix(arena, null, list[0], slices, .{ .heavy_atoms_only = flags & 1 == 0, .symmetry = flags & 2 == 0 })
    else
        zchem.tfd.tfdMatrix(arena, list[0], slices, .{
            .max_dev = if (flags & 1 != 0) .spec else .equal,
            .use_weights = flags & 2 == 0,
            .ignore_colinear_bonds = flags & 4 == 0,
        })) catch |err| {
        if (err == error.NoCentralBond) setError("TFD: the molecule has no central bond", .{}) else geometryError(err, "conformer matrix");
        return -1;
    };
    jsonNumbers(matrix) catch return failOom();
    return done();
}

/// Butina clusters of n items from the lower triangle of their distances
/// (doubles): a JSON array of clusters, the centroid first.
export fn zchem_cluster_distances(distances: [*]align(1) const f64, n: usize, cutoff: f64, flags: u32) i32 {
    resetResult();
    if (!full) {
        unavailable("clustering");
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // The triangle of 2^16 items or more has more entries than a wasm32
    // address space has room for doubles.
    if (n > std.math.maxInt(u16)) {
        setError("too many items to cluster: {d}", .{n});
        return -1;
    }
    const values = arena.alloc(f64, n * (n -| 1) / 2) catch return failOom();
    for (values, 0..) |*v, i| v.* = distances[i];
    const condensed: zchem.diversity.Condensed = .{ .values = values };
    var clusters = zchem.diversity.butina(gpa, n, condensed.distance(), cutoff, .{ .reordering = flags & 1 != 0 }) catch return failOom();
    defer clusters.deinit();
    put("[") catch return failOom();
    for (0..clusters.len()) |c| {
        put(if (c > 0) ",[" else "[") catch return failOom();
        for (clusters.get(c), 0..) |m, k| print("{s}{d}", .{ if (k > 0) "," else "", m }) catch return failOom();
        put("]") catch return failOom();
    }
    put("]") catch return failOom();
    return done();
}

var base_features: ?zchem.features.Factory = null;

fn baseFeatures() Allocator.Error!*const zchem.features.Factory {
    if (base_features == null) base_features = try zchem.features.Factory.initBase(gpa);
    return &base_features.?;
}

/// The chemical features as a JSON array of {family, type, atoms,
/// position}; `family` (length 0: all) keeps one family.
export fn zchem_mol_features(handle: *Mol, family: [*]const u8, family_len: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("chemical features");
        return -1;
    }
    const factory = baseFeatures() catch return failOom();
    var list = factory.features(gpa, handle, .{ .family = if (family_len > 0) family[0..family_len] else null }) catch return failOom();
    defer list.deinit();
    writeFeatureList(list.items) catch return failOom();
    return done();
}

fn writeFeatureList(items: []const zchem.features.Feature) Allocator.Error!void {
    try put("[");
    for (items, 0..) |f, i| {
        if (i > 0) try put(",");
        try put("{\"family\":");
        try jsonString(f.family);
        try put(",\"type\":");
        try jsonString(f.name);
        try put(",\"atoms\":[");
        for (f.atoms, 0..) |atom, k| try print("{s}{d}", .{ if (k > 0) "," else "", atom });
        try put("],\"position\":");
        if (f.position) |p| try jsonNumbers(&p) else try put("null");
        try put("}");
    }
    try put("]");
}

/// The matches of a pharmacophore as JSON: an array of matches, each an
/// array of [family, atoms]. `families` is comma-separated; `bounds` holds
/// n_bounds groups of four doubles (feature, feature, lowest, highest).
/// Flag 1 ignores the distances.
export fn zchem_mol_pharmacophore_matches(handle: *Mol, families: [*]const u8, families_len: usize, bounds: ?[*]align(1) const f64, n_bounds: usize, flags: u32, limit: usize) i32 {
    resetResult();
    if (!full) {
        unavailable("pharmacophores");
        return -1;
    }
    const factory = baseFeatures() catch return failOom();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var specs: std.ArrayList(zchem.pharm3d.Feature) = .empty;
    var names = std.mem.splitScalar(u8, families[0..families_len], ',');
    while (names.next()) |raw| {
        const name = std.mem.trim(u8, raw, " \t");
        var known = false;
        for (factory.definitions) |d| known = known or std.mem.eql(u8, d.family, name);
        if (!known) {
            setError("unknown feature family '{s}'", .{name});
            return -1;
        }
        specs.append(arena, .{ .family = name, .pos = .{ 0, 0, 0 } }) catch return failOom();
    }
    var p = zchem.pharm3d.Pharmacophore.initUnbounded(gpa, specs.items) catch return failOom();
    defer p.deinit();
    if (bounds) |b| {
        const count: f64 = @floatFromInt(specs.items.len);
        for (0..n_bounds) |k| {
            const row = [4]f64{ b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3] };
            if (!(row[0] >= 0 and row[1] >= 0 and row[0] < count and row[1] < count and row[0] != row[1] and row[2] <= row[3])) {
                setError("bound {d}: two different features of the pharmacophore and a lowest distance not above the highest", .{k});
                return -1;
            }
            p.setLowerBound(@intFromFloat(row[0]), @intFromFloat(row[1]), row[2]) catch unreachable;
            p.setUpperBound(@intFromFloat(row[0]), @intFromFloat(row[1]), row[3]) catch unreachable;
        }
    }
    var list = factory.features(gpa, handle, .{}) catch return failOom();
    defer list.deinit();
    var matches = zchem.pharm3d.getAllPharmacophoreMatches(gpa, handle, list.items, &p, .{ .check_3d = flags & 1 == 0, .limit = limit }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NoCoordinates => setError("the molecule has no coordinates", .{}),
            error.IndexOutOfBounds => setError("pharmacophore: feature out of range", .{}),
        }
        return -1;
    };
    defer matches.deinit();
    writePharmacophoreMatches(matches.items, list.items) catch return failOom();
    return done();
}

fn writePharmacophoreMatches(matches: []const []const usize, feats: []const zchem.features.Feature) Allocator.Error!void {
    try put("[");
    for (matches, 0..) |m, mi| {
        try put(if (mi > 0) ",[" else "[");
        for (m, 0..) |fi, k| {
            try put(if (k > 0) ",[" else "[");
            try jsonString(feats[fi].family);
            try put(",[");
            for (feats[fi].atoms, 0..) |atom, ai| try print("{s}{d}", .{ if (ai > 0) "," else "", atom });
            try put("]]");
        }
        try put("]");
    }
    try put("]");
}

/// The feature map score of `probe` on the features of `ref`; NaN on
/// failure. mode: 0 all, 1 closest, 2 best.
export fn zchem_featmap_score(ref: *Mol, probe: *Mol, mode: u32) f64 {
    clearError();
    if (!full) {
        unavailable("feature maps");
        return fail(f64);
    }
    return featmapScore(ref, probe, mode) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.BadMode => setError("unknown score mode {d}", .{mode}),
            error.NoCoordinates => setError("both molecules need coordinates", .{}),
            else => setError("feature map: {s}", .{@errorName(err)}),
        }
        return fail(f64);
    };
}

fn featmapScore(ref: *Mol, probe: *Mol, mode: u32) !f64 {
    const factory = try baseFeatures();
    if (ref.coords == null or probe.coords == null) return error.NoCoordinates;
    var map = zchem.featmap.FeatMap.init(gpa);
    defer map.deinit();
    map.score_mode = switch (mode) {
        0 => .all,
        1 => .closest,
        2 => .best,
        else => return error.BadMode,
    };
    for (factory.definitions) |d| try map.setParams(d.family, .{});
    var ref_list = try factory.features(gpa, ref, .{});
    defer ref_list.deinit();
    for (ref_list.items) |f| try map.addFeature(f, 1.0);
    var probe_list = try factory.features(gpa, probe, .{});
    defer probe_list.deinit();
    const points = try gpa.alloc(zchem.featmap.Point, probe_list.items.len);
    defer gpa.free(points);
    for (probe_list.items, points) |f, *slot| slot.* = zchem.featmap.pointFromFeature(f, 0).?;
    var scored = try map.scoreFeats(gpa, points);
    defer scored.deinit();
    return scored.total;
}

// ---------------------------------------------------------------------------
// InChI (a build with `-Dwasm-inchi`).

fn inchiError(err: anyerror, diag: zchem.inchi.Diagnostic) void {
    switch (err) {
        error.OutOfMemory => oom(),
        error.InchiNotAvailable => unavailable("InChI"),
        error.InchiFailed => if (diag.len > 0) setError("InChI failed: {s}", .{diag.message()}) else setError("InChI failed", .{}),
        else => if (diag.len > 0) setError("InChI: {s}: {s}", .{ @errorName(err), diag.message() }) else setError("InChI: {s}", .{@errorName(err)}),
    }
}

/// The version of the InChI library as text.
export fn zchem_inchi_library_version() i32 {
    resetResult();
    if (!with_inchi) {
        unavailable("InChI");
        return -1;
    }
    const text = zchem.inchi.libraryVersion() catch |err| {
        inchiError(err, .{});
        return -1;
    };
    return textResult(text);
}

/// The InChI of a molecule (`key` 0) or its InChIKey (`key` 1). `options`
/// are the library's, space-separated ("FixedH RecMet").
export fn zchem_mol_to_inchi(handle: *const Mol, key: u32, options: [*]const u8, options_len: usize) i32 {
    resetResult();
    if (!with_inchi) {
        unavailable("InChI");
        return -1;
    }
    var diag: zchem.inchi.Diagnostic = .{};
    const o: zchem.inchi.Options = .{ .options = options[0..options_len], .diagnostic = &diag };
    if (key != 0) {
        const text = zchem.inchi.keyFromMol(gpa, handle, o) catch |err| {
            inchiError(err, diag);
            return -1;
        };
        return textResult(&text);
    }
    var found = zchem.inchi.fromMol(gpa, handle, o) catch |err| {
        inchiError(err, diag);
        return -1;
    };
    defer found.deinit(gpa);
    return textResult(found.inchi);
}

/// The InChIKey of an InChI string.
export fn zchem_inchi_to_key(text: [*]const u8, len: usize) i32 {
    resetResult();
    if (!with_inchi) {
        unavailable("InChI");
        return -1;
    }
    const key = zchem.inchi.keyFromInchi(gpa, text[0..len]) catch |err| {
        inchiError(err, .{});
        return -1;
    };
    return textResult(&key);
}

/// The molecule an InChI string describes.
export fn zchem_mol_from_inchi(text: [*]const u8, len: usize) ?*Mol {
    clearError();
    if (!with_inchi) {
        unavailable("InChI");
        return null;
    }
    var diag: zchem.inchi.Diagnostic = .{};
    const mol = zchem.inchi.toMol(gpa, text[0..len], .{ .diagnostic = &diag }) catch |err| {
        inchiError(err, diag);
        return null;
    };
    return wrapMol(mol);
}
