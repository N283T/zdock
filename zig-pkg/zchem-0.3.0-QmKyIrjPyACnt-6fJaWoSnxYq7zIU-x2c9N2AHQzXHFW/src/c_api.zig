//! C interface: the functions declared in `include/zchem.h`.
//!
//! Root of the `libzchem` library (`zig build lib`). Handles are allocated
//! with the C allocator, and so is everything handed to the caller, so that
//! `free` releases it. Scratch memory of a call comes from an arena that
//! lives for that call.

const std = @import("std");
const zchem = @import("root.zig");

const Allocator = std.mem.Allocator;
const Mol = zchem.Mol;
const Query = zchem.Query;
const fp = zchem.fingerprint;

const gpa = std.heap.c_allocator;
const version: [:0]const u8 = zchem.version;

/// A data field of an SD file record (`zchem_mol_set_prop`).
const Prop = struct { name: [:0]u8, value: [:0]u8 };

const MolHandle = struct {
    mol: Mol,
    /// The name line of an SD file record or document entry.
    name: ?[:0]u8 = null,
    /// The data fields, in the order they were added.
    props: std.ArrayList(Prop) = .empty,

    fn deinitMeta(self: *MolHandle) void {
        if (self.name) |n| gpa.free(n);
        for (self.props.items) |p| {
            gpa.free(p.name);
            gpa.free(p.value);
        }
        self.props.deinit(gpa);
        self.name = null;
        self.props = .empty;
    }

    fn setName(self: *MolHandle, name: []const u8) Allocator.Error!void {
        const copy = try gpa.dupeSentinel(u8, name, 0);
        if (self.name) |old| gpa.free(old);
        self.name = copy;
    }

    /// Replaces the value of the field called `key`, or adds the field.
    fn setProp(self: *MolHandle, key: []const u8, value: []const u8) Allocator.Error!void {
        const v = try gpa.dupeSentinel(u8, value, 0);
        errdefer gpa.free(v);
        for (self.props.items) |*p| {
            if (std.mem.eql(u8, p.name, key)) {
                gpa.free(p.value);
                p.value = v;
                return;
            }
        }
        const k = try gpa.dupeSentinel(u8, key, 0);
        errdefer gpa.free(k);
        try self.props.append(gpa, .{ .name = k, .value = v });
    }

    fn copyMeta(self: *MolHandle, from: *const MolHandle) Allocator.Error!void {
        if (from.name) |n| try self.setName(n);
        for (from.props.items) |p| try self.setProp(p.name, p.value);
    }
};
const QueryHandle = struct { query: Query };

threadlocal var error_buf: [512:0]u8 = @splat(0);

fn setError(comptime fmt: []const u8, args: anytype) void {
    const text = std.fmt.bufPrint(error_buf[0 .. error_buf.len - 1], fmt, args) catch error_buf[0 .. error_buf.len - 1];
    error_buf[text.len] = 0;
}

fn clearError() void {
    error_buf[0] = 0;
}

fn oom() void {
    setError("out of memory", .{});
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

/// Tables compiled on first use and shared by all threads afterwards.
fn Shared(comptime T: type) type {
    return struct {
        const State = enum(u8) { empty, building, ready };
        state: std.atomic.Value(State) = .init(.empty),
        value: T = undefined,

        fn get(self: *@This()) Allocator.Error!*const T {
            while (true) {
                switch (self.state.load(.acquire)) {
                    .ready => return &self.value,
                    .building => std.atomic.spinLoopHint(),
                    .empty => if (self.state.cmpxchgStrong(.empty, .building, .acquire, .acquire) == null) {
                        self.value = T.init(gpa) catch |err| {
                            self.state.store(.empty, .release);
                            return err;
                        };
                        self.state.store(.ready, .release);
                        return &self.value;
                    },
                }
            }
        }
    };
}

var pattern_generator: Shared(fp.pattern.Generator) = .{};
var maccs_generator: Shared(fp.maccs.Generator) = .{};
var crippen_model: Shared(zchem.crippen.Model) = .{};
var uncharger: Shared(zchem.standardize.Uncharger) = .{};
var qed_model: Shared(zchem.qed.Model) = .{};
var normalizer: Shared(zchem.standardize.Normalizer) = .{};
var mordred_calculator: Shared(zchem.mordred.Calculator) = .{};

/// The compiled patterns of the clean-up, the parents and the tautomer
/// enumerator, and RDKit's salt and solvent patterns.
const Pipeline = struct {
    standardizer: zchem.standardize.Standardizer,
    remover: zchem.standardize.FragmentRemover,

    fn init(allocator: std.mem.Allocator) !Pipeline {
        var standardizer = try zchem.standardize.Standardizer.init(allocator, .{});
        errdefer standardizer.deinit();
        return .{ .standardizer = standardizer, .remover = try zchem.standardize.FragmentRemover.init(allocator, .{}) };
    }
};
var pipeline: Shared(Pipeline) = .{};

/// NUL-terminated copies of the descriptor names.
const mordred_names_z = blk: {
    @setEvalBranchQuota(100_000);
    var out: [zchem.mordred.names.len][*:0]const u8 = undefined;
    for (zchem.mordred.names, &out) |name, *z| z.* = name ++ "";
    break :blk out;
};
var feature_patterns: Shared(fp.feature.Patterns) = .{};

fn wrapMol(mol: Mol) ?*MolHandle {
    const handle = gpa.create(MolHandle) catch {
        var m = mol;
        m.deinit();
        oom();
        return null;
    };
    handle.* = .{ .mol = mol };
    return handle;
}

/// A NUL-terminated copy the caller frees.
fn dupeString(text: []const u8) ?[*:0]u8 {
    const out = gpa.allocSentinel(u8, text.len, 0) catch {
        oom();
        return null;
    };
    @memcpy(out, text);
    return out.ptr;
}

export fn zchem_version() [*:0]const u8 {
    return version;
}

export fn zchem_last_error() [*:0]const u8 {
    return &error_buf;
}

export fn zchem_free(ptr: ?*anyopaque) void {
    std.c.free(ptr);
}

// ---------------------------------------------------------------------------
// Molecules.

/// `ZCHEM_READ_*` flags of the header.
const read_lenient: c_int = 2;
const read_rdkit_smiles: c_int = 4;

fn molFromSmiles(text: [*]const u8, len: usize, dialect: zchem.smiles_parser.Dialect) ?*MolHandle {
    return molFromSmilesWith(text, len, dialect, false);
}

fn molFromSmilesWith(text: [*]const u8, len: usize, dialect: zchem.smiles_parser.Dialect, lenient: bool) ?*MolHandle {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseSmiles(gpa, text[0..len], .{ .diagnostic = &diag, .smiles_dialect = dialect, .lenient = lenient }) catch |err| {
        inputError(err, "SMILES", diag);
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_from_smiles(text: [*]const u8, len: usize) ?*MolHandle {
    return molFromSmiles(text, len, .opensmiles);
}

export fn zchem_mol_from_rdkit_smiles(text: [*]const u8, len: usize) ?*MolHandle {
    return molFromSmiles(text, len, .rdkit);
}

export fn zchem_mol_from_molblock(text: [*]const u8, len: usize) ?*MolHandle {
    return zchem_mol_from_molblock_flags(text, len, 0);
}

export fn zchem_mol_from_smiles_flags(text: [*]const u8, len: usize, flags: c_int) ?*MolHandle {
    const dialect: zchem.smiles_parser.Dialect = if (flags & read_rdkit_smiles != 0) .rdkit else .opensmiles;
    return molFromSmilesWith(text, len, dialect, flags & read_lenient != 0);
}

export fn zchem_mol_from_molblock_flags(text: [*]const u8, len: usize, flags: c_int) ?*MolHandle {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseMolfile(gpa, text[0..len], .{ .diagnostic = &diag, .lenient = flags & read_lenient != 0 }) catch |err| {
        inputError(err, "Molfile", diag);
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_from_ccd(text: [*]const u8, len: usize, flags: c_int) ?*MolHandle {
    clearError();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cdiag: zchem.ccd.Diagnostic = .{};
    const comp = zchem.ccd.parseBlock(arena.allocator(), text[0..len], &cdiag) catch |err| {
        if (err == error.OutOfMemory) {
            oom();
        } else if (cdiag.value.len != 0) {
            setError("invalid component: {s} '{s}'", .{ cdiag.message, cdiag.value });
        } else if (cdiag.line) |line| {
            setError("invalid component: {s} (line {d})", .{ cdiag.message, line });
        } else {
            setError("invalid component: {s}", .{if (cdiag.message.len != 0) cdiag.message else @errorName(err)});
        }
        return null;
    };
    var bdiag: zchem.builder.Diagnostic = .{};
    const mol = comp.toMol(gpa, .{ .lenient = flags & read_lenient != 0, .diagnostic = &bdiag }) catch |err| {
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

export fn zchem_mol_warnings(handle: *const MolHandle) c_int {
    clearError();
    return @as(u8, @bitCast(handle.mol.warnings()));
}

export fn zchem_mol_atom_warnings(handle: *const MolHandle, index: u32) c_int {
    clearError();
    if (index >= handle.mol.numAtoms()) {
        setError("atom index {d} out of range", .{index});
        return -1;
    }
    return @as(u8, @bitCast(handle.mol.atoms.items[index].warnings));
}

export fn zchem_mol_from_bytes(bytes: [*]const u8, len: usize) ?*MolHandle {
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

export fn zchem_mol_clone(handle: *const MolHandle) ?*MolHandle {
    clearError();
    const mol = handle.mol.clone(gpa) catch {
        oom();
        return null;
    };
    const copy = wrapMol(mol) orelse return null;
    copy.copyMeta(handle) catch {
        zchem_mol_free(copy);
        oom();
        return null;
    };
    return copy;
}

export fn zchem_mol_free(handle: ?*MolHandle) void {
    const h = handle orelse return;
    h.mol.deinit();
    h.deinitMeta();
    gpa.destroy(h);
}

// ---------------------------------------------------------------------------
// Names and data fields (what SD file records carry).

/// Names and field values come back as NUL-terminated strings (and SD file
/// text as one), so a NUL in them would cut them, and every later record.
fn noNul(text: []const u8, what: []const u8) bool {
    if (std.mem.indexOfScalar(u8, text, 0) != null) {
        setError("a {s} cannot contain a NUL", .{what});
        return false;
    }
    return true;
}

/// A record whose name or fields hold a NUL (see `noNul`), with the message set.
fn recordHasNul(name: []const u8, fields: []const zchem.sdf.Field) bool {
    if (!noNul(name, "name")) return true;
    for (fields) |f| {
        if (!noNul(f.name, "field name") or !noNul(f.value, "field value")) return true;
    }
    return false;
}

/// A name or field name must stay on one line, a field name inside `> <...>`.
fn plainText(text: []const u8, what: []const u8, extra: []const u8) bool {
    if (!noNul(text, what)) return false;
    if (std.mem.indexOfAny(u8, text, "\r\n") != null or std.mem.indexOfAny(u8, text, extra) != null) {
        setError("a {s} cannot contain a line break{s}", .{ what, if (extra.len > 0) " or '>'" else "" });
        return false;
    }
    return true;
}

export fn zchem_mol_set_name(handle: *MolHandle, name: [*]const u8, len: usize) c_int {
    clearError();
    if (!plainText(name[0..len], "name", "")) return -1;
    handle.setName(name[0..len]) catch return failOom();
    return 0;
}

export fn zchem_mol_name(handle: *const MolHandle) [*:0]const u8 {
    return if (handle.name) |n| n.ptr else "";
}

export fn zchem_mol_set_prop(handle: *MolHandle, key: [*]const u8, key_len: usize, value: [*]const u8, value_len: usize) c_int {
    clearError();
    if (key_len == 0) {
        setError("a field needs a name", .{});
        return -1;
    }
    if (!plainText(key[0..key_len], "field name", ">")) return -1;
    if (!noNul(value[0..value_len], "field value")) return -1;
    handle.setProp(key[0..key_len], value[0..value_len]) catch return failOom();
    return 0;
}

export fn zchem_mol_num_props(handle: *const MolHandle) usize {
    return handle.props.items.len;
}

export fn zchem_mol_prop_name(handle: *const MolHandle, index: usize) ?[*:0]const u8 {
    if (index >= handle.props.items.len) return null;
    return handle.props.items[index].name.ptr;
}

export fn zchem_mol_prop_value(handle: *const MolHandle, index: usize) ?[*:0]const u8 {
    if (index >= handle.props.items.len) return null;
    return handle.props.items[index].value.ptr;
}

export fn zchem_mol_clear_props(handle: *MolHandle) void {
    for (handle.props.items) |p| {
        gpa.free(p.name);
        gpa.free(p.value);
    }
    handle.props.clearRetainingCapacity();
}

export fn zchem_mol_to_smiles(handle: *MolHandle, flags: c_int) ?[*:0]u8 {
    clearError();
    const text = zchem.writeSmiles(gpa, &handle.mol, .{
        .canonical = flags & 1 == 0,
        .isomeric = flags & 2 == 0,
        .cx = flags & (4 | 8) != 0,
        .cx_fields = if (flags & 8 != 0) .{} else .{ .coords = false, .radicals = false },
    }) catch {
        oom();
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

export fn zchem_mol_to_molblock(handle: *MolHandle, flags: c_int) ?[*:0]u8 {
    clearError();
    const text = zchem.writeMolfile(gpa, &handle.mol, .{
        .force_v3000 = flags & 1 != 0,
        .generate_coords = flags & 2 == 0,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            else => setError("molecule cannot be written as a Molfile: {s}", .{@errorName(err)}),
        }
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

export fn zchem_mol_to_bytes(handle: *const MolHandle, len: *usize) ?[*]u8 {
    clearError();
    const bytes = zchem.serialize.write(gpa, &handle.mol) catch {
        oom();
        return null;
    };
    len.* = bytes.len;
    // An empty slice has no address `free` could take.
    if (bytes.len == 0) return @ptrCast(std.c.malloc(1));
    return bytes.ptr;
}

export fn zchem_mol_num_atoms(handle: *const MolHandle) u32 {
    return handle.mol.numAtoms();
}

export fn zchem_mol_num_bonds(handle: *const MolHandle) u32 {
    return handle.mol.numBonds();
}

const CAtom = extern struct {
    atomic_num: u8,
    formal_charge: i8,
    isotope: u16,
    hydrogens: u8,
    radical_electrons: u8,
    is_aromatic: u8,
    degree: u8,
    atom_map: u32,
};

const CBond = extern struct {
    begin: u32,
    end: u32,
    order: u8,
    is_aromatic: u8,
};

export fn zchem_mol_atom(handle: *const MolHandle, index: u32, out: *CAtom) c_int {
    clearError();
    if (index >= handle.mol.numAtoms()) {
        setError("atom index {d} out of range", .{index});
        return -1;
    }
    const a = handle.mol.atoms.items[index];
    out.* = .{
        .atomic_num = a.atomic_num,
        .formal_charge = a.formal_charge,
        .isotope = a.isotope,
        .hydrogens = a.totalHs(),
        .radical_electrons = a.radical_electrons,
        .is_aromatic = @intFromBool(a.is_aromatic),
        .degree = @intCast(@min(handle.mol.degree(index), 255)),
        .atom_map = a.atom_map,
    };
    return 0;
}

export fn zchem_mol_bond(handle: *const MolHandle, index: u32, out: *CBond) c_int {
    clearError();
    if (index >= handle.mol.numBonds()) {
        setError("bond index {d} out of range", .{index});
        return -1;
    }
    const b = handle.mol.bonds.items[index];
    out.* = .{
        .begin = b.begin,
        .end = b.end,
        .order = @backingInt(b.order),
        .is_aromatic = @intFromBool(b.is_aromatic),
    };
    return 0;
}

export fn zchem_mol_coords(handle: *const MolHandle, out: [*]f64) c_int {
    const coords = handle.mol.coords orelse return 0;
    for (coords, 0..) |c, i| {
        for (c, 0..) |x, k| out[3 * i + k] = x;
    }
    return if (handle.mol.coords_3d) 3 else 2;
}

export fn zchem_mol_compute_2d_coords(handle: *MolHandle) c_int {
    clearError();
    _ = zchem.compute2DCoords(gpa, &handle.mol, .{}) catch {
        oom();
        return -1;
    };
    return 0;
}

/// A 3D conformer as a new molecule with explicit hydrogens.
export fn zchem_mol_embed(handle: *const MolHandle, seed: u64, conformers: u32, flags: c_int, energy: ?*f64) ?*MolHandle {
    clearError();
    var info: zchem.embed.Diagnostic = .{};
    const mol = zchem.embed.embed(gpa, &handle.mol, .{
        .seed = seed,
        .conformers = @max(conformers, 1),
        .optimize = flags & 1 == 0,
        .diagnostic = &info,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.EmbedFailed => setError("no 3D conformer found in {d} attempts", .{info.attempts}),
        }
        return null;
    };
    if (energy) |e| e.* = if (info.optimized) info.energy else std.math.nan(f64);
    return wrapMol(mol);
}

fn uffError(err: zchem.forcefield.uff.Error) c_int {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("the molecule has no 3D coordinates", .{}),
        error.UnsupportedBond => setError("UFF has no parameters for a zero-order bond", .{}),
    }
    return -1;
}

export fn zchem_mol_uff_energy(handle: *MolHandle, out: *f64) c_int {
    clearError();
    if (!handle.mol.coords_3d) return uffError(error.NoCoordinates);
    out.* = zchem.forcefield.uff.energy(gpa, &handle.mol, .{}) catch |err| return uffError(err);
    return 0;
}

export fn zchem_mol_uff_optimize(handle: *MolHandle, max_iterations: u32, energy: ?*f64) c_int {
    clearError();
    if (!handle.mol.coords_3d) return uffError(error.NoCoordinates);
    const done = zchem.forcefield.uff.optimize(gpa, &handle.mol, .{ .max_iterations = max_iterations }) catch |err| return uffError(err);
    if (energy) |e| e.* = done.energy;
    return optimizeStatus("UFF", done.converged, done.failure);
}

export fn zchem_mol_add_hs(handle: *MolHandle) c_int {
    clearError();
    zchem.hydrogens.addHs(&handle.mol) catch return failOom();
    return 0;
}

export fn zchem_mol_to_svg(handle: *MolHandle, highlight: ?[*]const u32, n_highlight: usize) ?[*:0]u8 {
    clearError();
    const marked: []const u32 = if (highlight) |h| h[0..n_highlight] else &.{};
    const text = zchem.svg.write(gpa, &handle.mol, .{ .highlight_atoms = marked }) catch {
        oom();
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

export fn zchem_mol_cip_labels(handle: *MolHandle, atoms: ?[*]u8, bonds: ?[*]u8) c_int {
    clearError();
    var labels = zchem.cip.assign(gpa, &handle.mol, .{}) catch {
        oom();
        return -1;
    };
    defer labels.deinit();
    if (atoms) |out| {
        for (labels.atoms, 0..) |label, i| out[i] = labelChar(label);
    }
    if (bonds) |out| {
        for (labels.bonds, 0..) |label, i| out[i] = labelChar(label);
    }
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

// ---------------------------------------------------------------------------
// Maximum common substructure.

fn mcsOptions(flags: c_int, threshold: f64, max_steps: u64) ?zchem.mcs.Options {
    const atom_compare: zchem.mcs.AtomCompare = switch (flags & 3) {
        0 => .elements,
        1 => .any,
        2 => .isotopes,
        else => return null,
    };
    const bond_compare: zchem.mcs.BondCompare = switch ((flags >> 2) & 3) {
        0 => .order,
        1 => .order_exact,
        2 => .any,
        else => return null,
    };
    return .{
        .atom_compare = atom_compare,
        .bond_compare = bond_compare,
        .ring_matches_ring_only = flags & 0x10 != 0,
        .complete_rings_only = flags & 0x20 != 0,
        .maximize_bonds = flags & 0x40 == 0,
        .threshold = threshold,
        .max_steps = if (max_steps == 0) null else max_steps,
    };
}

/// The maximum common substructure of `n` molecules as SMARTS (empty when
/// they share nothing).
export fn zchem_find_mcs(
    mols: [*]const *MolHandle,
    n: usize,
    flags: c_int,
    threshold: f64,
    max_steps: u64,
    num_atoms: ?*u32,
    num_bonds: ?*u32,
    canceled: ?*c_int,
) ?[*:0]u8 {
    clearError();
    const options = mcsOptions(flags, threshold, max_steps) orelse {
        setError("unknown comparison in the flags", .{});
        return null;
    };
    const list = gpa.alloc(*Mol, n) catch {
        oom();
        return null;
    };
    defer gpa.free(list);
    for (mols[0..n], list) |handle, *slot| slot.* = &handle.mol;
    var found = zchem.mcs.findMcs(gpa, list, options) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.TooFewMolecules => setError("a common substructure needs at least two molecules", .{}),
            error.InvalidThreshold => setError("the threshold must be at most 1", .{}),
        }
        return null;
    };
    defer found.deinit();
    if (num_atoms) |p| p.* = found.num_atoms;
    if (num_bonds) |p| p.* = found.num_bonds;
    if (canceled) |p| p.* = @intFromBool(found.canceled);
    return dupeString(found.smarts);
}

// ---------------------------------------------------------------------------
// Standardization.

fn standardizeError(err: zchem.standardize.Error) void {
    switch (err) {
        error.OutOfMemory => oom(),
        else => setError("molecule cannot be standardized: {s}", .{@errorName(err)}),
    }
}

export fn zchem_mol_largest_fragment(handle: *const MolHandle, flags: c_int) ?*MolHandle {
    clearError();
    const mol = zchem.standardize.largestFragment(gpa, &handle.mol, .{
        .prefer_organic = flags & 1 != 0,
        .heavy_atoms_only = flags & 2 != 0,
    }) catch {
        oom();
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_fragments(handle: *const MolHandle, out: *?[*]?*MolHandle) c_long {
    clearError();
    out.* = null;
    const frags = zchem.standardize.fragments(gpa, &handle.mol) catch {
        oom();
        return -1;
    };
    defer gpa.free(frags);
    if (frags.len == 0) return 0;
    const handles = gpa.alloc(?*MolHandle, frags.len) catch {
        for (frags) |*f| f.deinit();
        oom();
        return -1;
    };
    for (frags, handles, 0..) |frag, *slot, i| {
        slot.* = wrapMol(frag) orelse {
            for (handles[0..i]) |h| zchem_mol_free(h);
            for (frags[i + 1 ..]) |*f| f.deinit();
            gpa.free(handles);
            return -1;
        };
    }
    out.* = handles.ptr;
    return @intCast(frags.len);
}

/// The Murcko scaffold (ring systems and linkers); with `generic`, every
/// atom carbon and every bond single.
export fn zchem_mol_murcko_scaffold(handle: *const MolHandle, generic: c_int) ?*MolHandle {
    clearError();
    var copy = handle.mol.clone(gpa) catch {
        oom();
        return null;
    };
    defer copy.deinit();
    var scaffold = zchem.scaffold.murckoScaffold(gpa, &copy) catch |err| {
        standardizeError(err);
        return null;
    };
    if (generic == 0) return wrapMol(scaffold);
    defer scaffold.deinit();
    const plain = zchem.scaffold.genericScaffold(gpa, &scaffold) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(plain);
}

export fn zchem_mol_uncharge(handle: *const MolHandle, flags: c_int) ?*MolHandle {
    clearError();
    const model = uncharger.get() catch {
        oom();
        return null;
    };
    const mol = model.uncharge(gpa, &handle.mol, .{
        .force = flags & 1 != 0,
        .protonation_only = flags & 2 != 0,
    }) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_normalize(handle: *const MolHandle) ?*MolHandle {
    clearError();
    const model = normalizer.get() catch {
        oom();
        return null;
    };
    const mol = model.normalize(gpa, &handle.mol) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(mol);
}

export fn zchem_mol_charge_parent(handle: *const MolHandle) ?*MolHandle {
    clearError();
    const model = uncharger.get() catch {
        oom();
        return null;
    };
    const mol = zchem.standardize.chargeParent(model, gpa, &handle.mol, .{}) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(mol);
}

const StandardizeOp = enum(c_int) {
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
};
const standardize_skip_cleanup: c_int = 0x100;

/// One step of RDKit's `rdMolStandardize`, or one of its parents, as a new
/// molecule.
export fn zchem_mol_standardize(handle: *const MolHandle, which: c_int) ?*MolHandle {
    clearError();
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
        .cleanup => st.cleanup(gpa, &handle.mol),
        .disconnect_metals => st.metal_disconnector.disconnect(gpa, &handle.mol),
        .reionize => st.reionizer.reionize(gpa, &handle.mol, .{}),
        .remove_fragments => models.remover.remove(gpa, &handle.mol),
        .canonical_tautomer => st.tautomer_enumerator.canonicalize(gpa, &handle.mol),
        .fragment_parent => st.parent(gpa, &handle.mol, .fragment, skip),
        .charge_parent => st.parent(gpa, &handle.mol, .charge, skip),
        .isotope_parent => st.parent(gpa, &handle.mol, .isotope, skip),
        .stereo_parent => st.parent(gpa, &handle.mol, .stereo, skip),
        .tautomer_parent => st.parent(gpa, &handle.mol, .tautomer, skip),
        .super_parent => st.parent(gpa, &handle.mol, .super, skip),
    }) catch |err| {
        standardizeError(err);
        return null;
    };
    return wrapMol(mol);
}

/// The tautomers RDKit's `TautomerEnumerator` finds, in the order of their
/// canonical SMILES. `truncated` (may be null) is set when a limit of the
/// enumeration cut it short.
export fn zchem_mol_tautomers(handle: *const MolHandle, out: *?[*]?*MolHandle, truncated: ?*c_int) c_long {
    clearError();
    out.* = null;
    const models = pipeline.get() catch {
        oom();
        return -1;
    };
    var found = models.standardizer.tautomer_enumerator.enumerate(gpa, &handle.mol) catch |err| {
        standardizeError(err);
        return -1;
    };
    defer found.deinit();
    if (truncated) |t| t.* = @intFromBool(found.status != .completed);
    const handles = gpa.alloc(?*MolHandle, found.tautomers.len) catch {
        oom();
        return -1;
    };
    for (found.tautomers, handles, 0..) |*tautomer, *slot, i| {
        const copy = tautomer.clone(gpa) catch null;
        slot.* = if (copy) |c| wrapMol(c) else null;
        if (slot.* == null) {
            for (handles[0..i]) |h| zchem_mol_free(h);
            gpa.free(handles);
            oom();
            return -1;
        }
    }
    out.* = handles.ptr;
    return @intCast(handles.len);
}

export fn zchem_mol_remove_stereo(handle: *MolHandle) c_int {
    clearError();
    zchem.standardize.removeStereo(&handle.mol) catch return failOom();
    return 0;
}

export fn zchem_mol_remove_isotopes(handle: *MolHandle) c_int {
    clearError();
    zchem.standardize.removeIsotopes(gpa, &handle.mol) catch |err| {
        standardizeError(err);
        return -1;
    };
    return 0;
}

// ---------------------------------------------------------------------------
// Descriptors.

const Descriptor = enum(c_int) {
    mol_weight = 0,
    exact_mass = 1,
    crippen_logp = 2,
    crippen_mr = 3,
    tpsa = 4,
    hbond_acceptors = 5,
    hbond_donors = 6,
    heavy_atoms = 7,
    heteroatoms = 8,
    rotatable_bonds = 9,
    rings = 10,
    aromatic_rings = 11,
    fraction_csp3 = 12,
    formal_charge = 13,
    stereocenters = 14,
    unspecified_stereocenters = 15,
    qed = 16,
    labute_asa = 17,
    balaban_j = 18,
    bertz_ct = 19,
    hall_kier_alpha = 20,
    kappa1 = 21,
    kappa2 = 22,
    kappa3 = 23,
    spiro_atoms = 24,
    bridgehead_atoms = 25,
    amide_bonds = 26,
};

fn descriptor(a: Allocator, mol: *Mol, which: Descriptor) Allocator.Error!f64 {
    const d = zchem.descriptors;
    return switch (which) {
        .mol_weight => d.molWeight(mol),
        .exact_mass => d.exactMass(mol),
        .crippen_logp => (try (try crippen_model.get()).calc(a, mol)).logp,
        .crippen_mr => (try (try crippen_model.get()).calc(a, mol)).mr,
        .tpsa => try d.tpsa(mol, .{}),
        .hbond_acceptors => @floatFromInt(try d.hBondAcceptorCount(mol)),
        .hbond_donors => @floatFromInt(d.hBondDonorCount(mol)),
        .heavy_atoms => @floatFromInt(d.heavyAtomCount(mol)),
        .heteroatoms => @floatFromInt(d.heteroatomCount(mol)),
        .rotatable_bonds => @floatFromInt(try d.rotatableBondCount(mol)),
        .rings => @floatFromInt(try d.ringCount(mol)),
        .aromatic_rings => @floatFromInt(try d.aromaticRingCount(mol)),
        .fraction_csp3 => d.fractionCsp3(mol),
        .formal_charge => @floatFromInt(d.formalCharge(mol)),
        .stereocenters => @floatFromInt(try d.stereocenterCount(a, mol)),
        .unspecified_stereocenters => @floatFromInt(try d.unspecifiedStereocenterCount(a, mol)),
        .qed => try (try qed_model.get()).calc(a, mol, try crippen_model.get(), zchem.qed.weights_mean),
        .labute_asa => try zchem.surface.labuteAsa(a, mol),
        .balaban_j => try zchem.topological.balabanJ(a, mol),
        .bertz_ct => try zchem.topological.bertzCT(a, mol),
        .hall_kier_alpha => try zchem.topological.hallKierAlpha(a, mol),
        .kappa1 => try zchem.topological.kappa1(a, mol),
        .kappa2 => try zchem.topological.kappa2(a, mol),
        .kappa3 => try zchem.topological.kappa3(a, mol),
        .spiro_atoms => @floatFromInt(try d.spiroAtomCount(mol)),
        .bridgehead_atoms => @floatFromInt(try d.bridgeheadAtomCount(mol)),
        .amide_bonds => @floatFromInt(try d.amideBondCount(mol)),
    };
}

export fn zchem_mol_descriptor(handle: *MolHandle, which: c_int, out: *f64) c_int {
    clearError();
    const kind = std.enums.fromInt(Descriptor, which) orelse {
        setError("unknown descriptor {d}", .{which});
        return -1;
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    out.* = descriptor(arena.allocator(), &handle.mol, kind) catch {
        oom();
        return -1;
    };
    return 0;
}

export fn zchem_mol_formula(handle: *const MolHandle) ?[*:0]u8 {
    clearError();
    const text = zchem.descriptors.formula(gpa, &handle.mol) catch {
        oom();
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

// ---------------------------------------------------------------------------
// mordred descriptors.

export fn zchem_mordred_count() usize {
    return zchem.mordred.names.len;
}

export fn zchem_mordred_name(index: usize) ?[*:0]const u8 {
    if (index >= mordred_names_z.len) return null;
    return mordred_names_z[index];
}

export fn zchem_mol_mordred(handle: *MolHandle, out: [*]f64) c_int {
    clearError();
    const calculator = mordred_calculator.get() catch return failOom();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const values = calculator.calcAll(arena.allocator(), &handle.mol) catch return failOom();
    for (values, 0..) |value, i| {
        out[i] = switch (value) {
            .value => |x| x,
            .missing => std.math.nan(f64),
        };
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Substructure search.

fn wrapQuery(query: Query) ?*QueryHandle {
    const handle = gpa.create(QueryHandle) catch {
        var q = query;
        q.deinit();
        oom();
        return null;
    };
    handle.* = .{ .query = query };
    return handle;
}

export fn zchem_query_from_smarts(text: [*]const u8, len: usize) ?*QueryHandle {
    clearError();
    var diag: zchem.Diagnostic = .{};
    const query = zchem.parseSmarts(gpa, text[0..len], .{ .diagnostic = &diag }) catch |err| {
        inputError(err, "SMARTS", diag);
        return null;
    };
    return wrapQuery(query);
}

export fn zchem_query_from_mol(handle: *const MolHandle) ?*QueryHandle {
    clearError();
    const query = zchem.queryFromMol(gpa, &handle.mol) catch {
        oom();
        return null;
    };
    return wrapQuery(query);
}

export fn zchem_query_free(handle: ?*QueryHandle) void {
    const h = handle orelse return;
    h.query.deinit();
    gpa.destroy(h);
}

export fn zchem_query_num_atoms(handle: *const QueryHandle) u32 {
    return handle.query.numAtoms();
}

fn matchOptions(flags: c_int, max_matches: usize) zchem.MatchOptions {
    return .{
        .use_chirality = flags & 1 != 0,
        .uniquify = flags & 2 == 0,
        .max_matches = max_matches,
    };
}

export fn zchem_has_substruct_match(handle: *MolHandle, query: *const QueryHandle, flags: c_int) c_int {
    clearError();
    const found = zchem.hasSubstructMatch(gpa, &handle.mol, &query.query, matchOptions(flags, 1)) catch {
        oom();
        return -1;
    };
    return @intFromBool(found);
}

export fn zchem_substruct_matches(
    handle: *MolHandle,
    query: *const QueryHandle,
    flags: c_int,
    max_matches: usize,
    atoms: *?[*]u32,
) c_long {
    clearError();
    atoms.* = null;
    const limit = @min(max_matches, @as(usize, std.math.maxInt(c_long)));
    var matches = zchem.getSubstructMatches(gpa, &handle.mol, &query.query, matchOptions(flags, limit)) catch {
        oom();
        return -1;
    };
    const count = matches.len();
    if (count == 0) {
        matches.deinit();
        return 0;
    }
    // The list's storage is exactly the rows, allocated with malloc.
    atoms.* = matches.atoms.ptr;
    return @intCast(count);
}

// ---------------------------------------------------------------------------
// Reactions.

const ReactionHandle = struct { reaction: zchem.reaction.Reaction };

export fn zchem_reaction_from_smarts(text: [*]const u8, len: usize) ?*ReactionHandle {
    clearError();
    var diag: zchem.reaction.Diagnostic = .{};
    var reaction = zchem.reaction.Reaction.parse(gpa, text[0..len], &diag) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("invalid reaction SMARTS: {s}", .{if (diag.message.len != 0) diag.message else @errorName(err)});
        return null;
    };
    const handle = gpa.create(ReactionHandle) catch {
        reaction.deinit();
        oom();
        return null;
    };
    handle.* = .{ .reaction = reaction };
    return handle;
}

export fn zchem_reaction_free(handle: ?*ReactionHandle) void {
    const h = handle orelse return;
    h.reaction.deinit();
    gpa.destroy(h);
}

export fn zchem_reaction_num_reactants(handle: *const ReactionHandle) u32 {
    return @intCast(handle.reaction.numReactants());
}

export fn zchem_reaction_num_products(handle: *const ReactionHandle) u32 {
    return @intCast(handle.reaction.numProducts());
}

export fn zchem_reaction_run(
    handle: *const ReactionHandle,
    reactants: [*]const *MolHandle,
    max_sets: usize,
    products: *?[*]?*MolHandle,
) c_long {
    clearError();
    products.* = null;
    const n = handle.reaction.numReactants();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const mols = a.alloc(*Mol, n) catch return failOom();
    for (mols, reactants[0..n]) |*m, r| m.* = &r.mol;

    // Products are built with the C allocator: the ones that survive are
    // handed over as they are.
    var sets = handle.reaction.runReactants(gpa, mols, .{ .max_products = max_sets }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("the reaction could not be applied: {s}", .{@errorName(err)});
        return -1;
    };
    defer sets.deinit();
    const ok = a.alloc(bool, sets.mols.len) catch return failOom();
    _ = zchem.reaction.sanitizeProducts(gpa, &sets, ok) catch return failOom();

    var kept: usize = 0;
    for (0..sets.len()) |i| {
        if (std.mem.indexOfScalar(bool, ok[i * sets.width ..][0..sets.width], false) == null) kept += 1;
    }
    if (kept == 0) return 0;
    const handles = gpa.alloc(?*MolHandle, kept * sets.width) catch return failOom();
    var filled: usize = 0;
    for (0..sets.len()) |i| {
        if (std.mem.indexOfScalar(bool, ok[i * sets.width ..][0..sets.width], false) != null) continue;
        for (sets.get(i)) |*product| {
            const copy = product.clone(gpa) catch null;
            const wrapped = if (copy) |c| wrapMol(c) else null;
            handles[filled] = wrapped orelse {
                for (handles[0..filled]) |h| zchem_mol_free(h);
                gpa.free(handles);
                return failOom();
            };
            filled += 1;
        }
    }
    products.* = handles.ptr;
    return @intCast(kept);
}

// ---------------------------------------------------------------------------
// Fingerprints.

const FingerprintType = enum(c_int) {
    morgan = 0,
    rdkit = 1,
    pattern = 2,
    maccs = 3,
    atom_pair = 4,
    torsion = 5,
    feature_morgan = 6,
};
/// Or-ed into the type: hash stereo as RDKit's `includeChirality` does.
const fp_chirality_flag = 0x100;
const max_fp_bits = 1 << 24;

fn fingerprintBytes(kind: FingerprintType, n_bits: u32) usize {
    if (kind == .maccs) return (fp.maccs.Bits.bit_count + 7) / 8;
    if (n_bits == 0 or n_bits > max_fp_bits) return 0;
    return (n_bits + 7) / 8;
}

export fn zchem_fingerprint_bytes(kind: c_int, n_bits: u32) usize {
    const t = std.enums.fromInt(FingerprintType, kind) orelse return 0;
    return fingerprintBytes(t, n_bits);
}

fn storeBits(words: []const u64, n_bytes: usize, out: [*]u8) void {
    for (0..n_bytes) |i| out[i] = @truncate(words[i / 8] >> @intCast(8 * (i % 8)));
}

/// The number of bits of a fingerprint of this type and size: `n_bits`, or
/// 167 for MACCS keys; 0 where `zchem_fingerprint_bytes` gives 0. The bits
/// from there to the end of the last byte are padding and always 0.
export fn zchem_fingerprint_bits(kind: c_int, n_bits: u32) u32 {
    const t = std.enums.fromInt(FingerprintType, kind) orelse return 0;
    if (t == .maccs) return fp.maccs.Bits.bit_count;
    return if (fingerprintBytes(t, n_bits) == 0) 0 else n_bits;
}

export fn zchem_mol_fingerprint(handle: *MolHandle, kind_and_flags: c_int, param: u32, n_bits: u32, out: [*]u8) c_int {
    clearError();
    const chirality = kind_and_flags & fp_chirality_flag != 0;
    const kind = kind_and_flags & ~@as(c_int, fp_chirality_flag);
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
    const mol = &handle.mol;

    if (t == .maccs) {
        const generator = maccs_generator.get() catch return failOom();
        const keys = generator.bits(a, mol) catch return failOom();
        storeBits(&keys.words, n_bytes, out);
        return 0;
    }
    const words = a.alloc(u64, fp.wordCount(n_bits)) catch return failOom();
    switch (t) {
        .morgan => fp.morganBits(a, mol, .{ .radius = param, .include_chirality = chirality }, n_bits, words) catch return failOom(),
        .feature_morgan => {
            const patterns = feature_patterns.get() catch return failOom();
            fp.morganBits(a, mol, .{
                .radius = param,
                .features = true,
                .feature_patterns = patterns,
                .include_chirality = chirality,
            }, n_bits, words) catch return failOom();
        },
        // The size was checked above.
        .atom_pair => fp.atom_pair.bits(a, mol, .{ .include_chirality = chirality }, n_bits, words) catch |e| switch (e) {
            error.OutOfMemory => return failOom(),
            error.InvalidFingerprintSize => unreachable,
        },
        .torsion => fp.torsion.bits(a, mol, .{ .include_chirality = chirality }, n_bits, words) catch |e| switch (e) {
            error.OutOfMemory => return failOom(),
            error.InvalidFingerprintSize => unreachable,
        },
        .rdkit => {
            if (param == 0 or param > fp.rdkit.max_path_limit) {
                setError("path length must be between 1 and {d}", .{fp.rdkit.max_path_limit});
                return -1;
            }
            fp.rdkit.bits(a, mol, .{ .max_path = param }, n_bits, words) catch |e| switch (e) {
                error.OutOfMemory => return failOom(),
                // Checked above; a size of 0 never gets here and there is no count simulation.
                error.InvalidOptions, error.InvalidFingerprintSize => unreachable,
            };
        },
        .pattern => {
            const generator = pattern_generator.get() catch return failOom();
            generator.bits(a, mol, n_bits, words) catch return failOom();
        },
        .maccs => unreachable,
    }
    storeBits(words, n_bytes, out);
    return 0;
}

fn failOom() c_int {
    oom();
    return -1;
}

export fn zchem_query_screen(query: *const QueryHandle, n_bits: u32, out: [*]u8) c_int {
    clearError();
    const n_bytes = fingerprintBytes(.pattern, n_bits);
    if (n_bytes == 0) {
        setError("fingerprint size must be between 1 and {d} bits", .{max_fp_bits});
        return -1;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const generator = pattern_generator.get() catch return failOom();
    const words = a.alloc(u64, fp.wordCount(n_bits)) catch return failOom();
    fp.pattern.QueryScreen.bits(generator, a, &query.query, n_bits, words, null) catch return failOom();
    storeBits(words, n_bytes, out);
    return 0;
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

export fn zchem_bits_subset(sub: [*]const u8, super: [*]const u8, len: usize) c_int {
    for (sub[0..len], super[0..len]) |x, y| {
        if (x & ~y != 0) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Equality.

/// 1 when both molecules have the same canonical CXSMILES, 0 if not, -1 on
/// failure.
export fn zchem_mol_equals(a: *MolHandle, b: *MolHandle) c_int {
    clearError();
    if (a == b) return 1;
    const options: zchem.WriteOptions = .{ .cx = true, .cx_fields = .{ .coords = false, .radicals = false } };
    const sa = zchem.writeSmiles(gpa, &a.mol, options) catch return failOom();
    defer gpa.free(sa);
    const sb = zchem.writeSmiles(gpa, &b.mol, options) catch return failOom();
    defer gpa.free(sb);
    return @intFromBool(std.mem.eql(u8, sa, sb));
}

// ---------------------------------------------------------------------------
// File formats.

const Format = enum(c_int) { molfile = 0, mrv = 1, pdb = 2, xyz = 3, mol2 = 4 };

fn formatOf(value: c_int) ?Format {
    const format = std.enums.fromInt(Format, value);
    if (format == null) setError("unknown format {d}", .{value});
    return format;
}

fn formatName(format: Format) []const u8 {
    return switch (format) {
        .molfile => "Molfile",
        .mrv => "MRV",
        .pdb => "PDB",
        .xyz => "XYZ",
        .mol2 => "Mol2",
    };
}

/// A diagnostic of any of the readers as the common one.
fn commonDiagnostic(d: anytype) zchem.Diagnostic {
    return .{ .line = d.line, .atom = d.atom, .message = d.message };
}

export fn zchem_mol_from_text(text: [*]const u8, len: usize, format: c_int) ?*MolHandle {
    clearError();
    const kind = formatOf(format) orelse return null;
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

/// Writes `handle` in `kind`; the text is owned by `allocator`.
fn writeFormat(allocator: Allocator, handle: *MolHandle, kind: Format) ![]u8 {
    return switch (kind) {
        .molfile => zchem.writeMolfile(allocator, &handle.mol, .{}),
        .mrv => blk: {
            var aw: std.Io.Writer.Allocating = .init(allocator);
            defer aw.deinit();
            zchem.mrv.write(allocator, &aw.writer, &handle.mol, .{}) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => |e| return e,
            };
            break :blk try aw.toOwnedSlice();
        },
        .pdb => zchem.pdb.writeAlloc(allocator, &handle.mol, ""),
        .xyz => zchem.xyz.writeAlloc(allocator, &handle.mol, ""),
        .mol2 => zchem.mol2.writeAlloc(allocator, &handle.mol, .{}),
    };
}

export fn zchem_mol_to_text(handle: *MolHandle, format: c_int) ?[*:0]u8 {
    clearError();
    const kind = formatOf(format) orelse return null;
    const text = writeFormat(gpa, handle, kind) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NoCoordinates => setError("a {s} file needs coordinates: the molecule has none", .{formatName(kind)}),
            else => setError("molecule cannot be written as {s}: {s}", .{ formatName(kind), @errorName(err) }),
        }
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

fn freeHandles(list: []const ?*MolHandle) void {
    for (list) |h| zchem_mol_free(h);
}

fn attachRecord(handle: *MolHandle, name: []const u8, fields: []const zchem.sdf.Field) Allocator.Error!void {
    if (name.len > 0) try handle.setName(name);
    for (fields) |f| try handle.setProp(f.name, f.value);
}

/// Every record of an SD file as a molecule, with its name and data fields.
export fn zchem_mols_from_sdf(text: [*]const u8, len: usize, flags: c_int, out: *?[*]?*MolHandle, skipped: ?*usize) c_long {
    clearError();
    out.* = null;
    if (skipped) |s| s.* = 0;
    var input: std.Io.Reader = .fixed(text[0..len]);
    var reader = zchem.SdfReader.init(gpa, &input, .{ .lenient = flags & read_lenient != 0 });
    defer reader.deinit();
    var handles: std.ArrayList(?*MolHandle) = .empty;
    defer handles.deinit(gpa);
    var bad: usize = 0;
    while (true) {
        var record = reader.next() catch |err| switch (err) {
            error.OutOfMemory => {
                freeHandles(handles.items);
                oom();
                return -1;
            },
            error.ReadFailed, error.StreamTooLong => {
                freeHandles(handles.items);
                setError("a line of the SD file is too long", .{});
                return -1;
            },
            else => {
                if (flags & 1 != 0) {
                    bad += 1;
                    continue;
                }
                freeHandles(handles.items);
                const record_no = reader.record_no;
                inputError(err, "SD file record", commonDiagnostic(reader.diagnostic));
                // The record number goes first so that the caller can find it.
                var buf: [480]u8 = undefined;
                const message = std.fmt.bufPrint(&buf, "record {d}: {s}", .{ record_no, std.mem.sliceTo(&error_buf, 0) }) catch return -1;
                setError("{s}", .{message});
                return -1;
            },
        } orelse break;
        defer record.deinit();
        if (recordHasNul(record.name, record.fields)) {
            if (flags & 1 != 0) {
                clearError();
                bad += 1;
                continue;
            }
            freeHandles(handles.items);
            var buf: [480]u8 = undefined;
            const message = std.fmt.bufPrint(&buf, "record {d}: {s}", .{ reader.record_no, std.mem.sliceTo(&error_buf, 0) }) catch return -1;
            setError("{s}", .{message});
            return -1;
        }
        const copy = record.mol.clone(gpa) catch {
            freeHandles(handles.items);
            oom();
            return -1;
        };
        const wrapped = wrapMol(copy) orelse {
            freeHandles(handles.items);
            return -1;
        };
        attachRecord(wrapped, record.name, record.fields) catch {
            zchem_mol_free(wrapped);
            freeHandles(handles.items);
            oom();
            return -1;
        };
        handles.append(gpa, wrapped) catch {
            zchem_mol_free(wrapped);
            freeHandles(handles.items);
            oom();
            return -1;
        };
    }
    if (skipped) |s| s.* = bad;
    if (handles.items.len == 0) return 0;
    const array = gpa.alloc(?*MolHandle, handles.items.len) catch {
        freeHandles(handles.items);
        oom();
        return -1;
    };
    @memcpy(array, handles.items);
    out.* = array.ptr;
    return @intCast(array.len);
}

export fn zchem_mols_to_sdf(mols: [*]const *MolHandle, n: usize) ?[*:0]u8 {
    clearError();
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var writer = zchem.SdfWriter.init(gpa, &aw.writer);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    for (mols[0..n]) |handle| {
        const fields = arena_state.allocator().alloc(zchem.sdf.Field, handle.props.items.len) catch {
            oom();
            return null;
        };
        for (handle.props.items, fields) |p, *f| f.* = .{ .name = p.name, .value = p.value };
        writer.write(&handle.mol, handle.name orelse "", fields) catch |err| {
            switch (err) {
                error.OutOfMemory, error.WriteFailed => oom(),
                else => setError("molecule cannot be written as an SD file record: {s}", .{@errorName(err)}),
            }
            return null;
        };
    }
    return dupeString(aw.written());
}

// ---------------------------------------------------------------------------
// Fragmentation: BRICS and RECAP.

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

var brics_model: Shared(Builtin(zchem.brics.Brics)) = .{};
var recap_model: Shared(Builtin(zchem.recap.Recap)) = .{};

/// The strings of a list, one per line, in a string the caller frees.
fn joinLines(list: []const []const u8) ?[*:0]u8 {
    var size: usize = 0;
    for (list) |s| size += s.len + 1;
    const out = gpa.allocSentinel(u8, if (size == 0) 0 else size - 1, 0) catch {
        oom();
        return null;
    };
    var pos: usize = 0;
    for (list, 0..) |s, i| {
        if (i > 0) {
            out[pos] = '\n';
            pos += 1;
        }
        @memcpy(out[pos..][0..s.len], s);
        pos += s.len;
    }
    return out.ptr;
}

fn joinSmiles(list: [][]u8) ?[*:0]u8 {
    defer zchem.brics.freeSmiles(gpa, list);
    const view: []const []const u8 = @ptrCast(list);
    return joinLines(view);
}

export fn zchem_mol_brics(handle: *const MolHandle, flags: c_int, min_fragment_size: u32) ?[*:0]u8 {
    clearError();
    const model = &(brics_model.get() catch {
        oom();
        return null;
    }).model;
    const list = model.decompose(gpa, &handle.mol, .{
        .min_fragment_size = min_fragment_size,
        .keep_non_leaf_nodes = flags & 1 != 0,
        .single_pass = flags & 2 != 0,
    }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("BRICS decomposition failed: {s}", .{@errorName(err)});
        return null;
    };
    return joinSmiles(list);
}

export fn zchem_mol_recap(handle: *const MolHandle, flags: c_int, min_fragment_size: u32) ?[*:0]u8 {
    clearError();
    const model = &(recap_model.get() catch {
        oom();
        return null;
    }).model;
    var hierarchy = model.decompose(gpa, &handle.mol, .{ .min_fragment_size = min_fragment_size }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("RECAP decomposition failed: {s}", .{@errorName(err)});
        return null;
    };
    defer hierarchy.deinit();
    const list = (if (flags & 1 != 0) hierarchy.allChildren(gpa) else hierarchy.leaves(gpa)) catch {
        oom();
        return null;
    };
    return joinSmiles(list);
}

// ---------------------------------------------------------------------------
// Filter catalogs.

/// The compiled patterns of one set, built on first use.
fn FilterSet(comptime id: zchem.filter_catalog.Id) type {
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

        var shared: Shared(@This()) = .{};
    };
}

export fn zchem_mol_filter_matches(handle: *MolHandle, sets: c_int) ?[*:0]u8 {
    clearError();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var lines: std.ArrayList([]const u8) = .empty;
    inline for (comptime std.enums.values(zchem.filter_catalog.Id)) |id| {
        if (sets & (@as(c_int, 1) << @backingInt(id)) != 0) {
            const set = FilterSet(id).shared.get() catch {
                oom();
                return null;
            };
            var found = set.catalog.matches(gpa, &handle.mol) catch {
                oom();
                return null;
            };
            defer found.deinit();
            for (found.items) |m| {
                const line = std.fmt.allocPrint(arena, "{s}\t{s}", .{ id.setName(), m.entry.name }) catch {
                    oom();
                    return null;
                };
                lines.append(arena, line) catch {
                    oom();
                    return null;
                };
            }
        }
    }
    return joinLines(lines.items);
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
    if (@import("builtin").cpu.arch.endian() == .big) {
        for (words) |*w| w.* = @byteSwap(w.*);
    }
    return .{ .n_words = n_words, .words = words };
}

export fn zchem_max_min_pick(fps: [*]const u8, n: usize, bytes: usize, n_pick: usize, seed: u32, out: [*]u32) c_long {
    clearError();
    if (n == 0 or bytes == 0 or n_pick > n) {
        setError("cannot pick {d} of {d} fingerprints", .{ n_pick, n });
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const set = fingerprintWords(arena_state.allocator(), fps, n, bytes) catch return failOom();
    const picks = zchem.diversity.maxMinPick(gpa, zchem.diversity.Distance.tanimoto(&set), @intCast(n), @intCast(n_pick), .{ .seed = seed }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("picking failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer gpa.free(picks);
    @memcpy(out[0..picks.len], picks);
    return @intCast(picks.len);
}

/// Butina clustering; flags: 1 updates the neighbour counts after each
/// cluster (RDKit's `reordering`).
export fn zchem_butina_cluster(fps: [*]const u8, n: usize, bytes: usize, cutoff: f64, flags: c_int, cluster_of: [*]u32, centroids: ?[*]u32) c_long {
    clearError();
    if (n == 0) return 0;
    if (bytes == 0) {
        setError("empty fingerprints", .{});
        return -1;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const set = fingerprintWords(arena_state.allocator(), fps, n, bytes) catch return failOom();
    var clusters = zchem.diversity.butina(gpa, n, zchem.diversity.Distance.tanimoto(&set), cutoff, .{ .reordering = flags & 1 != 0 }) catch return failOom();
    defer clusters.deinit();
    for (0..clusters.len()) |c| {
        const members = clusters.get(c);
        if (centroids) |cs| cs[c] = members[0];
        for (members) |m| cluster_of[m] = @intCast(c);
    }
    return @intCast(clusters.len());
}

// ---------------------------------------------------------------------------
// MMFF and superposition.

fn mmffVariant(value: c_int) ?zchem.forcefield.mmff.Variant {
    return switch (value) {
        0 => .mmff94,
        1 => .mmff94s,
        else => {
            setError("unknown MMFF variant {d}", .{value});
            return null;
        },
    };
}

fn mmffError(err: zchem.forcefield.mmff.Error) c_int {
    switch (err) {
        error.OutOfMemory => oom(),
        else => setError("MMFF cannot be applied: {s}", .{@errorName(err)}),
    }
    return -1;
}

export fn zchem_mol_mmff_energy(handle: *MolHandle, variant: c_int, out: *f64) c_int {
    clearError();
    const v = mmffVariant(variant) orelse return -1;
    if (!handle.mol.coords_3d) {
        setError("the molecule has no 3D coordinates", .{});
        return -1;
    }
    out.* = zchem.forcefield.mmff.energy(gpa, &handle.mol, .{ .variant = v }) catch |err| return mmffError(err);
    return 0;
}

export fn zchem_mol_mmff_optimize(handle: *MolHandle, variant: c_int, max_iterations: u32, energy: ?*f64) c_int {
    clearError();
    const v = mmffVariant(variant) orelse return -1;
    if (!handle.mol.coords_3d) {
        setError("the molecule has no 3D coordinates", .{});
        return -1;
    }
    const done = zchem.forcefield.mmff.optimize(gpa, &handle.mol, .{ .max_iterations = max_iterations, .field = .{ .variant = v } }) catch |err| return mmffError(err);
    if (energy) |e| e.* = done.energy;
    return optimizeStatus("MMFF", done.converged, done.failure);
}

/// 0 converged, 1 out of steps (calling again continues), -1 failed.
fn optimizeStatus(field: []const u8, converged: bool, failure: ?zchem.forcefield.bfgs.Failure) c_int {
    if (failure) |f| {
        setError("{s} optimization failed: {s}", .{ field, f.describe() });
        return -1;
    }
    return if (converged) 0 else 1;
}

fn alignError(err: zchem.alignment.Error) c_int {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("both molecules need coordinates", .{}),
        error.NoMatch => setError("the probe is not a substructure of the reference", .{}),
        error.SizeMismatch => setError("the molecules differ in size", .{}),
    }
    return -1;
}

/// Moves the probe onto the reference over the best mapping of its atoms
/// (RDKit's `GetBestRMS`); *rms receives the RMSD in Angstrom.
export fn zchem_mol_align(probe: *MolHandle, ref: *const MolHandle, flags: c_int, rms: ?*f64) c_int {
    clearError();
    const value = zchem.alignment.bestRms(gpa, &probe.mol, &ref.mol, .{ .heavy_atoms_only = flags & 1 != 0 }) catch |err| return alignError(err);
    if (rms) |r| r.* = value;
    return 0;
}

/// The RMSD of `zchem_mol_align`, leaving the probe where it is.
export fn zchem_mol_best_rms(probe: *const MolHandle, ref: *const MolHandle, flags: c_int, rms: *f64) c_int {
    clearError();
    var copy = probe.mol.clone(gpa) catch return failOom();
    defer copy.deinit();
    rms.* = zchem.alignment.bestRms(gpa, &copy, &ref.mol, .{ .heavy_atoms_only = flags & 1 != 0 }) catch |err| return alignError(err);
    return 0;
}

// ---------------------------------------------------------------------------
// Documents with several molecules: CDXML and Marvin.

const Document = enum(c_int) { cdxml = 0, mrv = 1 };

/// Every molecule of a ChemDraw or Marvin document, with its name when it has
/// one. `out` is filled as `zchem_mol_fragments` fills it.
export fn zchem_mols_from_document(text: [*]const u8, len: usize, format: c_int, out: *?[*]?*MolHandle) c_long {
    clearError();
    out.* = null;
    const kind = std.enums.fromInt(Document, format) orelse {
        setError("unknown document format {d}", .{format});
        return -1;
    };
    const what = switch (kind) {
        .cdxml => "CDXML",
        .mrv => "MRV",
    };
    var jdiag: zchem.json.Diagnostic = .{};
    var doc = (switch (kind) {
        .cdxml => zchem.cdxml.parse(gpa, text[0..len], .{ .diagnostic = &jdiag }),
        .mrv => zchem.mrv.parse(gpa, text[0..len], .{ .diagnostic = &jdiag }),
    }) catch |err| {
        const diag: zchem.Diagnostic = .{ .message = jdiag.message };
        inputError(err, what, diag);
        return -1;
    };
    defer doc.deinit();
    if (doc.entries.len == 0) return 0;
    for (doc.entries) |entry| {
        if (!noNul(entry.name orelse "", "name")) return -1;
    }
    const handles = gpa.alloc(?*MolHandle, doc.entries.len) catch return failOomLong();
    for (doc.entries, handles, 0..) |*entry, *slot, i| {
        const copy = entry.mol.clone(gpa) catch null;
        const wrapped = if (copy) |c| wrapMol(c) else null;
        if (wrapped) |h| {
            if (entry.name) |name| h.setName(name) catch {
                zchem_mol_free(h);
                freeHandles(handles[0..i]);
                gpa.free(handles);
                oom();
                return -1;
            };
        }
        slot.* = wrapped orelse {
            freeHandles(handles[0..i]);
            gpa.free(handles);
            oom();
            return -1;
        };
    }
    out.* = handles.ptr;
    return @intCast(handles.len);
}

fn failOomLong() c_long {
    oom();
    return -1;
}

// ---------------------------------------------------------------------------
// Molecules made by an enumeration, as handles.

/// Copies `list` into handles the caller owns; `out` is filled as
/// `zchem_mol_fragments` fills it.
fn handlesOfMols(list: []const Mol, out: *?[*]?*MolHandle) c_long {
    out.* = null;
    if (list.len == 0) return 0;
    const handles = gpa.alloc(?*MolHandle, list.len) catch return failOomLong();
    for (list, handles, 0..) |*m, *slot, i| {
        const copy = m.clone(gpa) catch null;
        slot.* = if (copy) |c| wrapMol(c) else null;
        if (slot.* == null) {
            freeHandles(handles[0..i]);
            gpa.free(handles);
            oom();
            return -1;
        }
    }
    out.* = handles.ptr;
    return @intCast(handles.len);
}

// ---------------------------------------------------------------------------
// InChI and InChIKey (a build with -Dinchi).

export fn zchem_inchi_available() c_int {
    return @intFromBool(zchem.inchi.available);
}

fn inchiError(err: anyerror, diag: zchem.inchi.Diagnostic) void {
    switch (err) {
        error.OutOfMemory => oom(),
        error.InchiNotAvailable => setError("zchem was built without InChI (zig build -Dinchi=PATH)", .{}),
        error.InchiFailed => if (diag.len > 0)
            setError("InChI failed: {s}", .{diag.message()})
        else
            setError("InChI failed", .{}),
        else => if (diag.len > 0)
            setError("InChI: {s}: {s}", .{ @errorName(err), diag.message() })
        else
            setError("InChI: {s}", .{@errorName(err)}),
    }
}

/// The version of the InChI library, e.g. "1.07.5".
export fn zchem_inchi_library_version() ?[*:0]u8 {
    clearError();
    const text = zchem.inchi.libraryVersion() catch |err| {
        inchiError(err, .{});
        return null;
    };
    return dupeString(text);
}

fn inchiOptions(options: ?[*:0]const u8, diag: *zchem.inchi.Diagnostic) zchem.inchi.Options {
    return .{ .options = if (options) |o| std.mem.span(o) else "", .diagnostic = diag };
}

export fn zchem_mol_to_inchi(handle: *const MolHandle, options: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    var diag: zchem.inchi.Diagnostic = .{};
    var result = zchem.inchi.fromMol(gpa, &handle.mol, inchiOptions(options, &diag)) catch |err| {
        inchiError(err, diag);
        return null;
    };
    defer result.deinit(gpa);
    return dupeString(result.inchi);
}

export fn zchem_mol_to_inchikey(handle: *const MolHandle, options: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    var diag: zchem.inchi.Diagnostic = .{};
    const key = zchem.inchi.keyFromMol(gpa, &handle.mol, inchiOptions(options, &diag)) catch |err| {
        inchiError(err, diag);
        return null;
    };
    return dupeString(&key);
}

/// The InChIKey of an InChI string.
export fn zchem_inchi_to_key(text: [*]const u8, len: usize) ?[*:0]u8 {
    clearError();
    const key = zchem.inchi.keyFromInchi(gpa, text[0..len]) catch |err| {
        inchiError(err, .{});
        return null;
    };
    return dupeString(&key);
}

export fn zchem_mol_from_inchi(text: [*]const u8, len: usize) ?*MolHandle {
    clearError();
    var diag: zchem.inchi.Diagnostic = .{};
    const mol = zchem.inchi.toMol(gpa, text[0..len], .{ .diagnostic = &diag }) catch |err| {
        inchiError(err, diag);
        return null;
    };
    return wrapMol(mol);
}

// ---------------------------------------------------------------------------
// Molecular hashes.

var molhash_model: Shared(zchem.molhash.Model) = .{};

const molhash_cx_stereo_groups: c_int = 1;

/// One of RDKit's `rdMolHash` functions (the numbers of `zchem.molhash.Function`).
export fn zchem_mol_molhash(handle: *const MolHandle, function: c_int, flags: c_int) ?[*:0]u8 {
    clearError();
    const func = std.enums.fromInt(zchem.molhash.Function, function) orelse {
        setError("unknown hash function {d}", .{function});
        return null;
    };
    const model = molhash_model.get() catch {
        oom();
        return null;
    };
    const text = model.hash(gpa, &handle.mol, func, .{ .cx_stereo_groups = flags & molhash_cx_stereo_groups != 0 }) catch {
        oom();
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

fn reghashOptions(flags: c_int, escape: ?[*:0]const u8) ?zchem.reghash.Options {
    const text: ?[]const u8 = if (escape) |e| std.mem.span(e) else null;
    if (text) |t| {
        if (std.mem.indexOfAny(u8, t, "\r\n") != null) {
            setError("the escape text cannot contain a line break", .{});
            return null;
        }
    }
    return .{ .escape = text, .tautomer_hash_v2 = flags & 1 != 0 };
}

/// RDKit's registration hash (`RegistrationHash.GetMolHash`): 40 hexadecimal
/// digits. `scheme` is the number of `zchem.reghash.Scheme`; flags: 1 uses
/// the second version of the tautomer hash.
export fn zchem_mol_reghash(handle: *const MolHandle, scheme: c_int, flags: c_int, escape: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    const kind = std.enums.fromInt(zchem.reghash.Scheme, scheme) orelse {
        setError("unknown hash scheme {d}", .{scheme});
        return null;
    };
    const options = reghashOptions(flags, escape) orelse return null;
    const model = molhash_model.get() catch {
        oom();
        return null;
    };
    const digest = zchem.reghash.getMolHash(gpa, model, &handle.mol, kind, options) catch {
        oom();
        return null;
    };
    return dupeString(&digest);
}

/// The layers of the registration hash, one per line as "layer<TAB>text".
export fn zchem_mol_reghash_layers(handle: *const MolHandle, flags: c_int, escape: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    const options = reghashOptions(flags, escape) orelse return null;
    const model = molhash_model.get() catch {
        oom();
        return null;
    };
    var layers = zchem.reghash.getMolLayers(gpa, model, &handle.mol, options) catch {
        oom();
        return null;
    };
    defer layers.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var lines: std.ArrayList([]const u8) = .empty;
    inline for (comptime std.enums.values(zchem.reghash.Layer)) |layer| {
        const line = std.fmt.allocPrint(arena, "{s}\t{s}", .{ @tagName(layer), layers.get(layer) }) catch {
            oom();
            return null;
        };
        lines.append(arena, line) catch {
            oom();
            return null;
        };
    }
    return joinLines(lines.items);
}

// ---------------------------------------------------------------------------
// Stereoisomers, protonation states and resonance structures.

fn stereoOptions(flags: c_int, max_isomers: u32) zchem.stereoisomers.Options {
    return .{ .only_unassigned = flags & 1 == 0, .unique = flags & 2 == 0, .max_isomers = max_isomers };
}

/// The stereoisomers (RDKit's `EnumerateStereoisomers`), sorted by canonical
/// SMILES. flags: 1 enumerates every stereo element, also those already
/// set; 2 keeps isomers with the same SMILES. max_isomers 0 is no limit.
export fn zchem_mol_stereoisomers(handle: *const MolHandle, flags: c_int, max_isomers: u32, out: *?[*]?*MolHandle) c_long {
    clearError();
    out.* = null;
    var result = zchem.stereoisomers.enumerate(gpa, &handle.mol, stereoOptions(flags, max_isomers)) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.TooManyStereoElements => setError("more than 62 stereo elements: set a limit on the number of isomers", .{}),
        }
        return -1;
    };
    defer result.deinit();
    return handlesOfMols(result.mols, out);
}

/// An upper bound on the number of stereoisomers (two to the number of
/// stereo elements), as `GetStereoisomerCount`.
export fn zchem_mol_stereoisomer_count(handle: *const MolHandle, flags: c_int, out: *u64) c_int {
    clearError();
    out.* = zchem.stereoisomers.count(gpa, &handle.mol, stereoOptions(flags, 0)) catch return failOom();
    return 0;
}

var protonation_model: Shared(zchem.protonation.Model) = .{};

/// Protonation states in a pH range (Dimorphite-DL), canonical SMILES, one
/// per line. *status (may be NULL) receives 1 when more states were possible
/// than max_variants and 2 when the molecule could not be neutralized and
/// is returned as it was.
export fn zchem_mol_protonation_states(
    handle: *const MolHandle,
    min_ph: f64,
    max_ph: f64,
    precision: f64,
    max_variants: u32,
    status: ?*c_int,
) ?[*:0]u8 {
    clearError();
    if (status) |s| s.* = 0;
    const model = protonation_model.get() catch {
        oom();
        return null;
    };
    var variants = model.enumerate(gpa, &handle.mol, .{
        .min_ph = min_ph,
        .max_ph = max_ph,
        .precision = precision,
        .max_variants = max_variants,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidOptions => setError("invalid options: need min_ph <= max_ph, a precision of 0 to 10 and 1 to 10000 variants", .{}),
        }
        return null;
    };
    defer variants.deinit();
    if (status) |s| s.* = @as(c_int, @intFromBool(variants.truncated)) | (@as(c_int, @intFromBool(variants.fallback)) << 1);
    const view: []const []const u8 = @ptrCast(variants.smiles);
    return joinLines(view);
}

/// Flags of `zchem_mol_resonance_structures`.
const resonance_flags = struct {
    const incomplete_octets: c_int = 1;
    const charge_separation: c_int = 2;
    const unconstrained_cations: c_int = 4;
    const unconstrained_anions: c_int = 8;
};

/// The resonance structures (RDKit's `ResonanceMolSupplier`), most important
/// first. max_structs 0 is RDKit's default of 1000.
export fn zchem_mol_resonance_structures(handle: *MolHandle, flags: c_int, max_structs: u32, out: *?[*]?*MolHandle) c_long {
    return zchem_mol_resonance_structures_limited(handle, flags, max_structs, 0, null, out);
}

/// `zchem_mol_resonance_structures` with a limit on the search: max_steps
/// (0: the default, 2^24) ends it early, and *truncated (may be NULL) says
/// whether it did, in which case structures may be missing.
export fn zchem_mol_resonance_structures_limited(handle: *MolHandle, flags: c_int, max_structs: u32, max_steps: u64, truncated: ?*c_int, out: *?[*]?*MolHandle) c_long {
    clearError();
    out.* = null;
    if (truncated) |t| t.* = 0;
    var result = zchem.resonance.enumerate(gpa, &handle.mol, .{
        .allow_incomplete_octets = flags & resonance_flags.incomplete_octets != 0,
        .allow_charge_separation = flags & resonance_flags.charge_separation != 0,
        .unconstrained_cations = flags & resonance_flags.unconstrained_cations != 0,
        .unconstrained_anions = flags & resonance_flags.unconstrained_anions != 0,
        .max_structs = if (max_structs == 0) 1000 else max_structs,
        .max_steps = if (max_steps == 0) zchem.resonance.default_max_steps else std.math.cast(usize, max_steps) orelse std.math.maxInt(usize),
    }) catch return failOomLong();
    defer result.deinit();
    if (truncated) |t| t.* = @intFromBool(result.truncated);
    return handlesOfMols(result.mols, out);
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

export fn zchem_mol_to_selfies(handle: *MolHandle) ?[*:0]u8 {
    clearError();
    var diag: zchem.selfies.Diagnostic = .{};
    const text = zchem.selfies.encode(gpa, &handle.mol, &diag) catch |err| {
        encodingError(err, "the molecule to SELFIES", diag.message, null);
        return null;
    };
    defer gpa.free(text);
    return dupeString(text);
}

export fn zchem_mol_from_selfies(text: [*]const u8, len: usize) ?*MolHandle {
    clearError();
    var diag: zchem.selfies.Diagnostic = .{};
    const mol = zchem.selfies.decode(gpa, text[0..len], .{}, &diag) catch |err| {
        encodingError(err, "SELFIES", diag.message, if (diag.message.len > 0) diag.pos else null);
        return null;
    };
    return wrapMol(mol);
}

fn deepsmilesOptions(flags: c_int) zchem.deepsmiles.Options {
    return .{ .rings = flags & 1 == 0, .branches = flags & 2 == 0 };
}

/// DeepSMILES of a SMILES string (text level; the SMILES is not read as a
/// molecule). flags: 1 keeps ring closure digits, 2 keeps branch parentheses.
export fn zchem_smiles_to_deepsmiles(text: [*]const u8, len: usize, flags: c_int) ?[*:0]u8 {
    clearError();
    var diag: zchem.deepsmiles.Diagnostic = .{};
    const out = zchem.deepsmiles.encode(gpa, text[0..len], deepsmilesOptions(flags), &diag) catch |err| {
        encodingError(err, "SMILES", diag.message, diag.pos);
        return null;
    };
    defer gpa.free(out);
    return dupeString(out);
}

export fn zchem_deepsmiles_to_smiles(text: [*]const u8, len: usize, flags: c_int) ?[*:0]u8 {
    clearError();
    var diag: zchem.deepsmiles.Diagnostic = .{};
    const out = zchem.deepsmiles.decode(gpa, text[0..len], deepsmilesOptions(flags), &diag) catch |err| {
        encodingError(err, "DeepSMILES", diag.message, diag.pos);
        return null;
    };
    defer gpa.free(out);
    return dupeString(out);
}

// ---------------------------------------------------------------------------
// R-group decomposition and matched molecular pairs.

const rgd_core_is_smarts: c_int = 1;
const rgd_only_match_at_rgroups: c_int = 2;
const rgd_keep_hydrogen_rgroups: c_int = 4;

/// Decomposes molecules around a core (RDKit's `RGroupDecomposition`): a
/// table with a header line "index<TAB>Core<TAB>R1..." and one line per
/// molecule the core matches: its index, the core as found in it and the R
/// groups ("" where it has none). Returns the number of molecules the core
/// does not match, whose indices are in *unmatched (malloc'ed, NULL when
/// there are none), or -1.
export fn zchem_rgroup_decompose(
    core: [*]const u8,
    core_len: usize,
    flags: c_int,
    mols: [*]const *MolHandle,
    n: usize,
    table: *?[*:0]u8,
    unmatched: *?[*]u32,
) c_long {
    clearError();
    table.* = null;
    unmatched.* = null;
    const core_text = core[0..core_len];
    var query = if (flags & rgd_core_is_smarts != 0) blk: {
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
        break :blk zchem.rgroup_decomp.Core.fromMol(gpa, &m) catch return failOomLong();
    };
    defer query.deinit();

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = arena.alloc(*Mol, n) catch return failOomLong();
    for (mols[0..n], list) |h, *slot| slot.* = &h.mol;
    var result = zchem.rgroup_decomp.decompose(gpa, &query, list, .{
        .only_match_at_rgroups = flags & rgd_only_match_at_rgroups != 0,
        .remove_all_hydrogen_rgroups = flags & rgd_keep_hydrogen_rgroups == 0,
    }) catch return failOomLong();
    defer result.deinit();

    var text: std.ArrayList(u8) = .empty;
    text.appendSlice(arena, "index\tCore") catch return failOomLong();
    for (result.labels) |l| text.print(arena, "\tR{d}", .{l}) catch return failOomLong();
    for (result.rows) |row| {
        text.print(arena, "\n{d}\t{s}", .{ row.index, row.core }) catch return failOomLong();
        for (row.groups) |g| text.print(arena, "\t{s}", .{g orelse ""}) catch return failOomLong();
    }
    const copy = dupeString(text.items) orelse return -1;
    if (result.unmatched.len > 0) {
        const out = gpa.alloc(u32, result.unmatched.len) catch {
            gpa.free(std.mem.span(copy));
            return failOomLong();
        };
        for (result.unmatched, out) |i, *slot| slot.* = @intCast(i);
        unmatched.* = out.ptr;
    }
    table.* = copy;
    return @intCast(result.unmatched.len);
}

/// Matched molecular pair fragmentations (RDKit's `rdMMPA.FragmentMol`): one
/// per line as "core<TAB>side chains" (an empty core for a single cut), the
/// attachment points written `[*:n]`. `pattern` (may be NULL) is a SMARTS of
/// two atoms and the bond between them to cut instead of RDKit's.
export fn zchem_mol_mmpa(handle: *MolHandle, min_cuts: u32, max_cuts: u32, max_cut_bonds: u32, pattern: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    if (min_cuts == 0 or min_cuts > max_cuts or max_cuts > 16) {
        setError("need 1 <= min_cuts <= max_cuts <= 16", .{});
        return null;
    }
    var options: zchem.mmpa.Options = .{ .min_cuts = min_cuts, .max_cuts = max_cuts, .max_cut_bonds = max_cut_bonds };
    var cut: ?Query = null;
    defer if (cut) |*q| q.deinit();
    if (pattern) |p| {
        var diag: zchem.Diagnostic = .{};
        cut = zchem.parseSmarts(gpa, std.mem.span(p), .{ .diagnostic = &diag }) catch |err| {
            inputError(err, "SMARTS", diag);
            return null;
        };
        if (cut.?.numAtoms() != 2) {
            setError("the cut pattern needs two atoms", .{});
            return null;
        }
        options.pattern = &cut.?;
    }
    var result = zchem.mmpa.fragmentMol(gpa, &handle.mol, options) catch {
        oom();
        return null;
    };
    defer result.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const lines = arena.alloc([]const u8, result.items.len) catch {
        oom();
        return null;
    };
    for (result.items, lines) |f, *line| {
        line.* = std.fmt.allocPrint(arena, "{s}\t{s}", .{ f.core orelse "", f.chains }) catch {
            oom();
            return null;
        };
    }
    return joinLines(lines);
}

// ---------------------------------------------------------------------------
// 3D descriptors, surfaces, shape and conformer comparison.

/// The message for an error of the functions that read coordinates.
fn geometryError(err: anyerror, what: []const u8) c_int {
    switch (err) {
        error.OutOfMemory => oom(),
        error.NoCoordinates => setError("{s}: the molecule has no coordinates", .{what}),
        else => setError("{s}: {s}", .{ what, @errorName(err) }),
    }
    return -1;
}

const desc3d_names_z = blk: {
    const names = zchem.descriptors3d.Descriptors.names;
    var out: [names.len][*:0]const u8 = undefined;
    for (names, &out) |name, *z| z.* = name ++ "";
    break :blk out;
};

export fn zchem_descriptors3d_count() usize {
    return desc3d_names_z.len;
}

export fn zchem_descriptors3d_name(index: usize) ?[*:0]const u8 {
    return if (index < desc3d_names_z.len) desc3d_names_z[index] else null;
}

/// RDKit's `Descriptors3D` in the order of `zchem_descriptors3d_name`. Flag
/// 1 gives every atom weight 1 instead of its mass.
export fn zchem_mol_descriptors3d(handle: *const MolHandle, flags: c_int, out: [*]f64) c_int {
    clearError();
    const d = zchem.descriptors3d.compute(&handle.mol, .{ .use_atomic_masses = flags & 1 == 0 }) catch |err| return geometryError(err, "3D descriptors");
    const values = d.values();
    @memcpy(out[0..values.len], &values);
    return 0;
}

const Vector = enum(c_int) { autocorr2d = 0, autocorr3d = 1, rdf = 2, morse = 3, whim = 4, getaway = 5 };

fn vectorLen(kind: Vector) usize {
    const v = zchem.descriptors3d_vectors;
    return switch (kind) {
        .autocorr2d => zchem.autocorr2d.len,
        .autocorr3d => v.autocorr3d_len,
        .rdf => v.rdf_len,
        .morse => v.morse_len,
        .whim => v.whim_len,
        .getaway => v.getaway_len,
    };
}

/// The number of values of a descriptor vector, 0 for an unknown kind.
export fn zchem_descriptor_vector_size(kind: c_int) usize {
    return vectorLen(std.enums.fromInt(Vector, kind) orelse return 0);
}

/// One of RDKit's descriptor vectors with its default parameters (WHIM
/// threshold 0.001, GETAWAY precision 2).
export fn zchem_mol_descriptor_vector(handle: *const MolHandle, kind: c_int, out: [*]f64) c_int {
    clearError();
    const which = std.enums.fromInt(Vector, kind) orelse {
        setError("unknown descriptor vector {d}", .{kind});
        return -1;
    };
    const v = zchem.descriptors3d_vectors;
    const m = &handle.mol;
    (switch (which) {
        .autocorr2d => zchem.autocorr2d.compute(gpa, m, out[0..zchem.autocorr2d.len]),
        .autocorr3d => v.autocorr3d(gpa, m, out[0..v.autocorr3d_len]),
        .rdf => v.rdf(gpa, m, out[0..v.rdf_len]),
        .morse => v.morse(gpa, m, out[0..v.morse_len]),
        .whim => v.whim(gpa, m, v.whim_default_threshold, out[0..v.whim_len]),
        .getaway => v.getaway(gpa, m, 2, out[0..v.getaway_len]),
    }) catch |err| return geometryError(err, "descriptor vector");
    return 0;
}

/// RDKit's Coulomb matrix, row by row: the number of atoms n, with n * n
/// values in *out (malloc'ed), or -1.
export fn zchem_mol_coulomb_matrix(handle: *const MolHandle, out: *?[*]f64) c_long {
    clearError();
    out.* = null;
    const m = zchem.descriptors3d_vectors.coulombMatrix(gpa, &handle.mol) catch |err| return geometryError(err, "Coulomb matrix");
    // An empty slice has no address `free` could take.
    if (m.len == 0) return 0;
    out.* = m.ptr;
    return @intCast(handle.mol.numAtoms());
}

/// Shrake-Rupley accessible surface area with RDKit's van der Waals radii:
/// out receives the total, the polar and the apolar area, per_atom (may be
/// NULL) the area of each atom. probe_radius < 0 and n_points 0 take
/// FreeSASA's defaults (1.4, 100).
export fn zchem_mol_sasa(handle: *const MolHandle, probe_radius: f64, n_points: u32, out: *[3]f64, per_atom: ?[*]f64) c_int {
    clearError();
    const radii = zchem.sasa.vdwRadii(gpa, &handle.mol) catch return failOom();
    defer gpa.free(radii);
    var found = zchem.sasa.compute(gpa, &handle.mol, radii, .{
        .probe_radius = if (probe_radius < 0) zchem.sasa.default_probe_radius else probe_radius,
        .n_points = if (n_points == 0) zchem.sasa.default_points else n_points,
    }) catch |err| return geometryError(err, "surface area");
    defer found.deinit();
    out.* = .{ found.total, found.polar, found.apolar };
    if (per_atom) |p| @memcpy(p[0..found.atoms.len], found.atoms);
    return 0;
}

/// RDKit's `DoubleCubicLatticeVolume`: surface area, volume, van der Waals
/// volume, compactness, packing density, polar surface area, polar volume.
/// probe_radius < 0 takes 1.4.
export fn zchem_mol_dclv(handle: *const MolHandle, probe_radius: f64, out: *[7]f64) c_int {
    clearError();
    const r = zchem.dclv.compute(gpa, &handle.mol, null, .{ .probe_radius = if (probe_radius < 0) 1.4 else probe_radius }) catch |err| return geometryError(err, "lattice volume");
    out.* = .{ r.surface_area, r.volume, r.vdw_volume, r.compactness, r.packing_density, r.polar_surface_area, r.polar_volume };
    return 0;
}

/// USRCAT's compiled atom classes.
const UsrModel = struct {
    model: zchem.usr.Model,

    fn init(allocator: Allocator) Allocator.Error!UsrModel {
        return .{
            .model = zchem.usr.Model.init(allocator) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // The patterns are constants of `usr.zig`, which its tests read.
                else => unreachable,
            },
        };
    }
};
var usr_model: Shared(UsrModel) = .{};

/// The 12 USR values (RDKit's `GetUSR`).
export fn zchem_mol_usr(handle: *const MolHandle, out: *[12]f64) c_int {
    clearError();
    out.* = zchem.usr.usr(gpa, &handle.mol) catch |err| return geometryError(err, "USR");
    return 0;
}

/// The 60 USRCAT values (RDKit's `GetUSRCAT` with its default atom classes).
export fn zchem_mol_usrcat(handle: *MolHandle, out: *[60]f64) c_int {
    clearError();
    const model = usr_model.get() catch return failOom();
    const values = zchem.usr.usrcat(gpa, &model.model, &handle.mol, null) catch |err| return geometryError(err, "USRCAT");
    defer gpa.free(values);
    @memcpy(out, values);
    return 0;
}

/// RDKit's `GetUSRScore` of two descriptors of n values (a multiple of 12);
/// weights (may be NULL) has one entry per block of 12.
export fn zchem_usr_score(a: [*]const f64, b: [*]const f64, n: usize, weights: ?[*]const f64, out: *f64) c_int {
    clearError();
    const w: ?[]const f64 = if (weights) |p| p[0 .. n / 12] else null;
    out.* = zchem.usr.score(a[0..n], b[0..n], w) catch {
        setError("USR descriptors need the same length, a multiple of 12", .{});
        return -1;
    };
    return 0;
}

const ShapeMeasure = enum(c_int) { tanimoto = 0, tversky = 1, protrude = 2, oriented_tanimoto = 3 };

/// A shape measure of two molecules as placed (RDKit's `ShapeTanimotoDist`,
/// `ShapeTverskyIndex`, `ShapeProtrudeDist`) or, for the oriented Tanimoto
/// distance, after each is put on its principal axes. alpha and beta are
/// read for the Tversky index only. Flags: 1 counts hydrogens, 2 keeps the
/// order of the molecules for the protrude distance, 4 tries the half
/// turns for the oriented distance.
export fn zchem_shape_distance(a: *const MolHandle, b: *const MolHandle, measure: c_int, flags: c_int, alpha: f64, beta: f64, out: *f64) c_int {
    clearError();
    const which = std.enums.fromInt(ShapeMeasure, measure) orelse {
        setError("unknown shape measure {d}", .{measure});
        return -1;
    };
    const options: zchem.shape.Options = .{ .ignore_hs = flags & 1 == 0, .allow_reordering = flags & 2 == 0 };
    const s = zchem.shape;
    out.* = (switch (which) {
        .tanimoto => s.tanimotoDist(gpa, &a.mol, &b.mol, options),
        .tversky => s.tverskyIndex(gpa, &a.mol, &b.mol, alpha, beta, options),
        .protrude => s.protrudeDist(gpa, &a.mol, &b.mol, options),
        .oriented_tanimoto => s.orientedTanimotoDist(gpa, &a.mol, &b.mol, options, flags & 4 != 0),
    }) catch |err| return geometryError(err, "shape comparison");
    return 0;
}

/// The torsion fingerprint deviation of two sets of coordinates of one
/// molecule (RDKit's `GetTFDBetweenMolecules`). Flags: 1 normalizes each
/// torsion by its own largest deviation, 2 leaves out the weights, 4 keeps
/// torsions next to triple bonds.
export fn zchem_mol_tfd(a: *MolHandle, b: *MolHandle, flags: c_int, out: *f64) c_int {
    clearError();
    out.* = zchem.tfd.tfdBetweenMolecules(gpa, &a.mol, &b.mol, .{
        .max_dev = if (flags & 1 != 0) .spec else .equal,
        .use_weights = flags & 2 == 0,
        .ignore_colinear_bonds = flags & 4 == 0,
    }) catch |err| {
        switch (err) {
            error.DifferentMolecules => setError("TFD: the two are not the same molecule", .{}),
            error.NoCentralBond => setError("TFD: the molecule has no central bond", .{}),
            else => return geometryError(err, "TFD"),
        }
        return -1;
    };
    return 0;
}

/// Open3DAlign (RDKit's `GetO3A`, or `GetCrippenO3A` with flag 1): moves
/// the probe onto the reference. Flags: 2 allows the mirror image, 4
/// refines the superposition the molecules have, 8 leaves the probe where
/// it is. *score (may be NULL) receives the O3A score, *rmsd (may be NULL)
/// the RMSD of the matched atoms.
export fn zchem_mol_o3a(probe: *MolHandle, ref: *MolHandle, flags: c_int, score: ?*f64, rmsd: ?*f64) c_int {
    clearError();
    const options: zchem.o3a.Options = .{ .reflect = flags & 2 != 0, .local_only = flags & 4 != 0 };
    var found = (if (flags & 1 != 0) blk: {
        const model = crippen_model.get() catch return failOom();
        break :blk zchem.o3a.computeCrippenWith(gpa, model, &probe.mol, &ref.mol, options);
    } else zchem.o3a.computeMmff(gpa, &probe.mol, &ref.mol, options)) catch |err| {
        if (err == error.MissingAtomTypes) {
            setError("Open3DAlign: MMFF94 has no parameters for a molecule", .{});
            return -1;
        }
        return geometryError(err, "Open3DAlign");
    };
    defer found.deinit();
    if (score) |s| s.* = found.score;
    const value = if (flags & 8 != 0)
        (found.transform(&probe.mol, &ref.mol) catch |err| return geometryError(err, "Open3DAlign")).rmsd
    else
        found.apply(&probe.mol, &ref.mol) catch |err| return geometryError(err, "Open3DAlign");
    if (rmsd) |r| r.* = value;
    return 0;
}

// ---------------------------------------------------------------------------
// RASCAL, Fraggle, scaffold trees and networks, molzip, enumeration,
// abbreviations, reaction templates.

const rascal_flags = struct {
    const ring_matches_ring_only: c_int = 1;
    const complete_smallest_rings: c_int = 2;
    const exact_connections_match: c_int = 4;
    const single_largest_frag: c_int = 8;
    const ignore_bond_orders: c_int = 16;
    const partial_aromatic_rings: c_int = 32;
    const match_atom_aromaticity: c_int = 64;
    const canonical_order: c_int = 128;
};

/// RASCAL's maximum common edge substructure of two molecules (RDKit's
/// `rdRascalMCES.FindMCES`): the SMARTS of the best one, "" when the
/// molecules are less similar than the threshold or share nothing. out
/// (may be NULL) receives the Johnson similarity, the number of bonds and
/// the number of atoms; *timed_out (may be NULL) whether max_steps (0: no
/// limit) ended the search.
export fn zchem_rascal_mces(a: *MolHandle, b: *MolHandle, flags: c_int, threshold: f64, max_steps: u64, out: ?*[3]f64, timed_out: ?*c_int) ?[*:0]u8 {
    clearError();
    if (out) |o| o.* = .{ 0, 0, 0 };
    if (timed_out) |t| t.* = 0;
    var found = zchem.rascal.findMces(gpa, &a.mol, &b.mol, .{
        .similarity_threshold = threshold,
        .ring_matches_ring_only = flags & rascal_flags.ring_matches_ring_only != 0,
        .complete_smallest_rings = flags & rascal_flags.complete_smallest_rings != 0,
        .exact_connections_match = flags & rascal_flags.exact_connections_match != 0,
        .single_largest_frag = flags & rascal_flags.single_largest_frag != 0,
        .ignore_bond_orders = flags & rascal_flags.ignore_bond_orders != 0,
        .complete_aromatic_rings = flags & rascal_flags.partial_aromatic_rings == 0,
        .ignore_atom_aromaticity = flags & rascal_flags.match_atom_aromaticity == 0,
        .canonical_order = flags & rascal_flags.canonical_order != 0,
        .max_steps = max_steps,
    }) catch {
        oom();
        return null;
    };
    defer found.deinit();
    if (found.items.len == 0) return dupeString("");
    const best = found.items[0];
    if (out) |o| o.* = .{ best.similarity, @floatFromInt(best.bond_matches.len), @floatFromInt(best.atom_matches.len) };
    if (timed_out) |t| t.* = @intFromBool(best.timed_out);
    return dupeString(best.smarts);
}

/// Fraggle similarity of a molecule to a query (RDKit's
/// `GetFraggleSimilarity`); *fragment (may be NULL) receives the part of
/// the query that gave it (malloc'ed; NULL when the similarity is 0). A
/// negative tversky_threshold takes RDKit's 0.8.
export fn zchem_fraggle_similarity(query: *MolHandle, handle: *MolHandle, tversky_threshold: f64, similarity: *f64, fragment: ?*?[*:0]u8) c_int {
    clearError();
    if (fragment) |f| f.* = null;
    var found = zchem.fraggle.similarity(gpa, &query.mol, &handle.mol, .{
        .tversky_threshold = if (tversky_threshold < 0) 0.8 else tversky_threshold,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.UnreadableFragment => setError("Fraggle: a fragment of the query cannot be read back", .{}),
        }
        return -1;
    };
    defer found.deinit(gpa);
    similarity.* = found.similarity;
    if (fragment) |f| {
        if (found.fragment) |text| f.* = dupeString(text) orelse return -1;
    }
    return 0;
}

/// The scaffold tree of a molecule (Schuffenhauer's rules as ScaffoldGraph
/// applies them): one line per level, "SMILES<TAB>rings<TAB>rule", from
/// the Murcko scaffold down to one ring; "" without rings. Flag 1 applies
/// the paper's rule 7.
export fn zchem_mol_scaffold_tree(handle: *MolHandle, flags: c_int) ?[*:0]u8 {
    clearError();
    const chain = zchem.scaffold_tree.treeWith(gpa, &handle.mol, .{ .rule7 = flags & 1 != 0 }) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("scaffold tree: {s}", .{@errorName(err)});
        return null;
    };
    defer zchem.scaffold_tree.freeScaffolds(gpa, chain);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const lines = arena.alloc([]const u8, chain.len) catch {
        oom();
        return null;
    };
    for (chain, lines) |s, *line| {
        line.* = std.fmt.allocPrint(arena, "{s}\t{d}\t{s}", .{ s.smiles, s.n_rings, s.rule.name() }) catch {
            oom();
            return null;
        };
    }
    return joinLines(lines);
}

const network_flags = struct {
    const no_generic: c_int = 1;
    const generic_bonds: c_int = 2;
    const no_without_attachments: c_int = 4;
    const no_with_attachments: c_int = 8;
    const keep_all_fragments: c_int = 16;
    const no_pruning: c_int = 32;
    const keep_isotopes: c_int = 64;
    const keep_chirality: c_int = 128;
    const keep_all_components: c_int = 256;
    const brics: c_int = 512;
};

/// The scaffold network of molecules (RDKit's `CreateScaffoldNetwork`).
/// *nodes receives a line per node, "SMILES<TAB>count<TAB>molecules", and
/// *edges a line per edge, "from<TAB>to<TAB>type" with 0-based node
/// numbers. Returns the number of nodes, or -1.
export fn zchem_scaffold_network(mols: [*]const *MolHandle, n: usize, flags: c_int, nodes: *?[*:0]u8, edges: *?[*:0]u8) c_long {
    clearError();
    nodes.* = null;
    edges.* = null;
    var params: zchem.scaffold_network.Params = if (flags & network_flags.brics != 0) .brics() else .{};
    params.include_generic_scaffolds = flags & network_flags.no_generic == 0;
    params.include_generic_bond_scaffolds = flags & network_flags.generic_bonds != 0;
    params.include_scaffolds_without_attachments = flags & network_flags.no_without_attachments == 0;
    params.include_scaffolds_with_attachments = flags & network_flags.no_with_attachments == 0;
    if (flags & network_flags.keep_all_fragments != 0) params.keep_only_first_fragment = false;
    params.prune_before_fragmenting = flags & network_flags.no_pruning == 0;
    params.flatten_isotopes = flags & network_flags.keep_isotopes == 0;
    params.flatten_chirality = flags & network_flags.keep_chirality == 0;
    params.flatten_keep_largest = flags & network_flags.keep_all_components == 0;

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const inputs = arena.alloc(zchem.scaffold_network.Generator.Input, n) catch return failOomLong();
    for (mols[0..n], inputs) |h, *slot| slot.* = .{ .mol = &h.mol };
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

    var node_text: std.ArrayList(u8) = .empty;
    for (net.nodes.items, 0..) |smiles, i| {
        if (i > 0) node_text.append(arena, '\n') catch return failOomLong();
        node_text.print(arena, "{s}\t{d}\t{d}", .{ smiles, net.counts.items[i], net.molCount(i) }) catch return failOomLong();
    }
    var edge_text: std.ArrayList(u8) = .empty;
    for (net.edges.items, 0..) |e, i| {
        if (i > 0) edge_text.append(arena, '\n') catch return failOomLong();
        edge_text.print(arena, "{d}\t{d}\t{s}", .{ e.begin, e.end, e.type.name() }) catch return failOomLong();
    }
    const node_copy = dupeString(node_text.items) orelse return -1;
    edges.* = dupeString(edge_text.items) orelse {
        gpa.free(std.mem.span(node_copy));
        return -1;
    };
    nodes.* = node_copy;
    return @intCast(net.nodes.items.len);
}

/// Joins molecules at their labelled dummy atoms (RDKit's `molzip`): the
/// molecules together are one input, so one molecule with several
/// fragments works too. label: 0 atom map numbers, 1 isotopes, 2 the
/// isotope labels `FragmentOnBonds` writes.
export fn zchem_molzip(mols: [*]const *MolHandle, n: usize, label: c_int) ?*MolHandle {
    clearError();
    const which: zchem.molzip.Label = switch (label) {
        0 => .atom_map,
        1 => .isotope,
        2 => .fragment_on_bonds,
        else => {
            setError("unknown molzip label {d}", .{label});
            return null;
        },
    };
    const list = gpa.alloc(*const Mol, n) catch {
        oom();
        return null;
    };
    defer gpa.free(list);
    for (mols[0..n], list) |h, *slot| slot.* = &h.mol;
    const zipped = zchem.molzip.zip(gpa, list, .{ .label = which, .real_atom_labels = true }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidLabels => setError("molzip: the labels do not pair up (each needs two atoms with one neighbour)", .{}),
            error.DuplicateBond => setError("molzip: the atoms to join are bonded already", .{}),
        }
        return null;
    };
    return wrapMol(zipped);
}

/// The molecules a Molfile (format 0) or a CXSMILES line (format 1) with
/// position variation, link nodes or repeat units describes (RDKit's
/// `MolEnumerator.Enumerate`). max_per_operation 0 is RDKit's 1000.
/// Returns their number with the handles in *out, or -1.
export fn zchem_enumerate(text: [*]const u8, len: usize, format: c_int, max_per_operation: u32, out: *?[*]?*MolHandle) c_long {
    clearError();
    out.* = null;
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
    return handlesOfMols(found.mols, out);
}

const Abbreviations = struct {
    groups: zchem.abbreviations.Definitions,
    linkers: zchem.abbreviations.Definitions,

    fn init(allocator: Allocator) Allocator.Error!Abbreviations {
        var groups = try zchem.abbreviations.defaultAbbreviations(allocator);
        errdefer groups.deinit();
        return .{ .groups = groups, .linkers = try zchem.abbreviations.defaultLinkers(allocator) };
    }
};
var abbreviation_tables: Shared(Abbreviations) = .{};

/// Replaces groups by labelled dummy atoms, in place (RDKit's
/// `CondenseMolAbbreviations` with its default abbreviations, or with flag
/// 1 its default linkers); CXSMILES output carries the labels. A group is
/// only replaced while the replaced atoms stay below max_coverage of the
/// molecule (negative: RDKit's 0.4).
export fn zchem_mol_abbreviate(handle: *MolHandle, flags: c_int, max_coverage: f64) c_int {
    clearError();
    const tables = abbreviation_tables.get() catch return failOom();
    const defs = if (flags & 1 != 0) tables.linkers else tables.groups;
    zchem.abbreviations.condense(gpa, &handle.mol, defs.items, if (max_coverage < 0) 0.4 else max_coverage) catch return failOom();
    return 0;
}

/// The compiled special groups of the template extractor.
const TemplateExtractor = struct {
    extractor: zchem.reaction_template.Extractor,

    fn init(allocator: Allocator) Allocator.Error!TemplateExtractor {
        return .{
            .extractor = zchem.reaction_template.Extractor.init(allocator) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // The patterns are constants of `reaction_template.zig`.
                else => unreachable,
            },
        };
    }
};
var template_extractor: Shared(TemplateExtractor) = .{};

/// The retro template of an atom-mapped reaction SMILES (rdchiral's
/// `extract_from_reaction`), `products>>reactants`. NULL when there is no
/// template; the message says why.
export fn zchem_reaction_template(text: [*]const u8, len: usize) ?[*:0]u8 {
    clearError();
    const shared = template_extractor.get() catch {
        oom();
        return null;
    };
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const outcome = shared.extractor.extractReactionSmiles(arena_state.allocator(), text[0..len]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NotAReaction => setError("not a reaction SMILES (reactants>agents>products)", .{}),
        }
        return null;
    };
    switch (outcome) {
        .template => |t| return dupeString(t.reaction_smarts),
        .failure => |f| {
            setError("no template: {s}", .{switch (f) {
                .unreadable => "a molecule cannot be read",
                .too_many_unmapped => "a product has more than five unmapped atoms",
                .no_change => "no mapped atom changes",
                .inconsistent_stereo => "the tetrahedral marks of a fragment are inconsistent",
                .invalid => "the template is not a valid reaction",
            }});
            return null;
        },
    }
}

/// Applies a retro template to a molecule given as SMILES (rdchiral's
/// `rdchiralRunText`): the precursor sets, one per line, sorted; "" when
/// the template does not apply.
export fn zchem_retro_run(template: [*]const u8, template_len: usize, smiles: [*]const u8, smiles_len: usize) ?[*:0]u8 {
    clearError();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const outcomes = zchem.reaction_retro.runText(arena_state.allocator(), template[0..template_len], smiles[0..smiles_len]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidTemplate => setError("invalid template", .{}),
            error.InvalidReactant => setError("invalid SMILES", .{}),
            error.ReactantCountMismatch => setError("the template needs exactly one reactant template", .{}),
        }
        return null;
    };
    return joinLines(outcomes);
}

// ---------------------------------------------------------------------------
// Dataset tools: featurization and splits.

const FeaturizerHandle = struct {
    spec: zchem.featurize.Spec,
    featurizer: *zchem.featurize.Featurizer,
};

/// A featurizer for a spec string ("morgan:radius=2,size=1024;maccs"), which
/// turns a molecule into a row of numbers.
export fn zchem_featurizer_new(text: [*]const u8, len: usize) ?*FeaturizerHandle {
    clearError();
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
    const h = handle orelse return;
    h.featurizer.destroy();
    h.spec.deinit();
    gpa.destroy(h);
}

export fn zchem_featurizer_columns(handle: *const FeaturizerHandle) usize {
    return handle.featurizer.n_columns;
}

/// 1 when every column is 0 or 1 (bit fingerprints only).
export fn zchem_featurizer_all_bits(handle: *const FeaturizerHandle) c_int {
    return @intFromBool(handle.spec.allBits());
}

/// The column names, one per line.
export fn zchem_featurizer_column_names(handle: *const FeaturizerHandle) ?[*:0]u8 {
    clearError();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const names = handle.spec.columnNames(arena_state.allocator()) catch {
        oom();
        return null;
    };
    return joinLines(names);
}

/// Fills row (`zchem_featurizer_columns` values) for a molecule; a
/// descriptor that cannot be computed is NaN.
export fn zchem_featurizer_compute(handle: *const FeaturizerHandle, mol: *MolHandle, row: [*]f64) c_int {
    clearError();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    handle.featurizer.compute(arena_state.allocator(), &mol.mol, row[0..handle.featurizer.n_columns]) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.InvalidFingerprintSize => setError("invalid fingerprint size in the spec", .{}),
        }
        return -1;
    };
    return 0;
}

const SplitMethod = enum(c_int) { random = 0, scaffold = 1, scaffold_balanced = 2, groups = 3, stratified = 4, time = 5 };

/// Numbers arbitrary group labels from 0 without gaps, in the order of
/// their values; returns the number of groups.
fn compactGroups(arena: Allocator, labels: []const u32, ids: []u32) Allocator.Error!usize {
    const sorted = try arena.dupe(u32, labels);
    std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
    var n: usize = 0;
    for (sorted) |v| {
        if (n == 0 or sorted[n - 1] != v) {
            sorted[n] = v;
            n += 1;
        }
    }
    const distinct = sorted[0..n];
    for (labels, ids) |v, *id| {
        id.* = @intCast(std.sort.binarySearch(u32, distinct, v, struct {
            fn order(key: u32, item: u32) std.math.Order {
                return std.math.order(key, item);
            }
        }.order).?);
    }
    return n;
}

/// Assigns each of n molecules to the training (0), validation (1) or test
/// (2) set, or with folds >= 2 to a fold, into out. See the header for the
/// methods and what `groups` and `values` mean for each.
export fn zchem_split(
    mols: [*]const *MolHandle,
    n: usize,
    method: c_int,
    flags: c_int,
    fractions: ?[*]const f64,
    n_fractions: usize,
    seed: u64,
    folds: u32,
    groups: ?[*]const u32,
    values: ?[*]const f64,
    out: [*]u8,
) c_int {
    clearError();
    const which = std.enums.fromInt(SplitMethod, method) orelse {
        setError("unknown split method {d}", .{method});
        return -1;
    };
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const keys = arena.alloc([]const u8, n) catch return failOom();
    for (mols[0..n], keys) |h, *k| k.* = zchem.writeSmiles(arena, &h.mol, .{}) catch return failOom();
    var items: zchem.dataset_split.Items = .{ .keys = keys };
    const ids = arena.alloc(u32, n) catch return failOom();
    switch (which) {
        .random => {},
        .scaffold, .scaffold_balanced => {
            const labels = arena.alloc([]const u8, n) catch return failOom();
            for (mols[0..n], labels) |h, *l| {
                l.* = zchem.dataset_split.scaffoldKey(arena, &h.mol, flags & 1 != 0) catch |err| {
                    if (err == error.OutOfMemory) oom() else setError("split: no scaffold for a molecule: {s}", .{@errorName(err)});
                    return -1;
                };
            }
            items.group_keys = zchem.dataset_split.groupLabels(arena, labels, ids) catch return failOom();
            items.groups = ids;
        },
        .groups, .stratified => {
            const given = groups orelse {
                setError("this split method needs a group for every molecule", .{});
                return -1;
            };
            const count = compactGroups(arena, given[0..n], ids) catch return failOom();
            if (which == .stratified) {
                items.classes = ids;
            } else {
                // A group is ordered among groups of its size by the
                // smallest key of its members.
                const group_keys = arena.alloc([]const u8, count) catch return failOom();
                const seen = arena.alloc(bool, count) catch return failOom();
                @memset(seen, false);
                for (ids, keys) |g, key| {
                    if (!seen[g] or std.mem.lessThan(u8, key, group_keys[g])) group_keys[g] = key;
                    seen[g] = true;
                }
                items.groups = ids;
                items.group_keys = group_keys;
            }
        },
        .time => {
            const given = values orelse {
                setError("the time split needs a value for every molecule", .{});
                return -1;
            };
            items.values = given[0..n];
        },
    }
    const default_fractions = [_]f64{ 0.8, 0.1, 0.1 };
    const assigned = zchem.dataset_split.assign(arena, items, .{
        .method = switch (which) {
            .random => .random,
            .scaffold => .scaffold,
            .scaffold_balanced => .scaffold_balanced,
            .groups => .cluster,
            .stratified => .stratified,
            .time => .time,
        },
        .fractions = if (fractions) |f| f[0..n_fractions] else &default_fractions,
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
    @memcpy(out[0..n], assigned);
    return 0;
}

// ---------------------------------------------------------------------------
// Substructure library and RASCAL clustering.

const LibraryHandle = struct { lib: zchem.substruct_library.Library };

/// A pool of one worker, the calling thread: a search runs on the thread
/// that asks for it.
fn callerPool() Allocator.Error!zchem.parallel.Pool {
    return zchem.parallel.Pool.init(gpa, std.Io.Threaded.global_single_threaded.io(), 1);
}

/// An empty substructure library (RDKit's `SubstructLibrary` with pattern
/// fingerprints). Flag 1 stores canonical SMILES instead of zchem's binary
/// form.
export fn zchem_sublib_new(flags: c_int) ?*LibraryHandle {
    clearError();
    const handle = gpa.create(LibraryHandle) catch {
        oom();
        return null;
    };
    handle.lib = zchem.substruct_library.Library.init(gpa, .{ .holder = if (flags & 1 != 0) .smiles else .binary }) catch {
        gpa.destroy(handle);
        oom();
        return null;
    };
    return handle;
}

export fn zchem_sublib_free(handle: ?*LibraryHandle) void {
    const h = handle orelse return;
    h.lib.deinit();
    gpa.destroy(h);
}

export fn zchem_sublib_size(handle: *const LibraryHandle) usize {
    return handle.lib.count();
}

/// Adds a molecule with a label (may be NULL): its index, or -1.
export fn zchem_sublib_add(handle: *LibraryHandle, mol: *MolHandle, label: ?[*:0]const u8) c_long {
    clearError();
    const index = handle.lib.addMol(&mol.mol, if (label) |l| std.mem.span(l) else "") catch return failOomLong();
    return @intCast(index);
}

export fn zchem_sublib_mol(handle: *const LibraryHandle, index: usize) ?*MolHandle {
    clearError();
    const mol = handle.lib.getMol(gpa, index) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NoSuchMolecule => setError("the library has no molecule {d}", .{index}),
            else => setError("the library is damaged: {s}", .{@errorName(err)}),
        }
        return null;
    };
    return wrapMol(mol);
}

/// The label of a molecule ("" without one), malloc'ed.
export fn zchem_sublib_label(handle: *const LibraryHandle, index: usize) ?[*:0]u8 {
    clearError();
    if (index >= handle.lib.count()) {
        setError("the library has no molecule {d}", .{index});
        return null;
    }
    return dupeString(handle.lib.label(index));
}

/// The indices, ascending, of the molecules that contain the query, at
/// most max_results (0: all), in *out (malloc'ed; NULL for none). Returns
/// their number, or -1. flags are those of `zchem_has_substruct_match`.
export fn zchem_sublib_matches(handle: *const LibraryHandle, query: *const QueryHandle, flags: c_int, max_results: usize, out: *?[*]u32) c_long {
    clearError();
    out.* = null;
    var pool = callerPool() catch return failOomLong();
    defer pool.deinit();
    const hits = handle.lib.getMatches(gpa, &pool, &query.query, .{
        .max_results = if (max_results == 0) std.math.maxInt(usize) else max_results,
        .match = matchOptions(flags, 1),
    }) catch return failOomLong();
    if (hits.len == 0) {
        gpa.free(hits);
        return 0;
    }
    out.* = hits.ptr;
    return @intCast(hits.len);
}

/// The library as bytes (malloc'ed, *len long) that `zchem_sublib_from_bytes`
/// reads and `zchem sublib` reads as a file.
export fn zchem_sublib_to_bytes(handle: *const LibraryHandle, len: *usize) ?[*]u8 {
    clearError();
    const bytes = handle.lib.toBytes(gpa) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("cannot write the library: {s}", .{@errorName(err)});
        return null;
    };
    len.* = bytes.len;
    return bytes.ptr;
}

export fn zchem_sublib_from_bytes(bytes: [*]const u8, len: usize) ?*LibraryHandle {
    clearError();
    const handle = gpa.create(LibraryHandle) catch {
        oom();
        return null;
    };
    handle.lib = zchem.substruct_library.Library.fromBytes(gpa, bytes[0..len]) catch |err| {
        gpa.destroy(handle);
        switch (err) {
            error.OutOfMemory => oom(),
            error.UnsupportedByteOrder => setError("the library was written with the other byte order", .{}),
            else => setError("not a substructure library", .{}),
        }
        return null;
    };
    return handle;
}

/// RASCAL clusters of molecules (RDKit's `RascalCluster`, or with flag 1
/// `RascalButinaCluster`): one line per cluster, the 0-based indices of its
/// molecules separated by spaces. The fuzzy clusters may overlap, and
/// their last line holds the molecules without a neighbour (it is empty
/// when every molecule has one). A negative similarity_cutoff takes
/// RDKit's 0.7.
export fn zchem_rascal_cluster(mols: [*]const *MolHandle, n: usize, flags: c_int, similarity_cutoff: f64) ?[*:0]u8 {
    clearError();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // The clustering reads the molecules through one slice; these are
    // views, not copies to free.
    const list = arena.alloc(Mol, n) catch {
        oom();
        return null;
    };
    for (mols[0..n], list) |h, *slot| slot.* = h.mol;
    const options: zchem.rascal_cluster.Options = .{ .similarity_cutoff = if (similarity_cutoff < 0) 0.7 else similarity_cutoff };
    var found = (if (flags & 1 != 0)
        zchem.rascal_cluster.butinaCluster(gpa, list, options, null)
    else
        zchem.rascal_cluster.cluster(gpa, list, options, null)) catch |err| {
        if (err == error.OutOfMemory) oom() else setError("RASCAL clustering: {s}", .{@errorName(err)});
        return null;
    };
    defer found.deinit();
    var text: std.ArrayList(u8) = .empty;
    for (found.items, 0..) |members, c| {
        if (c > 0) text.append(arena, '\n') catch {
            oom();
            return null;
        };
        for (members, 0..) |m, k| {
            text.print(arena, "{s}{d}", .{ if (k > 0) " " else "", m }) catch {
                oom();
                return null;
            };
        }
    }
    return dupeString(text.items);
}

// ---------------------------------------------------------------------------
// Conformer sets, chemical features, pharmacophores and feature maps.

/// Several conformers (RDKit's `EmbedMultipleConfs` followed by UFF), each
/// a new molecule with its hydrogens as atoms, lowest energy first.
/// prune_rms > 0 drops conformers closer than that to one already kept.
/// *energies (may be NULL) receives a malloc'ed array of UFF energies, NaN
/// for a conformer that was not optimized. Flag 1 skips the optimization.
export fn zchem_mol_embed_multiple(handle: *const MolHandle, seed: u64, conformers: u32, prune_rms: f64, flags: c_int, out: *?[*]?*MolHandle, energies: ?*?[*]f64) c_long {
    clearError();
    out.* = null;
    if (energies) |e| e.* = null;
    var info: zchem.embed.Diagnostic = .{};
    var set = zchem.embed.embedMultiple(gpa, &handle.mol, .{
        .seed = seed,
        .optimize = flags & 1 == 0,
        .diagnostic = &info,
    }, .{ .num_conformers = @max(conformers, 1), .prune_rms_thresh = prune_rms }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.EmbedFailed => setError("no 3D conformer found in {d} attempts", .{info.attempts}),
        }
        return -1;
    };
    defer set.deinit();
    const n = set.conformers.len;
    const mols = gpa.alloc(Mol, n) catch return failOomLong();
    defer gpa.free(mols);
    var made: usize = 0;
    defer for (mols[0..made]) |*m| m.deinit();
    for (set.conformers) |c| {
        mols[made] = set.mol.clone(gpa) catch return failOomLong();
        made += 1;
        mols[made - 1].setCoords(c.coords, true) catch return failOomLong();
    }
    var values: ?[]f64 = null;
    if (energies != null) {
        values = gpa.alloc(f64, n) catch return failOomLong();
        for (set.conformers, values.?) |c, *v| v.* = c.energy orelse std.math.nan(f64);
    }
    const count = handlesOfMols(mols, out);
    if (count < 0) {
        if (values) |v| gpa.free(v);
        return count;
    }
    if (energies) |e| e.* = values.?.ptr;
    return count;
}

/// The coordinates of n conformers of one molecule, given as molecules
/// with the same atoms in the same order.
fn conformerCoords(arena: Allocator, mols: [*]const *MolHandle, n: usize) ?[]const []const zchem.mol.Coord {
    const slices = arena.alloc([]const zchem.mol.Coord, n) catch {
        oom();
        return null;
    };
    for (mols[0..n], slices, 0..) |h, *slot, i| {
        const coords = h.mol.coords orelse {
            setError("conformer {d} has no coordinates", .{i});
            return null;
        };
        if (coords.len != mols[0].mol.numAtoms()) {
            setError("conformer {d} has another number of atoms than the first", .{i});
            return null;
        }
        slot.* = coords;
    }
    return slices;
}

/// The best RMSD between every two of n conformers of one molecule, after
/// superposition and over the molecule's symmetries: n * (n - 1) / 2 values,
/// (1,0), (2,0), (2,1), (3,0), ... Flags: 1 counts hydrogens, 2 compares
/// atom i with atom i only.
export fn zchem_conformer_rmsd_matrix(mols: [*]const *MolHandle, n: usize, flags: c_int, out: [*]f64) c_int {
    clearError();
    if (n == 0) return 0;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const slices = conformerCoords(arena_state.allocator(), mols, n) orelse return -1;
    const matrix = zchem.conformers.rmsdMatrix(gpa, null, &mols[0].mol, slices, .{
        .heavy_atoms_only = flags & 1 == 0,
        .symmetry = flags & 2 == 0,
    }) catch return failOom();
    defer gpa.free(matrix);
    @memcpy(out[0..matrix.len], matrix);
    return 0;
}

/// The torsion fingerprint deviation between every two of n conformers, in
/// the layout of `zchem_conformer_rmsd_matrix`; flags as `zchem_mol_tfd`.
export fn zchem_conformer_tfd_matrix(mols: [*]const *MolHandle, n: usize, flags: c_int, out: [*]f64) c_int {
    clearError();
    if (n == 0) return 0;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const slices = conformerCoords(arena_state.allocator(), mols, n) orelse return -1;
    const matrix = zchem.tfd.tfdMatrix(gpa, &mols[0].mol, slices, .{
        .max_dev = if (flags & 1 != 0) .spec else .equal,
        .use_weights = flags & 2 == 0,
        .ignore_colinear_bonds = flags & 4 == 0,
    }) catch |err| {
        switch (err) {
            error.NoCentralBond => setError("TFD: the molecule has no central bond", .{}),
            else => return geometryError(err, "TFD"),
        }
        return -1;
    };
    defer gpa.free(matrix);
    @memcpy(out[0..matrix.len], matrix);
    return 0;
}

/// Butina clustering of n items from their distances in the layout of
/// `zchem_conformer_rmsd_matrix`; the outputs as `zchem_butina_cluster`.
export fn zchem_cluster_distances(distances: [*]const f64, n: usize, cutoff: f64, flags: c_int, cluster_of: [*]u32, centroids: ?[*]u32) c_long {
    clearError();
    const condensed: zchem.diversity.Condensed = .{ .values = distances[0 .. n * (n -| 1) / 2] };
    var clusters = zchem.diversity.butina(gpa, n, condensed.distance(), cutoff, .{ .reordering = flags & 1 != 0 }) catch return failOomLong();
    defer clusters.deinit();
    for (0..clusters.len()) |c| {
        const members = clusters.get(c);
        if (centroids) |cs| cs[c] = members[0];
        for (members) |m| cluster_of[m] = @intCast(c);
    }
    return @intCast(clusters.len());
}

/// RDKit's `BaseFeatures.fdef`, compiled.
const BaseFeatures = struct {
    factory: zchem.features.Factory,

    fn init(allocator: Allocator) Allocator.Error!BaseFeatures {
        return .{ .factory = try zchem.features.Factory.initBase(allocator) };
    }
};
var base_features: Shared(BaseFeatures) = .{};

/// The chemical features of a molecule (RDKit's `BuildFeatureFactory` on
/// `BaseFeatures.fdef` and `GetFeaturesForMol`): one line per feature,
/// "family<TAB>type<TAB>atoms<TAB>x<TAB>y<TAB>z" with the atoms separated
/// by commas and empty coordinates for a molecule without any. `family`
/// (may be NULL) keeps one family.
export fn zchem_mol_features(handle: *MolHandle, family: ?[*:0]const u8) ?[*:0]u8 {
    clearError();
    const shared = base_features.get() catch {
        oom();
        return null;
    };
    var list = shared.factory.features(gpa, &handle.mol, .{ .family = if (family) |f| std.mem.span(f) else null }) catch {
        oom();
        return null;
    };
    defer list.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var text: std.ArrayList(u8) = .empty;
    writeFeatures(arena, &text, list.items) catch {
        oom();
        return null;
    };
    return dupeString(text.items);
}

fn writeFeatures(arena: Allocator, text: *std.ArrayList(u8), items: []const zchem.features.Feature) Allocator.Error!void {
    for (items, 0..) |f, i| {
        if (i > 0) try text.append(arena, '\n');
        try text.print(arena, "{s}\t{s}\t", .{ f.family, f.name });
        for (f.atoms, 0..) |atom, k| try text.print(arena, "{s}{d}", .{ if (k > 0) "," else "", atom });
        if (f.position) |p| {
            try text.print(arena, "\t{d}\t{d}\t{d}", .{ p[0], p[1], p[2] });
        } else {
            try text.appendSlice(arena, "\t\t\t");
        }
    }
}

/// The ways a pharmacophore fits a molecule (RDKit's
/// `EmbedLib.GetAllPharmacophoreMatches`). `families` names the family of
/// each pharmacophore feature, separated by commas; `bounds` holds
/// n_bounds entries of four numbers, the two features (0-based) and the
/// lowest and highest distance between them in Angstrom (pairs not listed
/// are free). One line per match: for each pharmacophore feature in order,
/// "Family@atoms", separated by spaces. Flag 1 ignores the distances (the
/// molecule needs no coordinates). limit 0 is no limit.
export fn zchem_mol_pharmacophore_matches(handle: *MolHandle, families: [*:0]const u8, bounds: ?[*]const f64, n_bounds: usize, flags: c_int, limit: usize) ?[*:0]u8 {
    clearError();
    const shared = base_features.get() catch {
        oom();
        return null;
    };
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var specs: std.ArrayList(zchem.pharm3d.Feature) = .empty;
    var names = std.mem.splitScalar(u8, std.mem.span(families), ',');
    while (names.next()) |raw| {
        const name = std.mem.trim(u8, raw, " \t");
        var known = false;
        for (shared.factory.definitions) |d| known = known or std.mem.eql(u8, d.family, name);
        if (!known) {
            setError("unknown feature family '{s}'", .{name});
            return null;
        }
        specs.append(arena, .{ .family = name, .pos = .{ 0, 0, 0 } }) catch {
            oom();
            return null;
        };
    }
    var p = zchem.pharm3d.Pharmacophore.initUnbounded(gpa, specs.items) catch {
        oom();
        return null;
    };
    defer p.deinit();
    if (bounds) |b| {
        for (0..n_bounds) |k| {
            const row = b[4 * k ..][0..4];
            const n: f64 = @floatFromInt(specs.items.len);
            if (!(row[0] >= 0 and row[1] >= 0 and row[0] < n and row[1] < n and row[0] != row[1] and row[2] <= row[3])) {
                setError("bound {d}: two different features of the pharmacophore and a lowest distance not above the highest", .{k});
                return null;
            }
            const i: usize = @intFromFloat(row[0]);
            const j: usize = @intFromFloat(row[1]);
            p.setLowerBound(i, j, row[2]) catch unreachable;
            p.setUpperBound(i, j, row[3]) catch unreachable;
        }
    }
    var list = shared.factory.features(gpa, &handle.mol, .{}) catch {
        oom();
        return null;
    };
    defer list.deinit();
    var matches = zchem.pharm3d.getAllPharmacophoreMatches(gpa, &handle.mol, list.items, &p, .{
        .check_3d = flags & 1 == 0,
        .limit = limit,
    }) catch |err| {
        switch (err) {
            error.OutOfMemory => oom(),
            error.NoCoordinates => setError("the molecule has no coordinates", .{}),
            error.IndexOutOfBounds => setError("pharmacophore: feature out of range", .{}),
        }
        return null;
    };
    defer matches.deinit();
    var text: std.ArrayList(u8) = .empty;
    writeMatches(arena, &text, matches.items, list.items) catch {
        oom();
        return null;
    };
    return dupeString(text.items);
}

fn writeMatches(arena: Allocator, text: *std.ArrayList(u8), matches: []const []const usize, feats: []const zchem.features.Feature) Allocator.Error!void {
    for (matches, 0..) |m, mi| {
        if (mi > 0) try text.append(arena, '\n');
        for (m, 0..) |fi, k| {
            if (k > 0) try text.append(arena, ' ');
            const f = feats[fi];
            try text.print(arena, "{s}@", .{f.family});
            for (f.atoms, 0..) |atom, ai| try text.print(arena, "{s}{d}", .{ if (ai > 0) "," else "", atom });
        }
    }
}

/// The feature map score of a probe against the features of a reference
/// molecule (RDKit's `FeatMap.ScoreFeats` with the default parameters: a
/// Gaussian of width 1 cut off at 2.5 Angstrom, every pair of features of
/// one family counted). Both molecules need coordinates and are compared
/// as placed. mode: 0 all, 1 closest, 2 best.
export fn zchem_featmap_score(ref: *MolHandle, probe: *MolHandle, mode: c_int, out: *f64) c_int {
    clearError();
    const shared = base_features.get() catch return failOom();
    if (ref.mol.coords == null or probe.mol.coords == null) {
        setError("both molecules need coordinates", .{});
        return -1;
    }
    var map = zchem.featmap.FeatMap.init(gpa);
    defer map.deinit();
    map.score_mode = switch (mode) {
        0 => .all,
        1 => .closest,
        2 => .best,
        else => {
            setError("unknown score mode {d}", .{mode});
            return -1;
        },
    };
    for (shared.factory.definitions) |d| map.setParams(d.family, .{}) catch return failOom();
    var ref_list = shared.factory.features(gpa, &ref.mol, .{}) catch return failOom();
    defer ref_list.deinit();
    for (ref_list.items) |f| map.addFeature(f, 1.0) catch |err| return geometryError(err, "feature map");
    var probe_list = shared.factory.features(gpa, &probe.mol, .{}) catch return failOom();
    defer probe_list.deinit();
    const points = gpa.alloc(zchem.featmap.Point, probe_list.items.len) catch return failOom();
    defer gpa.free(points);
    for (probe_list.items, points) |f, *slot| slot.* = zchem.featmap.pointFromFeature(f, 0).?;
    var result = map.scoreFeats(gpa, points) catch |err| return geometryError(err, "feature map");
    defer result.deinit();
    out.* = result.total;
    return 0;
}
