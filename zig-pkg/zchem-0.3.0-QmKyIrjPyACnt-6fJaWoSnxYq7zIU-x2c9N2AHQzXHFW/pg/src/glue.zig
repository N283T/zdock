//! C interface between the PostgreSQL extension (`zchem_pg.c`) and zchem.
//!
//! PostgreSQL reports errors with `longjmp`, which would skip Zig's
//! `defer`s, so nothing here calls into the server, except through the
//! few functions of `zchem_pg.c` that never raise (memory, the interrupt
//! flag, the panic that ends the backend). Every function takes
//! plain bytes, returns a status, and leaves a variable-length result in a
//! buffer owned by this module (`Bytes`, valid until the next call). The C
//! side copies it into server memory and raises the error, if any, itself.
//!
//! A backend is a single-threaded process; the module state below relies
//! on that.

const std = @import("std");
const zchem = @import("zchem");

const Allocator = std.mem.Allocator;
const Mol = zchem.Mol;
const Query = zchem.Query;

/// Memory from the server's `zchem` memory context (`zpg_mem_alloc` in
/// `zchem_pg.c`), not from `malloc`: what the extension holds is visible
/// to the server's memory accounting.
const gpa: Allocator = .{ .ptr = undefined, .vtable = &server_vtable };

extern fn zpg_mem_alloc(size: usize, alignment: usize) ?[*]u8;
extern fn zpg_mem_free(ptr: [*]u8) void;

const server_vtable: Allocator.VTable = .{
    .alloc = serverAlloc,
    .resize = serverResize,
    .remap = serverRemap,
    .free = serverFree,
};

fn serverAlloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
    return zpg_mem_alloc(len, alignment.toByteUnits());
}

/// A chunk keeps its size: shrinking is free, growing is a new allocation
/// (`repalloc` could raise).
fn serverResize(_: *anyopaque, memory: []u8, _: std.mem.Alignment, new_len: usize, _: usize) bool {
    return new_len <= memory.len;
}

fn serverRemap(_: *anyopaque, memory: []u8, _: std.mem.Alignment, new_len: usize, _: usize) ?[*]u8 {
    return if (new_len <= memory.len) memory.ptr else null;
}

fn serverFree(_: *anyopaque, memory: []u8, _: std.mem.Alignment, _: usize) void {
    zpg_mem_free(memory.ptr);
}

/// A failed safety check (a bug in zchem) ends this backend with a FATAL
/// error. The default handler would abort the process, which makes the
/// postmaster restart every other session as well.
pub const panic = std.debug.FullPanic(panicToServer);

extern fn zpg_panic(message: [*]const u8, len: usize) noreturn;

fn panicToServer(message: []const u8, first_trace_addr: ?usize) noreturn {
    _ = first_trace_addr;
    zpg_panic(message.ptr, message.len);
}

/// Scratch memory of one call.
var arena_state = std.heap.ArenaAllocator.init(gpa);
var result: std.ArrayList(u8) = .empty;
var error_buf: [512]u8 = undefined;
var error_len: usize = 0;

var pattern_generator: ?zchem.fingerprint.pattern.Generator = null;
var maccs_generator: ?zchem.fingerprint.maccs.Generator = null;
var crippen_model: ?zchem.crippen.Model = null;
var uncharger: ?zchem.standardize.Uncharger = null;
var qed_model: ?zchem.qed.Model = null;
var feature_patterns: ?zchem.fingerprint.feature.Patterns = null;
var sa_model: ?zchem.sascore.Model = null;
var brics_model: ?zchem.brics.Brics = null;
var molhash_model: ?zchem.molhash.Model = null;
var filter_catalogs: [filter_ids.len]?zchem.filter_catalog.Catalog = @splat(null);
const filter_ids = std.enums.values(zchem.filter_catalog.Id);

const Status = enum(c_int) {
    ok = 0,
    /// The user's text is not a valid molecule or pattern; see `zpg_error`.
    invalid_input = 1,
    out_of_memory = 2,
    /// A stored value is not what this version wrote.
    corrupt = 3,
    /// Valid input the operation cannot handle; see `zpg_error`.
    unsupported = 4,
    /// The server has an interrupt pending and the work was abandoned. The
    /// caller lets the server handle it and, if that returns, calls again.
    interrupted = 5,
};

/// Reads the server's "interrupt pending" flag; never raises.
extern fn zpg_interrupt_pending() bool;

/// Larger patterns are refused: the matcher recurses once per pattern atom.
const max_pattern_atoms = 4096;
const max_smarts_len = 1 << 15;
/// `substruct_count` stops counting here, like RDKit's `maxMatches`.
const max_counted_matches = 1000;
/// Working memory a Morgan fingerprint may take. It follows the size of the
/// environments, which for almost every molecule is small; a large graph
/// whose environments soon cover most of it (a lattice, a random cubic
/// graph) at a large radius is the exception this cap is for.
const max_morgan_bytes = 1 << 30;
const max_atom_pair_atoms = 10_000;

/// Hands out memory from `child` until `limit` bytes are in use.
const CappedAllocator = struct {
    child: Allocator,
    limit: usize,
    used: usize = 0,
    hit: bool = false,

    fn allocator(self: *CappedAllocator) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn admit(self: *CappedAllocator, old: usize, new: usize) bool {
        // An interrupt ends the work as it does for the scratch memory; that
        // is not the cap (`hit`).
        if (new > old and giveUp()) return false;
        if (new > old and new - old > self.limit - @min(self.used, self.limit)) {
            self.hit = true;
            return false;
        }
        return true;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CappedAllocator = @ptrCast(@alignCast(ctx));
        if (!self.admit(0, len)) return null;
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.used += len;
        return ptr;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CappedAllocator = @ptrCast(@alignCast(ctx));
        if (!self.admit(memory.len, new_len)) return false;
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.used = self.used - memory.len + new_len;
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CappedAllocator = @ptrCast(@alignCast(ctx));
        if (!self.admit(memory.len, new_len)) return null;
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.used = self.used - memory.len + new_len;
        return ptr;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CappedAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
        self.used -= memory.len;
    }
};

fn checkSmartsLen(len: usize) bool {
    if (len <= max_smarts_len) return true;
    setError("SMARTS is longer than {d} characters", .{max_smarts_len});
    return false;
}

const Bytes = extern struct {
    ptr: [*]const u8,
    len: usize,
};

/// Size in bits of the signature the substructure index stores per row.
pub const signature_bits = 2048;
const signature_words = signature_bits / 64;

/// Most of zchem has no way to be told to stop, but nearly all of it asks
/// for memory as it goes. While the C side watches a call (`zpg_watch`),
/// the scratch memory refuses to give any once the server has an interrupt
/// pending: the call unwinds as if memory had run out, and the C side,
/// which asks `zpg_watch_end` whether that happened, serves the interrupt
/// and calls again if it returns. A result made after a refusal is never
/// used, so code that goes on without the memory it asked for does no harm.
var watching: bool = false;
var abandoned: bool = false;

export fn zpg_watch(on: c_int) void {
    watching = on != 0;
    abandoned = false;
}

/// Ends the watch; whether the call was made to give up.
export fn zpg_watch_end() c_int {
    const gave_up = abandoned;
    watching = false;
    abandoned = false;
    return @intFromBool(gave_up);
}

fn giveUp() bool {
    if (!watching) return false;
    if (!abandoned and zpg_interrupt_pending()) abandoned = true;
    return abandoned;
}

const scratch_vtable: Allocator.VTable = .{
    .alloc = scratchAlloc,
    .resize = scratchResize,
    .remap = scratchRemap,
    .free = scratchFree,
};

fn scratchAlloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
    if (giveUp()) return null;
    return arena_state.allocator().rawAlloc(len, alignment, ret_addr);
}

fn scratchResize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
    if (new_len > memory.len and giveUp()) return false;
    return arena_state.allocator().rawResize(memory, alignment, new_len, ret_addr);
}

fn scratchRemap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
    if (new_len > memory.len and giveUp()) return null;
    return arena_state.allocator().rawRemap(memory, alignment, new_len, ret_addr);
}

fn scratchFree(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
    arena_state.allocator().rawFree(memory, alignment, ret_addr);
}

fn scratch() Allocator {
    _ = arena_state.reset(.{ .retain_with_limit = 1 << 20 });
    return .{ .ptr = undefined, .vtable = &scratch_vtable };
}

fn setError(comptime fmt: []const u8, args: anytype) void {
    const text = std.fmt.bufPrint(&error_buf, fmt, args) catch blk: {
        const tail = "...";
        @memcpy(error_buf[error_buf.len - tail.len ..], tail);
        break :blk error_buf[0..];
    };
    error_len = text.len;
}

fn status(s: Status) c_int {
    return @backingInt(s);
}

fn oom() c_int {
    setError("out of memory", .{});
    return status(.out_of_memory);
}

fn emit(out: *Bytes) c_int {
    out.* = .{ .ptr = result.items.ptr, .len = result.items.len };
    return status(.ok);
}

/// Message of the last call that did not return 0.
export fn zpg_error(out: *Bytes) void {
    out.* = .{ .ptr = &error_buf, .len = error_len };
}

export fn zpg_signature_bytes() usize {
    return signature_bits / 8;
}

// ---------------------------------------------------------------------------
// Reading and writing molecules.

fn inputFailure(err: anyerror, what: []const u8, diag: zchem.Diagnostic) c_int {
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
    return status(.invalid_input);
}

fn emitMol(mol: *const Mol, out: *Bytes) c_int {
    result.clearRetainingCapacity();
    zchem.serialize.writeTo(gpa, &result, mol) catch return oom();
    return emit(out);
}

fn loadMol(allocator: Allocator, ptr: [*]const u8, len: usize) error{ Failed, OutOfMemory }!Mol {
    return zchem.serialize.read(allocator, ptr[0..len]) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidFormat, error.Corrupt => {
            setError("stored molecule is damaged or was written by another version of zchem", .{});
            return error.Failed;
        },
    };
}

fn loadFailure(err: error{ Failed, OutOfMemory }) c_int {
    return switch (err) {
        error.OutOfMemory => oom(),
        error.Failed => status(.corrupt),
    };
}

// Every reader takes `strict` (`zchem.strict_input`): without it, what
// sanitization rejects is kept as written and marked on the atoms
// (`ParseOptions.lenient`); syntax errors fail either way.

export fn zpg_mol_from_smiles(text: [*]const u8, len: usize, strict: c_int, out: *Bytes) c_int {
    const a = scratch();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseSmiles(a, text[0..len], .{ .diagnostic = &diag, .lenient = strict == 0 }) catch |err|
        return inputFailure(err, "SMILES", diag);
    return emitMol(&mol, out);
}

/// SMILES as RDKit writes them: see `smiles_parser.Dialect`.
export fn zpg_mol_from_rdkit_smiles(text: [*]const u8, len: usize, strict: c_int, out: *Bytes) c_int {
    const a = scratch();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseSmiles(a, text[0..len], .{ .diagnostic = &diag, .smiles_dialect = .rdkit, .lenient = strict == 0 }) catch |err|
        return inputFailure(err, "SMILES", diag);
    return emitMol(&mol, out);
}

export fn zpg_mol_from_ctab(text: [*]const u8, len: usize, strict: c_int, out: *Bytes) c_int {
    const a = scratch();
    var diag: zchem.Diagnostic = .{};
    const mol = zchem.parseMolfile(a, text[0..len], .{ .diagnostic = &diag, .lenient = strict == 0 }) catch |err|
        return inputFailure(err, "Molfile", diag);
    return emitMol(&mol, out);
}

fn ccdFailure(err: anyerror, cdiag: zchem.ccd.Diagnostic, bdiag: zchem.builder.Diagnostic, names: ?[]const zchem.ccd.Atom) c_int {
    if (err == error.OutOfMemory) return oom();
    if (cdiag.message.len != 0) {
        if (cdiag.value.len != 0) {
            setError("invalid component: {s} '{s}'", .{ cdiag.message, cdiag.value });
        } else if (cdiag.line) |line| {
            setError("invalid component: {s} (line {d})", .{ cdiag.message, line });
        } else {
            setError("invalid component: {s}", .{cdiag.message});
        }
    } else if (bdiag.atom) |atom| {
        const name = if (names) |n| n[atom].name else "";
        setError("invalid component: {s} (atom {s})", .{ if (bdiag.message.len != 0) bdiag.message else @errorName(err), name });
    } else if (bdiag.bond) |bond| {
        setError("invalid component: {s} (bond {d})", .{ if (bdiag.message.len != 0) bdiag.message else @errorName(err), bond + 1 });
    } else {
        setError("invalid component: {s}", .{if (bdiag.message.len != 0) bdiag.message else @errorName(err)});
    }
    return status(.invalid_input);
}

fn emitComponent(a: Allocator, comp: *const zchem.ccd.Component, strict: c_int, out: *Bytes) c_int {
    var bdiag: zchem.builder.Diagnostic = .{};
    const mol = comp.toMol(a, .{ .lenient = strict == 0, .diagnostic = &bdiag }) catch |err|
        return ccdFailure(err, .{}, bdiag, comp.atoms);
    return emitMol(&mol, out);
}

/// One data block of a file in the wwPDB Chemical Component Dictionary
/// format (`ccd.parseBlock`).
export fn zpg_mol_from_ccd(text: [*]const u8, len: usize, strict: c_int, out: *Bytes) c_int {
    const a = scratch();
    var cdiag: zchem.ccd.Diagnostic = .{};
    const comp = zchem.ccd.parseBlock(a, text[0..len], &cdiag) catch |err|
        return ccdFailure(err, cdiag, .{}, null);
    return emitComponent(a, &comp, strict, out);
}

/// A text column handed over from C: one pointer and length per row, a null
/// pointer for SQL NULL.
const TextColumn = extern struct {
    ptr: [*]const ?[*]const u8,
    lens: [*]const usize,
};

/// A number column: values, and whether each is present.
fn NumberColumn(comptime T: type) type {
    return extern struct {
        values: [*]const T,
        present: [*]const bool,
    };
}

fn textColumn(a: Allocator, col: TextColumn, n: usize, what: []const u8) error{ Failed, OutOfMemory }![]const []const u8 {
    const out = try a.alloc([]const u8, n);
    for (out, 0..) |*o, i| {
        const p = col.ptr[i] orelse {
            setError("invalid component: {s} {d} is NULL", .{ what, i + 1 });
            return error.Failed;
        };
        o.* = p[0..col.lens[i]];
    }
    return out;
}

fn columnFailure(err: error{ Failed, OutOfMemory }) c_int {
    return switch (err) {
        error.OutOfMemory => oom(),
        error.Failed => status(.invalid_input),
    };
}

fn numberColumn(comptime T: type, a: Allocator, col: ?*const NumberColumn(T), n: usize) Allocator.Error!?[]const ?T {
    const c = col orelse return null;
    const out = try a.alloc(?T, n);
    for (out, 0..) |*o, i| o.* = if (c.present[i]) c.values[i] else null;
    return out;
}

/// A component from its `chem_comp_atom` and `chem_comp_bond` columns
/// (`ccd.fromColumns`). Atom columns have `n_atoms` rows, bond columns
/// `n_bonds`; a null charge or coordinate column is absent.
export fn zpg_mol_from_ccd_columns(
    n_atoms: usize,
    atom_id: TextColumn,
    type_symbol: TextColumn,
    charge: ?*const NumberColumn(i32),
    ideal: ?*const [3]NumberColumn(f64),
    model: ?*const [3]NumberColumn(f64),
    n_bonds: usize,
    bond_atom_1: TextColumn,
    bond_atom_2: TextColumn,
    value_order: TextColumn,
    strict: c_int,
    out: *Bytes,
) c_int {
    const a = scratch();
    const Coords = ?[3][]const ?f64;
    const coords = struct {
        fn get(al: Allocator, set: ?*const [3]NumberColumn(f64), n: usize) Allocator.Error!Coords {
            const s3 = set orelse return null;
            var xyz: [3][]const ?f64 = undefined;
            for (&xyz, s3) |*dst, *c| dst.* = (try numberColumn(f64, al, c, n)).?;
            return xyz;
        }
    }.get;
    const cols: zchem.ccd.Columns = .{
        .atom_id = textColumn(a, atom_id, n_atoms, "atom_id") catch |err| return columnFailure(err),
        .type_symbol = textColumn(a, type_symbol, n_atoms, "type_symbol") catch |err| return columnFailure(err),
        .charge = numberColumn(i32, a, charge, n_atoms) catch return oom(),
        .ideal = coords(a, ideal, n_atoms) catch return oom(),
        .model = coords(a, model, n_atoms) catch return oom(),
        .bond_atom_1 = textColumn(a, bond_atom_1, n_bonds, "bond_atom_1") catch |err| return columnFailure(err),
        .bond_atom_2 = textColumn(a, bond_atom_2, n_bonds, "bond_atom_2") catch |err| return columnFailure(err),
        .value_order = textColumn(a, value_order, n_bonds, "value_order") catch |err| return columnFailure(err),
    };
    var cdiag: zchem.ccd.Diagnostic = .{};
    const comp = zchem.ccd.fromColumns(a, cols, &cdiag) catch |err|
        return ccdFailure(err, cdiag, .{}, null);
    return emitComponent(a, &comp, strict, out);
}

/// What lenient reading accepted (`mol.AtomWarnings`), as bits: 1 over
/// valence, 2 not kekulized, 4 aromatic outside a ring.
export fn zpg_mol_warnings(ptr: [*]const u8, len: usize, out: *u32) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    out.* = @as(u8, @bitCast(mol.warnings()));
    return status(.ok);
}

/// What of a molecule its text form carries beyond plain SMILES.
const Cx = enum(c_int) {
    /// Plain SMILES.
    none = 0,
    /// Enhanced stereo groups, which are part of what the molecule is.
    identity = 1,
    /// Everything the CXSMILES writer has: groups, radicals, coordinates.
    all = 2,

    fn options(self: Cx, canonical: bool, isomeric: bool) zchem.WriteOptions {
        return .{
            .canonical = canonical,
            .isomeric = isomeric,
            .cx = self != .none,
            .cx_fields = if (self == .all) .{} else .{ .coords = false, .radicals = false },
        };
    }
};

export fn zpg_mol_to_smiles(ptr: [*]const u8, len: usize, canonical: c_int, isomeric: c_int, cx: c_int, out: *Bytes) c_int {
    const a = scratch();
    const fields = std.enums.fromInt(Cx, cx) orelse .none;
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const text = zchem.writeSmiles(a, &mol, fields.options(canonical != 0, isomeric != 0)) catch return oom();
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

export fn zpg_mol_to_ctab(ptr: [*]const u8, len: usize, v3000: c_int, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const text = zchem.writeMolfile(a, &mol, .{ .force_v3000 = v3000 != 0 }) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("molecule cannot be written as a Molfile: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

/// Steps a common-substructure search gets when it cannot be interrupted.
const max_uninterruptible_mcs_steps = 1_000_000;

/// The maximum common substructure of two molecules as SMARTS (empty when
/// they share nothing). `flags`: 1 ring matches ring only, 2 complete rings
/// only, 4 any atom, 8 any bond, 16 aromatic bonds exact, 32 maximize atoms.
export fn zpg_mol_mcs(a_ptr: [*]const u8, a_len: usize, b_ptr: [*]const u8, b_len: usize, flags: c_int, interruptible: c_int, out: *Bytes) c_int {
    const a = scratch();
    var first = loadMol(a, a_ptr, a_len) catch |err| return loadFailure(err);
    var second = loadMol(a, b_ptr, b_len) catch |err| return loadFailure(err);
    var interrupt: zchem.substructure.Interrupt = .{ .requested = interruptPending };
    const found = zchem.mcs.findMcs(a, &.{ &first, &second }, .{
        .ring_matches_ring_only = flags & 1 != 0,
        .complete_rings_only = flags & 2 != 0,
        .atom_compare = if (flags & 4 != 0) .any else .elements,
        .bond_compare = if (flags & 8 != 0) .any else if (flags & 16 != 0) .order_exact else .order,
        .maximize_bonds = flags & 32 == 0,
        .interrupt = if (interruptible != 0) &interrupt else null,
        .max_steps = if (interruptible != 0) null else max_uninterruptible_mcs_steps,
    }) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("common substructure search failed: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    if (interrupt.interrupted) return status(.interrupted);
    result.clearRetainingCapacity();
    result.appendSlice(gpa, found.smarts) catch return oom();
    return emit(out);
}

/// Embedding cannot be interrupted, so its cost is bounded here: by the
/// size of the molecule and by the attempts a hopeless one gets.
const max_embed_atoms = 150;
const max_embed_attempts = 20;

/// A 3D conformer (explicit hydrogens, UFF-optimized) as a Mol block.
export fn zpg_mol_embed(ptr: [*]const u8, len: usize, seed: u64, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    if (mol.numAtoms() > max_embed_atoms) {
        setError("molecule has more than {d} atoms, too many to embed here", .{max_embed_atoms});
        return status(.unsupported);
    }
    var conformer = zchem.embed.embed(a, &mol, .{ .seed = seed, .max_attempts = max_embed_attempts }) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        error.EmbedFailed => {
            setError("no 3D conformer found in {d} attempts", .{max_embed_attempts});
            return status(.unsupported);
        },
    };
    const text = zchem.writeMolfile(a, &conformer, .{}) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("molecule cannot be written as a Molfile: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

/// A drawing of the molecule; with a pattern (`query_len` > 0, SMARTS or a
/// stored molecule by `kind`), the atoms it matches are marked.
export fn zpg_mol_to_svg(
    ptr: [*]const u8,
    len: usize,
    // Null with `query_len` 0: no pattern to highlight.
    query_ptr: ?[*]const u8,
    query_len: usize,
    kind: c_int,
    out: *Bytes,
) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    var options: zchem.svg.Options = .{};
    if (query_len != 0) {
        const query_kind = std.enums.fromInt(QueryKind, kind) orelse {
            setError("unknown pattern kind", .{});
            return status(.corrupt);
        };
        const query = query_cache.get(query_kind, query_ptr.?[0..query_len]) catch |err| switch (err) {
            error.Unsupported => return status(.unsupported),
            error.Failed, error.OutOfMemory => |e| return loadFailure(e),
        };
        const matches = zchem.getSubstructMatches(a, &mol, query, .{ .max_matches = max_counted_matches }) catch return oom();
        options.highlight_atoms = matches.atoms;
    }
    const text = zchem.svg.write(a, &mol, options) catch return oom();
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

export fn zpg_smarts_check(text: [*]const u8, len: usize) c_int {
    const a = scratch();
    if (!checkSmartsLen(len)) return status(.invalid_input);
    var diag: zchem.Diagnostic = .{};
    const query = zchem.parseSmarts(a, text[0..len], .{ .diagnostic = &diag }) catch |err|
        return inputFailure(err, "SMARTS", diag);
    if (query.numAtoms() > max_pattern_atoms) {
        setError("invalid SMARTS: more than {d} atoms", .{max_pattern_atoms});
        return status(.invalid_input);
    }
    return status(.ok);
}

/// Atom and bond counts, from the header alone.
export fn zpg_mol_counts(ptr: [*]const u8, len: usize, atoms: *u32, bonds: *u32) c_int {
    const bytes = ptr[0..len];
    if (!zchem.serialize.isSerialized(bytes)) {
        setError("stored molecule is damaged or was written by another version of zchem", .{});
        return status(.corrupt);
    }
    atoms.* = std.mem.readInt(u32, bytes[4..8], .little);
    bonds.* = std.mem.readInt(u32, bytes[8..12], .little);
    return status(.ok);
}

// ---------------------------------------------------------------------------
// Substructure search.

const QueryKind = enum(c_int) { mol = 0, smarts = 1 };

/// The pattern of the last search, compiled. A scan applies one pattern to
/// many rows, so one entry is enough.
const QueryCache = struct {
    kind: QueryKind = .mol,
    key: []u8 = &.{},
    query: ?Query = null,

    fn get(self: *QueryCache, kind: QueryKind, bytes: []const u8) error{ Failed, Unsupported, OutOfMemory }!*const Query {
        if (self.query != null and self.kind == kind and std.mem.eql(u8, self.key, bytes)) return &self.query.?;
        if (self.query) |*q| q.deinit();
        self.query = null;
        gpa.free(self.key);
        self.key = &.{};

        const key = try gpa.dupe(u8, bytes);
        errdefer gpa.free(key);
        var query = switch (kind) {
            .mol => blk: {
                if (zchem.serialize.isSerialized(bytes) and
                    std.mem.readInt(u32, bytes[4..8], .little) > max_pattern_atoms)
                {
                    setError("a molecule of more than {d} atoms cannot be used as a pattern", .{max_pattern_atoms});
                    return error.Unsupported;
                }
                var arena = std.heap.ArenaAllocator.init(gpa);
                defer arena.deinit();
                const mol = zchem.serialize.read(arena.allocator(), bytes) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidFormat, error.Corrupt => {
                        setError("stored molecule is damaged or was written by another version of zchem", .{});
                        return error.Failed;
                    },
                };
                break :blk try zchem.queryFromMol(gpa, &mol);
            },
            .smarts => blk: {
                if (!checkSmartsLen(bytes.len)) return error.Unsupported;
                break :blk zchem.parseSmarts(gpa, bytes, .{}) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        setError("stored pattern is not valid SMARTS", .{});
                        return error.Failed;
                    },
                };
            },
        };
        errdefer query.deinit();
        if (query.numAtoms() > max_pattern_atoms) {
            setError("a pattern of more than {d} atoms is not supported", .{max_pattern_atoms});
            return error.Unsupported;
        }
        self.key = key;
        self.kind = kind;
        self.query = query;
        return &self.query.?;
    }
};

var query_cache: QueryCache = .{};

fn interruptPending() bool {
    return zpg_interrupt_pending();
}

/// `count_mode` 0: whether the pattern occurs (`out` is 0 or 1); otherwise
/// the number of distinct atom sets it matches, at most
/// `max_counted_matches`. With `interruptible`, gives up with
/// `Status.interrupted` when the server has an interrupt pending.
export fn zpg_substruct(
    mol_ptr: [*]const u8,
    mol_len: usize,
    query_ptr: [*]const u8,
    query_len: usize,
    kind: c_int,
    use_chirality: c_int,
    count_mode: c_int,
    interruptible: c_int,
    out: *c_int,
) c_int {
    const a = scratch();
    const query_kind = std.enums.fromInt(QueryKind, kind) orelse {
        setError("unknown pattern kind", .{});
        return status(.corrupt);
    };
    out.* = 0;
    const bytes = mol_ptr[0..mol_len];
    if (!zchem.serialize.isSerialized(bytes)) return loadFailure(error.Failed);
    // A molecule with more atoms or bonds than the row cannot match it, and
    // that is the answer whatever its size: `column <@ molecule` uses each
    // row as the pattern, and a row too large to be one (which the index
    // rules out by its signature) is not an error there.
    if (query_kind == .mol) {
        const pattern = query_ptr[0..query_len];
        if (!zchem.serialize.isSerialized(pattern)) return loadFailure(error.Failed);
        if (std.mem.readInt(u32, pattern[4..8], .little) > std.mem.readInt(u32, bytes[4..8], .little)) return status(.ok);
        if (std.mem.readInt(u32, pattern[8..12], .little) > std.mem.readInt(u32, bytes[8..12], .little)) return status(.ok);
    }
    const query = query_cache.get(query_kind, query_ptr[0..query_len]) catch |err| switch (err) {
        error.Unsupported => return status(.unsupported),
        error.Failed, error.OutOfMemory => |e| return loadFailure(e),
    };
    // A pattern with more atoms or bonds than the row cannot match.
    if (query.numAtoms() > std.mem.readInt(u32, bytes[4..8], .little)) return status(.ok);
    if (query.numBonds() > std.mem.readInt(u32, bytes[8..12], .little)) return status(.ok);

    var mol = loadMol(a, mol_ptr, mol_len) catch |err| return loadFailure(err);
    var interrupt: zchem.substructure.Interrupt = .{ .requested = interruptPending };
    const options: zchem.MatchOptions = .{
        .use_chirality = use_chirality != 0,
        .max_matches = max_counted_matches,
        .interrupt = if (interruptible != 0) &interrupt else null,
    };
    if (count_mode == 0) {
        const found = zchem.hasSubstructMatch(a, &mol, query, options) catch return oom();
        out.* = @intFromBool(found);
    } else {
        const count = zchem.countSubstructMatches(a, &mol, query, options) catch return oom();
        out.* = @intCast(count);
    }
    if (interrupt.interrupted) return status(.interrupted);
    return status(.ok);
}

fn emitWords(words: []const u64, n_bits: usize, out: *Bytes) c_int {
    result.clearRetainingCapacity();
    const n_bytes = (n_bits + 7) / 8;
    result.ensureTotalCapacity(gpa, n_bytes) catch return oom();
    for (0..n_bytes) |i| result.appendAssumeCapacity(@truncate(words[i / 8] >> @intCast(8 * (i % 8))));
    return emit(out);
}

fn patternGenerator() Allocator.Error!*const zchem.fingerprint.pattern.Generator {
    if (pattern_generator == null) pattern_generator = try zchem.fingerprint.pattern.Generator.init(gpa);
    return &pattern_generator.?;
}

/// Screening signature of a molecule: every bit set for a pattern molecule
/// is also set for each molecule that contains it.
export fn zpg_mol_signature(ptr: [*]const u8, len: usize, interruptible: c_int, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const generator = patternGenerator() catch return oom();
    var words: [signature_words]u64 = undefined;
    var interrupt: zchem.substructure.Interrupt = .{ .requested = interruptPending };
    generator.bitsInterruptible(a, &mol, signature_bits, &words, if (interruptible != 0) &interrupt else null) catch return oom();
    if (interrupt.interrupted) return status(.interrupted);
    return emitWords(&words, signature_bits, out);
}

/// Screening signature of a pattern: bits every row matching it has in its
/// own signature. For a molecule that is its signature; for SMARTS, what
/// `fingerprint.pattern.QueryScreen` can derive, possibly nothing.
export fn zpg_query_signature(ptr: [*]const u8, len: usize, kind: c_int, interruptible: c_int, out: *Bytes) c_int {
    const query_kind = std.enums.fromInt(QueryKind, kind) orelse {
        setError("unknown pattern kind", .{});
        return status(.corrupt);
    };
    if (query_kind == .mol) return zpg_mol_signature(ptr, len, interruptible, out);

    const a = scratch();
    const query = query_cache.get(.smarts, ptr[0..len]) catch |err| switch (err) {
        error.Unsupported => return status(.unsupported),
        error.Failed, error.OutOfMemory => |e| return loadFailure(e),
    };
    const generator = patternGenerator() catch return oom();
    var words: [signature_words]u64 = undefined;
    var interrupt: zchem.substructure.Interrupt = .{ .requested = interruptPending };
    zchem.fingerprint.pattern.QueryScreen.bits(
        generator,
        a,
        query,
        signature_bits,
        &words,
        if (interruptible != 0) &interrupt else null,
    ) catch return oom();
    if (interrupt.interrupted) return status(.interrupted);
    return emitWords(&words, signature_bits, out);
}

// ---------------------------------------------------------------------------
// Comparison. Molecules are ordered by atom count, bond count and canonical
// SMILES; equal means the same canonical SMILES.

const CanonCache = struct {
    const Entry = struct { key: []u8 = &.{}, smiles: []u8 = &.{}, used: u64 = 0 };
    entries: [4]Entry = @splat(.{}),
    clock: u64 = 0,

    fn get(self: *CanonCache, bytes: []const u8) error{ Failed, OutOfMemory }![]const u8 {
        self.clock += 1;
        var oldest: *Entry = &self.entries[0];
        for (&self.entries) |*e| {
            if (e.smiles.len != 0 and std.mem.eql(u8, e.key, bytes)) {
                e.used = self.clock;
                return e.smiles;
            }
            if (e.used < oldest.used) oldest = e;
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var mol = zchem.serialize.read(arena.allocator(), bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidFormat, error.Corrupt => {
                setError("stored molecule is damaged or was written by another version of zchem", .{});
                return error.Failed;
            },
        };
        const key = try gpa.dupe(u8, bytes);
        errdefer gpa.free(key);
        // With stereo groups: a racemate is not its enantiomer.
        const smiles = try zchem.writeSmiles(gpa, &mol, Cx.identity.options(true, true));
        gpa.free(oldest.key);
        gpa.free(oldest.smiles);
        oldest.* = .{ .key = key, .smiles = smiles, .used = self.clock };
        return smiles;
    }
};

var canon_cache: CanonCache = .{};

export fn zpg_mol_cmp(a_ptr: [*]const u8, a_len: usize, b_ptr: [*]const u8, b_len: usize, out: *c_int) c_int {
    const a = a_ptr[0..a_len];
    const b = b_ptr[0..b_len];
    if (!zchem.serialize.isSerialized(a) or !zchem.serialize.isSerialized(b)) return loadFailure(error.Failed);
    const order = blk: {
        const atoms = std.math.order(std.mem.readInt(u32, a[4..8], .little), std.mem.readInt(u32, b[4..8], .little));
        if (atoms != .eq) break :blk atoms;
        const bonds = std.math.order(std.mem.readInt(u32, a[8..12], .little), std.mem.readInt(u32, b[8..12], .little));
        if (bonds != .eq) break :blk bonds;
        if (std.mem.eql(u8, a, b)) break :blk .eq;
        const sa = canon_cache.get(a) catch |err| return loadFailure(err);
        // `sb` may evict nothing `sa` points to: the cache holds four.
        const sb = canon_cache.get(b) catch |err| return loadFailure(err);
        break :blk std.mem.order(u8, sa, sb);
    };
    out.* = switch (order) {
        .lt => -1,
        .eq => 0,
        .gt => 1,
    };
    return status(.ok);
}

export fn zpg_mol_hash(ptr: [*]const u8, len: usize, out: *u32) c_int {
    const smiles = canon_cache.get(ptr[0..len]) catch |err| return loadFailure(err);
    out.* = @truncate(std.hash.Wyhash.hash(0, smiles));
    return status(.ok);
}

// ---------------------------------------------------------------------------
// Standardization.

/// The reaction of the last call, compiled.
const ReactionCache = struct {
    key: []u8 = &.{},
    reaction: ?zchem.reaction.Reaction = null,

    fn get(self: *ReactionCache, text: []const u8) error{ Failed, OutOfMemory }!*const zchem.reaction.Reaction {
        if (self.reaction != null and std.mem.eql(u8, self.key, text)) return &self.reaction.?;
        if (self.reaction) |*r| r.deinit();
        self.reaction = null;
        gpa.free(self.key);
        self.key = &.{};
        if (text.len > max_smarts_len) {
            setError("reaction SMARTS is longer than {d} characters", .{max_smarts_len});
            return error.Failed;
        }
        const key = try gpa.dupe(u8, text);
        errdefer gpa.free(key);
        var diag: zchem.reaction.Diagnostic = .{};
        const reaction = zchem.reaction.Reaction.parse(gpa, text, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                setError("invalid reaction SMARTS: {s}", .{if (diag.message.len != 0) diag.message else @errorName(err)});
                return error.Failed;
            },
        };
        self.key = key;
        self.reaction = reaction;
        return &self.reaction.?;
    }
};

var reaction_cache: ReactionCache = .{};

export fn zpg_reaction_check(text: [*]const u8, len: usize, n_reactants: *u32) c_int {
    const reaction = reaction_cache.get(text[0..len]) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        error.Failed => return status(.invalid_input),
    };
    n_reactants.* = @intCast(reaction.numReactants());
    return status(.ok);
}

/// Applies a reaction to one or two reactants (`b_len` 0 for one). The
/// products of every product set, sanitized, in the format of
/// `zpg_mol_fragments`; a set with a product that cannot be sanitized is
/// left out. At most `max_counted_matches` sets.
export fn zpg_react(
    text: [*]const u8,
    text_len: usize,
    a_ptr: [*]const u8,
    a_len: usize,
    // Null with `b_len` 0 for one reactant.
    b_ptr: ?[*]const u8,
    b_len: usize,
    count: *u32,
    out: *Bytes,
) c_int {
    const a = scratch();
    const reaction = reaction_cache.get(text[0..text_len]) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        error.Failed => return status(.invalid_input),
    };
    const given: usize = if (b_len == 0) 1 else 2;
    if (reaction.numReactants() != given) {
        setError("the reaction has {d} reactant templates, {d} molecules were given", .{ reaction.numReactants(), given });
        return status(.invalid_input);
    }
    var first = loadMol(a, a_ptr, a_len) catch |err| return loadFailure(err);
    var second: Mol = undefined;
    var mols: [2]*Mol = .{ &first, &second };
    if (given == 2) second = loadMol(a, b_ptr.?, b_len) catch |err| return loadFailure(err);

    var sets = reaction.runReactants(a, mols[0..given], .{ .max_products = max_counted_matches }) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("the reaction could not be applied: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    const ok = a.alloc(bool, sets.mols.len) catch return oom();
    _ = zchem.reaction.sanitizeProducts(a, &sets, ok) catch return oom();

    result.clearRetainingCapacity();
    var n: u32 = 0;
    for (0..sets.len()) |i| {
        const flags = ok[i * sets.width ..][0..sets.width];
        if (std.mem.indexOfScalar(bool, flags, false) != null) continue;
        for (sets.get(i)) |*product| {
            const at = result.items.len;
            result.appendNTimes(gpa, 0, 4) catch return oom();
            zchem.serialize.writeTo(gpa, &result, product) catch return oom();
            std.mem.writeInt(u32, result.items[at..][0..4], @intCast(result.items.len - at - 4), .little);
            n += 1;
        }
    }
    count.* = n;
    return emit(out);
}

var normalizer: ?zchem.standardize.Normalizer = null;
var mordred_calculator: ?zchem.mordred.Calculator = null;

export fn zpg_mordred_count() usize {
    return zchem.mordred.names.len;
}

export fn zpg_mordred_name(index: usize, out: *Bytes) void {
    const name = zchem.mordred.names[index];
    out.* = .{ .ptr = name.ptr, .len = name.len };
}

/// All mordred descriptors as native doubles in the result buffer; a
/// missing value is NaN (the SQL side turns it into NULL).
export fn zpg_mol_mordred(ptr: [*]const u8, len: usize, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    if (mordred_calculator == null) mordred_calculator = zchem.mordred.Calculator.init(gpa) catch return oom();
    const values = mordred_calculator.?.calcAll(a, &mol) catch return oom();
    result.clearRetainingCapacity();
    result.ensureTotalCapacity(gpa, values.len * 8) catch return oom();
    for (values) |value| {
        const x: f64 = switch (value) {
            .value => |v| v,
            .missing => std.math.nan(f64),
        };
        result.appendSliceAssumeCapacity(std.mem.asBytes(&x));
    }
    return emit(out);
}

const Standardization = enum(c_int) {
    largest_fragment = 0,
    uncharge = 1,
    charge_parent = 2,
    remove_stereo = 3,
    remove_isotopes = 4,
    murcko_scaffold = 5,
    generic_scaffold = 6,
    normalize = 7,
    cleanup = 8,
    disconnect_metals = 9,
    reionize = 10,
    remove_fragments = 11,
    canonical_tautomer = 12,
    fragment_parent = 13,
    charge_parent_full = 14,
    isotope_parent = 15,
    stereo_parent = 16,
    tautomer_parent = 17,
    super_parent = 18,
};

/// The compiled patterns of the clean-up, the parents and the tautomer
/// enumerator, and RDKit's salt and solvent patterns.
const Pipeline = struct {
    standardizer: zchem.standardize.Standardizer,
    remover: zchem.standardize.FragmentRemover,

    fn init() Allocator.Error!Pipeline {
        var standardizer = try zchem.standardize.Standardizer.init(gpa, .{});
        errdefer standardizer.deinit();
        return .{ .standardizer = standardizer, .remover = try zchem.standardize.FragmentRemover.init(gpa, .{}) };
    }
};
var pipeline: ?Pipeline = null;

fn getPipeline() Allocator.Error!*const Pipeline {
    if (pipeline == null) pipeline = try Pipeline.init();
    return &pipeline.?;
}

/// `flags`: for `largest_fragment` 1 prefer organic, 2 heavy atoms only;
/// for `uncharge` 1 force, 2 protonation only.
/// For the parents 1 skips the clean-up (RDKit's `skipStandardize`).
export fn zpg_standardize(ptr: [*]const u8, len: usize, which: c_int, flags: c_int, out: *Bytes) c_int {
    const a = scratch();
    const op = std.enums.fromInt(Standardization, which) orelse {
        setError("unknown standardization", .{});
        return status(.unsupported);
    };
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const standardized = standardize(a, &mol, op, flags) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("molecule cannot be standardized: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    return emitMol(&standardized, out);
}

fn standardize(a: Allocator, mol: *Mol, op: Standardization, flags: c_int) zchem.standardize.Error!Mol {
    const s = zchem.standardize;
    if (uncharger == null and (op == .uncharge or op == .charge_parent)) uncharger = try s.Uncharger.init(gpa);
    switch (op) {
        .largest_fragment => return s.largestFragment(a, mol, .{
            .prefer_organic = flags & 1 != 0,
            .heavy_atoms_only = flags & 2 != 0,
        }),
        .uncharge => return uncharger.?.uncharge(a, mol, .{
            .force = flags & 1 != 0,
            .protonation_only = flags & 2 != 0,
        }),
        .charge_parent => return s.chargeParent(&uncharger.?, a, mol, .{}),
        .remove_stereo => {
            try s.removeStereo(mol);
            return mol.*;
        },
        .remove_isotopes => {
            try s.removeIsotopes(a, mol);
            return mol.*;
        },
        .normalize => {
            if (normalizer == null) normalizer = try s.Normalizer.init(gpa);
            return normalizer.?.normalize(a, mol);
        },
        .cleanup => return (try getPipeline()).standardizer.cleanup(a, mol),
        .disconnect_metals => return (try getPipeline()).standardizer.metal_disconnector.disconnect(a, mol),
        .reionize => return (try getPipeline()).standardizer.reionizer.reionize(a, mol, .{}),
        .remove_fragments => return (try getPipeline()).remover.remove(a, mol),
        .canonical_tautomer => return (try getPipeline()).standardizer.tautomer_enumerator.canonicalize(a, mol),
        .fragment_parent, .charge_parent_full, .isotope_parent, .stereo_parent, .tautomer_parent, .super_parent => {
            const kind: s.ParentKind = switch (op) {
                .fragment_parent => .fragment,
                .charge_parent_full => .charge,
                .isotope_parent => .isotope,
                .stereo_parent => .stereo,
                .tautomer_parent => .tautomer,
                else => .super,
            };
            return (try getPipeline()).standardizer.parent(a, mol, kind, flags & 1 != 0);
        },
        .murcko_scaffold => return zchem.scaffold.murckoScaffold(a, mol),
        .generic_scaffold => {
            const scaffold = try zchem.scaffold.murckoScaffold(a, mol);
            return zchem.scaffold.genericScaffold(a, &scaffold);
        },
    }
}

/// The connected components, each serialized and preceded by its length
/// as four little-endian bytes. `count` receives their number.
export fn zpg_mol_fragments(ptr: [*]const u8, len: usize, count: *u32, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const frags = zchem.standardize.fragments(a, &mol) catch return oom();
    result.clearRetainingCapacity();
    for (frags) |*frag| {
        const at = result.items.len;
        result.appendNTimes(gpa, 0, 4) catch return oom();
        zchem.serialize.writeTo(gpa, &result, frag) catch return oom();
        std.mem.writeInt(u32, result.items[at..][0..4], @intCast(result.items.len - at - 4), .little);
    }
    count.* = @intCast(frags.len);
    return emit(out);
}

/// The tautomers, packed as `zpg_mol_fragments` packs fragments.
export fn zpg_mol_tautomers(ptr: [*]const u8, len: usize, count: *u32, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const models = getPipeline() catch return oom();
    const found = models.standardizer.tautomer_enumerator.enumerate(a, &mol) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => {
            setError("tautomers cannot be enumerated: {s}", .{@errorName(err)});
            return status(.unsupported);
        },
    };
    result.clearRetainingCapacity();
    for (found.tautomers) |*tautomer| {
        const at = result.items.len;
        result.appendNTimes(gpa, 0, 4) catch return oom();
        zchem.serialize.writeTo(gpa, &result, tautomer) catch return oom();
        std.mem.writeInt(u32, result.items[at..][0..4], @intCast(result.items.len - at - 4), .little);
    }
    count.* = @intCast(found.tautomers.len);
    return emit(out);
}

/// CIP descriptors as text: `ATOM:LABEL` for centres and `BEGIN-END:LABEL`
/// for double bonds, separated by spaces, atoms numbered from 1 in the
/// order of the stored molecule (that of `mol_to_smiles(m, false)`).
export fn zpg_mol_cip(ptr: [*]const u8, len: usize, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const labels = zchem.cip.assign(a, &mol, .{}) catch return oom();
    result.clearRetainingCapacity();
    for (labels.atoms, 0..) |label, i| {
        const text = cipText(label) orelse continue;
        if (result.items.len != 0) result.append(gpa, ' ') catch return oom();
        result.print(gpa, "{d}:{s}", .{ i + 1, text }) catch return oom();
    }
    for (labels.bonds, mol.bonds.items) |label, bond| {
        const text = cipText(label) orelse continue;
        if (result.items.len != 0) result.append(gpa, ' ') catch return oom();
        result.print(gpa, "{d}-{d}:{s}", .{ bond.begin + 1, bond.end + 1, text }) catch return oom();
    }
    return emit(out);
}

fn cipText(label: zchem.cip.Label) ?[]const u8 {
    return switch (label) {
        .none => null,
        .unknown => "?",
        .R => "R",
        .S => "S",
        .r => "r",
        .s => "s",
        .E => "E",
        .Z => "Z",
        .seq_trans => "e",
        .seq_cis => "z",
        .M => "M",
        .P => "P",
        .m => "m",
        .p => "p",
    };
}

// ---------------------------------------------------------------------------
// Descriptors.

const Descriptor = enum(c_int) {
    amw = 0,
    exact_mw = 1,
    logp = 2,
    mr = 3,
    tpsa = 4,
    hba = 5,
    hbd = 6,
    num_atoms = 7,
    num_heavy_atoms = 8,
    num_rotatable_bonds = 9,
    num_rings = 10,
    num_aromatic_rings = 11,
    num_heteroatoms = 12,
    fraction_csp3 = 13,
    formal_charge = 14,
    num_stereocenters = 15,
    num_unspecified_stereocenters = 16,
    qed = 17,
    labute_asa = 18,
    balaban_j = 19,
    bertz_ct = 20,
    hall_kier_alpha = 21,
    kappa1 = 22,
    kappa2 = 23,
    kappa3 = 24,
    spiro_atoms = 25,
    bridgehead_atoms = 26,
    amide_bonds = 27,
    sa_score = 28,
};

fn qedValue(a: Allocator, mol: *Mol) Allocator.Error!f64 {
    if (qed_model == null) qed_model = try zchem.qed.Model.init(gpa);
    if (crippen_model == null) crippen_model = try zchem.crippen.Model.init(gpa);
    return qed_model.?.calc(a, mol, &crippen_model.?, zchem.qed.weights_mean);
}

fn crippen(a: Allocator, mol: *Mol) Allocator.Error!zchem.crippen.Params {
    if (crippen_model == null) crippen_model = try zchem.crippen.Model.init(gpa);
    return crippen_model.?.calc(a, mol);
}

fn descriptor(a: Allocator, mol: *Mol, which: Descriptor) Allocator.Error!f64 {
    const d = zchem.descriptors;
    return switch (which) {
        .amw => d.molWeight(mol),
        .exact_mw => d.exactMass(mol),
        .logp => (try crippen(a, mol)).logp,
        .mr => (try crippen(a, mol)).mr,
        .tpsa => try d.tpsa(mol, .{}),
        .hba => @floatFromInt(try d.hBondAcceptorCount(mol)),
        .hbd => @floatFromInt(d.hBondDonorCount(mol)),
        .num_atoms => blk: {
            // All atoms, hydrogens included, as RDKit's cartridge counts.
            var total: u32 = mol.numAtoms();
            for (mol.atoms.items) |atom| total += atom.totalHs();
            break :blk @floatFromInt(total);
        },
        .num_heavy_atoms => @floatFromInt(d.heavyAtomCount(mol)),
        .num_rotatable_bonds => @floatFromInt(try d.rotatableBondCount(mol)),
        .num_rings => @floatFromInt(try d.ringCount(mol)),
        .num_aromatic_rings => @floatFromInt(try d.aromaticRingCount(mol)),
        .num_heteroatoms => @floatFromInt(d.heteroatomCount(mol)),
        .fraction_csp3 => d.fractionCsp3(mol),
        .formal_charge => @floatFromInt(d.formalCharge(mol)),
        .num_stereocenters => @floatFromInt(try d.stereocenterCount(a, mol)),
        .num_unspecified_stereocenters => @floatFromInt(try d.unspecifiedStereocenterCount(a, mol)),
        .qed => try qedValue(a, mol),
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
        .sa_score => blk: {
            if (sa_model == null) sa_model = try zchem.sascore.Model.init(gpa);
            break :blk (try sa_model.?.calc(a, mol)) orelse std.math.nan(f64);
        },
    };
}

export fn zpg_descriptor(ptr: [*]const u8, len: usize, which: c_int, out: *f64) c_int {
    const a = scratch();
    const kind = std.enums.fromInt(Descriptor, which) orelse {
        setError("unknown descriptor", .{});
        return status(.unsupported);
    };
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    out.* = descriptor(a, &mol, kind) catch return oom();
    return status(.ok);
}

export fn zpg_mol_formula(ptr: [*]const u8, len: usize, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const text = zchem.descriptors.formula(a, &mol) catch return oom();
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

// ---------------------------------------------------------------------------
// Fingerprints.

/// The numbers are stored in every `tfp` value (`tfp_kinds` in
/// `zchem_pg.c`): a kind keeps its number, a new one takes the next.
const FingerprintKind = enum(c_int) { morgan = 0, rdkit = 1, pattern = 2, maccs = 3, atom_pair = 4, torsion = 5, feature_morgan = 6 };

/// Largest fingerprint a caller may ask for, in bits.
const max_fp_bits = 1 << 16;

/// `param` is the radius for Morgan and the longest path for the RDKit
/// fingerprint. MACCS keys have a fixed size and ignore `n_bits`.
export fn zpg_fingerprint(
    ptr: [*]const u8,
    len: usize,
    kind: c_int,
    param: c_int,
    n_bits: c_int,
    interruptible: c_int,
    out: *Bytes,
) c_int {
    const a = scratch();
    const fp_kind = std.enums.fromInt(FingerprintKind, kind) orelse {
        setError("unknown fingerprint type", .{});
        return status(.unsupported);
    };
    if (fp_kind != .maccs and (n_bits < 8 or n_bits > max_fp_bits or @rem(n_bits, 8) != 0)) {
        setError("fingerprint size must be a multiple of 8 between 8 and {d} bits", .{max_fp_bits});
        return status(.unsupported);
    }
    const fp = zchem.fingerprint;
    // The path of the RDKit-path walker lives in an array of
    // `max_path_limit` entries.
    if (fp_kind == .rdkit and (param < 1 or param > fp.rdkit.max_path_limit)) {
        setError("path length must be between 1 and {d}", .{fp.rdkit.max_path_limit});
        return status(.unsupported);
    }
    if (param < 0 or param > 32) {
        setError("fingerprint radius must be between 0 and 32", .{});
        return status(.unsupported);
    }
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);

    if (fp_kind == .maccs) {
        if (maccs_generator == null) maccs_generator = fp.maccs.Generator.init(gpa) catch return oom();
        const keys = maccs_generator.?.bits(a, &mol) catch return oom();
        return emitWords(&keys.words, @TypeOf(keys).bit_count, out);
    }

    const bits: usize = @intCast(n_bits);
    const words = a.alloc(u64, fp.wordCount(bits)) catch return oom();
    var interrupt: zchem.substructure.Interrupt = .{ .requested = interruptPending };
    switch (fp_kind) {
        .morgan => {
            // Straight from the C allocator, so that what the rounds free
            // is free again and the count is what is in use.
            var capped: CappedAllocator = .{ .child = gpa, .limit = max_morgan_bytes };
            fp.morganBits(capped.allocator(), &mol, .{ .radius = @intCast(param) }, bits, words) catch {
                if (!capped.hit) return oom();
                setError("a Morgan fingerprint of radius {d} of this molecule needs more than {d} MB", .{ param, max_morgan_bytes >> 20 });
                return status(.unsupported);
            };
        },
        .feature_morgan => {
            if (feature_patterns == null) feature_patterns = fp.feature.Patterns.init(gpa) catch return oom();
            var capped: CappedAllocator = .{ .child = gpa, .limit = max_morgan_bytes };
            fp.morganBits(capped.allocator(), &mol, .{
                .radius = @intCast(param),
                .features = true,
                .feature_patterns = &feature_patterns.?,
            }, bits, words) catch {
                if (!capped.hit) return oom();
                setError("a Morgan fingerprint of radius {d} of this molecule needs more than {d} MB", .{ param, max_morgan_bytes >> 20 });
                return status(.unsupported);
            };
        },
        .atom_pair => {
            // All pairs of atoms: quadratic in the size of the molecule.
            if (mol.numAtoms() > max_atom_pair_atoms) {
                setError("molecule has more than {d} atoms, too many for an atom-pair fingerprint", .{max_atom_pair_atoms});
                return status(.unsupported);
            }
            fp.atom_pair.bits(a, &mol, .{}, bits, words) catch return oom();
        },
        .torsion => fp.torsion.bits(a, &mol, .{}, bits, words) catch return oom(),
        .rdkit => {
            fp.rdkit.bits(a, &mol, .{ .max_path = @intCast(param) }, bits, words) catch return oom();
        },
        .pattern => {
            const generator = patternGenerator() catch return oom();
            generator.bitsInterruptible(a, &mol, bits, words, if (interruptible != 0) &interrupt else null) catch return oom();
        },
        .maccs => unreachable,
    }
    if (interrupt.interrupted) return status(.interrupted);
    return emitWords(words, bits, out);
}

export fn zpg_version(out: *Bytes) void {
    const text = zchem.version;
    out.* = .{ .ptr = text, .len = text.len };
}

// ---------------------------------------------------------------------------
// Fragments, filters, hashes, stereoisomers and scaffold trees.

/// Appends one length-prefixed item to `result` (what `put_packed_mols` and
/// `packed_text_array` of `zchem_pg.c` read).
fn appendPacked(bytes: []const u8) Allocator.Error!void {
    var len: [4]u8 = undefined;
    std.mem.writeInt(u32, &len, @intCast(bytes.len), .little);
    try result.appendSlice(gpa, &len);
    try result.appendSlice(gpa, bytes);
}

fn appendPackedMol(mol: *const Mol) Allocator.Error!void {
    const at = result.items.len;
    try result.appendNTimes(gpa, 0, 4);
    try zchem.serialize.writeTo(gpa, &result, mol);
    std.mem.writeInt(u32, result.items[at..][0..4], @intCast(result.items.len - at - 4), .little);
}

/// BRICS fragments (RDKit's `BRICSDecompose`) as sorted SMILES.
export fn zpg_mol_brics(ptr: [*]const u8, len: usize, count: *u32, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    if (brics_model == null) brics_model = zchem.brics.Brics.init(gpa) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        else => unreachable, // the reactions are built in
    };
    const list = brics_model.?.decompose(a, &mol, .{}) catch |err| {
        if (err == error.OutOfMemory) return oom();
        setError("BRICS decomposition failed: {s}", .{@errorName(err)});
        return status(.unsupported);
    };
    result.clearRetainingCapacity();
    for (list) |smiles| appendPacked(smiles) catch return oom();
    count.* = @intCast(list.len);
    return emit(out);
}

fn equalIgnoreCase(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

/// Whether the catalog name the user gave selects the set.
fn catalogSelects(name: []const u8, id: zchem.filter_catalog.Id) bool {
    if (equalIgnoreCase(name, "ALL")) return true;
    if (equalIgnoreCase(name, id.setName())) return true;
    const tag = @tagName(id);
    if (equalIgnoreCase(name, "PAINS")) return std.mem.startsWith(u8, tag, "pains_");
    if (equalIgnoreCase(name, "CHEMBL")) return std.mem.startsWith(u8, tag, "chembl_");
    return false;
}

/// The entries of RDKit's filter catalogs that match, as "SET: entry".
/// `name` is a set (PAINS_A, BRENK, ChEMBL23_Glaxo, ...), PAINS, CHEMBL or
/// ALL. With `interruptible`, gives up between two sets with
/// `Status.interrupted` when the server has an interrupt pending.
export fn zpg_mol_filter_matches(
    ptr: [*]const u8,
    len: usize,
    name: [*]const u8,
    name_len: usize,
    interruptible: c_int,
    count: *u32,
    out: *Bytes,
) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const wanted = name[0..name_len];
    var any = false;
    var n: u32 = 0;
    result.clearRetainingCapacity();
    for (filter_ids, 0..) |id, k| {
        if (!catalogSelects(wanted, id)) continue;
        any = true;
        if (interruptible != 0 and interruptPending()) return status(.interrupted);
        if (filter_catalogs[k] == null) {
            filter_catalogs[k] = zchem.filter_catalog.Catalog.init(gpa, &.{id}) catch |err| switch (err) {
                error.OutOfMemory => return oom(),
                error.InvalidSmarts => unreachable, // the tables are built in
            };
        }
        const found = filter_catalogs[k].?.matches(a, &mol) catch return oom();
        for (found.items) |m| {
            const line = std.fmt.allocPrint(a, "{s}: {s}", .{ id.setName(), m.entry.name }) catch return oom();
            appendPacked(line) catch return oom();
            n += 1;
        }
    }
    if (!any) {
        setError("unknown filter catalog \"{s}\"", .{wanted});
        return status(.invalid_input);
    }
    count.* = n;
    return emit(out);
}

/// One of RDKit's molecular hashes by name: the function's name in RDKit
/// (HetAtomTautomer, MurckoScaffold, ...) or zchem's (het_atom_tautomer),
/// whatever the case.
export fn zpg_mol_molhash(ptr: [*]const u8, len: usize, name: [*]const u8, name_len: usize, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    var wanted: [64]u8 = undefined;
    var w: usize = 0;
    for (name[0..name_len]) |c| {
        if (c == '_') continue;
        if (w == wanted.len) break;
        wanted[w] = std.ascii.toLower(c);
        w += 1;
    }
    const func = inline for (comptime std.enums.values(zchem.molhash.Function)) |f| {
        const plain = comptime blk: {
            var buf: [@tagName(f).len]u8 = undefined;
            var k: usize = 0;
            for (@tagName(f)) |c| {
                if (c == '_') continue;
                buf[k] = c;
                k += 1;
            }
            const final = buf[0..k].*;
            break :blk final;
        };
        if (std.mem.eql(u8, wanted[0..w], &plain)) break f;
    } else {
        setError("unknown hash function \"{s}\"", .{name[0..name_len]});
        return status(.invalid_input);
    };
    if (molhash_model == null) molhash_model = zchem.molhash.Model.init(gpa) catch return oom();
    const text = molhash_model.?.hash(a, &mol, func, .{}) catch return oom();
    result.clearRetainingCapacity();
    result.appendSlice(gpa, text) catch return oom();
    return emit(out);
}

/// The stereoisomers of the stereo elements that are not set, at most
/// `max` (1 to 1024), sorted by canonical SMILES.
export fn zpg_mol_stereoisomers(ptr: [*]const u8, len: usize, max: c_int, count: *u32, out: *Bytes) c_int {
    const a = scratch();
    const mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    if (max < 1 or max > 1024) {
        setError("the number of stereoisomers must be 1 to 1024", .{});
        return status(.invalid_input);
    }
    const found = zchem.stereoisomers.enumerate(a, &mol, .{ .max_isomers = @intCast(max) }) catch |err| switch (err) {
        error.OutOfMemory => return oom(),
        error.TooManyStereoElements => {
            setError("more than 62 stereo elements", .{});
            return status(.unsupported);
        },
    };
    result.clearRetainingCapacity();
    for (found.mols) |*m| appendPackedMol(m) catch return oom();
    count.* = @intCast(found.mols.len);
    return emit(out);
}

/// The scaffold tree: the Murcko scaffold, then each parent down to one
/// ring.
export fn zpg_mol_scaffold_tree(ptr: [*]const u8, len: usize, count: *u32, out: *Bytes) c_int {
    const a = scratch();
    var mol = loadMol(a, ptr, len) catch |err| return loadFailure(err);
    const chain = zchem.scaffold_tree.tree(a, &mol) catch |err| {
        if (err == error.OutOfMemory) return oom();
        setError("no scaffold tree: {s}", .{@errorName(err)});
        return status(.unsupported);
    };
    result.clearRetainingCapacity();
    for (chain) |*s| appendPackedMol(&s.mol) catch return oom();
    count.* = @intCast(chain.len);
    return emit(out);
}
