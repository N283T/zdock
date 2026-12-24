//! InChI and InChIKey through the IUPAC InChI library.
//!
//! zchem does not implement InChI: it links the official C library (built
//! from its source with `zig build -Dinchi=PATH`, see `build.zig`) and
//! translates molecules to and from the library's structure API. Without
//! the build option every function returns `error.InchiNotAvailable` and
//! `available` is false, so callers can branch at compile time.
//!
//! `fromMol` follows RDKit's `MolToInchi` (`External/INCHI-API/inchi.cpp`):
//! a Kekule copy of the molecule, every atom with its charge, isotope and
//! hydrogen count, and stereo as 0D parities computed from the chirality
//! tags and the cis/trans marks (no coordinates, so the library never
//! perceives stereo from geometry). `toMol` follows `InchiToMol`: the
//! library's reconstructed structure, 0D parities turned back into
//! chirality tags and cis/trans marks, then the pipeline every reader ends
//! in (`builder.perceive`).
//!
//! Thread safety: the functions may be called from several threads at once
//! with the library this module is written and tested against (1.07.5; a
//! test runs four threads). The library is reentrant since 1.07.2 (upstream
//! issue #39 removed its global variables; RDKit and RInChI call it from
//! several threads). What file-scope state is left in 1.07.5 is written
//! with the same constant on every call (`rank_mark_bit` in `ichican2.c`)
//! or used only by Windows debug builds. Releases before 1.07.2 are not
//! reentrant; built against one of those, calls must be serialized by the
//! caller. `libraryVersion` says which one was compiled in.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const build_options = @import("zchem_options");
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const kekulize_mod = @import("kekulize.zig");
const builder = @import("builder.zig");
const sanitize_mod = @import("sanitize.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

/// Whether zchem was built with the InChI library.
pub const available = build_options.inchi;

/// What the library reported, from its return code.
pub const Status = enum {
    ok,
    /// An InChI was made, with warnings (`Result.warnings`).
    warning,
    /// No InChI: the structure or the options were not accepted.
    @"error",
    /// No InChI: the library failed (typically out of memory).
    fatal,
    unknown,
    /// No structure in the input.
    eof,

    fn fromCode(code: c_int) Status {
        return switch (code) {
            0 => .ok,
            1 => .warning,
            2 => .@"error",
            3 => .fatal,
            -1 => .eof,
            else => .unknown,
        };
    }
};

/// Details of a failure: the status and the library's message.
pub const Diagnostic = struct {
    status: Status = .ok,
    buffer: [256]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buffer[0..self.len];
    }

    fn set(self: *Diagnostic, status: Status, text: []const u8) void {
        self.status = status;
        self.len = @min(text.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], text[0..self.len]);
    }
};

pub const Error = error{
    /// zchem was built without `-Dinchi`.
    InchiNotAvailable,
    /// The library made no InChI (or no structure); see `Diagnostic`.
    InchiFailed,
    /// Aromatic bonds without a Kekule structure.
    CannotKekulize,
    /// More atoms than the library's atom numbers hold (32767).
    TooManyAtoms,
    /// An atom with more bonds than the library allows (20).
    TooManyBonds,
    EmptyMolecule,
    OutOfMemory,
};

pub const Options = struct {
    /// Library options as the `inchi-1` program takes them, separated by
    /// blanks: "-FixedH -RecMet -SNon". '/' is accepted in place of '-'.
    /// Empty for standard InChI; most options make it non-standard
    /// (`InChI=1/`).
    options: []const u8 = "",
    diagnostic: ?*Diagnostic = null,
};

pub const Result = struct {
    inchi: []u8,
    /// The AuxInfo string; null with `-AuxNone`.
    aux_info: ?[]u8,
    /// The library's warnings, empty when there are none.
    warnings: []u8,
    /// `.ok` or `.warning`.
    status: Status,

    pub fn deinit(self: *Result, allocator: Allocator) void {
        allocator.free(self.inchi);
        if (self.aux_info) |a| allocator.free(a);
        allocator.free(self.warnings);
    }
};

/// An InChIKey: 27 characters, `XXXXXXXXXXXXXX-YYYYYYYYFV-P`.
pub const Key = [27]u8;

/// The version of the InChI library zchem was built with ("1.07.5").
pub fn libraryVersion() Error![]const u8 {
    if (!available) return error.InchiNotAvailable;
    return std.mem.span(c.zchem_inchi_version());
}

// ---------------------------------------------------------------------------
// The library's structure API (`INCHI_BASE/src/inchi_api.h`). The sizes are
// checked against the C compiler's in a test.

const c = struct {
    const max_val = 20;
    const isotopic_shift_flag = 10000;
    const isotopic_shift_max = 100;
    const no_atom: i16 = -1;

    const bond_none = 0;
    const bond_single = 1;
    const bond_double = 2;
    const bond_triple = 3;
    const bond_altern = 4;

    const stereo_double_bond = 1;
    const stereo_tetrahedral = 2;

    const parity_none = 0;
    const parity_odd = 1;
    const parity_even = 2;

    const Atom = extern struct {
        x: f64 = 0,
        y: f64 = 0,
        z: f64 = 0,
        neighbor: [max_val]i16 = @splat(0),
        bond_type: [max_val]i8 = @splat(0),
        bond_stereo: [max_val]i8 = @splat(0),
        elname: [6]u8 = @splat(0),
        num_bonds: i16 = 0,
        num_iso_H: [4]i8 = @splat(0),
        isotopic_mass: i16 = 0,
        radical: i8 = 0,
        charge: i8 = 0,
    };

    const Stereo0D = extern struct {
        neighbor: [4]i16,
        central_atom: i16,
        type: i8,
        parity: i8,
    };

    const Input = extern struct {
        atom: ?[*]Atom,
        stereo0D: ?[*]Stereo0D,
        szOptions: ?[*:0]u8,
        num_atoms: i16,
        num_stereo0D: i16,
    };

    const Output = extern struct {
        szInChI: ?[*:0]u8 = null,
        szAuxInfo: ?[*:0]u8 = null,
        szMessage: ?[*:0]u8 = null,
        szLog: ?[*:0]u8 = null,
    };

    const InputINCHI = extern struct {
        szInChI: ?[*:0]u8,
        szOptions: ?[*:0]u8,
    };

    const OutputStruct = extern struct {
        atom: ?[*]Atom = null,
        stereo0D: ?[*]Stereo0D = null,
        num_atoms: i16 = 0,
        num_stereo0D: i16 = 0,
        szMessage: ?[*:0]u8 = null,
        szLog: ?[*:0]u8 = null,
        WarningFlags: [2][2]c_ulong = @splat(@splat(0)),
    };

    extern fn GetINCHI(inp: *Input, out: *Output) c_int;
    extern fn FreeINCHI(out: *Output) void;
    extern fn GetStructFromINCHI(inp: *InputINCHI, out: *OutputStruct) c_int;
    extern fn FreeStructFromINCHI(out: *OutputStruct) void;
    extern fn GetINCHIKeyFromINCHI(source: [*:0]const u8, xtra1: c_int, xtra2: c_int, key: [*]u8, x1: ?[*]u8, x2: ?[*]u8) c_int;
    extern fn zchem_inchi_version() [*:0]const u8;
    extern fn zchem_inchi_average_mass(elname: [*:0]const u8) c_int;
    extern fn zchem_inchi_sizeof(which: c_int) usize;
};

fn span(p: ?[*:0]u8) []const u8 {
    return if (p) |s| std.mem.span(s) else "";
}

/// The options string with the platform's option prefix, zero-terminated.
fn optionString(allocator: Allocator, text: []const u8) Allocator.Error![:0]u8 {
    const out = try allocator.allocSentinel(u8, text.len, 0);
    // The library reads '-' everywhere except on Windows, where it reads '/'
    // (RDKit's fixOptionSymbol).
    const from: u8, const to: u8 = if (builtin.os.tag == .windows) .{ '-', '/' } else .{ '/', '-' };
    for (text, 0..) |ch, i| {
        const at_start = i == 0 or text[i - 1] == ' ' or text[i - 1] == '\t';
        out[i] = if (at_start and ch == from) to else ch;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Molecule to InChI

/// RDKit's `rCleanUp`: perchlorate as RDKit's clean-up writes it
/// (`[O-][Cl+3]([O-])([O-])O`) goes back to `O=Cl(=O)(=O)O`, the form the
/// library expects.
fn reverseCleanUp(m: *Mol) void {
    for (m.atoms.items, 0..) |*cl, ci| {
        if (cl.atomic_num != 17 or cl.formal_charge != 3) continue;
        const bonds = m.bondsOf(@intCast(ci));
        if (bonds.len != 4) continue;
        var uncharged: usize = 0;
        var ok = true;
        for (bonds) |bi| {
            const b = m.bonds.items[bi];
            const o = m.atoms.items[b.other(@intCast(ci))];
            if (b.order != .single or o.atomic_num != 8) ok = false;
            if (o.formal_charge == 0) uncharged += 1 else if (o.formal_charge != -1) ok = false;
        }
        if (!ok or uncharged > 1) continue;
        for (bonds, 0..) |bi, k| {
            const b = &m.bonds.items[bi];
            const o = &m.atoms.items[b.other(@intCast(ci))];
            if (o.formal_charge == 0) continue;
            if (uncharged == 0 and k == 0) continue; // stays [O-]
            b.order = .double;
            o.formal_charge = 0;
        }
        cl.formal_charge = 0;
    }
}

/// InChI of `mol` (standard InChI unless `options.options` says otherwise),
/// owned by `allocator`. `mol` is not changed.
pub fn fromMol(allocator: Allocator, mol: *const Mol, options: Options) Error!Result {
    if (!available) return error.InchiNotAvailable;
    const n = mol.numAtoms();
    if (n == 0) return error.EmptyMolecule;
    if (n > std.math.maxInt(i16)) return error.TooManyAtoms;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Kekule copy with up-to-date valences.
    var k = try mol.clone(arena);
    valence.update(&k, false, null) catch {};
    var has_aromatic = false;
    for (k.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        const info = try k.ringInfo();
        kekulize_mod.kekulize(arena, &k, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CannotKekulize,
        };
        valence.update(&k, false, null) catch {};
    }
    reverseCleanUp(&k);

    const atoms = try arena.alloc(c.Atom, n);
    var stereo: std.ArrayList(c.Stereo0D) = .empty;
    for (k.atoms.items, atoms, 0..) |a, *ia, i| {
        ia.* = .{};
        const sym = element.symbol(a.atomic_num);
        @memcpy(ia.elname[0..sym.len], sym);
        // An absolute mass number; the library takes it as well as a shift.
        if (a.isotope != 0) ia.isotopic_mass = std.math.cast(i16, a.isotope) orelse 0;
        ia.charge = a.formal_charge;
        // RDKit leaves the hydrogens of C, N, O and the halogens to the
        // library (-1) and gives the count for other elements and radicals;
        // zchem gives its own count throughout, which is what the molecule
        // says (the comparison against RDKit shows no difference on organic
        // molecules).
        ia.num_iso_H[0] = std.math.cast(i8, a.totalHs()) orelse 127;

        if (a.chiral_tag == .none) continue;
        const idx: AtomIdx = @intCast(i);
        const deg = k.degree(idx);
        const total = deg + a.totalHs();
        if (total < 3 or total > 4 or deg < 3) continue;
        var entry: c.Stereo0D = .{ .neighbor = undefined, .central_atom = @intCast(i), .type = c.stereo_tetrahedral, .parity = undefined };
        const bonds = k.bondsOf(idx);
        if (deg == 4) {
            for (bonds, 0..) |bi, j| entry.neighbor[j] = @intCast(k.neighbor(idx, bi));
            entry.parity = if (a.chiral_tag == .cw) c.parity_even else c.parity_odd;
        } else {
            // The atom itself stands for the implicit hydrogen or lone
            // pair, first in the library's list and last in zchem's (an odd
            // permutation of four).
            entry.neighbor[0] = @intCast(i);
            for (bonds, 0..) |bi, j| entry.neighbor[j + 1] = @intCast(k.neighbor(idx, bi));
            entry.parity = if (a.chiral_tag == .ccw) c.parity_even else c.parity_odd;
        }
        try stereo.append(arena, entry);
    }

    for (k.bonds.items) |b| {
        var lo = b.begin;
        var hi = b.end;
        if (lo > hi) std.mem.swap(AtomIdx, &lo, &hi);
        // Each bond is listed once, with the lower-numbered atom as RDKit
        // does, or with the other when that atom's list is full.
        var owner = &atoms[lo];
        var other = hi;
        if (owner.num_bonds >= c.max_val) {
            owner = &atoms[hi];
            other = lo;
            if (owner.num_bonds >= c.max_val) return error.TooManyBonds;
        }
        const j: usize = @intCast(owner.num_bonds);
        owner.neighbor[j] = @intCast(other);
        owner.bond_type[j] = switch (b.order) {
            .single => c.bond_single,
            .double => c.bond_double,
            .triple => c.bond_triple,
            // Bonds beyond triple, dative and zero-order bonds: RDKit passes
            // them as unspecified.
            else => c.bond_none,
        };
        owner.num_bonds += 1;

        if (b.stereo == .none) continue;
        // stereo_atoms[0] is a neighbour of `begin`, [1] of `end`.
        const ref_lo = if (b.begin == lo) b.stereo_atoms[0] else b.stereo_atoms[1];
        const ref_hi = if (b.begin == lo) b.stereo_atoms[1] else b.stereo_atoms[0];
        try stereo.append(arena, .{
            .neighbor = .{ @intCast(ref_lo), @intCast(lo), @intCast(hi), @intCast(ref_hi) },
            .central_atom = c.no_atom,
            .type = c.stereo_double_bond,
            .parity = if (b.stereo == .cis) c.parity_odd else c.parity_even,
        });
    }

    const option_text = try optionString(arena, options.options);
    var input: c.Input = .{
        .atom = atoms.ptr,
        .stereo0D = if (stereo.items.len > 0) stereo.items.ptr else null,
        .szOptions = option_text.ptr,
        .num_atoms = @intCast(n),
        .num_stereo0D = std.math.cast(i16, stereo.items.len) orelse return error.TooManyAtoms,
    };
    var output: c.Output = .{};
    const code = c.GetINCHI(&input, &output);
    defer c.FreeINCHI(&output);
    const status = Status.fromCode(code);
    const text = span(output.szInChI);
    if ((status != .ok and status != .warning) or text.len == 0) {
        if (options.diagnostic) |d| d.set(status, span(output.szMessage));
        return error.InchiFailed;
    }
    const inchi_text = try allocator.dupe(u8, text);
    errdefer allocator.free(inchi_text);
    const aux = span(output.szAuxInfo);
    const aux_info: ?[]u8 = if (aux.len > 0) try allocator.dupe(u8, aux) else null;
    errdefer if (aux_info) |a| allocator.free(a);
    return .{
        .inchi = inchi_text,
        .aux_info = aux_info,
        .warnings = try allocator.dupe(u8, span(output.szMessage)),
        .status = status,
    };
}

/// InChIKey of an InChI string (standard or not).
pub fn keyFromInchi(allocator: Allocator, inchi_text: []const u8) Error!Key {
    if (!available) return error.InchiNotAvailable;
    const z = try allocator.dupeSentinel(u8, inchi_text, 0);
    defer allocator.free(z);
    var buf: [32]u8 = @splat(0);
    if (c.GetINCHIKeyFromINCHI(z.ptr, 0, 0, &buf, null, null) != 0) return error.InchiFailed;
    return buf[0..27].*;
}

/// InChI and InChIKey of a molecule in one call.
pub fn keyFromMol(allocator: Allocator, mol: *const Mol, options: Options) Error!Key {
    var result = try fromMol(allocator, mol, options);
    defer result.deinit(allocator);
    return keyFromInchi(allocator, result.inchi);
}

// ---------------------------------------------------------------------------
// InChI to molecule

pub const ToMolOptions = struct {
    /// Fold ordinary hydrogen atoms into hydrogen counts.
    remove_hs: bool = true,
    diagnostic: ?*Diagnostic = null,
};

pub const ToMolError = Error || sanitize_mod.SanitizeError;

/// Whether the permutation that takes `a` to `b` (the same elements) is odd.
fn oddPermutation(a: []const AtomIdx, b: []const AtomIdx) bool {
    var pos: [4]usize = undefined;
    for (a, 0..) |x, i| pos[i] = std.mem.indexOfScalar(AtomIdx, b, x).?;
    var odd = false;
    for (0..a.len) |i| {
        while (pos[i] != i) {
            std.mem.swap(usize, &pos[i], &pos[pos[i]]);
            odd = !odd;
        }
    }
    return odd;
}

/// Chirality tag of `center` from a tetrahedral 0D parity, or null when the
/// entry does not fit the molecule.
fn tagFromParity(m: *const Mol, center: AtomIdx, nbrs: [4]AtomIdx, parity: i8) ?mol_mod.ChiralTag {
    const bonds = m.bondsOf(center);
    if (bonds.len < 3 or bonds.len > 4) return null;
    // `center` in the library's list stands for the implicit hydrogen or
    // lone pair: zchem's last position.
    const placeholder = mol_mod.removed_atom;
    var listed: [4]AtomIdx = undefined;
    var has_placeholder = false;
    for (nbrs, 0..) |x, i| {
        if (x == center) {
            listed[i] = placeholder;
            has_placeholder = true;
        } else {
            if (m.bondBetween(center, x) == null) return null;
            listed[i] = x;
        }
    }
    var order: [4]AtomIdx = undefined;
    for (bonds, 0..) |bi, i| order[i] = m.neighbor(center, bi);
    if (bonds.len == 3) {
        if (!has_placeholder) return null;
        order[3] = placeholder;
    } else if (has_placeholder) {
        // A hydrogen that became an atom (an isotopic one): the neighbour the
        // library did not list.
        for (&listed) |*x| {
            if (x.* != placeholder) continue;
            for (order) |o| {
                if (std.mem.indexOfScalar(AtomIdx, &nbrs, o) == null) x.* = o;
            }
        }
        if (std.mem.indexOfScalar(AtomIdx, &listed, placeholder) != null) return null;
    }
    for (order) |o| {
        if (std.mem.indexOfScalar(AtomIdx, &listed, o) == null) return null;
    }
    // 'e': seen from the first, the other three run clockwise.
    var tag: mol_mod.ChiralTag = if (parity == c.parity_even) .cw else .ccw;
    if (oddPermutation(&listed, &order)) tag = tag.flipped();
    return tag;
}

/// Molecule of an InChI string (as RDKit's `InchiToMol`), owned by
/// `allocator` and perceived like the output of any reader.
pub fn toMol(allocator: Allocator, inchi_text: []const u8, options: ToMolOptions) ToMolError!Mol {
    if (!available) return error.InchiNotAvailable;
    const z = try allocator.dupeSentinel(u8, inchi_text, 0);
    defer allocator.free(z);
    var no_options = [_:0]u8{};
    var input: c.InputINCHI = .{ .szInChI = z.ptr, .szOptions = &no_options };
    var output: c.OutputStruct = .{};
    const code = c.GetStructFromINCHI(&input, &output);
    defer c.FreeStructFromINCHI(&output);
    const status = Status.fromCode(code);
    if (status != .ok and status != .warning) {
        if (options.diagnostic) |d| d.set(status, span(output.szMessage));
        return error.InchiFailed;
    }
    const n: usize = @intCast(@max(output.num_atoms, 0));
    if (n == 0) return error.EmptyMolecule;
    const atoms = output.atom.?[0..n];

    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (atoms) |ia| {
        const name = std.mem.sliceTo(&ia.elname, 0);
        const atomic_num = element.fromSymbol(name) orelse {
            if (options.diagnostic) |d| d.set(.@"error", "unknown element in the reconstructed structure");
            return error.InchiFailed;
        };
        var isotope: u16 = 0;
        if (ia.isotopic_mass != 0) {
            const shift = @as(i32, ia.isotopic_mass) - c.isotopic_shift_flag;
            const mass = if (@abs(shift) <= c.isotopic_shift_max)
                c.zchem_inchi_average_mass(@ptrCast(&ia.elname)) + shift
            else
                ia.isotopic_mass;
            isotope = std.math.cast(u16, mass) orelse 0;
        }
        _ = try m.addAtom(.{
            .atomic_num = atomic_num,
            .formal_charge = ia.charge,
            .isotope = isotope,
            .explicit_hs = @intCast(@max(ia.num_iso_H[0], 0)),
            .no_implicit = true,
            .radical_electrons = switch (ia.radical) {
                2 => 1,
                3 => 2,
                else => 0,
            },
        });
    }
    for (atoms, 0..) |ia, i| {
        for (0..@intCast(@max(ia.num_bonds, 0))) |j| {
            const nbr: AtomIdx = std.math.cast(AtomIdx, ia.neighbor[j]) orelse continue;
            if (nbr >= n or nbr == i or m.bondBetween(@intCast(i), nbr) != null) continue;
            const order: mol_mod.BondOrder = switch (ia.bond_type[j]) {
                c.bond_single => .single,
                c.bond_double => .double,
                c.bond_triple => .triple,
                c.bond_altern => .aromatic,
                else => .zero,
            };
            const bi = try m.addBond(@intCast(i), nbr, order);
            if (order == .aromatic) {
                m.bonds.items[bi].is_aromatic = true;
                m.atoms.items[i].is_aromatic = true;
                m.atoms.items[nbr].is_aromatic = true;
            }
        }
    }
    // Isotopic hydrogens are atoms of their own.
    for (atoms, 0..) |ia, i| {
        for (1..4) |iso| {
            for (0..@intCast(@max(ia.num_iso_H[iso], 0))) |_| {
                const h = try m.addAtom(.{ .atomic_num = 1, .isotope = @intCast(iso), .no_implicit = true });
                _ = try m.addBond(@intCast(i), h, .single);
            }
        }
    }

    const n_stereo: usize = @intCast(@max(output.num_stereo0D, 0));
    if (n_stereo > 0) {
        for (output.stereo0D.?[0..n_stereo]) |s| {
            // Only the parity of the structure as connected.
            const parity: i8 = s.parity & 7;
            if (parity != c.parity_odd and parity != c.parity_even) continue;
            var nbrs: [4]AtomIdx = undefined;
            var valid = true;
            for (s.neighbor, 0..) |x, i| {
                if (x < 0 or x >= n) valid = false else nbrs[i] = @intCast(x);
            }
            if (!valid) continue;
            switch (s.type) {
                c.stereo_tetrahedral => {
                    if (s.central_atom < 0 or s.central_atom >= n) continue;
                    const center: AtomIdx = @intCast(s.central_atom);
                    if (tagFromParity(&m, center, nbrs, parity)) |tag| m.atoms.items[center].chiral_tag = tag;
                },
                c.stereo_double_bond => {
                    // Cumulenes (no bond between the two ends) are not
                    // represented in zchem, as in RDKit.
                    const bi = m.bondBetween(nbrs[1], nbrs[2]) orelse continue;
                    if (m.bondBetween(nbrs[0], nbrs[1]) == null or m.bondBetween(nbrs[2], nbrs[3]) == null) continue;
                    const b = &m.bonds.items[bi];
                    b.stereo_atoms = if (b.begin == nbrs[1]) .{ nbrs[0], nbrs[3] } else .{ nbrs[3], nbrs[0] };
                    b.stereo = if (parity == c.parity_odd) .cis else .trans;
                },
                // Allenes: zchem has no axial stereo.
                else => {},
            }
        }
    }

    try @import("inchi_cleanup.zig").cleanUp(allocator, &m);

    var message: []const u8 = "";
    builder.perceive(allocator, &m, .{ .remove_hs = options.remove_hs, .message = &message }) catch |err| {
        if (options.diagnostic) |d| d.set(.@"error", message);
        return err;
    };
    return m;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");

fn parse(text: []const u8) !Mol {
    return @import("root.zig").parseSmiles(testing.allocator, text, .{});
}

fn expectInchi(expected: []const u8, smiles: []const u8) !void {
    var m = try parse(smiles);
    defer m.deinit();
    var r = try fromMol(testing.allocator, &m, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqualStrings(expected, r.inchi);
}

test "without the library" {
    if (available) return error.SkipZigTest;
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    try testing.expectError(error.InchiNotAvailable, fromMol(testing.allocator, &m, .{}));
    try testing.expectError(error.InchiNotAvailable, keyFromInchi(testing.allocator, "InChI=1S/CH4/h1H4"));
    try testing.expectError(error.InchiNotAvailable, toMol(testing.allocator, "InChI=1S/CH4/h1H4", .{}));
}

test "structure sizes agree with the C compiler" {
    if (!available) return error.SkipZigTest;
    const sizes = [_]usize{ @sizeOf(c.Atom), @sizeOf(c.Stereo0D), @sizeOf(c.Input), @sizeOf(c.Output), @sizeOf(c.InputINCHI), @sizeOf(c.OutputStruct) };
    for (sizes, 0..) |size, i| try testing.expectEqual(c.zchem_inchi_sizeof(@intCast(i)), size);
    try testing.expect(std.mem.startsWith(u8, try libraryVersion(), "1.07."));
}

test "standard InChI and InChIKey" {
    if (!available) return error.SkipZigTest;
    try expectInchi("InChI=1S/CH4/h1H4", "C");
    try expectInchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "CCO");
    try expectInchi("InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H", "c1ccccc1");
    // Charges and isotopes.
    try expectInchi("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/p-1", "CC(=O)[O-]");
    try expectInchi("InChI=1S/CH4/h1H4/i1+1", "[13CH4]");
    try expectInchi("InChI=1S/CH4/h1H4/i1D", "[2H]C");

    var m = try parse("CCO");
    defer m.deinit();
    const key = try keyFromMol(testing.allocator, &m, .{});
    try testing.expectEqualStrings("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", &key);
}

test "tetrahedral stereo from chirality tags" {
    if (!available) return error.SkipZigTest;
    // L-alanine, written with the hydrogen in different places and with
    // the centre's neighbours in different orders.
    const l_ala = "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1";
    try expectInchi(l_ala, "C[C@H](N)C(=O)O");
    try expectInchi(l_ala, "N[C@@H](C)C(=O)O");
    try expectInchi(l_ala, "OC(=O)[C@@H](N)C");
    try expectInchi(l_ala, "[H][C@@](C)(N)C(=O)O");
    try expectInchi("InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m1/s1", "C[C@@H](N)C(=O)O");
    // A sulfoxide: the lone pair takes the implicit position.
    var r = try parse("C[S@](=O)CC");
    defer r.deinit();
    var s = try parse("C[S@@](=O)CC");
    defer s.deinit();
    var ri = try fromMol(testing.allocator, &r, .{});
    defer ri.deinit(testing.allocator);
    var si = try fromMol(testing.allocator, &s, .{});
    defer si.deinit(testing.allocator);
    try testing.expect(std.mem.indexOf(u8, ri.inchi, "/t") != null);
    try testing.expect(!std.mem.eql(u8, ri.inchi, si.inchi));
}

test "double-bond stereo from cis/trans marks" {
    if (!available) return error.SkipZigTest;
    try expectInchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3+", "C/C=C/C");
    try expectInchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3-", "C/C=C\\C");
    try expectInchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3+", "C\\C=C\\C");
    try expectInchi("InChI=1S/C2H2Cl2/c3-1-2-4/h1-2H/b2-1-", "Cl/C=C\\Cl");
}

test "options pass through" {
    if (!available) return error.SkipZigTest;
    var m = try parse("CC(=O)O");
    defer m.deinit();
    var r = try fromMol(testing.allocator, &m, .{ .options = "-FixedH" });
    defer r.deinit(testing.allocator);
    try testing.expect(std.mem.startsWith(u8, r.inchi, "InChI=1/"));
    try testing.expect(std.mem.indexOf(u8, r.inchi, "/f") != null);
    try testing.expect(r.aux_info != null);
}

test "invalid input" {
    if (!available) return error.SkipZigTest;
    var diag: Diagnostic = .{};
    try testing.expectError(error.InchiFailed, toMol(testing.allocator, "InChI=1S/garbage", .{ .diagnostic = &diag }));
    try testing.expectError(error.InchiFailed, keyFromInchi(testing.allocator, "not an InChI"));
    var empty = Mol.init(testing.allocator);
    defer empty.deinit();
    try testing.expectError(error.EmptyMolecule, fromMol(testing.allocator, &empty, .{}));
}

fn expectRoundTrip(smiles: []const u8) !void {
    var m = try parse(smiles);
    defer m.deinit();
    var first = try fromMol(testing.allocator, &m, .{});
    defer first.deinit(testing.allocator);
    var back = try toMol(testing.allocator, first.inchi, .{});
    defer back.deinit();
    var second = try fromMol(testing.allocator, &back, .{});
    defer second.deinit(testing.allocator);
    try testing.expectEqualStrings(first.inchi, second.inchi);
}

test "InChI to molecule and back" {
    if (!available) return error.SkipZigTest;
    try expectRoundTrip("C[C@H](N)C(=O)O");
    try expectRoundTrip("C/C=C\\C(=O)[O-]");
    try expectRoundTrip("c1ccc2ccccc2c1O");
    try expectRoundTrip("[2H]C([2H])C[C@@H](O)Cl");
    try expectRoundTrip("C[S@@](=O)c1ccccc1");
    try expectRoundTrip("O=[N+]([O-])c1ccccc1");
    try expectRoundTrip("[13CH3]C(=O)O");
    try expectRoundTrip("C[N+](C)(C)CC([O-])=O");

    var m = try toMol(testing.allocator, "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1", .{});
    defer m.deinit();
    const smiles = try smiles_writer.write(testing.allocator, &m, .{});
    defer testing.allocator.free(smiles);
    try testing.expectEqualStrings("C[C@H](N)C(=O)O", smiles);
}

test "a zwitterion the library writes hypervalent comes back" {
    if (!available) return error.SkipZigTest;
    // The InChI library reconstructs the sulfonate as [S-](=O)(=O)=O;
    // `inchi_cleanup` turns it back.
    try expectRoundTrip("C[N+](C)(C)CCCS(=O)(=O)[O-]");
}

const ThreadCheck = struct {
    const inputs = [_][]const u8{ "C[C@H](N)C(=O)O", "C/C=C\\C(=O)[O-]", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O", "c1ccc2[nH]ccc2c1" };

    fn run(expected: *const [inputs.len][]const u8, failures: *std.atomic.Value(u32)) void {
        const allocator = std.heap.smp_allocator;
        for (0..25) |_| {
            for (inputs, expected) |smiles, want| {
                var m = @import("root.zig").parseSmiles(allocator, smiles, .{}) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    continue;
                };
                defer m.deinit();
                var r = fromMol(allocator, &m, .{}) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    continue;
                };
                defer r.deinit(allocator);
                if (!std.mem.eql(u8, r.inchi, want)) _ = failures.fetchAdd(1, .monotonic);
            }
        }
    }
};

test "concurrent calls" {
    if (!available or builtin.single_threaded) return error.SkipZigTest;
    var expected: [ThreadCheck.inputs.len][]const u8 = undefined;
    var results: [ThreadCheck.inputs.len]Result = undefined;
    for (ThreadCheck.inputs, 0..) |smiles, i| {
        var m = try parse(smiles);
        defer m.deinit();
        results[i] = try fromMol(testing.allocator, &m, .{});
        expected[i] = results[i].inchi;
    }
    defer for (&results) |*r| r.deinit(testing.allocator);
    var failures: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, ThreadCheck.run, .{ &expected, &failures });
    for (threads) |t| t.join();
    try testing.expectEqual(@as(u32, 0), failures.load(.monotonic));
}

test {
    _ = @import("inchi_cleanup.zig");
}
