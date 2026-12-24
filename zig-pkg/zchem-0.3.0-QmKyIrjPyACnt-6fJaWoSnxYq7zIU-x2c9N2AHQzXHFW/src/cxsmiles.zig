//! CXSMILES: ChemAxon's extensions to SMILES, a block `|...|` after the
//! SMILES and a space.
//!
//! Reading applies the block to the graph `smiles_parser.parseRaw` built,
//! before any perception, because atoms and bonds are numbered as written:
//! atom n is the n-th atom of the SMILES, bond n the n-th bond to be
//! completed (a ring bond at its closing digit), which is the order the
//! parser adds them in.
//!
//! What is read:
//!
//! - `(x,y,z;...)` coordinates, one entry per atom. The set is 3D when a z
//!   value is given and not every z is zero, as in RDKit. Only the first
//!   set is kept: a molecule holds one.
//! - `a:`, `oN:`, `&N:` enhanced stereo groups. Entries with the same kind
//!   and number form one group.
//! - `^n:` radicals (`^1` one unpaired electron, `^2` to `^4` two, `^5` to
//!   `^7` three).
//! - `C:a.b` coordinate bonds (bond b becomes dative, donated by atom a) and
//!   `Z:` zero-order bonds.
//! - `wU:`, `wD:`, `w:` wedge, hash and wavy bonds `atom.bond`. With 2D
//!   coordinates the wedges set the chirality of their atoms, as in a
//!   Molfile; with 3D coordinates the geometry does. A wavy bond leaves its
//!   atom and the double bonds next to it unspecified, with or without
//!   coordinates. Wedges without coordinates say nothing and are ignored.
//! - `$...$` atom labels (`Mol.atom_labels`), kept as written.
//!
//! What is skipped: atom values `$_AV:...$`, atom properties `atomProp:`,
//! and the ring
//! double-bond marks `c:`, `t:`, `ctu:`, for which the `/` and `\` of the
//! SMILES decide (RDKit's reader does not apply them either).
//!
//! What is refused in strict mode: query features (`rb:`, `u:`, `s:`,
//! `LN:`, `m:`), S-groups (`Sg:`, `SgD:`, `SgH:`), hydrogen bonds (`H:`),
//! and anything unknown. In lenient mode `LN:`, `m:` and S-groups are
//! skipped and the others end reading of the block, keeping the fields
//! before it. `LN:`, `m:` and `Sg:n` describe several molecules at once;
//! `mol_enumerator.rawFromCxsmiles` reads them for enumeration and
//! `mol_enumerator.parseSmilesWithFeatures` for writing them again.
//! Malformed fields, atom or bond numbers out of range, an atom in two
//! stereo groups and a coordinate count that differs from the atom count
//! are errors in strict mode; in lenient mode a malformed block is ignored
//! as a whole and a number out of range is skipped, as RDKit's non-strict
//! reader does.
//!
//! Writing (`appendBlock`) produces coordinates, radicals, stereo groups
//! and, given `WriteFields.features`, link nodes (`LN:`), position
//! variation (`m:`) and repeat units (`Sg:n`), for atoms numbered in
//! output order. Group numbers are assigned afresh, per kind in the order
//! of each group's first atom. The crossing bonds of `Sg:n` are numbered as
//! RDKit numbers the bonds of a molecule read from SMILES: ring closures
//! last.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smiles_parser = @import("smiles_parser.zig");
const coord_stereo = @import("coord_stereo.zig");
const atrop = @import("atrop.zig");
const molfile = @import("molfile.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
const StereoGroupKind = mol_mod.StereoGroupKind;
const Wedge = coord_stereo.Wedge;

pub const ParseError = smiles_parser.ParseError;
pub const Diagnostic = smiles_parser.Diagnostic;

/// A line of SMILES text taken apart the way RDKit does: the SMILES runs to
/// the first space or tab; what follows, trimmed, is the extension block if
/// it starts with `|`, and anything after the block is the rest (a name).
pub const Split = struct {
    smiles: []const u8,
    /// The block including both bars, or null. Unterminated blocks are
    /// returned as they are, for `apply` to reject.
    block: ?[]const u8 = null,
    /// Offset of the block in the input.
    block_pos: usize = 0,
    rest: []const u8 = "",
};

const blanks = " \t\r\n";

pub fn split(text: []const u8) Split {
    const sep = std.mem.indexOfAny(u8, text, " \t") orelse return .{ .smiles = text };
    if (sep == 0) return .{ .smiles = text };
    var tail_start = sep;
    while (tail_start < text.len and std.mem.indexOfScalar(u8, blanks, text[tail_start]) != null) tail_start += 1;
    const tail = std.mem.trimEnd(u8, text[tail_start..], blanks);
    var out: Split = .{ .smiles = text[0..sep] };
    if (tail.len == 0 or tail[0] != '|') {
        out.rest = tail;
        return out;
    }
    out.block_pos = tail_start;
    const close = std.mem.indexOfScalarPos(u8, tail, 1, '|') orelse {
        out.block = tail;
        return out;
    };
    out.block = tail[0 .. close + 1];
    out.rest = std.mem.trim(u8, tail[close + 1 ..], blanks);
    return out;
}

pub const Options = struct {
    /// Refuse what cannot be read faithfully, like RDKit's
    /// `strictCXSMILES` (on by default there too).
    strict: bool = true,
    diagnostic: ?*Diagnostic = null,
    /// Offset of the block in the text, for diagnostics.
    base: usize = 0,
};

/// What `apply` leaves for perception.
pub const Applied = struct {
    /// One mark per bond when the block had any wedge, hash or wavy bond;
    /// owned by the molecule's allocator.
    wedges: ?[]Wedge = null,
    /// Whether the block gave coordinates.
    coords: bool = false,
    /// Wedges and hashes of a block without coordinates, as written (the
    /// narrow end at `atom`), for `applyAtropWedgesNoCoords`; null when
    /// there are none. Owned by the molecule's allocator.
    plain_wedges: ?[]PlainWedge = null,

    pub fn deinit(self: *Applied, allocator: Allocator) void {
        if (self.wedges) |w| allocator.free(w);
        if (self.plain_wedges) |w| allocator.free(w);
        self.* = undefined;
    }
};

pub const PlainWedge = struct { atom: AtomIdx, bond: BondIdx, wedge: Wedge };

const GroupSpec = struct { kind: StereoGroupKind, id: u32, atoms: std.ArrayList(AtomIdx) = .empty };

/// Fields read from a block, applied to the molecule only once all of it
/// has been read.
const Fields = struct {
    coords: ?[]Coord = null,
    coords_3d: bool = false,
    groups: std.ArrayList(GroupSpec) = .empty,
    radicals: std.ArrayList(struct { atom: AtomIdx, count: u8 }) = .empty,
    dative: std.ArrayList(struct { atom: AtomIdx, bond: BondIdx }) = .empty,
    zero: std.ArrayList(BondIdx) = .empty,
    wedges: std.ArrayList(struct { atom: AtomIdx, bond: BondIdx, wedge: Wedge }) = .empty,
    /// Atom labels, the text pointing into the block.
    labels: std.ArrayList(struct { atom: AtomIdx, text: []const u8 }) = .empty,

    fn deinit(self: *Fields, allocator: Allocator) void {
        self.labels.deinit(allocator);
        if (self.coords) |c| allocator.free(c);
        for (self.groups.items) |*g| g.atoms.deinit(allocator);
        self.groups.deinit(allocator);
        self.radicals.deinit(allocator);
        self.dative.deinit(allocator);
        self.zero.deinit(allocator);
        self.wedges.deinit(allocator);
    }
};

/// Raised inside the reader; turned into the public errors (or ignored, in
/// lenient mode) by `apply`.
const Stop = error{ Malformed, Unsupported, OutOfMemory };

const Reader = struct {
    allocator: Allocator,
    text: []const u8,
    pos: usize = 0,
    mol: *const Mol,
    strict: bool,
    fields: Fields = .{},
    /// Where and why reading stopped.
    err_pos: usize = 0,
    err_msg: []const u8 = "",

    fn malformed(self: *Reader, pos: usize, msg: []const u8) Stop {
        self.err_pos = pos;
        self.err_msg = msg;
        return error.Malformed;
    }

    fn unsupported(self: *Reader, pos: usize, msg: []const u8) Stop {
        self.err_pos = pos;
        self.err_msg = msg;
        return error.Unsupported;
    }

    fn peek(self: *const Reader) u8 {
        return if (self.pos < self.text.len) self.text[self.pos] else 0;
    }

    fn startsWith(self: *const Reader, prefix: []const u8) bool {
        return std.mem.startsWith(u8, self.text[self.pos..], prefix);
    }

    fn expect(self: *Reader, c: u8) Stop!void {
        if (self.peek() != c) return self.malformed(self.pos, switch (c) {
            ':' => "expected ':'",
            '.' => "expected '.'",
            else => "unexpected character",
        });
        self.pos += 1;
    }

    fn int(self: *Reader) Stop!u32 {
        const start = self.pos;
        var value: u64 = 0;
        while (std.ascii.isDigit(self.peek())) : (self.pos += 1) {
            value = value * 10 + (self.peek() - '0');
            if (value > std.math.maxInt(u32)) return self.malformed(start, "number too large");
        }
        if (self.pos == start) return self.malformed(start, "expected a number");
        return @intCast(value);
    }

    /// An atom number; null for one out of range in lenient mode.
    fn atom(self: *Reader) Stop!?AtomIdx {
        const start = self.pos;
        const n = try self.int();
        if (n < self.mol.numAtoms()) return n;
        if (self.strict) return self.malformed(start, "atom number out of range");
        return null;
    }

    fn bond(self: *Reader) Stop!?BondIdx {
        const start = self.pos;
        const n = try self.int();
        if (n < self.mol.numBonds()) return n;
        if (self.strict) return self.malformed(start, "bond number out of range");
        return null;
    }

    /// Whether another list item follows: a ',' and then a digit. A ','
    /// followed by anything else separates fields and is left alone.
    fn moreItems(self: *Reader) bool {
        if (self.peek() != ',' or self.pos + 1 >= self.text.len) return false;
        if (!std.ascii.isDigit(self.text[self.pos + 1])) return false;
        self.pos += 1;
        return true;
    }

    fn run(self: *Reader) Stop!void {
        if (self.peek() != '|') return self.malformed(self.pos, "extension block must start with '|'");
        self.pos += 1;
        if (self.text.len < 2 or self.text[self.text.len - 1] != '|') {
            return self.malformed(self.text.len, "unterminated extension block");
        }
        const end = self.text.len - 1;
        var n_coord_sets: usize = 0;
        while (self.pos < end) {
            const start = self.pos;
            const c = self.peek();
            if (c == '(') {
                try self.coordinates(n_coord_sets == 0);
                n_coord_sets += 1;
            } else if (self.startsWith("$_AV:")) {
                try self.skipTo('$', 5);
            } else if (c == '$') {
                try self.atomLabels();
            } else if (self.startsWith("atomProp:")) {
                // Values end at the next field: a ',' or the closing bar.
                self.pos += "atomProp:".len;
                while (self.pos < end and self.peek() != ',') self.pos += 1;
            } else if (self.startsWith("C:")) {
                try self.coordinateBonds();
            } else if (self.startsWith("Z:")) {
                try self.zeroBonds();
            } else if (c == '^') {
                try self.radicals();
            } else if (c == 'a' or c == 'o' or (c == '&' and !self.startsWith("&#"))) {
                try self.stereoGroup();
            } else if (c == 'w') {
                try self.wedgeBonds();
            } else if (self.startsWith("ctu:") or self.startsWith("c:") or self.startsWith("t:")) {
                self.pos = std.mem.indexOfScalarPos(u8, self.text, self.pos, ':').? + 1;
                if (std.ascii.isDigit(self.peek())) {
                    while (true) {
                        _ = try self.int();
                        if (!self.moreItems()) break;
                    }
                }
            } else if (self.startsWith("H:")) {
                return self.unsupported(start, "hydrogen bonds are not supported");
            } else if (!self.strict and (self.startsWith("Sg") or self.startsWith("LN:") or self.startsWith("m:"))) {
                self.skipFeatureField(end);
            } else if (self.startsWith("Sg") or self.startsWith("LN:") or self.startsWith("rb:") or
                self.startsWith("u:") or self.startsWith("s:") or self.startsWith("m:"))
            {
                return self.unsupported(start, "query features, link nodes and S-groups are not supported");
            } else {
                return self.unsupported(start, "unknown extension field");
            }
            if (self.pos == end) break;
            if (self.peek() != ',') return self.malformed(self.pos, "expected ',' or '|'");
            self.pos += 1;
            if (self.pos == end) return self.malformed(self.pos, "empty field");
        }
    }

    /// Skips an `LN:`, `m:` or S-group field: up to the comma that starts
    /// the next field (one not followed by a digit, ':' or ','), or the
    /// end of the block. The lists of these fields may end in a comma.
    fn skipFeatureField(self: *Reader, end: usize) void {
        while (self.pos < end) : (self.pos += 1) {
            if (self.text[self.pos] != ',') continue;
            if (self.pos + 1 == end) {
                self.pos = end;
                return;
            }
            const next = self.text[self.pos + 1];
            if (!std.ascii.isDigit(next) and next != ':' and next != ',') return;
        }
    }

    /// Skips text up to and including `close`, starting `skip` bytes in.
    /// `$l0;l1;...$`: one label per atom in written order, empty for none.
    fn atomLabels(self: *Reader) Stop!void {
        const start = self.pos + 1;
        try self.skipTo('$', 1);
        const body = self.text[start .. self.pos - 1];
        var entries = std.mem.splitScalar(u8, body, ';');
        var k: u32 = 0;
        while (entries.next()) |entry| : (k += 1) {
            if (entry.len == 0) continue;
            if (k >= self.mol.numAtoms()) {
                if (self.strict) return self.malformed(start, "more labels than atoms");
                break;
            }
            try self.fields.labels.append(self.allocator, .{ .atom = k, .text = entry });
        }
    }

    fn skipTo(self: *Reader, close: u8, skip: usize) Stop!void {
        const from = self.pos + skip;
        const at = std.mem.indexOfScalarPos(u8, self.text[0 .. self.text.len - 1], from, close) orelse
            return self.malformed(self.pos, "unterminated field");
        self.pos = at + 1;
    }

    fn coordinates(self: *Reader, keep: bool) Stop!void {
        const start = self.pos;
        self.pos += 1;
        const close = std.mem.indexOfScalarPos(u8, self.text, self.pos, ')') orelse
            return self.malformed(start, "unterminated coordinates");
        const body = self.text[self.pos..close];
        const n = self.mol.numAtoms();
        var count: usize = 0;
        var it = std.mem.splitScalar(u8, body, ';');
        while (it.next()) |_| count += 1;
        if (body.len == 0 and n == 0) count = 0;
        if (count != n) {
            if (self.strict) return self.malformed(start, "number of coordinates differs from number of atoms");
            self.pos = close + 1;
            return;
        }
        const coords = try self.allocator.alloc(Coord, n);
        var owned = true;
        defer if (owned) self.allocator.free(coords);
        var any_z = false;
        var nonzero_z = false;
        it = std.mem.splitScalar(u8, body, ';');
        var i: usize = 0;
        while (it.next()) |entry| : (i += 1) {
            coords[i] = .{ 0, 0, 0 };
            if (entry.len == 0) continue;
            var parts = std.mem.splitScalar(u8, entry, ',');
            var k: usize = 0;
            while (parts.next()) |p| : (k += 1) {
                if (k >= 3) return self.malformed(start, "more than three values in a coordinate");
                if (p.len == 0) continue;
                coords[i][k] = std.fmt.parseFloat(f64, p) catch return self.malformed(start, "invalid number in coordinates");
                if (!std.math.isFinite(coords[i][k])) return self.malformed(start, "invalid number in coordinates");
                if (k == 2) {
                    any_z = true;
                    if (coords[i][2] != 0) nonzero_z = true;
                }
            }
        }
        self.pos = close + 1;
        if (!keep) return;
        owned = false;
        self.fields.coords = coords;
        self.fields.coords_3d = any_z and nonzero_z;
    }

    fn atomBondPairs(self: *Reader, comptime T: type, list: *std.ArrayList(T), extra: anytype) Stop!void {
        if (!std.ascii.isDigit(self.peek())) return;
        while (true) {
            const pair_start = self.pos;
            const a = try self.atom();
            try self.expect('.');
            const b = try self.bond();
            if (a != null and b != null) {
                const bd = self.mol.bonds.items[b.?];
                if (bd.begin != a.? and bd.end != a.?) {
                    if (self.strict) return self.malformed(pair_start, "atom is not on the bond");
                } else {
                    var item: T = undefined;
                    item.atom = a.?;
                    item.bond = b.?;
                    if (@TypeOf(extra) != void) item.wedge = extra;
                    try list.append(self.allocator, item);
                }
            }
            if (!self.moreItems()) break;
        }
    }

    fn coordinateBonds(self: *Reader) Stop!void {
        self.pos += 2;
        try self.atomBondPairs(@TypeOf(self.fields.dative.items[0]), &self.fields.dative, {});
    }

    fn zeroBonds(self: *Reader) Stop!void {
        self.pos += 2;
        if (!std.ascii.isDigit(self.peek())) return;
        while (true) {
            if (try self.bond()) |b| try self.fields.zero.append(self.allocator, b);
            if (!self.moreItems()) break;
        }
    }

    fn radicals(self: *Reader) Stop!void {
        // Several `^n:` sections may follow one another without a comma.
        while (self.peek() == '^') {
            const start = self.pos;
            self.pos += 1;
            const count: u8 = switch (self.peek()) {
                '1' => 1,
                '2', '3', '4' => 2,
                '5', '6', '7' => 3,
                else => return self.malformed(start, "radical type must be 1 to 7"),
            };
            self.pos += 1;
            try self.expect(':');
            while (true) {
                if (try self.atom()) |a| try self.fields.radicals.append(self.allocator, .{ .atom = a, .count = count });
                if (!self.moreItems()) break;
            }
            if (self.peek() == ',' and self.pos + 1 < self.text.len and self.text[self.pos + 1] == '^') self.pos += 1;
        }
    }

    fn stereoGroup(self: *Reader) Stop!void {
        const start = self.pos;
        const kind: StereoGroupKind = switch (self.peek()) {
            'a' => .absolute,
            'o' => .@"or",
            else => .@"and",
        };
        self.pos += 1;
        var id: u32 = 0;
        if (kind != .absolute) {
            if (!std.ascii.isDigit(self.peek())) return self.malformed(self.pos, "expected a group number");
            id = try self.int();
        }
        try self.expect(':');
        const group = for (self.fields.groups.items) |*g| {
            if (g.kind == kind and g.id == id) break g;
        } else blk: {
            try self.fields.groups.append(self.allocator, .{ .kind = kind, .id = id });
            break :blk &self.fields.groups.items[self.fields.groups.items.len - 1];
        };
        if (!std.ascii.isDigit(self.peek())) return self.malformed(self.pos, "expected an atom number");
        while (true) {
            const at = self.pos;
            if (try self.atom()) |a| {
                const taken = for (self.fields.groups.items) |g| {
                    if (std.mem.indexOfScalar(AtomIdx, g.atoms.items, a) != null) break true;
                } else false;
                if (!taken) {
                    try group.atoms.append(self.allocator, a);
                } else if (self.strict) {
                    return self.malformed(at, "atom is in more than one stereo group");
                }
            }
            if (!self.moreItems()) break;
        }
        _ = start;
    }

    fn wedgeBonds(self: *Reader) Stop!void {
        const start = self.pos;
        self.pos += 1;
        const wedge: Wedge = switch (self.peek()) {
            ':' => .either,
            'U' => .up,
            'D' => .down,
            else => return self.malformed(start, "expected w:, wU: or wD:"),
        };
        if (wedge != .either) self.pos += 1;
        try self.expect(':');
        try self.atomBondPairs(@TypeOf(self.fields.wedges.items[0]), &self.fields.wedges, wedge);
    }
};

/// Reads the extension block `block` (with its bars) and applies it to
/// `mol`, the graph exactly as `smiles_parser.parseRaw` built it. Nothing
/// is changed when reading fails. The caller frees the result with
/// `Applied.deinit(mol.allocator)`.
pub fn apply(mol: *Mol, block: []const u8, options: Options) ParseError!Applied {
    const allocator = mol.allocator;
    var reader: Reader = .{ .allocator = allocator, .text = block, .mol = mol, .strict = options.strict };
    defer reader.fields.deinit(allocator);
    reader.run() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed, error.Unsupported => {
            if (options.strict) {
                if (options.diagnostic) |d| d.* = .{ .pos = options.base + reader.err_pos, .message = reader.err_msg };
                return if (err == error.Malformed) error.InvalidSmiles else error.UnsupportedSmiles;
            }
            // Lenient: a malformed block is dropped; an unsupported field
            // ends the block, keeping what came before it.
            if (err == error.Malformed) return .{};
        },
    };
    return commit(mol, &reader.fields);
}

fn commit(mol: *Mol, fields: *Fields) Allocator.Error!Applied {
    const allocator = mol.allocator;
    var out: Applied = .{};
    errdefer out.deinit(allocator);
    if (fields.wedges.items.len != 0 and (fields.coords != null or hasWavy(fields))) {
        const wedges = try allocator.alloc(Wedge, mol.numBonds());
        @memset(wedges, .none);
        out.wedges = wedges;
    }
    for (fields.groups.items) |g| {
        if (g.atoms.items.len != 0) try mol.addStereoGroup(g.kind, g.id, g.atoms.items);
    }
    if (fields.coords) |c| {
        mol.clearCoords();
        mol.coords = c;
        mol.coords_3d = fields.coords_3d;
        fields.coords = null;
        out.coords = true;
    }
    for (fields.radicals.items) |r| mol.atoms.items[r.atom].radical_electrons = r.count;
    for (fields.labels.items) |l| try mol.setAtomLabel(l.atom, l.text);
    var graph_changed = false;
    for (fields.dative.items) |d| {
        const b = &mol.bonds.items[d.bond];
        b.order = .dative;
        b.is_aromatic = false;
        if (b.begin != d.atom) reverse(b);
        graph_changed = true;
    }
    for (fields.zero.items) |bi| {
        const b = &mol.bonds.items[bi];
        b.order = .zero;
        b.is_aromatic = false;
        graph_changed = true;
    }
    if (graph_changed) mol.invalidateRings();
    if (!out.coords) {
        var n_plain: usize = 0;
        for (fields.wedges.items) |w| n_plain += @intFromBool(w.wedge == .up or w.wedge == .down);
        if (n_plain != 0) {
            const plain = try allocator.alloc(PlainWedge, n_plain);
            var k: usize = 0;
            for (fields.wedges.items) |w| {
                if (w.wedge != .up and w.wedge != .down) continue;
                plain[k] = .{ .atom = w.atom, .bond = w.bond, .wedge = w.wedge };
                k += 1;
            }
            out.plain_wedges = plain;
        }
    }
    if (out.wedges) |wedges| {
        for (fields.wedges.items) |w| {
            // Without coordinates only a wavy bond means something.
            if (out.coords == false and w.wedge != .either) continue;
            const b = &mol.bonds.items[w.bond];
            // The narrow end must be the bond's first atom. A dative bond
            // keeps its direction; a mark on it is dropped.
            if (b.begin != w.atom) {
                if (b.order == .dative) continue;
                reverse(b);
            }
            wedges[w.bond] = w.wedge;
        }
    }
    return out;
}

fn hasWavy(fields: *const Fields) bool {
    for (fields.wedges.items) |w| {
        if (w.wedge == .either) return true;
    }
    return false;
}

/// Swaps the ends of a bond, keeping the meaning of its direction mark.
fn reverse(b: *mol_mod.Bond) void {
    std.mem.swap(AtomIdx, &b.begin, &b.end);
    b.dir = switch (b.dir) {
        .none => .none,
        .up => .down,
        .down => .up,
    };
}

/// Applies wavy bonds after stereo perception from the drawing: the atom a
/// wavy bond starts at is no stereocentre, and double bonds at either of
/// its atoms have no geometry.
pub fn applyWavyBonds(mol: *Mol, wedges: []const Wedge) void {
    for (mol.bonds.items, wedges) |b, w| {
        if (w != .either) continue;
        if (b.order == .single) mol.atoms.items[b.begin].chiral_tag = .none;
        for ([_]AtomIdx{ b.begin, b.end }) |end| {
            for (mol.bondsOf(end)) |obi| {
                const ob = &mol.bonds.items[obi];
                if (ob.order == .double) ob.stereo = .none;
            }
        }
    }
}

/// Reads atropisomer marks from wedges written without coordinates, by
/// RDKit's convention for that case (`getBondDirForAtropisomerNoConf`):
/// the lower-numbered atom of the bond is drawn below the other, and on
/// each end the lower-numbered substituent on the left. A wedge at the
/// lower atom on the bond to its lower substituent (or a hash on the bond
/// to its other one) means `STEREOATROPCCW`; the same at the upper atom
/// means `STEREOATROPCW`. Only single bonds next to a wedge are read, as
/// with coordinates. Atoms are numbered as parsed. `closing_begins` lists
/// the ring-closure bonds RDKit begins at their closing (higher-numbered)
/// atom (`smiles_parser.Options.closing_begins`).
pub fn applyAtropWedgesNoCoords(mol: *Mol, plain: []const PlainWedge, closing_begins: []const BondIdx) void {
    for (plain) |pw| {
        for (mol.bondsOf(pw.atom)) |bi| {
            if (bi == pw.bond) continue;
            if (mol.bonds.items[bi].atrop != .none or !atrop.isCandidateShape(mol, bi)) continue;
            const b = mol.bonds.items[bi];
            const e = atrop.ends(mol, bi).?;
            // End 0 is RDKit's begin atom: the lower-numbered one, or the
            // higher-numbered one of a ring closure written without a bond
            // order at its opening digit, unless the bond itself carries a
            // wedge, whose narrow end RDKit makes the begin atom.
            const closing = std.mem.indexOfScalar(BondIdx, closing_begins, bi) != null;
            var swap = (b.begin > b.end) != closing;
            for (plain) |w| {
                if (w.bond == bi) swap = w.atom != @min(b.begin, b.end);
            }
            var dirs: [2]i8 = .{ 0, 0 };
            var ok = true;
            for (0..2) |k| {
                const side: usize = if (swap) 1 - k else k;
                const atom = if (side == 0) b.begin else b.end;
                var low = e.ref(side);
                var high = e.second(side);
                if (high != null and high.? < low) {
                    const t = low;
                    low = high.?;
                    high = t;
                }
                var d: i8 = 0;
                for (plain) |w| {
                    // Deliberately not RDKit: the narrow end must be at the
                    // end described (RDKit's `getBondDir` takes any wedge).
                    if (w.atom != atom) continue;
                    var sign: i8 = if (w.wedge == .up) 1 else -1;
                    const other = mol.bonds.items[w.bond].other(atom);
                    if (other == low) {} else if (high != null and other == high.?) sign = -sign else continue;
                    if (d != 0 and d != sign) ok = false;
                    d = sign;
                }
                dirs[k] = d;
            }
            if (!ok) continue;
            const rd = atrop.rdkitNoCoords(dirs) orelse continue;
            mol.bonds.items[bi].atrop = atrop.fromRdkit(mol, bi, rd);
        }
    }
}

/// One atom of the written SMILES: a molecule atom, or a hydrogen written
/// out on `atom` to carry a cis/trans mark, which has no coordinates.
pub const OutAtom = struct {
    atom: AtomIdx,
    hydrogen: bool = false,
};

/// One bond of the written SMILES, in the order a reader completes them:
/// a molecule bond, or the bond to a hydrogen written out on atom `bond`.
pub const OutBond = struct {
    bond: BondIdx,
    hydrogen: bool = false,
    /// Written as a ring-closure digit.
    ring_closure: bool = false,
    /// A ring closure written without a bond order at its opening digit,
    /// which RDKit begins at the closing atom.
    closing_begins: bool = false,
};

pub const WriteFields = struct {
    coords: bool = true,
    stereo_groups: bool = true,
    radicals: bool = true,
    labels: bool = true,
    /// Wedges (`wU:`, `wD:`) for atropisomer marks: chosen for the
    /// coordinates when there are any, else by RDKit's convention for a
    /// molecule without them.
    atropisomers: bool = true,
    /// Link nodes (`LN:`), position variation (`m:`) and repeat units
    /// (`Sg:n`) to write, for the atoms and bonds of the molecule written.
    features: ?*const molfile.Features = null,
};

/// The written position of every atom of the molecule and the index of
/// every bond in RDKit's numbering of what is written (see `init`), `none`
/// for those not written.
const Positions = struct {
    atoms: []u32,
    bonds: []u32,

    const none = std.math.maxInt(u32);

    fn init(allocator: Allocator, mol: *const Mol, order: []const OutAtom, bond_order: []const OutBond) Allocator.Error!Positions {
        const atoms = try allocator.alloc(u32, mol.numAtoms());
        errdefer allocator.free(atoms);
        const bonds = try allocator.alloc(u32, mol.numBonds());
        @memset(atoms, none);
        @memset(bonds, none);
        for (order, 0..) |oa, i| {
            if (!oa.hydrogen) atoms[oa.atom] = @intCast(i);
        }
        // RDKit numbers the bonds of a molecule read from SMILES (and the
        // crossing bonds of `Sg:`) with the ring closures last.
        var k: u32 = 0;
        for ([_]bool{ false, true }) |closures| {
            for (bond_order) |ob| {
                if (ob.ring_closure != closures) continue;
                if (!ob.hydrogen) bonds[ob.bond] = k;
                k += 1;
            }
        }
        return .{ .atoms = atoms, .bonds = bonds };
    }

    fn deinit(self: Positions, allocator: Allocator) void {
        allocator.free(self.atoms);
        allocator.free(self.bonds);
    }
};

/// `LN:a:min.max[.n1.n2],...` (RDKit's `get_linknodes_block`: the outer
/// atoms only when the node has more than two neighbours) and
/// `m:d:a1.a2...,...` (the dummy of each variable bond, which must have no
/// other bond, and the atoms it may attach to; RDKit writes no `m:`).
fn appendLinkNodes(allocator: Allocator, block: *std.ArrayList(u8), mol: *const Mol, order: []const OutAtom, f: *const molfile.Features) Allocator.Error!void {
    const pos = try Positions.init(allocator, mol, order, &.{});
    defer pos.deinit(allocator);
    var first = true;
    for (f.link_nodes) |l| {
        if (l.bonds.len != 2 or l.bonds[0][0] != l.bonds[1][0]) continue;
        const atom = l.bonds[0][0];
        const x = l.bonds[0][1];
        const y = l.bonds[1][1];
        if (pos.atoms[atom] == Positions.none or pos.atoms[x] == Positions.none or pos.atoms[y] == Positions.none) continue;
        try block.appendSlice(allocator, if (first) (if (block.items.len != 0) ",LN:" else "LN:") else ",");
        first = false;
        try block.print(allocator, "{d}:{d}.{d}", .{ pos.atoms[atom], l.min, l.max });
        if (mol.degree(atom) > 2) try block.print(allocator, ".{d}.{d}", .{ pos.atoms[x], pos.atoms[y] });
    }
    first = true;
    for (f.variable_bonds) |v| {
        const b = mol.bonds.items[v.bond];
        // The atom that stands for the attachment point (`mol_enumerator`).
        const dummy = if (mol.atoms.items[b.begin].atomic_num == 0) b.begin else b.end;
        if (mol.degree(dummy) != 1 or pos.atoms[dummy] == Positions.none) continue;
        try block.appendSlice(allocator, if (first) (if (block.items.len != 0) ",m:" else "m:") else ",");
        first = false;
        try block.print(allocator, "{d}:", .{pos.atoms[dummy]});
        var sep = false;
        for (v.endpoints) |e| {
            if (pos.atoms[e] == Positions.none) continue;
            if (sep) try block.append(allocator, '.');
            sep = true;
            try block.print(allocator, "{d}", .{pos.atoms[e]});
        }
    }
}

/// `Sg:n:atoms:label:connect:head:tail:` for each repeat unit, as RDKit's
/// `get_sgroup_polymer_block` writes it (the label quoted the same way),
/// except that the crossing bonds are always given: the head bonds, then
/// the tail bonds in the order that pairs them. RDKit gives them only for
/// ladders and otherwise lets the reader take the bonds leaving the first
/// and the last atom.
fn appendRepeatUnits(allocator: Allocator, block: *std.ArrayList(u8), mol: *const Mol, order: []const OutAtom, bond_order: []const OutBond, f: *const molfile.Features) Allocator.Error!void {
    if (f.sru.len == 0) return;
    const pos = try Positions.init(allocator, mol, order, bond_order);
    defer pos.deinit(allocator);
    var heads: std.ArrayList(BondIdx) = .empty;
    defer heads.deinit(allocator);
    var tails: std.ArrayList(BondIdx) = .empty;
    defer tails.deinit(allocator);
    for (f.sru) |u| {
        var any = false;
        for (u.atoms) |x| any = any or pos.atoms[x] != Positions.none;
        if (!any) continue;
        heads.clearRetainingCapacity();
        tails.clearRetainingCapacity();
        if (u.xbcorr.len >= 2) {
            for (u.xbcorr, 0..) |b, k| try (if (k % 2 == 0) &heads else &tails).append(allocator, b);
        } else if (u.bonds.len == 2 or u.bonds.len == 4) {
            const half = u.bonds.len / 2;
            try heads.appendSlice(allocator, u.bonds[0..half]);
            try tails.appendSlice(allocator, u.bonds[half..]);
        }
        var crossing_ok = true;
        for (heads.items) |b| crossing_ok = crossing_ok and pos.bonds[b] != Positions.none;
        for (tails.items) |b| crossing_ok = crossing_ok and pos.bonds[b] != Positions.none;
        if (!crossing_ok) {
            heads.clearRetainingCapacity();
            tails.clearRetainingCapacity();
        }

        if (block.items.len != 0) try block.append(allocator, ',');
        try block.appendSlice(allocator, "Sg:n:");
        var sep = false;
        for (u.atoms) |x| {
            if (pos.atoms[x] == Positions.none) continue;
            if (sep) try block.append(allocator, ',');
            sep = true;
            try block.print(allocator, "{d}", .{pos.atoms[x]});
        }
        try block.append(allocator, ':');
        for (u.label) |c| {
            if (std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "><\"!@#$%()[]./\\?-+*^_~= ", c) != null) {
                try block.append(allocator, c);
            } else try block.print(allocator, "&#{d};", .{c});
        }
        try block.appendSlice(allocator, switch (u.connect) {
            .head_to_tail => ":ht:",
            .head_to_head => ":hh:",
            .other => ":eu:",
        });
        for (heads.items, 0..) |b, k| try block.print(allocator, "{s}{d}", .{ if (k > 0) "," else "", pos.bonds[b] });
        try block.append(allocator, ':');
        for (tails.items, 0..) |b, k| try block.print(allocator, "{s}{d}", .{ if (k > 0) "," else "", pos.bonds[b] });
        try block.append(allocator, ':');
    }
}

/// Appends ` |...|` for the atoms in written order, or nothing when there
/// is nothing to say.
pub fn appendBlock(allocator: Allocator, out: *std.ArrayList(u8), mol: *const Mol, order: []const OutAtom, bond_order: []const OutBond, fields: WriteFields) Allocator.Error!void {
    var block: std.ArrayList(u8) = .empty;
    defer block.deinit(allocator);

    if (fields.coords) {
        if (mol.coords) |coords| {
            try block.append(allocator, '(');
            for (order, 0..) |oa, i| {
                if (i > 0) try block.append(allocator, ';');
                if (oa.hydrogen) continue;
                const c = coords[oa.atom];
                try appendNumber(allocator, &block, c[0]);
                try block.append(allocator, ',');
                try appendNumber(allocator, &block, c[1]);
                try block.append(allocator, ',');
                if (mol.coords_3d and roundCoord(c[2]) != 0) try appendNumber(allocator, &block, c[2]);
            }
            try block.append(allocator, ')');
        }
    }

    if (fields.labels and mol.atom_labels.items.len != 0) {
        if (block.items.len != 0) try block.append(allocator, ',');
        try block.append(allocator, '$');
        for (order, 0..) |oa, i| {
            if (i > 0) try block.append(allocator, ';');
            if (oa.hydrogen) continue;
            if (mol.atomLabel(oa.atom)) |text| try block.appendSlice(allocator, text);
        }
        try block.append(allocator, '$');
    }

    if (fields.radicals) {
        const prefixes = [_][]const u8{ "^1:", "^2:", "^5:" };
        for (prefixes, 1..) |prefix, count| {
            var first = true;
            for (order, 0..) |oa, i| {
                if (oa.hydrogen or mol.atoms.items[oa.atom].radical_electrons != count) continue;
                if (first) {
                    if (block.items.len != 0) try block.append(allocator, ',');
                    try block.appendSlice(allocator, prefix);
                    first = false;
                } else try block.append(allocator, ',');
                try block.print(allocator, "{d}", .{i});
            }
        }
    }

    if (fields.atropisomers and atrop.hasAny(mol)) {
        try appendAtropWedges(allocator, &block, mol, order, bond_order, fields.coords and mol.coords != null);
    }

    if (fields.features) |f| try appendLinkNodes(allocator, &block, mol, order, f);

    if (fields.stereo_groups and mol.stereo_groups.items.len != 0) {
        try appendGroups(allocator, &block, mol, order);
    }

    if (fields.features) |f| try appendRepeatUnits(allocator, &block, mol, order, bond_order, f);

    if (block.items.len == 0) return;
    try out.appendSlice(allocator, " |");
    try out.appendSlice(allocator, block.items);
    try out.append(allocator, '|');
}

/// `wD:` and `wU:` fields for the atropisomer marks, as RDKit writes them
/// (`atom.bond`, hashes first). With coordinates the wedges are chosen for
/// the drawing or geometry written (`coord_stereo.wedgesFromAtropisomers`);
/// without, RDKit's convention for wedges without coordinates applies
/// (see `applyAtropWedgesNoCoords`), with atoms numbered as written.
fn appendAtropWedges(allocator: Allocator, block: *std.ArrayList(u8), mol: *const Mol, order: []const OutAtom, bond_order: []const OutBond, with_coords: bool) Allocator.Error!void {
    const n = mol.numAtoms();
    const pos = try allocator.alloc(u32, n);
    defer allocator.free(pos);
    @memset(pos, std.math.maxInt(u32));
    for (order, 0..) |oa, i| {
        if (!oa.hydrogen) pos[oa.atom] = @intCast(i);
    }
    const wedges = try allocator.alloc(Wedge, mol.numBonds());
    defer allocator.free(wedges);
    @memset(wedges, .none);
    const reversed = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(reversed);
    @memset(reversed, false);

    if (with_coords) {
        _ = coord_stereo.wedgesFromAtropisomers(mol, wedges, reversed, false, pos);
    } else {
        const Position = struct {
            pos: []const u32,
            pub fn of(c: @This(), atom: AtomIdx) u64 {
                return c.pos[atom];
            }
        };
        // Marked bonds in the order written, ties between wedges broken by
        // the positions written: the same text for any input atom order.
        for (bond_order) |ob| {
            if (ob.hydrogen) continue;
            const bi = ob.bond;
            const b = mol.bonds.items[bi];
            if (b.atrop == .none) continue;
            if (pos[b.begin] == std.math.maxInt(u32) or pos[b.end] == std.math.maxInt(u32)) continue;
            var cands: [4]coord_stereo.AtropWedge = undefined;
            // A wedge on another marked bond would make its narrow end that
            // bond's first atom for RDKit, changing what its own wedge says.
            const n_cands = coord_stereo.atropWedgeCandidates(mol, wedges, bi, false, pos, &cands);
            if (n_cands == 0) continue;
            const c = cands[0];
            const e = atrop.ends(mol, bi).?;
            const rd = atrop.relativeToOrder(mol, bi, Position{ .pos = pos });
            // getBondDirForAtropisomerNoConf: which end (0 RDKit's begin
            // atom: the one written first, or the second of a ring closure
            // without a bond order at its opening) and which substituent
            // (0 the one written first).
            const other_end = b.other(c.end);
            var flips: u32 = @intFromBool(rd == .cw);
            if ((pos[c.end] > pos[other_end]) != ob.closing_begins) flips += 1;
            const k = c.end_index;
            if (e.second(k)) |s2| {
                const this = e.subs[k][c.sub_index];
                const that = if (c.sub_index == 0) s2 else e.ref(k);
                if (pos[this] > pos[that]) flips += 1;
            }
            reversed[c.bond] = mol.bonds.items[c.bond].begin != c.end;
            wedges[c.bond] = if (flips % 2 == 1) .down else .up;
        }
    }

    for ([_]Wedge{ .down, .up }) |kind| {
        var first = true;
        for (bond_order, 0..) |ob, i| {
            if (ob.hydrogen or wedges[ob.bond] != kind) continue;
            const b = mol.bonds.items[ob.bond];
            const narrow = if (reversed[ob.bond]) b.end else b.begin;
            if (first) {
                if (block.items.len != 0) try block.append(allocator, ',');
                try block.appendSlice(allocator, if (kind == .up) "wU:" else "wD:");
                first = false;
            } else try block.append(allocator, ',');
            try block.print(allocator, "{d}.{d}", .{ pos[narrow], i });
        }
    }
}

/// Groups in RDKit's order: absolute, then OR, then AND; within a kind by
/// their lowest written atom, which also fixes their numbers. Absolute
/// groups are merged into one, as they mean the same.
fn appendGroups(allocator: Allocator, block: *std.ArrayList(u8), mol: *const Mol, order: []const OutAtom) Allocator.Error!void {
    const n = mol.numAtoms();
    const pos = try allocator.alloc(u32, n);
    defer allocator.free(pos);
    @memset(pos, std.math.maxInt(u32));
    for (order, 0..) |oa, i| {
        if (!oa.hydrogen) pos[oa.atom] = @intCast(i);
    }
    const Entry = struct { kind: StereoGroupKind, first: u32, atoms: []u32 };
    var entries: std.ArrayList(Entry) = .empty;
    defer {
        for (entries.items) |e| allocator.free(e.atoms);
        entries.deinit(allocator);
    }
    var absolute: std.ArrayList(u32) = .empty;
    defer absolute.deinit(allocator);
    // Members without a mark (stereo removed after the groups were made)
    // have nothing to say and are left out.
    for (mol.stereo_groups.items) |g| {
        if (g.kind == .absolute) {
            for (g.atoms) |a| {
                if (mol.hasGroupStereo(a)) try absolute.append(allocator, pos[a]);
            }
            continue;
        }
        var n_marked: usize = 0;
        for (g.atoms) |a| n_marked += @intFromBool(mol.hasGroupStereo(a));
        if (n_marked == 0) continue;
        const atoms = try allocator.alloc(u32, n_marked);
        var k: usize = 0;
        for (g.atoms) |a| {
            if (!mol.hasGroupStereo(a)) continue;
            atoms[k] = pos[a];
            k += 1;
        }
        std.mem.sort(u32, atoms, {}, std.sort.asc(u32));
        entries.append(allocator, .{ .kind = g.kind, .first = atoms[0], .atoms = atoms }) catch |err| {
            allocator.free(atoms);
            return err;
        };
    }
    if (absolute.items.len != 0) {
        std.mem.sort(u32, absolute.items, {}, std.sort.asc(u32));
        if (block.items.len != 0) try block.append(allocator, ',');
        try block.appendSlice(allocator, "a:");
        try appendList(allocator, block, absolute.items);
    }
    std.mem.sort(Entry, entries.items, {}, struct {
        fn lessThan(_: void, x: Entry, y: Entry) bool {
            if (x.kind != y.kind) return @backingInt(x.kind) < @backingInt(y.kind);
            return x.first < y.first;
        }
    }.lessThan);
    var number: u32 = 0;
    var last_kind: ?StereoGroupKind = null;
    for (entries.items) |e| {
        if (last_kind != e.kind) number = 0;
        last_kind = e.kind;
        number += 1;
        if (block.items.len != 0) try block.append(allocator, ',');
        try block.print(allocator, "{s}{d}:", .{ if (e.kind == .@"or") "o" else "&", number });
        try appendList(allocator, block, e.atoms);
    }
}

fn appendList(allocator: Allocator, block: *std.ArrayList(u8), items: []const u32) Allocator.Error!void {
    for (items, 0..) |p, i| {
        if (i > 0) try block.append(allocator, ',');
        try block.print(allocator, "{d}", .{p});
    }
}

/// Rounds to the four decimals written, with values that would print as
/// zero made exactly zero.
fn roundCoord(x: f64) f64 {
    const r = @round(x * 1e4) / 1e4;
    return if (r == 0) 0 else r;
}

fn appendNumber(allocator: Allocator, block: *std.ArrayList(u8), x: f64) Allocator.Error!void {
    const r = roundCoord(x);
    // Room for the largest finite value written out in full.
    var buf: [400]u8 = undefined;
    var text: []const u8 = std.fmt.bufPrint(&buf, "{d:.4}", .{r}) catch unreachable;
    if (std.mem.indexOfScalar(u8, text, '.') != null) {
        text = std.mem.trimEnd(u8, text, "0");
        text = std.mem.trimEnd(u8, text, ".");
    }
    try block.appendSlice(allocator, text);
}

const testing = std.testing;
const root = @import("root.zig");

test "a line is split like RDKit splits it" {
    const s = split("C[C@H](O)F  |&1:1|  some name ");
    try testing.expectEqualStrings("C[C@H](O)F", s.smiles);
    try testing.expectEqualStrings("|&1:1|", s.block.?);
    try testing.expectEqual(@as(usize, 12), s.block_pos);
    try testing.expectEqualStrings("some name", s.rest);

    const plain = split("CCO ethanol");
    try testing.expectEqualStrings("CCO", plain.smiles);
    try testing.expectEqual(@as(?[]const u8, null), plain.block);
    try testing.expectEqualStrings("ethanol", plain.rest);

    try testing.expectEqualStrings("x", split("CC |(0,0,;1,0,)|x").rest);
    try testing.expectEqualStrings("|&1:1", split("C |&1:1").block.?);
    try testing.expectEqualStrings("CCO", split("CCO").smiles);
}

fn parseCx(text: []const u8) !Mol {
    return root.parseSmiles(testing.allocator, text, .{});
}

fn expectCx(expected: []const u8, input: []const u8) !void {
    var m = try parseCx(input);
    defer m.deinit();
    const out = try root.writeSmiles(testing.allocator, &m, .{ .cx = true });
    defer testing.allocator.free(out);
    testing.expectEqualStrings(expected, out) catch |err| {
        std.debug.print("input: {s}\n", .{input});
        return err;
    };
}

test "coordinates" {
    var m = try parseCx("CO |(0,0,;1.43,0,)|");
    defer m.deinit();
    try testing.expect(!m.coords_3d);
    try testing.expectEqual(@as(f64, 1.43), m.coords.?[1][0]);

    var m3 = try parseCx("CO |(0,0,0;1.2,0.3,-0.7)|");
    defer m3.deinit();
    try testing.expect(m3.coords_3d);
    try testing.expectEqual(@as(f64, -0.7), m3.coords.?[1][2]);

    // A z column of zeros is a drawing.
    var flat = try parseCx("CO |(0,0,0;1.2,0.3,0)|");
    defer flat.deinit();
    try testing.expect(!flat.coords_3d);

    // Positions of removed hydrogens go with them.
    var h = try parseCx("[H]OC |(9,9,;0,0,;1.4,0,)|");
    defer h.deinit();
    try testing.expectEqual(@as(u32, 2), h.numAtoms());
    try testing.expectEqual(@as(f64, 0), h.coords.?[0][0]);

    try expectCx("CO |(1.4,0,;0,0,)|", "OC |(0,0,;1.4,0,)|");
    try expectCx("CO |(1.4,0.2,-0.5;0,0,)|", "OC |(0,0,0;1.4,0.2,-0.5)|");
}

test "enhanced stereo groups" {
    var m = try parseCx("C[C@H](O)[C@H](C)F |&1:1,&1:3|");
    defer m.deinit();
    // Two entries with the same number are one group.
    try testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
    try testing.expectEqual(mol_mod.StereoGroupKind.@"and", m.stereo_groups.items[0].kind);
    try testing.expectEqual(@as(u32, 1), m.stereo_groups.items[0].id);
    try testing.expectEqualSlices(AtomIdx, &.{ 1, 3 }, m.stereo_groups.items[0].atoms);

    // Group numbers are renumbered on output, by kind and first atom.
    try expectCx("C[C@@H](F)[C@@H](C)O |&1:1,&2:3|", "C[C@H](O)[C@H](C)F |&3:1,&7:3|");
    try expectCx("C[C@H](O)F |a:1|", "C[C@H](O)F |a:1|");
    // An atom that is no stereocentre leaves its group.
    try expectCx("C[C@@H](O)CF |&1:1|", "C[C@H](O)CF |&1:1,3|");
    try expectCx("CC(O)F", "CC(O)F |&1:1|");

    // Stereo removed later: the member without a mark is not written.
    var cleared = try parseCx("C[C@H](O)[C@H](C)F |&1:1,3|");
    defer cleared.deinit();
    cleared.atoms.items[3].chiral_tag = .none;
    const out = try root.writeSmiles(testing.allocator, &cleared, .{ .cx = true });
    defer testing.allocator.free(out);
    try testing.expectEqualStrings("C[C@@H](O)C(C)F |&1:1|", out);
}

test "an OR or AND group is written the same whichever way it is drawn" {
    try expectCx("C[C@@H](O)F |o1:1|", "C[C@H](O)F |o1:1|");
    try expectCx("C[C@@H](O)F |o1:1|", "C[C@@H](O)F |o1:1|");
    try expectCx("C[C@@H](O)[C@@H](C)F |&1:1,3|", "C[C@H](O)[C@H](C)F |&1:1,3|");
    try expectCx("C[C@@H](O)[C@@H](C)F |&1:1,3|", "C[C@@H](O)[C@@H](C)F |&1:1,3|");
    // Absolute marks are not inverted.
    try expectCx("C[C@H](O)F |a:1|", "C[C@H](O)F |a:1|");
    try expectCx("C[C@@H](O)F |a:1|", "C[C@@H](O)F |a:1|");
}

test "molecules that differ only in their groups are written differently" {
    const variants = [_][]const u8{
        "C[C@H](O)[C@H](C)F",
        "C[C@H](O)[C@H](C)F |a:1,3|",
        "C[C@H](O)[C@H](C)F |&1:1,3|",
        "C[C@H](O)[C@@H](C)F |&1:1,3|",
        "C[C@H](O)[C@H](C)F |o1:1,3|",
        "C[C@H](O)[C@H](C)F |&1:1,&2:3|",
        "C[C@H](O)[C@H](C)F |&1:1|",
        "C[C@H](O)[C@H](C)F |&1:3|",
        "C[C@H](O)[C@H](C)F |o1:1,&2:3|",
        "C[C@H](O)[C@H](C)F |&1:1,o2:3|",
    };
    var seen: [variants.len][]u8 = undefined;
    for (variants, 0..) |v, i| {
        var m = try parseCx(v);
        defer m.deinit();
        seen[i] = try root.writeSmiles(testing.allocator, &m, .{ .cx = true });
    }
    defer for (seen) |s| testing.allocator.free(s);
    for (seen, 0..) |a, i| {
        for (seen[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a, b));
    }
}

test "plain canonical SMILES ignores groups and CXSMILES of a molecule without them adds nothing" {
    var a = try parseCx("C[C@H](O)[C@H](C)F |o1:1,&2:3|");
    defer a.deinit();
    var b = try parseCx("C[C@H](O)[C@H](C)F");
    defer b.deinit();
    const sa = try root.writeSmiles(testing.allocator, &a, .{});
    defer testing.allocator.free(sa);
    const sb = try root.writeSmiles(testing.allocator, &b, .{});
    defer testing.allocator.free(sb);
    const cb = try root.writeSmiles(testing.allocator, &b, .{ .cx = true });
    defer testing.allocator.free(cb);
    try testing.expectEqualStrings(sb, sa);
    try testing.expectEqualStrings(sb, cb);
}

test "groups follow the atoms when they are written in another order" {
    const inputs = [_][]const u8{
        "C[C@H](O)[C@@H](C)[C@H](F)Cl |a:5,o3:1,&2:3|",
        "O[C@@H]1C[C@H](C)C[C@H](N)C1 |&1:1,3,o1:6|",
        "C[C@H](O)F.C[C@@H](O)F |&1:1,o1:5|",
        "C[C@H](O)[C@H](C)F.N[C@@H](C)C(=O)O |&1:1,3,&2:7|",
        "F[C@H]1C[C@@H](Cl)C[C@H](Br)C1 |o1:1,&1:4,&2:7,(0,0,;1,1,;2,2,;3,3,;4,4,;5,5,;6,6,;7,7,;8,8,)|",
    };
    for (inputs) |input| {
        var m = try parseCx(input);
        defer m.deinit();
        const expected = try root.writeSmiles(testing.allocator, &m, .{ .cx = true });
        defer testing.allocator.free(expected);
        for (0..12) |seed| {
            const shuffled = try root.writeSmiles(testing.allocator, &m, .{ .cx = true, .shuffle_seed = seed });
            defer testing.allocator.free(shuffled);
            var again = try parseCx(shuffled);
            defer again.deinit();
            const out = try root.writeSmiles(testing.allocator, &again, .{ .cx = true });
            defer testing.allocator.free(out);
            testing.expectEqualStrings(expected, out) catch |err| {
                std.debug.print("input: {s}\nshuffled: {s}\n", .{ input, shuffled });
                return err;
            };
        }
    }
}

test "groups survive hydrogen removal" {
    var m = try parseCx("[H][C@@]([H])([H])[C@]([H])(O)F |&1:4|");
    defer m.deinit();
    try testing.expectEqual(@as(u32, 4), m.numAtoms());
    try testing.expectEqualSlices(AtomIdx, &.{1}, m.stereo_groups.items[0].atoms);
    try testing.expectEqual(@as(u8, 6), m.atoms.items[1].atomic_num);
    try testing.expect(m.atoms.items[1].chiral_tag != .none);
}

test "radicals, coordinate and zero-order bonds" {
    try expectCx("[CH3] |^1:0|", "C |^1:0|");
    try expectCx("[CH2]C |^1:0|", "[CH2]C");
    var m = try parseCx("[NH3][Cu] |C:0.0|");
    defer m.deinit();
    try testing.expectEqual(mol_mod.BondOrder.dative, m.bonds.items[0].order);
    try testing.expectEqual(@as(AtomIdx, 0), m.bonds.items[0].begin);
    var z = try parseCx("[Na]C |Z:0|");
    defer z.deinit();
    try testing.expectEqual(mol_mod.BondOrder.zero, z.bonds.items[0].order);
}

test "wedges set chirality in a drawing; wavy bonds clear it" {
    // RDKit reads both of these as C[C@@H](O)F, the wedge overriding the
    // mark in the SMILES.
    try expectCx("C[C@@H](O)F |(0,0,;1,0,;2,1,;1,-1,)|", "C[C@H](O)F |(0,0,;1,0,;2,1,;1,-1,),wU:1.0|");
    try expectCx("C[C@H](O)F |(0,0,;1,0,;2,1,;1,-1,)|", "C[C@H](O)F |(0,0,;1,0,;2,1,;1,-1,),wD:1.0|");
    try expectCx("CC(O)F", "C[C@H](O)F |w:1.0|");
    try expectCx("CC=CC", "C/C=C/C |w:0.0|");
    // Without coordinates a wedge says nothing.
    try expectCx("C[C@H](O)F", "C[C@H](O)F |wD:1.0|");
}

test "3D coordinates decide chirality" {
    // Tetrahedron around atom 1 with O and F swapped against the SMILES.
    const coords = "(1.5,0,0;0,0,0;-0.5,1.4,0;-0.5,-0.7,1.2)";
    var a = try parseCx("C[C@H](O)F |" ++ coords ++ "|");
    defer a.deinit();
    var b = try parseCx("C[C@@H](O)F |" ++ coords ++ "|");
    defer b.deinit();
    var c = try parseCx("CC(O)F |" ++ coords ++ "|");
    defer c.deinit();
    try testing.expectEqual(a.atoms.items[1].chiral_tag, b.atoms.items[1].chiral_tag);
    try testing.expectEqual(a.atoms.items[1].chiral_tag, c.atoms.items[1].chiral_tag);
    try testing.expect(a.atoms.items[1].chiral_tag != .none);
}

test "what cannot be read is refused in strict mode and skipped otherwise" {
    const refused = [_]struct { text: []const u8, err: anyerror }{
        .{ .text = "CC |foo|", .err = error.UnsupportedSmiles },
        .{ .text = "CC |u:1|", .err = error.UnsupportedSmiles },
        .{ .text = "CC |Sg:n:0,1::ht|", .err = error.UnsupportedSmiles },
        .{ .text = "CC |H:0.0|", .err = error.UnsupportedSmiles },
        .{ .text = "CC |(0,0,)|", .err = error.InvalidSmiles },
        .{ .text = "CC |(0,0,;1,0,;2,0,)|", .err = error.InvalidSmiles },
        .{ .text = "CC |(0,x,;1,0,)|", .err = error.InvalidSmiles },
        .{ .text = "C[C@H](O)F |&1:7|", .err = error.InvalidSmiles },
        .{ .text = "C[C@H](O)F |&1:1,o1:1|", .err = error.InvalidSmiles },
        .{ .text = "C[C@H](O)F |&1:1", .err = error.InvalidSmiles },
        .{ .text = "C[C@H](O)F |&1:1|,", .err = error.InvalidSmiles },
        .{ .text = "CC |Z:3|", .err = error.InvalidSmiles },
        .{ .text = "CCC |C:0.1|", .err = error.InvalidSmiles },
        .{ .text = "CC |^8:0|", .err = error.InvalidSmiles },
        .{ .text = "CC |&:0|", .err = error.InvalidSmiles },
        .{ .text = "CC |(0,0,;1,0,)| name", .err = error.InvalidSmiles },
    };
    for (refused) |r| {
        var diag: root.Diagnostic = .{};
        try testing.expectError(r.err, root.parseSmiles(testing.allocator, r.text, .{ .diagnostic = &diag }));
        try testing.expect(diag.pos != null and diag.message.len > 0);
    }

    // Lenient: unsupported fields end the block, keeping what came before;
    // a malformed block is dropped.
    var m = try root.parseSmiles(testing.allocator, "C[C@H](O)F |&1:1,u:0,o2:1|", .{ .strict_cx = false });
    defer m.deinit();
    try testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
    var bad = try root.parseSmiles(testing.allocator, "C[C@H](O)F |&1:1,(0,x,;0,0,;0,0,;0,0,)|", .{ .strict_cx = false });
    defer bad.deinit();
    try testing.expectEqual(@as(usize, 0), bad.stereo_groups.items.len);

    // Atom values and properties have nowhere to go and are skipped; labels
    // are kept and written back.
    try expectCx("CC |$A;B$|", "CC |$A;B$,$_AV:1;2$,atomProp:0.p.v|");
    try expectCx("*C |$_R1;$|", "*C |$_R1;$|");
    try expectCx("CC", "CC |$_AV:1;2$|");
    // Without extensions enabled the block is not SMILES.
    try testing.expectError(error.InvalidSmiles, root.parseSmiles(testing.allocator, "CC |(0,0,;1,0,)|", .{ .cx_extensions = false }));
}
