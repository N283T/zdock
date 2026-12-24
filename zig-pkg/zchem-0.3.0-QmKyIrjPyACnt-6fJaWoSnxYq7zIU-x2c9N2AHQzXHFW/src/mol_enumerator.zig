//! Enumerating the molecules a V3000 Molfile describes
//! (`Code/GraphMol/MolEnumerator`: `PositionVariation.cpp`, `LinkNode.cpp`,
//! `RepeatUnit.cpp`, `MolEnumerator.cpp`).
//!
//! `enumerate` takes a parsed Molfile (`molfile.Raw`, whose `features` hold
//! what the file says; `rawFromCxsmiles` makes one from CXSMILES) and
//! applies, in RDKit's order, to each molecule of the previous round:
//!
//! 1. position variation: a bond with `ENDPTS=(...) ATTACH=ANY` attaches its
//!    substituent atom to each of the listed atoms in turn; the bond's other
//!    atom (the dummy that stood for the attachment point) goes;
//! 2. repeat units: each SRU S-group (`CONNECT=HT` or `HH`) is repeated as
//!    often as its label says (`n`: 0 to n times, `m-n`: m to n, anything
//!    else 0 to 3), head to tail, or head to head and tail to tail
//!    alternating;
//! 3. link nodes: the atom of a `LINKNODE` is repeated between its two
//!    neighbours `min` to `max` times. Only nodes with two bonds, and only
//!    molecules in one piece.
//!
//! Each operation gives the Cartesian product of its choices (the first
//! choice varies slowest), cut off after `max_per_operation` molecules for
//! each molecule it is applied to. Nothing enumerated, no molecule: the
//! result is empty, as RDKit's empty bundle.
//!
//! The operations work on the parent as RDKit's reader leaves it: stereo
//! read from the drawing, sanitized (aromatic, the hydrogens of aromatic
//! heteroatoms explicit), atoms numbered as in the file. The products are
//! run through the reader's perception (hydrogen removal, sanitization,
//! stereo clean-up). Bonds made by the operations are single; the bonds of a
//! link node's atom to its neighbours become single in every copy (RDKit
//! builds them from a reaction template). Every copy of a link node's atom
//! carries a copy of the atoms hanging on it (not through its two
//! neighbours). An aromatic heteroatom that receives a variable bond gives
//! up its hydrogen, or takes it from another aromatic heteroatom among the
//! endpoints (`takeHydrogen`).
//!
//! Stereo marks are carried over where their meaning survives: each bond of
//! a product stands, at each of its atoms, for a bond of the parent (a new
//! bond for the one it replaces: the bond to the dummy, a crossing bond of a
//! repeat unit, a link node's bond to its neighbour, or a hydrogen), and a
//! mark is re-expressed for the atom's new bond list (`carryStereo`). RDKit
//! keeps the parent's chiral tags as they are, so that a centre whose bond
//! list changes order may come out inverted; zchem drops a mark it cannot
//! carry instead. Coordinates and wedges are not carried over.
//!
//! Molecules zchem cannot sanitize are counted in `Result.failed` and left
//! out (RDKit does not sanitize them).
//!
//! The features are checked on entry, whichever reader made them: a link
//! node needs `1 <= min <= max` (RDKit: "bad counts in LINKNODE"), the
//! crossing bonds of a repeat unit must be different bonds, and no molecule
//! of the enumeration may have more than `max_atoms` atoms (the largest
//! repeat counts that `max_per_operation` lets through are checked before
//! anything is built). Each is `error.CannotEnumerate` with a `Diagnostic`.
//! A repeat count too large for `usize` is read as the largest one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const molfile = @import("molfile.zig");
const builder = @import("builder.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Atom = mol_mod.Atom;
const BondOrder = mol_mod.BondOrder;

pub const Error = error{
    /// The features cannot be enumerated (RDKit raises): see `Diagnostic`.
    CannotEnumerate,
} || Allocator.Error;

/// Most atoms one enumerated molecule may have (before hydrogen removal):
/// a larger one is `error.CannotEnumerate`. Not an RDKit limit; it keeps a
/// repeat count such as `1000000` from building a molecule of millions of
/// atoms.
pub const max_atoms: usize = 10_000;

const too_many_atoms = std.fmt.comptimePrint("an enumerated molecule would have more than {d} atoms", .{max_atoms});

pub const Diagnostic = struct {
    message: []const u8 = "",
};

pub const Options = struct {
    /// Most molecules made by one operation from one molecule
    /// (`maxPerOperation`); 0 for RDKit's default, 1000.
    max_per_operation: usize = 1000,
};

pub const CxOptions = struct {
    smiles_dialect: @import("smiles_parser.zig").Dialect = .opensmiles,
    diagnostic: ?*@import("root.zig").Diagnostic = null,
};

/// The input of `enumerate` from a SMILES line with a CXSMILES block, as
/// RDKit's `MolFromSmiles` prepares it for `MolEnumerator.Enumerate`:
///
/// - `LN:a:min.max[.n1.n2],...` link nodes (atom `a` repeated between
///   `n1` and `n2`; without them, its two neighbours);
/// - `m:d:a1.a2...,...` position variation (the bond of the dummy `d`,
///   which must have one, attaches to any of the atoms listed);
/// - `Sg:n:atoms:label:connect[:head bonds:tail bonds]` repeat units
///   (`ht`, `hh` or `eu`, `,f` for flipped); without crossing bonds, the
///   bonds leaving the first and the last atom of the list, as RDKit's
///   `setupUnmarkedPolymerSGroup`. Other S-group types are skipped.
///
/// Atoms and bonds are numbered as written. The molecule is the SMILES
/// read with its explicit hydrogens (the products lose them in
/// perception); the rest of the block is read as `parseSmiles` reads it
/// without `strict_cx`, so the first of these fields ends it. Text after
/// the block (a name) becomes `Raw.name`.
pub fn rawFromCxsmiles(allocator: Allocator, text: []const u8, options: CxOptions) (Allocator.Error || error{InvalidSmiles})!molfile.Raw {
    const cxsmiles = @import("cxsmiles.zig");
    const parts = cxsmiles.split(text);
    const smiles = if (parts.block) |b| try std.fmt.allocPrint(allocator, "{s} {s}", .{ parts.smiles, b }) else try allocator.dupe(u8, parts.smiles);
    defer allocator.free(smiles);
    var mol = root.parseSmiles(allocator, smiles, .{
        .remove_hs = false,
        .strict_cx = false,
        .smiles_dialect = options.smiles_dialect,
        .diagnostic = options.diagnostic,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidSmiles,
    };
    errdefer mol.deinit();
    mol.clearCoords();
    var features: molfile.Features = .{};
    errdefer features.deinit(allocator);
    if (parts.block) |b| features = cxFeatures(allocator, &mol, b, try ringClosures(allocator, parts.smiles, options.smiles_dialect)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Invalid => {
            if (options.diagnostic) |d| d.* = .{ .message = "malformed LN:, m: or Sg: field" };
            return error.InvalidSmiles;
        },
    };
    const wedges = try allocator.alloc(@import("coord_stereo.zig").Wedge, mol.numBonds());
    @memset(wedges, .none);
    return .{
        .allocator = allocator,
        .mol = mol,
        .wedges = wedges,
        .name = parts.rest,
        .chiral_flag = false,
        .end = text.len,
        .features = features,
    };
}

/// A molecule read from CXSMILES with its `LN:`, `m:` and `Sg:n` fields.
pub const SmilesWithFeatures = struct {
    mol: Mol,
    /// For the atoms and bonds of `mol`.
    features: molfile.Features,
    /// Text after the block (a name), a slice of the input.
    name: []const u8,

    pub fn deinit(self: *SmilesWithFeatures) void {
        self.features.deinit(self.mol.allocator);
        self.mol.deinit();
        self.* = undefined;
    }
};

pub const FeatureOptions = struct {
    smiles_dialect: @import("smiles_parser.zig").Dialect = .opensmiles,
    diagnostic: ?*@import("root.zig").Diagnostic = null,
    remove_hs: bool = true,
};

/// Reads a SMILES line with a CXSMILES block as `parseSmiles` does
/// (non-strict, so that the fields it cannot represent do not stop it),
/// keeping the link nodes, position variation and repeat units the block
/// describes (`rawFromCxsmiles` reads them) for the atoms of the molecule,
/// so that `smiles_writer` can write them again (`cx_fields.features`).
/// Other S-groups are dropped.
pub fn parseSmilesWithFeatures(allocator: Allocator, text: []const u8, options: FeatureOptions) (Allocator.Error || root.ParseError)!SmilesWithFeatures {
    const cxsmiles = @import("cxsmiles.zig");
    const hydrogens = @import("hydrogens.zig");
    const parts = cxsmiles.split(text);
    const smiles = if (parts.block) |b| try std.fmt.allocPrint(allocator, "{s} {s}", .{ parts.smiles, b }) else try allocator.dupe(u8, parts.smiles);
    defer allocator.free(smiles);
    var mol = try root.parseSmiles(allocator, smiles, .{
        .remove_hs = false,
        .strict_cx = false,
        .smiles_dialect = options.smiles_dialect,
        .diagnostic = options.diagnostic,
    });
    errdefer mol.deinit();
    var features: molfile.Features = .{};
    errdefer features.deinit(allocator);
    if (parts.block) |b| features = cxFeatures(allocator, &mol, b, try ringClosures(allocator, parts.smiles, options.smiles_dialect)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Invalid => {
            if (options.diagnostic) |d| d.* = .{ .message = "malformed LN:, m: or Sg: field" };
            return error.InvalidSmiles;
        },
    };
    // The rest of what `parseSmiles` does with `remove_hs`, the atoms
    // tracked.
    if (!options.remove_hs) return .{ .mol = mol, .features = features, .name = parts.rest };
    var before = try mol.clone(allocator);
    defer before.deinit();
    const origin = try allocator.alloc(AtomIdx, mol.numAtoms());
    defer allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    if (try hydrogens.removeHsTracked(&mol, origin)) {
        try @import("sanitize.zig").sanitize(allocator, &mol, null);
        try @import("stereo.zig").cleanup(allocator, &mol);
        _ = try hydrogens.removeHsTracked(&mol, origin);
        const moved = try features.remap(allocator, &before, &mol, origin);
        features.deinit(allocator);
        features = moved;
    }
    return .{ .mol = mol, .features = features, .name = parts.rest };
}

const CxReader = struct {
    text: []const u8,
    pos: usize = 0,

    fn peek(self: *const CxReader) ?u8 {
        return if (self.pos < self.text.len) self.text[self.pos] else null;
    }

    fn eat(self: *CxReader, c: u8) bool {
        if (self.peek() == c) {
            self.pos += 1;
            return true;
        }
        return false;
    }

    fn startsDigit(self: *const CxReader) bool {
        const c = self.peek() orelse return false;
        return std.ascii.isDigit(c);
    }

    fn int(self: *CxReader) error{Invalid}!u32 {
        const start = self.pos;
        while (self.startsDigit()) self.pos += 1;
        if (self.pos == start) return error.Invalid;
        return std.fmt.parseInt(u32, self.text[start..self.pos], 10) catch error.Invalid;
    }

    /// Integers separated by commas (RDKit's `read_int_list`); a comma
    /// not followed by a digit is consumed and ends the list.
    fn intList(self: *CxReader, a: Allocator) (error{Invalid} || Allocator.Error)![]u32 {
        var out: std.ArrayList(u32) = .empty;
        while (self.startsDigit()) {
            try out.append(a, try self.int());
            if (!self.eat(',')) break;
        }
        return out.toOwnedSlice(a);
    }

    /// Text up to one of `stops`.
    fn textTo(self: *CxReader, stops: []const u8) []const u8 {
        const start = self.pos;
        while (self.peek()) |c| {
            if (std.mem.indexOfScalar(u8, stops, c) != null) break;
            self.pos += 1;
        }
        return self.text[start..self.pos];
    }

    /// Skips a field this reader does not use: up to a comma outside
    /// parentheses and `$...$` that is not followed by a digit.
    fn skipField(self: *CxReader) void {
        var depth: usize = 0;
        var in_label = false;
        while (self.peek()) |c| : (self.pos += 1) {
            switch (c) {
                '(' => if (!in_label) {
                    depth += 1;
                },
                ')' => if (!in_label and depth > 0) {
                    depth -= 1;
                },
                '$' => in_label = !in_label,
                ',' => if (depth == 0 and !in_label) {
                    const next = if (self.pos + 1 < self.text.len) self.text[self.pos + 1] else 0;
                    if (!std.ascii.isDigit(next)) {
                        self.pos += 1;
                        return;
                    }
                },
                else => {},
            }
        }
    }
};

/// Reads the `LN:`, `m:` and `Sg:` fields of a CXSMILES block onto `mol`'s
/// numbering.
/// The ring-closure bonds of the SMILES, in the order they are made;
/// owned by the caller.
fn ringClosures(allocator: Allocator, smiles: []const u8, dialect: @import("smiles_parser.zig").Dialect) Allocator.Error![]BondIdx {
    var list: std.ArrayList(BondIdx) = .empty;
    errdefer list.deinit(allocator);
    var m = @import("smiles_parser.zig").parseRawOptions(allocator, smiles, .{ .dialect = dialect, .ring_closures = &list }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return list.toOwnedSlice(allocator),
    };
    m.deinit();
    return list.toOwnedSlice(allocator);
}

/// `closures`: the ring-closure bonds (`ringClosures`, freed here). The
/// crossing bonds of an `Sg:` field are numbered as RDKit numbers the bonds
/// of a molecule read from SMILES: the other bonds in order, then the
/// ring-closure bonds.
fn cxFeatures(allocator: Allocator, mol: *const Mol, block: []const u8, closures: []BondIdx) (error{Invalid} || Allocator.Error)!molfile.Features {
    defer allocator.free(closures);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const n_atoms = mol.numAtoms();
    var vars: std.ArrayList(molfile.VariableBond) = .empty;
    var links: std.ArrayList(molfile.LinkNode) = .empty;
    var srus: std.ArrayList(molfile.Sru) = .empty;
    var n_sgroups: i32 = 0;

    var r: CxReader = .{ .text = std.mem.trim(u8, block, "|") };
    while (r.pos < r.text.len) {
        const rest = r.text[r.pos..];
        if (std.mem.startsWith(u8, rest, "LN:")) {
            r.pos += 3;
            while (r.startsDigit()) {
                const atom = try r.int();
                if (!r.eat(':')) return error.Invalid;
                const min = try r.int();
                if (!r.eat('.')) return error.Invalid;
                const max = try r.int();
                var nbrs: [2]u32 = undefined;
                if (r.eat('.')) {
                    nbrs[0] = try r.int();
                    if (!r.eat('.')) return error.Invalid;
                    nbrs[1] = try r.int();
                } else {
                    if (atom >= n_atoms or mol.degree(atom) != 2) return error.Invalid;
                    for (mol.bondsOf(atom), 0..) |b, k| nbrs[k] = mol.bonds.items[b].other(atom);
                }
                _ = r.eat(',');
                if (atom >= n_atoms or nbrs[0] >= n_atoms or nbrs[1] >= n_atoms) continue;
                const bonds = try a.alloc([2]AtomIdx, 2);
                bonds[0] = .{ atom, nbrs[0] };
                bonds[1] = .{ atom, nbrs[1] };
                try links.append(a, .{ .min = min, .max = max, .bonds = bonds });
            }
        } else if (std.mem.startsWith(u8, rest, "m:")) {
            r.pos += 2;
            while (r.startsDigit()) {
                const atom = try r.int();
                if (atom < n_atoms and mol.degree(atom) != 1) return error.Invalid;
                if (!r.eat(':')) return error.Invalid;
                var others: std.ArrayList(AtomIdx) = .empty;
                while (r.startsDigit()) {
                    const o = try r.int();
                    if (o < n_atoms) try others.append(a, o);
                    _ = r.eat('.');
                }
                _ = r.eat(',');
                if (atom >= n_atoms) continue;
                try vars.append(a, .{ .bond = mol.bondsOf(atom)[0], .endpoints = others.items });
            }
        } else if (std.mem.startsWith(u8, rest, "Sg:")) {
            r.pos += 3;
            n_sgroups += 1;
            const type_code = r.textTo(":");
            if (!r.eat(':')) return error.Invalid;
            const atoms_in = try r.intList(a);
            var label: []const u8 = "";
            var connect_text: []const u8 = "";
            var head: []u32 = &.{};
            var tail: []u32 = &.{};
            if (r.eat(':')) {
                label = r.textTo(":|,");
                if (r.eat(':')) {
                    connect_text = r.textTo(":|,");
                    if (r.eat(':')) {
                        head = try r.intList(a);
                        if (r.eat(':')) {
                            tail = try r.intList(a);
                            _ = r.eat(':');
                        }
                    }
                }
            }
            if (r.peek() == ',') r.pos += 1;
            if (!std.mem.eql(u8, type_code, "n")) continue;
            var atoms: std.ArrayList(AtomIdx) = .empty;
            for (atoms_in) |x| if (x < n_atoms) try atoms.append(a, x);
            if (atoms.items.len == 0) continue;
            for (head) |*x| x.* = try rdkitBond(a, mol, closures, x.*);
            for (tail) |*x| x.* = try rdkitBond(a, mol, closures, x.*);
            const flipped = std.mem.indexOf(u8, connect_text, "&#44;f") != null or std.mem.indexOf(u8, connect_text, ",f") != null;
            const connect: molfile.SruConnect = if (std.mem.startsWith(u8, connect_text, "hh"))
                .head_to_head
            else if (std.mem.startsWith(u8, connect_text, "ht"))
                .head_to_tail
            else
                .other;
            if (head.len == 0 and tail.len == 0) {
                // RDKit's setupUnmarkedPolymerSGroup.
                var hl: std.ArrayList(u32) = .empty;
                var tl: std.ArrayList(u32) = .empty;
                const first = atoms.items[0];
                for (mol.bondsOf(first)) |b| {
                    const nbr = mol.bonds.items[b].other(first);
                    if (std.mem.indexOfScalar(AtomIdx, atoms.items, nbr) != null) continue;
                    if (atoms.items.len > 1 or hl.items.len == 0) {
                        try hl.append(a, b);
                    } else if (tl.items.len == 0) {
                        try tl.append(a, b);
                    }
                }
                if (atoms.items.len > 1) {
                    const last = atoms.items[atoms.items.len - 1];
                    for (mol.bondsOf(last)) |b| {
                        const nbr = mol.bonds.items[b].other(last);
                        if (std.mem.indexOfScalar(AtomIdx, atoms.items, nbr) == null) try tl.append(a, b);
                    }
                }
                head = hl.items;
                tail = tl.items;
            }
            if (head.len == 0 and tail.len == 0) continue;
            const bonds = try a.alloc(BondIdx, head.len + tail.len);
            @memcpy(bonds[0..head.len], head);
            @memcpy(bonds[head.len..], tail);
            const n_pairs = @min(head.len, tail.len);
            const xbcorr = try a.alloc(BondIdx, 2 * n_pairs);
            for (0..n_pairs) |i| {
                xbcorr[2 * i] = head[i];
                xbcorr[2 * i + 1] = if (flipped) tail[tail.len - i - 1] else tail[i];
            }
            try srus.append(a, .{ .number = n_sgroups, .atoms = atoms.items, .bonds = bonds, .xbcorr = xbcorr, .connect = connect, .label = @constCast(label) });
        } else {
            r.skipField();
        }
    }

    // Copy out of the arena into what `Features.deinit` frees.
    var out: molfile.Features = .{};
    errdefer out.deinit(allocator);
    out.variable_bonds = try allocator.alloc(molfile.VariableBond, vars.items.len);
    for (out.variable_bonds) |*v| v.* = .{ .bond = 0, .endpoints = &.{} };
    for (vars.items, out.variable_bonds) |v, *o| o.* = .{ .bond = v.bond, .endpoints = try allocator.dupe(AtomIdx, v.endpoints) };
    out.link_nodes = try allocator.alloc(molfile.LinkNode, links.items.len);
    for (out.link_nodes) |*l| l.* = .{ .min = 0, .max = 0, .bonds = &.{} };
    for (links.items, out.link_nodes) |l, *o| o.* = .{ .min = l.min, .max = l.max, .bonds = try allocator.dupe([2]AtomIdx, l.bonds) };
    out.sru = try allocator.alloc(molfile.Sru, srus.items.len);
    for (out.sru) |*s| s.* = .{ .number = 0, .atoms = &.{}, .bonds = &.{}, .xbcorr = &.{}, .connect = .other, .label = &.{} };
    for (srus.items, out.sru) |s, *o| o.* = .{
        .number = s.number,
        .atoms = try allocator.dupe(AtomIdx, s.atoms),
        .bonds = try allocator.dupe(BondIdx, s.bonds),
        .xbcorr = try allocator.dupe(BondIdx, s.xbcorr),
        .connect = s.connect,
        .label = try allocator.dupe(u8, s.label),
    };
    return out;
}

/// Bond `index` in RDKit's numbering of a molecule read from SMILES (see
/// `cxFeatures`) as a bond of `mol`.
fn rdkitBond(a: Allocator, mol: *const Mol, closures: []const BondIdx, index: u32) (error{Invalid} || Allocator.Error)!BondIdx {
    const n = mol.numBonds();
    if (index >= n) return error.Invalid;
    const ordinary = n - @as(u32, @intCast(closures.len));
    if (index >= ordinary) return closures[index - ordinary];
    const is_closure = try a.alloc(bool, n);
    defer a.free(is_closure);
    @memset(is_closure, false);
    for (closures) |c| is_closure[c] = true;
    var k: u32 = 0;
    for (is_closure, 0..) |c, bi| {
        if (c) continue;
        if (k == index) return @intCast(bi);
        k += 1;
    }
    return error.Invalid;
}

pub const Result = struct {
    allocator: Allocator,
    mols: []Mol,
    /// Molecules that could not be sanitized.
    failed: usize,

    pub fn deinit(self: *Result) void {
        for (self.mols) |*m| m.deinit();
        self.allocator.free(self.mols);
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// A small mutable graph: the enumeration works on these, in an arena.

const none: u32 = std.math.maxInt(u32);

const WAtom = struct {
    atom: Atom,
    /// The atom's index in the file; copies carry their original's.
    orig: u32,
    // Markers of the repeat unit operation (RDKit's atom properties).
    head: u32 = none,
    tail: u32 = none,
    head_head: bool = false,
    head_frame: []const u32 = &.{},
    tail_frame: []const u32 = &.{},
    poly: bool = false,
    /// Link node tag: the original index plus one.
    tag: u32 = 0,
    /// The slots (see `WBond`) of the crossing bonds that `head` and
    /// `tail` stand for.
    head_slot: u32 = none,
    tail_slot: u32 = none,
};

/// A bond. `sa` and `sb` are its slots at `a` and at `b`: the bond of the
/// parent molecule it stands for at that atom (its index), `h_slot` when it
/// took the place of a hydrogen, `none` when not known. Copies keep them;
/// they let `toMol` re-express the parent's stereo marks.
const WBond = struct {
    a: u32,
    b: u32,
    order: BondOrder,
    sa: u32 = none,
    sb: u32 = none,
    /// Dropped by `compact`.
    gone: bool = false,

    fn slotAt(self: WBond, atom: u32) u32 {
        return if (atom == self.a) self.sa else self.sb;
    }
};

/// The slot of a bond that took the place of a hydrogen.
const h_slot: u32 = none - 1;

const WMol = struct {
    atoms: std.ArrayList(WAtom) = .empty,
    bonds: std.ArrayList(WBond) = .empty,

    fn clone(self: *const WMol, a: Allocator) Allocator.Error!WMol {
        return .{
            .atoms = try self.atoms.clone(a),
            .bonds = try self.bonds.clone(a),
        };
    }

    fn bondBetween(self: *const WMol, x: u32, y: u32) ?usize {
        for (self.bonds.items, 0..) |b, i| {
            if (b.gone) continue;
            if ((b.a == x and b.b == y) or (b.a == y and b.b == x)) return i;
        }
        return null;
    }

    /// A new bond; `sx` and `sy` its slots at `x` and `y`.
    fn addBond(self: *WMol, a: Allocator, x: u32, y: u32, order: BondOrder, sx: u32, sy: u32) Allocator.Error!void {
        try self.bonds.append(a, .{ .a = x, .b = y, .order = order, .sa = sx, .sb = sy });
    }

    /// The slot at `x` of its bond to `y`.
    fn slotOf(self: *const WMol, x: u32, y: u32) u32 {
        const bi = self.bondBetween(x, y) orelse return none;
        return self.bonds.items[bi].slotAt(x);
    }

    /// The other atoms of the bonds of `x`, in bond order.
    fn neighbors(self: *const WMol, a: Allocator, x: u32) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        for (self.bonds.items) |b| {
            if (b.gone) continue;
            if (b.a == x) try out.append(a, b.b) else if (b.b == x) try out.append(a, b.a);
        }
        return out.items;
    }

    /// `insertMol`: appends a copy of `other`.
    fn insert(self: *WMol, a: Allocator, other: *const WMol) Allocator.Error!void {
        const off: u32 = @intCast(self.atoms.items.len);
        try self.atoms.appendSlice(a, other.atoms.items);
        for (other.bonds.items) |b| {
            if (b.gone) continue;
            try self.bonds.append(a, .{ .a = b.a + off, .b = b.b + off, .order = b.order, .sa = b.sa, .sb = b.sb });
        }
    }

    /// The molecule without the atoms flagged in `doomed`; also the atoms'
    /// new indices.
    fn without(self: *const WMol, a: Allocator, doomed: []const bool) Allocator.Error!WMol {
        var out: WMol = .{};
        const map = try a.alloc(u32, self.atoms.items.len);
        for (self.atoms.items, 0..) |atom, i| {
            if (doomed[i]) {
                map[i] = none;
                continue;
            }
            map[i] = @intCast(out.atoms.items.len);
            try out.atoms.append(a, atom);
        }
        for (self.bonds.items) |b| {
            if (b.gone or map[b.a] == none or map[b.b] == none) continue;
            try out.bonds.append(a, .{ .a = map[b.a], .b = map[b.b], .order = b.order, .sa = b.sa, .sb = b.sb });
        }
        return out;
    }

    fn indexOfOrig(self: *const WMol, orig: u32) ?u32 {
        for (self.atoms.items, 0..) |atom, i| {
            if (atom.orig == orig) return @intCast(i);
        }
        return null;
    }
};

const LinkSpec = struct {
    min: u32,
    max: u32,
    /// (atom, neighbour) pairs, original indices.
    bonds: []const [2]u32,
};

const SruSpec = struct {
    atoms: []const u32,
    /// Crossing bonds as atom pairs (original indices).
    bonds: []const [2]u32,
    xbcorr: []const [2]u32,
    connect: molfile.SruConnect,
    label: []const u8,
};

/// A bond that can attach to several atoms: `atom` is the substituent that
/// moves, `dummy` the atom that stood for the attachment point (both
/// original indices).
const VariationPoint = struct { atom: u32, dummy: u32, endpoints: []const u32 };

/// A molecule on its way through the operations.
const Model = struct {
    g: WMol,
    vars: []const VariationPoint,
    links: []const LinkSpec,
    srus: []const SruSpec,
};

/// Enumerates the molecules of `raw`; see the module documentation.
pub fn enumerate(allocator: Allocator, raw: *const molfile.Raw, options: Options, diag: ?*Diagnostic) Error!Result {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ctx: Context = .{ .a = a, .max = if (options.max_per_operation == 0) 1000 else options.max_per_operation, .diag = diag };

    // The parent as RDKit's reader leaves it: stereo from the drawing,
    // sanitized (aromatic, the hydrogens of aromatic heteroatoms explicit),
    // the atoms and their numbering kept. A parent that does not sanitize
    // is used as written, without stereo.
    var base = try raw.mol.clone(allocator);
    defer base.deinit();
    builder.perceive(allocator, &base, .{ .remove_hs = false, .wedges = raw.wedges }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            // The copy first: `base` must stay valid for its `defer` when
            // the copy fails.
            const fresh = try raw.mol.clone(allocator);
            base.deinit();
            base = fresh;
            base.clearCoords();
            for (base.atoms.items) |*at| {
                at.chiral_tag = .none;
                at.nontet = .none;
            }
            for (base.bonds.items) |*b| {
                b.stereo = .none;
                b.dir = .none;
                b.atrop = .none;
            }
            base.clearStereoGroups();
        },
    };
    std.debug.assert(base.numAtoms() == raw.mol.numAtoms());

    const model = try ctx.fromRaw(&base, raw.features);
    var round: std.ArrayList(Model) = .empty;
    try round.append(a, model);
    var found = false;
    const ops = [_]*const fn (*Context, Model, *std.ArrayList(Model)) Error!bool{ &positionVariation, &repeatUnits, &linkNodes };
    for (ops) |op| {
        var next: std.ArrayList(Model) = .empty;
        for (round.items) |m| {
            if (try op(&ctx, m, &next)) found = true;
        }
        round = next;
    }
    var mols: std.ArrayList(Mol) = .empty;
    errdefer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
    }
    var failed: usize = 0;
    if (found) {
        for (round.items) |m| {
            var mol = try toMol(allocator, &ctx, m.g, &base);
            builder.perceive(allocator, &mol, .{}) catch |err| switch (err) {
                error.OutOfMemory => {
                    mol.deinit();
                    return error.OutOfMemory;
                },
                else => {
                    mol.deinit();
                    failed += 1;
                    continue;
                },
            };
            errdefer mol.deinit();
            try mols.append(allocator, mol);
        }
    }
    return .{ .allocator = allocator, .mols = try mols.toOwnedSlice(allocator), .failed = failed };
}

const Context = struct {
    a: Allocator,
    max: usize,
    diag: ?*Diagnostic,

    fn fail(self: *Context, message: []const u8) Error {
        if (self.diag) |d| d.message = message;
        return error.CannotEnumerate;
    }

    fn fromRaw(self: *Context, base: *const Mol, features: molfile.Features) Error!Model {
        const a = self.a;
        var g: WMol = .{};
        for (base.atoms.items, 0..) |atom, i| try g.atoms.append(a, .{ .atom = atom, .orig = @intCast(i) });
        for (base.bonds.items, 0..) |b, i| {
            const slot: u32 = @intCast(i);
            try g.bonds.append(a, .{ .a = b.begin, .b = b.end, .order = b.order, .sa = slot, .sb = slot });
        }
        const raw = struct { mol: *const Mol, features: molfile.Features }{ .mol = base, .features = features };

        const links = try a.alloc(LinkSpec, raw.features.link_nodes.len);
        for (raw.features.link_nodes, links) |l, *out| {
            if (l.min < 1 or l.max < l.min) return self.fail("bad counts in LINKNODE");
            out.* = .{ .min = l.min, .max = l.max, .bonds = try a.dupe([2]u32, l.bonds) };
        }
        const srus = try a.alloc(SruSpec, raw.features.sru.len);
        for (raw.features.sru, srus) |s, *out| {
            const bonds = try a.alloc([2]u32, s.bonds.len);
            for (s.bonds, bonds) |bi, *p| p.* = .{ raw.mol.bonds.items[bi].begin, raw.mol.bonds.items[bi].end };
            const xb = try a.alloc([2]u32, s.xbcorr.len);
            for (s.xbcorr, xb) |bi, *p| p.* = .{ raw.mol.bonds.items[bi].begin, raw.mol.bonds.items[bi].end };
            out.* = .{ .atoms = try a.dupe(u32, s.atoms), .bonds = bonds, .xbcorr = xb, .connect = s.connect, .label = try a.dupe(u8, s.label) };
        }
        const vars = try a.alloc(VariationPoint, raw.features.variable_bonds.len);
        for (raw.features.variable_bonds, vars) |vb, *p| {
            const b = raw.mol.bonds.items[vb.bond];
            // RDKit moves the begin atom unless it is a dummy; then the end
            // atom (even if that is a dummy too).
            const begin_dummy = raw.mol.atoms.items[b.begin].atomic_num == 0;
            p.* = .{
                .atom = if (begin_dummy) b.end else b.begin,
                .dummy = if (begin_dummy) b.begin else b.end,
                .endpoints = try a.dupe(u32, vb.endpoints),
            };
        }
        return .{ .g = g, .vars = vars, .links = links, .srus = srus };
    }
};

/// Choices of one operation: the index of each point, the first slowest,
/// cut off at `max` combinations (`getVariations`).
fn variations(a: Allocator, counts: []const usize, max: usize) Allocator.Error![][]usize {
    var out: std.ArrayList([]usize) = .empty;
    if (counts.len == 0) return out.items;
    for (counts) |c| if (c == 0) return out.items;
    const which = try a.alloc(usize, counts.len);
    @memset(which, 0);
    while (out.items.len < max) {
        try out.append(a, try a.dupe(usize, which));
        var level = counts.len;
        while (level > 0) {
            level -= 1;
            which[level] += 1;
            if (which[level] < counts[level]) break;
            which[level] = 0;
        } else break;
    }
    return out.items;
}

// ---------------------------------------------------------------------------
// Position variation

fn positionVariation(ctx: *Context, model: Model, out: *std.ArrayList(Model)) Error!bool {
    const a = ctx.a;
    const points = model.vars;
    if (points.len == 0) {
        try out.append(a, model);
        return false;
    }
    const counts = try a.alloc(usize, points.len);
    for (points, counts) |p, *c| c.* = p.endpoints.len;
    const choices = try variations(a, counts, ctx.max);
    for (choices) |which| {
        var g = try model.g.clone(a);
        for (points, which) |p, k| {
            const x = model.g.indexOfOrig(p.atom) orelse return ctx.fail("variation point atom not found");
            const y = model.g.indexOfOrig(p.endpoints[k]) orelse return ctx.fail("bad variation point index");
            if (g.bondBetween(x, y) != null) continue;
            // The new bond takes the place of the bond to the dummy at the
            // substituent and of a hydrogen at the ring atom.
            const d = model.g.indexOfOrig(p.dummy);
            const sx = if (d) |di| model.g.slotOf(x, di) else none;
            try g.addBond(a, x, y, .single, sx, h_slot);
            try takeHydrogen(&g, model.g, y, p.endpoints);
        }
        const doomed = try a.alloc(bool, g.atoms.items.len);
        @memset(doomed, false);
        for (points) |p| {
            if (model.g.indexOfOrig(p.dummy)) |d| doomed[d] = true;
        }
        try out.append(a, .{ .g = try g.without(a, doomed), .vars = &.{}, .links = model.links, .srus = model.srus });
    }
    return choices.len > 0;
}

/// An aromatic heteroatom that gains the substituent gives up its
/// hydrogen; one without (the `n` of an imidazole) takes it from another
/// aromatic heteroatom among the endpoints, the tautomer the substituent
/// fixes. RDKit (github #4381) clears the hydrogens of every aromatic
/// heteroatom among the endpoints in every product, so that the products
/// with the substituent elsewhere (a pyrrole substituted on carbon) do not
/// sanitize; zchem leaves those alone.
fn takeHydrogen(g: *WMol, parent: WMol, y: u32, endpoints: []const u32) Allocator.Error!void {
    const ya = &g.atoms.items[y].atom;
    if (!ya.is_aromatic or ya.atomic_num == 6) return;
    if (ya.explicit_hs > 0) {
        ya.explicit_hs = 0;
        return;
    }
    for (endpoints) |e| {
        const ei = parent.indexOfOrig(e) orelse continue;
        if (ei == y) continue;
        const ea = &g.atoms.items[ei].atom;
        if (!ea.is_aromatic or ea.atomic_num == 6 or ea.explicit_hs == 0) continue;
        if (!sameRing(parent, ei, y)) continue;
        ea.explicit_hs = 0;
        return;
    }
}

/// Whether `x` and `y` are joined by a path of aromatic bonds (systems of
/// more than 64 atoms are not followed).
fn sameRing(g: WMol, x: u32, y: u32) bool {
    var seen: [64]u32 = undefined;
    var stack: [64]u32 = undefined;
    var n_seen: usize = 1;
    var n_stack: usize = 1;
    seen[0] = x;
    stack[0] = x;
    while (n_stack > 0) {
        n_stack -= 1;
        const cur = stack[n_stack];
        if (cur == y) return true;
        for (g.bonds.items) |b| {
            if (b.gone or b.order != .aromatic) continue;
            const nb = if (b.a == cur) b.b else if (b.b == cur) b.a else continue;
            if (std.mem.indexOfScalar(u32, seen[0..n_seen], nb) != null) continue;
            if (n_seen == seen.len) return false;
            seen[n_seen] = nb;
            n_seen += 1;
            stack[n_stack] = nb;
            n_stack += 1;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Repeat units

const Marks = struct {
    // Per original atom of the repeat group tags, kept on the working graph.
};

fn tagAtoms(g: *WMol, a: Allocator, bond: [2]u32, sg: []const bool, index: u32, head: bool, connect: molfile.SruConnect) Error!void {
    // `head`: this bond tags the head (`headmarker`, frame `tailmarker_frame`),
    // else the tail.
    var inner: u32 = undefined;
    var frame: u32 = undefined;
    if (sg[bond[0]]) {
        inner = bond[0];
        frame = bond[1];
    } else if (sg[bond[1]]) {
        inner = bond[1];
        frame = bond[0];
    } else return error.CannotEnumerate;
    const slot = g.slotOf(inner, frame);
    const atom = &g.atoms.items[inner];
    if (head) {
        atom.head = index;
        atom.head_slot = slot;
    } else {
        atom.tail = index;
        atom.tail_slot = slot;
    }
    if (connect == .head_to_head) atom.head_head = true;
    const fa = &g.atoms.items[frame];
    const old = if (head) fa.tail_frame else fa.head_frame;
    const grown = try a.alloc(u32, old.len + 1);
    @memcpy(grown[0..old.len], old);
    grown[old.len] = index;
    if (head) fa.tail_frame = grown else fa.head_frame = grown;
}

/// `parse_repeat_counts`: the first count and one more than the last.
fn repeatCounts(label: []const u8) [2]usize {
    const default: [2]usize = .{ 0, 4 };
    if (label.len == 0) return default;
    var i: usize = 0;
    while (i < label.len and std.ascii.isDigit(label[i])) i += 1;
    if (i == 0) return default;
    // A count that does not fit is the largest one (`max_atoms` then
    // decides).
    const first = std.fmt.parseInt(usize, label[0..i], 10) catch |err| switch (err) {
        error.Overflow => std.math.maxInt(usize),
        error.InvalidCharacter => return default,
    };
    if (i == label.len) return .{ 0, first +| 1 };
    if (label[i] != '-') return default;
    const rest = label[i + 1 ..];
    if (rest.len == 0) return default;
    for (rest) |c| if (!std.ascii.isDigit(c)) return default;
    const last = std.fmt.parseInt(usize, rest, 10) catch |err| switch (err) {
        error.Overflow => std.math.maxInt(usize),
        error.InvalidCharacter => return default,
    };
    if (last < first) return default;
    return .{ first, last +| 1 };
}

fn repeatUnits(ctx: *Context, model: Model, out: *std.ArrayList(Model)) Error!bool {
    const a = ctx.a;
    var specs: std.ArrayList(SruSpec) = .empty;
    for (model.srus) |s| {
        if (s.connect == .other) continue;
        try specs.append(a, s);
    }
    if (specs.items.len == 0) {
        try out.append(a, model);
        return false;
    }
    if (model.links.len > 0) return ctx.fail("cannot enumerate molecules which include both SRUs and LINKNODEs");

    const n = model.g.atoms.items.len;
    var g = try model.g.clone(a);
    const in_sru = try a.alloc(bool, n);
    @memset(in_sru, false);
    var sg_sets: std.ArrayList([]bool) = .empty;
    const mins = try a.alloc(usize, specs.items.len);
    const counts = try a.alloc(usize, specs.items.len);

    for (specs.items, 0..) |s, si| {
        const range = repeatCounts(s.label);
        mins[si] = range[0];
        counts[si] = range[1] - range[0];
        const set = try a.alloc(bool, n);
        @memset(set, false);
        for (s.atoms) |oa| {
            const idx = model.g.indexOfOrig(oa) orelse return ctx.fail("S-group atom not found");
            if (in_sru[idx]) return ctx.fail("cannot enumerate overlapping SRU groups");
            set[idx] = true;
            in_sru[idx] = true;
        }
        try sg_sets.append(a, set);
        const index: u32 = @intCast(si + 1);
        const bonds = try a.alloc([2]u32, s.bonds.len);
        for (s.bonds, bonds) |b, *p| {
            p.* = .{ model.g.indexOfOrig(b[0]) orelse return ctx.fail("S-group bond not found"), model.g.indexOfOrig(b[1]) orelse return ctx.fail("S-group bond not found") };
            if (!set[p[0]] and !set[p[1]]) return ctx.fail("neither atom in an SRU bond is in the polymer");
        }
        // The same bond as head and tail would join a unit to itself
        // (RDKit: a self-bond precondition violation).
        for (bonds, 0..) |x, k| {
            for (bonds[k + 1 ..]) |y| {
                if ((x[0] == y[0] and x[1] == y[1]) or (x[0] == y[1] and x[1] == y[0])) return ctx.fail("an SRU's crossing bonds must be different bonds");
            }
        }
        if (bonds.len == 2) {
            try tagAtoms(&g, a, bonds[0], set, index, true, s.connect);
            try tagAtoms(&g, a, bonds[1], set, index, false, s.connect);
        } else if (bonds.len == 4) {
            // The correspondence of the crossing bonds, or their order.
            var xb: [4][2]u32 = undefined;
            if (s.xbcorr.len == 4) {
                for (s.xbcorr, 0..) |b, k| xb[k] = .{ model.g.indexOfOrig(b[0]) orelse return ctx.fail("S-group bond not found"), model.g.indexOfOrig(b[1]) orelse return ctx.fail("S-group bond not found") };
            } else {
                xb = .{ bonds[0], bonds[2], bonds[1], bonds[3] };
            }
            const ladder: u32 = 100000;
            try tagAtoms(&g, a, xb[0], set, index, true, s.connect);
            try tagAtoms(&g, a, xb[2], set, index + ladder, true, s.connect);
            try tagAtoms(&g, a, xb[1], set, index, false, s.connect);
            try tagAtoms(&g, a, xb[3], set, index + ladder, false, s.connect);
        } else return ctx.fail("can only handle SRUs with two or four bonds");
    }

    // The frame: everything outside the repeat units; the repeats: each
    // unit on its own, its atoms marked as polymer.
    const frame = try g.without(a, in_sru);
    const repeats = try a.alloc(WMol, specs.items.len);
    for (sg_sets.items, repeats) |set, *r| {
        const not_in = try a.alloc(bool, n);
        for (set, not_in) |s, *x| x.* = !s;
        r.* = try g.without(a, not_in);
        for (r.atoms.items) |*at| at.poly = true;
    }
    // The largest molecule `variations` can choose, before building any.
    {
        var size: usize = frame.atoms.items.len;
        for (mins, counts, repeats) |m, c, r| {
            if (c == 0) continue;
            const units = m +| (@min(c, ctx.max) - 1);
            size +|= units *| r.atoms.items.len;
        }
        if (size > max_atoms) return ctx.fail(too_many_atoms);
    }

    const choices = try variations(a, counts, ctx.max);
    for (choices) |which| {
        var res: WMol = .{};
        try res.insert(a, &frame);
        var head_map: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
        var tail_map: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
        try constructMaps(ctx, &res, &head_map, &tail_map);
        for (which, 0..) |w, si| {
            var filling: WMol = .{};
            var it: usize = 0;
            while (it < mins[si] + w) : (it += 1) {
                const orig_count: u32 = @intCast(filling.atoms.items.len);
                try filling.insert(a, &repeats[si]);
                if (it % 2 == 1) flipHeadHead(&filling, orig_count);
                if (it > 0) try connectRepeatAtoms(ctx, &filling, orig_count);
            }
            const n_orig: u32 = @intCast(res.atoms.items.len);
            try res.insert(a, &filling);
            try connectToFrame(a, &res, n_orig, &head_map, &tail_map);
        }
        // Dangling heads and tails that fit.
        var keys = head_map.iterator();
        while (keys.next()) |e| {
            if (tail_map.get(e.key_ptr.*)) |t| try res.addBond(a, e.value_ptr.*, t, .single, none, none);
        }
        try out.append(a, .{ .g = res, .vars = &.{}, .links = model.links, .srus = &.{} });
    }
    return choices.len > 0;
}

fn constructMaps(ctx: *Context, mol: *WMol, head_map: *std.AutoArrayHashMapUnmanaged(u32, u32), tail_map: *std.AutoArrayHashMapUnmanaged(u32, u32)) Error!void {
    for (mol.atoms.items, 0..) |atom, i| {
        for (atom.head_frame) |v| {
            const gop = try head_map.getOrPut(ctx.a, v);
            if (gop.found_existing) return ctx.fail("SRU group present with multiple head atoms with the same index");
            gop.value_ptr.* = @intCast(i);
        }
        for (atom.tail_frame) |v| {
            const gop = try tail_map.getOrPut(ctx.a, v);
            if (gop.found_existing) return ctx.fail("SRU group present with multiple tail atoms with the same index");
            gop.value_ptr.* = @intCast(i);
        }
    }
}

fn flipHeadHead(mol: *WMol, from: u32) void {
    for (mol.atoms.items[from..]) |*atom| {
        if (!atom.head_head) continue;
        if (atom.head != none) {
            atom.tail = atom.head;
            atom.tail_slot = atom.head_slot;
            atom.head = none;
        } else if (atom.tail != none) {
            atom.head = atom.tail;
            atom.head_slot = atom.tail_slot;
            atom.tail = none;
        }
        if (atom.head_frame.len > 0) {
            atom.tail_frame = atom.head_frame;
            atom.head_frame = &.{};
        } else if (atom.tail_frame.len > 0) {
            atom.head_frame = atom.tail_frame;
            atom.tail_frame = &.{};
        }
    }
}

/// `connectRepeatAtomsAndRemoveExtras`: the tails of the units before
/// `from` meet the heads of the unit just added.
fn connectRepeatAtoms(ctx: *Context, mol: *WMol, from: u32) Error!void {
    const a = ctx.a;
    const n = mol.atoms.items.len;
    const doomed = try a.alloc(bool, n);
    @memset(doomed, false);
    var i: u32 = 0;
    while (i < from) : (i += 1) {
        const tail = mol.atoms.items[i].tail;
        if (tail == none) continue;
        var connected = false;
        var j: u32 = from;
        while (j < n) : (j += 1) {
            if (mol.atoms.items[j].head != tail) continue;
            connected = true;
            mol.atoms.items[j].head = none;
            for (try mol.neighbors(a, j)) |nb| {
                if (!mol.atoms.items[nb].poly) doomed[nb] = true;
            }
            try mol.addBond(a, i, j, .single, mol.atoms.items[i].tail_slot, mol.atoms.items[j].head_slot);
            break;
        }
        if (!connected) return ctx.fail("no head found for tail");
        mol.atoms.items[i].tail = none;
        for (try mol.neighbors(a, i)) |nb| {
            if (!mol.atoms.items[nb].poly) doomed[nb] = true;
        }
    }
    var any = false;
    for (doomed) |d| any = any or d;
    if (any) mol.* = try mol.without(a, doomed);
}

/// `connectRepeatToFrame`.
fn connectToFrame(a: Allocator, mol: *WMol, n_orig: u32, head_map: *std.AutoArrayHashMapUnmanaged(u32, u32), tail_map: *std.AutoArrayHashMapUnmanaged(u32, u32)) Allocator.Error!void {
    var i: u32 = n_orig;
    while (i < mol.atoms.items.len) : (i += 1) {
        var atom = &mol.atoms.items[i];
        if (atom.head != none) {
            if (tail_map.get(atom.head)) |t| {
                try mol.addBond(a, i, t, .single, atom.head_slot, none);
                atom = &mol.atoms.items[i];
                _ = tail_map.orderedRemove(atom.head);
                atom.head = none;
            }
        }
        if (atom.tail != none) {
            if (head_map.get(atom.tail)) |h| {
                try mol.addBond(a, i, h, .single, atom.tail_slot, none);
                atom = &mol.atoms.items[i];
                _ = head_map.orderedRemove(atom.tail);
                atom.tail = none;
            }
        }
        for (atom.head_frame) |v| try head_map.put(a, v, i);
        atom.head_frame = &.{};
        for (atom.tail_frame) |v| try tail_map.put(a, v, i);
        atom.tail_frame = &.{};
    }
}

// ---------------------------------------------------------------------------
// Link nodes

fn linkNodes(ctx: *Context, model: Model, out: *std.ArrayList(Model)) Error!bool {
    const a = ctx.a;
    if (model.links.len == 0) {
        try out.append(a, model);
        return false;
    }
    const n = model.g.atoms.items.len;
    // One fragment only.
    {
        const seen = try a.alloc(bool, n);
        @memset(seen, false);
        var stack: std.ArrayList(u32) = .empty;
        if (n > 0) {
            try stack.append(a, 0);
            seen[0] = true;
        }
        var count: usize = 0;
        while (stack.pop()) |x| {
            count += 1;
            for (try model.g.neighbors(a, x)) |y| {
                if (!seen[y]) {
                    seen[y] = true;
                    try stack.append(a, y);
                }
            }
        }
        if (count != n) return ctx.fail("LINKNODE enumeration only supported for molecules with a single fragment");
    }
    const counts = try a.alloc(usize, model.links.len);
    for (model.links, counts) |l, *c| {
        if (l.bonds.len != 2) return ctx.fail("only link nodes with 2 bonds are currently supported");
        if (l.bonds[0][0] != l.bonds[1][0]) return ctx.fail("bonds don't start at the same atom for LINKNODE");
        c.* = @as(usize, l.max - l.min) + 1;
    }
    var tagged = try model.g.clone(a);
    for (tagged.atoms.items) |*atom| atom.tag = atom.orig + 1;

    const choices = try variations(a, counts, ctx.max);
    for (choices) |which| {
        var g = try tagged.clone(a);
        for (model.links, which) |l, w| {
            const reps = l.min + @as(u32, @intCast(w));
            try applyLink(ctx, &g, l, reps);
        }
        try out.append(a, .{ .g = g, .vars = &.{}, .links = &.{}, .srus = &.{} });
    }
    return choices.len > 0;
}

/// RDKit's reaction `[x:101]-[v:100]-[y:102]>>[*:101]-[*:100]-...-[*:102]`,
/// the atoms found by their tags; the first match.
fn applyLink(ctx: *Context, g: *WMol, l: LinkSpec, reps: u32) Error!void {
    const a = ctx.a;
    const tag_v = l.bonds[0][0] + 1;
    const tag_x = l.bonds[0][1] + 1;
    const tag_y = l.bonds[1][1] + 1;
    var found: ?[3]u32 = null;
    search: for (g.atoms.items, 0..) |ax, xi| {
        if (ax.tag != tag_x) continue;
        const x: u32 = @intCast(xi);
        for (try g.neighbors(a, x)) |v| {
            if (g.atoms.items[v].tag != tag_v) continue;
            for (try g.neighbors(a, v)) |y| {
                if (y == x or g.atoms.items[y].tag != tag_y) continue;
                found = .{ x, v, y };
                break :search;
            }
        }
    }
    const m = found orelse return ctx.fail("no products from reaction");
    const x = m[0];
    const v = m[1];
    const y = m[2];
    // The unmatched atoms hanging on v (not through x or y): each copy of
    // v gets a copy of them, as RDKit's reaction gives every product atom
    // that stands for v the reactant's neighbours.
    const n0 = g.atoms.items.len;
    const region = try a.alloc(bool, n0);
    @memset(region, false);
    var stack: std.ArrayList(u32) = .empty;
    try stack.append(a, v);
    while (stack.pop()) |cur| {
        for (try g.neighbors(a, cur)) |nb| {
            if (nb == x or nb == y or nb == v or region[nb]) continue;
            region[nb] = true;
            try stack.append(a, nb);
        }
    }
    var region_size: usize = 1;
    for (region) |r| region_size += @intFromBool(r);
    if (g.atoms.items.len +| (@as(usize, reps) -| 1) *| region_size > max_atoms) return ctx.fail(too_many_atoms);
    const old_bonds = g.bonds.items.len;
    // Each copy of v stands for v: its bond towards x for v's bond to x,
    // its bond towards y for v's bond to y.
    const sx = g.slotOf(x, v);
    const sv_x = g.slotOf(v, x);
    const sv_y = g.slotOf(v, y);
    const sy = g.slotOf(y, v);

    // The bonds x-v and v-y go; the chain takes their place.
    g.bonds.items[g.bondBetween(x, v).?].gone = true;
    g.bonds.items[g.bondBetween(v, y).?].gone = true;
    var prev = x;
    var k: u32 = 0;
    while (k < reps) : (k += 1) {
        var cur = v;
        if (k > 0) {
            cur = @intCast(g.atoms.items.len);
            try g.atoms.append(a, g.atoms.items[v]);
            const map = try a.alloc(u32, n0);
            @memset(map, none);
            for (0..n0) |i| {
                if (!region[i]) continue;
                map[i] = @intCast(g.atoms.items.len);
                try g.atoms.append(a, g.atoms.items[i]);
            }
            for (0..old_bonds) |bi| {
                const b = g.bonds.items[bi];
                if (b.gone) continue;
                const ma = if (b.a == v) cur else map[b.a];
                const mb = if (b.b == v) cur else map[b.b];
                if (ma == none or mb == none) continue;
                if (b.a != v and !region[b.a]) continue;
                if (b.b != v and !region[b.b]) continue;
                try g.bonds.append(a, .{ .a = ma, .b = mb, .order = b.order, .sa = b.sa, .sb = b.sb });
            }
        }
        try g.addBond(a, prev, cur, .single, if (prev == x) sx else sv_y, sv_x);
        prev = cur;
    }
    try g.addBond(a, prev, y, .single, if (prev == x) sx else sv_y, sy);
}

// ---------------------------------------------------------------------------

/// The working graph as a molecule, before perception, with the parent's
/// stereo re-expressed (`carryStereo`).
fn toMol(allocator: Allocator, ctx: *Context, g: WMol, base: *const Mol) Error!Mol {
    var m = Mol.init(allocator);
    errdefer m.deinit();
    for (g.atoms.items) |wa| {
        var atom = wa.atom;
        atom.chiral_tag = .none;
        atom.explicit_valence = -1;
        atom.implicit_hs = -1;
        _ = try m.addAtom(atom);
    }
    // The product bond of each working bond.
    const index = try ctx.a.alloc(u32, g.bonds.items.len);
    for (g.bonds.items, index) |b, *out| {
        out.* = none;
        if (b.gone) continue;
        // Repeat units whose crossing bonds meet at one frame atom (RDKit:
        // a self-bond precondition violation).
        if (b.a == b.b) return ctx.fail("an enumerated molecule would bond an atom to itself");
        const bi = try m.addBond(b.a, b.b, b.order);
        m.bonds.items[bi].is_aromatic = b.order == .aromatic;
        out.* = bi;
    }
    try carryStereo(ctx.a, &m, g, index, base);
    return m;
}

/// The slots of the bonds of product atom `p` in its bond list order, with
/// an unknown slot filled in when it is the only one and the parent atom
/// has exactly one slot left over (the crossing bonds of repeat units at
/// frame atoms). Null when they cannot be told.
fn productSlots(a: Allocator, m: *const Mol, g: WMol, bond_of: []const u32, base: *const Mol, p: AtomIdx) Allocator.Error!?[]u32 {
    const orig = g.atoms.items[p].orig;
    const bonds = m.bondsOf(p);
    const slots = try a.alloc(u32, bonds.len);
    var unknown: ?usize = null;
    for (bonds, slots, 0..) |pb, *slot, k| {
        const wi = std.mem.indexOfScalar(u32, bond_of, pb).?;
        slot.* = g.bonds.items[wi].slotAt(p);
        if (slot.* == none) {
            if (unknown != null) return null;
            unknown = k;
        }
    }
    if (unknown) |k| {
        var missing: ?u32 = null;
        for (base.bondsOf(orig)) |rb| {
            if (std.mem.indexOfScalar(u32, slots, rb) != null) continue;
            if (missing != null) return null;
            missing = rb;
        }
        slots[k] = missing orelse return null;
    }
    return slots;
}

/// Gives the product the parent's stereo where it can be carried: a
/// tetrahedral mark when every neighbour of the atom (hydrogens included)
/// stands for one of the parent atom's, re-expressed for the new bond
/// list; a cis/trans mark when both ends still have a neighbour standing
/// for the reference or for the other substituent; enhanced stereo groups
/// with the atoms that kept their marks (every copy of an atom in the
/// group of its original). Marks that cannot be carried are dropped, as
/// are atropisomer marks and allene axes.
fn carryStereo(a: Allocator, m: *Mol, g: WMol, bond_of: []const u32, base: *const Mol) Error!void {
    var has_stereo = base.stereo_groups.items.len > 0;
    for (base.atoms.items) |at| has_stereo = has_stereo or at.chiral_tag != .none;
    for (base.bonds.items) |b| has_stereo = has_stereo or b.stereo != .none;
    if (!has_stereo) return;
    // Hydrogen counts of the product as perception will see them.
    valence.update(m, false, null) catch return;

    for (0..m.numAtoms()) |i| {
        const p: AtomIdx = @intCast(i);
        const orig = g.atoms.items[p].orig;
        const parent = base.atoms.items[orig];
        if (parent.chiral_tag == .none) continue;
        const h_parent = parent.totalHs();
        const h_product = m.atoms.items[p].totalHs();
        if (base.degree(orig) + h_parent < 3 or h_parent > 1 or h_product > 1) continue;
        const slots = (try productSlots(a, m, g, bond_of, base, p)) orelse continue;
        var want: std.ArrayList(u32) = .empty;
        try want.appendSlice(a, base.bondsOf(orig));
        if (h_parent == 1) try want.append(a, h_slot);
        var got: std.ArrayList(u32) = .empty;
        try got.appendSlice(a, slots);
        if (h_product == 1) try got.append(a, h_slot);
        if (!samePermutation(want.items, got.items)) continue;
        const odd = @import("reaction_io.zig").permutationOdd(want.items, got.items);
        m.atoms.items[p].chiral_tag = if (odd) parent.chiral_tag.flipped() else parent.chiral_tag;
    }

    for (g.bonds.items, bond_of) |wb, pbi| {
        if (wb.gone or wb.sa != wb.sb or wb.sa >= base.numBonds()) continue;
        const rb = base.bonds.items[wb.sa];
        if (rb.stereo == .none) continue;
        // The product ends standing for the parent's begin and end.
        const pb = m.bonds.items[pbi];
        const begin_first = g.atoms.items[pb.begin].orig == rb.begin;
        const ends: [2]AtomIdx = if (begin_first) .{ pb.begin, pb.end } else .{ pb.end, pb.begin };
        const parent_ends: [2]AtomIdx = .{ rb.begin, rb.end };
        var refs: [2]AtomIdx = undefined;
        var flip = false;
        var ok = true;
        for (0..2) |k| {
            if (try referenceIn(a, m, g, bond_of, base, wb.sa, parent_ends[k], rb.stereo_atoms[k], ends[k], pbi)) |found| {
                refs[k] = found.atom;
                flip = flip != found.flipped;
            } else ok = false;
        }
        if (!ok) continue;
        const out = &m.bonds.items[pbi];
        // `refs` follow the parent's begin and end; `stereo_atoms` follow
        // the product's.
        out.stereo_atoms = if (begin_first) refs else .{ refs[1], refs[0] };
        out.stereo = if (flip) (if (rb.stereo == .cis) .trans else .cis) else rb.stereo;
    }

    for (base.stereo_groups.items) |grp| {
        var members: std.ArrayList(AtomIdx) = .empty;
        for (g.atoms.items, 0..) |wa, i| {
            if (m.atoms.items[i].chiral_tag == .none) continue;
            if (std.mem.indexOfScalar(AtomIdx, grp.atoms, wa.orig) != null) try members.append(a, @intCast(i));
        }
        if (members.items.len > 0) try m.addStereoGroup(grp.kind, grp.id, members.items);
    }
}

const Reference = struct { atom: AtomIdx, flipped: bool };

/// The product neighbour of `end` (standing for parent atom `parent_end` of
/// the double bond `double`) that stands for the reference `ref`, or else
/// for the other substituent (`flipped`).
fn referenceIn(a: Allocator, m: *const Mol, g: WMol, bond_of: []const u32, base: *const Mol, double: u32, parent_end: AtomIdx, ref: AtomIdx, end: AtomIdx, product_double: u32) Allocator.Error!?Reference {
    const ref_bond = base.bondBetween(parent_end, ref) orelse return null;
    var other_bond: ?u32 = null;
    for (base.bondsOf(parent_end)) |rb| {
        if (rb != double and rb != ref_bond) other_bond = rb;
    }
    const slots = (try productSlots(a, m, g, bond_of, base, end)) orelse return null;
    var other: ?AtomIdx = null;
    for (m.bondsOf(end), slots) |pb, slot| {
        if (pb == product_double) continue;
        if (slot == ref_bond) return .{ .atom = m.neighbor(end, pb), .flipped = false };
        if (other_bond != null and slot == other_bond.?) other = m.neighbor(end, pb);
    }
    if (other) |o| return .{ .atom = o, .flipped = true };
    return null;
}

/// Whether `x` and `y` hold the same elements, each once.
fn samePermutation(x: []const u32, y: []const u32) bool {
    if (x.len != y.len) return false;
    for (x, 0..) |v, i| {
        if (std.mem.indexOfScalar(u32, x[i + 1 ..], v) != null) return false;
        if (std.mem.indexOfScalar(u32, y, v) == null) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn enumerateText(text: []const u8, options: Options) ![][]u8 {
    var raw = try molfile.parseRaw(testing.allocator, text, null);
    defer raw.deinit();
    var result = try enumerate(testing.allocator, &raw, options, null);
    defer result.deinit();
    const list = try testing.allocator.alloc([]u8, result.mols.len);
    var n: usize = 0;
    errdefer {
        for (list[0..n]) |s| testing.allocator.free(s);
        testing.allocator.free(list);
    }
    for (result.mols) |*m| {
        list[n] = try root.writeSmiles(testing.allocator, m, .{});
        n += 1;
    }
    return list;
}

fn freeList(list: [][]u8) void {
    for (list) |s| testing.allocator.free(s);
    testing.allocator.free(list);
}

/// The canonical form of each SMILES, sorted.
fn expectSmiles(want: []const []const u8, got: []const []u8) !void {
    try testing.expectEqual(want.len, got.len);
    const canon = try testing.allocator.alloc([]u8, want.len);
    defer freeList(canon);
    var n: usize = 0;
    errdefer for (canon[0..n]) |s| testing.allocator.free(s);
    for (want, canon) |w, *c| {
        var m = try root.parseSmiles(testing.allocator, w, .{});
        defer m.deinit();
        c.* = try root.writeSmiles(testing.allocator, &m, .{});
        n += 1;
    }
    const sorted = try testing.allocator.dupe([]u8, got);
    defer testing.allocator.free(sorted);
    const lt = struct {
        fn f(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.f;
    std.mem.sort([]u8, canon, {}, lt);
    std.mem.sort([]u8, sorted, {}, lt);
    for (canon, sorted) |w, g| try testing.expectEqualStrings(w, g);
}

const position_variation =
    \\
    \\  Mrv2007 06232015292D
    \\
    \\  0  0  0     0  0            999 V3000
    \\M  V30 BEGIN CTAB
    \\M  V30 COUNTS 9 8 0 0 0
    \\M  V30 BEGIN ATOM
    \\M  V30 1 C -1.7083 2.415 0 0
    \\M  V30 2 C -3.042 1.645 0 0
    \\M  V30 3 C -3.042 0.105 0 0
    \\M  V30 4 N -1.7083 -0.665 0 0
    \\M  V30 5 C -0.3747 0.105 0 0
    \\M  V30 6 C -0.3747 1.645 0 0
    \\M  V30 7 * -0.8192 1.3883 0 0
    \\M  V30 8 O -0.8192 3.6983 0 0
    \\M  V30 9 C 0.5145 4.4683 0 0
    \\M  V30 END ATOM
    \\M  V30 BEGIN BOND
    \\M  V30 1 1 1 2
    \\M  V30 2 2 2 3
    \\M  V30 3 1 3 4
    \\M  V30 4 2 4 5
    \\M  V30 5 1 5 6
    \\M  V30 6 2 1 6
    \\M  V30 7 1 7 8 ENDPTS=(3 1 5 6) ATTACH=ANY
    \\M  V30 8 1 8 9
    \\M  V30 END BOND
    \\M  V30 END CTAB
    \\M  END
    \\
;

test "position variation" {
    const list = try enumerateText(position_variation, .{});
    defer freeList(list);
    try expectSmiles(&.{ "COc1ccncc1", "COc1ccccn1", "COc1cccnc1" }, list);

    // The limit cuts the product.
    const one = try enumerateText(position_variation, .{ .max_per_operation = 2 });
    defer freeList(one);
    try testing.expectEqual(@as(usize, 2), one.len);
}

test "link node" {
    const text =
        \\one linknode
        \\  Mrv2007 06222005102D
        \\
        \\  0  0  0     0  0            999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 6 6 0 0 0
        \\M  V30 BEGIN ATOM
        \\M  V30 1 C 8.25 12.1847 0 0
        \\M  V30 2 C 6.9164 12.9547 0 0
        \\M  V30 3 C 6.9164 14.4947 0 0
        \\M  V30 4 C 9.5836 14.4947 0 0
        \\M  V30 5 C 9.5836 12.9547 0 0
        \\M  V30 6 O 8.25 10.6447 0 0
        \\M  V30 END ATOM
        \\M  V30 BEGIN BOND
        \\M  V30 1 1 1 2
        \\M  V30 2 1 2 3
        \\M  V30 3 1 4 5
        \\M  V30 4 1 1 5
        \\M  V30 5 1 3 4
        \\M  V30 6 1 1 6
        \\M  V30 END BOND
        \\M  V30 LINKNODE 1 4 2 1 2 1 5
        \\M  V30 END CTAB
        \\M  END
        \\
    ;
    const list = try enumerateText(text, .{});
    defer freeList(list);
    // Every copy of the carbon keeps its hydroxyl.
    try expectSmiles(&.{ "OC1CCCC1", "OC1CCCCC1O", "OC1CCCCC(O)C1O", "OC1CCCCC(O)C(O)C1O" }, list);
}

test "repeat unit" {
    const text =
        \\
        \\  Mrv2007 06232015292D
        \\
        \\  0  0  0     0  0            999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 4 3 1 0 0
        \\M  V30 BEGIN ATOM
        \\M  V30 1 O 0 0 0 0
        \\M  V30 2 C 1 0 0 0
        \\M  V30 3 C 2 0 0 0
        \\M  V30 4 N 3 0 0 0
        \\M  V30 END ATOM
        \\M  V30 BEGIN BOND
        \\M  V30 1 1 1 2
        \\M  V30 2 1 2 3
        \\M  V30 3 1 3 4
        \\M  V30 END BOND
        \\M  V30 BEGIN SGROUP
        \\M  V30 1 SRU 0 ATOMS=(2 2 3) XBONDS=(2 1 3) CONNECT=HT LABEL="1-3"
        \\M  V30 END SGROUP
        \\M  V30 END CTAB
        \\M  END
        \\
    ;
    const list = try enumerateText(text, .{});
    defer freeList(list);
    try expectSmiles(&.{ "OCCN", "OCCCCN", "OCCCCCCN" }, list);

    // No features, no molecules.
    const plain = try enumerateText(
        \\
        \\  Mrv2007 06232015292D
        \\
        \\  0  0  0     0  0            999 V3000
        \\M  V30 BEGIN CTAB
        \\M  V30 COUNTS 1 0 0 0 0
        \\M  V30 BEGIN ATOM
        \\M  V30 1 C 0 0 0 0
        \\M  V30 END ATOM
        \\M  V30 END CTAB
        \\M  END
        \\
    , .{});
    defer freeList(plain);
    try testing.expectEqual(@as(usize, 0), plain.len);
}

fn enumerateCx(text: []const u8) ![][]u8 {
    var raw = try rawFromCxsmiles(testing.allocator, text, .{});
    defer raw.deinit();
    var result = try enumerate(testing.allocator, &raw, .{}, null);
    defer result.deinit();
    const list = try testing.allocator.alloc([]u8, result.mols.len);
    var n: usize = 0;
    errdefer {
        for (list[0..n]) |s| testing.allocator.free(s);
        testing.allocator.free(list);
    }
    for (result.mols) |*m| {
        list[n] = try root.writeSmiles(testing.allocator, m, .{});
        n += 1;
    }
    return list;
}

// Cases of RDKit's `enumerator_catch.cpp` and `cxsmiles_test.cpp`.
test "CXSMILES link nodes" {
    const list = try enumerateCx("COC1=NNC(*)=C1 |LN:1:1.3|");
    defer freeList(list);
    try expectSmiles(&.{ "COC1=NNC(*)=C1", "COOC1=NNC(*)=C1", "COOOC1=NNC(*)=C1" }, list);
    const outer = try enumerateCx("OC(F)C |LN:1:1.2.0.3|");
    defer freeList(outer);
    try expectSmiles(&.{ "OC(F)C", "OC(F)C(F)C" }, outer);
}

test "CXSMILES position variation" {
    const list = try enumerateCx("CO*.C1=CC=NC=C1 |m:2:3.5.4|");
    defer freeList(list);
    try expectSmiles(&.{ "COc1ccncc1", "COc1ccccn1", "COc1cccnc1" }, list);
}

test "CXSMILES repeat units" {
    const ht = try enumerateCx("*-CO-* |$star_e;;;star_e$,Sg:n:2,1::ht|");
    defer freeList(ht);
    try expectSmiles(&.{ "**", "*CO*", "*COCO*", "*COCOCO*" }, ht);
    const counted = try enumerateCx("FCN(CC)-* |Sg:n:2,5:2-3:ht|");
    defer freeList(counted);
    try testing.expectEqual(@as(usize, 2), counted.len);
    const marked = try enumerateCx("*-CC(-*)N(-*)C-* |$star_e;;;star_e;;star_e;;star_e$,Sg:n:6,1,2,4::ht:4,2:0,6|");
    defer freeList(marked);
    try testing.expect(marked.len > 0);
}

test "stereo of the parent" {
    // RDKit gives the products with the repeat unit the inverted centre:
    // its bond to the unit moves to the end of the bond list.
    const sru = try enumerateCx("C[C@@H](CN)C(=O)O |Sg:n:2:1-2:ht|");
    defer freeList(sru);
    try expectSmiles(&.{ "C[C@@H](CN)C(=O)O", "C[C@@H](CCN)C(=O)O" }, sru);
    // Every copy of a link node keeps its mark (RDKit drops it on the
    // copies between the first and the last).
    const link = try enumerateCx("C[C@H](O)CC |LN:1:1.3.0.3|");
    defer freeList(link);
    try expectSmiles(&.{ "CC[C@H](C)O", "CC[C@@H](O)[C@H](C)O", "CC[C@@H](O)[C@@H](O)[C@H](C)O" }, link);
    // Cis/trans marks stay (RDKit loses them).
    const double = try enumerateCx("C/C=C/CC |Sg:n:3:1-2:ht|");
    defer freeList(double);
    try expectSmiles(&.{ "C/C=C/CC", "C/C=C/CCC" }, double);
    // Stereo groups follow their atoms.
    var raw = try rawFromCxsmiles(testing.allocator, "C[C@H](O)CC[C@@H](C)O |o1:1,5,LN:3:1.2|", .{});
    defer raw.deinit();
    var result = try enumerate(testing.allocator, &raw, .{}, null);
    defer result.deinit();
    try testing.expectEqual(@as(usize, 2), result.mols.len);
    for (result.mols) |*m| {
        try testing.expectEqual(@as(usize, 1), m.stereo_groups.items.len);
        try testing.expectEqual(@as(usize, 2), m.stereo_groups.items[0].atoms.len);
    }
}

test "position variation on aromatic nitrogen" {
    // github #4381: the substituent takes the hydrogen's place, on either
    // nitrogen of an imidazole.
    const imidazole = try enumerateCx("c1cnc[nH]1.*C |m:5:4.2|");
    defer freeList(imidazole);
    try expectSmiles(&.{ "Cn1ccnc1", "Cn1ccnc1" }, imidazole);
    // A pyrrole substituted on carbon keeps its NH (RDKit's products do
    // not sanitize).
    const pyrrole = try enumerateCx("c1ccc[nH]1.*C |m:5:4.3|");
    defer freeList(pyrrole);
    try expectSmiles(&.{ "Cn1cccc1", "Cc1ccc[nH]1" }, pyrrole);
}

test "V2000 link nodes and repeat units" {
    const link =
        \\
        \\  Mrv2007 06222015182D
        \\
        \\  5  5  0  0  0  0            999 V2000
        \\   -1.7411    6.5723    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\   -2.4085    6.0874    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\   -2.1536    5.3028    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\   -1.3286    5.3028    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\   -1.0736    6.0874    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\  1  2  1  0  0  0  0
        \\  2  3  1  0  0  0  0
        \\  3  4  1  0  0  0  0
        \\  4  5  1  0  0  0  0
        \\  1  5  1  0  0  0  0
        \\M  LIN  2   1   3   2   5   4   4   3   5
        \\M  END
        \\
    ;
    // Atom 1 once to three times, atom 4 once to four times.
    const rings = try enumerateText(link, .{});
    defer freeList(rings);
    try expectSmiles(&.{
        "C1CCCC1",   "C1CCCCC1",   "C1CCCCCC1",   "C1CCCCCCC1",
        "C1CCCCC1",  "C1CCCCCC1",  "C1CCCCCCC1",  "C1CCCCCCCC1",
        "C1CCCCCC1", "C1CCCCCCC1", "C1CCCCCCCC1", "C1CCCCCCCCC1",
    }, rings);

    const sru =
        \\
        \\  ACCLDraw04231813242D
        \\
        \\  4  3  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    3.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
        \\  1  2  1  0  0  0  0
        \\  2  3  1  0  0  0  0
        \\  3  4  1  0  0  0  0
        \\M  STY  1   1 SRU
        \\M  SCN  1   1 HT
        \\M  SAL   1  2   2   3
        \\M  SBL   1  2   1   3
        \\M  SMT   1 1-3
        \\M  END
        \\
    ;
    const chains = try enumerateText(sru, .{});
    defer freeList(chains);
    try expectSmiles(&.{ "OCCN", "OCCCCN", "OCCCCCCN" }, chains);
}

fn rewriteCx(text: []const u8, canonical: bool) ![]u8 {
    var read = try parseSmilesWithFeatures(testing.allocator, text, .{});
    defer read.deinit();
    return root.writeSmiles(testing.allocator, &read.mol, .{ .cx = true, .canonical = canonical, .cx_fields = .{ .features = &read.features } });
}

test "CXSMILES link nodes, position variation and repeat units written" {
    const cases = [_][2][]const u8{
        .{ "OC(F)C |LN:1:1.2.0.3|", "OC(F)C |LN:1:1.2.0.3|" },
        .{ "C1CCCC1 |LN:0:1.3|", "C1CCCC1 |LN:0:1.3|" },
        .{ "CO*.C1=CC=NC=C1 |m:2:3.5.4|", "CO*.c1ccncc1 |m:2:3.5.4|" },
        // The crossing bonds are written out.
        .{ "*-CO-* |$star_e;;;star_e$,Sg:n:2,1::ht|", "*CO* |$star_e;;;star_e$,Sg:n:2,1::ht:2:0:|" },
        .{ "*-CC(-*)N(-*)C-* |$star_e;;;star_e;;star_e;;star_e$,Sg:n:6,1,2,4::ht:4,2:0,6|", "*CC(*)N(*)C* |$star_e;;;star_e;;star_e;;star_e$,Sg:n:6,1,2,4::ht:4,2:0,6:|" },
        // RDKit's order: link nodes before stereo groups, repeat units after.
        .{ "C[C@H](O)CC[C@@H](C)O |o1:1,5,LN:3:1.2|", "C[C@H](O)CC[C@@H](C)O |LN:3:1.2,o1:1,5|" },
        .{ "FCN(CC)-* |Sg:n:2,5:2-3:ht|", "FCN(CC)* |Sg:n:2,5:2-3:ht:1:2:|" },
    };
    for (cases) |c| {
        const out = try rewriteCx(c[0], false);
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(c[1], out);
    }
    // Canonical order: the same molecules come out of the enumeration.
    for (cases) |c| {
        const out = try rewriteCx(c[0], true);
        defer testing.allocator.free(out);
        const before = try enumerateCx(c[0]);
        defer freeList(before);
        const after = try enumerateCx(out);
        defer freeList(after);

        try expectSmiles(before, after);
    }
}

fn expectCannotEnumerate(text: []const u8, message: []const u8) !void {
    var raw = try rawFromCxsmiles(testing.allocator, text, .{});
    defer raw.deinit();
    var diag: Diagnostic = .{};
    try testing.expectError(error.CannotEnumerate, enumerate(testing.allocator, &raw, .{}, &diag));
    try testing.expectEqualStrings(message, diag.message);
}

test "malformed link nodes and repeat units are errors" {
    // RDKit 2026.09.2 raises "bad counts in LINKNODE" for each of these.
    try expectCannotEnumerate("OCN |LN:1:3.1|", "bad counts in LINKNODE");
    try expectCannotEnumerate("OCN |LN:1:0.4294967295|", "bad counts in LINKNODE");
    try expectCannotEnumerate("OCN |LN:1:0.0|", "bad counts in LINKNODE");
    try expectCannotEnumerate("OCN |LN:1:0.2|", "bad counts in LINKNODE");
    // RDKit: a self-bond precondition violation.
    try expectCannotEnumerate("*CC* |Sg:n:1,2:3:ht:0:0|", "an SRU's crossing bonds must be different bonds");
    // Too large to build (RDKit tries).
    try expectCannotEnumerate("*CC* |Sg:n:1,2:1000000-1000000:ht|", too_many_atoms);
    try expectCannotEnumerate("*CC* |Sg:n:1,2:20000-20000:ht|", too_many_atoms);
    try expectCannotEnumerate("OCN |LN:1:20000.20000|", too_many_atoms);
    // Each copy of the link node brings its two methyls.
    try expectCannotEnumerate("OC(C)(C)N |LN:1:4000.4000.0.4|", too_many_atoms);
    // The largest count `max_per_operation` lets through is what counts
    // (with the default 1000, RDKit too gives 1000 molecules here).
    var raw = try rawFromCxsmiles(testing.allocator, "*CC* |Sg:n:1,2:1-18446744073709551615:ht|", .{});
    defer raw.deinit();
    var result = try enumerate(testing.allocator, &raw, .{ .max_per_operation = 3 }, null);
    defer result.deinit();
    try testing.expectEqual(@as(usize, 3), result.mols.len);
    const last = try root.writeSmiles(testing.allocator, &result.mols[2], .{});
    defer testing.allocator.free(last);
    try testing.expectEqualStrings("*CCCCCC*", last);
}

fn enumerateOrOutOfMemory(allocator: Allocator, raw: *const molfile.Raw) !void {
    var result = try enumerate(allocator, raw, .{}, null);
    result.deinit();
}

test "running out of memory with a parent that does not sanitize" {
    // Aromatic bonds outside a ring: the parent is used as written. Its
    // second copy failing used to free the first one twice.
    var raw = try molfile.parseRaw(testing.allocator,
        \\
        \\  x
        \\
        \\  3  2  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    3.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\  1  2  4  0
        \\  2  3  4  0
        \\M  END
        \\
    , null);
    defer raw.deinit();
    try testing.checkAllAllocationFailures(testing.allocator, enumerateOrOutOfMemory, .{&raw});
}
