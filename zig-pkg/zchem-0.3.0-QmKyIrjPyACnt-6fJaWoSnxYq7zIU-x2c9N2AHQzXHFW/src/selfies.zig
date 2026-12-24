//! SELFIES (Krenn et al., Mach. Learn.: Sci. Technol. 1, 045024, 2020):
//! a string representation of molecules in which every string is a valid
//! molecule. A port of the `selfies` package 2.2.0
//! (`aspuru-guzik-group/selfies`, Apache-2.0) with its default semantic
//! constraints.
//!
//! A SELFIES string is a sequence of symbols in brackets. An atom symbol
//! (`[C]`, `[=N]`, `[#C]`, `[C@@H1]`, `[13CH1-1]`) carries the bond to the
//! previous atom; `[BranchL]` and `[RingL]` (with `=`, `#` or, for rings,
//! two stereo bond characters) are followed by L symbols that spell a
//! number in base 16 over `index_alphabet`: the length of the branch, or how
//! far back the ring closes. While decoding, each atom has a bonding
//! capacity (`bondingCapacity`); a bond that does not fit is made smaller, a
//! branch or ring with no room left is skipped, so no string can describe
//! an impossible valence.
//!
//! The encoder and decoder work as the package does, on SMILES text:
//! `decodeToSmiles` gives the SMILES the package's decoder gives, symbol
//! for symbol, and `encodeSmiles` the SELFIES the package's encoder gives for
//! the same Kekule SMILES. `encode` and `decode` add the molecule: canonical
//! Kekule SMILES written by zchem, and zchem's reader. The package
//! kekulizes aromatic SMILES itself; this port does not, so `encodeSmiles`
//! refuses aromatic input (`encode` never gives it any).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;

pub const Error = error{
    OutOfMemory,
    /// A symbol the grammar does not know, or a `[` without `]`.
    InvalidSelfies,
    /// SMILES the encoder cannot read (see `encodeSmiles`).
    InvalidSmiles,
    /// Aromatic atoms or bonds in the input of `encodeSmiles`.
    NotKekulized,
    /// An atom has more bonds than its bonding capacity allows, so no
    /// SELFIES string describes the molecule.
    ViolatesConstraints,
};

/// Where and why a conversion failed.
pub const Diagnostic = struct {
    /// Position in the input text.
    pos: usize = 0,
    message: []const u8 = "",
};

fn fail(diag: ?*Diagnostic, err: Error, pos: usize, message: []const u8) Error {
    if (diag) |d| d.* = .{ .pos = pos, .message = message };
    return err;
}

/// The symbols that spell numbers, digit 0 to 15 (`INDEX_ALPHABET`).
pub const index_alphabet = [_][]const u8{
    "[C]",       "[Ring1]",    "[Ring2]",    "[Branch1]", "[=Branch1]", "[#Branch1]",
    "[Branch2]", "[=Branch2]", "[#Branch2]", "[O]",       "[N]",        "[=N]",
    "[=C]",      "[#C]",       "[S]",        "[P]",
};

fn indexCode(symbol: ?[]const u8) usize {
    const s = symbol orelse return 0;
    for (index_alphabet, 0..) |a, i| {
        if (std.mem.eql(u8, a, s)) return i;
    }
    return 0;
}

/// The default semantic constraints: the most bonds an atom of each element
/// and charge makes (`_DEFAULT_CONSTRAINTS`); every other atom makes 8.
pub const default_constraints = [_]struct { key: []const u8, capacity: u8 }{
    .{ .key = "H", .capacity = 1 },   .{ .key = "F", .capacity = 1 },   .{ .key = "Cl", .capacity = 1 },
    .{ .key = "Br", .capacity = 1 },  .{ .key = "I", .capacity = 1 },   .{ .key = "B", .capacity = 3 },
    .{ .key = "B+1", .capacity = 2 }, .{ .key = "B-1", .capacity = 4 }, .{ .key = "O", .capacity = 2 },
    .{ .key = "O+1", .capacity = 3 }, .{ .key = "O-1", .capacity = 1 }, .{ .key = "N", .capacity = 3 },
    .{ .key = "N+1", .capacity = 4 }, .{ .key = "N-1", .capacity = 2 }, .{ .key = "C", .capacity = 4 },
    .{ .key = "C+1", .capacity = 3 }, .{ .key = "C-1", .capacity = 3 }, .{ .key = "P", .capacity = 5 },
    .{ .key = "P+1", .capacity = 4 }, .{ .key = "P-1", .capacity = 6 }, .{ .key = "S", .capacity = 6 },
    .{ .key = "S+1", .capacity = 5 }, .{ .key = "S-1", .capacity = 5 },
};
const default_capacity = 8;

/// Bonding capacity of an atom of `element` with `charge` under the default
/// constraints (`get_bonding_capacity`).
pub fn bondingCapacity(element: []const u8, charge: i64) u32 {
    var buf: [32]u8 = undefined;
    const key = if (charge == 0) element else std.fmt.bufPrint(&buf, "{s}{s}{d}", .{ element, if (charge > 0) "+" else "-", @abs(charge) }) catch return default_capacity;
    for (default_constraints) |c| {
        if (std.mem.eql(u8, c.key, key)) return c.capacity;
    }
    return default_capacity;
}

/// The element symbols the package knows (`ELEMENTS`).
const elements = [_][]const u8{
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
    "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Fl", "Lv", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr",
};
const organic_subset = [_][]const u8{ "B", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I" };
const aromatic_subset = [_][]const u8{ "b", "al", "c", "si", "n", "p", "as", "o", "s", "se", "te" };

fn inList(list: []const []const u8, s: []const u8) bool {
    for (list) |e| {
        if (std.mem.eql(u8, e, s)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Symbols

/// Splits a SELFIES string into its symbols (`split_selfies`): from each `[`
/// to the next `]`, and `.` between fragments. Text before the first `[` is
/// skipped. The slices point into `text`.
pub const TokenIterator = struct {
    text: []const u8,
    pos: ?usize,
    pending_dot: bool = false,

    pub fn init(text: []const u8) TokenIterator {
        return .{ .text = text, .pos = std.mem.indexOfScalar(u8, text, '[') };
    }

    /// The next symbol, null at the end, `error.InvalidSelfies` for a `[`
    /// without `]`.
    pub fn next(self: *TokenIterator) error{InvalidSelfies}!?[]const u8 {
        if (self.pending_dot) {
            self.pending_dot = false;
            return ".";
        }
        const left = self.pos orelse return null;
        if (left >= self.text.len) return null;
        const right = std.mem.indexOfScalarPos(u8, self.text, left + 1, ']') orelse return error.InvalidSelfies;
        const symbol = self.text[left .. right + 1];
        var after = right + 1;
        if (after < self.text.len and self.text[after] == '.') {
            self.pending_dot = true;
            after += 1;
        }
        self.pos = after;
        return symbol;
    }
};

/// The symbols of `text` as a list; the slices point into `text`.
pub fn splitTokens(allocator: Allocator, text: []const u8) Error![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(allocator);
    var it = TokenIterator.init(text);
    while (it.next() catch return error.InvalidSelfies) |s| try list.append(allocator, s);
    return list.toOwnedSlice(allocator);
}

/// Number of symbols (`len_selfies`): brackets plus dots.
pub fn lenTokens(text: []const u8) usize {
    return std.mem.count(u8, text, "[") + std.mem.count(u8, text, ".");
}

/// The symbols that occur in `strings`, without `.`, sorted
/// (`get_alphabet_from_selfies`). The slices point into the input.
pub fn alphabetFrom(allocator: Allocator, strings: []const []const u8) Error![][]const u8 {
    var set: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer set.deinit(allocator);
    for (strings) |s| {
        var it = TokenIterator.init(s);
        while (it.next() catch return error.InvalidSelfies) |sym| {
            if (!std.mem.eql(u8, sym, ".")) try set.put(allocator, sym, {});
        }
    }
    const out = try allocator.dupe([]const u8, set.keys());
    sortStrings(out);
    return out;
}

fn sortStrings(list: [][]const u8) void {
    std.mem.sort([]const u8, list, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
}

/// The symbols the default constraints cover (`get_semantic_robust_alphabet`):
/// every constrained atom with each bond its capacity allows, the branch
/// and ring symbols, and the index alphabet. Sorted; the caller owns the
/// list and its strings.
pub fn semanticRobustAlphabet(allocator: Allocator) Allocator.Error![][]u8 {
    var set: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer set.deinit(allocator);
    var owned: std.ArrayList([]u8) = .empty;
    errdefer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }
    const add = struct {
        fn f(a: Allocator, s: *std.StringArrayHashMapUnmanaged(void), o: *std.ArrayList([]u8), text: []u8) Allocator.Error!void {
            if (s.contains(text)) {
                a.free(text);
                return;
            }
            try o.append(a, text);
            try s.put(a, text, {});
        }
    }.f;
    const bonds = [_]struct { char: []const u8, order: u8 }{ .{ .char = "", .order = 1 }, .{ .char = "=", .order = 2 }, .{ .char = "#", .order = 3 } };
    for (default_constraints) |c| {
        for (bonds) |b| {
            if (b.order > c.capacity) continue;
            try add(allocator, &set, &owned, try std.fmt.allocPrint(allocator, "[{s}{s}]", .{ b.char, c.key }));
        }
    }
    for (1..4) |i| {
        for ([_][]const u8{ "Ring", "=Ring", "Branch", "=Branch", "#Branch" }) |kind| {
            try add(allocator, &set, &owned, try std.fmt.allocPrint(allocator, "[{s}{d}]", .{ kind, i }));
        }
    }
    for (index_alphabet) |s| try add(allocator, &set, &owned, try allocator.dupe(u8, s));
    const out = try owned.toOwnedSlice(allocator);
    std.mem.sort([]u8, out, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    return out;
}

/// The symbols spelling `index` in base 16, most significant first
/// (`get_selfies_from_index`).
fn indexSymbols(index: usize, out: *[16][]const u8) [][]const u8 {
    if (index == 0) {
        out[0] = index_alphabet[0];
        return out[0..1];
    }
    var n: usize = 0;
    var rest = index;
    while (rest != 0) : (rest /= 16) {
        out[n] = index_alphabet[rest % 16];
        n += 1;
    }
    std.mem.reverse([]const u8, out[0..n]);
    return out[0..n];
}

// ---------------------------------------------------------------------------
// Molecular graph (`mol_graph.py`)

const Chirality = enum { ccw, cw };

const GAtom = struct {
    element: []const u8,
    aromatic: bool = false,
    isotope: ?u64 = null,
    chirality: ?Chirality = null,
    h_count: ?u32 = null,
    charge: i64 = 0,

    fn capacity(self: GAtom) i64 {
        return @as(i64, bondingCapacity(self.element, self.charge)) - (self.h_count orelse 0);
    }

    fn invertChirality(self: *GAtom) void {
        if (self.chirality) |c| self.chirality = if (c == .ccw) .cw else .ccw;
    }
};

/// A bond seen from `src`. Orders are in half bonds (an aromatic bond is 3).
const DirBond = struct {
    src: u32,
    dst: u32,
    order: u8,
    /// `/` or `\`, or 0.
    stereo: u8 = 0,
    ring: bool,
};

const Graph = struct {
    a: Allocator,
    atoms: std.ArrayList(GAtom) = .empty,
    roots: std.ArrayList(u32) = .empty,
    bonds: std.ArrayList(DirBond) = .empty,
    /// Out-bonds of each atom, in order; null is a placeholder for a ring
    /// bond not yet closed.
    adj: std.ArrayList(std.ArrayList(?u32)) = .empty,
    bond_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    /// Sum of bond orders, in half bonds.
    bond_counts: std.ArrayList(i64) = .empty,
    ring_flags: std.ArrayList(bool) = .empty,

    fn key(src: u32, dst: u32) u64 {
        return (@as(u64, src) << 32) | dst;
    }

    fn addAtom(self: *Graph, atom: GAtom, root: bool) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.atoms.items.len);
        if (root) try self.roots.append(self.a, idx);
        try self.atoms.append(self.a, atom);
        try self.adj.append(self.a, .empty);
        try self.bond_counts.append(self.a, 0);
        try self.ring_flags.append(self.a, false);
        return idx;
    }

    fn hasBond(self: *const Graph, a: u32, b: u32) bool {
        return self.bond_map.contains(key(@min(a, b), @max(a, b)));
    }

    fn dirBond(self: *const Graph, src: u32, dst: u32) ?*DirBond {
        const i = self.bond_map.get(key(src, dst)) orelse return null;
        return &self.bonds.items[i];
    }

    fn addBondAt(self: *Graph, bond: DirBond, pos: ?usize) Allocator.Error!void {
        const bi: u32 = @intCast(self.bonds.items.len);
        try self.bonds.append(self.a, bond);
        try self.bond_map.put(self.a, key(bond.src, bond.dst), bi);
        const out = &self.adj.items[bond.src];
        if (pos == null or pos.? == out.items.len) {
            try out.append(self.a, bi);
        } else if (out.items[pos.?] == null) {
            out.items[pos.?] = bi;
        } else {
            try out.insert(self.a, pos.?, bi);
        }
    }

    fn addBond(self: *Graph, src: u32, dst: u32, order: u8, stereo: u8) Allocator.Error!void {
        try self.addBondAt(.{ .src = src, .dst = dst, .order = order, .stereo = stereo, .ring = false }, null);
        self.bond_counts.items[src] += order;
        self.bond_counts.items[dst] += order;
    }

    fn addPlaceholder(self: *Graph, src: u32) Allocator.Error!usize {
        try self.adj.items[src].append(self.a, null);
        return self.adj.items[src].items.len - 1;
    }

    fn addRingBond(self: *Graph, a: u32, b: u32, order: u8, a_stereo: u8, b_stereo: u8, a_pos: ?usize, b_pos: ?usize) Allocator.Error!void {
        try self.addBondAt(.{ .src = a, .dst = b, .order = order, .stereo = a_stereo, .ring = true }, a_pos);
        try self.addBondAt(.{ .src = b, .dst = a, .order = order, .stereo = b_stereo, .ring = true }, b_pos);
        self.bond_counts.items[a] += order;
        self.bond_counts.items[b] += order;
        self.ring_flags.items[a] = true;
        self.ring_flags.items[b] = true;
    }

    fn updateBondOrder(self: *Graph, a0: u32, b0: u32, new_order: u8) void {
        const a = @min(a0, b0);
        const b = @max(a0, b0);
        const ab = self.dirBond(a, b).?;
        if (ab.order == new_order) return;
        const old = ab.order;
        ab.order = new_order;
        if (ab.ring) self.dirBond(b, a).?.order = new_order;
        self.bond_counts.items[a] += @as(i64, new_order) - old;
        self.bond_counts.items[b] += @as(i64, new_order) - old;
    }

    fn outBonds(self: *const Graph, atom: u32) []const ?u32 {
        return self.adj.items[atom].items;
    }
};

// ---------------------------------------------------------------------------
// SMILES text (`smiles_utils.py`)

fn bondOrderOf(c: u8) u8 {
    return switch (c) {
        '=' => 4,
        '#' => 6,
        ':' => 3,
        else => 2,
    };
}

fn stereoOf(c: u8) u8 {
    return if (c == '/' or c == '\\') c else 0;
}

/// `smiles_to_atom`.
fn smilesToAtom(symbol: []const u8) ?GAtom {
    if (symbol[0] != '[' or symbol[symbol.len - 1] != ']' or symbol.len < 3) {
        for (organic_subset) |e| {
            if (std.mem.eql(u8, e, symbol)) return .{ .element = e };
        }
        for (aromatic_subset, 0..) |e, i| {
            _ = i;
            if (std.mem.eql(u8, e, symbol)) return .{ .element = capitalized(e) orelse return null, .aromatic = true };
        }
        return null;
    }
    const s = symbol[1 .. symbol.len - 1];
    var p: usize = 0;
    const iso_start = p;
    while (p < s.len and std.ascii.isDigit(s[p])) p += 1;
    const isotope: ?u64 = if (p > iso_start) (std.fmt.parseInt(u64, s[iso_start..p], 10) catch return null) else null;
    if (p >= s.len or !std.ascii.isAlphabetic(s[p])) return null;
    const el_start = p;
    p += 1;
    if (p < s.len and std.ascii.isLower(s[p])) p += 1;
    const el_text = s[el_start..p];
    var chir: usize = 0;
    while (p < s.len and s[p] == '@' and chir < 2) : (p += 1) chir += 1;
    var h_count: u32 = 0;
    if (p < s.len and s[p] == 'H') {
        p += 1;
        h_count = 1;
        if (p < s.len and std.ascii.isDigit(s[p])) {
            h_count = s[p] - '0';
            p += 1;
        }
    }
    var charge: i64 = 0;
    if (p < s.len and (s[p] == '+' or s[p] == '-')) {
        const sign = s[p];
        const start = p;
        p += 1;
        if (p < s.len and std.ascii.isDigit(s[p])) {
            const ds = p;
            while (p < s.len and std.ascii.isDigit(s[p])) p += 1;
            charge = std.fmt.parseInt(i64, s[ds..p], 10) catch return null;
        } else {
            while (p < s.len and s[p] == sign) p += 1;
            charge = @intCast(p - start);
        }
        if (sign == '-') charge = -charge;
    }
    if (p < s.len and s[p] == ':') {
        p += 1;
        const ds = p;
        while (p < s.len and std.ascii.isDigit(s[p])) p += 1;
        if (p == ds) return null;
    }
    if (p != s.len) return null;
    const aromatic = std.ascii.isLower(el_text[0]) and inList(&aromatic_subset, el_text);
    const element = capitalized(el_text) orelse return null;
    return .{
        .element = element,
        .aromatic = aromatic,
        .isotope = isotope,
        .chirality = switch (chir) {
            0 => null,
            1 => .ccw,
            else => .cw,
        },
        .h_count = h_count,
        .charge = charge,
    };
}

/// The element symbol from the table, with its first letter capitalized
/// and the rest lower case (Python's `str.capitalize`), or null.
fn capitalized(text: []const u8) ?[]const u8 {
    var buf: [2]u8 = undefined;
    if (text.len == 0 or text.len > 2) return null;
    buf[0] = std.ascii.toUpper(text[0]);
    if (text.len == 2) buf[1] = std.ascii.toLower(text[1]);
    for (elements) |e| {
        if (std.mem.eql(u8, e, buf[0..text.len])) return e;
    }
    return null;
}

/// `atom_to_smiles`.
fn writeAtom(a: Allocator, out: *std.ArrayList(u8), atom: GAtom, brackets: bool) Allocator.Error!void {
    if (atom.isotope == null and atom.chirality == null and atom.h_count == null and atom.charge == 0) {
        return out.appendSlice(a, atom.element);
    }
    if (brackets) try out.append(a, '[');
    if (atom.isotope) |iso| try out.print(a, "{d}", .{iso});
    try out.appendSlice(a, atom.element);
    if (atom.chirality) |c| try out.appendSlice(a, if (c == .ccw) "@" else "@@");
    const h = atom.h_count orelse 0;
    if (h != 0) {
        try out.print(a, "H{d}", .{h});
    } else if (atom.isotope == null and atom.chirality == null and atom.h_count != null and atom.charge == 0 and inList(&organic_subset, atom.element)) {
        try out.appendSlice(a, "H0");
    }
    if (atom.charge != 0) try out.print(a, "{s}{d}", .{ if (atom.charge > 0) "+" else "-", @abs(atom.charge) });
    if (brackets) try out.append(a, ']');
}

/// `bond_to_smiles`.
fn bondText(bond: DirBond) []const u8 {
    return switch (bond.order) {
        2 => switch (bond.stereo) {
            '/' => "/",
            '\\' => "\\",
            else => "",
        },
        4 => "=",
        6 => "#",
        else => "",
    };
}

const SmilesToken = struct {
    kind: enum { atom, branch, ring, dot },
    /// Position of the bond character before the symbol, if any.
    bond: ?usize,
    start: usize,
    end: usize,
};

/// `tokenize_smiles`.
fn tokenizeSmiles(a: Allocator, smiles: []const u8, diag: ?*Diagnostic) Error![]SmilesToken {
    var list: std.ArrayList(SmilesToken) = .empty;
    var i: usize = 0;
    while (i < smiles.len) {
        if (smiles[i] == '.') {
            try list.append(a, .{ .kind = .dot, .bond = null, .start = i, .end = i + 1 });
            i += 1;
            continue;
        }
        var bond: ?usize = null;
        if (std.mem.indexOfScalar(u8, "-/\\:=#", smiles[i]) != null) {
            bond = i;
            i += 1;
        }
        if (i == smiles.len) return fail(diag, error.InvalidSmiles, i - 1, "hanging bond");
        const c = smiles[i];
        var tok: SmilesToken = undefined;
        if (std.ascii.isAlphabetic(c)) {
            const two = i + 2 <= smiles.len and (std.mem.eql(u8, smiles[i .. i + 2], "Br") or std.mem.eql(u8, smiles[i .. i + 2], "Cl"));
            tok = .{ .kind = .atom, .bond = bond, .start = i, .end = if (two) i + 2 else i + 1 };
        } else if (c == '[') {
            const r = std.mem.indexOfScalarPos(u8, smiles, i + 1, ']') orelse return fail(diag, error.InvalidSmiles, i, "hanging bracket [");
            tok = .{ .kind = .atom, .bond = bond, .start = i, .end = r + 1 };
        } else if (c == '(' or c == ')') {
            if (bond) |b| return fail(diag, error.InvalidSmiles, b, "hanging bond");
            tok = .{ .kind = .branch, .bond = null, .start = i, .end = i + 1 };
        } else if (std.ascii.isDigit(c)) {
            tok = .{ .kind = .ring, .bond = bond, .start = i, .end = i + 1 };
        } else if (c == '%') {
            if (i + 3 > smiles.len or !std.ascii.isDigit(smiles[i + 1]) or !std.ascii.isDigit(smiles[i + 2])) {
                return fail(diag, error.InvalidSmiles, i, "invalid ring number");
            }
            tok = .{ .kind = .ring, .bond = bond, .start = i, .end = i + 3 };
        } else return fail(diag, error.InvalidSmiles, i, "unrecognized symbol");
        try list.append(a, tok);
        i = tok.end;
    }
    return list.items;
}

/// `smiles_to_mol`.
fn smilesToGraph(a: Allocator, smiles: []const u8, diag: ?*Diagnostic) Error!Graph {
    if (smiles.len == 0) return fail(diag, error.InvalidSmiles, 0, "empty SMILES");
    var g: Graph = .{ .a = a };
    const tokens = try tokenizeSmiles(a, smiles, diag);
    var t: usize = 0;
    while (t < tokens.len) {
        // One fragment (`_derive_mol_from_tokens`).
        var prev_stack: std.ArrayList(?u32) = .empty;
        try prev_stack.append(a, null);
        var branches: usize = 0;
        const RingOpen = struct { symbol: []const u8, tok: SmilesToken, atom: u32, pos: usize };
        var ring_log: std.ArrayList(RingOpen) = .empty;
        var chain_start = true;
        var last: ?SmilesToken = null;
        while (t < tokens.len) {
            const tok = tokens[t];
            t += 1;
            last = tok;
            const prev = prev_stack.items[prev_stack.items.len - 1];
            const symbol = smiles[tok.start..tok.end];
            switch (tok.kind) {
                .dot => break,
                .atom => {
                    const atom = smilesToAtom(symbol) orelse return fail(diag, error.InvalidSmiles, tok.start, "invalid atom symbol");
                    const idx = try g.addAtom(atom, prev == null);
                    if (prev) |p| {
                        const bc: ?u8 = if (tok.bond) |b| smiles[b] else null;
                        var order = bondOrderOf(bc orelse 0);
                        if (g.atoms.items[p].aromatic and atom.aromatic and bc == null) order = 3;
                        try g.addBond(p, idx, order, stereoOf(bc orelse 0));
                    }
                    prev_stack.items[prev_stack.items.len - 1] = idx;
                    chain_start = false;
                },
                else => {
                    if (chain_start) return fail(diag, error.InvalidSmiles, tok.start, "SMILES chain begins with non-atom");
                    if (tok.kind == .branch) {
                        if (symbol[0] == '(') {
                            branches += 1;
                            try prev_stack.append(a, prev);
                            chain_start = true;
                        } else {
                            if (branches == 0) return fail(diag, error.InvalidSmiles, tok.start, "hanging ')' bracket");
                            branches -= 1;
                            _ = prev_stack.pop();
                        }
                    } else {
                        const found = for (ring_log.items, 0..) |r, k| {
                            if (std.mem.eql(u8, r.symbol, symbol)) break k;
                        } else null;
                        if (found) |k| {
                            const open = ring_log.orderedRemove(k);
                            try makeRingBonds(&g, smiles, open.tok, open.atom, open.pos, tok, prev.?, diag);
                        } else {
                            const pos = try g.addPlaceholder(prev.?);
                            try ring_log.append(a, .{ .symbol = symbol, .tok = tok, .atom = prev.?, .pos = pos });
                        }
                    }
                },
            }
        }
        if (g.atoms.items.len == 0) return fail(diag, error.InvalidSmiles, if (last) |l| l.start else smiles.len, "empty SMILES fragment");
        if (branches > 0) return fail(diag, error.InvalidSmiles, smiles.len, "hanging '(' bracket");
        if (ring_log.items.len > 0) return fail(diag, error.InvalidSmiles, ring_log.items[ring_log.items.len - 1].tok.start, "hanging ring number");
    }
    return g;
}

/// `_make_ring_bonds`.
fn makeRingBonds(g: *Graph, smiles: []const u8, ltok: SmilesToken, latom: u32, lpos: usize, rtok: SmilesToken, ratom: u32, diag: ?*Diagnostic) Error!void {
    // `C11`: the encoder computes the ring length as `src - dst - 1`.
    if (latom == ratom) return fail(diag, error.InvalidSmiles, ltok.start, "ring bond from an atom to itself");
    if (g.hasBond(latom, ratom)) return fail(diag, error.InvalidSmiles, ltok.start, "ring bond specified between already-bonded atoms");
    const lc: ?u8 = if (ltok.bond) |b| smiles[b] else null;
    const rc: ?u8 = if (rtok.bond) |b| smiles[b] else null;
    const ok = (lc == null or rc == null) or lc.? == rc.? or (stereoOf(lc.?) != 0 and stereoOf(rc.?) != 0);
    if (!ok) return fail(diag, error.InvalidSmiles, ltok.start, "mismatched ring bonds");
    var lorder = bondOrderOf(lc orelse 0);
    var rorder = bondOrderOf(rc orelse 0);
    if (g.atoms.items[latom].aromatic and g.atoms.items[ratom].aromatic and lc == null and rc == null) {
        lorder = 3;
        rorder = 3;
    }
    try g.addRingBond(latom, ratom, @max(lorder, rorder), stereoOf(lc orelse 0), stereoOf(rc orelse 0), lpos, null);
}

// ---------------------------------------------------------------------------
// Encoding (`encoder.py`)

/// SELFIES for Kekule SMILES text, in the atom order of the text, as the
/// package's `encoder(smiles, strict=True)` writes it. The caller owns the
/// result.
pub fn encodeSmiles(allocator: Allocator, smiles: []const u8, diag: ?*Diagnostic) Error![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = try smilesToGraph(a, smiles, diag);

    for (g.atoms.items) |atom| {
        if (atom.aromatic) return fail(diag, error.NotKekulized, 0, "aromatic atoms (write Kekule SMILES)");
    }
    for (g.bonds.items) |b| {
        if (b.order == 3) return fail(diag, error.NotKekulized, 0, "aromatic bonds (write Kekule SMILES)");
    }
    // `_check_bond_constraints`.
    for (g.atoms.items, g.bond_counts.items) |atom, count| {
        if (count > 2 * atom.capacity()) return fail(diag, error.ViolatesConstraints, 0, "an atom has more bonds than its bonding capacity");
    }
    for (g.atoms.items, 0..) |*atom, i| {
        if (atom.chirality != null and g.ring_flags.items[i] and try shouldInvertChirality(a, &g, @intCast(i))) atom.invertChirality();
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (g.roots.items, 0..) |root, k| {
        if (k > 0) try out.append(allocator, '.');
        var tokens: std.ArrayList([]const u8) = .empty;
        try fragmentToSelfies(a, &g, null, root, &tokens);
        for (tokens.items) |t| try out.appendSlice(allocator, t);
    }
    return out.toOwnedSlice(allocator);
}

/// `_should_invert_chirality`: whether listing the ring closures of the atom
/// first, then its ring openings by the atom they lead to, then the rest, is
/// an odd permutation of its bond order.
fn shouldInvertChirality(a: Allocator, g: *const Graph, atom: u32) Allocator.Error!bool {
    const out = g.outBonds(atom);
    var closing: std.ArrayList(usize) = .empty;
    var opening: std.ArrayList(usize) = .empty;
    var other: std.ArrayList(usize) = .empty;
    for (out, 0..) |bi, i| {
        const b = g.bonds.items[bi.?];
        if (!b.ring) {
            try other.append(a, i);
        } else if (b.src < b.dst) {
            try opening.append(a, i);
        } else try closing.append(a, i);
    }
    std.sort.insertion(usize, opening.items, OpenCtx{ .g = g, .out = out }, OpenCtx.lessThan);
    var perm: std.ArrayList(usize) = .empty;
    try perm.appendSlice(a, closing.items);
    try perm.appendSlice(a, opening.items);
    try perm.appendSlice(a, other.items);
    var count: usize = 0;
    for (0..perm.items.len) |i| {
        for (i + 1..perm.items.len) |j| {
            if (perm.items[i] > perm.items[j]) count += 1;
        }
    }
    return count % 2 != 0;
}

const OpenCtx = struct {
    g: *const Graph,
    out: []const ?u32,
    fn lessThan(self: OpenCtx, x: usize, y: usize) bool {
        return self.g.bonds.items[self.out[x].?].dst < self.g.bonds.items[self.out[y].?].dst;
    }
};

/// `_fragment_to_selfies`.
fn fragmentToSelfies(a: Allocator, g: *const Graph, into_root: ?DirBond, root: u32, derived: *std.ArrayList([]const u8)) Allocator.Error!void {
    var into = into_root;
    var curr = root;
    while (true) {
        try derived.append(a, try atomSymbol(a, into, g.atoms.items[curr]));
        const out = g.outBonds(curr);
        var next: ?u32 = null;
        for (out, 0..) |bi_opt, i| {
            const bond = g.bonds.items[bi_opt.?];
            if (bond.ring) {
                if (bond.src < bond.dst) continue;
                const rev = g.dirBond(bond.dst, bond.src).?.*;
                var buf: [16][]const u8 = undefined;
                const q = indexSymbols(bond.src - bond.dst - 1, &buf);
                try derived.append(a, try std.fmt.allocPrint(a, "[{s}Ring{d}]", .{ ringBondsText(rev, bond), q.len }));
                try derived.appendSlice(a, q);
            } else if (i == out.len - 1) {
                into = bond;
                next = bond.dst;
            } else {
                var branch: std.ArrayList([]const u8) = .empty;
                try fragmentToSelfies(a, g, bond, bond.dst, &branch);
                var buf: [16][]const u8 = undefined;
                const q = indexSymbols(branch.items.len - 1, &buf);
                const bc: []const u8 = if (bond.order == 2) "" else bondText(bond);
                try derived.append(a, try std.fmt.allocPrint(a, "[{s}Branch{d}]", .{ bc, q.len }));
                try derived.appendSlice(a, q);
                try derived.appendSlice(a, branch.items);
            }
        }
        if (out.len == 0 or g.bonds.items[out[out.len - 1].?].ring) break;
        curr = next.?;
    }
}

/// `_ring_bonds_to_selfies`.
fn ringBondsText(lbond: DirBond, rbond: DirBond) []const u8 {
    if (lbond.order != 2 or (lbond.stereo == 0 and rbond.stereo == 0)) {
        return if (lbond.order == 2) "" else bondText(lbond);
    }
    const pairs = [_][]const u8{ "--", "-/", "-\\", "/-", "//", "/\\", "\\-", "\\/", "\\\\" };
    const l: usize = switch (lbond.stereo) {
        '/' => 1,
        '\\' => 2,
        else => 0,
    };
    const r: usize = switch (rbond.stereo) {
        '/' => 1,
        '\\' => 2,
        else => 0,
    };
    return pairs[l * 3 + r];
}

/// `_atom_to_selfies`.
fn atomSymbol(a: Allocator, bond: ?DirBond, atom: GAtom) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '[');
    if (bond) |b| try out.appendSlice(a, bondText(b));
    try writeAtom(a, &out, atom, false);
    try out.append(a, ']');
    return out.items;
}

/// SELFIES of a molecule: its canonical Kekule SMILES (isomeric) through
/// `encodeSmiles`. The caller owns the result.
pub fn encode(allocator: Allocator, mol: *Mol, diag: ?*Diagnostic) Error![]u8 {
    const smiles = try smiles_writer.write(allocator, mol, .{ .kekule = true });
    defer allocator.free(smiles);
    return encodeSmiles(allocator, smiles, diag);
}

// ---------------------------------------------------------------------------
// Decoding (`decoder.py`, `grammar_rules.py`)

const AtomSymbol = struct { order: u8, stereo: u8, atom: GAtom };

/// `_process_atom_selfies_no_cache`; null for a symbol that is no atom.
fn processAtomSymbol(symbol: []const u8) ?AtomSymbol {
    if (symbol.len < 3 or symbol[0] != '[' or symbol[symbol.len - 1] != ']') return null;
    const s = symbol[1 .. symbol.len - 1];
    var p: usize = 0;
    var bond_char: u8 = 0;
    if (p < s.len and std.mem.indexOfScalar(u8, "=#/\\", s[p]) != null) {
        bond_char = s[p];
        p += 1;
    }
    const order: u8 = switch (bond_char) {
        '=' => 2,
        '#' => 3,
        else => 1,
    };
    const stereo = stereoOf(bond_char);
    const rest = s[p..];
    const iso_start = p;
    while (p < s.len and std.ascii.isDigit(s[p])) p += 1;
    const iso_text = s[iso_start..p];
    if (p >= s.len or !std.ascii.isUpper(s[p])) return null;
    const el_start = p;
    p += 1;
    if (p < s.len and std.ascii.isLower(s[p])) p += 1;
    const el_text = s[el_start..p];
    var chir: usize = 0;
    while (p < s.len and s[p] == '@' and chir < 2) : (p += 1) chir += 1;
    var h_count: ?u32 = null;
    if (p + 1 < s.len and s[p] == 'H' and std.ascii.isDigit(s[p + 1])) {
        h_count = s[p + 1] - '0';
        p += 2;
    }
    var charge: i64 = 0;
    if (p < s.len and (s[p] == '+' or s[p] == '-')) {
        const sign = s[p];
        p += 1;
        const ds = p;
        while (p < s.len and s[p] >= '1' and s[p] <= '9') p += 1;
        if (p == ds) return null;
        charge = std.fmt.parseInt(i64, s[ds..p], 10) catch std.math.maxInt(i32);
        if (sign == '-') charge = -charge;
    }
    if (p != s.len) return null;

    for (organic_subset) |e| {
        if (std.mem.eql(u8, e, rest)) return .{ .order = order, .stereo = stereo, .atom = .{ .element = e } };
    }
    const element = for (elements) |e| {
        if (std.mem.eql(u8, e, el_text)) break e;
    } else return null;
    const atom: GAtom = .{
        .element = element,
        .isotope = if (iso_text.len > 0) (std.fmt.parseInt(u64, iso_text, 10) catch std.math.maxInt(u32)) else null,
        .chirality = switch (chir) {
            0 => null,
            1 => .ccw,
            else => .cw,
        },
        .h_count = h_count orelse 0,
        .charge = charge,
    };
    // Too many hydrogens (`[CH9]`).
    if (atom.capacity() < 0) return null;
    return .{ .order = order, .stereo = stereo, .atom = atom };
}

const BranchSymbol = struct { order: u8, len: usize };
const RingSymbol = struct { order: u8, len: usize, stereo: [2]u8 };

/// `_build_branch_cache`.
fn branchSymbol(symbol: []const u8) ?BranchSymbol {
    var s = symbol;
    if (s.len < 2 or s[0] != '[' or s[s.len - 1] != ']') return null;
    s = s[1 .. s.len - 1];
    var order: u8 = 1;
    if (s.len > 0 and (s[0] == '=' or s[0] == '#')) {
        order = if (s[0] == '=') 2 else 3;
        s = s[1..];
    }
    if (s.len != 7 or !std.mem.startsWith(u8, s, "Branch")) return null;
    if (s[6] < '1' or s[6] > '3') return null;
    return .{ .order = order, .len = s[6] - '0' };
}

/// `_build_ring_cache`.
fn ringSymbol(symbol: []const u8) ?RingSymbol {
    var s = symbol;
    if (s.len < 2 or s[0] != '[' or s[s.len - 1] != ']') return null;
    s = s[1 .. s.len - 1];
    var order: u8 = 1;
    var stereo = [2]u8{ 0, 0 };
    if (s.len > 0 and (s[0] == '=' or s[0] == '#')) {
        order = if (s[0] == '=') 2 else 3;
        s = s[1..];
    } else if (s.len > 1 and isStereoOrDash(s[0]) and isStereoOrDash(s[1])) {
        if (s[0] == '-' and s[1] == '-') return null;
        stereo = .{ stereoOf(s[0]), stereoOf(s[1]) };
        s = s[2..];
    }
    if (s.len != 5 or !std.mem.startsWith(u8, s, "Ring")) return null;
    if (s[4] < '1' or s[4] > '3') return null;
    return .{ .order = order, .len = s[4] - '0', .stereo = stereo };
}

fn isStereoOrDash(c: u8) bool {
    return c == '-' or c == '/' or c == '\\';
}

/// Python's `symbol[-4:-2]`.
fn tail(symbol: []const u8) []const u8 {
    const n = symbol.len;
    const start = if (n >= 4) n - 4 else 0;
    const end = if (n >= 2) n - 2 else 0;
    return if (end > start) symbol[start..end] else "";
}

const PendingRing = struct { left: u32, right: u32, order: u8, stereo: [2]u8 };

const Decoder = struct {
    a: Allocator,
    g: Graph,
    rings: std.ArrayList(PendingRing) = .empty,
    diag: ?*Diagnostic,
    text: []const u8,

    const Tokens = struct {
        items: []const []const u8,
        pos: usize = 0,
        fn next(self: *Tokens) ?[]const u8 {
            if (self.pos >= self.items.len) return null;
            defer self.pos += 1;
            return self.items[self.pos];
        }
    };

    fn invalid(self: *Decoder, symbol: []const u8) Error {
        const pos = @intFromPtr(symbol.ptr) -| @intFromPtr(self.text.ptr);
        return fail(self.diag, error.InvalidSelfies, pos, "invalid symbol");
    }

    /// `_read_index_from_selfies`: the next `n` symbols as a base-16 number.
    fn readIndex(tokens: *Tokens, n: usize) usize {
        var index: usize = 0;
        for (0..n) |_| index = index * 16 + indexCode(tokens.next());
        return index;
    }

    /// `_derive_mol_from_symbols`. `max_derive` null is no limit.
    fn derive(self: *Decoder, tokens: *Tokens, max_derive: ?usize, init_state: i64, root: ?u32) Error!usize {
        var n_derived: usize = 0;
        var state: i64 = init_state;
        var prev = root;
        while (max_derive == null or n_derived < max_derive.?) {
            const symbol = tokens.next() orelse break;
            n_derived += 1;
            var next_state: ?i64 = null;
            if (std.mem.eql(u8, tail(symbol), "ch")) {
                const br = branchSymbol(symbol) orelse return self.invalid(symbol);
                if (state <= 1) {
                    next_state = state;
                } else {
                    const init = @min(state - 1, br.order);
                    next_state = state - init;
                    const q = readIndex(tokens, br.len);
                    n_derived += br.len + try self.derive(tokens, q + 1, init, prev);
                }
            } else if (std.mem.eql(u8, tail(symbol), "ng")) {
                const ring = ringSymbol(symbol) orelse return self.invalid(symbol);
                if (state == 0) {
                    next_state = state;
                } else {
                    const order = @min(ring.order, state);
                    const left = state - order;
                    next_state = if (left == 0) null else left;
                    const q = readIndex(tokens, ring.len);
                    n_derived += ring.len;
                    const right = prev.?;
                    const lidx: u32 = if (q + 1 >= right) 0 else @intCast(right - (q + 1));
                    try self.rings.append(self.a, .{ .left = lidx, .right = right, .order = @intCast(order), .stereo = ring.stereo });
                }
            } else if (std.mem.indexOf(u8, symbol, "eps") != null) {
                next_state = if (state == 0) 0 else null;
            } else {
                const parsed = processAtomSymbol(symbol) orelse return self.invalid(symbol);
                const cap = parsed.atom.capacity();
                var order: i64 = if (state == 0) 0 else parsed.order;
                order = @min(order, state, cap);
                const left = cap - order;
                next_state = if (left == 0) null else left;
                if (order == 0) {
                    if (state == 0) prev = try self.g.addAtom(parsed.atom, true);
                } else {
                    const idx = try self.g.addAtom(parsed.atom, false);
                    try self.g.addBond(prev.?, idx, @intCast(order), parsed.stereo);
                    prev = idx;
                }
            }
            state = next_state orelse break;
        }
        if (max_derive) |m| {
            while (n_derived < m) {
                _ = tokens.next() orelse break;
                n_derived += 1;
            }
        }
        return n_derived;
    }

    /// `_form_rings_bilocally`.
    fn formRings(self: *Decoder) Allocator.Error!void {
        const made = try self.a.alloc(usize, self.g.atoms.items.len);
        @memset(made, 0);
        for (self.rings.items) |r| {
            if (r.left == r.right) continue;
            const lfree = self.g.atoms.items[r.left].capacity() - self.g.bond_counts.items[r.left];
            const rfree = self.g.atoms.items[r.right].capacity() - self.g.bond_counts.items[r.right];
            if (lfree <= 0 or rfree <= 0) continue;
            const order: u8 = @intCast(@min(@as(i64, r.order), lfree, rfree));
            if (self.g.hasBond(r.left, r.right)) {
                const bond = self.g.dirBond(r.left, r.right).?;
                self.g.updateBondOrder(r.left, r.right, @min(order + bond.order, 3));
            } else {
                try self.g.addRingBond(r.left, r.right, order, r.stereo[0], r.stereo[1], made[r.left], made[r.right]);
                made[r.left] += 1;
                made[r.right] += 1;
            }
        }
    }
};

/// `mol_to_smiles` for a decoded graph (integer bond orders).
fn graphToSmiles(allocator: Allocator, g: *const Graph) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var ring_log: std.AutoArrayHashMapUnmanaged(u64, usize) = .empty;
    defer ring_log.deinit(allocator);
    const Frame = struct { atom: u32, next: usize, closes: bool };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);
    for (g.roots.items, 0..) |root, k| {
        if (k > 0) try out.append(allocator, '.');
        try stack.append(allocator, .{ .atom = root, .next = 0, .closes = false });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const atom = top.atom;
            if (top.next == 0) try writeAtom(allocator, &out, g.atoms.items[atom], true);
            const bonds = g.outBonds(atom);
            if (top.next < bonds.len) {
                const bond = g.bonds.items[bonds[top.next].?];
                const is_last = top.next == bonds.len - 1;
                top.next += 1;
                if (bond.ring) {
                    try out.appendSlice(allocator, integerBondText(bond));
                    const key = Graph.key(@min(bond.src, bond.dst), @max(bond.src, bond.dst));
                    const entry = try ring_log.getOrPut(allocator, key);
                    if (!entry.found_existing) entry.value_ptr.* = ring_log.count();
                    const rnum = entry.value_ptr.*;
                    if (rnum >= 10) try out.append(allocator, '%');
                    try out.print(allocator, "{d}", .{rnum});
                } else {
                    if (!is_last) try out.append(allocator, '(');
                    try out.appendSlice(allocator, integerBondText(bond));
                    try stack.append(allocator, .{ .atom = bond.dst, .next = 0, .closes = !is_last });
                }
            } else {
                const closes = top.closes;
                _ = stack.pop();
                if (closes) try out.append(allocator, ')');
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

/// `bond_to_smiles` for the decoder's integer orders.
fn integerBondText(bond: DirBond) []const u8 {
    return switch (bond.order) {
        1 => switch (bond.stereo) {
            '/' => "/",
            '\\' => "\\",
            else => "",
        },
        2 => "=",
        3 => "#",
        else => "",
    };
}

/// The SMILES the package's `decoder` gives for `text`, character for
/// character. Every string of known symbols gives SMILES of a valid
/// molecule; an unknown symbol is `error.InvalidSelfies`. The caller owns
/// the result.
pub fn decodeToSmiles(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) Error![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var d: Decoder = .{ .a = a, .g = .{ .a = a }, .diag = diag, .text = text };
    var fragments = std.mem.splitScalar(u8, text, '.');
    while (fragments.next()) |fragment| {
        var list: std.ArrayList([]const u8) = .empty;
        var it = TokenIterator.init(fragment);
        while (it.next() catch return fail(diag, error.InvalidSelfies, text.len, "'[' without ']'")) |s| {
            if (!std.mem.eql(u8, s, "[nop]")) try list.append(a, s);
        }
        var tokens: Decoder.Tokens = .{ .items = list.items };
        _ = try d.derive(&tokens, null, 0, null);
    }
    try d.formRings();
    return graphToSmiles(allocator, &d.g);
}

pub const DecodeOptions = struct {
    /// How the decoded SMILES is read. A stereocentre with a lone pair keeps
    /// the neighbour order of the SMILES the SELFIES was made from, so
    /// SELFIES made from RDKit's SMILES (the package with RDKit) need
    /// `.rdkit`; see `smiles_parser.Dialect`. zchem's own SELFIES read the
    /// same either way.
    smiles_dialect: smiles_parser.Dialect = .opensmiles,
};

/// The molecule a SELFIES string describes: `decodeToSmiles` read by
/// zchem's SMILES reader. The caller owns the molecule.
pub fn decode(allocator: Allocator, text: []const u8, options: DecodeOptions, diag: ?*Diagnostic) (Error || zchem.ParseError)!Mol {
    const smiles = try decodeToSmiles(allocator, text, diag);
    defer allocator.free(smiles);
    if (smiles.len == 0) return Mol.init(allocator);
    return zchem.parseSmiles(allocator, smiles, .{ .cx_extensions = false, .smiles_dialect = options.smiles_dialect });
}

const smiles_parser = @import("smiles_parser.zig");

const zchem = @import("root.zig");

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn expectDecode(text: []const u8, smiles: []const u8) !void {
    const got = try decodeToSmiles(testing.allocator, text, null);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(smiles, got);
}

fn expectEncode(smiles: []const u8, text: []const u8) !void {
    const got = try encodeSmiles(testing.allocator, smiles, null);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(text, got);
}

test "symbols" {
    const tokens = try splitTokens(testing.allocator, "[C][=C][F].[C]");
    defer testing.allocator.free(tokens);
    try testing.expectEqual(@as(usize, 5), tokens.len);
    try testing.expectEqualStrings(".", tokens[3]);
    try testing.expectEqual(@as(usize, 5), lenTokens("[C][=C][F].[C]"));
    const alphabet = try alphabetFrom(testing.allocator, &.{ "[C][F][O]", "[C].[O]", "[F][F]" });
    defer testing.allocator.free(alphabet);
    try testing.expectEqual(@as(usize, 3), alphabet.len);
    try testing.expectEqualStrings("[C]", alphabet[0]);
    const robust = try semanticRobustAlphabet(testing.allocator);
    defer {
        for (robust) |s| testing.allocator.free(s);
        testing.allocator.free(robust);
    }
    // 23 constrained atoms with their bonds, 15 branch and ring symbols,
    // and the index alphabet minus what is already there.
    var has_ring = false;
    for (robust) |s| has_ring = has_ring or std.mem.eql(u8, s, "[=Ring2]");
    try testing.expect(has_ring);
    try testing.expectEqual(@as(u32, 5), bondingCapacity("P", 0));
    try testing.expectEqual(@as(u32, 4), bondingCapacity("N", 1));
    try testing.expectEqual(@as(u32, 8), bondingCapacity("Fe", 2));
}

test "decoding follows the package" {
    try expectDecode("[C][=C][F]", "C=CF");
    try expectDecode("[C][=C][C][=C][C][=C][Ring1][=Branch1]", "C1=CC=CC=C1");
    // A bond larger than the capacity left is made smaller.
    try expectDecode("[F][=C][=C][#N]", "FC=C=N");
    // A branch with room for nothing is skipped.
    try expectDecode("[O][Branch1][C][F][C]", "O(F)C");
    // ... and its index symbol is read as an ordinary symbol.
    try expectDecode("[F][Branch1][C][F]", "FCF");
    try expectDecode("[C][Branch1][C][F][O]", "C(F)O");
    try expectDecode("[C@@H1][Branch1][C][F][O]", "[C@@H1](F)O");
    try expectDecode("[13CH1-1]", "[13CH1-1]");
    try expectDecode("[C].[O]", "C.O");
    try expectDecode("", "");
    try testing.expectError(error.InvalidSelfies, decodeToSmiles(testing.allocator, "[C][Xyz]", null));
    try testing.expectError(error.InvalidSelfies, decodeToSmiles(testing.allocator, "[CH9]", null));
}

test "encoding follows the package" {
    try expectEncode("C=CF", "[C][=C][F]");
    try expectEncode("C1=CC=CC=C1", "[C][=C][C][=C][C][=C][Ring1][=Branch1]");
    try expectEncode("CC(=O)O", "[C][C][=Branch1][C][=O][O]");
    try expectEncode("[NH4+]", "[NH4+1]");
    try expectEncode("F/C=C/F", "[F][/C][=C][/F]");
    try testing.expectError(error.NotKekulized, encodeSmiles(testing.allocator, "c1ccccc1", null));
    try testing.expectError(error.ViolatesConstraints, encodeSmiles(testing.allocator, "FCl(F)F", null));
}

test "a ring bond from an atom to itself is refused" {
    // Used to panic with an integer overflow in the encoder.
    try testing.expectError(error.InvalidSmiles, encodeSmiles(testing.allocator, "C11", null));
    try testing.expectError(error.InvalidSmiles, encodeSmiles(testing.allocator, "CC(C)%10%10", null));
}

test "molecules survive a round trip" {
    const inputs = [_][]const u8{ "c1ccccc1O", "C[C@H](N)C(=O)O", "F/C=C\\Cl", "C1CC[C@@H]2CCCC[C@H]2C1", "[13CH3]C(=O)[O-].[Na+]", "O=c1[nH]cnc2[nH]cnc12" };
    for (inputs) |s| {
        var m = try zchem.parseSmiles(testing.allocator, s, .{});
        defer m.deinit();
        const want = try zchem.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(want);
        const text = try encode(testing.allocator, &m, null);
        defer testing.allocator.free(text);
        var back = try decode(testing.allocator, text, .{}, null);
        defer back.deinit();
        const got = try zchem.writeSmiles(testing.allocator, &back, .{});
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }
}
