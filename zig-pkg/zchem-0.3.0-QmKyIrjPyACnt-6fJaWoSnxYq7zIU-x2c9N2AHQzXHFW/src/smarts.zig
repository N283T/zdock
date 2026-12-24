//! SMARTS reader.
//!
//! Parses the SMARTS dialect RDKit accepts into a `query.Query`: atom and
//! bond primitives, the logical operators with their usual precedence
//! (`!` over implicit and `&` over `,` over `;`), recursive environments,
//! branches, ring closures and dot-separated components. RDKit's extensions
//! are included: ranges (`D{2-3}`), `d`, `k`, `z`, `Z`, `^n`, ring counts on
//! bonds (`@{2}`) and dative bonds.
//!
//! Where the grammar is ambiguous this follows RDKit's lexer, which always
//! takes the longest token: `[Sc]` is scandium rather than sulfur and
//! aromatic carbon, `[Cn]` copernicium rather than a nitrogen-flavoured
//! carbon. `H` is a hydrogen atom only in the forms `[H]`, `[2H]`, `[H+]`
//! (optionally with an atom map) and a hydrogen count everywhere else.
//!
//! Not supported: component-level grouping (`(C).(C)`) and CXSMILES
//! extensions. Reaction SMARTS are read by `reaction.zig`, which splits them
//! into templates, grouped ones included, and parses each one here. Text after the first whitespace is ignored, as RDKit
//! ignores a molecule name.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const query = @import("query.zig");

const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondDir = mol_mod.BondDir;
const ChiralTag = mol_mod.ChiralTag;
const AtomExpr = query.AtomExpr;
const AtomProp = query.AtomProp;
const BondExpr = query.BondExpr;
const ExprIdx = query.ExprIdx;
const Query = query.Query;

pub const ParseError = error{
    /// The input is not valid SMARTS; see `Diagnostic` for the position.
    InvalidSmarts,
} || Allocator.Error;

/// Optional error detail filled in when parsing fails.
pub const Diagnostic = struct {
    /// Byte offset into the input.
    pos: usize = 0,
    message: []const u8 = "",
};

/// Element symbols RDKit's SMARTS lexer knows inside brackets, besides the
/// organic subset. Newer names (Nh, Mc, Ts, Og) are absent there and
/// therefore read as primitives, e.g. `[Nh]` is nitrogen with an implicit
/// hydrogen.
const bracket_symbols = [_][]const u8{
    "He", "Li", "Be", "Ne", "Na", "Mg", "Al", "Si", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr",
    "Mn", "Co", "Fe", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Kr", "Rb", "Sr", "Y",  "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Fl", "Lv",
};

const Token = struct { len: usize, expr: AtomExpr };

fn organicSymbol(text: []const u8) ?Token {
    if (text.len == 0) return null;
    if (std.mem.startsWith(u8, text, "Cl")) return .{ .len = 2, .expr = .{ .aliphatic_element = 17 } };
    if (std.mem.startsWith(u8, text, "Br")) return .{ .len = 2, .expr = .{ .aliphatic_element = 35 } };
    const expr: AtomExpr = switch (text[0]) {
        'B' => .{ .aliphatic_element = 5 },
        'C' => .{ .aliphatic_element = 6 },
        'N' => .{ .aliphatic_element = 7 },
        'O' => .{ .aliphatic_element = 8 },
        'F' => .{ .aliphatic_element = 9 },
        'P' => .{ .aliphatic_element = 15 },
        'S' => .{ .aliphatic_element = 16 },
        'I' => .{ .aliphatic_element = 53 },
        'b' => .{ .aromatic_element = 5 },
        'c' => .{ .aromatic_element = 6 },
        'n' => .{ .aromatic_element = 7 },
        'o' => .{ .aromatic_element = 8 },
        'p' => .{ .aromatic_element = 15 },
        's' => .{ .aromatic_element = 16 },
        '*' => .any,
        'a' => .aromatic,
        'A' => .aliphatic,
        else => return null,
    };
    return .{ .len = 1, .expr = expr };
}

/// Longest element or atom-class token at the start of `text`, as it lexes
/// inside brackets.
fn bracketSymbol(text: []const u8) ?Token {
    if (std.mem.startsWith(u8, text, "Uut")) return .{ .len = 3, .expr = .{ .element = 113 } };
    if (std.mem.startsWith(u8, text, "Uup")) return .{ .len = 3, .expr = .{ .element = 115 } };
    if (text.len >= 2) {
        const two = text[0..2];
        const aromatic: ?u8 = if (std.mem.eql(u8, two, "si"))
            14
        else if (std.mem.eql(u8, two, "as"))
            33
        else if (std.mem.eql(u8, two, "se"))
            34
        else if (std.mem.eql(u8, two, "te"))
            52
        else
            null;
        if (aromatic) |z| return .{ .len = 2, .expr = .{ .aromatic_element = z } };
        for (bracket_symbols) |sym| {
            if (sym.len == 2 and std.mem.eql(u8, sym, two)) {
                return .{ .len = 2, .expr = .{ .element = element.fromSymbol(sym).? } };
            }
        }
    }
    if (organicSymbol(text)) |tok| return tok;
    if (text.len >= 1) {
        for (bracket_symbols) |sym| {
            if (sym.len == 1 and sym[0] == text[0]) {
                return .{ .len = 1, .expr = .{ .element = element.fromSymbol(sym).? } };
            }
        }
    }
    return null;
}

/// Marks the implicit hydrogen position in a chiral atom's neighbour
/// sequence; ring closures still to be resolved get the values below it.
const slot_implicit: i64 = -1;

fn pendingRingSlot(ring: u32) i64 {
    return -2 - @as(i64, ring);
}

/// A parsed bond expression waiting for its second atom.
const BondSpec = struct {
    expr: ExprIdx,
    dir: BondDir = .none,
    is_double: bool = false,
    /// Written `<-`: the donor is the atom that follows.
    reversed: bool = false,
};

const RingOpen = struct {
    atom: AtomIdx,
    bond: ?BondSpec,
};

/// What the grammar allows next.
const Expect = enum {
    /// Start of a pattern or after `.`: an atom.
    atom,
    /// After `(`: an atom, optionally preceded by a bond.
    atom_or_bond,
    /// After a bond: an atom or a ring-closure number.
    atom_or_ring,
    /// After a bond that follows `(`: an atom.
    atom_after_bond,
    /// After an atom, a ring closure or `)`.
    any,
};

/// Per-bracket state that is not part of the expression tree.
const AtomExtras = struct {
    chiral: ChiralTag = .none,
    /// Hydrogen count written in the bracket (0 once two counts disagree).
    /// A single hydrogen takes a place in the chiral neighbour order, but
    /// RDKit forgets it when the expression uses `,` or `;`.
    hydrogens: ?u32 = null,
    low_precedence_op: bool = false,
    negation_depth: u32 = 0,
    /// Primitives in the bracket so far; see `max_terms`.
    terms: u32 = 0,
};

/// Limits on what one pattern may contain. Expression trees are walked
/// recursively when a pattern is matched, so their depth has to be bounded:
/// without these a long enough input overflows the stack. No pattern written
/// for a purpose comes near them.
pub const max_terms = 1024;
pub const max_negations = 32;
pub const max_nesting = 32;

const Parser = struct {
    b: *query.Builder,
    input: []const u8,
    pos: usize = 0,
    diag: ?*Diagnostic,
    uses_hybridization: bool = false,
    /// How many `$(` are open.
    nesting: u32 = 0,
    merge_hs: bool = false,

    /// RDKit's `mergeQueryHs`: hydrogen atoms `[#1]` and `[H]` written as
    /// neighbours of another atom are dropped, and the neighbour gets one
    /// `!H0`, `!H1`, ... test per dropped atom (at least that many
    /// hydrogens). Patterns with chirality marks are left as written.
    fn mergeQueryHs(self: *Parser, s: *Graph) Allocator.Error!void {
        if (s.chiral_slots.count() != 0) return;
        const g = &s.g;
        const n = g.atoms.items.len;
        const allocator = self.b.allocator;
        const is_h = try allocator.alloc(bool, n);
        var any = false;
        for (g.atoms.items, 0..) |a, i| {
            is_h[i] = switch (self.b.atom_exprs.items[a.expr]) {
                .element => |z| z == 1,
                else => false,
            };
            any = any or is_h[i];
        }
        if (!any) return;
        const remap = try allocator.alloc(?AtomIdx, n);
        var next: AtomIdx = 0;
        var out: query.GraphBuilder = .{};
        for (g.atoms.items, 0..) |a, i| {
            if (is_h[i]) {
                remap[i] = null;
                continue;
            }
            var h_neighbors: i32 = 0;
            for (g.bondsOf(@intCast(i))) |bi| {
                if (is_h[g.bonds.items[bi].other(@intCast(i))]) h_neighbors += 1;
            }
            var expr = a.expr;
            var k: i32 = 0;
            while (k < h_neighbors) : (k += 1) {
                const test_expr = try self.b.atomExpr(.{ .range = .exactly(.h_count, k) });
                const negated = try self.b.atomExpr(.{ .not = test_expr });
                expr = try self.b.atomBoth(expr, negated);
            }
            var kept = a;
            kept.expr = expr;
            _ = try out.addAtom(self.b, kept);
            remap[i] = next;
            next += 1;
        }
        for (g.bonds.items) |bond| {
            const b0 = remap[bond.begin] orelse continue;
            const b1 = remap[bond.end] orelse continue;
            var moved = bond;
            moved.begin = b0;
            moved.end = b1;
            if (moved.stereo != .none) {
                moved.stereo_atoms = .{ remap[bond.stereo_atoms[0]] orelse 0, remap[bond.stereo_atoms[1]] orelse 0 };
            }
            _ = try out.addBond(self.b, moved);
        }
        g.* = out;
    }

    fn fail(self: *Parser, pos: usize, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .pos = pos, .message = message };
        return error.InvalidSmarts;
    }

    fn peek(self: *const Parser) ?u8 {
        return if (self.pos < self.input.len) self.input[self.pos] else null;
    }

    fn peekAt(self: *const Parser, offset: usize) ?u8 {
        const i = self.pos + offset;
        return if (i < self.input.len) self.input[i] else null;
    }

    fn rest(self: *const Parser) []const u8 {
        return self.input[self.pos..];
    }

    /// `0` or a number without leading zeros, as in RDKit's grammar.
    fn number(self: *Parser) ParseError!?u32 {
        const c = self.peek() orelse return null;
        if (!std.ascii.isDigit(c)) return null;
        self.pos += 1;
        if (c == '0') return 0;
        var value: u32 = c - '0';
        while (self.peek()) |d| {
            if (!std.ascii.isDigit(d)) break;
            if (value > 99_999_999) return self.fail(self.pos, "number too large");
            value = value * 10 + (d - '0');
            self.pos += 1;
        }
        return value;
    }

    // ----------------------------------------------------------------
    // Graph level

    const Graph = struct {
        g: query.GraphBuilder = .{},
        prev: ?AtomIdx = null,
        pending: ?BondSpec = null,
        expect: Expect = .atom,
        branch_stack: std.ArrayList(AtomIdx) = .empty,
        rings: std.AutoHashMapUnmanaged(u32, RingOpen) = .empty,
        /// Neighbour sequence, in SMARTS order, of every atom carrying a
        /// chiral mark: bond indices or the negative slot markers above.
        chiral_slots: std.AutoArrayHashMapUnmanaged(AtomIdx, std.ArrayList(i64)) = .empty,
    };

    /// Parses a pattern up to the end of the input or, for a recursive
    /// environment, up to its closing parenthesis (left unconsumed).
    fn pattern(self: *Parser, recursive: bool) ParseError!query.Pattern {
        const allocator = self.b.allocator;
        var s: Graph = .{};
        const start = self.pos;

        while (self.peek()) |c| {
            switch (c) {
                '[', '*', 'A'...'Z', 'a'...'z' => try self.atom(&s),
                '-', '=', '#', ':', '~', '@', '/', '\\', '$', '!', '<' => {
                    switch (s.expect) {
                        .any => s.expect = .atom_or_ring,
                        .atom_or_bond => s.expect = .atom_after_bond,
                        else => return self.fail(self.pos, "bond symbol without a preceding atom"),
                    }
                    s.pending = try self.bondExpr();
                },
                '(' => {
                    if (s.expect != .any) return self.fail(self.pos, "unexpected '('");
                    try s.branch_stack.append(allocator, s.prev.?);
                    s.expect = .atom_or_bond;
                    self.pos += 1;
                },
                ')' => {
                    if (recursive and s.branch_stack.items.len == 0) break;
                    if (s.expect != .any) return self.fail(self.pos, "unexpected ')'");
                    s.prev = s.branch_stack.pop() orelse return self.fail(self.pos, "unbalanced ')'");
                    self.pos += 1;
                },
                '.' => {
                    if (s.expect != .any) return self.fail(self.pos, "unexpected '.'");
                    s.prev = null;
                    s.expect = .atom;
                    self.pos += 1;
                },
                '0'...'9', '%' => try self.ringClosure(&s),
                else => return self.fail(self.pos, "unexpected character"),
            }
        }

        if (s.g.atoms.items.len == 0) return self.fail(start, "empty pattern");
        if (s.expect != .any) return self.fail(self.pos, "pattern ends where an atom is expected");
        if (s.branch_stack.items.len != 0) return self.fail(self.pos, "unclosed '('");
        if (s.rings.count() != 0) return self.fail(self.pos, "unclosed ring");
        if (self.merge_hs) try self.mergeQueryHs(&s);
        resolveChirality(&s);
        s.g.assignBondStereoFromDirections();
        return s.g.finish(self.b, recursive);
    }

    fn atom(self: *Parser, s: *Graph) ParseError!void {
        const start = self.pos;
        var extras: AtomExtras = .{};
        var atom_map: u32 = 0;
        var expr: ExprIdx = undefined;
        if (self.input[self.pos] == '[') {
            self.pos += 1;
            expr = (try self.hydrogenAtom(&atom_map)) orelse blk: {
                const e = try self.atomSemi(&extras);
                if (self.peek() == ':') {
                    self.pos += 1;
                    atom_map = (try self.number()) orelse return self.fail(self.pos, "expected atom map number");
                }
                if (self.peek() != ']') return self.fail(self.pos, "expected ']'");
                self.pos += 1;
                break :blk e;
            };
        } else {
            const tok = organicSymbol(self.rest()) orelse return self.fail(start, "unknown atom symbol");
            self.pos += tok.len;
            expr = try self.b.atomExpr(tok.expr);
        }

        const idx = try s.g.addAtom(self.b, .{ .expr = expr, .chiral_tag = extras.chiral, .atom_map = atom_map });
        var slots: std.ArrayList(i64) = .empty;
        if (s.prev) |p| {
            const bi = try self.addBond(s, p, idx, s.pending);
            s.pending = null;
            if (s.chiral_slots.getPtr(p)) |list| try list.append(self.b.allocator, bi);
            if (extras.chiral != .none) try slots.append(self.b.allocator, bi);
        }
        if (extras.chiral != .none) {
            // As in SMILES, a written hydrogen sits right after the atom's
            // predecessor; without one the unlisted position is last.
            if (extras.hydrogens == 1 and !extras.low_precedence_op) try slots.append(self.b.allocator, slot_implicit);
            try s.chiral_slots.put(self.b.allocator, idx, slots);
        }
        s.prev = idx;
        s.expect = .any;
    }

    /// Adds the bond `from`-`to` written from `from`; an unwritten bond is
    /// single or aromatic whatever the atoms are.
    fn addBond(self: *Parser, s: *Graph, from: AtomIdx, to: AtomIdx, spec: ?BondSpec) ParseError!BondIdx {
        const sp = spec orelse BondSpec{ .expr = try self.b.bondExpr(.single_or_aromatic) };
        return s.g.addBond(self.b, .{
            .begin = if (sp.reversed) to else from,
            .end = if (sp.reversed) from else to,
            .expr = sp.expr,
            .dir = if (!sp.reversed) sp.dir else switch (sp.dir) {
                .none => .none,
                .up => .down,
                .down => .up,
            },
            .is_double = sp.is_double,
        });
    }

    fn ringClosure(self: *Parser, s: *Graph) ParseError!void {
        const start = self.pos;
        if (s.expect != .any and s.expect != .atom_or_ring) return self.fail(start, "unexpected ring closure");
        const at = s.prev orelse return self.fail(start, "ring closure without a preceding atom");
        var ring: u32 = undefined;
        if (self.input[self.pos] == '%') {
            self.pos += 1;
            if (self.peek() == '(') {
                self.pos += 1;
                const digits_start = self.pos;
                ring = 0;
                while (self.peek()) |d| {
                    if (!std.ascii.isDigit(d) or self.pos - digits_start == 5) break;
                    ring = ring * 10 + (d - '0');
                    self.pos += 1;
                }
                if (self.pos == digits_start) return self.fail(self.pos, "expected ring number");
                if (self.peek() != ')') return self.fail(self.pos, "expected ')' after ring number");
                self.pos += 1;
            } else {
                const d1 = self.peek() orelse return self.fail(self.pos, "expected two digits after '%'");
                const d2 = self.peekAt(1) orelse return self.fail(self.pos, "expected two digits after '%'");
                if (d1 < '1' or d1 > '9' or !std.ascii.isDigit(d2)) return self.fail(self.pos, "expected two digits after '%'");
                ring = (d1 - '0') * 10 + (d2 - '0');
                self.pos += 2;
            }
        } else {
            ring = self.input[self.pos] - '0';
            self.pos += 1;
        }

        const written = s.pending;
        s.pending = null;
        s.expect = .any;
        if (s.rings.fetchRemove(ring)) |kv| {
            const open = kv.value;
            if (open.atom == at) return self.fail(start, "ring closure bonds an atom to itself");
            if (s.g.bondBetween(open.atom, at) != null) return self.fail(start, "duplicate bond from ring closure");
            // The first specification wins; one written at the closing atom
            // reads from there.
            const bi = if (open.bond != null or written == null)
                try self.addBond(s, open.atom, at, open.bond)
            else
                try self.addBond(s, at, open.atom, written);
            if (s.chiral_slots.getPtr(open.atom)) |list| {
                for (list.items) |*slot| {
                    if (slot.* == pendingRingSlot(ring)) slot.* = bi;
                }
            }
            if (s.chiral_slots.getPtr(at)) |list| try list.append(self.b.allocator, bi);
        } else {
            try s.rings.put(self.b.allocator, ring, .{ .atom = at, .bond = written });
            if (s.chiral_slots.getPtr(at)) |list| try list.append(self.b.allocator, pendingRingSlot(ring));
        }
    }

    /// Converts chirality written in SMARTS neighbour order into tags
    /// relative to each atom's bond list, the unlisted position last.
    fn resolveChirality(s: *Graph) void {
        var it = s.chiral_slots.iterator();
        while (it.next()) |entry| {
            const idx = entry.key_ptr.*;
            const slots = entry.value_ptr.items;
            const bonds = s.g.bondsOf(idx);
            // Parity is only defined, and only checked, for three or four
            // neighbours; other atoms keep the tag as "some chirality".
            if (slots.len < 3 or slots.len > 4) continue;

            var ref: [4]usize = undefined;
            for (slots, 0..) |slot, i| {
                ref[i] = if (slot == slot_implicit)
                    bonds.len
                else
                    std.mem.indexOfScalar(BondIdx, bonds, @intCast(slot)).?;
            }
            var inversions: usize = 0;
            for (0..slots.len) |i| {
                for (i + 1..slots.len) |j| {
                    if (ref[i] > ref[j]) inversions += 1;
                }
            }
            const a = &s.g.atoms.items[idx];
            if (inversions % 2 == 1) a.chiral_tag = a.chiral_tag.flipped();
            a.chiral_hydrogen = std.mem.indexOfScalar(i64, slots, slot_implicit) != null;
        }
    }

    // ----------------------------------------------------------------
    // Atom expressions

    fn chargeSpec(self: *Parser) ParseError!?i32 {
        const sign = self.peek() orelse return null;
        if (sign != '+' and sign != '-') return null;
        self.pos += 1;
        var magnitude: i32 = 1;
        if (self.peek() == sign) {
            self.pos += 1;
            magnitude = 2;
        } else if (try self.number()) |n| {
            magnitude = @intCast(n);
        }
        return if (sign == '+') magnitude else -magnitude;
    }

    /// `[H]`, `[2H]`, `[H+]` and their atom-mapped forms are hydrogen atoms.
    /// Returns null, with nothing consumed, for any other bracket.
    fn hydrogenAtom(self: *Parser, atom_map: *u32) ParseError!?ExprIdx {
        const start = self.pos;
        const isotope = try self.number();
        if (self.peek() != 'H') {
            self.pos = start;
            return null;
        }
        self.pos += 1;
        const charge = try self.chargeSpec();
        var map: u32 = 0;
        if (self.peek() == ':') {
            self.pos += 1;
            map = (try self.number()) orelse {
                self.pos = start;
                return null;
            };
        }
        if (self.peek() != ']') {
            self.pos = start;
            return null;
        }
        self.pos += 1;
        atom_map.* = map;
        var expr = try self.b.atomExpr(.{ .element = 1 });
        if (isotope) |iso| expr = try self.b.atomBoth(expr, try self.b.atomExpr(.{ .range = .exactly(.isotope, @intCast(iso)) }));
        if (charge) |chg| expr = try self.b.atomBoth(expr, try self.b.atomExpr(.{ .range = .exactly(.charge, chg) }));
        return expr;
    }

    fn atomSemi(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        var lhs = try self.atomOr(extras);
        while (self.peek() == ';') {
            self.pos += 1;
            extras.low_precedence_op = true;
            const rhs = try self.atomOr(extras);
            lhs = try self.b.atomBoth(lhs, rhs);
        }
        return lhs;
    }

    fn atomOr(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        var lhs = try self.atomAnd(extras);
        while (self.peek() == ',') {
            self.pos += 1;
            extras.low_precedence_op = true;
            const rhs = try self.atomAnd(extras);
            lhs = try self.b.atomExpr(.{ .either = .{ lhs, rhs } });
        }
        return lhs;
    }

    fn atomAnd(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        var lhs = try self.atomUnary(extras);
        while (self.peek()) |c| {
            switch (c) {
                ']', ';', ',', ':' => break,
                '&' => self.pos += 1,
                else => {},
            }
            const rhs = try self.atomUnary(extras);
            lhs = try self.b.atomBoth(lhs, rhs);
        }
        return lhs;
    }

    fn atomUnary(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        if (self.peek() == '!') {
            if (extras.negation_depth >= max_negations) return self.fail(self.pos, "too many '!' in a row");
            self.pos += 1;
            extras.negation_depth += 1;
            defer extras.negation_depth -= 1;
            const inner = try self.atomUnary(extras);
            return self.b.atomExpr(.{ .not = inner });
        }
        extras.terms += 1;
        if (extras.terms > max_terms) return self.fail(self.pos, "atom expression has too many terms");
        return self.atomPrimitive(extras);
    }

    const Bounds = struct { lo: ?u32, hi: ?u32 };

    /// `{a-b}`, `{a-}` or `{-b}`; with `allow_single` also `{a}`.
    fn bounds(self: *Parser, allow_single: bool) ParseError!?Bounds {
        if (self.peek() != '{') return null;
        self.pos += 1;
        const lo = try self.number();
        var hi: ?u32 = lo;
        if (self.peek() == '-') {
            self.pos += 1;
            hi = try self.number();
            if (lo == null and hi == null) return self.fail(self.pos, "range needs a bound");
        } else if (!allow_single or lo == null) {
            return self.fail(self.pos, "expected '-' in range");
        }
        if (self.peek() != '}') return self.fail(self.pos, "expected '}'");
        self.pos += 1;
        return .{ .lo = lo, .hi = hi };
    }

    /// A range after a primitive that takes one.
    fn rangeSuffix(self: *Parser, prop: AtomProp) ParseError!?AtomExpr {
        const r = (try self.bounds(false)) orelse return null;
        return .{ .range = .{
            .prop = prop,
            .min = if (r.lo) |v| @intCast(v) else std.math.minInt(i32),
            .max = if (r.hi) |v| @intCast(v) else AtomExpr.Range.unbounded,
        } };
    }

    /// `k`: in a ring; `k6`, `k{5-6}`: in a ring of that size.
    fn ringSize(self: *Parser) ParseError!ExprIdx {
        self.pos += 1;
        if (try self.bounds(false)) |r| {
            return self.b.atomExpr(.{ .ring_size = .{ .min = r.lo orelse 0, .max = r.hi orelse std.math.maxInt(u32) } });
        }
        if (try self.number()) |n| return self.b.atomExpr(.{ .ring_size = .{ .min = n, .max = n } });
        return self.b.atomExpr(.{ .range = .atLeast(.ring_count, 1) });
    }

    /// A counted primitive: `P` alone means `bare`, `Pn` exactly n.
    fn counted(self: *Parser, prop: AtomProp, bare: AtomExpr) ParseError!ExprIdx {
        self.pos += 1;
        if (try self.rangeSuffix(prop)) |r| return self.b.atomExpr(r);
        if (try self.number()) |n| return self.b.atomExpr(.{ .range = .exactly(prop, @intCast(n)) });
        return self.b.atomExpr(bare);
    }

    fn hydrogenCount(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        self.pos += 1;
        const n = (try self.number()) orelse 1;
        if (extras.negation_depth == 0) {
            extras.hydrogens = if (extras.hydrogens == null or extras.hydrogens == n) n else 0;
        }
        return self.b.atomExpr(.{ .range = .exactly(.h_count, @intCast(n)) });
    }

    fn atomPrimitive(self: *Parser, extras: *AtomExtras) ParseError!ExprIdx {
        const start = self.pos;
        const c = self.peek() orelse return self.fail(self.pos, "unterminated bracket atom");

        if (std.ascii.isDigit(c)) {
            const iso = (try self.number()).?;
            const isotope = try self.b.atomExpr(.{ .range = .exactly(.isotope, @intCast(iso)) });
            // An isotope directly before an element, `#n` or `H` forms one
            // primitive with it, so `!13C` negates both.
            if (self.peek() == '#') {
                return self.b.atomBoth(isotope, try self.atomicNumber());
            }
            if (bracketSymbol(self.rest())) |tok| {
                self.pos += tok.len;
                return self.b.atomBoth(isotope, try self.b.atomExpr(tok.expr));
            }
            if (self.peek() == 'H') {
                return self.b.atomExpr(.{ .both = .{ isotope, try self.hydrogenCount(extras) } });
            }
            return isotope;
        }

        if (bracketSymbol(self.rest())) |tok| {
            self.pos += tok.len;
            return self.b.atomExpr(tok.expr);
        }

        switch (c) {
            '#' => return self.atomicNumber(),
            'H' => return self.hydrogenCount(extras),
            'D' => return self.counted(.degree, .{ .range = .exactly(.degree, 1) }),
            'd' => return self.counted(.heavy_degree, .{ .range = .exactly(.heavy_degree, 1) }),
            'X' => return self.counted(.total_degree, .{ .range = .exactly(.total_degree, 1) }),
            'v' => return self.counted(.valence, .{ .range = .exactly(.valence, 1) }),
            'R' => return self.counted(.ring_count, .{ .range = .atLeast(.ring_count, 1) }),
            'r' => return self.counted(.min_ring_size, .{ .range = .atLeast(.ring_count, 1) }),
            'k' => return self.ringSize(),
            'x' => return self.counted(.ring_bond_count, .{ .range = .atLeast(.ring_bond_count, 1) }),
            'h' => return self.counted(.implicit_h, .{ .range = .atLeast(.implicit_h, 1) }),
            'z' => return self.counted(.hetero_neighbors, .{ .range = .atLeast(.hetero_neighbors, 1) }),
            'Z' => return self.counted(.aliphatic_hetero_neighbors, .{ .range = .atLeast(.aliphatic_hetero_neighbors, 1) }),
            '+', '-' => {
                if (self.peekAt(1) == '{') {
                    self.pos += 1;
                    const prop: AtomProp = if (c == '+') .charge else .negative_charge;
                    return self.b.atomExpr((try self.rangeSuffix(prop)).?);
                }
                const charge = (try self.chargeSpec()).?;
                return self.b.atomExpr(.{ .range = .exactly(.charge, charge) });
            },
            '^' => {
                self.pos += 1;
                const d = self.peek() orelse return self.fail(self.pos, "expected hybridization number");
                if (d < '0' or d > '5') return self.fail(self.pos, "hybridization must be 0 to 5");
                self.pos += 1;
                self.uses_hybridization = true;
                return self.b.atomExpr(.{ .range = .exactly(.hybridization, d - '0') });
            },
            '@' => {
                try self.chirality(extras);
                return self.b.atomExpr(.any);
            },
            '$' => {
                if (self.peekAt(1) != '(') return self.fail(start, "expected '(' after '$'");
                self.pos += 2;
                if (self.nesting >= max_nesting) return self.fail(start, "recursive SMARTS nested too deeply");
                self.nesting += 1;
                const sub = try self.pattern(true);
                self.nesting -= 1;
                if (self.peek() != ')') return self.fail(self.pos, "unclosed '$('");
                self.pos += 1;
                // RDKit's own writer appends a serial number it also reads.
                if (self.peek() == '_') {
                    self.pos += 1;
                    const serial = try self.number();
                    if (serial == null or serial.? == 0) return self.fail(self.pos, "expected serial number after '_'");
                }
                return self.b.atomExpr(.{ .recursive = try self.b.addRecursive(sub) });
            },
            else => return self.fail(start, "unknown atom primitive"),
        }
    }

    fn atomicNumber(self: *Parser) ParseError!ExprIdx {
        const start = self.pos;
        self.pos += 1;
        const z = (try self.number()) orelse return self.fail(self.pos, "expected atomic number");
        if (z > element.max_atomic_num) return self.fail(start, "atomic number out of range");
        return self.b.atomExpr(.{ .element = @intCast(z) });
    }

    fn chirality(self: *Parser, extras: *AtomExtras) ParseError!void {
        self.pos += 1;
        var tag: ChiralTag = .ccw;
        if (self.peek() == '@') {
            self.pos += 1;
            tag = .cw;
        } else {
            var p = self.pos;
            while (p < self.input.len and self.input[p] == ' ') p += 1;
            const class: []const u8 = if (p + 2 <= self.input.len) self.input[p .. p + 2] else "";
            const tetrahedral = std.mem.eql(u8, class, "TH");
            const other = std.mem.eql(u8, class, "AL") or std.mem.eql(u8, class, "SP") or
                std.mem.eql(u8, class, "TB") or std.mem.eql(u8, class, "OH");
            if (tetrahedral or other) {
                self.pos = p + 2;
                const permutation = try self.number();
                if (permutation) |n| {
                    if (n == 0) return self.fail(self.pos, "chiral permutation cannot be zero");
                    if (tetrahedral and n > 2) return self.fail(self.pos, "expected @TH1 or @TH2");
                }
                // Non-tetrahedral classes are accepted and ignored.
                tag = if (!tetrahedral or permutation == null) .none else if (permutation.? == 1) .ccw else .cw;
            }
        }
        // The first mark in a bracket wins, wherever it is in the expression.
        if (extras.chiral == .none) extras.chiral = tag;
    }

    // ----------------------------------------------------------------
    // Bond expressions

    const BondExtras = struct {
        first: bool = true,
        dir: BondDir = .none,
        is_double: bool = false,
        reversed: bool = false,
        terms: u32 = 0,
        negations: u32 = 0,
    };

    fn isBondStart(c: u8) bool {
        return switch (c) {
            '-', '=', '#', ':', '~', '@', '/', '\\', '$', '!', '<' => true,
            else => false,
        };
    }

    fn bondExpr(self: *Parser) ParseError!BondSpec {
        var extras: BondExtras = .{};
        const expr = try self.bondSemi(&extras);
        return .{ .expr = expr, .dir = extras.dir, .is_double = extras.is_double, .reversed = extras.reversed };
    }

    fn bondSemi(self: *Parser, extras: *BondExtras) ParseError!ExprIdx {
        var lhs = try self.bondOr(extras);
        while (self.peek() == ';') {
            self.pos += 1;
            const rhs = try self.bondOr(extras);
            lhs = try self.b.bondExpr(.{ .both = .{ lhs, rhs } });
        }
        return lhs;
    }

    fn bondOr(self: *Parser, extras: *BondExtras) ParseError!ExprIdx {
        var lhs = try self.bondAnd(extras);
        while (self.peek() == ',') {
            self.pos += 1;
            const rhs = try self.bondAnd(extras);
            lhs = try self.b.bondExpr(.{ .either = .{ lhs, rhs } });
        }
        return lhs;
    }

    fn bondAnd(self: *Parser, extras: *BondExtras) ParseError!ExprIdx {
        var lhs = try self.bondUnary(extras, false);
        while (self.peek()) |c| {
            if (c == '&') {
                self.pos += 1;
            } else if (!isBondStart(c)) break;
            const rhs = try self.bondUnary(extras, false);
            lhs = try self.b.bondExpr(.{ .both = .{ lhs, rhs } });
        }
        return lhs;
    }

    fn bondUnary(self: *Parser, extras: *BondExtras, negated: bool) ParseError!ExprIdx {
        const c = self.peek() orelse return self.fail(self.pos, "expected a bond symbol");
        if (c == '!') {
            extras.negations += 1;
            if (extras.negations > max_negations) return self.fail(self.pos, "too many '!' in a bond expression");
            self.pos += 1;
            const inner = try self.bondUnary(extras, true);
            return self.b.bondExpr(.{ .not = inner });
        }
        extras.terms += 1;
        if (extras.terms > max_terms) return self.fail(self.pos, "bond expression has too many terms");
        const first = extras.first and !negated;
        extras.first = false;
        var len: usize = 1;
        const expr: BondExpr = switch (c) {
            '-' => if (self.peekAt(1) == '>') blk: {
                len = 2;
                break :blk .{ .order = .dative };
            } else .{ .order = .single },
            '<' => blk: {
                if (self.peekAt(1) != '-') return self.fail(self.pos, "expected '<-'");
                len = 2;
                // The donor is fixed by the first primitive; a later `<-`
                // in the same expression cannot turn the bond around.
                if (first) extras.reversed = true;
                break :blk .{ .order = .dative };
            },
            '=' => blk: {
                if (first) extras.is_double = true;
                break :blk .{ .order = .double };
            },
            '#' => .{ .order = .triple },
            '$' => .{ .order = .quadruple },
            ':' => .{ .order = .aromatic },
            '~' => .any,
            '@' => blk: {
                if (self.peekAt(1) != '{') break :blk .in_ring;
                self.pos += 1;
                const r = (try self.bounds(true)).?;
                len = 0;
                break :blk .{ .ring_count = .{ .min = r.lo orelse 0, .max = r.hi orelse std.math.maxInt(u32) } };
            },
            '/' => blk: {
                if (first) extras.dir = .up;
                break :blk .single_or_aromatic;
            },
            '\\' => blk: {
                // Patterns copied out of string literals often carry a
                // doubled backslash; like RDKit, read it as one.
                if (self.peekAt(1) == '\\') len = 2;
                if (first) extras.dir = .down;
                break :blk .single_or_aromatic;
            },
            else => return self.fail(self.pos, "expected a bond symbol"),
        };
        self.pos += len;
        return self.b.bondExpr(expr);
    }
};

pub const ParseOptions = struct {
    /// Fold hydrogen atoms written as neighbours into hydrogen-count tests
    /// on the atom they hang from (RDKit's `SmartsToMol` `mergeHs`).
    merge_hs: bool = false,
};

/// Parses a SMARTS string into a query owned by `allocator`.
pub fn parse(allocator: Allocator, smarts: []const u8, diag: ?*Diagnostic) ParseError!Query {
    return parseWith(allocator, smarts, diag, .{});
}

pub fn parseWith(allocator: Allocator, smarts: []const u8, diag: ?*Diagnostic, options: ParseOptions) ParseError!Query {
    // Leading whitespace is skipped and the pattern ends at the next
    // whitespace, where RDKit starts reading a name.
    var begin: usize = 0;
    while (begin < smarts.len and smarts[begin] <= ' ') begin += 1;
    var end = begin;
    while (end < smarts.len and smarts[end] > ' ') end += 1;

    var b = try query.Builder.init(allocator);
    errdefer b.deinit();
    var parser: Parser = .{ .b = &b, .input = smarts[0..end], .pos = begin, .diag = diag, .merge_hs = options.merge_hs };
    const top = try parser.pattern(false);
    if (parser.pos != end) return parser.fail(parser.pos, "unbalanced ')'");
    var q = b.finish(top);
    q.uses_hybridization = parser.uses_hybridization;
    return q;
}

const testing = std.testing;

fn expectInvalid(smarts: []const u8) !void {
    try testing.expectError(error.InvalidSmarts, parse(testing.allocator, smarts, null));
}

fn expectValid(smarts: []const u8) !void {
    var q = parse(testing.allocator, smarts, null) catch |err| {
        std.debug.print("rejected: {s}\n", .{smarts});
        return err;
    };
    q.deinit();
}

fn atomExprOf(q: *const Query, atom: AtomIdx) AtomExpr {
    return q.atom_exprs[q.pattern.atoms[atom].expr];
}

fn bondExprOf(q: *const Query, bond: BondIdx) BondExpr {
    return q.bond_exprs[q.pattern.bonds[bond].expr];
}

test "patterns that would nest too deeply are rejected" {
    const a = testing.allocator;
    const cases = [_]struct { head: []const u8, n: usize, mid: []const u8, tail: []const u8 }{
        .{ .head = "[$(", .n = 5000, .mid = "C", .tail = ")]" },
        .{ .head = "!", .n = 50000, .mid = "C]", .tail = "" },
        .{ .head = "C,", .n = 150000, .mid = "N]", .tail = "" },
        .{ .head = "C;", .n = 150000, .mid = "N]", .tail = "" },
    };
    for (cases, 0..) |case, i| {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(a);
        if (i != 0) try text.append(a, '[');
        for (0..case.n) |_| try text.appendSlice(a, case.head);
        try text.appendSlice(a, case.mid);
        if (case.tail.len != 0) for (0..case.n) |_| try text.appendSlice(a, case.tail);
        try testing.expectError(error.InvalidSmarts, parse(a, text.items, null));
    }
    try testing.expectError(error.InvalidSmarts, parse(a, "C" ++ repeat("!", 40) ++ "-C", null));

    // What people write is far below the limits.
    var q = try parse(a, "[$([$([$(C)])])]" ++ "[!!!C;" ++ repeat("C,N,", 100) ++ "O]", null);
    q.deinit();
}

test "atoms, branches and rings" {
    var q = try parse(testing.allocator, "C(=O)[O;H1,-]", null);
    defer q.deinit();
    try testing.expectEqual(@as(u32, 3), q.numAtoms());
    try testing.expectEqual(@as(u32, 2), q.numBonds());
    try testing.expectEqual(AtomExpr{ .aliphatic_element = 6 }, atomExprOf(&q, 0));
    try testing.expectEqual(BondExpr{ .order = .double }, bondExprOf(&q, 0));
    try testing.expectEqual(BondExpr.single_or_aromatic, bondExprOf(&q, 1));
    try testing.expect(atomExprOf(&q, 2) == .both);

    var ring = try parse(testing.allocator, "c1ccc2ccccc2c1", null);
    defer ring.deinit();
    try testing.expectEqual(@as(u32, 10), ring.numAtoms());
    try testing.expectEqual(@as(u32, 11), ring.numBonds());
}

test "operator precedence" {
    // `;` binds loosest, then `,`, then `&` and juxtaposition.
    var q = try parse(testing.allocator, "[C,N&H1;R]", null);
    defer q.deinit();
    const top = atomExprOf(&q, 0);
    try testing.expect(top == .both);
    const either = q.atom_exprs[top.both[0]];
    try testing.expect(either == .either);
    try testing.expectEqual(AtomExpr{ .aliphatic_element = 6 }, q.atom_exprs[either.either[0]]);
    try testing.expect(q.atom_exprs[either.either[1]] == .both);
    try testing.expect(q.atom_exprs[top.both[1]] == .range);

    var neg = try parse(testing.allocator, "[!C!N]", null);
    defer neg.deinit();
    const both = atomExprOf(&neg, 0);
    try testing.expect(both == .both);
    try testing.expect(neg.atom_exprs[both.both[0]] == .not);
    try testing.expect(neg.atom_exprs[both.both[1]] == .not);
}

test "longest token wins inside brackets" {
    var q = try parse(testing.allocator, "[Sc].[Cn].[Nh].[as].[Ha].Sc", null);
    defer q.deinit();
    try testing.expectEqual(AtomExpr{ .element = 21 }, atomExprOf(&q, 0));
    try testing.expectEqual(AtomExpr{ .element = 112 }, atomExprOf(&q, 1));
    // Nh is not in RDKit's symbol table: nitrogen with an implicit hydrogen.
    try testing.expect(atomExprOf(&q, 2) == .both);
    try testing.expectEqual(AtomExpr{ .aromatic_element = 33 }, atomExprOf(&q, 3));
    try testing.expect(atomExprOf(&q, 4) == .both);
    // Outside brackets only the organic subset exists.
    try testing.expectEqual(AtomExpr{ .aliphatic_element = 16 }, atomExprOf(&q, 5));
    try testing.expectEqual(AtomExpr{ .aromatic_element = 6 }, atomExprOf(&q, 6));
}

test "hydrogen atom versus hydrogen count" {
    var q = try parse(testing.allocator, "[H].[2H].[H+].[H:3].[H1].[#6,H].[!H].[H+:1]", null);
    defer q.deinit();
    try testing.expectEqual(AtomExpr{ .element = 1 }, atomExprOf(&q, 0));
    try testing.expect(atomExprOf(&q, 1) == .both);
    try testing.expect(atomExprOf(&q, 2) == .both);
    try testing.expectEqual(AtomExpr{ .element = 1 }, atomExprOf(&q, 3));
    try testing.expectEqual(@as(u32, 3), q.pattern.atoms[3].atom_map);
    try testing.expectEqual(AtomExpr{ .range = .exactly(.h_count, 1) }, atomExprOf(&q, 4));
    try testing.expect(atomExprOf(&q, 5) == .either);
    try testing.expect(atomExprOf(&q, 6) == .not);
    try testing.expectEqual(@as(u32, 1), q.pattern.atoms[7].atom_map);
}

test "counted primitives and ranges" {
    var q = try parse(testing.allocator, "[D].[R].[R0].[r].[r5].[x].[h].[D{2-3}].[X{-2}].[+{1-}].[--].[+2].[v4].[13]", null);
    defer q.deinit();
    const Range = AtomExpr.Range;
    const expected = [_]Range{
        .exactly(.degree, 1),
        .atLeast(.ring_count, 1),
        .exactly(.ring_count, 0),
        .atLeast(.ring_count, 1),
        .exactly(.min_ring_size, 5),
        .atLeast(.ring_bond_count, 1),
        .atLeast(.implicit_h, 1),
        .{ .prop = .degree, .min = 2, .max = 3 },
        .{ .prop = .total_degree, .min = std.math.minInt(i32), .max = 2 },
        .atLeast(.charge, 1),
        .exactly(.charge, -2),
        .exactly(.charge, 2),
        .exactly(.valence, 4),
        .exactly(.isotope, 13),
    };
    for (expected, 0..) |r, i| {
        try testing.expectEqual(AtomExpr{ .range = r }, atomExprOf(&q, @intCast(i)));
    }
}

test "bond expressions" {
    var q = try parse(testing.allocator, "C-,=C!@C=;@C~C:C#C/C\\C", null);
    defer q.deinit();
    try testing.expect(bondExprOf(&q, 0) == .either);
    try testing.expect(bondExprOf(&q, 1) == .not);
    try testing.expect(bondExprOf(&q, 2) == .both);
    try testing.expectEqual(BondExpr.any, bondExprOf(&q, 3));
    try testing.expectEqual(BondExpr{ .order = .aromatic }, bondExprOf(&q, 4));
    try testing.expectEqual(BondExpr{ .order = .triple }, bondExprOf(&q, 5));
    try testing.expectEqual(BondDir.up, q.pattern.bonds[6].dir);
    try testing.expectEqual(BondDir.down, q.pattern.bonds[7].dir);
    try testing.expect(q.pattern.bonds[2].is_double);
}

test "ring closure bonds: the first specification wins" {
    var q = try parse(testing.allocator, "C=1CC#1.C1CC=1.C~1CC1", null);
    defer q.deinit();
    const p = &q.pattern;
    try testing.expectEqual(BondExpr{ .order = .double }, q.bond_exprs[p.bonds[2].expr]);
    try testing.expectEqual(BondExpr{ .order = .double }, q.bond_exprs[p.bonds[5].expr]);
    // Written at the closing atom, so the bond starts there.
    try testing.expectEqual(@as(AtomIdx, 5), p.bonds[5].begin);
    try testing.expectEqual(BondExpr.any, q.bond_exprs[p.bonds[8].expr]);
}

test "recursive environments are flattened" {
    var q = try parse(testing.allocator, "[$(C(=O)[$(N-C)]);!$(C.O)]C", null);
    defer q.deinit();
    try testing.expectEqual(@as(usize, 3), q.recursive.len);
    // Inner environments are finished, and therefore numbered, first.
    try testing.expectEqual(@as(u32, 2), q.recursive[0].numAtoms());
    try testing.expectEqual(@as(u32, 3), q.recursive[1].numAtoms());
    try testing.expectEqual(@as(AtomIdx, 0), q.recursive[1].plan[0].atom);
    try testing.expectEqual(@as(u32, 2), q.numAtoms());
}

test "chirality is stored relative to the bond list" {
    // All describe the same arrangement of F, Cl, Br around the centre.
    const same = [_][]const u8{
        "F[C@H](Cl)Br",
        "F[C@](Cl)Br",
        "[C@@H](F)(Cl)Br",
        "[C@](F)(Cl)Br",
        "F[C@@](Br)Cl",
        "[C@;H1](F)(Cl)Br",
        "F[C@]1Br.Cl1",
    };
    for (same) |smarts| {
        var q = try parse(testing.allocator, smarts, null);
        defer q.deinit();
        const p = &q.pattern;
        var centre: AtomIdx = 0;
        while (p.atoms[centre].chiral_tag == .none) centre += 1;
        // Order the three bonds F, Cl, Br and compare parities.
        var rank: [3]u8 = undefined;
        for (p.bondsOf(centre), 0..) |bi, i| {
            const nbr = p.bonds[bi].other(centre);
            rank[i] = switch (q.atom_exprs[p.atoms[nbr].expr].aliphatic_element) {
                9 => 0,
                17 => 1,
                35 => 2,
                else => unreachable,
            };
        }
        var inversions: usize = 0;
        for (0..3) |i| {
            for (i + 1..3) |j| {
                if (rank[i] > rank[j]) inversions += 1;
            }
        }
        const tag = if (inversions % 2 == 1) p.atoms[centre].chiral_tag.flipped() else p.atoms[centre].chiral_tag;
        testing.expectEqual(ChiralTag.ccw, tag) catch |err| {
            std.debug.print("pattern: {s}\n", .{smarts});
            return err;
        };
    }

    var q = try parse(testing.allocator, "[C@@,N]C.[C@TH2].[C@SP1].[C@]", null);
    defer q.deinit();
    try testing.expectEqual(ChiralTag.cw, q.pattern.atoms[0].chiral_tag);
    try testing.expectEqual(ChiralTag.cw, q.pattern.atoms[2].chiral_tag);
    try testing.expectEqual(ChiralTag.none, q.pattern.atoms[3].chiral_tag);
    try testing.expectEqual(ChiralTag.ccw, q.pattern.atoms[4].chiral_tag);
}

test "double bond stereo from directions" {
    var trans = try parse(testing.allocator, "C/C=C/C", null);
    defer trans.deinit();
    try testing.expectEqual(mol_mod.BondStereo.trans, trans.pattern.bonds[1].stereo);
    try testing.expectEqual([2]AtomIdx{ 0, 3 }, trans.pattern.bonds[1].stereo_atoms);

    var cis = try parse(testing.allocator, "C(/C)=C/C", null);
    defer cis.deinit();
    try testing.expectEqual(mol_mod.BondStereo.cis, cis.pattern.bonds[1].stereo);

    // One-sided or not a plain double bond: no stereo.
    var none = try parse(testing.allocator, "C/C=CC.C/C!#C/C", null);
    defer none.deinit();
    for (none.pattern.bonds) |b| try testing.expectEqual(mol_mod.BondStereo.none, b.stereo);
    try testing.expect(!none.pattern.has_stereo_bonds);
}

test "name after whitespace is ignored" {
    var q = try parse(testing.allocator, "  CO\tethanol-like", null);
    defer q.deinit();
    try testing.expectEqual(@as(u32, 2), q.numAtoms());
}

test "accepted and rejected like RDKit" {
    const valid = [_][]const u8{
        "[C;H]",            "[+++]",      "[$(C)_1]",    "C%(12)CC%(12)", "C$C",         "[Cu,Zn]",
        "[^2]",             "[z2]",       "[Z]",         "[d2]",          "[te]",        "[2#6]",
        "[C:1]",            "[HH]",       "C.C",         "[C---]",        "[C+0]",       "[0*]",
        "CC@C",             "C@1CC1",     "C!:;@C",      "C~!@C",         "C\\\\C=C",    "C/,\\C",
        "[Uut]",            "[CH3-:2]",   "[$([$(C)])]", "[C$(C)]",       "[$(C.N)]",    "[+12]",
        "[r6,r5]",          "[D2H]",      "[CH2H3]",     "[@]",           "[C&@@&H]",    "[#6@]",
        "[C@OH1]",          "[C@1]",      "C%12CC%12",   "C0CC0",         "C--C",        "C(-C)",
        "C1.C1",            "[C;H2:3]",   "[!1H]",       "[2H,C]",        "C->[Fe]",     "C<-[Fe]",
        "[r{5-6}]",         "[-{1-}]",    "[R{1-}]",     "C(C.C)C",       "[#0]",        "[CX4](F)(F)F",
        "[!$([#6,#1])]",    "*-!@*",      "[C@H](N)C=O", "[N+](=O)[O-]",  "[O-,S-]",     "[a!c]",
        "[$(*=O),$(*#N)]C", "[si,as,se]", "[K].[V].[Y]", "[W].[U]",       "[C&!$(C=O)]", "[*;R2]",
        "[k]",              "[k5]",       "[k{5-6}]",    "C@{2}C",        "C@{-2}C",     "C@{1-}C",
    };
    for (valid) |smarts| try expectValid(smarts);

    const invalid = [_][]const u8{
        "",         "(C).(C)",   "C/?C=C", "[al]",   "C..C",   "C()C",   "[C:01]", "[C@?]",
        "[#200]",   "[C;]",      "[;C]",   "[C,,N]", "[C!]",   "[]",     "C1CC",   "C12CC12",
        "C11",      "C(C",       "C)C",    "[C",     "C]",     "[C&]",   "[$(]",   "[$()]",
        "[$(C).N]", "[^6]",      "[CL]",   "[cl]",   "H",      "D",      "T",      "[C@TH3]",
        "C%1CC%1",  "C%01CC%01", "-C",     "C-",     "C(=)C",  "C(.C)",  "C.(C)",  "[C:3;H2]",
        "[H{1-2}]", "[Og]",      "[Mc]",   "[j]",    "C(1)C1", "C.1CC1", "[D{2}]", "[D{-}]",
        "C=",       "C((C))",    "C,C",    "C&C",    "C;C",    "[C",     "[$(C)",  "C(C))",
        "[C@TH0]",  "[#]",       "[C:]",   "C<C",    "C-,C",   "C!C",    "[$C]",   "[C@OH0]",
    };
    for (invalid) |smarts| {
        expectInvalid(smarts) catch |err| {
            std.debug.print("accepted: {s}\n", .{smarts});
            return err;
        };
    }
}

test "diagnostic position" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidSmarts, parse(testing.allocator, "CC[Qq]", &diag));
    try testing.expectEqual(@as(usize, 3), diag.pos);
    try testing.expect(diag.message.len > 0);
}

/// `text` written `n` times (the `**` operator before Zig 0.17).
fn repeat(comptime text: []const u8, comptime n: usize) *const [text.len * n]u8 {
    const repeated = comptime blk: {
        var out: [text.len * n]u8 = undefined;
        for (0..n) |i| @memcpy(out[i * text.len ..][0..text.len], text);
        break :blk out;
    };
    return &repeated;
}
