//! The reader behind `Formula.parse`.
//!
//! Grammar (spaces are ignored between tokens):
//!
//!     formula := term (sep term)*          sep: `.` `*` U+00B7 U+2022
//!     term    := [count] item+ [charge]    `5H2O`: the coefficient multiplies
//!     item    := Symbol [count]            `Cl`, `O2`; `D`, `T` are 2H, 3H
//!              | '[' mass Symbol [count] ']' [count]    `[13C]6`
//!              | ('(' | '[' | '{') item+ (')' | ']' | '}') [count]
//!     charge  := '^'? ('+'|'-') [digits] | '^'? digits ('+'|'-') | ('+'+ | '-'+)
//!
//! `SO4 2-`, `SO4-2`, `SO4^2-` and `[Fe(CN)6]3-` give a charge of -2 and -3;
//! `C2H3O2-` is O2 and a charge of -1: digits directly after a symbol are
//! always a count, a digit-first charge needs a space, `^` or a closing
//! bracket before it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const formula_mod = @import("formula.zig");

const Formula = formula_mod.Formula;
const Error = formula_mod.Error;

const Parser = struct {
    allocator: Allocator,
    text: []const u8,
    pos: usize = 0,
    /// Brackets open at `pos`.
    depth: u32 = 0,

    fn peek(self: *const Parser) ?u8 {
        return if (self.pos < self.text.len) self.text[self.pos] else null;
    }

    fn skipSpaces(self: *Parser) void {
        while (self.pos < self.text.len and std.ascii.isWhitespace(self.text[self.pos])) self.pos += 1;
    }

    /// Length of a term separator at `pos`, or 0.
    fn separatorLen(self: *const Parser) usize {
        const rest = self.text[self.pos..];
        if (rest.len == 0) return 0;
        if (rest[0] == '.' or rest[0] == '*') return 1;
        if (std.mem.startsWith(u8, rest, "\u{00B7}")) return 2;
        if (std.mem.startsWith(u8, rest, "\u{2022}")) return 3;
        return 0;
    }

    fn atTermEnd(self: *Parser) bool {
        self.skipSpaces();
        return self.pos >= self.text.len or self.separatorLen() != 0;
    }

    fn digits(self: *Parser, comptime T: type) Error!?T {
        const start = self.pos;
        while (self.pos < self.text.len and std.ascii.isDigit(self.text[self.pos])) self.pos += 1;
        if (self.pos == start) return null;
        return std.fmt.parseInt(T, self.text[start..self.pos], 10) catch error.Overflow;
    }

    fn count(self: *Parser) Error!u32 {
        const start = self.pos;
        const n = (try self.digits(u32)) orelse return 1;
        if (n == 0) {
            self.pos = start;
            return error.InvalidFormula;
        }
        return n;
    }

    /// Reads an element symbol: a two-letter symbol wins over one letter.
    fn symbol(self: *Parser) Error!struct { z: u8, isotope: u16 } {
        const c = self.text[self.pos];
        if (self.pos + 1 < self.text.len and std.ascii.isLower(self.text[self.pos + 1])) {
            if (element.fromSymbol(self.text[self.pos .. self.pos + 2])) |z| {
                self.pos += 2;
                return .{ .z = z, .isotope = 0 };
            }
        }
        self.pos += 1;
        if (element.fromSymbol(self.text[self.pos - 1 .. self.pos])) |z| {
            if (z == 0) return error.UnknownElement;
            return .{ .z = z, .isotope = 0 };
        }
        if (c == 'D') return .{ .z = 1, .isotope = 2 };
        if (c == 'T') return .{ .z = 1, .isotope = 3 };
        return error.UnknownElement;
    }

    fn isotopeBracket(self: *const Parser) bool {
        var i = self.pos + 1;
        const start = i;
        while (i < self.text.len and std.ascii.isDigit(self.text[i])) i += 1;
        return i > start and i < self.text.len and std.ascii.isUpper(self.text[i]);
    }

    fn closer(open: u8) u8 {
        return switch (open) {
            '(' => ')',
            '[' => ']',
            else => '}',
        };
    }

    /// Reads a charge (see the grammar) and requires the term to end.
    fn charge(self: *Parser) Error!i32 {
        if (self.peek() == '^') self.pos += 1;
        var magnitude: i32 = 1;
        var sign: i32 = undefined;
        if (self.peek()) |c| if (std.ascii.isDigit(c)) {
            const n = (try self.digits(u31)).?;
            magnitude = n;
            const s = self.peek() orelse return error.InvalidFormula;
            if (s != '+' and s != '-') return error.InvalidFormula;
            sign = if (s == '+') 1 else -1;
            self.pos += 1;
            if (!self.atTermEnd()) return error.InvalidFormula;
            return sign * magnitude;
        };
        const s = self.peek() orelse return error.InvalidFormula;
        if (s != '+' and s != '-') return error.InvalidFormula;
        sign = if (s == '+') 1 else -1;
        self.pos += 1;
        if (try self.digits(u31)) |n| {
            magnitude = n;
        } else {
            while (self.peek() == s) : (self.pos += 1) magnitude += 1;
        }
        if (!self.atTermEnd()) return error.InvalidFormula;
        return sign * magnitude;
    }

    /// Items up to the closing bracket `close` (consumed), or, with `close`
    /// 0, to the end of the term.
    fn sequence(self: *Parser, close: u8) Error!Formula {
        var f = Formula.init(self.allocator);
        errdefer f.deinit();
        while (true) {
            self.skipSpaces();
            const c = self.peek() orelse {
                if (close != 0) return error.InvalidFormula;
                return f;
            };
            if (close == 0 and self.separatorLen() != 0) return f;
            if (std.ascii.isUpper(c)) {
                const sym = try self.symbol();
                try f.addAtoms(sym.z, sym.isotope, try self.count());
            } else if (c == '[' and self.isotopeBracket()) {
                self.pos += 1;
                const a = (try self.digits(u16)).?;
                if (self.peek() == null or !std.ascii.isUpper(self.text[self.pos])) return error.InvalidFormula;
                const sym = try self.symbol();
                if (sym.isotope != 0 and sym.isotope != a) return error.UnknownIsotope;
                if (element.isotopeMass(sym.z, a) == null) return error.UnknownIsotope;
                const inner = try self.count();
                if (self.peek() != ']') return error.InvalidFormula;
                self.pos += 1;
                try f.addAtoms(sym.z, a, std.math.mul(u32, inner, try self.count()) catch return error.Overflow);
            } else if (c == '(' or c == '[' or c == '{') {
                if (self.depth >= formula_mod.max_nesting) return error.NestingTooDeep;
                self.pos += 1;
                self.depth += 1;
                var inner = try self.sequence(closer(c));
                defer inner.deinit();
                self.depth -= 1;
                if (close == 0 and f.entries.items.len == 0 and self.chargeFollows()) {
                    try f.add(&inner);
                    f.charge += try self.charge();
                    return f;
                }
                try inner.mul(try self.count());
                try f.add(&inner);
            } else if (c == ')' or c == ']' or c == '}') {
                if (c != close) return error.InvalidFormula;
                self.pos += 1;
                return f;
            } else if (close == 0 and (c == '+' or c == '-' or c == '^' or std.ascii.isDigit(c))) {
                f.charge += try self.charge();
                return f;
            } else return error.InvalidFormula;
        }
    }

    /// After a closing bracket that opens the term: do digits and a sign
    /// follow? Then they are a charge, not a count (`[Fe(CN)6]3-`).
    fn chargeFollows(self: *Parser) bool {
        var i = self.pos;
        while (i < self.text.len and std.ascii.isDigit(self.text[i])) i += 1;
        if (i == self.pos or i >= self.text.len) return false;
        return self.text[i] == '+' or self.text[i] == '-';
    }
};

pub fn parse(allocator: Allocator, text: []const u8) Error!Formula {
    var p: Parser = .{ .allocator = allocator, .text = text };
    var total = Formula.init(allocator);
    errdefer total.deinit();
    while (true) {
        p.skipSpaces();
        const k: u32 = if (p.peek()) |c| if (std.ascii.isDigit(c)) blk: {
            const n = (try p.digits(u32)).?;
            if (n == 0) return error.InvalidFormula;
            break :blk n;
        } else 1 else 1;
        var term = try p.sequence(0);
        defer term.deinit();
        if (term.entries.items.len == 0) return error.InvalidFormula;
        try term.mul(k);
        try total.add(&term);
        p.skipSpaces();
        const sep = p.separatorLen();
        if (sep == 0) break;
        p.pos += sep;
    }
    if (p.pos < text.len) return error.InvalidFormula;
    return total;
}
