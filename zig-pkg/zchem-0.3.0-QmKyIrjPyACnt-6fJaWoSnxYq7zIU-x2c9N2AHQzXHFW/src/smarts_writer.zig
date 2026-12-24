//! SMARTS writer: the inverse of `smarts.zig` (RDKit's `MolToSmarts`).
//!
//! `write` turns a `query.Query` back into SMARTS text such that parsing
//! the text gives a query that matches the same atoms of every molecule;
//! `writeMol` does the same for a molecule used as a pattern (`query.
//! fromMol`), which is what RDKit's `MolToSmarts` writes for a molecule:
//! `[#6]`, `[#7+]`, explicit bond symbols.
//!
//! Atoms are written in index order: a depth-first walk from the lowest
//! unvisited atom, neighbours in index order, as RDKit writes a query.
//! Expressions are written with the operator of the right precedence (`&`,
//! `,`, `;`). SMARTS has no parentheses inside a bracket, so a
//! subexpression that cannot be written at its place, such as an `or`
//! inside an `and` inside an `or`, is wrapped as a recursive environment of
//! one atom (`$([...])`), which tests the same thing. Primitives without a
//! SMARTS form of their own are rewritten: a hydrogen-count range as a
//! list of counts, the isotope test of a dummy atom (`query.fromMol`) as
//! `0,n`, an element outside the organic subset as `#n&A` or `#n&a`.
//! Unpaired electrons have no SMARTS primitive and are left out, as RDKit
//! leaves them out.
//!
//! Chirality is written for the neighbour order of the output, with the
//! hydrogen position the reader will assume; cis/trans double bonds get
//! `/` and `\` on one single bond at each end (those of the input where it
//! had them).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const query = @import("query.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondDir = mol_mod.BondDir;
const ChiralTag = mol_mod.ChiralTag;
const AtomExpr = query.AtomExpr;
const AtomProp = query.AtomProp;
const BondExpr = query.BondExpr;
const ExprIdx = query.ExprIdx;
const Query = query.Query;
const Pattern = query.Pattern;

const none = std.math.maxInt(u32);

/// Writes `q` as SMARTS. The caller owns the returned string.
pub fn write(allocator: Allocator, q: *const Query) Allocator.Error![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var w = try Writer.init(arena, q);
    try w.writePattern(&q.pattern, false);
    return allocator.dupe(u8, w.out.items);
}

/// Writes a molecule as the SMARTS of the query it makes as a pattern
/// (`query.fromMol`): element, formal charge and isotope of each atom,
/// order of each bond, chirality and cis/trans marks. The caller owns the
/// returned string.
pub fn writeMol(allocator: Allocator, m: *const Mol) Allocator.Error![]u8 {
    var q = try query.fromMol(allocator, m);
    defer q.deinit();
    return write(allocator, &q);
}

/// Precedence levels of the SMARTS operators, tightest first.
const Level = enum(u2) {
    /// A primitive or a negation.
    unary,
    /// `&` (or juxtaposition).
    @"and",
    /// `,`
    @"or",
    /// `;`
    semi,

    fn atMost(self: Level, other: Level) bool {
        return @backingInt(self) <= @backingInt(other);
    }
};

/// What the reader will note about an atom while reading its bracket; see
/// `smarts.AtomExtras`.
const AtomNotes = struct {
    hydrogens: ?u32 = null,
    low_precedence_op: bool = false,
    negation_depth: u32 = 0,
};

/// A literal of a bond expression in disjunctive normal form.
const Literal = struct { expr: BondExpr, negated: bool };

const Writer = struct {
    arena: Allocator,
    q: *const Query,
    out: std.ArrayList(u8) = .empty,
    /// Atom expressions: the query's, followed by the rewritten forms of
    /// primitives that have no SMARTS of their own; `replace` points from
    /// the first to the second.
    atom_exprs: std.ArrayList(AtomExpr) = .empty,
    replace: []ExprIdx,

    fn init(arena: Allocator, q: *const Query) Allocator.Error!Writer {
        var w: Writer = .{ .arena = arena, .q = q, .replace = try arena.alloc(ExprIdx, q.atom_exprs.len) };
        try w.atom_exprs.appendSlice(arena, q.atom_exprs);
        @memset(w.replace, none);
        for (q.atom_exprs, 0..) |e, i| {
            if (try w.lower(e)) |r| w.replace[i] = r;
        }
        return w;
    }

    fn add(self: *Writer, e: AtomExpr) Allocator.Error!ExprIdx {
        try self.atom_exprs.append(self.arena, e);
        return @intCast(self.atom_exprs.items.len - 1);
    }

    fn resolve(self: *const Writer, e: ExprIdx) ExprIdx {
        if (e < self.replace.len and self.replace[e] != none) return self.replace[e];
        return e;
    }

    fn node(self: *const Writer, e: ExprIdx) AtomExpr {
        return self.atom_exprs.items[self.resolve(e)];
    }

    fn exact(self: *Writer, prop: AtomProp, value: i32) Allocator.Error!ExprIdx {
        return self.add(.{ .range = .exactly(prop, value) });
    }

    /// The rewritten form of a primitive SMARTS cannot state, or null.
    fn lower(self: *Writer, e: AtomExpr) Allocator.Error!?ExprIdx {
        switch (e) {
            .aliphatic_element => |z| {
                if (organicSymbol(z) != null) return null;
                return try self.add(.{ .both = .{ try self.add(.{ .element = z }), try self.add(.aliphatic) } });
            },
            .aromatic_element => |z| {
                if (aromaticSymbol(z) != null) return null;
                return try self.add(.{ .both = .{ try self.add(.{ .element = z }), try self.add(.aromatic) } });
            },
            .dummy_isotope => |iso| {
                return try self.add(.{ .either = .{ try self.exact(.isotope, 0), try self.exact(.isotope, iso) } });
            },
            .range => |r| return self.lowerRange(r),
            else => return null,
        }
    }

    fn lowerRange(self: *Writer, r: AtomExpr.Range) Allocator.Error!?ExprIdx {
        const unbounded = AtomExpr.Range.unbounded;
        switch (r.prop) {
            .unsaturated => return null,
            .degree, .heavy_degree, .total_degree, .valence, .ring_count, .min_ring_size, .ring_bond_count, .implicit_h, .hetero_neighbors, .aliphatic_hetero_neighbors => {
                // Counts are never negative.
                if (r.min <= 0 and r.max == unbounded) return try self.add(.any);
                if (r.max < 0 or r.max < r.min) return try self.add(.{ .not = try self.add(.any) });
                return null;
            },
            .charge, .negative_charge => {
                // `+{a-b}` and `-{a-b}` take bounds from zero up.
                if (r.min == r.max or r.min >= 0) return null;
                if (r.max < r.min) return try self.add(.{ .not = try self.add(.any) });
                // The interval of the charge itself; null is open.
                const open_lo = r.min == std.math.minInt(i32);
                const open_hi = r.max == unbounded;
                var lo: ?i64 = if (r.prop == .charge) (if (open_lo) null else r.min) else (if (open_hi) null else -@as(i64, r.max));
                var hi: ?i64 = if (r.prop == .charge) (if (open_hi) null else r.max) else (if (open_lo) null else -@as(i64, r.min));
                if (lo == null and hi == null) return try self.add(.any);
                _ = &lo;
                _ = &hi;
                var parts: [2]ExprIdx = undefined;
                var n: usize = 0;
                if (hi == null or hi.? >= 0) {
                    const min: i32 = @intCast(@max(lo orelse 0, 0));
                    parts[n] = try self.add(.{ .range = .{ .prop = .charge, .min = min, .max = if (hi) |h| @intCast(h) else unbounded } });
                    n += 1;
                }
                if (lo == null or lo.? < 0) {
                    const min: i32 = if (hi != null and hi.? < 0) @intCast(-hi.?) else 1;
                    parts[n] = try self.add(.{ .range = .{ .prop = .negative_charge, .min = min, .max = if (lo) |l| @intCast(-l) else unbounded } });
                    n += 1;
                }
                if (n == 1) return parts[0];
                return try self.add(.{ .either = .{ parts[1], parts[0] } });
            },
            .radical_electrons => return try self.add(.any),
            .h_count, .isotope, .hybridization => {
                const max_value: i32 = if (r.prop == .hybridization) 5 else std.math.maxInt(i32);
                const lo = @max(r.min, 0);
                const hi = @min(r.max, max_value);
                if (lo == r.min and hi == r.max and r.min == r.max) return null;
                if (hi < lo) return try self.add(.{ .not = try self.add(.any) });
                if (r.max == unbounded and r.prop != .hybridization) {
                    // At least `lo`: none of the smaller values.
                    var expr = try self.add(.any);
                    var k: i32 = 0;
                    while (k < lo) : (k += 1) {
                        const neg = try self.add(.{ .not = try self.exact(r.prop, k) });
                        expr = if (k == 0) neg else try self.add(.{ .both = .{ expr, neg } });
                    }
                    return expr;
                }
                var expr = try self.exact(r.prop, lo);
                var k = lo + 1;
                while (k <= hi and k - lo < 64) : (k += 1) {
                    expr = try self.add(.{ .either = .{ expr, try self.exact(r.prop, k) } });
                }
                return expr;
            },
        }
    }

    /// The loosest operator an expression needs at its top, once written.
    fn natural(self: *const Writer, e: ExprIdx) Level {
        return switch (self.node(e)) {
            .both => |c| if (self.natural(c[0]).atMost(.@"and") and self.natural(c[1]).atMost(.@"and")) .@"and" else .semi,
            .either => .@"or",
            else => .unary,
        };
    }

    // ------------------------------------------------------------------
    // Atom expressions

    fn atomExpr(self: *Writer, e: ExprIdx, allowed: Level, notes: *AtomNotes) Allocator.Error!void {
        const level = self.natural(e);
        if (!level.atMost(allowed)) {
            // `$([...])`: a one-atom environment testing the same thing.
            try self.out.appendSlice(self.arena, "$([");
            var inner: AtomNotes = .{};
            try self.atomExpr(e, .semi, &inner);
            try self.out.appendSlice(self.arena, "])");
            return;
        }
        switch (self.node(e)) {
            .both => |c| {
                const sep: u8 = if (level == .@"and") '&' else ';';
                const child_level: Level = if (level == .@"and") .@"and" else .semi;
                if (sep == ';') notes.low_precedence_op = true;
                try self.atomExpr(c[0], child_level, notes);
                try self.out.append(self.arena, sep);
                try self.atomExpr(c[1], child_level, notes);
            },
            .either => |c| {
                notes.low_precedence_op = true;
                try self.atomExpr(c[0], .@"or", notes);
                try self.out.append(self.arena, ',');
                try self.atomExpr(c[1], .@"or", notes);
            },
            .not => |x| {
                try self.out.append(self.arena, '!');
                notes.negation_depth += 1;
                defer notes.negation_depth -= 1;
                try self.atomExpr(x, .unary, notes);
            },
            else => |p| try self.primitive(p, notes),
        }
    }

    fn primitive(self: *Writer, p: AtomExpr, notes: *AtomNotes) Allocator.Error!void {
        const a = self.arena;
        switch (p) {
            .any => try self.out.append(a, '*'),
            .element => |z| try self.out.print(a, "#{d}", .{z}),
            .aliphatic_element => |z| try self.out.appendSlice(a, organicSymbol(z).?),
            .aromatic_element => |z| try self.out.appendSlice(a, aromaticSymbol(z).?),
            .aromatic => try self.out.append(a, 'a'),
            .aliphatic => try self.out.append(a, 'A'),
            .ring_size => |r| {
                if (r.min == r.max) {
                    try self.out.print(a, "k{d}", .{r.min});
                } else if (r.max == std.math.maxInt(u32)) {
                    try self.out.print(a, "k{{{d}-}}", .{r.min});
                } else {
                    try self.out.print(a, "k{{{d}-{d}}}", .{ r.min, r.max });
                }
            },
            .recursive => |r| {
                try self.out.appendSlice(a, "$(");
                try self.writePattern(&self.q.recursive[r], true);
                try self.out.append(a, ')');
            },
            .range => |r| try self.range(r, notes),
            .dummy_isotope, .not, .both, .either => unreachable,
        }
    }

    fn range(self: *Writer, r: AtomExpr.Range, notes: *AtomNotes) Allocator.Error!void {
        const a = self.arena;
        const unbounded = AtomExpr.Range.unbounded;
        switch (r.prop) {
            .h_count => {
                std.debug.assert(r.min == r.max);
                const n: u32 = @intCast(r.min);
                if (notes.negation_depth == 0) {
                    notes.hydrogens = if (notes.hydrogens == null or notes.hydrogens == n) n else 0;
                }
                try self.out.print(a, "H{d}", .{n});
            },
            .isotope => try self.out.print(a, "{d}", .{r.min}),
            .hybridization => try self.out.print(a, "^{d}", .{r.min}),
            .charge, .negative_charge => {
                if (r.min == r.max) {
                    const charge = if (r.prop == .charge) r.min else -r.min;
                    switch (charge) {
                        1 => try self.out.append(a, '+'),
                        -1 => try self.out.append(a, '-'),
                        else => if (charge < 0) try self.out.print(a, "-{d}", .{-charge}) else try self.out.print(a, "+{d}", .{charge}),
                    }
                    return;
                }
                try self.out.append(a, if (r.prop == .charge) '+' else '-');
                try self.bounds(r.min, r.max);
            },
            .radical_electrons => unreachable,
            .unsaturated => {
                // RDKit's `AtomUnsaturated` has no SMARTS primitive: an
                // atom with a multiple or aromatic bond.
                if (r.min > 1 or r.max < 0) {
                    try self.out.appendSlice(a, "!*");
                } else if (r.min >= 1) {
                    try self.out.appendSlice(a, "$(*=,:,#*)");
                } else if (r.max == 0) {
                    try self.out.appendSlice(a, "!$(*=,:,#*)");
                } else {
                    try self.out.append(a, '*');
                }
            },
            else => {
                const letter: u8 = switch (r.prop) {
                    .degree => 'D',
                    .heavy_degree => 'd',
                    .total_degree => 'X',
                    .valence => 'v',
                    .ring_count => 'R',
                    .min_ring_size => 'r',
                    .ring_bond_count => 'x',
                    .implicit_h => 'h',
                    .hetero_neighbors => 'z',
                    .aliphatic_hetero_neighbors => 'Z',
                    else => unreachable,
                };
                try self.out.append(a, letter);
                // The bare forms RDKit writes for "at least one".
                if (r.min == 1 and r.max == unbounded and (letter == 'R' or letter == 'x' or letter == 'h' or letter == 'z' or letter == 'Z')) return;
                if (r.min == r.max) {
                    try self.out.print(a, "{d}", .{r.min});
                } else {
                    try self.bounds(r.min, r.max);
                }
            },
        }
    }

    /// `{a-b}`, `{a-}` or `{-b}` for a count (a negative lower bound is
    /// no bound).
    fn bounds(self: *Writer, min: i32, max: i32) Allocator.Error!void {
        const a = self.arena;
        try self.out.append(a, '{');
        if (min >= 0) try self.out.print(a, "{d}", .{min});
        try self.out.append(a, '-');
        if (max != AtomExpr.Range.unbounded) try self.out.print(a, "{d}", .{max});
        try self.out.append(a, '}');
    }

    // ------------------------------------------------------------------
    // Bond expressions

    fn bondNatural(self: *const Writer, e: ExprIdx) ?Level {
        return switch (self.q.bond_exprs[e]) {
            .both => |c| blk: {
                const l0 = self.bondNatural(c[0]) orelse break :blk null;
                const l1 = self.bondNatural(c[1]) orelse break :blk null;
                break :blk if (l0.atMost(.@"and") and l1.atMost(.@"and")) .@"and" else .semi;
            },
            .either => |c| blk: {
                const l0 = self.bondNatural(c[0]) orelse break :blk null;
                const l1 = self.bondNatural(c[1]) orelse break :blk null;
                break :blk if (l0.atMost(.@"or") and l1.atMost(.@"or")) .@"or" else null;
            },
            .not => |x| if ((self.bondNatural(x) orelse return null) == .unary) .unary else null,
            // Written `-,:`.
            .single_or_aromatic => .@"or",
            else => .unary,
        };
    }

    fn bondExpr(self: *Writer, e: ExprIdx, from_begin: bool) Allocator.Error!void {
        if (self.bondNatural(e) == null) return self.bondDnf(e, from_begin);
        try self.bondTree(e, from_begin);
    }

    fn bondTree(self: *Writer, e: ExprIdx, from_begin: bool) Allocator.Error!void {
        const level = self.bondNatural(e).?;
        switch (self.q.bond_exprs[e]) {
            .both => |c| {
                try self.bondTree(c[0], from_begin);
                try self.out.append(self.arena, if (level == .@"and") '&' else ';');
                try self.bondTree(c[1], from_begin);
            },
            .either => |c| {
                try self.bondTree(c[0], from_begin);
                try self.out.append(self.arena, ',');
                try self.bondTree(c[1], from_begin);
            },
            .not => |x| {
                try self.out.append(self.arena, '!');
                try self.bondTree(x, from_begin);
            },
            else => |p| try self.bondPrimitive(p, from_begin),
        }
    }

    fn bondPrimitive(self: *Writer, p: BondExpr, from_begin: bool) Allocator.Error!void {
        const a = self.arena;
        switch (p) {
            .any => try self.out.append(a, '~'),
            .order => |o| try self.out.appendSlice(a, switch (o) {
                .single => "-",
                .double => "=",
                .triple => "#",
                .quadruple => "$",
                .aromatic => ":",
                .dative => if (from_begin) "->" else "<-",
                // No SMARTS for a zero-order bond; `~` is the nearest.
                .zero => "~",
            }),
            .single_or_aromatic => try self.out.appendSlice(a, "-,:"),
            .in_ring => try self.out.append(a, '@'),
            .ring_count => |r| {
                if (r.min == r.max) {
                    try self.out.print(a, "@{{{d}}}", .{r.min});
                } else {
                    try self.out.append(a, '@');
                    try self.bounds(@intCast(@min(r.min, std.math.maxInt(i32))), if (r.max == std.math.maxInt(u32)) AtomExpr.Range.unbounded else @intCast(@min(r.max, std.math.maxInt(i32) - 1)));
                }
            },
            .not, .both, .either => unreachable,
        }
    }

    /// Writes a bond expression no SMARTS precedence can express as an
    /// `or` of `and`s.
    fn bondDnf(self: *Writer, e: ExprIdx, from_begin: bool) Allocator.Error!void {
        const terms = try self.dnf(self.q.bond_exprs[e], false);
        for (terms, 0..) |term, i| {
            if (i > 0) try self.out.append(self.arena, ',');
            if (term.len == 0) try self.out.append(self.arena, '~');
            for (term, 0..) |lit, j| {
                if (j > 0) try self.out.append(self.arena, '&');
                if (lit.negated) try self.out.append(self.arena, '!');
                try self.bondPrimitive(lit.expr, from_begin);
            }
        }
        // An empty disjunction is false.
        if (terms.len == 0) try self.out.appendSlice(self.arena, "!~");
    }

    fn dnf(self: *Writer, ex: BondExpr, negated: bool) Allocator.Error![]const []const Literal {
        const a = self.arena;
        switch (ex) {
            .not => |x| return self.dnf(self.q.bond_exprs[x], !negated),
            .both, .either => |c| {
                const l = try self.dnf(self.q.bond_exprs[c[0]], negated);
                const r = try self.dnf(self.q.bond_exprs[c[1]], negated);
                return self.combine(l, r, (ex == .both) != negated);
            },
            .single_or_aromatic => {
                const l = try self.dnf(.{ .order = .single }, negated);
                const r = try self.dnf(.{ .order = .aromatic }, negated);
                return self.combine(l, r, negated);
            },
            else => {
                const lit = try a.alloc(Literal, 1);
                lit[0] = .{ .expr = ex, .negated = negated };
                const term = try a.alloc([]const Literal, 1);
                term[0] = lit;
                return term;
            },
        }
    }

    fn combine(self: *Writer, l: []const []const Literal, r: []const []const Literal, conjunction: bool) Allocator.Error![]const []const Literal {
        const a = self.arena;
        if (!conjunction) return std.mem.concat(a, []const Literal, &.{ l, r });
        var out: std.ArrayList([]const Literal) = .empty;
        for (l) |x| {
            for (r) |y| try out.append(a, try std.mem.concat(a, Literal, &.{ x, y }));
        }
        return out.items;
    }

    /// Whether `/` or `\` can stand for the bond: the reader takes them as
    /// single or aromatic.
    fn takesDirection(self: *const Writer, e: ExprIdx) bool {
        return switch (self.q.bond_exprs[e]) {
            .single_or_aromatic => true,
            .order => |o| o == .single or o == .aromatic,
            else => false,
        };
    }

    // ------------------------------------------------------------------
    // Graph

    const Walk = struct {
        visited: []bool,
        preorder: []u32,
        parent_bond: []u32,
        children: []std.ArrayList(BondIdx),
        openings: []std.ArrayList(BondIdx),
        closings: []std.ArrayList(BondIdx),
        /// Direction of each bond read from `begin` to `end`.
        dirs: []BondDir,
        digit_of: []u32,
        digit_used: std.ArrayList(bool) = .empty,
    };

    /// Directions for the single bonds next to cis/trans double bonds: the
    /// pattern's own, and where a double bond has none at an end, one
    /// chosen here.
    fn assignDirections(self: *Writer, p: *const Pattern, dirs: []BondDir) Allocator.Error!void {
        for (p.bonds, dirs) |b, *d| d.* = b.dir;
        for (p.bonds, 0..) |b, bi| {
            if (b.stereo == .none or !b.is_double) continue;
            const ends = [2]AtomIdx{ b.begin, b.end };
            var carrier: [2]u32 = .{ none, none };
            // Direction read from the double bond's atom outwards.
            var outward: [2]BondDir = .{ .none, .none };
            for (ends, 0..) |atom, k| {
                for (p.bondsOf(atom)) |nb| {
                    if (nb == bi or dirs[nb] == .none) continue;
                    carrier[k] = nb;
                    outward[k] = if (p.bonds[nb].begin == atom) dirs[nb] else flip(dirs[nb]);
                    break;
                }
                if (carrier[k] != none) continue;
                // Prefer the reference neighbour, then any single bond.
                for (p.bondsOf(atom)) |nb| {
                    if (nb == bi or !self.takesDirection(p.bonds[nb].expr)) continue;
                    if (carrier[k] == none or p.bonds[nb].other(atom) == b.stereo_atoms[k]) carrier[k] = @intCast(nb);
                }
            }
            if (carrier[0] == none or carrier[1] == none) continue;
            var cis = b.stereo == .cis;
            if (p.bonds[carrier[0]].other(b.begin) != b.stereo_atoms[0]) cis = !cis;
            if (p.bonds[carrier[1]].other(b.end) != b.stereo_atoms[1]) cis = !cis;
            // Cis: the same direction outwards on both ends.
            // A fresh pair starts with `/` read along the first carrier.
            if (outward[0] == .none and outward[1] == .none) outward[0] = if (p.bonds[carrier[0]].begin == b.begin) .up else .down;
            if (outward[0] == .none) outward[0] = if (cis) outward[1] else flip(outward[1]);
            if (outward[1] == .none) outward[1] = if (cis) outward[0] else flip(outward[0]);
            for (ends, 0..) |atom, k| {
                const nb = carrier[k];
                if (dirs[nb] != .none) continue;
                dirs[nb] = if (p.bonds[nb].begin == atom) outward[k] else flip(outward[k]);
            }
        }
    }

    fn writePattern(self: *Writer, p: *const Pattern, rooted: bool) Allocator.Error!void {
        const a = self.arena;
        const n = p.numAtoms();
        var walk: Walk = .{
            .visited = try a.alloc(bool, n),
            .preorder = try a.alloc(u32, n),
            .parent_bond = try a.alloc(u32, n),
            .children = try a.alloc(std.ArrayList(BondIdx), n),
            .openings = try a.alloc(std.ArrayList(BondIdx), n),
            .closings = try a.alloc(std.ArrayList(BondIdx), n),
            .dirs = try a.alloc(BondDir, p.bonds.len),
            .digit_of = try a.alloc(u32, p.bonds.len),
        };
        @memset(walk.visited, false);
        @memset(walk.preorder, none);
        @memset(walk.parent_bond, none);
        @memset(walk.digit_of, none);
        for (walk.children, walk.openings, walk.closings) |*x, *y, *z| {
            x.* = .empty;
            y.* = .empty;
            z.* = .empty;
        }
        try self.assignDirections(p, walk.dirs);

        // Neighbours in atom index order.
        const sorted = try a.alloc([]BondIdx, n);
        for (sorted, 0..) |*s, i| {
            s.* = try a.dupe(BondIdx, p.bondsOf(@intCast(i)));
            const Ctx = struct {
                p: *const Pattern,
                atom: AtomIdx,
                fn lessThan(c: @This(), x: BondIdx, y: BondIdx) bool {
                    return c.p.bonds[x].other(c.atom) < c.p.bonds[y].other(c.atom);
                }
            };
            std.mem.sort(BondIdx, s.*, Ctx{ .p = p, .atom = @intCast(i) }, Ctx.lessThan);
        }

        // A recursive environment is anchored at its atom 0, which is
        // written first anyway: roots go in index order.
        _ = rooted;
        var counter: u32 = 0;
        var first = true;
        var root: AtomIdx = 0;
        while (root < n) : (root += 1) {
            if (walk.visited[root]) continue;
            try self.dfs(p, &walk, sorted, root, &counter);
            if (!first) try self.out.append(a, '.');
            first = false;
            try self.writeComponent(p, &walk, root);
        }
    }

    /// Spanning tree from `root`; bonds back to an atom already on the path
    /// become ring closures, opened at the earlier atom.
    fn dfs(self: *Writer, p: *const Pattern, walk: *Walk, sorted: []const []BondIdx, root: AtomIdx, counter: *u32) Allocator.Error!void {
        const a = self.arena;
        const Frame = struct { atom: AtomIdx, next: u32 = 0 };
        var stack: std.ArrayList(Frame) = .empty;
        var seen_bond = try a.alloc(bool, p.bonds.len);
        @memset(seen_bond, false);
        walk.visited[root] = true;
        walk.preorder[root] = counter.*;
        counter.* += 1;
        try stack.append(a, .{ .atom = root });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const v = top.atom;
            if (top.next >= sorted[v].len) {
                _ = stack.pop();
                continue;
            }
            const bi = sorted[v][top.next];
            top.next += 1;
            if (seen_bond[bi]) continue;
            seen_bond[bi] = true;
            const u = p.bonds[bi].other(v);
            if (walk.visited[u]) {
                // `u` is an ancestor: the ring opens there and closes here.
                try walk.openings[u].append(a, bi);
                try walk.closings[v].append(a, bi);
            } else {
                walk.visited[u] = true;
                walk.preorder[u] = counter.*;
                counter.* += 1;
                walk.parent_bond[u] = bi;
                try walk.children[v].append(a, bi);
                try stack.append(a, .{ .atom = u });
            }
        }
    }

    fn allocDigit(self: *Writer, walk: *Walk) Allocator.Error!u32 {
        for (walk.digit_used.items, 0..) |used, i| {
            if (!used) {
                walk.digit_used.items[i] = true;
                return @intCast(i + 1);
            }
        }
        try walk.digit_used.append(self.arena, true);
        return @intCast(walk.digit_used.items.len);
    }

    fn writeDigit(self: *Writer, digit: u32) Allocator.Error!void {
        if (digit < 10) {
            try self.out.append(self.arena, '0' + @as(u8, @intCast(digit)));
        } else if (digit < 100) {
            try self.out.print(self.arena, "%{d}", .{digit});
        } else {
            try self.out.print(self.arena, "%({d})", .{digit});
        }
    }

    fn writeBond(self: *Writer, p: *const Pattern, walk: *const Walk, bi: BondIdx, from: AtomIdx) Allocator.Error!void {
        const b = p.bonds[bi];
        const from_begin = b.begin == from;
        const dir = walk.dirs[bi];
        if (dir != .none and self.takesDirection(b.expr)) {
            const written = if (from_begin) dir else flip(dir);
            try self.out.append(self.arena, if (written == .up) '/' else '\\');
            return;
        }
        // An unwritten bond is single or aromatic.
        if (self.q.bond_exprs[b.expr] == .single_or_aromatic) return;
        try self.bondExpr(b.expr, from_begin);
    }

    fn writeComponent(self: *Writer, p: *const Pattern, walk: *Walk, root: AtomIdx) Allocator.Error!void {
        const a = self.arena;
        const Frame = struct { atom: AtomIdx, next: u32 = 0, close_paren: bool = false };
        var stack: std.ArrayList(Frame) = .empty;
        try self.writeAtomAndRings(p, walk, root);
        try stack.append(a, .{ .atom = root });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const kids = walk.children[top.atom].items;
            if (top.next >= kids.len) {
                if (top.close_paren) try self.out.append(a, ')');
                _ = stack.pop();
                continue;
            }
            const bi = kids[top.next];
            const last = top.next == kids.len - 1;
            top.next += 1;
            const child = p.bonds[bi].other(top.atom);
            if (!last) try self.out.append(a, '(');
            try self.writeBond(p, walk, bi, top.atom);
            try self.writeAtomAndRings(p, walk, child);
            try stack.append(a, .{ .atom = child, .close_paren = !last });
        }
    }

    fn writeAtomAndRings(self: *Writer, p: *const Pattern, walk: *Walk, idx: AtomIdx) Allocator.Error!void {
        try self.writeAtom(p, walk, idx);
        // The bond goes with the closing digit, as RDKit writes it; the
        // reader then takes it as written from the closing atom.
        for (walk.closings[idx].items) |bi| {
            try self.writeBond(p, walk, bi, idx);
            try self.writeDigit(walk.digit_of[bi]);
        }
        for (walk.openings[idx].items) |bi| {
            const digit = try self.allocDigit(walk);
            walk.digit_of[bi] = digit;
            try self.writeDigit(digit);
        }
        for (walk.closings[idx].items) |bi| walk.digit_used.items[walk.digit_of[bi] - 1] = false;
    }

    /// An atom written without brackets: one organic-subset symbol, `*`,
    /// `a` or `A`.
    fn bareSymbol(self: *const Writer, qa: query.QueryAtom) ?[]const u8 {
        if (qa.chiral_tag != .none or qa.atom_map != 0) return null;
        return switch (self.node(qa.expr)) {
            .any => "*",
            .aromatic => "a",
            .aliphatic => "A",
            .aliphatic_element => |z| organicSymbol(z),
            .aromatic_element => |z| switch (z) {
                5, 6, 7, 8, 15, 16 => aromaticSymbol(z),
                else => null,
            },
            else => null,
        };
    }

    fn writeAtom(self: *Writer, p: *const Pattern, walk: *const Walk, idx: AtomIdx) Allocator.Error!void {
        const a = self.arena;
        const qa = p.atoms[idx];
        if (self.bareSymbol(qa)) |sym| {
            try self.out.appendSlice(a, sym);
            return;
        }
        try self.out.append(a, '[');
        const start = self.out.items.len;
        var notes: AtomNotes = .{};
        try self.atomExpr(qa.expr, .semi, &notes);
        if (qa.chiral_tag != .none) {
            const level = self.natural(qa.expr);
            if (!level.atMost(.@"and")) {
                // `*@;` in front: the mark alone, then the expression.
                try self.out.insertSlice(a, start, "*@;");
                notes.low_precedence_op = true;
            }
            const tag = writtenChirality(p, walk, idx, qa.chiral_tag, notes.hydrogens == 1 and !notes.low_precedence_op);
            const mark: []const u8 = if (tag == .cw) "@@" else "@";
            if (!level.atMost(.@"and")) {
                try self.out.insertSlice(a, start + 1, mark[1..]);
            } else if (self.firstConjunctEnd(qa.expr, start)) |at| {
                // After the first primitive, where RDKit writes it.
                try self.out.insertSlice(a, at, mark);
            } else {
                try self.out.append(a, '&');
                try self.out.appendSlice(a, mark);
            }
        }
        if (qa.atom_map != 0) try self.out.print(a, ":{d}", .{qa.atom_map});
        try self.out.append(a, ']');
    }

    /// End, in the output, of the first primitive of an and-chain written
    /// from `start`, when it is a plain primitive; null otherwise.
    fn firstConjunctEnd(self: *Writer, e: ExprIdx, start: usize) ?usize {
        var cur = e;
        while (true) {
            switch (self.node(cur)) {
                .both => |c| cur = c[0],
                .not, .either, .recursive => return null,
                else => break,
            }
        }
        // Write the primitive again to measure it.
        const saved = self.out.items.len;
        var notes: AtomNotes = .{};
        self.primitive(self.node(cur), &notes) catch return null;
        const len = self.out.items.len - saved;
        self.out.shrinkRetainingCapacity(saved);
        return start + len;
    }
};

fn flip(d: BondDir) BondDir {
    return switch (d) {
        .none => .none,
        .up => .down,
        .down => .up,
    };
}

/// Chirality mark for the neighbour order written: the reader lists the
/// preceding atom, the hydrogen of the bracket when it counts one, ring
/// closures in written order, then branches, and takes any position not
/// listed as the last.
fn writtenChirality(p: *const Pattern, walk: *const Writer.Walk, idx: AtomIdx, tag: ChiralTag, hydrogen_slot: bool) ChiralTag {
    const bonds = p.bondsOf(idx);
    var ref: [8]usize = undefined;
    var n: usize = 0;
    if (walk.parent_bond[idx] != none) {
        ref[n] = std.mem.indexOfScalar(BondIdx, bonds, walk.parent_bond[idx]).?;
        n += 1;
    }
    if (hydrogen_slot) {
        ref[n] = bonds.len;
        n += 1;
    }
    const lists = [_][]const BondIdx{ walk.closings[idx].items, walk.openings[idx].items, walk.children[idx].items };
    for (lists) |list| {
        for (list) |bi| {
            if (n == ref.len) return tag;
            ref[n] = std.mem.indexOfScalar(BondIdx, bonds, bi).?;
            n += 1;
        }
    }
    if (n < 3 or n > 4) return tag;
    var inversions: usize = 0;
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (ref[i] > ref[j]) inversions += 1;
        }
    }
    return if (inversions % 2 == 1) tag.flipped() else tag;
}

fn organicSymbol(z: u8) ?[]const u8 {
    return switch (z) {
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        15 => "P",
        16 => "S",
        17 => "Cl",
        35 => "Br",
        53 => "I",
        else => null,
    };
}

fn aromaticSymbol(z: u8) ?[]const u8 {
    return switch (z) {
        5 => "b",
        6 => "c",
        7 => "n",
        8 => "o",
        15 => "p",
        16 => "s",
        14 => "si",
        33 => "as",
        34 => "se",
        52 => "te",
        else => null,
    };
}

const testing = std.testing;

const test_molecules = [_][]const u8{
    "CC(=O)Oc1ccccc1C(=O)O",                  "C[C@H](N)C(=O)O",       "c1ccc2[nH]ccc2c1",
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "F/C=C/C=C\\Cl",         "[NH3+]CC([O-])=O",
    "C1CC2CCC1CC2",                           "[13CH3]C#N",            "ClC(Br)(I)F",
    "c1ccncc1.[Na+].[Cl-]",                   "CS(=O)(=O)N1CCN(C)CC1", "O=[N+]([O-])c1cccs1",
    "C1=CC=CC=CC=C1",                         "[2H]OC",                "CC[Si](C)(C)O",
};

fn matchCounts(allocator: Allocator, q: *const Query) ![]usize {
    const counts = try allocator.alloc(usize, test_molecules.len);
    errdefer allocator.free(counts);
    for (test_molecules, counts) |smiles, *c| {
        var m = try @import("root.zig").parseSmiles(allocator, smiles, .{});
        defer m.deinit();
        c.* = try @import("substructure.zig").countMatches(allocator, &m, q, .{ .max_matches = 100000 });
    }
    return counts;
}

fn expectSameMatches(q: *const Query, q2: *const Query, label: []const u8) !void {
    const a = testing.allocator;
    const c1 = try matchCounts(a, q);
    defer a.free(c1);
    const c2 = try matchCounts(a, q2);
    defer a.free(c2);
    testing.expectEqualSlices(usize, c1, c2) catch |err| {
        std.debug.print("{s}\n", .{label});
        return err;
    };
}

fn expectRoundTrip(smarts_text: []const u8) !void {
    const smarts = @import("smarts.zig");
    const a = testing.allocator;
    var q = try smarts.parse(a, smarts_text, null);
    defer q.deinit();
    const written = try write(a, &q);
    defer a.free(written);
    var q2 = smarts.parse(a, written, null) catch |err| {
        std.debug.print("{s} -> {s} does not parse\n", .{ smarts_text, written });
        return err;
    };
    defer q2.deinit();
    try expectSameMatches(&q, &q2, written);
    // Writing again gives the same text.
    const again = try write(a, &q2);
    defer a.free(again);
    try testing.expectEqualStrings(written, again);
}

test "written SMARTS match what the original matches" {
    const patterns = [_][]const u8{
        "C(=O)[O;H1,-]",                    "c1ccccc1",                  "[C,N&H1;R]",   "[!C!N]",
        "[$(C(=O)[$(N-C)]);!$(C.O)]C",      "[D2&r6]",                   "[X{2-3}]",     "[+{1-}]",
        "[-{1-}]",                          "[13C]",                     "[#6@H](N)C=O", "C/C=C/C",
        "C-,=C!@C=;@C~C:C#C",               "[k5]",                      "[k{5-6}]",     "C@{2}C",
        "[R2]",                             "[x2]",                      "[h]",          "[z2,Z]",
        "[^2]",                             "[v4]",                      "[C:1]-[O:2]",  "[#7+](=O)[#8-]",
        "[N;!$(N-C=O)]",                    "[$([NX3;H2,H1;!$(NC=O)])]", "C1CC1.O",      "[a;r5,r6]",
        "[!#6;!#1]",                        "[OH1,SH1]",                 "*~*~*",        "[CH3]",
        "[Cl,Br,I]",                        "[N;R0]=[N;R0]C",            "[si]",         "[Na+,K+]",
        "C1CCCCCCCCC1",                     "[C@@](F)(Cl)(Br)I",         "[X{-2}]",      "[r]",
        "[#6]-[#6]1=[#6]-[#6]=[#6]-[#6]=1",
    };
    for (patterns) |p| try expectRoundTrip(p);
}

test "expressions that need a recursive wrapper or a rewritten primitive" {
    const a = testing.allocator;
    var b = try query.Builder.init(a);
    var g: query.GraphBuilder = .{};
    // (C or N) and (H1 or charge -1), or O: no SMARTS precedence fits.
    const c = try b.atomExpr(.{ .aliphatic_element = 6 });
    const n = try b.atomExpr(.{ .aliphatic_element = 7 });
    const h1 = try b.atomExpr(.{ .range = .exactly(.h_count, 1) });
    const minus = try b.atomExpr(.{ .range = .exactly(.charge, -1) });
    const left = try b.atomExpr(.{ .both = .{ try b.atomExpr(.{ .either = .{ c, n } }), try b.atomExpr(.{ .either = .{ h1, minus } }) } });
    const o = try b.atomExpr(.{ .aliphatic_element = 8 });
    _ = try g.addAtom(&b, .{ .expr = try b.atomExpr(.{ .either = .{ left, o } }) });
    // At least two hydrogens and a charge from -1 to 1.
    const h2 = try b.atomExpr(.{ .range = .atLeast(.h_count, 2) });
    const charge = try b.atomExpr(.{ .range = .{ .prop = .charge, .min = -1, .max = 1 } });
    _ = try g.addAtom(&b, .{ .expr = try b.atomExpr(.{ .both = .{ h2, charge } }) });
    _ = try g.addBond(&b, .{ .begin = 0, .end = 1, .expr = try b.bondExpr(.{ .not = try b.bondExpr(.single_or_aromatic) }) });
    const pattern = try g.finish(&b, false);
    var q = b.finish(pattern);
    defer q.deinit();

    const written = try write(a, &q);
    defer a.free(written);
    try testing.expectEqualStrings("[$([C,N;H1,-]),O]!-&!:[!H0&!H1;-,+{0-1}]", written);
    var q2 = try @import("smarts.zig").parse(a, written, null);
    defer q2.deinit();
    try expectSameMatches(&q, &q2, written);
}

test "molecules as SMARTS" {
    const a = testing.allocator;
    const cases = [_][2][]const u8{
        .{ "CCO", "[#6]-[#6]-[#8]" },
        .{ "c1ccccc1[NH3+]", "[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1-[#7&+]" },
        .{ "F/C=C/Cl", "[#9]/[#6]=[#6]/[#17]" },
        .{ "C[C@H](F)Cl", "[#6]-[#6@](-[#9])-[#17]" },
        .{ "[13CH4]", "[#6&13]" },
    };
    for (cases) |case| {
        var m = try @import("root.zig").parseSmiles(a, case[0], .{});
        defer m.deinit();
        const out = try writeMol(a, &m);
        defer a.free(out);
        try testing.expectEqualStrings(case[1], out);
        // Read back, the pattern matches what the molecule as a pattern does.
        var q = try query.fromMol(a, &m);
        defer q.deinit();
        var q2 = try @import("smarts.zig").parse(a, out, null);
        defer q2.deinit();
        try expectSameMatches(&q, &q2, out);
    }
}
