//! DeepSMILES (O'Boyle and Dalke, ChemRxiv 2018): SMILES rewritten for
//! machine learning, a port of the `deepsmiles` package 1.0
//! (`baoilleach/deepsmiles`, NextMove Software, MIT licence).
//!
//! Two independent changes, chosen with `Options`:
//!
//! - `rings`: a ring closure is written once, at the closing atom, as the
//!   ring size (`c1ccccc1` is `cccccc6`), so there are no paired digits.
//!   Sizes of 10 and more are `%10`, of 100 and more `%(100)`.
//! - `branches`: no opening parentheses; a branch is closed by as many `)`
//!   as it has atoms on its main path (`C(C)C` is `CC)C`).
//!
//! Both work on text, as the reference does: the encoder expects SMILES as a
//! toolkit writes it (one bond symbol per bond, ring-closure digits after
//! the atom), and the decoder writes SMILES whose ring-closure digits are
//! numbered afresh in the order they are closed. Tetrahedral marks are
//! inverted where moving a ring-closure digit changes the neighbour order.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Options = struct {
    rings: bool = true,
    branches: bool = true,
};

pub const Error = error{
    OutOfMemory,
    InvalidSmiles,
    InvalidDeepSmiles,
    /// A ring opens inside a branch that is closed before the ring is
    /// (`CC(C1CC)CC1`). A ring size counts back along the path to the
    /// closing atom, which does not lead to such an opening, so DeepSMILES
    /// cannot say it. The package writes a size anyway, negative or
    /// pointing at the wrong atom.
    RingOutsidePath,
};

/// Where and why a conversion failed.
pub const Diagnostic = struct {
    pos: usize = 0,
    message: []const u8 = "",
};

const bond_chars = "-=#$:\\/";

fn isBondChar(c: u8) bool {
    return std.mem.indexOfScalar(u8, bond_chars, c) != null;
}

fn isRingSymbol(c: u8) bool {
    return std.ascii.isDigit(c) or c == '%';
}

fn fail(diag: ?*Diagnostic, err: Error, pos: usize, message: []const u8) Error {
    if (diag) |d| d.* = .{ .pos = pos, .message = message };
    return err;
}

/// The bond symbol right before position `i`, or "".
fn bondBefore(text: []const u8, i: usize) []const u8 {
    if (i > 0 and isBondChar(text[i - 1])) return text[i - 1 .. i];
    return "";
}

fn appendRingNumber(allocator: Allocator, out: *std.ArrayList(u8), n: usize) Allocator.Error!void {
    if (n < 10) {
        try out.print(allocator, "{d}", .{n});
    } else if (n < 100) {
        try out.print(allocator, "%{d}", .{n});
    } else {
        try out.print(allocator, "%({d})", .{n});
    }
}

// ---------------------------------------------------------------------------
// Encoding (`encode.py`)

const BondClosure = struct {
    open: bool,
    /// Position of the symbol in the SMILES.
    pos: usize,
    /// For an opening: position of the closing symbol.
    close_pos: usize = 0,
    /// For a closing: the text written.
    text: []const u8 = "",
};

const RingOpening = struct {
    key: []const u8,
    depth: usize,
    /// The branch level the opening atom is on.
    level: usize,
    bond: []const u8,
    token: usize,
    pos: usize,
};

/// `invertStereo`: `@` and `@@` swapped.
fn invertStereo(allocator: Allocator, out: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        try out.append(allocator, text[i]);
        if (text[i] == '@') {
            if (i + 1 < text.len and text[i + 1] == '@') {
                i += 1;
            } else {
                try out.append(allocator, '@');
            }
        }
    }
}

/// `shouldInvertStereo`: whether the ring-closure symbols of one atom, once
/// moved (openings to where their ring closes, closings kept), are an odd
/// permutation of the order they were written in.
fn shouldInvertStereo(allocator: Allocator, info: []const BondClosure) Allocator.Error!bool {
    if (info.len <= 1) return false;
    const Entry = struct { pos: usize, kind: u1, key: usize };
    const data = try allocator.alloc(Entry, info.len);
    defer allocator.free(data);
    for (info, data) |bc, *d| {
        d.* = if (bc.open) .{ .pos = bc.pos, .kind = 1, .key = bc.close_pos } else .{ .pos = bc.pos, .kind = 0, .key = bc.pos };
    }
    std.sort.insertion(Entry, data, {}, struct {
        fn lessThan(_: void, a: Entry, b: Entry) bool {
            if (a.kind != b.kind) return a.kind < b.kind;
            return a.key < b.key;
        }
    }.lessThan);
    var out_of_order: usize = 0;
    for (0..data.len) |i| {
        for (i + 1..data.len) |j| {
            if (data[i].pos > data[j].pos) out_of_order += 1;
        }
    }
    return out_of_order % 2 == 1;
}

/// SMILES to DeepSMILES. The caller owns the result.
pub fn encode(allocator: Allocator, smiles: []const u8, options: Options, diag: ?*Diagnostic) Error![]u8 {
    if (!options.rings and !options.branches) return allocator.dupe(u8, smiles);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    var tokens: std.ArrayList([]const u8) = .empty;
    // Atoms per branch level; the total is the distance from the first atom
    // along the shortest path.
    const Level = struct { id: usize, atoms: usize };
    var levels: std.ArrayList(Level) = .empty;
    var next_level: usize = 1;
    try levels.append(scratch, .{ .id = 0, .atoms = 0 });
    var openings: std.ArrayList(RingOpening) = .empty;
    var closures: std.AutoHashMapUnmanaged(usize, std.ArrayList(BondClosure)) = .empty;

    var i: usize = 0;
    while (i < smiles.len) : (i += 1) {
        const x = smiles[i];
        if (x == ')') {
            if (levels.items.len < 2) return fail(diag, error.InvalidSmiles, i, "')' without '('");
            const last = levels.pop().?.atoms;
            if (options.branches) {
                const t = try scratch.alloc(u8, last);
                @memset(t, ')');
                try tokens.append(scratch, t);
            } else try tokens.append(scratch, ")");
        } else if (x == '(') {
            try levels.append(scratch, .{ .id = next_level, .atoms = 0 });
            next_level += 1;
            if (!options.branches) try tokens.append(scratch, "(");
        } else if (isBondChar(x)) {
            // Written with what follows.
        } else if (std.ascii.isDigit(x) or x == '%') {
            const bond = bondBefore(smiles, i);
            if (!options.rings) {
                try tokens.append(scratch, try std.mem.concat(scratch, u8, &.{ bond, smiles[i .. i + 1] }));
                continue;
            }
            var depth: usize = 0;
            for (levels.items) |l| depth += l.atoms;
            var key: []const u8 = smiles[i .. i + 1];
            if (x == '%') {
                if (i + 1 >= smiles.len) return fail(diag, error.InvalidSmiles, i, "'%' at the end");
                if (smiles[i + 1] != '(') {
                    if (i + 3 > smiles.len) return fail(diag, error.InvalidSmiles, i, "'%' needs two digits");
                    key = smiles[i .. i + 3];
                    i += 2;
                } else {
                    const close = std.mem.indexOfScalarPos(u8, smiles, i + 1, ')') orelse
                        return fail(diag, error.InvalidSmiles, i, "'%(' without ')'");
                    key = smiles[i..close];
                    i = close;
                }
            }
            const found = for (openings.items, 0..) |o, k| {
                if (std.mem.eql(u8, o.key, key)) break k;
            } else null;
            if (found) |k| {
                const o = openings.orderedRemove(k);
                // Deliberately not the package, which writes the difference
                // of the depths whatever it is.
                const on_path = for (levels.items) |l| {
                    if (l.id == o.level) break true;
                } else false;
                if (!on_path) return fail(diag, error.RingOutsidePath, i, "ring opened in a branch closed before it");
                const size = depth - o.depth + 1;
                var out_bond = bond;
                if (out_bond.len == 0) {
                    out_bond = o.bond;
                    if (std.mem.eql(u8, out_bond, "\\")) out_bond = "/" else if (std.mem.eql(u8, out_bond, "/")) out_bond = "\\";
                }
                if (std.mem.indexOfScalar(u8, tokens.items[o.token], '@') != null) {
                    const e = try closures.getOrPutValue(scratch, o.token, .empty);
                    try e.value_ptr.append(scratch, .{ .open = true, .pos = o.pos, .close_pos = i });
                }
                var text: std.ArrayList(u8) = .empty;
                try text.appendSlice(scratch, out_bond);
                try appendRingNumber(scratch, &text, size);
                if (tokens.items.len == 0) return fail(diag, error.InvalidSmiles, i, "ring closure before any atom");
                const e = try closures.getOrPutValue(scratch, tokens.items.len - 1, .empty);
                try e.value_ptr.append(scratch, .{ .open = false, .pos = i, .text = text.items });
            } else {
                if (tokens.items.len == 0) return fail(diag, error.InvalidSmiles, i, "ring closure before any atom");
                try openings.append(scratch, .{
                    .key = key,
                    .depth = depth,
                    .level = levels.items[levels.items.len - 1].id,
                    .bond = bond,
                    .token = tokens.items.len - 1,
                    .pos = i,
                });
            }
        } else {
            const bond = bondBefore(smiles, i);
            levels.items[levels.items.len - 1].atoms += 1;
            var symbol: []const u8 = smiles[i .. i + 1];
            if (x == '[') {
                const close = std.mem.indexOfScalarPos(u8, smiles, i, ']') orelse
                    return fail(diag, error.InvalidSmiles, i, "'[' without ']'");
                symbol = smiles[i .. close + 1];
                i = close;
            } else if (i + 1 < smiles.len and (std.mem.eql(u8, smiles[i .. i + 2], "Cl") or std.mem.eql(u8, smiles[i .. i + 2], "Br"))) {
                symbol = smiles[i .. i + 2];
                i += 1;
            }
            try tokens.append(scratch, try std.mem.concat(scratch, u8, &.{ bond, symbol }));
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (tokens.items, 0..) |t, k| {
        const info = closures.get(k) orelse {
            try out.appendSlice(allocator, t);
            continue;
        };
        if (try shouldInvertStereo(scratch, info.items)) try invertStereo(allocator, &out, t) else try out.appendSlice(allocator, t);
        for (info.items) |bc| {
            if (!bc.open) try out.appendSlice(allocator, bc.text);
        }
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Decoding (`decode.py`)

/// A number of decimal digits (`int(...)`).
fn parseNumber(text: []const u8) ?usize {
    if (text.len == 0) return null;
    for (text) |c| {
        if (!std.ascii.isDigit(c)) return null;
    }
    return std.fmt.parseInt(usize, text, 10) catch null;
}

/// The size of the ring-closure symbol at `i` (a digit, `%nn` or `%(n)`),
/// and the position of its last character.
fn ringSize(text: []const u8, i: usize, diag: ?*Diagnostic) Error!struct { size: usize, end: usize } {
    if (text[i] != '%') return .{ .size = text[i] - '0', .end = i };
    if (i + 1 >= text.len) return fail(diag, error.InvalidDeepSmiles, i, "'%' should be followed by two digits");
    if (text[i + 1] == '(') {
        const close = std.mem.indexOfScalarPos(u8, text, i + 2, ')') orelse
            return fail(diag, error.InvalidDeepSmiles, i, "'%(' is missing the corresponding close parenthesis");
        const n = parseNumber(text[i + 2 .. close]) orelse return fail(diag, error.InvalidDeepSmiles, i, "'%(' needs a number");
        return .{ .size = n, .end = close };
    }
    const n = parseNumber(text[i + 1 .. @min(i + 3, text.len)]) orelse
        return fail(diag, error.InvalidDeepSmiles, i, "'%' should be followed by two digits");
    return .{ .size = n, .end = i + 2 };
}

const Tree = struct {
    scratch: Allocator,
    nodes: std.ArrayList(std.ArrayList(u8)) = .empty,
    children: std.ArrayList(std.ArrayList(usize)) = .empty,
    parent: std.ArrayList(?usize) = .empty,
    rc_digit: usize = 0,

    fn addNode(self: *Tree, text: []const u8) Allocator.Error!usize {
        var t: std.ArrayList(u8) = .empty;
        try t.appendSlice(self.scratch, text);
        try self.nodes.append(self.scratch, t);
        try self.children.append(self.scratch, .empty);
        try self.parent.append(self.scratch, null);
        return self.nodes.items.len - 1;
    }

    fn addEdge(self: *Tree, from: usize, to: usize) Allocator.Error!void {
        try self.children.items[from].append(self.scratch, to);
        self.parent.items[to] = from;
    }

    /// `Tree.add_ring_closure`. `from` is null for Python's index -1
    /// before the first atom.
    fn addRingClosure(self: *Tree, from_opt: ?usize, size: usize, bond: []const u8) Allocator.Error!bool {
        // Python's -1 is the last node.
        const from = from_opt orelse (if (self.nodes.items.len > 0) self.nodes.items.len - 1 else return false);
        if (from_opt == null and size > 1) return false;
        var curr = from;
        var k: usize = 1;
        while (k < size) : (k += 1) curr = self.parent.items[curr] orelse return false;
        self.rc_digit += 1;
        var symbol: std.ArrayList(u8) = .empty;
        try appendRingNumber(self.scratch, &symbol, self.rc_digit);
        try self.nodes.items[from].appendSlice(self.scratch, bond);
        try self.nodes.items[from].appendSlice(self.scratch, symbol.items);
        try self.nodes.items[curr].appendSlice(self.scratch, symbol.items);
        return true;
    }

    fn write(self: *const Tree, allocator: Allocator, out: *std.ArrayList(u8), node: usize) Allocator.Error!void {
        var n = node;
        while (true) {
            try out.appendSlice(allocator, self.nodes.items[n].items);
            const kids = self.children.items[n].items;
            if (kids.len == 0) return;
            for (kids[0 .. kids.len - 1]) |c| {
                try out.append(allocator, '(');
                try self.write(allocator, out, c);
                try out.append(allocator, ')');
            }
            n = kids[kids.len - 1];
        }
    }
};

/// `decode_branches`.
fn decodeBranches(allocator: Allocator, text: []const u8, rings: bool, diag: ?*Diagnostic) Error![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    var tree: Tree = .{ .scratch = scratch };
    var stack: std.ArrayList(usize) = .empty;
    var idx: ?usize = null;

    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const x = text[i];
        if (x == ')') {
            if (stack.items.len == 0) return fail(diag, error.InvalidDeepSmiles, i, "too many close parentheses");
            _ = stack.pop();
        } else if (isBondChar(x)) {
            // Taken with what follows.
        } else if (isRingSymbol(x)) {
            if (i == 0) return fail(diag, error.InvalidDeepSmiles, i, "ring closure not allowed as first character");
            const bond = bondBefore(text, i);
            const r = try ringSize(text, i, diag);
            i = r.end;
            if (!try tree.addRingClosure(idx, r.size, bond)) {
                return fail(diag, error.InvalidDeepSmiles, i, "no atom on which to place the ring opening");
            }
        } else {
            const bond = bondBefore(text, i);
            var symbol: []const u8 = text[i .. i + 1];
            if (i + 1 < text.len and ((x == 'C' and text[i + 1] == 'l') or (x == 'B' and text[i + 1] == 'r'))) {
                symbol = text[i .. i + 2];
                i += 1;
            } else if (x == '[') {
                const close = std.mem.indexOfScalarPos(u8, text, i, ']') orelse
                    return fail(diag, error.InvalidDeepSmiles, i, "'[' without ']'");
                symbol = text[i .. close + 1];
                i = close;
            }
            const node = try tree.addNode(try std.mem.concat(scratch, u8, &.{ bond, symbol }));
            idx = node;
            if (!rings) {
                // Ring-closure digits stay with their atom.
                var j = i + 1;
                while (j < text.len and (isRingSymbol(text[j]) or (isBondChar(text[j]) and j + 1 < text.len and isRingSymbol(text[j + 1])))) j += 1;
                if (j > i + 1) {
                    try tree.nodes.items[node].appendSlice(scratch, text[i + 1 .. j]);
                    i = j - 1;
                }
            }
            if (stack.items.len > 0) try tree.addEdge(stack.items[stack.items.len - 1], node);
            try stack.append(scratch, node);
        }
    }
    if (tree.nodes.items.len == 0) return fail(diag, error.InvalidDeepSmiles, text.len, "no atoms");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try tree.write(allocator, &out, 0);
    return out.toOwnedSlice(allocator);
}

/// `decode_only_rings`.
fn decodeOnlyRings(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) Error![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    var levels: std.ArrayList(std.ArrayList(usize)) = .empty;
    try levels.append(scratch, .empty);
    var tokens: std.ArrayList(std.ArrayList(u8)) = .empty;
    var closures: std.AutoHashMapUnmanaged(usize, std.ArrayList(u8)) = .empty;
    var digit: usize = 1;

    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const x = text[i];
        if (x == ')') {
            if (levels.items.len < 2) return fail(diag, error.InvalidDeepSmiles, i, "')' without '('");
            _ = levels.pop();
            try tokens.append(scratch, try listOf(scratch, ")"));
        } else if (x == '(') {
            try levels.append(scratch, .empty);
            try tokens.append(scratch, try listOf(scratch, "("));
        } else if (isBondChar(x)) {
            // Taken with what follows.
        } else if (isRingSymbol(x)) {
            if (i == 0 or tokens.items.len == 0) return fail(diag, error.InvalidDeepSmiles, i, "ring closure symbol must be preceded by an atom");
            const bond = bondBefore(text, i);
            const r = try ringSize(text, i, diag);
            i = r.end;
            var symbol: std.ArrayList(u8) = .empty;
            try appendRingNumber(scratch, &symbol, digit);
            const last = &tokens.items[tokens.items.len - 1];
            try last.appendSlice(scratch, bond);
            try last.appendSlice(scratch, symbol.items);
            // The ring opens `size - 1` atoms back along the path.
            if (r.size == 0) return fail(diag, error.InvalidDeepSmiles, i, "ring size 0");
            var back = r.size - 1;
            const open: ?usize = blk: {
                var l = levels.items.len;
                while (l > 0) {
                    l -= 1;
                    const atoms = levels.items[l].items;
                    var k = atoms.len;
                    while (k > 0) {
                        k -= 1;
                        if (back == 0) break :blk atoms[k];
                        back -= 1;
                    }
                }
                break :blk null;
            };
            const at = open orelse return fail(diag, error.InvalidDeepSmiles, i, "no atom on which to place the ring opening");
            const e = try closures.getOrPutValue(scratch, at, .empty);
            try e.value_ptr.appendSlice(scratch, symbol.items);
            digit += 1;
        } else {
            try levels.items[levels.items.len - 1].append(scratch, tokens.items.len);
            const bond = bondBefore(text, i);
            var symbol: []const u8 = text[i .. i + 1];
            if (x == '[') {
                const close = std.mem.indexOfScalarPos(u8, text, i, ']') orelse
                    return fail(diag, error.InvalidDeepSmiles, i, "'[' without ']'");
                symbol = text[i .. close + 1];
                i = close;
            } else if (i + 1 < text.len and (std.mem.eql(u8, text[i .. i + 2], "Cl") or std.mem.eql(u8, text[i .. i + 2], "Br"))) {
                symbol = text[i .. i + 2];
                i += 1;
            }
            var t: std.ArrayList(u8) = .empty;
            try t.appendSlice(scratch, bond);
            try t.appendSlice(scratch, symbol);
            try tokens.append(scratch, t);
        }
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (tokens.items, 0..) |t, k| {
        try out.appendSlice(allocator, t.items);
        if (closures.get(k)) |c| try out.appendSlice(allocator, c.items);
    }
    return out.toOwnedSlice(allocator);
}

fn listOf(scratch: Allocator, text: []const u8) Allocator.Error!std.ArrayList(u8) {
    var t: std.ArrayList(u8) = .empty;
    try t.appendSlice(scratch, text);
    return t;
}

/// DeepSMILES to SMILES. The caller owns the result.
pub fn decode(allocator: Allocator, deepsmiles: []const u8, options: Options, diag: ?*Diagnostic) Error![]u8 {
    if (!options.rings and !options.branches) return allocator.dupe(u8, deepsmiles);
    if (!options.branches) return decodeOnlyRings(allocator, deepsmiles, diag);
    return decodeBranches(allocator, deepsmiles, options.rings, diag);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn expectRoundTrip(smiles: []const u8, deep: []const u8, options: Options) !void {
    const e = try encode(testing.allocator, smiles, options, null);
    defer testing.allocator.free(e);
    try testing.expectEqualStrings(deep, e);
    const d = try decode(testing.allocator, deep, options, null);
    defer testing.allocator.free(d);
    try testing.expectEqualStrings(smiles, d);
}

test "encoding and decoding as the package does" {
    try expectRoundTrip("c1ccccc1", "cccccc6", .{});
    try expectRoundTrip("C(Br)(Cl)I", "CBr)Cl)I", .{});
    try expectRoundTrip("CC(=O)Cl", "CC=O)Cl", .{});
    try expectRoundTrip("C(=O)Cl", "C=O)Cl", .{});
    try expectRoundTrip("c1cc(N=O)ccc1", "cccN=O))ccc6", .{});
    try expectRoundTrip("C1CC2CCC1C2", "CCCCCC6C5", .{});
    try expectRoundTrip("C1[C@@H]2CC1CC2", "C[C@@H]CC4CC5", .{});
    // A bond symbol on the opening digit moves to the closing one.
    const e = try encode(testing.allocator, "C=1C=CC=CC=1", .{}, null);
    defer testing.allocator.free(e);
    try testing.expectEqualStrings("CC=CC=CC=6", e);
    const d = try decode(testing.allocator, e, .{}, null);
    defer testing.allocator.free(d);
    try testing.expectEqualStrings("C1C=CC=CC=1", d);
    try expectRoundTrip("C(Br)(Cl)I", "C(Br)(Cl)I", .{ .rings = true, .branches = false });
    try expectRoundTrip("c1ccccc1", "c1ccccc1", .{ .rings = false, .branches = true });
}

test "malformed input is an error" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidDeepSmiles, decode(testing.allocator, "C))", .{}, &diag));
    try testing.expectError(error.InvalidDeepSmiles, decode(testing.allocator, "CC9", .{}, &diag));
    try testing.expectError(error.InvalidSmiles, encode(testing.allocator, "C[C", .{}, &diag));
    try testing.expectError(error.InvalidDeepSmiles, decode(testing.allocator, "1C", .{}, &diag));
    // The package writes CCCCC)))CC2 here, a ring of size 2.
    try testing.expectError(error.RingOutsidePath, encode(testing.allocator, "CC(C1CC)CC1", .{}, &diag));
    const ok = try encode(testing.allocator, "C1CC(CC1)C", .{}, &diag);
    defer testing.allocator.free(ok);
    try testing.expectEqualStrings("CCCCC5))C", ok);
}
