//! A small XML reader for the chemistry formats that are XML (`cdxml`,
//! `mrv`): elements with attributes, character data and children. Comments,
//! processing instructions and the document type declaration are skipped;
//! the five predefined entities and numeric character references are
//! decoded; CDATA sections are taken as text. Names are kept as written
//! (a prefix is part of the name) and namespaces are not interpreted.
//!
//! Not a validating parser and not for untrusted documents beyond what the
//! format readers check: nesting is limited to `max_depth`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_depth = 200;

pub const ParseError = error{InvalidXml} || Allocator.Error;

pub const Attribute = struct {
    name: []const u8,
    value: []const u8,
};

pub const Node = struct {
    name: []const u8,
    attributes: []const Attribute = &.{},
    children: []const Node = &.{},
    /// The character data directly inside the element, in order, with the
    /// children cut out.
    text: []const u8 = "",

    pub fn attr(self: Node, name: []const u8) ?[]const u8 {
        for (self.attributes) |a| {
            if (std.mem.eql(u8, a.name, name)) return a.value;
        }
        return null;
    }

    /// The first child element called `name`.
    pub fn child(self: Node, name: []const u8) ?*const Node {
        for (self.children) |*c| {
            if (std.mem.eql(u8, c.name, name)) return c;
        }
        return null;
    }
};

pub const Document = struct {
    arena: std.heap.ArenaAllocator,
    root: Node,

    pub fn deinit(self: *Document) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const Parser = struct {
    arena: Allocator,
    text: []const u8,
    pos: usize = 0,

    fn fail() ParseError {
        return error.InvalidXml;
    }

    fn peek(self: *Parser) u8 {
        return if (self.pos < self.text.len) self.text[self.pos] else 0;
    }

    fn startsWith(self: *Parser, prefix: []const u8) bool {
        return std.mem.startsWith(u8, self.text[self.pos..], prefix);
    }

    fn skipSpace(self: *Parser) void {
        while (self.pos < self.text.len and std.ascii.isWhitespace(self.text[self.pos])) self.pos += 1;
    }

    fn skipPast(self: *Parser, marker: []const u8) ParseError!void {
        const k = std.mem.indexOfPos(u8, self.text, self.pos, marker) orelse return fail();
        self.pos = k + marker.len;
    }

    /// Skips what can stand between elements: comments, processing
    /// instructions and the document type declaration.
    fn skipMisc(self: *Parser) ParseError!void {
        while (true) {
            self.skipSpace();
            if (self.startsWith("<!--")) {
                try self.skipPast("-->");
            } else if (self.startsWith("<?")) {
                try self.skipPast("?>");
            } else if (self.startsWith("<!DOCTYPE")) {
                var depth: usize = 0;
                while (self.pos < self.text.len) : (self.pos += 1) {
                    switch (self.text[self.pos]) {
                        '[' => depth += 1,
                        ']' => depth -|= 1,
                        '>' => if (depth == 0) {
                            self.pos += 1;
                            break;
                        },
                        else => {},
                    }
                } else return fail();
            } else return;
        }
    }

    fn isNameChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == ':' or c == '-' or c == '.' or c >= 0x80;
    }

    fn name(self: *Parser) ParseError![]const u8 {
        const start = self.pos;
        while (self.pos < self.text.len and isNameChar(self.text[self.pos])) self.pos += 1;
        if (self.pos == start) return fail();
        return self.text[start..self.pos];
    }

    /// Text with the entities replaced.
    fn decode(self: *Parser, raw: []const u8) ParseError![]const u8 {
        if (std.mem.indexOfScalar(u8, raw, '&') == null) return raw;
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < raw.len) {
            if (raw[i] != '&') {
                try out.append(self.arena, raw[i]);
                i += 1;
                continue;
            }
            const semi = std.mem.indexOfScalarPos(u8, raw, i, ';') orelse return fail();
            const entity = raw[i + 1 .. semi];
            i = semi + 1;
            if (std.mem.eql(u8, entity, "amp")) {
                try out.append(self.arena, '&');
            } else if (std.mem.eql(u8, entity, "lt")) {
                try out.append(self.arena, '<');
            } else if (std.mem.eql(u8, entity, "gt")) {
                try out.append(self.arena, '>');
            } else if (std.mem.eql(u8, entity, "quot")) {
                try out.append(self.arena, '"');
            } else if (std.mem.eql(u8, entity, "apos")) {
                try out.append(self.arena, '\'');
            } else if (entity.len > 1 and entity[0] == '#') {
                const code = (if (entity[1] == 'x' or entity[1] == 'X')
                    std.fmt.parseInt(u21, entity[2..], 16)
                else
                    std.fmt.parseInt(u21, entity[1..], 10)) catch return fail();
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(code, &buf) catch return fail();
                try out.appendSlice(self.arena, buf[0..n]);
            } else return fail();
        }
        return out.items;
    }

    fn element(self: *Parser, depth: usize) ParseError!Node {
        if (depth > max_depth) return fail();
        if (self.peek() != '<') return fail();
        self.pos += 1;
        const tag = try self.name();
        var attributes: std.ArrayList(Attribute) = .empty;
        while (true) {
            self.skipSpace();
            const c = self.peek();
            if (c == '/' or c == '>') break;
            const attr_name = try self.name();
            self.skipSpace();
            if (self.peek() != '=') return fail();
            self.pos += 1;
            self.skipSpace();
            const quote = self.peek();
            if (quote != '"' and quote != '\'') return fail();
            self.pos += 1;
            const end = std.mem.indexOfScalarPos(u8, self.text, self.pos, quote) orelse return fail();
            const value = try self.decode(self.text[self.pos..end]);
            self.pos = end + 1;
            try attributes.append(self.arena, .{ .name = attr_name, .value = value });
        }
        var node: Node = .{ .name = tag, .attributes = attributes.items };
        if (self.peek() == '/') {
            self.pos += 1;
            if (self.peek() != '>') return fail();
            self.pos += 1;
            return node;
        }
        self.pos += 1; // '>'

        var children: std.ArrayList(Node) = .empty;
        var text: std.ArrayList(u8) = .empty;
        while (true) {
            if (self.pos >= self.text.len) return fail();
            if (self.startsWith("</")) {
                self.pos += 2;
                const close = try self.name();
                if (!std.mem.eql(u8, close, tag)) return fail();
                self.skipSpace();
                if (self.peek() != '>') return fail();
                self.pos += 1;
                break;
            } else if (self.startsWith("<!--")) {
                try self.skipPast("-->");
            } else if (self.startsWith("<![CDATA[")) {
                const start = self.pos + 9;
                const end = std.mem.indexOfPos(u8, self.text, start, "]]>") orelse return fail();
                try text.appendSlice(self.arena, self.text[start..end]);
                self.pos = end + 3;
            } else if (self.startsWith("<?")) {
                try self.skipPast("?>");
            } else if (self.peek() == '<') {
                try children.append(self.arena, try self.element(depth + 1));
            } else {
                const end = std.mem.indexOfScalarPos(u8, self.text, self.pos, '<') orelse self.text.len;
                try text.appendSlice(self.arena, try self.decode(self.text[self.pos..end]));
                self.pos = end;
            }
        }
        node.children = children.items;
        node.text = text.items;
        return node;
    }
};

/// Parses a document; the tree lives in the returned document's arena.
pub fn parse(allocator: Allocator, text: []const u8) ParseError!Document {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var p: Parser = .{ .arena = arena.allocator(), .text = text };
    if (std.mem.startsWith(u8, text, "\xEF\xBB\xBF")) p.pos = 3;
    try p.skipMisc();
    const root = try p.element(0);
    try p.skipMisc();
    if (p.pos < text.len) return error.InvalidXml;
    return .{ .arena = arena, .root = root };
}

const testing = std.testing;

test "elements, attributes and text" {
    var doc = try parse(testing.allocator,
        \\<?xml version="1.0"?>
        \\<!DOCTYPE a SYSTEM "x.dtd" [ <!ENTITY e "v"> ]>
        \\<!-- note -->
        \\<a x="1" y='a&amp;b&#65;'><b/><c>t&lt;<![CDATA[<&>]]>u</c></a>
    );
    defer doc.deinit();
    try testing.expectEqualStrings("a", doc.root.name);
    try testing.expectEqualStrings("1", doc.root.attr("x").?);
    try testing.expectEqualStrings("a&bA", doc.root.attr("y").?);
    try testing.expectEqual(@as(usize, 2), doc.root.children.len);
    try testing.expectEqualStrings("t<<&>u", doc.root.child("c").?.text);
}

test "malformed documents" {
    try testing.expectError(error.InvalidXml, parse(testing.allocator, "<a><b></a>"));
    try testing.expectError(error.InvalidXml, parse(testing.allocator, "<a x=1/>"));
    try testing.expectError(error.InvalidXml, parse(testing.allocator, "<a/><b/>"));
    try testing.expectError(error.InvalidXml, parse(testing.allocator, ""));
}
