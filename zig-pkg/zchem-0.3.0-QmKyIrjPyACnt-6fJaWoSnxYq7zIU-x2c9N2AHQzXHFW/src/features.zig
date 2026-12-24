//! Chemical features: pharmacophoric groups found by SMARTS patterns
//! (RDKit's `MolChemicalFeatures` with a feature definition file, `.fdef`).
//!
//! The format, as RDKit's `FeatureParser.cpp` reads it:
//!
//! ```text
//! # a comment; a trailing backslash continues a line
//! AtomType NDonor [N&!H0&v3,N&!H0&+1&v4,n&H1&+0]
//! AtomType !NDonor [$(N-C(=O))]
//! DefineFeature SingleAtomDonor [{NDonor},{ChalcDonor}]
//!   Family Donor
//!   Weights 1
//! EndFeature
//! ```
//!
//! An `AtomType` is a named SMARTS atom expression, used as `{Name}` in
//! later atom types and feature patterns. A name defined again is
//! combined with the earlier definition: `AtomType Name SMARTS` adds the
//! recursive `$(SMARTS)` as another alternative (OR), and `AtomType !Name
//! SMARTS` removes what it matches (AND NOT). A `DefineFeature` block names
//! a feature type, gives its SMARTS pattern and `Family`, and the
//! `Weights` of the pattern atoms (comma separated, normalized to sum to
//! one) that place the feature in space: the weighted mean of the
//! coordinates of the matched atoms.
//!
//! `Factory` compiles a definition file once; `features` then finds the
//! features of a molecule. As in RDKit, definitions are tried in file
//! order, every match is a distinct set of atoms (up to 1000 per
//! definition), and a match is dropped when its atoms are contained in an
//! earlier match of the same family.
//!
//! The embedded definitions are RDKit's `Data/BaseFeatures.fdef`
//! (`base_fdef`): Donor, Acceptor, NegIonizable, PosIonizable, ZnBinder,
//! Aromatic, Hydrophobe and LumpedHydrophobe.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Coord = mol_mod.Coord;
const Query = query_mod.Query;

/// RDKit's `Data/BaseFeatures.fdef` (release 2026.09.2).
pub const base_fdef = @embedFile("features_data/BaseFeatures.fdef");

/// Why a definition file was rejected.
pub const Diagnostic = struct {
    /// One-based number of the physical line where the offending
    /// definition ended.
    line: usize = 0,
    /// A fixed message.
    message: []const u8 = "",
    text_buffer: [160]u8 = undefined,
    text_len: usize = 0,

    /// The offending line, as read (cut to 160 bytes).
    pub fn text(self: *const Diagnostic) []const u8 {
        return self.text_buffer[0..self.text_len];
    }
};

pub const ParseError = error{InvalidDefinition} || Allocator.Error;

/// One `DefineFeature` block.
pub const Definition = struct {
    /// The feature type (`SingleAtomDonor`).
    name: []const u8,
    family: []const u8,
    /// The pattern with every `{AtomType}` expanded.
    smarts: []const u8,
    /// Weights of the pattern atoms, normalized to sum to one. Empty when
    /// the block has no `Weights` line.
    weights: []const f64,
    query: Query,
};

pub const Factory = struct {
    arena: std.heap.ArenaAllocator,
    definitions: []Definition,

    /// Compiles the definitions of `text`. `diag` receives the reason when
    /// the text is rejected.
    pub fn init(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) ParseError!Factory {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        var parser: Parser = .{
            .gpa = allocator,
            .arena = arena.allocator(),
            .lines = .{ .rest = text },
            .diag = diag,
        };
        defer parser.atom_types.deinit(allocator);
        defer parser.definitions.deinit(allocator);
        errdefer for (parser.definitions.items) |*d| d.query.deinit();
        try parser.run();
        const definitions = try arena.allocator().dupe(Definition, parser.definitions.items);
        return .{ .arena = arena, .definitions = definitions };
    }

    /// The factory of `base_fdef`.
    pub fn initBase(allocator: Allocator) Allocator.Error!Factory {
        return init(allocator, base_fdef, null) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidDefinition => unreachable,
        };
    }

    pub fn deinit(self: *Factory) void {
        for (self.definitions) |*d| d.query.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub const Options = struct {
        /// Only the features of this family (RDKit's `includeOnly`).
        family: ?[]const u8 = null,
    };

    /// The features of a sanitized molecule, in the order of the
    /// definitions. Positions are set when the molecule has coordinates.
    pub fn features(self: *const Factory, allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!FeatureList {
        var list: FeatureList = .{ .arena = std.heap.ArenaAllocator.init(allocator), .items = &.{} };
        errdefer list.arena.deinit();
        const out = list.arena.allocator();

        var scratch_arena = std.heap.ArenaAllocator.init(allocator);
        defer scratch_arena.deinit();
        const scratch = scratch_arena.allocator();
        var target = try substructure.Target.init(scratch, mol);

        // Sorted atom sets of the features kept so far, with their family.
        const Kept = struct { family: []const u8, set: []const AtomIdx };
        var kept: std.ArrayList(Kept) = .empty;
        var items: std.ArrayList(Feature) = .empty;

        for (self.definitions) |*def| {
            if (options.family) |family| {
                if (!std.mem.eql(u8, family, def.family)) continue;
            }
            const matches = try target.allMatches(scratch, &def.query, .{});
            for (0..matches.len()) |i| {
                const match = matches.get(i);
                const set = try scratch.dupe(AtomIdx, match);
                std.mem.sort(AtomIdx, set, {}, std.sort.asc(AtomIdx));
                const duplicate = for (kept.items) |k| {
                    if (std.mem.eql(u8, k.family, def.family) and includes(k.set, set)) break true;
                } else false;
                if (duplicate) continue;
                try kept.append(scratch, .{ .family = def.family, .set = set });
                try items.append(out, .{
                    .family = def.family,
                    .name = def.name,
                    .atoms = try out.dupe(AtomIdx, match),
                    .position = position(mol, match, def.weights),
                });
            }
        }
        list.items = try items.toOwnedSlice(out);
        return list;
    }
};

/// Whether sorted `outer` contains every element of sorted `inner`.
fn includes(outer: []const AtomIdx, inner: []const AtomIdx) bool {
    var o: usize = 0;
    for (inner) |x| {
        while (o < outer.len and outer[o] < x) o += 1;
        if (o == outer.len or outer[o] != x) return false;
        o += 1;
    }
    return true;
}

/// Weighted mean of the coordinates of the matched atoms (RDKit's
/// `MolChemicalFeature::getPos`): the atom itself for a single atom.
/// Null without coordinates, or when the weights do not fit the atoms.
fn position(mol: *const Mol, match: []const AtomIdx, weights: []const f64) ?Coord {
    const coords = mol.coords orelse return null;
    if (match.len == 1) return coords[match[0]];
    if (weights.len != match.len) return null;
    var p: Coord = .{ 0, 0, 0 };
    for (match, weights) |atom, w| {
        for (0..3) |k| p[k] += coords[atom][k] * w;
    }
    return p;
}

pub const Feature = struct {
    /// Borrowed from the factory.
    family: []const u8,
    /// The feature type, the name of its definition. Borrowed from the
    /// factory.
    name: []const u8,
    /// The matched atoms, in the order of the pattern atoms.
    atoms: []const AtomIdx,
    position: ?Coord,
};

/// The features of one molecule. Family and type names are borrowed from
/// the factory, which must outlive the list.
pub const FeatureList = struct {
    arena: std.heap.ArenaAllocator,
    items: []const Feature,

    pub fn deinit(self: *FeatureList) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Reading definitions.

/// Logical lines as RDKit's `getNextLine` yields them: empty lines and
/// lines whose first character is `#` are skipped, and a line that ends
/// with a backslash continues on the next one (the pieces are trimmed).
const Lines = struct {
    rest: []const u8,
    /// Physical lines consumed.
    number: usize = 0,

    fn next(self: *Lines, arena: Allocator) Allocator.Error!?[]const u8 {
        var line: std.ArrayList(u8) = .empty;
        var continuation = false;
        while (self.rest.len > 0) {
            var physical = self.rest;
            if (std.mem.indexOfScalar(u8, self.rest, '\n')) |nl| {
                physical = self.rest[0..nl];
                self.rest = self.rest[nl + 1 ..];
            } else self.rest = self.rest[self.rest.len..];
            self.number += 1;
            if (physical.len == 0 or physical[0] == '#') continue;
            const stripped = std.mem.trimEnd(u8, physical, " \t\r\n");
            if (stripped.len == 0) continue;
            if (stripped[stripped.len - 1] != '\\') {
                const piece = if (continuation) std.mem.trim(u8, physical, " \t\r\n") else physical;
                try line.appendSlice(arena, piece);
                return line.items;
            }
            continuation = true;
            const piece = std.mem.trim(u8, physical, " \t\r\n");
            try line.appendSlice(arena, piece[0 .. piece.len - 1]);
        }
        return if (line.items.len > 0) line.items else null;
    }
};

const ws = " \t\r\n";

/// Longest pattern after `{AtomType}` expansion, in bytes (the longest of
/// RDKit's BaseFeatures.fdef has a few thousand).
const max_expanded = 1 << 16;

const Tokens = struct {
    it: std.mem.TokenIterator(u8, .any),

    fn init(text: []const u8) Tokens {
        return .{ .it = std.mem.tokenizeAny(u8, text, " \t") };
    }

    fn next(self: *Tokens) ?[]const u8 {
        return self.it.next();
    }
};

const Parser = struct {
    gpa: Allocator,
    arena: Allocator,
    lines: Lines,
    diag: ?*Diagnostic,
    /// `{Name}` to its definition, expanded and without outer brackets.
    atom_types: std.StringHashMapUnmanaged([]const u8) = .empty,
    definitions: std.ArrayList(Definition) = .empty,

    fn fail(self: *Parser, message: []const u8, text: []const u8) ParseError {
        if (self.diag) |d| {
            d.line = self.lines.number;
            d.message = message;
            d.text_len = @min(text.len, d.text_buffer.len);
            @memcpy(d.text_buffer[0..d.text_len], text[0..d.text_len]);
        }
        return error.InvalidDefinition;
    }

    fn run(self: *Parser) ParseError!void {
        while (try self.lines.next(self.arena)) |raw| {
            const line = std.mem.trim(u8, raw, ws);
            if (line.len == 0 or line[0] == '#') continue;
            var tokens = Tokens.init(line);
            const keyword = tokens.next() orelse continue;
            if (std.ascii.eqlIgnoreCase(keyword, "AtomType")) {
                try self.atomType(line);
            } else if (std.ascii.eqlIgnoreCase(keyword, "DefineFeature")) {
                try self.defineFeature(line);
            } else return self.fail("bad or missing keyword", line);
        }
    }

    /// Replaces every `{Name}` by its definition. Atom types that use each
    /// other can double in length with every line, so the result is limited
    /// to `max_expanded` bytes; `line` is the line to report.
    fn expand(self: *Parser, text: []const u8, line: []const u8) ParseError![]u8 {
        const too_long = "pattern too long with its atom types expanded";
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            if (text[i] == '{') {
                if (std.mem.indexOfScalarPos(u8, text, i, '}')) |close| {
                    if (self.atom_types.get(text[i .. close + 1])) |def| {
                        if (def.len > max_expanded - out.items.len) return self.fail(too_long, line);
                        try out.appendSlice(self.arena, def);
                        i = close + 1;
                        continue;
                    }
                }
            }
            if (out.items.len >= max_expanded) return self.fail(too_long, line);
            try out.append(self.arena, text[i]);
            i += 1;
        }
        return out.items;
    }

    fn validSmarts(self: *Parser, text: []const u8) Allocator.Error!bool {
        var q = smarts.parse(self.gpa, text, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidSmarts => return false,
        };
        q.deinit();
        return true;
    }

    fn atomType(self: *Parser, line: []const u8) ParseError!void {
        var tokens = Tokens.init(line);
        _ = tokens.next();
        var name = tokens.next() orelse return self.fail("bad AtomType line, missing label", line);
        var negater = false;
        if (name[0] == '!') {
            name = name[1..];
            negater = true;
        }
        const key = try std.fmt.allocPrint(self.arena, "{{{s}}}", .{name});
        const definition = tokens.next() orelse return self.fail("bad AtomType line, missing definition", line);

        var sma: []const u8 = try std.fmt.allocPrint(self.arena, "$({s})", .{definition});
        if (self.atom_types.get(key)) |base| {
            const wrapped = sma;
            if (negater) {
                // The first `[` of the earlier definition gets `!$(...);`.
                const at = std.mem.indexOfScalar(u8, base, '[') orelse return self.fail("invalid SMARTS in AtomType", line);
                sma = try std.fmt.allocPrint(self.arena, "{s}[!{s};{s}", .{ base[0..at], wrapped, base[at + 1 ..] });
            } else {
                // The last `]` becomes `,$(...)]`.
                const at = std.mem.lastIndexOfScalar(u8, base, ']') orelse return self.fail("invalid SMARTS in AtomType", line);
                sma = try std.fmt.allocPrint(self.arena, "{s},{s}]{s}", .{ base[0..at], wrapped, base[at + 1 ..] });
            }
        }
        const bracketed = try self.expand(try std.fmt.allocPrint(self.arena, "[{s}]", .{sma}), line);
        if (!try self.validSmarts(bracketed)) return self.fail("invalid SMARTS in AtomType", line);
        try self.atom_types.put(self.gpa, key, bracketed[1 .. bracketed.len - 1]);
    }

    fn defineFeature(self: *Parser, line: []const u8) ParseError!void {
        var tokens = Tokens.init(line);
        _ = tokens.next();
        const name = tokens.next() orelse return self.fail("bad DefineFeature line, missing subtype", line);
        const raw_pattern = tokens.next() orelse return self.fail("bad DefineFeature line, missing pattern", line);
        const pattern = try self.expand(raw_pattern, line);
        var query = smarts.parse(self.gpa, pattern, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidSmarts => return self.fail("invalid SMARTS in DefineFeature", line),
        };
        errdefer query.deinit();

        var weights: std.ArrayList(f64) = .empty;
        var family: ?[]const u8 = null;
        var found_end = false;
        while (try self.lines.next(self.arena)) |raw| {
            const body = std.mem.trim(u8, raw, ws);
            if (body.len == 0 or body[0] == '#') continue;
            var parts = Tokens.init(body);
            const keyword = parts.next().?;
            if (std.ascii.eqlIgnoreCase(keyword, "EndFeature")) {
                found_end = true;
                break;
            } else if (std.ascii.eqlIgnoreCase(keyword, "Family")) {
                family = try self.arena.dupe(u8, parts.next() orelse return self.fail("bad Family line for feature", body));
            } else if (std.ascii.eqlIgnoreCase(keyword, "Weights")) {
                const list = parts.next() orelse return self.fail("bad Weights line for feature", body);
                var numbers = std.mem.splitScalar(u8, list, ',');
                while (numbers.next()) |number| {
                    const w = std.fmt.parseFloat(f64, std.mem.trim(u8, number, ws)) catch
                        return self.fail("bad weight value for feature", body);
                    try weights.append(self.arena, w);
                }
            } else return self.fail("bad input line for feature", body);
        }
        if (!found_end) return self.fail("could not find EndFeature line for feature", line);
        const fam = family orelse return self.fail("did not find Family definition for feature", line);

        if (weights.items.len > 0) {
            var sum: f64 = 0;
            for (weights.items) |w| sum += w;
            if (sum != 0) for (weights.items) |*w| {
                w.* /= sum;
            };
        }
        try self.definitions.append(self.gpa, .{
            .name = try self.arena.dupe(u8, name),
            .family = fam,
            .smarts = pattern,
            .weights = weights.items,
            .query = query,
        });
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectFeatures(factory: *const Factory, smiles: []const u8, expected: []const []const u8) !void {
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var list = try factory.features(testing.allocator, &m, .{});
    defer list.deinit();
    var got: std.ArrayList([]u8) = .empty;
    defer {
        for (got.items) |s| testing.allocator.free(s);
        got.deinit(testing.allocator);
    }
    for (list.items) |f| {
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(testing.allocator);
        try buf.print(testing.allocator, "{s}/{s}:", .{ f.family, f.name });
        const sorted = try testing.allocator.dupe(AtomIdx, f.atoms);
        defer testing.allocator.free(sorted);
        std.mem.sort(AtomIdx, sorted, {}, std.sort.asc(AtomIdx));
        for (sorted, 0..) |a, i| try buf.print(testing.allocator, "{s}{d}", .{ if (i > 0) "," else "", a });
        try got.append(testing.allocator, try buf.toOwnedSlice(testing.allocator));
    }
    errdefer {
        std.debug.print("smiles: {s}\n", .{smiles});
        for (got.items) |s| std.debug.print("  got {s}\n", .{s});
    }
    try testing.expectEqual(expected.len, got.items.len);
    for (expected, got.items) |e, g| try testing.expectEqualStrings(e, g);
}

test "base definitions compile" {
    var factory = try Factory.initBase(testing.allocator);
    defer factory.deinit();
    try testing.expectEqual(@as(usize, 27), factory.definitions.len);
    try testing.expectEqualStrings("SingleAtomDonor", factory.definitions[0].name);
    try testing.expectEqualStrings("Donor", factory.definitions[0].family);
}

test "features agree with RDKit" {
    var factory = try Factory.initBase(testing.allocator);
    defer factory.deinit();
    // RDKit 2026.09.2, BuildFeatureFactory(BaseFeatures.fdef).
    try expectFeatures(&factory, "CCO", &.{
        "Donor/SingleAtomDonor:2",
        "Acceptor/SingleAtomAcceptor:2",
    });
    try expectFeatures(&factory, "CC(=O)O", &.{
        "Donor/SingleAtomDonor:3",
        "Acceptor/SingleAtomAcceptor:2",
        "Acceptor/SingleAtomAcceptor:3",
        "NegIonizable/AcidicGroup:1,2,3",
        "ZnBinder/ZnBinder5:0,1,2,3",
    });
    try expectFeatures(&factory, "N[C@@H](Cc1ccccc1)C(=O)O", &.{
        "Donor/SingleAtomDonor:0",
        "Donor/SingleAtomDonor:11",
        "Acceptor/SingleAtomAcceptor:10",
        "Acceptor/SingleAtomAcceptor:11",
        "NegIonizable/AcidicGroup:9,10,11",
        "PosIonizable/BasicGroup:0",
        "ZnBinder/ZnBinder5:1,9,10,11",
        "Aromatic/Arom6:3,4,5,6,7,8",
        "Hydrophobe/ThreeWayAttach:3",
        "Hydrophobe/ChainTwoWayAttach:2",
        "LumpedHydrophobe/RH6_6:3,4,5,6,7,8",
    });
    try expectFeatures(&factory, "Cc1ncc[nH]1", &.{
        "Donor/SingleAtomDonor:2",
        "Donor/SingleAtomDonor:5",
        "Acceptor/SingleAtomAcceptor:2",
        "PosIonizable/Imidazole:1,2,3,4,5",
        "Aromatic/Arom5:1,2,3,4,5",
    });
    try expectFeatures(&factory, "C[N+](=O)[O-]", &.{"LumpedHydrophobe/Nitro2:1,2,3"});
    try expectFeatures(&factory, "CC(C)(C)N", &.{
        "Donor/SingleAtomDonor:4",
        "PosIonizable/BasicGroup:4",
        "LumpedHydrophobe/tButyl:0,1,2,3",
    });
    try expectFeatures(&factory, "NC(=N)N", &.{
        "Donor/SingleAtomDonor:0",
        "Donor/SingleAtomDonor:2",
        "Donor/SingleAtomDonor:3",
        "PosIonizable/Guanidine:0,1,2,3",
    });
}

test "a definition file of one's own" {
    const text =
        \\# amines and amides
        \\AtomType Amine [N;!$(N-C=O)]
        \\AtomType !Amine [$(N-S)]
        \\DefineFeature Amine [{Amine}]
        \\  Family Basic
        \\  Weights 1
        \\EndFeature
        \\DefineFeature Carbonyl C=O
        \\  Family Polar
        \\  Weights 1,\
        \\          3
        \\EndFeature
        \\
    ;
    var factory = try Factory.init(testing.allocator, text, null);
    defer factory.deinit();
    try testing.expectEqual(@as(usize, 2), factory.definitions.len);
    try testing.expectEqualSlices(f64, &.{ 0.25, 0.75 }, factory.definitions[1].weights);
    try expectFeatures(&factory, "CC(=O)NCCN", &.{
        "Basic/Amine:6",
        "Polar/Carbonyl:1,2",
    });
    try expectFeatures(&factory, "CS(=O)(=O)NC", &.{});
}

test "positions are weighted means" {
    const text =
        \\DefineFeature Carbonyl C=O
        \\  Family Polar
        \\  Weights 1,3
        \\EndFeature
        \\
    ;
    var factory = try Factory.init(testing.allocator, text, null);
    defer factory.deinit();
    var m = try parseSmiles(testing.allocator, "CC=O", .{});
    defer m.deinit();
    var list = try factory.features(testing.allocator, &m, .{});
    defer list.deinit();
    try testing.expectEqual(@as(usize, 1), list.items.len);
    try testing.expectEqual(@as(?Coord, null), list.items[0].position);

    try m.setCoords(&.{ .{ 0, 0, 0 }, .{ 4, 0, 0 }, .{ 8, 4, 0 } }, true);
    var with_coords = try factory.features(testing.allocator, &m, .{});
    defer with_coords.deinit();
    const p = with_coords.items[0].position.?;
    // Atoms 1 and 2 with weights 0.25 and 0.75.
    try testing.expectApproxEqAbs(@as(f64, 7), p[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 3), p[1], 1e-12);
}

test "family filter" {
    var factory = try Factory.initBase(testing.allocator);
    defer factory.deinit();
    var m = try parseSmiles(testing.allocator, "CC(=O)O", .{});
    defer m.deinit();
    var list = try factory.features(testing.allocator, &m, .{ .family = "NegIonizable" });
    defer list.deinit();
    try testing.expectEqual(@as(usize, 1), list.items.len);
}

test "bad definitions are reported" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, "Nonsense\n", &diag));
    try testing.expectEqualStrings("bad or missing keyword", diag.message);
    try testing.expectEqualStrings("Nonsense", diag.text());
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, "AtomType X [C\n", &diag));
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, "DefineFeature X C\n Family F\n", &diag));
    try testing.expectEqualStrings("could not find EndFeature line for feature", diag.message);
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, "DefineFeature X C\n Weights 1\nEndFeature\n", &diag));
    try testing.expectEqualStrings("did not find Family definition for feature", diag.message);
}

test "atom types that double with every line are refused" {
    // 40 lines would expand to 2^40 copies of the first definition.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    try text.appendSlice(testing.allocator, "AtomType t0 [C,N,O]\n");
    for (0..40) |i| try text.print(testing.allocator, "AtomType t{d} [{{t{d}}},{{t{d}}}]\n", .{ i + 1, i, i });
    try text.appendSlice(testing.allocator, "DefineFeature F [{t40}]\n Family X\nEndFeature\n");
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, text.items, &diag));
    try testing.expectEqualStrings("pattern too long with its atom types expanded", diag.message);
    try testing.expect(diag.line < 20);

    // The same atom type extended again and again: quadratic text, refused
    // once a definition passes the limit.
    text.clearRetainingCapacity();
    try text.appendSlice(testing.allocator, "AtomType a [C]\n");
    for (0..30) |_| try text.appendSlice(testing.allocator, "AtomType a [{a},{a}]\n");
    try testing.expectError(error.InvalidDefinition, Factory.init(testing.allocator, text.items, &diag));
    try testing.expectEqualStrings("pattern too long with its atom types expanded", diag.message);
}
