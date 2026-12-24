//! The work of `zchem depict`: one drawing per input molecule, a grid of
//! them, a reaction, or Molfiles with the depictions that were computed.
//! `main.zig` reads the options and the input lines; this file decides what
//! to draw.

const std = @import("std");
const zchem = @import("zchem");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Mol = zchem.Mol;

pub const Weights = enum { crippen, gasteiger };

pub const Command = struct {
    gpa: Allocator,
    /// Receives warnings.
    warn: *Io.Writer,
    options: zchem.svg.Options = .{},
    highlight: ?zchem.Query = null,

    /// `--align-to`: the template as given, a SMILES or a SMARTS.
    align_to: ?[]const u8 = null,
    straighten: bool = false,
    /// Write depictions as an SD file instead of drawings.
    molfile: bool = false,
    /// Use the name after the SMILES as the legend.
    legend: bool = false,
    weights: ?Weights = null,

    /// `--grid`: molecules per row; null draws every molecule on its own.
    grid_columns: ?usize = null,
    cell_width: f64 = 260,
    cell_height: f64 = 220,

    reaction: ?[]const u8 = null,
    reaction_maps: bool = false,

    // State.
    template: ?Template = null,
    crippen: ?zchem.crippen.Model = null,
    grid_mols: std.ArrayList(*Mol) = .empty,
    grid_legends: std.ArrayList([]const u8) = .empty,
    grid_highlights: std.ArrayList([]const zchem.AtomIdx) = .empty,
    grid_weights: std.ArrayList([]const zchem.svg.AtomHighlight) = .empty,
    /// Owns what the grid keeps of weights: the highlights and their colours.
    grid_store: ?std.heap.ArenaAllocator = null,
    /// Counted for the closing message; atomic, since `moleculeShared`
    /// runs on several threads (see `count`).
    aligned: std.atomic.Value(usize) = .init(0),
    unmatched: std.atomic.Value(usize) = .init(0),

    fn count(self: *const Command, comptime which: enum { aligned, unmatched }) void {
        // The counters are the only state `moleculeShared` changes: atomic,
        // and only read by `finish` once the molecules are done.
        const counter = @constCast(&@field(self, @tagName(which)));
        _ = counter.fetchAdd(1, .monotonic);
    }

    /// What molecules are drawn on top of.
    const Template = union(enum) {
        /// A molecule with coordinates; every atom is part of the core.
        mol: Mol,
        /// A pattern, taking its coordinates from the first molecule that
        /// matches it.
        pattern: struct { query: zchem.Query, ref: ?Mol = null, ref_atoms: []zchem.AtomIdx = &.{} },
    };

    pub fn deinit(self: *Command) void {
        if (self.highlight) |*q| q.deinit();
        if (self.template) |*t| switch (t.*) {
            .mol => |*m| m.deinit(),
            .pattern => |*p| {
                p.query.deinit();
                if (p.ref) |*r| r.deinit();
                self.gpa.free(p.ref_atoms);
            },
        };
        if (self.crippen) |*c| c.deinit();
        self.freeGrid();
        self.grid_mols.deinit(self.gpa);
        self.grid_legends.deinit(self.gpa);
        self.grid_highlights.deinit(self.gpa);
        self.grid_weights.deinit(self.gpa);
        if (self.grid_store) |*a| a.deinit();
    }

    fn freeGrid(self: *Command) void {
        for (self.grid_mols.items) |m| {
            m.deinit();
            self.gpa.destroy(m);
        }
        for (self.grid_legends.items) |l| self.gpa.free(l);
        for (self.grid_highlights.items) |h| self.gpa.free(h);
        self.grid_mols.clearRetainingCapacity();
        self.grid_legends.clearRetainingCapacity();
        self.grid_highlights.clearRetainingCapacity();
        self.grid_weights.clearRetainingCapacity();
        if (self.grid_store) |*a| _ = a.reset(.free_all);
    }

    /// Reads the `--align-to` text: a SMILES, else a SMARTS. Returns false
    /// when it is neither.
    pub fn setTemplate(self: *Command, text: []const u8) !bool {
        if (zchem.parseSmiles(self.gpa, text, .{})) |parsed| {
            var m = parsed;
            _ = try zchem.depict.compute2DCoords(self.gpa, &m, .{});
            if (self.straighten) _ = zchem.depict_align.straighten(&m);
            // Filled now, so that the threads of `moleculeShared` only
            // read the template.
            _ = try m.ringInfo();
            self.template = .{ .mol = m };
            return true;
        } else |_| {}
        const query = zchem.parseSmarts(self.gpa, text, .{}) catch return false;
        self.template = .{ .pattern = .{ .query = query } };
        return true;
    }

    /// Sets up what the molecules share; call once the options are read
    /// (and the template set), before the first molecule.
    pub fn prepare(self: *Command) !void {
        if (self.weights == .crippen and self.crippen == null) self.crippen = try zchem.crippen.Model.init(self.gpa);
    }

    /// Whether `moleculeShared` can draw the molecules, on any number of
    /// threads: not when molecules depend on the ones before them (a grid,
    /// a SMARTS template, which takes its layout from the first molecule
    /// that matches).
    pub fn threadSafe(self: *const Command) bool {
        if (self.grid_columns != null) return false;
        if (self.template) |t| if (t == .pattern) return false;
        return true;
    }

    /// Gives `m` coordinates: its own depiction, or one that follows the
    /// template (a molecule) where the molecule contains it.
    fn depict(self: *const Command, allocator: Allocator, m: *Mol) !void {
        if (self.template) |*template| switch (template.*) {
            .mol => |*ref| {
                if (try zchem.depict_align.matchStructure(allocator, m, ref)) |pairs| {
                    defer allocator.free(pairs);
                    const report = try zchem.depict_align.generateMatching(allocator, m, ref, pairs, .{});
                    // The reference may show a double bond in the core
                    // the other way round than this molecule has it.
                    if (report.undrawn_double_bonds == 0) {
                        self.count(.aligned);
                        return;
                    }
                }
                self.count(.unmatched);
            },
            .pattern => unreachable, // `depictPattern`
        };
        _ = try zchem.depict.compute2DCoords(allocator, m, .{});
        if (self.straighten) _ = zchem.depict_align.straighten(m);
    }

    /// `depict` with a SMARTS template, which takes its coordinates from
    /// the first molecule that matches it.
    fn depictPattern(self: *Command, allocator: Allocator, m: *Mol, p: anytype) !void {
        if (try zchem.depict_align.matchQuery(allocator, m, &p.query)) |pairs| {
            defer allocator.free(pairs);
            if (p.ref) |*ref| {
                // Pair every atom with the atom of the first match that
                // stands for the same pattern atom.
                for (pairs) |*pair| pair.ref = p.ref_atoms[pair.ref];
                const report = try zchem.depict_align.generateMatching(allocator, m, ref, pairs, .{});
                if (report.undrawn_double_bonds == 0) {
                    self.count(.aligned);
                    return;
                }
                self.count(.unmatched);
                _ = try zchem.depict.compute2DCoords(allocator, m, .{});
                if (self.straighten) _ = zchem.depict_align.straighten(m);
                return;
            }
            // The first match: draw it plainly and keep it.
            _ = try zchem.depict.compute2DCoords(allocator, m, .{});
            if (self.straighten) _ = zchem.depict_align.straighten(m);
            p.ref = try m.clone(self.gpa);
            p.ref_atoms = try self.gpa.alloc(zchem.AtomIdx, pairs.len);
            for (pairs, p.ref_atoms) |pair, *atom| atom.* = pair.atom;
            self.count(.aligned);
            return;
        }
        self.count(.unmatched);
        _ = try zchem.depict.compute2DCoords(allocator, m, .{});
        if (self.straighten) _ = zchem.depict_align.straighten(m);
    }

    /// Handles one molecule; `name` is the text after its SMILES, and
    /// messages about it go to `log`.
    pub fn molecule(self: *Command, allocator: Allocator, m: *Mol, name: []const u8, out: *Io.Writer, log: *Io.Writer) !void {
        if (self.threadSafe()) return self.moleculeShared(allocator, m, name, out, log);
        if (self.reaction != null) return;
        if (self.template) |*template| switch (template.*) {
            .pattern => |*p| try self.depictPattern(allocator, m, p),
            .mol => try self.depict(allocator, m),
        } else if (self.straighten or self.molfile) try self.depict(allocator, m);
        if (self.molfile) return writeMolfile(allocator, m, name, out, log);

        const options = try self.drawOptions(allocator, m, name);
        if (self.grid_columns == null) return out.writeAll(try zchem.svg.write(allocator, m, options));

        const copy = try self.gpa.create(Mol);
        errdefer self.gpa.destroy(copy);
        copy.* = try m.clone(self.gpa);
        errdefer copy.deinit();
        const legend = try self.gpa.dupe(u8, options.legend orelse "");
        errdefer self.gpa.free(legend);
        const marked = try self.gpa.dupe(zchem.AtomIdx, options.highlight_atoms);
        errdefer self.gpa.free(marked);
        try self.grid_mols.append(self.gpa, copy);
        try self.grid_legends.append(self.gpa, legend);
        try self.grid_highlights.append(self.gpa, marked);
        if (self.grid_store == null) self.grid_store = std.heap.ArenaAllocator.init(self.gpa);
        const store = self.grid_store.?.allocator();
        const kept = try store.alloc(zchem.svg.AtomHighlight, options.atom_highlights.len);
        for (options.atom_highlights, kept) |h, *k| k.* = .{ .atom = h.atom, .color = if (h.color) |c| try store.dupe(u8, c) else null, .radius = h.radius };
        try self.grid_weights.append(self.gpa, kept);
    }

    /// `molecule` for a command that is `threadSafe`: reads the command
    /// only, so it can run on several threads at once.
    pub fn moleculeShared(self: *const Command, allocator: Allocator, m: *Mol, name: []const u8, out: *Io.Writer, log: *Io.Writer) !void {
        std.debug.assert(self.threadSafe());
        if (self.reaction != null) return;
        // Coordinates only when something asks for a particular layout;
        // otherwise the drawing lays the molecule out by itself.
        if (self.template != null or self.straighten or self.molfile) try self.depict(allocator, m);
        if (self.molfile) return writeMolfile(allocator, m, name, out, log);
        try out.writeAll(try zchem.svg.write(allocator, m, try self.drawOptions(allocator, m, name)));
    }

    /// error.UnsupportedBondOrder for a molecule a Molfile cannot hold
    /// (the caller reports it as a failed line).
    fn writeMolfile(allocator: Allocator, m: *Mol, name: []const u8, out: *Io.Writer, log: *Io.Writer) !void {
        _ = log;
        var writer = zchem.SdfWriter.init(allocator, out);
        writer.generate_coords = false;
        try writer.write(m, name, &.{});
    }

    /// The drawing options of one molecule: legend, highlights, weights.
    fn drawOptions(self: *const Command, allocator: Allocator, m: *Mol, name: []const u8) !zchem.svg.Options {
        var options = self.options;
        if (self.legend and name.len > 0) options.legend = name;
        if (self.highlight) |*query| {
            // Every atom some match covers.
            const matches = try zchem.getSubstructMatches(allocator, m, query, .{});
            options.highlight_atoms = matches.atoms;
        }
        if (self.weights) |kind| options.atom_highlights = try self.weightHighlights(allocator, m, kind);
        return options;
    }

    fn weightHighlights(self: *const Command, allocator: Allocator, m: *Mol, kind: Weights) ![]const zchem.svg.AtomHighlight {
        const n = m.numAtoms();
        const values = try allocator.alloc(f64, n);
        switch (kind) {
            .crippen => {
                const mr = try allocator.alloc(f64, n);
                try self.crippen.?.atomContribs(allocator, m, values, mr);
            },
            .gasteiger => @memcpy(values, try zchem.gasteiger.charges(allocator, m)),
        }
        return zchem.svg.weightHighlights(allocator, values, .{});
    }

    /// Writes what was collected: the grid, or the reaction.
    pub fn finish(self: *Command, out: *Io.Writer) !void {
        if (self.grid_columns) |columns| {
            if (self.molfile) return;
            var options: zchem.svg.GridOptions = .{
                .columns = columns,
                .cell_width = self.cell_width,
                .cell_height = self.cell_height,
                .draw = self.options,
                .border = "currentColor",
                .legends = self.grid_legends.items,
                .highlights = self.grid_highlights.items,
                .atom_highlights = self.grid_weights.items,
                .background = self.options.background,
            };
            options.draw.background = null;
            const svg = try zchem.svg.writeGrid(self.gpa, self.grid_mols.items, options);
            defer self.gpa.free(svg);
            try out.writeAll(svg);
            self.freeGrid();
        }
        const unmatched = self.unmatched.load(.monotonic);
        if (self.align_to != null and unmatched > 0) {
            try self.warn.print("zchem depict: {d} of {d} molecules do not contain the template, or show a core double bond the other way round, and keep their own layout\n", .{
                unmatched, unmatched + self.aligned.load(.monotonic),
            });
        }
    }

    /// `--reaction`: draws the reaction given as text.
    pub fn drawReaction(self: *Command, out: *Io.Writer) !u8 {
        const text = std.mem.trim(u8, self.reaction.?, " \t\r\n");
        var arena_state = std.heap.ArenaAllocator.init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        // Text after the first blank is the name of the reaction.
        var name: ?[]const u8 = null;
        var body = text;
        if (std.mem.indexOfAny(u8, text, " \t")) |i| {
            body = text[0..i];
            name = std.mem.trim(u8, text[i..], " \t");
        }
        var parts: [3][]const u8 = undefined;
        var n_parts: usize = 0;
        var start: usize = 0;
        var depth: usize = 0;
        for (body, 0..) |c, i| {
            switch (c) {
                '[' => depth += 1,
                ']' => depth -|= 1,
                '>' => if (depth == 0 and n_parts < 2) {
                    parts[n_parts] = body[start..i];
                    n_parts += 1;
                    start = i + 1;
                },
                else => {},
            }
        }
        if (n_parts != 2) {
            try self.warn.print("zchem depict: a reaction needs reactants>agents>products or reactants>>products\n", .{});
            return 1;
        }
        parts[2] = body[start..];

        var sides: [3]std.ArrayList(*Mol) = .{ .empty, .empty, .empty };
        for (parts, &sides) |part, *list| {
            var from: usize = 0;
            var level: usize = 0;
            var i: usize = 0;
            while (i <= part.len) : (i += 1) {
                const at_end = i == part.len;
                if (!at_end) switch (part[i]) {
                    '[' => level += 1,
                    ']' => level -|= 1,
                    else => {},
                };
                if (!at_end and !(part[i] == '.' and level == 0)) continue;
                const piece = stripGrouping(part[from..i]);
                from = i + 1;
                if (piece.len == 0) continue;
                const m = try arena.create(Mol);
                m.* = zchem.parseSmiles(arena, piece, .{}) catch
                    zchem.parseSmiles(arena, piece, .{ .sanitize = false }) catch {
                    try self.warn.print("zchem depict: cannot read '{s}' as a molecule (reaction components are drawn from their SMILES)\n", .{piece});
                    return 1;
                };
                try list.append(arena, m);
            }
        }
        const svg = try zchem.svg.writeReaction(self.gpa, sides[0].items, sides[1].items, sides[2].items, .{
            .draw = self.options,
            .atom_map_numbers = self.reaction_maps,
            .legend = if (self.legend) name else null,
            .width = self.options.width,
            .height = self.options.height,
        });
        defer self.gpa.free(svg);
        try out.writeAll(svg);
        return 0;
    }
};

/// A reaction component without the parentheses of a component group
/// (`(A.B)>>C`): a leading `(` or trailing `)` only while it is unbalanced,
/// so that a branch at the end of a SMILES (`CC(C)`) stays.
fn stripGrouping(text: []const u8) []const u8 {
    var piece = std.mem.trim(u8, text, " ");
    while (true) {
        var open: usize = 0;
        var close: usize = 0;
        var level: usize = 0;
        for (piece) |c| switch (c) {
            '[' => level += 1,
            ']' => level -|= 1,
            '(' => if (level == 0) {
                open += 1;
            },
            ')' => if (level == 0) {
                close += 1;
            },
            else => {},
        };
        if (open > close and piece.len > 0 and piece[0] == '(') {
            piece = piece[1..];
        } else if (close > open and piece.len > 0 and piece[piece.len - 1] == ')') {
            piece = piece[0 .. piece.len - 1];
        } else if (open > 0 and open == close and piece[0] == '(' and closingOf(piece) == piece.len - 1) {
            // `(A)`: the whole piece in one pair (no SMILES starts with a
            // branch).
            piece = piece[1 .. piece.len - 1];
        } else return piece;
    }
}

/// The index of the `)` that closes the `(` at `text[0]`.
fn closingOf(text: []const u8) ?usize {
    var depth: usize = 0;
    var level: usize = 0;
    for (text, 0..) |c, i| switch (c) {
        '[' => level += 1,
        ']' => level -|= 1,
        '(' => if (level == 0) {
            depth += 1;
        },
        ')' => if (level == 0) {
            depth -|= 1;
            if (depth == 0) return i;
        },
        else => {},
    };
    return null;
}

test "stripGrouping keeps a branch at the end" {
    try std.testing.expectEqualStrings("CC(C)", stripGrouping("CC(C)"));
    try std.testing.expectEqualStrings("CC(C)", stripGrouping("(CC(C)"));
    try std.testing.expectEqualStrings("O", stripGrouping("O)"));
    try std.testing.expectEqualStrings("CO", stripGrouping("(CO)"));
    try std.testing.expectEqualStrings("[CH3+]", stripGrouping("([CH3+])"));
    try std.testing.expectEqualStrings("C(C)C(C)", stripGrouping("C(C)C(C)"));
}
