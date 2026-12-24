//! `zchem rxn`: reaction files, reaction utilities, reaction fingerprints
//! and library enumeration on the command line.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

const rio = zchem.reaction_io;
const mdl = zchem.reaction_mdl;
const utils = zchem.reaction_utils;
const rfp = zchem.reaction_fingerprint;
const renum = zchem.reaction_enumerate;
const rtemplate = zchem.reaction_template;
const rretro = zchem.reaction_retro;
const rcanon = zchem.reaction_canon;
const mrv = zchem.mrv;
const mrv_reaction = zchem.mrv_reaction;

pub const usage_text =
    \\Usage: zchem rxn COMMAND [options] [FILE]
    \\
    \\Commands:
    \\  convert     Read reactions and write them in another format
    \\  reacting-atoms  For each reaction, the atoms of each reactant
    \\              template the reaction changes (template atom indices,
    \\              comma-separated; templates separated by ';')
    \\  roles       Lines "REACTION<TAB>SMILES": the reactant and product
    \\              templates the molecule matches ("r=0,1 p=")
    \\  has-match   Lines "REACTION<TAB>QUERY_REACTION": 1 when the query
    \\              reaction's templates are found in the reaction's
    \\  fp          Reaction fingerprints, one line per reaction: the
    \\              difference fingerprint as "index:value" pairs, or the
    \\              structural fingerprint as the indices of its set bits
    \\  enumerate   Library enumeration: --reaction SMARTS and one file of
    \\              building blocks (SMILES, first column) per reactant
    \\              template. One line per product set: step, building
    \\              block indices (from 0, comma-separated) and the
    \\              products (sanitized, '.'-separated), tab-separated
    \\  side-chains Lines "REACTION<TAB>SMILES<TAB>SMILES...": runs the
    \\              reaction and writes the side chains of every product:
    \\              "{A|B} {C|D}", one brace pair per product set
    \\  extract     Atom-mapped reaction SMILES, one per line (first
    \\              column): the retro template rdchiral's extractor
    \\              gives (products>>reactants), or an empty line
    \\  retro       Lines "TEMPLATE<TAB>SMILES": applies the template to the
    \\              molecule with rdchiral's stereo rules (rdchiralRun);
    \\              the distinct outcomes, tab-separated, each as
    \\              canonical SMILES with sorted components
    \\  canon       Reaction SMILES, one per line: written canonically
    \\              (molecule order, atom order and map numbers do not
    \\              matter; map numbers renumbered, one-sided ones dropped)
    \\  balance     Reaction SMILES, one per line: "ok", or the atoms and
    \\              charge the products have more (+) or fewer (-) than the
    \\              reactants ("H-2 O-1"); then a tab and the number of
    \\              map numbers that are inconsistent (product atoms
    \\              without one reactant atom of the same element)
    \\
    \\Reactions are read as reaction SMARTS, one per line (the text after the
    \\first blank is a name), unless --from says otherwise:
    \\  --from smarts|smiles|rxn|rdf|mrv|cdxml
    \\                  rxn: the input is one RXN block (V2000 or V3000);
    \\                  rdf: an RD file with any number of reactions;
    \\                  mrv: a Marvin document, one reaction for each of its
    \\                  MDocument elements that has one;
    \\                  cdxml: a ChemDraw XML document, one reaction per
    \\                  step of its reaction schemes
    \\
    \\Molecules are read as OpenSMILES; --smiles-dialect rdkit reads them as
    \\RDKit writes them (see zchem --help).
    \\
    \\Options for convert:
    \\  --to smarts|smiles|engine|rxn|rxn3000|rdf|rdf3000|mrv
    \\                  Output format (default smarts). rxn writes the RXN
    \\                  blocks one after the other; rdf an RD file with one
    \\                  record per reaction and the input line number in a
    \\                  LINE data field; mrv one Marvin document with an
    \\                  MDocument for each reaction (a reaction with a query
    \\                  Marvin has no word for, such as a bond written `-` in
    \\                  SMARTS, is reported and left out). engine is the
    \\                  SMARTS zchem runs the reaction from.
    \\  --separate-agents  Write agents in an agent section of their own
    \\  --no-canonical  Keep the template order instead of sorting
    \\  --remove-unmapped T
    \\                  Move reactant templates with fewer than a fraction T
    \\                  of mapped heavy atoms to the agents (RDKit's
    \\                  RemoveUnmappedReactantTemplates; T is usually 0.2)
    \\  --remove-unmapped-products T   The same for products
    \\  --drop-unmapped Drop those templates instead of moving them
    \\  --remove-agents Drop the agents
    \\  --sanitize      RDKit's SanitizeRxn with its default operations
    \\
    \\Options for reacting-atoms:
    \\  --mapped-only   Leave out unmapped atoms
    \\
    \\Options for has-match:
    \\  --agents        Agents must match too
    \\
    \\Options for fp (defaults: RDKit's ReactionFingerprintParams for each):
    \\  --structural    Structural fingerprint (default: difference)
    \\  --fp-type atompair|torsion|morgan|rdkit|pattern
    \\  --size N        Number of bits (structural atompair and torsion:
    \\                  every part, reactants, products and agents, needs
    \\                  at least 5)
    \\  --no-agents     Leave the agents out
    \\  --bit-ratio F   Share of the structural fingerprint for agents
    \\  --weights N,M   Weights of reactants and products, and of agents,
    \\                  in the difference fingerprint
    \\
    \\Options for enumerate:
    \\  --reaction SMARTS
    \\  --strategy all|cartesian|random|random-all-bbs
    \\                  all (default): RDKit's EnumerateLibraryFromReaction,
    \\                  every combination, the first list varying slowest;
    \\                  the others are RDKit's EnumerateLibrary strategies,
    \\                  after dropping building blocks that do not match
    \\  --max-products N  all: stop after N product sets (default: no limit)
    \\  --steps N       Strategies: stop after N steps (default: every
    \\                  combination for cartesian, 100 for the random ones)
    \\  --seed S        Seed of the random strategies (default 1, RDKit's)
    \\  --reagent-max-matches N   Drop building blocks matching their
    \\                  template more than N times
    \\  --sane-partial-products   Drop building blocks whose partial
    \\                  products cannot be sanitized
    \\                  (--steps, --seed and these two need one of the
    \\                  strategies; --max-products is for all only)
    \\
    \\Options for extract:
    \\  --details     Tab-separated: template, intra_only and dimer_only
    \\                (0 or 1), the unmapped product atoms as a reagent
    \\                fragment, and "ok" or why there is no template
    \\
    \\Options for canon:
    \\  --no-maps     Drop the atom mapping
    \\  --no-agents   Drop the agents
    \\
    \\Options for side-chains:
    \\  --no-dummies    Do not mark attachment points with dummy atoms
    \\
;

const Format = enum { smarts, smiles, rxn, rdf, mrv, cdxml };

const Input = struct {
    from: Format = .smarts,
    path: ?[]const u8 = null,
};

/// One reaction read from the input, with where it came from.
const Item = struct {
    rxn: ?rio.ChemicalReaction,
    line: usize,
    name: []const u8 = "",
    fields: []const mdl.DataField = &.{},
};

const Context = struct {
    init: std.process.Init,
    gpa: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    failures: usize = 0,
    /// `--smiles-dialect` for the molecules read.
    dialect: zchem.smiles_parser.Dialect = .opensmiles,

    fn readInput(self: *Context, path: ?[]const u8) ![]u8 {
        const io = self.init.io;
        if (path) |p| {
            if (!std.mem.eql(u8, p, "-")) {
                return Io.Dir.cwd().readFileAlloc(io, p, self.gpa, .unlimited);
            }
        }
        var buf: [64 * 1024]u8 = undefined;
        var reader = Io.File.stdin().readerStreaming(io, &buf);
        return reader.interface.allocRemaining(self.gpa, .unlimited);
    }

    /// Calls `sink.reaction(item)` for every reaction of the input.
    fn forEachReaction(self: *Context, input: Input, sink: anytype) !void {
        const text = self.readInput(input.path) catch |err| {
            try self.stderr.print("zchem rxn: cannot read input: {s}\n", .{@errorName(err)});
            self.failures += 1;
            return;
        };
        defer self.gpa.free(text);
        switch (input.from) {
            .smarts, .smiles => {
                var it = std.mem.splitScalar(u8, text, '\n');
                var line_no: usize = 0;
                while (it.next()) |raw| {
                    line_no += 1;
                    const line = std.mem.trimEnd(u8, raw, "\r");
                    if (line.len == 0 and it.peek() == null) break;
                    var diag: rio.Diagnostic = .{};
                    const parsed = (if (input.from == .smarts)
                        rio.parseSmarts(self.gpa, line, &diag)
                    else
                        rio.parseSmiles(self.gpa, line, &diag)) catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        error.InvalidReaction => blk: {
                            self.failures += 1;
                            try self.stderr.print("line {d}: cannot read reaction at position {d}: {s}\n", .{ line_no, diag.pos + 1, diag.message });
                            break :blk null;
                        },
                    };
                    var item: Item = .{ .rxn = parsed, .line = line_no, .name = nameOf(line) };
                    defer if (item.rxn) |*r| r.deinit();
                    try sink.reaction(self, &item);
                }
            },
            .rxn => {
                var diag: mdl.Diagnostic = .{};
                const parsed = mdl.parseRxnBlock(self.gpa, text, &diag) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    error.InvalidRxn => blk: {
                        self.failures += 1;
                        try self.stderr.print("line {d}: {s}\n", .{ diag.line, diag.message });
                        break :blk null;
                    },
                };
                var item: Item = .{ .rxn = parsed, .line = 1 };
                defer if (item.rxn) |*r| r.deinit();
                try sink.reaction(self, &item);
            },
            .mrv => {
                var diag: zchem.json.Diagnostic = .{};
                var reactions = mrv.parseReactions(self.gpa, text, .{ .sanitize = false, .diagnostic = &diag }) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        self.failures += 1;
                        try self.stderr.print("zchem rxn: mrv: {s}", .{@errorName(err)});
                        if (diag.message.len > 0) try self.stderr.print(": {s}", .{diag.message});
                        try self.stderr.writeByte('\n');
                        return;
                    },
                };
                defer reactions.deinit(self.gpa);
                var n: usize = 0;
                for (reactions.items) |*r| {
                    n += 1;
                    var item: Item = .{ .rxn = r.*, .line = n };
                    // `r` is released with the item.
                    defer if (item.rxn) |*x| x.deinit();
                    try sink.reaction(self, &item);
                }
                reactions.clearRetainingCapacity();
            },
            .rdf => {
                var diag: mdl.Diagnostic = .{};
                var reader = mdl.RdfReader.init(self.gpa, text, &diag);
                var n: usize = 0;
                while (true) {
                    const rec = reader.next() catch |err| switch (err) {
                        error.OutOfMemory => return err,
                        error.InvalidRxn => {
                            self.failures += 1;
                            try self.stderr.print("line {d}: {s}\n", .{ diag.line, diag.message });
                            break;
                        },
                    } orelse break;
                    n += 1;
                    var record = rec;
                    var item: Item = .{ .rxn = record.reaction, .line = n, .fields = record.fields };
                    for (record.fields) |f| {
                        if (std.mem.eql(u8, f.name, "LINE")) item.line = std.fmt.parseInt(usize, f.value, 10) catch n;
                    }
                    defer record.deinit();
                    try sink.reaction(self, &item);
                }
            },
            .cdxml => try forEachCdxmlReaction(self, text, sink),
        }
    }
};

/// The reactions of a CDXML document, one per step of its schemes.
fn forEachCdxmlReaction(self: *Context, text: []const u8, sink: anytype) !void {
    var diag: zchem.json.Diagnostic = .{};
    const rxns = zchem.cdxml.parseReactions(self.gpa, text, .{ .diagnostic = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            self.failures += 1;
            try self.stderr.print("zchem rxn: cdxml: {s}", .{@errorName(err)});
            if (diag.message.len > 0) try self.stderr.print(": {s}", .{diag.message});
            try self.stderr.writeByte('\n');
            return;
        },
    };
    defer self.gpa.free(rxns);
    for (rxns, 0..) |rxn, k| {
        var item: Item = .{ .rxn = rxn, .line = k + 1 };
        defer if (item.rxn) |*r| r.deinit();
        try sink.reaction(self, &item);
    }
}

fn nameOf(line: []const u8) []const u8 {
    const t = std.mem.trim(u8, line, " \t");
    const sp = std.mem.indexOfAny(u8, t, " \t") orelse return "";
    return std.mem.trim(u8, t[sp..], " \t");
}

const OutFormat = enum { smarts, smiles, engine, rxn, rxn3000, rdf, rdf3000, mrv };

const Transform = struct {
    remove_unmapped: ?f64 = null,
    remove_unmapped_products: ?f64 = null,
    drop_unmapped: bool = false,
    remove_agents: bool = false,
    sanitize: bool = false,

    /// Applies the requested changes; false when the reaction cannot be
    /// sanitized (reported).
    fn apply(self: Transform, ctx: *Context, item: *Item, rxn: *rio.ChemicalReaction) !bool {
        if (self.remove_unmapped) |t| try utils.removeUnmappedReactantTemplates(rxn, t, !self.drop_unmapped);
        if (self.remove_unmapped_products) |t| try utils.removeUnmappedProductTemplates(rxn, t, !self.drop_unmapped);
        if (self.remove_agents) utils.removeAgentTemplates(rxn);
        if (self.sanitize) {
            utils.sanitizeRxn(rxn, .{}) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.InvalidRGroups => {
                    ctx.failures += 1;
                    try ctx.stderr.print("reaction {d}: cannot sanitize: R groups do not match\n", .{item.line});
                    return false;
                },
            };
        }
        return true;
    }
};

const Convert = struct {
    to: OutFormat = .smarts,
    separate_agents: bool = false,
    canonical: ?bool = null,
    started: bool = false,
    transform: Transform = .{},

    fn reaction(self: *Convert, ctx: *Context, item: *Item) !void {
        const gpa = ctx.gpa;
        const out = ctx.stdout;
        if (item.rxn) |*r| {
            if (!try self.transform.apply(ctx, item, r)) {
                r.deinit();
                item.rxn = null;
            }
        }
        const rxn = if (item.rxn) |*r| r else {
            switch (self.to) {
                .smarts, .smiles, .engine => try out.writeByte('\n'),
                else => {},
            }
            return;
        };
        switch (self.to) {
            .smarts, .smiles, .engine => {
                const text = switch (self.to) {
                    .smarts => try rio.writeSmarts(gpa, rxn, .{ .canonical = self.canonical }),
                    .smiles => try rio.writeSmiles(gpa, rxn, .{ .canonical = self.canonical }),
                    else => try rxn.engineSmarts(gpa),
                };
                defer gpa.free(text);
                try out.writeAll(text);
                try out.writeByte('\n');
            },
            .rxn, .rxn3000 => {
                const block = try mdl.writeRxnBlock(gpa, rxn, .{ .separate_agents = self.separate_agents, .v3000 = self.to == .rxn3000 });
                defer gpa.free(block);
                try out.writeAll(block);
            },
            .mrv => {
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(gpa);
                var message: []const u8 = "";
                if (!self.started) try buf.appendSlice(gpa, mrv_reaction.header);
                mrv_reaction.appendDocument(gpa, &buf, rxn, .{ .message = &message }) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        ctx.failures += 1;
                        try ctx.stderr.print("reaction {d}: cannot write MRV: {s}\n", .{ item.line, message });
                        return;
                    },
                };
                self.started = true;
                try out.writeAll(buf.items);
            },
            .rdf, .rdf3000 => {
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(gpa);
                if (!self.started) try mdl.writeRdfHeader(gpa, &buf);
                self.started = true;
                var line_buf: [32]u8 = undefined;
                const line_text = try std.fmt.bufPrint(&line_buf, "{d}", .{item.line});
                var fields: std.ArrayList(mdl.DataField) = .empty;
                defer fields.deinit(gpa);
                for (item.fields) |f| {
                    if (!std.mem.eql(u8, f.name, "LINE")) try fields.append(gpa, f);
                }
                try fields.append(gpa, .{ .name = "LINE", .value = line_text });
                try mdl.writeRdfRecord(gpa, &buf, rxn, fields.items, .{ .separate_agents = self.separate_agents, .v3000 = self.to == .rdf3000 });
                try out.writeAll(buf.items);
            },
        }
    }
};

const ReactingAtoms = struct {
    mapped_only: bool = false,

    fn reaction(self: *ReactingAtoms, ctx: *Context, item: *Item) !void {
        const out = ctx.stdout;
        const rxn = if (item.rxn) |*r| r else return out.writeByte('\n');
        const lists = try utils.getReactingAtoms(ctx.gpa, rxn, self.mapped_only);
        defer {
            for (lists) |l| ctx.gpa.free(l);
            ctx.gpa.free(lists);
        }
        for (lists, 0..) |l, k| {
            if (k > 0) try out.writeByte(';');
            for (l, 0..) |atom, j| {
                if (j > 0) try out.writeByte(',');
                try out.print("{d}", .{atom});
            }
        }
        try out.writeByte('\n');
    }
};

/// Reads tab-separated lines and calls `handler.line(ctx, fields, line_no)`.
fn forEachLine(ctx: *Context, path: ?[]const u8, handler: anytype) !void {
    const text = ctx.readInput(path) catch |err| {
        try ctx.stderr.print("zchem rxn: cannot read input: {s}\n", .{@errorName(err)});
        ctx.failures += 1;
        return;
    };
    defer ctx.gpa.free(text);
    var it = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    var fields: std.ArrayList([]const u8) = .empty;
    defer fields.deinit(ctx.gpa);
    while (it.next()) |raw| {
        line_no += 1;
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0 and it.peek() == null) break;
        fields.clearRetainingCapacity();
        var f = std.mem.splitScalar(u8, line, '\t');
        while (f.next()) |x| try fields.append(ctx.gpa, x);
        try handler.line(ctx, fields.items, line_no);
    }
}

fn readReaction(ctx: *Context, text: []const u8, line_no: usize) !?rio.ChemicalReaction {
    var diag: rio.Diagnostic = .{};
    return rio.parseSmarts(ctx.gpa, text, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.InvalidReaction => {
            ctx.failures += 1;
            try ctx.stderr.print("line {d}: cannot read reaction: {s}\n", .{ line_no, diag.message });
            return null;
        },
    };
}

fn readMolecule(ctx: *Context, allocator: Allocator, text: []const u8, line_no: usize) !?zchem.Mol {
    return zchem.parseSmiles(allocator, text, .{ .smiles_dialect = ctx.dialect }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            ctx.failures += 1;
            try ctx.stderr.print("line {d}: cannot read SMILES {s}: {s}\n", .{ line_no, text, @errorName(err) });
            return null;
        },
    };
}

const Roles = struct {
    fn line(_: *Roles, ctx: *Context, fields: []const []const u8, line_no: usize) !void {
        const out = ctx.stdout;
        if (fields.len < 2) return out.writeByte('\n');
        var rxn = (try readReaction(ctx, fields[0], line_no)) orelse return out.writeByte('\n');
        defer rxn.deinit();
        var mol = (try readMolecule(ctx, ctx.gpa, fields[1], line_no)) orelse return out.writeByte('\n');
        defer mol.deinit();
        inline for (.{ rio.Role.reactant, rio.Role.product }, .{ "r=", " p=" }) |role, label| {
            try out.writeAll(label);
            const which = utils.matchingTemplates(ctx.gpa, &rxn, role, &mol) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.InvalidSmarts => &[_]u32{},
            };
            defer ctx.gpa.free(which);
            for (which, 0..) |w, k| {
                if (k > 0) try out.writeByte(',');
                try out.print("{d}", .{w});
            }
        }
        try out.writeByte('\n');
    }
};

const HasMatch = struct {
    agents: bool = false,

    fn line(self: *HasMatch, ctx: *Context, fields: []const []const u8, line_no: usize) !void {
        const out = ctx.stdout;
        if (fields.len < 2) return out.writeByte('\n');
        var rxn = (try readReaction(ctx, fields[0], line_no)) orelse return out.writeByte('\n');
        defer rxn.deinit();
        var q = (try readReaction(ctx, fields[1], line_no)) orelse return out.writeByte('\n');
        defer q.deinit();
        const found = utils.hasReactionSubstructMatch(ctx.gpa, &rxn, &q, self.agents) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.InvalidSmarts => {
                ctx.failures += 1;
                return out.writeByte('\n');
            },
        };
        try out.writeAll(if (found) "1\n" else "0\n");
    }
};

const SideChains = struct {
    dummies: bool = true,

    fn line(self: *SideChains, ctx: *Context, fields: []const []const u8, line_no: usize) !void {
        const out = ctx.stdout;
        if (fields.len < 2) return out.writeByte('\n');
        var arena = std.heap.ArenaAllocator.init(ctx.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var diag: zchem.reaction.Diagnostic = .{};
        var rxn = zchem.reaction.Reaction.parse(a, fields[0], &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.InvalidReaction => {
                ctx.failures += 1;
                try ctx.stderr.print("line {d}: cannot read reaction: {s}\n", .{ line_no, diag.message });
                return out.writeByte('\n');
            },
        };
        const n = rxn.numReactants();
        if (fields.len - 1 != n) {
            ctx.failures += 1;
            try ctx.stderr.print("line {d}: the reaction has {d} reactant template{s}, so the line needs {d} SMILES after it; found {d}\n", .{ line_no, n, if (n == 1) "" else "s", n, fields.len - 1 });
            return out.writeByte('\n');
        }
        const mols = try a.alloc(zchem.Mol, n);
        const ptrs = try a.alloc(*zchem.Mol, n);
        for (mols, ptrs, fields[1..]) |*m, *p, smi| {
            m.* = (try readMolecule(ctx, a, smi, line_no)) orelse return out.writeByte('\n');
            p.* = m;
        }
        var sets = rxn.runReactants(a, ptrs, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                ctx.failures += 1;
                return out.writeByte('\n');
            },
        };
        for (0..sets.len()) |i| {
            if (i > 0) try out.writeByte(' ');
            try out.writeByte('{');
            for (sets.get(i), 0..) |*p, k| {
                if (k > 0) try out.writeByte('|');
                var side = try utils.reduceProductToSideChains(a, p, &rxn.products[k], self.dummies);
                var canonical = true;
                zchem.reaction.sanitizeProduct(a, &side) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => canonical = false,
                };
                try out.writeAll(try zchem.writeSmiles(a, &side, .{ .canonical = canonical }));
            }
            try out.writeByte('}');
        }
        try out.writeByte('\n');
    }
};

const Extract = struct {
    details: bool = false,
    extractor: ?rtemplate.Extractor = null,

    fn line(self: *Extract, ctx: *Context, fields: []const []const u8, _: usize) !void {
        const out = ctx.stdout;
        if (self.extractor == null) self.extractor = try rtemplate.Extractor.init(ctx.gpa);
        var arena_state = std.heap.ArenaAllocator.init(ctx.gpa);
        defer arena_state.deinit();
        const outcome = self.extractor.?.extractReactionSmiles(arena_state.allocator(), fields[0]) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.NotAReaction => rtemplate.Outcome{ .failure = .unreadable },
        };
        switch (outcome) {
            .template => |t| {
                try out.writeAll(t.reaction_smarts);
                if (self.details) try out.print("\t{d}\t{d}\t{s}\tok", .{ @intFromBool(t.intra_only), @intFromBool(t.dimer_only), t.necessary_reagent });
            },
            .failure => |f| if (self.details) try out.print("\t\t\t\t{s}", .{@tagName(f)}),
        }
        try out.writeByte('\n');
    }
};

const Retro = struct {
    fn line(_: *Retro, ctx: *Context, fields: []const []const u8, line_no: usize) !void {
        const out = ctx.stdout;
        if (fields.len < 2) return out.writeByte('\n');
        var arena_state = std.heap.ArenaAllocator.init(ctx.gpa);
        defer arena_state.deinit();
        const outcomes = rretro.runText(arena_state.allocator(), fields[0], fields[1]) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                ctx.failures += 1;
                try ctx.stderr.print("line {d}: {s}\n", .{ line_no, @errorName(err) });
                return out.writeByte('\n');
            },
        };
        for (outcomes, 0..) |o, k| {
            if (k > 0) try out.writeByte('\t');
            try out.writeAll(o);
        }
        try out.writeByte('\n');
    }
};

const Canon = struct {
    options: rcanon.CanonicalOptions = .{},
    balance: bool = false,

    fn line(self: *Canon, ctx: *Context, fields: []const []const u8, line_no: usize) !void {
        const out = ctx.stdout;
        var arena_state = std.heap.ArenaAllocator.init(ctx.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const parsed = rcanon.parse(arena, fields[0], ctx.dialect) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                ctx.failures += 1;
                try ctx.stderr.print("line {d}: {s}\n", .{ line_no, @errorName(err) });
                return out.writeByte('\n');
            },
        };
        if (self.balance) {
            const b = rcanon.balance(parsed);
            try out.print("{s}\t{d}\n", .{ try rcanon.describe(arena, &b), b.bad_maps });
        } else {
            try out.writeAll(try rcanon.canonical(arena, parsed, self.options));
            try out.writeByte('\n');
        }
    }
};

const Fingerprint = struct {
    structural: bool = false,
    fp_type: ?rfp.FingerprintType = null,
    size: ?u32 = null,
    no_agents: bool = false,
    bit_ratio: ?f64 = null,
    weights: ?[2]i64 = null,

    fn params(self: *const Fingerprint) rfp.Params {
        var p = if (self.structural) rfp.default_structural else rfp.default_difference;
        if (self.fp_type) |t| p.fp_type = t;
        if (self.size) |n| p.fp_size = n;
        if (self.no_agents) p.include_agents = false;
        if (self.bit_ratio) |r| p.bit_ratio_agents = r;
        if (self.weights) |w| {
            p.non_agent_weight = w[0];
            p.agent_weight = w[1];
        }
        return p;
    }

    fn reaction(self: *Fingerprint, ctx: *Context, item: *Item) !void {
        const out = ctx.stdout;
        const rxn = if (item.rxn) |*r| r else return out.writeByte('\n');
        const p = self.params();
        if (self.structural) {
            var fp = rfp.structuralFingerprint(ctx.gpa, rxn, p) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.UnsupportedFingerprintType => return self.unsupported(ctx),
                // `run` rejects such sizes first (`validStructuralSize`).
                error.InvalidFingerprintSize => unreachable,
            };
            defer fp.deinit();
            var first = true;
            for (0..fp.n_bits) |bit| {
                if (!fp.isSet(bit)) continue;
                if (!first) try out.writeByte(' ');
                first = false;
                try out.print("{d}", .{bit});
            }
        } else {
            var fp = rfp.differenceFingerprint(ctx.gpa, rxn, p) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.UnsupportedFingerprintType => return self.unsupported(ctx),
                // Counts are folded without count simulation, and `run`
                // refuses a size of 0.
                error.InvalidFingerprintSize => unreachable,
            };
            defer fp.deinit();
            for (fp.items, 0..) |e, k| {
                if (k > 0) try out.writeByte(' ');
                try out.print("{d}:{d}", .{ e.index, e.value });
            }
        }
        try out.writeByte('\n');
    }

    fn unsupported(_: *Fingerprint, ctx: *Context) !void {
        ctx.failures += 1;
        try ctx.stderr.writeAll("zchem rxn fp: the difference fingerprint takes atompair, torsion or morgan\n");
        try ctx.stdout.writeByte('\n');
    }
};

const Enumerate = struct {
    reaction: ?[]const u8 = null,
    strategy: ?renum.Strategy = null,
    max_products: usize = 0,
    steps: ?u64 = null,
    seed: ?u32 = null,
    reagent_max_matches: ?usize = null,
    sane_partial_products: bool = false,

    fn run(self: *Enumerate, ctx: *Context, files: []const []const u8) !void {
        const gpa = ctx.gpa;
        const text = self.reaction orelse {
            ctx.failures += 1;
            return ctx.stderr.writeAll("zchem rxn enumerate: --reaction is required\n");
        };
        // Options of one kind of enumeration are refused with the other,
        // not ignored.
        if (self.strategy == null and (self.steps != null or self.seed != null or self.reagent_max_matches != null or self.sane_partial_products)) {
            ctx.failures += 1;
            return ctx.stderr.writeAll("zchem rxn enumerate: --steps, --seed, --reagent-max-matches and --sane-partial-products need --strategy cartesian, random or random-all-bbs\n");
        }
        if (self.strategy != null and self.max_products != 0) {
            ctx.failures += 1;
            return ctx.stderr.writeAll("zchem rxn enumerate: --max-products is for --strategy all; use --steps\n");
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var diag: zchem.reaction.Diagnostic = .{};
        var rxn = zchem.reaction.Reaction.parse(gpa, text, &diag) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.InvalidReaction => {
                ctx.failures += 1;
                return ctx.stderr.print("zchem rxn enumerate: cannot read reaction: {s}\n", .{diag.message});
            },
        };
        defer rxn.deinit();
        if (files.len != rxn.numReactants()) {
            ctx.failures += 1;
            return ctx.stderr.print("zchem rxn enumerate: the reaction has {d} reactant templates, {d} files given\n", .{ rxn.numReactants(), files.len });
        }
        const lists = try a.alloc([]*zchem.Mol, files.len);
        for (files, lists) |path, *list| {
            const content = ctx.readInput(path) catch |err| {
                ctx.failures += 1;
                return ctx.stderr.print("zchem rxn enumerate: cannot read {s}: {s}\n", .{ path, @errorName(err) });
            };
            var mols: std.ArrayList(*zchem.Mol) = .empty;
            var it = std.mem.splitScalar(u8, content, '\n');
            var line_no: usize = 0;
            while (it.next()) |raw| {
                line_no += 1;
                const line = std.mem.trim(u8, raw, " \t\r");
                if (line.len == 0) continue;
                const end = std.mem.indexOfAny(u8, line, " \t") orelse line.len;
                const m = try a.create(zchem.Mol);
                m.* = (try readMolecule(ctx, a, line[0..end], line_no)) orelse continue;
                try mols.append(a, m);
            }
            gpa.free(content);
            list.* = mols.items;
        }
        const out = ctx.stdout;
        const pick = try a.alloc(u32, files.len);
        const strategy = self.strategy orelse {
            const const_lists = try a.alloc([]const *zchem.Mol, lists.len);
            for (lists, const_lists) |l, *c| c.* = l;
            var lib = try renum.enumerateLibraryFromReaction(gpa, &rxn, const_lists, .{ .max_products = self.max_products });
            defer lib.deinit();
            for (0..lib.len()) |i| {
                try writeSet(a, out, 0, lib.reactantsOf(i), lib.get(i));
            }
            return;
        };
        const const_lists = try a.alloc([]const *zchem.Mol, lists.len);
        for (lists, const_lists) |l, *c| c.* = l;
        var e = try renum.Enumerator.init(gpa, &rxn, const_lists, .{
            .strategy = strategy,
            .reagent_max_match_count = self.reagent_max_matches,
            .sane_partial_products = self.sane_partial_products,
            .seed = self.seed orelse 1,
        });
        defer e.deinit();
        const steps: u64 = self.steps orelse if (strategy == .cartesian) @as(u64, std.math.maxInt(u64)) else 100;
        var step: u64 = 0;
        while (step < steps and e.hasNext()) : (step += 1) {
            var sets = try e.next(gpa, pick);
            defer sets.deinit();
            if (sets.len() == 0) try writeSet(a, out, step, pick, null);
            for (0..sets.len()) |i| try writeSet(a, out, step, pick, sets.get(i));
        }
    }

    fn writeSet(a: Allocator, out: *Io.Writer, step: u64, pick: []const u32, products: ?[]zchem.Mol) !void {
        try out.print("{d}\t", .{step});
        for (pick, 0..) |p, k| {
            if (k > 0) try out.writeByte(',');
            try out.print("{d}", .{p});
        }
        try out.writeByte('\t');
        if (products) |ps| {
            for (ps, 0..) |*p, k| {
                if (k > 0) try out.writeByte('.');
                var copy = try p.clone(a);
                zchem.reaction.sanitizeProduct(a, &copy) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        try out.writeByte('!');
                        continue;
                    },
                };
                try out.writeAll(try zchem.writeSmiles(a, &copy, .{}));
            }
        }
        try out.writeByte('\n');
    }
};

fn parseFormat(text: []const u8) ?Format {
    return std.meta.stringToEnum(Format, text);
}

/// Entry point: `args` are the arguments after `rxn`.
pub fn run(init: std.process.Init, args: []const []const u8, stdout: *Io.Writer, stderr: *Io.Writer) !u8 {
    if (args.len == 0) {
        try stderr.writeAll(usage_text);
        return 1;
    }
    // `zchem rxn --help` and `zchem rxn SUBCOMMAND ... --help`.
    for (args) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
        try stdout.writeAll(usage_text);
        return 0;
    };
    var ctx: Context = .{ .init = init, .gpa = init.gpa, .stdout = stdout, .stderr = stderr };
    const command = args[0];
    var input: Input = .{};
    var positional: std.ArrayList([]const u8) = .empty;
    defer positional.deinit(init.gpa);
    var convert: Convert = .{};
    var reacting: ReactingAtoms = .{};
    var roles: Roles = .{};
    var has_match: HasMatch = .{};
    var side_chains: SideChains = .{};
    var fp: Fingerprint = .{};
    var enumerate: Enumerate = .{};
    var extract: Extract = .{};
    var retro: Retro = .{};
    var canon: Canon = .{};
    defer if (extract.extractor) |*e| e.deinit();
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        const value: ?[]const u8 = if (i + 1 < args.len) args[i + 1] else null;
        if (std.mem.eql(u8, arg, "--from")) {
            input.from = parseFormat(value orelse "") orelse return usage(stderr, "--from needs smarts, smiles, rxn, rdf, mrv or cdxml");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--to")) {
            convert.to = std.meta.stringToEnum(OutFormat, value orelse "") orelse return usage(stderr, "unknown --to format");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--separate-agents")) {
            convert.separate_agents = true;
        } else if (std.mem.eql(u8, arg, "--no-canonical")) {
            convert.canonical = false;
        } else if (std.mem.eql(u8, arg, "--remove-unmapped") or std.mem.eql(u8, arg, "--remove-unmapped-products")) {
            const t = std.fmt.parseFloat(f64, value orelse "") catch std.math.nan(f64);
            if (!std.math.isFinite(t)) {
                try stderr.print("zchem rxn: {s} needs a fraction\n", .{arg});
                return 1;
            }
            if (std.mem.eql(u8, arg, "--remove-unmapped")) convert.transform.remove_unmapped = t else convert.transform.remove_unmapped_products = t;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--drop-unmapped")) {
            convert.transform.drop_unmapped = true;
        } else if (std.mem.eql(u8, arg, "--remove-agents")) {
            convert.transform.remove_agents = true;
        } else if (std.mem.eql(u8, arg, "--sanitize")) {
            convert.transform.sanitize = true;
        } else if (std.mem.eql(u8, arg, "--mapped-only")) {
            reacting.mapped_only = true;
        } else if (std.mem.eql(u8, arg, "--agents")) {
            has_match.agents = true;
        } else if (std.mem.eql(u8, arg, "--no-maps")) {
            canon.options.maps = false;
        } else if (std.mem.eql(u8, arg, "--details")) {
            extract.details = true;
        } else if (std.mem.eql(u8, arg, "--no-dummies")) {
            side_chains.dummies = false;
        } else if (std.mem.eql(u8, arg, "--smiles-dialect")) {
            ctx.dialect = std.meta.stringToEnum(zchem.smiles_parser.Dialect, value orelse "") orelse return usage(stderr, "--smiles-dialect needs opensmiles or rdkit");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--reaction")) {
            enumerate.reaction = value orelse return usage(stderr, "--reaction needs a reaction SMARTS");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--strategy")) {
            const v = value orelse "";
            enumerate.strategy = if (std.mem.eql(u8, v, "all"))
                null
            else if (std.mem.eql(u8, v, "cartesian"))
                .cartesian
            else if (std.mem.eql(u8, v, "random"))
                .random
            else if (std.mem.eql(u8, v, "random-all-bbs"))
                .random_all_bbs
            else
                return usage(stderr, "--strategy needs all, cartesian, random or random-all-bbs");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--max-products")) {
            enumerate.max_products = std.fmt.parseInt(usize, value orelse "", 10) catch return usage(stderr, "--max-products needs a number");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            enumerate.steps = std.fmt.parseInt(u64, value orelse "", 10) catch return usage(stderr, "--steps needs a number");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            enumerate.seed = std.fmt.parseInt(u32, value orelse "", 10) catch return usage(stderr, "--seed needs a number");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--reagent-max-matches")) {
            enumerate.reagent_max_matches = std.fmt.parseInt(usize, value orelse "", 10) catch return usage(stderr, "--reagent-max-matches needs a number");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--sane-partial-products")) {
            enumerate.sane_partial_products = true;
        } else if (std.mem.eql(u8, arg, "--structural")) {
            fp.structural = true;
        } else if (std.mem.eql(u8, arg, "--no-agents")) {
            fp.no_agents = true;
            canon.options.agents = false;
        } else if (std.mem.eql(u8, arg, "--fp-type")) {
            const names = [_]struct { name: []const u8, t: rfp.FingerprintType }{
                .{ .name = "atompair", .t = .atom_pair },
                .{ .name = "torsion", .t = .topological_torsion },
                .{ .name = "morgan", .t = .morgan },
                .{ .name = "rdkit", .t = .rdkit },
                .{ .name = "pattern", .t = .pattern },
            };
            const v = value orelse "";
            fp.fp_type = for (names) |n| {
                if (std.mem.eql(u8, n.name, v)) break n.t;
            } else return usage(stderr, "--fp-type needs atompair, torsion, morgan, rdkit or pattern");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--size")) {
            fp.size = std.fmt.parseInt(u32, value orelse "", 10) catch return usage(stderr, "--size needs a number");
            if (fp.size.? == 0) return usage(stderr, "--size must be positive");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--bit-ratio")) {
            fp.bit_ratio = std.fmt.parseFloat(f64, value orelse "") catch return usage(stderr, "--bit-ratio needs a number");
            if (!(fp.bit_ratio.? >= 0) or std.math.isInf(fp.bit_ratio.?)) return usage(stderr, "--bit-ratio needs a number of at least 0");
            i += 1;
        } else if (std.mem.eql(u8, arg, "--weights")) {
            const v = value orelse "";
            const comma = std.mem.indexOfScalar(u8, v, ',') orelse return usage(stderr, "--weights needs N,M");
            const w0 = std.fmt.parseInt(i64, v[0..comma], 10) catch return usage(stderr, "--weights needs N,M");
            const w1 = std.fmt.parseInt(i64, v[comma + 1 ..], 10) catch return usage(stderr, "--weights needs N,M");
            fp.weights = .{ w0, w1 };
            i += 1;
        } else if (arg.len > 1 and arg[0] == '-') {
            try stderr.print("zchem rxn: unknown option '{s}'\n", .{arg});
            return 1;
        } else {
            try positional.append(init.gpa, arg);
        }
    }
    if (positional.items.len > 0) input.path = positional.items[0];
    if (std.mem.eql(u8, command, "fp") and fp.structural) {
        // Each part (reactants, products, agents) is folded at its own
        // size; atom pairs and torsions need more bits than count bounds.
        var p = fp.params();
        if (!rfp.validStructuralSize(p)) {
            const wanted = p.fp_size;
            const sizes = rfp.structuralSizes(p);
            try stderr.print("zchem rxn: --size {d} gives parts of {d} bits (reactants, products) and {d} (agents); " ++
                "atompair and torsion need at least 5 bits in every part", .{ wanted, sizes.reactants, sizes.agents });
            // The part sizes do not grow evenly with the size (the agents'
            // share is rounded to even), so look for the next one that works.
            while (p.fp_size < std.math.maxInt(u32)) {
                p.fp_size += 1;
                if (rfp.validStructuralSize(p)) break;
            }
            if (rfp.validStructuralSize(p)) {
                try stderr.print(": the smallest --size above {d} that works for these options is {d}\n", .{ wanted, p.fp_size });
            } else try stderr.writeAll("\n");
            return 1;
        }
    }
    if (std.mem.eql(u8, command, "convert")) {
        try ctx.forEachReaction(input, &convert);
        if (convert.to == .mrv and convert.started) try stdout.writeAll(mrv_reaction.footer ++ "\n");
    } else if (std.mem.eql(u8, command, "reacting-atoms")) {
        try ctx.forEachReaction(input, &reacting);
    } else if (std.mem.eql(u8, command, "roles")) {
        try forEachLine(&ctx, input.path, &roles);
    } else if (std.mem.eql(u8, command, "has-match")) {
        try forEachLine(&ctx, input.path, &has_match);
    } else if (std.mem.eql(u8, command, "enumerate")) {
        try enumerate.run(&ctx, positional.items);
    } else if (std.mem.eql(u8, command, "fp")) {
        try ctx.forEachReaction(input, &fp);
    } else if (std.mem.eql(u8, command, "side-chains")) {
        try forEachLine(&ctx, input.path, &side_chains);
    } else if (std.mem.eql(u8, command, "extract")) {
        try forEachLine(&ctx, input.path, &extract);
    } else if (std.mem.eql(u8, command, "retro")) {
        try forEachLine(&ctx, input.path, &retro);
    } else if (std.mem.eql(u8, command, "canon")) {
        try forEachLine(&ctx, input.path, &canon);
    } else if (std.mem.eql(u8, command, "balance")) {
        canon.balance = true;
        try forEachLine(&ctx, input.path, &canon);
    } else {
        try stderr.print("zchem rxn: unknown command '{s}'\n", .{command});
        return 1;
    }
    return if (ctx.failures > 0) 2 else 0;
}

fn usage(stderr: *Io.Writer, message: []const u8) !u8 {
    try stderr.print("zchem rxn: {s}\n", .{message});
    return 1;
}
