//! Featurization: a molecule to a row of numbers, described by a spec string.
//!
//! A spec lists blocks separated by `;`; the row of a molecule is the blocks
//! side by side, in the order given:
//!
//!     morgan:radius=2,size=2048,counts;maccs;rdkit217
//!
//! A block is `name` or `name:param,param,...`, a parameter `key=value` or a
//! bare flag. Blocks and their parameters (defaults first):
//!
//! - `morgan`: `radius=2`, `size=2048`, `counts` (folded counts instead of
//!   bits), `features` (FCFP), `chirality`.
//! - `rdkitfp`: RDKit's hashed-subgraph fingerprint, `size=2048`.
//! - `pattern`: RDKit's pattern fingerprint, `size=2048`.
//! - `atompair`, `torsion`: `size=2048`, `counts` (hashed counts; the bits
//!   use count simulation, as RDKit's bit-vector fingerprints), `chirality`.
//! - `maccs`: the 167 MACCS keys (bit 0 is always 0, as in RDKit).
//! - `mqn`: 42 molecular quantum numbers.
//! - `erg`: the 315 elements of the extended reduced graph fingerprint.
//! - `rdkit217` (alias `descriptors`): RDKit's 217 descriptors.
//! - `desc`: the numeric columns of `zchem desc`.
//! - `mordred`: mordred's 1,613 2D descriptors.
//!
//! Everything is computed as `f64` into one row; `Matrix` encodings
//! (`f32`, `f64`, `u8`, packed bits) are the caller's business. A descriptor
//! that cannot be computed is NaN.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const descriptor_list = @import("descriptor_list.zig");
const mordred = @import("mordred.zig");
const descriptors = @import("descriptors.zig");
const crippen = @import("crippen.zig");
const qed = @import("qed.zig");
const topological = @import("topological.zig");
const surface = @import("surface.zig");

const Mol = mol_mod.Mol;

pub const Kind = enum { morgan, rdkitfp, pattern, atompair, torsion, maccs, mqn, erg, rdkit217, desc, mordred };

pub const default_size = 2048;
pub const max_size = 1 << 20;

pub const Block = struct {
    kind: Kind,
    radius: u8 = 2,
    size: usize = default_size,
    counts: bool = false,
    features: bool = false,
    chirality: bool = false,

    fn hasSize(kind: Kind) bool {
        return switch (kind) {
            .morgan, .rdkitfp, .pattern, .atompair, .torsion => true,
            else => false,
        };
    }

    /// Number of columns.
    pub fn columns(self: Block) usize {
        return switch (self.kind) {
            .morgan, .rdkitfp, .pattern, .atompair, .torsion => self.size,
            .maccs => fingerprint.maccs.bit_count,
            .mqn => fingerprint.mqn.size,
            .erg => fingerprint.erg.default_length,
            .rdkit217 => descriptor_list.names.len,
            .desc => desc_names.len,
            .mordred => mordred.names.len,
        };
    }

    /// Whether every column is 0 or 1.
    pub fn isBits(self: Block) bool {
        return switch (self.kind) {
            .morgan, .atompair, .torsion => !self.counts,
            .rdkitfp, .pattern, .maccs => true,
            else => false,
        };
    }
};

pub const ParseError = error{ EmptySpec, UnknownBlock, UnknownParameter, InvalidValue } || Allocator.Error;

/// What was wrong with a spec.
pub const Diagnostic = struct {
    buffer: [200]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buffer[0..self.len];
    }

    fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.buffer, fmt, args) catch self.buffer[0..0];
        self.len = text.len;
    }
};

pub const Spec = struct {
    allocator: Allocator,
    blocks: []Block,

    pub fn deinit(self: *Spec) void {
        self.allocator.free(self.blocks);
        self.* = undefined;
    }

    /// Parses a spec string; `diagnostic` says what is wrong on failure.
    pub fn parse(allocator: Allocator, text: []const u8, diagnostic: ?*Diagnostic) ParseError!Spec {
        var scratch: Diagnostic = .{};
        const diag = diagnostic orelse &scratch;
        var blocks: std.ArrayList(Block) = .empty;
        errdefer blocks.deinit(allocator);
        var parts = std.mem.splitScalar(u8, text, ';');
        while (parts.next()) |raw| {
            const part = std.mem.trim(u8, raw, " \t\r\n");
            if (part.len == 0) continue;
            const colon = std.mem.indexOfScalar(u8, part, ':');
            const name = std.mem.trim(u8, part[0 .. colon orelse part.len], " \t");
            const kind = kindFromName(name) orelse {
                diag.set("unknown block '{s}'", .{name});
                return error.UnknownBlock;
            };
            var block: Block = .{ .kind = kind };
            if (colon) |c| {
                var params = std.mem.splitScalar(u8, part[c + 1 ..], ',');
                while (params.next()) |p_raw| {
                    const p = std.mem.trim(u8, p_raw, " \t");
                    if (p.len == 0) continue;
                    try setParameter(&block, p, diag);
                }
            }
            try blocks.append(allocator, block);
        }
        if (blocks.items.len == 0) {
            diag.set("the spec lists no block", .{});
            return error.EmptySpec;
        }
        return .{ .allocator = allocator, .blocks = try blocks.toOwnedSlice(allocator) };
    }

    pub fn columns(self: Spec) usize {
        var n: usize = 0;
        for (self.blocks) |b| n += b.columns();
        return n;
    }

    /// Whether every column is 0 or 1.
    pub fn allBits(self: Spec) bool {
        for (self.blocks) |b| if (!b.isBits()) return false;
        return true;
    }

    /// The column names, in order, owned by `arena`.
    pub fn columnNames(self: Spec, arena: Allocator) Allocator.Error![][]const u8 {
        const names = try arena.alloc([]const u8, self.columns());
        var k: usize = 0;
        for (self.blocks) |b| {
            switch (b.kind) {
                .rdkit217 => for (descriptor_list.names) |n| {
                    names[k] = n;
                    k += 1;
                },
                .desc => for (desc_names) |n| {
                    names[k] = n;
                    k += 1;
                },
                .mordred => for (mordred.names) |n| {
                    names[k] = n;
                    k += 1;
                },
                else => {
                    const prefix: []const u8 = switch (b.kind) {
                        .morgan => try std.fmt.allocPrint(arena, "{s}morgan{d}{s}", .{
                            if (b.features) "f" else "",
                            b.radius,
                            if (b.counts) "c" else "",
                        }),
                        .rdkitfp => "rdkitfp",
                        .pattern => "pattern",
                        .atompair => if (b.counts) "atompairc" else "atompair",
                        .torsion => if (b.counts) "torsionc" else "torsion",
                        .maccs => "maccs",
                        .mqn => "mqn",
                        .erg => "erg",
                        else => unreachable,
                    };
                    for (0..b.columns()) |i| {
                        names[k] = try std.fmt.allocPrint(arena, "{s}_{d}", .{ prefix, i });
                        k += 1;
                    }
                },
            }
        }
        return names;
    }
};

fn kindFromName(name: []const u8) ?Kind {
    if (std.mem.eql(u8, name, "descriptors")) return .rdkit217;
    return std.meta.stringToEnum(Kind, name);
}

fn setParameter(block: *Block, p: []const u8, diag: *Diagnostic) ParseError!void {
    const eq = std.mem.indexOfScalar(u8, p, '=');
    const key = std.mem.trim(u8, p[0 .. eq orelse p.len], " \t");
    const value: ?[]const u8 = if (eq) |e| std.mem.trim(u8, p[e + 1 ..], " \t") else null;
    const kind = block.kind;
    if (std.mem.eql(u8, key, "radius") and kind == .morgan) {
        block.radius = parseNumber(u8, key, value, diag) orelse return error.InvalidValue;
        if (block.radius > 16) {
            diag.set("radius must be at most 16", .{});
            return error.InvalidValue;
        }
    } else if (std.mem.eql(u8, key, "size") and Block.hasSize(kind)) {
        block.size = parseNumber(usize, key, value, diag) orelse return error.InvalidValue;
        if (block.size == 0 or block.size > max_size) {
            diag.set("size must be between 1 and {d}", .{max_size});
            return error.InvalidValue;
        }
        if ((kind == .atompair or kind == .torsion) and !fingerprint.validFoldSize(block.size, &fingerprint.default_count_bounds)) {
            diag.set("size must be at least {d} for {s}", .{ fingerprint.default_count_bounds.len + 1, @tagName(kind) });
            return error.InvalidValue;
        }
    } else if (std.mem.eql(u8, key, "counts") and (kind == .morgan or kind == .atompair or kind == .torsion)) {
        block.counts = parseFlag(key, value, diag) orelse return error.InvalidValue;
    } else if (std.mem.eql(u8, key, "features") and kind == .morgan) {
        block.features = parseFlag(key, value, diag) orelse return error.InvalidValue;
    } else if (std.mem.eql(u8, key, "chirality") and (kind == .morgan or kind == .atompair or kind == .torsion)) {
        block.chirality = parseFlag(key, value, diag) orelse return error.InvalidValue;
    } else {
        diag.set("block '{s}' has no parameter '{s}'", .{ @tagName(kind), key });
        return error.UnknownParameter;
    }
}

fn parseNumber(comptime T: type, key: []const u8, value: ?[]const u8, diag: *Diagnostic) ?T {
    const text = value orelse {
        diag.set("parameter '{s}' needs a value", .{key});
        return null;
    };
    return std.fmt.parseInt(T, text, 10) catch {
        diag.set("invalid value '{s}' for '{s}'", .{ text, key });
        return null;
    };
}

fn parseFlag(key: []const u8, value: ?[]const u8, diag: *Diagnostic) ?bool {
    const text = value orelse return true;
    if (std.mem.eql(u8, text, "1") or std.mem.eql(u8, text, "true")) return true;
    if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "false")) return false;
    diag.set("invalid value '{s}' for '{s}' (true or false)", .{ text, key });
    return null;
}

/// The columns of the `desc` block: those of `zchem desc` without the SMILES
/// and the formula.
pub const desc_names = [_][]const u8{
    "mol_weight",            "exact_mass",             "formal_charge",             "heavy_atoms",
    "heteroatoms",           "rings",                  "aromatic_rings",            "rotatable_bonds",
    "h_bond_donors",         "h_bond_acceptors",       "lipinski_donors",           "lipinski_acceptors",
    "fraction_csp3",         "stereocenters",          "unspecified_stereocenters", "tpsa",
    "crippen_logp",          "crippen_mr",             "amide_bonds",               "spiro_atoms",
    "bridgehead_atoms",      "saturated_rings",        "aliphatic_rings",           "aromatic_heterocycles",
    "aromatic_carbocycles",  "saturated_heterocycles", "saturated_carbocycles",     "aliphatic_heterocycles",
    "aliphatic_carbocycles", "heterocycles",           "valence_electrons",         "radical_electrons",
    "heavy_atom_mol_weight", "balaban_j",              "bertz_ct",                  "chi0",
    "chi1",                  "chi0v",                  "chi1v",                     "chi2v",
    "chi3v",                 "chi4v",                  "chi0n",                     "chi1n",
    "chi2n",                 "chi3n",                  "chi4n",                     "kappa1",
    "kappa2",                "kappa3",                 "hall_kier_alpha",           "qed",
    "labute_asa",            "peoe_vsa1",              "peoe_vsa2",                 "peoe_vsa3",
    "peoe_vsa4",             "peoe_vsa5",              "peoe_vsa6",                 "peoe_vsa7",
    "peoe_vsa8",             "peoe_vsa9",              "peoe_vsa10",                "peoe_vsa11",
    "peoe_vsa12",            "peoe_vsa13",             "peoe_vsa14",                "smr_vsa1",
    "smr_vsa2",              "smr_vsa3",               "smr_vsa4",                  "smr_vsa5",
    "smr_vsa6",              "smr_vsa7",               "smr_vsa8",                  "smr_vsa9",
    "smr_vsa10",             "slogp_vsa1",             "slogp_vsa2",                "slogp_vsa3",
    "slogp_vsa4",            "slogp_vsa5",             "slogp_vsa6",                "slogp_vsa7",
    "slogp_vsa8",            "slogp_vsa9",             "slogp_vsa10",               "slogp_vsa11",
    "slogp_vsa12",
};

fn num(x: anytype) f64 {
    return switch (@typeInfo(@TypeOf(x))) {
        .int, .comptime_int => @floatFromInt(x),
        .bool => if (x) 1 else 0,
        else => @floatCast(x),
    };
}

/// The compiled models a spec needs. Immutable once built, so one featurizer
/// serves every thread. Create it with `create` (it holds pointers into
/// itself).
pub const Featurizer = struct {
    allocator: Allocator,
    spec: Spec,
    n_columns: usize,
    rdkit: ?descriptor_list.Calculator = null,
    mordred_calc: ?mordred.Calculator = null,
    crippen_model: ?crippen.Model = null,
    qed_model: ?qed.Model = null,
    maccs_gen: ?fingerprint.maccs.Generator = null,
    pattern_gen: ?fingerprint.pattern.Generator = null,
    erg_gen: ?fingerprint.erg.Generator = null,
    features: ?fingerprint.feature.Patterns = null,

    /// `spec` is borrowed and must outlive the featurizer.
    pub fn create(allocator: Allocator, spec: Spec) Allocator.Error!*Featurizer {
        const self = try allocator.create(Featurizer);
        errdefer allocator.destroy(self);
        self.* = .{ .allocator = allocator, .spec = spec, .n_columns = spec.columns() };
        errdefer self.deinitModels();
        for (spec.blocks) |b| switch (b.kind) {
            .rdkit217 => if (self.rdkit == null) {
                self.rdkit = try descriptor_list.Calculator.init(allocator);
            },
            .mordred => if (self.mordred_calc == null) {
                self.mordred_calc = try mordred.Calculator.init(allocator);
            },
            .desc => {
                if (self.crippen_model == null) self.crippen_model = try crippen.Model.init(allocator);
                if (self.qed_model == null) self.qed_model = try qed.Model.init(allocator);
            },
            .maccs => if (self.maccs_gen == null) {
                self.maccs_gen = try fingerprint.maccs.Generator.init(allocator);
            },
            .pattern => if (self.pattern_gen == null) {
                self.pattern_gen = try fingerprint.pattern.Generator.init(allocator);
            },
            .erg => if (self.erg_gen == null) {
                self.erg_gen = try fingerprint.erg.Generator.init(allocator);
            },
            .morgan => if (b.features and self.features == null) {
                self.features = try fingerprint.feature.Patterns.init(allocator);
            },
            else => {},
        };
        return self;
    }

    fn deinitModels(self: *Featurizer) void {
        if (self.rdkit) |*x| x.deinit();
        if (self.mordred_calc) |*x| x.deinit();
        if (self.crippen_model) |*x| x.deinit();
        if (self.qed_model) |*x| x.deinit();
        if (self.maccs_gen) |*x| x.deinit();
        if (self.pattern_gen) |*x| x.deinit();
        if (self.erg_gen) |*x| x.deinit();
        if (self.features) |*x| x.deinit();
    }

    pub fn destroy(self: *Featurizer) void {
        self.deinitModels();
        self.allocator.destroy(self);
    }

    /// Fills `row` (`n_columns` entries) for a sanitized molecule. Scratch
    /// memory comes from `allocator` and is not freed (pass an arena).
    pub fn compute(self: *const Featurizer, allocator: Allocator, mol: *Mol, row: []f64) fingerprint.FoldError!void {
        std.debug.assert(row.len == self.n_columns);
        var at: usize = 0;
        for (self.spec.blocks) |b| {
            const out = row[at..][0..b.columns()];
            at += out.len;
            try self.block(allocator, b, mol, out);
        }
    }

    fn block(self: *const Featurizer, allocator: Allocator, b: Block, mol: *Mol, out: []f64) fingerprint.FoldError!void {
        switch (b.kind) {
            .morgan => {
                const options: fingerprint.MorganOptions = .{
                    .radius = b.radius,
                    .features = b.features,
                    .feature_patterns = if (self.features) |*f| f else null,
                    .include_chirality = b.chirality,
                };
                if (b.counts) {
                    const counts = try fingerprint.morganCounts(allocator, mol, options);
                    @memset(out, 0);
                    for (counts.items) |item| out[item.code % b.size] += @floatFromInt(item.count);
                } else {
                    const words = try allocator.alloc(u64, fingerprint.wordCount(b.size));
                    try fingerprint.morganBits(allocator, mol, options, b.size, words);
                    expandBits(words, out);
                }
            },
            .rdkitfp => {
                const words = try allocator.alloc(u64, fingerprint.wordCount(b.size));
                fingerprint.rdkit.bits(allocator, mol, .{}, b.size, words) catch |e| return fingerprint.rdkit.validOnly(e);
                expandBits(words, out);
            },
            .pattern => {
                const words = try allocator.alloc(u64, fingerprint.wordCount(b.size));
                try self.pattern_gen.?.bits(allocator, mol, b.size, words);
                expandBits(words, out);
            },
            .atompair => {
                if (b.counts) {
                    const counts = try fingerprint.atom_pair.hashedCounts(allocator, mol, .{ .include_chirality = b.chirality }, b.size);
                    @memset(out, 0);
                    for (counts.items) |item| out[item.code] += @floatFromInt(item.count);
                } else {
                    const words = try allocator.alloc(u64, fingerprint.wordCount(b.size));
                    try fingerprint.atom_pair.bits(allocator, mol, .{
                        .include_chirality = b.chirality,
                        .count_bounds = &fingerprint.default_count_bounds,
                    }, b.size, words);
                    expandBits(words, out);
                }
            },
            .torsion => {
                if (b.counts) {
                    const counts = try fingerprint.torsion.hashedCounts(allocator, mol, .{ .include_chirality = b.chirality }, b.size);
                    @memset(out, 0);
                    for (counts.items) |item| out[item.code] += @floatFromInt(item.count);
                } else {
                    const words = try allocator.alloc(u64, fingerprint.wordCount(b.size));
                    try fingerprint.torsion.bits(allocator, mol, .{
                        .include_chirality = b.chirality,
                        .count_bounds = &fingerprint.default_count_bounds,
                    }, b.size, words);
                    expandBits(words, out);
                }
            },
            .maccs => {
                const bits = try self.maccs_gen.?.bits(allocator, mol);
                expandBits(&bits.words, out);
            },
            .mqn => {
                const values = try fingerprint.mqn.compute(mol);
                for (values, out) |v, *o| o.* = @floatFromInt(v);
            },
            .erg => try self.erg_gen.?.compute(allocator, mol, .{}, out),
            .rdkit217 => try self.rdkit.?.calc(allocator, mol, out),
            .mordred => {
                const values = try allocator.alloc(mordred.Value, mordred.names.len);
                try self.mordred_calc.?.calc(allocator, mol, values);
                for (values, out) |v, *o| o.* = v.get() orelse std.math.nan(f64);
            },
            .desc => try self.basic(allocator, mol, out),
        }
    }

    fn basic(self: *const Featurizer, allocator: Allocator, m: *Mol, out: []f64) Allocator.Error!void {
        const d = try descriptors.calcAll(allocator, m);
        const c = try self.crippen_model.?.calc(allocator, m);
        const k = d.ring_kinds;
        const topo = topological;
        var w: Writer = .{ .out = out };
        w.put(d.mol_weight);
        w.put(d.exact_mass);
        w.put(d.formal_charge);
        w.put(d.heavy_atoms);
        w.put(d.heteroatoms);
        w.put(d.rings);
        w.put(d.aromatic_rings);
        w.put(d.rotatable_bonds);
        w.put(d.h_bond_donors);
        w.put(d.h_bond_acceptors);
        w.put(d.lipinski_donors);
        w.put(d.lipinski_acceptors);
        w.put(d.fraction_csp3);
        w.put(d.stereocenters);
        w.put(d.unspecified_stereocenters);
        w.put(d.tpsa);
        w.put(c.logp);
        w.put(c.mr);
        w.put(d.amide_bonds);
        w.put(d.spiro_atoms);
        w.put(d.bridgehead_atoms);
        w.put(k.saturated);
        w.put(k.aliphatic);
        w.put(k.aromatic_heterocycles);
        w.put(k.aromatic_carbocycles);
        w.put(k.saturated_heterocycles);
        w.put(k.saturated_carbocycles);
        w.put(k.aliphatic_heterocycles);
        w.put(k.aliphatic_carbocycles);
        w.put(k.heterocycles);
        w.put(d.valence_electrons);
        w.put(d.radical_electrons);
        w.put(d.heavy_atom_mol_weight);
        w.put(try topo.balabanJ(allocator, m));
        w.put(try topo.bertzCT(allocator, m));
        w.put(topo.chi0(m));
        w.put(topo.chi1(m));
        for (0..5) |order| w.put(try topo.chiV(allocator, m, order));
        for (0..5) |order| w.put(try topo.chiN_(allocator, m, order));
        w.put(try topo.kappa1(allocator, m));
        w.put(try topo.kappa2(allocator, m));
        w.put(try topo.kappa3(allocator, m));
        w.put(try topo.hallKierAlpha(allocator, m));
        w.put(try self.qed_model.?.calc(allocator, m, &self.crippen_model.?, qed.weights_mean));
        w.put(try surface.labuteAsa(allocator, m));
        const vsa = try surface.vsa(allocator, m, &self.crippen_model.?);
        for (vsa.peoe) |v| w.put(v);
        for (vsa.smr) |v| w.put(v);
        for (vsa.slogp) |v| w.put(v);
        std.debug.assert(w.at == out.len);
    }
};

const Writer = struct {
    out: []f64,
    at: usize = 0,

    fn put(self: *Writer, x: anytype) void {
        self.out[self.at] = num(x);
        self.at += 1;
    }
};

/// Bit `i` of `words` (bit `i % 64` of word `i / 64`) to `out[i]`.
fn expandBits(words: []const u64, out: []f64) void {
    for (out, 0..) |*o, i| o.* = @floatFromInt((words[i / 64] >> @intCast(i % 64)) & 1);
}

// ---------------------------------------------------------------------------
// Encodings of a row.

pub const DType = enum {
    f32,
    f64,
    /// One byte per column, 0 or 1 (bit blocks only).
    u8,
    /// Bits, 8 columns to a byte, column `i` in bit `i % 8` of byte `i / 8`
    /// (`numpy.unpackbits(..., bitorder="little")`); a row is padded to a
    /// whole number of bytes. Bit blocks only.
    packed_bits,

    /// numpy's type string.
    pub fn descr(self: DType) []const u8 {
        return switch (self) {
            .f32 => "<f4",
            .f64 => "<f8",
            .u8, .packed_bits => "|u1",
        };
    }

    /// Bytes of one row of `columns` columns.
    pub fn rowBytes(self: DType, columns: usize) usize {
        return switch (self) {
            .f32 => columns * 4,
            .f64 => columns * 8,
            .u8 => columns,
            .packed_bits => (columns + 7) / 8,
        };
    }

    /// The width of a stored row in array elements.
    pub fn rowElements(self: DType, columns: usize) usize {
        return switch (self) {
            .f32, .f64, .u8 => columns,
            .packed_bits => (columns + 7) / 8,
        };
    }

    pub fn needsBits(self: DType) bool {
        return self == .u8 or self == .packed_bits;
    }
};

/// Writes one row in `dtype`, little-endian. An invalid row (a molecule that
/// failed) is NaN for floats and zeros otherwise.
pub fn writeRow(out: *std.Io.Writer, dtype: DType, row: []const f64, valid: bool) std.Io.Writer.Error!void {
    switch (dtype) {
        .f32 => for (row) |x| {
            const v: f32 = if (valid) @floatCast(x) else std.math.nan(f32);
            try out.writeInt(u32, @bitCast(v), .little);
        },
        .f64 => for (row) |x| {
            const v: f64 = if (valid) x else std.math.nan(f64);
            try out.writeInt(u64, @bitCast(v), .little);
        },
        .u8 => for (row) |x| try out.writeByte(if (valid and x != 0) 1 else 0),
        .packed_bits => {
            var byte: u8 = 0;
            for (row, 0..) |x, i| {
                if (valid and x != 0) byte |= @as(u8, 1) << @intCast(i % 8);
                if (i % 8 == 7) {
                    try out.writeByte(byte);
                    byte = 0;
                }
            }
            if (row.len % 8 != 0) try out.writeByte(byte);
        },
    }
}

/// The header of a NumPy `.npy` file (format 1.0), C order, of a matrix of
/// `rows` by `columns`, padded to `total` bytes (a multiple of 64, large
/// enough). The row count can be rewritten later by calling it again with the
/// same `total`.
pub fn npyHeader(buffer: []u8, descr: []const u8, shape: []const usize, total: usize) []u8 {
    std.debug.assert(total % 64 == 0 and buffer.len >= total);
    @memcpy(buffer[0..6], "\x93NUMPY");
    buffer[6] = 1;
    buffer[7] = 0;
    var w: std.Io.Writer = .fixed(buffer[10..total]);
    w.print("{{'descr': '{s}', 'fortran_order': False, 'shape': (", .{descr}) catch unreachable;
    for (shape, 0..) |s, i| {
        if (i > 0) w.writeAll(", ") catch unreachable;
        w.print("{d}", .{s}) catch unreachable;
    }
    // A one-dimensional shape keeps its trailing comma.
    if (shape.len == 1) w.writeByte(',') catch unreachable;
    w.writeAll("), }") catch unreachable;
    const used = w.end;
    const header_len = total - 10;
    @memset(buffer[10 + used .. 10 + header_len - 1], ' ');
    buffer[10 + header_len - 1] = '\n';
    std.mem.writeInt(u16, buffer[8..10], @intCast(header_len), .little);
    return buffer[0..total];
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "spec parses blocks and parameters" {
    var diag: Diagnostic = .{};
    var spec = try Spec.parse(testing.allocator, " morgan:radius=3,size=1024,counts ; maccs;rdkit217;atompair:size=64 ", &diag);
    defer spec.deinit();
    try testing.expectEqual(@as(usize, 4), spec.blocks.len);
    try testing.expectEqual(@as(u8, 3), spec.blocks[0].radius);
    try testing.expectEqual(@as(usize, 1024), spec.blocks[0].size);
    try testing.expect(spec.blocks[0].counts);
    try testing.expectEqual(Kind.maccs, spec.blocks[1].kind);
    try testing.expectEqual(@as(usize, 1024 + 167 + 217 + 64), spec.columns());
    try testing.expect(!spec.allBits());
}

test "spec errors" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.UnknownBlock, Spec.parse(testing.allocator, "bogus", &diag));
    try testing.expectError(error.UnknownParameter, Spec.parse(testing.allocator, "maccs:size=3", &diag));
    try testing.expectError(error.InvalidValue, Spec.parse(testing.allocator, "morgan:radius=x", &diag));
    try testing.expectError(error.InvalidValue, Spec.parse(testing.allocator, "morgan:size=0", &diag));
    // Count simulation folds into more bits than its four count bounds.
    try testing.expectError(error.InvalidValue, Spec.parse(testing.allocator, "atompair:size=4", &diag));
    try testing.expectError(error.InvalidValue, Spec.parse(testing.allocator, "torsion:size=1", &diag));
    var ok = try Spec.parse(testing.allocator, "atompair:size=5;torsion:size=5", &diag);
    ok.deinit();
    try testing.expectError(error.EmptySpec, Spec.parse(testing.allocator, " ; ", &diag));
    try testing.expect(diag.message().len > 0);
}

test "column names" {
    var spec = try Spec.parse(testing.allocator, "morgan:radius=1,size=4,counts;mqn;rdkit217", null);
    defer spec.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const names = try spec.columnNames(arena.allocator());
    try testing.expectEqual(spec.columns(), names.len);
    try testing.expectEqualStrings("morgan1c_3", names[3]);
    try testing.expectEqualStrings("mqn_0", names[4]);
    try testing.expectEqualStrings("MaxAbsEStateIndex", names[4 + 42]);
}

test "featurizer rows: bits, counts and descriptors" {
    var spec = try Spec.parse(testing.allocator, "morgan:size=64;morgan:size=64,counts;maccs;mqn;desc;rdkit217", null);
    defer spec.deinit();
    const f = try Featurizer.create(testing.allocator, spec);
    defer f.destroy();
    var mol = try @import("root.zig").parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer mol.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const row = try testing.allocator.alloc(f64, f.n_columns);
    defer testing.allocator.free(row);
    try f.compute(arena.allocator(), &mol, row);
    var bits: f64 = 0;
    for (row[0..64]) |x| {
        try testing.expect(x == 0 or x == 1);
        bits += x;
    }
    try testing.expect(bits > 0);
    // Folded counts add up to the number of environments, at least the bits.
    var total: f64 = 0;
    for (row[64..128]) |x| total += x;
    try testing.expect(total >= bits);
    // Aspirin: 13 heavy atoms, molecular weight 180.159.
    const desc_at = 128 + 167 + 42;
    try testing.expectApproxEqAbs(@as(f64, 180.159), row[desc_at], 1e-3);
    try testing.expectEqual(@as(f64, 13), row[desc_at + 3]);
    try testing.expectEqual(@as(f64, 13), row[128 + 167 + 11]);
}

test "row encodings" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writeRow(&w, .f32, &.{ 1, 2.5 }, true);
    try writeRow(&w, .u8, &.{ 1, 0, 1 }, true);
    try writeRow(&w, .packed_bits, &.{ 1, 0, 1, 0, 0, 0, 0, 0, 1 }, true);
    try writeRow(&w, .u8, &.{ 1, 1 }, false);
    const written = w.buffered();
    try testing.expectEqual(@as(usize, 8 + 3 + 2 + 2), written.len);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 2.5))), std.mem.readInt(u32, written[4..8], .little));
    try testing.expectEqualSlices(u8, &.{ 1, 0, 1 }, written[8..11]);
    try testing.expectEqualSlices(u8, &.{ 0b101, 1 }, written[11..13]);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, written[13..15]);
}

test "npy header" {
    var buf: [128]u8 = undefined;
    const h = npyHeader(&buf, "<f4", &.{ 3, 5 }, 128);
    try testing.expectEqual(@as(usize, 128), h.len);
    try testing.expectEqualStrings("\x93NUMPY\x01\x00", h[0..8]);
    try testing.expectEqual(@as(u16, 118), std.mem.readInt(u16, h[8..10], .little));
    try testing.expect(std.mem.startsWith(u8, h[10..], "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 5), }"));
    try testing.expectEqual(@as(u8, '\n'), h[127]);
    const one = npyHeader(&buf, "|b1", &.{7}, 128);
    try testing.expect(std.mem.startsWith(u8, one[10..], "{'descr': '|b1', 'fortran_order': False, 'shape': (7,), }"));
}
