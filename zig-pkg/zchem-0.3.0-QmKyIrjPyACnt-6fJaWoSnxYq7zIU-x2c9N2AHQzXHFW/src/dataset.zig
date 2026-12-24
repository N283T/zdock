//! Dataset hygiene: the keys by which molecules are called duplicates, the
//! aggregation of the values of duplicates, range and element filters, and
//! the numbers of a summary.
//!
//! The functions work on one molecule or one list of numbers; reading files
//! and running on many threads is up to the caller (`zchem dataset`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smiles_writer = @import("smiles_writer.zig");
const standardize = @import("standardize.zig");
const molhash = @import("molhash.zig");
const inchi = @import("inchi.zig");
const element = @import("element.zig");

const Mol = mol_mod.Mol;

/// What makes two molecules duplicates.
pub const KeyKind = enum {
    /// Canonical isomeric SMILES.
    smiles,
    /// Canonical SMILES without stereo and isotopes.
    nostereo,
    /// The InChIKey (needs a build with `-Dinchi`).
    inchikey,
    /// RDKit's `HetAtomTautomerv2` hash: tautomers share it.
    tautomer,
    /// Canonical SMILES of the charge parent: the largest fragment,
    /// neutralized where possible (RDKit's `Uncharger` on the
    /// `LargestFragmentChooser` result).
    parent,
    /// Canonical SMILES of the largest fragment.
    fragment,

    pub fn fromName(text: []const u8) ?KeyKind {
        if (std.mem.eql(u8, text, "no-stereo")) return .nostereo;
        if (std.mem.eql(u8, text, "charge-parent")) return .parent;
        return std.meta.stringToEnum(KeyKind, text);
    }
};

pub const KeyError = error{ InchiNotAvailable, KeyFailed } || Allocator.Error;

/// The compiled models a key kind needs; immutable, so shared by threads.
pub const KeyModels = struct {
    uncharger: ?standardize.Uncharger = null,
    hasher: ?molhash.Model = null,

    pub fn init(allocator: Allocator, kind: KeyKind) KeyError!KeyModels {
        var self: KeyModels = .{};
        switch (kind) {
            .parent => self.uncharger = try standardize.Uncharger.init(allocator),
            .tautomer => self.hasher = try molhash.Model.init(allocator),
            .inchikey => if (!inchi.available) return error.InchiNotAvailable,
            else => {},
        }
        return self;
    }

    pub fn deinit(self: *KeyModels) void {
        if (self.uncharger) |*u| u.deinit();
        if (self.hasher) |*h| h.deinit();
    }
};

/// The key of a sanitized molecule, owned by `allocator`.
pub fn molKey(allocator: Allocator, models: *const KeyModels, kind: KeyKind, mol: *Mol) KeyError![]u8 {
    switch (kind) {
        .smiles => return smiles_writer.write(allocator, mol, .{}),
        .nostereo => return smiles_writer.write(allocator, mol, .{ .isomeric = false }),
        .inchikey => {
            const key = inchi.keyFromMol(allocator, mol, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InchiNotAvailable => return error.InchiNotAvailable,
                else => return error.KeyFailed,
            };
            return allocator.dupe(u8, &key);
        },
        .tautomer => return models.hasher.?.hash(allocator, mol, .het_atom_tautomer_v2, .{}),
        .fragment => {
            var parent = try standardize.fragmentParent(allocator, mol, .{});
            defer parent.deinit();
            return smiles_writer.write(allocator, &parent, .{});
        },
        .parent => {
            var parent = standardize.chargeParent(&models.uncharger.?, allocator, mol, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.KeyFailed,
            };
            defer parent.deinit();
            return smiles_writer.write(allocator, &parent, .{});
        },
    }
}

/// How the values of duplicates are combined.
pub const Aggregate = enum {
    mean,
    median,
    min,
    max,

    /// The combined value; `values` is reordered.
    pub fn of(self: Aggregate, values: []f64) f64 {
        std.debug.assert(values.len > 0);
        switch (self) {
            .mean => {
                var sum: f64 = 0;
                for (values) |v| sum += v;
                return sum / @as(f64, @floatFromInt(values.len));
            },
            .median => {
                std.mem.sort(f64, values, {}, std.sort.asc(f64));
                const n = values.len;
                return if (n % 2 == 1) values[n / 2] else (values[n / 2 - 1] + values[n / 2]) / 2;
            },
            .min => return std.mem.min(f64, values),
            .max => return std.mem.max(f64, values),
        }
    }
};

/// Largest minus smallest value.
pub fn spread(values: []const f64) f64 {
    return std.mem.max(f64, values) - std.mem.min(f64, values);
}

/// Whether the values of a group of duplicates agree: they differ by at most
/// `tolerance` (absolute), or by at most `tolerance` times the mean of their
/// absolute values when `relative`.
pub fn agree(values: []const f64, tolerance: f64, relative: bool) bool {
    const s = spread(values);
    if (!relative) return s <= tolerance;
    var sum: f64 = 0;
    for (values) |v| sum += @abs(v);
    return s <= tolerance * sum / @as(f64, @floatFromInt(values.len));
}

/// A closed interval, open at an end that is not given.
pub const Range = struct {
    min: f64 = -std.math.inf(f64),
    max: f64 = std.math.inf(f64),

    pub const ParseError = error{InvalidRange};

    /// `A:B`, `A:` (at least A), `:B` (at most B) or `A` (exactly A). NaN
    /// is no bound in any of them: nothing compares equal to it, so a range
    /// with one would silently hold nothing.
    pub fn parse(text: []const u8) ParseError!Range {
        const colon = std.mem.indexOfScalar(u8, text, ':') orelse {
            const x = std.fmt.parseFloat(f64, text) catch return error.InvalidRange;
            if (std.math.isNan(x)) return error.InvalidRange;
            return .{ .min = x, .max = x };
        };
        var r: Range = .{};
        const lo = std.mem.trim(u8, text[0..colon], " ");
        const hi = std.mem.trim(u8, text[colon + 1 ..], " ");
        if (lo.len > 0) r.min = std.fmt.parseFloat(f64, lo) catch return error.InvalidRange;
        if (hi.len > 0) r.max = std.fmt.parseFloat(f64, hi) catch return error.InvalidRange;
        if (std.math.isNan(r.min) or std.math.isNan(r.max) or r.min > r.max) return error.InvalidRange;
        return r;
    }

    /// False for NaN.
    pub fn contains(self: Range, x: f64) bool {
        return x >= self.min and x <= self.max;
    }
};

/// A set of elements by atomic number.
pub const ElementSet = struct {
    member: [120]bool = @splat(false),

    pub const ParseError = error{UnknownElement};

    /// Comma-separated symbols, e.g. `C,N,O,S,Cl`. Hydrogen counts too (a
    /// molecule with explicit hydrogen atoms).
    pub fn parse(text: []const u8) ParseError!ElementSet {
        var set: ElementSet = .{};
        var it = std.mem.tokenizeAny(u8, text, ", ");
        while (it.next()) |sym| {
            const z = element.fromSymbol(sym) orelse return error.UnknownElement;
            set.member[z] = true;
        }
        return set;
    }

    /// Whether every atom of the molecule is in the set.
    pub fn containsAll(self: *const ElementSet, mol: *const Mol) bool {
        for (mol.atoms.items) |a| if (!self.member[a.atomic_num]) return false;
        return true;
    }

    /// Whether some atom of the molecule is in the set.
    pub fn containsAny(self: *const ElementSet, mol: *const Mol) bool {
        for (mol.atoms.items) |a| if (self.member[a.atomic_num]) return true;
        return false;
    }
};

/// The `q`-quantile (0 to 1) of sorted values, by linear interpolation
/// between the closest ranks (NumPy's default).
pub fn quantile(sorted: []const f64, q: f64) f64 {
    std.debug.assert(sorted.len > 0);
    const pos = q * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

/// Minimum, quantiles, maximum and mean of a list of numbers.
pub const Summary = struct {
    count: usize,
    mean: f64,
    min: f64,
    p05: f64,
    p25: f64,
    median: f64,
    p75: f64,
    p95: f64,
    max: f64,

    /// NaN values are left out; `values` is sorted. Null if none is left.
    pub fn of(values: []f64) ?Summary {
        var n: usize = 0;
        for (values) |v| {
            if (!std.math.isNan(v)) {
                values[n] = v;
                n += 1;
            }
        }
        if (n == 0) return null;
        const v = values[0..n];
        std.mem.sort(f64, v, {}, std.sort.asc(f64));
        var sum: f64 = 0;
        for (v) |x| sum += x;
        return .{
            .count = n,
            .mean = sum / @as(f64, @floatFromInt(n)),
            .min = v[0],
            .p05 = quantile(v, 0.05),
            .p25 = quantile(v, 0.25),
            .median = quantile(v, 0.5),
            .p75 = quantile(v, 0.75),
            .p95 = quantile(v, 0.95),
            .max = v[n - 1],
        };
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;

fn parse(smiles: []const u8) !Mol {
    return @import("root.zig").parseSmiles(testing.allocator, smiles, .{});
}

test "keys of duplicates" {
    var models = try KeyModels.init(testing.allocator, .parent);
    defer models.deinit();
    var tautomers = try KeyModels.init(testing.allocator, .tautomer);
    defer tautomers.deinit();
    const none: KeyModels = .{};
    const Case = struct { a: []const u8, b: []const u8, kind: KeyKind, same: bool };
    const cases = [_]Case{
        .{ .a = "C[C@H](N)C(=O)O", .b = "OC(=O)[C@@H](N)C", .kind = .smiles, .same = true },
        .{ .a = "C[C@H](N)C(=O)O", .b = "C[C@@H](N)C(=O)O", .kind = .smiles, .same = false },
        .{ .a = "C[C@H](N)C(=O)O", .b = "C[C@@H](N)C(=O)O", .kind = .nostereo, .same = true },
        // Non-isomeric SMILES (RDKit's isomericSmiles=False): isotopes go too.
        .{ .a = "[13CH3]O", .b = "CO", .kind = .nostereo, .same = true },
        .{ .a = "[13CH3]O", .b = "CO", .kind = .smiles, .same = false },
        .{ .a = "CC(=O)[O-].[Na+]", .b = "CC(=O)O", .kind = .parent, .same = true },
        .{ .a = "CC(=O)[O-].[Na+]", .b = "CC(=O)O", .kind = .smiles, .same = false },
        .{ .a = "CC(=O)[O-].[Na+]", .b = "CC(=O)[O-]", .kind = .fragment, .same = true },
        .{ .a = "O=C1NC=CC=C1", .b = "Oc1ncccc1", .kind = .tautomer, .same = true },
        .{ .a = "CCO", .b = "CCN", .kind = .tautomer, .same = false },
    };
    for (cases) |c| {
        var a = try parse(c.a);
        defer a.deinit();
        var b = try parse(c.b);
        defer b.deinit();
        const m: *const KeyModels = switch (c.kind) {
            .parent => &models,
            .tautomer => &tautomers,
            else => &none,
        };
        const ka = try molKey(testing.allocator, m, c.kind, &a);
        defer testing.allocator.free(ka);
        const kb = try molKey(testing.allocator, m, c.kind, &b);
        defer testing.allocator.free(kb);
        try testing.expectEqual(c.same, std.mem.eql(u8, ka, kb));
    }
}

test "aggregation and agreement" {
    var v = [_]f64{ 3, 1, 2, 10 };
    try testing.expectEqual(@as(f64, 4), Aggregate.mean.of(&v));
    try testing.expectEqual(@as(f64, 2.5), Aggregate.median.of(&v));
    try testing.expectEqual(@as(f64, 1), Aggregate.min.of(&v));
    try testing.expectEqual(@as(f64, 10), Aggregate.max.of(&v));
    try testing.expect(agree(&.{ 1.0, 1.4 }, 0.5, false));
    try testing.expect(!agree(&.{ 1.0, 1.6 }, 0.5, false));
    try testing.expect(agree(&.{ 100.0, 109.0 }, 0.1, true));
    try testing.expect(!agree(&.{ 100.0, 112.0 }, 0.1, true));
}

test "ranges and element sets" {
    const r = try Range.parse("1.5:3");
    try testing.expect(r.contains(1.5) and r.contains(3) and !r.contains(3.1) and !r.contains(std.math.nan(f64)));
    try testing.expect((try Range.parse(":2")).contains(-1e9));
    try testing.expect((try Range.parse("5:")).contains(1e9));
    try testing.expect((try Range.parse("4")).contains(4));
    try testing.expectError(error.InvalidRange, Range.parse("3:1"));
    try testing.expectError(error.InvalidRange, Range.parse("a:b"));
    // NaN is refused in every form, an exact value included.
    for ([_][]const u8{ "nan", "NaN", "-nan", "nan:10", "1:nan", "nan:", ":nan", "nan:nan", "", "x", "1:2:3" }) |text| {
        try testing.expectError(error.InvalidRange, Range.parse(text));
    }
    const set = try ElementSet.parse("C, N,O,Cl");
    var m = try parse("CC(=O)Nc1ccc(Cl)cc1");
    defer m.deinit();
    try testing.expect(set.containsAll(&m));
    var s = try parse("CS");
    defer s.deinit();
    try testing.expect(!set.containsAll(&s));
    try testing.expectError(error.UnknownElement, ElementSet.parse("C,Xx"));
}

test "summary quantiles" {
    var v = [_]f64{ 4, 1, std.math.nan(f64), 2, 3, 5 };
    const s = Summary.of(&v).?;
    try testing.expectEqual(@as(usize, 5), s.count);
    try testing.expectEqual(@as(f64, 3), s.median);
    try testing.expectApproxEqAbs(@as(f64, 1.2), s.p05, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 4.8), s.p95, 1e-12);
    try testing.expectEqual(@as(f64, 3), s.mean);
}
