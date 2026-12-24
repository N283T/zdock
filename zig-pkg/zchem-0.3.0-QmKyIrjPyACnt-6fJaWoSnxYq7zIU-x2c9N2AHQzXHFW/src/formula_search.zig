//! Molecular formulas for a measured mass.
//!
//! `search` lists every formula over given element ranges whose monoisotopic
//! mass lies within a ppm tolerance of a target, by a depth-first search over
//! the element counts that prunes with the smallest and largest mass the
//! remaining elements can add. Optional filters follow Kind and Fiehn, "Seven
//! Golden Rules for heuristic filtering of molecular formulas obtained by
//! accurate mass spectrometry", BMC Bioinformatics 8, 105 (2007): ranges of
//! the ring and double bond equivalents (RDBE), the Lewis and Senior rules,
//! element ratios (rule 4, common or extended range) and the multiple
//! element count restriction of rule 5. A measured isotope pattern can
//! score the candidates by cosine similarity (rule 3, simplified). The
//! heuristic HNOPS probability check (rule 6) and the TMS check are not
//! implemented.

const std = @import("std");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const formula_mod = @import("formula.zig");
const isotope_pattern = @import("isotope_pattern.zig");
const adduct_mod = @import("adduct.zig");

const Formula = formula_mod.Formula;

pub const Error = error{
    /// An element range text that does not parse (`C0-50H0-100`).
    InvalidRanges,
    /// More than 32 elements.
    TooManyElements,
    /// The mass is not positive and finite, or the tolerance not finite
    /// and at least 0.
    InvalidMass,
} || formula_mod.Error || isotope_pattern.Error || adduct_mod.Error;

pub const ElementRange = struct {
    atomic_num: u8,
    min: u32,
    max: u32,
};

/// Carbon, hydrogen, nitrogen, oxygen, phosphorus and sulfur.
pub const chnops = [_]ElementRange{
    .{ .atomic_num = 6, .min = 0, .max = 50 },
    .{ .atomic_num = 1, .min = 0, .max = 100 },
    .{ .atomic_num = 7, .min = 0, .max = 10 },
    .{ .atomic_num = 8, .min = 0, .max = 20 },
    .{ .atomic_num = 15, .min = 0, .max = 5 },
    .{ .atomic_num = 16, .min = 0, .max = 5 },
};

/// CHNOPS and the halogens F, Cl, Br, I (up to 6, 6, 3 and 3 atoms).
pub const chnops_halogens = chnops ++ [_]ElementRange{
    .{ .atomic_num = 9, .min = 0, .max = 6 },
    .{ .atomic_num = 17, .min = 0, .max = 6 },
    .{ .atomic_num = 35, .min = 0, .max = 3 },
    .{ .atomic_num = 53, .min = 0, .max = 3 },
};

/// Reads `C0-50H0-100N0-10O0-20`: a symbol, a minimum, a hyphen and a
/// maximum; `C50` alone is exactly 50 and `C` is 0 to 100. The caller owns
/// the slice.
pub fn parseRanges(allocator: Allocator, text: []const u8) Error![]ElementRange {
    var out: std.ArrayList(ElementRange) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < text.len) {
        if (std.ascii.isWhitespace(text[i]) or text[i] == ',') {
            i += 1;
            continue;
        }
        if (!std.ascii.isUpper(text[i])) return error.InvalidRanges;
        var len: usize = 1;
        if (i + 1 < text.len and std.ascii.isLower(text[i + 1])) len = 2;
        const z = element.fromSymbol(text[i .. i + len]) orelse return error.InvalidRanges;
        if (z == 0) return error.InvalidRanges;
        i += len;
        var j = i;
        while (j < text.len and std.ascii.isDigit(text[j])) j += 1;
        var lo: u32 = 0;
        var hi: u32 = 100;
        if (j > i) {
            lo = std.fmt.parseInt(u32, text[i..j], 10) catch return error.InvalidRanges;
            hi = lo;
            i = j;
            if (i < text.len and text[i] == '-') {
                i += 1;
                j = i;
                while (j < text.len and std.ascii.isDigit(text[j])) j += 1;
                if (j == i) return error.InvalidRanges;
                hi = std.fmt.parseInt(u32, text[i..j], 10) catch return error.InvalidRanges;
                i = j;
            }
        }
        if (hi < lo) return error.InvalidRanges;
        for (out.items) |r| if (r.atomic_num == z) return error.InvalidRanges;
        try out.append(allocator, .{ .atomic_num = z, .min = lo, .max = hi });
    }
    if (out.items.len == 0) return error.InvalidRanges;
    return out.toOwnedSlice(allocator);
}

pub const RatioRange = enum { common, extended };

pub const Rules = struct {
    /// Keep formulas with RDBE in this range (null: no limit). Formulas
    /// with elements the RDBE does not know are dropped when a limit is set.
    rdbe_min: ?f64 = null,
    rdbe_max: ?f64 = null,
    /// RDBE must be an integer (for a neutral even-electron molecule);
    /// the Lewis rule: the sum of the valences is even.
    lewis: bool = false,
    /// Senior's theorem: the sum of valences is at least twice the largest
    /// valence and at least twice the number of atoms minus one.
    senior: bool = false,
    /// Element ratios to carbon (rule 4 and the ratios of rule 5), and the
    /// multiple element count restriction (rule 5).
    ratios: ?RatioRange = null,
    multiple_counts: bool = false,

    /// Every rule at its published setting, RDBE from 0 to 50.
    pub const all: Rules = .{
        .rdbe_min = 0,
        .rdbe_max = 50,
        .lewis = true,
        .senior = true,
        .ratios = .common,
        .multiple_counts = true,
    };
};

pub const Sort = enum { ppm, score };

pub const Options = struct {
    elements: []const ElementRange = &chnops,
    rules: Rules = .{},
    /// At most this many results, best first.
    max_results: usize = 1000,
    /// Stop collecting after this many formulas pass the filters
    /// (`Result.truncated` says so).
    max_candidates: usize = 1_000_000,
    /// Stop after this many search steps.
    max_nodes: u64 = 4_000_000_000,
    /// Measured isotope pattern (m/z and intensity, any scale) to score the
    /// candidates against: the cosine similarity with the calculated one.
    observed: ?[]const isotope_pattern.Peak = null,
    /// The adduct the observed pattern's ion was made with (null: the
    /// pattern is of the neutral molecule's masses).
    adduct: ?*const adduct_mod.Adduct = null,
    /// m/z tolerance when matching pattern peaks.
    pattern_tolerance: f64 = 0.01,
    sort: Sort = .ppm,
};

pub const Candidate = struct {
    formula: Formula,
    mass: f64,
    /// (mass - target) / target in parts per million.
    ppm: f64,
    rdbe: ?f64,
    /// Cosine similarity with the observed pattern, if one was given.
    score: ?f64,
};

pub const Result = struct {
    allocator: Allocator,
    candidates: []Candidate,
    /// The search stopped at `max_candidates` or `max_nodes`: the list is
    /// not complete.
    truncated: bool,
    /// Number of formulas that matched the mass and passed the filters
    /// (before `max_results`).
    total: usize,

    pub fn deinit(self: *Result) void {
        for (self.candidates) |*c| c.formula.deinit();
        self.allocator.free(self.candidates);
        self.* = undefined;
    }
};

const max_elements = 32;

const Hit = struct {
    mass: f64,
    counts: [max_elements]u32,
};

const Search = struct {
    ranges: []const ElementRange,
    masses: [max_elements]f64,
    /// Smallest and largest mass the elements from level i on can add.
    suffix_min: [max_elements + 1]f64,
    suffix_max: [max_elements + 1]f64,
    lo: f64,
    hi: f64,
    rules: Rules,
    counts: [max_elements]u32 = @splat(0),
    hits: std.ArrayList(Hit) = .empty,
    allocator: Allocator,
    max_candidates: usize,
    max_nodes: u64,
    nodes: u64 = 0,
    truncated: bool = false,

    fn rec(self: *Search, level: usize, mass: f64) Allocator.Error!void {
        if (self.truncated) return;
        self.nodes += 1;
        if (self.nodes > self.max_nodes) {
            self.truncated = true;
            return;
        }
        const r = self.ranges[level];
        const m = self.masses[level];
        const rest_min = self.suffix_min[level + 1];
        const rest_max = self.suffix_max[level + 1];
        // Counts c with mass + c m + rest in [lo, hi] for some rest.
        const upper = (self.hi - mass - rest_min) / m;
        const lower = (self.lo - mass - rest_max) / m;
        if (upper < 0) return;
        var c_min: u32 = r.min;
        const max_f: f64 = @floatFromInt(r.max);
        if (lower > @as(f64, @floatFromInt(c_min))) {
            if (lower > max_f + 1) return;
            // Clamped: `lower` up to `r.max + 1` would not fit a u32 for
            // the largest maximum.
            c_min = @max(c_min, @as(u32, @intFromFloat(@min(@floor(@max(lower, 0)), max_f))));
        }
        const c_max: u32 = @intFromFloat(@min(@floor(upper), max_f));
        if (c_min > c_max) return;
        // In u64: `c_max` can be the largest u32.
        var c64: u64 = c_min;
        while (c64 <= c_max) : (c64 += 1) {
            const c: u32 = @intCast(c64);
            const mass2 = mass + @as(f64, @floatFromInt(c)) * m;
            self.counts[level] = c;
            if (level + 1 == self.ranges.len) {
                if (mass2 < self.lo or mass2 > self.hi) continue;
                if (!self.passes()) continue;
                if (self.hits.items.len >= self.max_candidates) {
                    self.truncated = true;
                    return;
                }
                var hit: Hit = .{ .mass = mass2, .counts = @splat(0) };
                @memcpy(hit.counts[0..self.ranges.len], self.counts[0..self.ranges.len]);
                try self.hits.append(self.allocator, hit);
            } else {
                try self.rec(level + 1, mass2);
                if (self.truncated) return;
            }
        }
        self.counts[level] = 0;
    }

    fn count(self: *const Search, z: u8) u32 {
        for (self.ranges, 0..) |r, i| if (r.atomic_num == z) return self.counts[i];
        return 0;
    }

    fn passes(self: *const Search) bool {
        const rules = self.rules;
        const needs_valence = rules.lewis or rules.senior;
        // An element without a plain valence passes the Lewis and Senior
        // rules, not the other filters.
        if (needs_valence) valence: {
            var sum: u64 = 0;
            var atoms: u64 = 0;
            var max_v: u64 = 0;
            for (self.ranges, 0..) |r, i| {
                const n = self.counts[i];
                if (n == 0) continue;
                const v: u64 = valence(r.atomic_num) orelse break :valence;
                sum += v * n;
                atoms += n;
                max_v = @max(max_v, v);
            }
            if (rules.lewis and sum % 2 != 0) return false;
            if (rules.senior) {
                if (sum % 2 != 0) return false;
                if (sum < 2 * max_v) return false;
                if (atoms > 0 and sum < 2 * (atoms - 1)) return false;
            }
        }
        if (rules.rdbe_min != null or rules.rdbe_max != null) {
            var sum: f64 = 0;
            for (self.ranges, 0..) |r, i| {
                const n = self.counts[i];
                if (n == 0) continue;
                const v = rdbeValence(r.atomic_num) orelse return false;
                sum += @as(f64, @floatFromInt(n)) * (@as(f64, @floatFromInt(v)) - 2.0) / 2.0;
            }
            const rdbe = 1.0 + sum;
            if (rules.rdbe_min) |lo| if (rdbe < lo) return false;
            if (rules.rdbe_max) |hi| if (rdbe > hi) return false;
        }
        if (rules.ratios) |range| {
            const c: f64 = @floatFromInt(self.count(6));
            if (c > 0) {
                const e = range == .extended;
                const h: f64 = @floatFromInt(self.count(1));
                if (h / c < (if (e) @as(f64, 0.1) else 0.2) or h / c > (if (e) @as(f64, 6) else 3.1)) return false;
                const limits = [_]struct { z: u8, common: f64, extended: f64 }{
                    .{ .z = 9, .common = 1.5, .extended = 6 },
                    .{ .z = 17, .common = 0.8, .extended = 2 },
                    .{ .z = 35, .common = 0.8, .extended = 2 },
                    .{ .z = 7, .common = 1.3, .extended = 4 },
                    .{ .z = 8, .common = 1.2, .extended = 3 },
                    .{ .z = 15, .common = 0.3, .extended = 2 },
                    .{ .z = 16, .common = 0.8, .extended = 3 },
                    .{ .z = 14, .common = 0.5, .extended = 1 },
                };
                for (limits) |l| {
                    const x: f64 = @floatFromInt(self.count(l.z));
                    if (x / c > (if (e) l.extended else l.common)) return false;
                }
            }
        }
        if (rules.multiple_counts) {
            const n = self.count(7);
            const o = self.count(8);
            const p = self.count(15);
            const s = self.count(16);
            if (n > 1 and o > 1 and p > 1 and s > 1 and !(n < 10 and o < 20 and p < 4 and s < 3)) return false;
            if (n > 3 and o > 3 and p > 3 and !(n < 11 and o < 22 and p < 6)) return false;
            if (o > 1 and p > 1 and s > 1 and !(o < 14 and p < 3 and s < 3)) return false;
            if (p > 1 and s > 1 and n > 1 and !(p < 3 and s < 3 and n < 4)) return false;
            if (n > 6 and o > 6 and s > 6 and !(n < 19 and o < 14 and s < 8)) return false;
        }
        return true;
    }
};

/// Valence for the Lewis and Senior rules (Kind and Fiehn: the lowest
/// common valence); null for elements without a plain one.
fn valence(z: u8) ?u8 {
    return switch (z) {
        1, 3, 9, 11, 17, 19, 35, 53 => 1,
        8, 16, 34 => 2,
        5, 7, 15, 33 => 3,
        6, 14, 32 => 4,
        else => null,
    };
}

fn rdbeValence(z: u8) ?u8 {
    return switch (z) {
        1, 3, 9, 11, 17, 19, 35, 37, 53, 55, 85 => 1,
        4, 8, 12, 16, 20, 30, 34, 38, 48, 52, 56, 80 => 2,
        5, 7, 13, 15, 31, 33, 49, 51, 83 => 3,
        6, 14, 32, 50, 82 => 4,
        else => null,
    };
}

fn massDescending(_: void, a: ElementRange, b: ElementRange) bool {
    const ma = element.commonIsotopeMass(a.atomic_num);
    const mb = element.commonIsotopeMass(b.atomic_num);
    if (ma != mb) return ma > mb;
    return a.atomic_num < b.atomic_num;
}

fn ppmOf(mass: f64, target: f64) f64 {
    return (mass - target) / target * 1e6;
}

/// Formulas within `ppm` parts per million of the monoisotopic (neutral)
/// mass `target`, best first.
pub fn search(allocator: Allocator, target: f64, ppm: f64, options: Options) Error!Result {
    if (!std.math.isFinite(target) or target <= 0 or !std.math.isFinite(ppm) or ppm < 0) return error.InvalidMass;
    if (options.elements.len == 0 or options.elements.len > max_elements) return error.TooManyElements;
    const ranges = try allocator.dupe(ElementRange, options.elements);
    defer allocator.free(ranges);
    std.mem.sort(ElementRange, ranges, {}, massDescending);

    const tol = target * ppm * 1e-6;
    var s: Search = .{
        .ranges = ranges,
        .masses = undefined,
        .suffix_min = undefined,
        .suffix_max = undefined,
        .lo = target - tol,
        .hi = target + tol,
        .rules = options.rules,
        .allocator = allocator,
        .max_candidates = options.max_candidates,
        .max_nodes = options.max_nodes,
    };
    defer s.hits.deinit(allocator);
    s.suffix_min[ranges.len] = 0;
    s.suffix_max[ranges.len] = 0;
    var i = ranges.len;
    while (i > 0) {
        i -= 1;
        s.masses[i] = element.commonIsotopeMass(ranges[i].atomic_num);
        s.suffix_min[i] = s.suffix_min[i + 1] + s.masses[i] * @as(f64, @floatFromInt(ranges[i].min));
        s.suffix_max[i] = s.suffix_max[i + 1] + s.masses[i] * @as(f64, @floatFromInt(ranges[i].max));
    }
    try s.rec(0, 0);

    const total = s.hits.items.len;
    const n_out = @min(total, options.max_results);
    // Order by error before building formulas; ties keep search order.
    const order = try allocator.alloc(usize, total);
    defer allocator.free(order);
    for (order, 0..) |*o, k| o.* = k;
    const Ctx = struct {
        hits: []const Hit,
        target: f64,
        fn less(c: @This(), a: usize, b: usize) bool {
            const ea = @abs(c.hits[a].mass - c.target);
            const eb = @abs(c.hits[b].mass - c.target);
            if (ea != eb) return ea < eb;
            return a < b;
        }
    };
    std.mem.sort(usize, order, Ctx{ .hits = s.hits.items, .target = target }, Ctx.less);

    // With a pattern to score against, every hit is scored first.
    const score_all = options.observed != null and options.sort == .score;
    const keep = if (score_all) total else n_out;
    var out: std.ArrayList(Candidate) = .empty;
    errdefer {
        for (out.items) |*c| c.formula.deinit();
        out.deinit(allocator);
    }
    for (order[0..keep]) |k| {
        const hit = s.hits.items[k];
        var f = Formula.init(allocator);
        errdefer f.deinit();
        for (ranges, 0..) |r, e| try f.addAtoms(r.atomic_num, 0, hit.counts[e]);
        var cand: Candidate = .{
            .formula = f,
            .mass = hit.mass,
            .ppm = ppmOf(hit.mass, target),
            .rdbe = f.rdbe(),
            .score = null,
        };
        if (options.observed) |obs| {
            cand.score = try score(allocator, &f, obs, options.adduct, options.pattern_tolerance);
        }
        try out.append(allocator, cand);
    }
    if (options.sort == .score and options.observed != null) {
        std.mem.sort(Candidate, out.items, {}, scoreGreater);
        while (out.items.len > n_out) {
            var last = out.pop().?;
            last.formula.deinit();
        }
    }
    return .{
        .allocator = allocator,
        .candidates = try out.toOwnedSlice(allocator),
        .truncated = s.truncated,
        .total = total,
    };
}

fn scoreGreater(_: void, a: Candidate, b: Candidate) bool {
    return (a.score orelse 0) > (b.score orelse 0);
}

/// Cosine similarity between the calculated isotope pattern of `f` (as the
/// ion of `adduct`, or the neutral molecule) and `observed`. Calculated
/// peaks are matched to the nearest unused observed peak within
/// `tolerance`; observed peaks without a partner still count in the norm.
/// 1 is a perfect match, 0 no overlap.
pub fn score(
    allocator: Allocator,
    f: *const Formula,
    observed: []const isotope_pattern.Peak,
    adduct: ?*const adduct_mod.Adduct,
    tolerance: f64,
) Error!f64 {
    var ion = if (adduct) |a| try a.ionFormula(f) else try f.clone();
    defer ion.deinit();
    var theory = try isotope_pattern.calculate(allocator, &ion, .{
        .bin_width = tolerance,
        .min_abundance = 1e-4,
    });
    defer theory.deinit();
    const used = try allocator.alloc(bool, observed.len);
    defer allocator.free(used);
    @memset(used, false);
    var dot: f64 = 0;
    var t_norm: f64 = 0;
    var o_norm: f64 = 0;
    for (observed) |o| o_norm += o.intensity * o.intensity;
    for (theory.peaks) |t| {
        t_norm += t.intensity * t.intensity;
        var best: ?usize = null;
        var best_d = tolerance;
        for (observed, 0..) |o, k| {
            if (used[k]) continue;
            const d = @abs(o.mz - t.mz);
            if (d <= best_d) {
                best_d = d;
                best = k;
            }
        }
        if (best) |k| {
            used[k] = true;
            dot += t.intensity * observed[k].intensity;
        }
    }
    if (t_norm == 0 or o_norm == 0) return 0;
    return dot / (@sqrt(t_norm) * @sqrt(o_norm));
}

const testing = std.testing;

fn hasFormula(r: Result, text: []const u8) !bool {
    for (r.candidates) |c| {
        const s = try c.formula.toString(testing.allocator);
        defer testing.allocator.free(s);
        if (std.mem.eql(u8, s, text)) return true;
    }
    return false;
}

test "glucose among the formulas of its mass" {
    var r = try search(testing.allocator, 180.063388, 5, .{});
    defer r.deinit();
    try testing.expect(try hasFormula(r, "C6H12O6"));
    try testing.expect(!r.truncated);
    for (r.candidates, 0..) |c, i| {
        try testing.expect(@abs(c.ppm) <= 5.0 + 1e-9);
        if (i > 0) try testing.expect(@abs(c.ppm) >= @abs(r.candidates[i - 1].ppm));
    }
}

test "rules shrink the list" {
    var all = try search(testing.allocator, 180.063388, 5, .{});
    defer all.deinit();
    var some = try search(testing.allocator, 180.063388, 5, .{ .rules = Rules.all });
    defer some.deinit();
    try testing.expect(some.total < all.total);
    try testing.expect(try hasFormula(some, "C6H12O6"));
}

test "ranges" {
    const r = try parseRanges(testing.allocator, "C0-50H0-100N0-10O0-20Cl2Br");
    defer testing.allocator.free(r);
    try testing.expectEqual(@as(usize, 6), r.len);
    try testing.expectEqual(@as(u32, 100), r[5].max);
    try testing.expectEqual(@as(u32, 2), r[4].min);
    try testing.expectEqual(@as(u32, 2), r[4].max);
    try testing.expectError(error.InvalidRanges, parseRanges(testing.allocator, "C5-2"));
    try testing.expectError(error.InvalidRanges, parseRanges(testing.allocator, "Zz1"));
    try testing.expectError(error.InvalidRanges, parseRanges(testing.allocator, "C1C2"));
}

test "counts up to the largest u32" {
    // The loop counter and the lower count used to overflow here.
    const max = std.math.maxInt(u32);
    const ranges = [_]ElementRange{.{ .atomic_num = 6, .min = max, .max = max }};
    var r = try search(testing.allocator, 51539607540, 1, .{ .elements = &ranges });
    defer r.deinit();
    try testing.expectEqual(@as(usize, 1), r.candidates.len);
    try testing.expectEqual(@as(u32, max), r.candidates[0].formula.elementCount(6));
    const wide = [_]ElementRange{.{ .atomic_num = 6, .min = 0, .max = max }};
    // Lower count exactly max + 1 (12 is carbon's mass, no tolerance).
    var w = try search(testing.allocator, 12 * (@as(f64, @floatFromInt(max)) + 1), 0, .{ .elements = &wide });
    defer w.deinit();
    try testing.expectEqual(@as(usize, 0), w.candidates.len);
}

test "mass and tolerance must be finite" {
    const nan = std.math.nan(f64);
    try testing.expectError(error.InvalidMass, search(testing.allocator, nan, 5, .{}));
    try testing.expectError(error.InvalidMass, search(testing.allocator, 180, nan, .{}));
    try testing.expectError(error.InvalidMass, search(testing.allocator, -5, 5, .{}));
    try testing.expectError(error.InvalidMass, search(testing.allocator, 180, -1, .{}));
    try testing.expectError(error.InvalidMass, search(testing.allocator, std.math.inf(f64), 5, .{}));
}

test "isotope pattern score" {
    var f = try Formula.parse(testing.allocator, "C6H12O6");
    defer f.deinit();
    var good = try isotope_pattern.calculate(testing.allocator, &f, .{ .bin_width = 0.5 });
    defer good.deinit();
    try testing.expectApproxEqAbs(1.0, try score(testing.allocator, &f, good.peaks, null, 0.01), 1e-6);
    var other = try Formula.parse(testing.allocator, "C6H12Cl2");
    defer other.deinit();
    try testing.expect(try score(testing.allocator, &other, good.peaks, null, 0.01) < 0.5);
}

test "an element without a Lewis valence does not skip the other rules" {
    // Mg has no valence for the Lewis rule but one for the RDBE: the RDBE
    // limit must still apply (the valence check used to accept the formula
    // outright).
    const ranges = [_]ElementRange{
        .{ .atomic_num = 6, .min = 10, .max = 10 },
        .{ .atomic_num = 12, .min = 1, .max = 1 },
    };
    const mass = 10 * 12.0 + element.commonIsotopeMass(12);
    var r = try search(testing.allocator, mass, 1, .{
        .elements = &ranges,
        .rules = .{ .lewis = true, .rdbe_max = 2 },
    });
    defer r.deinit();
    try testing.expectEqual(@as(usize, 0), r.total);
}

test "brute force agrees" {
    const ranges = [_]ElementRange{
        .{ .atomic_num = 6, .min = 0, .max = 12 },
        .{ .atomic_num = 1, .min = 0, .max = 30 },
        .{ .atomic_num = 7, .min = 0, .max = 4 },
        .{ .atomic_num = 8, .min = 0, .max = 6 },
    };
    const target = 131.0946;
    var r = try search(testing.allocator, target, 300, .{ .elements = &ranges });
    defer r.deinit();
    var n: usize = 0;
    for (0..13) |c| for (0..31) |h| for (0..5) |nn| for (0..7) |o| {
        const m = @as(f64, @floatFromInt(c)) * 12.0 + @as(f64, @floatFromInt(h)) * element.commonIsotopeMass(1) +
            @as(f64, @floatFromInt(nn)) * element.commonIsotopeMass(7) + @as(f64, @floatFromInt(o)) * element.commonIsotopeMass(8);
        if (@abs(ppmOf(m, target)) <= 300) n += 1;
    };
    try testing.expectEqual(n, r.total);
    try testing.expect(n > 3);
}
