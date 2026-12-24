//! Isotopic distribution of a formula.
//!
//! The exact fine structure is built from the multinomial distribution of
//! every element's isotopes, combined by convolution; terms below
//! `min_probability` are dropped as they appear (a product can only get
//! smaller, so nothing above the threshold is lost) and peaks whose masses
//! differ by less than 1e-8 are one. A centroided pattern then merges the
//! peaks a spectrometer of a given resolution cannot separate.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const formula_mod = @import("formula.zig");

const Formula = formula_mod.Formula;

pub const Error = error{
    /// The fine structure has more than `max_fine_peaks` peaks: raise
    /// `min_probability`.
    TooManyPeaks,
    /// More than `max_element_atoms` atoms of an element with several
    /// natural isotopes.
    TooManyAtoms,
} || formula_mod.Error;

/// The most atoms of one element with several natural isotopes a pattern
/// takes (the enumeration keeps a table of ln k! up to the count).
pub const max_element_atoms = 1_000_000;

pub const Peak = struct {
    mz: f64,
    intensity: f64,
};

pub const Normalize = enum {
    /// The most intense peak is 1.
    base_peak,
    /// The intensities sum to 1 (after pruning).
    sum,
    /// Probabilities, as computed.
    probability,
};

pub const Options = struct {
    /// Charge of the ions, for m/z and the electron mass; null: the
    /// formula's own charge. Charge 0 gives masses.
    charge: ?i32 = null,
    /// Fine structure terms below this probability are dropped.
    min_probability: f64 = 1e-12,
    /// Peaks below this fraction of the most intense one are dropped (after
    /// centroiding).
    min_abundance: f64 = 0,
    /// Keep only the most intense peaks (0: all).
    max_peaks: usize = 0,
    /// Resolving power: peaks closer than half the FWHM, m/z over this, to
    /// a more intense peak merge into it.
    resolution: ?f64 = null,
    /// Fixed merge distance in m/z (the same rule with a constant FWHM).
    /// Used when no resolution is given.
    bin_width: ?f64 = null,
    normalize: Normalize = .base_peak,
    max_fine_peaks: usize = 20_000_000,
};

pub const Pattern = struct {
    allocator: Allocator,
    /// Sorted by m/z.
    peaks: []Peak,

    pub fn deinit(self: *Pattern) void {
        self.allocator.free(self.peaks);
        self.* = undefined;
    }
};

const Term = struct {
    mass: f64,
    prob: f64,
};

fn massLess(_: void, a: Term, b: Term) bool {
    return a.mass < b.mass;
}

fn probGreater(_: void, a: Term, b: Term) bool {
    if (a.prob != b.prob) return a.prob > b.prob;
    return a.mass < b.mass;
}

const merge_tolerance = 1e-8;

/// Sorts by mass and merges terms closer than `merge_tolerance`; shrinks
/// the list.
fn mergeSorted(list: *std.ArrayList(Term)) void {
    const items = list.items;
    std.mem.sort(Term, items, {}, massLess);
    var w: usize = 0;
    for (items) |t| {
        if (w > 0 and t.mass - items[w - 1].mass < merge_tolerance) {
            const p = items[w - 1].prob + t.prob;
            items[w - 1].mass = (items[w - 1].mass * items[w - 1].prob + t.mass * t.prob) / p;
            items[w - 1].prob = p;
        } else {
            items[w] = t;
            w += 1;
        }
    }
    list.shrinkRetainingCapacity(w);
}

const Minor = struct { mass: f64, log_a: f64, a: f64 };

const Enumerator = struct {
    allocator: Allocator,
    n: u32,
    minors: []const Minor,
    major_mass: f64,
    lf: []const f64,
    log_cut: f64,
    out: *std.ArrayList(Term),
    cap: usize,

    /// Chooses the count of minor isotope `j`; `s` atoms are placed, with
    /// partial sum `acc` of c ln a - ln c!, mass `mass`, probability mass `a_sum`.
    fn rec(self: *Enumerator, j: usize, s: u32, acc: f64, mass: f64, a_sum: f64) Error!void {
        const m = self.minors[j];
        const left = self.n - s;
        const last = j + 1 == self.minors.len;
        const mode = @as(f64, @floatFromInt(left)) * m.a / (1.0 - a_sum);
        var c: u32 = 0;
        while (c <= left) : (c += 1) {
            const cf: f64 = @floatFromInt(c);
            const acc2 = acc + cf * m.log_a - self.lf[c];
            const s2 = s + c;
            const a2 = a_sum + m.a;
            const rest: f64 = @floatFromInt(self.n - s2);
            const marginal = self.lf[self.n] - self.lf[self.n - s2] + acc2 + rest * libm.log(1.0 - a2);
            const below = marginal < self.log_cut;
            if (below) {
                if (cf > mode) break;
                continue;
            }
            const mass2 = mass + cf * m.mass;
            if (last) {
                if (self.out.items.len >= self.cap) return error.TooManyPeaks;
                try self.out.append(self.allocator, .{
                    .mass = mass2 + rest * self.major_mass,
                    .prob = libm.exp(marginal),
                });
            } else {
                try self.rec(j + 1, s2, acc2, mass2, a2);
            }
        }
    }
};

fn lessAbundant(_: void, a: element.Isotope, b: element.Isotope) bool {
    if (a.abundance != b.abundance) return a.abundance < b.abundance;
    return a.mass_number < b.mass_number;
}

/// Isotopologues of `n` atoms of an element, probabilities above `cut`.
fn elementTerms(allocator: Allocator, z: u8, n: u32, cut: f64, cap: usize) Error!std.ArrayList(Term) {
    var out: std.ArrayList(Term) = .empty;
    errdefer out.deinit(allocator);
    var isos: std.ArrayList(element.Isotope) = .empty;
    defer isos.deinit(allocator);
    var total: f64 = 0;
    for (element.isotopes(z)) |iso| {
        if (iso.abundance > 0) {
            try isos.append(allocator, iso);
            total += iso.abundance;
        }
    }
    if (isos.items.len == 0) {
        // No natural isotope: the tabulated most common one.
        try out.append(allocator, .{ .mass = element.commonIsotopeMass(z) * @as(f64, @floatFromInt(n)), .prob = 1.0 });
        return out;
    }
    if (isos.items.len == 1) {
        try out.append(allocator, .{ .mass = isos.items[0].mass * @as(f64, @floatFromInt(n)), .prob = 1.0 });
        return out;
    }
    if (n > max_element_atoms) return error.TooManyAtoms;
    std.mem.sort(element.Isotope, isos.items, {}, lessAbundant);
    const k = isos.items.len;
    const minors = try allocator.alloc(Minor, k - 1);
    defer allocator.free(minors);
    for (minors, isos.items[0 .. k - 1]) |*mi, iso| {
        const a = iso.abundance / total;
        mi.* = .{ .mass = iso.mass, .a = a, .log_a = libm.log(a) };
    }
    const lf = try allocator.alloc(f64, n + 1);
    defer allocator.free(lf);
    lf[0] = 0;
    for (1..n + 1) |i| lf[i] = lf[i - 1] + libm.log(@as(f64, @floatFromInt(i)));
    var en: Enumerator = .{
        .allocator = allocator,
        .n = n,
        .minors = minors,
        .major_mass = isos.items[k - 1].mass,
        .lf = lf,
        .log_cut = libm.log(cut),
        .out = &out,
        .cap = cap,
    };
    try en.rec(0, 0, 0, 0, 0);
    return out;
}

fn convolve(allocator: Allocator, a: []const Term, b: []const Term, cut: f64, cap: usize) Error!std.ArrayList(Term) {
    const by_prob = try allocator.dupe(Term, b);
    defer allocator.free(by_prob);
    std.mem.sort(Term, by_prob, {}, probGreater);
    var out: std.ArrayList(Term) = .empty;
    errdefer out.deinit(allocator);
    for (a) |x| {
        for (by_prob) |y| {
            const p = x.prob * y.prob;
            if (p < cut) break;
            if (out.items.len >= cap) return error.TooManyPeaks;
            try out.append(allocator, .{ .mass = x.mass + y.mass, .prob = p });
        }
    }
    mergeSorted(&out);
    return out;
}

fn listShorter(_: void, a: std.ArrayList(Term), b: std.ArrayList(Term)) bool {
    return a.items.len < b.items.len;
}

/// The isotopologues of a formula, sorted by mass: the exact fine structure
/// above `min_probability`, atom masses without the electron correction.
fn fineStructure(allocator: Allocator, f: *const Formula, o: Options) Error!std.ArrayList(Term) {
    var lists: std.ArrayList(std.ArrayList(Term)) = .empty;
    defer {
        for (lists.items) |*l| l.deinit(allocator);
        lists.deinit(allocator);
    }
    for (f.entries.items) |e| {
        if (e.isotope != 0) {
            var l: std.ArrayList(Term) = .empty;
            errdefer l.deinit(allocator);
            const m = element.isotopeMass(e.atomic_num, e.isotope) orelse @as(f64, @floatFromInt(e.isotope));
            try l.append(allocator, .{ .mass = m * @as(f64, @floatFromInt(e.count)), .prob = 1.0 });
            try lists.append(allocator, l);
        } else {
            var l = try elementTerms(allocator, e.atomic_num, e.count, o.min_probability, o.max_fine_peaks);
            errdefer l.deinit(allocator);
            mergeSorted(&l);
            try lists.append(allocator, l);
        }
    }
    if (lists.items.len == 0) {
        var l: std.ArrayList(Term) = .empty;
        try l.append(allocator, .{ .mass = 0, .prob = 1.0 });
        return l;
    }
    // Smallest lists first keeps the intermediate products small.
    std.mem.sort(std.ArrayList(Term), lists.items, {}, listShorter);
    var acc = lists.items[0];
    lists.items[0] = .empty;
    errdefer acc.deinit(allocator);
    for (lists.items[1..]) |l| {
        const next = try convolve(allocator, acc.items, l.items, o.min_probability, o.max_fine_peaks);
        acc.deinit(allocator);
        acc = next;
    }
    return acc;
}

fn intensityGreater(peaks: []const Term, a: usize, b: usize) bool {
    if (peaks[a].prob != peaks[b].prob) return peaks[a].prob > peaks[b].prob;
    return a < b;
}

/// Merges peaks (sorted by m/z) into centroids: from the most intense
/// peak down, each takes the unassigned peaks within half the merge width
/// and sits at their intensity-weighted mean.
fn centroid(allocator: Allocator, peaks: []const Term, resolution: ?f64, bin_width: ?f64) Allocator.Error!std.ArrayList(Term) {
    const n = peaks.len;
    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, peaks, intensityGreater);
    const taken = try allocator.alloc(bool, n);
    defer allocator.free(taken);
    @memset(taken, false);
    var out: std.ArrayList(Term) = .empty;
    errdefer out.deinit(allocator);
    for (order) |i| {
        if (taken[i]) continue;
        const mz = peaks[i].mass;
        const width = if (resolution) |r| mz / r else bin_width.?;
        const half = width / 2.0;
        var lo = i;
        while (lo > 0 and mz - peaks[lo - 1].mass <= half) lo -= 1;
        var hi = i;
        while (hi + 1 < n and peaks[hi + 1].mass - mz <= half) hi += 1;
        var sum_p: f64 = 0;
        var sum_m: f64 = 0;
        for (lo..hi + 1) |j| {
            if (taken[j]) continue;
            taken[j] = true;
            sum_p += peaks[j].prob;
            sum_m += peaks[j].mass * peaks[j].prob;
        }
        try out.append(allocator, .{ .mass = sum_m / sum_p, .prob = sum_p });
    }
    std.mem.sort(Term, out.items, {}, massLess);
    return out;
}

/// The isotope pattern of `f`: m/z and intensity of every peak, by m/z.
pub fn calculate(allocator: Allocator, f: *const Formula, o: Options) Error!Pattern {
    const z = o.charge orelse f.charge;
    var terms = try fineStructure(allocator, f, o);
    defer terms.deinit(allocator);
    // To m/z: remove z electrons, divide by the charge.
    const zf: f64 = @floatFromInt(z);
    const div: f64 = if (z == 0) 1.0 else @abs(zf);
    for (terms.items) |*t| t.mass = (t.mass - zf * formula_mod.electron_mass) / div;

    if (o.resolution != null or o.bin_width != null) {
        const merged = try centroid(allocator, terms.items, o.resolution, o.bin_width);
        terms.deinit(allocator);
        terms = merged;
    }

    var base: f64 = 0;
    for (terms.items) |t| base = @max(base, t.prob);
    if (o.min_abundance > 0) {
        var w: usize = 0;
        for (terms.items) |t| {
            if (t.prob >= o.min_abundance * base) {
                terms.items[w] = t;
                w += 1;
            }
        }
        terms.shrinkRetainingCapacity(w);
    }
    if (o.max_peaks != 0 and terms.items.len > o.max_peaks) {
        std.mem.sort(Term, terms.items, {}, probGreater);
        terms.shrinkRetainingCapacity(o.max_peaks);
        std.mem.sort(Term, terms.items, {}, massLess);
    }

    var norm: f64 = 1.0;
    switch (o.normalize) {
        .probability => {},
        .base_peak => {
            norm = 0;
            for (terms.items) |t| norm = @max(norm, t.prob);
        },
        .sum => {
            norm = 0;
            for (terms.items) |t| norm += t.prob;
        },
    }
    const peaks = try allocator.alloc(Peak, terms.items.len);
    for (terms.items, peaks) |t, *p| p.* = .{ .mz = t.mass, .intensity = t.prob / norm };
    return .{ .allocator = allocator, .peaks = peaks };
}

const testing = std.testing;

fn patternOf(text: []const u8, o: Options) !Pattern {
    var f = try Formula.parse(testing.allocator, text);
    defer f.deinit();
    return calculate(testing.allocator, &f, o);
}

test "methane fine structure" {
    var p = try patternOf("CH4", .{ .normalize = .probability, .min_probability = 1e-15 });
    defer p.deinit();
    var total: f64 = 0;
    for (p.peaks) |pk| total += pk.intensity;
    try testing.expectApproxEqAbs(1.0, total, 1e-12);
    // Sorted, monoisotopic peak first.
    try testing.expectApproxEqAbs(16.0313, p.peaks[0].mz, 1e-4);
    try testing.expectApproxEqAbs(0.9893 * libm.pow(0.999885, 4), p.peaks[0].intensity, 1e-9);
    for (p.peaks[1..], p.peaks[0 .. p.peaks.len - 1]) |b, a| try testing.expect(b.mz > a.mz);
}

test "chlorine pattern" {
    var p = try patternOf("Cl2", .{ .resolution = 1000 });
    defer p.deinit();
    try testing.expectEqual(@as(usize, 3), p.peaks.len);
    try testing.expectApproxEqAbs(69.9377, p.peaks[0].mz, 1e-3);
    try testing.expectApproxEqAbs(1.0, p.peaks[0].intensity, 1e-12);
    try testing.expectApproxEqAbs(0.6392, p.peaks[1].intensity, 1e-3);
    try testing.expectApproxEqAbs(0.1021, p.peaks[2].intensity, 1e-3);
}

test "nominal bins of glucose" {
    var p = try patternOf("C6H12O6", .{ .bin_width = 0.5, .min_abundance = 1e-3 });
    defer p.deinit();
    try testing.expectEqual(@as(usize, 3), p.peaks.len);
    try testing.expectApproxEqAbs(180.0634, p.peaks[0].mz, 1e-3);
    try testing.expectApproxEqAbs(0.0686, p.peaks[1].intensity, 5e-4);
    try testing.expectApproxEqAbs(0.0148, p.peaks[2].intensity, 1e-3);
}

test "charge and normalization" {
    var p = try patternOf("C6H12O6", .{ .charge = 2, .bin_width = 0.1, .normalize = .sum });
    defer p.deinit();
    // [M+2H]2+ of a formula without the protons: still mass over two.
    try testing.expectApproxEqAbs((180.063388 - 2 * formula_mod.electron_mass) / 2.0, p.peaks[0].mz, 1e-6);
    var total: f64 = 0;
    for (p.peaks) |pk| total += pk.intensity;
    try testing.expectApproxEqAbs(1.0, total, 1e-12);
}

test "explicit isotopes and limits" {
    var p = try patternOf("[13C]6H12O6", .{ .bin_width = 0.5, .max_peaks = 2 });
    defer p.deinit();
    try testing.expectEqual(@as(usize, 2), p.peaks.len);
    try testing.expectApproxEqAbs(186.0835, p.peaks[0].mz, 1e-3);
    try testing.expectError(error.TooManyPeaks, patternOf("C200H300N50O60S2", .{ .max_fine_peaks = 1000 }));
    // Element counts are bounded (a u32 count used to overflow `n + 1`).
    try testing.expectError(error.TooManyAtoms, patternOf("C4294967295", .{}));
    try testing.expectError(error.TooManyAtoms, patternOf("C1000001", .{}));
    // A monoisotopic element needs no table.
    var p2 = try patternOf("F4294967295", .{});
    p2.deinit();
}
