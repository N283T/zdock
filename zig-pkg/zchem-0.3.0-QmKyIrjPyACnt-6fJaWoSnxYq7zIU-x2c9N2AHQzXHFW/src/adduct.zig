//! Adducts in mass spectrometry notation: `[M+H]+`, `[M+Na]+`, `[M-H]-`,
//! `[2M+NH4]+`, `[M+2H]2+`, `[M-H2O+H]+`, `[M+HCOO]-`.
//!
//! The terms after `M` are neutral atoms and molecules, added or removed;
//! the charge after the bracket says how many electrons are gone (positive)
//! or gained (negative), so `[M+H]+` is M plus a hydrogen atom minus one
//! electron, which is M plus a proton. The ion's formula carries that
//! charge, and its mass follows `Formula.monoisotopicMass`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const formula_mod = @import("formula.zig");

const Formula = formula_mod.Formula;

pub const Error = error{
    /// The text is not adduct notation.
    InvalidAdduct,
} || formula_mod.Error;

pub const Mode = enum { positive, negative };

/// Names that stand for solvent and acid molecules in adduct terms.
const aliases = [_]struct { name: []const u8, formula: []const u8 }{
    .{ .name = "ACN", .formula = "C2H3N" },
    .{ .name = "MeOH", .formula = "CH4O" },
    .{ .name = "EtOH", .formula = "C2H6O" },
    .{ .name = "IPA", .formula = "C3H8O" },
    .{ .name = "DMSO", .formula = "C2H6OS" },
    .{ .name = "FA", .formula = "CH2O2" },
    .{ .name = "HAc", .formula = "C2H4O2" },
    .{ .name = "TFA", .formula = "C2HF3O2" },
};

/// Common electrospray adducts, in the order of usual abundance.
pub const positive_adducts = [_][]const u8{
    "[M+H]+",     "[M+Na]+",     "[M+NH4]+",   "[M+K]+",  "[M+H-H2O]+",
    "[M+ACN+H]+", "[M+2H]2+",    "[M+H+Na]2+", "[2M+H]+", "[2M+Na]+",
    "[2M+NH4]+",  "[M+MeOH+H]+", "[M+2Na-H]+",
};

pub const negative_adducts = [_][]const u8{
    "[M-H]-",   "[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-", "[M-H2O-H]-",
    "[M-2H]2-", "[M+Br]-", "[2M-H]-",   "[M+TFA-H]-",  "[M+Na-2H]-",
};

pub fn defaultAdducts(mode: Mode) []const []const u8 {
    return switch (mode) {
        .positive => &positive_adducts,
        .negative => &negative_adducts,
    };
}

pub const Adduct = struct {
    allocator: Allocator,
    /// The notation as written.
    name: []u8,
    /// Number of molecules in the ion (`2M`).
    multimer: u32,
    /// Charge of the ion's adduct part: the number of electrons lost.
    charge: i32,
    /// Neutral atoms added and removed.
    added: Formula,
    removed: Formula,

    pub fn deinit(self: *Adduct) void {
        self.allocator.free(self.name);
        self.added.deinit();
        self.removed.deinit();
        self.* = undefined;
    }

    /// Reads `[nM+X-Y]z`. Terms are formulas, with an optional count in
    /// front (`+2H`, `-H2O`) or one of the names ACN, MeOH, EtOH, IPA,
    /// DMSO, FA, HAc, TFA. The charge is `+`, `-`, `2+`, `3-`, `+2` or
    /// absent (a neutral adduct).
    pub fn parse(allocator: Allocator, text: []const u8) Error!Adduct {
        const t = std.mem.trim(u8, text, " \t\r\n");
        if (t.len < 3 or t[0] != '[') return error.InvalidAdduct;
        const close = std.mem.lastIndexOfScalar(u8, t, ']') orelse return error.InvalidAdduct;
        const body = t[1..close];
        const tail = t[close + 1 ..];

        var i: usize = 0;
        while (i < body.len and std.ascii.isDigit(body[i])) i += 1;
        const multimer: u32 = if (i == 0) 1 else std.fmt.parseInt(u32, body[0..i], 10) catch return error.InvalidAdduct;
        if (multimer == 0 or i >= body.len or body[i] != 'M') return error.InvalidAdduct;
        i += 1;

        var added = Formula.init(allocator);
        errdefer added.deinit();
        var removed = Formula.init(allocator);
        errdefer removed.deinit();
        while (i < body.len) {
            const sign = body[i];
            if (sign != '+' and sign != '-') return error.InvalidAdduct;
            i += 1;
            var j = i;
            while (j < body.len and body[j] != '+' and body[j] != '-') j += 1;
            var term = body[i..j];
            i = j;
            var k: usize = 0;
            while (k < term.len and std.ascii.isDigit(term[k])) k += 1;
            const times: u32 = if (k == 0) 1 else std.fmt.parseInt(u32, term[0..k], 10) catch return error.InvalidAdduct;
            term = term[k..];
            if (term.len == 0 or times == 0) return error.InvalidAdduct;
            var species = try parseSpecies(allocator, term);
            defer species.deinit();
            try species.mul(times);
            if (sign == '+') try added.add(&species) else try removed.add(&species);
        }

        const charge = try parseCharge(tail);
        const name = try allocator.dupe(u8, t);
        return .{
            .allocator = allocator,
            .name = name,
            .multimer = multimer,
            .charge = charge,
            .added = added,
            .removed = removed,
        };
    }

    /// The formula of the ion made from `m`: `multimer` copies of `m`, the
    /// added atoms, without the removed ones, and the charge. Fails with
    /// `error.NegativeCount` when a loss takes more than is there.
    pub fn ionFormula(self: *const Adduct, m: *const Formula) Error!Formula {
        var ion = try m.clone();
        errdefer ion.deinit();
        try ion.mul(self.multimer);
        try ion.add(&self.added);
        try ion.sub(&self.removed);
        ion.charge = std.math.add(i32, ion.charge, self.charge) catch return error.Overflow;
        return ion;
    }

    /// m/z of the monoisotopic ion of the neutral molecule `m`.
    pub fn mz(self: *const Adduct, m: *const Formula) Error!f64 {
        var ion = try self.ionFormula(m);
        defer ion.deinit();
        const mass = ion.monoisotopicMass();
        return if (ion.charge == 0) mass else mass / @abs(@as(f64, @floatFromInt(ion.charge)));
    }

    /// Monoisotopic mass of the neutral molecule that gives the observed
    /// `mz` in this adduct (the inverse of `mz`, for a neutral M).
    pub fn neutralMass(self: *const Adduct, mz_observed: f64) f64 {
        const z: f64 = @floatFromInt(self.charge);
        const total = if (self.charge == 0) mz_observed else mz_observed * @abs(z);
        const atoms = total + z * formula_mod.electron_mass - self.added.atomsMass() + self.removed.atomsMass();
        return atoms / @as(f64, @floatFromInt(self.multimer));
    }
};

fn parseSpecies(allocator: Allocator, text: []const u8) Error!Formula {
    for (aliases) |a| {
        if (std.mem.eql(u8, a.name, text)) return Formula.parse(allocator, a.formula);
    }
    return Formula.parse(allocator, text);
}

fn parseCharge(tail: []const u8) Error!i32 {
    if (tail.len == 0) return 0;
    var sign: i32 = undefined;
    var digits: []const u8 = undefined;
    if (tail[0] == '+' or tail[0] == '-') {
        sign = if (tail[0] == '+') 1 else -1;
        digits = tail[1..];
        // `++`, `--`
        if (digits.len != 0 and digits[0] == tail[0]) {
            for (digits) |c| if (c != tail[0]) return error.InvalidAdduct;
            return sign * @as(i32, @intCast(tail.len));
        }
    } else {
        const last = tail[tail.len - 1];
        if (last != '+' and last != '-') return error.InvalidAdduct;
        sign = if (last == '+') 1 else -1;
        digits = tail[0 .. tail.len - 1];
    }
    if (digits.len == 0) return sign;
    const n = std.fmt.parseInt(i32, digits, 10) catch return error.InvalidAdduct;
    if (n <= 0) return error.InvalidAdduct;
    return sign * n;
}

const testing = std.testing;

fn mzOf(adduct_text: []const u8, formula_text: []const u8) !f64 {
    var a = try Adduct.parse(testing.allocator, adduct_text);
    defer a.deinit();
    var f = try Formula.parse(testing.allocator, formula_text);
    defer f.deinit();
    return a.mz(&f);
}

test "common adducts of glucose" {
    // Proton 1.00727646688, Na 22.9897692809, NH4 18.033823 (all minus an electron).
    try testing.expectApproxEqAbs(181.070665, try mzOf("[M+H]+", "C6H12O6"), 1e-5);
    try testing.expectApproxEqAbs(203.052609, try mzOf("[M+Na]+", "C6H12O6"), 1e-5);
    try testing.expectApproxEqAbs(198.097, try mzOf("[M+NH4]+", "C6H12O6"), 1e-3);
    try testing.expectApproxEqAbs(179.056112, try mzOf("[M-H]-", "C6H12O6"), 1e-5);
    try testing.expectApproxEqAbs(163.060, try mzOf("[M-H2O+H]+", "C6H12O6"), 1e-3);
    try testing.expectApproxEqAbs(225.061, try mzOf("[M+HCOO]-", "C6H12O6"), 1e-3);
    try testing.expectApproxEqAbs((180.063388 + 2 * 1.00727646688) / 2.0, try mzOf("[M+2H]2+", "C6H12O6"), 1e-5);
    try testing.expectApproxEqAbs(2 * 180.063388 + 1.00727646688, try mzOf("[2M+H]+", "C6H12O6"), 1e-5);
}

test "synonyms and errors" {
    try testing.expectApproxEqAbs(try mzOf("[M+HCOO]-", "C6H12O6"), try mzOf("[M+FA-H]-", "C6H12O6"), 1e-9);
    try testing.expectApproxEqAbs(try mzOf("[M+H+Na]2+", "CH4"), try mzOf("[M+Na+H]2+", "CH4"), 1e-9);
    for ([_][]const u8{ "M+H+", "[M+H", "[X+H]+", "[M+]+", "[M*H]+", "[0M+H]+", "[M+H]2", "[M+Xx]+" }) |bad| {
        if (Adduct.parse(testing.allocator, bad)) |*a| {
            var b = a.*;
            b.deinit();
            std.debug.print("accepted {s}\n", .{bad});
            return error.TestUnexpectedResult;
        } else |_| {}
    }
    var a = try Adduct.parse(testing.allocator, "[M-H2O+H]+");
    defer a.deinit();
    var f = try Formula.parse(testing.allocator, "CH4");
    defer f.deinit();
    try testing.expectError(error.NegativeCount, a.ionFormula(&f));
}

test "inverse" {
    var f = try Formula.parse(testing.allocator, "C8H10N4O2");
    defer f.deinit();
    for (positive_adducts ++ negative_adducts) |text| {
        var a = try Adduct.parse(testing.allocator, text);
        defer a.deinit();
        const observed = a.mz(&f) catch continue;
        try testing.expectApproxEqAbs(f.monoisotopicMass(), a.neutralMass(observed), 1e-9);
    }
}

test "an ion charge that does not fit fails" {
    var a = try Adduct.parse(testing.allocator, "[M]2147483647+");
    defer a.deinit();
    var f = try Formula.parse(testing.allocator, "Na+");
    defer f.deinit();
    try testing.expectError(error.Overflow, a.ionFormula(&f));
}

test "ion formula" {
    var a = try Adduct.parse(testing.allocator, "[M+NH4]+");
    defer a.deinit();
    var f = try Formula.parse(testing.allocator, "C2H6O");
    defer f.deinit();
    var ion = try a.ionFormula(&f);
    defer ion.deinit();
    const s = try ion.toString(testing.allocator);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C2H10NO+", s);
}
