//! Molecular formulas: element and isotope counts plus a charge.
//!
//! A `Formula` is independent of any molecular graph. It is read from text
//! (`C6H12O6`, `Ca(OH)2`, `CuSO4.5H2O`, `[13C]6H12O6`, `D2O`, `C2H3O2-`,
//! `[Fe(CN)6]3-`), written in Hill order, added to and subtracted from, and
//! asked for masses, the ring and double bond equivalents and the elemental
//! composition. See `docs/mass-spec.md` for the conventions.
//!
//! An entry is an element together with an isotope: mass number 0 means the
//! natural mixture, anything else a single named isotope (`D` is `[2H]`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const element = @import("element.zig");
const mol_mod = @import("mol.zig");

/// Mass of the electron (u, CODATA 2018), the value `descriptors.zig` uses.
pub const electron_mass: f64 = 0.00054857991;

pub const Error = error{
    /// The text is not a formula.
    InvalidFormula,
    /// A symbol that is no element.
    UnknownElement,
    /// An isotope the table does not list (`[99C]`).
    UnknownIsotope,
    /// A count does not fit.
    Overflow,
    /// A subtraction removes more atoms than there are.
    NegativeCount,
    /// A molecule with dummy atoms has no formula.
    DummyAtom,
    /// Brackets nested deeper than `max_nesting`.
    NestingTooDeep,
} || Allocator.Error;

/// The deepest nesting of brackets a formula may have.
pub const max_nesting = 256;

pub const Entry = struct {
    atomic_num: u8,
    /// Mass number; 0 for the natural mixture of isotopes.
    isotope: u16,
    count: u32,
};

pub const Formula = struct {
    allocator: Allocator,
    /// Sorted by atomic number, then mass number; counts are never zero.
    entries: std.ArrayList(Entry) = .empty,
    charge: i32 = 0,

    pub fn init(allocator: Allocator) Formula {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Formula) void {
        self.entries.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn clone(self: *const Formula) Allocator.Error!Formula {
        var out = init(self.allocator);
        errdefer out.deinit();
        try out.entries.appendSlice(self.allocator, self.entries.items);
        out.charge = self.charge;
        return out;
    }

    pub fn eql(self: *const Formula, other: *const Formula) bool {
        if (self.charge != other.charge) return false;
        if (self.entries.items.len != other.entries.items.len) return false;
        for (self.entries.items, other.entries.items) |a, b| {
            if (a.atomic_num != b.atomic_num or a.isotope != b.isotope or a.count != b.count) return false;
        }
        return true;
    }

    fn lessThan(a: Entry, atomic_num: u8, isotope: u16) bool {
        if (a.atomic_num != atomic_num) return a.atomic_num < atomic_num;
        return a.isotope < isotope;
    }

    /// Adds `n` atoms of an element (isotope 0: natural mixture).
    pub fn addAtoms(self: *Formula, atomic_num: u8, isotope: u16, n: u32) Error!void {
        if (n == 0) return;
        var lo: usize = 0;
        var hi: usize = self.entries.items.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (lessThan(self.entries.items[mid], atomic_num, isotope)) lo = mid + 1 else hi = mid;
        }
        if (lo < self.entries.items.len and self.entries.items[lo].atomic_num == atomic_num and self.entries.items[lo].isotope == isotope) {
            const e = &self.entries.items[lo];
            e.count = std.math.add(u32, e.count, n) catch return error.Overflow;
        } else {
            try self.entries.insert(self.allocator, lo, .{ .atomic_num = atomic_num, .isotope = isotope, .count = n });
        }
    }

    /// Number of atoms of an element, all isotopes together (saturates at
    /// the largest u32: several isotope entries can sum past it).
    pub fn elementCount(self: *const Formula, atomic_num: u8) u32 {
        var n: u32 = 0;
        for (self.entries.items) |e| {
            if (e.atomic_num == atomic_num) n +|= e.count;
        }
        return n;
    }

    /// Number of atoms of one isotope (mass number 0: the natural entry).
    pub fn isotopeCount(self: *const Formula, atomic_num: u8, isotope: u16) u32 {
        for (self.entries.items) |e| {
            if (e.atomic_num == atomic_num and e.isotope == isotope) return e.count;
        }
        return 0;
    }

    pub fn atomCount(self: *const Formula) u64 {
        var n: u64 = 0;
        for (self.entries.items) |e| n += e.count;
        return n;
    }

    // -----------------------------------------------------------------
    // Arithmetic.

    /// `self += other`, counts and charge.
    pub fn add(self: *Formula, other: *const Formula) Error!void {
        const charge = std.math.add(i32, self.charge, other.charge) catch return error.Overflow;
        for (other.entries.items) |e| try self.addAtoms(e.atomic_num, e.isotope, e.count);
        self.charge = charge;
    }

    /// `self -= other`; `error.NegativeCount` if `other` has atoms `self`
    /// has not (then `self` is unchanged).
    pub fn sub(self: *Formula, other: *const Formula) Error!void {
        const charge = std.math.sub(i32, self.charge, other.charge) catch return error.Overflow;
        for (other.entries.items) |e| {
            if (self.isotopeCount(e.atomic_num, e.isotope) < e.count) return error.NegativeCount;
        }
        for (other.entries.items) |e| {
            for (self.entries.items) |*mine| {
                if (mine.atomic_num == e.atomic_num and mine.isotope == e.isotope) mine.count -= e.count;
            }
        }
        var w: usize = 0;
        for (self.entries.items) |e| {
            if (e.count != 0) {
                self.entries.items[w] = e;
                w += 1;
            }
        }
        self.entries.shrinkRetainingCapacity(w);
        self.charge = charge;
    }

    /// `self *= k`, counts and charge.
    pub fn mul(self: *Formula, k: u32) Error!void {
        if (k == 0) {
            self.entries.clearRetainingCapacity();
            self.charge = 0;
            return;
        }
        for (self.entries.items) |*e| e.count = std.math.mul(u32, e.count, k) catch return error.Overflow;
        self.charge = std.math.mul(i32, self.charge, std.math.cast(i32, k) orelse return error.Overflow) catch return error.Overflow;
    }

    // -----------------------------------------------------------------
    // Masses.

    /// Exact mass of one atom entry, or null for an isotope the table lacks.
    fn atomMonoisotopic(e: Entry) f64 {
        if (e.isotope == 0) return element.commonIsotopeMass(e.atomic_num);
        return element.isotopeMass(e.atomic_num, e.isotope) orelse @floatFromInt(e.isotope);
    }

    /// Sum of the atoms' exact masses (the most abundant isotope for natural
    /// entries), without the electron correction.
    pub fn atomsMass(self: *const Formula) f64 {
        var sum: f64 = 0;
        for (self.entries.items) |e| sum += atomMonoisotopic(e) * @as(f64, @floatFromInt(e.count));
        return sum;
    }

    /// Monoisotopic mass: the most abundant isotope of every natural entry,
    /// corrected for the electrons the charge adds or removes.
    pub fn monoisotopicMass(self: *const Formula) f64 {
        return self.atomsMass() - electron_mass * @as(f64, @floatFromInt(self.charge));
    }

    /// Average mass from the standard atomic weights of `element.zig` (the
    /// ones `descriptors.molWeight` uses; explicit isotopes count with their
    /// exact mass). The charge does not change it.
    pub fn averageMass(self: *const Formula) f64 {
        var sum: f64 = 0;
        for (self.entries.items) |e| {
            const m = if (e.isotope == 0) element.atomicWeight(e.atomic_num) else atomMonoisotopic(e);
            sum += m * @as(f64, @floatFromInt(e.count));
        }
        return sum;
    }

    /// Average mass computed from the isotopic abundances of every natural
    /// entry (more digits than the tabulated atomic weights).
    pub fn isotopicAverageMass(self: *const Formula) f64 {
        var sum: f64 = 0;
        for (self.entries.items) |e| {
            const m = if (e.isotope == 0) abundanceWeightedMass(e.atomic_num) else atomMonoisotopic(e);
            sum += m * @as(f64, @floatFromInt(e.count));
        }
        return sum;
    }

    /// Nominal mass: the sum of the mass numbers of the most abundant
    /// isotopes (explicit isotopes: their own).
    pub fn nominalMass(self: *const Formula) u64 {
        var sum: u64 = 0;
        for (self.entries.items) |e| {
            const a: u64 = if (e.isotope == 0) element.get(e.atomic_num).common_isotope else e.isotope;
            sum += a * e.count;
        }
        return sum;
    }

    /// Monoisotopic mass minus nominal mass.
    pub fn massDefect(self: *const Formula) f64 {
        return self.monoisotopicMass() - @as(f64, @floatFromInt(self.nominalMass()));
    }

    /// Ring and double bond equivalents, 1 + sum n (v - 2) / 2 with the
    /// usual valences (H, halogens and alkali metals 1; N, P, As, Sb, Bi,
    /// B, Al, Ga, In 3; C, Si, Ge, Sn, Pb 4; O, S, Se, Te and the alkaline
    /// earth and zinc group metals 2). Null for any other element. The
    /// charge is not considered: `[M+H]+` of an even-electron molecule gives
    /// a half-integer, as in the mass spectrometry literature.
    pub fn rdbe(self: *const Formula) ?f64 {
        var sum: f64 = 0;
        for (self.entries.items) |e| {
            const v = valenceForRdbe(e.atomic_num) orelse return null;
            sum += @as(f64, @floatFromInt(e.count)) * @as(f64, @floatFromInt(@as(i32, v) - 2)) / 2.0;
        }
        return 1.0 + sum;
    }

    pub const Composition = struct {
        atomic_num: u8,
        isotope: u16,
        count: u32,
        /// Mass percent of the average mass.
        percent: f64,
    };

    /// Elemental composition in mass percent (of `averageMass`), in the
    /// order of `entries`. The caller owns the slice.
    pub fn composition(self: *const Formula, allocator: Allocator) Allocator.Error![]Composition {
        const total = self.averageMass();
        const out = try allocator.alloc(Composition, self.entries.items.len);
        for (self.entries.items, out) |e, *c| {
            const m = if (e.isotope == 0) element.atomicWeight(e.atomic_num) else atomMonoisotopic(e);
            c.* = .{
                .atomic_num = e.atomic_num,
                .isotope = e.isotope,
                .count = e.count,
                .percent = if (total > 0) 100.0 * m * @as(f64, @floatFromInt(e.count)) / total else 0,
            };
        }
        return out;
    }

    // -----------------------------------------------------------------
    // Text.

    /// Hill order: carbon, hydrogen, then the other elements alphabetically;
    /// without carbon everything is alphabetical (so `ClH`, `H2O`). Isotope
    /// entries follow the natural entry of their element as `[13C]`; the
    /// charge ends the text as `+`, `-`, `+2`, `-2`.
    pub fn write(self: *const Formula, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const has_carbon = self.elementCount(6) != 0;
        var order: [element.max_atomic_num + 1]u8 = undefined;
        var n: usize = 0;
        var seen: [element.max_atomic_num + 1]bool = @splat(false);
        for (self.entries.items) |e| {
            if (seen[e.atomic_num]) continue;
            seen[e.atomic_num] = true;
            order[n] = e.atomic_num;
            n += 1;
        }
        std.mem.sort(u8, order[0..n], has_carbon, hillLessThan);
        for (order[0..n]) |z| {
            for (self.entries.items) |e| {
                if (e.atomic_num != z) continue;
                if (e.isotope == 0) {
                    try w.writeAll(element.symbol(z));
                } else {
                    try w.print("[{d}{s}]", .{ e.isotope, element.symbol(z) });
                }
                if (e.count > 1) try w.print("{d}", .{e.count});
            }
        }
        if (self.charge != 0) {
            try w.writeByte(if (self.charge > 0) '+' else '-');
            if (@abs(self.charge) > 1) try w.print("{d}", .{@abs(self.charge)});
        }
    }

    /// The Hill text. The caller owns the string.
    pub fn toString(self: *const Formula, allocator: Allocator) Allocator.Error![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        self.write(&aw.writer) catch return error.OutOfMemory;
        return aw.toOwnedSlice();
    }

    pub fn parse(allocator: Allocator, text: []const u8) Error!Formula {
        return @import("formula_parse.zig").parse(allocator, text);
    }

    /// Formula of a molecule: its atoms with their isotope labels, plus the
    /// implicit and explicit-count hydrogens, and the net formal charge.
    pub fn fromMol(allocator: Allocator, mol: *const mol_mod.Mol) Error!Formula {
        var f = init(allocator);
        errdefer f.deinit();
        for (mol.atoms.items) |a| {
            if (a.atomic_num == 0) return error.DummyAtom;
            try f.addAtoms(a.atomic_num, a.isotope, 1);
            try f.addAtoms(1, 0, a.totalHs());
            f.charge += a.formal_charge;
        }
        return f;
    }
};

fn hillLessThan(has_carbon: bool, a: u8, b: u8) bool {
    if (has_carbon) {
        const ra: u8 = if (a == 6) 0 else if (a == 1) 1 else 2;
        const rb: u8 = if (b == 6) 0 else if (b == 1) 1 else 2;
        if (ra != rb) return ra < rb;
        if (ra < 2) return false;
    }
    return std.mem.lessThan(u8, element.symbol(a), element.symbol(b));
}

/// Weighted mean of the isotope masses of an element by natural abundance;
/// the tabulated atomic weight when no isotope occurs naturally.
pub fn abundanceWeightedMass(atomic_num: u8) f64 {
    var sum: f64 = 0;
    var total: f64 = 0;
    for (element.isotopes(atomic_num)) |iso| {
        sum += iso.mass * iso.abundance;
        total += iso.abundance;
    }
    if (total == 0) return element.atomicWeight(atomic_num);
    return sum / total;
}

fn valenceForRdbe(z: u8) ?u8 {
    return switch (z) {
        1, 3, 9, 11, 17, 19, 35, 37, 53, 55, 85 => 1,
        4, 8, 12, 16, 20, 30, 34, 38, 48, 52, 56, 80 => 2,
        5, 7, 13, 15, 31, 33, 49, 51, 83 => 3,
        6, 14, 32, 50, 82 => 4,
        else => null,
    };
}

const testing = std.testing;

fn expectHill(text: []const u8, expected: []const u8) !void {
    var f = try Formula.parse(testing.allocator, text);
    defer f.deinit();
    const s = try f.toString(testing.allocator);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings(expected, s);
}

test "parse and Hill order" {
    try expectHill("C6H12O6", "C6H12O6");
    try expectHill("H12O6C6", "C6H12O6");
    try expectHill("Ca(OH)2", "CaH2O2");
    try expectHill("CuSO4.5H2O", "CuH10O9S");
    try expectHill("CuSO4·5H2O", "CuH10O9S");
    try expectHill("[13C]6H12O6", "[13C]6H12O6");
    try expectHill("D2O", "[2H]2O");
    try expectHill("C2H3O2-", "C2H3O2-");
    try expectHill("SO4 2-", "O4S-2");
    try expectHill("SO4-2", "O4S-2");
    try expectHill("[Fe(CN)6]3-", "C6FeN6-3");
    try expectHill("Fe+3", "Fe+3");
    try expectHill("NH4+", "H4N+");
    try expectHill("ClH", "ClH");
    try expectHill("C5[13C]H12", "C5[13C]H12");
    try expectHill("Mg3(PO4)2", "Mg3O8P2");
    try expectHill("CH3COOH", "C2H4O2");
    try expectHill("2H2O", "H4O2");
    try expectHill("Co", "Co");
    try expectHill("CO", "CO");
}

test "parse errors" {
    const bad = [_][]const u8{ "", "C6H12O6)", "(C6", "Xx2", "6", "C6H12O6.", "[99C]", "c6", "H2O2-3-", "[13]" };
    for (bad) |text| {
        if (Formula.parse(testing.allocator, text)) |*f| {
            var g = f.*;
            g.deinit();
            std.debug.print("accepted {s}\n", .{text});
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

fn nestedFormula(depth: usize, inner: []const u8) ![]u8 {
    const text = try testing.allocator.alloc(u8, 2 * depth + inner.len);
    @memset(text[0..depth], '(');
    @memcpy(text[depth..][0..inner.len], inner);
    @memset(text[depth + inner.len ..], ')');
    return text;
}

test "bracket nesting is limited" {
    // 60,000 levels used to overflow the stack.
    for ([_]usize{ max_nesting + 1, 60_000 }) |depth| {
        const text = try nestedFormula(depth, "C");
        defer testing.allocator.free(text);
        try testing.expectError(error.NestingTooDeep, Formula.parse(testing.allocator, text));
    }
    const ok = try nestedFormula(max_nesting, "CH4");
    defer testing.allocator.free(ok);
    var f = try Formula.parse(testing.allocator, ok);
    defer f.deinit();
    try testing.expectEqual(@as(u32, 4), f.elementCount(1));
}

test "masses" {
    var f = try Formula.parse(testing.allocator, "C6H12O6");
    defer f.deinit();
    try testing.expectApproxEqAbs(180.063388, f.monoisotopicMass(), 1e-6);
    try testing.expectApproxEqAbs(180.156, f.averageMass(), 1e-9);
    try testing.expectApproxEqAbs(180.1559, f.isotopicAverageMass(), 2e-3);
    try testing.expectEqual(@as(u64, 180), f.nominalMass());
    try testing.expectApproxEqAbs(0.063388, f.massDefect(), 1e-6);
    try testing.expectEqual(@as(?f64, 1.0), f.rdbe());

    var ion = try Formula.parse(testing.allocator, "H3O+");
    defer ion.deinit();
    try testing.expectApproxEqAbs(19.01784113, ion.monoisotopicMass(), 1e-6);

    var d = try Formula.parse(testing.allocator, "D2O");
    defer d.deinit();
    try testing.expectApproxEqAbs(20.0231, d.monoisotopicMass(), 1e-4);
    try testing.expectEqual(@as(u64, 20), d.nominalMass());

    var benzene = try Formula.parse(testing.allocator, "C6H6");
    defer benzene.deinit();
    try testing.expectEqual(@as(?f64, 4.0), benzene.rdbe());
    var fe = try Formula.parse(testing.allocator, "Fe2O3");
    defer fe.deinit();
    try testing.expectEqual(@as(?f64, null), fe.rdbe());
}

test "composition" {
    var f = try Formula.parse(testing.allocator, "H2O");
    defer f.deinit();
    const c = try f.composition(testing.allocator);
    defer testing.allocator.free(c);
    try testing.expectEqual(@as(usize, 2), c.len);
    try testing.expectApproxEqAbs(11.19, c[0].percent, 0.01);
    try testing.expectApproxEqAbs(88.81, c[1].percent, 0.01);
}

test "arithmetic" {
    var a = try Formula.parse(testing.allocator, "C6H12O6");
    defer a.deinit();
    var w = try Formula.parse(testing.allocator, "H2O");
    defer w.deinit();
    try a.sub(&w);
    var expected = try Formula.parse(testing.allocator, "C6H10O5");
    defer expected.deinit();
    try testing.expect(a.eql(&expected));
    try a.add(&w);
    try a.mul(2);
    var twice = try Formula.parse(testing.allocator, "C12H24O12");
    defer twice.deinit();
    try testing.expect(a.eql(&twice));
    var big = try Formula.parse(testing.allocator, "N");
    defer big.deinit();
    try testing.expectError(error.NegativeCount, a.sub(&big));
    try testing.expect(a.eql(&twice));
}

test "charges and element counts that do not fit fail or saturate" {
    // Both used to panic with an integer overflow.
    try testing.expectError(error.Overflow, Formula.parse(testing.allocator, "C+2000000000.C+2000000000"));
    var pos = try Formula.parse(testing.allocator, "C+2000000000");
    defer pos.deinit();
    var neg = try Formula.parse(testing.allocator, "C-2000000000");
    defer neg.deinit();
    try testing.expectError(error.Overflow, pos.sub(&neg));
    try testing.expectEqual(@as(i32, 2000000000), pos.charge);
    var f = try Formula.parse(testing.allocator, "C4000000000[13C]400000000");
    defer f.deinit();
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), f.elementCount(6));
    const s = try f.toString(testing.allocator);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C4000000000[13C]400000000", s);
}

test "from molecule" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "[13CH3]C(=O)[O-]", .{});
    defer m.deinit();
    var f = try Formula.fromMol(testing.allocator, &m);
    defer f.deinit();
    const s = try f.toString(testing.allocator);
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("C[13C]H3O2-", s);
}
