//! Periodic table lookups.
//!
//! The numeric data lives in `element_data.zig`, generated from RDKit's
//! `atomic_data.cpp` so that valence handling can be compared one to one.

const std = @import("std");
const data = @import("element_data.zig");

pub const Element = data.Element;
pub const max_atomic_num: u8 = data.count - 1;

pub fn get(atomic_num: u8) *const Element {
    std.debug.assert(atomic_num <= max_atomic_num);
    return &data.table[atomic_num];
}

pub fn symbol(atomic_num: u8) []const u8 {
    return get(atomic_num).symbol;
}

/// Allowed valences in increasing order. A trailing -1 means higher valences
/// are tolerated; a lone -1 means the element has no valence model at all.
pub fn valences(atomic_num: u8) []const i8 {
    return get(atomic_num).valences;
}

pub fn defaultValence(atomic_num: u8) i8 {
    return get(atomic_num).valences[0];
}

pub fn outerElectrons(atomic_num: u8) u8 {
    return get(atomic_num).n_outer;
}

/// Standard atomic weight.
pub fn atomicWeight(atomic_num: u8) f64 {
    return get(atomic_num).mass;
}

/// Exact mass of the most abundant isotope.
pub fn commonIsotopeMass(atomic_num: u8) f64 {
    return get(atomic_num).common_isotope_mass;
}

/// Exact mass of one isotope, or null when the table does not know it.
pub fn isotopeMass(atomic_num: u8, mass_number: u16) ?f64 {
    std.debug.assert(atomic_num <= max_atomic_num);
    for (data.isotopes[atomic_num]) |iso| {
        if (iso.mass_number == mass_number) return iso.mass;
    }
    return null;
}

pub const Isotope = data.Isotope;

/// Known isotopes of an element by increasing mass number, with exact mass
/// and natural abundance (percent).
pub fn isotopes(atomic_num: u8) []const Isotope {
    std.debug.assert(atomic_num <= max_atomic_num);
    return data.isotopes[atomic_num];
}

/// Looks up an element by its case-sensitive symbol ("Cl", not "CL").
pub fn fromSymbol(sym: []const u8) ?u8 {
    if (sym.len == 0 or sym.len > 2) return null;
    // Linear scan: the table is tiny and this is only used by parsers on
    // bracket atoms, where the cost is negligible next to allocation.
    for (data.table, 0..) |e, i| {
        if (std.mem.eql(u8, e.symbol, sym)) return @intCast(i);
    }
    return null;
}

/// Elements to the left of carbon, which lose rather than gain valence when
/// they carry a positive charge. Mirrors RDKit's `isEarlyAtom`.
pub fn isEarly(atomic_num: u8) bool {
    return switch (atomic_num) {
        3...5, 11...13, 19...22, 30...32, 37...41, 48...51, 55...61, 72...73, 80...83, 87...93, 104...118 => true,
        else => false,
    };
}

/// Metals in the sense used for SMILES output (Marvin's "M" query): every
/// element except hydrogen, the nonmetals, the metalloids B, Si, As, Se, Te
/// and At, the noble gases and the dummy atom.
pub fn isMetal(atomic_num: u8) bool {
    return switch (atomic_num) {
        0...2, 5...10, 14...18, 33...36, 52...54, 85, 86 => false,
        else => true,
    };
}

test "symbol round trip" {
    try std.testing.expectEqual(@as(?u8, 6), fromSymbol("C"));
    try std.testing.expectEqual(@as(?u8, 17), fromSymbol("Cl"));
    try std.testing.expectEqual(@as(?u8, 0), fromSymbol("*"));
    try std.testing.expectEqual(@as(?u8, null), fromSymbol("Xx"));
    try std.testing.expectEqualStrings("Og", symbol(118));
}

test "isotope masses" {
    try std.testing.expectEqual(@as(?f64, 13.00335484), isotopeMass(6, 13));
    try std.testing.expectEqual(@as(?f64, 2.014101778), isotopeMass(1, 2));
    try std.testing.expectEqual(@as(?f64, null), isotopeMass(6, 99));
    try std.testing.expectEqual(@as(?f64, null), isotopeMass(0, 1));
    try std.testing.expectEqual(commonIsotopeMass(17), isotopeMass(17, 35).?);
}

test "valence lists" {
    try std.testing.expectEqualSlices(i8, &.{ 2, 4, 6 }, valences(16));
    try std.testing.expectEqual(@as(i8, 3), defaultValence(7));
    try std.testing.expectEqual(@as(i8, -1), defaultValence(26));
}

test "natural abundances" {
    // Elements with stable isotopes (and Th, Pa, U) sum to 100 percent.
    for (1..max_atomic_num + 1) |z| {
        var total: f64 = 0;
        for (isotopes(@intCast(z))) |iso| total += iso.abundance;
        if (total != 0) try std.testing.expectApproxEqAbs(100.0, total, 0.01);
    }
    for (isotopes(6)) |iso| {
        if (iso.mass_number == 12) try std.testing.expectApproxEqAbs(98.93, iso.abundance, 1e-9);
        if (iso.mass_number == 13) try std.testing.expectApproxEqAbs(1.07, iso.abundance, 1e-9);
    }
}
