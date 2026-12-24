//! Atomic property tables of mordred (`mordred/data`, `_atomic_property.py`).
//!
//! The text files under `data/` are mordred's own, read at compile time the
//! way `PeriodicTable.load` reads them: everything after `#` is a comment,
//! lines without a number are skipped, and a `-` stands for an unknown value
//! (NaN). The n-th number belongs to atomic number n.

const std = @import("std");
const element = @import("../element.zig");

const nan = std.math.nan(f64);

pub const Table = struct {
    values: []const f64,

    /// mordred's `PeriodicTable.__getitem__`: NaN below 1 and past the end.
    pub fn get(self: Table, atomic_num: u8) f64 {
        if (atomic_num < 1 or atomic_num > self.values.len) return nan;
        return self.values[atomic_num - 1];
    }
};

fn load(comptime text: []const u8) Table {
    @setEvalBranchQuota(200_000);
    comptime var values: []const f64 = &.{};
    comptime var lines = std.mem.splitScalar(u8, text, '\n');
    inline while (comptime lines.next()) |line| {
        const body = comptime std.mem.trim(u8, line[0 .. std.mem.indexOfScalar(u8, line, '#') orelse line.len], " \t\r");
        if (comptime std.mem.indexOfScalar(u8, body, '-') != null) {
            values = values ++ [1]f64{nan};
        } else if (comptime std.fmt.parseFloat(f64, body)) |v| {
            values = values ++ [1]f64{v};
        } else |_| {}
    }
    const final = values[0..values.len].*;
    return .{ .values = &final };
}

pub const mass = load(@embedFile("data/mass.txt"));
pub const vdw_radii = load(@embedFile("data/van_der_waals_radii.txt"));
pub const sanderson = load(@embedFile("data/sanderson_electron_negativity.txt"));
pub const pauling = load(@embedFile("data/pauling_electron_negativity.txt"));
pub const allred_rocow = load(@embedFile("data/allred_rocow_electron_negativity.txt"));
pub const polarizability94 = load(@embedFile("data/polarizalibity94.txt"));
pub const polarizability78 = load(@embedFile("data/polarizalibity78.txt"));
pub const ionization_potential = load(@embedFile("data/ionization_potential.txt"));
pub const mc_gowan_volume = load(@embedFile("data/mc_gowan_volume.txt"));

/// `4/3 pi r^3` of the van der Waals radius.
pub fn vdwVolume(atomic_num: u8) f64 {
    const r = vdw_radii.get(atomic_num);
    return 4.0 / 3.0 * std.math.pi * r * r * r;
}

/// Period of the element (mordred's `period` table, defined up to 118).
pub fn period(atomic_num: u8) f64 {
    return switch (atomic_num) {
        0 => nan,
        1...2 => 1,
        3...10 => 2,
        11...18 => 3,
        19...36 => 4,
        37...54 => 5,
        55...86 => 6,
        87...118 => 7,
        else => nan,
    };
}

pub fn outerElectrons(atomic_num: u8) f64 {
    return @floatFromInt(element.outerElectrons(atomic_num));
}

/// The atomic properties mordred's descriptors are weighted by, under their
/// short names (`get_properties`): charge-dependent and valence-dependent
/// ones are separate because not every family uses them.
pub const Prop = enum {
    /// Gasteiger charge.
    c,
    /// Valence electrons (delta-v).
    dv,
    /// Sigma electrons (delta).
    d,
    /// Intrinsic state.
    s,
    /// Atomic number.
    Z,
    /// Mass.
    m,
    /// van der Waals volume.
    v,
    /// Sanderson electronegativity.
    se,
    /// Pauling electronegativity.
    pe,
    /// Allred-Rocow electronegativity.
    are,
    /// Polarizability (94th edition table).
    p,
    /// Ionization potential.
    i,

    pub fn isCharge(self: Prop) bool {
        return self == .c;
    }

    pub fn isValence(self: Prop) bool {
        return self == .dv or self == .d or self == .s;
    }

    /// Value of an element-only property; the others depend on the graph.
    pub fn elemental(self: Prop, atomic_num: u8) f64 {
        return switch (self) {
            .Z => @floatFromInt(atomic_num),
            .m => mass.get(atomic_num),
            .v => vdwVolume(atomic_num),
            .se => sanderson.get(atomic_num),
            .pe => pauling.get(atomic_num),
            .are => allred_rocow.get(atomic_num),
            .p => polarizability94.get(atomic_num),
            .i => ionization_potential.get(atomic_num),
            .c, .dv, .d, .s => unreachable,
        };
    }
};

/// Properties in mordred's order (`getter_list`).
pub const all_props = [_]Prop{ .c, .dv, .d, .s, .Z, .m, .v, .se, .pe, .are, .p, .i };

/// `get_properties(charge, valence)`.
pub fn propsWith(comptime charge: bool, comptime valence: bool) []const Prop {
    comptime var out: []const Prop = &.{};
    inline for (all_props) |p| {
        if (!charge and p.isCharge()) continue;
        if (!valence and p.isValence()) continue;
        out = out ++ [1]Prop{p};
    }
    return out;
}

test "tables" {
    try std.testing.expectEqual(@as(f64, 1.008), mass.get(1));
    try std.testing.expectEqual(@as(f64, 1.70), vdw_radii.get(6));
    try std.testing.expect(std.math.isNan(mass.get(0)));
    try std.testing.expect(std.math.isNan(mass.get(200)));
}
