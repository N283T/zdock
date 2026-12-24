//! Molecular complexity after Böttcher (T. Böttcher, J. Chem. Inf. Model. 56
//! (2016) 462-470, "An Additive Definition of Molecular Complexity"):
//!
//!     C = sum over atoms i of  d_i * e_i * s_i * log2(V_i * b_i)
//!
//! over the heavy atoms of the molecule, with
//!
//! - d: the number of chemically different substituents of the atom (here:
//!   the number of different symmetry classes among its heavy neighbours),
//! - e: the number of different elements (and isotopes) among the atom and
//!   its heavy neighbours,
//! - s: 2 for a tetrahedral stereocentre (specified or not), else 1,
//! - V: the valence electrons of the neutral free atom (main-group number),
//! - b: the number of bonds to heavy atoms, double and triple bonds counted
//!   twice and three times, aromatic bonds in a Kekule structure.
//!
//! Atoms that are equivalent by symmetry are counted once per pair: an atom
//! in a class of one counts fully, an atom in a larger class counts half
//! (a class of n atoms contributes n/2 times the term of one of them).
//!
//! The implementation follows the definitions of the reference code of the
//! Boskovic group (`BottcherComplexity.py` and its README,
//! https://github.com/boskovicgroup/bottchercomplexity, BSD 3-clause), and
//! is checked against the values of the paper's supplementary tables as
//! quoted in that repository. It differs from it on purpose where the
//! reference depends on the atom order or on the RDKit version; see
//! `docs/other-tools-differences.md`:
//!
//! - symmetry classes and "different substituents" come from zchem's atom
//!   classes (constitution only), not from the legacy `_CIPRank`, from
//!   element symbol lists ordered by atom index, or from the stereo marks,
//!   so the value does not depend on the order of the atoms;
//! - b uses Kekule bond orders for every aromatic atom, not +3 for aromatic
//!   carbon and +2 for aromatic nitrogen;
//! - s counts unspecified stereocentres too (the paper's "possible
//!   isomerizations"), the reference counts those with a `_CIPCode` only.
//!   The centres are those of RDKit's new stereo perception
//!   (`potential_stereo`), which includes ring centres that are
//!   stereogenic only in pairs (cis/trans-1,4-disubstituted cyclohexanes).
//!
//! The score is undefined (null) for a molecule with an atom without heavy
//! neighbours (methane, an ion) or with an element outside the main groups
//! (V is 0).

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const canon = @import("canon.zig");
const relevant_cycles = @import("relevant_cycles.zig");
const potential_stereo = @import("potential_stereo.zig");
const kekulize_mod = @import("kekulize.zig");

const Mol = mol_mod.Mol;

/// Valence electrons of the neutral free atom for the main-group elements
/// (helium counts 8 and hydrogen 1, as in the reference); 0 for the
/// transition metals, lanthanides and actinides.
pub fn valenceElectrons(atomic_num: u8) u8 {
    return switch (atomic_num) {
        1, 3, 11, 19, 37, 55, 87 => 1,
        4, 12, 20, 38, 56, 88 => 2,
        5, 13, 31, 49, 81, 113 => 3,
        6, 14, 32, 50, 82, 114 => 4,
        7, 15, 33, 51, 83, 115 => 5,
        8, 16, 34, 52, 84, 116 => 6,
        9, 17, 35, 53, 85, 117 => 7,
        2, 10, 18, 36, 54, 86, 118 => 8,
        else => 0,
    };
}

/// The complexity of a sanitized molecule; null when it is undefined (see
/// the module comment) or the molecule has no heavy atoms.
pub fn complexity(allocator: Allocator, mol: *Mol) Allocator.Error!?f64 {
    const n = mol.numAtoms();
    if (n == 0) return null;
    const info = try mol.ringInfo();
    const class = try canon.rankAtoms(allocator, mol, info, .{ .stereo = false, .break_ties = false });
    defer allocator.free(class);

    // Atoms per class, heavy atoms only.
    const class_size = try allocator.alloc(u32, n);
    defer allocator.free(class_size);
    @memset(class_size, 0);
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num > 1) class_size[class[i]] += 1;
    }

    // Possible and assigned stereocentres as RDKit's new perception finds
    // them: also centres that are stereogenic only together with another
    // ring atom (the 1,4 carbons of a cyclohexane).
    const centers = try allocator.alloc(bool, n);
    defer allocator.free(centers);
    {
        var set = try relevant_cycles.ofMol(allocator, mol);
        defer set.deinit();
        const marked = try allocator.alloc(bool, mol.numBonds());
        defer allocator.free(marked);
        for (marked, mol.bonds.items) |*m, b| m.* = b.stereo != .none;
        // Without RDKit's non-tetrahedral candidates (every `[SiH3]`).
        try potential_stereo.tetrahedralAtomsWith(allocator, mol, &set, marked, .{ .allow_nontetrahedral = false }, centers);
    }

    var kek = try mol.clone(allocator);
    defer kek.deinit();
    {
        const kinfo = try kek.ringInfo();
        kekulize_mod.kekulize(allocator, &kek, kinfo) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        };
    }

    // Distinct classes and element-and-isotope keys of an atom's heavy
    // neighbours, as many as there are.
    var neighbour_classes: std.ArrayList(u32) = .empty;
    defer neighbour_classes.deinit(allocator);
    var keys: std.ArrayList(u32) = .empty;
    defer keys.deinit(allocator);

    var total: f64 = 0;
    var any = false;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num <= 1) continue;
        const atom: mol_mod.AtomIdx = @intCast(i);

        var bond_index: u32 = 0;
        var n_heavy: usize = 0;
        neighbour_classes.clearRetainingCapacity();
        keys.clearRetainingCapacity();
        for (kek.bondsOf(atom)) |bi| {
            const b = kek.bonds.items[bi];
            const o = b.other(atom);
            const other = mol.atoms.items[o];
            if (other.atomic_num <= 1) continue;
            n_heavy += 1;
            bond_index += switch (b.order) {
                .single, .aromatic => 1,
                .double => 2,
                .triple => 3,
                .quadruple => 4,
                .zero, .dative => 0,
            };
            const c = class[o];
            if (std.mem.indexOfScalar(u32, neighbour_classes.items, c) == null) {
                try neighbour_classes.append(allocator, c);
            }
            const key = @as(u32, other.atomic_num) << 16 | other.isotope;
            if (std.mem.indexOfScalar(u32, keys.items, key) == null) {
                try keys.append(allocator, key);
            }
        }
        const n_classes = neighbour_classes.items.len;
        const n_keys = keys.items.len;
        const v = valenceElectrons(a.atomic_num);
        if (n_heavy == 0 or v == 0 or bond_index == 0) return null;

        const own_key = @as(u32, a.atomic_num) << 16 | a.isotope;
        const e: u32 = @intCast(n_keys + @intFromBool(std.mem.indexOfScalar(u32, keys.items, own_key) == null));
        const s: u32 = if (centers[i]) 2 else 1;
        const term = @as(f64, @floatFromInt(n_classes * e * s)) *
            libm.log2(@as(f64, @floatFromInt(@as(u32, v) * bond_index)));
        total += if (class_size[class[i]] == 1) term else term / 2;
        any = true;
    }
    return if (any) total else null;
}

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

// Values of the supplementary tables of the paper, as listed in the test
// cases of the reference repository's notebook (two decimals).
const paper = [_]struct { smi: []const u8, value: f64 }{
    .{ .smi = "c1ccccc1", .value = 10.75 },
    .{ .smi = "CC1=CC=CC=C1", .value = 27.92 },
    .{ .smi = "C1=CC=C(C=C1)Br", .value = 39.54 },
    .{ .smi = "C1=CC=C(C(=C1)Br)Br", .value = 43.95 },
    .{ .smi = "C1=CC(=CC=C1Br)Br", .value = 35.95 },
    .{ .smi = "CC1=CC=C(C=C1)C", .value = 24.34 },
    .{ .smi = "CC(C)CC", .value = 17.17 },
    .{ .smi = "CCCCC", .value = 11.0 },
    .{ .smi = "CC(C)(C)C", .value = 8.0 },
    .{ .smi = "C1CCCC1", .value = 7.5 },
    .{ .smi = "CC", .value = 2.0 },
    .{ .smi = "CCC", .value = 5.0 },
    .{ .smi = "CCCC", .value = 8.0 },
    .{ .smi = "CC(C)C", .value = 6.58 },
    .{ .smi = "CCCCCC", .value = 14.0 },
    .{ .smi = "CC=C", .value = 12.17 },
    .{ .smi = "C=CCC", .value = 18.17 },
    .{ .smi = "CO", .value = 9.17 },
    .{ .smi = "CCO", .value = 19.17 },
    .{ .smi = "CC(=O)C", .value = 25.17 },
    .{ .smi = "CC=O", .value = 23.51 },
    .{ .smi = "CCC=O", .value = 29.51 },
    .{ .smi = "COC", .value = 11.17 },
    .{ .smi = "C#C", .value = 3.58 },
    .{ .smi = "CCCC(=O)O", .value = 50.34 },
    .{ .smi = "C1=CNC=C1", .value = 28.15 },
    .{ .smi = "[SiH3][SiH3]", .value = 2.0 },
    .{ .smi = "CC(C)CCC", .value = 23.17 },
    .{ .smi = "CC(C)(C)CC", .value = 19.0 },
};

test "values of the paper's tables" {
    for (paper) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case.smi});
        var m = try parseSmiles(testing.allocator, case.smi, .{});
        defer m.deinit();
        const c = (try complexity(testing.allocator, &m)).?;
        try testing.expectApproxEqAbs(case.value, c, 0.006);
    }
}

test "undefined cases" {
    for ([_][]const u8{ "C", "[Na+]", "[Fe]O", "O" }) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        try testing.expectEqual(@as(?f64, null), try complexity(testing.allocator, &m));
    }
}

test "more than sixteen heavy neighbours are counted" {
    // A carbon read leniently with 16 kinds of neighbour, the first one
    // twice, and with 17 kinds: each atom's distinct neighbours are counted
    // however many there are.
    const smis = [_][]const u8{
        "C(F)(F)(Cl)(Br)(I)(O)(N)(S)(P)(B)([Si])([Se])(OC)(NC)(CC)(SC)(PC)",
        "C(F)(Cl)(Br)(I)(O)(N)(S)(P)(B)([Si])([Se])(OC)(NC)(CC)(SC)(PC)(BC)",
    };
    for (smis) |smi| {
        var m = try parseSmiles(testing.allocator, smi, .{ .lenient = true });
        defer m.deinit();
        const c = (try complexity(testing.allocator, &m)).?;
        try testing.expect(std.math.isFinite(c) and c > 0);
    }
}

test "atom order does not matter" {
    const pairs = [_][2][]const u8{
        .{ "CC(C)C(C)CC", "CCC(C)C(C)C" },
        .{ "C[C@H](N)C(=O)O", "OC(=O)[C@@H](C)N" },
        .{ "Cc1ccc(O)cc1", "Oc1ccc(C)cc1" },
        .{ "c1ccc2[nH]ccc2c1", "c1cc2cc[nH]c2cc1" },
    };
    for (pairs) |pair| {
        var a = try parseSmiles(testing.allocator, pair[0], .{});
        defer a.deinit();
        var b = try parseSmiles(testing.allocator, pair[1], .{});
        defer b.deinit();
        const ca = (try complexity(testing.allocator, &a)).?;
        const cb = (try complexity(testing.allocator, &b)).?;
        try testing.expectApproxEqAbs(ca, cb, 1e-9);
    }
}

test "an unspecified stereocentre counts as one" {
    var plain = try parseSmiles(testing.allocator, "CC(N)C(=O)O", .{});
    defer plain.deinit();
    var marked = try parseSmiles(testing.allocator, "C[C@H](N)C(=O)O", .{});
    defer marked.deinit();
    try testing.expectApproxEqAbs(
        (try complexity(testing.allocator, &plain)).?,
        (try complexity(testing.allocator, &marked)).?,
        1e-9,
    );
}
