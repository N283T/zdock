//! Every implemented descriptor against mordred on a few molecules.
//!
//! `testdata/mordred_reference.tsv` holds mordredcommunity's values
//! (`scripts/compare_mordred.py --write-reference`): a header with the
//! descriptor names, then one row per SMILES, an empty cell for a missing
//! value. Each row is compared over the names zchem implements, with the
//! tolerance of the comparison script.

const std = @import("std");
const mordred = @import("../mordred.zig");
const parseSmiles = @import("../root.zig").parseSmiles;
const sdf = @import("../sdf.zig");

const reference = @embedFile("testdata/mordred_reference.tsv");

test "mordred reference values" {
    const gpa = std.testing.allocator;
    var calc = try mordred.Calculator.init(gpa);
    defer calc.deinit();

    var lines = std.mem.splitScalar(u8, reference, '\n');
    const header = lines.next().?;
    var columns: std.ArrayList(?usize) = .empty;
    defer columns.deinit(gpa);
    var head = std.mem.splitScalar(u8, header, '\t');
    _ = head.next();
    var implemented: usize = 0;
    var last: ?usize = null;
    while (head.next()) |name| {
        const idx = mordred.indexOf(name);
        if (idx) |i| {
            implemented += 1;
            // zchem's order is mordred's.
            if (last) |l| try std.testing.expect(i > l);
            last = i;
        }
        try columns.append(gpa, idx);
    }
    try std.testing.expectEqual(mordred.names.len, implemented);

    var failures: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cells = std.mem.splitScalar(u8, line, '\t');
        const smiles = cells.next().?;
        var mol = try parseSmiles(gpa, smiles, .{});
        defer mol.deinit();
        const values = try calc.calcAll(gpa, &mol);
        defer gpa.free(values);
        for (columns.items) |col| {
            const cell = cells.next().?;
            const idx = col orelse continue;
            const got = values[idx].get();
            const ok = if (cell.len == 0) got == null else blk: {
                const want = try std.fmt.parseFloat(f64, cell);
                const g = got orelse break :blk false;
                if (std.math.isInf(want)) break :blk g == want;
                break :blk @abs(g - want) <= 1e-9 + 1e-6 * @abs(want);
            };
            if (!ok) {
                failures += 1;
                std.debug.print("{s}: {s} zchem {?d} mordred '{s}'\n", .{ smiles, mordred.names[idx], got, cell });
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failures);
}

const reference_3d = @embedFile("testdata/mordred_reference_3d.tsv");
const reference_sdf = @embedFile("testdata/reference3d.sdf");

fn agrees(got: ?f64, cell: []const u8) !bool {
    if (cell.len == 0) return got == null;
    const want = try std.fmt.parseFloat(f64, cell);
    const g = got orelse return false;
    if (std.math.isInf(want)) return g == want;
    return @abs(g - want) <= 1e-9 + 1e-6 * @abs(want);
}

// `testdata/reference3d.sdf` holds the molecules of `reference.smi` as RDKit
// embeds them with hydrogens; `testdata/mordred_reference_3d.tsv` the values
// of all 1,826 descriptors (`ignore_3D=False`) mordred computes on the
// records read with their hydrogens (`scripts/compare_mordred_3d.py
// --write-reference`).
test "mordred 3D reference values" {
    const gpa = std.testing.allocator;
    var calc = try mordred.Calculator.init(gpa);
    defer calc.deinit();

    var lines = std.mem.splitScalar(u8, reference_3d, '\n');
    var columns: std.ArrayList(usize) = .empty;
    defer columns.deinit(gpa);
    var head = std.mem.splitScalar(u8, lines.next().?, '\t');
    _ = head.next();
    while (head.next()) |name| try columns.append(gpa, mordred.indexOf3D(name) orelse return error.UnknownName);
    // Every name, in mordred's order.
    try std.testing.expectEqual(mordred.names_3d.len, columns.items.len);
    for (columns.items, 0..) |c, i| try std.testing.expectEqual(i, c);

    var input = std.Io.Reader.fixed(reference_sdf);
    var reader = sdf.Reader.init(gpa, &input, .{ .remove_hs = false });
    defer reader.deinit();
    var failures: usize = 0;
    var records: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var record = (try reader.next()).?;
        defer record.deinit();
        records += 1;
        var cells = std.mem.splitScalar(u8, line, '\t');
        try std.testing.expectEqualStrings(cells.next().?, record.name);
        const values = try calc.calcAll3D(gpa, &record.mol);
        defer gpa.free(values);
        for (values, mordred.names_3d) |v, name| {
            const cell = cells.next().?;
            if (!try agrees(v.get(), cell)) {
                failures += 1;
                std.debug.print("{s}: {s} zchem {?d} mordred '{s}'\n", .{ record.name, name, v.get(), cell });
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 8), records);
    try std.testing.expectEqual(@as(usize, 0), failures);
}

test "3D descriptors without coordinates" {
    const gpa = std.testing.allocator;
    var calc = try mordred.Calculator.init(gpa);
    defer calc.deinit();
    var mol = try parseSmiles(gpa, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer mol.deinit();
    const v2 = try calc.calcAll(gpa, &mol);
    defer gpa.free(v2);
    const v3 = try calc.calcAll3D(gpa, &mol);
    defer gpa.free(v3);
    try std.testing.expectEqual(@as(usize, 1826), mordred.names_3d.len);
    var three_d: usize = 0;
    for (mordred.names_3d, v3) |name, v| {
        if (mordred.indexOf(name)) |i| {
            // The 2D descriptors are those of `calc`.
            try std.testing.expectEqual(v2[i].get(), v.get());
        } else {
            three_d += 1;
            try std.testing.expectEqual(mordred.Value{ .missing = .missing_3d_coordinate }, v);
        }
    }
    try std.testing.expectEqual(@as(usize, 213), three_d);
}
