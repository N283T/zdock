//! End-to-end tests of the SMILES round trip.

const std = @import("std");
const testing = std.testing;
const zchem = @import("root.zig");

fn canon(smiles: []const u8) ![]u8 {
    var m = try zchem.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return zchem.writeSmiles(testing.allocator, &m, .{});
}

fn expectCanon(expected: []const u8, smiles: []const u8) !void {
    const got = try canon(smiles);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(expected, got);
}

/// All inputs must give the same canonical SMILES.
fn expectSame(inputs: []const []const u8) !void {
    const first = try canon(inputs[0]);
    defer testing.allocator.free(first);
    for (inputs[1..]) |smi| {
        const got = try canon(smi);
        defer testing.allocator.free(got);
        testing.expectEqualStrings(first, got) catch |err| {
            std.debug.print("inputs: {s} vs {s}\n", .{ inputs[0], smi });
            return err;
        };
    }
    // Canonical output must be a fixed point.
    const again = try canon(first);
    defer testing.allocator.free(again);
    try testing.expectEqualStrings(first, again);
}

test "simple molecules" {
    try expectCanon("CCO", "OCC");
    try expectCanon("CCO", "C(O)C");
    try expectCanon("", "");
    try expectCanon("C", "[CH4]");
    try expectCanon("[Cl-].[Na+]", "[Na+].[Cl-]");
}

test "aromatic output" {
    try expectCanon("c1ccccc1", "C1=CC=CC=C1");
    try expectSame(&.{ "c1ccccc1O", "Oc1ccccc1", "C1=CC=CC=C1O", "OC1=CC=CC=C1" });
    try expectSame(&.{ "c1ccc2ccccc2c1", "C1=CC=C2C=CC=CC2=C1", "c1cccc2ccccc12" });
    try expectSame(&.{ "c1cc[nH]c1", "C1=CNC=C1", "[H]n1cccc1" });
}

test "brackets only where needed" {
    try expectCanon("[NH4+]", "[NH4+]");
    try expectCanon("[CH3]", "[CH3]");
    try expectCanon("[13CH4]", "[13CH4]");
    try expectCanon("C[N+]([O-])=O", "CN(=O)=O");
    try expectCanon("[Fe]", "[Fe]");
}

test "invariance under atom order" {
    try expectSame(&.{ "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O", "c1ccc(OC(C)=O)c(c1)C(O)=O" });
    try expectSame(&.{ "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "O=c1n(C)c(=O)c2n(C)cnc2n1C" });
    try expectSame(&.{ "C1CC1C1CCCCC1", "C1CCCCC1C1CC1", "C1(C2CC2)CCCCC1" });
}

test "tetrahedral stereo" {
    // L-alanine in several spellings.
    try expectSame(&.{ "N[C@@H](C)C(=O)O", "C[C@H](N)C(=O)O", "OC(=O)[C@H](C)N", "[H][C@](N)(C)C(=O)O", "N[C@@]([H])(C)C(O)=O" });
    // The enantiomer is different.
    const l = try canon("N[C@@H](C)C(=O)O");
    defer testing.allocator.free(l);
    const d = try canon("N[C@H](C)C(=O)O");
    defer testing.allocator.free(d);
    try testing.expect(!std.mem.eql(u8, l, d));
    // Not a stereocentre: the mark is dropped.
    try expectCanon("CC(C)O", "C[C@H](C)O");
}

test "stereo with ring closures" {
    try expectSame(&.{ "C[C@H]1CCCCO1", "O1CCCC[C@@H]1C", "C1CC[C@H](C)OC1" });
}

test "double bond stereo" {
    try expectSame(&.{ "F/C=C/F", "F\\C=C\\F", "C(\\F)=C/F", "[H]/C(F)=C(/[H])F" });
    try expectSame(&.{ "F/C=C\\F", "F\\C=C/F", "C(/F)=C/F" });
    const e = try canon("F/C=C/F");
    defer testing.allocator.free(e);
    const z = try canon("F/C=C\\F");
    defer testing.allocator.free(z);
    try testing.expect(!std.mem.eql(u8, e, z));
    // No geometry possible: marks are dropped.
    try expectCanon("C=CF", "C=C/F");
    try expectCanon("CC(C)=CF", "C/C(C)=C/F");
    try expectSame(&.{ "C/C=C/C=C/C", "C\\C=C\\C=C\\C", "C(/C=C/C)=C\\C" });
    // [18]annulene from a Kekule form: the bonds become aromatic and the
    // marks, which sat on one of two equivalent sets of bonds, go.
    try expectCanon("c1ccccccccccccccccc1", "C1=C/C=C\\C=C/C=C/C=C\\C=C/C=C/C=C\\C=C/1");
}

test "ring stereo" {
    // cis- and trans-1,4-dimethylcyclohexane: no centre has four different
    // neighbours, but the relative configuration is real.
    try expectSame(&.{ "C[C@H]1CC[C@@H](C)CC1", "C[C@@H]1CC[C@H](C)CC1", "[C@H]1(C)CC[C@@H](C)CC1" });
    try expectSame(&.{ "C[C@H]1CC[C@H](C)CC1", "C[C@@H]1CC[C@@H](C)CC1" });
    const cis = try canon("C[C@H]1CC[C@@H](C)CC1");
    defer testing.allocator.free(cis);
    const trans = try canon("C[C@H]1CC[C@H](C)CC1");
    defer testing.allocator.free(trans);
    try testing.expect(!std.mem.eql(u8, cis, trans));
    // A single mark says nothing.
    try expectCanon("CC1CCC(C)CC1", "C[C@H]1CCC(C)CC1");
    try expectCanon("CC1CCCCC1", "C[C@H]1CCCCC1");
}

test "ring marks that only matter together are kept" {
    // r-1,c-3,t-5-cyclohexanetriol: inverting one of the two cis centres
    // gives the same molecule, but the marks still tell it from all-cis.
    const mixed = try canon("O[C@H]1C[C@@H](O)C[C@H](O)C1");
    defer testing.allocator.free(mixed);
    const all_cis = try canon("O[C@H]1C[C@@H](O)C[C@@H](O)C1");
    defer testing.allocator.free(all_cis);
    try testing.expect(!std.mem.eql(u8, mixed, all_cis));
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, mixed, "[C@"));
    try expectSame(&.{ "O[C@H]1C[C@@H](O)C[C@H](O)C1", "O[C@@H]1C[C@@H](O)C[C@H](O)C1", "O[C@H]1C[C@H](O)C[C@@H](O)C1" });
    try expectSame(&.{ "C[C@H]1[C@H](C)[C@H]1C", "C[C@@H]1[C@H](C)[C@H]1C" });
}

test "dependent ring centres" {
    // 1,2,4-trimethylcyclopentane: C4 is a stereocentre only when the
    // methyls on C1 and C2 are cis.
    try expectSame(&.{ "C[C@H]1[C@@H](C[C@@H](C1)C)C", "CC1C[C@@H](C)[C@H](C)C1" });
}

test "spiro stereo" {
    // 2,6-dichlorospiro[3.3]heptane is axially chiral although the four
    // neighbours of the spiro atom are equivalent.
    const a = try canon("Cl[C@H]1C[C@]2(C1)C[C@H](C2)Cl");
    defer testing.allocator.free(a);
    const b = try canon("Cl[C@H]1C[C@@]2(C1)C[C@H](C2)Cl");
    defer testing.allocator.free(b);
    try testing.expect(!std.mem.eql(u8, a, b));
    try testing.expect(std.mem.indexOfScalar(u8, a, '@') != null);
    // Inverting two of the three marks describes the same molecule.
    try expectSame(&.{ "Cl[C@H]1C[C@]2(C1)C[C@H](C2)Cl", "Cl[C@@H]1C[C@@]2(C1)C[C@H](C2)Cl", "Cl[C@@H]1C[C@]2(C1)C[C@@H](C2)Cl" });
    // Without substituents there is nothing to tell apart.
    try expectCanon("C1CC2(C1)CCC2", "C1C[C@]2(C1)CCC2");
}

test "cage atoms are not stereocentres" {
    try expectCanon("C1C2CC3CC1CC(C2)C3", "C1[C@H]2C[C@H]3C[C@@H]1C[C@@H](C2)C3");
}

test "a charge delocalized over equivalent aromatic atoms makes no stereocentre" {
    // The ring carbon of a pyrazolo[1,2-a][1,2,4]triazolium (biapenem's side
    // chain, CCD 7023 of the molhash test): its two arms differ only in which
    // nitrogen the charge was written on, which the Kekule form decides.
    // Either mark, either charge position, any atom order: one molecule.
    try expectSame(&.{
        "CC(C)SC1Cn2cnc[n+]2C1",
        "CC(C)S[C@@H]1Cn2cnc[n+]2C1",
        "CC(C)S[C@H]1Cn2cnc[n+]2C1",
        "CC(C)S[C@@H]1C[n+]2cncn2C1",
        "CC(C)S[C@H]1C[n+]2cncn2C1",
        "C1[n+]2n(cnc2)C[C@@H]1SC(C)C",
    });
    try expectCanon("CC(C)SC1Cn2cnc[n+]2C1", "CC(C)S[C@@H]1Cn2cnc[n+]2C1");
    // The CCD molecule in the atom orders that gave two canonical forms.
    try expectSame(&.{
        "C[C@@H]1[C@@H](NC(=C1S[C@@H]2Cn3cnc[n+]3C2)C(=O)[O-])[C@H](C=O)[C@@H](C)O",
        "[C@H](C=O)([C@H]1[C@H](C(=C(N1)C(=O)[O-])SC1C[n+]2n(cnc2)C1)C)[C@H](O)C",
        "C1(=C(N[C@@H]([C@H](C=O)[C@H](O)C)[C@H]1C)C([O-])=O)SC1C[n+]2n(cnc2)C1",
    });
    // A charge in another aromatic system still tells arms apart.
    try expectCanon("C[C@H](Cc1ccccn1)Cc1cccc[n+]1C", "C[C@@H](Cc1cccc[n+]1C)Cc1ccccn1");
}

test "shuffled output reads back as the same molecule" {
    const inputs = [_][]const u8{
        "CC(=O)Oc1ccccc1C(=O)O",
        "C[C@H]1CC[C@@H](C)CC1",
        "N[C@@H](Cc1ccccc1)C(=O)N[C@@H](C)C(=O)O",
        "C/C=C/C=C\\C(=O)O",
        "Cl[C@H]1[C@@H]([C@H]([C@@H]([C@@H]([C@H]1Cl)Cl)Cl)Cl)Cl",
        "C[P@H]C[P@@H]CS(=O)(=O)[O-]",
        "C1[C@@]2(CC[C@]13CCCC3)C[C@@]4(CC2)CCCC4",
        "CC[C@@H]1CC/C(/CC1)=C\\2/CC[C@H](CC2)CC",
    };
    try expectShuffleStable(&inputs);
}

/// Every input, written in shuffled atom orders, must read back as the
/// canonical SMILES of the input.
fn expectShuffleStable(inputs: []const []const u8) !void {
    for (inputs) |smi| {
        var m = try zchem.parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        const reference = try zchem.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(reference);
        for (0..20) |seed| {
            const shuffled = try zchem.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
            defer testing.allocator.free(shuffled);
            const back = canon(shuffled) catch |err| {
                std.debug.print("input {s}, shuffled {s}\n", .{ smi, shuffled });
                return err;
            };
            defer testing.allocator.free(back);
            testing.expectEqualStrings(reference, back) catch |err| {
                std.debug.print("input {s}, shuffled {s}\n", .{ smi, shuffled });
                return err;
            };
        }
    }
}

test "dummy atoms in aromatic rings: one molecule, one canonical form" {
    // Each of these came back different, or not at all, from some atom order.
    const inputs = [_][]const u8{
        // A dummy next to an aromatic atom is read like an aromatic atom, so
        // the carbon between two of them has one hydrogen however the ring
        // is written.
        "*1c*ccc1",
        "*1cnccc1c2*nc*2",
        "c1*n*c2c1c(n*2)Br",
        "*1cc(**c1n2cncn2)O",
        "c1cs*2*1c(n*c2Cl)N",
        "*1cc*2*(c1)cc(cn2)N",
        "c1c*c2*(c1)c*c(n2)N",
        "c1c*2cnc3*(c2n1)nc*3",
        "C#CCCCCn1cn*2*1nc*c2N",
        // Which dummy of several gets the double bond is not part of the
        // molecule.
        "CNCc1cccc(c1)c2*cc*2",
        "c1ccc2*c3ccccc3*c2c1",
        "c1ccc2c(c1)**c1ccccc12",
        // Nor is it when the bond is on a dummy with another multiple bond.
        "C*1*=C*(=*)O1",
        "O=*1C=**=CN1",
        "*1=C*(=O)N*1=O",
        "NC*1=C*(=*)**1",
        // A single bond between a dummy and an aromatic atom in a ring that
        // is not aromatic is written out.
        "c1ccc2c(c1)*CC2",
        "c1ccccc*1",
        "CC1=C(C(=O)N(C=C1)c2*c%93c3c(NCC3(C)C)[n+]2)c4ccc5nc(N%93)ncc5c4",
    };
    try expectShuffleStable(&inputs);

    // The same molecule from different atom orders and Kekule structures.
    try expectSame(&.{ "*1c*ccc1", "c1cc*c*1", "C1=*C=CC=*1", "*1=C*=CC=C1", "C1(=*C=CC=*1)" });
    try expectSame(&.{ "*1cnccc1c2*nc*2", "c1(*nc*1)c1ccnc*1", "n1c*c(c2ccnc*2)*1" });
    try expectSame(&.{ "c1cc**c1", "C1=CC=C*=*1", "C1=CC=C**1", "*1:*cccc1" });
    try expectSame(&.{ "c1ccc2*c3ccccc3*c2c1", "*1c2ccccc2*c2c1cccc2" });
    try expectSame(&.{ "*c1ccccc1", "c1ccc(*)cc1", "*C1=CC=CC=C1" });

    try expectCanon("*1c*ccc1", "c1cc*c*1");
    try expectCanon("*1ccccc1", "C1=*C=CC=C1");
    try expectCanon("*1cccc1", "C1=CC=C*1");
    try expectCanon("*c1ccccc1", "c1ccccc1*");
    try expectCanon("*-1CCc2ccccc12", "c1ccc2c(c1)*CC2");
    try expectCanon("*1C=CC=CC=C1", "c1ccccc*1");
    // A dummy that has a double bond in every Kekule structure gives one
    // electron: the lactam ring is not part of an aromatic system.
    try expectCanon("O=C1Nc2cccc3ccc*1c23", "c1cc2cccc3c2*(c1)C(=O)N3");
}

test "lone pair centres" {
    try expectSame(&.{ "C[P@@](C=1C=CC=CC1)CCC", "[P@](C)(CCC)c1ccccc1" });
    try expectSame(&.{ "C1CS[S@@](=O)O1", "[S@@]1(SCCO1)=O" });
}

test "SMILES written by RDKit read with its dialect" {
    // RDKit writes the first string for the molecule that zchem (and
    // OpenSMILES) write as the second; the option reads it that way.
    const Case = struct { rdkit: []const u8, open: []const u8 };
    const cases = [_]Case{
        .{ .rdkit = "C[C@H]1CC[S@+](C)C1", .open = "C[C@H]1CC[S@+](C)C1" },
        .{ .rdkit = "C[S@+]1CC[C@H](C)C1", .open = "C[S@@+]1CC[C@H](C)C1" },
        .{ .rdkit = "C[C@@H]1CCC[P@@](c2ccccc2)C1", .open = "C[C@@H]1CCC[P@@](c2ccccc2)C1" },
        .{ .rdkit = "c1ccc([P@@]2CCC[C@@H](C)C2)cc1", .open = "c1ccc([P@]2CCC[C@@H](C)C2)cc1" },
        .{ .rdkit = "C[P@H+]1CC[C@H](C)C1", .open = "C[P@H+]1CC[C@H](C)C1" },
        .{ .rdkit = "C[S@]1(=O)CC[C@H](C)C1", .open = "C[S@]1(=O)CC[C@H](C)C1" },
    };
    for (cases) |c| {
        var m = try zchem.parseSmiles(testing.allocator, c.rdkit, .{ .smiles_dialect = .rdkit });
        defer m.deinit();
        const got = try zchem.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(got);
        const expected = try canon(c.open);
        defer testing.allocator.free(expected);
        testing.expectEqualStrings(expected, got) catch |err| {
            std.debug.print("input: {s}\n", .{c.rdkit});
            return err;
        };
        // The output carries no digit on such a centre, so it reads the
        // same in either dialect.
        var again = try zchem.parseSmiles(testing.allocator, got, .{ .smiles_dialect = .rdkit });
        defer again.deinit();
        const twice = try zchem.writeSmiles(testing.allocator, &again, .{});
        defer testing.allocator.free(twice);
        try testing.expectEqualStrings(got, twice);
    }
}

test "zero-order bonds round-trip" {
    // Built from tables: no reader other than SMILES produces one.
    const atoms = [_]zchem.AtomSpec{
        .{ .atomic_num = 11, .formal_charge = 1 }, .{ .atomic_num = 8, .formal_charge = -1 },
        .{ .atomic_num = 6 },                      .{ .atomic_num = 8 },
        .{ .atomic_num = 6 },
    };
    const bonds = [_]zchem.BondSpec{
        .{ .begin = 0, .end = 1, .order = .zero },   .{ .begin = 1, .end = 2 },
        .{ .begin = 2, .end = 3, .order = .double }, .{ .begin = 2, .end = 4 },
        // Closes a cycle, so one zero-order bond may land on a digit.
        .{ .begin = 0, .end = 3, .order = .zero },
    };
    var built = try zchem.buildMol(testing.allocator, &atoms, &bonds, .{});
    defer built.deinit();
    const first = try zchem.writeSmiles(testing.allocator, &built, .{});
    defer testing.allocator.free(first);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, first, "~"));

    for (0..8) |seed| {
        const shuffled = try zchem.writeSmiles(testing.allocator, &built, .{ .shuffle_seed = seed + 1 });
        defer testing.allocator.free(shuffled);
        var m = try zchem.parseSmiles(testing.allocator, shuffled, .{});
        defer m.deinit();
        var zero: usize = 0;
        for (m.bonds.items) |b| zero += @intFromBool(b.order == .zero);
        try testing.expectEqual(@as(usize, 2), zero);
        // The hydrogen counts are those of the covalent bonds alone.
        for (m.atoms.items) |a| {
            if (a.atomic_num == 8 or a.atomic_num == 11) try testing.expectEqual(@as(u8, 0), a.totalHs());
        }
        const again = try zchem.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(again);
        testing.expectEqualStrings(first, again) catch |err| {
            std.debug.print("shuffled: {s}\n", .{shuffled});
            return err;
        };
    }
    try expectCanon("[Na+]~[Cl-]", "[Cl-]~[Na+]");
}

test "reading zchem output again changes nothing" {
    // Each of these once came back different on the second pass.
    const inputs = [_][]const u8{
        "COI(=O)O",
        "C[S-]([Au]Cl)[Au]Cl",
        "c1ccc#cc1",
        "CN(=O)=O",
        "OCl(=O)(=O)=O",
    };
    for (inputs) |smi| {
        const once = try canon(smi);
        defer testing.allocator.free(once);
        const twice = try canon(once);
        defer testing.allocator.free(twice);
        try testing.expectEqualStrings(once, twice);
    }
}

test "CCD sample: canonical form is stable and order independent" {
    // `component<TAB>input SMILES<TAB>canonical SMILES`, a spread of the wwPDB
    // Chemical Component Dictionary chosen for stereo, metals, charges and
    // ring systems. The canonical column pins zchem's output: when a change
    // alters it on purpose, regenerate the file with
    // `scripts/update_golden.py` and review the diff.
    const data = @embedFile("testdata/ccd_sample.tsv");
    // Leak checking is covered by the smaller tests; the checking allocator
    // is far too slow for a thousand molecules.
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var lines = std.mem.splitScalar(u8, data, '\n');
    var n: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const id = fields.next().?;
        const input = fields.next().?;
        const expected = fields.next().?;
        n += 1;
        _ = arena.reset(.retain_capacity);

        var m = try zchem.parseSmiles(allocator, input, .{});
        const got = try zchem.writeSmiles(allocator, &m, .{});
        testing.expectEqualStrings(expected, got) catch |err| {
            std.debug.print("component {s}: {s}\n", .{ id, input });
            return err;
        };

        for (0..2) |seed| {
            const shuffled = try zchem.writeSmiles(allocator, &m, .{ .shuffle_seed = seed });
            var again = try zchem.parseSmiles(allocator, shuffled, .{});
            const back = try zchem.writeSmiles(allocator, &again, .{});
            testing.expectEqualStrings(expected, back) catch |err| {
                std.debug.print("component {s}: {s} shuffled to {s}\n", .{ id, input, shuffled });
                return err;
            };
        }
    }
    try testing.expect(n > 900);
}

test "unspecified double bonds stay unspecified" {
    // Outer bonds specified, the central one not: no spelling may fix it.
    const inputs = [_][]const u8{
        "C/C=C(/C(=O)O)C=CC(/C(=O)O)=C/C",
        "C/C=C(/[H])C=CC(/[H])=C/C",
        "C/C=C(/C#N)C(C)=C(F)C(/C#N)=C/C",
    };
    for (inputs) |smi| {
        var m = try zchem.parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        var n_stereo: usize = 0;
        for (m.bonds.items) |b| n_stereo += @intFromBool(b.stereo != .none);
        try testing.expectEqual(@as(usize, 2), n_stereo);
        const reference = try zchem.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(reference);
        for (0..30) |seed| {
            const shuffled = try zchem.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
            defer testing.allocator.free(shuffled);
            var again = try zchem.parseSmiles(testing.allocator, shuffled, .{});
            defer again.deinit();
            var n_again: usize = 0;
            for (again.bonds.items) |b| n_again += @intFromBool(b.stereo != .none);
            testing.expectEqual(@as(usize, 2), n_again) catch |err| {
                std.debug.print("{s} shuffled to {s}\n", .{ smi, shuffled });
                return err;
            };
            const back = try zchem.writeSmiles(testing.allocator, &again, .{});
            defer testing.allocator.free(back);
            try testing.expectEqualStrings(reference, back);
        }
    }
}

test "conjugated ring with an odd number of trans bonds" {
    // Marks on ring bonds alone cannot express this; a hydrogen is written
    // out to carry one.
    const smi = "C1(/[H])=C(/[H])C(/[H])=C(/[H])C(/[H])=C(/[H])C(/[H])=C(\\[H])1";
    var m = try zchem.parseSmiles(testing.allocator, smi, .{});
    defer m.deinit();
    const reference = try zchem.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(reference);
    for (0..30) |seed| {
        const shuffled = try zchem.writeSmiles(testing.allocator, &m, .{ .shuffle_seed = seed });
        defer testing.allocator.free(shuffled);
        const back = try canon(shuffled);
        defer testing.allocator.free(back);
        testing.expectEqualStrings(reference, back) catch |err| {
            std.debug.print("shuffled to {s}\n", .{shuffled});
            return err;
        };
    }
}

test "errors" {
    try testing.expectError(error.InvalidSmiles, canon("C1CC"));
    try testing.expectError(error.InvalidValence, canon("C(C)(C)(C)(C)C"));
    try testing.expectError(error.CannotKekulize, canon("c1cccc1"));
    var diag: zchem.Diagnostic = .{};
    try testing.expectError(error.InvalidSmiles, zchem.parseSmiles(testing.allocator, "CC(", .{ .diagnostic = &diag }));
    try testing.expect(diag.pos != null);
}

/// `unit` repeated `count` times between `head` and `tail`.
fn repeated(head: []const u8, unit: []const u8, count: usize, tail: []const u8) ![]u8 {
    const out = try testing.allocator.alloc(u8, head.len + unit.len * count + tail.len);
    @memcpy(out[0..head.len], head);
    for (0..count) |i| @memcpy(out[head.len + i * unit.len ..][0..unit.len], unit);
    @memcpy(out[out.len - tail.len ..], tail);
    return out;
}

test "large inputs take time in proportion to their size" {
    const allocator = testing.allocator;
    {
        // Kekulization: each search for a double bond partner must only
        // cost what it looks at, not the size of the whole input.
        const benzenes = try repeated("c1ccccc1", ".c1ccccc1", 499, "");
        defer allocator.free(benzenes);
        const got = try canon(benzenes);
        defer allocator.free(got);
        try testing.expectEqualStrings(benzenes, got);
    }
    {
        // Ranking: a chain is refined two atoms per round. Writer: every
        // double bond shares its direction marks with the next one.
        const polyene = try repeated("C", "/C=C", 1000, "/C");
        defer allocator.free(polyene);
        const got = try canon(polyene);
        defer allocator.free(got);
        try testing.expectEqualStrings(polyene, got);
    }
    {
        const peptide = try repeated("", "N[C@@H](C)C(=O)", 400, "O");
        defer allocator.free(peptide);
        const got = try canon(peptide);
        defer allocator.free(got);
        const again = try canon(got);
        defer allocator.free(again);
        try testing.expectEqualStrings(got, again);
        try testing.expectEqual(@as(usize, 400), std.mem.count(u8, got, "[C@"));
    }
}

test "many fragments with ring stereo" {
    // Each copy is settled on its own, so the result is that of one copy.
    const allocator = testing.allocator;
    const one = try canon("C[C@H]1CC[C@@H](C)CC1");
    defer allocator.free(one);
    const input = try repeated("C[C@H]1CC[C@@H](C)CC1", ".C[C@@H]1CC[C@H](C)CC1", 99, "");
    defer allocator.free(input);
    const got = try canon(input);
    defer allocator.free(got);
    var parts = std.mem.splitScalar(u8, got, '.');
    var n: usize = 0;
    while (parts.next()) |part| : (n += 1) try testing.expectEqualStrings(one, part);
    try testing.expectEqual(@as(usize, 100), n);
}

test "ring polyols: every stereoisomer keeps its own canonical form" {
    // All assignments of marks to the ring carbons of a cyclic polyol. The
    // number of stereoisomers is known (inositols: 9), and a mark may only
    // be dropped where both ways of putting it back give the molecule again.
    const allocator = testing.allocator;
    const expected = [_]struct { usize, usize }{ .{ 5, 4 }, .{ 6, 9 }, .{ 7, 10 }, .{ 8, 22 } };
    for (expected) |e| {
        const n = e[0];
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            seen.deinit(allocator);
        }
        for (0..@as(usize, 1) << @intCast(n)) |mask| {
            var smiles: std.ArrayList(u8) = .empty;
            defer smiles.deinit(allocator);
            for (0..n) |i| {
                const mark = if ((mask >> @intCast(i)) & 1 == 1) "[C@@H]" else "[C@H]";
                if (i == 0) {
                    try smiles.print(allocator, "O{s}1", .{mark});
                } else if (i == n - 1) {
                    try smiles.print(allocator, "{s}1O", .{mark});
                } else {
                    try smiles.print(allocator, "{s}(O)", .{mark});
                }
            }
            var m = try zchem.parseSmiles(allocator, smiles.items, .{});
            defer m.deinit();
            const canonical = try zchem.writeSmiles(allocator, &m, .{});
            var keep = false;
            defer if (!keep) allocator.free(canonical);

            var again = try zchem.parseSmiles(allocator, canonical, .{});
            defer again.deinit();
            const second = try zchem.writeSmiles(allocator, &again, .{});
            defer allocator.free(second);
            try testing.expectEqualStrings(canonical, second);

            const entry = try seen.getOrPut(allocator, canonical);
            keep = !entry.found_existing;
        }
        try testing.expectEqual(e[1], seen.count());
    }
}

fn lenientCanon(smiles: []const u8, warnings: ?*zchem.mol.AtomWarnings) ![]u8 {
    var m = try zchem.parseSmiles(testing.allocator, smiles, .{ .lenient = true });
    defer m.deinit();
    if (warnings) |w| w.* = m.warnings();
    return zchem.writeSmiles(testing.allocator, &m, .{});
}

test "lenient reading keeps what strict reading rejects" {
    const cases = [_]struct { []const u8, []const u8, zchem.mol.AtomWarnings }{
        // Five bonds on a carbon: as written, without hydrogens.
        .{ "CC(C)(C)(C)C", "CC(C)(C)(C)C", .{ .over_valence = true } },
        .{ "FN(F)(F)(F)F", "FN(F)(F)(F)F", .{ .over_valence = true } },
        // No Kekule structure: left aromatic.
        .{ "c1cccc1", "c1cccc1", .{ .not_kekulized = true } },
        .{ "c1ccnc1", "c1ccnc1", .{ .not_kekulized = true } },
        // Only the broken system stays as written; the benzene, here in its
        // Kekule form, is perceived as usual.
        .{ "C1=CC=CC=C1c1ccnc1", "c1cc(cn1)-c1ccccc1", .{ .not_kekulized = true } },
        // Aromatic outside a ring: aliphatic.
        .{ "cc", "CC", .{ .aromatic_outside_ring = true } },
        .{ "c1ccccc1o", "Oc1ccccc1", .{ .aromatic_outside_ring = true } },
        .{ "c1ccccc1c1CC1", "c1ccc(cc1)C1CC1", .{ .aromatic_outside_ring = true } },
        // Both at once.
        .{ "C(C)(C)(C)(C)c1cccc1", "CC(C)(C)(C)c1cccc1", .{ .over_valence = true, .not_kekulized = true } },
        // The other systems keep their hydrogens.
        .{ "C1=CNC=C1.c1cccc1", "c1cc[nH]c1.c1cccc1", .{ .not_kekulized = true } },
        .{ "c1cc[nH]c1.c1cccc1", "c1cc[nH]c1.c1cccc1", .{ .not_kekulized = true } },
    };
    for (cases) |case| {
        if (zchem.parseSmiles(testing.allocator, case[0], .{})) |strict| {
            var m = strict;
            m.deinit();
            std.debug.print("strict reading accepts {s}\n", .{case[0]});
            return error.TestUnexpectedResult;
        } else |_| {}
        var w: zchem.mol.AtomWarnings = .{};
        const got = try lenientCanon(case[0], &w);
        defer testing.allocator.free(got);
        testing.expectEqualStrings(case[1], got) catch |err| {
            std.debug.print("input: {s}\n", .{case[0]});
            return err;
        };
        try testing.expectEqual(case[2], w);
        // The output reads back, leniently, as the same molecule.
        var again_w: zchem.mol.AtomWarnings = .{};
        const again = try lenientCanon(got, &again_w);
        defer testing.allocator.free(again);
        try testing.expectEqualStrings(got, again);
        try testing.expectEqual(if (case[2].aromatic_outside_ring) zchem.mol.AtomWarnings{} else case[2], again_w);
    }
}

test "lenient reading marks the atoms it accepted" {
    var m = try zchem.parseSmiles(testing.allocator, "OC(C)(C)(C)(C)c1ccccc1-c1cccc1", .{ .lenient = true });
    defer m.deinit();
    for (m.atoms.items, 0..) |a, i| {
        try testing.expectEqual(i == 1, a.warnings.over_valence);
        try testing.expectEqual(i >= 12, a.warnings.not_kekulized);
        try testing.expectEqual(i >= 6, a.is_aromatic);
    }
    // The cyclopentadienyl carbons keep a hydrogen each, as written.
    try testing.expectEqual(@as(u8, 0), m.atoms.items[12].totalHs());
    try testing.expectEqual(@as(u8, 1), m.atoms.items[13].totalHs());
}

test "lenient reading changes nothing a strict one accepts" {
    const inputs = [_][]const u8{
        "CCO",              "c1ccccc1O",   "C[C@H](N)C(=O)O",
        "c1ccc2[nH]ccc2c1", "CN(=O)=O",    "[OH2][Ca+2]",
        "C/C=C/C",          "[Fe]1(C=C1)", "c1cc[n+](cc1)[O-]",
        "O=C1C=CC(=O)C=C1", "C1=CC=CC=C1", "[CH3][CH2]",
    };
    for (inputs) |smi| {
        var strict = try zchem.parseSmiles(testing.allocator, smi, .{});
        defer strict.deinit();
        var lenient = try zchem.parseSmiles(testing.allocator, smi, .{ .lenient = true });
        defer lenient.deinit();
        try testing.expect(!lenient.warnings().any());
        const a = try zchem.serialize.write(testing.allocator, &strict);
        defer testing.allocator.free(a);
        const b = try zchem.serialize.write(testing.allocator, &lenient);
        defer testing.allocator.free(b);
        try testing.expectEqualSlices(u8, a, b);
    }
}

test "lenient molecules do not depend on the atom order" {
    const groups = [_][]const []const u8{
        &.{ "c1ccccc1-c1cccc1", "c1cccc1-c1ccccc1", "c1ccc(cc1)-c1cccc1", "C1=CC=CC=C1c1cccc1", "c1ccccc1c1cccc1" },
        &.{ "C1=CNC=C1.c1cccc1", "c1cccc1.c1cc[nH]c1" },
        &.{ "c1ccccc1c1CC1", "c1ccccc1-c1CC1", "C1CC1c1ccccc1" },
        &.{ "CC(C)(C)(C)C", "C(C)(C)(C)(C)C", "C(C(C)(C)(C)C)" },
        &.{ "c1ccnc1CC(C)(C)(C)(C)", "C(C)(C)(C)(C)Cc1nccc1", "C(C(C)(C)(C)C)c1cccn1" },
    };
    for (groups) |inputs| {
        const first = try lenientCanon(inputs[0], null);
        defer testing.allocator.free(first);
        for (inputs[1..]) |smi| {
            const got = try lenientCanon(smi, null);
            defer testing.allocator.free(got);
            testing.expectEqualStrings(first, got) catch |err| {
                std.debug.print("inputs: {s} vs {s}\n", .{ inputs[0], smi });
                return err;
            };
        }
    }
}

test "lenient output reads back as itself" {
    // A dummy atom in a ring without a Kekule structure keeps its aromatic
    // bonds.
    const inputs = [_][]const u8{
        "c1c*c[CH]c1",
        "Cc1c[*]c[C@@H]c1",
        // A hydrogen the valence model would not supply stays written:
        // read back as `c`, the atom took a double bond in its place.
        "C[cH]1nC(=O)nc1C",
        "OC(=O)[cH]1CCCs1B",
        // The same atoms whether the hydrogen was written or implied.
        "[cH]1cccc1",
        // Aromatic atoms outside a ring: their nitro and N-oxide groups
        // are found once the atoms are read as aliphatic.
        "c1ccccc1n(=O)=O",
        "OC[nH](=O)c1ccccc1",
    };
    for (inputs) |smi| {
        errdefer std.debug.print("input: {s}\n", .{smi});
        var m = try zchem.parseSmiles(testing.allocator, smi, .{ .lenient = true });
        defer m.deinit();
        const first = try zchem.writeSmiles(testing.allocator, &m, .{ .cx = true });
        defer testing.allocator.free(first);
        var again = try zchem.parseSmiles(testing.allocator, first, .{ .lenient = true });
        defer again.deinit();
        const second = try zchem.writeSmiles(testing.allocator, &again, .{ .cx = true });
        defer testing.allocator.free(second);
        try testing.expectEqualStrings(first, second);
    }
    const same = [_][2][]const u8{
        .{ "[cH]1cccc1", "c1cccc1" },
        .{ "c1ccccc1n(=O)=O", "c1ccccc1[N+](=O)[O-]" },
    };
    for (same) |pair| {
        const a = try lenientCanon(pair[0], null);
        defer testing.allocator.free(a);
        const b = try lenientCanon(pair[1], null);
        defer testing.allocator.free(b);
        try testing.expectEqualStrings(b, a);
    }
}

test "a link between rings does not join their aromatic systems" {
    for ([_][]const u8{ "c1ccccc1c1cccc1", "c1ccccc1-c1cccc1", "c1cccc1c1ccccc1" }) |smi| {
        var m = try zchem.parseSmiles(testing.allocator, smi, .{ .lenient = true });
        defer m.deinit();
        var n: usize = 0;
        for (m.atoms.items) |a| n += @intFromBool(a.warnings.not_kekulized);
        testing.expectEqual(@as(usize, 5), n) catch |err| {
            std.debug.print("input: {s}\n", .{smi});
            return err;
        };
    }
}

test "lenient Molfiles" {
    var m = try zchem.parseSmiles(testing.allocator, "CC(C)(C)(C)C", .{ .lenient = true });
    defer m.deinit();
    const block = try zchem.writeMolfile(testing.allocator, &m, .{});
    defer testing.allocator.free(block);
    try testing.expectError(error.InvalidValence, zchem.parseMolfile(testing.allocator, block, .{}));
    var back = try zchem.parseMolfile(testing.allocator, block, .{ .lenient = true });
    defer back.deinit();
    try testing.expect(back.atoms.items[1].warnings.over_valence);
}

test "atom warnings survive serialization" {
    var m = try zchem.parseSmiles(testing.allocator, "CC(C)(C)(C)(C)c1cccc1", .{ .lenient = true });
    defer m.deinit();
    const bytes = try zchem.serialize.write(testing.allocator, &m);
    defer testing.allocator.free(bytes);
    var back = try zchem.serialize.read(testing.allocator, bytes);
    defer back.deinit();
    for (m.atoms.items, back.atoms.items) |a, b| try testing.expectEqual(a.warnings, b.warnings);
    try testing.expect(back.warnings().over_valence and back.warnings().not_kekulized);
}
