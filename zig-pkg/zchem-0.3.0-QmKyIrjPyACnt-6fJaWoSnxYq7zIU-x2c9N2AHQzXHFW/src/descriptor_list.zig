//! Every descriptor of RDKit's `Descriptors.CalcMolDescriptors` (the
//! `Descriptors._descList` of RDKit 2026.09.2: 217 names) under RDKit's
//! names and in its order.
//!
//! Most descriptors are computed by the module of their family
//! (`descriptors`, `crippen`, `topological`, `qed`, `surface`, `estate`,
//! `bcut`, `fragments`, `spacial_score`, `fingerprint`); this module only
//! wires them to the names. A `Calculator` holds the compiled pattern
//! tables, which are immutable, so one can be built once and used for every
//! molecule.
//!
//! A descriptor RDKit cannot compute (it raises, and `CalcMolDescriptors`
//! reports `None`) is NaN here. Molecules are expected to be sanitized.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");
const crippen = @import("crippen.zig");
const topological = @import("topological.zig");
const qed = @import("qed.zig");
const surface = @import("surface.zig");
const estate = @import("estate.zig");
const bcut = @import("bcut.zig");
const fragments = @import("fragments.zig");
const spacial_score = @import("spacial_score.zig");
const relevant_cycles = @import("relevant_cycles.zig");
const fingerprint = @import("fingerprint.zig");
const gasteiger = @import("gasteiger.zig");

const Mol = mol_mod.Mol;

/// The names of `Descriptors._descList`, in order.
pub const names = [_][]const u8{
    "MaxAbsEStateIndex",       "MaxEStateIndex",                  "MinAbsEStateIndex",        "MinEStateIndex",          "qed",                      "SPS",
    "MolWt",                   "HeavyAtomMolWt",                  "ExactMolWt",               "NumValenceElectrons",     "NumRadicalElectrons",      "MaxPartialCharge",
    "MinPartialCharge",        "MaxAbsPartialCharge",             "MinAbsPartialCharge",      "FpDensityMorgan1",        "FpDensityMorgan2",         "FpDensityMorgan3",
    "BCUT2D_MWHI",             "BCUT2D_MWLOW",                    "BCUT2D_CHGHI",             "BCUT2D_CHGLO",            "BCUT2D_LOGPHI",            "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI",             "BCUT2D_MRLOW",                    "AvgIpc",                   "BalabanJ",                "BertzCT",                  "Chi0",
    "Chi0n",                   "Chi0v",                           "Chi1",                     "Chi1n",                   "Chi1v",                    "Chi2n",
    "Chi2v",                   "Chi3n",                           "Chi3v",                    "Chi4n",                   "Chi4v",                    "HallKierAlpha",
    "Ipc",                     "Kappa1",                          "Kappa2",                   "Kappa3",                  "LabuteASA",                "PEOE_VSA1",
    "PEOE_VSA10",              "PEOE_VSA11",                      "PEOE_VSA12",               "PEOE_VSA13",              "PEOE_VSA14",               "PEOE_VSA2",
    "PEOE_VSA3",               "PEOE_VSA4",                       "PEOE_VSA5",                "PEOE_VSA6",               "PEOE_VSA7",                "PEOE_VSA8",
    "PEOE_VSA9",               "SMR_VSA1",                        "SMR_VSA10",                "SMR_VSA2",                "SMR_VSA3",                 "SMR_VSA4",
    "SMR_VSA5",                "SMR_VSA6",                        "SMR_VSA7",                 "SMR_VSA8",                "SMR_VSA9",                 "SlogP_VSA1",
    "SlogP_VSA10",             "SlogP_VSA11",                     "SlogP_VSA12",              "SlogP_VSA2",              "SlogP_VSA3",               "SlogP_VSA4",
    "SlogP_VSA5",              "SlogP_VSA6",                      "SlogP_VSA7",               "SlogP_VSA8",              "SlogP_VSA9",               "TPSA",
    "EState_VSA1",             "EState_VSA10",                    "EState_VSA11",             "EState_VSA2",             "EState_VSA3",              "EState_VSA4",
    "EState_VSA5",             "EState_VSA6",                     "EState_VSA7",              "EState_VSA8",             "EState_VSA9",              "VSA_EState1",
    "VSA_EState10",            "VSA_EState2",                     "VSA_EState3",              "VSA_EState4",             "VSA_EState5",              "VSA_EState6",
    "VSA_EState7",             "VSA_EState8",                     "VSA_EState9",              "FractionCSP3",            "HeavyAtomCount",           "NHOHCount",
    "NOCount",                 "NumAliphaticCarbocycles",         "NumAliphaticHeterocycles", "NumAliphaticRings",       "NumAmideBonds",            "NumAromaticCarbocycles",
    "NumAromaticHeterocycles", "NumAromaticRings",                "NumAtomStereoCenters",     "NumBridgeheadAtoms",      "NumHAcceptors",            "NumHDonors",
    "NumHeteroatoms",          "NumHeterocycles",                 "NumRotatableBonds",        "NumSaturatedCarbocycles", "NumSaturatedHeterocycles", "NumSaturatedRings",
    "NumSpiroAtoms",           "NumUnspecifiedAtomStereoCenters", "Phi",                      "RingCount",               "MolLogP",                  "MolMR",
    "fr_Al_COO",               "fr_Al_OH",                        "fr_Al_OH_noTert",          "fr_ArN",                  "fr_Ar_COO",                "fr_Ar_N",
    "fr_Ar_NH",                "fr_Ar_OH",                        "fr_COO",                   "fr_COO2",                 "fr_C_O",                   "fr_C_O_noCOO",
    "fr_C_S",                  "fr_HOCCN",                        "fr_Imine",                 "fr_NH0",                  "fr_NH1",                   "fr_NH2",
    "fr_N_O",                  "fr_Ndealkylation1",               "fr_Ndealkylation2",        "fr_Nhpyrrole",            "fr_SH",                    "fr_aldehyde",
    "fr_alkyl_carbamate",      "fr_alkyl_halide",                 "fr_allylic_oxid",          "fr_amide",                "fr_amidine",               "fr_aniline",
    "fr_aryl_methyl",          "fr_azide",                        "fr_azo",                   "fr_barbitur",             "fr_benzene",               "fr_benzodiazepine",
    "fr_bicyclic",             "fr_diazo",                        "fr_dihydropyridine",       "fr_epoxide",              "fr_ester",                 "fr_ether",
    "fr_furan",                "fr_guanido",                      "fr_halogen",               "fr_hdrzine",              "fr_hdrzone",               "fr_imidazole",
    "fr_imide",                "fr_isocyan",                      "fr_isothiocyan",           "fr_ketone",               "fr_ketone_Topliss",        "fr_lactam",
    "fr_lactone",              "fr_methoxy",                      "fr_morpholine",            "fr_nitrile",              "fr_nitro",                 "fr_nitro_arom",
    "fr_nitro_arom_nonortho",  "fr_nitroso",                      "fr_oxazole",               "fr_oxime",                "fr_para_hydroxylation",    "fr_phenol",
    "fr_phenol_noOrthoHbond",  "fr_phos_acid",                    "fr_phos_ester",            "fr_piperdine",            "fr_piperzine",             "fr_priamide",
    "fr_prisulfonamd",         "fr_pyridine",                     "fr_quatN",                 "fr_sulfide",              "fr_sulfonamd",             "fr_sulfone",
    "fr_term_acetylene",       "fr_tetrazole",                    "fr_thiazole",              "fr_thiocyan",             "fr_thiophene",             "fr_unbrch_alkane",
    "fr_urea",
};

/// Index of a descriptor by its RDKit name.
pub fn indexOf(name: []const u8) ?usize {
    for (names, 0..) |n, i| {
        if (std.mem.eql(u8, n, name)) return i;
    }
    return null;
}

/// `indexOf` for a name known at compile time; a misspelling does not
/// compile.
fn slot(comptime name: []const u8) usize {
    return comptime lookup(name);
}

fn lookup(comptime name: []const u8) usize {
    @setEvalBranchQuota(1_000_000);
    return indexOf(name) orelse @compileError("not an RDKit descriptor: " ++ name);
}

fn put(out: []f64, comptime name: []const u8, value: f64) void {
    out[slot(name)] = value;
}

fn int(x: anytype) f64 {
    return @floatFromInt(x);
}

fn numbered(comptime prefix: []const u8, comptime k: usize) []const u8 {
    return comptime print(prefix, k);
}

fn print(comptime prefix: []const u8, comptime k: usize) []const u8 {
    @setEvalBranchQuota(100_000);
    return std.fmt.comptimePrint("{s}{d}", .{ prefix, k });
}

/// Holds the compiled models; build one and reuse it.
pub const Calculator = struct {
    crippen: crippen.Model,
    qed: qed.Model,
    fragments: fragments.Model,

    pub fn init(allocator: Allocator) Allocator.Error!Calculator {
        var c = try crippen.Model.init(allocator);
        errdefer c.deinit();
        var q = try qed.Model.init(allocator);
        errdefer q.deinit();
        const f = try fragments.Model.init(allocator);
        return .{ .crippen = c, .qed = q, .fragments = f };
    }

    pub fn deinit(self: *Calculator) void {
        self.crippen.deinit();
        self.qed.deinit();
        self.fragments.deinit();
        self.* = undefined;
    }

    /// Fills `out` (one entry per name) for a sanitized molecule. Scratch
    /// memory comes from an arena over `allocator`.
    pub fn calc(self: *const Calculator, allocator: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
        std.debug.assert(out.len == names.len);
        @memset(out, std.math.nan(f64));
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        try weights(a, mol, out);
        try counts(a, mol, out);
        try self.topology(a, mol, out);
        try self.surfaces(a, mol, out);
        try self.fragmentCounts(a, mol, out);
    }

    /// `calc` into a new slice owned by the caller.
    pub fn calcAll(self: *const Calculator, allocator: Allocator, mol: *Mol) Allocator.Error![]f64 {
        const out = try allocator.alloc(f64, names.len);
        errdefer allocator.free(out);
        try self.calc(allocator, mol, out);
        return out;
    }

    fn topology(self: *const Calculator, a: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
        put(out, "BalabanJ", try topological.balabanJ(a, mol));
        put(out, "BertzCT", try topological.bertzCT(a, mol));
        put(out, "Chi0", topological.chi0(mol));
        put(out, "Chi0n", try topological.chiN_(a, mol, 0));
        put(out, "Chi0v", try topological.chiV(a, mol, 0));
        put(out, "Chi1", topological.chi1(mol));
        put(out, "Chi1n", try topological.chiN_(a, mol, 1));
        put(out, "Chi1v", try topological.chiV(a, mol, 1));
        put(out, "Chi2n", try topological.chiN_(a, mol, 2));
        put(out, "Chi2v", try topological.chiV(a, mol, 2));
        put(out, "Chi3n", try topological.chiN_(a, mol, 3));
        put(out, "Chi3v", try topological.chiV(a, mol, 3));
        put(out, "Chi4n", try topological.chiN_(a, mol, 4));
        put(out, "Chi4v", try topological.chiV(a, mol, 4));
        put(out, "HallKierAlpha", try topological.hallKierAlpha(a, mol));
        put(out, "Kappa1", try topological.kappa1(a, mol));
        put(out, "Kappa2", try topological.kappa2(a, mol));
        put(out, "Kappa3", try topological.kappa3(a, mol));
        put(out, "Phi", try topological.phi(a, mol));
        if (topological.ipc(a, mol, false)) |v| put(out, "Ipc", v) else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoConvergence => {},
        }
        if (topological.ipc(a, mol, true)) |v| put(out, "AvgIpc", v) else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoConvergence => {},
        }

        if (bcut.calc(a, &self.crippen, mol)) |v| {
            inline for (bcut.names, 0..) |name, i| put(out, name, v[i]);
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.UnsupportedBond, error.NoConvergence => {},
        }
    }

    fn surfaces(self: *const Calculator, a: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
        const labute = try surface.labuteContribs(a, mol);
        put(out, "LabuteASA", labute.total());
        const vsa = try surface.vsa(a, mol, &self.crippen);
        inline for (0..14) |i| put(out, numbered("PEOE_VSA", i + 1), vsa.peoe[i]);
        inline for (0..10) |i| put(out, numbered("SMR_VSA", i + 1), vsa.smr[i]);
        inline for (0..12) |i| put(out, numbered("SlogP_VSA", i + 1), vsa.slogp[i]);
        put(out, "TPSA", try descriptors.tpsa(mol, .{}));

        const params = try self.crippen.calc(a, mol);
        put(out, "MolLogP", params.logp);
        put(out, "MolMR", params.mr);
        put(out, "qed", qed.fromProperties(try self.qed.properties(a, mol, params.logp), qed.weights_mean));

        const indices = try estate.indices(a, mol);
        const ex = estate.extremes(indices);
        put(out, "MaxEStateIndex", ex.max);
        put(out, "MinEStateIndex", ex.min);
        put(out, "MaxAbsEStateIndex", ex.max_abs);
        put(out, "MinAbsEStateIndex", ex.min_abs);
        const hybrid = estate.vsa(indices, labute.atoms);
        inline for (0..11) |i| put(out, numbered("EState_VSA", i + 1), hybrid.estate_vsa[i]);
        inline for (0..10) |i| put(out, numbered("VSA_EState", i + 1), hybrid.vsa_estate[i]);
    }

    fn fragmentCounts(self: *const Calculator, a: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
        var found: [fragments.entries.len]u32 = undefined;
        try self.fragments.count(a, mol, &found);
        inline for (fragments.entries, 0..) |e, i| put(out, e.name, int(found[i]));
    }
};

fn weights(a: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
    put(out, "MolWt", descriptors.molWeight(mol));
    put(out, "HeavyAtomMolWt", descriptors.heavyAtomMolWeight(mol));
    put(out, "ExactMolWt", descriptors.exactMass(mol));
    put(out, "NumValenceElectrons", int(descriptors.valenceElectronCount(mol)));
    put(out, "NumRadicalElectrons", int(descriptors.radicalElectronCount(mol)));

    // `_ChargeDescriptors` with Python's `min` and `max`, which let a NaN
    // charge through only when nothing follows it.
    const charges = try gasteiger.charges(a, mol);
    var min: f64 = 500;
    var max: f64 = -500;
    for (charges) |c| {
        min = if (min < c) min else c;
        max = if (max > c) max else c;
    }
    put(out, "MaxPartialCharge", max);
    put(out, "MinPartialCharge", min);
    put(out, "MaxAbsPartialCharge", if (@abs(max) > @abs(min)) @abs(max) else @abs(min));
    put(out, "MinAbsPartialCharge", if (@abs(max) < @abs(min)) @abs(max) else @abs(min));

    const n_heavy = descriptors.heavyAtomCount(mol);
    inline for (1..4) |r| {
        var fp = try fingerprint.morganCounts(a, mol, .{ .radius = r });
        defer fp.deinit();
        const density: f64 = if (n_heavy == 0) 0 else int(fp.items.len) / int(n_heavy);
        put(out, numbered("FpDensityMorgan", r), density);
    }
}

fn counts(a: Allocator, mol: *Mol, out: []f64) Allocator.Error!void {
    var set = try relevant_cycles.ofMol(a, mol);
    defer set.deinit();
    const kinds = descriptors.ringKindsIn(mol, &set);
    put(out, "FractionCSP3", descriptors.fractionCsp3(mol));
    put(out, "HeavyAtomCount", int(descriptors.heavyAtomCount(mol)));
    put(out, "NHOHCount", int(descriptors.nhohCount(mol)));
    put(out, "NOCount", int(descriptors.noCount(mol)));
    put(out, "NumAliphaticCarbocycles", int(kinds.aliphatic_carbocycles));
    put(out, "NumAliphaticHeterocycles", int(kinds.aliphatic_heterocycles));
    put(out, "NumAliphaticRings", int(kinds.aliphatic));
    put(out, "NumAmideBonds", int(try descriptors.amideBondCount(mol)));
    put(out, "NumAromaticCarbocycles", int(kinds.aromatic_carbocycles));
    put(out, "NumAromaticHeterocycles", int(kinds.aromatic_heterocycles));
    put(out, "NumAromaticRings", int(try descriptors.aromaticRingCount(mol)));
    put(out, "NumAtomStereoCenters", int(try descriptors.stereocenterCount(a, mol)));
    put(out, "NumBridgeheadAtoms", int(try descriptors.bridgeheadAtomCount(mol)));
    put(out, "NumHAcceptors", int(try descriptors.hBondAcceptorCount(mol)));
    put(out, "NumHDonors", int(descriptors.hBondDonorCount(mol)));
    put(out, "NumHeteroatoms", int(descriptors.heteroatomCount(mol)));
    put(out, "NumHeterocycles", int(kinds.heterocycles));
    put(out, "NumRotatableBonds", int(try descriptors.rotatableBondCount(mol)));
    put(out, "NumSaturatedCarbocycles", int(kinds.saturated_carbocycles));
    put(out, "NumSaturatedHeterocycles", int(kinds.saturated_heterocycles));
    put(out, "NumSaturatedRings", int(kinds.saturated));
    put(out, "NumSpiroAtoms", int(try descriptors.spiroAtomCount(mol)));
    put(out, "NumUnspecifiedAtomStereoCenters", int(try descriptors.unspecifiedStereocenterCount(a, mol)));
    put(out, "RingCount", int(set.numRings()));
    put(out, "SPS", try spacial_score.spacialScoreWith(a, mol, &set, true));
}

/// All descriptors of one molecule, with a calculator built for the call.
/// For many molecules keep a `Calculator` instead.
pub fn calcAll(allocator: Allocator, mol: *Mol) Allocator.Error![]f64 {
    var calculator = try Calculator.init(allocator);
    defer calculator.deinit();
    return calculator.calcAll(allocator, mol);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "217 names, every fr_ pattern present" {
    try testing.expectEqual(@as(usize, 217), names.len);
    for (fragments.entries) |e| try testing.expect(indexOf(e.name) != null);
    try testing.expectEqualStrings("MaxAbsEStateIndex", names[0]);
    try testing.expectEqualStrings("fr_urea", names[names.len - 1]);
}

test "aspirin has every descriptor" {
    var calculator = try Calculator.init(testing.allocator);
    defer calculator.deinit();
    var m = try parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    const v = try calculator.calcAll(testing.allocator, &m);
    defer testing.allocator.free(v);
    try testing.expectApproxEqAbs(180.159, v[indexOf("MolWt").?], 1e-3);
    try testing.expectEqual(@as(f64, 13), v[indexOf("HeavyAtomCount").?]);
    try testing.expectEqual(@as(f64, 1), v[indexOf("fr_ester").?]);
    for (v, names) |x, n| {
        errdefer std.debug.print("NaN: {s}\n", .{n});
        try testing.expect(!std.math.isNan(x));
    }
}

// `Descriptors.CalcMolDescriptors` of RDKit 2026.09.2 for the molecules of
// `testdata/descriptor_list.smi` (`scripts/compare_descriptor_list.py
// --write-reference`).
const reference_tsv = @embedFile("testdata/descriptor_list.tsv");

test "every descriptor agrees with RDKit on the reference molecules" {
    var calculator = try Calculator.init(testing.allocator);
    defer calculator.deinit();
    var lines = std.mem.splitScalar(u8, reference_tsv, '\n');
    var header = std.mem.splitScalar(u8, lines.next().?, '\t');
    try testing.expectEqualStrings("smiles", header.next().?);
    for (names) |n| try testing.expectEqualStrings(n, header.next().?);
    try testing.expect(header.next() == null);

    var rows: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        rows += 1;
        var cells = std.mem.splitScalar(u8, line, '\t');
        const smiles = cells.next().?;
        var m = try parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        const got = try calculator.calcAll(testing.allocator, &m);
        defer testing.allocator.free(got);
        for (names, got) |name, g| {
            const cell = cells.next().?;
            errdefer std.debug.print("smiles: {s} descriptor: {s}\n", .{ smiles, name });
            if (cell.len == 0) {
                try testing.expect(std.math.isNan(g));
                continue;
            }
            const want = try std.fmt.parseFloat(f64, cell);
            try testing.expectApproxEqAbs(want, g, 1e-9 + 1e-6 * @abs(want));
        }
    }
    try testing.expect(rows >= 20);
}
