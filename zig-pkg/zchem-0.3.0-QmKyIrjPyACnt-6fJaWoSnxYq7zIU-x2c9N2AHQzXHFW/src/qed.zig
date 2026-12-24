//! Quantitative estimate of drug-likeness (RDKit `Chem.QED.qed`; G. R.
//! Bickerton et al., Nature Chemistry 4 (2012) 90).
//!
//! Eight properties of the molecule, each mapped through an asymmetric
//! double sigmoid ("ADS") to a desirability between 0 and 1, are combined
//! as a weighted geometric mean: molecular weight, Crippen logP, hydrogen
//! bond acceptors (counted by QED's own patterns) and donors, polar surface
//! area, rotatable bonds, aromatic rings, and the number of structural
//! alerts that match.
//!
//! The patterns are RDKit's, compiled once into a `Model`, which is
//! immutable afterwards and can be shared. `Model.calc` expects a sanitized
//! molecule and the compiled Crippen model for the logP.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const query_mod = @import("query.zig");
const descriptors = @import("descriptors.zig");
const crippen = @import("crippen.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Query = query_mod.Query;

/// Hydrogen-bond acceptor patterns of `AcceptorSmarts`: the number of
/// matches of each is added up, so an atom two of them accept counts twice.
pub const acceptor_smarts = [_][]const u8{
    "[oH0;X2]",
    "[OH1;X2;v2]",
    "[OH0;X2;v2]",
    "[OH0;X1;v2]",
    "[O-;X1]",
    "[SH0;X2;v2]",
    "[SH0;X1;v2]",
    "[S-;X1]",
    "[nH0;X2]",
    "[NH0;X1;v3]",
    "[$([N;+0;X3;v3]);!$(N[C,S]=O)]",
};

/// `StructuralAlertSmarts`: each pattern that matches adds one.
pub const alert_smarts = [_][]const u8{
    "*1[O,S,N]*1",
    "[S,C](=[O,S])[F,Br,Cl,I]",
    "[CX4][Cl,Br,I]",
    "[#6]S(=O)(=O)O[#6]",
    "[$([CH]),$(CC)]#CC(=O)[#6]",
    "[$([CH]),$(CC)]#CC(=O)O[#6]",
    "n[OH]",
    "[$([CH]),$(CC)]#CS(=O)(=O)[#6]",
    "C=C(C=O)C=O",
    "n1c([F,Cl,Br,I])cccc1",
    "[CH1](=O)",
    "[#8][#8]",
    "[C;!R]=[N;!R]",
    "[N!R]=[N!R]",
    "[#6](=O)[#6](=O)",
    "[#16][#16]",
    "[#7][NH2]",
    "C(=O)N[NH2]",
    "[#6]=S",
    "[$([CH2]),$([CH][CX4]),$(C([CX4])[CX4])]=[$([CH2]),$([CH][CX4]),$(C([CX4])[CX4])]",
    "C1(=[O,N])C=CC(=[O,N])C=C1",
    "C1(=[O,N])C(=[O,N])C=CC=C1",
    "a21aa3a(aa1aaaa2)aaaa3",
    "a31a(a2a(aa1)aaaa2)aaaa3",
    "a1aa2a3a(a1)A=AA=A3=AA=A2",
    "c1cc([NH2])ccc1",
    "[Hg,Fe,As,Sb,Zn,Se,se,Te,B,Si,Na,Ca,Ge,Ag,Mg,K,Ba,Sr,Be,Ti,Mo,Mn,Ru,Pd,Ni,Cu,Au,Cd,Al,Ga,Sn,Rh,Tl,Bi,Nb,Li,Pb,Hf,Ho]",
    "I",
    "OS(=O)(=O)[O-]",
    "[N+](=O)[O-]",
    "C(=O)N[OH]",
    "C1NC(=O)NC(=O)1",
    "[SH]",
    "[S-]",
    "c1ccc([Cl,Br,I,F])c([Cl,Br,I,F])c1[Cl,Br,I,F]",
    "c1cc([Cl,Br,I,F])cc([Cl,Br,I,F])c1[Cl,Br,I,F]",
    "[CR1]1[CR1][CR1][CR1][CR1][CR1][CR1]1",
    "[CR1]1[CR1][CR1]cc[CR1][CR1]1",
    "[CR2]1[CR2][CR2][CR2][CR2][CR2][CR2][CR2]1",
    "[CR2]1[CR2][CR2]cc[CR2][CR2][CR2]1",
    "[CH2R2]1N[CH2R2][CH2R2][CH2R2][CH2R2][CH2R2]1",
    "[CH2R2]1N[CH2R2][CH2R2][CH2R2][CH2R2][CH2R2][CH2R2]1",
    "C#C",
    "[OR2,NR2]@[CR2]@[CR2]@[OR2,NR2]@[CR2]@[CR2]@[OR2,NR2]",
    "[$([N+R]),$([n+R]),$([N+]=C)][O-]",
    "[#6]=N[OH]",
    "[#6]=NOC=O",
    "[#6](=O)[CX4,CR0X3,O][#6](=O)",
    "c1ccc2c(c1)ccc(=O)o2",
    "[O+,o+,S+,s+]",
    "N=C=O",
    "[NX3,NX4][F,Cl,Br,I]",
    "c1ccccc1OC(=O)[#6]",
    "[CR0]=[CR0][CR0]=[CR0]",
    "[C+,c+,C-,c-]",
    "N=[N+]=[N-]",
    "C12C(NC(N1)=O)CSC2",
    "c1c([OH])c([OH,NH2,NH])ccc1",
    "P",
    "[N,O,S]C#N",
    "C=C=O",
    "[Si][F,Cl,Br,I]",
    "[SX2]O",
    "[SiR0,CR0](c1ccccc1)(c2ccccc2)(c3ccccc3)",
    "O1CCCCC1OC2CCC3CCCCC3C2",
    "N=[CR0][N,n,O,S]",
    "[cR2]1[cR2][cR2]([Nv3X3,Nv4X4])[cR2][cR2][cR2]1[cR2]2[cR2][cR2][cR2]([Nv3X3,Nv4X4])[cR2][cR2]2",
    "C=[C!r]C#N",
    "[cR2]1[cR2]c([N+0X3R0,nX3R0])c([N+0X3R0,nX3R0])[cR2][cR2]1",
    "[cR2]1[cR2]c([N+0X3R0,nX3R0])[cR2]c([N+0X3R0,nX3R0])[cR2]1",
    "[cR2]1[cR2]c([N+0X3R0,nX3R0])[cR2][cR2]c1([N+0X3R0,nX3R0])",
    "[OH]c1ccc([OH,NH2,NH])cc1",
    "c1ccccc1OC(=O)O",
    "[SX2H0][N]",
    "c12ccccc1(SC(S)=N2)",
    "c12ccccc1(SC(=S)N2)",
    "c1nnnn1C=O",
    "s1c(S)nnc1NC=O",
    "S1C=CSC1=S",
    "C(=O)Onnn",
    "OS(=O)(=O)C(F)(F)F",
    "N#CC[OH]",
    "N#CC(=O)",
    "S(=O)(=O)C#N",
    "N[CH2]C#N",
    "C1(=O)NCC1",
    "S(=O)(=O)[O-,OH]",
    "NC[F,Cl,Br,I]",
    "C=[C!r]O",
    "[NX2+0]=[O+0]",
    "[OR0,NR0][OR0,NR0]",
    "C(=O)O[C,H1].C(=O)O[C,H1].C(=O)O[C,H1]",
    "[CX2R0][NX3R0]",
    "c1ccccc1[C;!R]=[C;!R]c2ccccc2",
    "[NX3R0,NX4R0,OR0,SX2R0][CX4][NX3R0,NX4R0,OR0,SX2R0]",
    "[s,S,c,C,n,N,o,O]~[n+,N+](~[s,S,c,C,n,N,o,O])(~[s,S,c,C,n,N,o,O])~[s,S,c,C,n,N,o,O]",
    "[s,S,c,C,n,N,o,O]~[nX3+,NX3+](~[s,S,c,C,n,N])~[s,S,c,C,n,N]",
    "[*]=[N+]=[*]",
    "[SX3](=O)[O-,OH]",
    "N#N",
    "F.F.F.F",
    "[R0;D2][R0;D2][R0;D2][R0;D2]",
    "[cR,CR]~C(=O)NC(=O)~[cR,CR]",
    "C=!@CC=[O,S]",
    "[#6,#8,#16][#6](=O)O[#6]",
    "c[C;R0](=[O,S])[#6]",
    "c[SX2][C;!R]",
    "C=C=C",
    "c1nc([F,Cl,Br,I,S])ncc1",
    "c1ncnc([F,Cl,Br,I,S])c1",
    "c1nc(c2c(n1)nc(n2)[F,Cl,Br,I])",
    "[#6]S(=O)(=O)c1ccc(cc1)F",
    "[15N]",
    "[13C]",
    "[18O]",
    "[34S]",
};

/// Parameters of one asymmetric double sigmoid, `adsParameters`.
const Ads = struct { a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, dmax: f64 };

/// In the order of `Properties`.
const ads_parameters = [8]Ads{
    .{ .a = 2.817065973, .b = 392.5754953, .c = 290.7489764, .d = 2.419764353, .e = 49.22325677, .f = 65.37051707, .dmax = 104.9805561 }, // MW
    .{ .a = 3.172690585, .b = 137.8624751, .c = 2.534937431, .d = 4.581497897, .e = 0.822739154, .f = 0.576295591, .dmax = 131.3186604 }, // ALOGP
    .{ .a = 2.948620388, .b = 160.4605972, .c = 3.615294657, .d = 4.435986202, .e = 0.290141953, .f = 1.300669958, .dmax = 148.7763046 }, // HBA
    .{ .a = 1.618662227, .b = 1010.051101, .c = 0.985094388, .d = 1e-09, .e = 0.713820843, .f = 0.920922555, .dmax = 258.1632616 }, // HBD
    .{ .a = 1.876861559, .b = 125.2232657, .c = 62.90773554, .d = 87.83366614, .e = 12.01999824, .f = 28.51324732, .dmax = 104.5686167 }, // PSA
    .{ .a = 0.01, .b = 272.4121427, .c = 2.55837997, .d = 1.565547684, .e = 1.271567166, .f = 2.758063707, .dmax = 105.4420403 }, // ROTB
    .{ .a = 3.21778897, .b = 957.7374108, .c = 2.274627939, .d = 1e-09, .e = 1.317690384, .f = 0.375760881, .dmax = 312.337261 }, // AROM
    .{ .a = 0.01, .b = 1199.094025, .c = -0.09002883, .d = 1e-09, .e = 0.185904477, .f = 0.875193782, .dmax = 417.725314 }, // ALERTS
};

/// The eight properties QED combines.
pub const Properties = struct {
    mw: f64,
    alogp: f64,
    hba: u32,
    hbd: u32,
    psa: f64,
    rotb: u32,
    arom: u32,
    alerts: u32,

    fn asArray(self: Properties) [8]f64 {
        return .{
            self.mw,                  self.alogp,
            @floatFromInt(self.hba),  @floatFromInt(self.hbd),
            self.psa,                 @floatFromInt(self.rotb),
            @floatFromInt(self.arom), @floatFromInt(self.alerts),
        };
    }
};

/// Weights of the eight properties, in the order of `Properties`.
pub const Weights = [8]f64;
/// `WEIGHT_MEAN`, the default.
pub const weights_mean: Weights = .{ 0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95 };
/// `WEIGHT_MAX`.
pub const weights_max: Weights = .{ 0.50, 0.25, 0.00, 0.50, 0.00, 0.50, 0.25, 1.00 };
/// `WEIGHT_NONE`.
pub const weights_none: Weights = .{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

fn ads(x: f64, p: Ads) f64 {
    const exp1 = 1 + libm.exp(-1 * (x - p.c + p.d / 2) / p.e);
    const exp2 = 1 + libm.exp(-1 * (x - p.c - p.d / 2) / p.f);
    const dx = p.a + p.b / exp1 * (1 - 1 / exp2);
    return dx / p.dmax;
}

/// QED from the eight properties (`qed(mol, w, qedProperties)`).
pub fn fromProperties(properties: Properties, weights: Weights) f64 {
    const values = properties.asArray();
    var t: f64 = 0;
    var total: f64 = 0;
    for (values, ads_parameters, weights) |x, p, w| {
        t += w * libm.log(ads(x, p));
        total += w;
    }
    return libm.exp(t / total);
}

/// `[$([A;R][!a])]`, whose matches `properties` deletes before counting
/// the rings that are left.
const aliphatic_ring_smarts = "[$([A;R][!a])]";

/// The compiled patterns.
pub const Model = struct {
    allocator: Allocator,
    acceptors: []Query,
    alerts: []Query,
    aliphatic_rings: Query,

    pub fn init(allocator: Allocator) Allocator.Error!Model {
        const acceptors = try compileAll(allocator, &acceptor_smarts);
        errdefer freeAll(allocator, acceptors);
        const alerts = try compileAll(allocator, &alert_smarts);
        errdefer freeAll(allocator, alerts);
        const rings = smarts.parse(allocator, aliphatic_ring_smarts, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidSmarts => unreachable,
        };
        return .{ .allocator = allocator, .acceptors = acceptors, .alerts = alerts, .aliphatic_rings = rings };
    }

    pub fn deinit(self: *Model) void {
        freeAll(self.allocator, self.acceptors);
        freeAll(self.allocator, self.alerts);
        self.aliphatic_rings.deinit();
        self.* = undefined;
    }

    /// The properties of `QED.properties`.
    pub fn properties(self: *const Model, allocator: Allocator, mol: *Mol, logp: f64) Allocator.Error!Properties {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        var target = try substructure.Target.init(scratch, mol);
        const all: substructure.Options = .{ .max_matches = 1000 };

        var hba: u32 = 0;
        for (self.acceptors) |*q| hba += @intCast(try target.countMatches(q, all));
        var alerts: u32 = 0;
        for (self.alerts) |*q| alerts += @intFromBool(try target.hasMatch(q, .{}));

        return .{
            .mw = descriptors.molWeight(mol),
            .alogp = logp,
            .hba = hba,
            .hbd = descriptors.hBondDonorCount(mol),
            .psa = try descriptors.tpsa(mol, .{}),
            .rotb = try descriptors.rotatableBondCount(mol),
            .arom = try self.aromaticRings(scratch, &target, mol),
            .alerts = alerts,
        };
    }

    /// Size of the SSSR of what is left of the molecule when the aliphatic
    /// ring atoms with a single bond to a non-aromatic atom are deleted: the
    /// bonds minus the atoms plus the fragments of the rest.
    fn aromaticRings(self: *const Model, scratch: Allocator, target: *substructure.Target, mol: *const Mol) Allocator.Error!u32 {
        var matches = try target.allMatches(scratch, &self.aliphatic_rings, .{ .max_matches = std.math.maxInt(usize) });
        defer matches.deinit();
        const n = mol.numAtoms();
        const deleted = try scratch.alloc(bool, n);
        @memset(deleted, false);
        for (0..matches.len()) |i| deleted[matches.get(i)[0]] = true;

        // Components of the remaining graph by union-find.
        const parent = try scratch.alloc(u32, n);
        for (parent, 0..) |*p, i| p.* = @intCast(i);
        var atoms: i64 = 0;
        var bonds: i64 = 0;
        var components: i64 = 0;
        for (deleted) |d| atoms += @intFromBool(!d);
        for (mol.bonds.items) |b| {
            // Dative and zero-order bonds close no ring.
            if (deleted[b.begin] or deleted[b.end] or b.order == .dative or b.order == .zero) continue;
            bonds += 1;
            const r1 = root(parent, b.begin);
            const r2 = root(parent, b.end);
            if (r1 != r2) parent[r1] = r2;
        }
        for (parent, 0..) |p, i| {
            if (!deleted[i] and p == i) components += 1;
        }
        return @intCast(bonds - atoms + components);
    }

    fn root(parent: []u32, x: u32) u32 {
        var r = x;
        while (parent[r] != r) r = parent[r];
        return r;
    }

    /// QED with the given weights, `QED.qed`. `crippen_model` supplies the logP.
    pub fn calc(self: *const Model, allocator: Allocator, mol: *Mol, crippen_model: *const crippen.Model, weights: Weights) Allocator.Error!f64 {
        const logp = (try crippen_model.calc(allocator, mol)).logp;
        return fromProperties(try self.properties(allocator, mol, logp), weights);
    }
};

fn compileAll(allocator: Allocator, patterns: []const []const u8) Allocator.Error![]Query {
    const queries = try allocator.alloc(Query, patterns.len);
    errdefer allocator.free(queries);
    var done: usize = 0;
    errdefer for (queries[0..done]) |*q| q.deinit();
    for (patterns, queries) |text, *q| {
        q.* = smarts.parse(allocator, text, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidSmarts => unreachable,
        };
        done += 1;
    }
    return queries;
}

fn freeAll(allocator: Allocator, queries: []Query) void {
    for (queries) |*q| q.deinit();
    allocator.free(queries);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Reference = struct {
    smi: []const u8,
    qed: f64,
    mw: f64,
    alogp: f64,
    hba: u32,
    hbd: u32,
    psa: f64,
    rotb: u32,
    arom: u32,
    alerts: u32,
};

// QED.qed and QED.properties of RDKit 2026.09.2.
const references = [_]Reference{
    // BEGIN
    .{ .smi = "CCO", .qed = 0.4068079656553945, .mw = 46.069, .alogp = -0.0014000000000000123, .hba = 1, .hbd = 1, .psa = 20.23, .rotb = 0, .arom = 0, .alerts = 0 },
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .qed = 0.5501217966938848, .mw = 180.15899999999996, .alogp = 1.3101, .hba = 4, .hbd = 1, .psa = 63.60000000000001, .rotb = 2, .arom = 1, .alerts = 2 },
    .{ .smi = "C[N+](C)(C)C", .qed = 0.36298363927122324, .mw = 74.14699999999999, .alogp = 0.3224, .hba = 0, .hbd = 0, .psa = 0.0, .rotb = 0, .arom = 0, .alerts = 1 },
    .{ .smi = "CC(=O)[O-]", .qed = 0.3497740223042638, .mw = 59.044000000000004, .alogp = -1.2438, .hba = 2, .hbd = 0, .psa = 40.129999999999995, .rotb = 0, .arom = 0, .alerts = 0 },
    .{ .smi = "NC(=[NH2+])c1ccccc1", .qed = 0.36886991049884216, .mw = 121.16299999999995, .alogp = -0.8489999999999995, .hba = 1, .hbd = 2, .psa = 51.61, .rotb = 1, .arom = 1, .alerts = 2 },
    .{ .smi = "c1ccc2[nH]ccc2c1", .qed = 0.543915590869473, .mw = 117.15099999999997, .alogp = 2.1678999999999995, .hba = 0, .hbd = 1, .psa = 15.79, .rotb = 0, .arom = 2, .alerts = 0 },
    .{ .smi = "CS(=O)(=O)N", .qed = 0.41507092116210914, .mw = 95.12300000000002, .alogp = -1.0953, .hba = 2, .hbd = 1, .psa = 60.16, .rotb = 0, .arom = 0, .alerts = 0 },
    .{ .smi = "O=S(C)C", .qed = 0.3981850774633207, .mw = 78.136, .alogp = -0.005299999999999971, .hba = 1, .hbd = 0, .psa = 17.07, .rotb = 0, .arom = 0, .alerts = 0 },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .qed = 0.3901785445724403, .mw = 347.22400000000005, .alogp = -1.8630000000000002, .hba = 11, .hbd = 5, .psa = 186.07, .rotb = 4, .arom = 2, .alerts = 1 },
    .{ .smi = "FC(F)(F)c1ccccc1Cl", .qed = 0.5744156718960564, .mw = 180.55599999999998, .alogp = 3.3588000000000005, .hba = 0, .hbd = 0, .psa = 0.0, .rotb = 0, .arom = 1, .alerts = 0 },
    .{ .smi = "C#N", .qed = 0.3697970178104732, .mw = 27.025999999999996, .alogp = 0.13978, .hba = 1, .hbd = 0, .psa = 23.79, .rotb = 0, .arom = 0, .alerts = 0 },
    .{ .smi = "[Na+].[Cl-]", .qed = 0.2433924207514858, .mw = 58.443, .alogp = -5.992, .hba = 0, .hbd = 0, .psa = 0.0, .rotb = 0, .arom = 0, .alerts = 1 },
    .{ .smi = "C=CC=O", .qed = 0.31313126444279954, .mw = 56.064, .alogp = 0.37129999999999996, .hba = 1, .hbd = 0, .psa = 17.07, .rotb = 1, .arom = 0, .alerts = 2 },
    .{ .smi = "N=C(CCSCc1csc(N=C(N)N)n1)NS(N)(=O)=O", .qed = 0.2531425773300557, .mw = 337.456, .alogp = -0.5583299999999989, .hba = 6, .hbd = 5, .psa = 173.32999999999998, .rotb = 7, .arom = 1, .alerts = 3 },
    .{ .smi = "CNC(=NCCSCc1nc[nH]c1C)NC#N", .qed = 0.23465880975452968, .mw = 252.347, .alogp = 0.5974, .hba = 5, .hbd = 3, .psa = 88.88999999999999, .rotb = 5, .arom = 1, .alerts = 5 },
    .{ .smi = "c1ccc2c(c1)Sc1ccccc1N2", .qed = 0.5890750135634363, .mw = 199.27800000000002, .alogp = 3.894800000000002, .hba = 2, .hbd = 1, .psa = 12.03, .rotb = 0, .arom = 3, .alerts = 0 },
    .{ .smi = "C1CC1C(=O)OC", .qed = 0.45012362983121734, .mw = 100.11699999999999, .alogp = 0.5694, .hba = 2, .hbd = 0, .psa = 26.3, .rotb = 1, .arom = 0, .alerts = 1 },
    // END
};

test "qed agrees with RDKit" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var crippen_model = try crippen.Model.init(testing.allocator);
    defer crippen_model.deinit();
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        const logp = (try crippen_model.calc(testing.allocator, &m)).logp;
        const p = try model.properties(testing.allocator, &m, logp);
        try testing.expectApproxEqAbs(ref.mw, p.mw, 1e-6);
        try testing.expectApproxEqAbs(ref.alogp, p.alogp, 1e-9);
        try testing.expectEqual(ref.hba, p.hba);
        try testing.expectEqual(ref.hbd, p.hbd);
        try testing.expectApproxEqAbs(ref.psa, p.psa, 1e-9);
        try testing.expectEqual(ref.rotb, p.rotb);
        try testing.expectEqual(ref.arom, p.arom);
        try testing.expectEqual(ref.alerts, p.alerts);
        try testing.expectApproxEqAbs(ref.qed, try model.calc(testing.allocator, &m, &crippen_model, weights_mean), 1e-9);
    }
}

test "every pattern compiles" {
    inline for (.{ acceptor_smarts, alert_smarts, [_][]const u8{aliphatic_ring_smarts} }) |list| {
        for (list) |text| {
            errdefer std.debug.print("pattern: {s}\n", .{text});
            var q = try smarts.parse(testing.allocator, text, null);
            q.deinit();
        }
    }
    var model = try Model.init(testing.allocator);
    model.deinit();
}
