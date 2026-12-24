//! Labute's approximate surface area and the MOE-like VSA descriptors
//! (RDKit `LabuteASA`, `PEOE_VSA1` to `14`, `SMR_VSA1` to `10`,
//! `SlogP_VSA1` to `12`; `Descriptors/MolSurf.cpp`).
//!
//! Every atom gets a surface contribution from its bond radius and the radii
//! of its neighbours (and of one hydrogen, whatever its hydrogen count, as in
//! RDKit). The VSA descriptors add up those contributions over atoms binned
//! by a second property: the Gasteiger charge, the Crippen molar refractivity
//! or the Crippen logP of the atom.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const crippen = @import("crippen.zig");
const gasteiger = @import("gasteiger.zig");

const Mol = mol_mod.Mol;

/// The bond radius of RDKit's table as the double RDKit holds (the table
/// here stores `f32`).
fn bondRadius(atomic_num: u8) f64 {
    var buf: [32]u8 = undefined;
    const value = element.get(atomic_num).rb0;
    const text = std.fmt.bufPrint(&buf, "{d}", .{value}) catch return value;
    return std.fmt.parseFloat(f64, text) catch value;
}

/// Surface of one atom and of the hydrogens added to every atom
/// (`getLabuteAtomContribs`).
pub const Labute = struct {
    /// One entry per atom.
    atoms: []f64,
    /// The summed contribution of the added hydrogens; zero when below 1e-4.
    hydrogens: f64,

    pub fn deinit(self: *Labute, allocator: Allocator) void {
        allocator.free(self.atoms);
        self.* = undefined;
    }

    /// `LabuteASA`: all atoms and the hydrogens.
    pub fn total(self: Labute) f64 {
        var sum: f64 = 0;
        for (self.atoms) |v| sum += v;
        return sum + self.hydrogens;
    }
};

pub fn labuteContribs(allocator: Allocator, mol: *const Mol) Allocator.Error!Labute {
    const n = mol.numAtoms();
    const rads = try allocator.alloc(f64, n);
    defer allocator.free(rads);
    const vi = try allocator.alloc(f64, n);
    errdefer allocator.free(vi);
    for (mol.atoms.items, rads, vi) |a, *r, *v| {
        r.* = bondRadius(a.atomic_num);
        v.* = 0;
    }
    for (mol.bonds.items) |b| {
        const ri = rads[b.begin];
        const rj = rads[b.end];
        var bij = ri + rj;
        if (b.is_aromatic) {
            bij -= 0.1;
        } else switch (b.order) {
            .single => {},
            .double => bij -= 0.2,
            .triple => bij -= 0.3,
            .aromatic => bij -= 0.1,
            else => {},
        }
        const dij = @min(@max(@abs(ri - rj), bij), ri + rj);
        vi[b.begin] += rj * rj - (ri - dij) * (ri - dij) / dij;
        vi[b.end] += ri * ri - (rj - dij) * (rj - dij) / dij;
    }
    var h_contrib: f64 = 0;
    const rj = bondRadius(1);
    for (rads, vi) |ri, *v| {
        const bij = ri + rj;
        const dij = @min(@max(@abs(ri - rj), bij), ri + rj);
        v.* += rj * rj - (ri - dij) * (ri - dij) / dij;
        h_contrib += ri * ri - (rj - dij) * (rj - dij) / dij;
    }
    for (rads, vi) |ri, *v| v.* = std.math.pi * ri * (4.0 * ri - v.*);
    if (@abs(h_contrib) > 1e-4) {
        h_contrib = std.math.pi * rj * (4.0 * rj - h_contrib);
    } else {
        h_contrib = 0;
    }
    return .{ .atoms = vi, .hydrogens = h_contrib };
}

/// `LabuteASA` with the default of including hydrogens.
pub fn labuteAsa(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    var contribs = try labuteContribs(allocator, mol);
    defer contribs.deinit(allocator);
    return contribs.total();
}

pub const peoe_bins = [13]f64{ -0.3, -0.25, -0.20, -0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30 };
pub const smr_bins = [9]f64{ 1.29, 1.82, 2.24, 2.45, 2.75, 3.05, 3.63, 3.8, 4.0 };
pub const slogp_bins = [11]f64{ -0.4, -0.2, 0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6 };

/// The three families of binned surface areas.
pub const Vsa = struct {
    peoe: [peoe_bins.len + 1]f64,
    smr: [smr_bins.len + 1]f64,
    slogp: [slogp_bins.len + 1]f64,
};

/// `std::upper_bound`: the index of the first bin edge above the value; the
/// number of edges when there is none, which is also where NaN goes.
fn upperBound(bins: []const f64, value: f64) usize {
    for (bins, 0..) |edge, i| {
        if (value < edge) return i;
    }
    return bins.len;
}

fn assign(res: []f64, bins: []const f64, contribs: []const f64, property: []const f64) void {
    @memset(res, 0);
    for (contribs, property) |c, p| res[upperBound(bins, p)] += c;
}

/// `PEOE_VSA_`, `SMR_VSA_` and `SlogP_VSA_` with their default bins.
pub fn vsa(allocator: Allocator, mol: *Mol, crippen_model: *const crippen.Model) Allocator.Error!Vsa {
    const n = mol.numAtoms();
    const props = try allocator.alloc(f64, 2 * n);
    defer allocator.free(props);
    const logp = props[0..n];
    const mr = props[n..];
    try crippen_model.atomContribs(allocator, mol, logp, mr);
    return vsaOfContribs(allocator, mol, logp, mr);
}

/// `vsa` for Crippen contributions the caller already has
/// (`crippen.Model.atomContribs` or `contribsOfTypes`).
pub fn vsaOfContribs(allocator: Allocator, mol: *Mol, logp: []const f64, mr: []const f64) Allocator.Error!Vsa {
    var labute = try labuteContribs(allocator, mol);
    defer labute.deinit(allocator);
    const charges = try gasteiger.charges(allocator, mol);
    defer allocator.free(charges);

    var out: Vsa = undefined;
    assign(&out.peoe, &peoe_bins, labute.atoms, charges);
    assign(&out.smr, &smr_bins, labute.atoms, mr);
    assign(&out.slogp, &slogp_bins, labute.atoms, logp);
    return out;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Reference = struct {
    smi: []const u8,
    labute: f64,
    peoe: [14]f64,
    smr: [10]f64,
    slogp: [12]f64,
};

// rdMolDescriptors.CalcLabuteASA, PEOE_VSA_, SMR_VSA_ and SlogP_VSA_ of
// RDKit 2026.09.2.
const references = [_]Reference{
    // BEGIN
    .{ .smi = "CCO", .labute = 19.89842689442217, .peoe = .{ 5.106527394840706, 0.0, 0.0, 0.0, 0.0, 0.0, 6.923737199690624, 6.606881964512918, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 5.106527394840706, 0.0, 0.0, 0.0, 6.923737199690624, 6.606881964512918, 0.0, 0.0, 0.0, 0.0 }, .slogp = .{ 0.0, 11.713409359353623, 0.0, 0.0, 6.923737199690624, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .labute = 74.75705264447721, .peoe = .{ 9.843390348640755, 4.794537184071822, 4.794537184071822, 0.0, 0.0, 12.13273413692322, 12.13273413692322, 6.923737199690624, 0.0, 11.3129633249809, 0.0, 0.0, 0.0, 11.938610575903697 }, .smr = .{ 19.432464716784395, 0.0, 0.0, 0.0, 6.923737199690624, 0.0, 29.828919765543436, 0.0, 5.749511833283905, 11.938610575903697 }, .slogp = .{ 4.736862953800049, 17.045137970744403, 4.794537184071822, 0.0, 17.28172587545944, 24.26546827384644, 0.0, 0.0, 0.0, 0.0, 5.749511833283905, 0.0 } },
    .{ .smi = "C[N+](C)(C)C", .labute = 33.80388252781807, .peoe = .{ 4.483030857694624, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 28.19068793070876, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 4.483030857694624, 0.0, 0.0, 0.0, 0.0, 28.19068793070876, 0.0, 0.0, 0.0, 0.0 }, .slogp = .{ 0.0, 32.673718788403384, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "CC(=O)[O-]", .labute = 24.059948994465934, .peoe = .{ 9.901064578912528, 0.0, 0.0, 0.0, 0.0, 0.0, 6.923737199690624, 5.9693052879518484, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 9.901064578912528, 0.0, 0.0, 0.0, 6.923737199690624, 0.0, 0.0, 0.0, 0.0, 5.9693052879518484 }, .slogp = .{ 5.106527394840706, 5.9693052879518484, 4.794537184071822, 0.0, 6.923737199690624, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "NC(=[NH2+])c1ccccc1", .labute = 53.82158693017107, .peoe = .{ 0.0, 11.142951082953708, 0.0, 0.0, 0.0, 18.19910120538483, 12.13273413692322, 0.0, 5.563451491696996, 0.0, 0.0, 0.0, 5.835619785757269, 0.0 }, .smr = .{ 5.409283605791522, 0.0, 0.0, 5.733667477162185, 0.0, 0.0, 35.89528683400505, 0.0, 0.0, 5.835619785757269 }, .slogp = .{ 11.142951082953708, 5.835619785757269, 0.0, 0.0, 5.563451491696996, 30.33183534230805, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "c1ccc2[nH]ccc2c1", .labute = 53.322228072246475, .peoe = .{ 4.983978520947208, 0.0, 0.0, 0.0, 0.0, 18.19910120538483, 17.518958351388015, 11.713544289229338, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 0.0, 0.0, 4.983978520947208, 0.0, 0.0, 0.0, 36.52867891392113, 0.0, 0.0, 10.902924932081056 }, .slogp = .{ 0.0, 4.983978520947208, 0.0, 0.0, 0.0, 36.52867891392113, 0.0, 10.902924932081056, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "CS(=O)(=O)N", .labute = 30.83991761725735, .peoe = .{ 0.0, 0.0, 13.556770721936878, 0.0, 0.0, 0.0, 0.0, 0.0, 6.255769183511404, 0.0, 0.0, 10.023291153407584, 0.0, 0.0 }, .smr = .{ 8.417796984328938, 0.0, 0.0, 5.138973737607942, 0.0, 6.255769183511404, 0.0, 0.0, 0.0, 10.023291153407584 }, .slogp = .{ 5.138973737607942, 14.673566167840342, 10.023291153407584, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "O=S(C)C", .labute = 28.47844734580207, .peoe = .{ 0.0, 4.208898492164469, 0.0, 0.0, 0.0, 0.0, 0.0, 23.311107409927118, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 4.208898492164469, 0.0, 0.0, 0.0, 0.0, 12.511538367022808, 0.0, 0.0, 0.0, 10.799569042904308 }, .slogp = .{ 0.0, 16.720436859187277, 10.799569042904308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .labute = 128.30354975942075, .peoe = .{ 30.470408426148595, 9.090846809503173, 19.516983847772952, 0.0, 0.0, 0.0, 0.0, 0.0, 12.934202039277459, 30.155919955625706, 17.692941169337626, 0.0, 0.0, 7.822697123132171 }, .smr = .{ 33.825536395629555, 0.0, 19.51903521063298, 0.0, 24.539800333979777, 12.340549441675103, 12.654640149529083, 0.0, 0.0, 24.804437839351188 }, .slogp = .{ 5.733667477162185, 64.43769433357716, 13.825658400443196, 0.0, 6.22790117073487, 12.654640149529083, 0.0, 11.16387793838399, 0.0, 5.817862777835028, 0.0, 7.822697123132171 } },
    .{ .smi = "FC(F)(F)c1ccccc1Cl", .labute = 66.59621766955394, .peoe = .{ 0.0, 0.0, 0.0, 13.171245143024459, 0.0, 23.733674027155736, 12.13273413692322, 0.0, 10.586084805438322, 0.0, 0.0, 0.0, 0.0, 6.176298517443475 }, .smr = .{ 13.171245143024459, 0.0, 0.0, 0.0, 6.176298517443475, 0.0, 34.85155307928476, 0.0, 0.0, 11.600939890232516 }, .slogp = .{ 0.0, 0.0, 6.176298517443475, 0.0, 5.563451491696996, 24.26546827384644, 5.022633313741326, 0.0, 0.0, 13.171245143024459, 0.0, 11.600939890232516 } },
    .{ .smi = "C#N", .labute = 13.131830709298267, .peoe = .{ 0.0, 0.0, 5.261891554738487, 0.0, 0.0, 0.0, 0.0, 6.572136889556889, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 0.0, 5.261891554738487, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.572136889556889, 0.0 }, .slogp = .{ 0.0, 0.0, 0.0, 11.834028444295376, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "[Na+].[Cl-]", .labute = 41.93497063516508, .peoe = .{ 12.407033161179976, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 29.557286032607934 }, .smr = .{ 41.96431919378791, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, .slogp = .{ 41.96431919378791, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    .{ .smi = "C=CC=O", .labute = 24.941054324482277, .peoe = .{ 0.0, 4.794537184071822, 0.0, 0.0, 0.0, 6.578935683598497, 6.076020106833881, 0.0, 0.0, 6.2861605231295545, 0.0, 0.0, 0.0, 0.0 }, .smr = .{ 4.794537184071822, 0.0, 0.0, 0.0, 0.0, 0.0, 12.654955790432378, 0.0, 0.0, 6.2861605231295545 }, .slogp = .{ 0.0, 6.2861605231295545, 4.794537184071822, 0.0, 0.0, 12.654955790432378, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } },
    // END
};

test "surface areas agree with RDKit" {
    var model = try crippen.Model.init(testing.allocator);
    defer model.deinit();
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        try testing.expectApproxEqAbs(ref.labute, try labuteAsa(testing.allocator, &m), 1e-9);
        const got = try vsa(testing.allocator, &m, &model);
        for (ref.peoe, got.peoe) |e, g| try testing.expectApproxEqAbs(e, g, 1e-9);
        for (ref.smr, got.smr) |e, g| try testing.expectApproxEqAbs(e, g, 1e-9);
        for (ref.slogp, got.slogp) |e, g| try testing.expectApproxEqAbs(e, g, 1e-9);
    }
}
