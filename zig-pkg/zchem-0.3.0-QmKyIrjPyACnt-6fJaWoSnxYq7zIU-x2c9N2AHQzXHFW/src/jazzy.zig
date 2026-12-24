//! Hydrogen-bond strengths and hydration free energy after the Jazzy
//! package (AstraZeneca; G. M. Ghiandoni and E. Caldeweyher, Sci. Rep. 2023,
//! 13, 4143), version 0.1.3: `jazzy/core.py` and the routes of
//! `jazzy/api.py`, function by function (each function names its
//! counterpart).
//!
//! Jazzy takes a conformer with its hydrogens as atoms, computes kallisto's
//! EEQ partial charges (`kallisto.zig`) and from them, per atom,
//!
//! - `sdc`, `sdx`: the donor strength of a hydrogen on carbon, or on
//!   another atom,
//! - `sa`: the acceptor strength of one lone pair of a heavy atom,
//!
//! scaled so that the hydrogens and the lone pairs of water come out near
//! 1. Three sums over the atoms give the apolar, polar and interaction
//! parts of the free energy of hydration (kJ/mol) with eleven fitted
//! parameters (`Params`).
//!
//! What the molecule must be: hydrogens as atoms (no hydrogen counts left
//! on any atom), coordinates for every atom, elements hydrogen to radon.
//! `embed.embed` returns such a molecule, and so does an SD file read with
//! `remove_hs = false`. Jazzy's own conformer for a SMILES is RDKit's (ETDG,
//! seed 11, no minimization), which zchem does not reproduce; on the same
//! coordinates the numbers agree (`scripts/compare_jazzy.py`).
//!
//! As in Jazzy, the per-atom values are rounded to four decimals before the
//! sums and the energies are computed from them, positions are taken with
//! six decimals in Angstrom (Jazzy hands RDKit's XYZ block to kallisto) and
//! the charges are those of a neutral molecule whatever its formal charges
//! (`Options.charge` changes that).

const std = @import("std");
const libm = @import("libm.zig");
const kallisto = @import("kallisto.zig");
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const rdkit_props = @import("rdkit_props.zig");
const relevant_cycles = @import("relevant_cycles.zig");
const Allocator = std.mem.Allocator;

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const Hybridization = rdkit_props.Hybridization;

/// The parameters of the model: Jazzy's `Config` and the defaults of
/// `calculate_polar_strength_map`.
pub const Params = struct {
    /// Apolar part: constant, surface, ring, and the two pi terms (per
    /// p orbital of an sp atom, per sp2 atom).
    g0: f64 = 1.884,
    gs: f64 = 0.0467,
    gr: f64 = -3.643,
    gpi1: f64 = -1.602,
    gpi2: f64 = -1.174,
    /// Polar part: donor and acceptor weights and exponents.
    gd: f64 = -0.908,
    ga: f64 = -16.131,
    expd: f64 = 0.50,
    expa: f64 = 0.34,
    /// Interaction part: weight, and the factor of 1-4 pairs.
    gi: f64 = 4.9996,
    f: f64 = 0.514,
    /// Donor and acceptor scale (water gives 1) and the reduction of a
    /// neighbour's charge per bond.
    d: f64 = 6.1475,
    a: f64 = -2.2316,
    t: f64 = 0.274,
};

pub const Options = struct {
    params: Params = .{},
    /// Total charge of the EEQ charges. Jazzy always passes 0.
    charge: f64 = 0,
    /// Compute the free energy too (`only_strengths=False`).
    free_energy: bool = true,
};

pub const Error = error{
    /// The molecule has no coordinates.
    NoCoordinates,
    /// A coordinate is not a finite number.
    InvalidCoordinates,
    /// An atom carries a hydrogen count: add the hydrogens as atoms first.
    ImplicitHydrogens,
    /// An element outside hydrogen to radon.
    UnsupportedElement,
    /// kallisto's charge equations have no solution.
    ChargesFailed,
    /// A polarizability is not a number (a coordination number far from
    /// every reference system of the element).
    PolarizabilityFailed,
    /// An atom has more bonds than valence electrons (Jazzy's
    /// `NegativeLonePairsError`); only raised for the free energy.
    NegativeLonePairs,
    /// A part of the free energy is not a finite number.
    FreeEnergyFailed,
} || Allocator.Error;

/// One entry of Jazzy's atomic map.
pub const AtomValues = struct {
    atomic_num: u8,
    formal_charge: i8,
    /// EEQ partial charge.
    eeq: f64,
    /// Static polarizability, atomic units.
    alp: f64,
    hybridization: Hybridization,
    lone_pairs: i32,
    sdc: f64,
    sdx: f64,
    sa: f64,
};

/// The parts of the free energy of hydration in kJ/mol, rounded to four
/// decimals as `molecular_vector_from_smiles` returns them. `total` is the
/// rounded sum of the three parts before rounding (`dgtot`,
/// `deltag_from_smiles`).
pub const FreeEnergy = struct {
    apolar: f64,
    polar: f64,
    interaction: f64,
    total: f64,
};

pub const Result = struct {
    allocator: Allocator,
    atoms: []AtomValues,
    /// Sums of the strengths over the atoms.
    sdc: f64,
    sdx: f64,
    sa: f64,
    free_energy: ?FreeEnergy,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.atoms);
        self.* = undefined;
    }
};

/// Python's `round(x, 4)` up to ties in the last binary place; never -0.
fn round4(x: f64) f64 {
    const r = @round(x * 1e4) / 1e4;
    return if (r == 0) 0 else r;
}

/// `get_lone_pairs`: outer electrons minus explicit valence minus formal
/// charge, halved towards zero (so it can be negative).
fn lonePairs(mol: *const Mol, idx: AtomIdx) i32 {
    const atom = mol.atoms.items[idx];
    const outer: i32 = element.outerElectrons(atom.atomic_num);
    const unavailable: i32 = valence.calcExplicit(mol, idx, false) catch unreachable;
    const free = outer - unavailable - atom.formal_charge;
    return @divTrunc(free, 2);
}

/// The neighbours Jazzy sums charges over, as `get_atom_and_nbrs_idxs_dict`
/// builds them: `alpha` the bonded atoms; `beta` their other neighbours,
/// one entry per path (the atom across a four-membered ring twice, the
/// partners in a three-membered ring among them); `gamma` the neighbours of
/// the beta atoms that are not alpha atoms, each once (the atom itself
/// among them in a three-membered ring).
const Shells = struct {
    alpha: std.ArrayList(AtomIdx) = .empty,
    beta: std.ArrayList(AtomIdx) = .empty,
    gamma: std.ArrayList(AtomIdx) = .empty,

    fn deinit(self: *Shells, allocator: Allocator) void {
        self.alpha.deinit(allocator);
        self.beta.deinit(allocator);
        self.gamma.deinit(allocator);
    }

    fn build(self: *Shells, allocator: Allocator, mol: *const Mol, idx: AtomIdx) Allocator.Error!void {
        self.alpha.clearRetainingCapacity();
        self.beta.clearRetainingCapacity();
        self.gamma.clearRetainingCapacity();
        for (mol.bondsOf(idx)) |bi| try self.alpha.append(allocator, mol.neighbor(idx, bi));
        for (self.alpha.items) |a| {
            for (mol.bondsOf(a)) |bi| {
                const b = mol.neighbor(a, bi);
                if (b != idx) try self.beta.append(allocator, b);
            }
        }
        for (self.beta.items) |b| {
            for (mol.bondsOf(b)) |bi| {
                const c = mol.neighbor(b, bi);
                if (std.mem.indexOfScalar(AtomIdx, self.alpha.items, c) != null) continue;
                if (std.mem.indexOfScalar(AtomIdx, self.gamma.items, c) != null) continue;
                try self.gamma.append(allocator, c);
            }
        }
    }
};

fn sumCharges(idxs: []const AtomIdx, charges: []const f64) f64 {
    var sum: f64 = 0;
    for (idxs) |i| sum += charges[i];
    return sum;
}

/// `calculate_q_and_delta_q` (equation 9 of Gerber's model): the charge of
/// the atom plus the damped charges of its three shells.
fn chargeWithShells(shells: *const Shells, idx: AtomIdx, charges: []const f64, t: f64) f64 {
    const q_delta = t * sumCharges(shells.alpha.items, charges) +
        (t * t) * sumCharges(shells.beta.items, charges) +
        (t * t * t) * sumCharges(shells.gamma.items, charges);
    return charges[idx] + q_delta;
}

fn hasHydrogenNeighbor(mol: *const Mol, idx: AtomIdx) bool {
    for (mol.bondsOf(idx)) |bi| {
        if (mol.atoms.items[mol.neighbor(idx, bi)].atomic_num == 1) return true;
    }
    return false;
}

/// `interaction_strength`.
fn interactionStrength(atom: AtomValues, expa: f64) f64 {
    if (atom.lone_pairs == 0) return 0;
    return atom.sa * libm.pow(@floatFromInt(atom.lone_pairs), expa);
}

/// The atomic map, the strength sums and, with `Options.free_energy`, the
/// free energy of hydration of a molecule with its hydrogens as atoms and
/// coordinates. The molecule is taken as mutable only for its ring cache.
pub fn compute(allocator: Allocator, mol: *Mol, options: Options) Error!Result {
    const n = mol.numAtoms();
    const positions = mol.coords orelse return error.NoCoordinates;
    const p = options.params;

    const numbers = try allocator.alloc(u8, n);
    defer allocator.free(numbers);
    for (mol.atoms.items, numbers) |atom, *z| {
        if (atom.totalHs() != 0) return error.ImplicitHydrogens;
        if (!kallisto.supports(atom.atomic_num)) return error.UnsupportedElement;
        z.* = atom.atomic_num;
    }

    // `kallisto_molecule_from_rdkit_molecule`: the XYZ block's six decimals,
    // in Bohr.
    const coords = try allocator.alloc(kallisto.Coord, n);
    defer allocator.free(coords);
    for (positions, coords) |from, *to| {
        for (from, to) |v, *b| {
            // Checked here: a comparison with a NaN is false, so one would
            // pass every distance cutoff below and come out as a number.
            if (!std.math.isFinite(v)) return error.InvalidCoordinates;
            b.* = (@round(v * 1e6) / 1e6) / kallisto.bohr;
        }
    }

    const work = try allocator.alloc(f64, 4 * @as(usize, n));
    defer allocator.free(work);
    const cns = work[0..n];
    const charges = work[n .. 2 * n];
    const alps = work[2 * n .. 3 * n];
    const radii = work[3 * n ..];
    kallisto.coordinationNumbers(numbers, coords, cns);
    kallisto.eeqCharges(allocator, numbers, coords, cns, options.charge, charges) catch |err| switch (err) {
        error.UnsupportedElement => unreachable,
        else => |e| return e,
    };
    kallisto.polarizabilities(numbers, cns, charges, alps);
    for (alps) |alp| if (!std.math.isFinite(alp)) return error.PolarizabilityFailed;

    const hyb = try rdkit_props.hybridizations(allocator, mol);
    defer allocator.free(hyb);

    var shells: Shells = .{};
    defer shells.deinit(allocator);

    // `calculate_polar_strength_map`.
    const atoms = try allocator.alloc(AtomValues, n);
    errdefer allocator.free(atoms);
    for (atoms, 0..) |*out, i| {
        const idx: AtomIdx = @intCast(i);
        const atom = mol.atoms.items[i];
        out.* = .{
            .atomic_num = atom.atomic_num,
            .formal_charge = atom.formal_charge,
            .eeq = round4(charges[i]),
            .alp = round4(alps[i]),
            .hybridization = hyb[i],
            .lone_pairs = 0,
            .sdc = 0,
            .sdx = 0,
            .sa = 0,
        };
        if (atom.atomic_num == 1) {
            // Donor strength (equation 10), by what the hydrogen is on.
            const bonds = mol.bondsOf(idx);
            if (bonds.len == 0) continue;
            try shells.build(allocator, mol, idx);
            const sd = round4(p.d * chargeWithShells(&shells, idx, charges, p.t));
            if (mol.atoms.items[mol.neighbor(idx, bonds[0])].atomic_num == 6) {
                out.sdc = sd;
            } else {
                out.sdx = sd;
            }
        } else {
            out.lone_pairs = lonePairs(mol, idx);
            if (out.lone_pairs > 0) {
                // Acceptor strength (equations 12 and 13).
                try shells.build(allocator, mol, idx);
                out.sa = round4(p.a * chargeWithShells(&shells, idx, charges, p.t));
            }
        }
    }

    // `sum_atomic_map`.
    var result: Result = .{ .allocator = allocator, .atoms = atoms, .sdc = 0, .sdx = 0, .sa = 0, .free_energy = null };
    for (atoms) |a| {
        result.sdc += a.sdc;
        result.sdx += a.sdx;
        result.sa += a.sa;
    }
    result.sdc = round4(result.sdc);
    result.sdx = round4(result.sdx);
    result.sa = round4(result.sa);
    if (!options.free_energy) return result;

    // `calculate_delta_apolar` (equations 7 and 8): the surface of each
    // heavy atom's sphere left free by its heavy neighbours, rings and pi
    // orbitals. The radii come from the rounded polarizabilities.
    for (atoms, alps) |a, *alp| alp.* = a.alp;
    kallisto.vdwRadiiRahm(numbers, alps, kallisto.bohr, radii);
    var ns: f64 = 0;
    var sp: f64 = 0;
    var sp2: f64 = 0;
    for (atoms, 0..) |a, i| {
        switch (a.hybridization) {
            .sp => sp += 2,
            .sp2 => sp2 += 1,
            else => {},
        }
        if (a.atomic_num == 1) continue;
        var heavy: f64 = 0;
        for (mol.bondsOf(@intCast(i))) |bi| {
            if (mol.atoms.items[mol.neighbor(@intCast(i), bi)].atomic_num != 1) heavy += 1;
        }
        const places: f64 = @floatFromInt(@as(u32, @backingInt(a.hybridization)) + 1);
        const bracket = 1 - heavy / places;
        ns += 4 * std.math.pi * (radii[i] * radii[i]) * bracket;
    }
    var rings = try relevant_cycles.ofMol(allocator, mol);
    const ring_count: f64 = @floatFromInt(rings.numRings());
    rings.deinit();
    var dga = p.g0;
    dga += p.gs * ns;
    dga += p.gr * ring_count;
    dga += sp * p.gpi1;
    dga += sp2 * p.gpi2;

    // `calculate_delta_polar` (equation 14): per heavy atom, the mean
    // donor strength of its hydrogens and the acceptor strength of its
    // lone pairs, each with a power of their number.
    var don: f64 = 0;
    var acc: f64 = 0;
    for (atoms, 0..) |a, i| {
        if (a.atomic_num == 1) continue;
        var nh: f64 = 0;
        var sdi: f64 = 0;
        for (mol.bondsOf(@intCast(i))) |bi| {
            const nbr = atoms[mol.neighbor(@intCast(i), bi)];
            if (nbr.atomic_num != 1) continue;
            sdi += nbr.sdx + nbr.sdc;
            nh += 1;
        }
        if (nh > 0) sdi = sdi / nh;
        if (a.lone_pairs < 0) return error.NegativeLonePairs;
        don += sdi * libm.pow(nh, p.expd);
        acc += a.sa * libm.pow(@floatFromInt(a.lone_pairs), p.expa);
    }
    const dgp = p.gd * don + p.ga * acc;

    // `calculate_delta_interaction` (equation 15): pairs of acceptors
    // without hydrogens, one to three bonds apart.
    var dgi: f64 = 0;
    for (atoms, 0..) |a, i| {
        const idx: AtomIdx = @intCast(i);
        const s_origin = interactionStrength(a, p.expa);
        if (hasHydrogenNeighbor(mol, idx)) continue;
        try shells.build(allocator, mol, idx);
        for (shells.alpha.items) |v| {
            if (hasHydrogenNeighbor(mol, v)) continue;
            dgi += s_origin * interactionStrength(atoms[v], p.expa);
        }
        for (shells.beta.items) |v| {
            if (hasHydrogenNeighbor(mol, v)) continue;
            dgi += s_origin * interactionStrength(atoms[v], p.expa);
        }
        for (shells.gamma.items) |v| {
            if (hasHydrogenNeighbor(mol, v)) continue;
            dgi += p.f * s_origin * interactionStrength(atoms[v], p.expa);
        }
    }
    dgi = p.gi * dgi;

    for ([_]f64{ dga, dgp, dgi }) |v| if (!std.math.isFinite(v)) return error.FreeEnergyFailed;
    result.free_energy = .{
        .apolar = round4(dga),
        .polar = round4(dgp),
        .interaction = round4(dgi),
        .total = round4(dga + dgp + dgi),
    };
    return result;
}

const testing = std.testing;
const sdf = @import("sdf.zig");

const reference_sdf = @embedFile("testdata/jazzy_reference.sdf");

fn field(record: *const sdf.Record, name: []const u8) ![]const u8 {
    for (record.fields) |f| if (std.mem.eql(u8, f.name, name)) return f.value;
    return error.MissingField;
}

// Jazzy 0.1.3 (kallisto 1.0.10, RDKit 2024.03.1) on the conformers of
// `testdata/jazzy_reference.sdf`, written by `scripts/gen_jazzy_testdata.py`:
// the molecular vector in data fields, the atomic map as one line per atom.
test "agrees with Jazzy on its own conformers" {
    var reader: std.Io.Reader = .fixed(reference_sdf);
    var records = sdf.Reader.init(testing.allocator, &reader, .{ .remove_hs = false });
    defer records.deinit();
    var count: usize = 0;
    while (try records.next()) |record_| {
        var record = record_;
        defer record.deinit();
        errdefer std.debug.print("record: {s}\n", .{record.name});
        count += 1;
        var r = try compute(testing.allocator, &record.mol, .{});
        defer r.deinit();
        const tolerance = 2e-4;
        const names = [_][]const u8{ "sdc", "sdx", "sa", "dga", "dgp", "dgi", "dgtot" };
        const fe = r.free_energy.?;
        const got = [_]f64{ r.sdc, r.sdx, r.sa, fe.apolar, fe.polar, fe.interaction, fe.total };
        for (names, got) |name, value| {
            const expected = try std.fmt.parseFloat(f64, try field(&record, name));
            errdefer std.debug.print("{s}: expected {d}, got {d}\n", .{ name, expected, value });
            try testing.expectApproxEqAbs(expected, value, tolerance);
        }
        var lines = std.mem.tokenizeScalar(u8, try field(&record, "atoms"), '\n');
        for (r.atoms, 0..) |a, i| {
            errdefer std.debug.print("atom {d}\n", .{i});
            var parts = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
            try testing.expectApproxEqAbs(try std.fmt.parseFloat(f64, parts.next().?), a.eeq, tolerance);
            try testing.expectApproxEqAbs(try std.fmt.parseFloat(f64, parts.next().?), a.alp, tolerance);
            try testing.expectEqual(try std.fmt.parseInt(i32, parts.next().?, 10), a.lone_pairs);
            try testing.expectApproxEqAbs(try std.fmt.parseFloat(f64, parts.next().?), a.sdc, tolerance);
            try testing.expectApproxEqAbs(try std.fmt.parseFloat(f64, parts.next().?), a.sdx, tolerance);
            try testing.expectApproxEqAbs(try std.fmt.parseFloat(f64, parts.next().?), a.sa, tolerance);
            if (a.atomic_num != 1) {
                try testing.expectEqual(try std.fmt.parseInt(u8, parts.next().?, 10), @backingInt(a.hybridization));
            }
        }
    }
    try testing.expect(count >= 20);
}

test "what the molecule must be" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.NoCoordinates, compute(testing.allocator, &m, .{}));
    const flat = try testing.allocator.alloc(mol_mod.Coord, m.numAtoms());
    defer testing.allocator.free(flat);
    for (flat, 0..) |*c, i| c.* = .{ @floatFromInt(i), 0, 0 };
    try m.setCoords(flat, true);
    try testing.expectError(error.ImplicitHydrogens, compute(testing.allocator, &m, .{}));
}

test "coordinates that are not numbers are refused" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "O", .{});
    defer m.deinit();
    var e = try root.embed.embed(testing.allocator, &m, .{});
    defer e.deinit();
    const good = try testing.allocator.dupe(mol_mod.Coord, e.coords.?);
    defer testing.allocator.free(good);
    const bad = try testing.allocator.alloc(mol_mod.Coord, good.len);
    defer testing.allocator.free(bad);
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |value| {
        for (0..good.len) |atom| {
            for (0..3) |axis| {
                @memcpy(bad, good);
                bad[atom][axis] = value;
                try e.setCoords(bad, true);
                try testing.expectError(error.InvalidCoordinates, compute(testing.allocator, &e, .{}));
                try testing.expectError(error.InvalidCoordinates, compute(testing.allocator, &e, .{ .free_energy = false }));
            }
        }
    }
    try e.setCoords(good, true);
    var r = try compute(testing.allocator, &e, .{});
    defer r.deinit();
    for (r.atoms) |a| {
        for ([_]f64{ a.eeq, a.alp, a.sdc, a.sdx, a.sa }) |v| try testing.expect(std.math.isFinite(v));
    }
    const f = r.free_energy.?;
    for ([_]f64{ r.sdc, r.sdx, r.sa, f.apolar, f.polar, f.interaction, f.total }) |v| try testing.expect(std.math.isFinite(v));
}

test "strengths without the free energy" {
    const root = @import("root.zig");
    var m = try root.parseSmiles(testing.allocator, "O", .{});
    defer m.deinit();
    var e = try root.embed.embed(testing.allocator, &m, .{});
    defer e.deinit();
    var r = try compute(testing.allocator, &e, .{ .free_energy = false });
    defer r.deinit();
    try testing.expectEqual(@as(?FreeEnergy, null), r.free_energy);
    try testing.expectEqual(@as(i32, 2), r.atoms[0].lone_pairs);
    // Water is the unit of both scales.
    try testing.expectApproxEqAbs(@as(f64, 1), r.atoms[0].sa, 0.05);
    try testing.expectApproxEqAbs(@as(f64, 2), r.sdx, 0.1);
    try testing.expectEqual(@as(f64, 0), r.sdc);
}
