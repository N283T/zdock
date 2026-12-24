//! Molecular hashes after RDKit's `rdMolHash.MolHash` (NextMove Software's
//! `Code/GraphMol/MolHash/hashfunctions.cpp`).
//!
//! Every hash is a string. Most of them are the canonical SMILES of the
//! molecule after a function-specific simplification (all atoms anonymous,
//! all bonds single, side chains cut off, mobile hydrogens moved out of the
//! graph, ...), with a suffix for what the simplification took away
//! (`_<hydrogens>_<charge>`). Two molecules have the same hash exactly when
//! the simplified graphs are the same; the text is zchem's canonical SMILES,
//! so it differs from RDKit's as a string while meaning the same thing.
//!
//! The simplified molecule is described the way RDKit describes it: every
//! hydrogen is explicit (no implicit hydrogens anywhere), so an atom that
//! lost a bond is a radical and is written in brackets (`C[C]([O])N`).
//!
//! Where RDKit's result depends on the order of an atom's bonds (it keeps a
//! chirality tag when a neighbour is replaced, so the same molecule written
//! in another order gives another hash), zchem keeps the geometry instead:
//! the new neighbour takes the place of the old one. See
//! `docs/rdkit-differences.md`, "Molecular hashes".

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const valence = @import("valence.zig");
const stereo = @import("stereo.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const smiles_writer = @import("smiles_writer.zig");
const rings = @import("rings.zig");
const canon = @import("canon.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const query_mod = @import("query.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

pub const Error = Allocator.Error;

/// The hash functions of `rdMolHash.HashFunction`.
pub const Function = enum {
    anonymous_graph,
    element_graph,
    canonical_smiles,
    murcko_scaffold,
    extended_murcko,
    mol_formula,
    atom_bond_counts,
    degree_vector,
    mesomer,
    het_atom_tautomer,
    het_atom_protomer,
    redox_pair,
    regioisomer,
    net_charge,
    small_world_index_br,
    small_world_index_brl,
    arthor_substructure_order,
    het_atom_tautomer_v2,
    het_atom_protomer_v2,

    /// RDKit's name of the function (`HashFunction.HetAtomTautomer`).
    pub fn name(self: Function) []const u8 {
        return switch (self) {
            .anonymous_graph => "AnonymousGraph",
            .element_graph => "ElementGraph",
            .canonical_smiles => "CanonicalSmiles",
            .murcko_scaffold => "MurckoScaffold",
            .extended_murcko => "ExtendedMurcko",
            .mol_formula => "MolFormula",
            .atom_bond_counts => "AtomBondCounts",
            .degree_vector => "DegreeVector",
            .mesomer => "Mesomer",
            .het_atom_tautomer => "HetAtomTautomer",
            .het_atom_protomer => "HetAtomProtomer",
            .redox_pair => "RedoxPair",
            .regioisomer => "Regioisomer",
            .net_charge => "NetCharge",
            .small_world_index_br => "SmallWorldIndexBR",
            .small_world_index_brl => "SmallWorldIndexBRL",
            .arthor_substructure_order => "ArthorSubstructureOrder",
            .het_atom_tautomer_v2 => "HetAtomTautomerv2",
            .het_atom_protomer_v2 => "HetAtomProtomerv2",
        };
    }

    /// Looks a function up by RDKit's name, ignoring case and underscores.
    pub fn fromName(text: []const u8) ?Function {
        for (std.enums.values(Function)) |f| {
            if (eqlLoose(f.name(), text)) return f;
        }
        return null;
    }
};

fn eqlLoose(a: []const u8, b: []const u8) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (true) {
        while (i < a.len and a[i] == '_') i += 1;
        while (j < b.len and b[j] == '_') j += 1;
        if (i == a.len or j == b.len) return i == a.len and j == b.len;
        if (std.ascii.toLower(a[i]) != std.ascii.toLower(b[j])) return false;
        i += 1;
        j += 1;
    }
}

pub const Options = struct {
    /// Append the CXSMILES extension block with the enhanced stereo groups
    /// (RDKit's `useCxSmiles` with every other field skipped), for the
    /// functions that write a SMILES.
    cx_stereo_groups: bool = false,
};

/// The hash of `mol`, which must be sanitized. The caller owns the string.
pub fn hash(allocator: Allocator, mol: *const Mol, func: Function, options: Options) Error![]u8 {
    switch (func) {
        .het_atom_tautomer_v2, .het_atom_protomer_v2 => {
            var model = try Model.init(allocator);
            defer model.deinit();
            return hashImpl(allocator, mol, func, options, &model);
        },
        else => return hashImpl(allocator, mol, func, options, null),
    }
}

fn hashImpl(allocator: Allocator, mol: *const Mol, func: Function, options: Options, model: ?*const Model) Error![]u8 {
    var work = try prepare(allocator, mol);
    defer work.deinit();
    // RDKit keeps the conjugation flags of the bonds as they were when the
    // molecule was sanitized, whatever the hash does to the bond orders, and
    // the legal-centre test of its stereo perception reads them.
    const conj = try allocator.alloc(bool, work.numBonds());
    defer allocator.free(conj);
    stereo.findConjugatedBonds(&work, conj);
    return switch (func) {
        .anonymous_graph => anonymousGraph(allocator, &work, false, options, conj),
        .element_graph => anonymousGraph(allocator, &work, true, options, conj),
        .canonical_smiles => canonicalSmiles(allocator, mol, options),
        .murcko_scaffold => murckoScaffoldHash(allocator, &work, options, conj),
        .extended_murcko => extendedMurcko(allocator, &work, options, conj),
        .mol_formula => formula(allocator, &work),
        .atom_bond_counts => std.fmt.allocPrint(allocator, "{d},{d}", .{ work.numAtoms(), work.numBonds() }),
        .degree_vector => degreeVector(allocator, &work),
        .mesomer => mesomerHash(allocator, &work, true, options, conj),
        .redox_pair => mesomerHash(allocator, &work, false, options, conj),
        .het_atom_tautomer => tautomerHash(allocator, &work, false, options),
        .het_atom_protomer => tautomerHash(allocator, &work, true, options),
        .regioisomer => regioisomerHash(allocator, &work, options, conj),
        .net_charge => std.fmt.allocPrint(allocator, "{d}", .{netCharge(&work)}),
        .small_world_index_br => smallWorld(allocator, &work, false),
        .small_world_index_brl => smallWorld(allocator, &work, true),
        .arthor_substructure_order => arthorSubstructureOrder(allocator, &work),
        .het_atom_tautomer_v2 => tautomerHashV2(allocator, &work, false, options, model.?),
        .het_atom_protomer_v2 => tautomerHashV2(allocator, &work, true, options, model.?),
    };
}

// -- shared helpers ---------------------------------------------------------

/// RDKit's `NMRDKitSanitizeHydrogens` on a copy: every hydrogen of an atom
/// becomes an explicit count and no atom takes implicit ones. Coordinates
/// play no part in a hash.
fn prepare(allocator: Allocator, mol: *const Mol) Error!Mol {
    var work = try mol.clone(allocator);
    errdefer work.deinit();
    work.clearCoords();
    for (work.atoms.items) |*a| {
        a.explicit_hs = @intCast(a.totalHs());
        a.no_implicit = true;
        a.implicit_hs = 0;
    }
    valence.update(&work, false, null) catch unreachable;
    return work;
}

/// Recomputes valences without the strict check and the radical counts, as
/// `updatePropertyCache(false)` and `MolOps::assignRadicals` do.
fn refresh(mol: *Mol) void {
    valence.update(mol, false, null) catch unreachable;
    valence.assignRadicals(mol);
}

fn writeSmiles(allocator: Allocator, mol: *Mol, options: Options) Error![]u8 {
    return writeSmilesWith(allocator, mol, options, false);
}

fn writeSmilesWith(allocator: Allocator, mol: *Mol, options: Options, explicit: bool) Error![]u8 {
    return smiles_writer.write(allocator, mol, .{
        .cx = options.cx_stereo_groups,
        .cx_fields = .{ .coords = false, .stereo_groups = true, .radicals = false },
        .all_bonds_explicit = explicit,
        .all_hs_explicit = explicit,
    });
}

/// The end of every simplification: "we may have just destroyed some
/// stereocenters" (RDKit's comment), so valences and radicals are redone and
/// the stereo marks that no longer mean anything are dropped, then the SMILES
/// is written.
fn finish(allocator: Allocator, mol: *Mol, options: Options, conj: []const bool) Error![]u8 {
    return finishWith(allocator, mol, options, false, conj);
}

/// `finish`, writing every bond and hydrogen out (`allBondsExplicit` and
/// `allHsExplicit`, which the v2 tautomer hashes use).
fn finishExplicit(allocator: Allocator, mol: *Mol, options: Options, conj: []const bool) Error![]u8 {
    return finishWith(allocator, mol, options, true, conj);
}

fn finishWith(allocator: Allocator, mol: *Mol, options: Options, explicit: bool, conj: []const bool) Error![]u8 {
    mol.invalidateRings();
    // RDKit does not update the valences of the atoms it changed, and its
    // test whether a sulfur or selenium atom can be a stereocentre reads
    // them: a sulfoxide whose S=O went keeps its mark because the valence
    // is still 4. The valences of the atoms as they were (the ones last
    // computed, in `prepare`) stand in for the new ones during the test.
    const stale = try allocator.alloc(i8, mol.numAtoms());
    defer allocator.free(stale);
    for (mol.atoms.items, stale) |a, *v| v.* = a.explicit_valence;
    refresh(mol);
    for (mol.atoms.items, stale) |*a, v| {
        if ((a.atomic_num == 16 or a.atomic_num == 34) and a.chiral_tag != .none) a.explicit_valence = v;
    }
    try stereo.cleanupWith(allocator, mol, .{ .dummy_centers = true, .conjugated = conj });
    refresh(mol);
    return writeSmilesWith(allocator, mol, options, explicit);
}

fn clearBondStereo(b: *mol_mod.Bond) void {
    b.stereo = .none;
    b.dir = .none;
}

fn netCharge(mol: *const Mol) i32 {
    var q: i32 = 0;
    for (mol.atoms.items) |a| q += a.formal_charge;
    return q;
}

/// Hydrogens of an atom, counting hydrogen atoms in the graph out of it.
fn totalHs(mol: *const Mol, idx: AtomIdx) u32 {
    return mol.atoms.items[idx].totalHs();
}

// -- the simplest ----------------------------------------------------------

fn canonicalSmiles(allocator: Allocator, mol: *const Mol, options: Options) Error![]u8 {
    var work = try mol.clone(allocator);
    defer work.deinit();
    work.clearCoords();
    return writeSmiles(allocator, &work, options);
}

fn degreeVector(allocator: Allocator, mol: *const Mol) Error![]u8 {
    var v: [4]u32 = @splat(0);
    for (0..mol.numAtoms()) |i| {
        switch (mol.degree(@intCast(i))) {
            4 => v[0] += 1,
            3 => v[1] += 1,
            2 => v[2] += 1,
            1 => v[3] += 1,
            else => {},
        }
    }
    return std.fmt.allocPrint(allocator, "{d},{d},{d},{d}", .{ v[0], v[1], v[2], v[3] });
}

fn smallWorld(allocator: Allocator, mol: *const Mol, brl: bool) Error![]u8 {
    const acount = mol.numAtoms();
    const bcount = mol.numBonds();
    // Unsigned like RDKit's: a molecule with several fragments has fewer
    // bonds than atoms, and the count wraps around.
    const rcount: u32 = (bcount +% 1) -% acount;
    if (!brl) return std.fmt.allocPrint(allocator, "B{d}R{d}", .{ bcount, rcount });
    var lcount: u32 = 0;
    for (0..acount) |i| lcount += @intFromBool(mol.degree(@intCast(i)) == 2);
    return std.fmt.allocPrint(allocator, "B{d}R{d}L{d}", .{ bcount, rcount, lcount });
}

/// Symbols in the order of RDKit's `OrganicHillOrder` (carbon, hydrogen, the
/// rest alphabetically) and `InorganicHillOrder` (alphabetically).
const hill_orders = blk: {
    @setEvalBranchQuota(100_000);
    const n = element.max_atomic_num;
    var inorganic: [n]u8 = undefined;
    for (&inorganic, 0..) |*z, i| z.* = i + 1;
    const Ctx = struct {
        fn less(_: void, a: u8, b: u8) bool {
            return std.mem.lessThan(u8, element.symbol(a), element.symbol(b));
        }
    };
    std.mem.sort(u8, &inorganic, {}, Ctx.less);
    var organic: [n]u8 = undefined;
    organic[0] = 6;
    organic[1] = 1;
    var k: usize = 2;
    for (inorganic) |z| {
        if (z == 6 or z == 1) continue;
        organic[k] = z;
        k += 1;
    }
    break :blk .{ .organic = organic, .inorganic = inorganic };
};

const organic_hill_order: [element.max_atomic_num]u8 = hill_orders.organic;
const inorganic_hill_order: [element.max_atomic_num]u8 = hill_orders.inorganic;

/// `MolFormula`: Hill order with carbon first only when there is carbon,
/// then the net charge (`+`, `-`, `+2`).
fn formula(allocator: Allocator, mol: *const Mol) Error![]u8 {
    var hist: [element.max_atomic_num + 1]u32 = @splat(0);
    var charge: i32 = 0;
    for (mol.atoms.items) |a| {
        hist[a.atomic_num] += 1;
        hist[1] += a.totalHs();
        charge += a.formal_charge;
    }
    const order: []const u8 = if (hist[6] != 0) &organic_hill_order else &inorganic_hill_order;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (order) |z| {
        if (hist[z] == 0) continue;
        try out.appendSlice(allocator, element.symbol(z));
        if (hist[z] > 1) try out.print(allocator, "{d}", .{hist[z]});
    }
    if (charge != 0) {
        try out.append(allocator, if (charge > 0) '+' else '-');
        if (@abs(charge) > 1) try out.print(allocator, "{d}", .{@abs(charge)});
    }
    return out.toOwnedSlice(allocator);
}

fn countComponents(allocator: Allocator, mol: *const Mol) Error!u32 {
    const n = mol.numAtoms();
    const part = try allocator.alloc(u32, n);
    defer allocator.free(part);
    @memset(part, 0);
    var stack: std.ArrayList(AtomIdx) = .empty;
    defer stack.deinit(allocator);
    var count: u32 = 0;
    for (0..n) |start| {
        if (part[start] != 0) continue;
        count += 1;
        part[start] = count;
        try stack.append(allocator, @intCast(start));
        while (stack.pop()) |a| {
            for (mol.bondsOf(a)) |bi| {
                const nb = mol.neighbor(a, bi);
                if (part[nb] == 0) {
                    part[nb] = count;
                    try stack.append(allocator, nb);
                }
            }
        }
    }
    return count;
}

fn totalValence(a: Atom) u32 {
    const implicit: i32 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    return @intCast(@max(@as(i32, a.explicit_valence) + implicit, 0));
}

/// `ArthorSubstructureOrder`: counts packed into hex, in RDKit's field
/// widths and with its saturation.
fn arthorSubstructureOrder(allocator: Allocator, mol: *const Mol) Error![]u8 {
    var acount: u32 = mol.numAtoms();
    var bcount: u32 = mol.numBonds();
    var pcount: u32 = try countComponents(allocator, mol);
    var ccount: u32 = 0;
    var ocount: u32 = 0;
    var zcount: u32 = 0;
    var icount: u32 = 0;
    var qcount: u32 = 0;
    var rcount: u32 = 0;

    for (mol.atoms.items) |a| {
        const charge = a.formal_charge;
        const v = totalValence(a);
        switch (a.atomic_num) {
            6 => {
                ccount += 1;
                if (charge == 0 and v != 4) rcount += 1;
            },
            7, 15 => {
                ocount += 1;
                if (charge == 0 and v != 3 and v != 5) rcount += 1;
            },
            8 => {
                ocount += 1;
                if (charge != 0 and v != 2) rcount += 1;
            },
            9 => {
                ocount += 1;
                if (charge != 0 and v != 1) rcount += 1;
            },
            17, 35, 53 => {
                ocount += 1;
                if (charge == 0 and v != 1 and v != 3 and v != 5 and v != 7) rcount += 1;
            },
            16 => {
                ocount += 1;
                if (charge == 0 and v != 2 and v != 4 and v != 6) rcount += 1;
            },
            else => {},
        }
        zcount += a.atomic_num;
        if (a.isotope != 0) icount += 1;
        if (charge != 0) qcount += 1;
    }
    acount = @min(acount, 0xffff);
    bcount = @min(bcount, 0xffff);
    pcount = @min(pcount, 0xff);
    ccount = @min(ccount, 0xffff);
    ocount = @min(ocount, 0xffff);
    zcount = @min(zcount, 0xffffff);
    rcount = @min(rcount, 0xff);
    qcount = @min(qcount, 0xff);
    icount = @min(icount, 0xff);
    return std.fmt.allocPrint(allocator, "{x:0>4}{x:0>4}{x:0>2}{x:0>4}{x:0>4}{x:0>6}{x:0>2}{x:0>2}{x:0>2}", .{
        acount, bcount, pcount, ccount, ocount, zcount, rcount, qcount, icount,
    });
}

// -- anonymous and element graphs, mesomers ---------------------------------

/// Hydrogen count of `NormalizeHCount`: the lowest valence of the element
/// filled with hydrogens, whatever the real bonds and charge were.
fn normalizedHs(a: Atom, degree: u32) u8 {
    const d: i32 = @intCast(degree);
    const h: i32 = switch (a.atomic_num) {
        9, 17, 35, 53 => if (d < 1) 1 - d else 0,
        8, 16 => if (d < 2) 2 - d else 0,
        5 => if (d < 3) 3 - d else 0,
        7, 15 => if (d < 3) 3 - d else if (d == 4) 1 else 0,
        6 => if (d < 4) 4 - d else 0,
        else => 0,
    };
    return @intCast(h);
}

fn allSingle(mol: *Mol) void {
    for (mol.bonds.items) |*b| {
        b.order = .single;
        b.is_aromatic = false;
        clearBondStereo(b);
    }
}

fn anonymousGraph(allocator: Allocator, mol: *Mol, elem: bool, options: Options, conj: []const bool) Error![]u8 {
    for (mol.atoms.items, 0..) |*a, i| {
        a.is_aromatic = false;
        a.formal_charge = 0;
        if (!elem) {
            a.explicit_hs = 0;
            a.no_implicit = true;
            a.atomic_num = 0;
            a.isotope = 0;
        } else {
            a.explicit_hs = normalizedHs(a.*, mol.degree(@intCast(i)));
            a.no_implicit = true;
        }
    }
    allSingle(mol);
    return finish(allocator, mol, options, conj);
}

fn mesomerHash(allocator: Allocator, mol: *Mol, netq: bool, options: Options, conj: []const bool) Error![]u8 {
    var charge: i32 = 0;
    for (mol.atoms.items) |*a| {
        charge += a.formal_charge;
        a.is_aromatic = false;
        a.formal_charge = 0;
    }
    allSingle(mol);
    const text = try finish(allocator, mol, options, conj);
    if (!netq) return text;
    defer allocator.free(text);
    return withSuffix(allocator, text, "_{d}", .{charge});
}

/// `text` with `suffix` inserted before a CXSMILES block, if there is one:
/// RDKit appends the suffix to the SMILES and the extension after it.
fn withSuffix(allocator: Allocator, text: []const u8, comptime fmt: []const u8, args: anytype) Error![]u8 {
    const split = std.mem.indexOfScalar(u8, text, ' ') orelse text.len;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, text[0..split]);
    try out.print(allocator, fmt, args);
    try out.appendSlice(allocator, text[split..]);
    return out.toOwnedSlice(allocator);
}

// -- tautomers and protomers (v1) ---------------------------------------------

fn tautomerHash(allocator: Allocator, mol: *Mol, proto: bool, options: Options) Error![]u8 {
    const conj = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conj);
    stereo.findConjugatedBonds(mol, conj);

    var hcount: i32 = 0;
    var charge: i32 = 0;
    for (mol.atoms.items) |*a| {
        charge += a.formal_charge;
        a.is_aromatic = false;
        a.formal_charge = 0;
        if (a.atomic_num != 6) {
            hcount += a.explicit_hs;
            a.explicit_hs = 0;
        }
    }
    for (mol.bonds.items, conj) |*b, c| {
        if (b.order == .single) continue;
        const nc = mol.atoms.items[b.begin].atomic_num != 6 or mol.atoms.items[b.end].atomic_num != 6;
        if (c or nc) {
            b.order = .single;
            b.is_aromatic = false;
            clearBondStereo(b);
        }
    }
    const text = try finish(allocator, mol, options, conj);
    defer allocator.free(text);
    if (!proto) return withSuffix(allocator, text, "_{d}_{d}", .{ hcount, charge });
    return withSuffix(allocator, text, "_{d}", .{hcount - charge});
}

// -- editing helpers: removing atoms and cutting bonds -----------------------

/// What `rebuild` does to a bond.
const Cut = struct {
    /// Bond indices that are removed (together with their atoms' other
    /// bonds that lead to removed atoms, which the caller flags).
    drop: []const bool,
    /// Per bond: bit 0, a dummy atom takes the place of `begin`'s neighbour;
    /// bit 1, one takes the place of `end`'s. Only for dropped bonds.
    star: ?[]const u8 = null,
};

/// A copy of `src` without the atoms flagged in `remove_atom` and the bonds
/// flagged in `cut.drop` (and every bond of a removed atom). A dropped bond
/// with a star flag is replaced, in the same position of the atom's bond
/// list, by a bond to a new dummy atom; without it the atom takes a hydrogen
/// (its count grows by one, `hydrogen_for_bond` aside). Chirality tags keep
/// their meaning: a neighbour replaced by a star stays where it was, a
/// neighbour replaced by a hydrogen moves to the implicit-hydrogen position at
/// the end, which flips the tag when it has to pass an odd number of bonds.
fn rebuild(allocator: Allocator, src: *const Mol, remove_atom: []const bool, cut: Cut, conj: *std.ArrayList(bool)) Error!Mol {
    const n = src.numAtoms();
    const nb = src.numBonds();
    var out = Mol.init(allocator);
    errdefer out.deinit();

    const amap = try allocator.alloc(AtomIdx, n);
    defer allocator.free(amap);
    for (src.atoms.items, 0..) |a, i| {
        amap[i] = if (remove_atom[i]) mol_mod.removed_atom else try out.addAtom(a);
    }
    const bmap = try allocator.alloc(BondIdx, nb);
    defer allocator.free(bmap);
    var tmp: std.ArrayList(BondIdx) = .empty;
    defer tmp.deinit(allocator);

    // Bonds that stay, in index order.
    for (src.bonds.items, 0..) |b, bi| {
        const gone = remove_atom[b.begin] or remove_atom[b.end] or cut.drop[bi];
        if (gone) {
            bmap[bi] = mol_mod.removed_atom;
            continue;
        }
        const idx = try out.addBond(amap[b.begin], amap[b.end], b.order);
        var copy = b;
        copy.begin = amap[b.begin];
        copy.end = amap[b.end];
        out.bonds.items[idx] = copy;
        bmap[bi] = idx;
    }
    // Stars and their bonds.
    const star_bond = try allocator.alloc([2]BondIdx, nb);
    defer allocator.free(star_bond);
    for (star_bond) |*s| s.* = .{ mol_mod.removed_atom, mol_mod.removed_atom };
    // The stars, as stand-ins for the neighbours they replace (for the
    // atropisomer marks).
    var stand_ins: std.ArrayList(atrop.Replacement) = .empty;
    defer stand_ins.deinit(allocator);
    if (cut.star) |stars| {
        for (src.bonds.items, 0..) |b, bi| {
            if (!cut.drop[bi] or remove_atom[b.begin] or remove_atom[b.end]) continue;
            const ends = [2]AtomIdx{ b.begin, b.end };
            for (ends, 0..) |end, k| {
                if (stars[bi] & (@as(u8, 1) << @intCast(k)) == 0) continue;
                const s = try out.addAtom(.{ .atomic_num = 0, .no_implicit = true });
                star_bond[bi][k] = try out.addBond(amap[end], s, .single);
                try stand_ins.append(allocator, .{ .end = end, .nbr = ends[1 - k], .atom = s });
            }
        }
    }
    // The conjugation flags travel with their bonds; a bond to a new dummy
    // atom is not conjugated.
    {
        var moved: std.ArrayList(bool) = .empty;
        errdefer moved.deinit(allocator);
        try moved.appendNTimes(allocator, false, out.numBonds());
        for (bmap, 0..) |nbi, bi| {
            if (nbi != mol_mod.removed_atom) moved.items[nbi] = conj.items[bi];
        }
        conj.deinit(allocator);
        conj.* = moved;
    }
    // Adjacency in the original order, a star bond in the place of the bond
    // it replaces. The new stars keep the one bond `addBond` gave them.
    for (src.atoms.items, 0..) |a, i| {
        if (remove_atom[i]) continue;
        const list = &out.adjacency.items[amap[i]];
        list.clearRetainingCapacity();
        var flips: u32 = 0;
        const bonds = src.bondsOf(@intCast(i));
        for (bonds, 0..) |bi, pos| {
            if (bmap[bi] != mol_mod.removed_atom) {
                try list.append(allocator, bmap[bi]);
                continue;
            }
            const k = endOf(src, bi, @intCast(i));
            if (star_bond[bi][k] != mol_mod.removed_atom) {
                try list.append(allocator, star_bond[bi][k]);
                continue;
            }
            // Gone: a hydrogen takes its place, at the end of the bond list.
            // It passes every later bond that is still there.
            if (a.chiral_tag == .none) continue;
            for (bonds[pos + 1 ..]) |later| {
                if (bmap[later] != mol_mod.removed_atom or star_bond[later][endOf(src, later, @intCast(i))] != mol_mod.removed_atom) flips += 1;
            }
        }
        if (flips % 2 == 1) out.atoms.items[amap[i]].chiral_tag = a.chiral_tag.flipped();
    }
    // A cis/trans mark that refers to an atom that is gone moves to the other
    // substituent of that end of the double bond (which flips it), or goes
    // when there is none.
    for (src.bonds.items, 0..) |b, bi| {
        if (bmap[bi] == mol_mod.removed_atom) continue;
        const nbond = &out.bonds.items[bmap[bi]];
        if (b.stereo == .none) continue;
        var refs = b.stereo_atoms;
        var mark = b.stereo;
        ends: for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
            if (!remove_atom[refs[k]]) continue;
            var other: ?AtomIdx = null;
            for (src.bondsOf(end)) |ob| {
                if (ob == bi or cut.drop[ob]) continue;
                const cand = src.neighbor(end, ob);
                if (cand != refs[k] and !remove_atom[cand]) other = cand;
            }
            if (other) |o| {
                refs[k] = o;
                mark = if (mark == .cis) .trans else .cis;
            } else {
                clearBondStereo(nbond);
                mark = .none;
                break :ends;
            }
        }
        if (mark != .none) {
            nbond.stereo = mark;
            nbond.stereo_atoms = .{ amap[refs[0]], amap[refs[1]] };
        }
    }
    // Atropisomer marks, expressed for the new bond lists: a neighbour
    // replaced by a star keeps its place, one replaced by a hydrogen hands
    // the reference to the other substituent.
    atrop.carryMarks(src, &out, amap, stand_ins.items);
    nontetrahedral.carryMarks(src, &out, amap, stand_ins.items);
    if (src.stereo_groups.items.len != 0) {
        for (src.stereo_groups.items) |g| try out.addStereoGroup(g.kind, g.id, g.atoms);
        try out.remapStereoGroups(amap);
    }
    return out;
}

fn endOf(mol: *const Mol, bond: BondIdx, atom: AtomIdx) usize {
    return if (mol.bonds.items[bond].begin == atom) 0 else 1;
}

// -- scaffolds ----------------------------------------------------------------

fn bondOrderForHs(o: mol_mod.BondOrder) u8 {
    return switch (o) {
        .aromatic, .single => 1,
        .double => 2,
        .triple => 3,
        .quadruple => 4,
        else => 0,
    };
}

/// `MurckoScaffold`: terminal atoms are removed again and again, each leaving
/// its bond order in hydrogens on its neighbour.
fn murckoScaffoldHash(allocator: Allocator, mol: *Mol, options: Options, conj_in: []const bool) Error![]u8 {
    var current = try mol.clone(allocator);
    defer current.deinit();
    var conj: std.ArrayList(bool) = .empty;
    defer conj.deinit(allocator);
    try conj.appendSlice(allocator, conj_in);
    while (true) {
        const n = current.numAtoms();
        const remove = try allocator.alloc(bool, n);
        defer allocator.free(remove);
        const no_bonds = try allocator.alloc(bool, current.numBonds());
        defer allocator.free(no_bonds);
        @memset(no_bonds, false);
        var any = false;
        for (0..n) |i| {
            const d = current.degree(@intCast(i));
            remove[i] = d < 2;
            any = any or remove[i];
            if (d == 1) {
                const bi = current.bondsOf(@intCast(i))[0];
                const nbr = &current.atoms.items[current.neighbor(@intCast(i), bi)];
                // Saturating: an atom kept by lenient reading can have more
                // terminal neighbours than a hydrogen count holds.
                nbr.explicit_hs +|= bondOrderForHs(current.bonds.items[bi].order);
            }
        }
        if (!any) break;
        const next = try rebuild(allocator, &current, remove, .{ .drop = no_bonds }, &conj);
        current.deinit();
        current = next;
    }
    return finish(allocator, &current, options, conj.items);
}

/// Whether the part of the molecule behind `nbr`, not passing `root`, holds a
/// ring atom (`DepthFirstSearchForRing`).
fn branchHasRing(allocator: Allocator, mol: *const Mol, info: *const rings.RingInfo, root: AtomIdx, nbr: AtomIdx) Error!bool {
    const seen = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(seen);
    @memset(seen, false);
    seen[root] = true;
    seen[nbr] = true;
    var stack: std.ArrayList(AtomIdx) = .empty;
    defer stack.deinit(allocator);
    try stack.append(allocator, nbr);
    while (stack.pop()) |a| {
        for (mol.bondsOf(a)) |bi| {
            const o = mol.neighbor(a, bi);
            if (seen[o]) continue;
            if (info.isAtomInRing(o)) return true;
            seen[o] = true;
            try stack.append(allocator, o);
        }
    }
    return false;
}

/// `ExtendedMurcko`: the ring systems and the linkers between them, with
/// every atom next to them turned into a dummy atom.
fn extendedMurcko(allocator: Allocator, mol: *Mol, options: Options, conj_in: []const bool) Error![]u8 {
    var conj: std.ArrayList(bool) = .empty;
    defer conj.deinit(allocator);
    try conj.appendSlice(allocator, conj_in);
    const n = mol.numAtoms();
    const info = try mol.ringInfo();
    const in_scaffold = try allocator.alloc(bool, n);
    defer allocator.free(in_scaffold);
    for (0..n) |i| {
        const idx: AtomIdx = @intCast(i);
        if (info.isAtomInRing(idx)) {
            in_scaffold[i] = true;
            continue;
        }
        var count: u32 = 0;
        for (mol.bondsOf(idx)) |bi| {
            if (try branchHasRing(allocator, mol, info, idx, mol.neighbor(idx, bi))) count += 1;
        }
        in_scaffold[i] = count > 1;
    }
    const remove = try allocator.alloc(bool, n);
    defer allocator.free(remove);
    @memset(remove, false);
    for (0..n) |i| {
        if (in_scaffold[i]) continue;
        var next_to = false;
        for (mol.bondsOf(@intCast(i))) |bi| {
            if (in_scaffold[mol.neighbor(@intCast(i), bi)]) next_to = true;
        }
        if (next_to) {
            const a = &mol.atoms.items[i];
            a.atomic_num = 0;
            a.formal_charge = 0;
            a.no_implicit = true;
            a.explicit_hs = 0;
            a.isotope = 0;
        } else {
            remove[i] = true;
        }
    }
    const no_bonds = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(no_bonds);
    @memset(no_bonds, false);
    var out = try rebuild(allocator, mol, remove, .{ .drop = no_bonds }, &conj);
    defer out.deinit();
    return finish(allocator, &out, options, conj.items);
}

// -- regioisomers -------------------------------------------------------------

fn hasDoubleBond(mol: *const Mol, atom: AtomIdx) bool {
    for (mol.bondsOf(atom)) |bi| {
        if (bondOrderForHs(mol.bonds.items[bi].order) == 2) return true;
    }
    return false;
}

/// How `RegioisomerBond` cuts a bond: null for not at all, else a bit set of
/// the ends that get a dummy atom (bit 0: `begin`, bit 1: `end`); the other
/// ends get a hydrogen.
fn regioisomerBond(mol: *const Mol, info: *const rings.RingInfo, bi: BondIdx) ?u8 {
    const b = mol.bonds.items[bi];
    if (bondOrderForHs(b.order) != 1) return null;
    if (info.isBondInRing(bi)) return null;
    const beg_elem = mol.atoms.items[b.begin].atomic_num;
    const end_elem = mol.atoms.items[b.end].atomic_num;
    if (beg_elem == 0 or end_elem == 0) return null;
    const beg_ring = info.isAtomInRing(b.begin);
    const end_ring = info.isAtomInRing(b.end);
    if (beg_ring) return if (end_ring) 0 else 2;
    if (end_ring) return 1;
    if (beg_elem != 6 and end_elem == 6 and !hasDoubleBond(mol, b.end)) return 1;
    if (beg_elem == 6 and end_elem != 6 and !hasDoubleBond(mol, b.begin)) return 2;
    return null;
}

/// `Regioisomer`: every single bond between a ring (or a heteroatom) and a
/// substituent is cut; the substituent keeps a dummy atom where the ring was
/// and the ring one where the substituent was.
fn regioisomerHash(allocator: Allocator, mol: *Mol, options: Options, conj_in: []const bool) Error![]u8 {
    var conj: std.ArrayList(bool) = .empty;
    defer conj.deinit(allocator);
    try conj.appendSlice(allocator, conj_in);
    const n = mol.numAtoms();
    const nb = mol.numBonds();
    const info = try mol.ringInfo();
    const drop = try allocator.alloc(bool, nb);
    defer allocator.free(drop);
    const star = try allocator.alloc(u8, nb);
    defer allocator.free(star);
    @memset(drop, false);
    @memset(star, 0);
    for (0..nb) |i| {
        const split = regioisomerBond(mol, info, @intCast(i)) orelse continue;
        drop[i] = true;
        star[i] = split;
    }
    // Which atoms get a hydrogen, and which lose their E/Z marks.
    const clear_atom = try allocator.alloc(bool, n);
    defer allocator.free(clear_atom);
    @memset(clear_atom, false);
    for (mol.bonds.items, 0..) |b, i| {
        if (!drop[i]) continue;
        clear_atom[b.begin] = true;
        clear_atom[b.end] = true;
        // Saturating, as in `murckoScaffoldHash`.
        if (star[i] & 1 == 0) mol.atoms.items[b.begin].explicit_hs +|= 1;
        if (star[i] & 2 == 0) mol.atoms.items[b.end].explicit_hs +|= 1;
    }
    for (mol.bonds.items) |*b| {
        if (clear_atom[b.begin] or clear_atom[b.end]) clearBondStereo(b);
    }
    const no_atoms = try allocator.alloc(bool, n);
    defer allocator.free(no_atoms);
    @memset(no_atoms, false);
    var out = try rebuild(allocator, mol, no_atoms, .{ .drop = drop, .star = star }, &conj);
    defer out.deinit();
    return finish(allocator, &out, options, conj.items);
}

// -- tautomer hash v2 ------------------------------------------------------------

/// The SMARTS of `getBondFlags`: the first two atoms of a match are the bond
/// that is kept out of every tautomeric system (carboxyl-like groups and
/// the like).
const carboxyl_patterns = [_][]const u8{
    "[C;!$(C-C(=[NH])-[NH2])]-[C;!$(C(-C)(=[NH])-[NH2])](=[O,N,S])-[O,N,S]",
    "[A;!$(C=[O,N,S])]-[O,N,S]-C=[O,N,S]",
    "[OH0,SH0]-C=[O,N,S]",
    "C-[N;$([N+]=C(N)(N)),$(N-C(N)=N)]",
    "[C]-[c](:[o,n,s]):[o,n,s]",
    "*[SD4](=*)=*",
    "*=[SD4;$(S(=*)=*)](*)*",
    "*-[H0]=,#[C,N]=,#*",
    "*[#7+]-[O-]",
    "[O,S;H]-P=O",
    "[#6]-P=O",
    "[#6]-N=[SD4]=*",
};

/// The compiled patterns the v2 tautomer hashes need. Build one to hash many
/// molecules.
pub const Model = struct {
    allocator: Allocator,
    carboxyl: [carboxyl_patterns.len]query_mod.Query,

    pub fn init(allocator: Allocator) Error!Model {
        var self: Model = .{ .allocator = allocator, .carboxyl = undefined };
        var done: usize = 0;
        errdefer for (self.carboxyl[0..done]) |*q| q.deinit();
        for (carboxyl_patterns, 0..) |text, i| {
            self.carboxyl[i] = smarts.parse(allocator, text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            done += 1;
        }
        return self;
    }

    pub fn deinit(self: *Model) void {
        for (&self.carboxyl) |*q| q.deinit();
        self.* = undefined;
    }

    /// `hash` for every function, reusing the compiled patterns.
    pub fn hash(self: *const Model, allocator: Allocator, mol: *const Mol, func: Function, options: Options) Error![]u8 {
        return hashImpl(allocator, mol, func, options, self);
    }
};

/// Everything v2 reads from the molecule before it is changed.
const V2 = struct {
    mol: *const Mol,
    n_bonds: usize,
    conj: []bool,
    sp3: []bool,
    in_ring: []bool,
    hs: []u32,
    unsat: []bool,
    chiral: []bool,
    bond_stereo: []bool,
    bond_flags: []bool,
    start_bonds: []bool,
    num_conj_nbrs: []u32,

    fn isCandidateAtom(self: *const V2, a: AtomIdx) bool {
        return self.hs[a] != 0 or self.unsat[a];
    }

    fn isHetero(self: *const V2, a: AtomIdx) bool {
        const z = self.mol.atoms.items[a].atomic_num;
        return z != 6 and z > 1;
    }

    fn isUnsaturatedBond(self: *const V2, b: BondIdx) bool {
        const bond = self.mol.bonds.items[b];
        return bond.is_aromatic or switch (bond.order) {
            .aromatic, .double, .triple => true,
            else => false,
        };
    }

    fn isPossibleStartingBond(self: *const V2, b: BondIdx) bool {
        if (self.bond_flags[b]) return false;
        const bond = self.mol.bonds.items[b];
        const hetero_beg = self.isHetero(bond.begin) and self.isCandidateAtom(bond.begin);
        const hetero_end = self.isHetero(bond.end) and self.isCandidateAtom(bond.end);
        if (!hetero_beg and !hetero_end) return false;
        const unsat_beg = self.unsat[bond.begin];
        const unsat_end = self.unsat[bond.end];
        return (hetero_beg and unsat_end) or (hetero_end and unsat_beg);
    }

    fn hasStartBond(self: *const V2, a: AtomIdx) bool {
        for (self.mol.bondsOf(a)) |b| {
            if (self.start_bonds[b]) return true;
        }
        return false;
    }

    /// Do not extend to a stereocentre via a single non-conjugated bond,
    /// unless the source atom has a non-aromatic unsaturated bond.
    fn shouldSkipChiralNeighbor(self: *const V2, source: AtomIdx, target: AtomIdx, connecting: BondIdx) bool {
        if (!self.sp3[target] or self.hs[target] != 1) return false;
        if (self.isUnsaturatedBond(connecting) or self.conj[connecting]) return false;
        for (self.mol.bondsOf(source)) |b| {
            if (!self.mol.bonds.items[b].is_aromatic and self.isUnsaturatedBond(b)) return false;
        }
        return true;
    }

    fn skipNeighborBond(self: *const V2, atom: AtomIdx, other: AtomIdx, nbr_bond: BondIdx) bool {
        if (self.bond_flags[nbr_bond]) return true;
        const m = self.mol;
        const bond = m.bonds.items[nbr_bond];
        // Not from an aromatic carbon without hydrogen to an exocyclic C=C.
        if (!bond.is_aromatic) {
            var aromatic_atom: ?AtomIdx = null;
            var non_aromatic: ?AtomIdx = null;
            const atom_arom = m.atoms.items[atom].is_aromatic;
            const other_arom = m.atoms.items[other].is_aromatic;
            if (atom_arom and !other_arom) {
                aromatic_atom = atom;
                non_aromatic = other;
            } else if (!atom_arom and other_arom) {
                aromatic_atom = other;
                non_aromatic = atom;
            }
            if (aromatic_atom) |ar| {
                const nar = non_aromatic.?;
                if (self.hs[ar] == 0 and m.atoms.items[ar].atomic_num == 6 and m.atoms.items[nar].atomic_num == 6) {
                    for (m.bondsOf(nar)) |b| {
                        const bb = m.bonds.items[b];
                        if (bb.order == .double and !bb.is_aromatic and m.atoms.items[bb.other(nar)].atomic_num == 6) return true;
                    }
                }
            }
        }
        return (!self.isCandidateAtom(other) and !self.hasStartBond(other)) or
            (!self.isUnsaturatedBond(nbr_bond) and !self.conj[nbr_bond] and !self.hasStartBond(atom));
    }

    /// The bond into an enamine-like system: the first bond of `CNC=C` is
    /// left out.
    fn checkForOverreach(self: *const V2, atom: AtomIdx, oatom: AtomIdx, bond: BondIdx, nbr_bond: BondIdx) bool {
        return (self.start_bonds[bond] or self.hasStartBond(atom)) and
            !self.start_bonds[nbr_bond] and self.isHetero(atom) and
            !self.isUnsaturatedBond(nbr_bond) and self.num_conj_nbrs[oatom] < 2;
    }
};

fn tautomerHashV2(allocator: Allocator, mol: *Mol, proto: bool, options: Options, model: *const Model) Error![]u8 {
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();
    const info = try mol.ringInfo();

    // The tables come from an arena, which also frees them when one of the
    // allocations fails.
    var tables = std.heap.ArenaAllocator.init(allocator);
    defer tables.deinit();
    const t = tables.allocator();
    var v: V2 = .{
        .mol = mol,
        .n_bonds = n_bonds,
        .conj = try t.alloc(bool, n_bonds),
        .sp3 = try t.alloc(bool, n_atoms),
        .in_ring = try t.alloc(bool, n_atoms),
        .hs = try t.alloc(u32, n_atoms),
        .unsat = try t.alloc(bool, n_atoms),
        .chiral = try t.alloc(bool, n_atoms),
        .bond_stereo = try t.alloc(bool, n_bonds),
        .bond_flags = try t.alloc(bool, n_bonds),
        .start_bonds = try t.alloc(bool, n_bonds),
        .num_conj_nbrs = try t.alloc(u32, n_atoms),
    };
    stereo.findConjugatedBonds(mol, v.conj);
    for (mol.atoms.items, 0..) |a, i| {
        const idx: AtomIdx = @intCast(i);
        v.sp3[i] = stereo.isSp3(mol, v.conj, idx);
        v.in_ring[i] = info.isAtomInRing(idx);
        v.hs[i] = a.totalHs();
        v.unsat[i] = mol.degree(idx) + a.totalHs() < totalValence(a);
        v.chiral[i] = a.chiral_tag != .none;
    }
    for (mol.bonds.items, 0..) |b, i| v.bond_stereo[i] = b.stereo != .none;

    // Bonds kept out by the carboxyl-like patterns.
    @memset(v.bond_flags, false);
    {
        var target = try substructure.Target.init(allocator, mol);
        defer target.deinit();
        for (&model.carboxyl) |*q| {
            var matches = try target.allMatches(allocator, q, .{ .uniquify = false, .max_matches = 1_000_000 });
            defer matches.deinit();
            for (0..matches.len()) |k| {
                const m = matches.get(k);
                if (mol.bondBetween(m[0], m[1])) |b| v.bond_flags[b] = true;
            }
        }
    }

    for (0..n_bonds) |b| v.start_bonds[b] = v.isPossibleStartingBond(@intCast(b));
    for (0..n_atoms) |a| {
        var count: u32 = 0;
        for (mol.bondsOf(@intCast(a))) |ab| {
            const nbr = mol.neighbor(@intCast(a), ab);
            for (mol.bondsOf(nbr)) |nb| {
                if (v.conj[nb] or v.start_bonds[nb]) {
                    count += 1;
                    break;
                }
            }
        }
        v.num_conj_nbrs[a] = count;
    }

    const bonds_to_modify = try allocator.alloc(bool, n_bonds);
    defer allocator.free(bonds_to_modify);
    const bonds_considered = try allocator.alloc(bool, n_bonds);
    defer allocator.free(bonds_considered);
    const conj_system = try allocator.alloc(bool, n_bonds);
    defer allocator.free(conj_system);
    const conj_atoms = try allocator.alloc(bool, n_atoms);
    defer allocator.free(conj_atoms);
    const atoms_in_system = try allocator.alloc(bool, n_atoms);
    defer allocator.free(atoms_in_system);
    @memset(bonds_to_modify, false);
    @memset(bonds_considered, false);
    var queue: std.ArrayList(BondIdx) = .empty;
    defer queue.deinit(allocator);

    // Start bonds are taken in canonical order, not in the order they are
    // numbered: when two start bonds compete for the same system (two thiol
    // groups on a ring), the first one wins, and that must not depend on how
    // the molecule was written.
    const rank = try canon.rankAtoms(allocator, mol, info, .{});
    defer allocator.free(rank);
    const order = try allocator.alloc(BondIdx, n_bonds);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const BondOrder = struct {
        mol: *const Mol,
        rank: []const u32,
        fn key(self: @This(), b: BondIdx) [2]u32 {
            const bond = self.mol.bonds.items[b];
            const x = self.rank[bond.begin];
            const y = self.rank[bond.end];
            return .{ @min(x, y), @max(x, y) };
        }
        fn lessThan(self: @This(), a: BondIdx, b: BondIdx) bool {
            const ka = self.key(a);
            const kb = self.key(b);
            if (ka[0] != kb[0]) return ka[0] < kb[0];
            return ka[1] < kb[1];
        }
    };
    std.mem.sort(BondIdx, order, BondOrder{ .mol = mol, .rank = rank }, BondOrder.lessThan);

    for (order) |bptr| {
        const bi: usize = bptr;
        if (bonds_to_modify[bi] or bonds_considered[bi] or !v.start_bonds[bi]) continue;
        @memset(conj_system, false);
        @memset(conj_atoms, false);
        @memset(atoms_in_system, false);
        var num_donor_cs: u32 = 0;
        var active_hetero_hs: u32 = 0;
        queue.clearRetainingCapacity();
        var head: usize = 0;
        const bond = mol.bonds.items[bi];
        for ([2]AtomIdx{ bond.begin, bond.end }) |atm| {
            if (mol.atoms.items[atm].atomic_num == 6) {
                if (v.hs[atm] != 0) num_donor_cs += 1;
            } else if (v.isHetero(atm)) {
                active_hetero_hs += v.hs[atm];
            }
            for (mol.bondsOf(atm)) |nbr_bond| {
                if (nbr_bond == bptr or bonds_considered[nbr_bond]) continue;
                const oatom = mol.neighbor(atm, nbr_bond);
                if (v.checkForOverreach(atm, oatom, bptr, nbr_bond)) continue;
                if (v.shouldSkipChiralNeighbor(atm, oatom, nbr_bond)) continue;
                if (v.skipNeighborBond(atm, oatom, nbr_bond) and v.skipNeighborBond(oatom, atm, nbr_bond)) continue;
                if (std.mem.indexOfScalar(BondIdx, queue.items[head..], nbr_bond) == null) try queue.append(allocator, nbr_bond);
                bonds_considered[bi] = true;
                conj_system[bi] = true;
                conj_atoms[bond.begin] = true;
                conj_atoms[bond.end] = true;
            }
        }

        while (head < queue.items.len) {
            const bnd = queue.items[head];
            head += 1;
            if (bonds_considered[bnd]) continue;
            bonds_considered[bnd] = true;
            conj_system[bnd] = true;
            const bb = mol.bonds.items[bnd];
            conj_atoms[bb.begin] = true;
            conj_atoms[bb.end] = true;
            for ([2]AtomIdx{ bb.begin, bb.end }) |atm| {
                if (atoms_in_system[atm]) continue;
                const z = mol.atoms.items[atm].atomic_num;
                if (z == 6) {
                    if (v.hs[atm] != 0) {
                        num_donor_cs += 1;
                        atoms_in_system[atm] = true;
                    }
                } else if (z > 1) {
                    active_hetero_hs += v.hs[atm];
                    atoms_in_system[atm] = true;
                }
                for (mol.bondsOf(atm)) |nbr_bnd| {
                    if (bonds_considered[nbr_bnd] or std.mem.indexOfScalar(BondIdx, queue.items[head..], nbr_bnd) != null) continue;
                    const oatom = mol.neighbor(atm, nbr_bnd);
                    if (v.checkForOverreach(atm, oatom, bnd, nbr_bnd)) continue;
                    if (v.shouldSkipChiralNeighbor(atm, oatom, nbr_bnd)) continue;
                    if (v.skipNeighborBond(atm, oatom, nbr_bnd) and v.skipNeighborBond(oatom, atm, nbr_bnd)) continue;
                    try queue.append(allocator, nbr_bnd);
                }
            }
        }

        var system_size: usize = 0;
        for (conj_system) |c| system_size += @intFromBool(c);
        if (system_size > 1 and (active_hetero_hs != 0 or num_donor_cs != 0)) {
            // Every bond between atoms of the system belongs to it, also
            // those the walk did not reach.
            for (0..n_atoms) |ai| {
                if (!conj_atoms[ai]) continue;
                for (mol.bondsOf(@intCast(ai))) |ab| {
                    if (conj_atoms[mol.neighbor(@intCast(ai), ab)]) bonds_to_modify[ab] = true;
                }
            }
        } else {
            for (conj_system, 0..) |c, k| {
                if (c) bonds_considered[k] = false;
            }
        }
    }

    // A neighbour of a start bond that has a hydrogen and sits next to a
    // bond that is in a system or starts one joins it. RDKit makes one pass
    // over the bonds, so what joins depends on the order they are numbered
    // in; zchem repeats the pass until nothing joins any more, which does not.
    var joined = true;
    while (joined) {
        joined = false;
        for (0..n_bonds) |bi| {
            if (!v.start_bonds[bi]) continue;
            const bond = mol.bonds.items[bi];
            for ([2]AtomIdx{ bond.begin, bond.end }) |atm| {
                for (mol.bondsOf(atm)) |nbr_bond| {
                    if (nbr_bond == bi or bonds_to_modify[nbr_bond]) continue;
                    const oatom = mol.neighbor(atm, nbr_bond);
                    if (v.hs[oatom] == 0) continue;
                    // Not a stereocentre: by structure in chains, by the mark
                    // in rings.
                    if (v.sp3[oatom] and v.hs[oatom] == 1 and (!v.in_ring[oatom] or v.chiral[oatom])) continue;
                    var modified_nbrs = false;
                    nbrs: for (mol.bondsOf(oatom)) |ob| {
                        const nbr = mol.neighbor(oatom, ob);
                        if (nbr == atm) continue;
                        for (mol.bondsOf(nbr)) |nb| {
                            if (bonds_to_modify[nb] or v.start_bonds[nb]) {
                                modified_nbrs = true;
                                break :nbrs;
                            }
                        }
                    }
                    if (modified_nbrs) {
                        bonds_to_modify[nbr_bond] = true;
                        joined = true;
                    }
                }
            }
        }
    }

    var hcount: u32 = 0;
    var charge: i32 = 0;
    const atoms_to_modify = try allocator.alloc(bool, n_atoms);
    defer allocator.free(atoms_to_modify);
    @memset(atoms_to_modify, false);
    for (mol.bonds.items, 0..) |*b, bi| {
        if (!bonds_to_modify[bi]) continue;
        // E/Z on an exocyclic double bond stays: the bond is not turned into
        // an aromatic one, so that geometric isomers keep apart.
        var exocyclic_stereo = false;
        if (v.bond_stereo[bi]) exocyclic_stereo = v.in_ring[b.begin] != v.in_ring[b.end];
        if (!exocyclic_stereo) {
            b.order = .aromatic;
            b.is_aromatic = true;
            clearBondStereo(b);
        } else {
            b.is_aromatic = false;
        }
        atoms_to_modify[b.begin] = true;
        atoms_to_modify[b.end] = true;
    }
    for (mol.atoms.items, 0..) |*a, ai| {
        if (!atoms_to_modify[ai]) continue;
        charge += a.formal_charge;
        hcount += v.hs[ai];
        a.is_aromatic = false;
        a.formal_charge = 0;
        a.no_implicit = true;
        a.explicit_hs = 0;
    }

    const text = try finishExplicit(allocator, mol, options, v.conj);
    defer allocator.free(text);
    if (!proto) return withSuffix(allocator, text, "_{d}_{d}", .{ hcount, charge });
    return withSuffix(allocator, text, "_{d}", .{@as(i64, hcount) - charge});
}

const testing = std.testing;

fn hashOf(smiles: []const u8, func: Function) ![]u8 {
    var m = try @import("root.zig").parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return hash(testing.allocator, &m, func, .{});
}

fn expectHash(smiles: []const u8, func: Function, expected: []const u8) !void {
    const h = try hashOf(smiles, func);
    defer testing.allocator.free(h);
    try testing.expectEqualStrings(expected, h);
}

test "formula and counts" {
    try expectHash("CC(=O)Nc1ccc(O)cc1", .mol_formula, "C8H9NO2");
    try expectHash("C[C@H](N)C(=O)[O-]", .mol_formula, "C3H6NO2-");
    try expectHash("O", .mol_formula, "H2O");
    try expectHash("[Na+].[Cl-]", .mol_formula, "ClNa");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .atom_bond_counts, "11,11");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .degree_vector, "0,3,5,3");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .small_world_index_br, "B11R1");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .small_world_index_brl, "B11R1L5");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .net_charge, "0");
    try expectHash("C[C@H](N)C(=O)[O-]", .net_charge, "-1");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .arthor_substructure_order, "000b000b0100080003000047000000");
    try expectHash("C[C@H](N)C(=O)[O-]", .arthor_substructure_order, "000600050100030003000029010100");
}

test "graph hashes" {
    try expectHash("CC(=O)Nc1ccc(O)cc1", .anonymous_graph, "**(*)**1***(*)**1");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .murcko_scaffold, "c1ccccc1");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .extended_murcko, "*c1ccc(*)cc1");
    try expectHash("CCO", .extended_murcko, "");
    try expectHash("O=C1NC=CC=C1", .murcko_scaffold, "c1cc[nH]cc1");
    try expectHash("CC(=O)Nc1ccccc1", .regioisomer, "*NC(C)=O.c1ccccc1");
}

test "hashes do not depend on the atom order" {
    const smis = [_][]const u8{
        "O=C1NC=CC=C1",
        "C[C@H](N)C(=O)Oc1ccccc1",
        "CC(=O)Nc1ccc(O)cc1",
        // Quaternary centres that lose a methyl group, E/Z next to the
        // groups a scaffold cuts off, lactam tautomers, an amidine.
        "C[C@]12CC[C@H]3[C@@H](CC=C4CCCC[C@]34C)[C@@H]1CCC2",
        "CC1=C(C(C[C@@H](C1)O)(C)C)/C=C/C(=C/C=C/C(C)=C/C=C/C2=C(C)C[C@H](O)CC2(C)C)/C",
        "N1c2ncccc2C(CC1=O)C(Nc1cccc(c1)C1CC1)=O",
        "CC(=N)N[C@@H](C)c1ccccc1O",
        "C[C@H]1CC[C@@H](F)CC1",
    };
    for (std.enums.values(Function)) |f| {
        for (smis) |smi| {
            const a = try hashOf(smi, f);
            defer testing.allocator.free(a);
            var m = try @import("root.zig").parseSmiles(testing.allocator, smi, .{});
            defer m.deinit();
            for (1..6) |seed| {
                const text = try smiles_writer.write(testing.allocator, &m, .{ .canonical = false, .shuffle_seed = seed });
                defer testing.allocator.free(text);
                const b = try hashOf(text, f);
                defer testing.allocator.free(b);
                try testing.expectEqualStrings(a, b);
            }
        }
    }
}

test "hashes agree with RDKit's where the text is the same" {
    try expectHash("CC(=O)Nc1ccc(O)cc1", .mesomer, "C[C]([O])N[C]1[CH][CH][C](O)[CH][CH]1_0");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .het_atom_tautomer, "C[C]([O])[N][C]1[CH][CH][C]([O])[CH][CH]1_2_0");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .het_atom_protomer, "C[C]([O])[N][C]1[CH][CH][C]([O])[CH][CH]1_2");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .redox_pair, "C[C]([O])N[C]1[CH][CH][C](O)[CH][CH]1");
    try expectHash("C[C@H](N)C(=O)[O-]", .element_graph, "C[C@H](N)C(O)O");
    try expectHash("[13CH3]O", .element_graph, "[13CH3]O");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .het_atom_tautomer_v2, "[CH3]-[C](:[O]):[N]:[C]:1:[C]:[C]:[C](:[O]):[C]:[C]1_6_0");
    try expectHash("CC(=O)Nc1ccc(O)cc1", .het_atom_protomer_v2, "[CH3]-[C](:[O]):[N]:[C]:1:[C]:[C]:[C](:[O]):[C]:[C]1_6");
    try expectHash("C[C@H](N)C(=O)[O-]", .het_atom_tautomer_v2, "[CH3]-[C@H](-[NH2])-[C](-[O-])=[O]_0_0");
}

test "a neighbour that is replaced keeps its place" {
    // The methyl group of the first and of the last molecule is the first and
    // the last neighbour of the ring carbon; both are the same molecule, and
    // the scaffold has a hydrogen where the methyl group was.
    const a = try hashOf("C[C@]12CCCC[C@H]1CCC2", .murcko_scaffold);
    defer testing.allocator.free(a);
    const b = try hashOf("[C@]12(C)CCCC[C@H]1CCC2", .murcko_scaffold);
    defer testing.allocator.free(b);
    try testing.expectEqualStrings(a, b);
    // The mirror image is another scaffold.
    const c = try hashOf("[C@@]12(C)CCCC[C@H]1CCC2", .murcko_scaffold);
    defer testing.allocator.free(c);
    try testing.expect(!std.mem.eql(u8, a, c));
}

test "stereo of dummy atoms: ring cis/trans stays, chains lose it" {
    const cis = try hashOf("C[C@H]1CC[C@@H](F)CC1", .anonymous_graph);
    defer testing.allocator.free(cis);
    const trans = try hashOf("C[C@H]1CC[C@H](F)CC1", .anonymous_graph);
    defer testing.allocator.free(trans);
    try testing.expect(!std.mem.eql(u8, cis, trans));
    const chain = try hashOf("C[C@H](CC)CCC", .anonymous_graph);
    defer testing.allocator.free(chain);
    try testing.expectEqualStrings("****(*)**", chain);
}

test "the empty molecule and a single atom have hashes" {
    var empty = Mol.init(testing.allocator);
    defer empty.deinit();
    var one = try @import("root.zig").parseSmiles(testing.allocator, "[Na+]", .{});
    defer one.deinit();
    for (std.enums.values(Function)) |f| {
        const a = try hash(testing.allocator, &empty, f, .{});
        testing.allocator.free(a);
        const b = try hash(testing.allocator, &one, f, .{});
        testing.allocator.free(b);
    }
    const h = try hash(testing.allocator, &empty, .small_world_index_br, .{});
    defer testing.allocator.free(h);
    try testing.expectEqualStrings("B0R1", h);
}

test "scaffold and regioisomer hashes of an atom with 300 neighbours" {
    // Read leniently (over valence); each removed or cut neighbour adds a
    // hydrogen to the centre, more than its count can hold.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    try text.append(testing.allocator, 'C');
    for (0..300) |_| try text.appendSlice(testing.allocator, "(N)");
    var m = try @import("root.zig").parseSmiles(testing.allocator, text.items, .{ .lenient = true });
    defer m.deinit();
    for ([_]Function{ .murcko_scaffold, .regioisomer }) |f| {
        const h = try hash(testing.allocator, &m, f, .{});
        testing.allocator.free(h);
    }
}

test "atropisomer marks survive the edits of the hashes" {
    // Both atropisomers of a dipyridyl, hashed with CXSMILES: the scaffolds
    // (atoms removed, dummies in place of substituents) and the radical
    // forms of the tautomer hashes keep a wedge, and the two
    // configurations stay apart.
    const funcs = [_]Function{ .canonical_smiles, .murcko_scaffold, .extended_murcko, .mesomer, .het_atom_tautomer };
    for (funcs) |func| {
        var texts: [2][]u8 = undefined;
        for ([_][]const u8{ "Cc1ccnc(Cl)c1-c1c(Br)ccnc1I |wU:7.6|", "Cc1ccnc(Cl)c1-c1c(Br)ccnc1I |wD:7.6|" }, 0..) |smiles, k| {
            var m = try @import("root.zig").parseSmiles(testing.allocator, smiles, .{});
            defer m.deinit();
            texts[k] = try hash(testing.allocator, &m, func, .{ .cx_stereo_groups = true });
        }
        defer for (texts) |t| testing.allocator.free(t);
        errdefer std.debug.print("{s}: {s} / {s}\n", .{ @tagName(func), texts[0], texts[1] });
        try testing.expect(std.mem.indexOf(u8, texts[0], "|w") != null);
        try testing.expect(!std.mem.eql(u8, texts[0], texts[1]));
    }
}

test "every hash frees its memory when an allocation fails" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try @import("root.zig").parseSmiles(testing.allocator, "CC(=O)Oc1ccccc1C(=O)O", .{});
    defer m.deinit();
    _ = try m.ringInfo();
    const Run = struct {
        fn run(allocator: Allocator, model_: *const Model, mol: *const Mol, func: Function) !void {
            const text = try model_.hash(allocator, mol, func, .{});
            allocator.free(text);
        }
    };
    for (std.enums.values(Function)) |func| {
        errdefer std.debug.print("function: {s}\n", .{func.name()});
        try testing.checkAllAllocationFailures(testing.allocator, Run.run, .{ &model, &m, func });
    }
}
