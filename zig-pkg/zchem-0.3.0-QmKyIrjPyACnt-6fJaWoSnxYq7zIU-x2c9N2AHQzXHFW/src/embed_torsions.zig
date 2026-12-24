//! Experimental torsion preferences and basic-knowledge terms of ETKDG, a
//! port of RDKit's `Code/GraphMol/ForceFieldHelpers/CrystalFF/
//! TorsionPreferences.cpp` (`getExperimentalTorsions`), with the tables of
//! `torsionData/` generated into `embed_torsions_data.zig`.
//!
//! `experimentalTorsions` matches the SMARTS patterns of a table against a
//! molecule with its hydrogens as atoms, pattern by pattern in table order:
//! the first match through a bond gives that bond its torsion term (a cosine
//! series), later ones are ignored. Bonds of bridged ring systems (two rings
//! that share more than one bond, unless both are macrocycles of nine or
//! more atoms) and bonds in more than three rings get none.
//!
//! `collect` adds what ETKDG calls basic knowledge: forced trans amides and
//! esters (given by the caller, which knows its bounds), improper torsions
//! keeping three-coordinate sp2 C, N and O flat, and a twofold torsion on
//! every bond of a four- to six-membered ring whose four atoms are sp2. The
//! first term on a central bond wins, as in RDKit's
//! `addExperimentalTorsionTerms`.
//!
//! The terms themselves (cosine series, UFF inversions, distance and angle
//! constraints) are evaluated in `embed.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smarts = @import("smarts.zig");
const query_mod = @import("query.zig");
const substructure = @import("substructure.zig");
const data = @import("embed_torsions_data.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;

/// Which tables are used, as RDKit's embedding parameter sets choose them.
pub const Tables = enum {
    /// ETKDGv3: version 2 and the macrocycle patterns.
    etkdg_v3,
    /// srETKDGv3: version 2 and the small-ring patterns, no macrocycle
    /// patterns.
    sr_etkdg_v3,

    fn parts(self: Tables) []const []const data.Entry {
        return switch (self) {
            .etkdg_v3 => &.{ &data.v2, &data.macrocycles },
            .sr_etkdg_v3 => &.{ &data.v2, &data.small_rings },
        };
    }
};

/// RDKit's `MIN_MACROCYCLE_SIZE` for the bridged-ring exclusion.
const min_macrocycle_size = 9;

/// The compiled patterns of a set of tables.
pub const Model = struct {
    allocator: Allocator,
    tables: Tables,
    entries: []const data.Entry,
    queries: []Query,
    /// Pattern atom of each of the atom maps 1 to 4.
    map: [][4]u32,

    pub fn init(allocator: Allocator, tables: Tables) Allocator.Error!Model {
        var total: usize = 0;
        for (tables.parts()) |p| total += p.len;
        const entries = try allocator.alloc(data.Entry, total);
        errdefer allocator.free(entries);
        var k: usize = 0;
        for (tables.parts()) |p| {
            @memcpy(entries[k..][0..p.len], p);
            k += p.len;
        }
        const queries = try allocator.alloc(Query, total);
        errdefer allocator.free(queries);
        const map = try allocator.alloc([4]u32, total);
        errdefer allocator.free(map);
        var done: usize = 0;
        errdefer for (queries[0..done]) |*q| q.deinit();
        for (entries, queries, map) |e, *q, *m| {
            q.* = smarts.parse(allocator, e.smarts, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // The tables are fixed and every pattern parses (a test
                // checks it).
                error.InvalidSmarts => unreachable,
            };
            done += 1;
            m.* = .{ 0, 0, 0, 0 };
            for (q.pattern.atoms, 0..) |a, i| {
                if (a.atom_map >= 1 and a.atom_map <= 4) m[a.atom_map - 1] = @intCast(i);
            }
        }
        return .{ .allocator = allocator, .tables = tables, .entries = entries, .queries = queries, .map = map };
    }

    pub fn deinit(self: *Model) void {
        for (self.queries) |*q| q.deinit();
        self.allocator.free(self.queries);
        self.allocator.free(self.map);
        self.allocator.free(self.entries);
        self.* = undefined;
    }
};

/// A torsion term: `sum_m v[m] (1 + signs[m] cos((m + 1) phi))` on the
/// torsion of `atoms`.
pub const Term = struct {
    atoms: [4]AtomIdx,
    signs: [6]i8,
    v: [6]f64,
};

/// A torsion matched by a pattern (RDKit's `GetExperimentalTorsions`).
pub const ExpTorsion = struct {
    atoms: [4]AtomIdx,
    bond: BondIdx,
    /// Index of the pattern in the model's tables, in their order.
    pattern: u32,
};

/// Bonds that get no torsion term: bonds of bridged ring systems and bonds
/// in more than three rings. The caller owns the result.
fn excludedBonds(allocator: Allocator, mol: *Mol) Allocator.Error![]bool {
    const nb = mol.numBonds();
    const excluded = try allocator.alloc(bool, nb);
    @memset(excluded, false);
    const info = try mol.ringInfo();
    const rings = info.bond_rings;
    for (rings, 0..) |r1, i| {
        for (rings[i + 1 ..]) |r2| {
            if (r1.len >= min_macrocycle_size and r2.len >= min_macrocycle_size) continue;
            var common: u32 = 0;
            for (r2) |b| {
                if (std.mem.indexOfScalar(BondIdx, r1, b) != null) {
                    common += 1;
                    if (common > 1) break;
                }
            }
            if (common <= 1) continue;
            if (r1.len < min_macrocycle_size) for (r1) |b| {
                excluded[b] = true;
            };
            if (r2.len < min_macrocycle_size) for (r2) |b| {
                excluded[b] = true;
            };
        }
    }
    for (info.bond_ring_count, excluded) |count, *e| {
        if (count > 3) e.* = true;
    }
    return excluded;
}

/// The torsions the patterns assign, one per bond at most, in the order
/// they are found. `mol` must have its hydrogens as atoms. The caller owns
/// the result.
pub fn experimentalTorsions(allocator: Allocator, model: *const Model, mol: *Mol) Allocator.Error![]ExpTorsion {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const excluded = try excludedBonds(arena, mol);
    const done = try arena.alloc(bool, mol.numBonds());
    @memset(done, false);
    return matchPatterns(allocator, arena, model, mol, excluded, done);
}

/// The pattern loop of `getExperimentalTorsions`: marks in `done` the bonds
/// that got a term and the excluded bonds some match reached.
fn matchPatterns(allocator: Allocator, arena: Allocator, model: *const Model, mol: *Mol, excluded: []const bool, done: []bool) Allocator.Error![]ExpTorsion {
    var target = try substructure.Target.init(arena, mol);
    defer target.deinit();
    var list: std.ArrayList(ExpTorsion) = .empty;
    errdefer list.deinit(allocator);
    for (model.queries, model.map, 0..) |*q, m, p| {
        var matches = try target.allMatches(arena, q, .{ .uniquify = false });
        defer matches.deinit();
        for (0..matches.len()) |k| {
            const row = matches.get(k);
            const atoms = [4]AtomIdx{ row[m[0]], row[m[1]], row[m[2]], row[m[3]] };
            // The patterns put a bond between atoms 2 and 3.
            const bond = mol.bondBetween(atoms[1], atoms[2]) orelse continue;
            if (excluded[bond]) done[bond] = true;
            if (done[bond]) continue;
            try list.append(allocator, .{ .atoms = atoms, .bond = bond, .pattern = @intCast(p) });
            done[bond] = true;
        }
    }
    return list.toOwnedSlice(allocator);
}

/// Three-coordinate sp2 C, N or O with its neighbours, in RDKit's
/// `improperAtoms` layout: neighbour, centre, neighbour, neighbour.
pub const Improper = struct {
    atoms: [4]AtomIdx,
    atomic_num: u8,
    /// A carbon bound to an sp2 oxygen (a stiffer inversion).
    bound_to_sp2_o: bool,
};

/// Everything the 3D stage of ETKDG restrains, in whole-molecule indices.
pub const Terms = struct {
    /// One torsion term per central bond.
    torsions: []Term,
    impropers: []Improper,

    pub fn deinit(self: *Terms, allocator: Allocator) void {
        allocator.free(self.torsions);
        allocator.free(self.impropers);
        self.* = undefined;
    }
};

/// RDKit's `kTermTorsion` and `etTermScaling` of the sequential ETKDG:
/// flat rings get 100 kcal/mol on cos(2 phi), pattern terms their table
/// values.
const k_term_torsion = 100.0;
/// RDKit's force constant of a forced trans (or cis) amide or ester.
const forced_amide_v1 = 75.0;

/// A path `a1-a2-a3-a4` whose torsion the bounds fix at cis or trans (a
/// secondary amide or an ester, RDKit's forced `path14Configs`).
pub const ForcedPath = struct {
    atoms: [4]AtomIdx,
    cis: bool,
};

const Hyb = struct {
    const sp2: i8 = 2;
};

/// The terms of ETKDG's 3D stage: `forced` paths first (one per bond), then
/// the pattern torsions, then the flat rings, the first term on a bond
/// kept; and the impropers. `hyb` is the hybridization of every atom
/// (`topological.hybridization`). The caller owns the result.
pub fn collect(allocator: Allocator, model: *const Model, mol: *Mol, hyb: []const i8, forced: []const ForcedPath) Allocator.Error!Terms {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const nb = mol.numBonds();
    const n = mol.numAtoms();
    const excluded = try excludedBonds(arena, mol);
    const info = try mol.ringInfo();
    // Central bonds that already have a term in the force field.
    const used = try arena.alloc(bool, nb);
    @memset(used, false);
    var torsions: std.ArrayList(Term) = .empty;
    errdefer torsions.deinit(allocator);

    // RDKit's `doneBonds`: excluded bonds a forced path or a pattern
    // reached, and bonds a pattern or a flat ring gave a term.
    const done = try arena.alloc(bool, nb);
    @memset(done, false);
    for (forced) |f| {
        const bond = mol.bondBetween(f.atoms[1], f.atoms[2]) orelse continue;
        if (excluded[bond]) done[bond] = true;
        if (done[bond] or used[bond]) continue;
        var t: Term = .{ .atoms = f.atoms, .signs = .{ 1, 1, 1, 1, 1, 1 }, .v = .{ forced_amide_v1, 0, 0, 0, 0, 0 } };
        if (f.cis) t.signs[0] = -1;
        try torsions.append(allocator, t);
        used[bond] = true;
    }
    const exp = try matchPatterns(arena, arena, model, mol, excluded, done);
    for (exp) |e| {
        if (used[e.bond]) continue;
        const entry = model.entries[e.pattern];
        try torsions.append(allocator, .{ .atoms = e.atoms, .signs = entry.signs, .v = entry.v });
        used[e.bond] = true;
    }
    for (info.atom_rings) |ring| {
        const size = ring.len;
        if (size < 4 or size > 6) continue;
        for (0..size) |i| {
            const a = [4]AtomIdx{ ring[i], ring[(i + 1) % size], ring[(i + 2) % size], ring[(i + 3) % size] };
            const bond = mol.bondBetween(a[1], a[2]).?;
            if (done[bond]) continue;
            if (hyb[a[0]] != Hyb.sp2 or hyb[a[1]] != Hyb.sp2 or hyb[a[2]] != Hyb.sp2 or hyb[a[3]] != Hyb.sp2) continue;
            done[bond] = true;
            if (used[bond]) continue;
            try torsions.append(allocator, .{ .atoms = a, .signs = .{ 1, -1, 1, 1, 1, 1 }, .v = .{ 0, k_term_torsion, 0, 0, 0, 0 } });
            used[bond] = true;
        }
    }

    var impropers: std.ArrayList(Improper) = .empty;
    errdefer impropers.deinit(allocator);
    for (0..n) |ci| {
        const c: AtomIdx = @intCast(ci);
        const z = mol.atoms.items[c].atomic_num;
        if (!(z == 6 or z == 7 or z == 8) or hyb[c] != Hyb.sp2 or mol.degree(c) != 3) continue;
        const bonds = mol.bondsOf(c);
        var nbr: [3]AtomIdx = undefined;
        var bound_to_o = false;
        for (bonds, 0..) |b, x| {
            nbr[x] = mol.neighbor(c, b);
            if (z == 6 and mol.atoms.items[nbr[x]].atomic_num == 8 and hyb[nbr[x]] == Hyb.sp2) bound_to_o = true;
        }
        try impropers.append(allocator, .{ .atoms = .{ nbr[0], c, nbr[1], nbr[2] }, .atomic_num = z, .bound_to_sp2_o = bound_to_o });
    }
    return .{ .torsions = try torsions.toOwnedSlice(allocator), .impropers = try impropers.toOwnedSlice(allocator) };
}

const testing = std.testing;
const root = @import("root.zig");
const hydrogens = @import("hydrogens.zig");

test "every pattern of the tables parses and has four mapped atoms" {
    var sr = try Model.init(testing.allocator, .sr_etkdg_v3);
    defer sr.deinit();
    try testing.expectEqual(data.v2.len + data.small_rings.len, sr.queries.len);
    var mc = try Model.init(testing.allocator, .etkdg_v3);
    defer mc.deinit();
    try testing.expectEqual(data.v2.len + data.macrocycles.len, mc.queries.len);
    for ([_]*const Model{ &sr, &mc }) |model| {
        for (model.queries) |q| {
            var seen = [_]bool{ false, false, false, false };
            for (q.pattern.atoms) |a| {
                if (a.atom_map >= 1 and a.atom_map <= 4) seen[a.atom_map - 1] = true;
            }
            try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
        }
    }
}

test "an ester gets its pattern torsion, one per bond" {
    var model = try Model.init(testing.allocator, .etkdg_v3);
    defer model.deinit();
    var m = try root.parseSmiles(testing.allocator, "CC(=O)OC", .{});
    defer m.deinit();
    try hydrogens.addHs(&m);
    const exp = try experimentalTorsions(testing.allocator, &model, &m);
    defer testing.allocator.free(exp);
    // O=C-O-C: `[O:1]=[C:2]!@;-[O:3]~[C:4]`, the third pattern of version 2
    // (the first two need a carbon without hydrogens or a nitrogen).
    try testing.expectEqual(@as(usize, 1), exp.len);
    try testing.expectEqual(@as(u32, 2), exp[0].pattern);
    try testing.expectEqual([4]AtomIdx{ 2, 1, 3, 4 }, exp[0].atoms);

    try testing.expectEqual(@as(u32, 11), m.numAtoms());
    var hyb: [11]i8 = @splat(3);
    hyb[1] = 2;
    hyb[2] = 2;
    hyb[3] = 2;
    var terms = try collect(testing.allocator, &model, &m, &hyb, &.{});
    defer terms.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), terms.torsions.len);
    // The carbonyl carbon is a flat three-coordinate centre.
    try testing.expectEqual(@as(usize, 1), terms.impropers.len);
    try testing.expect(terms.impropers[0].bound_to_sp2_o);
}
