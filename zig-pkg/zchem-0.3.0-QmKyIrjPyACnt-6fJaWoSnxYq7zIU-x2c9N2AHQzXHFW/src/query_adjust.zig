//! Query adjustment: RDKit's `AdjustQueryProperties`
//! (`Code/GraphMol/AdjustQuery.cpp`) for a molecule used as a pattern.
//!
//! A molecule passed as a pattern matches by element, charge, isotope and
//! bond order (`query.fromMol`). `adjust` builds that query with the
//! constraints of `Parameters` added: the degree each atom has in the
//! pattern, so that substituents cannot be added where the pattern has
//! hydrogens; ring counts; ring or chain membership; generic atoms and
//! bonds; dummy atoms as any atom; looser bonds in conjugated five-rings
//! and next to aromatic atoms. The functions follow `adjustQueryProperties`
//! step by step.
//!
//! Ring counts come from zchem's relevant cycles where RDKit uses its
//! symmetrized SSSR; they differ only for ring systems such as cages and
//! macrocycles with many equivalent rings (see `substructure.Target`).
//!
//! `aromatize_if_possible` re-perceives aromaticity in RDKit. zchem's
//! molecules have their aromaticity perceived when they are read, so the
//! flag has nothing left to do here; molecules read without sanitizing are
//! taken as they are. RDKit's `setMDLFiveRingAromaticity` only acts on
//! `A` atoms of a query read from a CTAB, which zchem's molecules do not
//! have, and `useStereoCareForBonds` removes every cis/trans mark since
//! zchem keeps no stereo-care flags.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query = @import("query.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query.Query;
const ExprIdx = query.ExprIdx;

/// Which atoms or bonds a step leaves alone (RDKit's `AdjustQueryWhichFlags`,
/// same values).
pub const ignore_none: u32 = 0x0;
pub const ignore_chains: u32 = 0x1;
pub const ignore_dummies: u32 = 0x2;
pub const ignore_rings: u32 = 0x4;
pub const ignore_non_dummies: u32 = 0x8;
pub const ignore_mapped: u32 = 0x10;
pub const ignore_all: u32 = 0xFFFFFFF;

/// RDKit's `AdjustQueryParameters`, with its defaults.
pub const Parameters = struct {
    /// Each atom must have the degree it has in the pattern.
    adjust_degree: bool = true,
    adjust_degree_flags: u32 = ignore_dummies | ignore_chains,
    /// Each atom must be in as many rings as in the pattern.
    adjust_ring_count: bool = false,
    adjust_ring_count_flags: u32 = ignore_dummies | ignore_chains,
    /// Dummy atoms without an isotope label match any atom.
    make_dummies_queries: bool = true,
    /// See the file comment: nothing to do for zchem's molecules.
    aromatize_if_possible: bool = true,
    /// Bonds match any bond.
    make_bonds_generic: bool = false,
    make_bonds_generic_flags: u32 = ignore_none,
    /// Atoms match any atom.
    make_atoms_generic: bool = false,
    make_atoms_generic_flags: u32 = ignore_none,
    /// Each atom must have the number of non-hydrogen neighbours it has in
    /// the pattern.
    adjust_heavy_degree: bool = false,
    adjust_heavy_degree_flags: u32 = ignore_dummies | ignore_chains,
    /// Ring atoms match only ring atoms, chain atoms only chain atoms.
    adjust_ring_chain: bool = false,
    adjust_ring_chain_flags: u32 = ignore_none,
    /// Drops the cis/trans marks of double bonds (none has a stereo-care
    /// flag in zchem).
    use_stereo_care_for_bonds: bool = false,
    /// Five-rings with at least three conjugated bonds: their single,
    /// double and aromatic bonds match any of the three.
    adjust_conjugated_five_rings: bool = false,
    /// A single bond from an aromatic (or conjugated five-ring) atom to an
    /// atom of degree one also matches an aromatic bond.
    adjust_single_bonds_to_degree_one_neighbors: bool = false,
    /// A single bond between two such atoms also matches an aromatic bond.
    adjust_single_bonds_between_aromatic_atoms: bool = false,

    /// No adjustment at all: the query of `query.fromMol`, except that
    /// dummy atoms keep their own isotope test.
    pub fn noAdjustments() Parameters {
        return .{ .adjust_degree = false, .make_dummies_queries = false, .aromatize_if_possible = false };
    }
};

pub const ParseError = error{InvalidParameters};

/// Reads parameters written as `name=value` pairs separated by commas,
/// with RDKit's names (`adjustDegree=0,adjustRingCount=1,
/// adjustRingCountFlags=IGNORERINGS|IGNOREDUMMIES`): the keys of RDKit's
/// `parseAdjustQueryParametersFromJSON`. Booleans are 0/1 or
/// false/true; flags are RDKit's names joined by `|`. Parameters not
/// given keep the values of `base`.
pub fn parseParameters(text: []const u8, base: Parameters) ParseError!Parameters {
    var p = base;
    var pairs = std.mem.tokenizeScalar(u8, text, ',');
    while (pairs.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.InvalidParameters;
        const key = std.mem.trim(u8, pair[0..eq], " ");
        const value = std.mem.trim(u8, pair[eq + 1 ..], " ");
        const Field = struct { name: []const u8, ptr: union(enum) { flag: *bool, mask: *u32 } };
        const fields = [_]Field{
            .{ .name = "adjustDegree", .ptr = .{ .flag = &p.adjust_degree } },
            .{ .name = "adjustDegreeFlags", .ptr = .{ .mask = &p.adjust_degree_flags } },
            .{ .name = "adjustRingCount", .ptr = .{ .flag = &p.adjust_ring_count } },
            .{ .name = "adjustRingCountFlags", .ptr = .{ .mask = &p.adjust_ring_count_flags } },
            .{ .name = "makeDummiesQueries", .ptr = .{ .flag = &p.make_dummies_queries } },
            .{ .name = "aromatizeIfPossible", .ptr = .{ .flag = &p.aromatize_if_possible } },
            .{ .name = "makeBondsGeneric", .ptr = .{ .flag = &p.make_bonds_generic } },
            .{ .name = "makeBondsGenericFlags", .ptr = .{ .mask = &p.make_bonds_generic_flags } },
            .{ .name = "makeAtomsGeneric", .ptr = .{ .flag = &p.make_atoms_generic } },
            .{ .name = "makeAtomsGenericFlags", .ptr = .{ .mask = &p.make_atoms_generic_flags } },
            .{ .name = "adjustHeavyDegree", .ptr = .{ .flag = &p.adjust_heavy_degree } },
            .{ .name = "adjustHeavyDegreeFlags", .ptr = .{ .mask = &p.adjust_heavy_degree_flags } },
            .{ .name = "adjustRingChain", .ptr = .{ .flag = &p.adjust_ring_chain } },
            .{ .name = "adjustRingChainFlags", .ptr = .{ .mask = &p.adjust_ring_chain_flags } },
            .{ .name = "useStereoCareForBonds", .ptr = .{ .flag = &p.use_stereo_care_for_bonds } },
            .{ .name = "adjustConjugatedFiveRings", .ptr = .{ .flag = &p.adjust_conjugated_five_rings } },
            .{ .name = "adjustSingleBondsToDegreeOneNeighbors", .ptr = .{ .flag = &p.adjust_single_bonds_to_degree_one_neighbors } },
            .{ .name = "adjustSingleBondsBetweenAromaticAtoms", .ptr = .{ .flag = &p.adjust_single_bonds_between_aromatic_atoms } },
        };
        var found = false;
        for (fields) |f| {
            if (!std.mem.eql(u8, f.name, key)) continue;
            found = true;
            switch (f.ptr) {
                .flag => |b| b.* = if (std.mem.eql(u8, value, "1") or std.ascii.eqlIgnoreCase(value, "true"))
                    true
                else if (std.mem.eql(u8, value, "0") or std.ascii.eqlIgnoreCase(value, "false"))
                    false
                else
                    return error.InvalidParameters,
                .mask => |m| m.* = try parseFlags(value),
            }
        }
        if (!found) return error.InvalidParameters;
    }
    return p;
}

fn parseFlags(text: []const u8) ParseError!u32 {
    var out: u32 = ignore_none;
    var names = std.mem.tokenizeScalar(u8, text, '|');
    while (names.next()) |name| {
        const Named = struct { []const u8, u32 };
        const table = [_]Named{
            .{ "IGNORENONE", ignore_none },              .{ "IGNORECHAINS", ignore_chains },
            .{ "IGNOREDUMMIES", ignore_dummies },        .{ "IGNORERINGS", ignore_rings },
            .{ "IGNORENONDUMMIES", ignore_non_dummies }, .{ "IGNOREMAPPED", ignore_mapped },
            .{ "IGNOREALL", ignore_all },
        };
        for (table) |entry| {
            if (std.ascii.eqlIgnoreCase(entry[0], name)) {
                out |= entry[1];
                break;
            }
        } else return error.InvalidParameters;
    }
    return out;
}

/// Whether a step applies to an atom, given the step's flags.
fn applies(flags: u32, in_ring: bool, dummy: bool, mapped: bool) bool {
    if (flags & ignore_chains != 0 and !in_ring) return false;
    if (flags & ignore_rings != 0 and in_ring) return false;
    if (flags & ignore_dummies != 0 and dummy) return false;
    if (flags & ignore_non_dummies != 0 and !dummy) return false;
    if (flags & ignore_mapped != 0 and mapped) return false;
    return true;
}

/// The atom kinds of the pattern as RDKit holds them while adjusting.
const AtomState = enum {
    /// A plain atom: compared by `Atom::Match` (`query.fromMol`).
    plain,
    /// Turned into a query atom from the plain one (`QueryAtom(atom)`):
    /// the same tests, except that a dummy's isotope must be equal.
    converted,
    /// Already a query (any atom).
    generic,
};

/// Builds the adjusted query of `mol`, which must be sanitized. The caller
/// owns the query.
pub fn adjust(allocator: Allocator, mol: *Mol, params: Parameters) Allocator.Error!Query {
    const info = try mol.ringInfo();
    const n = mol.numAtoms();
    var b = try query.Builder.init(allocator);
    errdefer b.deinit();
    const scratch = b.allocator;
    var g: query.GraphBuilder = .{};

    for (mol.atoms.items, 0..) |a, i| {
        const idx: AtomIdx = @intCast(i);
        const in_ring = info.atom_ring_count[i] != 0;
        const dummy = a.atomic_num == 0;
        const mapped = a.atom_map != 0;
        var state: AtomState = .plain;
        var expr: ExprIdx = undefined;

        if (params.make_atoms_generic and applies(params.make_atoms_generic_flags & (ignore_chains | ignore_rings | ignore_mapped), in_ring, dummy, mapped)) {
            state = .generic;
            expr = try b.atomExpr(.any);
        }
        if (params.make_dummies_queries and dummy and state == .plain and a.isotope == 0) {
            state = .generic;
            expr = try b.atomExpr(.any);
        }
        const steps = [_]struct { on: bool, flags: u32 }{
            .{ .on = params.adjust_degree, .flags = params.adjust_degree_flags },
            .{ .on = params.adjust_heavy_degree, .flags = params.adjust_heavy_degree_flags },
            .{ .on = params.adjust_ring_count, .flags = params.adjust_ring_count_flags },
            .{ .on = params.adjust_ring_chain, .flags = params.adjust_ring_chain_flags },
        };
        var extra: [steps.len]?ExprIdx = @splat(null);
        for (steps, 0..) |step, k| {
            if (!step.on or !applies(step.flags, in_ring, dummy, mapped)) continue;
            if (state == .plain) state = .converted;
            extra[k] = switch (k) {
                0 => try b.atomExpr(.{ .range = .exactly(.degree, @intCast(mol.degree(idx))) }),
                1 => try b.atomExpr(.{ .range = .exactly(.heavy_degree, @intCast(heavyDegree(mol, idx))) }),
                2 => try b.atomExpr(.{ .range = .exactly(.ring_count, @intCast(info.atom_ring_count[i])) }),
                3 => blk: {
                    const ring = try b.atomExpr(.{ .range = .atLeast(.ring_count, 1) });
                    break :blk if (in_ring) ring else try b.atomExpr(.{ .not = ring });
                },
                else => unreachable,
            };
        }

        if (state != .generic) expr = try baseExpr(&b, a, state == .converted);
        for (extra) |e| {
            if (e) |x| expr = try b.atomBoth(expr, x);
        }
        _ = try g.addAtom(&b, .{ .expr = expr, .chiral_tag = a.chiral_tag, .atom_map = a.atom_map });
    }

    // Bond queries: null is the bond order of the molecule.
    const Kind = enum { plain, any, single_double_aromatic, single_aromatic };
    const kinds = try scratch.alloc(Kind, mol.numBonds());
    @memset(kinds, .plain);
    if (params.make_bonds_generic) {
        for (kinds, 0..) |*k, bi| {
            const in_ring = info.bond_ring_count[bi] != 0;
            if (params.make_bonds_generic_flags & ignore_chains != 0 and !in_ring) continue;
            if (params.make_bonds_generic_flags & ignore_rings != 0 and in_ring) continue;
            k.* = .any;
        }
    }
    const bonds = mol.bonds.items;
    const conj_or_aromatic = try scratch.alloc(bool, n);
    @memset(conj_or_aromatic, false);
    if (params.adjust_conjugated_five_rings) {
        const conjugated = try scratch.alloc(bool, mol.numBonds());
        stereo.findConjugatedBonds(mol, conjugated);
        for (info.atom_rings) |ring| {
            if (ring.len != 5) continue;
            var ring_bonds: [5]BondIdx = undefined;
            var n_conj: usize = 0;
            for (ring, 0..) |atom, k| {
                ring_bonds[k] = mol.bondBetween(atom, ring[(k + 1) % 5]).?;
                if (conjugated[ring_bonds[k]]) n_conj += 1;
            }
            if (n_conj < 3) continue;
            for (ring_bonds) |bi| {
                conj_or_aromatic[bonds[bi].begin] = true;
                conj_or_aromatic[bonds[bi].end] = true;
                switch (bonds[bi].order) {
                    .single, .double, .aromatic => kinds[bi] = .single_double_aromatic,
                    else => {},
                }
            }
        }
    }
    const to_degree_one = params.adjust_single_bonds_to_degree_one_neighbors;
    const between_aromatic = params.adjust_single_bonds_between_aromatic_atoms;
    if (to_degree_one or between_aromatic) {
        for (bonds, 0..) |bond, bi| {
            if (kinds[bi] != .plain or bond.order != .single) continue;
            const ab = mol.atoms.items[bond.begin].is_aromatic or conj_or_aromatic[bond.begin];
            const ae = mol.atoms.items[bond.end].is_aromatic or conj_or_aromatic[bond.end];
            if (to_degree_one and ab != ae) {
                if ((ab and mol.degree(bond.end) == 1) or (ae and mol.degree(bond.begin) == 1)) kinds[bi] = .single_aromatic;
            } else if (between_aromatic and ab and ae) {
                kinds[bi] = .single_aromatic;
            }
        }
    }

    for (bonds, kinds) |bond, kind| {
        const expr = switch (kind) {
            .plain => try b.bondExpr(.{ .order = bond.order }),
            .any => try b.bondExpr(.any),
            .single_aromatic => try b.bondExpr(.single_or_aromatic),
            .single_double_aromatic => try b.bondExpr(.{ .either = .{
                try b.bondExpr(.{ .order = .single }),
                try b.bondExpr(.{ .either = .{ try b.bondExpr(.{ .order = .double }), try b.bondExpr(.{ .order = .aromatic }) } }),
            } }),
        };
        const keep_stereo = !params.use_stereo_care_for_bonds and kind == .plain;
        try g.bonds.append(scratch, .{
            .begin = bond.begin,
            .end = bond.end,
            .expr = expr,
            .is_double = bond.order == .double and kind == .plain,
            .stereo = if (keep_stereo) bond.stereo else .none,
            .stereo_atoms = bond.stereo_atoms,
        });
    }
    // Chirality tags refer to the molecule's own bond order.
    for (g.adjacency.items, 0..) |*list, i| {
        try list.appendSlice(scratch, mol.bondsOf(@intCast(i)));
    }
    const pattern = try g.finish(&b, false);
    return b.finish(pattern);
}

/// `adjustQueryProperties` on a query (a pattern read from SMARTS), as
/// RDKit runs it on a query molecule. Every atom already is a query, so
/// `make_dummies_queries` has nothing to do; an atom counts as a dummy when
/// its expression names no element (`*`, `a`, `[!C]`). Degree, heavy
/// degree, ring count and ring/chain tests are added for the pattern's own
/// graph, generic atoms and bonds replace the expressions; the bond
/// adjustments that need bond orders (conjugated five-rings, single bonds
/// next to aromatic atoms) are not applied. The caller owns the query.
pub fn adjustQuery(allocator: Allocator, q: *const Query, params: Parameters) Allocator.Error!Query {
    return adjustQueryKeeping(allocator, q, params, null);
}

/// `adjustQuery`, then drops the atoms not in `keep` with their bonds, as
/// RDKit's abbreviation code removes the far dummy of a linker after the
/// adjustment. A cis/trans mark that refers to a dropped atom is lost.
pub fn adjustQueryKeeping(allocator: Allocator, q: *const Query, params: Parameters, keep: ?[]const bool) Allocator.Error!Query {
    const p = &q.pattern;
    const n = p.numAtoms();
    var b = try query.Builder.init(allocator);
    errdefer b.deinit();
    const scratch = b.allocator;
    try b.atom_exprs.appendSlice(scratch, q.atom_exprs);
    try b.bond_exprs.appendSlice(scratch, q.bond_exprs);
    for (q.recursive) |r| _ = try b.addRecursive(try copyPattern(scratch, &r));

    // Rings of the pattern graph itself.
    var skeleton = Mol.init(scratch);
    for (0..n) |_| _ = try skeleton.addAtom(.{ .atomic_num = 6 });
    for (p.bonds) |bond| _ = try skeleton.addBond(bond.begin, bond.end, .single);
    const info = try skeleton.ringInfo();

    const map = try scratch.alloc(AtomIdx, n);
    var g: query.GraphBuilder = .{};
    for (p.atoms, 0..) |qa, i| {
        if (keep) |k| {
            if (!k[i]) {
                map[i] = mol_mod.removed_atom;
                continue;
            }
        }
        const idx: AtomIdx = @intCast(i);
        const in_ring = info.atom_ring_count[i] != 0;
        const dummy = queryAtomicNum(q.atom_exprs, qa.expr) == 0;
        const mapped = qa.atom_map != 0;
        var expr = qa.expr;
        if (params.make_atoms_generic and applies(params.make_atoms_generic_flags & (ignore_chains | ignore_rings | ignore_mapped), in_ring, dummy, mapped)) {
            expr = try b.atomExpr(.any);
        }
        if (params.adjust_degree and applies(params.adjust_degree_flags, in_ring, dummy, mapped)) {
            expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.degree, @intCast(p.degree(idx))) }));
        }
        if (params.adjust_heavy_degree and applies(params.adjust_heavy_degree_flags, in_ring, dummy, mapped)) {
            var heavy: i32 = 0;
            for (p.bondsOf(idx)) |bi| {
                if (queryAtomicNum(q.atom_exprs, p.atoms[p.bonds[bi].other(idx)].expr) != 1) heavy += 1;
            }
            expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.heavy_degree, heavy) }));
        }
        if (params.adjust_ring_count and applies(params.adjust_ring_count_flags, in_ring, dummy, mapped)) {
            expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.ring_count, @intCast(info.atom_ring_count[i])) }));
        }
        if (params.adjust_ring_chain and applies(params.adjust_ring_chain_flags, in_ring, dummy, mapped)) {
            const ring = try b.atomExpr(.{ .range = .atLeast(.ring_count, 1) });
            expr = try b.atomBoth(expr, if (in_ring) ring else try b.atomExpr(.{ .not = ring }));
        }
        var copy = qa;
        copy.expr = expr;
        map[i] = try g.addAtom(&b, copy);
    }
    const bond_map = try scratch.alloc(BondIdx, p.bonds.len);
    @memset(bond_map, std.math.maxInt(BondIdx));
    for (p.bonds, 0..) |bond, bi| {
        const begin = map[bond.begin];
        const end = map[bond.end];
        if (begin == mol_mod.removed_atom or end == mol_mod.removed_atom) continue;
        var copy = bond;
        copy.begin = begin;
        copy.end = end;
        if (params.make_bonds_generic) {
            const in_ring = info.bond_ring_count[bi] != 0;
            const skip = (params.make_bonds_generic_flags & ignore_chains != 0 and !in_ring) or
                (params.make_bonds_generic_flags & ignore_rings != 0 and in_ring);
            if (!skip) copy.expr = try b.bondExpr(.any);
        }
        if (copy.stereo != .none) {
            const r0 = map[bond.stereo_atoms[0]];
            const r1 = map[bond.stereo_atoms[1]];
            if (r0 == mol_mod.removed_atom or r1 == mol_mod.removed_atom) copy.stereo = .none else copy.stereo_atoms = .{ r0, r1 };
        }
        bond_map[bi] = try g.addBond(&b, copy);
    }
    // Chirality tags refer to the pattern's own bond lists, which need not
    // be in bond index order (`query.fromMol`).
    for (0..n) |i| {
        if (map[i] == mol_mod.removed_atom) continue;
        const list = &g.adjacency.items[map[i]];
        list.clearRetainingCapacity();
        for (p.bondsOf(@intCast(i))) |bi| {
            if (bond_map[bi] != std.math.maxInt(BondIdx)) try list.append(scratch, bond_map[bi]);
        }
    }
    const pattern = try g.finish(&b, false);
    var out = b.finish(pattern);
    out.uses_hybridization = q.uses_hybridization;
    return out;
}

/// The element a query atom names, as RDKit's atomic number of a query
/// atom: the first element of an `and`, 0 for anything else.
fn queryAtomicNum(exprs: []const query.AtomExpr, e: ExprIdx) u8 {
    return switch (exprs[e]) {
        .element, .aliphatic_element, .aromatic_element => |z| z,
        .both => |c| blk: {
            const z = queryAtomicNum(exprs, c[0]);
            break :blk if (z != 0) z else queryAtomicNum(exprs, c[1]);
        },
        else => 0,
    };
}

pub fn copyPattern(arena: Allocator, p: *const query.Pattern) Allocator.Error!query.Pattern {
    const plan = try arena.alloc(query.Step, p.plan.len);
    for (p.plan, plan) |s, *d| d.* = .{ .atom = s.atom, .parent = s.parent, .closures = try arena.dupe(query.Step.Link, s.closures) };
    return .{
        .atoms = try arena.dupe(query.QueryAtom, p.atoms),
        .bonds = try arena.dupe(query.QueryBond, p.bonds),
        .offsets = try arena.dupe(u32, p.offsets),
        .adjacency = try arena.dupe(BondIdx, p.adjacency),
        .plan = plan,
        .has_chiral_atoms = p.has_chiral_atoms,
        .has_stereo_bonds = p.has_stereo_bonds,
    };
}

/// Neighbours that are not hydrogen atoms (RDKit's total degree minus all
/// hydrogens; implicit ones cancel out).
fn heavyDegree(mol: *const Mol, idx: AtomIdx) u32 {
    var count: u32 = 0;
    for (mol.bondsOf(idx)) |bi| {
        if (mol.atoms.items[mol.neighbor(idx, bi)].atomic_num != 1) count += 1;
    }
    return count;
}

/// The test of a plain atom (`Atom::Match`, as in `query.fromMol`), or of
/// the query atom RDKit makes from it.
fn baseExpr(b: *query.Builder, a: mol_mod.Atom, converted: bool) Allocator.Error!ExprIdx {
    var expr = try b.atomExpr(.{ .element = a.atomic_num });
    if (a.atomic_num == 0 and !converted) {
        if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .dummy_isotope = a.isotope }));
        return expr;
    }
    if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.isotope, a.isotope) }));
    if (a.formal_charge != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.charge, a.formal_charge) }));
    if (a.radical_electrons != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.radical_electrons, a.radical_electrons) }));
    return expr;
}

const testing = std.testing;

fn countWith(target: []const u8, pattern: []const u8, params: Parameters) !usize {
    const root = @import("root.zig");
    var t = try root.parseSmiles(testing.allocator, target, .{});
    defer t.deinit();
    var p = try root.parseSmiles(testing.allocator, pattern, .{});
    defer p.deinit();
    var q = try adjust(testing.allocator, &p, params);
    defer q.deinit();
    return @import("substructure.zig").countMatches(testing.allocator, &t, &q, .{});
}

test "an adjusted query keeps the chirality of a pattern made from a molecule" {
    const root = @import("root.zig");
    const substructure = @import("substructure.zig");
    const a = testing.allocator;
    var same = try root.parseSmiles(a, "F[C@](Cl)(Br)I", .{});
    defer same.deinit();
    var mirror = try root.parseSmiles(a, "F[C@@](Cl)(Br)I", .{});
    defer mirror.deinit();
    // A bond list that is not in bond index order (as code that renumbers
    // bonds can leave it), with the tag adjusted to say the same.
    var m = try same.clone(a);
    defer m.deinit();
    std.mem.swap(BondIdx, &m.adjacency.items[1].items[0], &m.adjacency.items[1].items[1]);
    m.atoms.items[1].chiral_tag = m.atoms.items[1].chiral_tag.flipped();
    var q = try query.fromMol(a, &m);
    defer q.deinit();
    try testing.expectEqual(@as(usize, 1), try substructure.countMatches(a, &same, &q, .{ .use_chirality = true }));
    try testing.expectEqual(@as(usize, 0), try substructure.countMatches(a, &mirror, &q, .{ .use_chirality = true }));
    var adjusted = try adjustQuery(a, &q, .noAdjustments());
    defer adjusted.deinit();
    try testing.expectEqual(@as(usize, 1), try substructure.countMatches(a, &same, &adjusted, .{ .use_chirality = true }));
    try testing.expectEqual(@as(usize, 0), try substructure.countMatches(a, &mirror, &adjusted, .{ .use_chirality = true }));
}

test "parameters by RDKit's names" {
    const p = try parseParameters("adjustDegree=0,adjustRingCount=true,adjustRingCountFlags=IGNORERINGS|IGNOREDUMMIES", .{});
    try testing.expect(!p.adjust_degree);
    try testing.expect(p.adjust_ring_count);
    try testing.expectEqual(ignore_rings | ignore_dummies, p.adjust_ring_count_flags);
    try testing.expect(p.make_dummies_queries);
    try testing.expectError(error.InvalidParameters, parseParameters("adjustDegree=2", .{}));
    try testing.expectError(error.InvalidParameters, parseParameters("noSuchThing=1", .{}));
    try testing.expectError(error.InvalidParameters, parseParameters("adjustDegreeFlags=IGNOREWHAT", .{}));
}

test "SMARTS queries are adjusted on their own graph" {
    const root = @import("root.zig");
    var q = try @import("smarts.zig").parse(testing.allocator, "*C(=O)O", null);
    defer q.deinit();
    var adjusted = try adjustQuery(testing.allocator, &q, .{ .adjust_degree_flags = ignore_dummies, .adjust_ring_count = true, .adjust_ring_count_flags = ignore_dummies });
    defer adjusted.deinit();
    const text = try @import("smarts_writer.zig").write(testing.allocator, &adjusted);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("*[C&D3&R0](=[O&D1&R0])[O&D1&R0]", text);
    var m = try root.parseSmiles(testing.allocator, "CC(=O)OC", .{});
    defer m.deinit();
    // The ester oxygen has a second neighbour.
    try testing.expectEqual(@as(usize, 0), try @import("substructure.zig").countMatches(testing.allocator, &m, &adjusted, .{}));
}

test "degree queries keep substituents off ring atoms" {
    // RDKit's documentation example: the pattern's ring atoms keep their
    // degree, chain atoms do not.
    try testing.expectEqual(@as(usize, 1), try countWith("Cc1ccccc1", "c1ccccc1", .noAdjustments()));
    try testing.expectEqual(@as(usize, 0), try countWith("Cc1ccccc1", "c1ccccc1", .{}));
    try testing.expectEqual(@as(usize, 1), try countWith("Cc1ccccc1", "Cc1ccccc1", .{}));
    try testing.expectEqual(@as(usize, 1), try countWith("CCc1ccccc1", "Cc1ccccc1", .{}));
    try testing.expectEqual(@as(usize, 0), try countWith("Cc1cc(C)ccc1", "Cc1ccccc1", .{}));
    // Dummies are any atom; their degree is not fixed.
    try testing.expectEqual(@as(usize, 1), try countWith("Oc1ccccc1", "*c1ccccc1", .{}));
    try testing.expectEqual(@as(usize, 0), try countWith("Oc1ccccc1", "*c1ccccc1", .noAdjustments()));
}

test "ring counts, ring chain and generic atoms and bonds" {
    var p: Parameters = .{ .adjust_degree = false, .adjust_ring_count = true };
    try testing.expectEqual(@as(usize, 0), try countWith("c1ccc2ccccc2c1", "c1ccccc1", p));
    try testing.expectEqual(@as(usize, 2), try countWith("c1ccccc1-c1ccccc1", "c1ccccc1", p));
    p = .{ .adjust_degree = false, .adjust_ring_chain = true };
    try testing.expectEqual(@as(usize, 0), try countWith("C1CCCCC1", "CCC", p));
    try testing.expectEqual(@as(usize, 1), try countWith("CCCC1CCCCC1", "CCC", p));
    p = .{ .adjust_degree = false, .make_atoms_generic = true };
    try testing.expectEqual(@as(usize, 1), try countWith("c1ccncc1", "c1ccccc1", p));
    p = .{ .adjust_degree = false, .make_bonds_generic = true };
    try testing.expectEqual(@as(usize, 1), try countWith("C1CCCCC1", "c1ccccc1", p));
    p = .{ .adjust_degree = false, .adjust_heavy_degree = true, .adjust_heavy_degree_flags = ignore_none };
    try testing.expectEqual(@as(usize, 0), try countWith("CC(C)O", "CCO", p));
    try testing.expectEqual(@as(usize, 1), try countWith("OCC", "CCO", p));
}

test "conjugated five-rings and single bonds next to aromatic atoms" {
    var p: Parameters = .{ .adjust_degree = false, .adjust_conjugated_five_rings = true };
    // A cyclopentadiene pattern matches the aromatic five-ring of azulene.
    try testing.expectEqual(@as(usize, 0), try countWith("c1ccc2cccc2cc1", "C1=CC=CC1", .noAdjustments()));
    try testing.expectEqual(@as(usize, 1), try countWith("c1ccc2cccc2cc1", "C1=CC=CC1", p));
    p = .{ .adjust_degree = false, .adjust_single_bonds_to_degree_one_neighbors = true };
    try testing.expectEqual(@as(usize, 4), try countWith("c1ccc2ccccc2c1", "Cc1ccccc1", p));
    try testing.expectEqual(@as(usize, 0), try countWith("c1ccc2ccccc2c1", "Cc1ccccc1", .noAdjustments()));
}
