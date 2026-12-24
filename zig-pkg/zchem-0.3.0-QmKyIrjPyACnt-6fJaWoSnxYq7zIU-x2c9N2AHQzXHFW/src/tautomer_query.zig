//! Tautomer-insensitive substructure search: RDKit's `TautomerQuery`
//! (`Code/GraphMol/TautomerQuery`).
//!
//! `TautomerQuery.init` enumerates the tautomers of a molecule
//! (`tautomer.TautomerEnumerator`, RDKit's defaults) and builds a template:
//! the molecule as a pattern (`query.fromMol`) with the atoms that move
//! between tautomers reduced to their element and the bonds that change
//! matching single, double or aromatic. A match of the template is kept
//! when one tautomer fits the target at the changed atoms (element, charge,
//! isotope, unpaired electrons) and bonds (bond order), as
//! `TautomerQuery::matchTautomer` checks it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query = @import("query.zig");
const substructure = @import("substructure.zig");
const tautomer = @import("tautomer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query.Query;

pub const TautomerQuery = struct {
    allocator: Allocator,
    /// The tautomers, with the atom and bond order of the molecule.
    tautomers: tautomer.Result,
    template: Query,

    /// Builds the query of a sanitized molecule. The caller owns it.
    pub fn init(allocator: Allocator, mol: *const Mol) tautomer.Error!TautomerQuery {
        var enumerator = try tautomer.TautomerEnumerator.init(allocator, .{});
        defer enumerator.deinit();
        return initWith(allocator, &enumerator, mol);
    }

    /// The same with a given enumerator (its transforms and limits).
    pub fn initWith(allocator: Allocator, enumerator: *const tautomer.TautomerEnumerator, mol: *const Mol) tautomer.Error!TautomerQuery {
        var result = try enumerator.enumerate(allocator, mol);
        errdefer result.deinit();
        var template = try makeTemplate(allocator, mol, result.modified_atoms, result.modified_bonds);
        errdefer template.deinit();
        return .{ .allocator = allocator, .tautomers = result, .template = template };
    }

    pub fn deinit(self: *TautomerQuery) void {
        self.tautomers.deinit();
        self.template.deinit();
        self.* = undefined;
    }

    /// Matches in `target`, rows of target atoms indexed by the molecule's
    /// atoms; with `options.uniquify` one per set of atoms (the first
    /// found), as RDKit's `TautomerQuery::substructOf`.
    pub fn matches(self: *const TautomerQuery, allocator: Allocator, target: *Mol, options: substructure.Options) Allocator.Error!substructure.MatchList {
        var t = try substructure.Target.init(allocator, target);
        defer t.deinit();
        return self.matchesIn(allocator, &t, options);
    }

    /// `matches` against a prepared target.
    pub fn matchesIn(self: *const TautomerQuery, allocator: Allocator, target: *substructure.Target, options: substructure.Options) Allocator.Error!substructure.MatchList {
        var opts = options;
        opts.uniquify = false;
        opts.max_matches = std.math.maxInt(usize);
        var all = try target.allMatches(allocator, &self.template, opts);
        defer all.deinit();
        const width = all.width;
        var out: std.ArrayList(AtomIdx) = .empty;
        errdefer out.deinit(allocator);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            seen.deinit(allocator);
        }
        const sorted = try allocator.alloc(AtomIdx, width);
        defer allocator.free(sorted);
        var count: usize = 0;
        for (0..all.len()) |i| {
            if (count >= options.max_matches) break;
            const match = all.get(i);
            if (!self.anyTautomerFits(target.mol, match)) continue;
            if (options.uniquify) {
                @memcpy(sorted, match);
                std.mem.sort(AtomIdx, sorted, {}, std.sort.asc(AtomIdx));
                if (seen.contains(std.mem.sliceAsBytes(sorted))) continue;
                const key = try allocator.dupe(u8, std.mem.sliceAsBytes(sorted));
                seen.put(allocator, key, {}) catch |err| {
                    allocator.free(key);
                    return err;
                };
            }
            try out.appendSlice(allocator, match);
            count += 1;
        }
        return .{ .allocator = allocator, .atoms = try out.toOwnedSlice(allocator), .width = width };
    }

    /// Whether the query occurs in `target`.
    pub fn hasMatch(self: *const TautomerQuery, allocator: Allocator, target: *Mol) Allocator.Error!bool {
        var list = try self.matches(allocator, target, .{ .max_matches = 1, .uniquify = false });
        defer list.deinit();
        return list.len() != 0;
    }

    fn anyTautomerFits(self: *const TautomerQuery, target: *const Mol, match: []const AtomIdx) bool {
        for (self.tautomers.tautomers) |*taut| {
            if (fits(taut, target, match, self.tautomers.modified_atoms, self.tautomers.modified_bonds)) return true;
        }
        return false;
    }
};

/// RDKit's `matchTautomer`: the changed atoms and bonds of one tautomer
/// against the target atoms of a template match.
fn fits(taut: *const Mol, target: *const Mol, match: []const AtomIdx, modified_atoms: []const bool, modified_bonds: []const bool) bool {
    for (modified_atoms, 0..) |modified, i| {
        if (!modified) continue;
        const q = taut.atoms.items[i];
        const t = target.atoms.items[match[i]];
        // `Atom::Match`.
        if (q.atomic_num != t.atomic_num) return false;
        if (q.atomic_num == 0) {
            if (q.isotope != 0 and t.isotope != 0 and q.isotope != t.isotope) return false;
            continue;
        }
        if (q.formal_charge != 0 and q.formal_charge != t.formal_charge) return false;
        if (q.isotope != 0 and q.isotope != t.isotope) return false;
        if (q.radical_electrons != 0 and q.radical_electrons != t.radical_electrons) return false;
    }
    for (modified_bonds, 0..) |modified, bi| {
        if (!modified) continue;
        const b = taut.bonds.items[bi];
        const tb = target.bondBetween(match[b.begin], match[b.end]) orelse return false;
        if (target.bonds.items[tb].order != b.order) return false;
    }
    return true;
}

/// The molecule as a pattern, with the changed atoms reduced to their
/// element and the changed bonds single, double or aromatic.
fn makeTemplate(allocator: Allocator, mol: *const Mol, modified_atoms: []const bool, modified_bonds: []const bool) Allocator.Error!Query {
    var b = try query.Builder.init(allocator);
    errdefer b.deinit();
    var g: query.GraphBuilder = .{};
    for (mol.atoms.items, 0..) |a, i| {
        var expr = try b.atomExpr(.{ .element = a.atomic_num });
        if (!modified_atoms[i]) {
            if (a.atomic_num == 0) {
                if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .dummy_isotope = a.isotope }));
            } else {
                if (a.formal_charge != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.charge, a.formal_charge) }));
                if (a.isotope != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.isotope, a.isotope) }));
                if (a.radical_electrons != 0) expr = try b.atomBoth(expr, try b.atomExpr(.{ .range = .exactly(.radical_electrons, a.radical_electrons) }));
            }
        }
        _ = try g.addAtom(&b, .{ .expr = expr, .chiral_tag = a.chiral_tag, .atom_map = a.atom_map });
    }
    for (mol.bonds.items, 0..) |bond, bi| {
        const expr = if (modified_bonds[bi]) try b.bondExpr(.{ .either = .{
            try b.bondExpr(.{ .order = .single }),
            try b.bondExpr(.{ .either = .{ try b.bondExpr(.{ .order = .double }), try b.bondExpr(.{ .order = .aromatic }) } }),
        } }) else try b.bondExpr(.{ .order = bond.order });
        try g.bonds.append(b.allocator, .{
            .begin = bond.begin,
            .end = bond.end,
            .expr = expr,
            .is_double = bond.order == .double and !modified_bonds[bi],
            .stereo = if (modified_bonds[bi]) .none else bond.stereo,
            .stereo_atoms = bond.stereo_atoms,
        });
    }
    for (g.adjacency.items, 0..) |*list, i| try list.appendSlice(b.allocator, mol.bondsOf(@intCast(i)));
    const pattern = try g.finish(&b, false);
    return b.finish(pattern);
}

const testing = std.testing;

fn countTautomerMatches(pattern: []const u8, target: []const u8) !usize {
    const root = @import("root.zig");
    var p = try root.parseSmiles(testing.allocator, pattern, .{});
    defer p.deinit();
    var t = try root.parseSmiles(testing.allocator, target, .{});
    defer t.deinit();
    var tq = try TautomerQuery.init(testing.allocator, &p);
    defer tq.deinit();
    var list = try tq.matches(testing.allocator, &t, .{});
    defer list.deinit();
    return list.len();
}

test "tautomers of the pattern match" {
    // RDKit's example: the keto pattern finds the enol and the keto form.
    try testing.expectEqual(@as(usize, 1), try countTautomerMatches("O=C1CCCCC1", "OC1=CCCCC1"));
    try testing.expectEqual(@as(usize, 1), try countTautomerMatches("O=C1CCCCC1", "O=C1CCCCC1"));
    // 2-hydroxypyridine and 2-pyridone.
    try testing.expectEqual(@as(usize, 1), try countTautomerMatches("Oc1ccccn1", "O=c1cccc[nH]1"));
    // Not a tautomer: the double bond is too far away.
    try testing.expectEqual(@as(usize, 0), try countTautomerMatches("O=C1CCCCC1", "OC1CC=CCC1"));
}

fn matchOnce(allocator: Allocator, tq: *const TautomerQuery, target: *Mol) !void {
    var list = try tq.matches(allocator, target, .{});
    list.deinit();
}

test "matching frees everything when an allocation fails" {
    const root = @import("root.zig");
    var p = try root.parseSmiles(testing.allocator, "O=C1CCCCC1", .{});
    defer p.deinit();
    var t = try root.parseSmiles(testing.allocator, "OC1=CCCCC1", .{});
    defer t.deinit();
    var tq = try TautomerQuery.init(testing.allocator, &p);
    defer tq.deinit();
    _ = try t.ringInfo();
    try testing.checkAllAllocationFailures(testing.allocator, matchOnce, .{ &tq, &t });
}
