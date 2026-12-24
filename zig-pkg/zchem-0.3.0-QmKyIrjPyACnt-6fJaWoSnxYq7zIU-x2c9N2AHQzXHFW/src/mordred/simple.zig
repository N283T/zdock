//! Counts and other simple mordred families: AcidBase, Aromatic, AtomCount,
//! BondCount, CarbonTypes, Constitutional, CPSA (the two charge ratios that
//! need no coordinates), FragmentComplexity, Framework, HydrogenBond,
//! Lipinski, LogS, McGowanVolume, Polarizability, RingCount, RotatableBond,
//! SLogP, TopoPSA, VdwVolumeABC and Weight.
//!
//! Where mordred calls an RDKit function the zchem equivalent is used
//! (`descriptors.zig`, `crippen.zig`, `gasteiger.zig`); those are tested
//! against RDKit on their own.

const std = @import("std");
const ctx_mod = @import("context.zig");
const props = @import("properties.zig");
const descriptors = @import("../descriptors.zig");
const gasteiger = @import("../gasteiger.zig");
const stereo = @import("../stereo.zig");
const topological = @import("../topological.zig");
const mol_mod = @import("../mol.zig");
const relevant_cycles = @import("../relevant_cycles.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

// ---------------------------------------------------------------------------
// AcidBase

pub const acid_smarts = [_][]const u8{
    "[O;H1]-[C,S,P]=O",
    "[*;-;!$(*~[*;+])]",
    "[NH](S(=O)=O)C(F)(F)F",
    "n1nnnc1",
};

pub const base_smarts = [_][]const u8{
    "[NH2]-[CX4]",
    "[NH](-[CX4])-[CX4]",
    "N(-[CX4])(-[CX4])-[CX4]",
    "[*;+;!$(*~[*;-])]",
    "N=C-N",
    "N-C=N",
};

pub const acid_base: Family = .{ .name = "AcidBase", .names = &.{ "nAcid", "nBase" }, .compute = acidBase };

fn acidBase(ctx: *Context, out: []Value) Error!void {
    // mordred matches on the molecule with explicit hydrogens; the patterns
    // only use total hydrogen counts and degrees, which are the same.
    out[0] = Value.int(try ctx.countMatches(&ctx.shared.acid));
    out[1] = Value.int(try ctx.countMatches(&ctx.shared.base));
}

// ---------------------------------------------------------------------------
// Aromatic

pub const aromatic: Family = .{ .name = "Aromatic", .names = &.{ "nAromAtom", "nAromBond" }, .compute = aromaticCounts };

fn aromaticCounts(ctx: *Context, out: []Value) Error!void {
    const g = &(try ctx.view(false, false)).graph;
    var na: u32 = 0;
    for (g.aromatic) |f| na += @intFromBool(f);
    var nb: u32 = 0;
    for (g.bonds) |b| nb += @intFromBool(b.aromatic);
    out[0] = Value.int(na);
    out[1] = Value.int(nb);
}

// ---------------------------------------------------------------------------
// AtomCount

pub const atom_count: Family = .{
    .name = "AtomCount",
    .names = &.{ "nAtom", "nHeavyAtom", "nSpiro", "nBridgehead", "nHetero", "nH", "nB", "nC", "nN", "nO", "nS", "nP", "nF", "nCl", "nBr", "nI", "nX" },
    .compute = atomCount,
};

fn atomCount(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    var n_atoms: u32 = 0;
    var by_element: [256]u32 = @splat(0);
    var n_x: u32 = 0;
    for (m.atoms.items) |a| {
        n_atoms += 1 + a.totalHs();
        by_element[a.atomic_num] += 1;
        by_element[1] += a.totalHs();
        switch (a.atomic_num) {
            9, 17, 35, 53, 85, 117 => n_x += 1,
            else => {},
        }
    }
    out[0] = Value.int(n_atoms);
    out[1] = Value.int(m.numAtoms());
    out[2] = Value.int(try descriptors.spiroAtomCount(m));
    out[3] = Value.int(try descriptors.bridgeheadAtomCount(m));
    out[4] = Value.int(descriptors.heteroatomCount(m));
    const elements = [_]u8{ 1, 5, 6, 7, 8, 16, 15, 9, 17, 35, 53 };
    for (elements, out[5..16]) |z, *o| o.* = Value.int(by_element[z]);
    out[16] = Value.int(n_x);
}

// ---------------------------------------------------------------------------
// BondCount

pub const bond_count: Family = .{
    .name = "BondCount",
    .names = &.{ "nBonds", "nBondsO", "nBondsS", "nBondsD", "nBondsT", "nBondsA", "nBondsM", "nBondsKS", "nBondsKD" },
    .compute = bondCount,
};

fn countBonds(g: *const Graph, comptime pred: fn (Graph.Edge) bool) u32 {
    var n: u32 = 0;
    for (g.bonds) |b| n += @intFromBool(pred(b));
    return n;
}

fn isSingle(b: Graph.Edge) bool {
    return b.order == .single;
}
fn isDouble(b: Graph.Edge) bool {
    return b.order == .double;
}
fn isTriple(b: Graph.Edge) bool {
    return b.order == .triple;
}
fn isAromaticBond(b: Graph.Edge) bool {
    return b.aromatic or b.order == .aromatic;
}
fn isMultiple(b: Graph.Edge) bool {
    return b.aromatic or b.order != .single;
}

fn bondCount(ctx: *Context, out: []Value) Error!void {
    const h = &(try ctx.view(true, false)).graph;
    const g = &(try ctx.view(false, false)).graph;
    out[0] = Value.int(h.bonds.len);
    out[1] = Value.int(g.bonds.len);
    out[2] = Value.int(countBonds(h, isSingle));
    out[3] = Value.int(countBonds(g, isDouble));
    out[4] = Value.int(countBonds(g, isTriple));
    out[5] = Value.int(countBonds(g, isAromaticBond));
    out[6] = Value.int(countBonds(g, isMultiple));
    out[7] = Value.int(countBonds(&(try ctx.view(true, true)).graph, isSingle));
    out[8] = Value.int(countBonds(&(try ctx.view(false, true)).graph, isDouble));
}

// ---------------------------------------------------------------------------
// CarbonTypes

pub const carbon_types: Family = .{
    .name = "CarbonTypes",
    .names = &.{ "C1SP1", "C2SP1", "C1SP2", "C2SP2", "C3SP2", "C1SP3", "C2SP3", "C3SP3", "C4SP3", "HybRatio", "FCSP3" },
    .compute = carbonTypes,
};

fn carbonTypes(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const conjugated = try ctx.allocator.alloc(bool, m.numBonds());
    stereo.findConjugatedBonds(m, conjugated);
    // counts[sp][carbon neighbours], sp 1 to 3.
    var counts: [4][5]u32 = @splat(@splat(0));
    for (m.atoms.items, 0..) |a, i| {
        if (a.atomic_num != 6) continue;
        const idx: u32 = @intCast(i);
        var carbons: usize = 0;
        for (m.bondsOf(idx)) |bi| carbons += @intFromBool(m.atoms.items[m.neighbor(idx, bi)].atomic_num == 6);
        const sp: usize = switch (topological.hybridization(m, conjugated, idx)) {
            1 => 1,
            2 => 2,
            3, 4, 5 => 3,
            else => 0,
        };
        if (sp == 0 or carbons > 4) continue;
        counts[sp][carbons] += 1;
    }
    const pairs = [_][2]usize{ .{ 1, 1 }, .{ 2, 1 }, .{ 1, 2 }, .{ 2, 2 }, .{ 3, 2 }, .{ 1, 3 }, .{ 2, 3 }, .{ 3, 3 }, .{ 4, 3 } };
    for (pairs, out[0..9]) |p, *o| o.* = Value.int(counts[p[1]][p[0]]);
    var n_sp2: u32 = 0;
    var n_sp3: u32 = 0;
    for (counts[2]) |c| n_sp2 += c;
    for (counts[3]) |c| n_sp3 += c;
    out[9] = if (n_sp2 + n_sp3 == 0) .{ .missing = .undefined } else Value.of(fl(n_sp3) / fl(n_sp2 + n_sp3));
    out[10] = Value.of(descriptors.fractionCsp3(m));
}

// ---------------------------------------------------------------------------
// Constitutional

const constitutional_props = props.propsWith(false, false);

pub const constitutional: Family = .{
    .name = "Constitutional",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for ([_][]const u8{ "S", "M" }) |prefix| {
            for (constitutional_props) |p| names = names ++ [1][]const u8{prefix ++ @tagName(p)};
        }
        break :blk names;
    },
    .compute = constitutionalCompute,
};

fn constitutionalCompute(ctx: *Context, out: []Value) Error!void {
    const h = &(try ctx.view(true, false)).graph;
    const k = constitutional_props.len;
    for (constitutional_props, 0..) |p, j| {
        const carbon = p.elemental(6);
        var sum: f64 = 0;
        var missing = false;
        for (h.z) |z| {
            const v = p.elemental(z);
            if (std.math.isNan(v)) missing = true;
            sum += v / carbon;
        }
        if (missing) {
            out[j] = .{ .missing = .missing_property };
            out[k + j] = .{ .missing = .missing_property };
        } else {
            out[j] = Value.of(sum);
            out[k + j] = Value.of(sum / fl(h.n));
        }
    }
}

// ---------------------------------------------------------------------------
// CPSA: the relative charges, from Gasteiger charges of the molecule with
// explicit hydrogens.

pub const cpsa: Family = .{ .name = "CPSA", .names = &.{ "RNCG", "RPCG" }, .compute = cpsaCompute };

/// Gasteiger charges with explicit hydrogens (mordred's atomic property
/// `c`), or null when one is NaN.
pub fn gasteigerCharges(ctx: *Context) Error!?[]const f64 {
    const v = try ctx.view(true, false);
    const q = try gasteiger.charges(ctx.allocator, v.mol);
    for (q) |c| if (std.math.isNan(c)) return null;
    return q;
}

fn relativeCharge(q: []const f64, negative: bool) Value {
    var sum: f64 = 0;
    var qmax: f64 = 0;
    var found = false;
    for (q) |c| {
        if (negative and !(c < 0)) continue;
        if (!negative and !(c > 0)) continue;
        sum += c;
        if (!found or @abs(c) > @abs(qmax)) qmax = c;
        found = true;
    }
    if (!found) return Value.of(0);
    return Value.float(qmax / sum);
}

fn cpsaCompute(ctx: *Context, out: []Value) Error!void {
    const q = try gasteigerCharges(ctx) orelse {
        out[0] = .{ .missing = .missing_property };
        out[1] = .{ .missing = .missing_property };
        return;
    };
    out[0] = relativeCharge(q, true);
    out[1] = relativeCharge(q, false);
}

// ---------------------------------------------------------------------------
// FragmentComplexity

pub const fragment_complexity: Family = .{ .name = "FragmentComplexity", .names = &.{"fragCpx"}, .compute = fragmentComplexity };

fn fragmentComplexity(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const a: i64 = m.numAtoms();
    const b: i64 = m.numBonds();
    var h: u32 = 0;
    for (m.atoms.items) |at| h += @intFromBool(at.atomic_num != 6);
    out[0] = Value.of(fl(@abs(b * b - a * a + a)) + fl(h) / 100.0);
}

// ---------------------------------------------------------------------------
// Framework

pub const framework: Family = .{ .name = "Framework", .names = &.{"fMF"}, .compute = frameworkCompute };

fn frameworkCompute(ctx: *Context, out: []Value) Error!void {
    // Atoms in rings plus the acyclic atoms on a path between two rings.
    // An acyclic atom separates its neighbours, so it links rings exactly
    // when two of its branches reach a ring atom.
    const m = ctx.mol;
    const info = try m.ringInfo();
    const n = m.numAtoms();
    const allocator = ctx.allocator;
    const in_ring = try allocator.alloc(bool, n);
    @memset(in_ring, false);
    for (info.atom_rings) |r| for (r) |a| {
        in_ring[a] = true;
    };
    const seen = try allocator.alloc(u32, n);
    @memset(seen, std.math.maxInt(u32));
    const stack = try allocator.alloc(u32, n);
    var count: u32 = 0;
    var stamp: u32 = 0;
    for (0..n) |i| {
        const a: u32 = @intCast(i);
        if (in_ring[a]) {
            count += 1;
            continue;
        }
        if (m.degree(a) < 2) continue;
        var branches: u32 = 0;
        for (m.bondsOf(a)) |bi| {
            const start = m.neighbor(a, bi);
            stamp += 1;
            seen[a] = stamp;
            seen[start] = stamp;
            stack[0] = start;
            var top: usize = 1;
            const found = while (top > 0) {
                top -= 1;
                const u = stack[top];
                if (in_ring[u]) break true;
                for (m.bondsOf(u)) |bj| {
                    const v = m.neighbor(u, bj);
                    if (seen[v] == stamp) continue;
                    seen[v] = stamp;
                    stack[top] = v;
                    top += 1;
                }
            } else false;
            if (found) {
                branches += 1;
                if (branches == 2) break;
            }
        }
        if (branches >= 2) count += 1;
    }
    const h = &(try ctx.view(true, false)).graph;
    out[0] = Value.of(fl(count) / fl(h.n));
}

// ---------------------------------------------------------------------------
// HydrogenBond

pub const hydrogen_bond: Family = .{ .name = "HydrogenBond", .names = &.{ "nHBAcc", "nHBDon" }, .compute = hydrogenBond };

fn hydrogenBond(ctx: *Context, out: []Value) Error!void {
    out[0] = Value.int(try descriptors.hBondAcceptorCount(ctx.mol));
    out[1] = Value.int(descriptors.hBondDonorCount(ctx.mol));
}

// ---------------------------------------------------------------------------
// Lipinski

pub const lipinski: Family = .{ .name = "Lipinski", .names = &.{ "Lipinski", "GhoseFilter" }, .compute = lipinskiCompute };

fn lipinskiCompute(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const c = try ctx.shared.crippen.calc(ctx.allocator, m);
    const mw = descriptors.exactMass(m);
    const hbd = descriptors.hBondDonorCount(m);
    const hba = try descriptors.hBondAcceptorCount(m);
    out[0] = Value.boolean(hbd <= 5 and hba <= 10 and mw <= 500 and c.logp <= 5);
    const n = (try ctx.view(true, false)).graph.n;
    out[1] = Value.boolean(160 <= mw and mw <= 480 and 20 <= n and n <= 70 and
        -0.4 <= c.logp and c.logp <= 5.6 and 40 <= c.mr and c.mr <= 130);
}

// ---------------------------------------------------------------------------
// LogS

pub const logs_smarts = [_][]const u8{
    "[NH0;X3;v3]", "[NH2;X3;v3]", "[nH0;X3]", "[OH0;X2;v2]", "[OH0;X1;v2]", "[OH1;X2;v2]",
    "[CH2;!R]",    "[CH3;!R]",    "[CH0;R]",  "[CH2;R]",     "[ch0]",       "[ch1]",
    "F",           "Cl",          "Br",       "I",
};
const logs_weights = [_]f64{
    0.71535,  0.41056,  0.82535,  0.31464,  0.14787,  0.62998,
    -0.35634, -0.33888, -0.21912, -0.23057, -0.37570, -0.22435,
    -0.21728, -0.49721, -0.57982, -0.51547,
};

pub const log_s: Family = .{ .name = "LogS", .names = &.{"FilterItLogS"}, .compute = logS };

fn logS(ctx: *Context, out: []Value) Error!void {
    var v = 0.89823 - 0.10369 * @sqrt(descriptors.molWeight(ctx.mol));
    for (ctx.shared.logs, logs_weights) |*q, w| v += fl(try ctx.countMatches(q)) * w;
    out[0] = Value.of(v);
}

// ---------------------------------------------------------------------------
// McGowanVolume

pub const mc_gowan_volume: Family = .{ .name = "McGowanVolume", .names = &.{"VMcGowan"}, .compute = mcGowan };

fn mcGowan(ctx: *Context, out: []Value) Error!void {
    const h = &(try ctx.view(true, false)).graph;
    var sum: f64 = 0;
    for (h.z) |z| sum += props.mc_gowan_volume.get(z);
    out[0] = Value.float(sum - fl(h.bonds.len) * 6.56);
}

// ---------------------------------------------------------------------------
// Polarizability

pub const polarizability: Family = .{ .name = "Polarizability", .names = &.{ "apol", "bpol" }, .compute = polarizabilityCompute };

fn polarizabilityCompute(ctx: *Context, out: []Value) Error!void {
    const h = &(try ctx.view(true, false)).graph;
    const t = props.polarizability94;
    var a: f64 = 0;
    for (h.z) |z| a += t.get(z);
    var b: f64 = 0;
    for (h.bonds) |e| b += @abs(t.get(h.z[e.a]) - t.get(h.z[e.b]));
    out[0] = Value.float(a);
    out[1] = Value.float(b);
}

// ---------------------------------------------------------------------------
// RingCount

const RingSpec = struct { order: ?u8, greater: bool, fused: bool, arom: ?bool, hetero: ?bool };

const ring_specs = blk: {
    var specs: []const RingSpec = &.{};
    for ([_]bool{ false, true }) |fused| {
        for ([_]?bool{ null, true, false }) |arom| {
            for ([_]?bool{ null, true }) |hetero| {
                specs = specs ++ [1]RingSpec{.{ .order = null, .greater = false, .fused = fused, .arom = arom, .hetero = hetero }};
                for ((if (fused) 4 else 3)..13) |n| {
                    specs = specs ++ [1]RingSpec{.{ .order = n, .greater = false, .fused = fused, .arom = arom, .hetero = hetero }};
                }
                specs = specs ++ [1]RingSpec{.{ .order = 12, .greater = true, .fused = fused, .arom = arom, .hetero = hetero }};
            }
        }
    }
    break :blk specs;
};

fn ringName(comptime s: RingSpec) []const u8 {
    var name: []const u8 = "n";
    if (s.greater) name = name ++ "G";
    if (s.order) |o| name = name ++ std.fmt.comptimePrint("{d}", .{o});
    if (s.fused) name = name ++ "F";
    if (s.arom) |a| name = name ++ (if (a) "a" else "A");
    if (s.hetero) |h| name = name ++ (if (h) "H" else "C");
    return name ++ "Ring";
}

pub const ring_count: Family = .{
    .name = "RingCount",
    .names = blk: {
        @setEvalBranchQuota(100_000);
        var names: []const []const u8 = &.{};
        for (ring_specs) |s| names = names ++ [1][]const u8{ringName(s)};
        break :blk names;
    },
    .compute = ringCount,
};

/// Atom sets of the rings (mordred `Rings`: `GetSymmSSSR`, every relevant
/// cycle, `relevant_cycles`) or of the fused ring systems (`FusedRings`:
/// unions of rings sharing two or more atoms, systems of one ring left out).
pub fn ringSets(ctx: *Context, fused: bool) Error![]const []const u32 {
    // `ctx.allocator` is the per-molecule arena: the set is not freed.
    const key = "relevant_cycles";
    const set: *relevant_cycles.Set = if (ctx.cache.get(key)) |p| @ptrCast(@alignCast(p)) else blk: {
        const s = try ctx.allocator.create(relevant_cycles.Set);
        s.* = try relevant_cycles.ofMol(ctx.allocator, ctx.mol);
        try ctx.cache.put(ctx.allocator, key, s);
        break :blk s;
    };
    const rings: []const []const u32 = set.atom_rings;
    if (!fused) return rings;
    const allocator = ctx.allocator;
    const nr = rings.len;
    if (nr < 2) return &.{};
    const n = ctx.mol.numAtoms();
    // Union-find over rings.
    const parent = try allocator.alloc(usize, nr);
    for (parent, 0..) |*p, i| p.* = i;
    const in_edge = try allocator.alloc(bool, nr);
    @memset(in_edge, false);
    const mark = try allocator.alloc(bool, n);
    for (0..nr) |i| {
        @memset(mark, false);
        for (rings[i]) |a| mark[a] = true;
        for (i + 1..nr) |j| {
            var shared: usize = 0;
            for (rings[j]) |a| shared += @intFromBool(mark[a]);
            if (shared < 2) continue;
            in_edge[i] = true;
            in_edge[j] = true;
            const ri = find(parent, i);
            const rj = find(parent, j);
            if (ri != rj) parent[ri] = rj;
        }
    }
    var out: std.ArrayList([]const u32) = .empty;
    for (0..nr) |root| {
        if (!in_edge[root] or find(parent, root) != root) continue;
        @memset(mark, false);
        var atoms: std.ArrayList(u32) = .empty;
        for (0..nr) |i| {
            if (!in_edge[i] or find(parent, i) != root) continue;
            for (rings[i]) |a| {
                if (mark[a]) continue;
                mark[a] = true;
                try atoms.append(allocator, a);
            }
        }
        try out.append(allocator, atoms.items);
    }
    return out.items;
}

fn find(parent: []usize, i: usize) usize {
    var x = i;
    while (parent[x] != x) x = parent[x];
    return x;
}

fn ringCount(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const sets = [2][]const []const u32{ try ringSets(ctx, false), try ringSets(ctx, true) };
    inline for (ring_specs, 0..) |s, k| {
        var count: u32 = 0;
        for (sets[@intFromBool(s.fused)]) |r| {
            if (s.order) |o| {
                if (s.greater and r.len < o) continue;
                if (!s.greater and r.len != o) continue;
            }
            if (s.arom) |want| {
                var all = true;
                for (r) |a| all = all and m.atoms.items[a].is_aromatic;
                if (all != want) continue;
            }
            if (s.hetero) |want| {
                var any = false;
                for (r) |a| any = any or m.atoms.items[a].atomic_num != 6;
                if (any != want) continue;
            }
            count += 1;
        }
        out[k] = Value.int(count);
    }
}

// ---------------------------------------------------------------------------
// RotatableBond

pub const rotatable_bond: Family = .{ .name = "RotatableBond", .names = &.{ "nRot", "RotRatio" }, .compute = rotatableBond };

fn rotatableBond(ctx: *Context, out: []Value) Error!void {
    const n = try descriptors.rotatableBondCount(ctx.mol);
    out[0] = Value.int(n);
    const nb = ctx.mol.numBonds();
    out[1] = if (nb == 0) .{ .missing = .division_by_zero } else Value.of(fl(n) / fl(nb));
}

// ---------------------------------------------------------------------------
// SLogP

pub const slogp: Family = .{ .name = "SLogP", .names = &.{ "SLogP", "SMR" }, .compute = slogpCompute };

fn slogpCompute(ctx: *Context, out: []Value) Error!void {
    const c = try ctx.shared.crippen.calc(ctx.allocator, ctx.mol);
    out[0] = Value.of(c.logp);
    out[1] = Value.of(c.mr);
}

// ---------------------------------------------------------------------------
// TopoPSA

pub const topo_psa: Family = .{ .name = "TopoPSA", .names = &.{ "TopoPSA(NO)", "TopoPSA" }, .compute = topoPsa };

const BondTally = struct {
    single: u32 = 0,
    double: u32 = 0,
    aromatic: u32 = 0,
    other: u32 = 0,

    fn is(self: BondTally, single: u32, double: u32, arom: u32) bool {
        return self.single == single and self.double == double and self.aromatic == arom and self.other == 0;
    }
};

/// Bond types around an atom of the molecule with explicit hydrogens (the
/// hydrogens are single bonds), aromatic bonds counted as aromatic.
fn tally(m: *const mol_mod.Mol, idx: u32) BondTally {
    var t: BondTally = .{ .single = m.atoms.items[idx].totalHs() };
    for (m.bondsOf(idx)) |bi| {
        const b = m.bonds.items[bi];
        if (b.is_aromatic or b.order == .aromatic) {
            t.aromatic += 1;
        } else switch (b.order) {
            .single => t.single += 1,
            .double => t.double += 1,
            else => t.other += 1,
        }
    }
    return t;
}

fn hydrogenCount(m: *const mol_mod.Mol, idx: u32) u32 {
    var n: u32 = m.atoms.items[idx].totalHs();
    for (m.bondsOf(idx)) |bi| n += @intFromBool(m.atoms.items[m.neighbor(idx, bi)].atomic_num == 1);
    return n;
}

fn phosphorus(m: *const mol_mod.Mol, idx: u32) f64 {
    const a = m.atoms.items[idx];
    if (a.formal_charge != 0 or a.is_aromatic) return 0;
    const nh = hydrogenCount(m, idx);
    const t = tally(m, idx);
    if (nh == 1 and t.is(3, 1, 0)) return 23.47;
    if (nh == 0) {
        if (t.is(3, 0, 0)) return 13.59;
        if (t.is(1, 1, 0)) return 34.14;
        if (t.is(3, 1, 0)) return 9.81;
    }
    return 0;
}

fn sulfur(m: *const mol_mod.Mol, idx: u32) f64 {
    const a = m.atoms.items[idx];
    if (a.formal_charge != 0) return 0;
    const nh = hydrogenCount(m, idx);
    const t = tally(m, idx);
    if (a.is_aromatic) {
        if (nh == 0) {
            if (t.is(0, 0, 2)) return 28.24;
            if (t.is(0, 1, 2)) return 21.70;
        }
    } else {
        if (nh == 1 and t.is(2, 0, 0)) return 38.80;
        if (nh == 0) {
            if (t.is(2, 0, 0)) return 25.30;
            if (t.is(0, 1, 0)) return 32.09;
            if (t.is(2, 1, 0)) return 19.21;
            if (t.is(2, 2, 0)) return 8.38;
        }
    }
    return 0;
}

fn topoPsa(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const base = try descriptors.tpsa(m, .{});
    out[0] = Value.of(base);
    var total = base;
    for (m.atoms.items, 0..) |a, i| {
        switch (a.atomic_num) {
            15 => total += phosphorus(m, @intCast(i)),
            16 => total += sulfur(m, @intCast(i)),
            else => {},
        }
    }
    out[1] = Value.of(total);
}

// ---------------------------------------------------------------------------
// VdwVolumeABC

pub const vdw_volume_abc: Family = .{ .name = "VdwVolumeABC", .names = &.{"Vabc"}, .compute = vdwVolumeAbc };

fn bondiVolume(z: u8) ?f64 {
    const r: f64 = switch (z) {
        1 => 1.20,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        17 => 1.75,
        35 => 1.85,
        15 => 1.80,
        16 => 1.80,
        33 => 1.85,
        5 => 2.13,
        14 => 2.10,
        34 => 1.90,
        else => return null,
    };
    return 4.0 / 3.0 * std.math.pi * r * r * r;
}

fn vdwVolumeAbc(ctx: *Context, out: []Value) Error!void {
    const h = &(try ctx.view(true, false)).graph;
    var ac: f64 = 0;
    for (h.z) |z| ac += bondiVolume(z) orelse {
        out[0] = .{ .missing = .missing_property };
        return;
    };
    const rings = try ringSets(ctx, false);
    var n_arom: u32 = 0;
    for (rings) |r| {
        var all = true;
        for (r) |a| all = all and ctx.mol.atoms.items[a].is_aromatic;
        n_arom += @intFromBool(all);
    }
    out[0] = Value.of(ac - 5.92 * fl(h.bonds.len) - 14.7 * fl(n_arom) - 3.8 * fl(rings.len - n_arom));
}

// ---------------------------------------------------------------------------
// Weight

pub const weight: Family = .{ .name = "Weight", .names = &.{ "MW", "AMW" }, .compute = weightCompute };

fn weightCompute(ctx: *Context, out: []Value) Error!void {
    const mw = descriptors.exactMass(ctx.mol);
    out[0] = Value.of(mw);
    out[1] = Value.of(mw / fl((try ctx.view(true, false)).graph.n));
}
