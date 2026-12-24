//! Topological and connectivity indices of RDKit's `GraphDescriptors`
//! module: Balaban J, Bertz CT, the Kier-Hall chi indices (`Chi0` to `Chi4`,
//! valence `Chi0v` to `Chi4v` and `Chi0n` to `Chi4n`), the Hall-Kier alpha
//! and Kappa 1 to 3.
//!
//! The chi and kappa indices come from `ConnectivityDescriptors.cpp`, which
//! counts paths with `findAllPathsOfLengthN` (`Subgraphs.cpp`): a path of
//! bonds is a walk over distinct atoms, except that its last atom may close
//! a ring on any earlier atom but the one before it; two walks that cover
//! the same bonds are one path. Bonds to hydrogen atoms (isotopes and the
//! like) are not part of any path.
//!
//! `Ipc` and `AvgIpc` follow `GraphDescriptors.Ipc` of RDKit 2026.09.2: the
//! characteristic polynomial of the adjacency matrix is expanded from its
//! eigenvalues, multiplied out in order of increasing magnitude (the older
//! Le Verrier-Faddeev recursion lost every digit beyond about 80 atoms).
//! `phi` is Kier's flexibility index (`Phi`).
//!
//! All functions expect a sanitized molecule.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const stereo = @import("stereo.zig");
const eigen = @import("mordred/eigen.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;

// ---------------------------------------------------------------------------
// Hall-Kier alpha and Kappa.

/// RDKit's hybridization (`Atom.GetHybridization`) as SMARTS `^n` numbers: 0
/// S, 1 SP, 2 SP2, 3 SP3, 4 SP3D, 5 SP3D2, -1 anything else. The same
/// perception `substructure.Target` uses for `^n`.
pub fn hybridization(mol: *const Mol, conjugated: []const bool, idx: AtomIdx) i8 {
    const a = mol.atoms.items[idx];
    if (a.atomic_num == 0) return -1;
    const total_degree: i32 = @as(i32, @intCast(mol.degree(idx))) + a.totalHs();
    if (a.chiral_tag != .none and total_degree == 4) return 3;
    const norbs = if (a.atomic_num < 89) stereo.stericNumber(mol, idx) else total_degree;
    return switch (norbs) {
        0, 1 => 0,
        2 => 1,
        3 => 2,
        4 => if (total_degree > 3 or !stereo.hasConjugatedBond(mol, conjugated, idx)) 3 else 2,
        5 => 4,
        6 => 5,
        else => -1,
    };
}

/// A double from the decimal text of a table value stored as `f32`: the
/// table lists values like 0.33 that RDKit holds as doubles.
fn tableDouble(value: f32) f64 {
    var buf: [32]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{value}) catch return value;
    return std.fmt.parseFloat(f64, text) catch value;
}

/// The Hall-Kier alpha of one atom (`getAlpha`); null for elements the
/// paper does not list.
fn alphaOf(atomic_num: u8, hyb: i8) ?f64 {
    const sp = hyb == 1;
    const sp2 = hyb == 2;
    return switch (atomic_num) {
        1 => 0.0,
        6 => if (sp) -0.22 else if (sp2) -0.13 else 0.0,
        7 => if (sp) -0.29 else if (sp2) -0.20 else -0.04,
        8 => if (sp2) -0.20 else -0.04,
        9 => -0.07,
        15 => if (sp2) 0.30 else 0.43,
        16 => if (sp2) 0.22 else 0.35,
        17 => 0.29,
        35 => 0.48,
        53 => 0.73,
        else => null,
    };
}

/// Hall-Kier alpha (`HallKierAlpha`): the sum of the atoms' alpha values,
/// by element and hybridization; other elements use their covalent bond
/// radius relative to carbon's.
pub fn hallKierAlpha(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const conjugated = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(conjugated);
    stereo.findConjugatedBonds(mol, conjugated);
    const r_c = tableDouble(element.get(6).rb0);
    var sum: f64 = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num == 0) continue;
        const hyb = hybridization(mol, conjugated, @intCast(i));
        const alpha = alphaOf(a.atomic_num, hyb) orelse tableDouble(element.get(a.atomic_num).rb0) / r_c - 1.0;
        sum += alpha;
    }
    return sum;
}

fn heavyAtomCount(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items) |a| n += @intFromBool(a.atomic_num > 1);
    return n;
}

/// `Kappa1`.
pub fn kappa1(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const p1: f64 = @floatFromInt(mol.numBonds());
    const a: f64 = @floatFromInt(heavyAtomCount(mol));
    const alpha = try hallKierAlpha(allocator, mol);
    const denom = p1 + alpha;
    if (denom == 0) return 0;
    return (a + alpha) * (a + alpha - 1) * (a + alpha - 1) / (denom * denom);
}

/// `Kappa2`.
pub fn kappa2(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const p2: f64 = @floatFromInt(try pathCount(allocator, mol, 2));
    const a: f64 = @floatFromInt(heavyAtomCount(mol));
    const alpha = try hallKierAlpha(allocator, mol);
    const denom = (p2 + alpha) * (p2 + alpha);
    if (denom == 0) return 0;
    return (a + alpha - 1) * (a + alpha - 2) * (a + alpha - 2) / denom;
}

/// `Kappa3`.
pub fn kappa3(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const p3: f64 = @floatFromInt(try pathCount(allocator, mol, 3));
    const n_heavy = heavyAtomCount(mol);
    const a: f64 = @floatFromInt(n_heavy);
    const alpha = try hallKierAlpha(allocator, mol);
    const denom = (p3 + alpha) * (p3 + alpha);
    if (denom == 0) return 0;
    if (n_heavy % 2 == 1) return (a + alpha - 1) * (a + alpha - 3) * (a + alpha - 3) / denom;
    return (a + alpha - 2) * (a + alpha - 3) * (a + alpha - 3) / denom;
}

// ---------------------------------------------------------------------------
// Paths.

/// Longest path `PathFinder` can enumerate, in bonds.
pub const max_path_bonds = 8;
const BondKey = [max_path_bonds]BondIdx;

/// Walks over `atoms` distinct atoms, with the ring-closing last step
/// described in the module documentation, one per set of bonds. Calls
/// `visit(context, path)` with the atoms of each one (the last may repeat an
/// earlier one).
pub const PathFinder = struct {
    allocator: Allocator,
    mol: *const Mol,
    atoms: usize,
    /// Walk over bonds to hydrogen atoms too (`useHs`).
    use_hs: bool = false,
    seen: std.AutoHashMapUnmanaged(BondKey, void) = .empty,
    path: [max_path_bonds + 1]AtomIdx = undefined,

    pub fn deinit(self: *PathFinder) void {
        self.seen.deinit(self.allocator);
    }

    /// With `path[0..len]` filled in, continues the walk from its last atom.
    pub fn extend(self: *PathFinder, len: usize, context: anytype, comptime visit: anytype) Allocator.Error!void {
        const mol = self.mol;
        const end = self.path[len - 1];
        for (mol.bondsOf(end)) |bi| {
            const next = mol.neighbor(end, bi);
            if (!self.use_hs and (mol.atoms.items[next].atomic_num == 1 or mol.atoms.items[end].atomic_num == 1)) continue;
            const on_path = std.mem.indexOfScalar(AtomIdx, self.path[0..len], next) != null;
            if (on_path) {
                // A ring closure is only the last step, and not a step back.
                if (self.atoms <= 2 or len != self.atoms - 1 or self.path[len - 2] == next) continue;
            }
            self.path[len] = next;
            if (len + 1 == self.atoms) {
                try self.complete(context, visit);
            } else {
                try self.extend(len + 1, context, visit);
            }
        }
    }

    fn complete(self: *PathFinder, context: anytype, comptime visit: anytype) Allocator.Error!void {
        var key: BondKey = @splat(std.math.maxInt(BondIdx));
        for (0..self.atoms - 1) |i| {
            key[i] = self.mol.bondBetween(self.path[i], self.path[i + 1]).?;
        }
        std.mem.sort(BondIdx, key[0 .. self.atoms - 1], {}, std.sort.asc(BondIdx));
        const entry = try self.seen.getOrPut(self.allocator, key);
        if (entry.found_existing) return;
        visit(context, self.path[0..self.atoms]);
    }
};

/// Number of bond paths of `bonds` bonds (`len(FindAllPathsOfLengthN)`).
fn pathCount(allocator: Allocator, mol: *const Mol, bonds: usize) Allocator.Error!usize {
    var finder: PathFinder = .{ .allocator = allocator, .mol = mol, .atoms = bonds + 1 };
    defer finder.deinit();
    var count: usize = 0;
    const Counter = struct {
        fn visit(c: *usize, _: []const AtomIdx) void {
            c.* += 1;
        }
    };
    for (0..mol.numAtoms()) |i| {
        finder.path[0] = @intCast(i);
        try finder.extend(1, &count, Counter.visit);
    }
    return count;
}

// ---------------------------------------------------------------------------
// Connectivity indices.

/// The outer electrons of an element minus the hydrogens on an atom, as
/// RDKit computes it: in unsigned arithmetic, so that an atom with more
/// hydrogens than outer electrons (`[BH4-]`) gets about 4.3e9 and not a
/// negative number.
fn outerMinusHydrogens(a: mol_mod.Atom) f64 {
    const outer: u32 = element.outerElectrons(a.atomic_num);
    return @floatFromInt(outer -% a.totalHs());
}

/// Per-atom delta of the valence indices (`hkDeltas`).
fn valenceDeltas(mol: *const Mol, out: []f64) void {
    for (mol.atoms.items, out) |a, *d| {
        const n: u32 = a.atomic_num;
        d.* = if (n <= 1)
            0
        else if (n <= 10)
            outerMinusHydrogens(a)
        else
            outerMinusHydrogens(a) / @as(f64, @floatFromInt(n -% @as(u32, element.outerElectrons(a.atomic_num)) -% 1));
        if (d.* != 0) d.* = 1.0 / @sqrt(d.*);
    }
}

/// Per-atom value of the simple indices (`nVals`).
fn simpleDeltas(mol: *const Mol, out: []f64) void {
    for (mol.atoms.items, out) |a, *d| {
        d.* = outerMinusHydrogens(a);
        if (d.* != 0) d.* = 1.0 / @sqrt(d.*);
    }
}

const ChiContext = struct {
    deltas: []const f64,
    order: usize,
    sum: f64 = 0,

    fn visit(self: *ChiContext, path: []const AtomIdx) void {
        var accum: f64 = 1.0;
        for (path[0..self.order]) |a| accum *= self.deltas[a];
        // The last atom of a path that closes a ring is the first again.
        if (path[self.order] != path[0]) accum *= self.deltas[path[self.order]];
        self.sum += accum;
    }
};

fn chiN(allocator: Allocator, mol: *const Mol, deltas: []const f64, order: usize) Allocator.Error!f64 {
    var finder: PathFinder = .{ .allocator = allocator, .mol = mol, .atoms = order + 1 };
    defer finder.deinit();
    var context: ChiContext = .{ .deltas = deltas, .order = order };
    for (0..mol.numAtoms()) |i| {
        finder.path[0] = @intCast(i);
        try finder.extend(1, &context, ChiContext.visit);
    }
    return context.sum;
}

fn chiIndex(allocator: Allocator, mol: *const Mol, order: usize, valence: bool) Allocator.Error!f64 {
    const deltas = try allocator.alloc(f64, mol.numAtoms());
    defer allocator.free(deltas);
    if (valence) valenceDeltas(mol, deltas) else simpleDeltas(mol, deltas);
    switch (order) {
        0 => {
            var sum: f64 = 0;
            for (deltas) |d| sum += d;
            return sum;
        },
        1 => {
            var sum: f64 = 0;
            for (mol.bonds.items) |b| sum += deltas[b.begin] * deltas[b.end];
            return sum;
        },
        else => return chiN(allocator, mol, deltas, order),
    }
}

/// Valence connectivity index `Chi<order>v`, order 0 to 4 (`CalcChiNv`).
pub fn chiV(allocator: Allocator, mol: *const Mol, order: usize) Allocator.Error!f64 {
    return chiIndex(allocator, mol, order, true);
}

/// Connectivity index `Chi<order>n` with the atoms' outer electrons minus
/// hydrogens, order 0 to 4 (`CalcChiNn`).
pub fn chiN_(allocator: Allocator, mol: *const Mol, order: usize) Allocator.Error!f64 {
    return chiIndex(allocator, mol, order, false);
}

/// `Chi0`: the sum of 1/sqrt(degree) over atoms with a neighbour.
pub fn chi0(mol: *const Mol) f64 {
    var sum: f64 = 0;
    for (0..mol.numAtoms()) |i| {
        const d = mol.degree(@intCast(i));
        if (d != 0) sum += @sqrt(1.0 / @as(f64, @floatFromInt(d)));
    }
    return sum;
}

/// `Chi1`: the sum of 1/sqrt(product of the degrees) over bonds.
pub fn chi1(mol: *const Mol) f64 {
    var sum: f64 = 0;
    for (mol.bonds.items) |b| {
        const p = mol.degree(b.begin) * mol.degree(b.end);
        if (p != 0) sum += @sqrt(1.0 / @as(f64, @floatFromInt(p)));
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Distance matrix with bond orders, Balaban J and Bertz CT.

/// RDKit's "infinite" distance.
const unreachable_distance: f64 = 1e8;

/// All-pairs shortest path matrix, row-major, with each bond as long as
/// 1/order (2/3 when aromatic): `getDistanceMat(useBO = true)`. The caller
/// frees it.
fn balabanMatrix(allocator: Allocator, mol: *const Mol) Allocator.Error![]f64 {
    const n: usize = mol.numAtoms();
    const d = try allocator.alloc(f64, n * n);
    errdefer allocator.free(d);
    @memset(d, unreachable_distance);
    for (0..n) |i| d[i * n + i] = 0;
    for (mol.bonds.items) |b| {
        const contrib: f64 = if (b.is_aromatic or b.order == .aromatic) 2.0 / 3.0 else 1.0 / bondOrderValue(b.order);
        d[b.begin * n + b.end] = contrib;
        d[b.end * n + b.begin] = contrib;
    }
    for (0..n) |k| {
        for (0..n) |i| {
            const dik = d[i * n + k];
            for (0..n) |j| {
                const via = dik + d[k * n + j];
                if (via < d[i * n + j]) d[i * n + j] = via;
            }
        }
    }
    return d;
}

/// `Bond.GetBondTypeAsDouble`.
fn bondOrderValue(order: mol_mod.BondOrder) f64 {
    return switch (order) {
        .zero => 0.0,
        .single, .dative => 1.0,
        .double => 2.0,
        .triple => 3.0,
        .quadruple => 4.0,
        .aromatic => 1.5,
    };
}

/// Balaban's J (`BalabanJ`): bonds over cyclomatic number plus one, times the
/// sum over bonds of 1/sqrt(product of the distance sums of the two atoms),
/// distances measured with bond orders.
pub fn balabanJ(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const n = mol.numAtoms();
    const d = try balabanMatrix(allocator, mol);
    defer allocator.free(d);
    const s = try allocator.alloc(f64, n);
    defer allocator.free(s);
    for (s, 0..) |*v, i| {
        var sum: f64 = 0;
        for (d[i * n ..][0..n]) |x| sum += x;
        v.* = sum;
    }
    const q: f64 = @floatFromInt(mol.numBonds());
    const mu = q - @as(f64, @floatFromInt(n)) + 1;
    var sum: f64 = 0;
    for (mol.bonds.items) |b| sum += 1.0 / @sqrt(s[b.begin] * s[b.end]);
    if (mu + 1 == 0) return 0;
    return q / (mu + 1) * sum;
}

fn infoEntropy(counts: []const f64) f64 {
    var total: f64 = 0;
    for (counts) |c| total += c;
    if (total == 0) return 0;
    var accum: f64 = 0;
    for (counts) |c| {
        const p = c / total;
        if (p != 0) accum += -p * libm.log(p);
    }
    return accum / libm.log(2.0);
}

const ConnectionKey = struct { kind: u8, a: u32, b: u32, c: u32 };

/// Bertz's complexity index (`BertzCT`, default cutoff 100): the information
/// content of the bonding (pairs and triples of atom classes joined by
/// bonds, weighted by their orders, aromatic bonds as 1.5) plus that of the
/// element distribution. Two atoms are of one class when the 100 smallest
/// entries of their rows in the bond-order distance matrix agree to four
/// decimals.
pub fn bertzCT(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const n = mol.numAtoms();
    if (n < 2) return 0;
    const cutoff = 100;

    // Atom classes.
    const d = try balabanMatrix(allocator, mol);
    defer allocator.free(d);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    const classes = try allocator.alloc(u32, n);
    defer allocator.free(classes);
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    const row = try allocator.alloc(f64, n);
    defer allocator.free(row);
    for (0..n) |i| {
        @memcpy(row, d[i * n ..][0..n]);
        std.mem.sort(f64, row, {}, std.sort.asc(f64));
        var key: std.ArrayList(u8) = .empty;
        for (row[0..@min(n, cutoff)]) |x| try key.print(scratch, "{d:.4},", .{x});
        const entry = try seen.getOrPut(scratch, key.items);
        if (!entry.found_existing) entry.value_ptr.* = @intCast(seen.count());
        classes[i] = entry.value_ptr.*;
    }

    // Bond orders and sorted neighbour lists.
    var connections: std.AutoArrayHashMapUnmanaged(ConnectionKey, f64) = .empty;
    var atom_types: [element.max_atomic_num + 1]f64 = @splat(0);
    for (0..n) |i| {
        const idx: AtomIdx = @intCast(i);
        atom_types[mol.atoms.items[i].atomic_num] += 1;
        const nbrs = try scratch.alloc(AtomIdx, mol.degree(idx));
        for (mol.bondsOf(idx), nbrs) |bi, *slot| slot.* = mol.neighbor(idx, bi);
        std.mem.sort(AtomIdx, nbrs, {}, std.sort.asc(AtomIdx));
        // RDKit's list holds each neighbour once.
        var unique: usize = 0;
        for (nbrs) |v| {
            if (unique == 0 or nbrs[unique - 1] != v) {
                nbrs[unique] = v;
                unique += 1;
            }
        }
        const list = nbrs[0..unique];
        for (list, 0..) |ni, a| {
            const order_i = bertzOrder(mol, idx, ni);
            const class_i = classes[ni];
            if (order_i > 1 and ni > idx) {
                const lo = @min(classes[i], class_i);
                const hi = @max(classes[i], class_i);
                const entry = try connections.getOrPut(scratch, .{ .kind = 2, .a = lo, .b = hi, .c = 0 });
                if (!entry.found_existing) entry.value_ptr.* = 0;
                entry.value_ptr.* += order_i * (order_i - 1) / 2;
            }
            for (list[a + 1 ..]) |nj| {
                const order_j = bertzOrder(mol, idx, nj);
                const class_j = classes[nj];
                const entry = try connections.getOrPut(scratch, .{
                    .kind = 3,
                    .a = @min(class_i, class_j),
                    .b = classes[i],
                    .c = @max(class_i, class_j),
                });
                if (!entry.found_existing) entry.value_ptr.* = 0;
                entry.value_ptr.* += order_i * order_j;
            }
        }
    }

    var connection_total: f64 = 0;
    var values: std.ArrayList(f64) = .empty;
    for (connections.values()) |v| {
        try values.append(scratch, v);
        connection_total += v;
    }
    var connection_ie: f64 = 0;
    if (values.items.len == 0) {
        // RDKit's placeholder {'a': 1} contributes nothing.
        connection_ie = 0;
    } else {
        connection_ie = connection_total * (infoEntropy(values.items) + libm.log(connection_total) / libm.log(2.0));
    }
    var type_counts: std.ArrayList(f64) = .empty;
    for (atom_types) |c| {
        if (c != 0) try type_counts.append(scratch, c);
    }
    const atom_type_ie = @as(f64, @floatFromInt(n)) * infoEntropy(type_counts.items);
    return atom_type_ie + connection_ie;
}

fn bertzOrder(mol: *const Mol, a: AtomIdx, b: AtomIdx) f64 {
    const bond = mol.bonds.items[mol.bondBetween(a, b).?];
    if (bond.is_aromatic) return 1.5;
    return bondOrderValue(bond.order);
}

// ---------------------------------------------------------------------------
// Ipc, AvgIpc and Phi.

/// Kier flexibility (`Phi`): Kappa1 times Kappa2 over the heavy atoms; 0 for
/// a molecule without heavy atoms.
pub fn phi(allocator: Allocator, mol: *const Mol) Allocator.Error!f64 {
    const n_heavy = heavyAtomCount(mol);
    if (n_heavy == 0) return 0;
    return try kappa1(allocator, mol) * try kappa2(allocator, mol) / @as(f64, @floatFromInt(n_heavy));
}

/// `InfoEntropy` of the coefficients: the Shannon entropy, in bits, of their
/// shares of the total.
fn coefficientEntropy(values: []const f64) f64 {
    var total: f64 = 0;
    for (values) |v| total += v;
    if (total == 0) return 0;
    var accum: f64 = 0;
    for (values) |v| {
        const d = v / total;
        if (d != 0) accum += -d * libm.log(d);
    }
    return accum / libm.log(2.0);
}

fn absLess(_: void, a: f64, b: f64) bool {
    return @abs(a) < @abs(b);
}

/// Information content of the characteristic polynomial of the adjacency
/// matrix (`Ipc`); with `avg` the entropy alone (`AvgIpc`). NaN for a
/// molecule without atoms, where RDKit raises.
pub fn ipc(allocator: Allocator, mol: *const Mol, avg: bool) (Allocator.Error || error{NoConvergence})!f64 {
    const n: usize = mol.numAtoms();
    if (n == 0) return std.math.nan(f64);
    const a = try allocator.alloc(f64, n * n);
    defer allocator.free(a);
    @memset(a, 0);
    for (mol.bonds.items) |b| {
        a[b.begin * n + b.end] = 1;
        a[b.end * n + b.begin] = 1;
    }
    const roots = try allocator.alloc(f64, n);
    defer allocator.free(roots);
    try eigen.symmetric(allocator, a, n, roots, false);
    std.mem.sort(f64, roots, {}, absLess);

    // Multiply out (x - r) for every root: after k roots the polynomial has
    // k + 1 coefficients, highest power first.
    const poly = try allocator.alloc(f64, n + 1);
    defer allocator.free(poly);
    poly[0] = 1;
    for (roots, 0..) |r, k| {
        poly[k + 1] = 0;
        var j: usize = k + 1;
        while (j >= 1) : (j -= 1) poly[j] -= r * poly[j - 1];
    }
    var sum: f64 = 0;
    for (poly) |*c| {
        c.* = @abs(c.*);
        sum += c.*;
    }
    const entropy = coefficientEntropy(poly);
    return if (avg) entropy else sum * entropy;
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Reference = struct {
    smi: []const u8,
    balaban_j: f64,
    bertz_ct: f64,
    chi0: f64,
    chi1: f64,
    chi0v: f64,
    chi1v: f64,
    chi2v: f64,
    chi3v: f64,
    chi4v: f64,
    chi0n: f64,
    chi1n: f64,
    chi2n: f64,
    chi3n: f64,
    chi4n: f64,
    kappa1: f64,
    kappa2: f64,
    kappa3: f64,
    alpha: f64,
};

// rdkit.Chem.GraphDescriptors of RDKit 2026.09.2.
const references = [_]Reference{
    .{ .smi = "CCO", .balaban_j = 1.6329931618554523, .bertz_ct = 2.754887502163469, .chi0 = 2.7071067811865475, .chi1 = 1.4142135623730951, .chi0v = 2.1543203766865053, .chi1v = 1.0233345472033855, .chi2v = 0.3162277660168379, .chi3v = 0.0, .chi4v = 0.0, .chi0n = 2.1543203766865053, .chi1n = 1.0233345472033855, .chi2n = 0.3162277660168379, .chi3n = 0.0, .chi4n = 0.0, .kappa1 = 2.9600000000000004, .kappa2 = 1.96, .kappa3 = 1.9600000000000033, .alpha = -0.04 },
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .balaban_j = 3.0435273546341013, .bertz_ct = 343.22286772671646, .chi0 = 9.844934982691242, .chi1 = 6.109060905280622, .chi0v = 6.9813595436500515, .chi1v = 3.6174536478673316, .chi2v = 2.3949556783206725, .chi3v = 1.3711546649445037, .chi4v = 0.8871712192374142, .chi0n = 6.9813595436500515, .chi1n = 3.6174536478673316, .chi2n = 2.3949556783206725, .chi3n = 1.3711546649445037, .chi4n = 0.8871712192374142, .kappa1 = 9.249605734767023, .kappa2 = 3.7092512583454584, .kappa3 = 2.297415032519928, .alpha = -1.8399999999999999 },
    .{ .smi = "C1CC1", .balaban_j = 2.25, .bertz_ct = 4.754887502163469, .chi0 = 2.121320343559643, .chi1 = 1.5, .chi0v = 2.1213203435596424, .chi1v = 1.4999999999999998, .chi2v = 1.060660171779821, .chi3v = 0.3535533905932737, .chi4v = 0.0, .chi0n = 2.1213203435596424, .chi1n = 1.4999999999999998, .chi2n = 1.060660171779821, .chi3n = 0.3535533905932737, .chi4n = 0.0, .kappa1 = 1.3333333333333333, .kappa2 = 0.2222222222222222, .kappa3 = 0.0, .alpha = 0.0 },
    .{ .smi = "C12C3C4C1C5C2C3C45", .balaban_j = 2.0, .bertz_ct = 110.03910001730776, .chi0 = 4.618802153517006, .chi1 = 4.0, .chi0v = 4.618802153517007, .chi1v = 4.000000000000001, .chi2v = 4.618802153517009, .chi3v = 5.333333333333342, .chi4v = 5.285468820183685, .chi0n = 4.618802153517007, .chi1n = 4.000000000000001, .chi2n = 4.618802153517009, .chi3n = 5.333333333333342, .chi4n = 5.285468820183685, .kappa1 = 2.7222222222222223, .kappa2 = 0.4375, .kappa3 = 0.06510416666666667, .alpha = 0.0 },
    .{ .smi = "c1ccc2[nH]ccc2c1", .balaban_j = 2.9546597902851044, .bertz_ct = 278.54542122074673, .chi0 = 6.104448006685086, .chi1 = 4.4663264951887856, .chi0v = 4.964101615137755, .chi1v = 2.988033871712586, .chi2v = 2.064921349280117, .chi3v = 1.4625176415169718, .chi4v = 0.9950141132135774, .chi0n = 4.964101615137755, .chi1n = 2.988033871712586, .chi2n = 2.064921349280117, .chi3n = 1.4625176415169718, .chi4n = 0.9950141132135774, .kappa1 = 4.621116323679656, .kappa2 = 1.6217242815493544, .kappa3 = 0.6166634028189337, .alpha = -1.2399999999999998 },
    .{ .smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", .balaban_j = 3.2212810810845887, .bertz_ct = 616.5285919942219, .chi0 = 10.455665446700477, .chi1 = 6.5365812602091875, .chi0v = 8.182701232117184, .chi1v = 4.107927642957933, .chi2v = 3.233448965575619, .chi3v = 2.3165128954882377, .chi4v = 1.471179885323762, .chi0n = 8.182701232117184, .chi1n = 4.107927642957933, .chi2n = 3.233448965575619, .chi3n = 2.3165128954882377, .chi4n = 1.471179885323762, .kappa1 = 8.73523326923911, .kappa2 = 2.5679479011227926, .kappa3 = 0.8757741627139433, .alpha = -1.85 },
    .{ .smi = "[Na+].[Cl-]", .balaban_j = 0.0, .bertz_ct = 2.0, .chi0 = 0.0, .chi1 = 0.0, .chi0v = 4.1338934190276815, .chi1v = 0.0, .chi2v = 0.0, .chi3v = 0.0, .chi4v = 0.0, .chi0n = 1.3779644730092273, .chi1n = 0.0, .chi2n = 0.0, .chi3n = 0.0, .chi4n = 0.0, .kappa1 = 10.36781984255754, .kappa2 = 2.29, .kappa3 = 0.06519379844961241, .alpha = 1.29 },
    .{ .smi = "CC(C)(C)c1ccccc1C(F)(F)F", .balaban_j = 3.3121218909434806, .bertz_ct = 285.03990824348915, .chi0 = 10.983127663125444, .chi1 = 6.227180183450685, .chi0v = 8.443294495786185, .chi1v = 4.394296978703467, .chi2v = 4.293342851025344, .chi3v = 2.0404782317527332, .chi4v = 1.3843170957654014, .chi0n = 8.443294495786185, .chi1n = 4.394296978703467, .chi2n = 4.293342851025344, .chi3n = 2.0404782317527332, .chi4n = 1.3843170957654014, .kappa1 = 11.086863950807071, .kappa2 = 3.2981130696132777, .kappa3 = 2.277274529916083, .alpha = -0.9900000000000002 },
    .{ .smi = "C[S+](C)C", .balaban_j = 2.3237900077244498, .bertz_ct = 8.0, .chi0 = 3.5773502691896257, .chi1 = 1.7320508075688772, .chi0v = 4.224744871391589, .chi1v = 3.674234614174767, .chi2v = 3.674234614174767, .chi3v = 0.0, .chi4v = 0.0, .chi0n = 3.408248290463863, .chi1n = 1.2247448713915892, .chi2n = 1.2247448713915892, .chi3n = 0.0, .chi4n = 0.0, .kappa1 = 4.349999999999999, .kappa2 = 1.6485074626865663, .kappa3 = 34.96224489795917, .alpha = 0.35 },
    .{ .smi = "C#CC=C", .balaban_j = 2.9217836800202113, .bertz_ct = 45.548875021634686, .chi0 = 3.414213562373095, .chi1 = 1.914213562373095, .chi0v = 2.361807319565799, .chi1v = 0.9855985596534889, .chi2v = 0.3707908118985982, .chi3v = 0.11785113019775795, .chi4v = 0.0, .chi0n = 2.361807319565799, .chi1n = 0.9855985596534889, .chi2n = 0.3707908118985982, .chi3n = 0.11785113019775795, .chi4n = 0.0, .kappa1 = 3.3, .kappa2 = 2.3, .kappa3 = 1.299999999999999, .alpha = -0.7000000000000001 },
    .{ .smi = "Clc1ccccc1Br", .balaban_j = 3.134861511345448, .bertz_ct = 164.63833891467198, .chi0 = 5.983127663125442, .chi1 = 3.804530452640311, .chi0v = 6.407255507910117, .chi1v = 3.376277484765433, .chi2v = 2.6756458000436294, .chi3v = 2.0737376618520713, .chi4v = 0.8598069183928976, .chi0n = 4.0653300227769575, .chi1n = 2.205314742198853, .chi2n = 1.4141087741285032, .chi3n = 0.8243725893430109, .chi4n = 0.4392945764211885, .kappa1 = 6.115156445556947, .kappa2 = 2.5130425620816013, .kappa3 = 1.2349020989384842, .alpha = -0.010000000000000064 },
    .{ .smi = "OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1O", .balaban_j = 1.851147527490978, .bertz_ct = 763.1378284373785, .chi0 = 16.775656403009393, .chi1 = 10.77667556474253, .chi0v = 12.392653087405058, .chi1v = 7.954267614684898, .chi2v = 6.1549410353649785, .chi3v = 3.8908355119419333, .chi4v = 2.664605204652091, .chi0n = 11.498225896405142, .chi1n = 6.423970871344675, .chi2n = 4.915588244175671, .chi3n = 3.405414950427149, .chi4n = 2.323489450846335, .kappa1 = 16.2067005901362, .kappa2 = 5.760949153548595, .kappa3 = 3.0527631035740157, .alpha = -1.6600000000000001 },
    .{ .smi = "C1CC2CCC1C2", .balaban_j = 2.1190715162660227, .bertz_ct = 58.10749561002055, .chi0 = 4.690234444311989, .chi1 = 3.4494897427831783, .chi0v = 4.690234444311988, .chi1v = 3.4494897427831783, .chi2v = 3.1224536063436448, .chi3v = 2.632993161855452, .chi4v = 2.174293217758939, .chi0n = 4.690234444311988, .chi1n = 3.4494897427831783, .chi2n = 3.1224536063436448, .chi3n = 2.632993161855452, .chi4n = 2.174293217758939, .kappa1 = 3.9375, .kappa2 = 1.2396694214876034, .kappa3 = 0.4897959183673469, .alpha = 0.0 },
    .{ .smi = "[SiH4]", .balaban_j = 0.0, .bertz_ct = 0.0, .chi0 = 0.0, .chi1 = 0.0, .chi0v = 0.0, .chi1v = 0.0, .chi2v = 0.0, .chi3v = 0.0, .chi4v = 0.0, .chi0n = 0.0, .chi1n = 0.0, .chi2n = 0.0, .chi3n = 0.0, .chi4n = 0.0, .kappa1 = 1.216883116883117, .kappa2 = 2.827661559996889, .kappa3 = 14.659996889338204, .alpha = 0.2168831168831169 },
    .{ .smi = "c1ccccc1", .balaban_j = 3.000000000000001, .bertz_ct = 71.96100505779535, .chi0 = 4.242640687119286, .chi1 = 3.0, .chi0v = 3.464101615137755, .chi1v = 2.0000000000000004, .chi2v = 1.1547005383792521, .chi3v = 0.6666666666666671, .chi4v = 0.38490017945975075, .chi0n = 3.464101615137755, .chi1n = 2.0000000000000004, .chi2n = 1.1547005383792521, .chi3n = 0.6666666666666671, .chi4n = 0.38490017945975075, .kappa1 = 3.4115708812260532, .kappa2 = 1.6057694396735218, .kappa3 = 0.5823992601400448, .alpha = -0.78 },
    .{ .smi = "[BH4-]", .balaban_j = 0.0, .bertz_ct = 0.0, .chi0 = 0.0, .chi1 = 0.0, .chi0v = 1.5258789064276357e-05, .chi1v = 0.0, .chi2v = 0.0, .chi3v = 0.0, .chi4v = 0.0, .chi0n = 1.5258789064276357e-05, .chi1n = 0.0, .chi2n = 0.0, .chi3n = 0.0, .chi4n = 0.0, .kappa1 = 1.064935064935065, .kappa2 = 13.464935064935087, .kappa3 = 57.66493506493515, .alpha = 0.06493506493506485 },
};

test "topological indices agree with RDKit" {
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        const a = testing.allocator;
        try testing.expectApproxEqRel(ref.balaban_j, try balabanJ(a, &m), 1e-9);
        try testing.expectApproxEqRel(ref.bertz_ct, try bertzCT(a, &m), 1e-9);
        try testing.expectApproxEqRel(ref.chi0, chi0(&m), 1e-9);
        try testing.expectApproxEqRel(ref.chi1, chi1(&m), 1e-9);
        try testing.expectApproxEqAbs(ref.chi0v, try chiV(a, &m, 0), 1e-9);
        try testing.expectApproxEqAbs(ref.chi1v, try chiV(a, &m, 1), 1e-9);
        try testing.expectApproxEqAbs(ref.chi2v, try chiV(a, &m, 2), 1e-9);
        try testing.expectApproxEqAbs(ref.chi3v, try chiV(a, &m, 3), 1e-9);
        try testing.expectApproxEqAbs(ref.chi4v, try chiV(a, &m, 4), 1e-9);
        try testing.expectApproxEqAbs(ref.chi0n, try chiN_(a, &m, 0), 1e-9);
        try testing.expectApproxEqAbs(ref.chi1n, try chiN_(a, &m, 1), 1e-9);
        try testing.expectApproxEqAbs(ref.chi2n, try chiN_(a, &m, 2), 1e-9);
        try testing.expectApproxEqAbs(ref.chi3n, try chiN_(a, &m, 3), 1e-9);
        try testing.expectApproxEqAbs(ref.chi4n, try chiN_(a, &m, 4), 1e-9);
        try testing.expectApproxEqAbs(ref.kappa1, try kappa1(a, &m), 1e-9);
        try testing.expectApproxEqAbs(ref.kappa2, try kappa2(a, &m), 1e-9);
        try testing.expectApproxEqAbs(ref.kappa3, try kappa3(a, &m), 1e-9);
        try testing.expectApproxEqAbs(ref.alpha, try hallKierAlpha(a, &m), 1e-9);
    }
}
