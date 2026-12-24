//! Extended reduced graph (ErG) fingerprint of Stiefl, Watson, Baumann and
//! Zaliani (J. Chem. Inf. Model. 46, 208, 2006), as RDKit computes it
//! (`rdReducedGraphs.GetErGFingerprint`, `ReducedGraphs.cpp`).
//!
//! Atoms are typed as donor, acceptor, positive, negative and hydrophobic by
//! five SMARTS patterns (after Gobbi and Poppinger). Every ring of fewer
//! than eight atoms gets a node of its own, bonded to its atoms and typed
//! aromatic or, otherwise, hydrophobic; ring atoms of degree two without a
//! type are then removed. For every pair of typed nodes at a topological
//! distance of `min_path` to `max_path` in that reduced graph, one is added
//! to the element for the pair of types and the distance, and
//! `fuzz_increment` to the elements for the neighbouring distances. Six
//! types give 21 pairs, by 15 distances: 315 elements.
//!
//! The values are those of RDKit for molecules both toolkits perceive the
//! same way. The ring nodes come from zchem's relevant cycles where RDKit
//! uses its symmetrized SSSR; the two sets agree on ordinary molecules.
//! Custom atom types are not supported.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const stereo = @import("stereo.zig");
const topological = @import("topological.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Query = query_mod.Query;

/// RDKit's feature definitions, in order: donor, acceptor, positive,
/// negative, hydrophobic. The last one is also the type of rings that are
/// not aromatic.
pub const patterns = [_][]const u8{
    "[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",
    "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O;H0;v2]),$([O,S;v1;-]),$([N;v3;!$(N-*=[O,N,P,S])]),n&H0&+0,$([o;+0;!$([o]:n);!$([o]:c:n)])]",
    "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]",
    "[$([C,S](=[O,S,P])-[O;H1,-1])]",
    "[$([C;D3,D4](-[CH3])-[CH3]),$([S;D2](-C)-C)]",
};

/// Atom types plus the aromatic ring type.
pub const n_types = patterns.len + 1;
const hydrophobic_type = patterns.len - 1;
const aromatic_type = patterns.len;

pub const Options = struct {
    /// Added to the two elements next to each pair's distance (RDKit
    /// `fuzzIncrement`).
    fuzz_increment: f64 = 0.3,
    /// Shortest and longest distance counted, in bonds of the reduced
    /// graph. `max_path` must exceed `min_path`.
    min_path: u32 = 1,
    max_path: u32 = 15,

    /// Number of elements of the fingerprint.
    pub fn length(self: Options) usize {
        return n_types * (n_types + 1) / 2 * (self.max_path - self.min_path + 1);
    }
};

/// Length of the fingerprint with the default options.
pub const default_length = (Options{}).length();

/// The compiled atom-type patterns. Immutable once built; one generator
/// serves any number of molecules.
pub const Generator = struct {
    queries: [patterns.len]Query,

    pub fn init(allocator: Allocator) Allocator.Error!Generator {
        var self: Generator = undefined;
        var done: usize = 0;
        errdefer for (self.queries[0..done]) |*q| q.deinit();
        for (patterns, &self.queries) |text, *q| {
            q.* = smarts.parse(allocator, text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done += 1;
        }
        return self;
    }

    pub fn deinit(self: *Generator) void {
        for (&self.queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// Computes the fingerprint of the sanitized molecule into `out`, which
    /// must hold `options.length()` values and is overwritten.
    pub fn compute(self: *const Generator, allocator: Allocator, mol: *Mol, options: Options, out: []f64) Allocator.Error!void {
        std.debug.assert(options.max_path > options.min_path);
        std.debug.assert(out.len == options.length());
        @memset(out, 0);
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const n = mol.numAtoms();
        // Atom types as bit sets, `types[i] & (1 << t)`.
        const types = try arena.alloc(u8, n);
        @memset(types, 0);
        var target = try substructure.Target.init(arena, mol);
        for (&self.queries, 0..) |*q, t| {
            var matches = try target.allMatches(arena, q, .{});
            for (0..matches.len()) |i| types[matches.get(i)[0]] |= @as(u8, 1) << @intCast(t);
        }

        // The reduced graph: the atoms, then one node per small ring.
        const info = try mol.ringInfo();
        var node_types: std.ArrayList(u8) = .empty;
        try node_types.appendSlice(arena, types);
        var edges: std.ArrayList([2]u32) = .empty;
        for (mol.bonds.items) |b| try edges.append(arena, .{ b.begin, b.end });

        var conjugated: []bool = &.{};
        for (info.atom_rings) |ring| {
            if (ring.len >= 8) continue;
            const node: u32 = @intCast(node_types.items.len);
            var n_aromatic: usize = 0;
            var n_sp2: usize = 0;
            for (ring) |atom| {
                try edges.append(arena, .{ atom, node });
                if (mol.atoms.items[atom].is_aromatic) {
                    n_aromatic += 1;
                } else {
                    if (conjugated.len == 0 and mol.numBonds() > 0) {
                        conjugated = try arena.alloc(bool, mol.numBonds());
                        stereo.findConjugatedBonds(mol, conjugated);
                    }
                    if (topological.hybridization(mol, conjugated, atom) == 2) n_sp2 += 1;
                }
            }
            const kind: u8 = if (n_aromatic >= 2 or n_sp2 >= ring.len / 2) aromatic_type else hydrophobic_type;
            try node_types.append(arena, @as(u8, 1) << @intCast(kind));
        }
        const n_nodes = node_types.items.len;
        // Ring atoms of degree two without a type go.
        const removed = try arena.alloc(bool, n_nodes);
        @memset(removed, false);
        for (0..n) |i| {
            const atom: AtomIdx = @intCast(i);
            removed[i] = info.isAtomInRing(atom) and mol.degree(atom) == 2 and types[i] == 0;
        }

        // Adjacency of the kept nodes.
        const offsets = try arena.alloc(u32, n_nodes + 1);
        @memset(offsets, 0);
        for (edges.items) |e| {
            if (removed[e[0]] or removed[e[1]]) continue;
            offsets[e[0] + 1] += 1;
            offsets[e[1] + 1] += 1;
        }
        for (1..n_nodes + 1) |i| offsets[i] += offsets[i - 1];
        const adjacent = try arena.alloc(u32, offsets[n_nodes]);
        const fill = try arena.dupe(u32, offsets[0..n_nodes]);
        for (edges.items) |e| {
            if (removed[e[0]] or removed[e[1]]) continue;
            adjacent[fill[e[0]]] = e[1];
            fill[e[0]] += 1;
            adjacent[fill[e[1]]] = e[0];
            fill[e[1]] += 1;
        }

        const n_bins = options.max_path - options.min_path + 1;
        const distance = try arena.alloc(u32, n_nodes);
        const queue = try arena.alloc(u32, n_nodes);
        const unreached = std.math.maxInt(u32);
        for (0..n_nodes) |i| {
            const ti = node_types.items[i];
            if (removed[i] or ti == 0) continue;
            // Breadth-first distances from node i, up to `max_path`.
            @memset(distance, unreached);
            distance[i] = 0;
            queue[0] = @intCast(i);
            var head: usize = 0;
            var tail: usize = 1;
            while (head < tail) : (head += 1) {
                const v = queue[head];
                if (distance[v] == options.max_path) continue;
                for (adjacent[offsets[v]..offsets[v + 1]]) |w| {
                    if (distance[w] != unreached) continue;
                    distance[w] = distance[v] + 1;
                    queue[tail] = w;
                    tail += 1;
                }
            }
            for (i + 1..n_nodes) |j| {
                const tj = node_types.items[j];
                if (removed[j] or tj == 0) continue;
                const dist = distance[j];
                if (dist < options.min_path or dist > options.max_path) continue;
                for (0..n_types) |a| {
                    if (ti & (@as(u8, 1) << @intCast(a)) == 0) continue;
                    for (0..n_types) |b| {
                        if (tj & (@as(u8, 1) << @intCast(b)) == 0) continue;
                        const low = @min(a, b);
                        const high = @max(a, b);
                        const block = low * n_types - low * (low + 1) / 2 + high;
                        const bin = block * n_bins + (dist - options.min_path);
                        out[bin] += 1;
                        if (dist > options.min_path and options.fuzz_increment > 0) out[bin - 1] += options.fuzz_increment;
                        if (dist < options.max_path and options.fuzz_increment > 0 and bin + 1 < out.len) {
                            out[bin + 1] += options.fuzz_increment;
                        }
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

const Entry = struct { usize, f64 };

fn expectErG(generator: *const Generator, smiles: []const u8, expected: []const Entry) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var out: [default_length]f64 = undefined;
    try generator.compute(testing.allocator, &m, .{}, &out);
    var k: usize = 0;
    for (out, 0..) |x, i| {
        if (x == 0) continue;
        try testing.expect(k < expected.len);
        try testing.expectEqual(expected[k][0], i);
        try testing.expectApproxEqAbs(expected[k][1], x, 1e-9);
        k += 1;
    }
    try testing.expectEqual(expected.len, k);
}

// rdReducedGraphs.GetErGFingerprint of RDKit 2026.09.2: the elements that
// are not zero.
test "values agree with RDKit" {
    var generator = try Generator.init(testing.allocator);
    defer generator.deinit();
    try expectErG(&generator, "CC(=O)Oc1ccccc1C(=O)O", &.{
        .{ 15, 0.3 },  .{ 16, 1.0 },  .{ 17, 0.6 },  .{ 18, 1.0 },  .{ 19, 0.6 },  .{ 20, 1.0 },
        .{ 21, 0.3 },  .{ 45, 1.0 },  .{ 46, 0.3 },  .{ 76, 0.3 },  .{ 77, 1.0 },  .{ 78, 0.3 },
        .{ 90, 0.3 },  .{ 91, 1.0 },  .{ 92, 0.6 },  .{ 93, 1.0 },  .{ 94, 0.6 },  .{ 95, 1.0 },
        .{ 96, 0.3 },  .{ 120, 1.0 }, .{ 121, 0.6 }, .{ 122, 1.0 }, .{ 123, 0.6 }, .{ 124, 1.0 },
        .{ 125, 0.3 }, .{ 150, 0.3 }, .{ 151, 1.3 }, .{ 152, 1.6 }, .{ 153, 1.3 }, .{ 154, 0.3 },
        .{ 255, 0.3 }, .{ 256, 1.0 }, .{ 257, 0.3 },
    });
    try expectErG(&generator, "OCCN", &.{
        .{ 1, 0.3 },  .{ 2, 1.0 },  .{ 3, 0.3 },   .{ 16, 0.6 },  .{ 17, 2.0 },
        .{ 18, 0.6 }, .{ 31, 0.3 }, .{ 32, 1.0 },  .{ 33, 0.3 },  .{ 91, 0.3 },
        .{ 92, 1.0 }, .{ 93, 0.3 }, .{ 106, 0.3 }, .{ 107, 1.0 }, .{ 108, 0.3 },
    });
    // An aliphatic ring is hydrophobic, like the isopropyl end.
    try expectErG(&generator, "C1CCCCC1CC(C)C", &.{ .{ 271, 0.3 }, .{ 272, 1.0 }, .{ 273, 0.3 } });
    // Half the ring atoms sp2: an aromatic ring node.
    try expectErG(&generator, "NC(=O)C1=CC=CCC1", &.{
        .{ 15, 0.3 },  .{ 16, 1.0 },  .{ 17, 0.3 },  .{ 76, 0.3 }, .{ 77, 1.0 }, .{ 78, 0.3 },
        .{ 151, 0.3 }, .{ 152, 1.0 }, .{ 153, 0.3 },
    });
    // A single feature has no partner.
    try expectErG(&generator, "c1ccccc1", &.{});
    try expectErG(&generator, "CCO", &.{});
    try expectErG(&generator, "", &.{});
}
