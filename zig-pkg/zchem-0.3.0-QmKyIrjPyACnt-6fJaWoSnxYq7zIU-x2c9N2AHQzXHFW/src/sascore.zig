//! Synthetic accessibility score (P. Ertl and A. Schuffenhauer, J.
//! Cheminformatics 1 (2009) 8) as RDKit's `Contrib/SA_Score/sascorer.py`
//! computes it: 1 (easy to make) to 10 (very difficult).
//!
//! The score adds three terms. The fragment score is the mean, over the
//! counted environments of the Morgan radius-2 fingerprint (unfolded, with
//! counts), of the score of each environment, taken from a table of
//! 705,292 environments (`src/sa_scores.bin`, written from RDKit's
//! `fpscores.pkl.gz` by `scripts/gen_sa_scores.py`; an environment that is
//! not in the table scores -4). The feature score subtracts penalties for
//! size, stereocentres, spiro atoms, bridgeheads and macrocycles (a ring of
//! more than eight atoms). The density term, which RDKit added in version
//! 1.1, adds a little when the molecule has more atoms than distinct
//! environments (symmetric molecules). The sum is mapped onto 1 to 10.
//!
//! `Model` decodes the table once; it is immutable afterwards.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const descriptors = @import("descriptors.zig");

const Mol = mol_mod.Mol;

const table_bytes = @embedFile("sa_scores.bin");

/// Score of an environment missing from the table (`_fscores.get(id, -4)`).
pub const missing_fragment_score: f64 = -4.0;

/// The parts of the score before it is mapped onto the 1 to 10 scale.
pub const Terms = struct {
    /// Mean fragment score.
    fragments: f64,
    /// Minus the size, stereo, spiro, bridgehead and macrocycle penalties.
    features: f64,
    /// Density correction for symmetric molecules.
    density: f64,

    pub fn raw(self: Terms) f64 {
        return self.fragments + self.features + self.density;
    }
};

pub const Model = struct {
    allocator: Allocator,
    /// Environment identifiers in increasing order.
    ids: []u32,
    /// For each identifier, its index into `scores`.
    index: []u16,
    scores: []f64,

    pub fn init(allocator: Allocator) Allocator.Error!Model {
        var reader: std.Io.Reader = .fixed(table_bytes);
        std.debug.assert(std.mem.eql(u8, reader.take(4) catch unreachable, "SAS1"));
        const n_scores = reader.takeInt(u32, .little) catch unreachable;
        const n_ids = reader.takeInt(u32, .little) catch unreachable;
        const n_deltas = reader.takeInt(u32, .little) catch unreachable;

        const scores = try allocator.alloc(f64, n_scores);
        errdefer allocator.free(scores);
        for (scores) |*s| {
            const scaled = reader.takeInt(i16, .little) catch unreachable;
            s.* = @as(f64, @floatFromInt(scaled)) / 10000.0;
        }

        const ids = try allocator.alloc(u32, n_ids);
        errdefer allocator.free(ids);
        const deltas = reader.take(n_deltas) catch unreachable;
        var pos: usize = 0;
        var previous: u32 = 0;
        for (ids) |*id| {
            var value: u32 = 0;
            var shift: u5 = 0;
            while (true) {
                const byte = deltas[pos];
                pos += 1;
                value |= @as(u32, byte & 0x7F) << shift;
                if (byte & 0x80 == 0) break;
                shift += 7;
            }
            previous +%= value;
            id.* = previous;
        }
        std.debug.assert(pos == n_deltas);

        const index = try allocator.alloc(u16, n_ids);
        errdefer allocator.free(index);
        for (index) |*i| i.* = reader.takeInt(u16, .little) catch unreachable;
        return .{ .allocator = allocator, .ids = ids, .index = index, .scores = scores };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.index);
        self.allocator.free(self.scores);
        self.* = undefined;
    }

    /// Score of the environment with this Morgan identifier, null when the
    /// table does not have it.
    pub fn fragmentScore(self: *const Model, id: u32) ?f64 {
        const at = std.sort.binarySearch(u32, self.ids, id, orderU32) orelse return null;
        return self.scores[self.index[at]];
    }

    /// The three terms of the score of a sanitized molecule, null for a
    /// molecule without atoms.
    pub fn terms(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error!?Terms {
        const n_atoms = mol.numAtoms();
        if (n_atoms == 0) return null;

        var fp = try fingerprint.morganCounts(allocator, mol, .{ .radius = 2 });
        defer fp.deinit();
        var fragments: f64 = 0;
        var n_fragments: f64 = 0;
        for (fp.items) |item| {
            const count: f64 = @floatFromInt(item.count);
            n_fragments += count;
            fragments += (self.fragmentScore(item.code) orelse missing_fragment_score) * count;
        }
        fragments /= n_fragments;

        const atoms: f64 = @floatFromInt(n_atoms);
        const n_chiral = try descriptors.stereocenterCount(allocator, mol);
        const n_spiro = try descriptors.spiroAtomCount(mol);
        const n_bridgehead = try descriptors.bridgeheadAtomCount(mol);
        const info = try mol.ringInfo();
        var macrocycle = false;
        for (info.atom_rings, info.in_sssr) |ring, in_sssr| {
            if (in_sssr and ring.len > 8) macrocycle = true;
        }

        const size_penalty = libm.pow(atoms, 1.005) - atoms;
        const stereo_penalty = libm.log10(@as(f64, @floatFromInt(n_chiral)) + 1);
        const spiro_penalty = libm.log10(@as(f64, @floatFromInt(n_spiro)) + 1);
        const bridge_penalty = libm.log10(@as(f64, @floatFromInt(n_bridgehead)) + 1);
        // RDKit's form: log10(2) for any number of macrocycles, not the
        // paper's log10(n + 1).
        const macrocycle_penalty: f64 = if (macrocycle) libm.log10(2.0) else 0;
        const features = 0.0 - size_penalty - stereo_penalty - spiro_penalty - bridge_penalty - macrocycle_penalty;

        var density: f64 = 0;
        const n_bits: f64 = @floatFromInt(fp.items.len);
        if (atoms > n_bits) density = libm.log(atoms / n_bits) * 0.5;

        return .{ .fragments = fragments, .features = features, .density = density };
    }

    /// The score, 1 to 10, null for a molecule without atoms.
    pub fn calc(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error!?f64 {
        const t = (try self.terms(allocator, mol)) orelse return null;
        return scale(t.raw());
    }
};

fn orderU32(key: u32, item: u32) std.math.Order {
    return std.math.order(key, item);
}

/// Maps the raw sum onto 1 to 10, smoothing the upper end.
pub fn scale(raw: f64) f64 {
    const min = -4.0;
    const max = 2.5;
    var score = 11.0 - (raw - min + 1) / (max - min) * 9.0;
    if (score > 8.0) score = 8.0 + libm.log(score + 1.0 - 9.0);
    if (score > 10.0) {
        score = 10.0;
    } else if (score < 1.0) {
        score = 1.0;
    }
    return score;
}

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "table decodes" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    try testing.expectEqual(@as(usize, 705292), model.ids.len);
    try testing.expectEqual(@as(usize, 3549), model.scores.len);
    try testing.expect(std.sort.isSorted(u32, model.ids, {}, std.sort.asc(u32)));
    // First and last rows of fpscores.pkl.gz.
    try testing.expectEqual(@as(?f64, -2.8254), model.fragmentScore(910163969));
    try testing.expectEqual(@as(?f64, 1.2233), model.fragmentScore(1449131080));
    try testing.expectEqual(@as(?f64, null), model.fragmentScore(12345));
}

// Values from RDKit 2026.09.2, `sascorer.calculateScore`.
const references = [_]struct { smi: []const u8, score: f64 }{
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .score = 1.580040 },
    .{ .smi = "CCO", .score = 1.980257 },
    .{ .smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", .score = 2.297982 },
    .{ .smi = "C[C@H](N)C(=O)O", .score = 2.319603 },
    .{ .smi = "C1CCCCCCCCC1", .score = 1.0 },
};

test "scores agree with RDKit" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        const score = (try model.calc(testing.allocator, &m)).?;
        try testing.expectApproxEqAbs(ref.score, score, 1e-4);
    }
}

test "an empty molecule has no score" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    try testing.expectEqual(@as(?f64, null), try model.calc(testing.allocator, &m));
}

test "scale is clamped" {
    try testing.expectEqual(@as(f64, 1.0), scale(100));
    try testing.expectEqual(@as(f64, 10.0), scale(-100));
}
