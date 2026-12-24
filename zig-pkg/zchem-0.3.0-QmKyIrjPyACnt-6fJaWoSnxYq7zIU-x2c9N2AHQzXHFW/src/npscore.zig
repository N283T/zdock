//! Natural-product-likeness score (P. Ertl, S. Roggo and A. Schuffenhauer,
//! J. Chem. Inf. Model. 48 (2008) 68-74) as RDKit's
//! `Contrib/NP_Score/npscorer.py` computes it.
//!
//! The model is a table of scores for the unfolded Morgan radius-2
//! environments, `publicnp.model.gz` of RDKit's contrib directory (266,104
//! environments, trained by Ertl on about 50,000 natural products from open
//! databases against about a million ZINC drug-like molecules; Novartis
//! Institutes for BioMedical Research, BSD-3-Clause). It is stored in
//! `src/np_scores.bin`, written by `scripts/gen_np_scores.py`; the scores
//! are the pickle's doubles, unchanged.
//!
//! The score of a molecule is the sum of the scores of its distinct
//! environments (an environment counts once however often it occurs; one the
//! table lacks counts nothing), divided by the number of atoms. A value
//! above 4 or below -4 is compressed with a logarithm. The usual range is
//! about -5 to 5; positive means natural-product-like.
//!
//! Caveats: the model was trained on organic molecules of drug-like size.
//! The score of a molecule with metals, charged species or very few atoms
//! is not meaningful; `confidence` (the fraction of the molecule's
//! environments that the table knows) tells how far the molecule is from
//! the training data. Environments come from zchem's Morgan fingerprint,
//! which is bit-identical to RDKit's, so scores agree with RDKit's for
//! molecules both read the same way.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");

const Mol = mol_mod.Mol;

const table_bytes = @embedFile("np_scores.bin");

pub const Result = struct {
    /// The score, about -5 to 5.
    score: f64,
    /// Fraction of the molecule's distinct environments found in the model,
    /// 0 to 1.
    confidence: f64,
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
        std.debug.assert(std.mem.eql(u8, reader.take(4) catch unreachable, "NPS1"));
        const n_scores = reader.takeInt(u32, .little) catch unreachable;
        const n_ids = reader.takeInt(u32, .little) catch unreachable;
        const n_deltas = reader.takeInt(u32, .little) catch unreachable;

        const scores = try allocator.alloc(f64, n_scores);
        errdefer allocator.free(scores);
        for (scores) |*s| s.* = @bitCast(reader.takeInt(u64, .little) catch unreachable);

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
    /// model does not have it.
    pub fn fragmentScore(self: *const Model, id: u32) ?f64 {
        const at = std.sort.binarySearch(u32, self.ids, id, orderU32) orelse return null;
        return self.scores[self.index[at]];
    }

    /// Score and confidence of a sanitized molecule; null for a molecule
    /// without atoms.
    pub fn scoreMolWithConfidence(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error!?Result {
        const n_atoms = mol.numAtoms();
        if (n_atoms == 0) return null;
        var fp = try fingerprint.morganCounts(allocator, mol, .{ .radius = 2 });
        defer fp.deinit();
        var sum: f64 = 0;
        var found: usize = 0;
        for (fp.items) |item| {
            if (self.fragmentScore(item.code)) |s| {
                found += 1;
                sum += s;
            }
        }
        const score = compress(sum / @as(f64, @floatFromInt(n_atoms)));
        const confidence = @as(f64, @floatFromInt(found)) / @as(f64, @floatFromInt(fp.items.len));
        return .{ .score = score, .confidence = confidence };
    }

    /// The score alone.
    pub fn scoreMol(self: *const Model, allocator: Allocator, mol: *Mol) Allocator.Error!?f64 {
        const r = (try self.scoreMolWithConfidence(allocator, mol)) orelse return null;
        return r.score;
    }
};

fn orderU32(key: u32, item: u32) std.math.Order {
    return std.math.order(key, item);
}

/// Keeps the score from exploding for exotic molecules: beyond 4 or -4 only
/// the logarithm of the excess is added.
pub fn compress(score: f64) f64 {
    if (score > 4) return 4 + libm.log10(score - 4 + 1);
    if (score < -4) return -4 - libm.log10(-4 - score + 1);
    return score;
}

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

test "table decodes" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    try testing.expectEqual(@as(usize, 266104), model.ids.len);
    try testing.expectEqual(@as(usize, 8509), model.scores.len);
    try testing.expect(std.sort.isSorted(u32, model.ids, {}, std.sort.asc(u32)));
    try testing.expectEqual(@as(?f64, null), model.fragmentScore(12345));
}

test "compression is symmetric and continuous" {
    try testing.expectEqual(@as(f64, 3.5), compress(3.5));
    try testing.expectApproxEqAbs(@as(f64, 4.0), compress(4.0), 1e-12);
    try testing.expectApproxEqAbs(-compress(7.2), compress(-7.2), 1e-12);
    try testing.expect(compress(100) < 6);
}

// Values from RDKit 2026.09.2, `npscorer.scoreMolWConfidence`.
const references = [_]struct { smi: []const u8, score: f64, confidence: f64 }{
    .{ .smi = "CC(=O)Oc1ccccc1C(=O)O", .score = 0.121797506, .confidence = 0.960000000 },
    .{ .smi = "CCO", .score = 0.597552332, .confidence = 0.833333333 },
    .{ .smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", .score = -1.086589422, .confidence = 1.000000000 },
    .{ .smi = "C[C@H](N)C(=O)O", .score = 0.384316232, .confidence = 0.923076923 },
    .{ .smi = "CC1=C2[C@H](C(=O)[C@@]3([C@H](C[C@@H]4[C@]([C@H]3[C@@H]([C@@](C2(C)C)(C[C@@H]1OC(=O)[C@@H]([C@H](C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C", .score = 1.871407579, .confidence = 1.000000000 },
    .{ .smi = "CC(C)Cc1ccc(cc1)C(C)C(=O)O", .score = 0.137234983, .confidence = 1.000000000 },
    .{ .smi = "c1ccccc1", .score = -0.153827146, .confidence = 1.000000000 },
};

test "scores agree with RDKit" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    for (references) |ref| {
        errdefer std.debug.print("smiles: {s}\n", .{ref.smi});
        var m = try parseSmiles(testing.allocator, ref.smi, .{});
        defer m.deinit();
        const r = (try model.scoreMolWithConfidence(testing.allocator, &m)).?;
        try testing.expectApproxEqAbs(ref.score, r.score, 1e-6);
        try testing.expectApproxEqAbs(ref.confidence, r.confidence, 1e-9);
    }
}

test "an empty molecule has no score" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = Mol.init(testing.allocator);
    defer m.deinit();
    try testing.expectEqual(@as(?f64, null), try model.scoreMol(testing.allocator, &m));
}
