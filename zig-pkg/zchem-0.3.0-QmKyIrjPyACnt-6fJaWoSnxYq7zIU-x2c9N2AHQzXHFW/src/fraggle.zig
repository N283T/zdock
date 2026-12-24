//! Fraggle similarity (Hussain and Rea, "Computationally efficient algorithm
//! to identify matched molecular pairs (MMPs) in large data sets", and the
//! GSK Fraggle method), a port of RDKit's `rdkit.Chem.Fraggle.FraggleSim`.
//!
//! Two molecules are similar when a substantial part of the query, cut out
//! at one or two acyclic bonds or at ring-fusion bonds, resembles the
//! reference. `fragmentation` enumerates those parts of the query as SMILES
//! with `*` for the cuts; `Query.similarity` scores the reference against
//! each: both molecules have the atoms that are not explained by the part
//! (the atom's share of the RDKit fingerprint bits, by Tversky similarity
//! with alpha 0 and beta 1, below `Options.tversky_threshold`), and the
//! whole rings they sit in, replaced by `*` (aromatic) or scandium
//! (aliphatic); the similarity is the Tanimoto of the RDKit fingerprints of
//! the two altered molecules, or the Tanimoto of the unaltered fingerprints
//! when that is larger. The fingerprints are RDKit's with Fraggle's
//! parameters (paths of up to 5 bonds, 1024 bits, 2 bits per path).
//!
//! The text of each part is RDKit's canonical SMILES of the cut molecule's
//! components (`FragmentOnBonds` with dummies, then `MolToSmiles`), joined
//! with dots in the order of their lowest atom; ties between parts of equal
//! similarity go to the first in sorted order, so the best part is the same
//! as RDKit's whenever the SMILES are.
//!
//! Differences from RDKit are in `docs/rdkit-differences.md` ("Fraggle").

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const fp_rdkit = @import("fingerprint_rdkit.zig");
const fragment = @import("fragment.zig");
const standardize = @import("standardize.zig");
const root_mod = @import("root.zig");

const Mol = mol_mod.Mol;
const BondIdx = mol_mod.BondIdx;
const AtomIdx = mol_mod.AtomIdx;

/// The fingerprint parameters of FraggleSim (`rdkitFpParams`).
pub const fp_bits = 1024;
pub const fp_options: fp_rdkit.Options = .{ .min_path = 1, .max_path = 5, .bits_per_feature = 2 };
const fp_words = fingerprint.wordCount(fp_bits);

pub const Options = struct {
    /// Atoms whose fingerprint bits are contained in the part by less than
    /// this (Tversky 0, 1) are replaced.
    tversky_threshold: f64 = 0.8,
};

pub const Error = error{
    /// A fragment could not be read back as SMILES (RDKit raises too).
    UnreadableFragment,
} || Allocator.Error;

const FragType = enum { acyclic, cyclic, cyclic_acyclic };

fn countDummies(m: *const Mol) usize {
    var n: usize = 0;
    for (m.atoms.items) |a| n += @intFromBool(a.atomic_num == 0);
    return n;
}

/// RDKit's `isValidRingCut`: the fragment matches `[#0][r].[r][#0]` or
/// `[#0][r][#0]`, which comes to two different dummy atoms bonded (by a
/// single or aromatic bond) to atoms in rings.
pub fn isValidRingCut(allocator: Allocator, m: *Mol) Allocator.Error!bool {
    const info = try m.ringInfo();
    var first: ?AtomIdx = null;
    for (m.bonds.items) |b| {
        if (b.order != .single and b.order != .aromatic) continue;
        const ba = m.atoms.items[b.begin];
        const ea = m.atoms.items[b.end];
        inline for (.{ .{ b.begin, b.end, ba, ea }, .{ b.end, b.begin, ea, ba } }) |t| {
            const dummy: AtomIdx = t[0];
            const ring_atom: AtomIdx = t[1];
            if (t[2].atomic_num == 0 and info.atom_ring_count[ring_atom] > 0) {
                if (first) |f| {
                    if (f != dummy) return true;
                } else first = dummy;
            }
        }
    }
    _ = allocator;
    return false;
}

fn smilesOf(allocator: Allocator, m: *const Mol) Allocator.Error![]u8 {
    return fragment.canonicalSmiles(allocator, m);
}

/// The SMILES of the pieces of one part. RDKit joins them in the order of
/// their lowest atom, which depends on how the molecule was numbered; they
/// are sorted here so that the text does not.
const Parts = struct {
    gpa: Allocator,
    list: std.ArrayList([]u8) = .empty,

    fn add(self: *Parts, text: []u8) Allocator.Error!void {
        self.list.append(self.gpa, text) catch |err| {
            self.gpa.free(text);
            return err;
        };
    }

    fn join(self: *Parts) Allocator.Error![]u8 {
        std.mem.sort([]u8, self.list.items, {}, struct {
            fn less(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.less);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        for (self.list.items, 0..) |t, i| {
            if (i > 0) try out.append(self.gpa, '.');
            try out.appendSlice(self.gpa, t);
        }
        return out.toOwnedSlice(self.gpa);
    }

    fn deinit(self: *Parts) void {
        for (self.list.items) |t| self.gpa.free(t);
        self.list.deinit(self.gpa);
    }
};

/// `delete_bonds` and `select_fragments`: the Fraggle text of cutting `mol`
/// at `bonds`, or null.
fn deleteBonds(gpa: Allocator, mol: *const Mol, bonds: []const BondIdx, ftype: FragType, hac: usize) Allocator.Error!?[]u8 {
    var labels_buf: [3][2]u16 = .{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } };
    var cut = fragment.fragmentOnBonds(gpa, mol, bonds, .{ .dummy_labels = labels_buf[0..bonds.len] }) catch |err| switch (err) {
        error.InvalidBond => return null,
        else => |e| return e,
    };
    defer cut.deinit();
    const frags = try standardize.fragments(gpa, &cut);
    defer standardize.freeFragments(gpa, frags);

    const hac_f: f64 = @floatFromInt(hac);
    switch (ftype) {
        .acyclic => {
            var parts: Parts = .{ .gpa = gpa };
            defer parts.deinit();
            var hcount: usize = 0;
            for (frags) |*f| {
                if (countDummies(f) != 1) continue;
                const fhac = f.numAtoms();
                if (fhac > 3) {
                    try parts.add(try smilesOf(gpa, f));
                    hcount += fhac;
                }
            }
            if (parts.list.items.len > 0 and @as(f64, @floatFromInt(hcount)) > 0.6 * hac_f) return try parts.join();
            return null;
        },
        .cyclic => {
            if (frags.len != 2) return null;
            var result: ?[]u8 = null;
            errdefer if (result) |r| gpa.free(r);
            for (frags) |*f| {
                if (try isValidRingCut(gpa, f)) {
                    const n = f.numAtoms();
                    if (n > 3 and @as(f64, @floatFromInt(n)) > 0.4 * hac_f) {
                        const s = try smilesOf(gpa, f);
                        if (result) |r| gpa.free(r);
                        result = s;
                    }
                }
            }
            return result;
        },
        .cyclic_acyclic => {
            var parts: Parts = .{ .gpa = gpa };
            defer parts.deinit();
            var hcount: usize = 0;
            for (frags) |*f| {
                const attachments = countDummies(f);
                if (attachments >= 3) continue;
                const fhac = f.numAtoms();
                if (fhac <= 3) continue;
                var take = false;
                if (attachments == 2) {
                    take = try isValidRingCut(gpa, f);
                } else if (attachments == 1) take = true;
                if (!take) continue;
                try parts.add(try smilesOf(gpa, f));
                hcount += fhac;
            }
            if (parts.list.items.len == 2 and @as(f64, @floatFromInt(hcount)) > 0.6 * hac_f) return try parts.join();
            return null;
        },
    }
}

/// `deleteBonds` for `fragmentation`, adding a new text to `found`.
const Cutter = struct {
    gpa: Allocator,
    scratch: *std.heap.ArenaAllocator,
    found: *std.StringHashMapUnmanaged(void),
    mol: *const Mol,
    hac: usize,

    /// Whether the cut gave a text.
    fn cut(self: *Cutter, bonds: []const BondIdx, ftype: FragType) Allocator.Error!bool {
        _ = self.scratch.reset(.retain_capacity);
        const text = (try deleteBonds(self.scratch.allocator(), self.mol, bonds, ftype, self.hac)) orelse return false;
        const gop = try self.found.getOrPut(self.gpa, text);
        if (!gop.found_existing) {
            gop.key_ptr.* = self.gpa.dupe(u8, text) catch |err| {
                self.found.removeByPtr(gop.key_ptr);
                return err;
            };
        }
        return true;
    }
};

/// The parts of a molecule Fraggle compares, sorted (RDKit's
/// `generate_fraggle_fragmentation`). The caller owns the strings and the
/// slice (`freeFragmentation`).
pub fn fragmentation(gpa: Allocator, mol: *Mol) Allocator.Error![][]u8 {
    const info = try mol.ringInfo();
    const hac = mol.numAtoms();

    // Acyclic: `*!@!=!#*`; cyclic: `[R1,R2]@[r;!R1]`.
    var acyclic: std.ArrayList(BondIdx) = .empty;
    defer acyclic.deinit(gpa);
    var cyclic: std.ArrayList(BondIdx) = .empty;
    defer cyclic.deinit(gpa);
    const sssr_count = try gpa.alloc(u16, mol.numAtoms());
    defer gpa.free(sssr_count);
    @memset(sssr_count, 0);
    for (info.atom_rings, 0..) |ring, r| {
        if (!info.in_sssr[r]) continue;
        for (ring) |a| sssr_count[a] += 1;
    }
    for (mol.bonds.items, 0..) |b, i| {
        const in_ring = info.bond_in_ring[i];
        if (!in_ring and b.order != .double and b.order != .triple) try acyclic.append(gpa, @intCast(i));
        if (in_ring) {
            const x = sssr_count[b.begin];
            const y = sssr_count[b.end];
            const ok = ((x == 1 or x == 2) and y >= 2) or ((y == 1 or y == 2) and x >= 2);
            if (ok) try cyclic.append(gpa, @intCast(i));
        }
    }

    var found: std.StringHashMapUnmanaged(void) = .empty;
    errdefer {
        var it = found.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        found.deinit(gpa);
    }
    // Each cut works in `scratch`, dropped before the next; new texts are
    // copied to `gpa`.
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    var cutter: Cutter = .{ .gpa = gpa, .scratch = &scratch, .found = &found, .mol = mol, .hac = hac };
    for (acyclic.items, 0..) |b1, i| for (acyclic.items[i + 1 ..]) |b2| {
        _ = try cutter.cut(&.{ b1, b2 }, .acyclic);
    };
    for (cyclic.items, 0..) |b1, i| for (cyclic.items[i + 1 ..]) |b2| {
        if (!try cutter.cut(&.{ b1, b2 }, .cyclic)) continue;
        for (acyclic.items) |ab| _ = try cutter.cut(&.{ b1, b2, ab }, .cyclic_acyclic);
    };

    const out = try gpa.alloc([]u8, found.count());
    var it = found.keyIterator();
    var n: usize = 0;
    while (it.next()) |k| : (n += 1) out[n] = @constCast(k.*);
    found.deinit(gpa);
    std.mem.sort([]u8, out, {}, struct {
        fn less(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    return out;
}

pub fn freeFragmentation(gpa: Allocator, frags: [][]u8) void {
    for (frags) |f| gpa.free(f);
    gpa.free(frags);
}

/// A molecule with what Fraggle needs of it computed once: its fingerprint
/// and the bits each atom takes part in.
const Prepared = struct {
    mol: *Mol,
    fp: [fp_words]u64,
    atom_bits: []u64,

    fn init(gpa: Allocator, mol: *Mol) Allocator.Error!Prepared {
        var p: Prepared = .{ .mol = mol, .fp = undefined, .atom_bits = try gpa.alloc(u64, fp_words * mol.numAtoms()) };
        errdefer gpa.free(p.atom_bits);
        fp_rdkit.bits(gpa, mol, fp_options, fp_bits, &p.fp) catch |e| return fp_rdkit.validOnly(e);
        fp_rdkit.atomBits(gpa, mol, fp_options, fp_bits, p.atom_bits) catch |e| return fp_rdkit.validOnly(e);
        _ = try mol.ringInfo();
        return p;
    }

    fn deinit(self: *Prepared, gpa: Allocator) void {
        gpa.free(self.atom_bits);
    }
};

/// RDKit's `atomContrib`, returning only the fingerprint of the altered
/// molecule (the fingerprint depends on the atomic numbers, aromaticity
/// flags and bond types only).
fn atomContribFp(gpa: Allocator, p: *Prepared, subs_fp: *const [fp_words]u64, threshold: f64, out: *[fp_words]u64) Allocator.Error!void {
    const mol = p.mol;
    const n = mol.numAtoms();
    const marked = try gpa.alloc(bool, n);
    defer gpa.free(marked);
    @memset(marked, false);
    var any = false;
    for (0..n) |i| {
        const bits = p.atom_bits[i * fp_words ..][0..fp_words];
        // Tversky(subs, atom; alpha 0, beta 1).
        const x: f64 = @floatFromInt(fingerprint.commonBits(subs_fp, bits));
        const z: f64 = @floatFromInt(fingerprint.popCount(bits) - fingerprint.commonBits(subs_fp, bits));
        const denom = z + x;
        const sim: f64 = if (@abs(denom) < 1e-6) 0 else x / denom;
        if (sim < threshold) {
            marked[i] = true;
            any = true;
        }
    }
    if (!any) {
        out.* = p.fp;
        return;
    }
    // A ring with a marked atom is marked whole; rings are judged by the
    // atoms marked before any ring is (not transitively).
    const info = try mol.ringInfo();
    const ring_marked = try gpa.dupe(bool, marked);
    defer gpa.free(ring_marked);
    for (info.atom_rings) |ring| {
        var hit = false;
        for (ring) |a| hit = hit or marked[a];
        if (hit) for (ring) |a| {
            ring_marked[a] = true;
        };
    }
    @memcpy(marked, ring_marked);
    var copy = try mol.clone(gpa);
    defer copy.deinit();
    for (copy.atoms.items, 0..) |*a, i| {
        if (!marked[i]) continue;
        if (a.is_aromatic) {
            a.atomic_num = 0;
            a.no_implicit = true;
        } else a.atomic_num = 21;
    }
    fp_rdkit.bits(gpa, &copy, fp_options, fp_bits, out) catch |e| return fp_rdkit.validOnly(e);
}

pub const Result = struct {
    similarity: f64,
    /// The part of the query that gave it; null when the similarity is 0.
    fragment: ?[]u8,

    pub fn deinit(self: *Result, gpa: Allocator) void {
        if (self.fragment) |f| gpa.free(f);
        self.* = undefined;
    }
};

/// A query molecule with its parts, to be compared with many molecules.
pub const Query = struct {
    gpa: Allocator,
    prepared: Prepared,
    parts: [][]u8,
    /// Fingerprint of each part's text read as a molecule, and of the query
    /// with its atoms replaced for that part.
    subs_fp: [][fp_words]u64,
    modified_fp: [][fp_words]u64,
    options: Options,

    pub fn init(gpa: Allocator, mol: *Mol, options: Options) Error!Query {
        var prepared = try Prepared.init(gpa, mol);
        errdefer prepared.deinit(gpa);
        const parts = try fragmentation(gpa, mol);
        errdefer freeFragmentation(gpa, parts);
        const subs = try gpa.alloc([fp_words]u64, parts.len);
        errdefer gpa.free(subs);
        const modified = try gpa.alloc([fp_words]u64, parts.len);
        errdefer gpa.free(modified);
        // Each part's molecule and fingerprints in `scratch`, dropped
        // before the next part.
        var scratch_state: std.heap.ArenaAllocator = .init(gpa);
        defer scratch_state.deinit();
        for (parts, 0..) |part, i| {
            _ = scratch_state.reset(.retain_capacity);
            const scratch = scratch_state.allocator();
            var m = root_mod.parseSmiles(scratch, part, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.UnreadableFragment,
            };
            fp_rdkit.bits(scratch, &m, fp_options, fp_bits, &subs[i]) catch |e| return fp_rdkit.validOnly(e);
            try atomContribFp(scratch, &prepared, &subs[i], options.tversky_threshold, &modified[i]);
        }
        return .{ .gpa = gpa, .prepared = prepared, .parts = parts, .subs_fp = subs, .modified_fp = modified, .options = options };
    }

    pub fn deinit(self: *Query) void {
        self.prepared.deinit(self.gpa);
        freeFragmentation(self.gpa, self.parts);
        self.gpa.free(self.subs_fp);
        self.gpa.free(self.modified_fp);
        self.* = undefined;
    }

    /// RDKit's `GetFraggleSimilarity(query, mol)`.
    pub fn similarity(self: *const Query, mol: *Mol) Error!Result {
        var ref = try Prepared.init(self.gpa, mol);
        defer ref.deinit(self.gpa);
        const rdkit_sim = fingerprint.tanimoto(&self.prepared.fp, &ref.fp);
        var best: f64 = 0;
        var best_index: ?usize = null;
        var altered: [fp_words]u64 = undefined;
        var scratch: std.heap.ArenaAllocator = .init(self.gpa);
        defer scratch.deinit();
        for (self.parts, 0..) |_, i| {
            _ = scratch.reset(.retain_capacity);
            try atomContribFp(scratch.allocator(), &ref, &self.subs_fp[i], self.options.tversky_threshold, &altered);
            const sim = @max(fingerprint.tanimoto(&self.modified_fp[i], &altered), rdkit_sim);
            if (sim > best) {
                best = sim;
                best_index = i;
            }
        }
        return .{
            .similarity = best,
            .fragment = if (best_index) |i| try self.gpa.dupe(u8, self.parts[i]) else null,
        };
    }
};

/// RDKit's `GetFraggleSimilarity`, for one pair.
pub fn similarity(gpa: Allocator, query: *Mol, mol: *Mol, options: Options) Error!Result {
    var q = try Query.init(gpa, query, options);
    defer q.deinit();
    return q.similarity(mol);
}

// ---------------------------------------------------------------------
// Tests

const testing = std.testing;
const root = @import("root.zig");

fn expectFraggle(q_smi: []const u8, m_smi: []const u8, want: f64, want_match: []const u8) !void {
    var q = try root.parseSmiles(testing.allocator, q_smi, .{});
    defer q.deinit();
    var m = try root.parseSmiles(testing.allocator, m_smi, .{});
    defer m.deinit();
    var r = try similarity(testing.allocator, &q, &m, .{});
    defer r.deinit(testing.allocator);
    try testing.expectApproxEqAbs(want, r.similarity, 5e-4);
    try testing.expectEqualStrings(want_match, r.fragment.?);
}

// The examples of FraggleSim's doctests (RDKit prints 0.980..., 0.794...
// and 0.347...).
test "fraggle similarity" {
    const q = "COc1cc(CN2CCC(NC(=O)c3cncc(C)c3)CC2)c(OC)c2ccccc12";
    try expectFraggle(q, "COc1cc(CN2CCC(NC(=O)c3ccccc3)CC2)c(OC)c2ccccc12", 0.9803, "*C1CCN(Cc2cc(OC)c3ccccc3c2OC)CC1");
    try expectFraggle(q, "COc1cc(CN2CCC(Nc3nc4ccccc4s3)CC2)c(OC)c2ccccc12", 0.7944, "*C1CCN(Cc2cc(OC)c3ccccc3c2OC)CC1");
    try expectFraggle("COc1ccccc1", "COc1cc(CN2CCC(Nc3nc4ccccc4s3)CC2)c(OC)c2ccccc12", 0.3474, "*c1ccccc1");
}

test "fragmentation of the doctest molecule" {
    var q = try root.parseSmiles(testing.allocator, "COc1cc(CN2CCC(NC(=O)c3cncc(C)c3)CC2)c(OC)c2ccccc12", .{});
    defer q.deinit();
    const frags = try fragmentation(testing.allocator, &q);
    defer freeFragmentation(testing.allocator, frags);
    try testing.expectEqual(@as(usize, 16), frags.len);
    try testing.expectEqualStrings("*C(=O)NC1CCN(Cc2cc(OC)c3ccccc3c2OC)CC1", frags[0]);
}
