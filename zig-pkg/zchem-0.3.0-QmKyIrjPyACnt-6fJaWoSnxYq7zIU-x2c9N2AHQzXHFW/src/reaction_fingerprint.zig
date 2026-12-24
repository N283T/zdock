//! Reaction fingerprints after RDKit's `ReactionFingerprints.cpp`:
//! `CreateDifferenceFingerprintForReaction` (product counts minus reactant
//! counts, agents added with their own weight) and
//! `CreateStructuralFingerprintForReaction` (the bit fingerprints of
//! reactants, products and agents side by side).
//!
//! The fingerprints are computed on the templates as RDKit has them: not
//! sanitized, hybridization unknown (so the atom-pair and torsion codes
//! count pi electrons from the bond orders of every atom that is not
//! aromatic), hydrogens only where the template writes them for query
//! atoms. The pattern fingerprint leaves out mappings that touch a query
//! atom (`*` or a complex query) or a query bond other than a plain order,
//! as RDKit's `PatternFingerprintMol` does for query molecules.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");
const substructure = @import("substructure.zig");
const fingerprint = @import("fingerprint.zig");
const pattern_fp = @import("fingerprint_pattern.zig");
const atom_pair = @import("fingerprint_atompair.zig");
const torsion = @import("fingerprint_torsion.zig");
const rdkit_fp = @import("fingerprint_rdkit.zig");
const rio = @import("reaction_io.zig");

const Mol = mol_mod.Mol;
const ChemicalReaction = rio.ChemicalReaction;
const Template = rio.Template;
const Role = rio.Role;

/// RDKit's `FingerprintType`.
pub const FingerprintType = enum { atom_pair, topological_torsion, morgan, rdkit, pattern };

/// RDKit's `ReactionFingerprintParams`.
pub const Params = struct {
    include_agents: bool,
    /// Fraction of the structural fingerprint given to the agents.
    bit_ratio_agents: f64,
    /// Weight of reactants and products in the difference fingerprint.
    non_agent_weight: i64,
    agent_weight: i64,
    fp_size: u32,
    fp_type: FingerprintType,
};

/// RDKit's `DefaultStructuralFPParams`.
pub const default_structural: Params = .{
    .include_agents = true,
    .bit_ratio_agents = 0.2,
    .non_agent_weight = 1,
    .agent_weight = 1,
    .fp_size = 4096,
    .fp_type = .pattern,
};

/// RDKit's `DefaultDifferenceFPParams`.
pub const default_difference: Params = .{
    .include_agents = true,
    .bit_ratio_agents = 0.0,
    .non_agent_weight = 10,
    .agent_weight = 1,
    .fp_size = 2048,
    .fp_type = .atom_pair,
};

pub const Error = error{
    /// The fingerprint type cannot be used for this fingerprint (RDKit
    /// allows atom pairs, torsions and Morgan for the difference
    /// fingerprint).
    UnsupportedFingerprintType,
} || fingerprint.SizeError || Allocator.Error;

/// A sparse signed count vector: `(index, value)` with value non-zero, in
/// index order.
pub const SparseVector = struct {
    allocator: Allocator,
    size: u32,
    items: []Entry,

    pub const Entry = struct { index: u32, value: i64 };

    pub fn deinit(self: *SparseVector) void {
        self.allocator.free(self.items);
        self.* = undefined;
    }
};

/// A bit vector of `n_bits` bits in 64-bit words.
pub const BitVector = struct {
    allocator: Allocator,
    n_bits: usize,
    words: []u64,

    pub fn deinit(self: *BitVector) void {
        self.allocator.free(self.words);
        self.* = undefined;
    }

    pub fn isSet(self: *const BitVector, bit: usize) bool {
        return (self.words[bit / 64] >> @intCast(bit % 64)) & 1 == 1;
    }
};

/// A template as a molecule the fingerprints can read: valences from the
/// bond orders, implicit hydrogens as RDKit computes them on a template
/// (none on query atoms or atoms with a query bond), pi electrons with the
/// hybridization unknown.
const Prepared = struct {
    mol: Mol,
    pi: []u32,
};

/// RDKit counts a query bond's order towards the valence only when its
/// query is a plain bond order (`hasComplexBondTypeQuery`): an unwritten
/// SMARTS bond, `-,:` or `~` contributes nothing.
fn valenceTwice(m: *const Mol, t: *const Template, bi: u32, atom: u32) u32 {
    if (t.bonds[bi].complex_type) return 0;
    return m.bonds.items[bi].valenceTwiceFor(atom);
}

fn prepare(a: Allocator, t: *const Template) Allocator.Error!Prepared {
    var m = try t.mol.clone(a);
    const n = m.numAtoms();
    for (m.atoms.items, 0..) |*atom, i| {
        var twice: u32 = 0;
        for (m.bondsOf(@intCast(i))) |bi| twice += valenceTwice(&m, t, bi, @intCast(i));
        atom.explicit_valence = @intCast(@min(127, (twice + 1) / 2 + atom.explicit_hs));
        atom.implicit_hs = 0;
    }
    // Implicit hydrogens by the valence model, except where RDKit has
    // none: `noImplicit`, dummies, atoms with a bond whose query is not a
    // plain bond order.
    for (m.atoms.items, 0..) |*atom, i| {
        if (atom.no_implicit or atom.atomic_num == 0) continue;
        var complex_bond = false;
        for (m.bondsOf(@intCast(i))) |bi| complex_bond = complex_bond or t.bonds[bi].complex_type;
        if (complex_bond) continue;
        const ev = atom.explicit_valence;
        valence.updateAtom(&m, @intCast(i), false) catch {
            atom.explicit_valence = ev;
            atom.implicit_hs = 0;
        };
        atom.explicit_valence = ev;
        if (atom.implicit_hs < 0) atom.implicit_hs = 0;
    }
    const pi = try a.alloc(u32, n);
    for (m.atoms.items, 0..) |atom, i| {
        if (atom.is_aromatic) {
            pi[i] = 1;
            continue;
        }
        var physical: u32 = atom.explicit_hs;
        for (m.bondsOf(@intCast(i))) |bi| {
            if (valenceTwice(&m, t, bi, @intCast(i)) != 0) physical += 1;
        }
        const v: u32 = @intCast(@max(0, atom.explicit_valence));
        pi[i] = if (v > physical) v - physical else 0;
    }
    return .{ .mol = m, .pi = pi };
}

/// Count fingerprint of one template, folded to `size` (RDKit's
/// `generateFingerprint`).
fn templateCounts(a: Allocator, t: *const Template, size: u32, fp_type: FingerprintType, out: []i64) Error!void {
    var p = try prepare(a, t);
    const fp = switch (fp_type) {
        .atom_pair => try atom_pair.hashedCounts(a, &p.mol, .{ .pi_electrons = p.pi }, size),
        .topological_torsion => try torsion.hashedCounts(a, &p.mol, .{ .pi_electrons = p.pi }, size),
        .morgan => blk: {
            const unfolded = try fingerprint.morganCounts(a, &p.mol, .{ .radius = 2 });
            for (unfolded.items) |*item| item.code %= size;
            // Merge equal folded codes.
            var codes: std.ArrayList(u32) = .empty;
            for (unfolded.items) |item| {
                for (0..item.count) |_| try codes.append(a, item.code);
            }
            break :blk try fingerprint.CountFingerprint.fromCodes(a, codes.items);
        },
        else => return error.UnsupportedFingerprintType,
    };

    for (fp.items) |item| out[item.code] += item.count;
}

/// Bit fingerprint of one template, OR-ed into `words` (RDKit's
/// `generateFingerprintAsBitVect`).
fn templateBits(a: Allocator, t: *const Template, n_bits: usize, fp_type: FingerprintType, words: []u64) Error!void {
    var p = try prepare(a, t);
    const own = try a.alloc(u64, fingerprint.wordCount(n_bits));
    switch (fp_type) {
        .atom_pair => try atom_pair.bits(a, &p.mol, .{ .pi_electrons = p.pi }, n_bits, own),
        .topological_torsion => try torsion.bits(a, &p.mol, .{ .pi_electrons = p.pi }, n_bits, own),
        .morgan => try fingerprint.morganBits(a, &p.mol, .{ .radius = 2 }, n_bits, own),
        .rdkit => rdkit_fp.bits(a, &p.mol, .{ .min_path = 1, .max_path = 7 }, n_bits, own) catch |e| return rdkit_fp.validOnly(e),
        .pattern => try patternBits(a, t, &p.mol, n_bits, own),
    }
    for (words, own) |*w, o| w.* |= o;
}

/// RDKit's `PatternFingerprintMol` on a template: mappings onto query
/// atoms and query bonds set no bits.
fn patternBits(a: Allocator, t: *const Template, m: *Mol, n_bits: usize, words: []u64) Allocator.Error!void {
    @memset(words, 0);
    var generator = try pattern_fp.Generator.init(a);
    var target = try substructure.Target.init(a, m);
    for (&generator.queries, 1..) |*q, number| {
        var matches = try target.allMatches(a, q, .{ .uniquify = false, .max_matches = std.math.maxInt(usize) });
        const pattern_id: u32 = @intCast(number);
        var count_id: u32 = pattern_id + q.numAtoms() + q.numBonds();
        for (0..matches.len()) |i| {
            const map = matches.get(i);
            count_id = fingerprint.hashCombine(count_id, 0xBEEF);
            setBit(words, count_id % n_bits);
            var id = pattern_id;
            var is_query = false;
            for (map) |atom| {
                if (t.atoms[atom].pattern_query) {
                    is_query = true;
                    break;
                }
                id = fingerprint.hashCombine(id, m.atoms.items[atom].atomic_num);
            }
            if (is_query) continue;
            for (q.pattern.bonds) |qbond| {
                const bi = m.bondBetween(map[qbond.begin], map[qbond.end]).?;
                const info = t.bonds[bi];
                if ((info.kind != .plain and info.kind != .order) or info.negated) {
                    is_query = true;
                    break;
                }
                id = fingerprint.hashCombine(id, fingerprint.bondTypeCode(m.bonds.items[bi]));
            }
            if (is_query) continue;
            setBit(words, id % n_bits);
        }
    }
}

fn setBit(words: []u64, bit: usize) void {
    words[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
}

/// RDKit's `CreateDifferenceFingerprintForReaction`: the counts of the
/// products minus those of the reactants (both times `non_agent_weight`),
/// plus the agents' counts times `agent_weight` when `include_agents`.
/// Values beyond the range of i64 saturate.
pub fn differenceFingerprint(gpa: Allocator, rxn: *const ChemicalReaction, params: Params) Error!SparseVector {
    switch (params.fp_type) {
        .atom_pair, .topological_torsion, .morgan => {},
        else => return error.UnsupportedFingerprintType,
    }
    if (params.fp_size == 0) return error.InvalidFingerprintSize;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const size = params.fp_size;
    const sums = try a.alloc([]i64, 3);
    inline for (.{ Role.reactant, Role.product, Role.agent }, 0..) |role, k| {
        sums[k] = try a.alloc(i64, size);
        @memset(sums[k], 0);
        for (rxn.templatesConst(role)) |*t| try templateCounts(a, t, size, params.fp_type, sums[k]);
    }
    var out: std.ArrayList(SparseVector.Entry) = .empty;
    errdefer out.deinit(gpa);
    for (0..size) |i| {
        var v: i64 = undefined;
        if (params.include_agents) {
            // Saturating: weights are the caller's numbers, and any i64
            // must give a vector rather than an overflow.
            v = (params.non_agent_weight *| sums[1][i]) -| (params.non_agent_weight *| sums[0][i]) +| (params.agent_weight *| sums[2][i]);
        } else {
            v = sums[1][i] -| sums[0][i];
        }
        if (v != 0) try out.append(gpa, .{ .index = @intCast(i), .value = v });
    }
    return .{ .allocator = gpa, .size = size, .items = try out.toOwnedSlice(gpa) };
}

/// The sizes of the three parts of a structural fingerprint (RDKit's
/// arithmetic, odd agent sizes rounded down to even).
pub fn structuralSizes(params: Params) struct { reactants: u32, agents: u32 } {
    var final: u32 = params.fp_size / 2;
    if (params.include_agents) {
        var agent_size: u32 = params.fp_size / 3;
        if (params.bit_ratio_agents < 1.0) {
            agent_size = @intFromFloat(@ceil(@as(f64, @floatFromInt(params.fp_size)) * params.bit_ratio_agents));
        }
        const scaling = if (agent_size % 2 == 0) agent_size else agent_size - 1;
        final = (params.fp_size - scaling) / 2;
    }
    return .{ .reactants = final, .agents = params.fp_size - 2 * final };
}

/// Whether every part `structuralFingerprint` fingerprints can be folded
/// at its size (`structuralSizes`): atom pairs and torsions are folded
/// with count simulation, which needs more bits than count bounds
/// (`fingerprint.validFoldSize`). The agents' part counts only when
/// `include_agents`. A part of size 0 is left out.
pub fn validStructuralSize(params: Params) bool {
    if (params.fp_size == 0) return false;
    const sizes = structuralSizes(params);
    const bounds: ?[]const u32 = switch (params.fp_type) {
        .atom_pair, .topological_torsion => &fingerprint.default_count_bounds,
        else => null,
    };
    if (sizes.reactants > 0 and !fingerprint.validFoldSize(sizes.reactants, bounds)) return false;
    if (params.include_agents and sizes.agents > 0 and !fingerprint.validFoldSize(sizes.agents, bounds)) return false;
    return true;
}

/// RDKit's `CreateStructuralFingerprintForReaction`: the reactants' bits
/// (OR of their templates), then the products', then the agents' when
/// there is room for them. Without `include_agents` an odd size leaves one
/// bit for the agents, which stays empty: RDKit fingerprints the agents
/// into it anyway (see "Reaction files, utilities, fingerprints and
/// enumeration" in `docs/rdkit-differences.md`).
/// `error.InvalidFingerprintSize` unless `validStructuralSize(params)`.
pub fn structuralFingerprint(gpa: Allocator, rxn: *const ChemicalReaction, params: Params) Error!BitVector {
    if (!validStructuralSize(params)) return error.InvalidFingerprintSize;
    const sizes = structuralSizes(params);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const total = 2 * @as(usize, sizes.reactants) + sizes.agents;
    const words = try gpa.alloc(u64, fingerprint.wordCount(total));
    errdefer gpa.free(words);
    @memset(words, 0);
    var offset: usize = 0;
    const parts = [_]struct { role: Role, size: u32 }{
        .{ .role = .reactant, .size = sizes.reactants },
        .{ .role = .product, .size = sizes.reactants },
        .{ .role = .agent, .size = sizes.agents },
    };
    for (parts) |part| {
        if (part.size == 0) continue;
        if (part.role == .agent and !params.include_agents) break;
        const own = try a.alloc(u64, fingerprint.wordCount(part.size));
        @memset(own, 0);
        for (rxn.templatesConst(part.role)) |*t| try templateBits(a, t, part.size, params.fp_type, own);
        for (0..part.size) |bit| {
            if ((own[bit / 64] >> @intCast(bit % 64)) & 1 == 1) setBit(words, offset + bit);
        }
        offset += part.size;
    }
    return .{ .allocator = gpa, .n_bits = total, .words = words };
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

test "structural fingerprint sizes" {
    const s = structuralSizes(default_structural);
    try testing.expectEqual(@as(u32, 1638), s.reactants);
    try testing.expectEqual(@as(u32, 820), s.agents);
    const no_agents = structuralSizes(.{ .include_agents = false, .bit_ratio_agents = 0.2, .non_agent_weight = 1, .agent_weight = 1, .fp_size = 4096, .fp_type = .pattern });
    try testing.expectEqual(@as(u32, 2048), no_agents.reactants);
    try testing.expectEqual(@as(u32, 0), no_agents.agents);
}

test "structural fingerprint: every part size is checked, agents left out are not fingerprinted" {
    var rxn = try rio.parseSmiles(testing.allocator, "CC(=O)O.OCC>[H+]>CC(=O)OCC", null);
    defer rxn.deinit();
    var p = default_structural;
    p.fp_type = .atom_pair;
    // 20 bits: 8 per side, 4 for the agents, too few for count simulation.
    p.fp_size = 20;
    try testing.expect(!validStructuralSize(p));
    try testing.expectError(error.InvalidFingerprintSize, structuralFingerprint(testing.allocator, &rxn, p));
    // Without agents an odd size leaves an empty bit for them.
    p.fp_size = 4095;
    p.include_agents = false;
    try testing.expect(validStructuralSize(p));
    var fp = try structuralFingerprint(testing.allocator, &rxn, p);
    defer fp.deinit();
    try testing.expectEqual(@as(usize, 4095), fp.n_bits);
    try testing.expect(!fp.isSet(4094));
    p.fp_size = 9;
    try testing.expect(!validStructuralSize(p));
    p.fp_size = 10;
    try testing.expect(validStructuralSize(p));
}

test "difference fingerprint: a reaction that changes nothing is empty" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1][O:2]>>[C:1][O:2]", null);
    defer rxn.deinit();
    var fp = try differenceFingerprint(testing.allocator, &rxn, default_difference);
    defer fp.deinit();
    try testing.expectEqual(@as(usize, 0), fp.items.len);
    var rxn2 = try rio.parseSmarts(testing.allocator, "[C:1][O:2]>>[C:1]=[O:2]", null);
    defer rxn2.deinit();
    var fp2 = try differenceFingerprint(testing.allocator, &rxn2, default_difference);
    defer fp2.deinit();
    try testing.expect(fp2.items.len > 0);
}

test "difference fingerprint: huge weights saturate" {
    var rxn = try rio.parseSmiles(testing.allocator, "CCCC>>CCCCCCCCCC", null);
    defer rxn.deinit();
    var p = default_difference;
    p.non_agent_weight = std.math.maxInt(i64) / 2;
    var fp = try differenceFingerprint(testing.allocator, &rxn, p);
    defer fp.deinit();
    var saturated = false;
    for (fp.items) |e| saturated = saturated or e.value == std.math.maxInt(i64);
    try testing.expect(saturated);
    p.fp_size = 0;
    p.fp_type = .morgan;
    try testing.expectError(error.InvalidFingerprintSize, differenceFingerprint(testing.allocator, &rxn, p));
}

test "structural fingerprint has bits in each part" {
    var rxn = try rio.parseSmarts(testing.allocator, "[C:1](=[O:2])O.[N:3]>CCO>[C:1](=[O:2])-[N:3]", null);
    defer rxn.deinit();
    var fp = try structuralFingerprint(testing.allocator, &rxn, default_structural);
    defer fp.deinit();
    try testing.expectEqual(@as(usize, 4096), fp.n_bits);
    var parts = [_]usize{ 0, 0, 0 };
    for (0..fp.n_bits) |bit| {
        if (!fp.isSet(bit)) continue;
        const part: usize = if (bit < 1638) 0 else if (bit < 3276) 1 else 2;
        parts[part] += 1;
    }
    try testing.expect(parts[0] > 0 and parts[1] > 0 and parts[2] > 0);
}
