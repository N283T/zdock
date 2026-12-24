//! Pharmacophoric atom invariants for feature Morgan fingerprints (FCFP),
//! as RDKit's `GetMorganFeatureAtomInvGen` computes them
//! (`MorganFingerprints::getFeatureInvariants`).
//!
//! Each atom's invariant is a bit mask of the features it has: bit 0 donor,
//! 1 acceptor, 2 aromatic, 3 halogen, 4 basic, 5 acidic. The definitions are
//! RDKit's SMARTS patterns, adapted by RDKit from Gobbi and Poppinger,
//! Biotech. Bioeng. 61, 47-54 (1998). The mask is used as it is, not hashed,
//! so an atom with no feature starts from zero.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");

const Mol = mol_mod.Mol;
const Query = query_mod.Query;

/// The feature definitions, in bit order (`MorganFingerprints::smartsPatterns`).
pub const patterns = [_][]const u8{
    // Donor
    "[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",
    // Acceptor
    "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]",
    // Aromatic
    "[a]",
    // Halogen
    "[F,Cl,Br,I]",
    // Basic
    "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]",
    // Acidic
    "[$([C,S](=[O,S,P])-[O;H1,-1])]",
};

/// RDKit finds the atoms of each feature with `SubstructMatch` and its
/// default limit of 1000 matches, so in a molecule with more than 1000
/// atoms of one feature only the first 1000 get it.
const max_matches = 1000;

/// The compiled feature patterns. Immutable once built; one set serves any
/// number of molecules.
pub const Patterns = struct {
    allocator: Allocator,
    queries: [patterns.len]Query,

    pub fn init(allocator: Allocator) Allocator.Error!Patterns {
        var self: Patterns = .{ .allocator = allocator, .queries = undefined };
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

    pub fn deinit(self: *Patterns) void {
        for (&self.queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// The feature mask of every atom of a sanitized molecule. The caller
    /// owns the result.
    pub fn invariants(self: *const Patterns, allocator: Allocator, mol: *Mol) Allocator.Error![]u32 {
        const out = try allocator.alloc(u32, mol.numAtoms());
        errdefer allocator.free(out);
        @memset(out, 0);
        if (mol.numAtoms() == 0) return out;
        var target = try substructure.Target.init(allocator, mol);
        defer target.deinit();
        for (&self.queries, 0..) |*q, i| {
            var matches = try target.allMatches(allocator, q, .{ .max_matches = max_matches });
            defer matches.deinit();
            for (matches.atoms) |atom| out[atom] |= @as(u32, 1) << @intCast(i);
        }
        return out;
    }
};

/// The feature mask of every atom, with patterns compiled for this call.
pub fn invariants(allocator: Allocator, mol: *Mol) Allocator.Error![]u32 {
    var compiled = try Patterns.init(allocator);
    defer compiled.deinit();
    return compiled.invariants(allocator, mol);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const parseSmiles = @import("root.zig").parseSmiles;

fn expectInvariants(smiles: []const u8, expected: []const u32) !void {
    errdefer std.debug.print("smiles: {s}\n", .{smiles});
    var m = try parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    const got = try invariants(testing.allocator, &m);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u32, expected, got);
}

// rdMolDescriptors.GetFeatureInvariants of RDKit 2026.09.2, the function
// behind GetMorganFeatureAtomInvGen.
test "feature invariants agree with RDKit" {
    try expectInvariants("CC(=O)O", &.{ 0, 32, 2, 1 });
    try expectInvariants("c1ccncc1", &.{ 4, 4, 4, 6, 4, 4 });
    try expectInvariants("NCCc1c[nH]cn1", &.{ 19, 0, 0, 4, 4, 5, 4, 6 });
    try expectInvariants("CN(C)C.Clc1ccccc1F.[O-]C(=O)C", &.{ 0, 18, 0, 0, 8, 4, 4, 4, 4, 4, 4, 8, 2, 32, 2, 0 });
}
