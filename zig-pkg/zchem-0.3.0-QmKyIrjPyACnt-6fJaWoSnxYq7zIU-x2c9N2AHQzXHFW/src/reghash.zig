//! Registration hash after RDKit's `rdkit.Chem.RegistrationHash` (Schrodinger,
//! LLC): layers of text about a molecule, and a SHA1 over the layers a scheme
//! selects, so that two molecules that are "the same" for registration get
//! the same hash.
//!
//! The layers are zchem's own text (canonical SMILES, `molhash` strings), so
//! the SHA1 of a molecule differs from RDKit's. What carries over is the
//! equivalence: two molecules get the same zchem hash when RDKit gives them
//! the same hash; `scripts/compare_molhash.py` checks that.
//!
//! Not covered: substance groups (SGroup data; the layer is always `[]`) and
//! atom labels and atropisomers in the CXSMILES layer.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const molhash = @import("molhash.zig");
const smiles_writer = @import("smiles_writer.zig");
const hydrogens = @import("hydrogens.zig");

const Mol = mol_mod.Mol;

pub const Error = Allocator.Error;

pub const Layer = enum {
    canonical_smiles,
    escape,
    formula,
    no_stereo_smiles,
    no_stereo_tautomer_hash,
    sgroup_data,
    tautomer_hash,
};

const n_layers = @typeInfo(Layer).@"enum".field_names.len;

/// Which layers go into the hash (`HashScheme`). The layers are hashed in
/// the order of the lists below, which is RDKit's.
pub const Scheme = enum {
    all_layers,
    stereo_insensitive_layers,
    tautomer_insensitive_layers,

    pub fn layers(self: Scheme) []const Layer {
        return switch (self) {
            .all_layers => &.{ .canonical_smiles, .escape, .formula, .no_stereo_smiles, .no_stereo_tautomer_hash, .sgroup_data, .tautomer_hash },
            .stereo_insensitive_layers => &.{ .escape, .formula, .no_stereo_smiles, .no_stereo_tautomer_hash, .sgroup_data },
            .tautomer_insensitive_layers => &.{ .escape, .formula, .no_stereo_tautomer_hash, .sgroup_data, .tautomer_hash },
        };
    }
};

pub const Options = struct {
    /// Free text that goes into the `escape` layer.
    escape: ?[]const u8 = null,
    /// Use the second version of the tautomer hash (`HetAtomTautomerv2`).
    tautomer_hash_v2: bool = false,
};

/// The layers of a molecule. Free with `deinit`.
pub const Layers = struct {
    allocator: Allocator,
    text: [n_layers][]u8,

    pub fn deinit(self: *Layers) void {
        for (self.text) |t| self.allocator.free(t);
        self.* = undefined;
    }

    pub fn get(self: *const Layers, layer: Layer) []const u8 {
        return self.text[@backingInt(layer)];
    }

    /// The SHA1 of the layers of `scheme`, as 40 hexadecimal digits.
    pub fn hash(self: *const Layers, scheme: Scheme) [40]u8 {
        var h = std.crypto.hash.Sha1.init(.{});
        for (scheme.layers()) |layer| h.update(self.get(layer));
        var digest: [20]u8 = undefined;
        h.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }
};

const empty_tautomer_hash = "_0_0";

/// `GetMolLayers`: the layers of a sanitized molecule. `model` holds the
/// compiled patterns of the tautomer hash.
pub fn getMolLayers(allocator: Allocator, model: *const molhash.Model, mol: *const Mol, options: Options) Error!Layers {
    // The layers are filled in another order than their own: free whichever
    // are set.
    var out: Layers = .{ .allocator = allocator, .text = @splat(&.{}) };
    errdefer for (out.text) |t| allocator.free(t);

    // Atom maps and coordinates play no part in the identity.
    var work = try mol.clone(allocator);
    defer work.deinit();
    work.clearCoords();
    for (work.atoms.items) |*a| a.atom_map = 0;

    const tautomer_func: molhash.Function = if (options.tautomer_hash_v2) .het_atom_tautomer_v2 else .het_atom_tautomer;
    const with_groups: molhash.Options = .{ .cx_stereo_groups = true };

    const smiles = try smiles_writer.write(allocator, &work, .{
        .cx = true,
        .cx_fields = .{ .coords = false, .stereo_groups = true, .radicals = false },
    });
    out.text[@backingInt(Layer.canonical_smiles)] = smiles;
    out.text[@backingInt(Layer.escape)] = try allocator.dupe(u8, options.escape orelse "");
    out.text[@backingInt(Layer.formula)] = try model.hash(allocator, &work, .mol_formula, .{});

    out.text[@backingInt(Layer.sgroup_data)] = try allocator.dupe(u8, "[]");

    // The hashes see the molecule without any hydrogen atoms, also those
    // that define the geometry of a double bond (which then has none).
    try removeDefiningHs(&work);
    out.text[@backingInt(Layer.tautomer_hash)] = if (work.numAtoms() == 0)
        try allocator.dupe(u8, empty_tautomer_hash)
    else
        try model.hash(allocator, &work, tautomer_func, with_groups);

    // Without any stereo.
    removeStereochemistry(&work);
    out.text[@backingInt(Layer.no_stereo_smiles)] = try model.hash(allocator, &work, .canonical_smiles, .{});
    out.text[@backingInt(Layer.no_stereo_tautomer_hash)] = try model.hash(allocator, &work, tautomer_func, .{});
    return out;
}

/// `RemoveHs` with `removeDefiningBondStereo`: the hydrogen atoms that stay
/// because a double bond's geometry is written with them go too, and the
/// bond has no geometry left.
fn removeDefiningHs(mol: *Mol) Allocator.Error!void {
    for (mol.bonds.items) |*b| {
        if (b.stereo == .none) continue;
        if (mol.atoms.items[b.stereo_atoms[0]].atomic_num == 1 or mol.atoms.items[b.stereo_atoms[1]].atomic_num == 1) b.stereo = .none;
    }
    try hydrogens.removeHs(mol);
}

/// `RemoveStereochemistry`: chiral tags, double-bond marks and stereo groups.
fn removeStereochemistry(mol: *Mol) void {
    for (mol.atoms.items) |*a| {
        a.chiral_tag = .none;
        a.nontet = .none;
    }
    for (mol.bonds.items) |*b| {
        b.stereo = .none;
        b.dir = .none;
        b.atrop = .none;
    }
    mol.clearStereoGroups();
}

/// The hash of a molecule under a scheme: `getMolLayers` and `Layers.hash`.
pub fn getMolHash(allocator: Allocator, model: *const molhash.Model, mol: *const Mol, scheme: Scheme, options: Options) Error![40]u8 {
    var layers = try getMolLayers(allocator, model, mol, options);
    defer layers.deinit();
    return layers.hash(scheme);
}

const testing = std.testing;

fn hashOf(smiles: []const u8, scheme: Scheme, v2: bool) ![40]u8 {
    var model = try molhash.Model.init(testing.allocator);
    defer model.deinit();
    var m = try @import("root.zig").parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return getMolHash(testing.allocator, &model, &m, scheme, .{ .tautomer_hash_v2 = v2 });
}

test "tautomers share the tautomer-insensitive hash, not the full one" {
    const a = try hashOf("O=C1NC=CC=C1", .tautomer_insensitive_layers, false);
    const b = try hashOf("Oc1ccccn1", .tautomer_insensitive_layers, false);
    try testing.expectEqualSlices(u8, &a, &b);
    const c = try hashOf("O=C1NC=CC=C1", .all_layers, false);
    const d = try hashOf("Oc1ccccn1", .all_layers, false);
    try testing.expect(!std.mem.eql(u8, &c, &d));
}

test "stereo-insensitive hash ignores stereo" {
    const a = try hashOf("C[C@H](N)C(=O)O", .stereo_insensitive_layers, false);
    const b = try hashOf("C[C@@H](N)C(=O)O", .stereo_insensitive_layers, false);
    try testing.expectEqualSlices(u8, &a, &b);
    const c = try hashOf("C[C@H](N)C(=O)O", .all_layers, false);
    const d = try hashOf("C[C@@H](N)C(=O)O", .all_layers, false);
    try testing.expect(!std.mem.eql(u8, &c, &d));
}

test "enhanced stereo groups are canonicalized" {
    // Inverting every mark of an AND group says the same.
    const a = try hashOf("C[C@H](O)CC |&1:1|", .all_layers, false);
    const b = try hashOf("C[C@@H](O)CC |&1:1|", .all_layers, false);
    try testing.expectEqualSlices(u8, &a, &b);
    // An OR group is not an AND group.
    const c = try hashOf("C[C@H](O)CC |o1:1|", .all_layers, false);
    try testing.expect(!std.mem.eql(u8, &a, &c));
    // The order of the atoms does not matter.
    const d = try hashOf("CC[C@@H](O)C |&1:2|", .all_layers, false);
    try testing.expectEqualSlices(u8, &a, &d);
}

test "layers free what they hold when an allocation fails" {
    var model = try molhash.Model.init(testing.allocator);
    defer model.deinit();
    var m = try @import("root.zig").parseSmiles(testing.allocator, "Oc1ccccn1", .{});
    defer m.deinit();
    const Run = struct {
        fn run(allocator: Allocator, model_: *const molhash.Model, mol: *const Mol) !void {
            var layers = try getMolLayers(allocator, model_, mol, .{});
            layers.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Run.run, .{ &model, &m });
}
