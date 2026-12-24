//! mordred's 2D molecular descriptors (mordred 1.2 and its maintained fork
//! mordredcommunity, BSD-3-Clause; see THIRD_PARTY_NOTICES.md).
//!
//! Every descriptor carries the name mordred prints for it (`nAcid`,
//! `SpMax_A`, `ATS0dv`, ...) and `Calculator.calc` returns the values in
//! mordred's order (`Calculator(descriptors, ignore_3D=True)`), one
//! `Value` per name: a number, or missing where mordred returns a `Missing`
//! or `Error` object or NaN, with the reason.
//!
//! ```zig
//! var calc = try zchem.mordred.Calculator.init(gpa);
//! defer calc.deinit();
//! const values = try calc.calcAll(gpa, &mol);
//! defer gpa.free(values);
//! for (zchem.mordred.names, values) |name, v| ...
//! ```
//!
//! `Calculator.calc3D` gives the 1,826 descriptors of
//! `Calculator(descriptors, ignore_3D=False)` (`names_3d`): the 2D ones plus
//! the 213 that need 3D coordinates (`mordred/geometry.zig`), for a molecule
//! read with its hydrogen atoms and 3D coordinates.
//!
//! The families live under `mordred/`, one file per mordred module or a
//! few grouped; `mordred/context.zig` holds the per-molecule views (with
//! and without explicit hydrogens, Kekulized or not, the 3D geometry) and
//! caches they share.
//! Differences from mordred are listed in `docs/mordred-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Mol = @import("mol.zig").Mol;

pub const context = @import("mordred/context.zig");
pub const properties = @import("mordred/properties.zig");
pub const Value = context.Value;
pub const Reason = context.Reason;
pub const Family = context.Family;
pub const Shared = context.Shared;

const simple = @import("mordred/simple.zig");
const moe = @import("mordred/moe.zig");
const graph_indices = @import("mordred/graph_indices.zig");
const paths = @import("mordred/paths.zig");
const information = @import("mordred/information.zig");
const autocorrelation = @import("mordred/autocorrelation.zig");
const estate = @import("mordred/estate.zig");
const eta = @import("mordred/eta.zig");
const matrices = @import("mordred/matrices.zig");
const geometry = @import("mordred/geometry.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize = @import("sanitize.zig");

/// The families zchem implements, in mordred's order (module names sorted).
pub const families = [_]Family{
    graph_indices.abc_index,
    simple.acid_base,
    matrices.adjacency_matrix,
    simple.aromatic,
    simple.atom_count,
    autocorrelation.autocorrelation,
    matrices.bcut,
    graph_indices.balaban_j,
    matrices.barysz_matrix,
    graph_indices.bertz_ct,
    simple.bond_count,
    simple.cpsa,
    simple.carbon_types,
    paths.chi,
    simple.constitutional,
    matrices.detour_matrix,
    matrices.distance_matrix,
    estate.estate,
    graph_indices.eccentric_connectivity,
    eta.eta,
    simple.fragment_complexity,
    simple.framework,
    simple.hydrogen_bond,
    information.information_content,
    paths.kappa_shape_index,
    simple.lipinski,
    simple.log_s,
    simple.mc_gowan_volume,
    moe.moe_type,
    graph_indices.molecular_distance_edge,
    paths.molecular_id,
    paths.path_count,
    simple.polarizability,
    simple.ring_count,
    simple.rotatable_bond,
    simple.slogp,
    simple.topo_psa,
    graph_indices.topological_charge,
    graph_indices.topological_index,
    simple.vdw_volume_abc,
    graph_indices.vertex_adjacency_information,
    graph_indices.walk_count,
    simple.weight,
    graph_indices.wiener_index,
    graph_indices.zagreb_index,
};

/// Descriptor names, in the order of the values.
pub const names: []const []const u8 = blk: {
    var out: []const []const u8 = &.{};
    for (families) |f| out = out ++ f.names;
    break :blk out;
};

/// The families of `Calculator(descriptors, ignore_3D=False)`: `families`
/// with the 3D ones (`mordred/geometry.zig`) in their places and CPSA
/// complete.
pub const families_3d: []const Family = blk: {
    var out: []const Family = &.{};
    for (families) |f| {
        if (std.mem.eql(u8, f.name, "CPSA")) {
            out = out ++ [1]Family{geometry.cpsa};
        } else if (std.mem.eql(u8, f.name, "HydrogenBond")) {
            out = out ++ [_]Family{ geometry.geometrical_index, geometry.gravitational_index, f };
        } else if (std.mem.eql(u8, f.name, "MoeType")) {
            out = out ++ [_]Family{ geometry.morse, f };
        } else if (std.mem.eql(u8, f.name, "PathCount")) {
            out = out ++ [_]Family{ geometry.moment_of_inertia, geometry.pbf, f };
        } else out = out ++ [1]Family{f};
    }
    break :blk out;
};

/// Names of the 2D and 3D descriptors, in the order of `calc3D`'s values
/// (mordred's with `ignore_3D=False`).
pub const names_3d: []const []const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: []const []const u8 = &.{};
    for (families_3d) |f| out = out ++ f.names;
    break :blk out;
};

/// Holds the compiled patterns and tables; build one and reuse it for every
/// molecule.
pub const Calculator = struct {
    shared: Shared,

    pub fn init(allocator: Allocator) Allocator.Error!Calculator {
        return .{ .shared = try Shared.init(allocator) };
    }

    pub fn deinit(self: *Calculator) void {
        self.shared.deinit();
    }

    /// Fills `out` (one entry per name) for a sanitized molecule. Scratch
    /// memory comes from an arena over `allocator` and is released before
    /// returning.
    pub fn calc(self: *const Calculator, allocator: Allocator, mol: *Mol, out: []Value) Allocator.Error!void {
        std.debug.assert(out.len == names.len);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var ctx = try context.Context.init(arena.allocator(), &self.shared, mol);
        ctx.backing = allocator;
        var k: usize = 0;
        inline for (families) |f| {
            try f.compute(&ctx, out[k..][0..f.names.len]);
            k += f.names.len;
        }
    }

    /// `calc` into a new slice owned by the caller.
    pub fn calcAll(self: *const Calculator, allocator: Allocator, mol: *Mol) Allocator.Error![]Value {
        const out = try allocator.alloc(Value, names.len);
        errdefer allocator.free(out);
        try self.calc(allocator, mol, out);
        return out;
    }

    /// Fills `out` (one entry per `names_3d`) with the 2D and 3D
    /// descriptors of a sanitized molecule as read from a file with 3D
    /// coordinates, hydrogen atoms kept (an SD file read with `remove_hs`
    /// off): mordred's `Calculator(descriptors, ignore_3D=False)` on that
    /// molecule. The 2D descriptors are computed as by `calc` on the
    /// molecule without its hydrogen atoms; the 3D ones on its coordinates,
    /// and missing (`missing_3d_coordinate`) when it has no 3D coordinates.
    pub fn calc3D(self: *const Calculator, allocator: Allocator, mol: *const Mol, out: []Value) Allocator.Error!void {
        std.debug.assert(out.len == names_3d.len);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();
        // mordred's RemoveHs view, also the molecule of the 2D descriptors.
        const heavy = try a.create(Mol);
        heavy.* = try mol.clone(a);
        try hydrogens.removeHs(heavy);
        sanitize.sanitize(a, heavy, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // The molecule was sanitized with its hydrogens; keep it as is.
            else => {},
        };
        const heavy_coords: []const context.Coord = if (heavy.coords) |c| try a.dupe(context.Coord, c) else &.{};
        heavy.clearCoords();
        var ctx = try context.Context.init(a, &self.shared, heavy);
        ctx.backing = allocator;
        if (mol.coords != null and mol.coords_3d) {
            const g = try a.create(context.Geometry);
            g.* = try context.Geometry.init(a, mol, heavy, heavy_coords);
            ctx.geometry = g;
        }
        var k: usize = 0;
        inline for (families_3d) |f| {
            try f.compute(&ctx, out[k..][0..f.names.len]);
            k += f.names.len;
        }
    }

    /// `calc3D` into a new slice owned by the caller.
    pub fn calcAll3D(self: *const Calculator, allocator: Allocator, mol: *const Mol) Allocator.Error![]Value {
        const out = try allocator.alloc(Value, names_3d.len);
        errdefer allocator.free(out);
        try self.calc3D(allocator, mol, out);
        return out;
    }
};

/// Index of a descriptor by its mordred name among `names_3d`.
pub fn indexOf3D(name: []const u8) ?usize {
    for (names_3d, 0..) |n, i| {
        if (std.mem.eql(u8, n, name)) return i;
    }
    return null;
}

/// All descriptors of one molecule, with a calculator built for the call.
/// For many molecules keep a `Calculator` instead.
pub fn calcAll(allocator: Allocator, mol: *Mol) Allocator.Error![]Value {
    var calculator = try Calculator.init(allocator);
    defer calculator.deinit();
    return calculator.calcAll(allocator, mol);
}

/// Index of a descriptor by its mordred name.
pub fn indexOf(name: []const u8) ?usize {
    for (names, 0..) |n, i| {
        if (std.mem.eql(u8, n, name)) return i;
    }
    return null;
}

test {
    _ = properties;
    _ = @import("mordred/eigen.zig");
    _ = @import("mordred/paths.zig");
    _ = @import("mordred/surface_area.zig");
    _ = @import("mordred/tests.zig");
}
