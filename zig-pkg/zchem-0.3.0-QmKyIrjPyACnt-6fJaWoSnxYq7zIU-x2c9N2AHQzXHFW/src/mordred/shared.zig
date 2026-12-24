//! Models compiled once and shared by every molecule: SMARTS patterns, the
//! Crippen atom-type table and the sphere mesh of the surface areas.

const std = @import("std");
const Allocator = std.mem.Allocator;
const smarts = @import("../smarts.zig");
const crippen = @import("../crippen.zig");
const Query = @import("../query.zig").Query;
const Coord = @import("../mol.zig").Coord;
const surface_area = @import("surface_area.zig");

pub const Shared = struct {
    allocator: Allocator,
    crippen: crippen.Model,
    /// `nAcid` and `nBase` (AcidBase), each one recursive single-atom query.
    acid: Query,
    base: Query,
    /// Filter-it LogS patterns, in mordred's order.
    logs: []Query,
    /// RDKit's E-state atom types, as tests on the typed atom.
    estate: []Query,
    /// Points on the unit sphere for the surface areas of CPSA
    /// (`SphereMesh(5)`).
    mesh: []const Coord,

    pub fn init(allocator: Allocator) Allocator.Error!Shared {
        var self: Shared = .{
            .allocator = allocator,
            .crippen = try crippen.Model.init(allocator),
            .acid = undefined,
            .base = undefined,
            .logs = &.{},
            .estate = &.{},
            .mesh = &.{},
        };
        errdefer self.crippen.deinit();
        self.mesh = try surface_area.sphereMesh(allocator, @import("geometry.zig").mesh_level);
        errdefer allocator.free(self.mesh);
        self.acid = try compileAny(allocator, &@import("simple.zig").acid_smarts);
        errdefer self.acid.deinit();
        self.base = try compileAny(allocator, &@import("simple.zig").base_smarts);
        errdefer self.base.deinit();
        self.logs = try compileList(allocator, &@import("simple.zig").logs_smarts);
        errdefer freeList(allocator, self.logs);
        self.estate = try compileList(allocator, &@import("estate.zig").recursive_smarts);
        return self;
    }

    pub fn deinit(self: *Shared) void {
        self.crippen.deinit();
        self.acid.deinit();
        self.base.deinit();
        freeList(self.allocator, self.logs);
        freeList(self.allocator, self.estate);
        self.allocator.free(self.mesh);
        self.* = undefined;
    }
};

pub fn compile(allocator: Allocator, pattern: []const u8) Allocator.Error!Query {
    return smarts.parse(allocator, pattern, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => std.debug.panic("invalid built-in SMARTS {s}", .{pattern}),
    };
}

/// `[$(a),$(b),...]`, the way mordred's `SmartsCountBase` joins its list.
fn compileAny(allocator: Allocator, comptime patterns: []const []const u8) Allocator.Error!Query {
    comptime var text: []const u8 = "[";
    inline for (patterns, 0..) |p, i| {
        text = text ++ (if (i > 0) "," else "") ++ "$(" ++ p ++ ")";
    }
    return compile(allocator, text ++ "]");
}

pub fn compileList(allocator: Allocator, patterns: []const []const u8) Allocator.Error![]Query {
    const out = try allocator.alloc(Query, patterns.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |*q| q.deinit();
        allocator.free(out);
    }
    for (patterns, out) |p, *q| {
        q.* = try compile(allocator, p);
        done += 1;
    }
    return out;
}

pub fn freeList(allocator: Allocator, list: []Query) void {
    for (list) |*q| q.deinit();
    allocator.free(list);
}
