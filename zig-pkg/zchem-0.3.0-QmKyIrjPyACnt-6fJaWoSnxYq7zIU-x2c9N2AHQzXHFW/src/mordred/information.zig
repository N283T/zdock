//! InformationContent: neighbourhood information content of the Kekulized
//! molecule with explicit hydrogens (mordred's `BFSTree`).
//!
//! Two atoms are equivalent at order m when the sets of root-to-leaf trails
//! of their neighbourhood trees of depth m agree, a trail being the atomic
//! numbers and degrees of its atoms and the types of the bonds between them.
//! The tree is mordred's, not a plain breadth-first tree: an atom is marked
//! visited only when the expansion reaches it, so two atoms of one level
//! that share a neighbour both get it as a child, and an atom can appear
//! again one level down from a sibling it is bonded to.

const std = @import("std");
const libm = @import("../libm.zig");
const ctx_mod = @import("context.zig");
const descriptors = @import("../descriptors.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;
const Graph = ctx_mod.Graph;
const Allocator = std.mem.Allocator;

fn fl(v: anytype) f64 {
    return @floatFromInt(v);
}

const prefixes = [_][]const u8{ "IC", "TIC", "SIC", "BIC", "CIC", "MIC", "ZMIC" };

pub const information_content: Family = .{
    .name = "InformationContent",
    .names = blk: {
        var names: []const []const u8 = &.{};
        for (prefixes) |p| names = names ++ ctx_mod.numbered(p, 0, 5, "");
        break :blk names;
    },
    .compute = compute,
};

const Node = struct {
    atom: u32,
    /// Token of the bond from the parent (0 for the root).
    bond: u32,
    children: std.ArrayList(u32) = .empty,
    expanded: bool = false,
};

const Tree = struct {
    allocator: Allocator,
    g: *const Graph,
    nodes: std.ArrayList(Node) = .empty,
    visited: []bool,

    fn reset(self: *Tree, root: u32) Error!void {
        self.nodes.clearRetainingCapacity();
        @memset(self.visited, false);
        try self.nodes.append(self.allocator, .{ .atom = root, .bond = 0 });
        self.visited[root] = true;
    }

    fn expandList(self: *Tree, list: []const u32) Error!void {
        for (list) |id| {
            const atom = self.nodes.items[id].atom;
            self.visited[atom] = true;
            if (self.nodes.items[id].children.items.len == 0) {
                if (self.nodes.items[id].expanded) continue;
                self.nodes.items[id].expanded = true;
                const nbrs = self.g.neighbors(atom);
                const bonds = self.g.neighborBonds(atom);
                for (nbrs, bonds) |v, b| {
                    if (self.visited[v]) continue;
                    const child: u32 = @intCast(self.nodes.items.len);
                    try self.nodes.append(self.allocator, .{ .atom = v, .bond = bondToken(self.g.bonds[b]) });
                    try self.nodes.items[id].children.append(self.allocator, child);
                }
            } else {
                // Snapshot: the recursion appends nodes, which may move the
                // list storage.
                const kids = try self.allocator.dupe(u32, self.nodes.items[id].children.items);
                try self.expandList(kids);
            }
        }
    }

    fn atomToken(self: *const Tree, atom: u32) u32 {
        return 0x100000 | (@as(u32, self.g.z[atom]) << 8) | self.g.degree(atom);
    }

    /// Root-to-leaf trails, each a token list.
    fn trails(self: *Tree, id: u32, prefix: *std.ArrayList(u32), out: *std.ArrayList([]const u32)) Error!void {
        const node = self.nodes.items[id];
        const mark = prefix.items.len;
        if (node.bond != 0) try prefix.append(self.allocator, node.bond);
        try prefix.append(self.allocator, self.atomToken(node.atom));
        if (node.children.items.len == 0) {
            try out.append(self.allocator, try self.allocator.dupe(u32, prefix.items));
        } else {
            for (node.children.items) |c| try self.trails(c, prefix, out);
        }
        prefix.shrinkRetainingCapacity(mark);
    }
};

fn bondToken(e: Graph.Edge) u32 {
    return @as(u32, @backingInt(e.order)) + 1;
}

fn lessTrail(_: void, a: []const u32, b: []const u32) bool {
    return std.mem.order(u32, a, b) == .lt;
}

/// Class sizes and, per class, the last atom in it (mordred's
/// representative).
const Classes = struct { sizes: []f64, rep: []u32 };

fn classes(ctx: *Context, g: *const Graph, order: usize) Error!Classes {
    const allocator = ctx.allocator;
    var map: std.StringHashMapUnmanaged(u32) = .empty;
    var sizes: std.ArrayList(f64) = .empty;
    var rep: std.ArrayList(u32) = .empty;
    var tree: Tree = .{ .allocator = allocator, .g = g, .visited = try allocator.alloc(bool, g.n) };
    var prefix: std.ArrayList(u32) = .empty;
    for (0..g.n) |i| {
        var key: []const u8 = undefined;
        if (order == 0) {
            key = try allocator.dupe(u8, &[_]u8{g.z[i]});
        } else {
            try tree.reset(@intCast(i));
            for (0..order) |_| try tree.expandList(&[_]u32{0});
            var list: std.ArrayList([]const u32) = .empty;
            prefix.clearRetainingCapacity();
            try tree.trails(0, &prefix, &list);
            std.mem.sort([]const u32, list.items, {}, lessTrail);
            var code: std.ArrayList(u32) = .empty;
            for (list.items) |t| {
                try code.appendSlice(allocator, t);
                try code.append(allocator, 0);
            }
            key = std.mem.sliceAsBytes(code.items);
        }
        const gop = try map.getOrPut(allocator, key);
        if (!gop.found_existing) {
            gop.value_ptr.* = @intCast(sizes.items.len);
            try sizes.append(allocator, 0);
            try rep.append(allocator, 0);
        }
        sizes.items[gop.value_ptr.*] += 1;
        rep.items[gop.value_ptr.*] = @intCast(i);
    }
    return .{ .sizes = sizes.items, .rep = rep.items };
}

fn compute(ctx: *Context, out: []Value) Error!void {
    const v = try ctx.view(true, true);
    const g = &v.graph;
    const a = fl(g.n);
    var bond_sum: f64 = 0;
    for (g.bonds) |e| bond_sum += e.asDouble();
    const log2_a = libm.log2(a);
    const log2_b = libm.log2(bond_sum);
    for (0..6) |order| {
        const c = try classes(ctx, g, order);
        var ic: f64 = 0;
        var mic: f64 = 0;
        var zmic: f64 = 0;
        for (c.sizes, c.rep) |size, r| {
            const p = size / a;
            const term = p * libm.log2(p);
            ic -= term;
            mic -= descriptors.atomMass(v.mol.atoms.items[r]) * term;
            zmic -= size * fl(g.z[r]) * term;
        }
        out[order] = Value.of(ic);
        out[6 + order] = Value.of(a * ic);
        out[12 + order] = if (log2_a == 0) .{ .missing = .division_by_zero } else Value.of(ic / log2_a);
        out[18 + order] = if (bond_sum == 0 or log2_b == 0) .{ .missing = .division_by_zero } else Value.of(ic / log2_b);
        out[24 + order] = Value.of(log2_a - ic);
        out[30 + order] = Value.of(mic);
        out[36 + order] = Value.of(zmic);
    }
}
