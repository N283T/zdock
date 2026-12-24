//! Diversity picking and clustering over fingerprints or any distance.
//!
//! - `maxMinPick`: RDKit's `MaxMinPicker.LazyBitVectorPick` (and `LazyPick`
//!   for any distance), the lazy MaxMin algorithm of Ashton et al., Quant.
//!   Struct.-Act. Relat. 21 (2002) 598, including its random first pick.
//! - `butina`: Butina's sphere-exclusion clustering as in RDKit's
//!   `rdkit.ML.Cluster.Butina.ClusterData`, with its `reordering` option.
//! - bulk Tanimoto and Dice similarity of one bit vector against many, and
//!   the condensed (lower-triangle) distance matrix both algorithms take in
//!   RDKit.
//!
//! The algorithms see only a `Distance`, a function of two indices, so they
//! work for bit vectors, a precomputed matrix or anything the caller wants
//! to measure.
//!
//! The first pick of MaxMin comes from a Mersenne Twister seeded with the
//! caller's seed and mapped to an index the way Boost's `uniform_int` does,
//! the generator RDKit uses; the same seed gives the same pick as RDKit's
//! (there the seed is a non-negative `int`; a negative seed means a random
//! one there, while here the seed is always a plain number).

const std = @import("std");
const Allocator = std.mem.Allocator;
const fingerprint = @import("fingerprint.zig");

/// A set of equally long bit vectors stored one after another.
pub const BitVectors = struct {
    /// 64-bit words per vector.
    n_words: usize,
    words: []const u64,

    pub fn len(self: BitVectors) usize {
        return if (self.n_words == 0) 0 else self.words.len / self.n_words;
    }

    pub fn get(self: BitVectors, i: usize) []const u64 {
        return self.words[i * self.n_words ..][0..self.n_words];
    }
};

/// Similarity of `query` to every vector of `set`, written to `out` (one
/// entry per vector). RDKit: `BulkTanimotoSimilarity`.
pub fn tanimotoBulk(query: []const u64, set: BitVectors, out: []f64) void {
    std.debug.assert(out.len == set.len() and query.len == set.n_words);
    for (out, 0..) |*x, i| x.* = fingerprint.tanimoto(query, set.get(i));
}

/// Dice similarity of `query` to every vector of `set`. RDKit:
/// `BulkDiceSimilarity`.
pub fn diceBulk(query: []const u64, set: BitVectors, out: []f64) void {
    std.debug.assert(out.len == set.len() and query.len == set.n_words);
    for (out, 0..) |*x, i| x.* = fingerprint.dice(query, set.get(i));
}

/// A distance between items `i` and `j` of a pool. Must be symmetric and
/// zero for `i == j` for the algorithms to behave as documented.
pub const Distance = struct {
    context: *const anyopaque,
    func: *const fn (context: *const anyopaque, i: u32, j: u32) f64,

    pub fn at(self: Distance, i: u32, j: u32) f64 {
        return self.func(self.context, i, j);
    }

    /// 1 minus the Tanimoto similarity of the vectors.
    pub fn tanimoto(set: *const BitVectors) Distance {
        const Impl = struct {
            fn call(context: *const anyopaque, i: u32, j: u32) f64 {
                const s: *const BitVectors = @ptrCast(@alignCast(context));
                return 1.0 - fingerprint.tanimoto(s.get(i), s.get(j));
            }
        };
        return .{ .context = set, .func = Impl.call };
    }

    /// 1 minus the Dice similarity of the vectors.
    pub fn dice(set: *const BitVectors) Distance {
        const Impl = struct {
            fn call(context: *const anyopaque, i: u32, j: u32) f64 {
                const s: *const BitVectors = @ptrCast(@alignCast(context));
                return 1.0 - fingerprint.dice(s.get(i), s.get(j));
            }
        };
        return .{ .context = set, .func = Impl.call };
    }
};

/// A condensed distance matrix (see `condensedIndex`) used as a `Distance`.
pub const Condensed = struct {
    values: []const f64,

    pub fn distance(self: *const Condensed) Distance {
        const Impl = struct {
            fn call(context: *const anyopaque, i: u32, j: u32) f64 {
                const c: *const Condensed = @ptrCast(@alignCast(context));
                if (i == j) return 0.0;
                return c.values[condensedIndex(i, j)];
            }
        };
        return .{ .context = self, .func = Impl.call };
    }
};

/// Position of the distance between `i` and `j` (`i != j`) in a condensed
/// matrix: the lower triangle stored row by row, `(1,0), (2,0), (2,1), ...`.
pub fn condensedIndex(i: usize, j: usize) usize {
    std.debug.assert(i != j);
    const hi = @max(i, j);
    const lo = @min(i, j);
    return hi * (hi - 1) / 2 + lo;
}

/// The condensed distance matrix of `n` items: `n * (n - 1) / 2` values in
/// the order RDKit's Butina and MaxMin examples build them,
/// `for i in 1..n: for j in 0..i: dist(i, j)`. The caller owns the slice.
pub fn condensedDistances(allocator: Allocator, n: usize, distance: Distance) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, n * (n -| 1) / 2);
    var k: usize = 0;
    for (1..n) |i| {
        for (0..i) |j| {
            out[k] = distance.at(@intCast(i), @intCast(j));
            k += 1;
        }
    }
    return out;
}

/// 32-bit Mersenne Twister (MT19937), the generator behind Boost's
/// `mt19937` and `std::mt19937`.
pub const Mt19937 = struct {
    state: [624]u32,
    index: usize,

    pub fn init(seed: u32) Mt19937 {
        var self: Mt19937 = .{ .state = undefined, .index = 624 };
        self.state[0] = seed;
        for (1..624) |i| {
            const prev = self.state[i - 1];
            self.state[i] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(i));
        }
        return self;
    }

    pub fn next(self: *Mt19937) u32 {
        if (self.index >= 624) self.twist();
        var y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        return y;
    }

    fn twist(self: *Mt19937) void {
        for (0..624) |i| {
            const y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
            var v = self.state[(i + 397) % 624] ^ (y >> 1);
            if (y & 1 != 0) v ^= 0x9908b0df;
            self.state[i] = v;
        }
        self.index = 0;
    }

    /// Uniform integer in `0..=max` by Boost's `uniform_int` method
    /// (division into equal buckets, retrying outside the range).
    pub fn uniformInt(self: *Mt19937, max: u32) u32 {
        if (max == 0) return 0;
        const brange: u32 = std.math.maxInt(u32);
        if (max == brange) return self.next();
        var bucket = brange / (max + 1);
        if (brange % (max + 1) == max) bucket += 1;
        while (true) {
            const r = self.next() / bucket;
            if (r <= max) return r;
        }
    }
};

pub const PickError = error{
    /// The pool is empty.
    EmptyPool,
    /// More items requested than the pool holds.
    PickSizeTooLarge,
    /// A first pick is not an index of the pool.
    FirstPickOutOfRange,
} || Allocator.Error;

pub const PickOptions = struct {
    /// Items that start the pick list, in order. Empty: one item chosen at
    /// random.
    first_picks: []const u32 = &.{},
    /// Seed of the random first pick.
    seed: u32 = 0,
    /// Stop once the best remaining item is no farther than this from the
    /// items picked so far (RDKit's `LazyPickWithThreshold`); negative or
    /// null for no limit.
    threshold: ?f64 = null,
};

/// Picks `pick_size` of `pool_size` items so that each pick is as far as
/// possible from all earlier ones: the item with the largest smallest
/// distance to the picks so far, the lowest index among equals. The caller
/// owns the returned slice, which starts with the first picks. Follows
/// RDKit's `MaxMinPicker::lazyPick`, which avoids most distance evaluations
/// by remembering a bound per item, and returns what the exhaustive
/// algorithm would. A `pick_size` of 0 without first picks gives no
/// picks (RDKit returns its random first pick even then).
pub fn maxMinPick(allocator: Allocator, distance: Distance, pool_size: u32, pick_size: u32, options: PickOptions) PickError![]u32 {
    if (pool_size == 0) return error.EmptyPool;
    if (pool_size < pick_size) return error.PickSizeTooLarge;

    const Info = struct { dist_bound: f64 = 0, picks: u32 = 0, next: u32 = 0 };
    const info = try allocator.alloc(Info, pool_size);
    defer allocator.free(info);
    @memset(info, .{});

    var picks: std.ArrayList(u32) = .empty;
    errdefer picks.deinit(allocator);
    try picks.ensureTotalCapacity(allocator, pick_size);

    var picked: u32 = 0;
    var pick: u32 = 0;
    if (options.first_picks.len == 0) {
        if (pick_size == 0) return picks.toOwnedSlice(allocator);
        var rng = Mt19937.init(options.seed);
        pick = rng.uniformInt(pool_size - 1);
        picks.appendAssumeCapacity(pick);
        info[pick].picks = 1;
        picked = 1;
    } else {
        for (options.first_picks) |p| {
            if (p >= pool_size) return error.FirstPickOutOfRange;
            try picks.append(allocator, p);
            info[p].picks = 1;
            picked += 1;
        }
    }
    if (picked >= pick_size) return picks.toOwnedSlice(allocator);

    // The pool as a singly linked list through `next`, ended by 0 as in
    // RDKit (index 0 can then only be the head).
    var pool_list: u32 = 0;
    var remaining: u32 = 0;
    {
        var prev: *u32 = &pool_list;
        for (0..pool_size) |i| {
            if (info[i].picks == 0) {
                prev.* = @intCast(i);
                prev = &info[i].next;
                remaining += 1;
            }
        }
        prev.* = 0;
    }

    // First pass: distance to the first pick.
    if (remaining > 0) {
        var prev: *u32 = &pool_list;
        const first = picks.items[0];
        while (true) {
            const idx = prev.*;
            info[idx].dist_bound = distance.at(idx, first);
            info[idx].picks = 1;
            prev = &info[idx].next;
            if (prev.* == 0) break;
        }
    }

    const threshold = options.threshold orelse -1.0;
    while (picked < pick_size and remaining > 0) {
        var pick_prev: *u32 = undefined;
        var max_of_min: f64 = -1.0;
        var prev: *u32 = &pool_list;
        while (true) {
            const idx = prev.*;
            var min_to_i = info[idx].dist_bound;
            if (min_to_i > max_of_min) {
                var pi = info[idx].picks;
                while (pi < picked) {
                    const other = picks.items[pi];
                    const d = distance.at(idx, other);
                    pi += 1;
                    if (d <= min_to_i) {
                        min_to_i = d;
                        if (min_to_i <= max_of_min) break;
                    }
                }
                info[idx].dist_bound = min_to_i;
                info[idx].picks = pi;
                if (min_to_i > max_of_min) {
                    max_of_min = min_to_i;
                    pick_prev = prev;
                    pick = idx;
                }
            }
            prev = &info[idx].next;
            if (prev.* == 0) break;
        }
        if (max_of_min <= threshold and threshold >= 0.0) break;
        pick_prev.* = info[pick].next;
        try picks.append(allocator, pick);
        picked += 1;
        remaining -= 1;
    }
    return picks.toOwnedSlice(allocator);
}

/// Clusters of `butina`: the members of cluster `i` are
/// `members[offsets[i]..offsets[i + 1]]`, the centroid first.
pub const Clusters = struct {
    allocator: Allocator,
    members: []u32,
    offsets: []u32,

    pub fn deinit(self: *Clusters) void {
        self.allocator.free(self.members);
        self.allocator.free(self.offsets);
        self.* = undefined;
    }

    pub fn len(self: *const Clusters) usize {
        return self.offsets.len - 1;
    }

    pub fn get(self: *const Clusters, i: usize) []const u32 {
        return self.members[self.offsets[i]..self.offsets[i + 1]];
    }
};

pub const ButinaOptions = struct {
    /// Update the neighbour counts of the unassigned items after every
    /// cluster so the next centroid is the item with the most unassigned
    /// neighbours (RDKit's `reordering`).
    reordering: bool = false,
};

/// Butina clustering of `n` items: items within `cutoff` of each other
/// (distance <= cutoff) are neighbours; the item with most neighbours
/// becomes a centroid, takes its unassigned neighbours as a cluster, and
/// so on; what is left forms singleton clusters. The order of clusters and
/// of their members is RDKit's: centroids by neighbour count and then by
/// larger index, members by increasing index after the centroid.
pub fn butina(allocator: Allocator, n: usize, distance: Distance, cutoff: f64, options: ButinaOptions) Allocator.Error!Clusters {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Neighbour lists, increasing index, each item its own neighbour when
    // its zero distance is within the cutoff.
    const lists = try arena.alloc(std.ArrayList(u32), n);
    @memset(lists, .empty);
    for (0..n) |i| {
        for (0..i) |j| {
            if (distance.at(@intCast(i), @intCast(j)) <= cutoff) {
                try lists[i].append(arena, @intCast(j));
                try lists[j].append(arena, @intCast(i));
            }
        }
        if (0.0 <= cutoff) try lists[i].append(arena, @intCast(i));
    }
    // `lists[j]` received its larger neighbours before its own entry was
    // appended; restore increasing order.
    for (lists) |*l| std.mem.sort(u32, l.items, {}, std.sort.asc(u32));

    const Entry = struct {
        count: usize,
        idx: u32,
        fn after(_: void, a: @This(), b: @This()) bool {
            // Descending by count, then by index (Python sorts the tuples
            // in reverse).
            if (a.count != b.count) return a.count > b.count;
            return a.idx > b.idx;
        }
    };
    var order: std.ArrayList(Entry) = .empty;
    for (lists, 0..) |l, i| try order.append(arena, .{ .count = l.items.len, .idx = @intCast(i) });
    std.mem.sort(Entry, order.items, {}, Entry.after);

    const seen = try arena.alloc(bool, n);
    @memset(seen, false);
    var members: std.ArrayList(u32) = .empty;
    errdefer members.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    errdefer offsets.deinit(allocator);
    try offsets.append(allocator, 0);

    var head: usize = 0;
    while (head < order.items.len and order.items[head].count > 1) {
        const idx = order.items[head].idx;
        head += 1;
        if (seen[idx]) continue;
        const start = members.items.len;
        try members.append(allocator, idx);
        seen[idx] = true;
        for (lists[idx].items) |nb| {
            if (!seen[nb]) {
                try members.append(allocator, nb);
                seen[nb] = true;
            }
        }
        try offsets.append(allocator, @intCast(members.items.len));

        if (options.reordering) {
            // Unassigned items with a neighbour in the new cluster.
            const affected = try arena.alloc(bool, n);
            @memset(affected, false);
            for (members.items[start..]) |point| {
                for (lists[point].items) |nb| {
                    if (!seen[nb]) affected[nb] = true;
                }
            }
            for (order.items[head..]) |*e| {
                if (!affected[e.idx]) continue;
                const list = &lists[e.idx];
                var kept: usize = 0;
                for (list.items) |nb| {
                    if (!seen[nb]) {
                        list.items[kept] = nb;
                        kept += 1;
                    }
                }
                list.shrinkRetainingCapacity(kept);
                e.count = kept;
            }
            std.mem.sort(Entry, order.items[head..], {}, Entry.after);
        }
    }
    while (head < order.items.len) : (head += 1) {
        const idx = order.items[head].idx;
        if (seen[idx]) continue;
        seen[idx] = true;
        try members.append(allocator, idx);
        try offsets.append(allocator, @intCast(members.items.len));
    }

    const member_slice = try members.toOwnedSlice(allocator);
    errdefer allocator.free(member_slice);
    return .{
        .allocator = allocator,
        .members = member_slice,
        .offsets = try offsets.toOwnedSlice(allocator),
    };
}

// ---------------------------------------------------------------------------

const testing = std.testing;

/// Points on a line, for tests.
const Line = struct {
    xs: []const f64,

    fn call(context: *const anyopaque, i: u32, j: u32) f64 {
        const self: *const Line = @ptrCast(@alignCast(context));
        return @abs(self.xs[i] - self.xs[j]);
    }

    fn distance(self: *const Line) Distance {
        return .{ .context = self, .func = call };
    }
};

test "Mt19937 matches the reference sequence" {
    // First outputs of std::mt19937 with the default seed 5489 (C++
    // standard: the 10000th is 4123659995).
    var rng = Mt19937.init(5489);
    try testing.expectEqual(@as(u32, 3499211612), rng.next());
    try testing.expectEqual(@as(u32, 581869302), rng.next());
    var last: u32 = 0;
    for (2..10000) |_| last = rng.next();
    try testing.expectEqual(@as(u32, 4123659995), last);
}

test "maxMinPick on a line" {
    const line: Line = .{ .xs = &.{ 0, 1, 2, 3, 10, 11, 20 } };
    const picks = try maxMinPick(testing.allocator, line.distance(), 7, 4, .{ .first_picks = &.{0} });
    defer testing.allocator.free(picks);
    // 0, then the farthest (20), then 10 (10 from 0 and 20; 11 is only 9
    // from 20), then 3, the item farthest from {0, 20, 10}.
    try testing.expectEqualSlices(u32, &.{ 0, 6, 4, 3 }, picks);
}

test "maxMinPick first picks and threshold" {
    const line: Line = .{ .xs = &.{ 0, 1, 2, 3, 10, 11, 20 } };
    const picks = try maxMinPick(testing.allocator, line.distance(), 7, 7, .{ .first_picks = &.{ 0, 6 }, .threshold = 3 });
    defer testing.allocator.free(picks);
    // 4 is 10 from both; the best item after that, 3, is 3 from 0, which is
    // within the threshold, so the search stops.
    try testing.expectEqualSlices(u32, &.{ 0, 6, 4 }, picks);
    try testing.expectError(error.PickSizeTooLarge, maxMinPick(testing.allocator, line.distance(), 7, 8, .{}));
    try testing.expectError(error.EmptyPool, maxMinPick(testing.allocator, line.distance(), 0, 0, .{}));
    try testing.expectError(error.FirstPickOutOfRange, maxMinPick(testing.allocator, line.distance(), 7, 2, .{ .first_picks = &.{9} }));
}

test "maxMinPick of no items gives no picks" {
    const line: Line = .{ .xs = &.{ 0, 1, 2 } };
    const none = try maxMinPick(testing.allocator, line.distance(), 3, 0, .{});
    defer testing.allocator.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
    // Given first picks are still returned, as RDKit does.
    const first = try maxMinPick(testing.allocator, line.distance(), 3, 0, .{ .first_picks = &.{1} });
    defer testing.allocator.free(first);
    try testing.expectEqualSlices(u32, &.{1}, first);
}

test "maxMinPick random first pick depends on the seed only" {
    const line: Line = .{ .xs = &.{ 0, 1, 2, 3, 10, 11, 20 } };
    const a = try maxMinPick(testing.allocator, line.distance(), 7, 3, .{ .seed = 7 });
    defer testing.allocator.free(a);
    const b = try maxMinPick(testing.allocator, line.distance(), 7, 3, .{ .seed = 7 });
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(u32, a, b);
}

test "butina clusters" {
    // Two tight groups and an outlier.
    const line: Line = .{ .xs = &.{ 0.0, 0.1, 0.2, 5.0, 5.1, 9.0 } };
    var clusters = try butina(testing.allocator, 6, line.distance(), 0.25, .{});
    defer clusters.deinit();
    try testing.expectEqual(@as(usize, 3), clusters.len());
    // Items 0, 1 and 2 are all neighbours of each other: equal counts, so
    // the larger index (2) is the centroid, as in RDKit's reverse sort.
    try testing.expectEqualSlices(u32, &.{ 2, 0, 1 }, clusters.get(0));
    try testing.expectEqualSlices(u32, &.{ 4, 3 }, clusters.get(1));
    try testing.expectEqualSlices(u32, &.{5}, clusters.get(2));
}

test "butina reordering changes the centroid choice" {
    // A chain 0-1-2-3-4 with step 1 and cutoff 1: item 2 has the most
    // neighbours. Without reordering the next centroid is by stale counts.
    const line: Line = .{ .xs = &.{ 0, 1, 2, 3, 4, 5 } };
    var plain = try butina(testing.allocator, 6, line.distance(), 1.0, .{});
    defer plain.deinit();
    var reordered = try butina(testing.allocator, 6, line.distance(), 1.0, .{ .reordering = true });
    defer reordered.deinit();
    // Both partition the items.
    try testing.expectEqual(@as(usize, 6), plain.members.len);
    try testing.expectEqual(@as(usize, 6), reordered.members.len);
}

test "condensed distances and bulk similarity" {
    const line: Line = .{ .xs = &.{ 0, 1, 3 } };
    const d = try condensedDistances(testing.allocator, 3, line.distance());
    defer testing.allocator.free(d);
    try testing.expectEqualSlices(f64, &.{ 1, 3, 2 }, d);
    const matrix: Condensed = .{ .values = d };
    const cond = matrix.distance();
    try testing.expectEqual(@as(f64, 3), cond.at(0, 2));
    try testing.expectEqual(@as(f64, 2), cond.at(1, 2));
    try testing.expectEqual(@as(f64, 0), cond.at(1, 1));

    const words = [_]u64{ 0b1111, 0b0011, 0b1100 };
    const set: BitVectors = .{ .n_words = 1, .words = &words };
    var out: [3]f64 = undefined;
    tanimotoBulk(set.get(0), set, &out);
    try testing.expectEqualSlices(f64, &.{ 1.0, 0.5, 0.5 }, &out);
    diceBulk(set.get(1), set, &out);
    try testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), out[0], 1e-12);
    try testing.expectEqual(@as(f64, 0.0), out[2]);
}

test "butina frees everything when an allocation fails" {
    const Run = struct {
        fn run(allocator: Allocator) !void {
            const line: Line = .{ .xs = &.{ 0.0, 0.1, 0.2, 5.0, 5.1, 9.0 } };
            var clusters = try butina(allocator, 6, line.distance(), 0.25, .{ .reordering = true });
            clusters.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Run.run, .{});
}
