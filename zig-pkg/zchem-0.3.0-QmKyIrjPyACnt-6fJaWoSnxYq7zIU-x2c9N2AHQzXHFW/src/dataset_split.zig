//! Splitting a dataset into training, validation and test sets, or into
//! folds.
//!
//! The functions work on keys, not on molecules: `Items.keys` holds one
//! identity per item (the canonical SMILES; it makes the result independent
//! of the order of the items and of the order of the atoms), and the
//! grouping methods take a group per item (scaffold or cluster). The
//! molecule-level helpers (`scaffoldKey`) are at the end.
//!
//! Methods (see docs/dataset-tools.md for the definitions and citations):
//!
//! - `random`: items ordered by a hash of seed and key, cut by the fractions.
//!   Independent of the order of the lines, except among identical keys.
//! - `scaffold`: groups by decreasing size (ties by group key) go to the
//!   training set while it has room, then to the validation set, then to
//!   the test set (DeepChem's `ScaffoldSplitter`, Chemprop's
//!   `scaffold_balanced=False`). Independent of the order of the lines.
//! - `scaffold_balanced`: Chemprop's balanced variant: groups larger than
//!   half the validation or test set first, then the others, each part in a
//!   seeded random order; a group goes to the first set with room.
//! - `cluster`: the same as `scaffold` with clusters for groups.
//! - `stratified`: items of each class (a label, or a quantile bin of a
//!   number) divided by the fractions separately.
//! - `time`: items ordered by a value (a date, a number), oldest to the
//!   training set.
//!
//! k-fold: `folds` > 0 gives every item a fold number: `random` deals the
//! hash order round-robin, `scaffold`, `scaffold_balanced` and `cluster`
//! put each group, largest first, into the smallest fold (like
//! scikit-learn's `GroupKFold`), `stratified` deals each class
//! round-robin.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const scaffold_mod = @import("scaffold.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;

pub const Method = enum { random, scaffold, scaffold_balanced, cluster, stratified, time };

/// The names of the sets 0, 1 and 2 of a split.
pub const set_names = [_][]const u8{ "train", "valid", "test" };

pub const Options = struct {
    method: Method = .random,
    /// Training, validation, test; or training and test when there are two.
    /// They must be positive-or-zero and add up to 1 (within 1e-6).
    fractions: []const f64 = &.{ 0.8, 0.1, 0.1 },
    seed: u64 = 0,
    /// k-fold when at least 2: the result is the fold number of each item.
    folds: usize = 0,
};

pub const Items = struct {
    /// Identity of every item.
    keys: []const []const u8,
    /// `scaffold`, `scaffold_balanced`, `cluster`: the group of every item,
    /// numbered from 0 without gaps.
    groups: ?[]const u32 = null,
    /// The text that orders groups of the same size; one per group.
    group_keys: ?[]const []const u8 = null,
    /// `stratified`: the class of every item.
    classes: ?[]const u32 = null,
    /// `time`: the value every item is ordered by.
    values: ?[]const f64 = null,
};

pub const Error = error{ InvalidFractions, InvalidFolds, MissingInput } || Allocator.Error;

/// The set (0 training, 1 validation, 2 test) or fold of every item.
pub fn assign(allocator: Allocator, items: Items, options: Options) Error![]u8 {
    const n = items.keys.len;
    const kfold = options.folds > 0;
    if (kfold) {
        if (options.folds < 2 or options.folds > 255) return error.InvalidFolds;
        if (options.method == .time) return error.InvalidFolds;
    } else {
        if (options.fractions.len < 2 or options.fractions.len > 3) return error.InvalidFractions;
        var sum: f64 = 0;
        for (options.fractions) |f| {
            if (!(f >= 0)) return error.InvalidFractions;
            sum += f;
        }
        if (@abs(sum - 1.0) > 1e-6) return error.InvalidFractions;
    }
    const out = try allocator.alloc(u8, n);
    errdefer allocator.free(out);
    switch (options.method) {
        .random => try randomSplit(allocator, items, options, out),
        .scaffold, .cluster, .scaffold_balanced => try groupSplit(allocator, items, options, out),
        .stratified => try stratifiedSplit(allocator, items, options, out),
        .time => try timeSplit(allocator, items, options, out),
    }
    return out;
}

fn fraction(options: Options, k: usize) f64 {
    return if (k < options.fractions.len) options.fractions[k] else 0;
}

/// The test fraction is the last of the list; a two-element list has no
/// validation set.
fn fractions3(options: Options) [3]f64 {
    if (options.fractions.len == 2) return .{ options.fractions[0], 0, options.fractions[1] };
    return .{ options.fractions[0], options.fractions[1], options.fractions[2] };
}

fn keyHash(seed: u64, key: []const u8) u64 {
    return std.hash.Wyhash.hash(seed, key);
}

/// Items ordered by hash of the key, then by key, then by index.
fn hashOrder(allocator: Allocator, items: Items, seed: u64, subset: ?[]const u32) Allocator.Error![]u32 {
    const order = if (subset) |s| try allocator.dupe(u32, s) else blk: {
        const o = try allocator.alloc(u32, items.keys.len);
        for (o, 0..) |*x, i| x.* = @intCast(i);
        break :blk o;
    };
    const hashes = try allocator.alloc(u64, items.keys.len);
    defer allocator.free(hashes);
    for (order) |i| hashes[i] = keyHash(seed, items.keys[i]);
    const Ctx = struct {
        items: Items,
        hashes: []const u64,
        fn less(c: @This(), a: u32, b: u32) bool {
            if (c.hashes[a] != c.hashes[b]) return c.hashes[a] < c.hashes[b];
            return switch (std.mem.order(u8, c.items.keys[a], c.items.keys[b])) {
                .lt => true,
                .gt => false,
                .eq => a < b,
            };
        }
    };
    std.mem.sort(u32, order, Ctx{ .items = items, .hashes = hashes }, Ctx.less);
    return order;
}

/// Sizes of the three sets for `n` items: round(f0 n), round((f0 + f1) n)
/// minus that, the rest.
fn setSizes(n: usize, f: [3]f64) [3]usize {
    const nf: f64 = @floatFromInt(n);
    const a: usize = @min(n, @as(usize, @intFromFloat(@round(f[0] * nf))));
    const b: usize = @min(n, @as(usize, @intFromFloat(@round((f[0] + f[1]) * nf))));
    return .{ a, @max(b, a) - a, n - @max(b, a) };
}

fn cutOrder(order: []const u32, sizes: [3]usize, out: []u8) void {
    for (order, 0..) |item, pos| {
        out[item] = if (pos < sizes[0]) 0 else if (pos < sizes[0] + sizes[1]) 1 else 2;
    }
}

fn randomSplit(allocator: Allocator, items: Items, options: Options, out: []u8) Error!void {
    const order = try hashOrder(allocator, items, options.seed, null);
    defer allocator.free(order);
    if (options.folds > 0) {
        for (order, 0..) |item, pos| out[item] = @intCast(pos % options.folds);
    } else {
        cutOrder(order, setSizes(order.len, fractions3(options)), out);
    }
}

fn timeSplit(allocator: Allocator, items: Items, options: Options, out: []u8) Error!void {
    const values = items.values orelse return error.MissingInput;
    const order = try hashOrder(allocator, items, options.seed, null);
    defer allocator.free(order);
    // Stable: ties keep their hash order.
    const Ctx = struct {
        values: []const f64,
        fn less(c: @This(), a: u32, b: u32) bool {
            return c.values[a] < c.values[b];
        }
    };
    std.mem.sort(u32, order, Ctx{ .values = values }, Ctx.less);
    cutOrder(order, setSizes(order.len, fractions3(options)), out);
}

fn stratifiedSplit(allocator: Allocator, items: Items, options: Options, out: []u8) Error!void {
    const classes = items.classes orelse return error.MissingInput;
    var n_classes: usize = 0;
    for (classes) |c| n_classes = @max(n_classes, @as(usize, c) + 1);
    const order = try hashOrder(allocator, items, options.seed, null);
    defer allocator.free(order);
    const seen = try allocator.alloc(usize, n_classes);
    defer allocator.free(seen);
    @memset(seen, 0);
    const total = try allocator.alloc(usize, n_classes);
    defer allocator.free(total);
    @memset(total, 0);
    for (classes) |c| total[c] += 1;
    const f = fractions3(options);
    for (order) |item| {
        const c = classes[item];
        const rank = seen[c];
        seen[c] += 1;
        // A per-class offset in [0, 1) that spreads the rounding of the
        // classes' sizes over the sets.
        const offset: f64 = @as(f64, @floatFromInt(std.hash.Wyhash.hash(options.seed ^ 0x9E3779B97F4A7C15, std.mem.asBytes(&c)) >> 11)) / 9007199254740992.0;
        if (options.folds > 0) {
            const shift: usize = @intFromFloat(offset * @as(f64, @floatFromInt(options.folds)));
            out[item] = @intCast((rank + shift) % options.folds);
        } else {
            const u = (@as(f64, @floatFromInt(rank)) + offset) / @as(f64, @floatFromInt(total[c]));
            out[item] = if (u < f[0]) 0 else if (u < f[0] + f[1]) 1 else 2;
        }
    }
}

/// Groups by decreasing size, then by group key, then by number.
fn groupOrder(allocator: Allocator, items: Items, n_groups: usize, sizes: []const usize) Allocator.Error![]u32 {
    const order = try allocator.alloc(u32, n_groups);
    for (order, 0..) |*x, i| x.* = @intCast(i);
    const Ctx = struct {
        sizes: []const usize,
        keys: ?[]const []const u8,
        fn less(c: @This(), a: u32, b: u32) bool {
            if (c.sizes[a] != c.sizes[b]) return c.sizes[a] > c.sizes[b];
            if (c.keys) |k| switch (std.mem.order(u8, k[a], k[b])) {
                .lt => return true,
                .gt => return false,
                .eq => {},
            };
            return a < b;
        }
    };
    std.mem.sort(u32, order, Ctx{ .sizes = sizes, .keys = items.group_keys }, Ctx.less);
    return order;
}

fn groupSplit(allocator: Allocator, items: Items, options: Options, out: []u8) Error!void {
    const groups = items.groups orelse return error.MissingInput;
    if (items.group_keys) |k| if (k.len == 0 and groups.len > 0) return error.MissingInput;
    const n = groups.len;
    var n_groups: usize = 0;
    for (groups) |g| n_groups = @max(n_groups, @as(usize, g) + 1);
    const sizes = try allocator.alloc(usize, n_groups);
    defer allocator.free(sizes);
    @memset(sizes, 0);
    for (groups) |g| sizes[g] += 1;
    const order = try groupOrder(allocator, items, n_groups, sizes);
    defer allocator.free(order);
    const target = try allocator.alloc(u8, n_groups);
    defer allocator.free(target);

    if (options.folds > 0) {
        const fold_size = try allocator.alloc(usize, options.folds);
        defer allocator.free(fold_size);
        @memset(fold_size, 0);
        for (order) |g| {
            var best: usize = 0;
            for (fold_size, 0..) |s, k| if (s < fold_size[best]) {
                best = k;
            };
            target[g] = @intCast(best);
            fold_size[best] += sizes[g];
        }
    } else {
        const f = fractions3(options);
        const nf: f64 = @floatFromInt(n);
        // The tiny offset keeps 0.7 + 0.2 of 100 at 90, not at
        // 89.99999999999999.
        const train_cut = f[0] * nf + 1e-9;
        const valid_cut = (f[0] + f[1]) * nf + 1e-9;
        var train: f64 = 0;
        var valid: f64 = 0;
        if (options.method == .scaffold_balanced) {
            const train_size = @floor(train_cut);
            const valid_size = @floor(f[1] * nf + 1e-9);
            const test_size = @floor(f[2] * nf + 1e-9);
            // Chemprop: big groups first, then small ones, each shuffled.
            var prng = std.Random.DefaultPrng.init(options.seed);
            const random = prng.random();
            var big: std.ArrayList(u32) = .empty;
            defer big.deinit(allocator);
            var small: std.ArrayList(u32) = .empty;
            defer small.deinit(allocator);
            for (order) |g| {
                const s: f64 = @floatFromInt(sizes[g]);
                if (s > valid_size / 2 or s > test_size / 2) try big.append(allocator, g) else try small.append(allocator, g);
            }
            random.shuffle(u32, big.items);
            random.shuffle(u32, small.items);
            for ([_][]const u32{ big.items, small.items }) |part| {
                for (part) |g| {
                    const s: f64 = @floatFromInt(sizes[g]);
                    if (train + s <= train_size) {
                        target[g] = 0;
                        train += s;
                    } else if (valid + s <= valid_size) {
                        target[g] = 1;
                        valid += s;
                    } else target[g] = 2;
                }
            }
        } else {
            for (order) |g| {
                const s: f64 = @floatFromInt(sizes[g]);
                if (train + s > train_cut) {
                    if (train + valid + s > valid_cut) {
                        target[g] = 2;
                    } else {
                        target[g] = 1;
                        valid += s;
                    }
                } else {
                    target[g] = 0;
                    train += s;
                }
            }
        }
    }
    for (out, groups) |*o, g| o.* = target[g];
}

// ---------------------------------------------------------------------------
// Keys of items.

/// Numbers groups by their text: `ids[i]` is the number of `labels[i]` among
/// the sorted distinct labels, and the result lists the distinct labels
/// (owned by `allocator`, pointing into `labels`).
pub fn groupLabels(allocator: Allocator, labels: []const []const u8, ids: []u32) Allocator.Error![][]const u8 {
    std.debug.assert(ids.len == labels.len);
    const order = try allocator.alloc(u32, labels.len);
    defer allocator.free(order);
    for (order, 0..) |*x, i| x.* = @intCast(i);
    const Ctx = struct {
        labels: []const []const u8,
        fn less(c: @This(), a: u32, b: u32) bool {
            return std.mem.lessThan(u8, c.labels[a], c.labels[b]);
        }
    };
    std.mem.sort(u32, order, Ctx{ .labels = labels }, Ctx.less);
    var distinct: std.ArrayList([]const u8) = .empty;
    errdefer distinct.deinit(allocator);
    for (order) |i| {
        if (distinct.items.len == 0 or !std.mem.eql(u8, distinct.items[distinct.items.len - 1], labels[i])) {
            try distinct.append(allocator, labels[i]);
        }
        ids[i] = @intCast(distinct.items.len - 1);
    }
    return distinct.toOwnedSlice(allocator);
}

/// Quantile bins of numbers: item `i` is in the bin `k` such that
/// `edge[k - 1] <= values[i] < edge[k]` where the edges are the values at
/// the `1/bins, 2/bins, ...` positions of the sorted list. Equal values
/// share a bin, so there can be fewer than `bins` bins in use; the bins are
/// numbered from 0 without gaps.
pub fn quantileBins(allocator: Allocator, values: []const f64, bins: usize, ids: []u32) Allocator.Error!void {
    std.debug.assert(ids.len == values.len);
    const sorted = try allocator.dupe(f64, values);
    defer allocator.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    var edges: std.ArrayList(f64) = .empty;
    defer edges.deinit(allocator);
    var k: usize = 1;
    while (k < bins) : (k += 1) {
        const e = sorted[@min(sorted.len - 1, k * sorted.len / bins)];
        if (edges.items.len == 0 or e > edges.items[edges.items.len - 1]) try edges.append(allocator, e);
    }
    // A first edge equal to the minimum would leave bin 0 empty.
    const start: usize = if (edges.items.len > 0 and edges.items[0] <= sorted[0]) 1 else 0;
    for (values, ids) |v, *id| {
        var bin: usize = 0;
        for (edges.items[start..]) |e| {
            if (v >= e) bin += 1;
        }
        id.* = @intCast(bin);
    }
}

/// The text of a molecule's scaffold: the canonical SMILES of its Murcko
/// scaffold (without stereo, as RDKit's `MurckoScaffoldSmiles`), or of its
/// generic scaffold; empty for a molecule without a ring.
pub fn scaffoldKey(allocator: Allocator, mol: *Mol, generic: bool) ![]u8 {
    var scaffold = try scaffold_mod.murckoScaffold(allocator, mol);
    defer scaffold.deinit();
    if (scaffold.numAtoms() == 0) return allocator.alloc(u8, 0);
    if (generic) {
        var g = try scaffold_mod.genericScaffold(allocator, &scaffold);
        defer g.deinit();
        return smiles_writer.write(allocator, &g, .{ .isomeric = false });
    }
    return smiles_writer.write(allocator, &scaffold, .{ .isomeric = false });
}

// ---------------------------------------------------------------------------

const testing = std.testing;

fn countSets(a: []const u8, k: usize) usize {
    var n: usize = 0;
    for (a) |x| {
        if (x == k) n += 1;
    }
    return n;
}

fn makeKeys(arena: Allocator, n: usize) ![][]const u8 {
    const keys = try arena.alloc([]const u8, n);
    for (keys, 0..) |*k, i| k.* = try std.fmt.allocPrint(arena, "mol{d}", .{i});
    return keys;
}

test "random split sizes, determinism and order independence" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const keys = try makeKeys(arena, 1000);
    const a = try assign(testing.allocator, .{ .keys = keys }, .{ .seed = 7 });
    defer testing.allocator.free(a);
    try testing.expectEqual(@as(usize, 800), countSets(a, 0));
    try testing.expectEqual(@as(usize, 100), countSets(a, 1));
    try testing.expectEqual(@as(usize, 100), countSets(a, 2));
    const b = try assign(testing.allocator, .{ .keys = keys }, .{ .seed = 7 });
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(u8, a, b);
    const c = try assign(testing.allocator, .{ .keys = keys }, .{ .seed = 8 });
    defer testing.allocator.free(c);
    try testing.expect(!std.mem.eql(u8, a, c));
    // The same keys in the reverse order land in the same sets.
    const reversed = try arena.alloc([]const u8, keys.len);
    for (reversed, 0..) |*k, i| k.* = keys[keys.len - 1 - i];
    const r = try assign(testing.allocator, .{ .keys = reversed }, .{ .seed = 7 });
    defer testing.allocator.free(r);
    for (0..keys.len) |i| try testing.expectEqual(a[i], r[keys.len - 1 - i]);
}

test "scaffold split follows the DeepChem rule" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Groups of sizes 50, 20, 10, 10, 5, 5.
    const sizes = [_]usize{ 50, 20, 10, 10, 5, 5 };
    var groups: std.ArrayList(u32) = .empty;
    for (sizes, 0..) |s, g| for (0..s) |_| try groups.append(arena, @intCast(g));
    const keys = try makeKeys(arena, groups.items.len);
    const group_keys = [_][]const u8{ "a", "b", "c", "d", "e", "f" };
    const out = try assign(testing.allocator, .{ .keys = keys, .groups = groups.items, .group_keys = &group_keys }, .{
        .method = .scaffold,
        .fractions = &.{ 0.7, 0.2, 0.1 },
    });
    defer testing.allocator.free(out);
    // n = 100: train cut 70, valid cut 90. 50 train; 20 -> 70 train; 10 would
    // pass 70 -> valid (80 <= 90); 10 -> valid (90 <= 90); 5, 5 -> test.
    var by_group: [6]u8 = undefined;
    for (out, groups.items) |o, g| by_group[g] = o;
    try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1, 2, 2 }, &by_group);
    // No group in two sets.
    for (groups.items, out) |g, o| try testing.expectEqual(by_group[g], o);
}

test "balanced scaffold split fills sets and keeps groups whole" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var groups: std.ArrayList(u32) = .empty;
    var g: u32 = 0;
    while (g < 100) : (g += 1) for (0..(g % 5) + 1) |_| try groups.append(arena, g);
    const keys = try makeKeys(arena, groups.items.len);
    const group_keys = try arena.alloc([]const u8, 100);
    for (group_keys, 0..) |*k, i| k.* = try std.fmt.allocPrint(arena, "g{d:0>3}", .{i});
    const items: Items = .{ .keys = keys, .groups = groups.items, .group_keys = group_keys };
    const a = try assign(testing.allocator, items, .{ .method = .scaffold_balanced, .seed = 1 });
    defer testing.allocator.free(a);
    const b = try assign(testing.allocator, items, .{ .method = .scaffold_balanced, .seed = 1 });
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(u8, a, b);
    var by_group: [100]u8 = @splat(255);
    for (groups.items, a) |gr, s| {
        if (by_group[gr] == 255) by_group[gr] = s;
        try testing.expectEqual(by_group[gr], s);
    }
    try testing.expect(countSets(a, 0) <= 240);
    try testing.expect(countSets(a, 0) > 200);
}

test "stratified split keeps class proportions" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const n = 3000;
    const keys = try makeKeys(arena, n);
    const classes = try arena.alloc(u32, n);
    for (classes, 0..) |*c, i| c.* = if (i % 10 == 0) 1 else 0;
    const out = try assign(testing.allocator, .{ .keys = keys, .classes = classes }, .{ .method = .stratified, .seed = 3 });
    defer testing.allocator.free(out);
    var positives = [_]usize{ 0, 0, 0 };
    for (out, classes) |o, c| positives[o] += c;
    // 300 positives: 240, 30, 30 give or take one.
    try testing.expect(positives[0] >= 239 and positives[0] <= 241);
    try testing.expect(positives[1] >= 29 and positives[1] <= 31);
    try testing.expect(countSets(out, 0) >= 2399 and countSets(out, 0) <= 2401);
}

test "time split puts the oldest in training" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const keys = try makeKeys(arena, 10);
    const values = [_]f64{ 5, 3, 9, 1, 7, 2, 8, 4, 6, 0 };
    const out = try assign(testing.allocator, .{ .keys = keys, .values = &values }, .{ .method = .time, .fractions = &.{ 0.6, 0.2, 0.2 } });
    defer testing.allocator.free(out);
    for (values, out) |v, o| try testing.expectEqual(@as(u8, if (v < 6) 0 else if (v < 8) 1 else 2), o);
}

test "k-fold covers every fold evenly" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const keys = try makeKeys(arena, 101);
    const out = try assign(testing.allocator, .{ .keys = keys }, .{ .folds = 5 });
    defer testing.allocator.free(out);
    for (0..5) |k| try testing.expect(countSets(out, k) >= 20 and countSets(out, k) <= 21);
    try testing.expectError(error.InvalidFolds, assign(testing.allocator, .{ .keys = keys }, .{ .folds = 1 }));
    try testing.expectError(error.InvalidFractions, assign(testing.allocator, .{ .keys = keys }, .{ .fractions = &.{ 0.5, 0.2 } }));
}

test "quantile bins and labels" {
    var ids: [8]u32 = undefined;
    try quantileBins(testing.allocator, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, 4, &ids);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 1, 1, 2, 2, 3, 3 }, &ids);
    var same: [4]u32 = undefined;
    try quantileBins(testing.allocator, &.{ 2, 2, 2, 2 }, 4, &same);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &same);
    var lab: [4]u32 = undefined;
    const names = try groupLabels(testing.allocator, &.{ "b", "a", "b", "c" }, &lab);
    defer testing.allocator.free(names);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 1, 2 }, &lab);
    try testing.expectEqual(@as(usize, 3), names.len);
}
