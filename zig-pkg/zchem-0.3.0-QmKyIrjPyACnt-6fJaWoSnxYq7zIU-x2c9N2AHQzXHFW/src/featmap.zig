//! Feature maps (RDKit's `rdkit.Chem.FeatMaps`: `FeatMaps.py`,
//! `FeatMapPoint.py`, `FeatMapParser.py`, `FeatMapUtils.py`).
//!
//! A `FeatMap` is a set of weighted feature points (a family, a position and
//! optional directions) with, for each family, a scoring profile
//! (`Params`: cutoff radius, width, Gaussian, triangle or box). `scoreFeats`
//! scores the features of a probe against the map. The text format of
//! `FeatMapParser.py` is read by `parse` and written by `write`.
//!
//! ```text
//! ScoreMode=All
//! DirScoreMode=Ignore
//! BeginParams
//!   family=Aromatic radius=2.5 width=1.0 profile=Gaussian
//! EndParams
//! BeginPoints
//!   family=Acceptor pos=(1.0, 0.0, 5.0) weight=1.25 dir=(1, 1, 0)
//! EndPoints
//! ```
//!
//! `mergeFeatPoints` and `combineFeatMaps` are `FeatMapUtils.MergeFeatPoints`
//! and `CombineFeatMaps`. Where this port departs from RDKit (the stale loop
//! variable in the `Closest` score mode) see `docs/rdkit-differences.md`.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const features_mod = @import("features.zig");

const Coord = mol_mod.Coord;

pub const Profile = enum {
    gaussian,
    triangle,
    box,

    /// The name used in the text format (`FeatProfile` attributes).
    pub fn name(self: Profile) []const u8 {
        return switch (self) {
            .gaussian => "Gaussian",
            .triangle => "Triangle",
            .box => "Box",
        };
    }
};

/// How the probe's features are matched to the map's (`FeatMapScoreMode`).
pub const ScoreMode = enum {
    /// Each probe feature against every matching map feature.
    all,
    /// Each probe feature against the closest matching map feature.
    closest,
    /// Each probe feature against the map feature that scores highest.
    best,

    pub fn name(self: ScoreMode) []const u8 {
        return switch (self) {
            .all => "All",
            .closest => "Closest",
            .best => "Best",
        };
    }
};

/// How feature directions weigh the score (`FeatDirScoreMode`).
pub const DirScoreMode = enum {
    ignore,
    /// The dot product, negative when the directions are anti-parallel.
    dot_full_range,
    /// `(dot + 1) / 2`.
    dot_pos_range,

    pub fn name(self: DirScoreMode) []const u8 {
        return switch (self) {
            .ignore => "Ignore",
            .dot_full_range => "DotFullRange",
            .dot_pos_range => "DotPosRange",
        };
    }
};

/// Parameters of one family (`FeatMapParams`).
pub const Params = struct {
    /// Cutoff radius.
    radius: f64 = 2.5,
    /// The Gaussian's denominator (`exp(-d^2 / width)`, as in RDKit, not a
    /// sigma) or the width of the triangle.
    width: f64 = 1.0,
    profile: Profile = .gaussian,
};

pub const Error = error{
    /// A feature's family has no parameters in a map that has some.
    UnknownFamily,
    /// The text of a map could not be read; see `ParseDiagnostic`.
    InvalidFeatMap,
    /// A position is missing (a molecule without coordinates).
    NoPosition,
} || Allocator.Error;

/// A feature of a map or of a probe (`FeatMapPoint`). Strings and the
/// direction slice belong to whoever created the point: a map copies them
/// when it adds one.
pub const Point = struct {
    family: []const u8,
    /// The feature type (RDKit's `GetType`); may be empty.
    kind: []const u8 = "",
    pos: Coord,
    weight: f64 = 0.0,
    dirs: []const Coord = &.{},

    /// Squared distance (`GetDist2`).
    pub fn dist2(self: Point, other: Point) f64 {
        var s: f64 = 0;
        for (0..3) |k| {
            const d = self.pos[k] - other.pos[k];
            s += d * d;
        }
        return s;
    }

    /// `FeatMapPoint.GetDirMatch`: 1 when either has no directions,
    /// otherwise the best dot product (or the mean with `use_best` false).
    pub fn dirMatch(self: Point, other: Point, use_best: bool) f64 {
        if (self.dirs.len == 0 or other.dirs.len == 0) return 1.0;
        var accum: f64 = if (use_best) -100000.0 else 0.0;
        for (self.dirs) |s| {
            for (other.dirs) |o| {
                const d = s[0] * o[0] + s[1] * o[1] + s[2] * o[2];
                if (use_best) {
                    if (d > accum) accum = d;
                } else accum += d;
            }
        }
        if (!use_best) accum /= @floatFromInt(self.dirs.len * other.dirs.len);
        return accum;
    }
};

/// A point for a feature of `features.zig` (null without a position).
pub fn pointFromFeature(f: features_mod.Feature, weight: f64) ?Point {
    const pos = f.position orelse return null;
    return .{ .family = f.family, .kind = f.name, .pos = pos, .weight = weight };
}

/// The result of `FeatMap.scoreFeats`.
pub const ScoreResult = struct {
    allocator: Allocator,
    total: f64,
    /// Score of each probe feature (`featsScoreVect`).
    feat_scores: []f64,
    /// Score received by each map point (`mapScoreVect`).
    map_scores: []f64,
    /// For each probe feature the map points it was matched to
    /// (`featsToFeatMapIdx`): all of them for `.all`, at most one otherwise.
    feat_to_map: [][]usize,

    pub fn deinit(self: *ScoreResult) void {
        self.allocator.free(self.feat_scores);
        self.allocator.free(self.map_scores);
        for (self.feat_to_map) |l| self.allocator.free(l);
        self.allocator.free(self.feat_to_map);
        self.* = undefined;
    }
};

pub const FeatMap = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    /// Family to parameters. When empty, any family is accepted when adding
    /// a point but scoring fails (`error.UnknownFamily`), as in RDKit.
    params: std.StringHashMapUnmanaged(Params) = .empty,
    points: std.ArrayList(Point) = .empty,
    score_mode: ScoreMode = .all,
    dir_score_mode: DirScoreMode = .ignore,

    pub fn init(allocator: Allocator) FeatMap {
        return .{ .allocator = allocator, .arena = .init(allocator) };
    }

    pub fn deinit(self: *FeatMap) void {
        self.params.deinit(self.allocator);
        self.points.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Copy of the parameters, points and modes.
    pub fn clone(self: *const FeatMap, allocator: Allocator) Allocator.Error!FeatMap {
        var res = FeatMap.init(allocator);
        errdefer res.deinit();
        res.score_mode = self.score_mode;
        res.dir_score_mode = self.dir_score_mode;
        var it = self.params.iterator();
        while (it.next()) |e| try res.setParams(e.key_ptr.*, e.value_ptr.*);
        for (self.points.items) |p| try res.appendPoint(p);
        return res;
    }

    pub fn setParams(self: *FeatMap, family: []const u8, p: Params) Allocator.Error!void {
        if (self.params.getPtr(family)) |existing| {
            existing.* = p;
            return;
        }
        const key = try self.arena.allocator().dupe(u8, family);
        try self.params.put(self.allocator, key, p);
    }

    /// Replaces all parameters (`featMap.params = ...`).
    pub fn clearParams(self: *FeatMap) void {
        self.params.clearRetainingCapacity();
    }

    /// `AddFeatPoint`: copies the point. Fails with `UnknownFamily` when the
    /// map has parameters and none for the family.
    pub fn addPoint(self: *FeatMap, p: Point) Error!void {
        if (self.params.count() > 0 and !self.params.contains(p.family)) return error.UnknownFamily;
        try self.appendPoint(p);
    }

    fn appendPoint(self: *FeatMap, p: Point) Allocator.Error!void {
        const a = self.arena.allocator();
        try self.points.append(self.allocator, .{
            .family = try a.dupe(u8, p.family),
            .kind = try a.dupe(u8, p.kind),
            .pos = p.pos,
            .weight = p.weight,
            .dirs = try a.dupe(Coord, p.dirs),
        });
    }

    /// `AddFeature`: a feature of a molecule, with a weight.
    pub fn addFeature(self: *FeatMap, f: features_mod.Feature, weight: f64) Error!void {
        const p = pointFromFeature(f, weight) orelse return error.NoPosition;
        try self.addPoint(p);
    }

    /// `DropFeature`.
    pub fn dropFeature(self: *FeatMap, i: usize) void {
        _ = self.points.orderedRemove(i);
    }

    /// `GetFeatFeatScore`: `feat1` is one of ours (its weight and
    /// directions count), `feat2` any feature.
    pub fn featFeatScore(self: *const FeatMap, feat1: Point, feat2: Point, type_match: bool) Error!f64 {
        if (type_match and !std.mem.eql(u8, feat1.family, feat2.family)) return 0.0;
        const d2 = feat1.dist2(feat2);
        const params = self.params.get(feat1.family) orelse return error.UnknownFamily;
        if (d2 > params.radius * params.radius) return 0.0;
        var score: f64 = switch (params.profile) {
            .gaussian => libm.exp(-d2 / params.width),
            .triangle => blk: {
                const d = @sqrt(d2);
                break :blk if (d < params.width) 1.0 - d / params.width else 0.0;
            },
            .box => 1.0,
        };
        score *= feat1.weight;
        if (self.dir_score_mode != .ignore) {
            var dir_score = feat1.dirMatch(feat2, true);
            if (self.dir_score_mode == .dot_pos_range) dir_score = (dir_score + 1.0) / 2.0;
            score *= dir_score;
        }
        return score;
    }

    /// `ScoreFeats`. In the `.closest` mode RDKit scores against a stale
    /// loop variable (the last matching map point seen, not the closest);
    /// this port scores against the closest one, as intended.
    pub fn scoreFeats(self: *const FeatMap, allocator: Allocator, probe: []const Point) Error!ScoreResult {
        const n_feats = self.points.items.len;
        const n_probe = probe.len;
        const feat_scores = try allocator.alloc(f64, n_probe);
        errdefer allocator.free(feat_scores);
        const map_scores = try allocator.alloc(f64, n_feats);
        errdefer allocator.free(map_scores);
        @memset(map_scores, 0.0);
        @memset(feat_scores, if (self.score_mode == .closest) 1000.0 else 0.0);

        var lists = try allocator.alloc(std.ArrayList(usize), n_probe);
        for (lists) |*l| l.* = .empty;
        defer allocator.free(lists);
        errdefer for (lists) |*l| l.deinit(allocator);
        // `[-1]` of RDKit: the first entry is the map index, or none.
        const none = std.math.maxInt(usize);
        const chosen = try allocator.alloc(usize, n_probe);
        defer allocator.free(chosen);
        @memset(chosen, none);

        for (probe, 0..) |o, o_idx| {
            for (self.points.items, 0..) |s, s_idx| {
                if (!std.mem.eql(u8, s.family, o.family)) continue;
                switch (self.score_mode) {
                    .closest => {
                        const d = s.dist2(o);
                        if (d < feat_scores[o_idx]) {
                            feat_scores[o_idx] = d;
                            chosen[o_idx] = s_idx;
                        }
                    },
                    .best => {
                        const l = try self.featFeatScore(s, o, false);
                        if (l > feat_scores[o_idx]) {
                            feat_scores[o_idx] = l;
                            chosen[o_idx] = s_idx;
                        }
                    },
                    .all => {
                        const l = try self.featFeatScore(s, o, false);
                        feat_scores[o_idx] += l;
                        map_scores[s_idx] += l;
                        try lists[o_idx].append(allocator, s_idx);
                    },
                }
            }
        }

        var total: f64 = 0.0;
        switch (self.score_mode) {
            .closest => for (probe, 0..) |o, o_idx| {
                if (chosen[o_idx] != none) {
                    const s_idx = chosen[o_idx];
                    const l = try self.featFeatScore(self.points.items[s_idx], o, false);
                    feat_scores[o_idx] = l;
                    map_scores[s_idx] = l;
                    total += l;
                } else feat_scores[o_idx] = 0;
            },
            else => {
                for (feat_scores) |v| total += v;
                if (self.score_mode == .best) for (feat_scores, 0..) |l, o_idx| {
                    if (chosen[o_idx] != none) map_scores[chosen[o_idx]] = l;
                };
            },
        }
        if (self.score_mode != .all) {
            for (chosen, 0..) |c, o_idx| if (c != none) try lists[o_idx].append(allocator, c);
        }
        const feat_to_map = try allocator.alloc([]usize, n_probe);
        errdefer allocator.free(feat_to_map);
        var made: usize = 0;
        errdefer for (feat_to_map[0..made]) |l| allocator.free(l);
        for (lists, 0..) |*l, i| {
            feat_to_map[i] = try l.toOwnedSlice(allocator);
            made += 1;
        }
        return .{
            .allocator = allocator,
            .total = total,
            .feat_scores = feat_scores,
            .map_scores = map_scores,
            .feat_to_map = feat_to_map,
        };
    }
};

// ---------------------------------------------------------------------------
// Text format.

/// Where `parse` stopped.
pub const ParseDiagnostic = struct {
    /// One-based line number (as `FeatMapParseError` counts: lines consumed).
    line: usize = 0,
    message: []const u8 = "",
};

const Reader = struct {
    lines: []const []const u8,
    next_line: usize = 0,
    arena: Allocator,

    /// `_NextLine`: strips comments and white space, joins lines that end
    /// with a backslash (the backslash is kept, as in RDKit).
    fn nextLine(self: *Reader) Allocator.Error![]const u8 {
        var txt: std.ArrayList(u8) = .empty;
        while (self.next_line < self.lines.len) {
            const raw = self.lines[self.next_line];
            self.next_line += 1;
            const no_comment = if (std.mem.indexOfScalar(u8, raw, '#')) |h| raw[0..h] else raw;
            const l = std.mem.trim(u8, no_comment, " \t\r\n\x0b\x0c");
            if (l.len > 0) {
                try txt.appendSlice(self.arena, l);
                if (l[l.len - 1] != '\\') break;
            }
        }
        return txt.items;
    }
};

fn eqlIgnoreCase(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

/// Reads a feature map. `diag` receives the reason on failure.
pub fn parse(allocator: Allocator, text: []const u8, diag: ?*ParseDiagnostic) Error!FeatMap {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    var lines: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |l| try lines.append(scratch.allocator(), l);
    var reader: Reader = .{ .lines = lines.items, .arena = scratch.allocator() };
    var fm = FeatMap.init(allocator);
    errdefer fm.deinit();

    const P = struct {
        fn fail(d: ?*ParseDiagnostic, r: *const Reader, message: []const u8) Error {
            if (d) |dd| dd.* = .{ .line = r.next_line, .message = message };
            return error.InvalidFeatMap;
        }
    };

    var l = std.mem.trim(u8, try reader.nextLine(), " \t\r\n");
    while (l.len > 0) {
        // `l.split('=')`: one piece is a keyword, otherwise the first two
        // pieces are the keyword and its value.
        if (std.mem.indexOfScalar(u8, l, '=') == null) {
            if (eqlIgnoreCase(l, "beginpoints")) {
                try parsePointBlock(&fm, &reader, diag);
            } else if (eqlIgnoreCase(l, "beginparams")) {
                try parseParamBlock(&fm, &reader, diag);
            } else return P.fail(diag, &reader, "unrecognized keyword");
        } else {
            const eq = std.mem.indexOfScalar(u8, l, '=').?;
            const keyword = std.mem.trim(u8, l[0..eq], " \t\r\n");
            const rest = l[eq + 1 ..];
            const val = std.mem.trim(u8, if (std.mem.indexOfScalar(u8, rest, '=')) |e2| rest[0..e2] else rest, " \t\r\n");
            if (eqlIgnoreCase(keyword, "scoremode")) {
                fm.score_mode = for (std.enums.values(ScoreMode)) |v| {
                    if (std.mem.eql(u8, v.name(), val)) break v;
                } else return P.fail(diag, &reader, "ScoreMode not recognized");
            } else if (eqlIgnoreCase(keyword, "dirscoremode")) {
                fm.dir_score_mode = for (std.enums.values(DirScoreMode)) |v| {
                    if (std.mem.eql(u8, v.name(), val)) break v;
                } else return P.fail(diag, &reader, "DirScoreMode not recognized");
            } else return P.fail(diag, &reader, "unrecognized keyword");
        }
        l = std.mem.trim(u8, try reader.nextLine(), " \t\r\n");
    }
    return fm;
}

fn parseFloat(text: []const u8) ?f64 {
    const t = std.mem.trim(u8, text, " \t\r\n\x0b\x0c");
    return std.fmt.parseFloat(f64, t) catch null;
}

fn isLetter(c: u8) bool {
    return std.ascii.isAlphabetic(c);
}

/// Splits `l` like Python's `re.split(r'([a-zA-Z]+) *= *', l)` and drops the
/// empty strings: alternating names and values.
fn splitAssignments(arena: Allocator, l: []const u8) Allocator.Error![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var last: usize = 0;
    var i: usize = 0;
    while (i < l.len) {
        if (!isLetter(l[i])) {
            i += 1;
            continue;
        }
        var j = i;
        while (j < l.len and isLetter(l[j])) j += 1;
        var k = j;
        while (k < l.len and l[k] == ' ') k += 1;
        if (k < l.len and l[k] == '=') {
            k += 1;
            while (k < l.len and l[k] == ' ') k += 1;
            try out.append(arena, l[last..i]);
            try out.append(arena, l[i..j]);
            last = k;
            i = k;
        } else i = j;
    }
    try out.append(arena, l[last..]);
    var w: usize = 0;
    for (out.items) |s| {
        if (s.len == 0) continue;
        out.items[w] = s;
        w += 1;
    }
    out.shrinkRetainingCapacity(w);
    return out.items;
}

fn parseParamBlock(fm: *FeatMap, reader: *Reader, diag: ?*ParseDiagnostic) Error!void {
    const fail = struct {
        fn f(d: ?*ParseDiagnostic, r: *const Reader, message: []const u8) Error {
            if (d) |dd| dd.* = .{ .line = r.next_line, .message = message };
            return error.InvalidFeatMap;
        }
    }.f;
    fm.clearParams();
    var l = try reader.nextLine();
    while (l.len > 0 and !std.mem.eql(u8, l, "EndParams")) {
        var param: Params = .{};
        var family: ?[]const u8 = null;
        // `([a-zA-Z]+) *= *(\S+)` findall.
        var i: usize = 0;
        while (i < l.len) {
            if (!isLetter(l[i])) {
                i += 1;
                continue;
            }
            var j = i;
            while (j < l.len and isLetter(l[j])) j += 1;
            var k = j;
            while (k < l.len and l[k] == ' ') k += 1;
            if (k < l.len and l[k] == '=') {
                k += 1;
                while (k < l.len and l[k] == ' ') k += 1;
                var e = k;
                while (e < l.len and !std.ascii.isWhitespace(l[e])) e += 1;
                if (e > k) {
                    const name = try std.ascii.allocLowerString(reader.arena, l[i..j]);
                    const val = l[k..e];
                    if (std.mem.eql(u8, name, "family")) {
                        family = val;
                    } else if (std.mem.eql(u8, name, "radius")) {
                        param.radius = parseFloat(val) orelse return fail(diag, reader, "bad number");
                    } else if (std.mem.eql(u8, name, "width")) {
                        param.width = parseFloat(val) orelse return fail(diag, reader, "bad number");
                    } else if (std.mem.eql(u8, name, "profile")) {
                        param.profile = for (std.enums.values(Profile)) |v| {
                            if (std.mem.eql(u8, v.name(), val)) break v;
                        } else return fail(diag, reader, "Profile not recognized");
                    } else return fail(diag, reader, "FeatMapParam option not recognized");
                    i = e;
                    continue;
                }
            }
            i = j;
        }
        const fam = family orelse return fail(diag, reader, "parameter line without a family");
        try fm.setParams(fam, param);
        l = try reader.nextLine();
    }
    if (!std.mem.eql(u8, l, "EndParams")) return fail(diag, reader, "EndParams line not found");
}

fn parsePoint(txt_in: []const u8) ?Coord {
    var txt = std.mem.trim(u8, txt_in, " \t\r\n\x0b\x0c");
    if (txt.len == 0) return null;
    if (txt[0] == '(') txt = txt[1..];
    if (txt.len > 0 and txt[txt.len - 1] == ')') txt = txt[0 .. txt.len - 1];
    var it = std.mem.splitScalar(u8, txt, ',');
    var c: Coord = undefined;
    for (0..3) |k| c[k] = parseFloat(it.next() orelse return null) orelse return null;
    if (it.next() != null) return null;
    return c;
}

fn parsePointBlock(fm: *FeatMap, reader: *Reader, diag: ?*ParseDiagnostic) Error!void {
    const fail = struct {
        fn f(d: ?*ParseDiagnostic, r: *const Reader, message: []const u8) Error {
            if (d) |dd| dd.* = .{ .line = r.next_line, .message = message };
            return error.InvalidFeatMap;
        }
    }.f;
    var l = try reader.nextLine();
    while (l.len > 0 and !std.mem.eql(u8, l, "EndPoints")) {
        const vals = try splitAssignments(reader.arena, l);
        if (vals.len % 2 != 0) return fail(diag, reader, "missing value");
        var point: Point = .{ .family = "", .pos = .{ 0, 0, 0 } };
        var dirs: std.ArrayList(Coord) = .empty;
        var i: usize = 0;
        while (i < vals.len) : (i += 2) {
            const name = try std.ascii.allocLowerString(reader.arena, vals[i]);
            const value = vals[i + 1];
            if (std.mem.eql(u8, name, "family")) {
                point.family = std.mem.trim(u8, value, " \t\r\n\x0b\x0c");
            } else if (std.mem.eql(u8, name, "weight")) {
                point.weight = parseFloat(value) orelse return fail(diag, reader, "bad number");
            } else if (std.mem.eql(u8, name, "pos")) {
                point.pos = parsePoint(value) orelse return fail(diag, reader, "Bad location string");
            } else if (std.mem.eql(u8, name, "dir")) {
                try dirs.append(reader.arena, parsePoint(value) orelse return fail(diag, reader, "Bad location string"));
            } else return fail(diag, reader, "FeatPoint option not recognized");
        }
        point.dirs = dirs.items;
        fm.addPoint(point) catch |err| switch (err) {
            error.UnknownFamily => return fail(diag, reader, "feature family not found in params"),
            else => return err,
        };
        l = try reader.nextLine();
    }
}

/// Writes the map in the text format `parse` and RDKit's parser read.
/// Numbers are written in the shortest form that reads back exactly.
pub fn write(self: *const FeatMap, w: *std.Io.Writer) std.Io.Writer.Error!void {
    try w.print("ScoreMode={s}\nDirScoreMode={s}\n", .{ self.score_mode.name(), self.dir_score_mode.name() });
    if (self.params.count() > 0) {
        // Sorted for a stable text: the smallest family after the one
        // written last, however many there are, without memory of its own.
        try w.writeAll("BeginParams\n");
        var last: ?[]const u8 = null;
        while (true) {
            var next: ?[]const u8 = null;
            var it = self.params.keyIterator();
            while (it.next()) |key| {
                const k = key.*;
                if (last) |l| if (!std.mem.lessThan(u8, l, k)) continue;
                if (next == null or std.mem.lessThan(u8, k, next.?)) next = k;
            }
            const k = next orelse break;
            const p = self.params.get(k).?;
            try w.print("  family={s} radius={d} width={d} profile={s}\n", .{ k, p.radius, p.width, p.profile.name() });
            last = k;
        }
        try w.writeAll("EndParams\n");
    }
    try w.writeAll("BeginPoints\n");
    for (self.points.items) |p| {
        try w.print("  family={s} pos=({d}, {d}, {d}) weight={d}", .{ p.family, p.pos[0], p.pos[1], p.pos[2], p.weight });
        for (p.dirs) |d| try w.print(" dir=({d}, {d}, {d})", .{ d[0], d[1], d[2] });
        try w.writeByte('\n');
    }
    try w.writeAll("EndPoints\n");
}

// ---------------------------------------------------------------------------
// FeatMapUtils.

pub const MergeMethod = enum { weighted_average, average, use_larger };
pub const MergeMetric = enum { no_merge, distance, overlap };

pub const MergeOptions = struct {
    metric: MergeMetric = .no_merge,
    /// A maximum for the distance metric, a minimum score for overlap.
    tol: f64 = 1.5,
    method: MergeMethod = .weighted_average,
    /// Which points may merge; by default those of the same family.
    compat: *const fn (a: Point, b: Point) bool = familiesMatch,
};

pub fn familiesMatch(a: Point, b: Point) bool {
    return std.mem.eql(u8, a.family, b.family);
}

fn feq(a: f64, b: f64) bool {
    return @abs(a - b) < 1e-4;
}

const Near = struct {
    dist: f64,
    idx: usize,

    fn lessThan(_: void, a: Near, b: Near) bool {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.idx < b.idx;
    }
};

/// `GetFeatFeatDistMatrix`: a row-major square matrix of `1e8` where points
/// do not merge.
pub fn featFeatDistMatrix(allocator: Allocator, fm: *const FeatMap, options: MergeOptions) Error![]f64 {
    const n = fm.points.items.len;
    const dists = try allocator.alloc(f64, n * n);
    errdefer allocator.free(dists);
    @memset(dists, 1e8);
    if (options.metric == .no_merge) return dists;
    const benchmark = switch (options.metric) {
        .distance => options.tol * options.tol,
        else => options.tol,
    };
    for (0..n) |i| {
        const pi = fm.points.items[i];
        for (i + 1..n) |j| {
            const pj = fm.points.items[j];
            if (!options.compat(pi, pj)) continue;
            const value = switch (options.metric) {
                .distance => pi.dist2(pj),
                .overlap => (try fm.featFeatScore(pi, pj, false)) * (-1 * pj.weight),
                .no_merge => unreachable,
            };
            if (value < benchmark) {
                dists[i * n + j] = value;
                dists[j * n + i] = value;
            }
        }
    }
    return dists;
}

/// `MergeFeatPoints`: merges mutually nearest points. Returns whether any
/// were merged.
pub fn mergeFeatPoints(allocator: Allocator, fm: *FeatMap, options: MergeOptions) Error!bool {
    if (options.metric == .no_merge) return false;
    const n = fm.points.items.len;
    const dists = try featFeatDistMatrix(allocator, fm, options);
    defer allocator.free(dists);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // As RDKit's, these lists are never pruned after a merge: its
    // `nbrList.remove(fi)` looks for an int in a list of tuples.
    const orders = try a.alloc([]Near, n);
    for (0..n) |i| {
        var list: std.ArrayList(Near) = .empty;
        for (0..n) |j| {
            const d = dists[i * n + j];
            // As in RDKit: for the distance metric `d` is a squared
            // distance (below `tol^2` already), compared here with `tol`
            // itself, so points merge only when `dist^2 < tol` too.
            if (d < options.tol) try list.append(a, .{ .dist = d, .idx = j });
        }
        std.mem.sort(Near, list.items, {}, Near.lessThan);
        orders[i] = list.items;
    }
    var in_play: std.ArrayList(usize) = .empty;
    for (0..n) |i| try in_play.append(a, i);
    var to_remove: std.ArrayList(usize) = .empty;
    var result = false;

    while (in_play.items.len > 0) {
        const copy = try a.dupe(usize, in_play.items);
        var merge_them = false;
        var fi: usize = 0;
        var nbr: usize = 0;
        for (copy) |cand| {
            fi = cand;
            merge_them = false;
            if (orders[fi].len == 0) {
                removeValue(&in_play, fi);
                continue;
            }
            const first = orders[fi][0];
            nbr = first.idx;
            if (!contains(in_play.items, nbr)) continue;
            if (orders[nbr][0].idx == fi) {
                merge_them = true;
            } else if (feq(orders[nbr][0].dist, first.dist)) {
                for (orders[nbr][1..]) |nj| {
                    if (feq(first.dist, nj.dist)) {
                        if (nj.idx == fi) {
                            merge_them = true;
                            break;
                        }
                    } else break;
                }
            }
            if (merge_them) break;
        }
        if (!merge_them) break;
        result = true;
        const fi_pt = &fm.points.items[fi];
        const nb = fm.points.items[nbr];
        var new_pos: Coord = undefined;
        var new_weight: f64 = undefined;
        switch (options.method) {
            .weighted_average => {
                const tw = fi_pt.weight + nb.weight;
                for (0..3) |k| new_pos[k] = (fi_pt.pos[k] * fi_pt.weight + nb.pos[k] * nb.weight) / tw;
                new_weight = tw / 2;
            },
            .average => {
                for (0..3) |k| new_pos[k] = (fi_pt.pos[k] + nb.pos[k]) / 2;
                new_weight = (fi_pt.weight + nb.weight) / 2;
            },
            .use_larger => {
                if (fi_pt.weight > nb.weight) {
                    new_pos = fi_pt.pos;
                    new_weight = fi_pt.weight;
                } else {
                    new_pos = nb.pos;
                    new_weight = nb.weight;
                }
            },
        }
        fi_pt.pos = new_pos;
        fi_pt.weight = new_weight;
        try to_remove.append(a, nbr);
        removeValue(&in_play, fi);
        removeValue(&in_play, nbr);
    }
    std.mem.sort(usize, to_remove.items, {}, std.sort.asc(usize));
    for (to_remove.items, 0..) |idx, k| fm.dropFeature(idx - k);
    return result;
}

fn contains(items: []const usize, v: usize) bool {
    return std.mem.indexOfScalar(usize, items, v) != null;
}

fn removeValue(list: *std.ArrayList(usize), v: usize) void {
    if (std.mem.indexOfScalar(usize, list.items, v)) |i| _ = list.orderedRemove(i);
}

/// `CombineFeatMaps`: a new map with the parameters of `fm1` and the points
/// of both, merged as `options` say.
pub fn combineFeatMaps(allocator: Allocator, fm1: *const FeatMap, fm2: *const FeatMap, options: MergeOptions) Error!FeatMap {
    var res = FeatMap.init(allocator);
    errdefer res.deinit();
    var it = fm1.params.iterator();
    while (it.next()) |e| try res.setParams(e.key_ptr.*, e.value_ptr.*);
    for (fm1.points.items) |p| try res.addPoint(p);
    for (fm2.points.items) |p| try res.addPoint(p);
    if (options.metric != .no_merge) _ = try mergeFeatPoints(allocator, &res, options);
    return res;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

fn pt(family: []const u8, x: f64, y: f64, z: f64, w: f64) Point {
    return .{ .family = family, .pos = .{ x, y, z }, .weight = w };
}

test "scoring profiles" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("Donor", .{ .radius = 2.0, .width = 1.0, .profile = .gaussian });
    try fm.setParams("Aromatic", .{ .radius = 3.0, .width = 2.0, .profile = .triangle });
    try fm.setParams("Acceptor", .{ .radius = 1.0, .profile = .box });
    try fm.addPoint(pt("Donor", 0, 0, 0, 2.0));
    try fm.addPoint(pt("Aromatic", 0, 0, 0, 1.0));
    try fm.addPoint(pt("Acceptor", 0, 0, 0, 3.0));
    const probe = [_]Point{ pt("Donor", 1, 0, 0, 0), pt("Aromatic", 1, 0, 0, 0), pt("Acceptor", 0.5, 0, 0, 0), pt("Acceptor", 1.5, 0, 0, 0) };
    var r = try fm.scoreFeats(testing.allocator, &probe);
    defer r.deinit();
    try testing.expectApproxEqAbs(2.0 * libm.exp(-1.0), r.feat_scores[0], 1e-12);
    try testing.expectApproxEqAbs(0.5, r.feat_scores[1], 1e-12);
    try testing.expectEqual(@as(f64, 3.0), r.feat_scores[2]);
    try testing.expectEqual(@as(f64, 0.0), r.feat_scores[3]);
    try testing.expectApproxEqAbs(2.0 * libm.exp(-1.0) + 0.5 + 3.0, r.total, 1e-12);
    try testing.expectEqual(@as(usize, 1), r.feat_to_map[0].len);
    try testing.expectError(error.UnknownFamily, fm.addPoint(pt("Hydrophobe", 0, 0, 0, 1)));
}

test "score modes" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("Donor", .{ .radius = 4.0, .width = 1.0 });
    try fm.addPoint(pt("Donor", 0, 0, 0, 1.0));
    try fm.addPoint(pt("Donor", 2, 0, 0, 1.0));
    const probe = [_]Point{pt("Donor", 1.5, 0, 0, 0)};
    const e_near = libm.exp(-0.25);
    const e_far = libm.exp(-2.25);
    fm.score_mode = .all;
    {
        var r = try fm.scoreFeats(testing.allocator, &probe);
        defer r.deinit();
        try testing.expectApproxEqAbs(e_near + e_far, r.total, 1e-12);
        try testing.expectEqual(@as(usize, 2), r.feat_to_map[0].len);
    }
    fm.score_mode = .best;
    {
        var r = try fm.scoreFeats(testing.allocator, &probe);
        defer r.deinit();
        try testing.expectApproxEqAbs(e_near, r.total, 1e-12);
        try testing.expectEqual(@as(usize, 1), r.feat_to_map[0][0]);
        try testing.expectApproxEqAbs(e_near, r.map_scores[1], 1e-12);
    }
    fm.score_mode = .closest;
    {
        var r = try fm.scoreFeats(testing.allocator, &probe);
        defer r.deinit();
        try testing.expectApproxEqAbs(e_near, r.total, 1e-12);
    }
}

test "directions" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("Aromatic", .{ .profile = .box });
    var p = pt("Aromatic", 0, 0, 0, 1.0);
    p.dirs = &.{.{ 0, 0, 1 }};
    try fm.addPoint(p);
    var q = pt("Aromatic", 0, 0, 0, 0);
    q.dirs = &.{.{ 0, 0, -1 }};
    fm.dir_score_mode = .dot_full_range;
    {
        var r = try fm.scoreFeats(testing.allocator, &.{q});
        defer r.deinit();
        try testing.expectApproxEqAbs(-1.0, r.total, 1e-12);
    }
    fm.dir_score_mode = .dot_pos_range;
    {
        var r = try fm.scoreFeats(testing.allocator, &.{q});
        defer r.deinit();
        try testing.expectApproxEqAbs(0.0, r.total, 1e-12);
    }
}

test "text format round trip" {
    const text =
        \\# a comment
        \\ScoreMode=Best
        \\DirScoreMode=DotPosRange
        \\BeginParams
        \\  family=Aromatic radius=2.5 width=1.0 profile=Triangle
        \\  family=Acceptor radius=1.5
        \\EndParams
        \\BeginPoints
        \\  family=Acceptor pos=(1.0, 0.0, 5.0) weight=1.25 dir=(1, 1, 0)
        \\  family=Aromatic pos=(0.0,1.0,0.0) weight=2.0 dir=(0,0,1) dir=(0,0,-1)
        \\EndPoints
    ;
    var fm = try parse(testing.allocator, text, null);
    defer fm.deinit();
    try testing.expectEqual(ScoreMode.best, fm.score_mode);
    try testing.expectEqual(DirScoreMode.dot_pos_range, fm.dir_score_mode);
    try testing.expectEqual(@as(usize, 2), fm.points.items.len);
    try testing.expectEqual(@as(usize, 2), fm.points.items[1].dirs.len);
    try testing.expectEqual(Profile.triangle, fm.params.get("Aromatic").?.profile);
    try testing.expectEqual(@as(f64, 1.5), fm.params.get("Acceptor").?.radius);

    var buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try write(&fm, &buf.writer);
    var fm2 = try parse(testing.allocator, buf.written(), null);
    defer fm2.deinit();
    var buf2: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf2.deinit();
    try write(&fm2, &buf2.writer);
    try testing.expectEqualStrings(buf.written(), buf2.written());
}

test "a map with more than 64 families is written whole" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    var name: [8]u8 = undefined;
    for (0..100) |i| {
        const family = try std.fmt.bufPrint(&name, "F{d:0>3}", .{(i * 37) % 100});
        try fm.setParams(family, .{ .radius = 2.0 });
    }
    for (0..100) |i| {
        const family = try std.fmt.bufPrint(&name, "F{d:0>3}", .{i});
        try fm.addPoint(.{ .family = family, .pos = .{ 0, 0, 0 } });
    }
    var buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try write(&fm, &buf.writer);
    try testing.expect(std.mem.indexOf(u8, buf.written(), "  family=F000 radius=2 width=1 profile=Gaussian\n  family=F001 ") != null);
    var back = try parse(testing.allocator, buf.written(), null);
    defer back.deinit();
    try testing.expectEqual(@as(u32, 100), back.params.count());
    try testing.expectEqual(@as(usize, 100), back.points.items.len);
}

fn scoreOrOutOfMemory(allocator: Allocator, fm: *const FeatMap, probe: []const Point) !void {
    var r = try fm.scoreFeats(allocator, probe);
    r.deinit();
}

test "scoring frees everything when memory runs out" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("A", .{});
    try fm.addPoint(pt("A", 0, 0, 0, 1));
    const probe = [_]Point{ pt("A", 0.1, 0, 0, 1), pt("A", 0.2, 0, 0, 1) };
    try testing.checkAllAllocationFailures(testing.allocator, scoreOrOutOfMemory, .{ &fm, @as([]const Point, &probe) });
}

test "parse errors" {
    var diag: ParseDiagnostic = .{};
    try testing.expectError(error.InvalidFeatMap, parse(testing.allocator, "Bogus\n", &diag));
    try testing.expectError(error.InvalidFeatMap, parse(testing.allocator, "ScoreMode=Nope\n", &diag));
    try testing.expectError(error.InvalidFeatMap, parse(testing.allocator, "BeginParams\nfamily=A radius=1\n", &diag));
    try testing.expectError(error.InvalidFeatMap, parse(testing.allocator, "BeginPoints\nfamily=A pos=(1,2)\nEndPoints\n", &diag));
}

test "merge nearby points" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("Donor", .{});
    try fm.setParams("Acceptor", .{});
    try fm.addPoint(pt("Donor", 0, 0, 0, 1.0));
    try fm.addPoint(pt("Donor", 1, 0, 0, 3.0));
    try fm.addPoint(pt("Donor", 10, 0, 0, 1.0));
    try fm.addPoint(pt("Acceptor", 0.5, 0, 0, 1.0));
    const merged = try mergeFeatPoints(testing.allocator, &fm, .{ .metric = .distance, .tol = 1.5 });
    try testing.expect(merged);
    try testing.expectEqual(@as(usize, 3), fm.points.items.len);
    try testing.expectApproxEqAbs(0.75, fm.points.items[0].pos[0], 1e-12);
    try testing.expectApproxEqAbs(2.0, fm.points.items[0].weight, 1e-12);
}

test "distance tolerance is compared with the squared distance, as in RDKit" {
    var fm = FeatMap.init(testing.allocator);
    defer fm.deinit();
    try fm.setParams("Donor", .{});
    try fm.addPoint(pt("Donor", 0, 0, 0, 1.0));
    try fm.addPoint(pt("Donor", 2.7, 0, 0, 1.0));
    // 2.7^2 = 7.29: below tol^2 = 16 but not below tol = 4.
    try testing.expect(!try mergeFeatPoints(testing.allocator, &fm, .{ .metric = .distance, .tol = 4 }));
    try testing.expectEqual(@as(usize, 2), fm.points.items.len);
    try testing.expect(try mergeFeatPoints(testing.allocator, &fm, .{ .metric = .distance, .tol = 8 }));
    try testing.expectEqual(@as(usize, 1), fm.points.items.len);
}

test "combine maps" {
    var a = FeatMap.init(testing.allocator);
    defer a.deinit();
    try a.setParams("Donor", .{});
    try a.addPoint(pt("Donor", 0, 0, 0, 1));
    var b = FeatMap.init(testing.allocator);
    defer b.deinit();
    try b.addPoint(pt("Donor", 0.2, 0, 0, 1));
    var c = try combineFeatMaps(testing.allocator, &a, &b, .{});
    defer c.deinit();
    try testing.expectEqual(@as(usize, 2), c.points.items.len);
    var d = try combineFeatMaps(testing.allocator, &a, &b, .{ .metric = .distance, .tol = 1.0, .method = .average });
    defer d.deinit();
    try testing.expectEqual(@as(usize, 1), d.points.items.len);
    try testing.expectApproxEqAbs(0.1, d.points.items[0].pos[0], 1e-12);
}
