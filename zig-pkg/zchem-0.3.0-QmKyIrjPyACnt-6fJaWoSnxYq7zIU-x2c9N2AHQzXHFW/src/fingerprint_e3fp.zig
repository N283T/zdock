//! E3FP, the extended three-dimensional fingerprint of a conformer (Axen et
//! al., J. Med. Chem. 60, 7393, 2017).
//!
//! This is an independent implementation written from the published
//! description of the method, made to give the same bits as the E3FP
//! package (`keiserlab/e3fp`, LGPL-3.0) for the same conformer and
//! parameters. No code of the package is used; see THIRD_PARTY_NOTICES.md.
//!
//! The method, as implemented here:
//!
//! * Only atoms heavier than hydrogen take part. With `exclude_floating`,
//!   atoms without any bond are left out unless the molecule has one heavy
//!   atom only.
//! * Level 0: every atom has the identifier of its invariants, hashed (the
//!   six Daylight invariants plus ring membership, or RDKit's Morgan
//!   invariants with `rdkit_invariants`).
//! * Level `n` (1, 2, ...): the shell of an atom holds the level `n - 1`
//!   shells of all other atoms within `n * radius_multiplier` angstroms
//!   (all of them, bonded or not, unless `include_disconnected` is off).
//!   Its identifier is the hash of the level, the atom's own identifier at
//!   level `n - 1` and, for every atom in the shell sorted, the bond code
//!   to the central atom (1, 2, 3, aromatic 4, 5 when not bonded), its
//!   previous identifier and, with `stereo`, a number for where it lies on
//!   the unit sphere around the central atom: a pole (+1 or -1), or one of
//!   four quadrants above or below the equator, 2 to 5 (negative below).
//!   The axis comes from the first neighbour whose bond code and
//!   identifier are unique (else one of exactly two equal neighbours, else
//!   the mean direction when it is long enough), the quadrants from the
//!   neighbour nearest to a right angle to it.
//! * A shell whose atoms (the substructure it covers) were covered before,
//!   by any shell of a lower level or a shell of the same level with a
//!   smaller (identifier, atom), is dropped. When no shell of a level
//!   survives, the run stops, as it does after `level` levels or when
//!   every shell covers every atom.
//! * The fingerprint is the identifiers of the shells kept, as unsigned
//!   32-bit numbers, folded by taking them modulo `bits`; counts add up.
//!
//! The identifiers are MurmurHash3 (x86, 32 bit, seed 0) of the numbers as
//! little-endian 64-bit integers.
//!
//! Differences: the molecule is used as given. Hydrogens that are atoms of
//! the graph (RDKit keeps those that fix a double bond, as in `[H]/N=C`)
//! are neighbours in the invariants and not hydrogens of the atom, as in the
//! package; E3FP reads SD files with hydrogens removed, and so does
//! `zchem fp`. The option to keep duplicate substructures is not
//! supported. Distances use the one conformer of the molecule.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const descriptors = @import("descriptors.zig");
const element = @import("element.zig");
const fingerprint = @import("fingerprint.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const Vec = [3]f64;

pub const Options = struct {
    /// Size of the folded fingerprint, a power of two up to 2^32. The
    /// package's default is the unfolded 2^32.
    bits: u64 = 1 << 32,
    /// Largest level; -1 runs until no new substructure is found.
    level: i32 = 5,
    radius_multiplier: f64 = 1.718,
    stereo: bool = true,
    include_disconnected: bool = true,
    /// Leave out atoms with no bonds (when there are other heavy atoms).
    exclude_floating: bool = true,
    /// Start from the invariants of RDKit's Morgan fingerprint.
    rdkit_invariants: bool = false,
};

pub const Error = error{ NoCoordinates, BadBits } || Allocator.Error;

const eps = 1e-12;
const y_precision = 0.1;
const z_precision = 0.01;
const polar_cone = std.math.pi / 36.0;
const two_pi = 2.0 * std.math.pi;

/// The fingerprint of the conformer in the molecule's coordinates, as the
/// folded identifiers with the number of shells that gave each.
pub fn counts(allocator: Allocator, mol: *Mol, options: Options) Error!fingerprint.CountFingerprint64 {
    if (options.bits == 0 or options.bits > (1 << 32) or (options.bits & (options.bits - 1)) != 0) return error.BadBits;
    const coords = mol.coords orelse return error.NoCoordinates;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // The atoms that take part.
    var atom_list: std.ArrayList(AtomIdx) = .empty;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num > 1) try atom_list.append(arena, @intCast(i));
    }
    if (options.exclude_floating and atom_list.items.len > 1) {
        var kept: usize = 0;
        for (atom_list.items) |a| {
            if (mol.degree(a) > 0) {
                atom_list.items[kept] = a;
                kept += 1;
            }
        }
        atom_list.shrinkRetainingCapacity(kept);
    }
    const atoms = atom_list.items;
    const n = atoms.len;
    var codes: std.ArrayList(u64) = .empty;
    defer codes.deinit(allocator);
    if (n == 0) return fingerprint.CountFingerprint64.fromCodes(allocator, codes.items);

    const dist = try arena.alloc(f64, n * n);
    for (0..n) |i| for (0..n) |j| {
        const p = coords[atoms[i]];
        const q = coords[atoms[j]];
        const dx = p[0] - q[0];
        const dy = p[1] - q[1];
        const dz = p[2] - q[2];
        dist[i * n + j] = @sqrt(dx * dx + dy * dy + dz * dz);
    };
    // Bond codes between atoms of the molecule; 5 for no bond.
    const conn = try arena.alloc(u8, n * n);
    @memset(conn, 5);
    for (mol.bonds.items) |b| {
        const i = positionOf(atoms, b.begin) orelse continue;
        const j = positionOf(atoms, b.end) orelse continue;
        const code: u8 = if (b.is_aromatic) 4 else switch (b.order) {
            .single => 1,
            .double => 2,
            .triple => 3,
            else => 5,
        };
        conn[i * n + j] = code;
        conn[j * n + i] = code;
    }

    // Level 0.
    const words = (n + 63) / 64;
    var ident = try arena.alloc(i64, n);
    var next_ident = try arena.alloc(i64, n);
    var sub = try arena.alloc(u64, n * words);
    var next_sub = try arena.alloc(u64, n * words);
    @memset(sub, 0);
    const ring_info = try mol.ringInfo();
    for (atoms, 0..) |a, i| {
        ident[i] = initialIdentifier(mol, a, ring_info.isAtomInRing(a), options.rdkit_invariants);
        sub[i * words + i / 64] |= @as(u64, 1) << @intCast(i % 64);
    }
    var past: std.HashMapUnmanaged([]const u64, void, WordsContext, 80) = .empty;
    for (0..n) |i| try past.put(arena, try arena.dupe(u64, sub[i * words ..][0..words]), {});
    for (ident) |id| try codes.append(allocator, unsigned(id));

    const order = try arena.alloc(u32, n);
    const members = try arena.alloc(Member, n);
    const vectors = try arena.alloc(Vec, n);
    const indicators = try arena.alloc(i64, n);
    var key: std.ArrayList(i64) = .empty;
    const scratch = try Scratch.init(arena, n);

    var level: u32 = 1;
    while (true) : (level += 1) {
        if (options.level != -1 and level - 1 >= options.level) break;
        // Every shell of the last level covers every atom: nothing new.
        var all_full = true;
        for (0..n) |i| {
            if (popcount(sub[i * words ..][0..words]) != n) {
                all_full = false;
                break;
            }
        }
        if (all_full) break;

        const radius = @as(f64, @floatFromInt(level)) * options.radius_multiplier;
        for (0..n) |a| {
            var m: usize = 0;
            for (0..n) |b| {
                if (b == a or dist[a * n + b] > radius) continue;
                if (!options.include_disconnected and conn[a * n + b] == 5) continue;
                members[m] = .{ .pos = @intCast(b), .conn = conn[a * n + b], .ident = ident[b] };
                m += 1;
            }
            const list = members[0..m];
            std.sort.insertion(Member, list, {}, Member.lessThanKey);
            if (options.stereo) {
                const c = coords[atoms[a]];
                for (list, vectors[0..m]) |member, *v| {
                    const p = coords[atoms[member.pos]];
                    v.* = .{ p[0] - c[0], p[1] - c[1], p[2] - c[2] };
                }
                stereoIndicators(scratch, list, vectors[0..m], indicators[0..m]);
                for (list, indicators[0..m]) |*member, s| member.stereo = s;
                std.sort.insertion(Member, list, {}, Member.lessThan);
            }
            key.clearRetainingCapacity();
            try key.append(arena, level);
            try key.append(arena, ident[a]);
            for (list) |member| {
                try key.append(arena, member.conn);
                try key.append(arena, member.ident);
                if (options.stereo) try key.append(arena, member.stereo);
            }
            next_ident[a] = hash(key.items);
            const out = next_sub[a * words ..][0..words];
            @memset(out, 0);
            out[a / 64] |= @as(u64, 1) << @intCast(a % 64);
            for (list) |member| {
                const from = sub[member.pos * words ..][0..words];
                for (out, from) |*o, f| o.* |= f;
            }
        }

        // Keep the shells with a substructure not seen before, in the order
        // of identifier and atom.
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.sort.insertion(u32, order, next_ident, struct {
            fn lessThan(ids: []const i64, x: u32, y: u32) bool {
                if (ids[x] != ids[y]) return ids[x] < ids[y];
                return x < y;
            }
        }.lessThan);
        var accepted: usize = 0;
        for (order) |a| {
            const text = next_sub[a * words ..][0..words];
            const entry = try past.getOrPut(arena, text);
            if (entry.found_existing) continue;
            // Persist the key: `text` lives in a buffer that is reused.
            entry.key_ptr.* = try arena.dupe(u64, text);
            try codes.append(allocator, unsigned(next_ident[a]));
            accepted += 1;
        }
        if (accepted == 0) break;
        std.mem.swap([]i64, &ident, &next_ident);
        std.mem.swap([]u64, &sub, &next_sub);
    }

    for (codes.items) |*c| c.* = c.* % options.bits;
    return fingerprint.CountFingerprint64.fromCodes(allocator, codes.items);
}

/// The bits of the fingerprint: the folded identifiers, each once.
pub fn bitList(allocator: Allocator, mol: *Mol, options: Options) Error![]u64 {
    var fp = try counts(allocator, mol, options);
    defer fp.deinit();
    const out = try allocator.alloc(u64, fp.items.len);
    for (out, fp.items) |*o, item| o.* = item.code;
    return out;
}

fn positionOf(atoms: []const AtomIdx, atom: AtomIdx) ?usize {
    return std.mem.indexOfScalar(AtomIdx, atoms, atom);
}

fn unsigned(id: i64) u64 {
    return @as(u32, @truncate(@as(u64, @bitCast(id))));
}

fn popcount(words: []const u64) usize {
    var total: usize = 0;
    for (words) |w| total += @popCount(w);
    return total;
}

const WordsContext = struct {
    pub fn hash(_: WordsContext, key: []const u64) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
    }
    pub fn eql(_: WordsContext, a: []const u64, b: []const u64) bool {
        return std.mem.eql(u64, a, b);
    }
};

/// MurmurHash3 (x86, 32 bit, seed 0) of the numbers as 64-bit integers; the
/// result as a signed 32-bit number.
fn hash(values: []const i64) i64 {
    const h = std.hash.Murmur3_32.hashWithSeed(std.mem.sliceAsBytes(values), 0);
    return @as(i32, @bitCast(h));
}

/// The identifier of an atom at level 0.
fn initialIdentifier(mol: *const Mol, atom: AtomIdx, in_ring: bool, rdkit_invariants: bool) i64 {
    const a = mol.atoms.items[atom];
    // As in the package, hydrogens that are atoms of the graph are neighbours,
    // not hydrogens of the atom.
    const hs: i64 = a.totalHs();
    const degree: i64 = @as(i64, mol.degree(atom)) + a.totalHs();
    const mass = descriptors.atomMass(a);
    if (rdkit_invariants) {
        const delta: i64 = @intFromFloat(mass - element.atomicWeight(a.atomic_num));
        const inv = [6]i64{ a.atomic_num, degree, hs, a.formal_charge, delta, @intFromBool(in_ring) };
        return hash(&inv);
    }
    const implicit: i64 = if (a.implicit_hs > 0) a.implicit_hs else 0;
    const valence: i64 = @as(i64, a.explicit_valence) + implicit;
    const inv = [7]i64{
        degree - hs,
        valence - hs,
        a.atomic_num,
        @intFromFloat(mass),
        a.formal_charge,
        hs,
        @intFromBool(in_ring),
    };
    return hash(&inv);
}

/// An atom in a shell, as the identifier sees it.
const Member = struct {
    pos: u32,
    conn: i64,
    ident: i64,
    stereo: i64 = 0,

    fn lessThanKey(_: void, a: Member, b: Member) bool {
        if (a.conn != b.conn) return a.conn < b.conn;
        return a.ident < b.ident;
    }

    fn lessThan(_: void, a: Member, b: Member) bool {
        if (a.conn != b.conn) return a.conn < b.conn;
        if (a.ident != b.ident) return a.ident < b.ident;
        return a.stereo < b.stereo;
    }
};

// ---------------------------------------------------------------------------
// Where the neighbours lie around the central atom.

const Scratch = struct {
    long_angle: []f64,
    long_sign: []i64,
    angle: []f64,
    lat: []Vec,
    candidates: []Candidate,

    const Candidate = struct { bucket: i64, conn: i64, ident: i64, member: u32 };

    fn init(arena: Allocator, n: usize) Allocator.Error!Scratch {
        return .{
            .long_angle = try arena.alloc(f64, n),
            .long_sign = try arena.alloc(i64, n),
            .angle = try arena.alloc(f64, n),
            .lat = try arena.alloc(Vec, n),
            .candidates = try arena.alloc(Candidate, n),
        };
    }
};

fn dot(a: Vec, b: Vec) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn cross(a: Vec, b: Vec) Vec {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// The vector divided by its length, unless its squared length is below
/// the epsilon.
fn asUnit(v: Vec) Vec {
    const sq = dot(v, v);
    if (sq < eps) return v;
    const len = @sqrt(sq);
    return .{ v[0] / len, v[1] / len, v[2] / len };
}

fn isZero(v: Vec) bool {
    return v[0] == 0 and v[1] == 0 and v[2] == 0;
}

/// The angle between two vectors, 0 when `v` is the zero vector.
fn angleBetween(v: Vec, unit_ref: Vec) f64 {
    const u = asUnit(v);
    if (isZero(u)) return 0;
    return std.math.acos(std.math.clamp(dot(u, unit_ref), -1.0, 1.0));
}

fn signOrOne(x: f64) i64 {
    return if (x > 0) 1 else if (x < 0) -1 else 1;
}

/// `out[i]` for the member `i` of a shell (sorted by bond code and
/// identifier), `vectors` pointing from the central atom to the members.
fn stereoIndicators(s: Scratch, members: []const Member, vectors: []const Vec, out: []i64) void {
    const m = members.len;
    @memset(out, 0);
    if (m == 0) return;

    // The axis: the first member that no other equals in bond code and
    // identifier.
    var y_ind: ?usize = null;
    var y: Vec = undefined;
    for (0..m) |i| {
        const same_before = i > 0 and members[i - 1].conn == members[i].conn and members[i - 1].ident == members[i].ident;
        const same_after = i + 1 < m and members[i + 1].conn == members[i].conn and members[i + 1].ident == members[i].ident;
        if (!same_before and !same_after) {
            y_ind = i;
            break;
        }
    }
    if (y_ind) |i| {
        y = vectors[i];
    } else if (m == 2) {
        y_ind = 0;
        y = vectors[0];
    } else {
        y = .{ 0, 0, 0 };
        for (vectors) |v| for (0..3) |k| {
            y[k] += v[k];
        };
        for (&y) |*c| c.* /= @floatFromInt(m);
        if (@sqrt(dot(y, y)) < y_precision) return;
    }
    const unit_y = asUnit(y);

    // Angles from the equator and the side of it.
    for (0..m) |i| {
        var la = std.math.pi / 2.0 - angleBetween(vectors[i], unit_y);
        if (@abs(la) < eps) la = 0;
        s.long_sign[i] = signOrOne(la);
        s.long_angle[i] = @abs(la);
    }

    // The second axis: of the members that are not the axis and not on the
    // central atom, the one nearest to a right angle to it whose bond code
    // and distance class are unique.
    var count: usize = 0;
    for (0..m) |i| {
        if (y_ind != null and y_ind.? == i) continue;
        if (isZero(vectors[i])) continue;
        s.candidates[count] = .{
            .bucket = @intFromFloat(s.long_angle[i] / z_precision),
            .conn = members[i].conn,
            .ident = members[i].ident,
            .member = @intCast(i),
        };
        count += 1;
    }
    const candidates = s.candidates[0..count];
    std.sort.insertion(Scratch.Candidate, candidates, {}, struct {
        fn lessThan(_: void, a: Scratch.Candidate, b: Scratch.Candidate) bool {
            if (a.bucket != b.bucket) return a.bucket < b.bucket;
            if (a.conn != b.conn) return a.conn < b.conn;
            if (a.ident != b.ident) return a.ident < b.ident;
            return a.member < b.member;
        }
    }.lessThan);
    var z: ?Vec = null;
    for (candidates, 0..) |c, i| {
        const same_before = i > 0 and candidates[i - 1].bucket == c.bucket and candidates[i - 1].conn == c.conn;
        const same_after = i + 1 < count and candidates[i + 1].bucket == c.bucket and candidates[i + 1].conn == c.conn;
        if (!same_before and !same_after) {
            const v = vectors[c.member];
            const along = dot(v, unit_y);
            z = .{ v[0] - unit_y[0] * along, v[1] - unit_y[1] * along, v[2] - unit_y[2] * along };
            break;
        }
    }

    if (z) |zv| {
        const unit_z = asUnit(zv);
        for (0..m) |i| {
            const along = dot(vectors[i], unit_y);
            const lat: Vec = .{
                vectors[i][0] - unit_y[0] * along,
                vectors[i][1] - unit_y[1] * along,
                vectors[i][2] - unit_y[2] * along,
            };
            const u = asUnit(lat);
            var ang: f64 = 0;
            if (!isZero(u)) {
                ang = std.math.acos(std.math.clamp(dot(u, unit_z), -1.0, 1.0));
                const side = signOrOne(dot(y, cross(u, unit_z)));
                ang = @mod(@as(f64, @floatFromInt(side)) * ang + two_pi, two_pi);
            }
            if (y_ind != null and y_ind.? == i) ang = 0;
            const turned = @mod(ang + std.math.pi / 4.0, two_pi);
            const quadrant: i64 = 2 + @as(i64, @intFromFloat(turned * 4.0 / two_pi));
            out[i] = quadrant * s.long_sign[i];
        }
    }
    // Near the poles of the axis the sign is all there is.
    for (0..m) |i| {
        if (std.math.pi / 2.0 - s.long_angle[i] < polar_cone) out[i] = s.long_sign[i];
        if (isZero(vectors[i])) out[i] = 0;
    }
}

// ---------------------------------------------------------------------------

const testing = std.testing;

test "needs coordinates" {
    var m = try @import("root.zig").parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.NoCoordinates, counts(testing.allocator, &m, .{}));
}

fn expectBits(record_no: usize, options: Options, expected: []const u64) !void {
    var input = std.Io.Reader.fixed(@embedFile("testdata/conformers_3d.sdf"));
    var reader = @import("sdf.zig").Reader.init(testing.allocator, &input, .{ .remove_hs = true });
    defer reader.deinit();
    var n: usize = 0;
    while (try reader.next()) |rec| : (n += 1) {
        var record = rec;
        defer record.deinit();
        if (n != record_no) continue;
        const got = try bitList(testing.allocator, &record.mol, options);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u64, expected, got);
        return;
    }
    return error.TestUnexpectedResult;
}

// e3fp 1.2.7 (`fprints_from_mol`) on the conformers of the test file, read
// with hydrogens removed.
test "bits agree with E3FP" {
    try expectBits(0, .{}, &.{ 212742839, 999592716, 1510051188, 1758260225, 2427233723, 2479911905, 2553892988, 2837821065, 3015580601, 3288086954, 3366356848, 4072641186, 4214883319 });
    try expectBits(2, .{}, &.{ 229426853, 384486966, 569155906, 1340688140, 1361834910, 1439541318, 1510051188, 1905570980, 2353182153, 2453405156, 2600415596, 2738552880, 2879555154, 3065507078, 3288086954, 3654310210, 3892595593, 3947101849, 4022720107 });
}

test "folded bits agree with E3FP" {
    // fprints_from_mol(mol, {"bits": 1024, "level": 3}) of the first record.
    try expectBits(0, .{ .bits = 1024, .level = 3 }, &.{ 1, 124, 372, 426, 443, 649, 674, 695, 780, 880, 953, 993, 1015 });
}

test "folding needs a power of two" {
    var m = try @import("root.zig").parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.BadBits, counts(testing.allocator, &m, .{ .bits = 1000 }));
}
