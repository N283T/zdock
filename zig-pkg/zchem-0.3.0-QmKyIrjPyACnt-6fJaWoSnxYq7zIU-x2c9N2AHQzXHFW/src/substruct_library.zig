//! An in-memory library of molecules for substructure search, in the spirit
//! of RDKit's `rdSubstructLibrary.SubstructLibrary`.
//!
//! Every molecule is kept in a compact form, chosen by `Holder` (zchem's
//! binary form from `serialize`, or canonical SMILES), next to its pattern
//! fingerprint (`fingerprint.pattern`) and an optional label. A search turns
//! the query into a screen, the bits every matching molecule must have, and
//! confirms the molecules whose fingerprints have them all with a real
//! substructure match, on the workers of a `parallel.Pool`.
//!
//! Hits come back in ascending index order, whatever the number of threads:
//! candidates are confirmed in index order in chunks, and a search with a
//! limit stops at the chunk that reaches it and keeps the first hits.
//!
//! The library can be written to a file and read back (`save`, `load`); the
//! file holds the stored molecules and fingerprints as they are, so loading
//! parses nothing. The format is little-endian and refused on a big-endian
//! host.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const parallel = @import("parallel.zig");
const query_mod = @import("query.zig");
const serialize = @import("serialize.zig");
const smiles_parser = @import("smiles_parser.zig");
const smiles_writer = @import("smiles_writer.zig");
const substructure = @import("substructure.zig");
const root = @import("root.zig");

const Mol = mol_mod.Mol;
const Query = query_mod.Query;

pub const magic = "ZCHEMSUB".*;
pub const version: u32 = 1;

/// How the molecules are stored.
pub const Holder = enum(u8) {
    /// zchem's compact binary form (`serialize`): reading a molecule back
    /// parses nothing.
    binary = 1,
    /// Canonical SMILES: smaller, and readable by anything.
    smiles = 2,
};

pub const Options = struct {
    holder: Holder = .binary,
    /// Bits of the pattern fingerprints.
    n_bits: u32 = fingerprint.pattern.default_size,
    /// How SMILES given to `addSmiles` are read.
    parse: root.ParseOptions = .{},
};

pub const Error = error{
    /// The file is not a substructure library, or is damaged.
    InvalidLibrary,
    /// Index out of range.
    NoSuchMolecule,
    /// The file was written on a host with the other byte order.
    UnsupportedByteOrder,
} || Allocator.Error;

pub const SearchOptions = struct {
    /// The most hits to return (the first in index order).
    max_results: usize = std.math.maxInt(usize),
    /// How the confirming match is done (chirality, ...).
    match: substructure.Options = .{ .max_matches = 1 },
};

/// A molecule to add by `addSmilesBatch`.
pub const Item = struct {
    smiles: []const u8,
    label: []const u8 = "",
};

pub const Library = struct {
    gpa: Allocator,
    holder: Holder,
    n_bits: u32,
    parse: root.ParseOptions,
    generator: fingerprint.pattern.Generator,
    /// Stored molecules, one after the other; `offsets[i]..offsets[i + 1]`.
    data: std.ArrayList(u8) = .empty,
    offsets: std.ArrayList(u64) = .empty,
    /// Labels likewise.
    label_data: std.ArrayList(u8) = .empty,
    label_offsets: std.ArrayList(u64) = .empty,
    /// Pattern fingerprints, `words` per molecule.
    fps: std.ArrayList(u64) = .empty,

    pub fn init(gpa: Allocator, options: Options) Allocator.Error!Library {
        var lib: Library = .{
            .gpa = gpa,
            .holder = options.holder,
            .n_bits = options.n_bits,
            .parse = options.parse,
            .generator = try .init(gpa),
        };
        errdefer lib.generator.deinit();
        try lib.offsets.append(gpa, 0);
        errdefer lib.offsets.deinit(gpa);
        try lib.label_offsets.append(gpa, 0);
        return lib;
    }

    pub fn deinit(self: *Library) void {
        self.generator.deinit();
        self.data.deinit(self.gpa);
        self.offsets.deinit(self.gpa);
        self.label_data.deinit(self.gpa);
        self.label_offsets.deinit(self.gpa);
        self.fps.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn count(self: *const Library) usize {
        return self.offsets.items.len - 1;
    }

    fn words(self: *const Library) usize {
        return fingerprint.wordCount(self.n_bits);
    }

    fn fingerprintAt(self: *const Library, i: usize) []const u64 {
        const w = self.words();
        return self.fps.items[i * w ..][0..w];
    }

    /// The label of molecule `i` ("" when it has none).
    pub fn label(self: *const Library, i: usize) []const u8 {
        return self.label_data.items[self.label_offsets.items[i]..self.label_offsets.items[i + 1]];
    }

    /// The text or bytes molecule `i` is stored as.
    pub fn stored(self: *const Library, i: usize) []const u8 {
        return self.data.items[self.offsets.items[i]..self.offsets.items[i + 1]];
    }

    /// The molecule as a new `Mol` owned by `allocator`.
    pub fn getMol(self: *const Library, allocator: Allocator, i: usize) Error!Mol {
        if (i >= self.count()) return error.NoSuchMolecule;
        return self.readStored(allocator, self.stored(i)) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidLibrary,
        };
    }

    fn readStored(self: *const Library, allocator: Allocator, bytes: []const u8) !Mol {
        return switch (self.holder) {
            .binary => serialize.read(allocator, bytes),
            .smiles => root.parseSmiles(allocator, bytes, self.parse),
        };
    }

    /// The stored form and fingerprint of a molecule, into `bytes` and `fp`.
    fn encode(self: *const Library, allocator: Allocator, mol: *Mol, bytes: *std.ArrayList(u8), fp: []u64) Allocator.Error!void {
        try self.generator.bits(allocator, mol, self.n_bits, fp);
        switch (self.holder) {
            .binary => try serialize.writeTo(allocator, bytes, mol),
            .smiles => {
                const text = try smiles_writer.write(allocator, mol, .{});
                defer allocator.free(text);
                try bytes.appendSlice(allocator, text);
            },
        }
    }

    fn append(self: *Library, bytes: []const u8, label_text: []const u8, fp: []const u64) Allocator.Error!void {
        const gpa = self.gpa;
        try self.data.ensureUnusedCapacity(gpa, bytes.len);
        try self.offsets.ensureUnusedCapacity(gpa, 1);
        try self.label_data.ensureUnusedCapacity(gpa, label_text.len);
        try self.label_offsets.ensureUnusedCapacity(gpa, 1);
        try self.fps.ensureUnusedCapacity(gpa, fp.len);
        self.data.appendSliceAssumeCapacity(bytes);
        self.offsets.appendAssumeCapacity(self.data.items.len);
        self.label_data.appendSliceAssumeCapacity(label_text);
        self.label_offsets.appendAssumeCapacity(self.label_data.items.len);
        self.fps.appendSliceAssumeCapacity(fp);
    }

    /// Adds a molecule and returns its index.
    pub fn addMol(self: *Library, mol: *Mol, label_text: []const u8) Allocator.Error!usize {
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var bytes: std.ArrayList(u8) = .empty;
        const fp = try a.alloc(u64, self.words());
        try self.encode(a, mol, &bytes, fp);
        try self.append(bytes.items, label_text, fp);
        return self.count() - 1;
    }

    /// Reads a SMILES and adds it. The index of the molecule, or the parse
    /// error.
    pub fn addSmiles(self: *Library, smiles: []const u8, label_text: []const u8) (root.ParseError || Allocator.Error)!usize {
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        var mol = try root.parseSmiles(arena.allocator(), smiles, self.parse);
        return self.addMol(&mol, label_text);
    }

    /// What a worker made of one `Item`.
    const Prepared = struct {
        ok: bool = false,
        bytes: []const u8 = "",
        fp: []u64 = &.{},
    };

    /// Adds the molecules of `items` that can be read, in order, parsing and
    /// fingerprinting them on the pool's workers. The indices (into `items`)
    /// of the ones that cannot be read are appended to `failed`; the others
    /// get consecutive library indices in item order, so the result is the
    /// same for any number of threads.
    pub fn addSmilesBatch(self: *Library, pool: *parallel.Pool, items: []const Item, failed: *std.ArrayList(usize)) Allocator.Error!void {
        const gpa = self.gpa;
        const w = self.words();
        const prepared = try gpa.alloc(Prepared, items.len);
        defer gpa.free(prepared);
        @memset(prepared, .{});
        const fp_all = try gpa.alloc(u64, items.len * w);
        defer gpa.free(fp_all);
        const oom = try gpa.alloc(bool, pool.threadCount());
        defer gpa.free(oom);
        @memset(oom, false);

        const Job = struct {
            lib: *const Library,
            items: []const Item,
            prepared: []Prepared,
            fp_all: []u64,
            w: usize,
            oom: []bool,

            fn run(job: *const @This(), worker: *parallel.Worker, i: usize) void {
                const scratch = worker.scratch();
                var mol = root.parseSmiles(scratch, job.items[i].smiles, job.lib.parse) catch |err| {
                    if (err == error.OutOfMemory) job.oom[worker.id] = true;
                    return;
                };
                var bytes: std.ArrayList(u8) = .empty;
                const fp = job.fp_all[i * job.w ..][0..job.w];
                job.lib.encode(scratch, &mol, &bytes, fp) catch {
                    job.oom[worker.id] = true;
                    return;
                };
                // The stored form outlives the item's scratch memory.
                const kept = worker.allocator().dupe(u8, bytes.items) catch {
                    job.oom[worker.id] = true;
                    return;
                };
                job.prepared[i] = .{ .ok = true, .bytes = kept, .fp = fp };
            }
        };
        const job: Job = .{ .lib = self, .items = items, .prepared = prepared, .fp_all = fp_all, .w = w, .oom = oom };
        pool.forEach(items.len, .{}, &job, Job.run);
        defer pool.reset();
        for (oom) |o| if (o) return error.OutOfMemory;
        for (prepared, items, 0..) |p, item, i| {
            if (!p.ok) {
                try failed.append(gpa, i);
                continue;
            }
            try self.append(p.bytes, item.label, p.fp);
        }
    }

    // -----------------------------------------------------------------
    // Search

    /// Indices of the molecules whose fingerprints have every bit of the
    /// query's screen, ascending.
    fn candidates(self: *const Library, gpa: Allocator, query: *const Query) Allocator.Error![]u32 {
        const screen = try gpa.alloc(u64, self.words());
        defer gpa.free(screen);
        try fingerprint.pattern.QueryScreen.bits(&self.generator, gpa, query, self.n_bits, screen, null);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        for (0..self.count()) |i| {
            if (fingerprint.pattern.isSubset(screen, self.fingerprintAt(i))) try out.append(gpa, @intCast(i));
        }
        return out.toOwnedSlice(gpa);
    }

    const MatchJob = struct {
        lib: *const Library,
        query: *const Query,
        options: substructure.Options,
        candidates: []const u32,
        matched: []bool,
        failed: []bool,

        fn run(job: *const @This(), worker: *parallel.Worker, i: usize) void {
            job.matched[i] = false;
            var mol = job.lib.readStored(worker.scratch(), job.lib.stored(job.candidates[i])) catch |err| {
                if (err == error.OutOfMemory) job.failed[worker.id] = true;
                return;
            };
            job.matched[i] = substructure.hasMatch(worker.scratch(), &mol, job.query, job.options) catch {
                job.failed[worker.id] = true;
                return;
            };
        }
    };

    /// Indices (ascending) of the molecules that contain `query`, at most
    /// `options.max_results`, found on the pool's workers. The caller owns
    /// the slice. A stored molecule that cannot be read counts as no match.
    pub fn getMatches(self: *const Library, gpa: Allocator, pool: *parallel.Pool, query: *const Query, options: SearchOptions) Allocator.Error![]u32 {
        const cands = try self.candidates(gpa, query);
        defer gpa.free(cands);
        var hits: std.ArrayList(u32) = .empty;
        errdefer hits.deinit(gpa);
        if (options.max_results == 0 or cands.len == 0) return hits.toOwnedSlice(gpa);

        const threads = pool.threadCount();
        const chunk_len: usize = if (options.max_results == std.math.maxInt(usize))
            @max(1024, threads * 64)
        else
            std.math.clamp(options.max_results *| 2, threads * 4, @max(1024, threads * 64));
        const matched = try gpa.alloc(bool, chunk_len);
        defer gpa.free(matched);
        const failed = try gpa.alloc(bool, threads);
        defer gpa.free(failed);

        var start: usize = 0;
        while (start < cands.len and hits.items.len < options.max_results) {
            const chunk = cands[start..@min(cands.len, start + chunk_len)];
            start += chunk.len;
            @memset(failed, false);
            const job: MatchJob = .{
                .lib = self,
                .query = query,
                .options = options.match,
                .candidates = chunk,
                .matched = matched[0..chunk.len],
                .failed = failed,
            };
            pool.forEach(chunk.len, .{}, &job, MatchJob.run);
            for (failed) |f| if (f) return error.OutOfMemory;
            for (chunk, matched[0..chunk.len]) |c, hit| {
                if (hit and hits.items.len < options.max_results) try hits.append(gpa, c);
            }
        }
        return hits.toOwnedSlice(gpa);
    }

    /// The number of molecules that contain `query`.
    pub fn countMatches(self: *const Library, gpa: Allocator, pool: *parallel.Pool, query: *const Query, options: SearchOptions) Allocator.Error!usize {
        const hits = try self.getMatches(gpa, pool, query, options);
        defer gpa.free(hits);
        return hits.len;
    }

    /// Whether any molecule contains `query`.
    pub fn hasMatch(self: *const Library, gpa: Allocator, pool: *parallel.Pool, query: *const Query, options: SearchOptions) Allocator.Error!bool {
        var o = options;
        o.max_results = 1;
        const hits = try self.getMatches(gpa, pool, query, o);
        defer gpa.free(hits);
        return hits.len != 0;
    }

    // -----------------------------------------------------------------
    // Files

    const header_size = 64;

    /// The file's bytes, owned by `allocator`.
    pub fn toBytes(self: *const Library, allocator: Allocator) Error![]u8 {
        if (builtin.cpu.arch.endian() != .little) return error.UnsupportedByteOrder;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        const n = self.count();
        try out.ensureTotalCapacity(allocator, header_size + 8 * (self.offsets.items.len + self.label_offsets.items.len + self.fps.items.len) + self.data.items.len + self.label_data.items.len);
        out.appendSliceAssumeCapacity(&magic);
        const putInt = struct {
            fn run(list: *std.ArrayList(u8), comptime T: type, v: T) void {
                list.appendSliceAssumeCapacity(std.mem.asBytes(&v));
            }
        }.run;
        putInt(&out, u32, version);
        putInt(&out, u8, @backingInt(self.holder));
        putInt(&out, u8, @backingInt(self.parse.smiles_dialect));
        putInt(&out, u16, 0);
        putInt(&out, u32, self.n_bits);
        putInt(&out, u32, 0);
        putInt(&out, u64, n);
        putInt(&out, u64, self.data.items.len);
        putInt(&out, u64, self.label_data.items.len);
        while (out.items.len < header_size) out.appendAssumeCapacity(0);
        out.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.offsets.items));
        out.appendSliceAssumeCapacity(self.data.items);
        out.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.label_offsets.items));
        out.appendSliceAssumeCapacity(self.label_data.items);
        out.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.fps.items));
        return out.toOwnedSlice(allocator);
    }

    /// A library from the bytes `toBytes` made. The library copies what it
    /// needs; `bytes` is not kept.
    pub fn fromBytes(gpa: Allocator, bytes: []const u8) Error!Library {
        if (builtin.cpu.arch.endian() != .little) return error.UnsupportedByteOrder;
        if (bytes.len < header_size or !std.mem.eql(u8, bytes[0..8], &magic)) return error.InvalidLibrary;
        const rd = struct {
            fn int(b: []const u8, at: usize, comptime T: type) T {
                return std.mem.readInt(T, b[at..][0..@sizeOf(T)], .little);
            }
        };
        if (rd.int(bytes, 8, u32) != version) return error.InvalidLibrary;
        const holder = std.enums.fromInt(Holder, rd.int(bytes, 12, u8)) orelse return error.InvalidLibrary;
        const dialect = std.enums.fromInt(smiles_parser.Dialect, rd.int(bytes, 13, u8)) orelse return error.InvalidLibrary;
        const n_bits = rd.int(bytes, 16, u32);
        const n = std.math.cast(usize, rd.int(bytes, 24, u64)) orelse return error.InvalidLibrary;
        const data_len = std.math.cast(usize, rd.int(bytes, 32, u64)) orelse return error.InvalidLibrary;
        const label_len = std.math.cast(usize, rd.int(bytes, 40, u64)) orelse return error.InvalidLibrary;
        if (n_bits == 0 or n_bits > (1 << 24)) return error.InvalidLibrary;
        const w = fingerprint.wordCount(n_bits);

        // Sizes, checked so that the sums cannot overflow.
        const offsets_bytes = std.math.mul(usize, n + 1, 8) catch return error.InvalidLibrary;
        const fps_bytes = std.math.mul(usize, std.math.mul(usize, n, w) catch return error.InvalidLibrary, 8) catch return error.InvalidLibrary;
        var need: usize = header_size;
        for ([_]usize{ offsets_bytes, data_len, offsets_bytes, label_len, fps_bytes }) |part| {
            need = std.math.add(usize, need, part) catch return error.InvalidLibrary;
        }
        if (need != bytes.len) return error.InvalidLibrary;

        var lib = try Library.init(gpa, .{ .holder = holder, .n_bits = n_bits, .parse = .{ .smiles_dialect = dialect } });
        errdefer lib.deinit();
        var at: usize = header_size;
        const readU64s = struct {
            fn run(g: Allocator, list: *std.ArrayList(u64), b: []const u8, pos: usize, len: usize) Allocator.Error!void {
                list.clearRetainingCapacity();
                try list.resize(g, len);
                @memcpy(std.mem.sliceAsBytes(list.items), b[pos..][0 .. len * 8]);
            }
        }.run;
        try readU64s(gpa, &lib.offsets, bytes, at, n + 1);
        at += offsets_bytes;
        try lib.data.appendSlice(gpa, bytes[at..][0..data_len]);
        at += data_len;
        try readU64s(gpa, &lib.label_offsets, bytes, at, n + 1);
        at += offsets_bytes;
        try lib.label_data.appendSlice(gpa, bytes[at..][0..label_len]);
        at += label_len;
        try readU64s(gpa, &lib.fps, bytes, at, n * w);

        // The offsets must be a non-decreasing walk through the data.
        if (lib.offsets.items[0] != 0 or lib.offsets.items[n] != data_len) return error.InvalidLibrary;
        if (lib.label_offsets.items[0] != 0 or lib.label_offsets.items[n] != label_len) return error.InvalidLibrary;
        for (0..n) |i| {
            if (lib.offsets.items[i] > lib.offsets.items[i + 1]) return error.InvalidLibrary;
            if (lib.label_offsets.items[i] > lib.label_offsets.items[i + 1]) return error.InvalidLibrary;
        }
        return lib;
    }

    pub fn save(self: *const Library, io: Io, dir: Io.Dir, path: []const u8) !void {
        const bytes = try self.toBytes(self.gpa);
        defer self.gpa.free(bytes);
        const file = try dir.createFile(io, path, .{});
        defer file.close(io);
        var buffer: [64 * 1024]u8 = undefined;
        var w = file.writer(io, &buffer);
        try w.interface.writeAll(bytes);
        try w.interface.flush();
    }

    pub fn load(gpa: Allocator, io: Io, dir: Io.Dir, path: []const u8) !Library {
        const bytes = try dir.readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(bytes);
        return fromBytes(gpa, bytes);
    }
};

// ---------------------------------------------------------------------
// Tests

const testing = std.testing;

const test_smiles = [_][]const u8{
    "c1ccccc1O",
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c1ccccc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "OC(=O)c1ccccc1O",
    "CCN(CC)CC",
    "c1ccc2ccccc2c1",
    "C[C@H](N)C(=O)O",
    "CCCCCCCCCC",
    "O",
    "Oc1ccc(O)cc1",
};

fn buildTest(holder: Holder, pool: *parallel.Pool) !Library {
    var lib = try Library.init(testing.allocator, .{ .holder = holder });
    errdefer lib.deinit();
    var items: [test_smiles.len + 1]Item = undefined;
    for (test_smiles, 0..) |s, i| items[i] = .{ .smiles = s, .label = s };
    items[test_smiles.len] = .{ .smiles = "not a smiles" };
    var failed: std.ArrayList(usize) = .empty;
    defer failed.deinit(testing.allocator);
    try lib.addSmilesBatch(pool, &items, &failed);
    try testing.expectEqualSlices(usize, &.{test_smiles.len}, failed.items);
    return lib;
}

fn hitsFor(lib: *const Library, pool: *parallel.Pool, smarts: []const u8, max: usize) ![]u32 {
    var q = try root.parseSmarts(testing.allocator, smarts, .{});
    defer q.deinit();
    return lib.getMatches(testing.allocator, pool, &q, .{ .max_results = max });
}

test "search matches a plain loop, for both holders and any thread count" {
    const patterns = [_][]const u8{ "c1ccccc1", "[OX2H]", "C(=O)O", "[#6]~[#7]", "[CX4]", "C#N", "[a;R2]" };
    var results: [2][patterns.len][]u32 = undefined;
    for ([_]usize{ 1, 4 }, 0..) |threads, t| {
        var pool = try parallel.Pool.init(std.heap.smp_allocator, testing.io, threads);
        defer pool.deinit();
        var lib = try buildTest(.binary, &pool);
        defer lib.deinit();
        var lib2 = try buildTest(.smiles, &pool);
        defer lib2.deinit();
        try testing.expectEqual(test_smiles.len, lib.count());
        for (patterns, 0..) |p, k| {
            var q = try root.parseSmarts(testing.allocator, p, .{});
            defer q.deinit();
            var plain: std.ArrayList(u32) = .empty;
            defer plain.deinit(testing.allocator);
            for (test_smiles, 0..) |s, i| {
                var m = try root.parseSmiles(testing.allocator, s, .{});
                defer m.deinit();
                if (try substructure.hasMatch(testing.allocator, &m, &q, .{ .max_matches = 1 })) try plain.append(testing.allocator, @intCast(i));
            }
            const a = try hitsFor(&lib, &pool, p, std.math.maxInt(usize));
            defer testing.allocator.free(a);
            const b = try hitsFor(&lib2, &pool, p, std.math.maxInt(usize));
            defer testing.allocator.free(b);
            try testing.expectEqualSlices(u32, plain.items, a);
            try testing.expectEqualSlices(u32, plain.items, b);
            if (t == 0) results[0][k] = try testing.allocator.dupe(u32, a) else {
                try testing.expectEqualSlices(u32, results[0][k], a);
                testing.allocator.free(results[0][k]);
            }
            // A limit keeps the first hits.
            const limited = try hitsFor(&lib, &pool, p, 2);
            defer testing.allocator.free(limited);
            try testing.expectEqualSlices(u32, plain.items[0..@min(2, plain.items.len)], limited);
            try testing.expectEqual(plain.items.len, try lib.countMatches(testing.allocator, &pool, &q, .{}));
            try testing.expectEqual(plain.items.len > 0, try lib.hasMatch(testing.allocator, &pool, &q, .{}));
        }
    }
}

test "save and load" {
    var pool = try parallel.Pool.init(std.heap.smp_allocator, testing.io, 2);
    defer pool.deinit();
    for ([_]Holder{ .binary, .smiles }) |holder| {
        var lib = try buildTest(holder, &pool);
        defer lib.deinit();
        const bytes = try lib.toBytes(testing.allocator);
        defer testing.allocator.free(bytes);
        var back = try Library.fromBytes(testing.allocator, bytes);
        defer back.deinit();
        try testing.expectEqual(lib.count(), back.count());
        try testing.expectEqualStrings("CCO", back.label(1));
        const a = try hitsFor(&lib, &pool, "c1ccccc1", std.math.maxInt(usize));
        defer testing.allocator.free(a);
        const b = try hitsFor(&back, &pool, "c1ccccc1", std.math.maxInt(usize));
        defer testing.allocator.free(b);
        try testing.expectEqualSlices(u32, a, b);
        // Damage is refused, not trusted.
        try testing.expectError(error.InvalidLibrary, Library.fromBytes(testing.allocator, bytes[0 .. bytes.len - 1]));
        var bad = try testing.allocator.dupe(u8, bytes);
        defer testing.allocator.free(bad);
        bad[3] ^= 0xff;
        try testing.expectError(error.InvalidLibrary, Library.fromBytes(testing.allocator, bad));
    }
}

test "addMol and getMol" {
    var lib = try Library.init(testing.allocator, .{});
    defer lib.deinit();
    var m = try root.parseSmiles(testing.allocator, "C[C@H](N)C(=O)O", .{});
    defer m.deinit();
    try testing.expectEqual(@as(usize, 0), try lib.addMol(&m, "ala"));
    try testing.expectEqual(@as(usize, 1), try lib.addSmiles("CCO", ""));
    var back = try lib.getMol(testing.allocator, 0);
    defer back.deinit();
    const text = try root.writeSmiles(testing.allocator, &back, .{});
    defer testing.allocator.free(text);
    const want = try root.writeSmiles(testing.allocator, &m, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualStrings(want, text);
    try testing.expectError(error.NoSuchMolecule, lib.getMol(testing.allocator, 2));
}

test "save and load through a file" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pool = try parallel.Pool.init(std.heap.smp_allocator, testing.io, 2);
    defer pool.deinit();
    var lib = try buildTest(.binary, &pool);
    defer lib.deinit();
    try lib.save(testing.io, tmp.dir, "lib.zsl");
    var back = try Library.load(testing.allocator, testing.io, tmp.dir, "lib.zsl");
    defer back.deinit();
    try testing.expectEqual(lib.count(), back.count());
    const hits = try hitsFor(&back, &pool, "[OX2H]", std.math.maxInt(usize));
    defer testing.allocator.free(hits);
    try testing.expect(hits.len > 0);
}
