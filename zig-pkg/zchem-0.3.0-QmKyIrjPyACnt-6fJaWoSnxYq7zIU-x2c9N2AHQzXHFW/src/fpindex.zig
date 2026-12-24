//! On-disk fingerprint index for similarity search over millions of
//! molecules, in the spirit of chemfp's FPB format and FPSim2: the
//! fingerprints are sorted by popcount, so a search only reads the popcount
//! bins that can reach the threshold (Swamidass and Baldi's bounds), and the
//! file is memory-mapped, so opening it reads nothing but the header and the
//! tables that are touched. `docs/fpindex.md` describes the format and the
//! algorithms.
//!
//! - `Spec` and `Generator`: the fingerprint an index holds (type and
//!   parameters, stored in the header) and how to compute it for a query.
//! - `build`: streams a SMILES file into an index file, fingerprints
//!   computed on a `parallel.Pool`, memory bounded by the per-entry
//!   metadata (about 30 bytes per molecule) whatever the file size.
//! - `Index`: an open index (`open` maps a file, `fromBytes` reads one in
//!   memory).
//! - `search`, `searchParallel`, `searchMany`: threshold and k-nearest
//!   searches by Tanimoto, Dice or Tversky similarity, with RDKit's
//!   formulas (`DataStructs`), so the scores are the doubles RDKit's
//!   `BulkTanimotoSimilarity` returns for the same fingerprints.
//! - `substructure`: for an index of pattern fingerprints, the entries that
//!   may contain a query (`fingerprint.pattern.QueryScreen`), confirmed by a
//!   substructure match on the stored SMILES.
//!
//! The format is little-endian; a big-endian host refuses to read or write
//! it.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const root = @import("root.zig");
const mol_mod = @import("mol.zig");
const fingerprint = @import("fingerprint.zig");
const parallel = @import("parallel.zig");
const query_mod = @import("query.zig");
const substructure_mod = @import("substructure.zig");
const cxsmiles = @import("cxsmiles.zig");
const smiles_parser = @import("smiles_parser.zig");

const Mol = mol_mod.Mol;

pub const magic = "ZCHEMFPI".*;
pub const version: u32 = 1;
/// Every section starts at a multiple of this.
pub const alignment = 64;

/// Fingerprint types an index can hold: RDKit's bit-vector fingerprints.
pub const Kind = enum(u8) {
    morgan = 1,
    rdkit = 2,
    pattern = 3,
    maccs = 4,
    atompair = 5,
    torsion = 6,
    layered = 7,
};

/// The fingerprint of an index: what `Generator` computes and the header
/// records.
pub const Spec = struct {
    kind: Kind = .morgan,
    n_bits: u32 = 2048,
    /// Morgan only.
    radius: u8 = 2,
    /// Morgan only: feature invariants (FCFP).
    features: bool = false,
    /// Morgan, atom pairs and torsions: `includeChirality`.
    chirality: bool = false,
    /// Atom pairs and torsions: count simulation (RDKit's default).
    count_simulation: bool = true,

    pub const max_bits = 1 << 16;
    pub const max_radius = 15;

    pub const Error = error{InvalidSpec};

    /// Checks that the parameters fit the type, and clears those that do
    /// not apply (the radius of anything but Morgan).
    pub fn normalized(spec: Spec) Error!Spec {
        var s = spec;
        if (s.kind != .morgan) s.radius = 0;
        if (s.kind == .maccs and s.n_bits != fingerprint.maccs.bit_count) return error.InvalidSpec;
        if (s.n_bits == 0 or s.n_bits > max_bits) return error.InvalidSpec;
        if (s.radius > max_radius) return error.InvalidSpec;
        if (s.features and s.kind != .morgan) return error.InvalidSpec;
        const chiral_kind = s.kind == .morgan or s.kind == .atompair or s.kind == .torsion;
        if (s.chirality and !chiral_kind) return error.InvalidSpec;
        if (!s.count_simulation and s.kind != .atompair and s.kind != .torsion) return error.InvalidSpec;
        const simulated = s.count_simulation and (s.kind == .atompair or s.kind == .torsion);
        if (simulated and !fingerprint.validFoldSize(s.n_bits, &fingerprint.default_count_bounds)) return error.InvalidSpec;
        return s;
    }

    /// 64-bit words per fingerprint.
    pub fn words(spec: Spec) usize {
        return fingerprint.wordCount(spec.n_bits);
    }

    pub fn format(spec: Spec, w: *Io.Writer) Io.Writer.Error!void {
        try w.print("{t} bits={d}", .{ spec.kind, spec.n_bits });
        if (spec.kind == .morgan) try w.print(" radius={d}", .{spec.radius});
        if (spec.features) try w.writeAll(" features");
        if (spec.chirality) try w.writeAll(" chirality");
        if ((spec.kind == .atompair or spec.kind == .torsion) and !spec.count_simulation) try w.writeAll(" no-count-simulation");
    }
};

/// Computes the fingerprint of a `Spec`. Holds the compiled patterns some
/// types need; immutable after `init`, so one generator serves every
/// thread.
pub const Generator = struct {
    gpa: Allocator,
    spec: Spec,
    pattern: ?fingerprint.pattern.Generator = null,
    maccs: ?fingerprint.maccs.Generator = null,
    /// Heap-allocated so that the generator can be moved.
    features: ?*fingerprint.feature.Patterns = null,

    pub fn init(gpa: Allocator, spec: Spec) (Allocator.Error || Spec.Error)!Generator {
        var g: Generator = .{ .gpa = gpa, .spec = try spec.normalized() };
        errdefer g.deinit();
        switch (g.spec.kind) {
            .pattern => g.pattern = try .init(gpa),
            .maccs => g.maccs = try .init(gpa),
            else => {},
        }
        if (g.spec.features) {
            const p = try gpa.create(fingerprint.feature.Patterns);
            errdefer gpa.destroy(p);
            p.* = try .init(gpa);
            g.features = p;
        }
        return g;
    }

    pub fn deinit(self: *Generator) void {
        if (self.pattern) |*p| p.deinit();
        if (self.maccs) |*m| m.deinit();
        if (self.features) |p| {
            p.deinit();
            self.gpa.destroy(p);
        }
        self.* = undefined;
    }

    /// The fingerprint of `mol` into `out` (`spec.words()` words).
    pub fn compute(self: *const Generator, allocator: Allocator, mol: *Mol, out: []u64) fingerprint.FoldError!void {
        const s = self.spec;
        std.debug.assert(out.len == s.words());
        const n: usize = s.n_bits;
        const bounds: ?[]const u32 = if (s.count_simulation) &fingerprint.default_count_bounds else null;
        switch (s.kind) {
            .morgan => try fingerprint.morganBits(allocator, mol, .{
                .radius = s.radius,
                .features = s.features,
                .feature_patterns = self.features,
                .include_chirality = s.chirality,
            }, n, out),
            .rdkit => fingerprint.rdkit.bits(allocator, mol, .{}, n, out) catch |e| return fingerprint.rdkit.validOnly(e),
            .pattern => try self.pattern.?.bits(allocator, mol, n, out),
            .maccs => @memcpy(out, &(try self.maccs.?.bits(allocator, mol)).words),
            .atompair => try fingerprint.atom_pair.bits(allocator, mol, .{ .include_chirality = s.chirality, .count_bounds = bounds }, n, out),
            .torsion => try fingerprint.torsion.bits(allocator, mol, .{ .include_chirality = s.chirality, .count_bounds = bounds }, n, out),
            .layered => try fingerprint.layered.bits(allocator, mol, .{}, n, out),
        }
    }
};

/// The first 128 bytes of an index file. Offsets are from the start of the
/// file; each is a multiple of `alignment`.
pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = version,
    header_size: u32 = @sizeOf(Header),
    kind: u8,
    radius: u8,
    /// `flag_*` bits.
    flags: u8,
    reserved0: u8 = 0,
    n_bits: u32,
    /// 64-bit words per fingerprint: ceil(n_bits / 64).
    words: u32,
    reserved1: u32 = 0,
    /// Number of entries (molecules).
    count: u64,
    file_size: u64,
    /// `n_bits + 2` u64: the entries with popcount p are `bins[p] ..
    /// bins[p + 1]`.
    bins_offset: u64,
    /// `count * words` u64, sorted by popcount; entries of equal popcount
    /// keep the input order.
    fingerprints_offset: u64,
    /// `count` u64: the input line of each entry, from 1.
    lines_offset: u64,
    /// String table of the identifiers (the text after the SMILES).
    ids_offset: u64,
    /// String table of the SMILES as read, or 0 if not stored.
    smiles_offset: u64,
    reserved: [5]u64 = @splat(0),

    pub const flag_features: u8 = 1;
    pub const flag_chirality: u8 = 2;
    pub const flag_no_count_simulation: u8 = 4;
    /// The stored SMILES are in RDKit's dialect (`--smiles-dialect rdkit`).
    pub const flag_rdkit_dialect: u8 = 8;

    comptime {
        std.debug.assert(@sizeOf(Header) == 128);
    }
};

/// `count + 1` u64 offsets into `blob`: string i is `blob[offsets[i] ..
/// offsets[i + 1]]`. In the file the blob follows the offsets.
pub const StringTable = struct {
    offsets: []const u64,
    blob: []const u8,

    pub fn get(self: StringTable, i: usize) []const u8 {
        return self.blob[self.offsets[i]..self.offsets[i + 1]];
    }
};

pub const FormatError = error{
    /// Not an index file, or a damaged one.
    InvalidIndex,
    /// A version this code does not read.
    UnsupportedVersion,
    /// The host is big-endian.
    UnsupportedEndianness,
};

pub const OpenError = FormatError || Io.File.OpenError || Io.File.LengthError || Io.File.MemoryMap.CreateError;

/// An index in memory or mapped from a file. Reading it is thread-safe.
pub const Index = struct {
    header: Header,
    spec: Spec,
    count: usize,
    words: usize,
    bins: []const u64,
    fingerprints: []const u64,
    lines: []const u64,
    ids: StringTable,
    smiles: ?StringTable,
    smiles_dialect: smiles_parser.Dialect,
    storage: ?Storage = null,

    const Storage = struct { io: Io, file: Io.File, map: Io.File.MemoryMap };

    /// Maps the file read-only (`Io.File.MemoryMap`: `mmap` on POSIX, a
    /// section on Windows, reading the file where neither works). Pages are
    /// read when first touched.
    pub fn open(io: Io, dir: Io.Dir, path: []const u8) OpenError!Index {
        const file = try dir.openFile(io, path, .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.InvalidIndex;
        if (len < @sizeOf(Header)) return error.InvalidIndex;
        var map = try file.createMemoryMap(io, .{ .len = len, .protection = .{ .read = true }, .populate = false });
        errdefer map.destroy(io);
        var index = try fromBytes(map.memory);
        index.storage = .{ .io = io, .file = file, .map = map };
        return index;
    }

    pub fn close(self: *Index) void {
        if (self.storage) |*s| {
            s.map.destroy(s.io);
            s.file.close(s.io);
        }
        self.* = undefined;
    }

    /// Reads an index from its bytes, which must stay valid and unchanged
    /// while the index is used. Checks the header and every offset table,
    /// in time linear in the number of entries; the fingerprints themselves
    /// are trusted (`verify` checks them).
    pub fn fromBytes(bytes: []align(8) const u8) FormatError!Index {
        if (builtin.cpu.arch.endian() != .little) return error.UnsupportedEndianness;
        if (bytes.len < @sizeOf(Header)) return error.InvalidIndex;
        var h: Header = undefined;
        @memcpy(std.mem.asBytes(&h), bytes[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &h.magic, &magic)) return error.InvalidIndex;
        if (h.version != version) return error.UnsupportedVersion;
        if (h.header_size != @sizeOf(Header) or h.file_size != bytes.len) return error.InvalidIndex;
        const kind = std.enums.fromInt(Kind, h.kind) orelse return error.InvalidIndex;
        const spec = (Spec{
            .kind = kind,
            .n_bits = h.n_bits,
            .radius = h.radius,
            .features = h.flags & Header.flag_features != 0,
            .chirality = h.flags & Header.flag_chirality != 0,
            .count_simulation = h.flags & Header.flag_no_count_simulation == 0,
        }).normalized() catch return error.InvalidIndex;
        if (spec.radius != h.radius or h.words != spec.words()) return error.InvalidIndex;
        const count = std.math.cast(usize, h.count) orelse return error.InvalidIndex;
        if (count > std.math.maxInt(u32)) return error.InvalidIndex;
        const words = spec.words();

        const bins = try section(u64, bytes, h.bins_offset, @as(usize, spec.n_bits) + 2);
        if (bins[0] != 0 or bins[bins.len - 1] != count) return error.InvalidIndex;
        for (bins[0 .. bins.len - 1], bins[1..]) |a, b| if (a > b) return error.InvalidIndex;
        const fps = try section(u64, bytes, h.fingerprints_offset, std.math.mul(usize, count, words) catch return error.InvalidIndex);
        const lines = try section(u64, bytes, h.lines_offset, count);
        const ids = try stringTable(bytes, h.ids_offset, count);
        const smiles = if (h.smiles_offset == 0) null else try stringTable(bytes, h.smiles_offset, count);
        return .{
            .header = h,
            .spec = spec,
            .count = count,
            .words = words,
            .bins = bins,
            .fingerprints = fps,
            .lines = lines,
            .ids = ids,
            .smiles = smiles,
            .smiles_dialect = if (h.flags & Header.flag_rdkit_dialect != 0) .rdkit else .opensmiles,
        };
    }

    fn section(comptime T: type, bytes: []align(8) const u8, offset: u64, n: usize) FormatError![]const T {
        if (offset % alignment != 0) return error.InvalidIndex;
        const start = std.math.cast(usize, offset) orelse return error.InvalidIndex;
        const size = std.math.mul(usize, n, @sizeOf(T)) catch return error.InvalidIndex;
        const end = std.math.add(usize, start, size) catch return error.InvalidIndex;
        if (end > bytes.len) return error.InvalidIndex;
        const aligned: []align(8) const u8 = @alignCast(bytes[start..end]);
        return std.mem.bytesAsSlice(T, aligned);
    }

    fn stringTable(bytes: []align(8) const u8, offset: u64, count: usize) FormatError!StringTable {
        const offsets = try section(u64, bytes, offset, count + 1);
        const blob_start = @as(usize, @intCast(offset)) + offsets.len * 8;
        if (offsets[0] != 0) return error.InvalidIndex;
        for (offsets[0..count], offsets[1..]) |a, b| if (a > b) return error.InvalidIndex;
        const blob_len = std.math.cast(usize, offsets[count]) orelse return error.InvalidIndex;
        if (blob_len > bytes.len - blob_start) return error.InvalidIndex;
        return .{ .offsets = offsets, .blob = bytes[blob_start..][0..blob_len] };
    }

    /// Fingerprint of entry `i`.
    pub fn fingerprintAt(self: *const Index, i: usize) []const u64 {
        return self.fingerprints[i * self.words ..][0..self.words];
    }

    pub fn id(self: *const Index, i: usize) []const u8 {
        return self.ids.get(i);
    }

    pub fn smilesAt(self: *const Index, i: usize) ?[]const u8 {
        return if (self.smiles) |t| t.get(i) else null;
    }

    /// Input line of entry `i`, from 1.
    pub fn line(self: *const Index, i: usize) u64 {
        return self.lines[i];
    }

    /// Entries with `p` bits set.
    pub fn bin(self: *const Index, p: usize) [2]usize {
        return .{ @intCast(self.bins[p]), @intCast(self.bins[p + 1]) };
    }

    /// Checks what `fromBytes` trusts: every fingerprint has the popcount of
    /// its bin and no bit beyond `n_bits`, and the lines increase within a
    /// bin. Reads the whole file.
    pub fn verify(self: *const Index) FormatError!void {
        const tail_bits = self.spec.n_bits % 64;
        for (0..@as(usize, self.spec.n_bits) + 1) |p| {
            const r = self.bin(p);
            for (r[0]..r[1]) |i| {
                const fp = self.fingerprintAt(i);
                if (fingerprint.popCount(fp) != p) return error.InvalidIndex;
                if (tail_bits != 0 and fp[fp.len - 1] >> @intCast(tail_bits) != 0) return error.InvalidIndex;
                if (i > r[0] and self.lines[i - 1] >= self.lines[i]) return error.InvalidIndex;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Building

pub const BuildOptions = struct {
    spec: Spec = .{},
    /// Workers computing fingerprints (0: one per CPU).
    threads: usize = 1,
    /// Store the SMILES (needed for substructure searches and for writing
    /// hits as SMILES).
    store_smiles: bool = true,
    /// How the SMILES are read; `diagnostic` is ignored.
    parse: root.ParseOptions = .{},
    /// Lines read and fingerprinted at a time.
    chunk_lines: usize = 16384,
};

pub const BuildReport = struct {
    /// Lines read.
    lines: usize = 0,
    /// Entries written.
    entries: usize = 0,
    /// Lines whose SMILES could not be read (reported to the log).
    failed: usize = 0,
    /// Blank lines, skipped.
    blank: usize = 0,
};

/// Reads SMILES lines from `reader` (a SMILES, optionally its CXSMILES
/// block, then the identifier) and writes an index to `path` in `dir`.
/// Lines that fail to parse are reported to `log` ("line N: reason:
/// SMILES") and left out; blank lines are skipped.
///
/// Fingerprints go to a temporary file in input order, with a few bytes
/// of metadata per entry in memory; the index is then written by a counting
/// sort on popcount, gathering from the mapped temporary files. The index
/// appears under `path` only when complete (written as `path.part`, then
/// renamed). `report` is kept up to date, so after an error its `lines`
/// says where reading stopped (`error.StreamTooLong`: the next line does not
/// fit the reader's buffer).
pub fn build(
    gpa: Allocator,
    io: Io,
    reader: *Io.Reader,
    dir: Io.Dir,
    path: []const u8,
    options: BuildOptions,
    log: *Io.Writer,
    report: *BuildReport,
) !void {
    if (builtin.cpu.arch.endian() != .little) return error.UnsupportedEndianness;
    var generator: Generator = try .init(gpa, options.spec);
    defer generator.deinit();
    const spec = generator.spec;
    const words = spec.words();

    const names = try TempNames.init(gpa, path);
    defer names.deinit(gpa);
    var temps: Temps = .{ .io = io, .dir = dir, .names = names };
    defer temps.cleanup();

    const fp_file = try dir.createFile(io, names.fps, .{ .read = true });
    temps.fps = fp_file;
    const str_file = try dir.createFile(io, names.strings, .{ .read = true });
    temps.strings = str_file;
    var fp_buffer: [64 * 1024]u8 = undefined;
    var fp_writer = fp_file.writer(io, &fp_buffer);
    var str_buffer: [64 * 1024]u8 = undefined;
    var str_writer = str_file.writer(io, &str_buffer);

    var meta: std.ArrayList(Meta) = .empty;
    defer meta.deinit(gpa);
    report.* = .{};

    // Pass 1: fingerprints in input order.
    {
        var pool = try parallel.Pool.init(gpa, io, options.threads);
        defer pool.deinit();
        var chunks: parallel.LineChunks = .init(gpa, reader, .{ .max_lines = options.chunk_lines });
        defer chunks.deinit();
        var slots: std.ArrayList(Slot) = .empty;
        defer slots.deinit(gpa);
        var chunk_fps: std.ArrayList(u64) = .empty;
        defer chunk_fps.deinit(gpa);
        var str_offset: u64 = 0;
        while (true) {
            const lines = try chunks.next();
            if (lines.len == 0) break;
            try slots.resize(gpa, lines.len);
            try chunk_fps.resize(gpa, lines.len * words);
            const job: FingerprintJob = .{
                .generator = &generator,
                .lines = lines,
                .slots = slots.items,
                .fps = chunk_fps.items,
                .parse = options.parse,
            };
            pool.forEach(lines.len, .{}, &job, FingerprintJob.run);
            for (lines, slots.items, 0..) |l, slot, i| {
                report.lines += 1;
                switch (slot.status) {
                    .blank => report.blank += 1,
                    .failed => {
                        report.failed += 1;
                        try log.print("line {d}: {s}", .{ l.number, @errorName(slot.err) });
                        if (slot.diag.pos) |pos| try log.print(" at position {d}", .{pos + 1});
                        if (slot.diag.atom) |atom| try log.print(" at atom {d}", .{atom + 1});
                        if (slot.diag.message.len > 0) try log.print(": {s}", .{slot.diag.message});
                        try log.print(": {s}\n", .{slot.smiles});
                    },
                    .oom => return error.OutOfMemory,
                    .ok => {
                        if (meta.items.len == std.math.maxInt(u32)) return error.TooManyEntries;
                        const fp = chunk_fps.items[i * words ..][0..words];
                        try fp_writer.interface.writeAll(std.mem.sliceAsBytes(fp));
                        const smiles_len: u32 = if (options.store_smiles) @intCast(slot.smiles.len) else 0;
                        try str_writer.interface.writeAll(slot.id);
                        if (options.store_smiles) try str_writer.interface.writeAll(slot.smiles);
                        try meta.append(gpa, .{
                            .line = l.number,
                            .strings = str_offset,
                            .id_len = @intCast(slot.id.len),
                            .smiles_len = smiles_len,
                            .popcount = slot.popcount,
                        });
                        str_offset += slot.id.len + smiles_len;
                    },
                }
            }
        }
        try fp_writer.interface.flush();
        try str_writer.interface.flush();
    }
    const n = meta.items.len;
    report.entries = n;

    // Pass 2: counting sort by popcount (stable: input order within a bin).
    const bins = try gpa.alloc(u64, @as(usize, spec.n_bits) + 2);
    defer gpa.free(bins);
    @memset(bins, 0);
    for (meta.items) |m| bins[m.popcount + 1] += 1;
    for (1..bins.len) |p| bins[p] += bins[p - 1];
    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    {
        const next = try gpa.dupe(u64, bins[0 .. bins.len - 1]);
        defer gpa.free(next);
        for (meta.items, 0..) |m, r| {
            order[@intCast(next[m.popcount])] = @intCast(r);
            next[m.popcount] += 1;
        }
    }
    var id_bytes: u64 = 0;
    var smiles_bytes: u64 = 0;
    for (meta.items) |m| {
        id_bytes += m.id_len;
        smiles_bytes += m.smiles_len;
    }

    // Layout.
    var h: Header = .{
        .kind = @backingInt(spec.kind),
        .radius = spec.radius,
        .flags = (if (spec.features) Header.flag_features else 0) |
            (if (spec.chirality) Header.flag_chirality else 0) |
            (if (!spec.count_simulation) Header.flag_no_count_simulation else 0) |
            (if (options.parse.smiles_dialect == .rdkit) Header.flag_rdkit_dialect else 0),
        .n_bits = spec.n_bits,
        .words = @intCast(words),
        .count = n,
        .file_size = 0,
        .bins_offset = 0,
        .fingerprints_offset = 0,
        .lines_offset = 0,
        .ids_offset = 0,
        .smiles_offset = 0,
    };
    var end: u64 = @sizeOf(Header);
    h.bins_offset = alignUp(end);
    end = h.bins_offset + bins.len * 8;
    h.fingerprints_offset = alignUp(end);
    end = h.fingerprints_offset + @as(u64, n) * words * 8;
    h.lines_offset = alignUp(end);
    end = h.lines_offset + @as(u64, n) * 8;
    h.ids_offset = alignUp(end);
    end = h.ids_offset + (@as(u64, n) + 1) * 8 + id_bytes;
    if (options.store_smiles) {
        h.smiles_offset = alignUp(end);
        end = h.smiles_offset + (@as(u64, n) + 1) * 8 + smiles_bytes;
    }
    h.file_size = alignUp(end);

    // Pass 3: the index, gathered in popcount order.
    const fp_bytes = try temps.map(.fps, @as(usize, n) * words * 8);
    const str_bytes = try temps.map(.strings, @intCast(id_bytes + smiles_bytes));
    const out_file = try dir.createFile(io, names.part, .{});
    temps.part = out_file;
    var out_buffer: [256 * 1024]u8 = undefined;
    var fw = out_file.writer(io, &out_buffer);
    const w = &fw.interface;
    var pos: u64 = 0;
    try writeAt(w, &pos, 0, std.mem.asBytes(&h));
    try writeAt(w, &pos, h.bins_offset, std.mem.sliceAsBytes(bins));
    try pad(w, &pos, h.fingerprints_offset);
    const fp_size = words * 8;
    for (order) |r| try w.writeAll(fp_bytes[@as(usize, r) * fp_size ..][0..fp_size]);
    pos += @as(u64, n) * fp_size;
    try pad(w, &pos, h.lines_offset);
    for (order) |r| try w.writeInt(u64, meta.items[r].line, .little);
    pos += @as(u64, n) * 8;
    try writeStrings(w, &pos, h.ids_offset, meta.items, order, str_bytes, false);
    if (options.store_smiles) try writeStrings(w, &pos, h.smiles_offset, meta.items, order, str_bytes, true);
    try pad(w, &pos, h.file_size);
    try w.flush();
    out_file.close(io);
    temps.part = null;
    try dir.rename(names.part, dir, path, io);
    temps.renamed = true;
}

const Meta = struct {
    line: u64,
    /// Where the identifier, then the SMILES, start in the strings file.
    strings: u64,
    id_len: u32,
    smiles_len: u32,
    popcount: u32,
};

const Slot = struct {
    status: enum { ok, failed, blank, oom } = .ok,
    err: anyerror = error.Unknown,
    diag: root.Diagnostic = .{},
    smiles: []const u8 = "",
    id: []const u8 = "",
    popcount: u32 = 0,
};

const FingerprintJob = struct {
    generator: *const Generator,
    lines: []const parallel.Line,
    slots: []Slot,
    fps: []u64,
    parse: root.ParseOptions,

    fn run(job: *const FingerprintJob, worker: *parallel.Worker, i: usize) void {
        const slot = &job.slots[i];
        slot.* = .{};
        const text = std.mem.trimEnd(u8, job.lines[i].text, "\r");
        if (std.mem.trim(u8, text, " \t").len == 0) {
            slot.status = .blank;
            return;
        }
        const parts = cxsmiles.split(text);
        const smiles_end = if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
        slot.smiles = text[0..smiles_end];
        slot.id = std.mem.trim(u8, text[smiles_end..], " \t");
        var options = job.parse;
        options.diagnostic = &slot.diag;
        var m = root.parseSmiles(worker.scratch(), slot.smiles, options) catch |err| {
            slot.status = if (err == error.OutOfMemory) .oom else .failed;
            slot.err = err;
            return;
        };
        const words = job.generator.spec.words();
        const fp = job.fps[i * words ..][0..words];
        job.generator.compute(worker.scratch(), &m, fp) catch {
            slot.status = .oom;
            return;
        };
        slot.popcount = @intCast(fingerprint.popCount(fp));
    }
};

fn alignUp(x: u64) u64 {
    return std.mem.alignForward(u64, x, alignment);
}

fn pad(w: *Io.Writer, pos: *u64, to: u64) Io.Writer.Error!void {
    std.debug.assert(to >= pos.*);
    try w.splatByteAll(0, @intCast(to - pos.*));
    pos.* = to;
}

fn writeAt(w: *Io.Writer, pos: *u64, at: u64, bytes: []const u8) Io.Writer.Error!void {
    try pad(w, pos, at);
    try w.writeAll(bytes);
    pos.* += bytes.len;
}

fn writeStrings(w: *Io.Writer, pos: *u64, at: u64, meta: []const Meta, order: []const u32, strings: []const u8, smiles: bool) Io.Writer.Error!void {
    try pad(w, pos, at);
    var offset: u64 = 0;
    try w.writeInt(u64, 0, .little);
    for (order) |r| {
        offset += if (smiles) meta[r].smiles_len else meta[r].id_len;
        try w.writeInt(u64, offset, .little);
    }
    for (order) |r| {
        const m = meta[r];
        const start: usize = @intCast(m.strings + if (smiles) m.id_len else 0);
        try w.writeAll(strings[start..][0..if (smiles) m.smiles_len else m.id_len]);
    }
    pos.* += (order.len + 1) * 8 + offset;
}

/// What `build` appends to the index path for the files it writes while
/// building (and removes or renames at the end): each is created anew, so
/// none may be the file the SMILES are read from.
pub const temporary_suffixes = [_][]const u8{ ".part", ".fp.tmp", ".str.tmp" };

const TempNames = struct {
    part: []u8,
    fps: []u8,
    strings: []u8,

    fn init(gpa: Allocator, path: []const u8) Allocator.Error!TempNames {
        const part = try std.mem.concat(gpa, u8, &.{ path, temporary_suffixes[0] });
        errdefer gpa.free(part);
        const fps = try std.mem.concat(gpa, u8, &.{ path, temporary_suffixes[1] });
        errdefer gpa.free(fps);
        return .{ .part = part, .fps = fps, .strings = try std.mem.concat(gpa, u8, &.{ path, temporary_suffixes[2] }) };
    }

    fn deinit(self: TempNames, gpa: Allocator) void {
        gpa.free(self.part);
        gpa.free(self.fps);
        gpa.free(self.strings);
    }
};

/// The temporary files of `build`, removed whatever happens.
const Temps = struct {
    io: Io,
    dir: Io.Dir,
    names: TempNames,
    fps: ?Io.File = null,
    strings: ?Io.File = null,
    part: ?Io.File = null,
    renamed: bool = false,
    maps: [2]?Io.File.MemoryMap = .{ null, null },

    const Which = enum { fps, strings };

    /// The contents of a temporary file, mapped; empty for an empty file.
    fn map(self: *Temps, which: Which, len: usize) Io.File.MemoryMap.CreateError![]const u8 {
        if (len == 0) return &.{};
        const file = switch (which) {
            .fps => self.fps.?,
            .strings => self.strings.?,
        };
        const m = try file.createMemoryMap(self.io, .{ .len = len, .protection = .{ .read = true } });
        self.maps[@backingInt(which)] = m;
        return m.memory;
    }

    fn cleanup(self: *Temps) void {
        for (&self.maps) |*m| if (m.*) |*mm| mm.destroy(self.io);
        if (self.fps) |f| f.close(self.io);
        if (self.strings) |f| f.close(self.io);
        if (self.part) |f| f.close(self.io);
        self.dir.deleteFile(self.io, self.names.fps) catch {};
        self.dir.deleteFile(self.io, self.names.strings) catch {};
        if (!self.renamed) self.dir.deleteFile(self.io, self.names.part) catch {};
    }
};

// ---------------------------------------------------------------------------
// Similarity search

/// Similarity measures, computed as RDKit's `DataStructs` computes them
/// from the bit counts, so that scores are the same doubles.
pub const Metric = union(enum) {
    tanimoto,
    dice,
    /// alpha weighs the bits only the query has, beta those only the
    /// target has (`TverskySimilarity(query, target, alpha, beta)`).
    tversky: struct { alpha: f64, beta: f64 },

    /// The similarity of a query with `a` bits set and a target with `b`,
    /// `c` of them in common.
    pub fn score(metric: Metric, a: u32, b: u32, c: u32) f64 {
        switch (metric) {
            .tanimoto => {
                const total = a + b;
                if (total == 0) return 0;
                return @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(total - c));
            },
            .dice => {
                const x: f64 = @floatFromInt(c);
                const y: f64 = @floatFromInt(a);
                const z: f64 = @floatFromInt(b);
                return if (y + z > 0) 2 * x / (y + z) else 0;
            },
            .tversky => |t| {
                if (a == 0 or b == 0) return 0;
                const x: f64 = @floatFromInt(c);
                const y: f64 = @floatFromInt(a);
                const z: f64 = @floatFromInt(b);
                const denominator = t.alpha * y + t.beta * z + (1 - t.alpha - t.beta) * x;
                return if (denominator == 0) 1 else x / denominator;
            },
        }
    }

    /// The best score a target with `b` bits can reach: the score with all
    /// of the smaller set in common (every measure here grows with `c`).
    pub fn bound(metric: Metric, a: u32, b: u32) f64 {
        return metric.score(a, b, @min(a, b));
    }
};

/// Tolerance on the bounds, for rounding in the Tversky formula; a bound
/// only decides what is read, never what is reported.
const bound_slack = 1e-9;

pub const SearchOptions = struct {
    metric: Metric = .tanimoto,
    /// Report targets scoring at least this.
    threshold: f64 = 0,
    /// Report at most this many, the best; null reports all.
    k: ?usize = null,
};

pub const Hit = struct {
    /// Entry in the index (popcount order); `Index.line` gives the input
    /// line.
    entry: u32,
    score: f64,
};

/// Best first: higher score, then earlier input line.
fn better(index: *const Index, x: Hit, y: Hit) bool {
    if (x.score != y.score) return x.score > y.score;
    return index.lines[x.entry] < index.lines[y.entry];
}

fn sortHits(index: *const Index, hits: []Hit) void {
    std.mem.sort(Hit, hits, index, better);
}

/// The k best hits seen so far: a binary heap with the worst at the top.
const TopK = struct {
    items: []Hit,
    len: usize = 0,

    fn full(self: *const TopK) bool {
        return self.len == self.items.len;
    }

    fn worst(self: *const TopK) Hit {
        return self.items[0];
    }

    /// Whether the hit entered the heap.
    fn offer(self: *TopK, index: *const Index, hit: Hit) bool {
        if (self.items.len == 0) return false;
        if (!self.full()) {
            var i = self.len;
            self.items[i] = hit;
            self.len += 1;
            while (i > 0) {
                const parent = (i - 1) / 2;
                if (!better(index, self.items[parent], self.items[i])) break;
                std.mem.swap(Hit, &self.items[parent], &self.items[i]);
                i = parent;
            }
            return true;
        }
        if (!better(index, hit, self.items[0])) return false;
        self.items[0] = hit;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= self.len) break;
            var c = l;
            if (l + 1 < self.len and better(index, self.items[l], self.items[l + 1])) c = l + 1;
            if (!better(index, self.items[i], self.items[c])) break;
            std.mem.swap(Hit, &self.items[i], &self.items[c]);
            i = c;
        }
        return true;
    }
};

/// A run of entries of one popcount to read.
const Segment = struct {
    popcount: u32,
    start: usize,
    end: usize,
    bound: f64,
};

/// The popcount bins worth reading, as segments: for a threshold search in
/// popcount order, for a k search best bound first.
fn candidateBins(index: *const Index, allocator: Allocator, a: u32, options: SearchOptions) Allocator.Error![]Segment {
    var list: std.ArrayList(Segment) = .empty;
    errdefer list.deinit(allocator);
    for (0..@as(usize, index.spec.n_bits) + 1) |p| {
        const r = index.bin(p);
        if (r[0] == r[1]) continue;
        const b: u32 = @intCast(p);
        const ub = options.metric.bound(a, b);
        if (ub + bound_slack < options.threshold) continue;
        try list.append(allocator, .{ .popcount = b, .start = r[0], .end = r[1], .bound = ub });
    }
    if (options.k != null) {
        const Order = struct {
            fn lessThan(_: void, x: Segment, y: Segment) bool {
                if (x.bound != y.bound) return x.bound > y.bound;
                return x.popcount < y.popcount;
            }
        };
        std.mem.sort(Segment, list.items, {}, Order.lessThan);
    }
    return list.toOwnedSlice(allocator);
}

/// Bits set in both fingerprints of `n` words, as vector operations: the
/// AND of up to eight words at a time, a popcount per word (NEON `cnt` and
/// pairwise adds on arm64) summed in a vector, reduced at the end.
///
/// Per word, not per byte: with Zig 0.17 (on an M2) a popcount over a vector
/// of bytes widened to u16 runs at two thirds of the speed it had with
/// 0.16, where it was the fastest form by a few per cent; the word form
/// runs the same with both.
inline fn commonBits(comptime n: usize, q: *const [n]u64, t: *const [n]u64) u32 {
    const step: usize = @min(n, 8);
    var sum: @Vector(step, u64) = @splat(0);
    comptime var i: usize = 0;
    inline while (i + step <= n) : (i += step) {
        const qv: @Vector(step, u64) = q[i..][0..step].*;
        const tv: @Vector(step, u64) = t[i..][0..step].*;
        sum += @popCount(qv & tv);
    }
    comptime std.debug.assert(i == n);
    return @intCast(@reduce(.Add, sum));
}

/// The least number of common bits with which a target of `b` bits can
/// score `level` against a query of `a` bits: every smaller count scores
/// below `level` (the result is `min(a, b) + 1` when no count reaches it).
///
/// Found by bisection on the computed score, the one a hit is compared
/// with. The score grows with `c`: exactly as computed for Tanimoto and
/// Dice, and for Tversky up to a rounding error a million times below the
/// slack (`formal/ZchemFormal/Fpindex/Rounding.lean`). So when the count
/// just below the result fails the test with the slack, every count below
/// it fails the test without it.
fn neededCommon(metric: Metric, a: u32, b: u32, level: f64) u32 {
    if (metric.score(a, b, 0) + bound_slack >= level) return 0;
    var lo: u32 = 0;
    var hi: u32 = @min(a, b) + 1;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (metric.score(a, b, mid) + bound_slack >= level) hi = mid else lo = mid;
    }
    return hi;
}

// Early exits. With `P` a set of bit positions, a query and a target share
// at most the bits they share inside `P` plus the bits either has outside
// `P` (`formal/`: `card_inter_le_prefix`). A scan that has read the words
// `P` of a target, and finds that bound below `neededCommon`, leaves the
// target: it cannot reach the threshold, or the k-th score (`abandon_sound`,
// `abandon_topK_sound`). The hits, their scores and their order are those
// of the scan that reads everything.

/// The early exit of one query reads this many words of a target, then
/// this many, ... before the whole fingerprint.
const stage_ends = [_]usize{ 4, 8, 16 };
const max_stage_words = stage_ends[stage_ends.len - 1];

/// Stages a fingerprint of `n` words goes through: those that end before
/// the fingerprint does.
fn stageCount(comptime n: usize) usize {
    comptime var count: usize = 0;
    inline for (stage_ends) |end| {
        if (end < n) count += 1;
    }
    return count;
}

/// What the early exit of `Scanner` needs of a query: its words with most
/// bits, densest first, which make the query's bits outside the words read
/// fall fastest, and how many of its bits lie outside the first 4, 8 and
/// 16 of them.
const Sieve = struct {
    order: [max_stage_words]u8 = @splat(0),
    words: [max_stage_words]u64 = @splat(0),
    /// `rest[s]`: query bits outside the first `stage_ends[s]` words of `order`.
    rest: [stage_ends.len]u32 = @splat(0),
    /// Bits of the query.
    a: u32 = 0,

    fn init(query: []const u64) Sieve {
        std.debug.assert(query.len <= 256 and query.len >= max_stage_words);
        var sieve: Sieve = .{};
        var taken: usize = 0;
        // The densest words so far, in order; ties keep file order.
        for (query, 0..) |word, w| {
            const count: u32 = @popCount(word);
            sieve.a += count;
            var at = taken;
            while (at > 0 and @popCount(sieve.words[at - 1]) < count) at -= 1;
            if (at == max_stage_words) continue;
            var k = @min(taken, max_stage_words - 1);
            while (k > at) : (k -= 1) {
                sieve.order[k] = sieve.order[k - 1];
                sieve.words[k] = sieve.words[k - 1];
            }
            sieve.order[at] = @intCast(w);
            sieve.words[at] = word;
            if (taken < max_stage_words) taken += 1;
        }
        var total = sieve.a;
        var k: usize = 0;
        for (stage_ends, 0..) |end, stage| {
            while (k < end) : (k += 1) total -= @popCount(sieve.words[k]);
            sieve.rest[stage] = total;
        }
        return sieve;
    }

    /// The first stage worth a test when `need` common bits are needed:
    /// one a target passes only by sharing more than a quarter of the
    /// query's bits in the words read (unrelated molecules share less).
    /// `stages` when there is none, and reading the whole fingerprint at
    /// once is cheaper. Any choice gives the same hits.
    fn firstStage(sieve: *const Sieve, comptime stages: usize, need: u32) usize {
        inline for (0..stages) |stage| {
            const rest = sieve.rest[stage];
            if (rest + (sieve.a - rest) / 4 < need) return stage;
        }
        return stages;
    }

    /// Bits the query and `target` share in the first `len` words of
    /// `order` after `start`.
    inline fn common(sieve: *const Sieve, comptime start: usize, comptime len: usize, target: [*]const u64) u32 {
        var gathered: [len]u64 = undefined;
        inline for (0..len) |i| gathered[i] = target[sieve.order[start + i]];
        const tv: @Vector(len, u64) = gathered;
        const qv: @Vector(len, u64) = sieve.words[start..][0..len].*;
        return @intCast(@reduce(.Add, @as(@Vector(len, u64), @popCount(qv & tv))));
    }
};

/// Words per group of the early exit of `Block`: a cache line.
const group_words = 8;
/// It serves fingerprints of 16, 32 and 64 words.
const max_groups = 8;

/// Bits set in both groups.
inline fn groupCommon(q: *const [group_words]u64, t: *const [group_words]u64) u32 {
    const qv: @Vector(group_words, u64) = q.*;
    const tv: @Vector(group_words, u64) = t.*;
    return @intCast(@reduce(.Add, @as(@Vector(group_words, u64), @popCount(qv & tv))));
}

/// `rest[g]`: bits of `query` after its first `g + 1` groups of words.
fn groupRests(comptime n: usize, query: *const [n]u64) [max_groups]u32 {
    var rest: [max_groups]u32 = @splat(0);
    var total: u32 = @intCast(fingerprint.popCount(query));
    for (0..n / group_words) |g| {
        total -= @intCast(fingerprint.popCount(query[g * group_words ..][0..group_words]));
        rest[g] = total;
    }
    return rest;
}

/// Where a scan puts its hits.
const Collector = union(enum) {
    all: *std.ArrayList(Hit),
    top: *TopK,
};

const Scanner = struct {
    index: *const Index,
    query: []const u64,
    a: u32,
    options: SearchOptions,
    /// For `all`.
    allocator: Allocator,
    /// For `scanSieve`.
    sieve: Sieve = .{},

    fn init(index: *const Index, query: []const u64, a: u32, options: SearchOptions, allocator: Allocator) Scanner {
        var scanner: Scanner = .{ .index = index, .query = query, .a = a, .options = options, .allocator = allocator };
        switch (index.words) {
            16, 32, 64 => scanner.sieve = .init(query),
            else => {},
        }
        return scanner;
    }

    /// Scores `segment` (or the part of it a k search can still use).
    fn scan(self: *const Scanner, segment: Segment, collector: Collector) Allocator.Error!void {
        if (collector == .top) {
            const top = collector.top;
            if (top.items.len == 0) return;
            if (top.full() and segment.bound + bound_slack < top.worst().score) return;
        }
        switch (self.index.words) {
            inline 1, 2, 3, 4, 8 => |w| try self.scanWords(w, segment, collector),
            inline 16, 32, 64 => |w| try self.scanSieve(w, segment, collector),
            else => try self.scanWords(null, segment, collector),
        }
    }

    /// The score a target must reach to be reported or to enter the heap.
    fn level(self: *const Scanner, collector: Collector) f64 {
        const threshold = self.options.threshold;
        return switch (collector) {
            .all => threshold,
            .top => |top| if (top.full()) @max(threshold, top.worst().score) else threshold,
        };
    }

    /// `scanWords` with an early exit: of each target the words where the
    /// query has most bits are read first (4, then 4 more, then 8 more),
    /// and the target is left as soon as the bits it shares with the query
    /// in them, plus the bits the query has elsewhere, are fewer than the
    /// level needs. In a k search the level rises with the k-th score.
    fn scanSieve(self: *const Scanner, comptime n: usize, segment: Segment, collector: Collector) Allocator.Error!void {
        const stages = comptime stageCount(n);
        const fps = self.index.fingerprints;
        const metric = self.options.metric;
        const threshold = self.options.threshold;
        const b = segment.popcount;
        const query = self.query[0..n];
        const sieve = &self.sieve;
        var need = neededCommon(metric, self.a, b, self.level(collector));
        var first = sieve.firstStage(stages, need);
        targets: for (segment.start..segment.end) |i| {
            const target = fps[i * n ..][0..n];
            var shared: u32 = 0;
            comptime var start: usize = 0;
            inline for (0..stages) |stage| {
                const end = stage_ends[stage];
                if (stage >= first) {
                    shared = if (stage == first) sieve.common(0, end, target) else shared + sieve.common(start, end - start, target);
                    if (shared + sieve.rest[stage] < need) continue :targets;
                }
                start = end;
            }
            const c = commonBits(n, query, target);
            const s = metric.score(self.a, b, c);
            if (s < threshold) continue;
            const hit: Hit = .{ .entry = @intCast(i), .score = s };
            switch (collector) {
                .all => |list| try list.append(self.allocator, hit),
                .top => |top| if (top.offer(self.index, hit)) {
                    need = neededCommon(metric, self.a, b, self.level(collector));
                    first = sieve.firstStage(stages, need);
                },
            }
        }
    }

    fn scanWords(self: *const Scanner, comptime w: ?usize, segment: Segment, collector: Collector) Allocator.Error!void {
        const fps = self.index.fingerprints;
        const words = self.index.words;
        const metric = self.options.metric;
        const threshold = self.options.threshold;
        const b = segment.popcount;
        for (segment.start..segment.end) |i| {
            const c: u32 = if (w) |n|
                commonBits(n, self.query[0..n], fps[i * n ..][0..n])
            else
                @intCast(fingerprint.commonBits(self.query, fps[i * words ..][0..words]));
            const s = metric.score(self.a, b, c);
            if (s < threshold) continue;
            const hit: Hit = .{ .entry = @intCast(i), .score = s };
            switch (collector) {
                .all => |list| try list.append(self.allocator, hit),
                .top => |top| _ = top.offer(self.index, hit),
            }
        }
    }
};

/// Hits of `query` (a fingerprint of the index's `spec`), best first (ties
/// in input order), on the calling thread. Owned by `allocator`.
pub fn search(index: *const Index, allocator: Allocator, query: []const u64, options: SearchOptions) Allocator.Error![]Hit {
    std.debug.assert(query.len == index.words);
    const a: u32 = @intCast(fingerprint.popCount(query));
    const segments = try candidateBins(index, allocator, a, options);
    defer allocator.free(segments);
    const scanner: Scanner = .init(index, query, a, options, allocator);
    if (options.k) |k| {
        const items = try allocator.alloc(Hit, @min(k, index.count));
        var top: TopK = .{ .items = items };
        for (segments) |s| try scanner.scan(s, .{ .top = &top });
        const hits = try allocator.realloc(items, top.len);
        sortHits(index, hits);
        return hits;
    }
    var list: std.ArrayList(Hit) = .empty;
    errdefer list.deinit(allocator);
    for (segments) |s| try scanner.scan(s, .{ .all = &list });
    const hits = try list.toOwnedSlice(allocator);
    sortHits(index, hits);
    return hits;
}

/// `search` for one query on all workers of `pool`: the candidate entries
/// are cut into pieces that workers take in turn, each worker keeping its
/// own hits (or its own k best), merged at the end. The result is the same
/// as `search`'s. Owned by `allocator`.
pub fn searchParallel(index: *const Index, pool: *parallel.Pool, allocator: Allocator, query: []const u64, options: SearchOptions) !([]Hit) {
    std.debug.assert(query.len == index.words);
    const a: u32 = @intCast(fingerprint.popCount(query));
    const segments = try candidateBins(index, allocator, a, options);
    defer allocator.free(segments);
    var total: usize = 0;
    for (segments) |s| total += s.end - s.start;
    if (pool.threadCount() == 1 or total < 4096) return search(index, allocator, query, options);

    // Pieces of about `piece` entries, in segment order.
    const piece = @max(1024, total / (pool.threadCount() * 16));
    var pieces: std.ArrayList(Segment) = .empty;
    defer pieces.deinit(allocator);
    for (segments) |s| {
        var start = s.start;
        while (start < s.end) : (start += piece) {
            var p = s;
            p.start = start;
            p.end = @min(s.end, start + piece);
            try pieces.append(allocator, p);
        }
    }

    // Per-worker hits live in the pool's allocator, which is thread-safe.
    const gpa = pool.gpa;
    const k = if (options.k) |k| @min(k, index.count) else null;
    const per_worker = try allocator.alloc(WorkerHits, pool.threadCount());
    defer allocator.free(per_worker);
    for (per_worker) |*w| w.* = .{};
    defer for (per_worker) |*w| {
        w.all.deinit(gpa);
        gpa.free(w.top.items);
    };
    if (k) |n| for (per_worker) |*w| {
        w.top = .{ .items = try gpa.alloc(Hit, n) };
    };
    const job: PieceJob = .{
        .scanner = .init(index, query, a, options, gpa),
        .pieces = pieces.items,
        .per_worker = per_worker,
    };
    pool.forEach(pieces.items.len, .{}, &job, PieceJob.run);
    for (per_worker) |w| if (w.failed) return error.OutOfMemory;

    if (k) |n| {
        const items = try allocator.alloc(Hit, n);
        errdefer allocator.free(items);
        var top: TopK = .{ .items = items };
        for (per_worker) |w| for (w.top.items[0..w.top.len]) |hit| {
            _ = top.offer(index, hit);
        };
        const hits = try allocator.realloc(items, top.len);
        sortHits(index, hits);
        return hits;
    }
    var n_hits: usize = 0;
    for (per_worker) |w| n_hits += w.all.items.len;
    const hits = try allocator.alloc(Hit, n_hits);
    var at: usize = 0;
    for (per_worker) |w| {
        @memcpy(hits[at..][0..w.all.items.len], w.all.items);
        at += w.all.items.len;
    }
    sortHits(index, hits);
    return hits;
}

const WorkerHits = struct {
    all: std.ArrayList(Hit) = .empty,
    top: TopK = .{ .items = &.{} },
    failed: bool = false,
};

const PieceJob = struct {
    scanner: Scanner,
    pieces: []const Segment,
    per_worker: []WorkerHits,

    fn run(job: *const PieceJob, worker: *parallel.Worker, i: usize) void {
        const w = &job.per_worker[worker.id];
        const scanner = job.scanner;
        const collector: Collector = if (scanner.options.k != null) .{ .top = &w.top } else .{ .all = &w.all };
        scanner.scan(job.pieces[i], collector) catch {
            w.failed = true;
        };
    }
};

/// Queries per block of `searchMany`.
const max_block = 16;

/// Many queries: `out[i]` gets the hits of `queries[i]` (as `search`
/// returns them) or its error. The hits are allocated from the workers'
/// arenas and stay valid until `pool.reset()`.
///
/// The queries are sorted by popcount and cut into blocks of up to 16 of
/// similar popcount, one block per worker at a time. A block reads each
/// candidate target once and scores it against every query of the block
/// that can still use it, so a pass over the fingerprints, which on a large
/// index is bound by memory bandwidth, serves up to 16 queries.
pub fn searchMany(index: *const Index, pool: *parallel.Pool, queries: []const []const u64, options: SearchOptions, out: []parallel.Result([]Hit)) void {
    std.debug.assert(out.len == queries.len);
    if (queries.len == 0) return;
    const gpa = pool.gpa;
    // Queries in popcount order; on failure, one query at a time.
    const order = gpa.alloc(u32, queries.len) catch return searchEach(index, pool, queries, options, out);
    defer gpa.free(order);
    const counts = gpa.alloc(u32, queries.len) catch return searchEach(index, pool, queries, options, out);
    defer gpa.free(counts);
    for (order, counts, queries, 0..) |*o, *c, q, i| {
        o.* = @intCast(i);
        c.* = @intCast(fingerprint.popCount(q));
    }
    std.mem.sort(u32, order, @as([]const u32, counts), struct {
        fn lessThan(c: []const u32, x: u32, y: u32) bool {
            return c[x] < c[y] or (c[x] == c[y] and x < y);
        }
    }.lessThan);
    // Smaller blocks when there are few queries, so that every worker has
    // several blocks.
    const block = std.math.clamp(queries.len / (pool.threadCount() * 4), 1, max_block);
    const job: BlockJob = .{
        .index = index,
        .queries = queries,
        .counts = counts,
        .order = order,
        .block = block,
        .options = options,
        .out = out,
    };
    pool.forEach((queries.len + block - 1) / block, .{}, &job, BlockJob.run);
}

/// `searchMany` without blocks.
fn searchEach(index: *const Index, pool: *parallel.Pool, queries: []const []const u64, options: SearchOptions, out: []parallel.Result([]Hit)) void {
    const Job = struct {
        index: *const Index,
        queries: []const []const u64,
        options: SearchOptions,

        fn one(job: *const @This(), worker: *parallel.Worker, i: usize) Allocator.Error![]Hit {
            return search(job.index, worker.allocator(), job.queries[i], job.options);
        }
    };
    const job: Job = .{ .index = index, .queries = queries, .options = options };
    pool.map([]Hit, out, &job, Job.one);
}

const BlockJob = struct {
    index: *const Index,
    queries: []const []const u64,
    counts: []const u32,
    order: []const u32,
    block: usize,
    options: SearchOptions,
    out: []parallel.Result([]Hit),

    fn run(job: *const BlockJob, worker: *parallel.Worker, b: usize) void {
        const members = job.order[b * job.block .. @min(job.order.len, (b + 1) * job.block)];
        job.searchBlock(worker, members) catch |err| {
            for (members) |q| job.out[q] = .{ .err = err };
        };
    }

    fn searchBlock(job: *const BlockJob, worker: *parallel.Worker, members: []const u32) Allocator.Error!void {
        const index = job.index;
        const allocator = worker.allocator();
        var state: Block = .{ .job = job, .members = members };
        const k = if (job.options.k) |k| @min(k, index.count) else null;
        for (members, 0..) |q, j| {
            state.a[j] = job.counts[q];
            if (k) |n| {
                state.tops[j] = .{ .items = try allocator.alloc(Hit, n) };
            } else state.lists[j] = .empty;
        }
        switch (index.words) {
            inline 16, 32, 64 => |w| {
                for (members, 0..) |q, j| state.rests[j] = groupRests(w, job.queries[q][0..w]);
                try state.scan(w, allocator);
            },
            inline 1, 2, 3, 4, 8 => |w| try state.scan(w, allocator),
            else => try state.scan(null, allocator),
        }
        for (members, 0..) |q, j| {
            const hits = if (k != null)
                try allocator.realloc(state.tops[j].items, state.tops[j].len)
            else
                try state.lists[j].toOwnedSlice(allocator);
            sortHits(index, hits);
            job.out[q] = .{ .ok = hits };
        }
    }
};

/// The state of one block of `searchMany`.
const Block = struct {
    job: *const BlockJob,
    members: []const u32,
    a: [max_block]u32 = undefined,
    lists: [max_block]std.ArrayList(Hit) = undefined,
    tops: [max_block]TopK = undefined,
    /// For `scanBinGroups`: `groupRests` of each member.
    rests: [max_block][max_groups]u32 = undefined,

    /// The members that may still gain a hit from a target with `b` bits.
    fn active(self: *const Block, b: u32) u32 {
        const options = self.job.options;
        var mask: u32 = 0;
        for (0..self.members.len) |j| {
            const bound = options.metric.bound(self.a[j], b) + bound_slack;
            if (bound < options.threshold) continue;
            if (options.k != null) {
                const top = &self.tops[j];
                if (top.items.len == 0) continue;
                if (top.full() and bound < top.worst().score) continue;
            }
            mask |= @as(u32, 1) << @intCast(j);
        }
        return mask;
    }

    /// For a threshold search, every bin in popcount order; for a k search,
    /// bins outward from the block's popcounts, so the heaps fill with good
    /// hits first, until no member can gain from the bins further out.
    fn scan(self: *Block, comptime w: ?usize, allocator: Allocator) Allocator.Error!void {
        const index = self.job.index;
        const n: u32 = index.spec.n_bits;
        const n_members = self.members.len;
        if (self.job.options.k == null) {
            for (0..@as(usize, n) + 1) |p| {
                const b: u32 = @intCast(p);
                const mask = self.active(b);
                if (mask != 0) try self.scanBin(w, b, mask, allocator);
            }
            return;
        }
        const min_a = self.a[0];
        const max_a = self.a[n_members - 1];
        // Bins between the popcounts first, then alternately above and
        // below.
        for (min_a..@as(usize, max_a) + 1) |p| {
            const b: u32 = @intCast(p);
            const mask = self.active(b);
            if (mask != 0) try self.scanBin(w, b, mask, allocator);
        }
        var up: ?u32 = if (max_a < n) max_a + 1 else null;
        var down: ?u32 = if (min_a > 0) min_a - 1 else null;
        while (up != null or down != null) {
            inline for (.{ &up, &down }, .{ true, false }) |side, rising| {
                if (side.*) |b| {
                    const mask = self.active(b);
                    if (mask == 0) {
                        // Beyond every member's popcount the bounds only
                        // fall and the k-th scores only rise.
                        side.* = null;
                    } else {
                        try self.scanBin(w, b, mask, allocator);
                        side.* = if (rising) (if (b < n) b + 1 else null) else (if (b > 0) b - 1 else null);
                    }
                }
            }
        }
    }

    /// The score a target must reach to be a hit of member `j`.
    fn level(self: *const Block, j: usize) f64 {
        const options = self.job.options;
        if (options.k == null) return options.threshold;
        const top = &self.tops[j];
        return if (top.full()) @max(options.threshold, top.worst().score) else options.threshold;
    }

    /// Scores the targets with `b` bits against the members in `mask`.
    fn scanBin(self: *Block, comptime w: ?usize, b: u32, mask: u32, allocator: Allocator) Allocator.Error!void {
        if (w) |n| if (n >= 2 * group_words) {
            // The target's remainder helps the members with more bits
            // than the target; the members are in popcount order.
            const last = 31 - @clz(mask);
            if (b < self.a[last])
                return self.scanBinGroups(n, true, b, mask, allocator)
            else
                return self.scanBinGroups(n, false, b, mask, allocator);
        };
        return self.scanBinWords(w, b, mask, allocator);
    }

    /// `scanBinWords` with an early exit. A target is read a group of
    /// words at a time, in file order, each group against every member
    /// still in play, and a member leaves when the bits it shares with the
    /// target so far, plus the bits it (or, with `count_target`, the
    /// target) has in the groups not yet read, are fewer than its level
    /// needs. The target's bits are counted once for all members, and the
    /// groups no member needs are not read.
    ///
    /// Groups in file order, not the densest words of each query as in
    /// `Scanner.scanSieve`: one load of a group serves the 16 members,
    /// which is worth more than the earlier exit (measured).
    fn scanBinGroups(self: *Block, comptime n: usize, comptime count_target: bool, b: u32, mask: u32, allocator: Allocator) Allocator.Error!void {
        const groups = n / group_words;
        const job = self.job;
        const index = job.index;
        const r = index.bin(b);
        if (r[0] == r[1]) return;
        const fps = index.fingerprints;
        const metric = job.options.metric;
        const threshold = job.options.threshold;
        const top_mode = job.options.k != null;
        var need: [max_block]u32 = undefined;
        var queries: [max_block]*const [n]u64 = undefined;
        {
            var m = mask;
            while (m != 0) : (m &= m - 1) {
                const j = @ctz(m);
                need[j] = neededCommon(metric, self.a[j], b, self.level(j));
                queries[j] = job.queries[self.members[j]][0..n];
            }
        }
        targets: for (r[0]..r[1]) |i| {
            const target = fps[i * n ..][0..n];
            var alive = mask;
            var c: [max_block]u32 = @splat(0);
            var seen: u32 = 0;
            inline for (0..groups) |g| {
                const tg = target[g * group_words ..][0..group_words];
                if (count_target and g + 1 < groups) seen += @intCast(fingerprint.popCount(tg));
                var m = alive;
                while (m != 0) : (m &= m - 1) {
                    const j = @ctz(m);
                    c[j] += groupCommon(queries[j][g * group_words ..][0..group_words], tg);
                    if (g + 1 < groups) {
                        var rest = self.rests[j][g];
                        if (count_target) rest = @min(rest, b - seen);
                        if (c[j] + rest < need[j]) alive &= ~(@as(u32, 1) << @intCast(j));
                    }
                }
                if (g + 1 < groups and alive == 0) continue :targets;
            }
            var m = alive;
            while (m != 0) : (m &= m - 1) {
                const j = @ctz(m);
                const s = metric.score(self.a[j], b, c[j]);
                if (s < threshold) continue;
                const hit: Hit = .{ .entry = @intCast(i), .score = s };
                if (top_mode) {
                    if (self.tops[j].offer(index, hit)) need[j] = neededCommon(metric, self.a[j], b, self.level(j));
                } else try self.lists[j].append(allocator, hit);
            }
        }
    }

    fn scanBinWords(self: *Block, comptime w: ?usize, b: u32, mask: u32, allocator: Allocator) Allocator.Error!void {
        const job = self.job;
        const index = job.index;
        const r = index.bin(b);
        if (r[0] == r[1]) return;
        const words = index.words;
        const fps = index.fingerprints;
        const metric = job.options.metric;
        const threshold = job.options.threshold;
        const top_mode = job.options.k != null;
        for (r[0]..r[1]) |i| {
            const target = fps[i * words ..][0..words];
            var m = mask;
            while (m != 0) : (m &= m - 1) {
                const j = @ctz(m);
                const query = job.queries[self.members[j]];
                const c: u32 = if (w) |nw|
                    commonBits(nw, query[0..nw], target[0..nw])
                else
                    @intCast(fingerprint.commonBits(query, target));
                const s = metric.score(self.a[j], b, c);
                if (s < threshold) continue;
                const hit: Hit = .{ .entry = @intCast(i), .score = s };
                if (top_mode) {
                    _ = self.tops[j].offer(index, hit);
                } else try self.lists[j].append(allocator, hit);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Substructure screening

pub const SubstructureError = error{
    /// The index does not hold pattern fingerprints.
    NotPatternIndex,
    /// The index has no SMILES to match against.
    NoSmiles,
} || Allocator.Error;

pub const SubstructureResult = struct {
    /// Matching entries in input order.
    entries: []u32,
    /// Entries whose fingerprint has every bit of the screen.
    candidates: usize,
};

/// Entries that contain `query`: those whose pattern fingerprint has every
/// bit of the query's screen (`fingerprint.pattern.QueryScreen`), then a
/// substructure match on the stored SMILES, on the pool's workers. A stored
/// SMILES that no longer parses counts as no match. `entries` is owned by
/// `allocator`.
pub fn substructure(
    index: *const Index,
    pool: *parallel.Pool,
    allocator: Allocator,
    generator: *const Generator,
    query: *const query_mod.Query,
    match_options: substructure_mod.Options,
) SubstructureError!SubstructureResult {
    if (index.spec.kind != .pattern or generator.spec.kind != .pattern or generator.spec.n_bits != index.spec.n_bits) return error.NotPatternIndex;
    if (index.smiles == null) return error.NoSmiles;
    const screen = try allocator.alloc(u64, index.words);
    defer allocator.free(screen);
    try fingerprint.pattern.QueryScreen.bits(&generator.pattern.?, allocator, query, index.spec.n_bits, screen, null);
    const a = fingerprint.popCount(screen);

    var candidates: std.ArrayList(u32) = .empty;
    defer candidates.deinit(allocator);
    const start = index.bin(@intCast(a))[0];
    for (start..index.count) |i| {
        if (fingerprint.pattern.isSubset(screen, index.fingerprintAt(i))) try candidates.append(allocator, @intCast(i));
    }

    const matched = try allocator.alloc(bool, candidates.items.len);
    defer allocator.free(matched);
    const failed = try allocator.alloc(bool, pool.threadCount());
    defer allocator.free(failed);
    @memset(failed, false);
    const Job = struct {
        index: *const Index,
        query: *const query_mod.Query,
        options: substructure_mod.Options,
        candidates: []const u32,
        matched: []bool,
        failed: []bool,

        fn run(job: *const @This(), worker: *parallel.Worker, i: usize) void {
            job.matched[i] = false;
            const entry = job.candidates[i];
            var m = root.parseSmiles(worker.scratch(), job.index.smilesAt(entry).?, .{
                .smiles_dialect = job.index.smiles_dialect,
            }) catch |err| {
                if (err == error.OutOfMemory) job.failed[worker.id] = true;
                return;
            };
            job.matched[i] = substructure_mod.hasMatch(worker.scratch(), &m, job.query, job.options) catch {
                job.failed[worker.id] = true;
                return;
            };
        }
    };
    const job: Job = .{
        .index = index,
        .query = query,
        .options = match_options,
        .candidates = candidates.items,
        .matched = matched,
        .failed = failed,
    };
    pool.forEach(candidates.items.len, .{}, &job, Job.run);
    for (failed) |f| if (f) return error.OutOfMemory;

    var entries: std.ArrayList(u32) = .empty;
    errdefer entries.deinit(allocator);
    for (candidates.items, matched) |e, hit| if (hit) try entries.append(allocator, e);
    const Order = struct {
        fn lessThan(idx: *const Index, x: u32, y: u32) bool {
            return idx.lines[x] < idx.lines[y];
        }
    };
    std.mem.sort(u32, entries.items, index, Order.lessThan);
    return .{ .entries = try entries.toOwnedSlice(allocator), .candidates = candidates.items.len };
}

// ---------------------------------------------------------------------------

const testing = std.testing;

const test_smiles =
    \\c1ccccc1O phenol
    \\CCO ethanol
    \\
    \\CC(=O)Oc1ccccc1C(=O)O aspirin
    \\not-a-smiles broken
    \\c1ccccc1 benzene
    \\CN1C=NC2=C1C(=O)N(C(=O)N2C)C caffeine
    \\CC(C)Cc1ccc(cc1)C(C)C(=O)O ibuprofen
    \\OC(=O)c1ccccc1O salicylic acid
    \\CCN(CC)CC triethylamine
    \\c1ccc2ccccc2c1 naphthalene
    \\C[C@H](N)C(=O)O |&1:1| alanine
    \\CCCCCCCCCC decane
    \\O water
    \\Oc1ccc(O)cc1 hydroquinone
    \\
;

const TestIndex = struct {
    bytes: []align(8) u8,
    index: Index,

    fn deinit(self: *TestIndex) void {
        testing.allocator.free(self.bytes);
    }
};

/// Builds an index of `smiles` in a temporary directory and reads it back.
fn buildTestIndex(tmp: *testing.TmpDir, smiles: []const u8, options: BuildOptions) !TestIndex {
    var reader: Io.Reader = .fixed(smiles);
    var log: Io.Writer.Allocating = .init(testing.allocator);
    defer log.deinit();
    var report: BuildReport = .{};
    try build(testing.allocator, testing.io, &reader, tmp.dir, "t.zfp", options, &log.writer, &report);
    try testing.expectEqual(@as(usize, 1), report.failed);
    try testing.expect(std.mem.startsWith(u8, log.written(), "line 5: "));
    const bytes = try tmp.dir.readFileAllocOptions(testing.io, "t.zfp", testing.allocator, .unlimited, .@"8", null);
    errdefer testing.allocator.free(bytes);
    return .{ .bytes = bytes, .index = try Index.fromBytes(bytes) };
}

fn testFingerprints(gpa: Allocator, spec: Spec, smiles: []const u8) !struct { fps: [][]u64, lines: []u64 } {
    var g: Generator = try .init(gpa, spec);
    defer g.deinit();
    var fps: std.ArrayList([]u64) = .empty;
    var lines: std.ArrayList(u64) = .empty;
    var it = std.mem.splitScalar(u8, smiles, '\n');
    var number: u64 = 0;
    while (it.next()) |l| {
        number += 1;
        if (l.len == 0) continue;
        const parts = cxsmiles.split(l);
        const end = if (parts.block) |b| parts.block_pos + b.len else parts.smiles.len;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var m = root.parseSmiles(arena.allocator(), l[0..end], .{}) catch continue;
        const fp = try gpa.alloc(u64, spec.words());
        try g.compute(arena.allocator(), &m, fp);
        try fps.append(gpa, fp);
        try lines.append(gpa, number);
    }
    return .{ .fps = try fps.toOwnedSlice(gpa), .lines = try lines.toOwnedSlice(gpa) };
}

test "build writes a valid index whatever the thread count" {
    // `iterate`: on Linux a directory opened without it cannot be listed.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var first: ?[]u8 = null;
    defer if (first) |b| testing.allocator.free(b);
    for ([_]usize{ 1, 3, 8 }) |threads| {
        for ([_]usize{ 1, 4, 16384 }) |chunk| {
            var t = try buildTestIndex(&tmp, test_smiles, .{ .threads = threads, .chunk_lines = chunk });
            defer t.deinit();
            try t.index.verify();
            try testing.expectEqual(@as(usize, 13), t.index.count);
            if (first) |b| {
                try testing.expectEqualSlices(u8, b, t.bytes);
            } else first = try testing.allocator.dupe(u8, t.bytes);
        }
    }
    // No temporary file is left.
    var it = tmp.dir.iterate();
    var names: usize = 0;
    while (try it.next(testing.io)) |e| {
        try testing.expectEqualStrings("t.zfp", e.name);
        names += 1;
    }
    try testing.expectEqual(@as(usize, 1), names);
}

test "index tables: ids, SMILES, lines, popcount order" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try buildTestIndex(&tmp, test_smiles, .{});
    defer t.deinit();
    const index = &t.index;
    var seen: [32]bool = @splat(false);
    for (0..index.count) |i| {
        const l = index.line(i);
        try testing.expect(!seen[l]);
        seen[l] = true;
        if (l == 1) {
            try testing.expectEqualStrings("phenol", index.id(i));
            try testing.expectEqualStrings("c1ccccc1O", index.smilesAt(i).?);
        }
        if (l == 12) {
            try testing.expectEqualStrings("alanine", index.id(i));
            try testing.expectEqualStrings("C[C@H](N)C(=O)O |&1:1|", index.smilesAt(i).?);
        }
        if (i > 0) try testing.expect(fingerprint.popCount(index.fingerprintAt(i - 1)) <= fingerprint.popCount(index.fingerprintAt(i)));
    }
    try testing.expect(!seen[3] and !seen[5] and !seen[16]);
}

test "spec sizes for count simulation" {
    for ([_]Kind{ .atompair, .torsion }) |kind| {
        try testing.expectError(error.InvalidSpec, (Spec{ .kind = kind, .n_bits = 4 }).normalized());
        _ = try (Spec{ .kind = kind, .n_bits = 5 }).normalized();
        _ = try (Spec{ .kind = kind, .n_bits = 1, .count_simulation = false }).normalized();
    }
    _ = try (Spec{ .kind = .morgan, .n_bits = 1 }).normalized();
}

test "fromBytes rejects damaged files" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try buildTestIndex(&tmp, test_smiles, .{ .store_smiles = false });
    defer t.deinit();
    try testing.expect(t.index.smiles == null);
    const bytes = t.bytes;
    try testing.expectError(error.InvalidIndex, Index.fromBytes(bytes[0..64]));
    try testing.expectError(error.InvalidIndex, Index.fromBytes(bytes[0 .. bytes.len - 64]));
    bytes[0] ^= 1;
    try testing.expectError(error.InvalidIndex, Index.fromBytes(bytes));
    bytes[0] ^= 1;
    const h: *Header = @ptrCast(bytes.ptr);
    h.version = 99;
    try testing.expectError(error.UnsupportedVersion, Index.fromBytes(bytes));
    h.version = version;
    h.count += 1;
    try testing.expectError(error.InvalidIndex, Index.fromBytes(bytes));
    h.count -= 1;
    h.ids_offset += 8;
    try testing.expectError(error.InvalidIndex, Index.fromBytes(bytes));
    h.ids_offset -= 8;
    _ = try Index.fromBytes(bytes);
}

/// Brute force: every target's score, filtered and ordered like `search`.
fn bruteForce(gpa: Allocator, index: *const Index, query: []const u64, options: SearchOptions) ![]Hit {
    var list: std.ArrayList(Hit) = .empty;
    const a: u32 = @intCast(fingerprint.popCount(query));
    for (0..index.count) |i| {
        const fp = index.fingerprintAt(i);
        const s = options.metric.score(a, @intCast(fingerprint.popCount(fp)), @intCast(fingerprint.commonBits(query, fp)));
        if (s >= options.threshold) try list.append(gpa, .{ .entry = @intCast(i), .score = s });
    }
    sortHits(index, list.items);
    if (options.k) |k| list.shrinkRetainingCapacity(@min(k, list.items.len));
    return list.toOwnedSlice(gpa);
}

test "search agrees with brute force for every metric and mode" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const specs = [_]Spec{
        .{},
        .{ .kind = .maccs, .n_bits = 167 },
        .{ .kind = .rdkit, .n_bits = 1024 },
        .{ .kind = .atompair, .n_bits = 100 },
        // Six words: the generic scan.
        .{ .kind = .torsion, .n_bits = 333 },
    };
    const metrics = [_]Metric{ .tanimoto, .dice, .{ .tversky = .{ .alpha = 0.7, .beta = 0.3 } }, .{ .tversky = .{ .alpha = 1, .beta = 0 } } };
    var pool = try parallel.Pool.init(gpa, testing.io, 4);
    defer pool.deinit();
    for (specs) |spec| {
        var t = try buildTestIndex(&tmp, test_smiles, .{ .spec = spec, .threads = 2 });
        defer t.deinit();
        const index = &t.index;
        for (metrics) |metric| {
            for ([_]f64{ 0, 0.2, 0.5, 1 }) |threshold| {
                for ([_]?usize{ null, 0, 1, 3, 100 }) |k| {
                    const options: SearchOptions = .{ .metric = metric, .threshold = threshold, .k = k };
                    for (0..index.count) |q| {
                        const query = index.fingerprintAt(q);
                        const expected = try bruteForce(gpa, index, query, options);
                        defer gpa.free(expected);
                        const got = try search(index, gpa, query, options);
                        defer gpa.free(got);
                        try testing.expectEqualSlices(Hit, expected, got);
                    }
                }
            }
        }
    }
}

test "searchParallel and searchMany equal search" {
    const gpa = testing.allocator;
    // Enough entries to cut into pieces: the test molecules many times.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    for (0..400) |_| try text.appendSlice(gpa, test_smiles);
    var reader: Io.Reader = .fixed(text.items);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var log: Io.Writer.Discarding = .init(&.{});
    var report: BuildReport = .{};
    try build(gpa, testing.io, &reader, tmp.dir, "big.zfp", .{ .threads = 4, .chunk_lines = 1000 }, &log.writer, &report);
    try testing.expectEqual(@as(usize, 400), report.failed);
    var index = try Index.open(testing.io, tmp.dir, "big.zfp");
    defer index.close();
    try testing.expectEqual(@as(usize, 5200), index.count);
    try index.verify();

    var pool = try parallel.Pool.init(gpa, testing.io, 6);
    defer pool.deinit();
    const queries = [_]usize{ 0, 17, 2000, 5199 };
    var query_fps: [queries.len][]const u64 = undefined;
    for (queries, &query_fps) |q, *f| f.* = index.fingerprintAt(q);
    for ([_]SearchOptions{ .{ .threshold = 0.3 }, .{ .k = 10 }, .{ .k = 700, .threshold = 0.1 }, .{ .metric = .dice } }) |options| {
        var many: [queries.len]parallel.Result([]Hit) = undefined;
        searchMany(&index, &pool, &query_fps, options, &many);
        defer pool.reset();
        for (query_fps, many) |query, r| {
            const expected = try search(&index, gpa, query, options);
            defer gpa.free(expected);
            const got = try searchParallel(&index, &pool, gpa, query, options);
            defer gpa.free(got);
            try testing.expectEqualSlices(Hit, expected, got);
            try testing.expectEqualSlices(Hit, expected, r.ok);
        }
    }
}

test "searchMany in blocks equals search" {
    const gpa = testing.allocator;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    // Variants of the test molecules, so that blocks mix popcounts.
    for (0..30) |i| {
        var it = std.mem.splitScalar(u8, test_smiles, '\n');
        while (it.next()) |l| {
            if (l.len == 0) continue;
            const parts = cxsmiles.split(l);
            if (parts.block != null) continue;
            try text.print(gpa, "{s}{s} x{d}\n", .{ parts.smiles, ([_][]const u8{ "", "C", "CC", "N", "OC", "Cl" })[i % 6], i });
        }
    }
    for ([_]Spec{ .{}, .{ .kind = .torsion, .n_bits = 333 } }) |spec| {
        var reader: Io.Reader = .fixed(text.items);
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var log: Io.Writer.Discarding = .init(&.{});
        var report: BuildReport = .{};
        try build(gpa, testing.io, &reader, tmp.dir, "v.zfp", .{ .spec = spec, .threads = 3 }, &log.writer, &report);
        var index = try Index.open(testing.io, tmp.dir, "v.zfp");
        defer index.close();
        const queries = try gpa.alloc([]const u64, index.count);
        defer gpa.free(queries);
        // In entry order, which is popcount order: reversed, so that the
        // sort in searchMany has work to do.
        for (queries, 0..) |*q, i| q.* = index.fingerprintAt(index.count - 1 - i);
        const out = try gpa.alloc(parallel.Result([]Hit), queries.len);
        defer gpa.free(out);
        for ([_]usize{ 1, 2, 7 }) |threads| {
            var pool = try parallel.Pool.init(gpa, testing.io, threads);
            defer pool.deinit();
            for ([_]SearchOptions{
                .{ .threshold = 0.5 },
                .{ .threshold = 0 },
                .{ .k = 5 },
                .{ .k = 0 },
                .{ .k = 40, .threshold = 0.3 },
                .{ .metric = .dice, .k = 3 },
                .{ .metric = .{ .tversky = .{ .alpha = 0.9, .beta = 0.1 } }, .threshold = 0.8 },
            }) |options| {
                searchMany(&index, &pool, queries, options, out);
                defer pool.reset();
                for (queries, out) |query, r| {
                    const expected = try search(&index, gpa, query, options);
                    defer gpa.free(expected);
                    try testing.expectEqualSlices(Hit, expected, r.ok);
                }
            }
        }
    }
}

/// An index over made-up fingerprints, without a file: the tables a
/// search reads.
const SyntheticIndex = struct {
    bins: []u64,
    fps: []u64,
    lines: []u64,
    index: Index,

    const no_offsets = [_]u64{0};

    /// `fps` holds `count * words` words in input order; sorted here by
    /// popcount, stably.
    fn init(gpa: Allocator, n_bits: u32, fps: []const u64) !SyntheticIndex {
        const words = fingerprint.wordCount(n_bits);
        const count = fps.len / words;
        const bins = try gpa.alloc(u64, @as(usize, n_bits) + 2);
        errdefer gpa.free(bins);
        @memset(bins, 0);
        for (0..count) |i| bins[fingerprint.popCount(fps[i * words ..][0..words]) + 1] += 1;
        for (1..bins.len) |b| bins[b] += bins[b - 1];
        const sorted = try gpa.alloc(u64, fps.len);
        errdefer gpa.free(sorted);
        const lines = try gpa.alloc(u64, count);
        errdefer gpa.free(lines);
        const next = try gpa.dupe(u64, bins[0 .. bins.len - 1]);
        defer gpa.free(next);
        for (0..count) |i| {
            const fp = fps[i * words ..][0..words];
            const at: usize = @intCast(next[fingerprint.popCount(fp)]);
            next[fingerprint.popCount(fp)] += 1;
            @memcpy(sorted[at * words ..][0..words], fp);
            lines[at] = i + 1;
        }
        const spec: Spec = .{ .n_bits = n_bits };
        return .{
            .bins = bins,
            .fps = sorted,
            .lines = lines,
            .index = .{
                .header = .{
                    .kind = @backingInt(spec.kind),
                    .radius = spec.radius,
                    .flags = 0,
                    .n_bits = n_bits,
                    .words = @intCast(words),
                    .count = count,
                    .file_size = 0,
                    .bins_offset = 0,
                    .fingerprints_offset = 0,
                    .lines_offset = 0,
                    .ids_offset = 0,
                    .smiles_offset = 0,
                },
                .spec = spec,
                .count = count,
                .words = words,
                .bins = bins,
                .fingerprints = sorted,
                .lines = lines,
                .ids = .{ .offsets = &no_offsets, .blob = "" },
                .smiles = null,
                .smiles_dialect = .opensmiles,
            },
        };
    }

    fn deinit(self: *SyntheticIndex, gpa: Allocator) void {
        gpa.free(self.bins);
        gpa.free(self.fps);
        gpa.free(self.lines);
    }
};

/// Random fingerprints in families: a few sparse centres, and around each
/// copies with some bits changed, bits dropped or bits added, exact copies
/// among them, so that scores spread from 0 to 1 with ties, and popcounts
/// on both sides of every query's.
fn randomFingerprints(gpa: Allocator, random: std.Random, n_bits: u32, count: usize) ![]u64 {
    const words = fingerprint.wordCount(n_bits);
    const fps = try gpa.alloc(u64, count * words);
    @memset(fps, 0);
    const centres = 6;
    for (0..count) |i| {
        const fp = fps[i * words ..][0..words];
        if (i < centres) {
            // 1 to 8 per cent of the bits, the last centre empty.
            const set = if (i == centres - 1) 0 else n_bits * (1 + random.uintLessThan(u32, 8)) / 100;
            for (0..set) |_| setBit(fp, random.uintLessThan(u32, n_bits));
            continue;
        }
        @memcpy(fp, fps[random.uintLessThan(usize, centres) * words ..][0..words]);
        const changes = switch (random.uintLessThan(u32, 4)) {
            0 => 0,
            1 => random.uintLessThan(u32, 4),
            2 => random.uintLessThan(u32, 40),
            else => random.uintLessThan(u32, n_bits / 8),
        };
        const kind = random.uintLessThan(u32, 3);
        for (0..changes) |_| {
            const bit = random.uintLessThan(u32, n_bits);
            switch (kind) {
                0 => fp[bit / 64] ^= @as(u64, 1) << @intCast(bit % 64),
                1 => fp[bit / 64] &= ~(@as(u64, 1) << @intCast(bit % 64)),
                else => setBit(fp, bit),
            }
        }
    }
    return fps;
}

fn setBit(fp: []u64, bit: u32) void {
    fp[bit / 64] |= @as(u64, 1) << @intCast(bit % 64);
}

test "random fingerprints: every search equals brute force" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const random = prng.random();
    var pool = try parallel.Pool.init(gpa, testing.io, 3);
    defer pool.deinit();
    const metrics = [_]Metric{
        .tanimoto,
        .dice,
        .{ .tversky = .{ .alpha = 0.9, .beta = 0.1 } },
        .{ .tversky = .{ .alpha = 0.2, .beta = 1 } },
        .{ .tversky = .{ .alpha = 0, .beta = 0 } },
        .{ .tversky = .{ .alpha = 1, .beta = 0 } },
    };
    // 16, 32 and 64 words (the early exit), 8 and 6 words (without). The
    // large one is cut into pieces by `searchParallel`.
    const sizes = [_]struct { n_bits: u32, count: usize }{
        .{ .n_bits = 1024, .count = 700 },
        .{ .n_bits = 2048, .count = 5000 },
        .{ .n_bits = 4096, .count = 500 },
        .{ .n_bits = 512, .count = 400 },
        .{ .n_bits = 333, .count = 400 },
    };
    for (sizes) |size| {
        const fps = try randomFingerprints(gpa, random, size.n_bits, size.count);
        defer gpa.free(fps);
        var synthetic: SyntheticIndex = try .init(gpa, size.n_bits, fps);
        defer synthetic.deinit(gpa);
        const index = &synthetic.index;
        try index.verify();
        const words = index.words;

        // Queries: entries, entries with a few bits changed, and others.
        const n_queries = 20;
        const query_words = try randomFingerprints(gpa, random, size.n_bits, n_queries);
        defer gpa.free(query_words);
        var queries: [n_queries][]const u64 = undefined;
        for (&queries, 0..) |*q, i| {
            const own = query_words[i * words ..][0..words];
            if (i % 2 == 0) {
                @memcpy(own, index.fingerprintAt(random.uintLessThan(usize, index.count)));
                if (i % 4 == 0) for (0..3) |_| setBit(own, random.uintLessThan(u32, size.n_bits));
            }
            q.* = own;
        }
        var many: [n_queries]parallel.Result([]Hit) = undefined;
        for (metrics) |metric| {
            for ([_]f64{ 0, 0.25, 0.6, 0.9, 1 }) |threshold| {
                for ([_]?usize{ null, 1, 7, 60 }) |k| {
                    const options: SearchOptions = .{ .metric = metric, .threshold = threshold, .k = k };
                    searchMany(index, &pool, &queries, options, &many);
                    defer pool.reset();
                    for (queries, many) |query, r| {
                        const expected = try bruteForce(gpa, index, query, options);
                        defer gpa.free(expected);
                        const got = try search(index, gpa, query, options);
                        defer gpa.free(got);
                        try testing.expectEqualSlices(Hit, expected, got);
                        try testing.expectEqualSlices(Hit, expected, r.ok);
                        const parallel_got = try searchParallel(index, &pool, gpa, query, options);
                        defer gpa.free(parallel_got);
                        try testing.expectEqualSlices(Hit, expected, parallel_got);
                    }
                }
            }
        }
    }
}

test "neededCommon is the least count that reaches the level" {
    var prng: std.Random.DefaultPrng = .init(7);
    const random = prng.random();
    for (0..2000) |_| {
        const metric: Metric = switch (random.uintLessThan(u32, 3)) {
            0 => .tanimoto,
            1 => .dice,
            else => .{ .tversky = .{ .alpha = random.float(f64), .beta = random.float(f64) } },
        };
        const a = random.uintLessThan(u32, 200);
        const b = random.uintLessThan(u32, 200);
        const m = @min(a, b);
        // Levels that scores take, and levels between them.
        const level = if (random.boolean()) random.float(f64) else metric.score(a, b, random.uintLessThan(u32, m + 1));
        const need = neededCommon(metric, a, b, level);
        try testing.expect(need <= m + 1);
        for (0..m + 1) |c| {
            const s = metric.score(a, b, @intCast(c));
            if (c < need) try testing.expect(s < level);
            // Above it everything passes, but for the slack.
            if (c >= need) try testing.expect(s + 2 * bound_slack >= level);
        }
    }
}

test "Metric.bound needs Tversky weights between 0 and 1" {
    // Within the range the command line accepts, no score exceeds the
    // bound of its bin by more than the slack (`formal/`: `tversky_le_bound`
    // and the error analysis in `Rounding.lean`).
    var prng: std.Random.DefaultPrng = .init(11);
    const random = prng.random();
    for (0..20000) |_| {
        const edge = [_]f64{ 0, 1, 0.5, 1e-300, 1 - 1e-16 };
        const alpha = if (random.boolean()) random.float(f64) else edge[random.uintLessThan(usize, edge.len)];
        const beta = if (random.boolean()) random.float(f64) else edge[random.uintLessThan(usize, edge.len)];
        const metric: Metric = .{ .tversky = .{ .alpha = alpha, .beta = beta } };
        const a = 1 + random.uintLessThan(u32, Spec.max_bits);
        const b = if (random.boolean()) a else 1 + random.uintLessThan(u32, Spec.max_bits);
        const m = @min(a, b);
        const bound = metric.bound(a, b);
        for ([_]u32{ 0, 1, m / 2, m - 1, random.uintLessThan(u32, m + 1) }) |c| {
            try testing.expect(metric.score(a, b, c) <= bound + 1e-14);
        }
    }
    // Outside it the bound is none. A negative weight, in exact arithmetic:
    // 3 common bits score 3/2, all 4 score 1.
    const negative: Metric = .{ .tversky = .{ .alpha = -1, .beta = 0 } };
    try testing.expectEqual(@as(f64, 1), negative.bound(4, 4));
    try testing.expectEqual(@as(f64, 1.5), negative.score(4, 4, 3));
    // Weights near 2^53, by rounding: the denominator of two identical
    // fingerprints of 37 bits, which is 37, comes out negative, so the
    // bound of the bin is below 0 and below the score of every other
    // target in it.
    const huge: Metric = .{ .tversky = .{ .alpha = 7841785394810251, .beta = 41052.53654717852 } };
    try testing.expect(huge.bound(37, 37) < 0);
    try testing.expect(huge.score(37, 37, 36) > 0);
}

test "scores are RDKit's formulas" {
    // Tanimoto of identical fingerprints is 1; of empty ones 0, as RDKit.
    try testing.expectEqual(@as(f64, 1), Metric.score(.tanimoto, 5, 5, 5));
    try testing.expectEqual(@as(f64, 0), Metric.score(.tanimoto, 0, 0, 0));
    try testing.expectEqual(@as(f64, 0), Metric.score(.dice, 0, 0, 0));
    try testing.expectEqual(@as(f64, 0), Metric.score(.{ .tversky = .{ .alpha = 0.5, .beta = 0.5 } }, 0, 3, 0));
    try testing.expectEqual(@as(f64, 3.0 / 7.0), Metric.score(.tanimoto, 5, 5, 3));
    // Against the slice functions of fingerprint.zig, which follow RDKit.
    const gpa = testing.allocator;
    const r = try testFingerprints(gpa, .{}, test_smiles);
    defer {
        for (r.fps) |f| gpa.free(f);
        gpa.free(r.fps);
        gpa.free(r.lines);
    }
    for (r.fps) |x| for (r.fps) |y| {
        const a: u32 = @intCast(fingerprint.popCount(x));
        const b: u32 = @intCast(fingerprint.popCount(y));
        const c: u32 = @intCast(fingerprint.commonBits(x, y));
        try testing.expectEqual(fingerprint.tanimoto(x, y), Metric.score(.tanimoto, a, b, c));
        try testing.expectEqual(fingerprint.dice(x, y), Metric.score(.dice, a, b, c));
        try testing.expectEqual(fingerprint.tversky(x, y, 0.3, 0.9), Metric.score(.{ .tversky = .{ .alpha = 0.3, .beta = 0.9 } }, a, b, c));
    };
}

test "substructure screens and matches" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try buildTestIndex(&tmp, test_smiles, .{ .spec = .{ .kind = .pattern, .n_bits = 2048 }, .threads = 2 });
    defer t.deinit();
    var generator: Generator = try .init(gpa, t.index.spec);
    defer generator.deinit();
    var pool = try parallel.Pool.init(gpa, testing.io, 3);
    defer pool.deinit();
    var query = try root.parseSmarts(gpa, "c1ccccc1[OX2H]", .{});
    defer query.deinit();
    const result = try substructure(&t.index, &pool, gpa, &generator, &query, .{});
    defer gpa.free(result.entries);
    var lines: std.ArrayList(u64) = .empty;
    defer lines.deinit(gpa);
    for (result.entries) |e| try lines.append(gpa, t.index.line(e));
    // Phenol, salicylic acid and hydroquinone; not aspirin (an ester).
    try testing.expectEqualSlices(u64, &.{ 1, 9, 15 }, lines.items);
    try testing.expect(result.candidates >= 3 and result.candidates < t.index.count);
}
