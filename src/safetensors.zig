//! Zero-copy mmap safetensors loader (F32) and NumPy `.npy` (F32) loader.

const std = @import("std");
const posix = std.posix;
const Allocator = std.mem.Allocator;

pub const TensorInfo = struct {
    ndim: u8,
    shape: [6]usize,
    offset: usize, // absolute byte offset in mapped file
    len: usize, // byte length

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

pub const SafeTensors = struct {
    allocator: Allocator,
    data: []align(std.heap.page_size_min) const u8,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    keys_arena: std.heap.ArenaAllocator,

    pub fn open(allocator: Allocator, path: []const u8) !SafeTensors {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer posix.munmap(mapped);

        const header_len: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
        const data_start = 8 + header_len;
        if (data_start > size) return error.InvalidSafetensors;

        var keys_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer keys_arena.deinit();
        const aa = keys_arena.allocator();

        var parsed = try std.json.parseFromSlice(std.json.Value, aa, mapped[8..data_start], .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var map: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        errdefer map.deinit(allocator);

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidSafetensors;
            const obj = entry.value_ptr.*.object;
            const dtype_v = obj.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype_v != .string or !std.mem.eql(u8, dtype_v.string, "F32")) return error.UnsupportedDType;

            const shape_v = obj.get("shape") orelse return error.InvalidSafetensors;
            if (shape_v != .array or shape_v.array.items.len > 6) return error.InvalidSafetensors;
            var info: TensorInfo = .{
                .ndim = @intCast(shape_v.array.items.len),
                .shape = .{ 0, 0, 0, 0, 0, 0 },
                .offset = 0,
                .len = 0,
            };
            for (shape_v.array.items, 0..) |d, i| {
                if (d != .integer or d.integer < 0) return error.InvalidSafetensors;
                info.shape[i] = @intCast(d.integer);
            }

            const offs_v = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            if (offs_v != .array or offs_v.array.items.len != 2) return error.InvalidSafetensors;
            const start: usize = @intCast(offs_v.array.items[0].integer);
            const end: usize = @intCast(offs_v.array.items[1].integer);
            if (end < start or data_start + end > size) return error.InvalidSafetensors;
            info.offset = data_start + start;
            info.len = end - start;
            if (info.len != info.numel() * 4) return error.InvalidSafetensors;

            const key_copy = try aa.dupe(u8, entry.key_ptr.*);
            try map.put(allocator, key_copy, info);
        }

        return .{
            .allocator = allocator,
            .data = mapped,
            .tensors = map,
            .keys_arena = keys_arena,
        };
    }

    pub fn deinit(self: *SafeTensors) void {
        self.tensors.deinit(self.allocator);
        self.keys_arena.deinit();
        posix.munmap(self.data);
        self.* = undefined;
    }

    pub fn has(self: *const SafeTensors, name: []const u8) bool {
        return self.tensors.contains(name);
    }

    pub fn getF32(self: *const SafeTensors, name: []const u8, expected_shape: []const usize) ![]const f32 {
        const info = self.tensors.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        if (expected_shape.len > 0) {
            if (info.ndim != expected_shape.len) return error.ShapeMismatch;
            for (expected_shape, 0..) |d, i| {
                if (info.shape[i] != d) return error.ShapeMismatch;
            }
        }
        const bytes = self.data[info.offset .. info.offset + info.len];
        const aligned: [*]align(4) const u8 = @alignCast(bytes.ptr);
        return std.mem.bytesAsSlice(f32, aligned[0..bytes.len]);
    }

    /// Copy F32 tensor values into an owned slice (safe even when mmap offset is not 4-byte aligned).
    pub fn loadF32Alloc(self: *const SafeTensors, allocator: Allocator, name: []const u8, expected_shape: []const usize) ![]f32 {
        const info = self.tensors.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        if (expected_shape.len > 0) {
            if (info.ndim != expected_shape.len) return error.ShapeMismatch;
            for (expected_shape, 0..) |d, i| {
                if (info.shape[i] != d) return error.ShapeMismatch;
            }
        }
        const n = info.numel();
        const out = try allocator.alloc(f32, n);
        const bytes = self.data[info.offset .. info.offset + info.len];
        @memcpy(std.mem.sliceAsBytes(out), bytes);
        return out;
    }
};

pub const NpyF32 = struct {
    allocator: Allocator,
    shape: []usize,
    data: []f32,

    pub fn deinit(self: *NpyF32) void {
        self.allocator.free(self.shape);
        self.allocator.free(self.data);
        self.* = undefined;
    }
};

/// Minimal NumPy `.npy` v1.0/v2.0 reader for contiguous C-order little-endian float32 arrays.
pub fn loadNpyF32(allocator: Allocator, path: []const u8) !NpyF32 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(512 * 1024 * 1024));
    defer allocator.free(raw);

    if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = raw[6];
    const header_start: usize = if (major == 1) 10 else if (major == 2 or major == 3) 12 else return error.InvalidNpy;
    if (raw.len < header_start) return error.InvalidNpy;
    const header_len: usize = if (major == 1)
        @intCast(std.mem.readInt(u16, raw[8..10], .little))
    else
        @intCast(std.mem.readInt(u32, raw[8..12], .little));
    const data_start = header_start + header_len;
    if (data_start > raw.len) return error.InvalidNpy;

    const header = raw[header_start..data_start];
    if (std.mem.indexOf(u8, header, "'<f4'") == null and std.mem.indexOf(u8, header, "\"<f4\"") == null and
        std.mem.indexOf(u8, header, "'float32'") == null)
    {
        return error.UnsupportedNpyDType;
    }
    if (std.mem.indexOf(u8, header, "True") != null and std.mem.indexOf(u8, header, "fortran_order") != null) {
        return error.FortranOrderUnsupported;
    }

    const shape_key = std.mem.indexOf(u8, header, "'shape'") orelse return error.InvalidNpy;
    const lp = std.mem.indexOfScalarPos(u8, header, shape_key, '(') orelse return error.InvalidNpy;
    const rp = std.mem.indexOfScalarPos(u8, header, lp + 1, ')') orelse return error.InvalidNpy;
    const inside = header[lp + 1 .. rp];

    var shape_list: std.ArrayList(usize) = .empty;
    errdefer shape_list.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, inside, ", \t\r\n");
    var numel: usize = 1;
    while (it.next()) |tok| {
        const d = try std.fmt.parseInt(usize, tok, 10);
        try shape_list.append(allocator, d);
        numel *= d;
    }

    const byte_len = numel * 4;
    if (data_start + byte_len > raw.len) return error.InvalidNpy;
    const data = try allocator.alloc(f32, numel);
    errdefer allocator.free(data);
    @memcpy(std.mem.sliceAsBytes(data), raw[data_start .. data_start + byte_len]);

    return .{
        .allocator = allocator,
        .shape = try shape_list.toOwnedSlice(allocator),
        .data = data,
    };
}

/// Write a contiguous C-order little-endian float32 NumPy `.npy` v1.0 file.
pub fn saveNpyF32(allocator: Allocator, path: []const u8, shape: []const usize, data: []const f32) !void {
    var shape_buf: std.ArrayList(u8) = .empty;
    defer shape_buf.deinit(allocator);
    try shape_buf.append(allocator, '(');
    for (shape, 0..) |d, i| {
        if (i > 0) try shape_buf.appendSlice(allocator, ", ");
        try shape_buf.print(allocator, "{d}", .{d});
    }
    if (shape.len == 1) try shape_buf.append(allocator, ',');
    try shape_buf.append(allocator, ')');

    var dict_buf: std.ArrayList(u8) = .empty;
    defer dict_buf.deinit(allocator);
    try dict_buf.print(allocator, "{{'descr': '<f4', 'fortran_order': False, 'shape': {s}, }}", .{shape_buf.items});
    const unpadded = 10 + dict_buf.items.len + 1; // +1 for newline
    const pad = (64 - (unpadded % 64)) % 64;
    for (0..pad) |_| try dict_buf.append(allocator, ' ');
    try dict_buf.append(allocator, '\n');

    var header: [10]u8 = undefined;
    @memcpy(header[0..6], "\x93NUMPY");
    header[6] = 1;
    header[7] = 0;
    std.mem.writeInt(u16, header[8..10], @intCast(dict_buf.items.len), .little);

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, &header);
    try file.writeStreamingAll(io, dict_buf.items);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(data));
}
