//! PDB receptor parser, SDF ligand reader/writer, and file IO helpers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

pub const Vec3 = [3]f64;
pub const Vec3f = [3]f32;

pub const ProteinAtom = struct {
    coord: Vec3,
    element: u8, // atomic number
    atom_name: [4]u8,
    atom_name_len: u8,
    res_name: [3]u8,
    chain_id: u8,
    res_seq: i32,
    res_idx: u32, // 0-based unique residue index
    is_hetatm: bool,

    pub fn atomName(self: *const ProteinAtom) []const u8 {
        return self.atom_name[0..self.atom_name_len];
    }

    pub fn resName(self: *const ProteinAtom) []const u8 {
        return self.res_name[0..3];
    }
};

pub const Residue = struct {
    res_name: [3]u8,
    aa_short: u8, // 1-letter code, 'X' if unknown
    aa_token: u8, // Matcha aa_types index (0..20)
    chain_id: u8,
    res_seq: i32,
    ca_coord: Vec3f,
    has_ca: bool,
    atom_start: u32,
    atom_end: u32,
};

pub const Chain = struct {
    id: u8,
    res_start: u32,
    res_end: u32,
};

pub const Receptor = struct {
    allocator: Allocator,
    atoms: []ProteinAtom,
    residues: []Residue,
    chains: []Chain,

    pub fn deinit(self: *Receptor) void {
        self.allocator.free(self.atoms);
        self.allocator.free(self.residues);
        self.allocator.free(self.chains);
        self.* = undefined;
    }

    pub fn center(self: *const Receptor) Vec3 {
        if (self.atoms.len == 0) return .{ 0, 0, 0 };
        var sum: Vec3 = .{ 0, 0, 0 };
        for (self.atoms) |a| {
            sum[0] += a.coord[0];
            sum[1] += a.coord[1];
            sum[2] += a.coord[2];
        }
        const n: f64 = @floatFromInt(self.atoms.len);
        return .{ sum[0] / n, sum[1] / n, sum[2] / n };
    }

    pub fn caCenter(self: *const Receptor) Vec3 {
        var sum: Vec3 = .{ 0, 0, 0 };
        var n: usize = 0;
        for (self.residues) |r| {
            if (!r.has_ca) continue;
            sum[0] += @as(f64, r.ca_coord[0]);
            sum[1] += @as(f64, r.ca_coord[1]);
            sum[2] += @as(f64, r.ca_coord[2]);
            n += 1;
        }
        if (n == 0) return self.center();
        const nf: f64 = @floatFromInt(n);
        return .{ sum[0] / nf, sum[1] / nf, sum[2] / nf };
    }
};

pub const aa_list = [_]u8{ '-', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y' };

pub fn aaShortToToken(aa: u8) u8 {
    for (aa_list, 0..) |c, i| {
        if (c == aa) return @intCast(i);
    }
    return 0;
}

pub fn aaLongToShort(res: []const u8) u8 {
    const r = std.mem.trim(u8, res, " ");
    if (std.mem.eql(u8, r, "ALA")) return 'A';
    if (std.mem.eql(u8, r, "CYS") or std.mem.eql(u8, r, "CYX") or std.mem.eql(u8, r, "CYM")) return 'C';
    if (std.mem.eql(u8, r, "ASP") or std.mem.eql(u8, r, "ASH")) return 'D';
    if (std.mem.eql(u8, r, "GLU") or std.mem.eql(u8, r, "GLH")) return 'E';
    if (std.mem.eql(u8, r, "PHE")) return 'F';
    if (std.mem.eql(u8, r, "GLY")) return 'G';
    if (std.mem.eql(u8, r, "HIS") or std.mem.eql(u8, r, "HID") or std.mem.eql(u8, r, "HIE") or std.mem.eql(u8, r, "HIP")) return 'H';
    if (std.mem.eql(u8, r, "ILE")) return 'I';
    if (std.mem.eql(u8, r, "LYS") or std.mem.eql(u8, r, "LYN")) return 'K';
    if (std.mem.eql(u8, r, "LEU")) return 'L';
    if (std.mem.eql(u8, r, "MET") or std.mem.eql(u8, r, "MSE")) return 'M';
    if (std.mem.eql(u8, r, "ASN")) return 'N';
    if (std.mem.eql(u8, r, "PRO")) return 'P';
    if (std.mem.eql(u8, r, "GLN")) return 'Q';
    if (std.mem.eql(u8, r, "ARG")) return 'R';
    if (std.mem.eql(u8, r, "SER")) return 'S';
    if (std.mem.eql(u8, r, "THR")) return 'T';
    if (std.mem.eql(u8, r, "VAL")) return 'V';
    if (std.mem.eql(u8, r, "TRP")) return 'W';
    if (std.mem.eql(u8, r, "TYR")) return 'Y';
    return 'X';
}

pub fn readFileAlloc(allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    return try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

pub fn writeFile(path: []const u8, data: []const u8) !void {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, data);
}

fn parseElement(elem_col: []const u8, atom_name: []const u8) u8 {
    const e = std.mem.trim(u8, elem_col, " \t\r");
    if (e.len > 0) {
        var buf: [2]u8 = .{ 0, 0 };
        buf[0] = std.ascii.toUpper(e[0]);
        var n: usize = 1;
        if (e.len >= 2 and std.ascii.isAlphabetic(e[1])) {
            buf[1] = std.ascii.toLower(e[1]);
            n = 2;
        }
        if (zchem.element.fromSymbol(buf[0..n])) |z| return z;
        if (n == 2) {
            if (zchem.element.fromSymbol(buf[0..1])) |z| return z;
        }
    }
    const nm = std.mem.trim(u8, atom_name, " ");
    for (nm) |c| {
        if (std.ascii.isAlphabetic(c)) {
            const up = [_]u8{std.ascii.toUpper(c)};
            if (zchem.element.fromSymbol(&up)) |z| return z;
        }
    }
    return 6; // default carbon
}

/// Parse PDB text into a `Receptor` (heavy atoms only; skips altlocs other than ' '/'A'/'1' and skips water).
pub fn parsePdb(allocator: Allocator, text: []const u8, include_hetatm: bool) !Receptor {
    var atoms: std.ArrayList(ProteinAtom) = .empty;
    errdefer atoms.deinit(allocator);
    var residues: std.ArrayList(Residue) = .empty;
    errdefer residues.deinit(allocator);
    var chains: std.ArrayList(Chain) = .empty;
    errdefer chains.deinit(allocator);

    var cur_chain: u8 = 0;
    var cur_res_seq: i32 = std.math.minInt(i32);
    var cur_icode: u8 = 0;
    var cur_res_name: [3]u8 = .{ ' ', ' ', ' ' };
    var have_res = false;
    var have_chain = false;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (std.mem.startsWith(u8, line, "ENDMDL")) break;
        const is_atom = std.mem.startsWith(u8, line, "ATOM  ");
        const is_het = std.mem.startsWith(u8, line, "HETATM");
        if (!is_atom and !(include_hetatm and is_het)) continue;
        if (line.len < 54) continue;

        const altloc = line[16];
        if (altloc != ' ' and altloc != 'A' and altloc != '1') continue;

        const raw_name = line[12..16];
        const raw_res = line[17..20];
        if (std.mem.eql(u8, raw_res, "HOH") or std.mem.eql(u8, raw_res, "WAT") or std.mem.eql(u8, raw_res, "DOD")) continue;

        const elem_col = if (line.len >= 78) line[76..78] else "";
        const z = parseElement(elem_col, raw_name);
        if (z == 1) continue; // skip hydrogens

        const x_str = std.mem.trim(u8, line[30..38], " ");
        const y_str = std.mem.trim(u8, line[38..46], " ");
        const z_str = std.mem.trim(u8, line[46..54], " ");
        const x = std.fmt.parseFloat(f64, x_str) catch continue;
        const y = std.fmt.parseFloat(f64, y_str) catch continue;
        const zc = std.fmt.parseFloat(f64, z_str) catch continue;

        const chain_id = line[21];
        const res_seq = std.fmt.parseInt(i32, std.mem.trim(u8, line[22..26], " "), 10) catch 0;
        const icode = line[26];

        var res_name: [3]u8 = .{ raw_res[0], raw_res[1], raw_res[2] };
        const trimmed_name = std.mem.trim(u8, raw_name, " ");
        var name_buf: [4]u8 = .{ ' ', ' ', ' ', ' ' };
        const name_len: u8 = @intCast(@min(trimmed_name.len, 4));
        @memcpy(name_buf[0..name_len], trimmed_name[0..name_len]);

        if (!have_chain or chain_id != cur_chain) {
            if (have_chain) {
                chains.items[chains.items.len - 1].res_end = @intCast(residues.items.len);
            }
            try chains.append(allocator, .{
                .id = chain_id,
                .res_start = @intCast(residues.items.len),
                .res_end = @intCast(residues.items.len),
            });
            cur_chain = chain_id;
            have_chain = true;
            have_res = false;
        }

        if (!have_res or res_seq != cur_res_seq or icode != cur_icode or !std.mem.eql(u8, &res_name, &cur_res_name)) {
            if (have_res) {
                residues.items[residues.items.len - 1].atom_end = @intCast(atoms.items.len);
            }
            const aa_short = aaLongToShort(&res_name);
            try residues.append(allocator, .{
                .res_name = res_name,
                .aa_short = aa_short,
                .aa_token = aaShortToToken(aa_short),
                .chain_id = chain_id,
                .res_seq = res_seq,
                .ca_coord = .{ @floatCast(x), @floatCast(y), @floatCast(zc) },
                .has_ca = false,
                .atom_start = @intCast(atoms.items.len),
                .atom_end = @intCast(atoms.items.len),
            });
            cur_res_seq = res_seq;
            cur_icode = icode;
            cur_res_name = res_name;
            have_res = true;
        }

        const res_idx: u32 = @intCast(residues.items.len - 1);
        if (std.mem.eql(u8, trimmed_name, "CA") and !residues.items[res_idx].has_ca) {
            residues.items[res_idx].ca_coord = .{ @floatCast(x), @floatCast(y), @floatCast(zc) };
            residues.items[res_idx].has_ca = true;
        }

        try atoms.append(allocator, .{
            .coord = .{ x, y, zc },
            .element = z,
            .atom_name = name_buf,
            .atom_name_len = name_len,
            .res_name = res_name,
            .chain_id = chain_id,
            .res_seq = res_seq,
            .res_idx = res_idx,
            .is_hetatm = is_het,
        });
    }

    if (have_res) {
        residues.items[residues.items.len - 1].atom_end = @intCast(atoms.items.len);
    }
    if (have_chain) {
        chains.items[chains.items.len - 1].res_end = @intCast(residues.items.len);
    }

    return .{
        .allocator = allocator,
        .atoms = try atoms.toOwnedSlice(allocator),
        .residues = try residues.toOwnedSlice(allocator),
        .chains = try chains.toOwnedSlice(allocator),
    };
}

pub fn loadPdbFile(allocator: Allocator, path: []const u8, include_hetatm: bool) !Receptor {
    const text = try readFileAlloc(allocator, path, 256 * 1024 * 1024);
    defer allocator.free(text);
    return try parsePdb(allocator, text, include_hetatm);
}

/// Parse the first molecule from an SDF/Molfile text, remove explicit H, ensure 3D coords exist.
pub fn parseLigandSdf(allocator: Allocator, text: []const u8) !zchem.mol.Mol {
    const end_pos = std.mem.indexOf(u8, text, "$$$$") orelse text.len;
    const block = text[0..end_pos];
    var mol = try zchem.molfile.parse(allocator, block, .{});
    errdefer mol.deinit();
    if (mol.coords == null) return error.NoCoordinates;
    try zchem.hydrogens.removeHs(&mol);
    try zchem.valence.update(&mol, false, null);
    _ = try mol.ringInfo();
    return mol;
}

pub fn loadLigandSdfFile(allocator: Allocator, path: []const u8) !zchem.mol.Mol {
    const text = try readFileAlloc(allocator, path, 64 * 1024 * 1024);
    defer allocator.free(text);
    return try parseLigandSdf(allocator, text);
}

/// Parse all valid molecules from a multi-record SDF (`$$$$` separated) file.
pub fn loadMultiLigandSdfFile(allocator: Allocator, path: []const u8) ![]zchem.mol.Mol {
    const text = try readFileAlloc(allocator, path, 256 * 1024 * 1024);
    defer allocator.free(text);
    var mols: std.ArrayList(zchem.mol.Mol) = .empty;
    errdefer {
        for (mols.items) |*m| m.deinit();
        mols.deinit(allocator);
    }
    var it = std.mem.splitSequence(u8, text, "$$$$");
    while (it.next()) |raw_rec| {
        const rec = std.mem.trim(u8, raw_rec, " \t\r\n");
        if (rec.len < 20) continue;
        // Preserve leading newline/blank title lines from molfile if stripped
        const start_slice = if (std.mem.indexOf(u8, raw_rec, "\n")) |nl| blk: {
            if (std.mem.trim(u8, raw_rec[0..nl], "\r").len == 0) break :blk raw_rec[nl + 1 ..];
            break :blk raw_rec;
        } else raw_rec;
        if (start_slice.len < 20) continue;
        var mol = zchem.molfile.parse(allocator, start_slice, .{}) catch continue;
        errdefer mol.deinit();
        if (mol.atoms.items.len == 0 or mol.coords == null) {
            mol.deinit();
            continue;
        }
        zchem.hydrogens.removeHs(&mol) catch {
            mol.deinit();
            continue;
        };
        zchem.valence.update(&mol, false, null) catch {
            mol.deinit();
            continue;
        };
        _ = mol.ringInfo() catch {
            mol.deinit();
            continue;
        };
        try mols.append(allocator, mol);
    }
    return try mols.toOwnedSlice(allocator);
}

pub fn freeMols(allocator: Allocator, mols: []zchem.mol.Mol) void {
    for (mols) |*m| m.deinit();
    allocator.free(mols);
}

pub const SdfProp = struct {
    name: []const u8,
    value: []const u8,
};

pub fn appendSdfRecord(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    mol_template: *const zchem.mol.Mol,
    coords: []const Vec3,
    name: []const u8,
    props: []const SdfProp,
) !void {
    var m = try mol_template.clone(allocator);
    defer m.deinit();
    if (m.coords == null) {
        m.coords = try allocator.alloc(zchem.mol.Coord, m.atoms.items.len);
        m.coords_3d = true;
    }
    for (coords, 0..) |c, i| {
        if (i < m.coords.?.len) m.coords.?[i] = c;
    }
    const block = try zchem.molfile.write(allocator, &m, .{ .name = name, .generate_coords = false });
    defer allocator.free(block);
    try out.appendSlice(allocator, block);
    if (block.len == 0 or block[block.len - 1] != '\n') try out.append(allocator, '\n');
    for (props) |p| {
        try out.print(allocator, ">  <{s}>\n{s}\n\n", .{ p.name, p.value });
    }
    try out.appendSlice(allocator, "$$$$\n");
}

pub fn molCenter(mol: *const zchem.mol.Mol) Vec3 {
    const coords = mol.coords orelse return .{ 0, 0, 0 };
    if (coords.len == 0) return .{ 0, 0, 0 };
    var s: Vec3 = .{ 0, 0, 0 };
    for (coords) |c| {
        s[0] += c[0];
        s[1] += c[1];
        s[2] += c[2];
    }
    const n: f64 = @floatFromInt(coords.len);
    return .{ s[0] / n, s[1] / n, s[2] / n };
}

pub fn rmsd(a: []const Vec3, b: []const Vec3) f64 {
    if (a.len == 0 or a.len != b.len) return std.math.inf(f64);
    var sum: f64 = 0.0;
    for (a, b) |pa, pb| {
        const dx = pa[0] - pb[0];
        const dy = pa[1] - pb[1];
        const dz = pa[2] - pb[2];
        sum += dx * dx + dy * dy + dz * dz;
    }
    return @sqrt(sum / @as(f64, @floatFromInt(a.len)));
}

test "parsePdb basic" {
    const sample =
        \\ATOM      1  N   ALA A   1      10.000  20.000  30.000  1.00  0.00           N
        \\ATOM      2  CA  ALA A   1      11.000  20.500  30.500  1.00  0.00           C
        \\ATOM      3  H   ALA A   1       9.500  20.000  30.000  1.00  0.00           H
        \\ATOM      4  CB  ALA A   1      11.500  21.500  29.500  1.00  0.00           C
        \\ATOM      5  CA  GLY A   2      14.000  22.000  31.000  1.00  0.00           C
        \\END
    ;
    var rec = try parsePdb(std.testing.allocator, sample, false);
    defer rec.deinit();
    try std.testing.expectEqual(@as(usize, 4), rec.atoms.len);
    try std.testing.expectEqual(@as(usize, 2), rec.residues.len);
    try std.testing.expectEqual(@as(usize, 1), rec.chains.len);
    try std.testing.expectEqual(@as(u8, 'A'), rec.residues[0].aa_short);
    try std.testing.expectEqual(@as(u8, 1), rec.residues[0].aa_token);
    try std.testing.expectEqual(@as(u8, 'G'), rec.residues[1].aa_short);
    try std.testing.expectEqual(@as(u8, 6), rec.residues[1].aa_token);
    try std.testing.expect(rec.residues[0].has_ca);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), rec.residues[0].ca_coord[0], 1e-5);
}
