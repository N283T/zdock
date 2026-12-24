//! Molecules from peptide and nucleic acid sequences, and sequences from
//! such molecules, after RDKit's `SequenceParsers.cpp` and
//! `SequenceWriters.cpp` (`MolFromSequence`, `MolFromFASTA`, `MolFromHELM`,
//! `MolToSequence`, `MolToFASTA`, `MolToHELM`; NextMove Software and Greg
//! Landrum).
//!
//! The reader builds the molecular graph of the chain from fixed residue
//! templates, without hydrogen atoms (L or D amino acids with their
//! tetrahedral marks, the sugar of RNA or DNA with its bases; a free
//! C-terminus is a carboxylic acid with an `OXT` atom, a free 5' end an
//! alcohol). There are no coordinates.
//!
//! Which residue an atom belongs to is kept in a side table, `AtomInfo`
//! (what RDKit keeps in `AtomPDBResidueInfo`), one row per atom of
//! `Sequence.mol`; the writers read the sequence back from it, so only a
//! molecule from these readers (with its table) can be written.
//!
//! Flavors of `fromSequence` and `fromFasta` are RDKit's: 0 protein (upper
//! case letters), 1 protein with lower case letters for D amino acids, 2 to
//! 5 RNA (3 with a 5' phosphate, 4 with a 3' phosphate, 5 with both), 6 to 9
//! the same for DNA. `.` ends a chain; blanks end a chain without a
//! terminus.
//!
//! HELM covers peptides (`PEPTIDE1{A.[dC].G}$$$$`, with the terminal caps
//! `[ac]` and `[am]`) and RNA or DNA (`RNA1{R(A)P.R(C)}$$$$`), and between
//! peptides the connections `PEPTIDE1,PEPTIDE1,1:R1-5:R2` (a cyclic bond) and
//! `...,2:R3-7:R3` (a disulfide bridge). As in RDKit, a quirk of the
//! writer is kept: `MolToSequence` never writes `.` between chains.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const builder = @import("builder.zig");
const sanitize_mod = @import("sanitize.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const ChiralTag = mol_mod.ChiralTag;
const BondOrder = mol_mod.BondOrder;

pub const Error = error{
    /// The text is not a sequence of the flavor, or not valid HELM.
    InvalidSequence,
    /// The molecule cannot be written in this notation.
    NotWritable,
} || sanitize_mod.SanitizeError;

/// What RDKit stores per atom as `AtomPDBResidueInfo`.
pub const AtomInfo = struct {
    /// The PDB atom name, four characters (` CA `).
    name: [4]u8,
    /// The residue name, three characters (`ALA`, `  A`, ` DA`).
    residue: [3]u8,
    chain: u8,
    number: i32,
    hetero: bool = false,

    fn nameIs(self: AtomInfo, text: []const u8) bool {
        return std.mem.eql(u8, &self.name, text);
    }

    fn residueIs(self: AtomInfo, text: []const u8) bool {
        return std.mem.eql(u8, &self.residue, text);
    }

    fn sameResidue(self: AtomInfo, other: AtomInfo) bool {
        return self.number == other.number and self.chain == other.chain and
            std.mem.eql(u8, &self.residue, &other.residue);
    }
};

/// A molecule with the residue of each of its atoms.
pub const Sequence = struct {
    allocator: Allocator,
    mol: Mol,
    /// One row per atom of `mol`.
    info: []AtomInfo,
    /// The title of a FASTA record.
    name: ?[]u8 = null,

    pub fn deinit(self: *Sequence) void {
        self.mol.deinit();
        self.allocator.free(self.info);
        if (self.name) |n| self.allocator.free(n);
        self.* = undefined;
    }

    /// `MolToSequence`: one letter per residue (the `CA` or `C1'` atoms).
    pub fn toSequence(self: *const Sequence, allocator: Allocator) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (self.info) |info| {
            if (info.nameIs(" CA ")) {
                try out.append(allocator, aaLetter(info));
            } else if (info.nameIs(" C1'")) {
                try out.append(allocator, naLetter(info));
            }
        }
        return out.toOwnedSlice(allocator);
    }

    /// `MolToFASTA`: the sequence under a title line; empty without residues.
    pub fn toFasta(self: *const Sequence, allocator: Allocator) Allocator.Error![]u8 {
        const seq = try self.toSequence(allocator);
        defer allocator.free(seq);
        if (seq.len == 0) return allocator.alloc(u8, 0);
        return std.fmt.allocPrint(allocator, ">{s}\n{s}\n", .{ self.name orelse "", seq });
    }

    /// `MolToHELM`. `error.NotWritable` where RDKit returns an empty string.
    pub fn toHelm(self: *const Sequence, allocator: Allocator) (Allocator.Error || error{NotWritable})![]u8 {
        return writeHelm(allocator, self);
    }
};

// ---------------------------------------------------------------------------
// Residue templates.

const Residue = struct {
    code: []const u8,
    /// +1: L, -1: D, 0: no mark at the alpha carbon.
    ld: i2 = 1,
    hetero: bool = false,
    /// Atoms after the backbone `N CA C O CB`, the first of them numbered 1
    /// (CB is 0).
    side: []const u8 = "",
    /// Bonds between atoms by number (`N` is the backbone nitrogen): `-`
    /// single, `=` double.
    bonds: []const u8 = "",
    /// An extra tetrahedral mark: atom number and tag.
    mark: ?struct { u8, ChiralTag } = null,
    /// Number of the atom that is R3 (a sulfur that can form a disulfide).
    r3: ?u8 = null,
};

const residues = [_]Residue{
    .{ .code = "ALA" },
    .{ .code = "ARG", .side = "CG CD NE CZ NH1 NH2", .bonds = "0-1 1-2 2-3 3-4 4=5 4-6" },
    .{ .code = "ASP", .side = "CG OD1 OD2", .bonds = "0-1 1=2 1-3" },
    .{ .code = "ASN", .side = "CG OD1 ND2", .bonds = "0-1 1=2 1-3" },
    .{ .code = "ABA", .hetero = true, .side = "CG", .bonds = "0-1" },
    .{ .code = "CYS", .side = "SG", .bonds = "0-1", .r3 = 1 },
    .{ .code = "DAL", .ld = -1, .hetero = true },
    .{ .code = "DAR", .ld = -1, .side = "CG CD NE CZ NH1 NH2", .bonds = "0-1 1-2 2-3 3-4 4=5 4-6" },
    .{ .code = "DAS", .ld = -1, .side = "CG OD1 OD2", .bonds = "0-1 1=2 1-3" },
    .{ .code = "DCY", .ld = -1, .hetero = true, .side = "SG", .bonds = "0-1", .r3 = 1 },
    .{ .code = "DGL", .ld = -1, .side = "CG CD OE1 OE2", .bonds = "0-1 1-2 2=3 2-4" },
    .{ .code = "DGN", .ld = -1, .side = "CG CD OE1 NE2", .bonds = "0-1 1-2 2=3 2-4" },
    .{ .code = "DHI", .ld = -1, .hetero = true, .side = "CG ND1 CD2 CE1 NE2", .bonds = "0-1 1-2 2=4 4-5 5-3 3=1" },
    .{ .code = "DIL", .ld = -1, .side = "CG1 CG2 CD1", .bonds = "0-1 0-2 2-3", .mark = .{ 0, .ccw } },
    .{ .code = "DLE", .ld = -1, .side = "CG CD1 CD2", .bonds = "0-1 1-2 1-3" },
    .{ .code = "DLY", .ld = -1, .side = "CG CD CE NZ", .bonds = "0-1 1-2 2-3 3-4" },
    .{ .code = "DPN", .ld = -1, .hetero = true, .side = "CG CD1 CD2 CE1 CE2 CZ", .bonds = "0-1 1=2 2-4 4=6 6-5 5=3 3-1" },
    .{ .code = "DPR", .ld = -1, .side = "CG CD", .bonds = "0-1 1-2 2-N" },
    .{ .code = "DSG", .ld = -1, .side = "CG OD1 ND2", .bonds = "0-1 1=2 1-3" },
    .{ .code = "DSN", .ld = -1, .side = "OG", .bonds = "0-1" },
    .{ .code = "DTH", .ld = -1, .side = "OG1 CG2", .bonds = "0-1 0-2", .mark = .{ 0, .cw } },
    .{ .code = "DTR", .ld = -1, .side = "CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", .bonds = "0-1 1=2 1-3 2-4 3=5 3-6 4-5 5-7 6=8 7=9 8-9" },
    .{ .code = "DTY", .ld = -1, .side = "CG CD1 CD2 CE1 CE2 CZ OH", .bonds = "0-1 1=2 2-4 4=6 6-5 5=3 3-1 6-7" },
    .{ .code = "DVA", .ld = -1, .hetero = true, .side = "CG1 CG2", .bonds = "0-1 0-2" },
    .{ .code = "GLN", .side = "CG CD OE1 NE2", .bonds = "0-1 1-2 2=3 2-4" },
    .{ .code = "GLU", .side = "CG CD OE1 OE2", .bonds = "0-1 1-2 2=3 2-4" },
    .{ .code = "HIS", .side = "CG ND1 CD2 CE1 NE2", .bonds = "0-1 1-2 2=4 4-5 5-3 3=1" },
    .{ .code = "ILE", .side = "CG1 CG2 CD1", .bonds = "0-1 0-2 2-3", .mark = .{ 0, .cw } },
    .{ .code = "LEU", .side = "CG CD1 CD2", .bonds = "0-1 1-2 1-3" },
    .{ .code = "LYS", .side = "CG CD CE NZ", .bonds = "0-1 1-2 2-3 3-4" },
    .{ .code = "MET", .side = "CG SD CE", .bonds = "0-1 1-2 2-3" },
    .{ .code = "MED", .ld = -1, .hetero = true, .side = "CG SD CE", .bonds = "0-1 1-2 2-3" },
    .{ .code = "MSE", .hetero = true, .side = "CG SE CE", .bonds = "0-1 1-2 2-3" },
    .{ .code = "NLE", .hetero = true, .side = "CG CD CE", .bonds = "0-1 1-2 2-3" },
    .{ .code = "NVA", .hetero = true, .side = "CG CD", .bonds = "0-1 1-2" },
    .{ .code = "ORN", .hetero = true, .side = "CG CD NE", .bonds = "0-1 1-2 2-3" },
    .{ .code = "PHE", .side = "CG CD1 CD2 CE1 CE2 CZ", .bonds = "0-1 1=2 2-4 4=6 6-5 5=3 3-1" },
    .{ .code = "PRO", .side = "CG CD", .bonds = "0-1 1-2 2-N" },
    .{ .code = "PCA", .hetero = true, .side = "CG CD OE", .bonds = "0-1 1-2 2-N 2=3" },
    .{ .code = "SER", .side = "OG", .bonds = "0-1" },
    .{ .code = "THR", .side = "OG1 CG2", .bonds = "0-1 0-2", .mark = .{ 0, .ccw } },
    .{ .code = "TRP", .side = "CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", .bonds = "0-1 1=2 1-3 2-4 3=5 3-6 4-5 5-7 6=8 7=9 8-9" },
    .{ .code = "TYR", .side = "CG CD1 CD2 CE1 CE2 CZ OH", .bonds = "0-1 1=2 2-4 4=6 6-5 5=3 3-1 6-7" },
    .{ .code = "VAL", .side = "CG1 CG2", .bonds = "0-1 0-2" },
};

fn findResidue(code: []const u8) ?Residue {
    for (residues) |r| {
        if (std.mem.eql(u8, r.code, code)) return r;
    }
    return null;
}

/// Elements as `CreateAAAtom` reads them from the PDB atom name.
fn elementOf(name: [4]u8) u8 {
    if (name[0] == ' ') {
        return switch (name[1]) {
            'C' => 6,
            'N' => 7,
            'O' => 8,
            'P' => 15,
            'S' => 16,
            else => 0,
        };
    }
    if (name[0] == 'S' and name[1] == 'E') return 34;
    return 0;
}

/// `" CG "` from `"CG"`, `" CD1"` from `"CD1"`, `"SE  "` from `"SE"`.
fn padName(name: []const u8) [4]u8 {
    var out: [4]u8 = @splat(' ');
    const start: usize = if (std.mem.eql(u8, name, "SE")) 0 else 1;
    @memcpy(out[start..][0..name.len], name);
    return out;
}

const Monomer = struct {
    r1: ?u32 = null,
    r2: ?u32 = null,
    r3: ?u32 = null,
    oxt: ?u32 = null,
};

const RawAtom = struct {
    info: AtomInfo,
    atomic_num: u8,
    chiral: ChiralTag = .none,
    removed: bool = false,
};

const RawBond = struct {
    begin: u32,
    end: u32,
    order: BondOrder,
    removed: bool = false,
};

/// What `AtomPDBResidueInfo info` is in RDKit's loops, and the atoms made.
const Chain = struct {
    gpa: Allocator,
    atoms: std.ArrayList(RawAtom) = .empty,
    bonds: std.ArrayList(RawBond) = .empty,
    chain: u8 = 'A',
    number: i32 = 0,
    residue: [3]u8 = "   ".*,
    hetero: bool = false,

    fn deinit(self: *Chain) void {
        self.atoms.deinit(self.gpa);
        self.bonds.deinit(self.gpa);
    }

    fn atom(self: *Chain, name: []const u8) Allocator.Error!u32 {
        const padded = if (name.len == 4) name[0..4].* else padName(name);
        try self.atoms.append(self.gpa, .{
            .atomic_num = elementOf(padded),
            .info = .{ .name = padded, .residue = self.residue, .chain = self.chain, .number = self.number, .hetero = self.hetero },
        });
        return @intCast(self.atoms.items.len - 1);
    }

    fn bond(self: *Chain, begin: u32, end: u32, order: u8) Allocator.Error!void {
        try self.bonds.append(self.gpa, .{ .begin = begin, .end = end, .order = if (order == 2) .double else .single });
    }

    fn setResidue(self: *Chain, name: []const u8, hetero: bool) void {
        self.number += 1;
        self.hetero = hetero;
        @memcpy(&self.residue, name[0..3]);
    }

    /// `CreateAABackbone`: N, CA, C, O, CB.
    fn backbone(self: *Chain, ld: i2) Allocator.Error!struct { n: u32, c: u32, cb: u32 } {
        const n = try self.atom(" N  ");
        const ca = try self.atom(" CA ");
        const c = try self.atom(" C  ");
        const o = try self.atom(" O  ");
        const cb = try self.atom(" CB ");
        try self.bond(n, ca, 1);
        try self.bond(ca, c, 1);
        try self.bond(c, o, 2);
        try self.bond(ca, cb, 1);
        if (ld > 0) self.atoms.items[ca].chiral = .ccw;
        if (ld < 0) self.atoms.items[ca].chiral = .cw;
        return .{ .n = n, .c = c, .cb = cb };
    }

    /// `CreateAminoAcid` for the three-letter code `code`.
    fn aminoAcid(self: *Chain, code: []const u8) Error!Monomer {
        if (std.mem.eql(u8, code, "GLY")) {
            self.setResidue(code, false);
            const n = try self.atom(" N  ");
            const ca = try self.atom(" CA ");
            const c = try self.atom(" C  ");
            const o = try self.atom(" O  ");
            try self.bond(n, ca, 1);
            try self.bond(ca, c, 1);
            try self.bond(c, o, 2);
            return .{ .r1 = n, .r2 = c };
        }
        if (std.mem.eql(u8, code, "SAR")) {
            self.setResidue(code, true);
            const n = try self.atom(" N  ");
            const ca = try self.atom(" CA ");
            const c = try self.atom(" C  ");
            const o = try self.atom(" O  ");
            const cn = try self.atom(" CN ");
            try self.bond(n, ca, 1);
            try self.bond(ca, c, 1);
            try self.bond(c, o, 2);
            try self.bond(n, cn, 1);
            return .{ .r1 = n, .r2 = c };
        }
        if (std.mem.eql(u8, code, "ACE")) {
            self.setResidue(code, true);
            const c = try self.atom(" C  ");
            const o = try self.atom(" O  ");
            const ch3 = try self.atom(" CH3");
            try self.bond(c, ch3, 1);
            try self.bond(c, o, 2);
            return .{ .r2 = c };
        }
        const res = findResidue(code) orelse return error.InvalidSequence;
        self.setResidue(code, res.hetero);
        const bb = try self.backbone(res.ld);
        var ids: [12]u32 = undefined;
        ids[0] = bb.cb;
        var count: usize = 1;
        var names = std.mem.tokenizeScalar(u8, res.side, ' ');
        while (names.next()) |name| : (count += 1) ids[count] = try self.atom(name);
        try self.bondList(res.bonds, ids[0..count], bb.n);
        if (res.mark) |m| self.atoms.items[ids[m[0]]].chiral = m[1];
        return .{ .r1 = bb.n, .r2 = bb.c, .r3 = if (res.r3) |k| ids[k] else null };
    }

    /// `CreateNucleicAcid`; `name` is the residue name (`  A`, ` DC`).
    fn nucleicAcid(self: *Chain, name: []const u8, p_cap5: bool) Error!Monomer {
        self.setResidue(name, false);
        var ids: [24]u32 = undefined;
        var r1: u32 = undefined;
        if (self.number > 1) {
            ids[1] = try self.atom(" P  ");
            ids[2] = try self.atom(" OP1");
            ids[3] = try self.atom(" OP2");
            ids[4] = try self.atom(" O5'");
            try self.bond(ids[1], ids[2], 2);
            try self.bond(ids[1], ids[3], 1);
            try self.bond(ids[1], ids[4], 1);
            r1 = ids[1];
        } else if (p_cap5) {
            ids[0] = try self.atom(" OP3");
            ids[1] = try self.atom(" P  ");
            ids[2] = try self.atom(" OP1");
            ids[3] = try self.atom(" OP2");
            ids[4] = try self.atom(" O5'");
            try self.bond(ids[0], ids[1], 1);
            try self.bond(ids[1], ids[2], 2);
            try self.bond(ids[1], ids[3], 1);
            try self.bond(ids[1], ids[4], 1);
            r1 = ids[0];
        } else {
            ids[4] = try self.atom(" O5'");
            r1 = ids[4];
        }
        ids[5] = try self.atom(" C5'");
        ids[6] = try self.atom(" C4'");
        ids[7] = try self.atom(" O4'");
        ids[8] = try self.atom(" C3'");
        ids[9] = try self.atom(" O3'");
        ids[10] = try self.atom(" C2'");
        try self.bond(ids[4], ids[5], 1);
        try self.bond(ids[5], ids[6], 1);
        try self.bond(ids[6], ids[7], 1);
        try self.bond(ids[6], ids[8], 1);
        try self.bond(ids[8], ids[9], 1);
        try self.bond(ids[8], ids[10], 1);
        self.atoms.items[ids[6]].chiral = .cw;
        self.atoms.items[ids[8]].chiral = .cw;
        if (name[1] == ' ') {
            ids[11] = try self.atom(" O2'");
            ids[12] = try self.atom(" C1'");
            try self.bond(ids[10], ids[11], 1);
            try self.bond(ids[7], ids[12], 1);
            try self.bond(ids[10], ids[12], 1);
            self.atoms.items[ids[10]].chiral = .cw;
        } else {
            ids[12] = try self.atom(" C1'");
            try self.bond(ids[7], ids[12], 1);
            try self.bond(ids[10], ids[12], 1);
        }
        const c1 = ids[12];
        const bases = switch (name[2]) {
            'A' => .{ "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4", "0-1 0-9 1=2 2-3 3-4 3=9 4-5 4=6 6-7 7=8 8-9" },
            'C' => .{ "N1 C2 O2 N3 C4 N4 C5 C6", "0-1 0-7 1=2 1-3 3=4 4-5 4-6 6=7" },
            'G' => .{ "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4", "0-1 0-10 1=2 2-3 3-4 3=10 4=5 4-6 6-7 7-8 7=9 9-10" },
            'T' => .{ "N1 C2 O2 N3 C4 O4 C5 C7 C6", "0-1 0-8 1=2 1-3 3-4 4=5 4-6 6-7 6=8" },
            'U' => .{ "N1 C2 O2 N3 C4 O4 C5 C6", "0-1 0-7 1=2 1-3 3-4 4=5 4-6 6=7" },
            else => return error.InvalidSequence,
        };
        var base_ids: [12]u32 = undefined;
        var count: usize = 0;
        var tokens = std.mem.tokenizeScalar(u8, bases[0], ' ');
        while (tokens.next()) |atom_name| : (count += 1) base_ids[count] = try self.atom(atom_name);
        try self.bond(c1, base_ids[0], 1);
        try self.bondList(bases[1], base_ids[0..count], null);
        self.atoms.items[c1].chiral = .ccw;
        return .{ .r1 = r1, .r2 = ids[9] };
    }

    /// Bonds from a list such as `0-1 1=2 2-N`: numbers index `ids`, `N`
    /// is `n`.
    fn bondList(self: *Chain, list: []const u8, ids: []const u32, n: ?u32) Allocator.Error!void {
        var tokens = std.mem.tokenizeScalar(u8, list, ' ');
        while (tokens.next()) |token| {
            const k = std.mem.indexOfAny(u8, token, "-=").?;
            const first = ids[std.fmt.parseInt(usize, token[0..k], 10) catch unreachable];
            const second = if (token[k + 1] == 'N') n.? else ids[std.fmt.parseInt(usize, token[k + 1 ..], 10) catch unreachable];
            try self.bond(first, second, if (token[k] == '=') 2 else 1);
        }
    }
};

fn pcap3(c: *Chain, prev: u32) Allocator.Error!void {
    c.setResidue("2PO", true);
    const p = try c.atom(" P  ");
    const op1 = try c.atom(" OP1");
    const op2 = try c.atom(" OP2");
    const op3 = try c.atom(" OP3");
    try c.bond(prev, p, 1);
    try c.bond(p, op1, 2);
    try c.bond(p, op2, 1);
    try c.bond(p, op3, 1);
}

// ---------------------------------------------------------------------------
// Reading.

pub const ReadOptions = struct {
    /// Check valences and perceive aromaticity and stereo (RDKit's
    /// `sanitize`). Without it the molecule is the bare graph.
    sanitize: bool = true,
};

/// The molecule of a finished chain: removed atoms dropped, the rest in
/// order, with RDKit's tetrahedral marks (relative to the bond order).
fn finish(allocator: Allocator, c: *Chain, options: ReadOptions) Error!Sequence {
    const gpa = allocator;
    const map = try gpa.alloc(u32, c.atoms.items.len);
    defer gpa.free(map);
    var kept: u32 = 0;
    for (c.atoms.items, 0..) |a, i| {
        map[i] = if (a.removed) mol_mod.removed_atom else kept;
        if (!a.removed) kept += 1;
    }
    const info = try gpa.alloc(AtomInfo, kept);
    errdefer gpa.free(info);
    var m = Mol.init(gpa);
    errdefer m.deinit();
    for (c.atoms.items) |a| {
        if (a.removed) continue;
        info[m.numAtoms()] = a.info;
        _ = try m.addAtom(.{ .atomic_num = a.atomic_num, .chiral_tag = a.chiral });
    }
    for (c.bonds.items) |b| {
        if (b.removed) continue;
        _ = try m.addBond(map[b.begin], map[b.end], b.order);
    }
    if (options.sanitize) try builder.perceive(gpa, &m, .{});
    return .{ .allocator = gpa, .mol = m, .info = info };
}

const l_letters = "ACDEFGHIKLMNPQRSTVWY";
const l_names = [20][]const u8{
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
};
const d_names = [20][]const u8{
    "DAL", "DCY", "DAS", "DGL", "DPN", "GLY", "DHI", "DIL", "DLY", "DLE",
    "MED", "DSG", "DPR", "DGN", "DAR", "DSN", "DTH", "DVA", "DTR", "DTY",
};

fn aminoAcidSequence(c: *Chain, text: []const u8, lower_d: bool) Error!void {
    var prev: ?u32 = null;
    for (text) |ch| {
        if (ch == 0) break;
        var monomer: Monomer = .{};
        switch (ch) {
            '\n', '\r', '-' => continue,
            ' ', '\t' => {},
            '.' => {
                if (prev) |p| {
                    const oxt = try c.atom(" OXT");
                    try c.bond(p, oxt, 1);
                    if (c.chain < 'Z') c.chain += 1;
                    c.number = 0;
                    prev = null;
                }
                continue;
            },
            else => {
                const upper = std.ascii.toUpper(ch);
                const k = std.mem.indexOfScalar(u8, l_letters, upper) orelse return error.InvalidSequence;
                const lower = std.ascii.isLower(ch);
                // `g` is glycine whatever the flavor.
                monomer = try c.aminoAcid(if (lower and lower_d) d_names[k] else l_names[k]);
            },
        }
        if (prev != null and monomer.r1 != null) try c.bond(prev.?, monomer.r1.?, 1);
        prev = monomer.r2;
    }
    if (prev) |p| {
        const oxt = try c.atom(" OXT");
        try c.bond(p, oxt, 1);
    }
}

fn nucleicAcidSequence(c: *Chain, text: []const u8, dna: bool, p_cap5: bool, p_cap3: bool) Error!void {
    var prev: ?u32 = null;
    for (text) |ch| {
        if (ch == 0) break;
        var monomer: Monomer = .{};
        switch (ch) {
            '\n', '\r', '-' => continue,
            ' ', '\t' => {},
            '.' => {
                if (prev) |p| {
                    if (p_cap3) try pcap3(c, p);
                    if (c.chain < 'Z') c.chain += 1;
                    c.number = 0;
                }
                prev = null;
                continue;
            },
            else => {
                const base = std.ascii.toUpper(ch);
                if (std.mem.indexOfScalar(u8, "ACGTU", base) == null) return error.InvalidSequence;
                const name = [3]u8{ ' ', if (dna) 'D' else ' ', base };
                monomer = try c.nucleicAcid(&name, p_cap5);
            },
        }
        if (prev != null and monomer.r1 != null) try c.bond(prev.?, monomer.r1.?, 1);
        prev = monomer.r2;
    }
    if (prev) |p| {
        if (p_cap3) try pcap3(c, p);
    }
}

/// `MolFromSequence`: `flavor` 0 to 9 as described at the top of the file.
pub fn fromSequence(allocator: Allocator, text: []const u8, flavor: u8, options: ReadOptions) Error!Sequence {
    var c: Chain = .{ .gpa = allocator };
    defer c.deinit();
    switch (flavor) {
        0, 1 => try aminoAcidSequence(&c, text, flavor == 1),
        2...9 => {
            const k = (flavor - 2) % 4;
            try nucleicAcidSequence(&c, text, flavor >= 6, k == 1 or k == 3, k == 2 or k == 3);
        },
        else => return error.InvalidSequence,
    }
    return finish(allocator, &c, options);
}

/// `MolFromFASTA`: a title line starting with `>` is optional.
pub fn fromFasta(allocator: Allocator, text: []const u8, flavor: u8, options: ReadOptions) Error!Sequence {
    var body = text;
    var title: []const u8 = "";
    if (text.len > 0 and text[0] == '>') {
        const end = std.mem.indexOfAny(u8, text, "\r\n") orelse text.len;
        title = text[1..end];
        body = text[end..];
    }
    var result = try fromSequence(allocator, body, flavor, options);
    errdefer result.deinit();
    if (title.len > 0) result.name = try allocator.dupe(u8, title);
    return result;
}

const helm_monomers = [_][2][]const u8{
    .{ "A", "ALA" },   .{ "Abu", "ABA" }, .{ "C", "CYS" },   .{ "D", "ASP" },  .{ "E", "GLU" },
    .{ "F", "PHE" },   .{ "G", "GLY" },   .{ "Glp", "PCA" }, .{ "H", "HIS" },  .{ "I", "ILE" },
    .{ "K", "LYS" },   .{ "L", "LEU" },   .{ "M", "MET" },   .{ "N", "ASN" },  .{ "Nal", "NAL" },
    .{ "Nle", "NLE" }, .{ "Nva", "NVA" }, .{ "Orn", "ORN" }, .{ "P", "PRO" },  .{ "Q", "GLN" },
    .{ "R", "ARG" },   .{ "S", "SER" },   .{ "Sar", "SAR" }, .{ "T", "THR" },  .{ "V", "VAL" },
    .{ "W", "TRP" },   .{ "Y", "TYR" },   .{ "dA", "DAL" },  .{ "dC", "DCY" }, .{ "dD", "DAS" },
    .{ "dE", "DGL" },  .{ "dF", "DPN" },  .{ "dH", "DHI" },  .{ "dI", "DIL" }, .{ "dK", "DLY" },
    .{ "dL", "DLE" },  .{ "dM", "MED" },  .{ "dN", "DSG" },  .{ "dP", "DPR" }, .{ "dQ", "DGN" },
    .{ "dR", "DAR" },  .{ "dS", "DSN" },  .{ "dT", "DTH" },  .{ "dV", "DVA" }, .{ "dW", "DTR" },
    .{ "dY", "DTY" },  .{ "seC", "MSE" },
};

fn helmMonomer(id: []const u8) ?[]const u8 {
    for (helm_monomers) |m| {
        if (std.mem.eql(u8, m[0], id)) return m[1];
    }
    return null;
}

const HelmPick = struct { residue: []const u8, next: usize };

/// One monomer of the text, a letter or `[id]`.
fn helmPeptideMonomerAt(text: []const u8, pos: usize) ?HelmPick {
    var p = pos;
    if (at(text, p) == '[') {
        p += 1;
        const start = p;
        while (std.ascii.isAlphanumeric(at(text, p))) p += 1;
        if (at(text, p) != ']') return null;
        const name = helmMonomer(text[start..p]) orelse return null;
        return .{ .residue = name, .next = p + 1 };
    }
    const letter = at(text, p);
    const k = std.mem.indexOfScalar(u8, l_letters, letter) orelse return null;
    return .{ .residue = l_names[k], .next = p + 1 };
}

fn at(text: []const u8, i: usize) u8 {
    return if (i < text.len) text[i] else 0;
}

fn startsWith(text: []const u8, pos: usize, prefix: []const u8) bool {
    return pos <= text.len and std.mem.startsWith(u8, text[pos..], prefix);
}

fn peptideBody(c: *Chain, text: []const u8, start: usize, chain: u8, vseq: *std.ArrayList(Monomer)) Error!?usize {
    var ptr = start;
    if (at(text, ptr) == '}') return ptr;
    c.chain = chain;
    c.number = 0;
    var len: usize = 0;

    if (startsWith(text, ptr, "[ac]")) {
        if (at(text, ptr + 4) != '.') return null;
        c.number = -2;
        try vseq.append(c.gpa, try c.aminoAcid("ACE"));
        c.number = 0;
        ptr += 5;
        len = 1;
    }
    while (true) {
        const found = helmPeptideMonomerAt(text, ptr) orelse return null;
        ptr = found.next;
        const curr: Monomer = if (std.mem.eql(u8, found.residue, "NAL")) blk: {
            c.setResidue("NAL", true);
            break :blk .{};
        } else try c.aminoAcid(found.residue);
        if (len > 0 and vseq.items[len - 1].r2 != null and curr.r1 != null) {
            try c.bond(vseq.items[len - 1].r2.?, curr.r1.?, 1);
            vseq.items[len - 1].r2 = null;
        }
        try vseq.append(c.gpa, curr);
        len += 1;

        if (at(text, ptr) == '.') {
            if (startsWith(text, ptr + 1, "[am]}")) {
                const last = vseq.items[len - 1].r2 orelse return null;
                c.setResidue("NH2", true);
                const n = try c.atom(" N  ");
                try c.bond(last, n, 1);
                vseq.items[len - 1].r2 = null;
                try vseq.append(c.gpa, .{});
                len += 1;
                return ptr + 5;
            }
            ptr += 1;
        } else if (at(text, ptr) == '}') {
            const last = vseq.items[len - 1].r2 orelse return null;
            const oxt = try c.atom(" OXT");
            try c.bond(last, oxt, 1);
            vseq.items[len - 1].oxt = oxt;
            return ptr;
        } else return null;
    }
}

fn nucleicBody(c: *Chain, text: []const u8, start: usize, chain: u8) Error!?usize {
    var ptr = start;
    if (at(text, ptr) == '}') return ptr;
    c.chain = chain;
    c.number = 0;
    var p_cap5 = false;
    var prev: ?u32 = null;
    if (at(text, ptr) == 'P') {
        p_cap5 = true;
        ptr += 1;
        if (at(text, ptr) == '.') ptr += 1;
    }
    while (true) {
        var name: ?[3]u8 = null;
        if (at(text, ptr) == 'R' and at(text, ptr + 1) == '(') {
            const base = at(text, ptr + 2);
            if (std.mem.indexOfScalar(u8, "ACGTU", base) != null and at(text, ptr + 3) == ')') {
                name = .{ ' ', ' ', base };
                ptr += 4;
            }
        } else if (startsWith(text, ptr, "[dR](")) {
            const base = at(text, ptr + 5);
            if (std.mem.indexOfScalar(u8, "ACGTU", base) != null and at(text, ptr + 6) == ')') {
                name = .{ ' ', 'D', base };
                ptr += 7;
            }
        }
        const residue = name orelse return null;
        const monomer = try c.nucleicAcid(&residue, p_cap5);
        if (prev != null and monomer.r1 != null) try c.bond(prev.?, monomer.r1.?, 1);
        prev = monomer.r2;

        if (at(text, ptr) == '}') return ptr;
        if (at(text, ptr) == '.') ptr += 1;
        if (at(text, ptr) != 'P') return null;
        ptr += 1;
        if (at(text, ptr) == '}') {
            try pcap3(c, prev.?);
            return ptr;
        }
        p_cap5 = true;
        if (at(text, ptr) == '.') ptr += 1;
    }
}

const HelmSeq = struct {
    id: []const u8,
    monomers: std.ArrayList(Monomer) = .empty,
};

fn digits(text: []const u8, pos: usize) usize {
    var p = pos;
    while (std.ascii.isDigit(at(text, p))) p += 1;
    return p;
}

/// `PEPTIDE` and a digit 1-9, then more digits: the position after the id.
fn peptideId(text: []const u8, pos: usize) ?usize {
    if (!startsWith(text, pos, "PEPTIDE")) return null;
    const d = at(text, pos + 7);
    if (d < '1' or d > '9') return null;
    return digits(text, pos + 8);
}

fn helmNumber(text: []const u8, pos: *usize) ?u32 {
    const d = at(text, pos.*);
    if (d < '1' or d > '9') return null;
    var n: u32 = 0;
    while (std.ascii.isDigit(at(text, pos.*))) : (pos.* += 1) {
        n = std.math.mul(u32, n, 10) catch return null;
        n = std.math.add(u32, n, at(text, pos.*) - '0') catch return null;
    }
    return n;
}

/// `R<digit>` after a colon: the digit.
fn helmRGroup(text: []const u8, pos: usize) ?u8 {
    if (at(text, pos) == ':' and at(text, pos + 1) == 'R' and at(text, pos + 2) >= '1' and at(text, pos + 2) <= '9') {
        return at(text, pos + 2) - '0';
    }
    return null;
}

fn helmConnections(c: *Chain, text: []const u8, start: usize, seqs: []HelmSeq) bool {
    var ptr = start;
    while (true) {
        const id1_end = peptideId(text, ptr) orelse return false;
        if (at(text, id1_end) != ',') return false;
        const id1 = text[ptr..id1_end];
        ptr = id1_end + 1;
        const id2_end = peptideId(text, ptr) orelse return false;
        if (at(text, id2_end) != ',') return false;
        const id2 = text[ptr..id2_end];
        ptr = id2_end + 1;

        const res1 = helmNumber(text, &ptr) orelse return false;
        const r1 = helmRGroup(text, ptr) orelse return false;
        ptr += 3;
        if (at(text, ptr) != '-') return false;
        ptr += 1;
        const res2 = helmNumber(text, &ptr) orelse return false;
        const r2 = helmRGroup(text, ptr) orelse return false;
        ptr += 3;

        const s1 = findSeq(seqs, id1) orelse return false;
        const s2 = findSeq(seqs, id2) orelse return false;
        if (res1 > s1.monomers.items.len or res2 > s2.monomers.items.len) return false;
        const m1 = &s1.monomers.items[res1 - 1];
        const m2 = &s2.monomers.items[res2 - 1];

        if (r1 == 3 and r2 == 3) {
            const src = m1.r3 orelse return false;
            const dst = m2.r3 orelse return false;
            if (src == dst) return false;
            c.bond(src, dst, 1) catch return false;
            m1.r3 = null;
            m2.r3 = null;
        } else if (r1 == 1 and r2 == 2) {
            const src = m1.r1 orelse return false;
            const dst = m2.r2 orelse return false;
            const oxt = m2.oxt orelse return false;
            if (src == dst) return false;
            removeAtom(c, oxt);
            c.bond(src, dst, 1) catch return false;
            m1.r1 = null;
            m2.r2 = null;
        } else if (r1 == 2 and r2 == 1) {
            const src = m2.r1 orelse return false;
            const dst = m1.r2 orelse return false;
            const oxt = m1.oxt orelse return false;
            if (src == dst) return false;
            removeAtom(c, oxt);
            c.bond(dst, src, 1) catch return false;
            m1.r2 = null;
            m2.r1 = null;
        } else return false;

        if (at(text, ptr) == '$') break;
        if (at(text, ptr) != '|') return false;
        ptr += 1;
    }
    ptr += 1;
    return at(text, ptr) == '$' and at(text, ptr + 1) == '$';
}

fn findSeq(seqs: []HelmSeq, id: []const u8) ?*HelmSeq {
    for (seqs) |*s| {
        if (std.mem.eql(u8, s.id, id)) return s;
    }
    return null;
}

/// RDKit's `removeAtom`: the atom and its bonds go.
fn removeAtom(c: *Chain, atom: u32) void {
    c.atoms.items[atom].removed = true;
    for (c.bonds.items) |*b| {
        if (b.begin == atom or b.end == atom) b.removed = true;
    }
}

fn parseHelm(allocator: Allocator, c: *Chain, text: []const u8) Error!bool {
    var seqs: std.ArrayList(HelmSeq) = .empty;
    defer {
        for (seqs.items) |*s| s.monomers.deinit(allocator);
        seqs.deinit(allocator);
    }
    var ptr: usize = 0;
    while (true) {
        if (peptideId(text, ptr)) |id_end| {
            if (at(text, id_end) != '{') return false;
            const id = text[ptr..id_end];
            const chain: u8 = 'A' + (text[ptr + 7] - '1');
            const seq = findSeq(seqs.items, id) orelse blk: {
                try seqs.append(allocator, .{ .id = id });
                break :blk &seqs.items[seqs.items.len - 1];
            };
            seq.monomers.clearRetainingCapacity();
            const end = (try peptideBody(c, text, id_end + 1, chain, &seq.monomers)) orelse return false;
            if (at(text, end) != '}') return false;
            ptr = end + 1;
        } else if (startsWith(text, ptr, "RNA") and at(text, ptr + 3) >= '1' and at(text, ptr + 3) <= '9') {
            const id_end = digits(text, ptr + 4);
            if (at(text, id_end) != '{') return false;
            const chain: u8 = 'A' + (text[ptr + 3] - '1');
            const end = (try nucleicBody(c, text, id_end + 1, chain)) orelse return false;
            if (at(text, end) != '}') return false;
            ptr = end + 1;
        } else return false;

        if (at(text, ptr) == '$') break;
        if (ptr >= text.len or at(text, ptr) == 0) return true;
        if (at(text, ptr) != '|') return false;
        ptr += 1;
    }
    ptr += 1;
    if (at(text, ptr) == '$' and at(text, ptr + 1) == '$' and at(text, ptr + 2) == '$') return true;
    return helmConnections(c, text, ptr, seqs.items);
}

/// `MolFromHELM`.
pub fn fromHelm(allocator: Allocator, text: []const u8, options: ReadOptions) Error!Sequence {
    var c: Chain = .{ .gpa = allocator };
    defer c.deinit();
    if (!std.mem.startsWith(u8, text, "$$$$")) {
        if (!try parseHelm(allocator, &c, text)) return error.InvalidSequence;
    }
    return finish(allocator, &c, options);
}

// ---------------------------------------------------------------------------
// Writing.

fn aaLetter(info: AtomInfo) u8 {
    for (l_names, 0..) |name, k| {
        if (info.residueIs(name)) return l_letters[k];
    }
    for (d_names, 0..) |name, k| {
        if (info.residueIs(name) and !std.mem.eql(u8, name, "GLY")) return std.ascii.toLower(l_letters[k]);
    }
    return 'X';
}

fn naLetter(info: AtomInfo) u8 {
    if (info.residue[0] == ' ' and (info.residue[1] == ' ' or info.residue[1] == 'D')) {
        switch (info.residue[2]) {
            'A', 'C', 'G', 'T', 'U' => return info.residue[2],
            else => {},
        }
    }
    return 'X';
}

/// `getHELMAAMonomer`; the residues that have none (D-isoleucine,
/// D-threonine, Abu, Glp, Sar) make the molecule unwritable.
fn helmAminoAcid(info: AtomInfo) ?[]const u8 {
    const letters = [_][]const u8{ "A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y" };
    const d_forms = [_][]const u8{ "[dA]", "[dC]", "[dD]", "[dE]", "[dF]", "", "[dH]", "", "[dK]", "[dL]", "[dM]", "[dN]", "[dP]", "[dQ]", "[dR]", "[dS]", "", "[dV]", "[dW]", "[dY]" };
    for (l_names, 0..) |name, k| {
        if (info.residueIs(name)) return letters[k];
    }
    for (d_names, 0..) |name, k| {
        if (info.residueIs(name) and d_forms[k].len > 0) return d_forms[k];
    }
    if (info.residueIs("MSE")) return "[seC]";
    if (info.residueIs("NLE")) return "[Nle]";
    if (info.residueIs("NVA")) return "[Nva]";
    if (info.residueIs("ORN")) return "[Orn]";
    return null;
}

fn helmNucleotide(info: AtomInfo) ?[]const u8 {
    if (info.residue[0] != ' ') return null;
    const ribose = info.residue[1] == ' ';
    if (!ribose and info.residue[1] != 'D') return null;
    return switch (info.residue[2]) {
        'A' => if (ribose) "R(A)" else "[dR](A)",
        'C' => if (ribose) "R(C)" else "[dR](C)",
        'G' => if (ribose) "R(G)" else "[dR](G)",
        'T' => if (ribose) "R(T)" else "[dR](T)",
        'U' => if (ribose) "R(U)" else "[dR](U)",
        else => null,
    };
}

fn isEupeptideBond(src: AtomInfo, dst: AtomInfo) bool {
    if (src.chain != dst.chain) return false;
    // Residues have no insertion codes here, so ties are never "greater".
    if (src.nameIs(" C  ") and dst.nameIs(" N  ")) return dst.number > src.number;
    if (src.nameIs(" N  ") and dst.nameIs(" C  ")) return dst.number < src.number;
    if (src.nameIs(" O3'") and dst.nameIs(" P  ")) return dst.number > src.number;
    if (src.nameIs(" P  ") and dst.nameIs(" O3'")) return dst.number > src.number;
    return false;
}

fn isCysteine(info: AtomInfo) bool {
    return info.residueIs("CYS") or info.residueIs("DCY");
}

fn isSupportedHelmBond(src: AtomInfo, dst: AtomInfo) bool {
    if (src.nameIs(" SG ") and dst.nameIs(" SG ") and isCysteine(src) and isCysteine(dst)) return true;
    return (src.nameIs(" N  ") and dst.nameIs(" C  ")) or (src.nameIs(" C  ") and dst.nameIs(" N  "));
}

/// `PEPTIDE1` and `5:R2` for an atom of a residue in the lists.
fn helmPosition(seq: *const [10]std.ArrayList(AtomInfo), info: AtomInfo, buffer: *[32]u8) ?struct { []const u8, []const u8 } {
    const r: u8 = if (info.nameIs(" SG ")) '3' else if (info.nameIs(" N  ")) '1' else if (info.nameIs(" C  ")) '2' else return null;
    for (seq[1..], 1..) |list, i| {
        for (list.items, 0..) |target, j| {
            if (target.sameResidue(info)) {
                const text = std.fmt.bufPrint(buffer, "PEPTIDE{d}\x00{d}:R{c}", .{ i, j + 1, r }) catch return null;
                const k = std.mem.indexOfScalar(u8, text, 0).?;
                return .{ text[0..k], text[k + 1 ..] };
            }
        }
    }
    return null;
}

fn writeHelm(allocator: Allocator, s: *const Sequence) (Allocator.Error || error{NotWritable})![]u8 {
    var seq: [10]std.ArrayList(AtomInfo) = @splat(.empty);
    defer for (&seq) |*l| l.deinit(allocator);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var p_state: u8 = 0;
    var peptide = true;
    var first = true;
    var chain: u8 = 0;
    var id: u8 = 1;

    for (s.info) |info| {
        if (info.nameIs(" CA ")) {
            const mono = helmAminoAcid(info) orelse return error.NotWritable;
            if (first) {
                chain = info.chain;
                try out.appendSlice(allocator, "PEPTIDE1{");
                peptide = true;
                first = false;
            } else if (!peptide or info.chain != chain) {
                if (id == 9) return error.NotWritable;
                id += 1;
                chain = info.chain;
                try out.print(allocator, "}}|PEPTIDE{d}{{", .{id});
                peptide = true;
            } else {
                try out.append(allocator, '.');
            }
            try out.appendSlice(allocator, mono);
            try seq[id].append(allocator, info);
        } else if (info.residueIs("NH2") and info.nameIs(" N  ")) {
            if (first or !peptide) return error.NotWritable;
            try out.appendSlice(allocator, ".[am]");
        } else if (info.residueIs("ACE") and info.nameIs(" C  ")) {
            if (first) {
                chain = info.chain;
                try out.appendSlice(allocator, "PEPTIDE1{[ac]");
                peptide = true;
                first = false;
            } else if (info.chain != chain) {
                if (id == 9) return error.NotWritable;
                id += 1;
                chain = info.chain;
                try out.print(allocator, "}}|PEPTIDE{d}{{[ac]", .{id});
                peptide = true;
            } else return error.NotWritable;
            try seq[id].append(allocator, info);
        } else if (info.nameIs(" C1'")) {
            const mono = helmNucleotide(info) orelse return error.NotWritable;
            if (first) {
                chain = info.chain;
                try out.appendSlice(allocator, "RNA1{");
                peptide = false;
                first = false;
                p_state = 2;
            } else if (peptide or info.chain != chain) {
                if (id == 9) return error.NotWritable;
                id += 1;
                chain = info.chain;
                try out.print(allocator, "}}|RNA{d}{{", .{id});
                peptide = false;
                p_state = 2;
            } else switch (p_state) {
                1, 4 => {
                    try out.append(allocator, '.');
                    p_state = 2;
                },
                else => return error.NotWritable,
            }
            try out.appendSlice(allocator, mono);
        } else if (info.nameIs(" P  ")) {
            if (helmNucleotide(info) != null) {
                if (first) {
                    chain = info.chain;
                    try out.appendSlice(allocator, "RNA1{P");
                    peptide = false;
                    first = false;
                    p_state = 1;
                } else if (peptide or info.chain != chain) {
                    if (id == 9) return error.NotWritable;
                    id += 1;
                    chain = info.chain;
                    try out.print(allocator, "}}|RNA{d}{{P", .{id});
                    peptide = false;
                    p_state = 1;
                } else switch (p_state) {
                    2 => {
                        try out.append(allocator, 'P');
                        p_state = 4;
                    },
                    3 => {
                        try out.appendSlice(allocator, ".P");
                        p_state = 1;
                    },
                    else => return error.NotWritable,
                }
            } else if (info.residueIs("2PO")) {
                if (first or peptide or info.chain != chain) return error.NotWritable;
                switch (p_state) {
                    2 => try out.append(allocator, 'P'),
                    3 => try out.appendSlice(allocator, ".P"),
                    else => return error.NotWritable,
                }
                p_state = 5;
            }
        }
    }
    if (first) return error.NotWritable;
    try out.appendSlice(allocator, "}$");

    var first_bond = true;
    for (s.mol.bonds.items) |bond| {
        const b = s.info[bond.begin];
        const e = s.info[bond.end];
        if (b.sameResidue(e)) continue;
        if (bond.order != .single) return error.NotWritable;
        if (isEupeptideBond(b, e)) continue;
        if (!isSupportedHelmBond(b, e)) return error.NotWritable;
        var buf1: [32]u8 = undefined;
        var buf2: [32]u8 = undefined;
        const p1 = helmPosition(&seq, b, &buf1) orelse return error.NotWritable;
        const p2 = helmPosition(&seq, e, &buf2) orelse return error.NotWritable;
        if (!first_bond) try out.append(allocator, '|');
        first_bond = false;
        try out.print(allocator, "{s},{s},{s}-{s}", .{ p1[0], p2[0], p1[1], p2[1] });
    }
    try out.appendSlice(allocator, "$$$");
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const smiles_writer = @import("smiles_writer.zig");
const smiles_parser = @import("smiles_parser.zig");

fn expectSmiles(expected: []const u8, mol: *Mol) !void {
    const text = try smiles_writer.write(testing.allocator, mol, .{});
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(expected, text);
}

test "a dipeptide and its sequence" {
    var s = try fromSequence(testing.allocator, "AG", 0, .{});
    defer s.deinit();
    try expectSmiles("C[C@H](N)C(=O)NCC(=O)O", &s.mol);
    const text = try s.toSequence(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("AG", text);
}

test "D amino acids" {
    var l = try fromSequence(testing.allocator, "a", 0, .{});
    defer l.deinit();
    var d = try fromSequence(testing.allocator, "a", 1, .{});
    defer d.deinit();
    try expectSmiles("C[C@H](N)C(=O)O", &l.mol);
    try expectSmiles("C[C@@H](N)C(=O)O", &d.mol);
    const text = try d.toSequence(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("a", text);
}

test "FASTA" {
    var s = try fromFasta(testing.allocator, ">tiny\nGSC\n", 0, .{});
    defer s.deinit();
    try testing.expectEqualStrings("tiny", s.name.?);
    const text = try s.toFasta(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(">tiny\nGSC\n", text);
}

test "HELM with a disulfide bridge and a cycle" {
    const helm = "PEPTIDE1{C.A.C}$PEPTIDE1,PEPTIDE1,1:R3-3:R3$$$";
    var s = try fromHelm(testing.allocator, helm, .{});
    defer s.deinit();
    const text = try s.toHelm(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(helm, text);

    const cyclic = "PEPTIDE1{G.A.[dK]}$PEPTIDE1,PEPTIDE1,1:R1-3:R2$$$";
    var c = try fromHelm(testing.allocator, cyclic, .{});
    defer c.deinit();
    const back = try c.toHelm(testing.allocator);
    defer testing.allocator.free(back);
    try testing.expectEqualStrings(cyclic, back);
    // No terminal atoms are left: the ring closes the chain.
    try testing.expectEqual(@as(u32, 18), c.mol.numAtoms());
}

test "caps and nucleic acids" {
    var s = try fromHelm(testing.allocator, "PEPTIDE1{[ac].G.A.[am]}$$$$", .{});
    defer s.deinit();
    try expectSmiles("CC(=O)NCC(=O)N[C@@H](C)C(N)=O", &s.mol);

    var rna = try fromSequence(testing.allocator, "AC", 2, .{});
    defer rna.deinit();
    const text = try rna.toSequence(testing.allocator);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("AC", text);
    const helm = try rna.toHelm(testing.allocator);
    defer testing.allocator.free(helm);
    try testing.expectEqualStrings("RNA1{R(A)P.R(C)}$$$$", helm);
}

test "invalid input" {
    try testing.expectError(error.InvalidSequence, fromSequence(testing.allocator, "AB", 0, .{}));
    try testing.expectError(error.InvalidSequence, fromHelm(testing.allocator, "PEPTIDE1{A.B}$$$$", .{}));
    try testing.expectError(error.InvalidSequence, fromHelm(testing.allocator, "PEPTIDE1{A}$PEPTIDE1,PEPTIDE1,1:R3-1:R3$$$", .{}));
}

/// The next record of a text of sequences, or null at its end: a non-blank
/// line (`seq`, `helm`), or a title line with the lines that follow it up to
/// the next title (`fasta`). The record is trimmed.
pub fn nextRecord(fasta: bool, text: []const u8, pos: *usize) ?[]const u8 {
    while (pos.* < text.len) {
        const start = pos.*;
        var end = std.mem.indexOfScalarPos(u8, text, start, '\n') orelse text.len;
        if (fasta) {
            // Further lines belong to the record until the next title.
            while (end + 1 < text.len and text[end + 1] != '>') {
                end = std.mem.indexOfScalarPos(u8, text, end + 1, '\n') orelse text.len;
            }
        }
        pos.* = @min(end + 1, text.len);
        const record = std.mem.trim(u8, text[start..end], " \t\r\n");
        if (record.len > 0) return record;
    }
    return null;
}

test "records of a text" {
    var pos: usize = 0;
    const text = "AG\n\n  CC \nHELM\n";
    try testing.expectEqualStrings("AG", nextRecord(false, text, &pos).?);
    try testing.expectEqualStrings("CC", nextRecord(false, text, &pos).?);
    try testing.expectEqualStrings("HELM", nextRecord(false, text, &pos).?);
    try testing.expect(nextRecord(false, text, &pos) == null);

    pos = 0;
    const fasta = ">a\nGS\nAA\n>b\nCC\n";
    try testing.expectEqualStrings(">a\nGS\nAA", nextRecord(true, fasta, &pos).?);
    try testing.expectEqualStrings(">b\nCC", nextRecord(true, fasta, &pos).?);
    try testing.expect(nextRecord(true, fasta, &pos) == null);
}
