//! SMILES reader.
//!
//! Follows the OpenSMILES grammar with the extensions RDKit accepts that show
//! up in real data: dative bonds (`->`, `<-`), `%(nnn)` ring closures and the
//! `@TH1`/`@TH2` spellings of tetrahedral chirality. `~` is a zero-order
//! bond, which is what RDKit writes for one. Square planar, trigonal
//! bipyramidal and octahedral classes (`@SP1`, `@TB12`, `@OH30`) are read
//! into `Atom.nontet` (`nontetrahedral.zig`); `@AL` is not supported.
//!
//! `parseRaw` only builds the graph as written. Chemistry perception
//! (valence, aromaticity, stereo clean-up) is layered on top by
//! `root.zig`'s `parseSmiles`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const allene = @import("allene.zig");
const nontetrahedral = @import("nontetrahedral.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const BondDir = mol_mod.BondDir;

pub const ParseError = error{
    /// The input is not valid SMILES; see `Diagnostic` for the position.
    InvalidSmiles,
    /// Valid SMILES using a feature that is not implemented yet.
    UnsupportedSmiles,
} || Allocator.Error;

/// Optional error detail filled in when parsing fails.
pub const Diagnostic = struct {
    /// Byte offset into the input.
    pos: usize = 0,
    message: []const u8 = "",
};

/// Whose reading of a chirality mark to follow where toolkits disagree.
pub const Dialect = enum {
    /// OpenSMILES: a lone pair is the implied last neighbour of a
    /// three-coordinate centre, whatever else is written on the atom.
    opensmiles,
    /// SMILES written by RDKit. RDKit reads (and writes) the opposite
    /// configuration for an atom with a tetrahedral mark that has exactly
    /// three neighbours, a bracket hydrogen count other than one, exactly
    /// one ring-closure digit and no double, triple, quadruple or aromatic
    /// bond (`Canon::chiralAtomNeedsTagInversion`): `C[S@+]1CCC(C)C1`. A
    /// centre with a hydrogen in the fourth position (`C[P@H+]1CCC(C)C1`)
    /// is not affected.
    rdkit,
};

pub const Options = struct {
    dialect: Dialect = .opensmiles,
    /// Filled in when parsing fails.
    diagnostic: ?*Diagnostic = null,
    /// Receives the ring-closure bonds, in the order they are made (the
    /// numbering RDKit gives bonds puts them after all others).
    ring_closures: ?*std.ArrayList(BondIdx) = null,
    /// Receives the ring-closure bonds that RDKit begins at the closing
    /// atom: every one without a bond order written at the opening digit
    /// (`C1CC1`, `C1CC-1`, `C/1CC1`; `C-1CC1` begins at the opening atom,
    /// as zchem stores them all). RDKit's reading of atropisomer wedges
    /// without coordinates depends on which atom begins the bond.
    closing_begins: ?*std.ArrayList(BondIdx) = null,
    /// Receives, for every bond, the index RDKit's SMILES reader gives it
    /// (`rdkitBondOrder`): the bonds as written, then the ring closures
    /// by ring number and, for a number used again, from left to right.
    /// Cleared first.
    rdkit_bond_order: ?*std.ArrayList(u32) = null,
    /// Receives every atom written with a tetrahedral mark (`@`, `@@`),
    /// also where the mark cannot be read as one (more than four places,
    /// two hydrogens) and is dropped. RDKit keeps such marks until its
    /// stereo clean-up, and its hybridization sees them.
    written_marks: ?*std.ArrayList(AtomIdx) = null,
};

/// A ring-closure bond with what RDKit numbers it by.
const ClosureKey = struct { bond: BondIdx, ring: u32, open_atom: AtomIdx };

/// Neighbour sequence of an atom carrying a chiral mark.
const ChiralSlots = struct {
    /// In SMILES order: bond indices or the negative slot markers below.
    list: std.ArrayList(i64) = .empty,
    /// Ring-closure digits written on the atom, opening or closing.
    ring_digits: u32 = 0,
    /// Whether an atom precedes it in the SMILES (it does not start the
    /// string or a dot-separated part): the empty places of a
    /// non-tetrahedral centre follow that atom, or come first otherwise.
    has_prev: bool = false,
};

/// Marks the implicit hydrogen / lone pair position in a chiral atom's
/// neighbour sequence.
const slot_implicit: i64 = -1;

fn pendingRingSlot(ring: u32) i64 {
    return -2 - @as(i64, ring);
}

const RingOpen = struct {
    atom: AtomIdx,
    order: ?BondOrder,
    dir: BondDir,
    /// Dative bond written `<-` at the opening atom.
    reversed: bool,
};

const Parser = struct {
    allocator: Allocator,
    input: []const u8,
    pos: usize = 0,
    mol: *Mol,
    diag: ?*Diagnostic,
    dialect: Dialect = .opensmiles,
    ring_closures: ?*std.ArrayList(BondIdx) = null,
    closing_begins: ?*std.ArrayList(BondIdx) = null,
    /// Every ring-closure bond, kept when `Options.rdkit_bond_order` is
    /// asked for.
    closure_keys: ?std.ArrayList(ClosureKey) = null,
    written_marks: ?*std.ArrayList(AtomIdx) = null,

    prev: ?AtomIdx = null,
    pending_order: ?BondOrder = null,
    pending_dir: BondDir = .none,
    /// `<-`: the bond is stored from the later atom to the earlier one.
    pending_reversed: bool = false,
    /// Byte offset of the pending bond symbol, for error reporting.
    pending_pos: usize = 0,
    branch_stack: std.ArrayList(AtomIdx) = .empty,
    /// Bonds written with an explicit ':' and where, for the ring check.
    explicit_aromatic: std.ArrayList(struct { bond: BondIdx, pos: usize }) = .empty,
    rings: std.AutoHashMapUnmanaged(u32, RingOpen) = .empty,
    /// Neighbour sequence of every atom carrying a chiral mark.
    chiral_slots: std.AutoArrayHashMapUnmanaged(AtomIdx, ChiralSlots) = .empty,

    fn deinit(self: *Parser) void {
        self.branch_stack.deinit(self.allocator);
        self.explicit_aromatic.deinit(self.allocator);
        self.rings.deinit(self.allocator);
        for (self.chiral_slots.values()) |*cs| cs.list.deinit(self.allocator);
        self.chiral_slots.deinit(self.allocator);
        if (self.closure_keys) |*k| k.deinit(self.allocator);
    }

    fn fail(self: *Parser, pos: usize, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .pos = pos, .message = message };
        return error.InvalidSmiles;
    }

    fn unsupported(self: *Parser, pos: usize, message: []const u8) ParseError {
        if (self.diag) |d| d.* = .{ .pos = pos, .message = message };
        return error.UnsupportedSmiles;
    }

    fn peek(self: *const Parser) ?u8 {
        return if (self.pos < self.input.len) self.input[self.pos] else null;
    }

    fn peekAt(self: *const Parser, offset: usize) ?u8 {
        const i = self.pos + offset;
        return if (i < self.input.len) self.input[i] else null;
    }

    fn hasPendingBond(self: *const Parser) bool {
        return self.pending_order != null or self.pending_dir != .none;
    }

    fn run(self: *Parser) ParseError!void {
        while (self.peek()) |c| {
            switch (c) {
                '[' => try self.bracketAtom(),
                '*' => {
                    self.pos += 1;
                    try self.attachAtom(.{ .atomic_num = 0 }, false);
                },
                'A'...'Z', 'a'...'z' => try self.organicAtom(),
                '-' => {
                    // `A->B`: A donates to B, stored with begin = A.
                    if (self.peekAt(1) == '>') {
                        try self.setBond(.dative, .none, 2);
                    } else try self.setBond(.single, .none, 1);
                },
                '<' => {
                    if (self.peekAt(1) != '-') return self.fail(self.pos, "expected '<-'");
                    try self.setBond(.dative, .none, 2);
                    self.pending_reversed = true;
                },
                '=' => try self.setBond(.double, .none, 1),
                '#' => try self.setBond(.triple, .none, 1),
                '$' => try self.setBond(.quadruple, .none, 1),
                ':' => try self.setBond(.aromatic, .none, 1),
                '~' => try self.setBond(.zero, .none, 1),
                '/' => try self.setBond(null, .up, 1),
                // Data exported from string literals often carries escaped
                // backslashes; like RDKit, read `\\\\` as one.
                '\\' => try self.setBond(null, .down, if (self.peekAt(1) == '\\') 2 else 1),
                '(' => {
                    const p = self.prev orelse return self.fail(self.pos, "branch before any atom");
                    if (self.hasPendingBond()) return self.fail(self.pos, "bond symbol before '('");
                    try self.branch_stack.append(self.allocator, p);
                    self.pos += 1;
                    // A branch starts with a bond or an atom: `C()C`, `C((C))C`
                    // and `C1CC(1)` are not SMILES.
                    switch (self.peek() orelse 0) {
                        '(', ')', '0'...'9', '%', '.' => return self.fail(self.pos, "branch must start with a bond or an atom"),
                        else => {},
                    }
                },
                ')' => {
                    if (self.hasPendingBond()) return self.fail(self.pos, "bond symbol before ')'");
                    self.prev = self.branch_stack.pop() orelse return self.fail(self.pos, "unbalanced ')'");
                    self.pos += 1;
                },
                '.' => {
                    if (self.hasPendingBond()) return self.fail(self.pos, "bond symbol before '.'");
                    if (self.prev == null) return self.fail(self.pos, "'.' without a preceding atom");
                    self.prev = null;
                    self.pos += 1;
                    // Only an atom can follow: `C(C.)C` is not SMILES.
                    switch (self.peek() orelse 0) {
                        '[', '*', 'A'...'Z', 'a'...'z' => {},
                        else => return self.fail(self.pos, "'.' must be followed by an atom"),
                    }
                },
                '0'...'9', '%' => try self.ringClosure(),
                else => return self.fail(self.pos, "unexpected character"),
            }
        }
        if (self.hasPendingBond()) return self.fail(self.pending_pos, "dangling bond symbol");
        if (self.branch_stack.items.len != 0) return self.fail(self.input.len, "unclosed '('");
        if (self.rings.count() != 0) return self.fail(self.input.len, "unclosed ring");
        // An aromatic bond written out with ':' has to be in a ring. (Bonds
        // that are aromatic only by default, as between the rings of
        // c1ccccc1c1ccccc1, are sorted out during kekulization.)
        if (self.explicit_aromatic.items.len != 0) {
            const info = try self.mol.ringInfo();
            for (self.explicit_aromatic.items) |e| {
                if (!info.isBondInRing(e.bond)) return self.fail(e.pos, "aromatic bond outside a ring");
            }
        }
        try self.resolveChirality();
    }

    fn setBond(self: *Parser, order: ?BondOrder, dir: BondDir, len: usize) ParseError!void {
        if (self.hasPendingBond()) return self.fail(self.pos, "two bond symbols in a row");
        if (self.prev == null) return self.fail(self.pos, "bond symbol without a preceding atom");
        self.pending_order = order;
        self.pending_dir = dir;
        self.pending_pos = self.pos;
        self.pos += len;
    }

    const PendingBond = struct { order: ?BondOrder, dir: BondDir, reversed: bool };

    fn takeBond(self: *Parser) PendingBond {
        const out: PendingBond = .{ .order = self.pending_order, .dir = self.pending_dir, .reversed = self.pending_reversed };
        self.pending_order = null;
        self.pending_dir = .none;
        self.pending_reversed = false;
        return out;
    }

    fn defaultOrder(self: *const Parser, a: AtomIdx, b: AtomIdx) BondOrder {
        // A dummy atom has no aromatic spelling of its own: next to an
        // aromatic atom it is read like one, so that the neighbour has the
        // same valence (and hydrogens) as between two aromatic atoms.
        // Kekulization turns the bond into a single bond if it is not in a
        // ring, and aromaticity perception decides about the rest.
        const atoms = self.mol.atoms.items;
        const dummy_a = atoms[a].atomic_num == 0;
        const dummy_b = atoms[b].atomic_num == 0;
        if (dummy_a and dummy_b) return .single;
        return if ((atoms[a].is_aromatic or dummy_a) and (atoms[b].is_aromatic or dummy_b)) .aromatic else .single;
    }

    /// Adds `atom` and bonds it to the previous atom, if any.
    fn attachAtom(self: *Parser, atom: Atom, chiral: bool) ParseError!void {
        const idx = try self.mol.addAtom(atom);
        var slots: std.ArrayList(i64) = .empty;
        errdefer slots.deinit(self.allocator);

        if (self.prev) |p| {
            const pb = self.takeBond();
            const order = pb.order orelse self.defaultOrder(p, idx);
            const bi = if (pb.reversed) try self.mol.addBond(idx, p, order) else try self.mol.addBond(p, idx, order);
            self.mol.bonds.items[bi].dir = pb.dir;
            if (pb.order == .aromatic) try self.explicit_aromatic.append(self.allocator, .{ .bond = bi, .pos = self.pending_pos });
            if (self.chiral_slots.getPtr(p)) |cs| try cs.list.append(self.allocator, bi);
            if (chiral) try slots.append(self.allocator, bi);
        }
        if (chiral) {
            // A written hydrogen sits right after the preceding atom in the
            // neighbour sequence. A lone pair (three neighbours, no H) is
            // taken as the last neighbour instead, as RDKit does, which only
            // differs when the atom starts the SMILES.
            if (atom.explicit_hs > 0) try slots.append(self.allocator, slot_implicit);
            try self.chiral_slots.put(self.allocator, idx, .{ .list = slots, .has_prev = self.prev != null });
        }
        self.prev = idx;
    }

    fn organicAtom(self: *Parser) ParseError!void {
        const start = self.pos;
        const c = self.input[self.pos];
        const next = self.peekAt(1);
        var atom: Atom = .{};
        switch (c) {
            'B' => if (next == 'r') {
                atom.atomic_num = 35;
                self.pos += 1;
            } else {
                atom.atomic_num = 5;
            },
            'C' => if (next == 'l') {
                atom.atomic_num = 17;
                self.pos += 1;
            } else {
                atom.atomic_num = 6;
            },
            'N' => atom.atomic_num = 7,
            'O' => atom.atomic_num = 8,
            'P' => atom.atomic_num = 15,
            'S' => atom.atomic_num = 16,
            'F' => atom.atomic_num = 9,
            'I' => atom.atomic_num = 53,
            'b' => atom.atomic_num = 5,
            'c' => atom.atomic_num = 6,
            'n' => atom.atomic_num = 7,
            'o' => atom.atomic_num = 8,
            'p' => atom.atomic_num = 15,
            's' => atom.atomic_num = 16,
            else => return self.fail(start, "element needs brackets or is unknown"),
        }
        atom.is_aromatic = std.ascii.isLower(c);
        self.pos += 1;
        try self.attachAtom(atom, false);
    }

    /// The non-tetrahedral class written at the current position, if any.
    fn nonTetShape(self: *const Parser) ?nontetrahedral.Shape {
        const c1 = self.peek() orelse return null;
        const c2 = self.peekAt(1) orelse return null;
        if (c1 == 'S' and c2 == 'P') return .square_planar;
        if (c1 == 'T' and c2 == 'B') return .trigonal_bipyramidal;
        if (c1 == 'O' and c2 == 'H') return .octahedral;
        return null;
    }

    fn number(self: *Parser, max_digits: usize) ?u32 {
        const start = self.pos;
        var value: u32 = 0;
        while (self.peek()) |c| {
            if (!std.ascii.isDigit(c) or self.pos - start >= max_digits) break;
            value = value * 10 + (c - '0');
            self.pos += 1;
        }
        return if (self.pos == start) null else value;
    }

    fn bracketAtom(self: *Parser) ParseError!void {
        const start = self.pos;
        self.pos += 1; // '['
        var atom: Atom = .{ .no_implicit = true };

        if (self.number(5)) |iso| {
            if (iso > std.math.maxInt(u16)) return self.fail(start, "isotope out of range");
            atom.isotope = @intCast(iso);
        }

        const sym_pos = self.pos;
        const c = self.peek() orelse return self.fail(self.pos, "unterminated bracket atom");
        if (c == '*') {
            self.pos += 1;
        } else if (std.ascii.isUpper(c)) {
            // Prefer the two-letter symbol, but '[CH4]' must stay carbon: an
            // 'H' after a one-letter symbol is only an element if the pair is
            // one and something other than a count follows... except that no
            // two-letter symbol ends in a capital, so a lowercase check is
            // enough.
            var len: usize = 1;
            if (self.peekAt(1)) |c2| {
                if (std.ascii.isLower(c2) and element.fromSymbol(self.input[self.pos .. self.pos + 2]) != null) len = 2;
            }
            atom.atomic_num = element.fromSymbol(self.input[self.pos .. self.pos + len]) orelse
                return self.fail(sym_pos, "unknown element");
            self.pos += len;
        } else if (std.ascii.isLower(c)) {
            const two: []const u8 = if (self.pos + 2 <= self.input.len) self.input[self.pos .. self.pos + 2] else "";
            const Arom = struct { sym: []const u8, num: u8 };
            const two_letter = [_]Arom{
                .{ .sym = "se", .num = 34 },
                .{ .sym = "as", .num = 33 },
                .{ .sym = "te", .num = 52 },
                .{ .sym = "si", .num = 14 },
            };
            var matched = false;
            for (two_letter) |a| {
                if (std.mem.eql(u8, two, a.sym)) {
                    atom.atomic_num = a.num;
                    self.pos += 2;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                atom.atomic_num = switch (c) {
                    'b' => 5,
                    'c' => 6,
                    'n' => 7,
                    'o' => 8,
                    'p' => 15,
                    's' => 16,
                    else => return self.fail(sym_pos, "unknown aromatic element"),
                };
                self.pos += 1;
            }
            atom.is_aromatic = true;
        } else return self.fail(sym_pos, "expected an element symbol");

        // Chirality.
        var chiral = false;
        if (self.peek() == '@') {
            self.pos += 1;
            atom.chiral_tag = .ccw;
            chiral = true;
            if (self.peek() == '@') {
                self.pos += 1;
                atom.chiral_tag = .cw;
            } else if (self.peek() == 'T' and self.peekAt(1) == 'H') {
                self.pos += 2;
                const n = self.number(1) orelse return self.fail(self.pos, "expected @TH1 or @TH2");
                atom.chiral_tag = switch (n) {
                    1 => .ccw,
                    2 => .cw,
                    else => return self.fail(self.pos, "expected @TH1 or @TH2"),
                };
            } else if (self.nonTetShape()) |shape| {
                // `@SP1`, `@TB12`, `@OH30`. Without a number (or with 0)
                // the mark says nothing about the arrangement and is
                // dropped (RDKit keeps such a mark as "unknown").
                self.pos += 2;
                atom.chiral_tag = .none;
                const n_pos = self.pos;
                const n = self.number(2) orelse 0;
                if (n > nontetrahedral.maxPermutation(shape)) return self.fail(n_pos, "invalid chiral permutation number");
                if (n == 0) {
                    chiral = false;
                } else {
                    atom.nontet = .{ .shape = shape, .perm = @intCast(n) };
                }
            } else if (self.peek()) |c2| {
                if (std.ascii.isUpper(c2) and c2 != 'H') {
                    return self.unsupported(self.pos, "allene chirality class (@AL) is not supported");
                }
            }
        }

        // Hydrogen count.
        if (self.peek() == 'H') {
            self.pos += 1;
            const n = self.number(2) orelse 1;
            atom.explicit_hs = @intCast(@min(n, 255));
        }

        // Charge.
        if (self.peek()) |sign| {
            if (sign == '+' or sign == '-') {
                self.pos += 1;
                var magnitude: i32 = 1;
                if (self.number(2)) |n| {
                    magnitude = @intCast(n);
                } else {
                    while (self.peek() == sign) : (self.pos += 1) magnitude += 1;
                }
                if (magnitude > 127) return self.fail(start, "charge out of range");
                atom.formal_charge = @intCast(if (sign == '+') magnitude else -magnitude);
            }
        }

        // Atom class / atom map.
        if (self.peek() == ':') {
            self.pos += 1;
            atom.atom_map = self.number(9) orelse return self.fail(self.pos, "expected atom map number");
        }

        if (self.peek() != ']') return self.fail(self.pos, "expected ']'");
        self.pos += 1;
        try self.attachAtom(atom, chiral);
    }

    fn ringClosure(self: *Parser) ParseError!void {
        const start = self.pos;
        const atom = self.prev orelse return self.fail(start, "ring closure without a preceding atom");
        var ring: u32 = undefined;
        if (self.input[self.pos] == '%') {
            self.pos += 1;
            if (self.peek() == '(') {
                self.pos += 1;
                ring = self.number(6) orelse return self.fail(self.pos, "expected ring number");
                if (self.peek() != ')') return self.fail(self.pos, "expected ')' after ring number");
                self.pos += 1;
            } else {
                const digits_start = self.pos;
                ring = self.number(2) orelse return self.fail(self.pos, "expected two digits after '%'");
                if (self.pos - digits_start != 2) return self.fail(digits_start, "expected two digits after '%'");
            }
        } else {
            ring = self.input[self.pos] - '0';
            self.pos += 1;
        }

        const pb = self.takeBond();
        if (self.chiral_slots.getPtr(atom)) |cs| cs.ring_digits += 1;
        if (self.rings.fetchRemove(ring)) |kv| {
            const open = kv.value;
            if (open.atom == atom) return self.fail(start, "ring closure bonds an atom to itself");
            if (self.mol.bondBetween(open.atom, atom) != null) return self.fail(start, "duplicate bond from ring closure");
            var order: BondOrder = undefined;
            if (open.order != null and pb.order != null) {
                if (open.order.? != pb.order.?) return self.fail(start, "conflicting ring closure bond orders");
                order = pb.order.?;
            } else {
                order = open.order orelse pb.order orelse self.defaultOrder(open.atom, atom);
            }
            // For a dative bond the arrow fixes donor and acceptor: `->` at
            // the opening atom or `<-` at the closing atom both mean the
            // opening atom donates.
            const opening_donates = if (open.order == .dative) !open.reversed else pb.reversed;
            const bi = if (order == .dative and !opening_donates)
                try self.mol.addBond(atom, open.atom, order)
            else
                try self.mol.addBond(open.atom, atom, order);
            if (self.ring_closures) |list| try list.append(self.allocator, bi);
            if (self.closure_keys) |*keys| try keys.append(self.allocator, .{ .bond = bi, .ring = ring, .open_atom = open.atom });
            if (self.closing_begins) |list| {
                if (open.order == null) try list.append(self.allocator, bi);
            }
            // A direction written at the closing atom reads closing -> opening,
            // so it is flipped for the stored opening -> closing bond.
            const closing_dir: BondDir = switch (pb.dir) {
                .none => .none,
                .up => .down,
                .down => .up,
            };
            self.mol.bonds.items[bi].dir = if (open.dir != .none) open.dir else closing_dir;
            if (open.order == .aromatic or pb.order == .aromatic) try self.explicit_aromatic.append(self.allocator, .{ .bond = bi, .pos = start });

            if (self.chiral_slots.getPtr(open.atom)) |cs| {
                for (cs.list.items) |*slot| {
                    if (slot.* == pendingRingSlot(ring)) slot.* = bi;
                }
            }
            if (self.chiral_slots.getPtr(atom)) |cs| try cs.list.append(self.allocator, bi);
        } else {
            try self.rings.put(self.allocator, ring, .{ .atom = atom, .order = pb.order, .dir = pb.dir, .reversed = pb.reversed });
            if (self.chiral_slots.getPtr(atom)) |cs| try cs.list.append(self.allocator, pendingRingSlot(ring));
        }
    }

    /// Converts the chirality written in SMILES neighbour order into tags
    /// relative to each atom's bond list (implicit hydrogen last).
    fn resolveChirality(self: *Parser) ParseError!void {
        var it = self.chiral_slots.iterator();
        while (it.next()) |entry| {
            const idx = entry.key_ptr.*;
            const slots = entry.value_ptr.list.items;
            const atom = &self.mol.atoms.items[idx];
            const bonds = self.mol.bondsOf(idx);

            if (atom.nontet.shape == .none) {
                if (self.written_marks) |w| try w.append(self.allocator, idx);
            }
            if (atom.nontet.shape != .none) {
                atom.nontet = nonTetFromSmilesOrder(self.mol, idx, slots, entry.value_ptr.has_prev);
                continue;
            }
            const has_h = std.mem.indexOfScalar(i64, slots, slot_implicit) != null;
            const n_real = slots.len - @intFromBool(has_h);
            std.debug.assert(n_real == bonds.len);
            const n_total = n_real + @intFromBool(has_h);
            // The middle atom of an allene: the mark is read over the
            // substituents of the two terminals, in the order they appear.
            if (n_total == 2) {
                if (allene.find(self.mol, idx)) |axis| {
                    const AppearanceOrder = struct {
                        pub fn of(_: @This(), a: AtomIdx) u64 {
                            return a;
                        }
                    };
                    if (allene.orderIsOdd(axis, AppearanceOrder{})) atom.chiral_tag = atom.chiral_tag.flipped();
                    continue;
                }
            }
            // Three or four positions; a lone pair, when there is one, is
            // the implied last position.
            if (n_total < 3 or n_total > 4 or atom.explicit_hs > 1) {
                atom.chiral_tag = .none;
                continue;
            }

            // Reference position of each slot, in SMILES order.
            var ref: [5]usize = undefined;
            var n: usize = 0;
            for (slots) |slot| {
                ref[n] = if (slot == slot_implicit)
                    bonds.len
                else
                    std.mem.indexOfScalar(BondIdx, bonds, @intCast(slot)).?;
                n += 1;
            }
            var inversions: usize = 0;
            for (0..n) |i| {
                for (i + 1..n) |j| {
                    if (ref[i] > ref[j]) inversions += 1;
                }
            }
            if (inversions % 2 == 1) atom.chiral_tag = atom.chiral_tag.flipped();
            if (self.dialect == .rdkit and self.rdkitInverts(idx, entry.value_ptr.ring_digits)) {
                atom.chiral_tag = atom.chiral_tag.flipped();
            }
        }
    }

    /// RDKit's `Canon::chiralAtomNeedsTagInversion`, second half: the extra
    /// inversion its reader and writer apply to a three-coordinate centre
    /// with one ring-closure digit. (The first half, an atom that starts
    /// the SMILES and has a hydrogen, is the OpenSMILES rule and already
    /// part of the neighbour sequence.) Like RDKit, this looks at the graph
    /// as written: a neighbouring `[H]` atom counts as a neighbour, and only
    /// a bracket hydrogen count of one makes a fourth position.
    fn rdkitInverts(self: *const Parser, idx: AtomIdx, ring_digits: u32) bool {
        const bonds = self.mol.bondsOf(idx);
        if (bonds.len != 3 or ring_digits != 1) return false;
        if (self.mol.atoms.items[idx].explicit_hs == 1) return false;
        for (bonds) |bi| {
            switch (self.mol.bonds.items[bi].order) {
                .zero, .single, .dative => {},
                .double, .triple, .quadruple, .aromatic => return false,
            }
        }
        return true;
    }
};

/// A non-tetrahedral mark read for the neighbours in SMILES order
/// (`slots`), re-expressed for the atom's bond list. As in RDKit
/// (`AdjustAtomChiralityFlags`), the empty places (hydrogens, missing
/// ligands) are taken right after the preceding atom, or first when no atom
/// precedes; a centre with more neighbours than places loses its mark.
fn nonTetFromSmilesOrder(mol: *const Mol, idx: AtomIdx, slots: []const i64, has_prev: bool) mol_mod.NonTetStereo {
    const s = mol.atoms.items[idx].nontet;
    var storage_buf: [6]i64 = undefined;
    const storage = nontetrahedral.storageKeys(mol, idx, &storage_buf) orelse return .none;
    var written: [6]i64 = undefined;
    var n: usize = 0;
    const n_empty = storage.len - mol.degree(idx);
    var placed = false;
    for (slots) |slot| {
        if (slot == slot_implicit) continue;
        if (!placed and (!has_prev or n == 1)) {
            for (0..n_empty) |_| {
                written[n] = nontetrahedral.empty;
                n += 1;
            }
            placed = true;
        }
        written[n] = slot;
        n += 1;
    }
    if (!placed) {
        for (0..n_empty) |_| {
            written[n] = nontetrahedral.empty;
            n += 1;
        }
    }
    std.debug.assert(n == storage.len);
    const p = nontetrahedral.reorder(s.shape, s.perm, written[0..n], storage);
    if (p == 0) return .none;
    return .{ .shape = s.shape, .perm = @intCast(nontetrahedral.minOverTies(s.shape, p, storage)) };
}

/// Builds the molecular graph exactly as written, without any perception.
pub fn parseRaw(allocator: Allocator, smiles: []const u8, diag: ?*Diagnostic) ParseError!Mol {
    return parseRawOptions(allocator, smiles, .{ .diagnostic = diag });
}

/// `parseRaw` with a choice of dialect.
pub fn parseRawOptions(allocator: Allocator, smiles: []const u8, options: Options) ParseError!Mol {
    var mol = Mol.init(allocator);
    errdefer mol.deinit();
    var parser: Parser = .{
        .allocator = allocator,
        .input = smiles,
        .mol = &mol,
        .diag = options.diagnostic,
        .dialect = options.dialect,
        .ring_closures = options.ring_closures,
        .closing_begins = options.closing_begins,
        .closure_keys = if (options.rdkit_bond_order != null) .empty else null,
        .written_marks = options.written_marks,
    };
    defer parser.deinit();
    try parser.run();
    if (options.rdkit_bond_order) |out| try rdkitBondOrder(allocator, &mol, parser.closure_keys.?.items, out);
    return mol;
}

fn closureLess(_: void, x: ClosureKey, y: ClosureKey) bool {
    if (x.ring != y.ring) return x.ring < y.ring;
    return x.open_atom < y.open_atom;
}

/// The index RDKit's SMILES reader gives each bond. RDKit makes the bonds
/// between atoms as it reads them, and the ring closures only after the
/// whole string (`SmilesParseOps::CloseMolRings`), looping over its atom
/// bookmarks: by ring number, and for each number pairing the atoms that
/// carry it from left to right. zchem makes a ring-closure bond where the
/// ring closes, so the two orders differ wherever rings close in another
/// order than their numbers (`C1CC2CCC2C1`) or a number is used again.
fn rdkitBondOrder(allocator: Allocator, mol: *const Mol, closures: []ClosureKey, out: *std.ArrayList(u32)) Allocator.Error!void {
    const n = mol.numBonds();
    out.clearRetainingCapacity();
    try out.resize(allocator, n);
    const is_closure = try allocator.alloc(bool, n);
    defer allocator.free(is_closure);
    @memset(is_closure, false);
    for (closures) |c| is_closure[c.bond] = true;
    var next: u32 = 0;
    for (is_closure, out.items) |c, *r| {
        if (c) continue;
        r.* = next;
        next += 1;
    }
    std.mem.sort(ClosureKey, closures, {}, closureLess);
    for (closures) |c| {
        out.items[c.bond] = next;
        next += 1;
    }
}

const testing = std.testing;

fn expectInvalid(smiles: []const u8) !void {
    try testing.expectError(error.InvalidSmiles, parseRaw(testing.allocator, smiles, null));
}

test "atoms and bonds" {
    var m = try parseRaw(testing.allocator, "CC(=O)O", null);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 4), m.numAtoms());
    try testing.expectEqual(@as(u32, 3), m.numBonds());
    try testing.expectEqual(BondOrder.double, m.bonds.items[1].order);
    try testing.expectEqual(@as(u32, 3), m.degree(1));
}

test "organic subset two-letter symbols" {
    var m = try parseRaw(testing.allocator, "ClCBr", null);
    defer m.deinit();
    try testing.expectEqual(@as(u8, 17), m.atoms.items[0].atomic_num);
    try testing.expectEqual(@as(u8, 35), m.atoms.items[2].atomic_num);
}

test "bracket atoms" {
    var m = try parseRaw(testing.allocator, "[13CH4].[NH4+].[O-2].[Fe+++].[CH3:7].[se]", null);
    defer m.deinit();
    const a = m.atoms.items;
    try testing.expectEqual(@as(u16, 13), a[0].isotope);
    try testing.expectEqual(@as(u8, 4), a[0].explicit_hs);
    try testing.expectEqual(@as(i8, 1), a[1].formal_charge);
    try testing.expectEqual(@as(i8, -2), a[2].formal_charge);
    try testing.expectEqual(@as(i8, 3), a[3].formal_charge);
    try testing.expectEqual(@as(u8, 26), a[3].atomic_num);
    try testing.expectEqual(@as(u32, 7), a[4].atom_map);
    try testing.expectEqual(@as(u8, 34), a[5].atomic_num);
    try testing.expect(a[5].is_aromatic);
    try testing.expectEqual(@as(u32, 0), m.numBonds());
}

test "rings and aromatic bonds" {
    var m = try parseRaw(testing.allocator, "c1ccccc1-c1ccccc1", null);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 12), m.numAtoms());
    try testing.expectEqual(@as(u32, 13), m.numBonds());
    var aromatic: u32 = 0;
    for (m.bonds.items) |b| {
        if (b.order == .aromatic) aromatic += 1;
    }
    try testing.expectEqual(@as(u32, 12), aromatic);
}

test "percent ring closures" {
    var m = try parseRaw(testing.allocator, "C%12CC%12.C%(100)CC%(100)", null);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 6), m.numBonds());
}

test "ring closure bond orders" {
    var m = try parseRaw(testing.allocator, "C=1CCCCC=1", null);
    defer m.deinit();
    try testing.expectEqual(BondOrder.double, m.bonds.items[m.bondBetween(0, 5).?].order);
    try expectInvalid("C=1CCCCC#1");
}

test "chirality is independent of how the SMILES is written" {
    // All spellings of the same enantiomer of CHFClBr.
    const same = [_][]const u8{
        "F[C@H](Cl)Br",
        "F[C@@H](Br)Cl",
        "[C@H](F)(Br)Cl",
        "[C@@H](F)(Cl)Br",
        "F[C@]([H])(Cl)Br",
        "Cl[C@@H](F)Br",
    };
    // Compare via a canonical statement: looking from F, is Cl -> Br -> H
    // clockwise?  Encode as the tag after permuting neighbours to F,Cl,Br,H.
    var expected: ?mol_mod.ChiralTag = null;
    for (same) |smi| {
        var m = try parseRaw(testing.allocator, smi, null);
        defer m.deinit();
        var center: AtomIdx = 0;
        for (m.atoms.items, 0..) |a, i| {
            if (a.atomic_num == 6) center = @intCast(i);
        }
        // Rank of each reference neighbour in the order F < Cl < Br < H.
        var ranks: [4]u8 = undefined;
        var n: usize = 0;
        for (m.bondsOf(center)) |bi| {
            ranks[n] = switch (m.atoms.items[m.neighbor(center, bi)].atomic_num) {
                9 => 0,
                17 => 1,
                35 => 2,
                1 => 3,
                else => unreachable,
            };
            n += 1;
        }
        if (n == 3) ranks[3] = 3;
        var inv: usize = 0;
        for (0..4) |i| {
            for (i + 1..4) |j| {
                if (ranks[i] > ranks[j]) inv += 1;
            }
        }
        var tag = m.atoms.items[center].chiral_tag;
        if (inv % 2 == 1) tag = tag.flipped();
        if (expected) |e| try testing.expectEqual(e, tag) else expected = tag;
    }
}

test "chirality with ring closures" {
    // Same molecule, ring closure digit before or after the branch.
    var a = try parseRaw(testing.allocator, "N[C@]1(C)CCO1", null);
    defer a.deinit();
    var b = try parseRaw(testing.allocator, "N[C@@](C)1CCO1", null);
    defer b.deinit();
    // Bond lists differ (ring bond is always added last), tags must agree.
    try testing.expectEqual(a.atoms.items[1].chiral_tag, b.atoms.items[1].chiral_tag);
}

test "lone pair chirality at the start of a SMILES" {
    // Same sulfoxide, written from the sulfur or from a carbon.
    var a = try parseRaw(testing.allocator, "C[S@@](=O)CC", null);
    defer a.deinit();
    var b = try parseRaw(testing.allocator, "[S@@](C)(=O)CC", null);
    defer b.deinit();
    try testing.expectEqual(a.atoms.items[1].chiral_tag, b.atoms.items[0].chiral_tag);
}

test "escaped backslash" {
    var m = try parseRaw(testing.allocator, "F\\\\C=C/F", null);
    defer m.deinit();
    try testing.expectEqual(BondDir.down, m.bonds.items[0].dir);
}

test "bond directions" {
    var m = try parseRaw(testing.allocator, "F/C=C/F", null);
    defer m.deinit();
    try testing.expectEqual(BondDir.up, m.bonds.items[0].dir);
    try testing.expectEqual(BondDir.none, m.bonds.items[1].dir);
    try testing.expectEqual(BondDir.up, m.bonds.items[2].dir);
}

test "dative bonds" {
    var m = try parseRaw(testing.allocator, "N->[Cu]<-N", null);
    defer m.deinit();
    try testing.expectEqual(@as(AtomIdx, 0), m.bonds.items[0].begin);
    try testing.expectEqual(@as(AtomIdx, 1), m.bonds.items[0].end);
    try testing.expectEqual(@as(AtomIdx, 2), m.bonds.items[1].begin);
    try testing.expectEqual(@as(AtomIdx, 1), m.bonds.items[1].end);
    try testing.expectEqual(BondOrder.dative, m.bonds.items[1].order);
}

test "invalid input" {
    try expectInvalid("C(");
    try expectInvalid("C)");
    try expectInvalid("C1CC");
    try expectInvalid("C==C");
    try expectInvalid("=C");
    try expectInvalid("C=");
    try expectInvalid("C..C");
    try expectInvalid("C.");
    try expectInvalid("[C");
    try expectInvalid("[Xx]");
    try expectInvalid("C11");
    try expectInvalid("C12CC12");
    try expectInvalid("C(C)(=)C");
    try expectInvalid("C()C");
    try expectInvalid("C(C.)C");
    try expectInvalid("CC:C");
    try expectInvalid("C((C))C");
    try expectInvalid("C1CC(1)");
    try expectInvalid("X");
}

test "diagnostics report a position" {
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidSmiles, parseRaw(testing.allocator, "CC?C", &diag));
    try testing.expectEqual(@as(usize, 2), diag.pos);
}

test "empty input gives an empty molecule" {
    var m = try parseRaw(testing.allocator, "", null);
    defer m.deinit();
    try testing.expectEqual(@as(u32, 0), m.numAtoms());
}

fn tagOf(smiles: []const u8, atom: AtomIdx, dialect: Dialect) !mol_mod.ChiralTag {
    var m = try parseRawOptions(testing.allocator, smiles, .{ .dialect = dialect });
    defer m.deinit();
    return m.atoms.items[atom].chiral_tag;
}

test "the RDKit dialect inverts lone-pair centres with one ring-closure digit" {
    const Case = struct { smi: []const u8, atom: AtomIdx, inverted: bool };
    const cases = [_]Case{
        // Three neighbours, lone pair, one digit: opening, closing, or on
        // the first atom of the SMILES.
        .{ .smi = "C[S@+]1CCC(C)C1", .atom = 1, .inverted = true },
        .{ .smi = "C1C(C)CC[S@+]1C", .atom = 5, .inverted = true },
        .{ .smi = "[S@+]1(C)CCC(C)C1", .atom = 0, .inverted = true },
        .{ .smi = "c1ccc(cc1)[P@@]2CCCC(C2)C", .atom = 6, .inverted = true },
        // A zero-order or dative bond is no multiple bond.
        .{ .smi = "[Na+]~[P@]1CCC(C)C1", .atom = 1, .inverted = true },
        .{ .smi = "[Cu+]<-[P@]1CCC(C)C1", .atom = 1, .inverted = true },
        // No digit on the centre, or two.
        .{ .smi = "C[S@+](C1)CCC1C", .atom = 1, .inverted = false },
        .{ .smi = "C[P@]12CCC1CC2", .atom = 1, .inverted = false },
        // A hydrogen in the fourth position.
        .{ .smi = "C[P@H+]1CCC(C)C1", .atom = 1, .inverted = false },
        .{ .smi = "[P@H+]1(C)CCC(C)C1", .atom = 0, .inverted = false },
        // A multiple bond (sulfoxide) or four neighbours.
        .{ .smi = "C[S@]1(=O)CCC(C)C1", .atom = 1, .inverted = false },
        .{ .smi = "C[P@+]1(F)CCC(C)C1", .atom = 1, .inverted = false },
        .{ .smi = "C[C@]1(F)CCC(C)C1", .atom = 1, .inverted = false },
        // A hydrogen written as an atom is a neighbour like any other.
        .{ .smi = "C[P@+]1([H])CCC(C)C1", .atom = 1, .inverted = false },
    };
    for (cases) |c| {
        const open = try tagOf(c.smi, c.atom, .opensmiles);
        const rdkit = try tagOf(c.smi, c.atom, .rdkit);
        try testing.expect(open != .none);
        testing.expectEqual(if (c.inverted) open.flipped() else open, rdkit) catch |err| {
            std.debug.print("{s}\n", .{c.smi});
            return err;
        };
    }
}

test "the RDKit dialect reads both spellings RDKit tells apart as written" {
    // For RDKit these two are different molecules; in OpenSMILES they are
    // the same. Atom 6 is the phosphorus, with the same bond list order
    // apart from the ring-closure bond.
    const digit = "c1ccc(cc1)[P@@]2CCCC(C2)C";
    const no_digit = "c1ccc(cc1)[P@@](CC1C)CCC1";
    try testing.expectEqual(try tagOf(no_digit, 6, .opensmiles), try tagOf(no_digit, 6, .rdkit));
    try testing.expect(try tagOf(digit, 6, .opensmiles) != try tagOf(digit, 6, .rdkit));
}

test "zero-order bonds" {
    var m = try parseRaw(testing.allocator, "[Na+]~[Cl-].C~1CC~1.C~2CC2", null);
    defer m.deinit();
    try testing.expectEqual(BondOrder.zero, m.bonds.items[0].order);
    try testing.expectEqual(BondOrder.single, m.bonds.items[1].order);
    try testing.expectEqual(BondOrder.zero, m.bonds.items[m.bondBetween(2, 4).?].order);
    try testing.expectEqual(BondOrder.zero, m.bonds.items[m.bondBetween(5, 7).?].order);

    try expectInvalid("C~1CC=1");
    try expectInvalid("C~=C");
    try expectInvalid("~C");
    try expectInvalid("C~");
}
