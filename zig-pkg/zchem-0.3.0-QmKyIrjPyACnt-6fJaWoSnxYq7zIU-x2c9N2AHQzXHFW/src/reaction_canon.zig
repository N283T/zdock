//! Canonical reaction SMILES and a balance check for reaction SMILES (not
//! RDKit features).
//!
//! `canonical` writes a reaction so that the text does not depend on the
//! order of the molecules on each side, the order of their atoms or the
//! values of the map numbers: every molecule is written as canonical SMILES,
//! the molecules of each side are sorted, and the map numbers are replaced
//! by 1, 2, ... in the order the mapped reactant atoms are written. Map
//! numbers found on one side only say nothing about the reaction and are
//! dropped. The new numbers follow a canonical ranking of the whole
//! reaction (both sides and the atom correspondence as one graph), so they
//! are the same however the input numbered the atoms.
//!
//! `balance` compares the atoms (hydrogens included) and the charge of the
//! reactants with those of the products; agents are left out.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const smiles_writer = @import("smiles_writer.zig");
const element = @import("element.zig");
const root = @import("root.zig");
const canon = @import("canon.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const Error = Allocator.Error || error{
    /// The text is not `reactants>agents>products` or `reactants>>products`.
    NotAReaction,
    /// A molecule does not read as SMILES.
    InvalidMolecule,
};

/// A reaction SMILES taken apart: the molecules of each role.
pub const Parsed = struct {
    reactants: []Mol,
    agents: []Mol,
    products: []Mol,
};

/// Reads `reactants>agents>products`; each `.`-separated piece is one
/// molecule. Text after the first blank is ignored (a name).
pub fn parse(arena: Allocator, text: []const u8, dialect: root.smiles_parser.Dialect) Error!Parsed {
    const line = std.mem.trim(u8, text, " \t\r\n");
    const end = std.mem.indexOfAny(u8, line, " \t") orelse line.len;
    const rxn = line[0..end];
    const first = arrowFrom(rxn, 0) orelse return error.NotAReaction;
    const second = arrowFrom(rxn, first + 1) orelse return error.NotAReaction;
    if (arrowFrom(rxn, second + 1) != null) return error.NotAReaction;
    return .{
        .reactants = try parseSide(arena, rxn[0..first], dialect),
        .agents = try parseSide(arena, rxn[first + 1 .. second], dialect),
        .products = try parseSide(arena, rxn[second + 1 ..], dialect),
    };
}

/// The first `>` at or after `start` that is not the end of a dative bond
/// (`->`).
fn arrowFrom(text: []const u8, start: usize) ?usize {
    var i = start;
    while (std.mem.indexOfScalarPos(u8, text, i, '>')) |k| {
        if (k == 0 or text[k - 1] != '-') return k;
        i = k + 1;
    }
    return null;
}

fn parseSide(arena: Allocator, text: []const u8, dialect: root.smiles_parser.Dialect) Error![]Mol {
    var out: std.ArrayList(Mol) = .empty;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |piece| {
        if (piece.len == 0) continue;
        const m = root.parseSmiles(arena, piece, .{ .smiles_dialect = dialect, .cx_extensions = false }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidMolecule,
        };
        try out.append(arena, m);
    }
    return out.items;
}

pub const CanonicalOptions = struct {
    /// Keep the atom mapping (renumbered); without it every map number is
    /// dropped.
    maps: bool = true,
    /// Keep the agents; without it the middle part is empty.
    agents: bool = true,
};

/// New map numbers for the atoms of both sides: 1, 2, ... for the mapped
/// reactant atoms whose number a product atom has too, in the order of a
/// canonical ranking of the whole reaction (all molecules in one graph, a
/// product atom joined to its reactant atom by an extra bond, the side
/// told apart by an isotope offset). The ranking does not depend on how the
/// input orders or numbers anything, and where the reaction is symmetric
/// any choice gives the same text. 0 for atoms that lose their number.
fn canonicalMaps(arena: Allocator, parsed: Parsed) Allocator.Error![2][][]u32 {
    var combined = Mol.init(arena);
    const sides = [_][]Mol{ parsed.reactants, parsed.products };
    var offsets: [2][]AtomIdx = undefined;
    // Isotopes are shifted so that the two sides never share a class.
    const side_shift = [_]u16{ 0, 8192 };
    for (sides, &offsets, side_shift) |side, *offs, shift| {
        offs.* = try arena.alloc(AtomIdx, side.len);
        for (side, offs.*) |m, *off| {
            off.* = combined.numAtoms();
            for (m.atoms.items) |a| {
                var copy = a;
                copy.atom_map = 0;
                copy.isotope = a.isotope +| shift;
                _ = try combined.addAtom(copy);
            }
            for (m.bonds.items) |bond| {
                const bi = try combined.addBond(off.* + bond.begin, off.* + bond.end, bond.order);
                combined.bonds.items[bi] = bond;
                combined.bonds.items[bi].begin = off.* + bond.begin;
                combined.bonds.items[bi].end = off.* + bond.end;
                combined.bonds.items[bi].stereo_atoms = .{ off.* + bond.stereo_atoms[0], off.* + bond.stereo_atoms[1] };
            }
        }
    }
    // The first atom with each map number on each side.
    var first: [2]std.AutoHashMapUnmanaged(u32, AtomIdx) = .{ .empty, .empty };
    for (sides, offsets, &first) |side, offs, *f| {
        for (side, offs) |m, off| for (m.atoms.items, 0..) |a, i| {
            if (a.atom_map == 0) continue;
            const gop = try f.getOrPut(arena, a.atom_map);
            if (!gop.found_existing) gop.value_ptr.* = off + @as(AtomIdx, @intCast(i));
        };
    }
    var linked: std.ArrayList(AtomIdx) = .empty;
    var it = first[0].iterator();
    while (it.next()) |e| {
        const p = first[1].get(e.key_ptr.*) orelse continue;
        _ = try combined.addBond(e.value_ptr.*, p, .zero);
        try linked.append(arena, e.value_ptr.*);
    }
    const info = try combined.ringInfo();
    const rank = try canon.rankAtoms(arena, &combined, info, .{});
    const by_rank = struct {
        fn lt(r: []const u32, x: AtomIdx, y: AtomIdx) bool {
            return r[x] < r[y];
        }
    }.lt;
    std.mem.sort(AtomIdx, linked.items, rank, by_rank);
    var renumber: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    for (linked.items, 1..) |atom, k| {
        var found: ?u32 = null;
        var f = first[0].iterator();
        while (f.next()) |e| {
            if (e.value_ptr.* == atom) found = e.key_ptr.*;
        }
        try renumber.put(arena, found.?, @intCast(k));
    }
    var out: [2][][]u32 = undefined;
    for (sides, &out) |side, *o| {
        o.* = try arena.alloc([]u32, side.len);
        for (side, o.*) |m, *maps| {
            maps.* = try arena.alloc(u32, m.numAtoms());
            for (m.atoms.items, maps.*) |a, *x| x.* = if (a.atom_map == 0) 0 else renumber.get(a.atom_map) orelse 0;
        }
    }
    return out;
}

/// The canonical reaction SMILES of a parsed reaction. The molecules' map
/// numbers are changed.
pub fn canonical(arena: Allocator, parsed: Parsed, options: CanonicalOptions) Allocator.Error![]const u8 {
    const sides = [_][]Mol{ parsed.reactants, parsed.products };
    if (options.maps) {
        const maps = try canonicalMaps(arena, parsed);
        for (sides, maps) |side, side_maps| {
            for (side, side_maps) |*m, mm| for (m.atoms.items, mm) |*a, x| {
                a.atom_map = x;
            };
        }
    } else {
        for (sides) |side| for (side) |*m| for (m.atoms.items) |*a| {
            a.atom_map = 0;
        };
    }
    for (parsed.agents) |*m| for (m.atoms.items) |*a| {
        a.atom_map = 0;
    };

    var out: std.ArrayList(u8) = .empty;
    try writeSide(arena, parsed.reactants, &out);
    try out.append(arena, '>');
    if (options.agents) try writeSide(arena, parsed.agents, &out);
    try out.append(arena, '>');
    try writeSide(arena, parsed.products, &out);
    return out.items;
}

fn lessString(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn writeSide(arena: Allocator, mols: []Mol, out: *std.ArrayList(u8)) Allocator.Error!void {
    const texts = try arena.alloc([]const u8, mols.len);
    for (mols, texts) |*m, *t| t.* = try smiles_writer.write(arena, m, .{});
    std.mem.sort([]const u8, texts, {}, lessString);
    for (texts, 0..) |t, k| {
        if (k > 0) try out.append(arena, '.');
        try out.appendSlice(arena, t);
    }
}

/// Atom and charge totals of the two sides of a reaction.
pub const Balance = struct {
    /// Per atomic number (index), products minus reactants; hydrogens
    /// include the implicit ones.
    delta: [119]i64,
    /// Total formal charge, products minus reactants.
    charge: i64,
    /// Map numbers that a product atom carries but no reactant atom does,
    /// or that sit on atoms of different elements on the two sides, or
    /// occur twice on one side.
    bad_maps: u32,

    pub fn balanced(self: *const Balance) bool {
        for (self.delta) |d| {
            if (d != 0) return false;
        }
        return self.charge == 0;
    }
};

/// `balance`: products minus reactants, element by element.
pub fn balance(parsed: Parsed) Balance {
    var b: Balance = .{ .delta = @splat(0), .charge = 0, .bad_maps = 0 };
    for ([_][]Mol{ parsed.reactants, parsed.products }, [_]i64{ -1, 1 }) |side, sign| {
        for (side) |m| for (m.atoms.items) |a| {
            b.delta[a.atomic_num] += sign;
            b.delta[1] += sign * @as(i64, a.totalHs());
            b.charge += sign * @as(i64, a.formal_charge);
        };
    }
    b.bad_maps = checkMaps(parsed);
    return b;
}

fn checkMaps(parsed: Parsed) u32 {
    var bad: u32 = 0;
    for (parsed.products, 0..) |pm, pk| for (pm.atoms.items, 0..) |pa, pi| {
        if (pa.atom_map == 0) continue;
        // Twice among the products.
        var twice = false;
        for (parsed.products, 0..) |qm, qk| for (qm.atoms.items, 0..) |qa, qi| {
            if (qa.atom_map == pa.atom_map and (qk != pk or qi != pi) and (qk < pk or (qk == pk and qi < pi))) twice = true;
        };
        if (twice) {
            bad += 1;
            continue;
        }
        var found: u32 = 0;
        var same_element = true;
        for (parsed.reactants) |rm| for (rm.atoms.items) |ra| {
            if (ra.atom_map != pa.atom_map) continue;
            found += 1;
            if (ra.atomic_num != pa.atomic_num) same_element = false;
        };
        if (found != 1 or !same_element) bad += 1;
    };
    return bad;
}

/// The differences of a balance as text: `ok`, or element counts in Hill
/// order (`C`, `H`, then alphabetical) and the charge, products minus
/// reactants, e.g. `H-2 O-1`.
pub fn describe(arena: Allocator, b: *const Balance) Allocator.Error![]const u8 {
    if (b.balanced()) return "ok";
    var out: std.ArrayList(u8) = .empty;
    var order: std.ArrayList(u8) = .empty;
    for (b.delta, 0..) |d, z| {
        if (d != 0) try order.append(arena, @intCast(z));
    }
    const hill = struct {
        fn key(z: u8) u32 {
            return switch (z) {
                6 => 0,
                1 => 1,
                else => 2,
            };
        }
        fn lt(_: void, x: u8, y: u8) bool {
            if (key(x) != key(y)) return key(x) < key(y);
            return std.mem.order(u8, element.symbol(x), element.symbol(y)) == .lt;
        }
    };
    std.mem.sort(u8, order.items, {}, hill.lt);
    for (order.items) |z| {
        if (out.items.len > 0) try out.append(arena, ' ');
        try out.print(arena, "{s}{s}{d}", .{ element.symbol(z), if (b.delta[z] > 0) "+" else "", b.delta[z] });
    }
    if (b.charge != 0) {
        if (out.items.len > 0) try out.append(arena, ' ');
        try out.print(arena, "charge{s}{d}", .{ if (b.charge > 0) "+" else "", b.charge });
    }
    return out.items;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

fn canonText(arena: Allocator, text: []const u8, options: CanonicalOptions) ![]const u8 {
    return canonical(arena, try parse(arena, text, .opensmiles), options);
}

test "canonical reaction SMILES ignore order and map numbers" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = try canonText(arena, "[CH3:1][C:2](=[O:3])[OH:4].[NH2:5][CH3:6]>CO>[CH3:1][C:2](=[O:3])[NH:5][CH3:6]", .{});
    const b = try canonText(arena, "[CH3:16][NH2:12].[OH:9][C:7](=[O:3])[CH3:2]>CO>[CH3:16][NH:12][C:7]([CH3:2])=[O:3]", .{});
    try testing.expectEqualStrings(a, b);
    const c = try canonText(arena, "CC(=O)O.NC>>CNC(C)=O", .{ .maps = false });
    const d = try canonText(arena, "CN.OC(C)=O>>CC(=O)NC", .{ .maps = false });
    try testing.expectEqualStrings(c, d);
}

test "reaction balance" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var b = balance(try parse(arena, "CC(=O)O.NC>>CNC(C)=O.O", .opensmiles));
    try testing.expect(b.balanced());
    b = balance(try parse(arena, "CC(=O)O.NC>>CNC(C)=O", .opensmiles));
    try testing.expectEqualStrings("H-2 O-1", try describe(arena, &b));
    // `->` is a dative bond, not an arrow.
    b = balance(try parse(arena, "N.[Cu+2]>>N->[Cu+2]", .opensmiles));
    try testing.expect(b.balanced());
    try testing.expectError(error.NotAReaction, parse(arena, "C>>C>C", .opensmiles));
}
