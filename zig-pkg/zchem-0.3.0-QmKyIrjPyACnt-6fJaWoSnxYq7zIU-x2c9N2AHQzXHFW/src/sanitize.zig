//! Sanitization: turning a parsed graph into a chemically consistent
//! molecule.
//!
//! The steps mirror RDKit's `sanitizeMol`: charge-separate hypervalent
//! nitrogens, check valences, kekulize, assign radicals, perceive
//! aromaticity, and settle hydrogen counts in the aromatic form.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const valence = @import("valence.zig");
const kekulize = @import("kekulize.zig");
const aromaticity = @import("aromaticity.zig");
const element = @import("element.zig");
const canon = @import("canon.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const SanitizeError = valence.ValenceError || kekulize.KekulizeError;

fn explicitValence(mol: *const Mol, idx: AtomIdx) i32 {
    return valence.calcExplicit(mol, idx, false) catch 0;
}

/// Rewrites neutral five-valent nitrogens in their charge-separated form:
/// `CN(=O)=O` becomes `C[N+](=O)[O-]`, `CN=N#N` becomes `CN=[N+]=[N-]`.
/// Oxygens are handled for every nitrogen before any N#N triple bond, so a
/// nitro group next to an azide resolves the same way in any atom order.
fn cleanUpNitrogens(mol: *Mol) void {
    const Pass = struct { partner: u8, from: mol_mod.BondOrder, to: mol_mod.BondOrder };
    const passes = [_]Pass{
        .{ .partner = 8, .from = .double, .to = .single },
        .{ .partner = 7, .from = .triple, .to = .double },
    };
    for (passes) |pass| {
        for (mol.atoms.items, 0..) |*atom, i| {
            if (atom.atomic_num != 7 or atom.formal_charge != 0) continue;
            const idx: AtomIdx = @intCast(i);
            if (explicitValence(mol, idx) != 5) continue;
            for (mol.bondsOf(idx)) |bi| {
                const b = &mol.bonds.items[bi];
                const nbr = &mol.atoms.items[b.other(idx)];
                if (nbr.atomic_num != pass.partner or nbr.formal_charge != 0 or b.order != pass.from) continue;
                b.order = pass.to;
                atom.formal_charge = 1;
                nbr.formal_charge = -1;
                break;
            }
        }
    }
}

/// `C=P(=O)X` type phosphorus (five-valent, three neighbours, one double bond
/// to oxygen and one to carbon or nitrogen) becomes `C=[P+]([O-])X`. The
/// bond to carbon or nitrogen may still be an aromatic one.
fn cleanUpPhosphorus(mol: *Mol, idx: AtomIdx) void {
    const atom = &mol.atoms.items[idx];
    if (atom.formal_charge != 0) return;
    if (explicitValence(mol, idx) != 5 or mol.degree(idx) != 3) return;
    var to_oxygen: ?mol_mod.BondIdx = null;
    var has_double_to_c_or_n = false;
    for (mol.bondsOf(idx)) |bi| {
        const b = mol.bonds.items[bi];
        const nbr_idx = b.other(idx);
        const nbr = mol.atoms.items[nbr_idx];
        const c_or_n = (nbr.atomic_num == 6 or nbr.atomic_num == 7) and mol.degree(nbr_idx) >= 2;
        // Deliberately not RDKit: an aromatic bond counts. With a valence
        // of five and three neighbours the two aromatic bonds of `O=p1ccccc1`
        // can only become one double and one single bond, so this is the
        // same phosphorus as in `O=P1=CC=CC=C1` and must come out the same.
        if (b.order == .aromatic and c_or_n) has_double_to_c_or_n = true;
        if (b.order != .double) continue;
        if (nbr.atomic_num == 8 and nbr.formal_charge == 0) {
            to_oxygen = bi;
        } else if (c_or_n) {
            has_double_to_c_or_n = true;
        }
    }
    const bi = to_oxygen orelse return;
    if (!has_double_to_c_or_n) return;
    const b = &mol.bonds.items[bi];
    mol.atoms.items[b.other(idx)].formal_charge = -1;
    b.order = .single;
    atom.formal_charge = 1;
}

/// Halogen oxoacids and oxoanions are written with separated charges:
/// `OCl(=O)(=O)=O` becomes `O[Cl+3]([O-])([O-])[O-]`.
fn cleanUpHalogen(mol: *Mol, idx: AtomIdx) void {
    const atom = &mol.atoms.items[idx];
    if (atom.formal_charge != 0) return;
    // Count the hydrogens the valence model is about to add: `COI(=O)O` is
    // written back as `CO[IH](=O)O`, and both must be treated alike.
    const bonded = explicitValence(mol, idx);
    const implicit = valence.calcImplicit(mol, idx, std.math.cast(i8, bonded) orelse return, false) catch 0;
    const ev = bonded + implicit;
    if (ev != 7 and ev != 5 and ev != 3) return;
    for (mol.bondsOf(idx)) |bi| {
        if (mol.atoms.items[mol.neighbor(idx, bi)].atomic_num != 8) return;
    }
    var charge: i8 = 0;
    for (mol.bondsOf(idx)) |bi| {
        const b = &mol.bonds.items[bi];
        if (b.order != .double) continue;
        b.order = .single;
        mol.atoms.items[b.other(idx)].formal_charge = -1;
        charge += 1;
    }
    atom.formal_charge = charge;
}

fn cleanUp(mol: *Mol) void {
    cleanUpNitrogens(mol);
    for (0..mol.numAtoms()) |i| {
        switch (mol.atoms.items[i].atomic_num) {
            15 => cleanUpPhosphorus(mol, @intCast(i)),
            17, 35, 53 => cleanUpHalogen(mol, @intCast(i)),
            else => {},
        }
    }
}

/// How many bonds too many a non-metal has for any of its valences, such
/// as the oxygen of water or a halide ion bound to a metal. 0 when it fits.
fn excessValence(mol: *const Mol, idx: AtomIdx) i32 {
    const atom = mol.atoms.items[idx];
    if (element.isMetal(atom.atomic_num)) return 0;
    const eff = @as(i32, atom.atomic_num) - atom.formal_charge;
    if (eff <= 0 or eff > element.max_atomic_num) return 0;
    const vals = element.valences(@intCast(eff));
    const max_valence: i32 = vals[vals.len - 1];
    const ev = explicitValence(mol, idx);
    // An anion with a closed shell, such as bromide, has no bond to give at
    // all; any bond it has to a metal is the ion coordinating.
    if (max_valence == 0 and vals.len == 1 and atom.formal_charge < 0) return ev;
    if (max_valence <= 0) return 0;
    if (ev > max_valence) return ev - max_valence;
    const total_degree = @as(i32, @intCast(mol.degree(idx))) + atom.explicit_hs;
    return @intFromBool(ev == max_valence and atom.is_aromatic and total_degree == 4);
}

fn canDonate(atomic_num: u8) bool {
    return switch (atomic_num) {
        1, 2, 9, 10 => false,
        else => true,
    };
}

fn dativeCount(mol: *const Mol, idx: AtomIdx) usize {
    var n: usize = 0;
    for (mol.bondsOf(idx)) |bi| n += @intFromBool(mol.bonds.items[bi].order == .dative);
    return n;
}

/// The bond from `idx` to a metal that becomes dative next, or null when
/// `idx` needs none.
///
/// Normally that is a single bond. Some dictionaries also draw a double
/// bond from a ligand atom that has no electrons left for one (`V=N` to a
/// pyridine nitrogen); such a bond qualifies only when the atom is over by
/// at least its order, so that no valence is taken away that the atom is
/// entitled to. Among the bonds that qualify the highest order goes first,
/// then the metal with the fewest dative bonds so far, then the highest
/// canonical rank, so the result does not depend on atom order.
fn bondToFix(mol: *const Mol, rank: ?[]const u32, idx: AtomIdx) ?mol_mod.BondIdx {
    if (!canDonate(mol.atoms.items[idx].atomic_num)) return null;
    const excess = excessValence(mol, idx);
    if (excess <= 0) return null;
    var best: ?mol_mod.BondIdx = null;
    for (mol.bondsOf(idx)) |bi| {
        const b = mol.bonds.items[bi];
        const order: i32 = switch (b.order) {
            .single => 1,
            .double => 2,
            .triple => 3,
            else => continue,
        };
        const metal = b.other(idx);
        if (order > excess or !element.isMetal(mol.atoms.items[metal].atomic_num)) continue;
        const ranks = rank orelse return bi;
        if (best) |cur| {
            const cur_bond = mol.bonds.items[cur];
            const cur_metal = cur_bond.other(idx);
            const cur_order = cur_bond.order.valenceTwice();
            const nd = dativeCount(mol, metal);
            const cur_nd = dativeCount(mol, cur_metal);
            if (b.order.valenceTwice() != cur_order) {
                if (b.order.valenceTwice() > cur_order) best = bi;
            } else if (nd < cur_nd or (nd == cur_nd and ranks[metal] > ranks[cur_metal])) best = bi;
        } else best = bi;
    }
    return best;
}

/// Turns bonds from overvalent non-metals to metals into dative bonds,
/// following the IUPAC picture of ligand-to-metal coordination:
/// `[OH2][Ca+2]` becomes `[OH2]->[Ca+2]`. `bondToFix` says which bond goes.
///
/// Unlike RDKit, which converts one bond per atom and call, this repeats
/// until the atom is no longer overvalent, so sanitizing is idempotent.
fn cleanUpOrganometallics(allocator: Allocator, mol: *Mol) Allocator.Error!void {
    var needed = false;
    for (0..mol.numAtoms()) |i| {
        if (bondToFix(mol, null, @intCast(i)) != null) {
            needed = true;
            break;
        }
    }
    if (!needed) return;

    valence.update(mol, false, null) catch unreachable;
    const info = try mol.ringInfo();
    const rank = try canon.rankAtoms(allocator, mol, info, .{ .stereo = false });
    defer allocator.free(rank);
    const by_rank = try allocator.alloc(AtomIdx, rank.len);
    defer allocator.free(by_rank);
    for (rank, 0..) |r, i| by_rank[r] = @intCast(i);

    for (by_rank) |idx| {
        // Keep converting until the atom fits its valence: stopping after one
        // bond (as RDKit does) would convert another each time the molecule
        // is read again.
        while (bondToFix(mol, rank, idx)) |bi| convert(mol, idx, bi);
    }
    // Dative bonds do not count for ring perception, so the rings found
    // above (for the ranking) are no longer right.
    mol.invalidateRings();
}

fn convert(mol: *Mol, idx: AtomIdx, bi: mol_mod.BondIdx) void {
    const b = &mol.bonds.items[bi];
    const metal = b.other(idx);
    b.order = .dative;
    b.begin = idx;
    b.end = metal;
    // A double bond that turns out to be a dative bond has no cis/trans.
    b.stereo = .none;
}

/// After aromaticity perception an aromatic atom is only filled up to its
/// default valence, which can drop a hydrogen the Kekule form had (pyrrole
/// nitrogen). Such hydrogens are made explicit so they are not lost.
pub fn adjustHs(mol: *Mol) void {
    for (0..mol.numAtoms()) |i| {
        const idx: AtomIdx = @intCast(i);
        const atom = &mol.atoms.items[idx];
        const old_implicit = atom.implicit_hs;
        const ev = valence.calcExplicit(mol, idx, false) catch continue;
        const new_implicit = valence.calcImplicit(mol, idx, ev, false) catch continue;
        if (new_implicit < old_implicit) atom.explicit_hs += @intCast(old_implicit - new_implicit);
        valence.updateAtom(mol, idx, false) catch {};
    }
}

/// Optional detail about a sanitization failure.
pub const Diagnostic = struct {
    atom: ?AtomIdx = null,
};

pub const Options = struct {
    /// Rewrite hypervalent nitro groups and the like in their
    /// charge-separated form first (RDKit: `SANITIZE_CLEANUP`).
    clean_up: bool = true,
    /// Fail on an atom with more bonds than its valences allow (RDKit:
    /// `SANITIZE_PROPERTIES`).
    check_valence: bool = true,
    /// Accept what a strict sanitization rejects, as written, and mark it
    /// on the atoms (`mol_mod.AtomWarnings`) instead of failing: an atom
    /// over its valence, an aromatic system that has no Kekule structure
    /// (left aromatic; the molecule's other systems are perceived as
    /// usual), an aromatic atom that can be in no aromatic system: outside
    /// every ring, or without an aromatic or multiple bond (read as
    /// aliphatic).
    /// For collections that must hold every record a source has, right or
    /// wrong. Only memory can then fail. A molecule a strict sanitization
    /// accepts comes out the same either way, with no warnings.
    lenient: bool = false,
};

pub fn sanitize(allocator: Allocator, mol: *Mol, diag: ?*Diagnostic) SanitizeError!void {
    return sanitizeWith(allocator, mol, .{}, diag);
}

/// `sanitize` with steps left out, for intermediates that are sanitized
/// again later, or lenient (`Options.lenient`).
pub fn sanitizeWith(allocator: Allocator, mol: *Mol, options: Options, diag: ?*Diagnostic) SanitizeError!void {
    for (mol.atoms.items) |*a| a.warnings = .{};
    if (!options.lenient) return sanitizeSteps(allocator, mol, options, diag);

    // A molecule the strict steps accept must come out exactly as they
    // leave it, so they run first on a copy of the state they change.
    const atoms = try allocator.dupe(mol_mod.Atom, mol.atoms.items);
    defer allocator.free(atoms);
    const bonds = try allocator.dupe(mol_mod.Bond, mol.bonds.items);
    defer allocator.free(bonds);
    sanitizeSteps(allocator, mol, options, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidValence, error.CannotKekulize, error.AromaticOutsideRing => {
            @memcpy(mol.atoms.items, atoms);
            @memcpy(mol.bonds.items, bonds);
            // The strict steps may have cached rings with dative bonds
            // that are single bonds again.
            mol.invalidateRings();
            try sanitizeLenient(allocator, mol, options);
        },
    };
}

/// Valences without the strict check, each atom that fails it marked.
fn lenientValence(mol: *Mol) void {
    for (mol.atoms.items, 0..) |*a, i| {
        const idx: AtomIdx = @intCast(i);
        a.warnings.over_valence = false;
        valence.updateAtom(mol, idx, true) catch {
            a.warnings.over_valence = true;
            // Not strict, this cannot fail.
            valence.updateAtom(mol, idx, false) catch unreachable;
        };
    }
}

fn sanitizeLenient(allocator: Allocator, mol: *Mol, options: Options) Allocator.Error!void {
    if (options.clean_up) cleanUp(mol);
    try cleanUpOrganometallics(allocator, mol);
    const info = try mol.ringInfo();
    // A link between aromatic rings is a single bond (kekulization makes it
    // one), and the valences must say so from the start, or the hydrogens
    // of its ends depend on whether it was written.
    for (mol.bonds.items, 0..) |*b, k| {
        if (b.order != .aromatic or info.isBondInRing(@intCast(k))) continue;
        b.order = .single;
        b.is_aromatic = false;
    }
    // An aromatic atom outside every ring, or one with neither an aromatic
    // nor a multiple bond (a `c` in a ring of aliphatic atoms), can be part
    // of no aromatic system: it is read as aliphatic.
    var demoted = false;
    for (mol.atoms.items, 0..) |*a, i| {
        if (!a.is_aromatic) continue;
        const idx: AtomIdx = @intCast(i);
        var in_system = info.isAtomInRing(idx);
        if (in_system) {
            in_system = false;
            for (mol.bondsOf(idx)) |bi| {
                switch (mol.bonds.items[bi].order) {
                    .aromatic, .double, .triple, .quadruple => in_system = true,
                    else => {},
                }
            }
        }
        if (in_system) continue;
        a.is_aromatic = false;
        a.warnings.aromatic_outside_ring = true;
        demoted = true;
    }
    // The groups `cleanUp` rewrites are found by their valences, which an
    // aromatic bond hides: `c1ccccc1n(=O)=O` has its nitro group only now.
    // Without this the molecule written and read again would differ.
    if (demoted and options.clean_up) cleanUp(mol);
    lenientValence(mol);

    const atoms = try allocator.dupe(mol_mod.Atom, mol.atoms.items);
    defer allocator.free(atoms);
    const bonds = try allocator.dupe(mol_mod.Bond, mol.bonds.items);
    defer allocator.free(bonds);
    var unkekulized: ?[]bool = null;
    defer if (unkekulized) |u| allocator.free(u);
    kekulize.kekulize(allocator, mol, info) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.CannotKekulize, error.AromaticOutsideRing => {
            unkekulized = try kekulizeWhatCan(allocator, mol, info, atoms, bonds);
        },
    };
    lenientValence(mol);
    valence.assignRadicals(mol);
    _ = try aromaticity.perceive(allocator, mol, info);
    // Before the restoring below: it compares the hydrogens of the Kekule
    // form with those of the aromatic one.
    adjustHs(mol);

    // The systems without a Kekule structure go back to how they were
    // written. Their atoms keep the radical counts of the input: the
    // assignment needs the Kekule form. Only their valences change: every
    // bond restored joins two of their atoms, or one of them and an atom of
    // no aromatic system (a dummy atom written in the ring, `c1c*c[CH]c1`),
    // whose valence is updated too.
    if (unkekulized) |u| {
        const touched = try allocator.dupe(bool, u);
        defer allocator.free(touched);
        for (mol.atoms.items, atoms, u) |*a, before, bad| {
            if (!bad) continue;
            a.* = before;
            a.warnings.not_kekulized = true;
        }
        for (mol.bonds.items, bonds, 0..) |*b, before, k| {
            if (before.order != .aromatic or !info.isBondInRing(@intCast(k))) continue;
            const ends = [2]AtomIdx{ before.begin, before.end };
            if (!u[ends[0]] and !u[ends[1]]) continue;
            // The other end must not be in a system that was kekulized.
            var restore = true;
            for (ends) |e| restore = restore and (u[e] or !atoms[e].is_aromatic);
            if (!restore) continue;
            b.* = before;
            b.is_aromatic = true;
            for (ends) |e| touched[e] = true;
        }
        for (mol.atoms.items, touched, 0..) |*a, bad, i| {
            if (!bad) continue;
            const idx: AtomIdx = @intCast(i);
            a.warnings.over_valence = false;
            valence.updateAtom(mol, idx, true) catch {
                a.warnings.over_valence = true;
                valence.updateAtom(mol, idx, false) catch unreachable;
            };
        }
    }
}

/// Kekulizes the aromatic systems (atoms joined by aromatic bonds) that
/// have a Kekule structure, after `kekulize.kekulize` failed on the whole
/// molecule, and returns which atoms are in the others. The systems are
/// independent: each is tried with the others written as plain single
/// bonds. The molecule is left kekulized with the failed systems in that
/// placeholder form; `atoms` and `bonds` are its state before.
fn kekulizeWhatCan(
    allocator: Allocator,
    mol: *Mol,
    info: *const @import("rings.zig").RingInfo,
    atoms: []const mol_mod.Atom,
    bonds: []const mol_mod.Bond,
) Allocator.Error![]bool {
    const n = atoms.len;
    const none = std.math.maxInt(u32);
    // Union-find over aromatic atoms.
    const parent = try allocator.alloc(u32, n);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = if (atoms[i].is_aromatic) @intCast(i) else none;
    const find = struct {
        fn f(p: []u32, x: u32) u32 {
            var r = x;
            while (p[r] != r) r = p[r];
            var y = x;
            while (p[y] != r) {
                const next = p[y];
                p[y] = r;
                y = next;
            }
            return r;
        }
    }.f;
    // Systems are joined by ring bonds only: a link between two rings
    // (`c1ccccc1c1ccccc1`) is a single bond, whichever way it is written.
    for (bonds, 0..) |b, k| {
        if (b.order != .aromatic or !info.isBondInRing(@intCast(k))) continue;
        if (parent[b.begin] == none or parent[b.end] == none) continue;
        const ra = find(parent, b.begin);
        const rb = find(parent, b.end);
        if (ra != rb) parent[@max(ra, rb)] = @min(ra, rb);
    }
    const comp = try allocator.alloc(u32, n);
    defer allocator.free(comp);
    for (comp, 0..) |*c, i| c.* = if (parent[i] == none) none else find(parent, @intCast(i));

    const bad = try allocator.alloc(bool, n);
    errdefer allocator.free(bad);
    @memset(bad, false);
    const tried = try allocator.alloc(bool, n);
    defer allocator.free(tried);
    @memset(tried, false);

    const Mask = struct {
        /// Writes the systems `drop` selects as single bonds.
        fn apply(m: *Mol, a0: []const mol_mod.Atom, b0: []const mol_mod.Bond, c: []const u32, ctx: anytype) void {
            @memcpy(m.atoms.items, a0);
            @memcpy(m.bonds.items, b0);
            for (m.atoms.items, c) |*a, ci| {
                if (ci != none and ctx.drop(ci)) a.is_aromatic = false;
            }
            for (m.bonds.items) |*b| {
                if (b.order != .aromatic) continue;
                const ci = if (c[b.begin] != none) c[b.begin] else c[b.end];
                if (ci == none or !ctx.drop(ci)) continue;
                b.order = .single;
                b.is_aromatic = false;
            }
            for (0..m.numAtoms()) |i| valence.updateAtom(m, @intCast(i), false) catch unreachable;
        }
    };

    for (comp) |root| {
        if (root == none or tried[root]) continue;
        tried[root] = true;
        Mask.apply(mol, atoms, bonds, comp, struct {
            keep: u32,
            fn drop(self: @This(), ci: u32) bool {
                return ci != self.keep;
            }
        }{ .keep = root });
        kekulize.kekulize(allocator, mol, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.CannotKekulize, error.AromaticOutsideRing => {
                for (bad, comp) |*b, ci| b.* = b.* or ci == root;
            },
        };
    }

    const Bad = struct {
        bad: []const bool,
        fn drop(self: @This(), ci: u32) bool {
            return self.bad[ci];
        }
    };
    // `bad` is indexed by atom; a system's root is one of its atoms, so the
    // root's entry says for the whole system.
    Mask.apply(mol, atoms, bonds, comp, Bad{ .bad = bad });
    kekulize.kekulize(allocator, mol, info) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // Each system kekulizes alone, so together they must; should that
        // ever fail, every system is left as written.
        error.CannotKekulize, error.AromaticOutsideRing => {
            for (bad, comp) |*b, ci| b.* = ci != none;
            Mask.apply(mol, atoms, bonds, comp, Bad{ .bad = bad });
        },
    };
    return bad;
}

fn sanitizeSteps(allocator: Allocator, mol: *Mol, options: Options, diag: ?*Diagnostic) SanitizeError!void {
    if (options.clean_up) cleanUp(mol);
    try cleanUpOrganometallics(allocator, mol);
    var vdiag: valence.Diagnostic = .{};
    valence.update(mol, options.check_valence, &vdiag) catch |err| {
        if (diag) |d| d.atom = vdiag.atom;
        return err;
    };
    const info = try mol.ringInfo();
    try kekulize.kekulize(allocator, mol, info);
    valence.update(mol, options.check_valence, &vdiag) catch |err| {
        if (diag) |d| d.atom = vdiag.atom;
        return err;
    };
    valence.assignRadicals(mol);

    // Only a ring with an atom the aromatic model was not made for needs
    // the check below; its Kekule form is kept for it.
    var suspect = false;
    for (mol.atoms.items, 0..) |a, i| {
        if (isUnusualAromatic(a) and info.isAtomInRing(@intCast(i))) suspect = true;
    }
    if (!suspect) {
        _ = try aromaticity.perceive(allocator, mol, info);
        adjustHs(mol);
        return;
    }
    const kekule_atoms = try allocator.dupe(mol_mod.Atom, mol.atoms.items);
    defer allocator.free(kekule_atoms);
    const kekule_bonds = try allocator.dupe(mol_mod.Bond, mol.bonds.items);
    defer allocator.free(kekule_bonds);
    _ = try aromaticity.perceive(allocator, mol, info);
    adjustHs(mol);
    try keepReadable(allocator, mol, info, kekule_atoms, kekule_bonds);
}

/// Atoms the aromaticity rules accept (RDKit's do too) although the
/// aromatic form they give need not have a Kekule structure for a reader:
/// elements other than C, N, O and S, and charges beyond one.
fn isUnusualAromatic(a: mol_mod.Atom) bool {
    return switch (a.atomic_num) {
        0 => false,
        6, 7, 8, 16 => a.formal_charge > 1 or a.formal_charge < -1,
        else => true,
    };
}

/// Makes sure the aromatic form just perceived reads back as itself.
///
/// The rules that say which atoms are aromatic and the rules that say which
/// aromatic atoms take a double bond (`kekulize.zig`) were written
/// separately, in RDKit and here, and disagree on some atoms no ordinary
/// molecule has: `C1=CC=CC=[N+2]1` becomes `c1cc[n+2]cc1`, in which the
/// reader finds no place for the third double bond, and the aluminium of
/// `C1=CC=CC=[Al]1` is aromatic but has no aromatic symbol to be written
/// with. RDKit writes such SMILES and cannot read them. Here the unusual
/// atoms (`isUnusualAromatic`) of a system that does not come back are
/// barred from being aromatic and perception runs again, from the Kekule
/// form `kekule_atoms` and `kekule_bonds`, until what is left does.
fn keepReadable(
    allocator: Allocator,
    mol: *Mol,
    info: *const @import("rings.zig").RingInfo,
    kekule_atoms: []const mol_mod.Atom,
    kekule_bonds: []const mol_mod.Bond,
) Allocator.Error!void {
    const smiles_writer = @import("smiles_writer.zig");
    const n = mol.numAtoms();
    var barred: ?[]bool = null;
    defer if (barred) |b| allocator.free(b);
    const aromatic_atoms = try allocator.alloc(mol_mod.Atom, n);
    defer allocator.free(aromatic_atoms);
    const aromatic_bonds = try allocator.alloc(mol_mod.Bond, mol.numBonds());
    defer allocator.free(aromatic_bonds);
    const read_atoms = try allocator.alloc(mol_mod.Atom, n);
    defer allocator.free(read_atoms);
    const read_bonds = try allocator.alloc(mol_mod.Bond, mol.numBonds());
    defer allocator.free(read_bonds);

    while (true) {
        var any = false;
        for (mol.atoms.items) |a| any = any or (a.is_aromatic and isUnusualAromatic(a));
        if (!any) return;
        @memcpy(aromatic_atoms, mol.atoms.items);
        @memcpy(aromatic_bonds, mol.bonds.items);

        // The molecule as a reader of its SMILES has it before kekulizing:
        // a hydrogen count on the atoms written in brackets, none on the
        // others.
        for (mol.atoms.items, 0..) |*a, i| {
            if (!a.is_aromatic) continue;
            const chiral = a.chiral_tag != .none or a.nontet.shape != .none;
            if (smiles_writer.atomNeedsBracket(mol, @intCast(i), .{}, chiral)) {
                a.explicit_hs = a.totalHs();
                a.no_implicit = true;
            } else {
                a.explicit_hs = 0;
                a.no_implicit = false;
            }
        }
        // An element without an aromatic symbol is read as aliphatic, and
        // its bonds, written without a symbol, as single bonds.
        for (mol.atoms.items) |*a| {
            if (a.is_aromatic and a.atomic_num != 0 and !smiles_writer.writesLowercase(a.atomic_num)) a.is_aromatic = false;
        }
        for (mol.bonds.items) |*b| {
            if (b.order != .aromatic) continue;
            for ([_]AtomIdx{ b.begin, b.end }) |e| {
                if (aromatic_atoms[e].is_aromatic and !mol.atoms.items[e].is_aromatic) {
                    b.order = .single;
                    b.is_aromatic = false;
                }
            }
        }
        valence.update(mol, false, null) catch unreachable;
        @memcpy(read_atoms, mol.atoms.items);
        @memcpy(read_bonds, mol.bonds.items);

        var bad: ?[]bool = null;
        defer if (bad) |b| allocator.free(b);
        if (kekulize.kekulize(allocator, mol, info)) |_| {
            // Kekulized; the same atoms must be aromatic again, with the
            // same hydrogens.
            valence.update(mol, false, null) catch unreachable;
            valence.assignRadicals(mol);
            _ = try aromaticity.perceiveWith(allocator, mol, info, .{ .barred = barred });
            adjustHs(mol);
            var same = true;
            for (mol.atoms.items, aromatic_atoms) |a, b| {
                same = same and a.is_aromatic == b.is_aromatic and a.totalHs() == b.totalHs() and
                    a.radical_electrons == b.radical_electrons;
            }
            if (same) {
                @memcpy(mol.atoms.items, aromatic_atoms);
                @memcpy(mol.bonds.items, aromatic_bonds);
                return;
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.CannotKekulize, error.AromaticOutsideRing => {
                bad = try kekulizeWhatCan(allocator, mol, info, read_atoms, read_bonds);
                // An atom read as aliphatic belongs to the systems it was
                // aromatic with.
                for (aromatic_bonds) |b| {
                    if (b.order != .aromatic) continue;
                    if (bad.?[b.begin] and !read_atoms[b.end].is_aromatic) bad.?[b.end] = true;
                    if (bad.?[b.end] and !read_atoms[b.begin].is_aromatic) bad.?[b.begin] = true;
                }
            },
        }

        if (barred == null) {
            barred = try allocator.alloc(bool, n);
            @memset(barred.?, false);
        }
        // The unusual atoms of the systems that failed, or every unusual
        // aromatic atom when it cannot be said which system it was.
        var newly: usize = 0;
        for ([_]bool{ true, false }) |by_system| {
            for (aromatic_atoms, 0..) |a, i| {
                if (!a.is_aromatic or !isUnusualAromatic(a) or barred.?[i]) continue;
                if (by_system and (bad == null or !bad.?[i])) continue;
                barred.?[i] = true;
                newly += 1;
            }
            if (newly != 0) break;
        }
        @memcpy(mol.atoms.items, kekule_atoms);
        @memcpy(mol.bonds.items, kekule_bonds);
        _ = try aromaticity.perceiveWith(allocator, mol, info, .{ .barred = barred });
        adjustHs(mol);
        // Nothing left to bar: the usual atoms decide, as they always did.
        if (newly == 0) return;
    }
}

const testing = std.testing;
const parseRaw = @import("smiles_parser.zig").parseRaw;

test "nitro groups are charge separated" {
    var m = try parseRaw(testing.allocator, "CN(=O)=O", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    try testing.expectEqual(@as(i8, 1), m.atoms.items[1].formal_charge);
    const charges = m.atoms.items[2].formal_charge + m.atoms.items[3].formal_charge;
    try testing.expectEqual(@as(i8, -1), charges);
}

test "halogen oxoacids are charge separated" {
    var m = try parseRaw(testing.allocator, "OCl(=O)(=O)=O", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    try testing.expectEqual(@as(i8, 3), m.atoms.items[1].formal_charge);
}

test "bonds from overvalent atoms to metals become dative" {
    var m = try parseRaw(testing.allocator, "[OH2][Ca+2]", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    const b = m.bonds.items[0];
    try testing.expectEqual(mol_mod.BondOrder.dative, b.order);
    try testing.expectEqual(@as(AtomIdx, 0), b.begin);
    try testing.expectEqual(@as(AtomIdx, 1), b.end);
}

test "closed-shell ions bound to metals become donors" {
    var m = try parseRaw(testing.allocator, "[Br-][Pt]([Br-])(Br)Br", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    var n_dative: usize = 0;
    for (m.bonds.items) |b| {
        if (b.order != .dative) continue;
        n_dative += 1;
        try testing.expectEqual(@as(u8, 35), m.atoms.items[b.begin].atomic_num);
    }
    try testing.expectEqual(@as(usize, 2), n_dative);

    // Not without a metal.
    var c = try parseRaw(testing.allocator, "[Cl-]C", null);
    defer c.deinit();
    try testing.expectError(error.InvalidValence, sanitize(testing.allocator, &c, null));
}

test "dative conversion takes no more valence than the atom is over by" {
    const write = @import("smiles_writer.zig").write;
    const cases = [_][2][]const u8{
        .{ "[V]=[O][V]", "[V]=[O]->[V]" },
        .{ "[W]#[C](C)[Fe]", "C[C](->[Fe])#[W]" },
    };
    for (cases) |case| {
        var m = try parseRaw(testing.allocator, case[0], null);
        defer m.deinit();
        try sanitize(testing.allocator, &m, null);
        const out = try write(testing.allocator, &m, .{});
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(case[1], out);
    }
    // A converted double bond loses its cis/trans mark.
    var st = try parseRaw(testing.allocator, "C/[N](F)(F)=[V]/Cl", null);
    defer st.deinit();
    @import("stereo.zig").assignBondStereoFromDirections(&st);
    try sanitize(testing.allocator, &st, null);
    for (st.bonds.items) |b| try testing.expectEqual(mol_mod.BondStereo.none, b.stereo);

    // Over by one with only a double bond to give: left alone, and invalid.
    var m = try parseRaw(testing.allocator, "CN(C)=[V]", null);
    defer m.deinit();
    try testing.expectError(error.InvalidValence, sanitize(testing.allocator, &m, null));
    var ar = try parseRaw(testing.allocator, "[Ar][Pt]", null);
    defer ar.deinit();
    try testing.expectError(error.InvalidValence, sanitize(testing.allocator, &ar, null));
}

test "a double bond from an overvalent atom to a metal becomes dative" {
    var m = try parseRaw(testing.allocator, "C1=CC=CC=N1=[V]", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    const b = m.bonds.items[m.bondBetween(5, 6).?];
    try testing.expectEqual(mol_mod.BondOrder.dative, b.order);
    try testing.expectEqual(@as(AtomIdx, 5), b.begin);
    try testing.expect(m.atoms.items[5].is_aromatic);
}

test "dative conversion is idempotent" {
    var m = try parseRaw(testing.allocator, "C[S-]([Au]Cl)[Au]Cl", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    var n_dative: usize = 0;
    for (m.bonds.items) |b| n_dative += @intFromBool(b.order == .dative);
    try testing.expectEqual(@as(usize, 2), n_dative);
}

test "pyrrole keeps its hydrogen" {
    var m = try parseRaw(testing.allocator, "C1=CNC=C1", null);
    defer m.deinit();
    try sanitize(testing.allocator, &m, null);
    try testing.expect(m.atoms.items[2].is_aromatic);
    try testing.expectEqual(@as(u8, 1), m.atoms.items[2].totalHs());
    try testing.expectEqual(@as(u8, 1), m.atoms.items[2].explicit_hs);
}

test "sanitize reports the offending atom" {
    var m = try parseRaw(testing.allocator, "CC(C)(C)(C)C", null);
    defer m.deinit();
    var diag: Diagnostic = .{};
    try testing.expectError(error.InvalidValence, sanitize(testing.allocator, &m, &diag));
    try testing.expectEqual(@as(?AtomIdx, 1), diag.atom);
}

test "an aromatic form that could not be read back is not perceived" {
    const root = @import("root.zig");
    const cases = [_][]const u8{
        // No aromatic symbol for the element.
        "C1=CC=CC=[Al]1",
        "C1=C[Al]=CN1",
        "C1=CC=CC=[Be-]1",
        // The kekulizer gives the charged atom no double bond.
        "C1=CC=CC=[N+2]1",
        "C1=CC=CC=[P+2]1",
        "C1=CC=CC=[B-2]1",
        "C1=CC=C[BH-2]1",
        "[SiH+]1C=CC=CC=C1",
        // Fused to a ring that is aromatic all the same.
        "C1=CC=C2C(=C1)C=C[Al]=C2",
        "C1=CC=C2C(=C1)C=CC1=C2C=CC=[N+2]1",
    };
    for (cases) |smi| {
        errdefer std.debug.print("input: {s}\n", .{smi});
        var m = try root.parseSmiles(testing.allocator, smi, .{});
        defer m.deinit();
        const first = try root.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(first);
        var again = try root.parseSmiles(testing.allocator, first, .{});
        defer again.deinit();
        const second = try root.writeSmiles(testing.allocator, &again, .{});
        defer testing.allocator.free(second);
        try testing.expectEqualStrings(first, second);
    }
    // The benzene ring next to the aluminium one keeps its six atoms.
    var fused = try root.parseSmiles(testing.allocator, "C1=CC=C2C(=C1)C=C[Al]=C2", .{});
    defer fused.deinit();
    var n_aromatic: usize = 0;
    for (fused.atoms.items) |a| n_aromatic += @intFromBool(a.is_aromatic);
    try testing.expectEqual(@as(usize, 6), n_aromatic);

    // Rings of the same elements that do read back stay aromatic.
    const kept = [_][2][]const u8{
        .{ "C1=CC=C[Se]1", "c1cc[se]c1" },
        .{ "C1=CC=C[Te]1", "c1cc[te]c1" },
        .{ "C1=CC=CC=P1", "c1ccpcc1" },
        .{ "C1=CC=CC=B1", "b1ccccc1" },
        .{ "C1=CC=CC=[SiH]1", "c1cc[siH]cc1" },
        .{ "C1=CC=C[PH]1", "c1cc[pH]c1" },
    };
    for (kept) |case| {
        var m = try root.parseSmiles(testing.allocator, case[0], .{});
        defer m.deinit();
        const out = try root.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(out);
        try testing.expectEqualStrings(case[1], out);
    }
}

test "phosphorus oxide with aromatic ring bonds is cleaned up like its Kekule form" {
    const root = @import("root.zig");
    const cases = [_][2][]const u8{
        .{ "O=p1ccccc1", "[O-][p+]1ccccc1" },
        .{ "O=P1=CC=CC=C1", "[O-][p+]1ccccc1" },
        .{ "c1cc2c(c(=C)c1)p(=O)C=CO2", "C=c1cccc2OC=C[P+]([O-])=c12" },
        // Four neighbours: no double bond in the ring, nothing to rewrite.
        .{ "Cp1(=O)cccc1", "CP1(=O)C=CC=C1" },
    };
    for (cases) |case| {
        errdefer std.debug.print("input: {s}\n", .{case[0]});
        var m = try root.parseSmiles(testing.allocator, case[0], .{});
        defer m.deinit();
        const first = try root.writeSmiles(testing.allocator, &m, .{});
        defer testing.allocator.free(first);
        try testing.expectEqualStrings(case[1], first);
        var again = try root.parseSmiles(testing.allocator, first, .{});
        defer again.deinit();
        const second = try root.writeSmiles(testing.allocator, &again, .{});
        defer testing.allocator.free(second);
        try testing.expectEqualStrings(first, second);
    }
}
